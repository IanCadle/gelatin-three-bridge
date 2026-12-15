pub mod legalize;
pub mod preprocess;
pub mod types;
pub mod upgrade;

use legalize::compile_and_legalize_stage;
use naga::ShaderStage;
use preprocess::preprocess_glsl;
use std::collections::HashSet;
use std::sync::Mutex;
use types::{BindingRef, CompileRequest, CompileResponse, LegalizerReport};
use upgrade::upgrade_to_glsl450;

/// Full 3-pass GLSL 100/300 -> WebGPU 1.0 WGSL compiler:
/// - Pass 1A: `#include`, `#define`/`#ifdef`/`#if`, `#pragma unroll_loop_start..end`
/// - Pass 1B + Pass 3: GLSL 100/300 -> Vulkan GLSL 450, shared `@group(2) @binding(0)` std140 UBO,
///   `@group(2) @binding(1)` SSBO vertex-pulling arena, `@group(2) @binding(2+)` separated textures/samplers
/// - Pass 2: Naga 31.0.1 IR legalizer (non-uniform `ImageSample` -> hoisted `Gradient` / `Zero`,
///   OpenGL `[0..1]` `gl_FragDepth` -> Reversed-Z `[1..0]`, dead-sampler compaction, WGSL round-trip validation)
pub fn compile_glsl(req: &CompileRequest) -> CompileResponse {
    let mut warnings = Vec::new();

    // Pass 1A: Preprocess vertex and fragment stages
    let v_pp = preprocess_glsl(
        &req.vertex_glsl,
        req.glsl_version.as_deref(),
        &req.defines,
        &req.chunks,
    );
    let f_pp = preprocess_glsl(
        &req.fragment_glsl,
        req.glsl_version.as_deref(),
        &req.defines,
        &req.chunks,
    );
    warnings.extend(v_pp.warnings);
    warnings.extend(f_pp.warnings);

    // Pass 1B + Pass 3: Upgrade to Vulkan GLSL 450 + UBO packing + SSBO vertex pulling
    let mut upgraded = upgrade_to_glsl450(
        &v_pp.source,
        &f_pp.source,
        &v_pp.defines,
        &f_pp.defines,
        &req.custom_attributes,
        &req.instanced_attributes,
        req.is_raw_shader_material,
        &req.non_filtering_textures,
    );
    warnings.extend(upgraded.warnings);

    let debug_v = if req.include_debug_glsl {
        Some(upgraded.vertex_glsl450.clone())
    } else {
        None
    };
    let debug_f = if req.include_debug_glsl {
        Some(upgraded.fragment_glsl450.clone())
    } else {
        None
    };

    // Pass 2: Compile & legalize vertex stage through Naga 31.0.1
    let v_out = match compile_and_legalize_stage(
        &upgraded.vertex_glsl450,
        ShaderStage::Vertex,
        false,
        req.remap_vertex_depth.as_deref(),
    ) {
        Ok(o) => o,
        Err(e) => return CompileResponse::err(e, warnings, debug_v, debug_f),
    };

    // Pass 2: Compile & legalize fragment stage through Naga 31.0.1
    let f_out = match compile_and_legalize_stage(
        &upgraded.fragment_glsl450,
        ShaderStage::Fragment,
        req.reversed_z,
        None,
    ) {
        Ok(o) => o,
        Err(e) => return CompileResponse::err(e, warnings, debug_v, debug_f),
    };

    // Reflect compacted sampler bindings accurately in `texture_bindings`
    let mut used_samplers: HashSet<String> = v_out.used_sampler_names;
    used_samplers.extend(f_out.used_sampler_names);
    for tb in &mut upgraded.texture_bindings {
        if !used_samplers.contains(&tb.name) {
            tb.needs_sampler = false;
            tb.sampler_binding = None;
            tb.non_filtering = true;
        }
    }

    let report = LegalizerReport {
        legalized_non_uniform_samples: f_out.legalized_non_uniform_samples,
        gradient_hoisted_samples: f_out.gradient_hoisted_samples,
        zero_fallback_samples: f_out.zero_fallback_samples,
        reversed_z_frag_depth_remapped: f_out.reversed_z_frag_depth_remapped,
        reversed_z_vertex_depth_remapped: v_out.reversed_z_vertex_depth_remapped,
        unrolled_loops: v_pp.unrolled_loops + f_pp.unrolled_loops,
        wgsl_round_trip_validated: v_out.wgsl_round_trip_validated && f_out.wgsl_round_trip_validated,
    };

    CompileResponse {
        ok: true,
        vertex_wgsl: v_out.wgsl,
        fragment_wgsl: f_out.wgsl,
        vertex_entry_point: v_out.entry_point,
        fragment_entry_point: f_out.entry_point,
        uniform_buffer_size: upgraded.uniform_buffer_size,
        uniform_binding: BindingRef { group: 2, binding: 0 },
        uniform_layout: upgraded.uniform_layout,
        texture_bindings: upgraded.texture_bindings,
        vertex_inputs: upgraded.vertex_inputs,
        vertex_pull_layout: upgraded.vertex_pull_layout,
        fragment_outputs: upgraded.fragment_outputs,
        legalizer_report: report,
        warnings,
        error: None,
        debug_vertex_glsl450: debug_v,
        debug_fragment_glsl450: debug_f,
    }
}

pub fn compile_glsl_json(req_json: &str) -> String {
    let resp = match serde_json::from_str::<CompileRequest>(req_json) {
        Ok(req) => compile_glsl(&req),
        Err(e) => CompileResponse::err(
            format!("Invalid CompileRequest JSON: {}", e),
            Vec::new(),
            None,
            None,
        ),
    };
    serde_json::to_string(&resp).unwrap_or_else(|e| {
        format!(
            "{{\"ok\":false,\"error\":\"Failed to serialize response: {}\"}}",
            e
        )
    })
}

// ============================================================================
// Minimal Zero-Dependency WASM FFI ABI (No wasm-bindgen bloat)
// ============================================================================

static LAST_RESULT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len.max(1));
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, len.max(1));
        }
    }
}

#[no_mangle]
pub extern "C" fn compile_glsl_bridge(req_ptr: *const u8, req_len: usize) -> usize {
    let input = if req_ptr.is_null() || req_len == 0 {
        ""
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(req_ptr, req_len) };
        std::str::from_utf8(bytes).unwrap_or("")
    };
    let json = compile_glsl_json(input);
    let bytes = json.into_bytes();
    let len = bytes.len();
    if let Ok(mut guard) = LAST_RESULT.lock() {
        *guard = bytes;
    }
    len
}

pub fn validate_wgsl_json(wgsl: &str) -> String {
    let result = match naga::front::wgsl::parse_str(wgsl) {
        Ok(module) => {
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::default(),
            );
            match validator.validate(&module) {
                Ok(_) => serde_json::json!({ "ok": true, "entryPoints": module.entry_points.iter().map(|e| e.name.clone()).collect::<Vec<_>>() }),
                Err(e) => serde_json::json!({ "ok": false, "error": format!("Naga WGSL validation error: {:?}", e) }),
            }
        }
        Err(e) => serde_json::json!({ "ok": false, "error": format!("Naga WGSL parse error: {}", e.emit_to_string(wgsl)) }),
    };
    result.to_string()
}

#[no_mangle]
pub extern "C" fn validate_wgsl_bridge(wgsl_ptr: *const u8, wgsl_len: usize) -> usize {
    let input = if wgsl_ptr.is_null() || wgsl_len == 0 {
        ""
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(wgsl_ptr, wgsl_len) };
        std::str::from_utf8(bytes).unwrap_or("")
    };
    let json = validate_wgsl_json(input);
    let bytes = json.into_bytes();
    let len = bytes.len();
    if let Ok(mut guard) = LAST_RESULT.lock() {
        *guard = bytes;
    }
    len
}

#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 {
    LAST_RESULT
        .lock()
        .map(|g| g.as_ptr())
        .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub extern "C" fn result_len() -> usize {
    LAST_RESULT.lock().map(|g| g.len()).unwrap_or(0)
}
