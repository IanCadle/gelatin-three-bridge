use crate::preprocess::eval_pp_expr;
use crate::types::{
    FragmentOutputDesc, PullAttributeSpec, TextureBindingDesc, UniformFieldDesc, VertexInputDesc,
    VertexPullAttrDesc, VertexPullLayout,
};
use std::collections::{BTreeMap, HashMap, HashSet};

pub struct UpgradedShaders {
    pub vertex_glsl450: String,
    pub fragment_glsl450: String,
    pub uniform_buffer_size: u32,
    pub uniform_layout: Vec<UniformFieldDesc>,
    pub texture_bindings: Vec<TextureBindingDesc>,
    pub vertex_inputs: Vec<VertexInputDesc>,
    pub vertex_pull_layout: Option<VertexPullLayout>,
    pub fragment_outputs: Vec<FragmentOutputDesc>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct StructField {
    glsl_type: String,
    array_len: u32,
}

#[derive(Debug, Clone)]
struct StructDef {
    fields: Vec<StructField>,
}

#[derive(Debug, Clone)]
struct ParsedDecl {
    qualifiers: Vec<String>,
    explicit_location: Option<u32>,
    glsl_type: String,
    name: String,
    array_len: u32,
}

#[derive(Debug, Clone)]
struct UniformEntry {
    name: String,
    glsl_type: String,
    array_len: u32,
    is_builtin: bool,
    in_vertex: bool,
    in_fragment: bool,
}

#[derive(Debug, Clone)]
struct SamplerEntry {
    glsl_type: String,
    in_vertex: bool,
    in_fragment: bool,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_sampler_type(ty: &str) -> bool {
    matches!(
        ty,
        "sampler2D"
            | "samplerCube"
            | "sampler3D"
            | "sampler2DArray"
            | "sampler2DShadow"
            | "samplerCubeShadow"
            | "sampler2DArrayShadow"
            | "isampler2D"
            | "usampler2D"
            | "isampler3D"
            | "usampler3D"
            | "isampler2DArray"
            | "usampler2DArray"
            | "isamplerCube"
            | "usamplerCube"
    )
}

fn sampler_to_texture_and_sampler_types(ty: &str) -> (&'static str, &'static str, &'static str, bool, bool) {
    // Returns (glsl_texture_type, glsl_sampler_type, wgsl_dimension, is_comparison, inherently_non_filtering)
    match ty {
        "sampler2D" => ("texture2D", "sampler", "2d", false, false),
        "samplerCube" => ("textureCube", "sampler", "cube", false, false),
        "sampler3D" => ("texture3D", "sampler", "3d", false, false),
        "sampler2DArray" => ("texture2DArray", "sampler", "2d-array", false, false),
        "sampler2DShadow" => ("texture2D", "samplerShadow", "2d", true, false),
        "samplerCubeShadow" => ("textureCube", "samplerShadow", "cube", true, false),
        "sampler2DArrayShadow" => ("texture2DArray", "samplerShadow", "2d-array", true, false),
        "isampler2D" => ("itexture2D", "sampler", "2d", false, true),
        "usampler2D" => ("utexture2D", "sampler", "2d", false, true),
        "isampler3D" => ("itexture3D", "sampler", "3d", false, true),
        "usampler3D" => ("utexture3D", "sampler", "3d", false, true),
        "isampler2DArray" => ("itexture2DArray", "sampler", "2d-array", false, true),
        "usampler2DArray" => ("utexture2DArray", "sampler", "2d-array", false, true),
        "isamplerCube" => ("itextureCube", "sampler", "cube", false, true),
        "usamplerCube" => ("utextureCube", "sampler", "cube", false, true),
        _ => ("texture2D", "sampler", "2d", false, false),
    }
}

fn is_integer_type(ty: &str) -> bool {
    matches!(
        ty,
        "int" | "uint" | "ivec2" | "ivec3" | "ivec4" | "uvec2" | "uvec3" | "uvec4"
    )
}

fn attr_components(ty: &str) -> u32 {
    match ty {
        "float" | "int" | "uint" | "bool" => 1,
        "vec2" | "ivec2" | "uvec2" => 2,
        "vec3" | "ivec3" | "uvec3" => 3,
        "vec4" | "ivec4" | "uvec4" => 4,
        "mat3" => 9,
        "mat4" => 16,
        _ => 4,
    }
}

fn align_up(v: u32, align: u32) -> u32 {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

/// Compute `(alignment, size)` of a single GLSL type in `std140` layout.
fn std140_type_layout(ty: &str, structs: &HashMap<String, StructDef>) -> (u32, u32) {
    match ty {
        "float" | "int" | "uint" | "bool" => (4, 4),
        "vec2" | "ivec2" | "uvec2" | "bvec2" => (8, 8),
        "vec3" | "ivec3" | "uvec3" | "bvec3" => (16, 12),
        "vec4" | "ivec4" | "uvec4" | "bvec4" => (16, 16),
        "mat2" => (16, 32),
        "mat3" => (16, 48),
        "mat4" => (16, 64),
        other => {
            if let Some(st) = structs.get(other) {
                let mut offset = 0u32;
                let mut max_align = 16u32;
                for f in &st.fields {
                    let (fa, fs) = std140_field_layout(&f.glsl_type, f.array_len, structs);
                    max_align = max_align.max(fa);
                    offset = align_up(offset, fa) + fs;
                }
                let total = align_up(offset, 16).max(16);
                (max_align, total)
            } else {
                (16, 16)
            }
        }
    }
}

/// Compute `(alignment, total_size)` for a field (scalar or array) in `std140` layout.
fn std140_field_layout(ty: &str, array_len: u32, structs: &HashMap<String, StructDef>) -> (u32, u32) {
    let (a, s) = std140_type_layout(ty, structs);
    if array_len > 0 {
        let stride = align_up(s, 16);
        (16, stride * array_len)
    } else {
        (a, s)
    }
}

fn std140_elem_stride(ty: &str, array_len: u32, structs: &HashMap<String, StructDef>) -> u32 {
    if array_len == 0 {
        return 0;
    }
    let (_, s) = std140_type_layout(ty, structs);
    align_up(s, 16)
}

/// Returns `(ubo_field_type, component_swizzle_for_array_elem)` so uniform arrays always
/// have 16-byte WGSL-legal elements (`vec4`/`ivec4`/`uvec4`) when element size < 16.
fn ubo_storage_type(ty: &str, array_len: u32) -> (String, Option<&'static str>) {
    if array_len > 0 {
        match ty {
            "float" => ("vec4".to_string(), Some(".x")),
            "int" => ("ivec4".to_string(), Some(".x")),
            "uint" => ("uvec4".to_string(), Some(".x")),
            "bool" => ("uvec4".to_string(), Some(".x != 0u")),
            "vec2" => ("vec4".to_string(), Some(".xy")),
            "ivec2" => ("ivec4".to_string(), Some(".xy")),
            "uvec2" => ("uvec4".to_string(), Some(".xy")),
            "vec3" => ("vec4".to_string(), Some(".xyz")),
            "ivec3" => ("ivec4".to_string(), Some(".xyz")),
            "uvec3" => ("uvec4".to_string(), Some(".xyz")),
            _ => (ty.to_string(), None),
        }
    } else {
        match ty {
            "bool" => ("uint".to_string(), None),
            "bvec2" => ("uvec2".to_string(), None),
            "bvec3" => ("uvec3".to_string(), None),
            "bvec4" => ("uvec4".to_string(), None),
            _ => (ty.to_string(), None),
        }
    }
}

#[derive(Debug)]
struct StageParsed {
    uniforms: Vec<ParsedDecl>,
    samplers: Vec<ParsedDecl>,
    inputs: Vec<ParsedDecl>,
    outputs: Vec<ParsedDecl>,
    structs: HashMap<String, StructDef>,
    body_code: String,
    uses_frag_color: bool,
    frag_data_max_idx: Option<u32>,
    referenced_idents: HashSet<String>,
}

/// Split preprocessed GLSL into top-level items (declarations, structs, functions, directives).
fn parse_stage(src: &str, defines: &HashMap<String, String>) -> StageParsed {
    let mut uniforms = Vec::new();
    let mut samplers = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut structs = HashMap::new();
    let mut kept_chunks: Vec<String> = Vec::new();

    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        // Skip leading whitespace
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }

        // Preserve preprocessor lines (`#define`, `#undef`) or comment lines (`// ...`)
        if bytes[i] == b'#' || (i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/') {
            let start = i;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            kept_chunks.push(src[start..i].to_string());
            continue;
        }

        // Collect one top-level item up to matching `;` or `{ ... }` (plus trailing `;` for structs/blocks)
        let start = i;
        let mut brace_depth = 0i32;
        let mut paren_depth = 0i32;
        let mut saw_brace = false;
        while i < len {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth -= 1,
                b'{' => {
                    brace_depth += 1;
                    saw_brace = true;
                }
                b'}' => {
                    brace_depth -= 1;
                    if brace_depth == 0 && saw_brace {
                        i += 1;
                        // Peek ahead: if this is a struct or interface block, consume trailing declarator + `;`
                        let mut k = i;
                        while k < len && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < len && (bytes[k] == b';' || is_ident_start(bytes[k])) {
                            // Check if the item started with `struct` or `layout` or `uniform`/`in`/`out` block
                            let head = src[start..start.min(len).max(start) + (i - start).min(64)].trim_start();
                            if head.starts_with("struct")
                                || head.contains("uniform ")
                                || head.contains("buffer ")
                            {
                                while i < len && bytes[i] != b';' {
                                    i += 1;
                                }
                                if i < len && bytes[i] == b';' {
                                    i += 1;
                                }
                            }
                        }
                        break;
                    }
                }
                b';' if brace_depth == 0 && paren_depth == 0 => {
                    i += 1;
                    break;
                }
                _ => {}
            }
            i += 1;
        }

        let item = src[start..i].trim();
        if item.is_empty() {
            continue;
        }

        // Drop `precision ...;` statements
        if item.starts_with("precision ") || item.starts_with("precision\t") {
            continue;
        }

        // Parse struct definition (keep it in body_code as well)
        if item.starts_with("struct ") && item.ends_with(';') && !item.starts_with("uniform ") {
            if let Some((sname, sdef)) = parse_struct_def(item, defines) {
                structs.insert(sname, sdef);
            }
            kept_chunks.push(item.to_string());
            continue;
        }

        // Function definition or already-declared uniform/buffer interface block -> keep as-is
        if saw_brace {
            kept_chunks.push(item.to_string());
            continue;
        }

        // Top-level `;`-terminated declaration: check for `uniform`, `attribute`, `varying`, `in`, `out`
        if let Some(decls) = try_parse_io_or_uniform_decl(item, defines) {
            for d in decls {
                if d.qualifiers.iter().any(|q| q == "uniform") {
                    if is_sampler_type(&d.glsl_type) {
                        samplers.push(d);
                    } else {
                        uniforms.push(d);
                    }
                } else if d.qualifiers.iter().any(|q| q == "attribute" || q == "in") {
                    inputs.push(d);
                } else if d.qualifiers.iter().any(|q| q == "varying") {
                    // Caller decides whether varying is input (frag) or output (vert)
                    inputs.push(d.clone());
                    outputs.push(d);
                } else if d.qualifiers.iter().any(|q| q == "out") {
                    outputs.push(d);
                } else {
                    kept_chunks.push(item.to_string());
                    break;
                }
            }
            continue;
        }

        kept_chunks.push(item.to_string());
    }

    let body_code = kept_chunks.join("\n");
    let referenced_idents = collect_identifiers(&body_code);
    let uses_frag_color = referenced_idents.contains("gl_FragColor");
    let frag_data_max_idx = find_max_frag_data_index(&body_code);

    StageParsed {
        uniforms,
        samplers,
        inputs,
        outputs,
        structs,
        body_code,
        uses_frag_color,
        frag_data_max_idx,
        referenced_idents,
    }
}

fn parse_struct_def(item: &str, defines: &HashMap<String, String>) -> Option<(String, StructDef)> {
    let open = item.find('{')?;
    let close = item.rfind('}')?;
    let header = item[..open].trim();
    let name = header.strip_prefix("struct")?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let inner = &item[open + 1..close];
    let mut fields = Vec::new();
    for stmt in inner.split(';') {
        let s = stmt.trim();
        if s.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = s
            .split_whitespace()
            .filter(|t| !matches!(*t, "highp" | "mediump" | "lowp"))
            .collect();
        if tokens.len() < 2 {
            continue;
        }
        let ty = tokens[0].to_string();
        let rest = tokens[1..].join(" ");
        for part in rest.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let array_len = if let (Some(lb), Some(rb)) = (p.find('['), p.find(']')) {
                eval_pp_expr(p[lb + 1..rb].trim(), defines).max(1) as u32
            } else {
                0
            };
            fields.push(StructField {
                glsl_type: ty.clone(),
                array_len,
            });
        }
    }
    Some((name, StructDef { fields }))
}

fn try_parse_io_or_uniform_decl(item: &str, defines: &HashMap<String, String>) -> Option<Vec<ParsedDecl>> {
    let mut s = item.trim().trim_end_matches(';').trim();
    // Must not contain `(` outside of `layout(...)` (otherwise it's a function prototype)
    let mut explicit_location: Option<u32> = None;
    if let Some(after_layout) = s.strip_prefix("layout") {
        let after_ws = after_layout.trim_start();
        if after_ws.starts_with('(') {
            if let Some(close) = after_ws.find(')') {
                let inside = &after_ws[1..close];
                if let Some(loc_pos) = inside.find("location") {
                    let after_loc = &inside[loc_pos + "location".len()..];
                    if let Some(eq) = after_loc.find('=') {
                        let num_str: String = after_loc[eq + 1..]
                            .trim_start()
                            .chars()
                            .take_while(|c| c.is_ascii_digit())
                            .collect();
                        if let Ok(loc) = num_str.parse::<u32>() {
                            explicit_location = Some(loc);
                        }
                    }
                }
                s = after_ws[close + 1..].trim_start();
            }
        }
    }

    // Reject function prototypes (`float foo(float x)`) and initializers with `=` on non-const?
    // Uniform/in/out declarations in GLSL 100/300 don't have `(` unless it's a function decl
    if s.contains('(') {
        return None;
    }

    let mut qualifiers = Vec::new();
    let mut tokens = s.split_whitespace().peekable();
    let mut has_storage_qual = false;
    while let Some(&tok) = tokens.peek() {
        match tok {
            "uniform" | "attribute" | "varying" | "in" | "out" => {
                has_storage_qual = true;
                qualifiers.push(tok.to_string());
                tokens.next();
            }
            "flat" | "smooth" | "noperspective" | "centroid" | "invariant" => {
                qualifiers.push(tok.to_string());
                tokens.next();
            }
            "highp" | "mediump" | "lowp" => {
                // Strip precision qualifiers for GLSL 450
                tokens.next();
            }
            _ => break,
        }
    }
    if !has_storage_qual {
        return None;
    }

    let glsl_type = tokens.next()?.to_string();
    let remainder = tokens.collect::<Vec<_>>().join(" ");
    if remainder.is_empty() {
        return None;
    }

    let mut results = Vec::new();
    for raw_part in remainder.split(',') {
        // Strip optional default initializer `= ...`
        let part = raw_part.split('=').next().unwrap_or("").trim();
        if part.is_empty() {
            continue;
        }
        let (name, array_len) = if let (Some(lb), Some(rb)) = (part.find('['), part.find(']')) {
            let n = part[..lb].trim().to_string();
            let expr = part[lb + 1..rb].trim();
            let al = eval_pp_expr(expr, defines).max(1) as u32;
            (n, al)
        } else {
            (part.to_string(), 0)
        };
        if !name.is_empty() {
            results.push(ParsedDecl {
                qualifiers: qualifiers.clone(),
                explicit_location,
                glsl_type: glsl_type.clone(),
                name,
                array_len,
            });
        }
    }

    if results.is_empty() {
        None
    } else {
        Some(results)
    }
}

fn collect_identifiers(code: &str) -> HashSet<String> {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut set = HashSet::new();
    let mut i = 0;
    while i < len {
        if is_ident_start(bytes[i]) {
            let start = i;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            set.insert(code[start..i].to_string());
        } else {
            i += 1;
        }
    }
    set
}

fn find_max_frag_data_index(code: &str) -> Option<u32> {
    let mut max_idx: Option<u32> = None;
    let mut rest = code;
    while let Some(pos) = rest.find("gl_FragData") {
        let after = rest[pos + "gl_FragData".len()..].trim_start();
        if let Some(after_lb) = after.strip_prefix('[') {
            if let Some(rb) = after_lb.find(']') {
                if let Ok(idx) = after_lb[..rb].trim().parse::<u32>() {
                    max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
                }
            }
        }
        rest = &rest[pos + "gl_FragData".len()..];
    }
    max_idx
}

/// Detect whether a sampler uniform is ONLY used with `texelFetch` or `textureSize` (no `texture*` sampling).
fn detect_sampler_usage(name: &str, code: &str) -> (bool, bool) {
    // Returns (used_with_sampling, used_with_texel_fetch)
    let mut sampled = false;
    let mut fetched = false;
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if is_ident_start(bytes[i]) {
            let start = i;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &code[start..i];
            let is_fetch_fn = ident == "texelFetch" || ident == "texelFetchOffset" || ident == "textureSize";
            let is_sample_fn = matches!(
                ident,
                "texture"
                    | "texture2D"
                    | "texture2DProj"
                    | "texture2DLodEXT"
                    | "texture2DGradEXT"
                    | "textureCube"
                    | "textureCubeLodEXT"
                    | "textureLod"
                    | "textureGrad"
                    | "textureProj"
                    | "textureProjLod"
                    | "textureOffset"
                    | "textureLodOffset"
                    | "textureGradOffset"
                    | "textureGather"
            );
            if is_fetch_fn || is_sample_fn {
                let mut j = i;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len && bytes[j] == b'(' {
                    j += 1;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    let astart = j;
                    while j < len && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    if &code[astart..j] == name {
                        if is_fetch_fn {
                            fetched = true;
                        } else {
                            sampled = true;
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    (sampled, fetched)
}

/// Upgrade GLSL 100/300 expressions in body code to Vulkan GLSL 450:
/// - `gl_VertexID` -> `gl_VertexIndex`, `gl_InstanceID` -> `gl_InstanceIndex`
/// - `gl_FragDepthEXT` -> `gl_FragDepth`
/// - `gl_FragColor` -> `g4_frag_color`, `gl_FragData[k]` -> `g4_frag_data_k`
/// - `texture2D` / `textureCube` / `texture2DLodEXT` / `texture2DGradEXT` / `texture*` / `texelFetch`
///   with sampler uniforms wrapped as `<samplerType>(g4_tex_X, g4_samp_X)`
/// - `uniform bool` reads -> `(g4_u_X != 0u)`
/// - `uniform <scalar/vec2/vec3> arr[i]` -> `g4_u_arr[i].x/.xy/.xyz`
/// - Strip `highp`/`mediump`/`lowp` qualifiers inside function bodies
#[allow(clippy::too_many_arguments)]
fn rewrite_glsl_body(
    code: &str,
    samplers: &HashMap<String, (&'static str, bool)>, // name -> (glsl_sampler_ctor, needs_sampler_arg)
    bool_uniforms: &HashSet<String>,
    mat2_uniforms: &HashSet<String>,
    packed_array_uniforms: &HashMap<String, &'static str>, // name -> swizzle suffix (e.g. ".x", ".xyz")
    is_fragment: bool,
) -> String {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 128);
    let mut i = 0;
    let mut prev_non_ws: u8 = 0;

    while i < len {
        // Preserve `#...` directive lines verbatim
        if bytes[i] == b'#' && (i == 0 || bytes[i - 1] == b'\n') {
            let start = i;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&code[start..i]);
            prev_non_ws = b'\n';
            continue;
        }
        // Preserve `//...` comments verbatim
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&code[start..i]);
            continue;
        }

        if is_ident_start(bytes[i]) {
            let start = i;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &code[start..i];
            let is_member = prev_non_ws == b'.';

            if !is_member {
                // Strip precision qualifiers inside function bodies
                if matches!(ident, "highp" | "mediump" | "lowp") {
                    continue;
                }

                // Builtin renames (GLSL 300 es gl_VertexID/gl_InstanceID are signed `int`,
                // while Naga maps Vulkan gl_VertexIndex/gl_InstanceIndex to `u32`)
                if ident == "gl_VertexID" {
                    out.push_str("int(gl_VertexIndex)");
                    prev_non_ws = b')';
                    continue;
                }
                if ident == "gl_InstanceID" {
                    out.push_str("int(gl_InstanceIndex)");
                    prev_non_ws = b')';
                    continue;
                }
                if ident == "gl_FragDepthEXT" {
                    out.push_str("gl_FragDepth");
                    prev_non_ws = b'h';
                    continue;
                }
                if is_fragment && ident == "gl_FragColor" {
                    out.push_str("g4_frag_color");
                    prev_non_ws = b'r';
                    continue;
                }
                if is_fragment && ident == "gl_FragData" {
                    let mut j = i;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'[' {
                        if let Some(rel_rb) = code[j + 1..].find(']') {
                            let idx_str = code[j + 1..j + 1 + rel_rb].trim();
                            if let Ok(idx) = idx_str.parse::<u32>() {
                                out.push_str(&format!("g4_frag_data_{}", idx));
                                i = j + 1 + rel_rb + 1;
                                prev_non_ws = b'0';
                                continue;
                            }
                        }
                    }
                }

                // Legacy GLSL 100 texture function name rewrites + WGSL-safe IEEE-754 isnan/isinf helpers
                let upgraded_tex_fn = match ident {
                    "texture2D" | "textureCube" | "texture3D" | "shadow2D" | "shadow2DEXT" => Some("texture"),
                    "texture2DProj" => Some("textureProj"),
                    "texture2DLodEXT" | "textureCubeLodEXT" | "texture2DLod" | "textureCubeLod" => Some("textureLod"),
                    "texture2DGradEXT" | "textureCubeGradEXT" | "texture2DGrad" => Some("textureGrad"),
                    "isnan" => Some("g4_isnan"),
                    "isinf" => Some("g4_isinf"),
                    _ => None,
                };
                if let Some(new_fn) = upgraded_tex_fn {
                    // Only rewrite if followed by `(`
                    let mut j = i;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'(' {
                        out.push_str(new_fn);
                        prev_non_ws = b'e';
                        continue;
                    }
                }

                // Sampler uniform reference: wrap in `<samplerType>(g4_tex_X, g4_samp_X)`
                if let Some(&(sampler_ty, _)) = samplers.get(ident) {
                    out.push_str(&format!("{}(g4_tex_{}, g4_samp_{})", sampler_ty, ident, ident));
                    prev_non_ws = b')';
                    continue;
                }

                // Bool uniform reference -> `(g4_u_X != 0u)`
                if bool_uniforms.contains(ident) {
                    out.push_str(&format!("(g4_u_{} != 0u)", ident));
                    prev_non_ws = b')';
                    continue;
                }

                // Mat2 uniform reference -> `mat2(g4_u_X[0].xy, g4_u_X[1].xy)` (Naga std140 forbids 2-row matrices)
                if mat2_uniforms.contains(ident) {
                    out.push_str(&format!("mat2(g4_u_{}[0].xy, g4_u_{}[1].xy)", ident, ident));
                    prev_non_ws = b')';
                    continue;
                }

                // Packed scalar/vec2/vec3 uniform array indexing `uArr[idx]` -> `g4_u_uArr[idx].x/.xy/.xyz`
                if let Some(&swiz) = packed_array_uniforms.get(ident) {
                    let mut j = i;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'[' {
                        // Find matching `]`
                        let mut depth = 0i32;
                        let mut k = j;
                        while k < len {
                            if bytes[k] == b'[' {
                                depth += 1;
                            } else if bytes[k] == b']' {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            k += 1;
                        }
                        if k < len && bytes[k] == b']' {
                            let inner_idx = rewrite_glsl_body(
                                &code[j + 1..k],
                                samplers,
                                bool_uniforms,
                                mat2_uniforms,
                                packed_array_uniforms,
                                is_fragment,
                            );
                            if swiz.contains("!= 0u") {
                                out.push_str(&format!("(g4_u_{}[{}]{})", ident, inner_idx, swiz));
                            } else {
                                out.push_str(&format!("g4_u_{}[{}]{}", ident, inner_idx, swiz));
                            }
                            i = k + 1;
                            prev_non_ws = b'x';
                            continue;
                        }
                    }
                }
            }

            out.push_str(ident);
            prev_non_ws = bytes[i - 1];
        } else {
            let ch = code[i..].chars().next().unwrap();
            if !ch.is_ascii_whitespace() {
                prev_non_ws = bytes[i];
            }
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    out
}

/// Inject vertex-pull initialization statements at the start of `void main()`.
fn inject_into_main_start(code: &str, snippet: &str) -> String {
    if snippet.is_empty() {
        return code.to_string();
    }
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if is_ident_start(bytes[i]) {
            let start = i;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            if &code[start..i] == "main" {
                let mut j = i;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len && bytes[j] == b'(' {
                    while j < len && bytes[j] != b')' {
                        j += 1;
                    }
                    if j < len {
                        j += 1;
                    }
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'{' {
                        let mut out = String::with_capacity(code.len() + snippet.len() + 4);
                        out.push_str(&code[..=j]);
                        out.push('\n');
                        out.push_str(snippet);
                        out.push_str(&code[j + 1..]);
                        return out;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    code.to_string()
}

fn pull_loader_expr(ty: &str, slot: u32, is_instanced: bool) -> String {
    let idx_expr = if is_instanced {
        format!("(uint(gl_InstanceIndex) / max(g4_pull_desc[{}u].w, 1u))", slot)
    } else {
        "uint(gl_VertexIndex)".to_string()
    };
    match ty {
        "float" => format!("g4_pull_f32({}u, {})", slot, idx_expr),
        "int" => format!("int(g4_pull_f32({}u, {}))", slot, idx_expr),
        "uint" => format!("uint(g4_pull_f32({}u, {}))", slot, idx_expr),
        "vec2" => format!("g4_pull_vec2({}u, {})", slot, idx_expr),
        "ivec2" => format!("ivec2(g4_pull_vec2({}u, {}))", slot, idx_expr),
        "uvec2" => format!("uvec2(g4_pull_vec2({}u, {}))", slot, idx_expr),
        "vec3" => format!("g4_pull_vec3({}u, {})", slot, idx_expr),
        "ivec3" => format!("ivec3(g4_pull_vec3({}u, {}))", slot, idx_expr),
        "uvec3" => format!("uvec3(g4_pull_vec3({}u, {}))", slot, idx_expr),
        "vec4" => format!("g4_pull_vec4({}u, {})", slot, idx_expr),
        "ivec4" => format!("ivec4(g4_pull_vec4({}u, {}))", slot, idx_expr),
        "uvec4" => format!("uvec4(g4_pull_vec4({}u, {}))", slot, idx_expr),
        "mat4" => format!("g4_pull_mat4({}u, {})", slot, idx_expr),
        "mat3" => format!("g4_pull_mat3({}u, {})", slot, idx_expr),
        _ => format!("g4_pull_vec4({}u, {})", slot, idx_expr),
    }
}

/// Pass 1B + Pass 3: Upgrade preprocessed vertex & fragment GLSL to Vulkan GLSL 450
/// with shared `@group(2) @binding(0)` `std140` UBO, `@group(2) @binding(1)` SSBO Vertex-Pulling Arena,
/// and `@group(2) @binding(2+)` separated textures & samplers.
#[allow(clippy::too_many_arguments)]
pub fn upgrade_to_glsl450(
    vert_pp: &str,
    frag_pp: &str,
    vert_defines: &HashMap<String, String>,
    frag_defines: &HashMap<String, String>,
    custom_attributes: &[PullAttributeSpec],
    instanced_attributes: &[PullAttributeSpec],
    is_raw_shader_material: bool,
    non_filtering_hints: &[String],
) -> UpgradedShaders {
    let mut warnings = Vec::new();
    let v_parsed = parse_stage(vert_pp, vert_defines);
    let f_parsed = parse_stage(frag_pp, frag_defines);

    // Merge user structs across both stages
    let mut all_structs = v_parsed.structs.clone();
    for (k, v) in &f_parsed.structs {
        all_structs.entry(k.clone()).or_insert_with(|| v.clone());
    }

    // ------------------------------------------------------------------
    // 1. Build Pass 3 SSBO Vertex-Pulling attribute map
    // ------------------------------------------------------------------
    let mut pull_map: BTreeMap<String, (String, bool, u32)> = BTreeMap::new(); // name -> (glsl_type, is_instanced, divisor)
    for attr in custom_attributes {
        pull_map.insert(attr.name.clone(), (attr.glsl_type.clone(), false, 0));
    }
    for attr in instanced_attributes {
        let div = if attr.divisor == 0 { 1 } else { attr.divisor };
        pull_map.insert(attr.name.clone(), (attr.glsl_type.clone(), true, div));
    }

    // If a vertex input declaration matches a pull attribute, let the shader's declared type
    // override only if pull_map had a default; otherwise pull_map's type wins (e.g. f32x4 instanceColor).
    let mut v_declared_inputs: Vec<ParsedDecl> = Vec::new();
    for d in &v_parsed.inputs {
        if d.qualifiers.iter().any(|q| q == "varying") {
            continue; // In vertex shader, `varying` is an output, not an input
        }
        v_declared_inputs.push(d.clone());
    }

    // Standard Three.js built-in vertex attribute locations
    let std_attr_slots: [(&str, &str, u32); 7] = [
        ("position", "vec3", 0),
        ("normal", "vec3", 1),
        ("uv", "vec2", 2),
        ("uv1", "vec2", 3),
        ("uv2", "vec2", 3),
        ("color", "vec3", 4),
        ("tangent", "vec4", 5),
    ];

    let mut vertex_inputs: Vec<VertexInputDesc> = Vec::new();
    let mut used_v_locs: HashSet<u32> = HashSet::new();
    let mut declared_v_names: HashSet<String> = HashSet::new();

    // First assign explicit / standard locations to declared non-pulled vertex inputs
    for d in &v_declared_inputs {
        if pull_map.contains_key(&d.name) {
            declared_v_names.insert(d.name.clone());
            continue;
        }
        if declared_v_names.contains(&d.name) {
            continue;
        }
        declared_v_names.insert(d.name.clone());
        let loc = if let Some(l) = d.explicit_location {
            l
        } else if let Some((_, _, std_loc)) = std_attr_slots.iter().find(|(n, _, _)| *n == d.name) {
            if !used_v_locs.contains(std_loc) {
                *std_loc
            } else {
                (0u32..32).find(|x| !used_v_locs.contains(x)).unwrap_or(0)
            }
        } else {
            (6u32..32)
                .chain(0u32..6)
                .find(|x| !used_v_locs.contains(x))
                .unwrap_or(0)
        };
        used_v_locs.insert(loc);
        vertex_inputs.push(VertexInputDesc {
            name: d.name.clone(),
            glsl_type: d.glsl_type.clone(),
            location: loc,
        });
    }

    // Auto-inject referenced Three.js built-in vertex attributes when `!is_raw_shader_material`
    if !is_raw_shader_material {
        for (name, ty, std_loc) in &std_attr_slots {
            if v_parsed.referenced_idents.contains(*name)
                && !declared_v_names.contains(*name)
                && !pull_map.contains_key(*name)
            {
                let loc = if !used_v_locs.contains(std_loc) {
                    *std_loc
                } else {
                    (0u32..32).find(|x| !used_v_locs.contains(x)).unwrap_or(0)
                };
                used_v_locs.insert(loc);
                declared_v_names.insert((*name).to_string());
                vertex_inputs.push(VertexInputDesc {
                    name: (*name).to_string(),
                    glsl_type: (*ty).to_string(),
                    location: loc,
                });
            }
        }
    }
    vertex_inputs.sort_by_key(|a| a.location);

    // Build deterministic vertex pull layout for all pull_map attributes
    let mut pull_attrs: Vec<VertexPullAttrDesc> = Vec::new();
    for (slot_idx, (name, (glsl_type, is_instanced, divisor))) in pull_map.iter().enumerate() {
        pull_attrs.push(VertexPullAttrDesc {
            name: name.clone(),
            glsl_type: glsl_type.clone(),
            slot: slot_idx as u32,
            components: attr_components(glsl_type),
            step_mode: if *is_instanced {
                "instance".to_string()
            } else {
                "vertex".to_string()
            },
            divisor: *divisor,
        });
    }
    let vertex_pull_layout = if pull_attrs.is_empty() {
        None
    } else {
        Some(VertexPullLayout {
            group: 2,
            binding: 1,
            header_bytes: (pull_attrs.len() as u32) * 16,
            attributes: pull_attrs.clone(),
        })
    };

    // ------------------------------------------------------------------
    // 2. Match Vertex -> Fragment Varyings with Identical `layout(location)`
    // ------------------------------------------------------------------
    let mut varying_locs: BTreeMap<String, (u32, String, Vec<String>)> = BTreeMap::new(); // name -> (loc, type, interp_quals)
    let mut next_varying_loc = 0u32;
    let mut used_varying_locs: HashSet<u32> = HashSet::new();

    for d in &v_parsed.outputs {
        if varying_locs.contains_key(&d.name) {
            continue;
        }
        let loc = if let Some(l) = d.explicit_location {
            l
        } else {
            while used_varying_locs.contains(&next_varying_loc) {
                next_varying_loc += 1;
            }
            next_varying_loc
        };
        used_varying_locs.insert(loc);
        let mut interp: Vec<String> = d
            .qualifiers
            .iter()
            .filter(|q| matches!(q.as_str(), "flat" | "smooth" | "noperspective" | "centroid"))
            .cloned()
            .collect();
        if is_integer_type(&d.glsl_type) && !interp.iter().any(|q| q == "flat") {
            interp.push("flat".to_string());
        }
        varying_locs.insert(d.name.clone(), (loc, d.glsl_type.clone(), interp));
    }

    let mut frag_varyings: Vec<(u32, String, String, Vec<String>)> = Vec::new();
    for d in &f_parsed.inputs {
        if let Some((loc, vty, vinterp)) = varying_locs.get(&d.name) {
            frag_varyings.push((*loc, d.name.clone(), vty.clone(), vinterp.clone()));
        } else {
            // Fragment declared a varying not emitted by vertex (rare, assign a slot anyway + warn)
            let loc = if let Some(l) = d.explicit_location {
                l
            } else {
                while used_varying_locs.contains(&next_varying_loc) {
                    next_varying_loc += 1;
                }
                next_varying_loc
            };
            used_varying_locs.insert(loc);
            let mut interp: Vec<String> = d
                .qualifiers
                .iter()
                .filter(|q| matches!(q.as_str(), "flat" | "smooth" | "noperspective" | "centroid"))
                .cloned()
                .collect();
            if is_integer_type(&d.glsl_type) && !interp.iter().any(|q| q == "flat") {
                interp.push("flat".to_string());
            }
            warnings.push(format!(
                "Fragment varying '{}' has no matching vertex output",
                d.name
            ));
            frag_varyings.push((loc, d.name.clone(), d.glsl_type.clone(), interp));
        }
    }

    // ------------------------------------------------------------------
    // 3. Collect Unified Uniforms (Vertex + Fragment + Three.js Built-ins) -> std140 UBO
    // ------------------------------------------------------------------
    let mut uniform_order: Vec<String> = Vec::new();
    let mut uniform_map: HashMap<String, UniformEntry> = HashMap::new();

    let mut add_uniform = |name: String, glsl_type: String, array_len: u32, is_builtin: bool, is_v: bool, is_f: bool| {
        if let Some(e) = uniform_map.get_mut(&name) {
            e.in_vertex |= is_v;
            e.in_fragment |= is_f;
        } else {
            uniform_order.push(name.clone());
            uniform_map.insert(
                name.clone(),
                UniformEntry {
                    name,
                    glsl_type,
                    array_len,
                    is_builtin,
                    in_vertex: is_v,
                    in_fragment: is_f,
                },
            );
        }
    };

    // Inject Three.js built-in uniforms if referenced and `!is_raw_shader_material`
    if !is_raw_shader_material {
        let builtins: [(&str, &str); 7] = [
            ("modelMatrix", "mat4"),
            ("modelViewMatrix", "mat4"),
            ("projectionMatrix", "mat4"),
            ("viewMatrix", "mat4"),
            ("normalMatrix", "mat3"),
            ("cameraPosition", "vec3"),
            ("isOrthographic", "bool"),
        ];
        for (bname, bty) in builtins {
            let in_v = v_parsed.referenced_idents.contains(bname)
                && !v_parsed.uniforms.iter().any(|u| u.name == bname);
            let in_f = f_parsed.referenced_idents.contains(bname)
                && !f_parsed.uniforms.iter().any(|u| u.name == bname);
            if in_v || in_f {
                add_uniform(bname.to_string(), bty.to_string(), 0, true, in_v, in_f);
            }
        }
    }

    for u in &v_parsed.uniforms {
        add_uniform(u.name.clone(), u.glsl_type.clone(), u.array_len, false, true, false);
    }
    for u in &f_parsed.uniforms {
        add_uniform(u.name.clone(), u.glsl_type.clone(), u.array_len, false, false, true);
    }

    // Pack into std140 UBO at `@group(2) @binding(0)`
    let mut ubo_offset = 0u32;
    let mut uniform_layout: Vec<UniformFieldDesc> = Vec::new();
    let mut ubo_fields_glsl: Vec<String> = Vec::new();
    let mut bool_uniforms: HashSet<String> = HashSet::new();
    let mut mat2_uniforms: HashSet<String> = HashSet::new();
    let mut packed_array_uniforms: HashMap<String, &'static str> = HashMap::new();

    for name in &uniform_order {
        let e = &uniform_map[name];
        let (align, size) = std140_field_layout(&e.glsl_type, e.array_len, &all_structs);
        ubo_offset = align_up(ubo_offset, align);
        let elem_stride = std140_elem_stride(&e.glsl_type, e.array_len, &all_structs);
        let is_bool = e.glsl_type == "bool";
        let (ubo_ty, arr_swiz) = ubo_storage_type(&e.glsl_type, e.array_len);

        if e.array_len > 0 {
            if let Some(swiz) = arr_swiz {
                packed_array_uniforms.insert(e.name.clone(), swiz);
                ubo_fields_glsl.push(format!("  {} g4_u_{}[{}];", ubo_ty, e.name, e.array_len));
            } else {
                ubo_fields_glsl.push(format!("  {} {}[{}];", ubo_ty, e.name, e.array_len));
            }
        } else if is_bool {
            bool_uniforms.insert(e.name.clone());
            ubo_fields_glsl.push(format!("  uint g4_u_{};", e.name));
        } else if e.glsl_type == "mat2" {
            mat2_uniforms.insert(e.name.clone());
            ubo_fields_glsl.push(format!("  vec4 g4_u_{}[2];", e.name));
        } else {
            ubo_fields_glsl.push(format!("  {} {};", ubo_ty, e.name));
        }

        let mut stages = Vec::new();
        if e.in_vertex {
            stages.push("vertex".to_string());
        }
        if e.in_fragment {
            stages.push("fragment".to_string());
        }
        uniform_layout.push(UniformFieldDesc {
            name: e.name.clone(),
            glsl_type: e.glsl_type.clone(),
            offset: ubo_offset,
            size,
            array_len: e.array_len,
            elem_stride,
            is_bool,
            is_builtin: e.is_builtin,
            stages,
        });
        ubo_offset += size;
    }
    let uniform_buffer_size = if ubo_offset == 0 { 0 } else { align_up(ubo_offset, 16) };

    // ------------------------------------------------------------------
    // 4. Collect Unified Samplers -> `@group(2) @binding(2+)`
    // ------------------------------------------------------------------
    let mut sampler_order: Vec<String> = Vec::new();
    let mut sampler_map: HashMap<String, SamplerEntry> = HashMap::new();
    let mut add_sampler = |name: String, glsl_type: String, is_v: bool, is_f: bool| {
        if let Some(e) = sampler_map.get_mut(&name) {
            e.in_vertex |= is_v;
            e.in_fragment |= is_f;
        } else {
            sampler_order.push(name.clone());
            sampler_map.insert(
                name,
                SamplerEntry {
                    glsl_type,
                    in_vertex: is_v,
                    in_fragment: is_f,
                },
            );
        }
    };
    for s in &v_parsed.samplers {
        add_sampler(s.name.clone(), s.glsl_type.clone(), true, false);
    }
    for s in &f_parsed.samplers {
        add_sampler(s.name.clone(), s.glsl_type.clone(), false, true);
    }

    let nf_hint_set: HashSet<&str> = non_filtering_hints.iter().map(|s| s.as_str()).collect();
    let mut next_binding = 2u32;
    let mut texture_bindings: Vec<TextureBindingDesc> = Vec::new();
    let mut sampler_rewrite_map: HashMap<String, (&'static str, bool)> = HashMap::new();
    let mut v_tex_decls = Vec::new();
    let mut f_tex_decls = Vec::new();

    for name in &sampler_order {
        let e = &sampler_map[name];
        let (tex_ty, samp_ty, dim, is_cmp, inherent_nf) =
            sampler_to_texture_and_sampler_types(&e.glsl_type);
        let (v_samp, v_fetch) = if e.in_vertex {
            detect_sampler_usage(name, &v_parsed.body_code)
        } else {
            (false, false)
        };
        let (f_samp, f_fetch) = if e.in_fragment {
            detect_sampler_usage(name, &f_parsed.body_code)
        } else {
            (false, false)
        };
        let used_sampled = v_samp || f_samp;
        let used_fetched = v_fetch || f_fetch;
        let texel_fetch_only = used_fetched && !used_sampled;
        let non_filtering = inherent_nf || texel_fetch_only || nf_hint_set.contains(name.as_str());
        let needs_sampler = !texel_fetch_only;

        let tex_binding = next_binding;
        next_binding += 1;
        let samp_binding = if needs_sampler {
            let b = next_binding;
            next_binding += 1;
            Some(b)
        } else {
            // Allocate a temporary slot in GLSL 450 so `texelFetch(sampler2D(tex, samp), ...)` parses in Naga;
            // legalize.rs strips the unreferenced sampler global from the Naga IR afterward!
            let b = next_binding;
            next_binding += 1;
            Some(b)
        };

        let decl_tex = format!(
            "layout(set = 2, binding = {}) uniform {} g4_tex_{};",
            tex_binding, tex_ty, name
        );
        let decl_samp = format!(
            "layout(set = 2, binding = {}) uniform {} g4_samp_{};",
            samp_binding.unwrap(),
            samp_ty,
            name
        );

        if e.in_vertex {
            v_tex_decls.push(decl_tex.clone());
            v_tex_decls.push(decl_samp.clone());
        }
        if e.in_fragment {
            f_tex_decls.push(decl_tex);
            f_tex_decls.push(decl_samp);
        }

        let glsl_ctor: &'static str = match e.glsl_type.as_str() {
            "sampler2D" => "sampler2D",
            "samplerCube" => "samplerCube",
            "sampler3D" => "sampler3D",
            "sampler2DArray" => "sampler2DArray",
            "sampler2DShadow" => "sampler2DShadow",
            "samplerCubeShadow" => "samplerCubeShadow",
            "sampler2DArrayShadow" => "sampler2DArrayShadow",
            "isampler2D" => "isampler2D",
            "usampler2D" => "usampler2D",
            "isampler3D" => "isampler3D",
            "usampler3D" => "usampler3D",
            "isampler2DArray" => "isampler2DArray",
            "usampler2DArray" => "usampler2DArray",
            "isamplerCube" => "isamplerCube",
            "usamplerCube" => "usamplerCube",
            _ => "sampler2D",
        };
        sampler_rewrite_map.insert(name.clone(), (glsl_ctor, needs_sampler));

        let mut stages = Vec::new();
        if e.in_vertex {
            stages.push("vertex".to_string());
        }
        if e.in_fragment {
            stages.push("fragment".to_string());
        }
        texture_bindings.push(TextureBindingDesc {
            name: name.clone(),
            glsl_type: e.glsl_type.clone(),
            dimension: dim.to_string(),
            group: 2,
            texture_binding: tex_binding,
            sampler_binding: if needs_sampler { samp_binding } else { None },
            non_filtering,
            needs_sampler,
            is_comparison: is_cmp,
            stages,
        });
    }

    // ------------------------------------------------------------------
    // 5. Fragment Output Declarations (gl_FragColor / gl_FragData[n] / explicit out)
    // ------------------------------------------------------------------
    let mut fragment_outputs: Vec<FragmentOutputDesc> = Vec::new();
    let mut frag_out_decls: Vec<String> = Vec::new();
    let mut used_f_out_locs: HashSet<u32> = HashSet::new();

    for d in &f_parsed.outputs {
        if d.qualifiers.iter().any(|q| q == "varying") {
            continue; // In fragment shader, `varying` is an input
        }
        let loc = d.explicit_location.unwrap_or_else(|| {
            (0u32..16).find(|x| !used_f_out_locs.contains(x)).unwrap_or(0)
        });
        used_f_out_locs.insert(loc);
        frag_out_decls.push(format!(
            "layout(location = {}) out {} {};",
            loc, d.glsl_type, d.name
        ));
        fragment_outputs.push(FragmentOutputDesc {
            name: d.name.clone(),
            glsl_type: d.glsl_type.clone(),
            location: loc,
        });
    }
    if f_parsed.uses_frag_color && !used_f_out_locs.contains(&0) {
        used_f_out_locs.insert(0);
        frag_out_decls.push("layout(location = 0) out vec4 g4_frag_color;".to_string());
        fragment_outputs.push(FragmentOutputDesc {
            name: "g4_frag_color".to_string(),
            glsl_type: "vec4".to_string(),
            location: 0,
        });
    }
    if let Some(max_idx) = f_parsed.frag_data_max_idx {
        for k in 0..=max_idx {
            if !used_f_out_locs.contains(&k) {
                used_f_out_locs.insert(k);
                frag_out_decls.push(format!("layout(location = {}) out vec4 g4_frag_data_{};", k, k));
                fragment_outputs.push(FragmentOutputDesc {
                    name: format!("g4_frag_data_{}", k),
                    glsl_type: "vec4".to_string(),
                    location: k,
                });
            }
        }
    }
    fragment_outputs.sort_by_key(|o| o.location);

    // ------------------------------------------------------------------
    // 6. Assemble Vertex & Fragment Vulkan GLSL 450 Sources
    // ------------------------------------------------------------------
    // Note: structs must appear BEFORE the UBO block if a uniform uses a struct type!
    let mut v_header = String::new();
    v_header.push_str("#version 450\n");

    let mut f_header = String::new();
    f_header.push_str("#version 450\n");

    // Helper to split struct declarations out of body_code so they come before ThreeUserUniforms UBO.
    // Merge structs needed by shared UBO fields across BOTH stages so vertex & fragment share
    // an identical std140 ThreeUserUniforms block even if a struct uniform is declared in one stage!
    let (v_struct_defs, v_rest_code) = extract_named_structs(&v_parsed.body_code);
    let (f_struct_defs, f_rest_code) = extract_named_structs(&f_parsed.body_code);

    let mut all_struct_sources: BTreeMap<String, String> = BTreeMap::new();
    for (name, src) in &v_struct_defs {
        all_struct_sources.entry(name.clone()).or_insert_with(|| src.clone());
    }
    for (name, src) in &f_struct_defs {
        all_struct_sources.entry(name.clone()).or_insert_with(|| src.clone());
    }

    let ubo_struct_types: HashSet<String> = uniform_map
        .values()
        .filter(|e| all_struct_sources.contains_key(&e.glsl_type))
        .map(|e| e.glsl_type.clone())
        .collect();

    let mut v_emitted_structs = HashSet::new();
    for (name, src) in &v_struct_defs {
        v_header.push_str(src);
        v_header.push('\n');
        v_emitted_structs.insert(name.clone());
    }
    for name in &ubo_struct_types {
        if !v_emitted_structs.contains(name) {
            if let Some(src) = all_struct_sources.get(name) {
                v_header.push_str(src);
                v_header.push('\n');
                v_emitted_structs.insert(name.clone());
            }
        }
    }

    let mut f_emitted_structs = HashSet::new();
    for (name, src) in &f_struct_defs {
        f_header.push_str(src);
        f_header.push('\n');
        f_emitted_structs.insert(name.clone());
    }
    for name in &ubo_struct_types {
        if !f_emitted_structs.contains(name) {
            if let Some(src) = all_struct_sources.get(name) {
                f_header.push_str(src);
                f_header.push('\n');
                f_emitted_structs.insert(name.clone());
            }
        }
    }

    // Shared UBO block
    let ubo_block = if !ubo_fields_glsl.is_empty() {
        format!(
            "layout(std140, set = 2, binding = 0) uniform ThreeUserUniforms {{\n{}\n}};\n",
            ubo_fields_glsl.join("\n")
        )
    } else {
        String::new()
    };

    if !ubo_block.is_empty() {
        if uniform_map.values().any(|e| e.in_vertex) {
            v_header.push_str(&ubo_block);
        }
        if uniform_map.values().any(|e| e.in_fragment) {
            f_header.push_str(&ubo_block);
        }
    }

    // Pass 3 SSBO Vertex-Pulling Arena (@group(2) @binding(1)) in vertex shader
    let mut pull_init_snippet = String::new();
    if !pull_attrs.is_empty() {
        v_header.push_str(&format!(
            "layout(std430, set = 2, binding = 1) readonly buffer ThreeVertexPullArena {{\n  uvec4 g4_pull_desc[{}];\n  float g4_pull_data[];\n}};\n",
            pull_attrs.len()
        ));
        v_header.push_str(
            r#"float g4_pull_f32(uint slot, uint idx) {
  uvec4 d = g4_pull_desc[slot];
  return g4_pull_data[d.x + idx * d.y];
}
vec2 g4_pull_vec2(uint slot, uint idx) {
  uvec4 d = g4_pull_desc[slot];
  uint o = d.x + idx * d.y;
  return vec2(g4_pull_data[o], g4_pull_data[o + 1u]);
}
vec3 g4_pull_vec3(uint slot, uint idx) {
  uvec4 d = g4_pull_desc[slot];
  uint o = d.x + idx * d.y;
  return vec3(g4_pull_data[o], g4_pull_data[o + 1u], g4_pull_data[o + 2u]);
}
vec4 g4_pull_vec4(uint slot, uint idx) {
  uvec4 d = g4_pull_desc[slot];
  uint o = d.x + idx * d.y;
  return vec4(g4_pull_data[o], g4_pull_data[o + 1u], g4_pull_data[o + 2u], g4_pull_data[o + 3u]);
}
mat3 g4_pull_mat3(uint slot, uint idx) {
  uvec4 d = g4_pull_desc[slot];
  uint o = d.x + idx * d.y;
  return mat3(
    vec3(g4_pull_data[o + 0u], g4_pull_data[o + 1u], g4_pull_data[o + 2u]),
    vec3(g4_pull_data[o + 3u], g4_pull_data[o + 4u], g4_pull_data[o + 5u]),
    vec3(g4_pull_data[o + 6u], g4_pull_data[o + 7u], g4_pull_data[o + 8u])
  );
}
mat4 g4_pull_mat4(uint slot, uint idx) {
  uvec4 d = g4_pull_desc[slot];
  uint o = d.x + idx * d.y;
  return mat4(
    vec4(g4_pull_data[o + 0u], g4_pull_data[o + 1u], g4_pull_data[o + 2u], g4_pull_data[o + 3u]),
    vec4(g4_pull_data[o + 4u], g4_pull_data[o + 5u], g4_pull_data[o + 6u], g4_pull_data[o + 7u]),
    vec4(g4_pull_data[o + 8u], g4_pull_data[o + 9u], g4_pull_data[o + 10u], g4_pull_data[o + 11u]),
    vec4(g4_pull_data[o + 12u], g4_pull_data[o + 13u], g4_pull_data[o + 14u], g4_pull_data[o + 15u])
  );
}
"#,
        );
        for pa in &pull_attrs {
            v_header.push_str(&format!("{} {};\n", pa.glsl_type, pa.name));
            let is_inst = pa.step_mode == "instance";
            pull_init_snippet.push_str(&format!(
                "  {} = {};\n",
                pa.name,
                pull_loader_expr(&pa.glsl_type, pa.slot, is_inst)
            ));
        }
    }

    // Texture & sampler bindings
    for d in &v_tex_decls {
        v_header.push_str(d);
        v_header.push('\n');
    }
    for d in &f_tex_decls {
        f_header.push_str(d);
        f_header.push('\n');
    }

    // Vertex inputs
    for vi in &vertex_inputs {
        v_header.push_str(&format!(
            "layout(location = {}) in {} {};\n",
            vi.location, vi.glsl_type, vi.name
        ));
    }

    // Vertex varying outputs
    for (name, (loc, ty, interp)) in &varying_locs {
        let q = if interp.is_empty() {
            String::new()
        } else {
            format!("{} ", interp.join(" "))
        };
        v_header.push_str(&format!("layout(location = {}) {}out {} {};\n", loc, q, ty, name));
    }

    // Fragment varying inputs
    for (loc, name, ty, interp) in &frag_varyings {
        let q = if interp.is_empty() {
            String::new()
        } else {
            format!("{} ", interp.join(" "))
        };
        f_header.push_str(&format!("layout(location = {}) {}in {} {};\n", loc, q, ty, name));
    }

    // Fragment outputs
    for d in &frag_out_decls {
        f_header.push_str(d);
        f_header.push('\n');
    }

    // WGSL-legal IEEE-754 isnan / isinf helpers (Naga WGSL backend rejects RelationalFunction::IsNan/IsInf)
    let isnan_helpers = "bool g4_isnan(float x) { return (floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u; }\nbvec2 g4_isnan(vec2 x) { return greaterThan(floatBitsToUint(x) & uvec2(0x7fffffffu), uvec2(0x7f800000u)); }\nbvec3 g4_isnan(vec3 x) { return greaterThan(floatBitsToUint(x) & uvec3(0x7fffffffu), uvec3(0x7f800000u)); }\nbvec4 g4_isnan(vec4 x) { return greaterThan(floatBitsToUint(x) & uvec4(0x7fffffffu), uvec4(0x7f800000u)); }\n";
    let isinf_helpers = "bool g4_isinf(float x) { return (floatBitsToUint(x) & 0x7fffffffu) == 0x7f800000u; }\nbvec2 g4_isinf(vec2 x) { return equal(floatBitsToUint(x) & uvec2(0x7fffffffu), uvec2(0x7f800000u)); }\nbvec3 g4_isinf(vec3 x) { return equal(floatBitsToUint(x) & uvec3(0x7fffffffu), uvec3(0x7f800000u)); }\nbvec4 g4_isinf(vec4 x) { return equal(floatBitsToUint(x) & uvec4(0x7fffffffu), uvec4(0x7f800000u)); }\n";
    if v_parsed.referenced_idents.contains("isnan") {
        v_header.push_str(isnan_helpers);
    }
    if f_parsed.referenced_idents.contains("isnan") {
        f_header.push_str(isnan_helpers);
    }
    if v_parsed.referenced_idents.contains("isinf") {
        v_header.push_str(isinf_helpers);
    }
    if f_parsed.referenced_idents.contains("isinf") {
        f_header.push_str(isinf_helpers);
    }

    let v_body_rewritten = rewrite_glsl_body(
        &v_rest_code,
        &sampler_rewrite_map,
        &bool_uniforms,
        &mat2_uniforms,
        &packed_array_uniforms,
        false,
    );
    let v_body_with_pulls = inject_into_main_start(&v_body_rewritten, &pull_init_snippet);

    let f_body_rewritten = rewrite_glsl_body(
        &f_rest_code,
        &sampler_rewrite_map,
        &bool_uniforms,
        &mat2_uniforms,
        &packed_array_uniforms,
        true,
    );

    UpgradedShaders {
        vertex_glsl450: format!("{}\n{}", v_header, v_body_with_pulls),
        fragment_glsl450: format!("{}\n{}", f_header, f_body_rewritten),
        uniform_buffer_size,
        uniform_layout,
        texture_bindings,
        vertex_inputs,
        vertex_pull_layout,
        fragment_outputs,
        warnings,
    }
}

/// Separate `struct Foo { ... };` declarations (preserving order & names) from the rest of body_code
/// so shared UBO struct types can be emitted before `ThreeUserUniforms` in both stages.
fn extract_named_structs(code: &str) -> (Vec<(String, String)>, String) {
    let mut structs_out = Vec::new();
    let mut rest_out = String::new();
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        let line_start = i;
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            rest_out.push_str(&code[line_start..]);
            break;
        }
        if code[i..].starts_with("struct ") {
            let start = i;
            let mut depth = 0i32;
            let mut saw = false;
            while i < len {
                if bytes[i] == b'{' {
                    depth += 1;
                    saw = true;
                } else if bytes[i] == b'}' {
                    depth -= 1;
                    if depth == 0 && saw {
                        i += 1;
                        while i < len && bytes[i] != b';' {
                            i += 1;
                        }
                        if i < len && bytes[i] == b';' {
                            i += 1;
                        }
                        break;
                    }
                }
                i += 1;
            }
            let raw = code[start..i].to_string();
            let sname = raw
                .strip_prefix("struct")
                .and_then(|s| s.split('{').next())
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            structs_out.push((sname, raw));
        } else {
            // Advance to end of line
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            if i < len && bytes[i] == b'\n' {
                i += 1;
            }
            rest_out.push_str(&code[line_start..i]);
        }
    }
    (structs_out, rest_out)
}
