use gelatin_glsl_bridge::types::{CompileRequest, PullAttributeSpec};
use gelatin_glsl_bridge::{compile_glsl, compile_glsl_json};
use serde_json::json;
use std::collections::BTreeMap;

fn base_req(v: &str, f: &str) -> CompileRequest {
    CompileRequest {
        vertex_glsl: v.to_string(),
        fragment_glsl: f.to_string(),
        glsl_version: None,
        defines: BTreeMap::new(),
        chunks: BTreeMap::new(),
        custom_attributes: Vec::new(),
        instanced_attributes: Vec::new(),
        reversed_z: true,
        remap_vertex_depth: None,
        is_raw_shader_material: false,
        non_filtering_textures: Vec::new(),
        include_debug_glsl: true,
    }
}

#[test]
fn test_glsl100_basic_shader_material_ubo_and_textures() {
    let vert = r#"
        precision highp float;
        uniform float uTime;
        uniform bool uWaveOn;
        uniform float uWeights[4];
        varying vec2 vUv;
        varying vec3 vWorldPos;
        void main() {
            vUv = uv;
            vec3 p = position;
            if (uWaveOn) {
                p.y += sin(p.x * 2.0 + uTime) * (uWeights[0] + uWeights[2]);
            }
            vec4 wp = modelMatrix * vec4(p, 1.0);
            vWorldPos = wp.xyz;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
        }
    "#;

    let frag = r#"
        precision highp float;
        uniform float uTime;
        uniform vec3 uColor;
        uniform sampler2D uMap;
        varying vec2 vUv;
        varying vec3 vWorldPos;
        void main() {
            vec4 tex = texture2D(uMap, vUv + vec2(uTime * 0.1, 0.0));
            vec3 viewDir = normalize(cameraPosition - vWorldPos);
            float fresnel = pow(1.0 - max(dot(viewDir, vec3(0.0, 1.0, 0.0)), 0.0), 3.0);
            gl_FragColor = vec4(tex.rgb * uColor + vec3(fresnel * 0.2), tex.a);
        }
    "#;

    let resp = compile_glsl(&base_req(vert, frag));
    assert!(
        resp.ok,
        "Compile failed: {:?}\n--- VERT GLSL450 ---\n{}\n--- FRAG GLSL450 ---\n{}",
        resp.error,
        resp.debug_vertex_glsl450.as_deref().unwrap_or(""),
        resp.debug_fragment_glsl450.as_deref().unwrap_or("")
    );
    assert!(resp.legalizer_report.wgsl_round_trip_validated);
    assert_eq!(resp.uniform_binding.group, 2);
    assert_eq!(resp.uniform_binding.binding, 0);
    assert!(resp.uniform_buffer_size >= 64 * 3);
    assert_eq!(resp.uniform_buffer_size % 16, 0);

    // Check std140 layout fields
    let u_time = resp.uniform_layout.iter().find(|u| u.name == "uTime").expect("uTime missing");
    assert_eq!(u_time.stages, vec!["vertex", "fragment"]);
    let u_wave = resp.uniform_layout.iter().find(|u| u.name == "uWaveOn").expect("uWaveOn missing");
    assert!(u_wave.is_bool);
    assert_eq!(u_wave.size, 4);
    let u_weights = resp.uniform_layout.iter().find(|u| u.name == "uWeights").expect("uWeights missing");
    assert_eq!(u_weights.array_len, 4);
    assert_eq!(u_weights.elem_stride, 16);
    assert_eq!(u_weights.size, 64);

    // Check texture binding
    assert_eq!(resp.texture_bindings.len(), 1);
    let tb = &resp.texture_bindings[0];
    assert_eq!(tb.name, "uMap");
    assert_eq!(tb.group, 2);
    assert_eq!(tb.texture_binding, 2);
    assert_eq!(tb.sampler_binding, Some(3));
    assert!(tb.needs_sampler);
    assert!(!tb.non_filtering);

    // Check WGSL contains expected @group(2) bindings
    assert!(resp.vertex_wgsl.contains("@group(2) @binding(0)"));
    assert!(resp.fragment_wgsl.contains("@group(2) @binding(0)"));
    assert!(resp.fragment_wgsl.contains("@group(2) @binding(2)"));
    assert!(resp.fragment_wgsl.contains("@group(2) @binding(3)"));
}

#[test]
fn test_glsl300_texelfetch_bone_palette_and_reversed_z_frag_depth() {
    let vert = r#"#version 300 es
        precision highp float;
        in vec3 position;
        in vec2 uv;
        uniform mat4 modelViewMatrix;
        uniform mat4 projectionMatrix;
        uniform sampler2D treePose;
        out vec2 vUv;
        flat out int vInst;
        void main() {
            vec4 row0 = texelFetch(treePose, ivec2(0, gl_InstanceID), 0);
            vec4 row1 = texelFetch(treePose, ivec2(1, gl_InstanceID), 0);
            vec3 moved = position + row0.xyz * 0.25 + row1.xyz * 0.1;
            vUv = uv;
            vInst = gl_InstanceID;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(moved, 1.0);
        }
    "#;

    let frag = r#"#version 300 es
        precision highp float;
        in vec2 vUv;
        flat in int vInst;
        uniform float uDepthOffset;
        layout(location = 0) out vec4 gAlbedo;
        layout(location = 1) out vec4 gMeta;
        void main() {
            gAlbedo = vec4(vUv, float(vInst) * 0.01, 1.0);
            gMeta = vec4(0.5, 0.5, 1.0, 1.0);
            gl_FragDepth = clamp(gl_FragCoord.z + uDepthOffset, 0.0, 1.0);
        }
    "#;

    let mut req = base_req(vert, frag);
    req.glsl_version = Some("300 es".to_string());
    req.is_raw_shader_material = true;
    req.non_filtering_textures = vec!["treePose".to_string()];

    let resp = compile_glsl(&req);
    assert!(
        resp.ok,
        "GLSL 300 es compile failed: {:?}\n--- VERT GLSL450 ---\n{}\n--- FRAG GLSL450 ---\n{}",
        resp.error,
        resp.debug_vertex_glsl450.as_deref().unwrap_or(""),
        resp.debug_fragment_glsl450.as_deref().unwrap_or("")
    );
    assert!(resp.legalizer_report.wgsl_round_trip_validated);
    assert!(resp.legalizer_report.reversed_z_frag_depth_remapped);

    // texelFetch-only RGBA32Float bone palette must be marked nonFiltering & have NO sampler binding!
    assert_eq!(resp.texture_bindings.len(), 1);
    let pose = &resp.texture_bindings[0];
    assert_eq!(pose.name, "treePose");
    assert!(pose.non_filtering);
    assert!(!pose.needs_sampler);
    assert_eq!(pose.sampler_binding, None);
    assert!(resp.vertex_wgsl.contains("textureLoad"));
    assert!(!resp.vertex_wgsl.contains("g4_samp_treePose"));
    assert!(resp.vertex_wgsl.contains("@builtin(instance_index)"));

    // Fragment MRT outputs + Reversed-Z FragDepth remap (`1.0 - ...`)
    assert_eq!(resp.fragment_outputs.len(), 2);
    assert!(resp.fragment_wgsl.contains("@builtin(frag_depth)"));
    assert!(
        resp.fragment_wgsl.contains("(1f -") || resp.fragment_wgsl.contains("1.0 -") || resp.fragment_wgsl.contains("(1.0 -"),
        "Expected Reversed-Z (1.0 - depth) in fragment WGSL:\n{}",
        resp.fragment_wgsl
    );
}

#[test]
fn test_procthreetree_full_torture_includes_unroll_parallax_and_ssbo_vertex_pull() {
    let mut req = base_req(
        r#"
        precision highp float;
        #include <wind_header>
        uniform float uTime;
        uniform vec3 uWindDir;
        attribute vec4 wind;
        attribute float rootPin;
        attribute vec3 joint;
        attribute float youngSkin;
        attribute vec3 anchor;
        attribute vec4 seed;
        attribute vec4 instanceColor;
        varying vec2 vUv;
        varying vec3 vNormalW;
        varying float vYoung;
        varying vec3 vTint;

        vec3 applyTreeWind(vec3 pos) {
            #ifdef USE_WIND
                float phase = uTime * 1.7 + seed.x * 6.28318 + dot(anchor, vec3(0.3));
                float sway = sin(phase) * wind.x * (1.0 - rootPin);
                return pos + uWindDir * sway + joint * 0.01;
            #else
                return pos;
            #endif
        }

        void main() {
            // ProcThreeTree negative instanceColor.r sentinel hides culled impostor/LOD instances!
            if (instanceColor.r < 0.0) {
                gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                vUv = vec2(0.0);
                vNormalW = vec3(0.0, 1.0, 0.0);
                vYoung = 0.0;
                vTint = vec3(0.0);
                return;
            }
            vec3 transformed = applyTreeWind(position) + anchor;
            vUv = uv;
            vNormalW = normalize(normalMatrix * normal);
            vYoung = youngSkin;
            vTint = instanceColor.rgb;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
        }
        "#,
        r#"
        precision highp float;
        struct DirLight {
            vec3 direction;
            vec3 color;
        };
        uniform DirLight dirLights[NUM_DIR_LIGHTS];
        uniform sampler2D uBarkAlbedo;
        uniform sampler2D uBarkHeight;
        uniform sampler2D uMossMap;
        uniform float uParallaxScale;
        varying vec2 vUv;
        varying vec3 vNormalW;
        varying float vYoung;
        varying vec3 vTint;

        void main() {
            #include <bark_parallax_body>

            vec3 albedo = texture2D(uBarkAlbedo, curUv).rgb * vTint;
            // Non-uniform branch texture sample -> hoisted Gradient!
            if (vYoung > 0.35) {
                vec3 moss = texture2D(uMossMap, vUv * 2.0).rgb;
                albedo = mix(albedo, moss, vYoung * 0.6);
            }

            vec3 lit = vec3(0.08) * albedo;
            #pragma unroll_loop_start
            for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
                float ndl = max(dot(normalize(vNormalW), normalize(dirLights[ i ].direction)), 0.0);
                lit += albedo * dirLights[ UNROLLED_LOOP_INDEX ].color * ndl;
            }
            #pragma unroll_loop_end

            gl_FragColor = vec4(lit, 1.0);
        }
        "#,
    );

    req.defines.insert("USE_WIND".to_string(), json!(true));
    req.defines.insert("NUM_DIR_LIGHTS".to_string(), json!(2));
    req.chunks.insert(
        "wind_header".to_string(),
        "#include <wind_constants>\n".to_string(),
    );
    req.chunks.insert(
        "wind_constants".to_string(),
        "#define WIND_MAX_STEPS 12\n".to_string(),
    );
    req.chunks.insert(
        "bark_parallax_body".to_string(),
        r#"
        vec2 curUv = vUv;
        vec2 deltaUv = vec2(0.015, 0.01) * uParallaxScale;
        float layerDepth = 0.0;
        for (int stepIdx = 0; stepIdx < 12; stepIdx++) {
            float h = texture2D(uBarkHeight, curUv).r;
            if (h > layerDepth) {
                break;
            }
            curUv -= deltaUv;
            layerDepth += 0.0833333;
        }
        "#
        .to_string(),
    );

    req.custom_attributes = vec![
        PullAttributeSpec { name: "wind".into(), glsl_type: "vec4".into(), divisor: 0 },
        PullAttributeSpec { name: "rootPin".into(), glsl_type: "float".into(), divisor: 0 },
        PullAttributeSpec { name: "joint".into(), glsl_type: "vec3".into(), divisor: 0 },
        PullAttributeSpec { name: "youngSkin".into(), glsl_type: "float".into(), divisor: 0 },
    ];
    req.instanced_attributes = vec![
        PullAttributeSpec { name: "anchor".into(), glsl_type: "vec3".into(), divisor: 1 },
        PullAttributeSpec { name: "seed".into(), glsl_type: "vec4".into(), divisor: 1 },
        PullAttributeSpec { name: "instanceColor".into(), glsl_type: "vec4".into(), divisor: 1 },
    ];

    let resp = compile_glsl(&req);
    assert!(
        resp.ok,
        "ProcThreeTree torture compile failed: {:?}\n--- VERT GLSL450 ---\n{}\n--- FRAG GLSL450 ---\n{}",
        resp.error,
        resp.debug_vertex_glsl450.as_deref().unwrap_or(""),
        resp.debug_fragment_glsl450.as_deref().unwrap_or("")
    );
    assert!(resp.legalizer_report.wgsl_round_trip_validated);
    assert_eq!(resp.legalizer_report.unrolled_loops, 1);

    // Both the 12-step parallax raymarch loop AND the conditional moss branch MUST be legalized via hoisted gradients!
    assert!(
        resp.legalizer_report.legalized_non_uniform_samples >= 2,
        "Expected >= 2 legalized non-uniform samples, got {:?}",
        resp.legalizer_report
    );
    assert!(
        resp.legalizer_report.gradient_hoisted_samples >= 2,
        "Expected >= 2 gradient-hoisted samples (parallax loop + moss branch), got {:?}",
        resp.legalizer_report
    );
    assert!(
        resp.fragment_wgsl.contains("textureSampleGrad"),
        "Expected textureSampleGrad in fragment WGSL:\n{}",
        resp.fragment_wgsl
    );

    // SSBO Vertex-Pulling Arena layout checks
    let pull = resp.vertex_pull_layout.as_ref().expect("vertex_pull_layout missing");
    assert_eq!(pull.group, 2);
    assert_eq!(pull.binding, 1);
    assert_eq!(pull.attributes.len(), 7);
    assert_eq!(pull.header_bytes, 7 * 16);
    let inst_col = pull.attributes.iter().find(|a| a.name == "instanceColor").unwrap();
    assert_eq!(inst_col.glsl_type, "vec4");
    assert_eq!(inst_col.components, 4);
    assert_eq!(inst_col.step_mode, "instance");
    assert_eq!(inst_col.divisor, 1);

    // Vertex WGSL binds SSBO pull arena at @group(2) @binding(1) and uses vertex_index + instance_index
    assert!(resp.vertex_wgsl.contains("@group(2) @binding(1)"));
    assert!(resp.vertex_wgsl.contains("@builtin(vertex_index)"));
    assert!(resp.vertex_wgsl.contains("@builtin(instance_index)"));
    // Pulled attributes must NOT appear in standard vertex_inputs!
    assert!(!resp.vertex_inputs.iter().any(|a| a.name == "wind" || a.name == "instanceColor"));
    assert!(resp.vertex_inputs.iter().any(|a| a.name == "position"));
    assert!(resp.vertex_inputs.iter().any(|a| a.name == "normal"));
    assert!(resp.vertex_inputs.iter().any(|a| a.name == "uv"));
}

#[test]
fn test_non_hoistable_sample_and_shadow_compare_fallback_to_zero() {
    let vert = r#"
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = vec4(position, 1.0);
        }
    "#;
    let frag = r#"
        uniform sampler2D uMap;
        uniform sampler2DShadow uShadow;
        varying vec2 vUv;
        void main() {
            float shadow = 1.0;
            vec4 col = vec4(0.0);
            if (vUv.x > 0.5) {
                vec2 localUv = vec2(sin(vUv.y * 10.0), cos(vUv.x * 10.0));
                col = texture2D(uMap, localUv);
                shadow = texture(uShadow, vec3(vUv, 0.5));
            }
            gl_FragColor = col * shadow;
        }
    "#;

    let resp = compile_glsl(&base_req(vert, frag));
    assert!(
        resp.ok,
        "Non-hoistable/shadow compile failed: {:?}\n--- FRAG GLSL450 ---\n{}",
        resp.error,
        resp.debug_fragment_glsl450.as_deref().unwrap_or("")
    );
    assert!(resp.legalizer_report.wgsl_round_trip_validated);
    assert!(resp.legalizer_report.legalized_non_uniform_samples >= 2);
    assert!(resp.legalizer_report.zero_fallback_samples >= 1);
    assert!(resp.fragment_wgsl.contains("textureSampleCompareLevel"));
}

#[test]
fn test_glsl100_mrt_fragdata_cubemap_and_vertex_depth_remap() {
    let vert = r#"
        varying vec3 vDir;
        void main() {
            vDir = normalize(position);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    "#;
    let frag = r#"
        #extension GL_EXT_draw_buffers : enable
        #extension GL_EXT_shader_texture_lod : enable
        uniform samplerCube uEnv;
        varying vec3 vDir;
        void main() {
            vec4 c = textureCubeLodEXT(uEnv, vDir, 2.0);
            gl_FragData[0] = c;
            gl_FragData[1] = vec4(dFdx(vDir) + dFdy(vDir), 1.0);
        }
    "#;

    let mut req = base_req(vert, frag);
    req.remap_vertex_depth = Some("opengl-to-reversed-z".to_string());
    let resp = compile_glsl(&req);
    assert!(
        resp.ok,
        "GLSL 100 MRT/Cube compile failed: {:?}\n--- VERT GLSL450 ---\n{}\n--- FRAG GLSL450 ---\n{}",
        resp.error,
        resp.debug_vertex_glsl450.as_deref().unwrap_or(""),
        resp.debug_fragment_glsl450.as_deref().unwrap_or("")
    );
    assert!(resp.legalizer_report.wgsl_round_trip_validated);
    assert!(resp.legalizer_report.reversed_z_vertex_depth_remapped);
    assert_eq!(resp.fragment_outputs.len(), 2);
    assert_eq!(resp.texture_bindings[0].dimension, "cube");
}

#[test]
fn test_custom_depth_material_post_discard_texture_legalization() {
    let vert = r#"
        uniform float uTime;
        attribute vec4 wind;
        attribute vec3 anchor;
        varying vec2 vUv;
        void main() {
            vUv = uv;
            vec3 p = position + vec3(sin(uTime + anchor.x) * wind.x, 0.0, 0.0);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
        }
    "#;
    let frag = r#"
        uniform sampler2D uAlphaMap;
        uniform sampler2D uNormalMap;
        uniform float uAlphaCutoff;
        varying vec2 vUv;
        void main() {
            float a = texture2D(uAlphaMap, vUv).a;
            float dither = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
            if (a < uAlphaCutoff * (0.5 + 0.5 * dither)) {
                discard;
            }
            // Post-discard texture2D would violate WebGPU 1.0 uniform control flow unless legalized!
            vec3 n = texture2D(uNormalMap, vUv).rgb;
            gl_FragColor = vec4(n, 1.0);
        }
    "#;

    let mut req = base_req(vert, frag);
    req.custom_attributes = vec![PullAttributeSpec {
        name: "wind".into(),
        glsl_type: "vec4".into(),
        divisor: 0,
    }];
    req.instanced_attributes = vec![PullAttributeSpec {
        name: "anchor".into(),
        glsl_type: "vec3".into(),
        divisor: 1,
    }];

    let resp = compile_glsl(&req);
    assert!(
        resp.ok,
        "customDepthMaterial post-discard compile failed: {:?}",
        resp.error
    );
    assert!(resp.legalizer_report.wgsl_round_trip_validated);
    assert!(
        resp.legalizer_report.legalized_non_uniform_samples >= 1,
        "Expected post-discard texture2D to be legalized: {:?}",
        resp.legalizer_report
    );
    assert!(
        resp.legalizer_report.gradient_hoisted_samples >= 1,
        "Expected post-discard texture2D to hoist gradients before discard: {:?}",
        resp.legalizer_report
    );
    assert!(resp.fragment_wgsl.contains("discard;"));
    assert!(resp.fragment_wgsl.contains("textureSampleGrad"));
}

#[test]
fn test_vec3_array_and_mat2_std140_ubo_layout() {
    let vert = r#"
        uniform mat2 uUvRot;
        varying vec2 vUv;
        void main() {
            vUv = uUvRot * uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    "#;
    let frag = r#"
        uniform vec3 uPalette[3];
        varying vec2 vUv;
        void main() {
            vec3 c = uPalette[0] * vUv.x + uPalette[1] * vUv.y + uPalette[2] * 0.25;
            gl_FragColor = vec4(c, 1.0);
        }
    "#;
    let resp = compile_glsl(&base_req(vert, frag));
    assert!(resp.ok, "vec3 array / mat2 compile failed: {:?}", resp.error);
    assert!(resp.legalizer_report.wgsl_round_trip_validated);
    let pal = resp.uniform_layout.iter().find(|u| u.name == "uPalette").unwrap();
    assert_eq!(pal.array_len, 3);
    assert_eq!(pal.elem_stride, 16);
    assert_eq!(pal.size, 48);
    let m2 = resp.uniform_layout.iter().find(|u| u.name == "uUvRot").unwrap();
    assert_eq!(m2.size, 32);
}

#[test]
fn test_json_entrypoint_handles_valid_and_invalid_shaders_gracefully() {
    let bad = json!({
        "vertexGlsl": "void main() { gl_Position = vec4(0.0); }",
        "fragmentGlsl": "void main() { THIS_IS_NOT_VALID_GLSL ??? }"
    });
    let out_str = compile_glsl_json(&bad.to_string());
    let parsed: serde_json::Value = serde_json::from_str(&out_str).unwrap();
    assert_eq!(parsed["ok"], json!(false));
    assert!(parsed["error"].as_str().unwrap().contains("Naga GLSL parse error"));
}
