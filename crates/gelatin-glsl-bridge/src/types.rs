use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_true() -> bool {
    true
}

fn default_vec4() -> String {
    "vec4".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PullAttributeSpec {
    pub name: String,
    #[serde(default = "default_vec4")]
    pub glsl_type: String,
    #[serde(default)]
    pub divisor: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompileRequest {
    pub vertex_glsl: String,
    pub fragment_glsl: String,
    #[serde(default)]
    pub glsl_version: Option<String>,
    #[serde(default)]
    pub defines: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub chunks: BTreeMap<String, String>,
    #[serde(default)]
    pub custom_attributes: Vec<PullAttributeSpec>,
    #[serde(default)]
    pub instanced_attributes: Vec<PullAttributeSpec>,
    #[serde(default = "default_true")]
    pub reversed_z: bool,
    #[serde(default)]
    pub remap_vertex_depth: Option<String>,
    #[serde(default)]
    pub is_raw_shader_material: bool,
    #[serde(default)]
    pub non_filtering_textures: Vec<String>,
    #[serde(default)]
    pub include_debug_glsl: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BindingRef {
    pub group: u32,
    pub binding: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UniformFieldDesc {
    pub name: String,
    pub glsl_type: String,
    pub offset: u32,
    pub size: u32,
    pub array_len: u32,
    pub elem_stride: u32,
    pub is_bool: bool,
    pub is_builtin: bool,
    pub stages: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextureBindingDesc {
    pub name: String,
    pub glsl_type: String,
    pub dimension: String,
    pub group: u32,
    pub texture_binding: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampler_binding: Option<u32>,
    pub non_filtering: bool,
    pub needs_sampler: bool,
    pub is_comparison: bool,
    pub stages: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VertexInputDesc {
    pub name: String,
    pub glsl_type: String,
    pub location: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VertexPullAttrDesc {
    pub name: String,
    pub glsl_type: String,
    pub slot: u32,
    pub components: u32,
    pub step_mode: String,
    pub divisor: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VertexPullLayout {
    pub group: u32,
    pub binding: u32,
    pub header_bytes: u32,
    pub attributes: Vec<VertexPullAttrDesc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FragmentOutputDesc {
    pub name: String,
    pub glsl_type: String,
    pub location: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegalizerReport {
    pub legalized_non_uniform_samples: u32,
    pub gradient_hoisted_samples: u32,
    pub zero_fallback_samples: u32,
    pub reversed_z_frag_depth_remapped: bool,
    pub reversed_z_vertex_depth_remapped: bool,
    pub unrolled_loops: u32,
    pub wgsl_round_trip_validated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompileResponse {
    pub ok: bool,
    pub vertex_wgsl: String,
    pub fragment_wgsl: String,
    pub vertex_entry_point: String,
    pub fragment_entry_point: String,
    pub uniform_buffer_size: u32,
    pub uniform_binding: BindingRef,
    pub uniform_layout: Vec<UniformFieldDesc>,
    pub texture_bindings: Vec<TextureBindingDesc>,
    pub vertex_inputs: Vec<VertexInputDesc>,
    pub vertex_pull_layout: Option<VertexPullLayout>,
    pub fragment_outputs: Vec<FragmentOutputDesc>,
    pub legalizer_report: LegalizerReport,
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub debug_vertex_glsl450: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub debug_fragment_glsl450: Option<String>,
}

impl CompileResponse {
    pub fn err(msg: impl Into<String>, warnings: Vec<String>, debug_v: Option<String>, debug_f: Option<String>) -> Self {
        Self {
            ok: false,
            vertex_wgsl: String::new(),
            fragment_wgsl: String::new(),
            vertex_entry_point: "main".to_string(),
            fragment_entry_point: "main".to_string(),
            uniform_buffer_size: 0,
            uniform_binding: BindingRef { group: 2, binding: 0 },
            uniform_layout: Vec::new(),
            texture_bindings: Vec::new(),
            vertex_inputs: Vec::new(),
            vertex_pull_layout: None,
            fragment_outputs: Vec::new(),
            legalizer_report: LegalizerReport::default(),
            warnings,
            error: Some(msg.into()),
            debug_vertex_glsl450: debug_v,
            debug_fragment_glsl450: debug_f,
        }
    }
}
