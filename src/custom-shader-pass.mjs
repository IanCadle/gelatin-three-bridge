// Live WebGPU 1.0 custom shader pipeline, SSBO vertex-pulling, live JS-getter UBO packing,
// customDepthMaterial shadows, MRT WebGLRenderTarget & readRenderTargetPixelsAsync manager.
import {
  AddEquation, AdditiveBlending, AlwaysDepth, BackSide, ClampToEdgeWrapping,
  CustomBlending, DoubleSide, DstAlphaFactor, DstColorFactor, FloatType, GLSL3,
  GreaterEqualCompare, HalfFloatType, LessEqualCompare, LinearFilter, LinearMipmapLinearFilter,
  LinearMipmapNearestFilter, MaxEquation, MinEquation, MirroredRepeatWrapping, MultiplyBlending,
  NearestFilter, NearestMipmapLinearFilter, NearestMipmapNearestFilter, NeutralToneMapping,
  NoBlending, NoToneMapping, OneFactor, OneMinusDstAlphaFactor, OneMinusDstColorFactor,
  OneMinusSrcAlphaFactor, OneMinusSrcColorFactor, RED_GREEN_RGTC2_Format, RED_RGTC1_Format,
  RGBA_BPTC_Format, RGBA_S3TC_DXT1_Format, RGBA_S3TC_DXT5_Format, RGB_BPTC_UNSIGNED_Format,
  RGB_S3TC_DXT1_Format, RGFormat, RedFormat, ReverseSubtractEquation, SRGBColorSpace,
  SrcAlphaFactor, SrcAlphaSaturateFactor, SrcColorFactor, SubtractEquation,
  SubtractiveBlending, UnsignedInt101111Type, WebGPUCoordinateSystem, ZeroFactor,
} from './constants.mjs';
import {
  compileGlslToWgsl, loadGlslBridge, packUniformsToUboViews, packVertexPullBuffer, tryCompileGlslToWgslSync,
} from './glsl-bridge-loader.mjs';
import { resolveOnBeforeCompileRaw } from './materials.mjs';
import { Color, Matrix3, Matrix4, Vector3 } from './math.mjs';
import { ShaderChunk } from './shader-chunks.mjs';
import { DepthTexture } from './textures.mjs';
import { compileNodeMaterial } from './tsl-compiler.mjs';

const STANDARD_ATTR_NAMES = new Set(['position', 'normal', 'uv', 'uv1', 'uv2', 'color', 'tangent']);

const _mvMat = new Matrix4();
const _normMat = new Matrix3();
const _modelNormMat = new Matrix3();
const _idMat3 = new Matrix3();
const _projRzMat = new Matrix4();
const _idMat4 = new Matrix4();
const _sunVpTmp = new Matrix4();
const _sunTargetTmp = new Vector3();
const _camPos = new Vector3();
const _sunViewDir = new Vector3();
const _rimViewDir = new Vector3();
const _hemiViewDir = new Vector3(0, 1, 0);
const _dynOfs = [0];
const _emissiveTmp = [0, 0, 0];
const _zeroVec3 = [0, 0, 0];
const _defaultSunDir = [0.5, 0.8, 0.3];
const _defaultSunCol = [1, 1, 1];
const _sunColorTmp = [0, 0, 0];
const _rimColorTmp = [0, 0, 0];
const _hemiSkyTmp = [0, 0, 0];
const _hemiGndTmp = [0, 0, 0];
const _shadowParamsTmp = [1024, 0.00055, 1e9, 0];
const _screenSizeTmp = [1280, 720];
const _whiteColor = new Color(1, 1, 1);
const _shadowBiasMat = new Matrix4().set(
  0.5, 0, 0, 0.5,
  0, 0.5, 0, 0.5,
  0, 0, 1, 0,
  0, 0, 0, 1,
);
const _mergedOut = Object.create(null);
const _BUILTIN_UNIFORM_NAMES = new Set([
  'modelMatrix', 'modelWorldMatrix', 'modelNormalMatrix', 'viewMatrix', 'modelViewMatrix',
  'normalMatrix', 'projectionMatrix', 'cameraPosition', 'cameraWorldMatrix', 'diffuse', 'emissive',
  'roughness', 'metalness', 'opacity', 'alphaTest', 'normalScale', 'aoMapIntensity',
  'materialColor', 'materialRoughness', 'materialMetalness', 'materialEmissive', 'materialEnvIntensity',
  'map', 'alphaMap', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap',
  'uG4SunDir', 'uG4SunColor', 'sunDir', 'sunColor', 'time', 'screenSize',
  'uG4RimDir', 'uG4RimColor', 'uG4HemiSkyColor', 'uG4HemiGroundColor', 'uG4HemiDir', 'uG4IsOrtho',
  'uG4AmbientColor', 'fogColor', 'fogDensity', 'fogNear', 'fogFar', 'uG4Exposure',
  'uG4ShadowMatrix0', 'uG4ShadowMatrix1', 'uG4ShadowParams', 'uG4ShadowMap0', 'uG4ShadowMap1',
  'envMap', 'envMapIntensity', 'uG4EnvMaxLod', 'uG4PointViewport',
  'bindMatrix', 'bindMatrixInverse', 'boneTexture',
]);

// Fast IEEE-754 float32 -> float16 array conversion for strict WebGPU 1.0 baseline (when float32-filterable is absent!)
const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);
function f32ArrayToF16(src) {
  const n = src.length;
  const out = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    _f32Scratch[0] = src[i];
    const x = _u32Scratch[0];
    const sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xff) - 112;
    const mant = x & 0x007fffff;
    if (exp <= 0) {
      if (exp < -10) out[i] = sign;
      else {
        const m = (mant | 0x00800000) >>> (1 - exp);
        out[i] = sign | ((m + 0x1000) >>> 13);
      }
    } else if (exp >= 31) {
      out[i] = exp === 143 && mant !== 0 ? (sign | 0x7e00) : (sign | 0x7c00);
    } else {
      out[i] = sign | (exp << 10) | ((mant + 0x1000) >>> 13);
    }
  }
  return out;
}

function wantsMipChain(tex) {
  if (!tex) return false;
  if (tex.generateMipmaps) return true;
  if (Array.isArray(tex.mipmaps) && tex.mipmaps.length > 1) return true;
  const mf = tex.minFilter;
  return mf === LinearMipmapLinearFilter || mf === LinearMipmapNearestFilter
    || mf === NearestMipmapLinearFilter || mf === NearestMipmapNearestFilter;
}

/** Rewrite a GLSL `THREE.Points` vertex/fragment pair using `gl_PointSize` / `gl_PointCoord` into WebGPU-legal instanced quads! */
function rewritePointsToQuads(vertexGlsl, fragmentGlsl) {
  let v = vertexGlsl.replace(/\bgl_PointSize\b/g, 'g4_point_size');
  v = v.replace(/\bvoid\s+main\s*\(\s*(?:void)?\s*\)/, 'void g4_point_user_main()');
  const vHeader = `uniform vec2 uG4PointViewport;\nout vec2 g4_point_coord;\nfloat g4_point_size = 1.0;\n`;
  const vFooter = `\nvoid main() {\n  g4_point_size = 1.0;\n  g4_point_user_main();\n  vec2 g4_q[6];\n  g4_q[0] = vec2(-0.5, -0.5); g4_q[1] = vec2(0.5, -0.5); g4_q[2] = vec2(0.5, 0.5);\n  g4_q[3] = vec2(-0.5, -0.5); g4_q[4] = vec2(0.5, 0.5); g4_q[5] = vec2(-0.5, 0.5);\n  vec2 g4_c = g4_q[gl_VertexID % 6];\n  g4_point_coord = vec2(g4_c.x + 0.5, 0.5 - g4_c.y);\n  gl_Position.xy += g4_c * (g4_point_size * 2.0 / max(uG4PointViewport, vec2(1.0))) * gl_Position.w;\n}\n`;
  let f = fragmentGlsl.replace(/\bgl_PointCoord\b/g, 'g4_point_coord');
  const fHeader = `in vec2 g4_point_coord;\n`;
  // Insert after any leading `#version` or `precision` lines
  const insertAfterPreamble = (src, hdr) => {
    const m = src.match(/^(?:\s*(?:#version[^\n]*|precision\s+[^;]*;)\s*\n)*/);
    const idx = m ? m[0].length : 0;
    return src.slice(0, idx) + hdr + src.slice(idx);
  };
  return {
    vertexGlsl: insertAfterPreamble(v, vHeader) + vFooter,
    fragmentGlsl: insertAfterPreamble(f, fHeader),
  };
}

function itemSizeToGlsl(itemSize) {
  if (itemSize <= 1) return 'float';
  if (itemSize === 2) return 'vec2';
  if (itemSize === 3) return 'vec3';
  if (itemSize === 4) return 'vec4';
  if (itemSize === 9) return 'mat3';
  if (itemSize === 16) return 'mat4';
  return 'vec4';
}

function glslToVertexLayout(glslType) {
  switch (glslType) {
    case 'float': case 'f32': return { format: 'float32', components: 1, stride: 4 };
    case 'vec2': return { format: 'float32x2', components: 2, stride: 8 };
    case 'vec3': return { format: 'float32x3', components: 3, stride: 12 };
    case 'vec4': return { format: 'float32x4', components: 4, stride: 16 };
    default: return { format: 'float32x4', components: 4, stride: 16 };
  }
}

function normUboType(t) {
  if (t === 'f32') return 'float';
  if (t === 'i32') return 'int';
  if (t === 'u32') return 'uint';
  return t;
}

function wrapToAddressMode(w) {
  if (w === ClampToEdgeWrapping) return 'clamp-to-edge';
  if (w === MirroredRepeatWrapping) return 'mirror-repeat';
  return 'repeat';
}

function mapBlendFactor(f, fallback = 'one') {
  switch (f) {
    case ZeroFactor: return 'zero';
    case OneFactor: return 'one';
    case SrcColorFactor: return 'src';
    case OneMinusSrcColorFactor: return 'one-minus-src';
    case SrcAlphaFactor: return 'src-alpha';
    case OneMinusSrcAlphaFactor: return 'one-minus-src-alpha';
    case DstAlphaFactor: return 'dst-alpha';
    case OneMinusDstAlphaFactor: return 'one-minus-dst-alpha';
    case DstColorFactor: return 'dst';
    case OneMinusDstColorFactor: return 'one-minus-dst';
    case SrcAlphaSaturateFactor: return 'src-alpha-saturated';
    default: return fallback;
  }
}

function mapBlendOp(eq) {
  switch (eq) {
    case SubtractEquation: return 'subtract';
    case ReverseSubtractEquation: return 'reverse-subtract';
    case MinEquation: return 'min';
    case MaxEquation: return 'max';
    case AddEquation:
    default: return 'add';
  }
}

function mapBlendState(mat) {
  if (!mat || mat.blending === NoBlending) return undefined;
  if (mat.blending === CustomBlending) {
    const cOp = mapBlendOp(mat.blendEquation);
    const aOp = mapBlendOp(mat.blendEquationAlpha ?? mat.blendEquation);
    const cSrc = mapBlendFactor(mat.blendSrc, 'src-alpha');
    const cDst = mapBlendFactor(mat.blendDst, 'one-minus-src-alpha');
    const aSrc = mapBlendFactor(mat.blendSrcAlpha ?? mat.blendSrc, cSrc);
    const aDst = mapBlendFactor(mat.blendDstAlpha ?? mat.blendDst, cDst);
    return {
      color: (cOp === 'min' || cOp === 'max') ? { operation: cOp } : { srcFactor: cSrc, dstFactor: cDst, operation: cOp },
      alpha: (aOp === 'min' || aOp === 'max') ? { operation: aOp } : { srcFactor: aSrc, dstFactor: aDst, operation: aOp },
    };
  }
  if (mat.blending === AdditiveBlending) {
    return {
      color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    };
  }
  if (mat.blending === SubtractiveBlending) {
    return {
      color: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
    };
  }
  if (mat.blending === MultiplyBlending) {
    return {
      color: { srcFactor: 'zero', dstFactor: 'src', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'src-alpha', operation: 'add' },
    };
  }
  if (mat.transparent) {
    return {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
  }
  return undefined;
}

function mapCullMode(mat) {
  if (!mat || mat.side === DoubleSide) return 'none';
  if (mat.side === BackSide) return 'front';
  return 'back';
}

function mapShadowCullMode(mat) {
  // Three.js r187 PCFShadowMap default: _shadowSide flips FrontSide <-> BackSide (matches exact shadow caster edges!)
  const side = (mat?.shadowSide !== null && mat?.shadowSide !== undefined)
    ? mat.shadowSide
    : (mat?.side === DoubleSide ? DoubleSide : mat?.side === BackSide ? 0 : BackSide);
  if (side === DoubleSide) return 'none';
  if (side === BackSide) return 'front';
  return 'back';
}

function rtTextureGpuFormat(tex, device = null) {
  if (!tex) return 'rgba8unorm';
  if (tex.type === UnsignedInt101111Type) {
    return device?.features?.has?.('rg11b10ufloat-renderable') ? 'rg11b10ufloat' : 'rgba16float';
  }
  const isRed = tex.format === RedFormat;
  const isRG = tex.format === RGFormat;
  if (tex.type === FloatType) {
    const needsFilter = tex.magFilter !== NearestFilter || tex.minFilter !== NearestFilter;
    const canFilterF32 = Boolean(device?.features?.has?.('float32-filterable'));
    if (needsFilter && !canFilterF32) return isRed ? 'r16float' : isRG ? 'rg16float' : 'rgba16float';
    return isRed ? 'r32float' : isRG ? 'rg32float' : 'rgba32float';
  }
  if (tex.type === HalfFloatType) return isRed ? 'r16float' : isRG ? 'rg16float' : 'rgba16float';
  if (isRed) return 'r8unorm';
  if (isRG) return 'rg8unorm';
  return tex.colorSpace === SRGBColorSpace ? 'rgba8unorm-srgb' : 'rgba8unorm';
}

function bytesPerPixelForFormat(fmt) {
  if (fmt === 'rgba32float') return 16;
  if (fmt === 'rgba16float' || fmt === 'rg32float') return 8;
  if (fmt === 'r32float' || fmt === 'rg16float' || fmt === 'rg11b10ufloat') return 4;
  if (fmt === 'r16float' || fmt === 'rg8unorm') return 2;
  if (fmt === 'r8unorm') return 1;
  return 4;
}

function compressedTexGpuFormat(tex) {
  const srgb = tex.colorSpace === SRGBColorSpace;
  switch (tex.format) {
    case RED_GREEN_RGTC2_Format: return { format: 'bc5-rg-unorm', blockBytes: 16 };
    case RGB_BPTC_UNSIGNED_Format: return { format: 'bc6h-rgb-ufloat', blockBytes: 16 };
    case RGBA_BPTC_Format: return { format: srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm', blockBytes: 16 };
    case RED_RGTC1_Format: return { format: 'bc4-r-unorm', blockBytes: 8 };
    case RGB_S3TC_DXT1_Format:
    case RGBA_S3TC_DXT1_Format: return { format: srgb ? 'bc1-rgba-unorm-srgb' : 'bc1-rgba-unorm', blockBytes: 8 };
    case RGBA_S3TC_DXT5_Format: return { format: srgb ? 'bc3-rgba-unorm-srgb' : 'bc3-rgba-unorm', blockBytes: 16 };
    default: return null;
  }
}

function hashString(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h.toString(36);
}

const NOOP_WGSL = `
@vertex fn vs_noop() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
@fragment fn fs_noop() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
`;

const MIP_COMPUTE_WGSL = /* wgsl */`
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dst1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var dst2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var dst3: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var dst4: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> mipInfo: vec4<u32>; // x=count(1..4), y=dst1W, z=dst1H

var<workgroup> shA: array<vec4<f32>, 64>;
var<workgroup> shB: array<vec4<f32>, 16>;

@compute @workgroup_size(8, 8, 1)
fn cs_mip(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
  let lx = lid.x;
  let ly = lid.y;
  let gx = wg.x * 8u + lx;
  let gy = wg.y * 8u + ly;
  let d1Size = vec2<u32>(mipInfo.y, mipInfo.z);
  let srcSize = max(d1Size * 2u, vec2<u32>(1u));
  let bx = gx * 2u;
  let by = gy * 2u;
  let maxS = srcSize - vec2<u32>(1u);
  let t00 = textureLoad(srcTex, min(vec2<u32>(bx, by), maxS), 0);
  let t10 = textureLoad(srcTex, min(vec2<u32>(bx + 1u, by), maxS), 0);
  let t01 = textureLoad(srcTex, min(vec2<u32>(bx, by + 1u), maxS), 0);
  let t11 = textureLoad(srcTex, min(vec2<u32>(bx + 1u, by + 1u), maxS), 0);
  let v1 = 0.25 * (t00 + t10 + t01 + t11);
  if (gx < d1Size.x && gy < d1Size.y) {
    textureStore(dst1, vec2<u32>(gx, gy), v1);
  }
  shA[ly * 8u + lx] = v1;
  workgroupBarrier();
  if (mipInfo.x < 2u) { return; }
  if (lx < 4u && ly < 4u) {
    let i0 = (ly * 2u) * 8u + (lx * 2u);
    let v2 = 0.25 * (shA[i0] + shA[i0 + 1u] + shA[i0 + 8u] + shA[i0 + 9u]);
    let d2Size = max(d1Size >> vec2<u32>(1u), vec2<u32>(1u));
    let ox = wg.x * 4u + lx;
    let oy = wg.y * 4u + ly;
    if (ox < d2Size.x && oy < d2Size.y) { textureStore(dst2, vec2<u32>(ox, oy), v2); }
    shB[ly * 4u + lx] = v2;
  }
  workgroupBarrier();
  if (mipInfo.x < 3u) { return; }
  if (lx < 2u && ly < 2u) {
    let i0 = (ly * 2u) * 4u + (lx * 2u);
    let v3 = 0.25 * (shB[i0] + shB[i0 + 1u] + shB[i0 + 4u] + shB[i0 + 5u]);
    let d3Size = max(d1Size >> vec2<u32>(2u), vec2<u32>(1u));
    let ox = wg.x * 2u + lx;
    let oy = wg.y * 2u + ly;
    if (ox < d3Size.x && oy < d3Size.y) { textureStore(dst3, vec2<u32>(ox, oy), v3); }
    shA[ly * 8u + lx] = v3;
  }
  workgroupBarrier();
  if (mipInfo.x < 4u) { return; }
  if (lx == 0u && ly == 0u) {
    let v4 = 0.25 * (shA[0] + shA[1] + shA[8] + shA[9]);
    let d4Size = max(d1Size >> vec2<u32>(3u), vec2<u32>(1u));
    if (wg.x < d4Size.x && wg.y < d4Size.y) { textureStore(dst4, vec2<u32>(wg.x, wg.y), v4); }
  }
}
`;

const MIP_COMPUTE_NPOT_WGSL = /* wgsl */`
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSamp: sampler;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> mipInfo: vec4<u32>; // x=dstW, y=dstH

@compute @workgroup_size(8, 8, 1)
fn cs_mip_npot(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mipInfo.x || gid.y >= mipInfo.y) { return; }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(mipInfo.x), f32(mipInfo.y));
  textureStore(dstTex, gid.xy, textureSampleLevel(srcTex, srcSamp, uv, 0.0));
}
`;

const MIP_BLIT_WGSL = `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSamp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_mip(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return VsOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}
@fragment fn fs_mip(inF: VsOut) -> @location(0) vec4<f32> {
  return textureSample(srcTex, srcSamp, inF.uv);
}
`;

const DEPTH_RESOLVE_MSAA_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcDepth: texture_depth_multisampled_2d;
@vertex fn vs_dr(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
@fragment fn fs_dr(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
  let xy = vec2<i32>(pos.xy);
  return textureLoad(srcDepth, xy, 0);
}
`;

export const SYNC_READBACK_BLIT_WGSL = /* wgsl */ `
struct SyncReadParams {
  originX: u32,
  originY: u32,
  rtHeight: u32,
  flags: u32,
};
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: SyncReadParams;

@vertex fn vs_srb(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn linToSrgbCh(c: f32) -> f32 {
  let x = clamp(c, 0.0, 1.0);
  return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308);
}

@fragment fn fs_srb(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = textureDimensions(srcTex, 0);
  let gx = u32(pos.x);
  let gy = u32(pos.y);
  let maxX = max(dims.x, 1u) - 1u;
  let maxY = max(dims.y, 1u) - 1u;
  let sx = min(params.originX + gx, maxX);
  let isGlFlipY = (params.flags & 4u) != 0u;
  let rtMaxY = max(params.rtHeight, 1u) - 1u;
  let sy = select(
    min(rtMaxY - min(params.originY + gy, rtMaxY), maxY),
    min(params.originY + gy, maxY),
    isGlFlipY
  );
  let texel = textureLoad(srcTex, vec2<i32>(i32(sx), i32(sy)), 0);
  if ((params.flags & 1u) != 0u) {
    let a = clamp(texel.a, 0.0, 1.0);
    return vec4<f32>(a, a, a, 1.0);
  }
  var rgb = clamp(texel.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  if ((params.flags & 2u) != 0u) {
    rgb = vec3<f32>(linToSrgbCh(rgb.r), linToSrgbCh(rgb.g), linToSrgbCh(rgb.b));
  }
  return vec4<f32>(rgb, 1.0);
}
`;

const PMREM_COPY_FLIP_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSamp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_pmrem(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return VsOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}
@fragment fn fs_copy_flip(inF: VsOut) -> @location(0) vec4<f32> {
  return textureSampleLevel(srcTex, srcSamp, vec2<f32>(1.0 - inF.uv.x, inF.uv.y), 0.0);
}
`;

const PMREM_GGX_WGSL = /* wgsl */ `
struct PmremParams { face: u32, sampleCount: u32, roughness: f32, lodParam: f32 };
@group(0) @binding(0) var srcCube: texture_cube<f32>;
@group(0) @binding(1) var srcSamp: sampler;
@group(0) @binding(2) var<uniform> p: PmremParams;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_pmrem(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return VsOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}
fn cubeDir(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let s = uv.x * 2.0 - 1.0;
  let t = uv.y * 2.0 - 1.0;
  switch (face) {
    case 0u: { return normalize(vec3<f32>( 1.0, -t, -s)); }
    case 1u: { return normalize(vec3<f32>(-1.0, -t,  s)); }
    case 2u: { return normalize(vec3<f32>( s,  1.0,  t)); }
    case 3u: { return normalize(vec3<f32>( s, -1.0, -t)); }
    case 4u: { return normalize(vec3<f32>( s, -t,  1.0)); }
    default: { return normalize(vec3<f32>(-s, -t, -1.0)); }
  }
}
@fragment fn fs_ggx_fis(inF: VsOut) -> @location(0) vec4<f32> {
  let N = cubeDir(p.face, inF.uv);
  if (p.roughness < 0.001) {
    return vec4<f32>(textureSampleLevel(srcCube, srcSamp, N, 0.0).rgb, 1.0);
  }
  let alpha = p.roughness * p.roughness;
  let alpha2 = alpha * alpha;
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(N.z) < 0.999);
  let T = normalize(cross(up, N));
  let B = cross(N, T);
  let invN = 1.0 / f32(max(p.sampleCount, 1u));
  var acc = vec3<f32>(0.0);
  var totalW = 0.0;
  for (var i: u32 = 0u; i < p.sampleCount; i = i + 1u) {
    let xiX = f32(i) * invN;
    let xiY = f32(reverseBits(i)) * 2.3283064365386963e-10;
    let oneMinusX = 1.0 - xiX;
    let invQ = 1.0 / (oneMinusX + alpha2 * xiX);
    let ndl = (oneMinusX - alpha2 * xiX) * invQ;
    if (ndl > 0.0) {
      let phi = xiY * 6.283185307179586;
      let sinTheta = alpha * 2.0 * sqrt(max(xiX * oneMinusX, 0.0)) * invQ;
      let L = N * ndl + (T * cos(phi) + B * sin(phi)) * sinTheta;
      let d = alpha2 * invQ;
      let lod = max(log2(max(d, 1e-12)) + p.lodParam, 0.0);
      acc += textureSampleLevel(srcCube, srcSamp, L, lod).rgb * ndl;
      totalW += ndl;
    }
  }
  return vec4<f32>(acc / max(totalW, 1e-6), 1.0);
}
@fragment fn fs_ggx_integrate(inF: VsOut) -> @location(0) vec4<f32> {
  let N = cubeDir(p.face, inF.uv);
  let alpha = p.roughness * p.roughness;
  let alpha2 = alpha * alpha;
  let srcSize = max(p.sampleCount, 1u);
  let texelSize = 2.0 / f32(srcSize);
  var acc = vec3<f32>(0.0);
  var totalW = 0.0;
  for (var face: u32 = 0u; face < 3u; face = face + 1u) {
    for (var y: u32 = 0u; y < srcSize; y = y + 1u) {
      for (var x: u32 = 0u; x < srcSize; x = x + 1u) {
        let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) * texelSize - vec2<f32>(1.0);
        var texelDir = vec3<f32>(uv.x, uv.y, 1.0);
        if (face == 0u) { texelDir = vec3<f32>(1.0, uv.x, uv.y); }
        else if (face == 1u) { texelDir = vec3<f32>(uv.x, 1.0, uv.y); }
        let invDist = inverseSqrt(dot(uv, uv) + 1.0);
        var ndl = dot(N, texelDir);
        if (ndl < 0.0) { texelDir = -texelDir; }
        ndl = abs(ndl) * invDist;
        let d = alpha2 + 1.0 + (alpha2 - 1.0) * ndl;
        let w = (ndl * invDist * invDist * invDist) / max(d * d, 1e-12);
        acc += textureSampleLevel(srcCube, srcSamp, texelDir, p.lodParam).rgb * w;
        totalW += w;
      }
    }
  }
  return vec4<f32>(acc / max(totalW, 1e-6), 1.0);
}
`;

const _shadowSlice0 = { isShadowSlice: true, slice: 0 };
const _shadowSlice1 = { isShadowSlice: true, slice: 1 };
const _glShadowProj = new Matrix4();
let _nextShadowTexId = 1;
const _shadowTexIds = new WeakMap();
function getShadowTexId(tex) {
  if (!tex) return 0;
  let id = _shadowTexIds.get(tex);
  if (!id) { id = _nextShadowTexId++; _shadowTexIds.set(tex, id); }
  return id;
}

export class CustomShaderManager {
  constructor(device, g4Renderer) {
    this.device = device;
    this.g4Renderer = g4Renderer;
    this.disposed = false;

    this._wasmReady = loadGlslBridge().then(() => true).catch(() => false);
    this._pendingCompiles = new Set();

    // Shared empty bind group for @group(0) & @group(1) when custom WGSL binds @group(2)
    this.emptyBgl = device.createBindGroupLayout({ entries: [] });
    this.emptyBg = device.createBindGroup({ layout: this.emptyBgl, entries: [] });

    // Default 1x1 white fallback textures (2d, cube, 3d, 2d-array) & samplers
    const whitePx = new Uint8Array([255, 255, 255, 255]);
    this._fallback2d = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: this._fallback2d }, whitePx, { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    this._fallbackCube = device.createTexture({ size: [1, 1, 6], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const white6 = new Uint8Array(24).fill(255);
    device.queue.writeTexture({ texture: this._fallbackCube }, white6, { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 6]);
    this._fallback3d = device.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: this._fallback3d }, whitePx, { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    this._fallbackDepth = device.createTexture({ size: [1, 1, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });

    this._fallbackViews = {
      '2d': this._fallback2d.createView({ dimension: '2d' }),
      '2d-array': this._fallback2d.createView({ dimension: '2d-array' }),
      cube: this._fallbackCube.createView({ dimension: 'cube' }),
      '3d': this._fallback3d.createView({ dimension: '3d' }),
      depth: this._fallbackDepth.createView({ dimension: '2d' }),
    };
    this._samplerLinear = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
    this._samplerClampLinear = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this._samplerNearest = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this._samplerCmp = device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });
    this._samplerCmpGE = device.createSampler({ compare: 'greater-equal', magFilter: 'linear', minFilter: 'linear' });
    this._samplerCache = new Map();
    this._depthResolveBgl = null;
    this._depthResolvePipe = null;
    this._overrideSunReversed = false;
    this._overrideSunThreeMat = null;
    this._overrideSunNormalBias = 0.0;

    this._compiledCache = new Map(); // cacheKey -> Promise<CompiledEntry> | CompiledEntry
    this._specCache = new Map(); // fastSpecKey -> { compiledOrProm, shaderUniforms } (avoids 900x JSON.stringify/frame!)
    this._geomCache = new Map(); // `${geom.id}:${vLayoutSig}` -> { vertexBufs, indexBuf, indexVer, indexCount }
    this._attrBufCache = new WeakMap(); // BufferAttribute -> Map<components, { verNum, vCount, buf }> (deduplicates shared strip geometry!)
    this._idxBufCache = new WeakMap(); // index BufferAttribute -> { verNum, count, buf, format }
    this._ownedAttrBufs = new Set();
    this._sharedZeroVBuf = null;
    this._sharedZeroCap = 0;
    this._sharedWhiteVBuf = null;
    this._sharedWhiteCap = 0;
    this._frameEncoder = null;
    this._frameFlushQueued = false;
    this._trackTimestamp = false;
    this._tsQuerySet = null;
    this._tsResolveBuf = null;
    this._tsReadBuf = null;
    this._tsMapping = false;
    this._tsHasPending = false;
    this._frameTsBeginWritten = false;
    this._frameTsEndWritten = false;
    this._lastGpuMs = 0;
    this._resolvedObcCache = new WeakMap(); // mat -> { ver, resolved } (invoke onBeforeCompile ONCE per material!)
    this._objectDraws = new Map(); // objKey -> ObjectDrawState
    this._textureCache = new Map(); // tex.id -> { version, texture, view, sampler, owned }
    this._rtCache = new Map(); // rt.id -> { width, height, colorTextures, colorViews, depthTexture, depthView }

    this._opaqueFrameQueue = [];
    this._transparentFrameQueue = [];
    this._shadowFrameQueue = [];
    this._opaquePassRegistered = false;
    this._transPassRegistered = false;
    this._shadowPassRegistered = false;
    this._registeredMsaa = 0;
    this._syncBakeCtx = null;
    this._syncReadGpuCanvas = null;
    this._syncReadGpuCtx = null;
    this._syncRead2dCanvas = null;
    this._syncRead2dCtx = null;
    this._syncReadFmt = null;
    this._syncReadBgl = null;
    this._syncReadPipe = null;
    this._syncReadUbo = null;
    this._mipBgl = null;
    this._mipMod = null;
    this._mipSamp = null;
    this._mipPipes = new Map();
    this._mipCsPipe = null;
    this._mipCsBgl = null;
    this._mipCsDummy = null;
    this._mipCsDummyView = null;
    this._mipCsUbos = new Map();
    this._mipCsNpotPipe = null;
    this._mipCsNpotBgl = null;
    this._mipCsNpotUbos = new Map();
    this._pmremCopyMod = null;
    this._pmremCopyPipes = new Map();
    this._pmremGgxBgl = null;
    this._pmremGgxMod = null;
    this._pmremGgxPipes = new Map();
    this._pmremIntPipes = new Map();
    this._pmremUboBuf = null;
    this._lastShadowCastSig = '';
    this._frameShadowCastSig = '';
    this._nextCid = 1;
    this._uboAlign = Math.max(256, device.limits?.minUniformBufferOffsetAlignment || 256);
    this._uboRingCap = 2 * 1024 * 1024; // 2 MiB shared dynamic UBO ring (8,192 x 256B draws/frame in 1 writeBuffer!)
    this._uboRingBuf = device.createBuffer({ label: 'g4-bridge-ubo-ring', size: this._uboRingCap, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._uboRingBytes = new Uint8Array(this._uboRingCap);
    this._uboRingDv = new DataView(this._uboRingBytes.buffer);
    this._uboRingF32 = new Float32Array(this._uboRingBytes.buffer);
    this._uboRingU32 = new Uint32Array(this._uboRingBytes.buffer);
    this._uboRingI32 = new Int32Array(this._uboRingBytes.buffer);
    this._uboRingCursor = 0;
    this._uboUploadedEnd = 0;
    this._uboRingGen = 1;
    this._sharedFallbackGen = 1;
    this._retiredRingBufs = [];
    this._pendingRetireAfterSubmit = [];
    this._pendingClearRecs = new Set();
    this._readbackPool = new Map();
    this._overrideSunTex = null;
    this._overrideSunView = null;
    this._overrideSunSize = 0;
    this._overrideSunMat = null;
    this._overrideSunBias = 0.0006;
  }

  /**
   * Safely retire a GPU buffer/texture AFTER submitted GPU work completes (never destroys mid-frame
   * while an open or in-flight CommandBuffer may still reference the resource!).
   */
  _retireGpuResource(res, immediate = false) {
    if (!res || typeof res.destroy !== 'function') return;
    if (immediate || this.disposed) {
      try { res.destroy(); } catch {}
      return;
    }
    if (this._frameEncoder) {
      this._pendingRetireAfterSubmit.push(res);
      return;
    }
    const q = this.device?.queue;
    if (q && typeof q.onSubmittedWorkDone === 'function') {
      try {
        const done = q.onSubmittedWorkDone();
        if (done && typeof done.then === 'function') {
          done.then(() => { try { res.destroy(); } catch {} }, () => { try { res.destroy(); } catch {} });
          return;
        }
      } catch {
        /* fall through */
      }
    }
    try { res.destroy(); } catch {}
  }

  _allocUboSlice(stride) {
    const offset = this._uboRingCursor;
    const end = offset + stride;
    if (end > this._uboRingCap) {
      // Flush any batched offscreen passes referencing the current ring buffer BEFORE growing it!
      if (this._frameEncoder) this._flushFrameEncoder(false);
      let nextCap = this._uboRingCap * 2;
      while (nextCap < end) nextCap *= 2;
      this._retiredRingBufs.push(this._uboRingBuf);
      this._uboRingCap = nextCap;
      this._uboRingBuf = this.device.createBuffer({ label: 'g4-bridge-ubo-ring', size: nextCap, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const nextBytes = new Uint8Array(nextCap);
      nextBytes.set(this._uboRingBytes.subarray(0, this._uboRingCursor));
      this._uboRingBytes = nextBytes;
      this._uboRingDv = new DataView(nextBytes.buffer);
      this._uboRingF32 = new Float32Array(nextBytes.buffer);
      this._uboRingU32 = new Uint32Array(nextBytes.buffer);
      this._uboRingI32 = new Int32Array(nextBytes.buffer);
      this._uboUploadedEnd = 0;
      this._uboRingGen++;
    }
    this._uboRingCursor = end;
    return offset;
  }

  setTrackTimestamp(enabled) {
    const canTs = Boolean(enabled && this.device?.features?.has?.('timestamp-query') && typeof this.device?.createQuerySet === 'function');
    this._trackTimestamp = canTs;
    if (canTs && !this._tsQuerySet) {
      this._tsQuerySet = this.device.createQuerySet({ type: 'timestamp', count: 2 });
      this._tsResolveBuf = this.device.createBuffer({
        label: 'g4-bridge-ts-resolve',
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this._tsReadBuf = this.device.createBuffer({
        label: 'g4-bridge-ts-readback',
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
    return canTs;
  }

  hasTimestampResults() {
    return Boolean(this._trackTimestamp && this._tsQuerySet);
  }

  async resolveTimestampMs() {
    if (this.disposed || !this._trackTimestamp || !this._tsReadBuf) return this._lastGpuMs;
    if (!this._tsHasPending || this._tsMapping) return this._lastGpuMs;
    this._tsMapping = true;
    this._tsHasPending = false;
    try {
      await this._tsReadBuf.mapAsync(GPUMapMode.READ);
      if (!this.disposed) {
        const range = new BigUint64Array(this._tsReadBuf.getMappedRange());
        const t0 = range[0], t1 = range[1];
        if (t1 >= t0) {
          const dt = Number(t1 - t0) * 1e-6;
          if (Number.isFinite(dt) && dt >= 0 && dt < 5000) this._lastGpuMs = dt;
        }
      }
      try { this._tsReadBuf.unmap(); } catch {}
    } catch {
      // Ignore map abort on device loss / dispose
    } finally {
      this._tsMapping = false;
    }
    return this._lastGpuMs;
  }

  _flushFrameEncoder(resetUbo = false) {
    if (this._pendingClearRecs.size > 0) {
      const enc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
      for (const rec of this._pendingClearRecs) {
        if (rec.pendingClear) this._flushPendingClear(rec, enc);
      }
      this._pendingClearRecs.clear();
    }
    if (this._frameEncoder) {
      this._flushUboRing();
      const enc = this._frameEncoder;
      this._frameEncoder = null;
      this._frameFlushQueued = false;
      if (this._frameTsBeginWritten && this._frameTsEndWritten && this._tsQuerySet && !this._tsMapping) {
        enc.resolveQuerySet(this._tsQuerySet, 0, 2, this._tsResolveBuf, 0);
        enc.copyBufferToBuffer(this._tsResolveBuf, 0, this._tsReadBuf, 0, 16);
        this._tsHasPending = true;
      }
      this._frameTsBeginWritten = false;
      this._frameTsEndWritten = false;
      this.device.queue.submit([enc.finish()]);
      if (this._pendingRetireAfterSubmit.length > 0) {
        const toRetire = this._pendingRetireAfterSubmit.splice(0);
        for (const r of toRetire) this._retireGpuResource(r);
      }
    }
    if (resetUbo) {
      this._uboRingCursor = 0;
      this._uboUploadedEnd = 0;
      if (this._retiredRingBufs.length > 0) {
        const retired = this._retiredRingBufs.splice(0);
        for (const b of retired) this._retireGpuResource(b);
      }
    }
  }

  _ensureSharedFallbackVBuf(byteSize, isWhite) {
    const need = Math.max(16, (byteSize + 3) & ~3);
    if (isWhite) {
      if (!this._sharedWhiteVBuf || this._sharedWhiteCap < need) {
        if (this._sharedWhiteVBuf) this._retiredRingBufs.push(this._sharedWhiteVBuf);
        this._sharedWhiteCap = need;
        this._sharedWhiteVBuf = this.device.createBuffer({ label: 'g4-bridge-shared-white-vbuf', size: need, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        const f = new Float32Array(need >> 2);
        f.fill(1);
        this.device.queue.writeBuffer(this._sharedWhiteVBuf, 0, f);
        this._sharedFallbackGen++;
      }
      return this._sharedWhiteVBuf;
    }
    if (!this._sharedZeroVBuf || this._sharedZeroCap < need) {
      if (this._sharedZeroVBuf) this._retiredRingBufs.push(this._sharedZeroVBuf);
      this._sharedZeroCap = need;
      // WebGPU spec guarantees zero-initialized buffers -> ZERO CPU array alloc & ZERO writeBuffer upload!
      this._sharedZeroVBuf = this.device.createBuffer({ label: 'g4-bridge-shared-zero-vbuf', size: need, usage: GPUBufferUsage.VERTEX });
      this._sharedFallbackGen++;
    }
    return this._sharedZeroVBuf;
  }

  _flushUboRing() {
    if (this._uboRingCursor > this._uboUploadedEnd) {
      const start = this._uboUploadedEnd;
      const len = this._uboRingCursor - start;
      this.device.queue.writeBuffer(this._uboRingBuf, start, this._uboRingBytes, start, len);
      this._uboUploadedEnd = this._uboRingCursor;
    }
  }

  whenIdle() {
    return Promise.all([this._wasmReady, ...this._pendingCompiles]);
  }

  _ensureGelatinPasses(needTransparent = false, needShadow = false) {
    if (this.disposed || !this.g4Renderer?.initialized) return;
    const msaa = this.g4Renderer._settings?.msaa ?? 1;
    if (this._registeredMsaa !== msaa) {
      this._opaquePassRegistered = false;
      this._transPassRegistered = false;
      this._shadowPassRegistered = false;
      this._registeredMsaa = msaa;
    }

    // Register opaque pass with directFragmentEntry so Gelatin stays on Direct-to-Swapchain Fast Path when possible!
    if (!this._opaquePassRegistered) {
      this.g4Renderer.addRenderPass({
        id: '__three_bridge_custom_opaque__',
        wgsl: NOOP_WGSL,
        vertexEntry: 'vs_noop',
        fragmentEntry: 'fs_noop',
        directFragmentEntry: 'fs_noop',
        stage: 'postOpaque',
        depthWrite: true,
        draw: (pass) => {
          const fmt = this.g4Renderer._currentSwapView ? this.g4Renderer.swapFormat : 'rgba16float';
          this._executeQueue(pass, this._opaqueFrameQueue, fmt, this.g4Renderer._settings?.msaa ?? 1);
        },
      });
      this._opaquePassRegistered = true;
    }

    // Only register transparent pass (which requests HDR path) when a transparent custom material actually exists!
    // depthWrite: true keeps Gelatin's depth attachment writable so fullscreen OIT resolve passes can write gl_FragDepth!
    if (needTransparent && !this._transPassRegistered) {
      this.g4Renderer.addRenderPass({
        id: '__three_bridge_custom_transparent__',
        wgsl: NOOP_WGSL,
        vertexEntry: 'vs_noop',
        fragmentEntry: 'fs_noop',
        stage: 'transparent',
        depthWrite: true,
        draw: (pass) => this._executeQueue(pass, this._transparentFrameQueue, 'rgba16float', 1),
      });
      this._transPassRegistered = true;
    }

    // Only register custom shadow pass when custom-shader shadow casters exist!
    if (needShadow && !this._shadowPassRegistered) {
      this.g4Renderer.addShadowPass({
        id: '__three_bridge_custom_shadow__',
        wgsl: NOOP_WGSL,
        vertexEntry: 'vs_noop',
        draw: (pass, ctx) => this._executeShadowQueue(pass, ctx, this._shadowFrameQueue),
      });
      this._shadowPassRegistered = true;
      this.g4Renderer._sunShadowInvalid = true;
    }
  }

  beginFrame(camera = null, sceneLightInfo = null, renderer = null) {
    if (this._frameEncoder) this._flushFrameEncoder(false);
    if (this._retiredRingBufs.length > 0) {
      const retired = this._retiredRingBufs.splice(0);
      for (const b of retired) this._retireGpuResource(b);
    }
    this._opaqueFrameQueue.length = 0;
    this._transparentFrameQueue.length = 0;
    // Preserve cached shadow casters when Three.js shadowMap.autoUpdate === false (e.g. ProcThreeTree foliage-pass)
    const keepShadows = Boolean(renderer?.shadowMap && renderer.shadowMap.autoUpdate === false && !renderer.shadowMap.needsUpdate && this._shadowFrameQueue.length > 0);
    if (!keepShadows) {
      this._shadowFrameQueue.length = 0;
      this._frameShadowCastSig = '';
    }
    this._uboRingCursor = 0;
    this._uboUploadedEnd = 0;
    this._frameRenderer = renderer;
    this.prepareCameraLights(camera, sceneLightInfo);
  }

  /** Precompute view-space light directions & camera position once per render pass (main or offscreen RT). */
  prepareCameraLights(camera, sceneLightInfo) {
    this._frameCamera = camera;
    this._frameLightInfo = sceneLightInfo;
    if (camera?.matrixWorld) _camPos.setFromMatrixPosition(camera.matrixWorld);
    else _camPos.set(0, 0, 0);
    if (sceneLightInfo && camera?.matrixWorldInverse) {
      const sd = sceneLightInfo.sunDir ?? [0.4, 0.8, 0.4];
      _sunViewDir.set(sd[0], sd[1], sd[2]).transformDirection(camera.matrixWorldInverse).normalize();
      const sc = sceneLightInfo.sunColor ?? [1, 1, 1];
      const si = sceneLightInfo.sunIntensity ?? 0;
      _sunColorTmp[0] = sc[0] * si;
      _sunColorTmp[1] = sc[1] * si;
      _sunColorTmp[2] = sc[2] * si;
      const rd = sceneLightInfo.rimDir ?? [0, 1, 0];
      _rimViewDir.set(rd[0], rd[1], rd[2]).transformDirection(camera.matrixWorldInverse).normalize();
      const rc = sceneLightInfo.rimColor ?? [0, 0, 0];
      _rimColorTmp[0] = rc[0]; _rimColorTmp[1] = rc[1]; _rimColorTmp[2] = rc[2];
      _hemiViewDir.set(0, 1, 0).transformDirection(camera.matrixWorldInverse).normalize();
      const hs = sceneLightInfo.hemiSkyColor ?? [0, 0, 0];
      const hg = sceneLightInfo.hemiGroundColor ?? [0, 0, 0];
      _hemiSkyTmp[0] = hs[0]; _hemiSkyTmp[1] = hs[1]; _hemiSkyTmp[2] = hs[2];
      _hemiGndTmp[0] = hg[0]; _hemiGndTmp[1] = hg[1]; _hemiGndTmp[2] = hg[2];
    }
  }

  /** Inspect geometry & material to build a deterministic compile request for crates/gelatin-glsl-bridge. */
  _buildCompileSpec(obj, geom, mat, renderer, sceneLightInfo, isDepthPass = false, isOffscreenRt = false, flipY = isOffscreenRt) {
    const customAttributes = [];
    const instancedAttributes = [];
    const defines = { ...(mat.defines ?? {}) };
    if (obj.isInstancedMesh) {
      defines.USE_INSTANCING = 1;
      if (!instancedAttributes.some((a) => a.name === 'instanceMatrix')) {
        instancedAttributes.push({ name: 'instanceMatrix', glslType: 'mat4', divisor: 1 });
      }
      if (obj.instanceColor) {
        defines.USE_INSTANCING_COLOR = 1;
        if (!instancedAttributes.some((a) => a.name === 'instanceColor')) {
          instancedAttributes.push({ name: 'instanceColor', glslType: 'vec3', divisor: 1 });
        }
      }
    }
    if (obj.isSkinnedMesh && obj.skeleton) {
      defines.USE_SKINNING = 1;
    }
    if (geom.attributes?.color) defines.USE_COLOR = 1;
    if (mat.side === DoubleSide) defines.DOUBLE_SIDED = 1;
    if (mat.map) defines.USE_MAP = 1;
    if (mat.alphaMap) defines.USE_ALPHAMAP = 1;
    if (mat.alphaTest > 0) defines.USE_ALPHATEST = 1;
    if (mat.normalMap) defines.USE_NORMALMAP = 1;
    if (mat.roughnessMap) defines.USE_ROUGHNESSMAP = 1;
    if (mat.metalnessMap) defines.USE_METALNESSMAP = 1;
    if (mat.aoMap) defines.USE_AOMAP = 1;
    if (mat.emissiveMap) defines.USE_EMISSIVEMAP = 1;
    if (mat.map || mat.alphaMap || mat.normalMap || mat.roughnessMap || mat.metalnessMap || mat.aoMap || mat.emissiveMap) {
      defines.USE_UV = 1;
    }
    if (mat.fog !== false && sceneLightInfo?.fogType) {
      defines.USE_FOG = 1;
      if (sceneLightInfo.fogType === 'exp2') defines.FOG_EXP2 = 1;
    }
    if (sceneLightInfo?.hasSun) defines.NUM_DIR_LIGHTS = 1;
    if (isDepthPass) {
      defines.G4_DEPTH_ONLY = 1;
    } else if (!mat.isShaderMaterial && !mat.isRawShaderMaterial && obj.receiveShadow && renderer?.shadowMap?.enabled && sceneLightInfo?.hasSun) {
      defines.USE_SHADOWMAP = 1;
      defines.NUM_DIR_LIGHT_SHADOWS = 1;
      if (sceneLightInfo?.sunLight?.shadow?.normalBias) defines.USE_SHADOW_NORMAL_BIAS = 1;
    }
    const envTex = mat.envMap ?? sceneLightInfo?.scene?.environment ?? null;
    if (!isDepthPass && !mat.isShaderMaterial && !mat.isRawShaderMaterial && envTex?.isTexture && envTex.viewDimension === 'cube') {
      defines.USE_ENVMAP = 1;
    }
    if (!mat.isShaderMaterial && !mat.isRawShaderMaterial && !isOffscreenRt && renderer?.toneMapping === NoToneMapping) {
      defines.USE_SRGB_OUTPUT = 1;
    }
    if (!mat.isShaderMaterial && !mat.isRawShaderMaterial && !isOffscreenRt && mat.transparent && renderer?.toneMapping === NeutralToneMapping && !renderer?._nativePostFx?.unrealBloomPass) {
      defines.USE_NEUTRAL_TONEMAP = 1;
    }
    if (mat.isShaderMaterial && !isOffscreenRt && renderer?.toneMapping === NoToneMapping) {
      defines.USE_SRGB_OUTPUT = 1;
    }

    let vertexGlsl, fragmentGlsl, shaderUniforms;
    const isRaw = Boolean(mat.isRawShaderMaterial);
    if (isDepthPass && !mat.isMeshDepthMaterial && !mat.isShaderMaterial && !isRaw) {
      vertexGlsl = ShaderChunk.depth_vert;
      fragmentGlsl = ShaderChunk.depth_frag;
      shaderUniforms = null;
    } else if (mat.isShaderMaterial || isRaw) {
      vertexGlsl = mat.vertexShader ?? '';
      fragmentGlsl = mat.fragmentShader ?? '';
      shaderUniforms = mat.uniforms ?? {};
    } else {
      let cached = this._resolvedObcCache.get(mat);
      if (!cached || cached.ver !== mat.version) {
        cached = { ver: mat.version, resolved: resolveOnBeforeCompileRaw(mat, renderer) };
        this._resolvedObcCache.set(mat, cached);
      }
      const resolved = cached.resolved;
      vertexGlsl = resolved.vertexShader;
      fragmentGlsl = resolved.fragmentShader;
      shaderUniforms = resolved.uniforms;
      Object.assign(defines, resolved.defines ?? {});
    }

    const isPointQuad = Boolean(obj.isPoints && /\b(?:gl_PointSize|gl_PointCoord)\b/.test(vertexGlsl + fragmentGlsl));
    if (isPointQuad) {
      const rw = rewritePointsToQuads(vertexGlsl, fragmentGlsl);
      vertexGlsl = rw.vertexGlsl;
      fragmentGlsl = rw.fragmentGlsl;
      // Pull EVERY point attribute as an instanced attribute (divisor=1) over the 6-vertex quad!
      for (const [name, attr] of Object.entries(geom.attributes ?? {})) {
        if (!attr) continue;
        if (!instancedAttributes.some((a) => a.name === name)) {
          instancedAttributes.push({ name, glslType: itemSizeToGlsl(attr.itemSize), divisor: 1 });
        }
      }
    } else {
      for (const [name, attr] of Object.entries(geom.attributes ?? {})) {
        if (!attr) continue;
        if (attr.isInstancedBufferAttribute) {
          instancedAttributes.push({ name, glslType: itemSizeToGlsl(attr.itemSize), divisor: attr.meshPerAttribute || 1 });
        } else if (!STANDARD_ATTR_NAMES.has(name)) {
          customAttributes.push({ name, glslType: itemSizeToGlsl(attr.itemSize) });
        }
      }
    }

    const glslVersion = (mat.glslVersion === GLSL3 || /^\s*#version\s+300\s+es/m.test(vertexGlsl) || /^\s*#version\s+300\s+es/m.test(fragmentGlsl))
      ? '300 es'
      : '100';

    const nonFilteringTextures = [];
    if (defines.USE_SKINNING) nonFilteringTextures.push('boneTexture');
    for (const [k, u] of Object.entries(shaderUniforms ?? {})) {
      const t = u?.value;
      if (t?.isTexture && (t.isDepthTexture || (t.type === FloatType && t.magFilter === NearestFilter && t.minFilter === NearestFilter))) {
        if (!nonFilteringTextures.includes(k)) nonFilteringTextures.push(k);
      }
    }

    const useForwardZ = isDepthPass || isOffscreenRt;
    const isSwapRaw = !isOffscreenRt && !isDepthPass && isRaw && mat.depthTest === false && mat.depthWrite === false;
    const remapMode = flipY
      ? 'opengl-to-webgpu-flipy'
      : (useForwardZ || isSwapRaw) ? 'opengl-to-webgpu' : 'opengl-to-reversed-z';
    const request = {
      vertexGlsl,
      fragmentGlsl,
      glslVersion,
      defines,
      chunks: { ...ShaderChunk },
      customAttributes,
      instancedAttributes,
      reversedZ: !(useForwardZ || isSwapRaw),
      remapVertexDepth: remapMode,
      isRawShaderMaterial: isRaw,
      nonFilteringTextures,
    };

    const key = hashString(JSON.stringify({
      v: vertexGlsl,
      f: fragmentGlsl,
      ver: glslVersion,
      d: defines,
      ca: customAttributes,
      ia: instancedAttributes,
      raw: isRaw,
      dp: isDepthPass,
      rt: isOffscreenRt,
      fy: Boolean(flipY),
      pq: isPointQuad,
      rm: remapMode,
      nf: nonFilteringTextures,
      ch: hashString(ShaderChunk.lights_fragment_begin + ShaderChunk.begin_vertex + ShaderChunk.color_fragment + ShaderChunk.shadowmap_pars_fragment + ShaderChunk.skinning_pars_vertex),
    }));

    return { key, request, shaderUniforms, isPointQuad, isFlipY: Boolean(flipY) };
  }

  _buildCompiledEntry(res, { isTsl = false, isQuadPass = false, isPointQuad = false, isFlipY = false } = {}) {
    const d = this.device;
    const vsModule = d.createShaderModule({ code: res.vertexWgsl });
    const fsModule = d.createShaderModule({ code: res.fragmentWgsl });

    // Normalize WGSL scalar names ('f32'/'i32'/'u32' from TSL compiler) -> GLSL names for packUniformsToUbo()
    const normalizedLayout = (res.uniformLayout ?? []).map((u) => {
      const nt = normUboType(u.glslType);
      return nt === u.glslType ? u : { ...u, glslType: nt };
    });
    const normRes = isTsl ? { ...res, uniformLayout: normalizedLayout } : res;

    // Build @group(2) bind group layout dynamically from compile manifest (GLSL Bridge OR TSL Compiler!)
    const entries = [];
    const hasUbo = res.uniformBufferSize > 0;
    const uboSize = Math.max(16, (res.uniformBufferSize + 15) & ~15);
    const uboStride = (uboSize + this._uboAlign - 1) & ~(this._uboAlign - 1);
    if (hasUbo) {
      entries.push({ binding: res.uniformBinding?.binding ?? 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true } });
    }
    if (res.vertexPullLayout) {
      entries.push({ binding: res.vertexPullLayout.binding ?? 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } });
    }
    for (const tb of res.textureBindings ?? []) {
      const vis = (tb.stages?.includes('vertex') ? GPUShaderStage.VERTEX : 0) | (tb.stages?.includes('fragment') ? GPUShaderStage.FRAGMENT : 0) || (GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT);
      entries.push({
        binding: tb.textureBinding,
        visibility: vis,
        texture: {
          viewDimension: tb.dimension || '2d',
          sampleType: (tb.isComparison || tb.isDepth) ? 'depth' : tb.nonFiltering ? 'unfilterable-float' : 'float',
        },
      });
      if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) {
        entries.push({
          binding: tb.samplerBinding,
          visibility: vis,
          sampler: { type: tb.isComparison ? 'comparison' : tb.nonFiltering ? 'non-filtering' : 'filtering' },
        });
      }
    }

    const group2Bgl = d.createBindGroupLayout({ entries });
    const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [this.emptyBgl, this.emptyBgl, group2Bgl] });

    const vertexBuffers = (res.vertexInputs ?? []).map((vi) => {
      const layout = glslToVertexLayout(vi.glslType);
      return {
        arrayStride: layout.stride,
        stepMode: 'vertex',
        attributes: [{ shaderLocation: vi.location, offset: 0, format: layout.format }],
      };
    });

    // Precompute non-builtin uniform & texture names once per compiled shader (eliminates 500x Object.keys/frame!)
    const extraUniformNames = [];
    const seenExtra = new Set();
    for (const u of normRes.uniformLayout ?? []) {
      if (!_BUILTIN_UNIFORM_NAMES.has(u.name) && !seenExtra.has(u.name)) {
        seenExtra.add(u.name);
        extraUniformNames.push(u.name);
      }
    }
    for (const tb of normRes.textureBindings ?? []) {
      if (!_BUILTIN_UNIFORM_NAMES.has(tb.name) && !seenExtra.has(tb.name)) {
        seenExtra.add(tb.name);
        extraUniformNames.push(tb.name);
      }
    }
    const needsModelNormal = Boolean((normRes.uniformLayout ?? []).some((u) => u.name === 'modelNormalMatrix'));
    const needsNormalMat = Boolean((normRes.uniformLayout ?? []).some((u) => u.name === 'normalMatrix'));
    const needsModelView = Boolean(needsNormalMat || (normRes.uniformLayout ?? []).some((u) => u.name === 'modelViewMatrix'));
    const needsTime = Boolean((normRes.uniformLayout ?? []).some((u) => u.name === 'time'));
    const nodeUniforms = (normRes.uniformLayout ?? []).filter((u) => u.uniformNode);
    const vInputLayouts = (res.vertexInputs ?? []).map((vi) => glslToVertexLayout(vi.glslType));

    return {
      ok: true,
      cid: this._nextCid++,
      isTsl,
      isQuadPass,
      isPointQuad,
      isFlipY,
      hasUbo,
      res: normRes,
      uboSize,
      uboStride,
      extraUniformNames,
      nodeUniforms,
      needsModelNormal,
      needsNormalMat,
      needsModelView,
      needsTime,
      vInputLayouts,
      vsModule,
      fsModule,
      group2Bgl,
      pipelineLayout,
      vertexBuffers,
      pipelines: new Map(), // variantKey -> GPURenderPipeline
    };
  }

  _getOrCompileTsl(mat, opts = false) {
    const o = typeof opts === 'boolean' ? { isQuadPass: opts } : (opts || {});
    const isQuadPass = Boolean(o.isQuadPass);
    const isDepthPass = Boolean(o.isDepthPass);
    const hasSunShadow = Boolean(o.hasSunShadow);
    const isInstanced = Boolean(!isQuadPass && o.isInstanced);
    const hasInstanceColor = Boolean(isInstanced && o.hasInstanceColor);
    const fogType = o.fogType || '';
    const envId = o.scene?.environment?.id ?? 0;
    const key = `tsl:${mat.id}:${mat.version}:q${isQuadPass ? 1 : 0}:d${isDepthPass ? 1 : 0}:s${hasSunShadow ? 1 : 0}:i${isInstanced ? 1 : 0}:ic${hasInstanceColor ? 1 : 0}:f${fogType}:e${envId}`;
    const existing = this._compiledCache.get(key);
    if (existing) return existing;
    try {
      const res = compileNodeMaterial(mat, {
        isQuadPass,
        isDepthPass,
        isInstanced,
        hasInstanceColor,
        scene: o.scene ?? null,
        renderer: o.renderer ?? null,
        hasSunShadow,
        sunShadowTex: o.sunShadowTex ?? null,
        sunShadowBox: o.sunShadowBox ?? null,
        fogType,
      });
      if (!res?.ok) {
        console.error('[gelatin-three-bridge] TSL->WGSL compile failed:', res?.error ?? res);
        const failed = { ok: false, error: res?.error ?? 'tsl compile error' };
        this._compiledCache.set(key, failed);
        return failed;
      }
      const entry = this._buildCompiledEntry(res, { isTsl: true, isQuadPass });
      this._compiledCache.set(key, entry);
      return entry;
    } catch (err) {
      console.error('[gelatin-three-bridge] TSL compile exception:', err);
      const failed = { ok: false, error: String(err) };
      this._compiledCache.set(key, failed);
      return failed;
    }
  }

  _getOrCompile(key, request, extraFlags = {}) {
    const existing = this._compiledCache.get(key);
    if (existing) return existing;

    // Fast synchronous compilation once WASM is already instantiated (eliminates blank frames on on-demand & MRT passes!)
    const syncRes = tryCompileGlslToWgslSync(request);
    if (syncRes) {
      if (!syncRes.ok) {
        console.error('[gelatin-three-bridge] GLSL->WGSL compile failed:', syncRes.error ?? syncRes);
        const failed = { ok: false, error: syncRes.error ?? 'compile error' };
        this._compiledCache.set(key, failed);
        return failed;
      }
      const entry = this._buildCompiledEntry(syncRes, { isTsl: false, isQuadPass: false, ...extraFlags });
      this._compiledCache.set(key, entry);
      return entry;
    }

    const p = compileGlslToWgsl(request).then((res) => {
      if (this.disposed) return null;
      if (!res?.ok) {
        console.error('[gelatin-three-bridge] GLSL->WGSL compile failed:', res?.error ?? res);
        const failed = { ok: false, error: res?.error ?? 'compile error' };
        this._compiledCache.set(key, failed);
        return failed;
      }
      const entry = this._buildCompiledEntry(res, { isTsl: false, isQuadPass: false, ...extraFlags });
      this._compiledCache.set(key, entry);
      return entry;
    }).catch((err) => {
      console.error('[gelatin-three-bridge] WASM GLSL compile exception:', err);
      const failed = { ok: false, error: String(err) };
      this._compiledCache.set(key, failed);
      return failed;
    });

    this._compiledCache.set(key, p);
    this._pendingCompiles.add(p);
    p.finally(() => this._pendingCompiles.delete(p));
    return p;
  }

  _getPipeline(compiled, { colorFormats, sampleCount, depthFormat, depthWrite, depthCompare, cullMode, blend, topology = 'triangle-list', alphaTestDepth = false, frontFace = 'ccw', colorWrite = true }) {
    const pKey = `${colorFormats.join(',')}|s${sampleCount}|df${depthFormat ?? 'none'}|dw${depthWrite ? 1 : 0}|dc${depthCompare}|c${cullMode}|ff${frontFace}|cw${colorWrite ? 1 : 0}|b${blend ? JSON.stringify(blend) : '0'}|t${topology}|ad${alphaTestDepth ? 1 : 0}`;
    let pipe = compiled.pipelines.get(pKey);
    if (pipe) return pipe;

    const d = this.device;
    const desc = {
      layout: compiled.pipelineLayout,
      vertex: {
        module: compiled.vsModule,
        entryPoint: compiled.res.vertexEntryPoint || 'main',
        buffers: compiled.vertexBuffers,
      },
      primitive: { topology, cullMode, frontFace },
      multisample: { count: sampleCount },
    };
    if (colorFormats.length > 0) {
      desc.fragment = {
        module: compiled.fsModule,
        entryPoint: compiled.res.fragmentEntryPoint || 'main',
        targets: colorFormats.map((format) => ({
          format,
          ...(blend ? { blend } : {}),
          ...(colorWrite === false ? { writeMask: 0 } : {}),
        })),
      };
    } else if (alphaTestDepth && compiled.fsModule && !/->\s*FragmentOutput/.test(compiled.res.fragmentWgsl ?? '')) {
      desc.fragment = {
        module: compiled.fsModule,
        entryPoint: compiled.res.fragmentEntryPoint || 'main',
        targets: [],
      };
    }
    if (depthFormat) {
      const isDepthOnly = colorFormats.length === 0;
      const isRevDepth = depthCompare === 'greater-equal' || depthCompare === 'greater';
      desc.depthStencil = {
        format: depthFormat,
        depthWriteEnabled: depthWrite,
        depthCompare,
        ...(isDepthOnly && topology === 'triangle-list' && !compiled.isTsl && !compiled.isFlipY ? { depthBias: isRevDepth ? -1 : 1, depthBiasSlopeScale: isRevDepth ? -1.25 : 1.25 } : {}),
      };
    }
    pipe = d.createRenderPipeline(desc);
    compiled.pipelines.set(pKey, pipe);
    return pipe;
  }

  _ensureMipResources(format) {
    const d = this.device;
    if (!this._mipBgl) {
      this._mipMod = d.createShaderModule({ code: MIP_BLIT_WGSL });
      this._mipBgl = d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this._mipSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    }
    let pipe = this._mipPipes.get(format);
    if (!pipe) {
      pipe = d.createRenderPipeline({
        layout: d.createPipelineLayout({ bindGroupLayouts: [this._mipBgl] }),
        vertex: { module: this._mipMod, entryPoint: 'vs_mip' },
        fragment: { module: this._mipMod, entryPoint: 'fs_mip', targets: [{ format }] },
      });
      this._mipPipes.set(format, pipe);
    }
    return pipe;
  }

  _ensureMipComputeResources() {
    if (this._mipCsPipe) return this._mipCsPipe;
    const d = this.device;
    const mod = d.createShaderModule({ code: MIP_COMPUTE_WGSL });
    this._mipCsBgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    this._mipCsPipe = d.createComputePipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [this._mipCsBgl] }),
      compute: { module: mod, entryPoint: 'cs_mip' },
    });
    this._mipCsDummy = d.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING });
    this._mipCsDummyView = this._mipCsDummy.createView();
    return this._mipCsPipe;
  }

  _encodeMipmapsComputeIntoPass(pass, texture, width, height, mipCount, cacheHolder, cacheSlot) {
    if (mipCount <= 1) return;
    const d = this.device;
    let dispatches = cacheHolder ? cacheHolder[cacheSlot] : null;
    if (!dispatches) {
      dispatches = [];
      let srcLevel = 0;
      while (srcLevel + 1 < mipCount) {
        const count = Math.min(4, mipCount - 1 - srcLevel);
        const d1W = Math.max(1, width >> (srcLevel + 1));
        const d1H = Math.max(1, height >> (srcLevel + 1));
        const uKey = `${count}:${d1W}:${d1H}`;
        let ubo = this._mipCsUbos.get(uKey);
        if (!ubo) {
          ubo = d.createBuffer({ label: 'g4-bridge-mip-cs-ubo', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          d.queue.writeBuffer(ubo, 0, new Uint32Array([count, d1W, d1H, 0]));
          this._mipCsUbos.set(uKey, ubo);
        }
        const srcView = texture.createView({ dimension: '2d', baseMipLevel: srcLevel, mipLevelCount: 1 });
        const dstViews = [];
        for (let k = 0; k < 4; k++) {
          dstViews.push(k < count
            ? texture.createView({ dimension: '2d', baseMipLevel: srcLevel + 1 + k, mipLevelCount: 1 })
            : this._mipCsDummyView);
        }
        const bg = d.createBindGroup({
          layout: this._mipCsBgl,
          entries: [
            { binding: 0, resource: srcView },
            { binding: 1, resource: dstViews[0] },
            { binding: 2, resource: dstViews[1] },
            { binding: 3, resource: dstViews[2] },
            { binding: 4, resource: dstViews[3] },
            { binding: 5, resource: { buffer: ubo } },
          ],
        });
        dispatches.push({ bg, gx: Math.ceil(d1W / 8), gy: Math.ceil(d1H / 8) });
        srcLevel += count;
      }
      if (cacheHolder) cacheHolder[cacheSlot] = dispatches;
    }
    for (let i = 0; i < dispatches.length; i++) {
      pass.setBindGroup(0, dispatches[i].bg);
      pass.dispatchWorkgroups(dispatches[i].gx, dispatches[i].gy, 1);
    }
  }

  _ensureMipComputeNpotResources() {
    if (this._mipCsNpotPipe) return this._mipCsNpotPipe;
    const d = this.device;
    if (!this._mipSamp) {
      this._mipSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    }
    const mod = d.createShaderModule({ code: MIP_COMPUTE_NPOT_WGSL });
    this._mipCsNpotBgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    this._mipCsNpotPipe = d.createComputePipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [this._mipCsNpotBgl] }),
      compute: { module: mod, entryPoint: 'cs_mip_npot' },
    });
    return this._mipCsNpotPipe;
  }

  _encodeMipmapsComputeNpotIntoPass(pass, texture, width, height, mipCount, cacheHolder, cacheSlot) {
    if (mipCount <= 1) return;
    const d = this.device;
    let dispatches = cacheHolder ? cacheHolder[cacheSlot] : null;
    if (!dispatches) {
      dispatches = [];
      let w = width, h = height;
      for (let level = 1; level < mipCount; level++) {
        w = Math.max(1, w >> 1);
        h = Math.max(1, h >> 1);
        const uKey = `${w}:${h}`;
        let ubo = this._mipCsNpotUbos.get(uKey);
        if (!ubo) {
          ubo = d.createBuffer({ label: 'g4-bridge-mip-cs-ubo', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          d.queue.writeBuffer(ubo, 0, new Uint32Array([w, h, 0, 0]));
          this._mipCsNpotUbos.set(uKey, ubo);
        }
        const srcView = texture.createView({ dimension: '2d', baseMipLevel: level - 1, mipLevelCount: 1 });
        const dstView = texture.createView({ dimension: '2d', baseMipLevel: level, mipLevelCount: 1 });
        const bg = d.createBindGroup({
          layout: this._mipCsNpotBgl,
          entries: [
            { binding: 0, resource: srcView },
            { binding: 1, resource: this._mipSamp },
            { binding: 2, resource: dstView },
            { binding: 3, resource: { buffer: ubo } },
          ],
        });
        dispatches.push({ bg, gx: Math.ceil(w / 8), gy: Math.ceil(h / 8) });
      }
      if (cacheHolder) cacheHolder[cacheSlot] = dispatches;
    }
    for (let i = 0; i < dispatches.length; i++) {
      pass.setBindGroup(0, dispatches[i].bg);
      pass.dispatchWorkgroups(dispatches[i].gx, dispatches[i].gy, 1);
    }
  }

  _encodeMipmapsCompute(enc, texture, width, height, mipCount, cacheHolder, cacheSlot) {
    if (mipCount <= 1) return;
    const pipe = this._ensureMipComputeResources();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    this._encodeMipmapsComputeIntoPass(pass, texture, width, height, mipCount, cacheHolder, cacheSlot);
    pass.end();
  }

  _encodeMipmaps(enc, texture, mipCount, format, layerCount = 1, cacheHolder = null, cacheSlot = 0) {
    if (mipCount <= 1) return;
    const d = this.device;
    const pipe = this._ensureMipResources(format);
    let steps = cacheHolder ? cacheHolder[cacheSlot] : null;
    if (!steps) {
      steps = [];
      for (let layer = 0; layer < layerCount; layer++) {
        for (let level = 1; level < mipCount; level++) {
          const srcView = texture.createView({ dimension: '2d', baseMipLevel: level - 1, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
          const dstView = texture.createView({ dimension: '2d', baseMipLevel: level, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
          const bg = d.createBindGroup({
            layout: this._mipBgl,
            entries: [
              { binding: 0, resource: srcView },
              { binding: 1, resource: this._mipSamp },
            ],
          });
          steps.push({ dstView, bg });
        }
      }
      if (cacheHolder) cacheHolder[cacheSlot] = steps;
    }
    for (let i = 0; i < steps.length; i++) {
      const { dstView, bg } = steps[i];
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: dstView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }
  }

  _generateMipmaps2D(texture, mipCount, format) {
    const enc = this.device.createCommandEncoder();
    this._encodeMipmaps(enc, texture, mipCount, format, 1);
    this.device.queue.submit([enc.finish()]);
  }

  _encodeResolveMsaaDepth(enc, msaaDepthView, resolvedDepthView, rec = null) {
    const d = this.device;
    if (!this._depthResolvePipe) {
      const mod = d.createShaderModule({ code: DEPTH_RESOLVE_MSAA_WGSL });
      this._depthResolveBgl = d.createBindGroupLayout({
        entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', multisampled: true } }],
      });
      this._depthResolvePipe = d.createRenderPipeline({
        layout: d.createPipelineLayout({ bindGroupLayouts: [this._depthResolveBgl] }),
        vertex: { module: mod, entryPoint: 'vs_dr' },
        fragment: { module: mod, entryPoint: 'fs_dr', targets: [] },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
      });
    }
    let bg = rec?.depthResolveBg;
    if (!bg) {
      bg = d.createBindGroup({
        layout: this._depthResolveBgl,
        entries: [{ binding: 0, resource: msaaDepthView }],
      });
      if (rec) rec.depthResolveBg = bg;
    }
    const pass = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: resolvedDepthView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    pass.setPipeline(this._depthResolvePipe);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
  }

  _uploadThreeTexture(tex) {
    if (!tex) return null;
    // RenderTarget attachment texture (including depthTexture & CubeRenderTarget!) -> return GPU texture allocated by MRT manager directly!
    if ((tex.isRenderTargetTexture || tex.isDepthTexture) && tex.userData?._renderTarget) {
      const rt = tex.userData._renderTarget;
      let rtRec = this._rtCache.get(rt.id);
      if (!rtRec) rtRec = this._ensureRenderTargetGpu(rt);
      if (tex.isDepthTexture && rtRec?.depthView) {
        const cmpSamp = tex.compareFunction === GreaterEqualCompare ? this._samplerCmpGE : this._samplerCmp;
        return { view: rtRec.depthView, sampler: cmpSamp, nonFiltering: true, isDepth: true, viewGen: rtRec.rtGen };
      }
      if (rtRec?.isCube && rtRec.cubeView) {
        return { view: rtRec.cubeView, sampler: this._makeSamplerForTexture(tex, true), nonFiltering: false, viewGen: rtRec.rtGen };
      }
      const idx = tex.userData._attachmentIndex ?? 0;
      if (rtRec?.colorViews?.[idx]) {
        const fmt = rtRec.colorFormats?.[idx] ?? 'rgba8unorm';
        const isF32 = fmt === 'r32float' || fmt === 'rg32float' || fmt === 'rgba32float';
        const isNonFilt = isF32 && !this.device.features?.has?.('float32-filterable');
        const samp = isNonFilt ? this._samplerNearest : this._makeSamplerForTexture(tex, false);
        const swapBit = rtRec.colorSwapBits ? (rtRec.colorSwapBits[idx] & 1) : 0;
        return { view: rtRec.colorViews[idx], sampler: samp, nonFiltering: isNonFilt, viewGen: (rtRec.rtGen << 1) | swapBit };
      }
    }
    // ExternalTexture wrapping a raw GPUTexture
    if (tex.isExternalTexture && tex.sourceTexture) {
      let rec = this._textureCache.get(tex.id);
      if (!rec) {
        rec = {
          mgr: this,
          version: tex.version,
          texture: tex.sourceTexture,
          view: tex.sourceTexture.createView({ dimension: tex.viewDimension || '2d' }),
          sampler: this._makeSamplerForTexture(tex),
          owned: false,
        };
        this._textureCache.set(tex.id, rec);
        tex._g4TexRec = rec;
      }
      return rec;
    }

    let rec = this._textureCache.get(tex.id);
    if (rec && rec.version === tex.version) return rec;

    const d = this.device;

    // Fast in-place DataTexture update when dimensions/format match (eliminates per-frame destroy+create+BindGroup rebuild, e.g. WaterQuery!)
    if (rec?.owned && tex.image?.data && ArrayBuffer.isView(tex.image.data) && !tex.isCompressedTexture) {
      const img = tex.image;
      const w = Math.max(1, img.width || 1);
      const h = Math.max(1, img.height || 1);
      const is3d = Boolean(tex.isData3DTexture || tex.viewDimension === '3d');
      const depth = Math.max(1, img.depth || 1);
      const hasCustomMips = !is3d && Array.isArray(tex.mipmaps) && tex.mipmaps.length > 1 && tex.mipmaps[0]?.data;
      if (!hasCustomMips && rec.w === w && rec.h === h && rec.depth === depth && rec.mipCount === 1 && rec.is3d === is3d) {
        const isFloat = tex.type === FloatType;
        const isHalf = tex.type === HalfFloatType;
        const isRed = tex.format === RedFormat;
        const isRG = tex.format === RGFormat;
        const isSrgb = !isFloat && !isHalf && !is3d && !isRed && !isRG && tex.colorSpace === SRGBColorSpace;
        const needsFloatFilter = isFloat && (tex.magFilter !== NearestFilter || tex.minFilter !== NearestFilter);
        const downgradeF32ToF16 = needsFloatFilter && !d.features?.has?.('float32-filterable');
        const fmt = (isFloat && !downgradeF32ToF16)
          ? (isRed ? 'r32float' : isRG ? 'rg32float' : 'rgba32float')
          : (isHalf || downgradeF32ToF16)
            ? (isRed ? 'r16float' : isRG ? 'rg16float' : 'rgba16float')
            : isRed ? 'r8unorm' : isRG ? 'rg8unorm' : (isSrgb ? 'rgba8unorm-srgb' : 'rgba8unorm');
        if (rec.format === fmt) {
          const bpp = bytesPerPixelForFormat(fmt);
          let srcBytes;
          if (downgradeF32ToF16) {
            const f32 = img.data instanceof Float32Array ? img.data : Float32Array.from(img.data);
            srcBytes = f32ArrayToF16(f32);
          } else if (isFloat) {
            srcBytes = img.data instanceof Float32Array ? img.data : Float32Array.from(img.data);
          } else if (isHalf) {
            srcBytes = img.data instanceof Uint16Array ? img.data : new Uint16Array(img.data.buffer, img.data.byteOffset, img.data.byteLength >>> 1);
          } else if (img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray) {
            srcBytes = img.data;
          } else {
            srcBytes = new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
          }
          if (!is3d && tex.flipY && h > 1 && srcBytes instanceof Uint8Array) {
            const rowBytes = w * bpp;
            const flipped = new Uint8Array(rowBytes * h);
            for (let y = 0; y < h; y++) flipped.set(srcBytes.subarray(y * rowBytes, (y + 1) * rowBytes), (h - 1 - y) * rowBytes);
            srcBytes = flipped;
          }
          d.queue.writeTexture({ texture: rec.texture }, srcBytes, { bytesPerRow: w * bpp, rowsPerImage: h }, [w, h, depth]);
          rec.version = tex.version;
          return rec;
        }
      }
    }

    if (rec?.owned) {
      if (this._frameEncoder) this._flushFrameEncoder(false);
      this._retireGpuResource(rec.texture);
    }

    // Native WebGPU CompressedTexture (BC1 / BC3 / BC4 / BC5 / BC6H / BC7 with mipmaps — e.g. Zstd KTX2!)
    if (tex.isCompressedTexture && Array.isArray(tex.mipmaps) && tex.mipmaps.length > 0 && d.features?.has?.('texture-compression-bc')) {
      const cf = compressedTexGpuFormat(tex);
      if (cf) {
        const m0 = tex.mipmaps[0];
        const baseW = Math.max(4, Math.ceil((m0.width || tex.image?.width || 4) / 4) * 4);
        const baseH = Math.max(4, Math.ceil((m0.height || tex.image?.height || 4) / 4) * 4);
        const validMips = [];
        for (let m = 0; m < tex.mipmaps.length; m++) {
          const lvl = tex.mipmaps[m];
          if (!lvl?.data || lvl.data.byteLength === 0) break;
          validMips.push(lvl);
        }
        if (validMips.length > 0) {
          const mipCount = validMips.length;
          const gTex = d.createTexture({
            size: [baseW, baseH, 1],
            mipLevelCount: mipCount,
            format: cf.format,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          });
          for (let m = 0; m < mipCount; m++) {
            const lvl = validMips[m];
            const mw = Math.max(1, lvl.width || (baseW >> m));
            const mh = Math.max(1, lvl.height || (baseH >> m));
            const bw = Math.ceil(mw / 4);
            const bh = Math.ceil(mh / 4);
            const mBytes = lvl.data instanceof Uint8Array
              ? lvl.data
              : new Uint8Array(lvl.data.buffer, lvl.data.byteOffset, lvl.data.byteLength);
            d.queue.writeTexture(
              { texture: gTex, mipLevel: m },
              mBytes,
              { bytesPerRow: bw * cf.blockBytes, rowsPerImage: bh },
              [bw * 4, bh * 4, 1],
            );
          }
          rec = {
            mgr: this,
            version: tex.version,
            texture: gTex,
            view: gTex.createView({ dimension: '2d' }),
            sampler: this._makeSamplerForTexture(tex),
            owned: true,
          };
          this._textureCache.set(tex.id, rec);
          tex._g4TexRec = rec;
          tex._g4OnDispose = () => this.disposeTexture(tex);
          return rec;
        }
      }
    }

    const img = tex.image;
    const w = Math.max(1, img?.width || img?.naturalWidth || 1);
    const h = Math.max(1, img?.height || img?.naturalHeight || 1);
    const is3d = Boolean(tex.isData3DTexture || tex.viewDimension === '3d');
    const depth = Math.max(1, img?.depth || 1);
    const dim = is3d ? '3d' : '2d';
    const isFloat = tex.type === FloatType;
    const isHalf = tex.type === HalfFloatType;
    const isRed = tex.format === RedFormat;
    const isRG = tex.format === RGFormat;
    const isSrgb = !isFloat && !isHalf && !is3d && !isRed && !isRG && tex.colorSpace === SRGBColorSpace;
    const needsFloatFilter = isFloat && (tex.magFilter !== NearestFilter || tex.minFilter !== NearestFilter);
    const downgradeF32ToF16 = needsFloatFilter && !d.features?.has?.('float32-filterable');
    const format = (isFloat && !downgradeF32ToF16)
      ? (isRed ? 'r32float' : isRG ? 'rg32float' : 'rgba32float')
      : (isHalf || downgradeF32ToF16)
        ? (isRed ? 'r16float' : isRG ? 'rg16float' : 'rgba16float')
        : isRed
          ? 'r8unorm'
          : isRG
            ? 'rg8unorm'
            : isSrgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
    const bpp = bytesPerPixelForFormat(format);

    let gTex = null;
    if (img?.data && ArrayBuffer.isView(img.data)) {
      const hasCustomMips = !is3d && Array.isArray(tex.mipmaps) && tex.mipmaps.length > 1 && tex.mipmaps[0]?.data;
      const canMip = !hasCustomMips && !is3d && !isFloat && !isHalf && tex.generateMipmaps !== false && w > 1 && h > 1;
      const mipCount = hasCustomMips ? tex.mipmaps.length : (canMip ? (Math.floor(Math.log2(Math.max(w, h))) + 1) : 1);
      gTex = d.createTexture({
        size: [w, h, depth],
        dimension: dim,
        mipLevelCount: mipCount,
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | (canMip ? GPUTextureUsage.RENDER_ATTACHMENT : 0),
      });
      if (hasCustomMips) {
        for (let m = 0; m < mipCount; m++) {
          const lvl = tex.mipmaps[m];
          const mw = Math.max(1, lvl.width || (w >> m));
          const mh = Math.max(1, lvl.height || (h >> m));
          const mData = (lvl.data instanceof Uint8Array || lvl.data instanceof Uint8ClampedArray)
            ? lvl.data : new Uint8Array(lvl.data.buffer, lvl.data.byteOffset, lvl.data.byteLength);
          d.queue.writeTexture({ texture: gTex, mipLevel: m }, mData, { bytesPerRow: mw * bpp, rowsPerImage: mh }, [mw, mh, 1]);
        }
      } else {
        let srcBytes;
        if (downgradeF32ToF16) {
          const f32 = img.data instanceof Float32Array ? img.data : Float32Array.from(img.data);
          srcBytes = f32ArrayToF16(f32);
        } else if (isFloat) {
          srcBytes = img.data instanceof Float32Array ? img.data : Float32Array.from(img.data);
        } else if (isHalf) {
          srcBytes = img.data instanceof Uint16Array ? img.data : new Uint16Array(img.data.buffer, img.data.byteOffset, img.data.byteLength >>> 1);
        } else if (img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray) {
          srcBytes = img.data;
        } else {
          srcBytes = new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
        }
        if (!is3d && tex.flipY && h > 1 && srcBytes instanceof Uint8Array) {
          const rowBytes = w * bpp;
          const flipped = new Uint8Array(rowBytes * h);
          for (let y = 0; y < h; y++) {
            flipped.set(srcBytes.subarray(y * rowBytes, (y + 1) * rowBytes), (h - 1 - y) * rowBytes);
          }
          srcBytes = flipped;
        }
        d.queue.writeTexture({ texture: gTex }, srcBytes, { bytesPerRow: w * bpp, rowsPerImage: h }, [w, h, depth]);
        if (canMip && mipCount > 1) this._generateMipmaps2D(gTex, mipCount, format);
      }
    } else if (img && typeof img === 'object' && ('width' in img || 'naturalWidth' in img) && typeof d.queue.copyExternalImageToTexture === 'function') {
      const isHtmlImg = typeof HTMLImageElement !== 'undefined' && img instanceof HTMLImageElement;
      if (isHtmlImg && (!img.complete || !img.naturalWidth)) return null;
      const isDrawable = isHtmlImg
        || (typeof ImageBitmap !== 'undefined' && img instanceof ImageBitmap)
        || (typeof HTMLCanvasElement !== 'undefined' && img instanceof HTMLCanvasElement)
        || (typeof OffscreenCanvas !== 'undefined' && img instanceof OffscreenCanvas);
      if (!isDrawable) return null;
      const texFmt = tex.colorSpace === SRGBColorSpace ? 'rgba8unorm-srgb' : 'rgba8unorm';
      const mipCount = (tex.generateMipmaps !== false && w > 1 && h > 1)
        ? (Math.floor(Math.log2(Math.max(w, h))) + 1)
        : 1;
      gTex = d.createTexture({
        size: [w, h, 1],
        mipLevelCount: mipCount,
        format: texFmt,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      try {
        d.queue.copyExternalImageToTexture(
          { source: img, flipY: Boolean(tex.flipY) },
          { texture: gTex, premultipliedAlpha: Boolean(tex.premultiplyAlpha) },
          [w, h],
        );
        if (mipCount > 1) this._generateMipmaps2D(gTex, mipCount, texFmt);
      } catch {
        gTex.destroy();
        return null;
      }
    }
    if (!gTex) return null;

    rec = {
      mgr: this,
      version: tex.version,
      viewGen: (rec?.viewGen ?? 0) + 1,
      w, h, depth, is3d, format,
      mipCount: gTex.mipLevelCount ?? 1,
      texture: gTex,
      view: gTex.createView({ dimension: is3d ? '3d' : (tex.viewDimension || '2d') }),
      sampler: this._makeSamplerForTexture(tex),
      owned: true,
    };
    this._textureCache.set(tex.id, rec);
    tex._g4TexRec = rec;
    tex._g4OnDispose = () => this.disposeTexture(tex);
    return rec;
  }

  _makeSamplerForTexture(tex, forceClamp = false) {
    const magFilter = tex.magFilter === NearestFilter ? 'nearest' : 'linear';
    const mf = tex.minFilter;
    const minFilter = (mf === NearestFilter || mf === NearestMipmapNearestFilter || mf === NearestMipmapLinearFilter) ? 'nearest' : 'linear';
    const mipmapFilter = (mf === NearestFilter || mf === NearestMipmapNearestFilter || mf === LinearMipmapNearestFilter) ? 'nearest' : 'linear';
    const addrU = forceClamp ? 'clamp-to-edge' : wrapToAddressMode(tex.wrapS);
    const addrV = forceClamp ? 'clamp-to-edge' : wrapToAddressMode(tex.wrapT);
    const aniso = (magFilter === 'linear' && minFilter === 'linear' && mipmapFilter === 'linear')
      ? Math.min(16, Math.max(1, (tex.anisotropy || (forceClamp ? 1 : 4)) | 0))
      : 1;
    const key = `${magFilter}|${minFilter}|${mipmapFilter}|${addrU}|${addrV}|${aniso}`;
    let s = this._samplerCache.get(key);
    if (!s) {
      s = this.device.createSampler({
        magFilter,
        minFilter,
        mipmapFilter,
        addressModeU: addrU,
        addressModeV: addrV,
        maxAnisotropy: aniso,
      });
      this._samplerCache.set(key, s);
    }
    return s;
  }

  _syncVertexAndPullBuffers(drawState, compiled, obj, geom) {
    if (compiled.isQuadPass) {
      drawState.vertexBufs = [];
      drawState.indexCount = 0;
      drawState.vertexCount = 3;
      drawState.instanceCount = 1;
      return;
    }
    const d = this.device;
    const posAttr = geom.attributes.position;
    const vCount = posAttr.count;
    const isPointQuad = Boolean(compiled.isPointQuad);
    const iCount = isPointQuad
      ? vCount
      : obj?.isInstancedMesh
        ? obj.count
        : (geom?.isInstancedBufferGeometry && Number.isFinite(geom.instanceCount))
          ? Math.max(1, geom.instanceCount | 0)
          : 1;

    // 0. Zero-alloc steady-state fast path for unchanged geometries & instanced buffers
    const idxAttrFast = geom.index ?? null;
    const instColFast = obj?.isInstancedMesh ? (obj.instanceColor ?? null) : null;
    if (drawState._syncGeom === geom && drawState._syncComp === compiled
      && drawState._syncVCount === vCount && drawState._syncICount === iCount
      && drawState._syncIdxAttr === idxAttrFast
      && (!idxAttrFast || (idxAttrFast.version | 0) === drawState._syncIdxVer)
      && drawState._syncInstCol === instColFast
      && drawState._syncFbGen === this._sharedFallbackGen) {
      const wAttrs = drawState._syncWatchAttrs;
      const wVers = drawState._syncWatchVers;
      let clean = true;
      for (let k = 0; k < wAttrs.length; k++) {
        if ((wAttrs[k].version | 0) !== wVers[k]) { clean = false; break; }
      }
      if (clean) return;
    }

    // 1. Shared vertex & index GPU buffers per BufferGeometry (eliminates duplicate uploads & string allocs across cloned meshes!)
    const vInputs = compiled.res.vertexInputs ?? [];
    const vLayouts = compiled.vInputLayouts;
    let gSlot = drawState.gSlot;
    if (!gSlot || drawState.gGeomId !== geom.id || drawState.gCompiled !== compiled) {
      let vSig = compiled._vSig;
      if (vSig === undefined) {
        vSig = vInputs.map((vi) => `${vi.name}:${vi.glslType}`).join(',');
        compiled._vSig = vSig;
      }
      const gKey = `${geom.id}:${vSig}`;
      gSlot = this._geomCache.get(gKey);
      if (!gSlot) {
        gSlot = { vertexBufs: new Array(vInputs.length).fill(null), indexBuf: null, indexVerNum: -1, indexCnt: -1, indexCount: 0 };
        this._geomCache.set(gKey, gSlot);
      }
      drawState.gSlot = gSlot;
      drawState.gGeomId = geom.id;
      drawState.gCompiled = compiled;
    }
    const watchAttrs = [];
    for (let i = 0; i < vInputs.length; i++) {
      const vi = vInputs[i];
      const attr = geom.attributes[vi.name] ?? (vi.name === 'uv1' ? geom.attributes.uv2 : null);
      const layout = vLayouts ? vLayouts[i] : glslToVertexLayout(vi.glslType);
      const byteSize = Math.max(16, (vCount * layout.components * 4 + 3) & ~3);
      if (!attr) {
        const isWhite = vi.name === 'color';
        const fbBuf = this._ensureSharedFallbackVBuf(byteSize, isWhite);
        const cur = gSlot.vertexBufs[i];
        if (!cur || cur.buf !== fbBuf) gSlot.vertexBufs[i] = { verNum: -2, vCount, buf: fbBuf, shared: true, isWhite };
        continue;
      }
      watchAttrs.push(attr);
      const verNum = attr.version | 0;
      const slot = gSlot.vertexBufs[i];
      if (slot && slot.attr === attr && slot.verNum === verNum && slot.vCount === vCount) continue;

      // Deduplicate GPU vertex buffers across geometries sharing the same BufferAttribute (e.g. visibility strips!)
      let compMap = this._attrBufCache.get(attr);
      if (!compMap) { compMap = new Map(); this._attrBufCache.set(attr, compMap); }
      let aRec = compMap.get(layout.components);
      if (!aRec || aRec.verNum !== verNum || aRec.vCount !== vCount) {
        const s = attr.itemSize;
        let uploadData;
        if (!attr.isInterleavedBufferAttribute && !attr.normalized && s === layout.components && attr.array instanceof Float32Array && attr.array.length >= vCount * layout.components) {
          uploadData = attr.array.length === vCount * layout.components ? attr.array : attr.array.subarray(0, vCount * layout.components);
        } else {
          const f32 = new Float32Array(vCount * layout.components);
          for (let v = 0; v < vCount; v++) {
            const dst = v * layout.components;
            f32[dst] = attr.getX(v);
            if (layout.components > 1 && s > 1) f32[dst + 1] = attr.getY(v);
            if (layout.components > 2 && s > 2) f32[dst + 2] = attr.getZ(v);
            if (layout.components > 3) f32[dst + 3] = s > 3 ? attr.getW(v) : 1;
          }
          uploadData = f32;
        }
        let buf = aRec?.buf;
        if (!buf || buf.size < byteSize) {
          if (buf) { this._ownedAttrBufs.delete(buf); this._retireGpuResource(buf); }
          buf = d.createBuffer({ label: `g4-bridge-vbuf-${vi.name}`, size: byteSize, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
          this._ownedAttrBufs.add(buf);
        }
        d.queue.writeBuffer(buf, 0, uploadData);
        aRec = { attr, verNum, vCount, buf };
        compMap.set(layout.components, aRec);
      }
      gSlot.vertexBufs[i] = aRec;
    }

    // 2. Shared index buffer deduplicated per index BufferAttribute (supports native uint16 & uint32!)
    if (geom.index) {
      const idxAttr = geom.index;
      const iVer = idxAttr.version | 0;
      const iCnt = idxAttr.count | 0;
      if (gSlot.indexAttr !== idxAttr || gSlot.indexVerNum !== iVer || gSlot.indexCnt !== iCnt) {
        let iRec = this._idxBufCache.get(idxAttr);
        if (!iRec || iRec.verNum !== iVer || iRec.count !== iCnt) {
          const isU16 = idxAttr.array instanceof Uint16Array;
          let uploadIdx;
          if (isU16) {
            const raw = idxAttr.array;
            if ((raw.byteLength & 3) === 0) {
              uploadIdx = raw;
            } else {
              const padded = new Uint16Array(raw.length + 1);
              padded.set(raw);
              uploadIdx = padded;
            }
          } else {
            uploadIdx = idxAttr.array instanceof Uint32Array ? idxAttr.array : Uint32Array.from(idxAttr.array);
          }
          const byteSize = Math.max(16, (uploadIdx.byteLength + 3) & ~3);
          let buf = iRec?.buf;
          if (!buf || buf.size < byteSize) {
            if (buf) { this._ownedAttrBufs.delete(buf); this._retireGpuResource(buf); }
            buf = d.createBuffer({ label: 'g4-bridge-ibuf', size: byteSize, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
            this._ownedAttrBufs.add(buf);
          }
          d.queue.writeBuffer(buf, 0, uploadIdx);
          iRec = { verNum: iVer, count: iCnt, buf, format: isU16 ? 'uint16' : 'uint32' };
          this._idxBufCache.set(idxAttr, iRec);
        }
        gSlot.indexAttr = idxAttr;
        gSlot.indexBuf = iRec.buf;
        gSlot.indexFormat = iRec.format;
        gSlot.indexVerNum = iVer;
        gSlot.indexCnt = iCnt;
        gSlot.indexCount = iCnt;
      }
    } else {
      gSlot.indexAttr = null;
      gSlot.indexCount = 0;
      gSlot.indexFormat = 'uint32';
    }
    drawState.vertexBufs = isPointQuad ? [] : gSlot.vertexBufs;
    drawState.indexBuf = isPointQuad ? null : gSlot.indexBuf;
    drawState.indexFormat = gSlot.indexFormat || 'uint32';
    drawState.indexCount = isPointQuad ? 0 : gSlot.indexCount;
    drawState.vertexCount = isPointQuad ? 6 : vCount;
    drawState.instanceCount = iCount;

    // 3. SSBO Vertex-Pulling Arena (@group(2) @binding(1)) — supports arbitrary custom & instanced attributes + signed -1.0 instanceColor!
    if (compiled.res.vertexPullLayout) {
      const attrMap = Object.create(null);
      let pullVer = `${vCount}:${iCount}`;
      for (const pa of compiled.res.vertexPullLayout.attributes) {
        if (pa.name === 'instanceMatrix' && obj.isInstancedMesh) {
          attrMap.instanceMatrix = obj.instanceMatrix;
          watchAttrs.push(obj.instanceMatrix);
          pullVer += `|im:${obj.instanceMatrix.version}`;
        } else if (pa.name === 'instanceColor' && obj.isInstancedMesh && obj.instanceColor) {
          attrMap.instanceColor = obj.instanceColor;
          watchAttrs.push(obj.instanceColor);
          pullVer += `|ic:${obj.instanceColor.version}`;
        } else if (geom.attributes[pa.name]) {
          attrMap[pa.name] = geom.attributes[pa.name];
          watchAttrs.push(geom.attributes[pa.name]);
          pullVer += `|${pa.name}:${geom.attributes[pa.name].version}`;
        } else if (pa.ref?.array) {
          attrMap[pa.name] = pa.ref;
          watchAttrs.push(pa.ref);
          pullVer += `|${pa.name}:${pa.ref.version ?? 0}`;
        }
      }
      if (drawState.pullVer !== pullVer || !drawState.pullBuf) {
        const packed = packVertexPullBuffer(compiled.res.vertexPullLayout, attrMap, vCount, iCount);
        const byteSize = Math.max(16, (packed.byteLength + 15) & ~15);
        if (!drawState.pullBuf || drawState.pullBuf.size < byteSize) {
          this._retireGpuResource(drawState.pullBuf);
          drawState.pullBuf = d.createBuffer({ label: 'g4-bridge-vertex-pull-ssbo', size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          drawState.group2Bg = null; // buffer replaced -> rebuild bindGroup
          drawState.bgCache = null;
          drawState.selfBgCache = null;
        }
        d.queue.writeBuffer(drawState.pullBuf, 0, packed);
        drawState.pullVer = pullVer;
      }
    }
    const watchVers = new Int32Array(watchAttrs.length);
    for (let k = 0; k < watchAttrs.length; k++) watchVers[k] = watchAttrs[k].version | 0;
    drawState._syncGeom = geom;
    drawState._syncComp = compiled;
    drawState._syncVCount = vCount;
    drawState._syncICount = iCount;
    drawState._syncIdxAttr = idxAttrFast;
    drawState._syncIdxVer = idxAttrFast ? (idxAttrFast.version | 0) : -1;
    drawState._syncInstCol = instColFast;
    drawState._syncFbGen = this._sharedFallbackGen;
    drawState._syncWatchAttrs = watchAttrs;
    drawState._syncWatchVers = watchVers;
  }

  _buildMergedUniformValues(obj, mat, shaderUniforms, camera, sceneLightInfo, compiled = null, renderer = null, targetRt = null, intoObj = _mergedOut) {
    const out = intoObj;
    // Ultra-fast path for TSL QuadMesh post-FX passes (skips matrix multiplies, normal matrices, lights & GLSL material props!)
    if (compiled?.isQuadPass) {
      out.modelMatrix = _idMat4;
      out.modelWorldMatrix = _idMat4;
      out.modelNormalMatrix = _idMat3;
      out.viewMatrix = camera?.matrixWorldInverse ?? _idMat4;
      out.projectionMatrix = camera?.projectionMatrix ?? _idMat4;
      out.cameraPosition = _camPos;
      out.cameraWorldMatrix = camera?.matrixWorld ?? _idMat4;
      if (compiled.needsTime) {
        out.time = renderer && typeof performance !== 'undefined' ? (performance.now() - renderer._bootTimeMs) * 0.001 : 0;
      }
      _screenSizeTmp[0] = targetRt ? targetRt.width : Math.max(1, Math.round((renderer?._width ?? 1280) * (renderer?._pixelRatio ?? 1)));
      _screenSizeTmp[1] = targetRt ? targetRt.height : Math.max(1, Math.round((renderer?._height ?? 720) * (renderer?._pixelRatio ?? 1)));
      out.screenSize = _screenSizeTmp;
      const nu = compiled.nodeUniforms;
      if (nu && nu.length > 0) {
        for (let i = 0; i < nu.length; i++) {
          const u = nu[i];
          const rn = u.uniformNode;
          if (rn.isMaterialReference && rn.propName) out[u.name] = mat[rn.propName];
          else out[u.name] = (rn.value && typeof rn.value === 'object' && 'value' in rn.value) ? rn.value : rn;
        }
      }
      return out;
    }

    const mw = obj?.matrixWorld ?? _idMat4;
    const vw = camera?.matrixWorldInverse ?? _idMat4;
    const pr = camera?.projectionMatrix ?? _idMat4;
    if (!compiled || compiled.needsModelView) {
      _mvMat.multiplyMatrices(vw, mw);
      if (!compiled || compiled.needsNormalMat) _normMat.getNormalMatrix(_mvMat);
    }
    const mwe = mw.elements;
    const isIdUpper = mwe[0] === 1 && mwe[5] === 1 && mwe[10] === 1 && mwe[1] === 0 && mwe[2] === 0 && mwe[4] === 0 && mwe[6] === 0 && mwe[8] === 0 && mwe[9] === 0;
    if (!compiled || compiled.needsModelNormal) {
      if (!isIdUpper) _modelNormMat.getNormalMatrix(mw);
    }
    if (camera !== this._frameCamera) {
      if (camera?.matrixWorld) _camPos.setFromMatrixPosition(camera.matrixWorld);
      else _camPos.set(0, 0, 0);
    }

    // Built-in Three.js uniforms (GLSL Bridge & TSL NodeMaterial)
    out.modelMatrix = mw;
    out.modelWorldMatrix = mw;
    out.modelNormalMatrix = isIdUpper ? _idMat3 : _modelNormMat;
    out.viewMatrix = vw;
    out.modelViewMatrix = _mvMat;
    out.normalMatrix = _normMat;
    out.cameraPosition = _camPos;
    out.cameraWorldMatrix = camera?.matrixWorld ?? _idMat4;
    if (obj?.isSkinnedMesh && obj.skeleton) {
      obj.skeleton.update?.();
      if (!obj.skeleton.boneTexture && obj.skeleton.computeBoneTexture) {
        obj.skeleton.computeBoneTexture();
      }
      out.bindMatrix = obj.bindMatrix ?? _idMat4;
      out.bindMatrixInverse = obj.bindMatrixInverse ?? _idMat4;
      out.boneTexture = obj.skeleton.boneTexture ?? null;
    }

    if (compiled?.isTsl && !compiled.isQuadPass) {
      if (camera?.coordinateSystem === WebGPUCoordinateSystem) {
        out.projectionMatrix = pr;
      } else if (!targetRt || renderer?.reversedDepthBuffer) {
        // OpenGL [-1, +1] -> WebGPU Reversed-Z [1, 0]
        const pe = pr.elements;
        const re = _projRzMat.elements;
        re.set(pe);
        re[2] = (pe[3] - pe[2]) * 0.5;
        re[6] = (pe[7] - pe[6]) * 0.5;
        re[10] = (pe[11] - pe[10]) * 0.5;
        re[14] = (pe[15] - pe[14]) * 0.5;
        out.projectionMatrix = _projRzMat;
      } else {
        // OpenGL [-1, +1] -> WebGPU Forward-Z [0, 1]
        const pe = pr.elements;
        const re = _projRzMat.elements;
        re.set(pe);
        re[2] = (pe[2] + pe[3]) * 0.5;
        re[6] = (pe[6] + pe[7]) * 0.5;
        re[10] = (pe[10] + pe[11]) * 0.5;
        re[14] = (pe[14] + pe[15]) * 0.5;
        out.projectionMatrix = _projRzMat;
      }
    } else {
      out.projectionMatrix = pr;
    }

    // 1. Copy ONLY the non-builtin uniforms actually referenced by this shader (ZERO Object.keys allocation!)
    const extraNames = compiled?.extraUniformNames;
    if (!compiled?.isTsl) {
      if (extraNames && extraNames.length > 0) {
        for (let i = 0; i < extraNames.length; i++) {
          const k = extraNames[i];
          if (mat.uniforms && k in mat.uniforms) out[k] = mat.uniforms[k];
          else if (shaderUniforms && k in shaderUniforms) out[k] = shaderUniforms[k];
          else out[k] = undefined;
        }
      } else if (!compiled && shaderUniforms) {
        for (const k of Object.keys(shaderUniforms)) out[k] = shaderUniforms[k];
      }
    }

    _screenSizeTmp[0] = targetRt ? targetRt.width : Math.max(1, Math.round((renderer?._width ?? 1280) * (renderer?._pixelRatio ?? 1)));
    _screenSizeTmp[1] = targetRt ? targetRt.height : Math.max(1, Math.round((renderer?._height ?? 720) * (renderer?._pixelRatio ?? 1)));
    out.screenSize = _screenSizeTmp;
    out.uG4PointViewport = _screenSizeTmp;

    if (compiled?.isTsl) {
      if (compiled.needsTime) {
        out.time = renderer && typeof performance !== 'undefined' ? (performance.now() - renderer._bootTimeMs) * 0.001 : 0;
      }
      const sd = sceneLightInfo?.sunDir ?? _defaultSunDir;
      const sc = sceneLightInfo?.sunColor ?? _defaultSunCol;
      const si = sceneLightInfo?.sunIntensity ?? 2.2;
      out.sunDir = sd;
      _sunColorTmp[0] = sc[0] * si; _sunColorTmp[1] = sc[1] * si; _sunColorTmp[2] = sc[2] * si;
      out.sunColor = _sunColorTmp;
      out.materialColor = mat.color ?? _whiteColor;
      out.materialRoughness = mat.roughness ?? 0.5;
      out.materialMetalness = mat.metalness ?? 0.0;
      if (mat.emissive) {
        const ei = mat.emissiveIntensity ?? 1;
        _emissiveTmp[0] = mat.emissive.r * ei;
        _emissiveTmp[1] = mat.emissive.g * ei;
        _emissiveTmp[2] = mat.emissive.b * ei;
        out.materialEmissive = _emissiveTmp;
      } else {
        out.materialEmissive = _zeroVec3;
      }
      out.materialEnvIntensity = (mat.envMapIntensity ?? 1.0) * (sceneLightInfo?.environmentIntensity ?? 1.0);
      const nu = compiled.nodeUniforms;
      if (nu && nu.length > 0) {
        for (let i = 0; i < nu.length; i++) {
          const u = nu[i];
          const rn = u.uniformNode;
          if (rn.isMaterialReference && rn.propName) {
            out[u.name] = mat[rn.propName];
          } else {
            out[u.name] = (rn.value && typeof rn.value === 'object' && 'value' in rn.value) ? rn.value : rn;
          }
        }
      }
    } else if (!mat.isShaderMaterial && !mat.isRawShaderMaterial) {
      // 2. Live standard material uniforms for GLSL-bridge materials (zero array allocations!)
      out.diffuse = mat.color ?? undefined;
      if (mat.emissive) {
        const ei = mat.emissiveIntensity ?? 1;
        _emissiveTmp[0] = mat.emissive.r * ei;
        _emissiveTmp[1] = mat.emissive.g * ei;
        _emissiveTmp[2] = mat.emissive.b * ei;
        out.emissive = _emissiveTmp;
      } else {
        out.emissive = undefined;
      }
      out.roughness = mat.roughness;
      out.metalness = mat.metalness;
      out.opacity = mat.opacity;
      out.alphaTest = mat.alphaTest;
      out.normalScale = mat.normalScale;
      out.aoMapIntensity = mat.aoMapIntensity;
      out.map = mat.map;
      out.alphaMap = mat.alphaMap;
      out.normalMap = mat.normalMap;
      out.roughnessMap = mat.roughnessMap;
      out.metalnessMap = mat.metalnessMap;
      out.aoMap = mat.aoMap;
      out.emissiveMap = mat.emissiveMap;
      const envTex = mat.envMap ?? sceneLightInfo?.scene?.environment ?? null;
      out.envMap = envTex;
      out.envMapIntensity = (mat.envMapIntensity ?? 1.0) * (sceneLightInfo?.environmentIntensity ?? 1.0);
      const envSz = envTex?.image?.width || envTex?.userData?._renderTarget?.width || 256;
      out.uG4EnvMaxLod = Math.max(1.0, Math.log2(Math.max(2, envSz)));
    }

    // 3. Scene directional + hemisphere + ambient lighting + fog (uses frame-cached vectors when camera matches!)
    out.uG4IsOrtho = camera?.isOrthographicCamera ? 1.0 : 0.0;
    if (sceneLightInfo) {
      if (camera !== this._frameCamera || sceneLightInfo !== this._frameLightInfo) {
        const sd = sceneLightInfo.sunDir ?? [0.4, 0.8, 0.4];
        _sunViewDir.set(sd[0], sd[1], sd[2]).transformDirection(camera.matrixWorldInverse).normalize();
        const sc = sceneLightInfo.sunColor ?? [1, 1, 1];
        const si = sceneLightInfo.sunIntensity ?? 0;
        _sunColorTmp[0] = sc[0] * si; _sunColorTmp[1] = sc[1] * si; _sunColorTmp[2] = sc[2] * si;
        const rd = sceneLightInfo.rimDir ?? [0, 1, 0];
        _rimViewDir.set(rd[0], rd[1], rd[2]).transformDirection(camera.matrixWorldInverse).normalize();
        const rc = sceneLightInfo.rimColor ?? [0, 0, 0];
        _rimColorTmp[0] = rc[0]; _rimColorTmp[1] = rc[1]; _rimColorTmp[2] = rc[2];
        _hemiViewDir.set(0, 1, 0).transformDirection(camera.matrixWorldInverse).normalize();
        const hs = sceneLightInfo.hemiSkyColor ?? [0, 0, 0];
        const hg = sceneLightInfo.hemiGroundColor ?? [0, 0, 0];
        _hemiSkyTmp[0] = hs[0]; _hemiSkyTmp[1] = hs[1]; _hemiSkyTmp[2] = hs[2];
        _hemiGndTmp[0] = hg[0]; _hemiGndTmp[1] = hg[1]; _hemiGndTmp[2] = hg[2];
      }
      out.uG4SunDir = _sunViewDir;
      out.uG4SunColor = _sunColorTmp;
      out.uG4RimDir = _rimViewDir;
      out.uG4RimColor = _rimColorTmp;
      out.uG4HemiDir = _hemiViewDir;
      out.uG4HemiSkyColor = _hemiSkyTmp;
      out.uG4HemiGroundColor = _hemiGndTmp;
      out.uG4AmbientColor = sceneLightInfo.ambientColor ?? [0.25, 0.25, 0.25];
      if (sceneLightInfo.fogType) {
        out.fogColor = sceneLightInfo.fogColor;
        if (sceneLightInfo.fogType === 'exp2') out.fogDensity = sceneLightInfo.fogDensity;
        else { out.fogNear = sceneLightInfo.fogNear; out.fogFar = sceneLightInfo.fogFar; }
      }
    }
    if (renderer?.toneMappingExposure !== undefined) {
      out.uG4Exposure = renderer.toneMappingExposure;
    }
    const g4 = this.g4Renderer;
    if (compiled?.isTsl && sceneLightInfo?.sunLight?.shadow?.map?.depthTexture) {
      const sh = sceneLightInfo.sunLight.shadow;
      out.uG4ShadowMatrix0 = sh.matrix;
      out.uG4ShadowMatrix1 = sh.matrix;
      const rev = Boolean(renderer?.reversedDepthBuffer);
      const biasVal = sh.bias || 0;
      _shadowParamsTmp[0] = sh.mapSize?.width || 2048;
      _shadowParamsTmp[1] = rev ? -biasVal : biasVal;
      _shadowParamsTmp[2] = sh.normalBias ?? 0.008;
      _shadowParamsTmp[3] = sh.radius ?? 1.0;
      out.uG4ShadowParams = _shadowParamsTmp;
    } else if (this._overrideSunView && this._overrideSunMat) {
      if (this._overrideSunThreeMat && this._overrideSunFlipY) {
        out.uG4ShadowMatrix0 = this._overrideSunThreeMat;
        out.uG4ShadowMatrix1 = this._overrideSunThreeMat;
        _shadowParamsTmp[0] = this._overrideSunSize || 2048;
        _shadowParamsTmp[1] = this._overrideSunBias ?? -0.0004;
        _shadowParamsTmp[2] = -(this._overrideSunNormalBias || 0.0001);
        _shadowParamsTmp[3] = 1.0;
      } else {
        out.uG4ShadowMatrix0 = this._overrideSunMat;
        out.uG4ShadowMatrix1 = this._overrideSunMat;
        _shadowParamsTmp[0] = this._overrideSunSize || 2048;
        _shadowParamsTmp[1] = this._overrideSunBias || 0.0006;
        _shadowParamsTmp[2] = 1e9;
        _shadowParamsTmp[3] = 1.0;
      }
      out.uG4ShadowParams = _shadowParamsTmp;
    } else if (g4?._sunMatrices?.[0]) {
      out.uG4ShadowMatrix0 = g4._sunMatrices[0];
      out.uG4ShadowMatrix1 = g4._sunMatrices[1] ?? g4._sunMatrices[0];
      _shadowParamsTmp[0] = g4._shadowSize || 1024;
      _shadowParamsTmp[1] = g4._fF?.[126] ? Math.max(g4._fF[126], 0.00045) : 0.00055;
      _shadowParamsTmp[2] = g4._fF?.[288] || 1e9;
      _shadowParamsTmp[3] = g4._shadowArea ? (g4._fF?.[127] ?? 1.0) : 0.0;
      out.uG4ShadowParams = _shadowParamsTmp;
    } else {
      out.uG4ShadowMatrix0 = _idMat4;
      out.uG4ShadowMatrix1 = _idMat4;
      _shadowParamsTmp[0] = 1024; _shadowParamsTmp[1] = 0.00055; _shadowParamsTmp[2] = 1e9; _shadowParamsTmp[3] = 0.0;
      out.uG4ShadowParams = _shadowParamsTmp;
    }
    out.uG4ShadowMap0 = _shadowSlice0;
    out.uG4ShadowMap1 = _shadowSlice1;

    // 4. Explicit ShaderMaterial / RawShaderMaterial user uniforms (if extraNames was empty)
    if (!compiled && mat.uniforms && mat.uniforms !== shaderUniforms) {
      for (const k of Object.keys(mat.uniforms)) out[k] = mat.uniforms[k];
    }
    return out;
  }

  _updateUniformsAndBindGroup(drawState, compiled, mergedUniforms, packUbo = true) {
    const d = this.device;
    const res = compiled.res;

    // 1. Pack UBO directly into pre-allocated ring views (ZERO TypedArray allocs, ZERO per-object GPUBuffer!)
    let uboOffset = 0;
    if (packUbo && compiled.hasUbo) {
      uboOffset = this._allocUboSlice(compiled.uboStride);
      this._uboRingBytes.fill(0, uboOffset, uboOffset + compiled.uboSize);
      packUniformsToUboViews(res.uniformLayout, mergedUniforms, this._uboRingDv, this._uboRingF32, this._uboRingU32, this._uboRingI32, uboOffset);
    }

    // 2. Fast steady-state BindGroup check + small per-drawState LRU cache for ping-pong passes (FFT/PostFX!)
    const tbs = res.textureBindings;
    const nTb = tbs ? tbs.length : 0;
    const shTexId = getShadowTexId(this._overrideSunTex ?? this.g4Renderer?._sunShadow);
    if (drawState.group2Bg && drawState.compiledRef === compiled && drawState.ringGen === this._uboRingGen && drawState.shTexId === shTexId) {
      let clean = true;
      const ids = drawState.texIds;
      const vers = drawState.texVers;
      for (let i = 0; i < nTb; i++) {
        const tb = tbs[i];
        const entry = mergedUniforms[tb.name];
        const texObj = tb.texBox ? tb.texBox.tex : (tb.texRef ?? (entry && typeof entry === 'object' && 'value' in entry ? entry.value : entry));
        if (texObj?.isShadowSlice) continue;
        const tid = texObj?.id ?? 0;
        let tver;
        if ((texObj?.isRenderTargetTexture || texObj?.isDepthTexture) && texObj.userData?._renderTarget) {
          const rtRec = this._rtCache.get(texObj.userData._renderTarget.id);
          if (!rtRec) { clean = false; break; }
          if (texObj.isDepthTexture || rtRec.isCube) tver = rtRec.rtGen;
          else tver = (rtRec.rtGen << 1) | (rtRec.colorSwapBits ? (rtRec.colorSwapBits[texObj.userData._attachmentIndex ?? 0] & 1) : 0);
        } else {
          const fastRec = texObj?._g4TexRec;
          const cachedUp = (fastRec && fastRec.mgr === this) ? fastRec : (tid > 0 ? this._textureCache.get(tid) : null);
          if (cachedUp && cachedUp.version !== (texObj.version ?? 0)) {
            const prevGen = cachedUp.viewGen;
            const up = this._uploadThreeTexture(texObj);
            if (up && up.viewGen === prevGen && ids[i] === tid) continue;
          }
          tver = cachedUp?.viewGen ?? (texObj?.version ?? 0);
        }
        if (ids[i] !== tid || vers[i] !== tver) { clean = false; break; }
      }
      if (clean) return uboOffset;
    }

    const resolvedTex = new Array(nTb);
    const texIds = new Int32Array(nTb);
    const texVers = new Int32Array(nTb);
    let bgKey = `${shTexId}`;
    for (let i = 0; i < nTb; i++) {
      const tb = tbs[i];
      const entry = mergedUniforms[tb.name];
      const texObj = tb.texBox ? tb.texBox.tex : (tb.texRef ?? (entry && typeof entry === 'object' && 'value' in entry ? entry.value : entry));
      if (texObj?.isShadowSlice) {
        const view = this._overrideSunView ?? this.g4Renderer?._sunSlices?.[texObj.slice] ?? this._fallbackViews.depth;
        resolvedTex[i] = { tb, view, sampler: this._overrideSunReversed ? this._samplerCmpGE : this._samplerCmp };
        texIds[i] = -1 - texObj.slice;
        texVers[i] = shTexId;
        bgKey += `|s${texObj.slice}`;
        continue;
      }
      const up = texObj?.isTexture ? this._uploadThreeTexture(texObj) : null;
      const view = up?.view ?? ((tb.isComparison || tb.isDepth) ? this._fallbackViews.depth : this._fallbackViews[tb.dimension || '2d'] ?? this._fallbackViews['2d']);
      const cmpSamp = (texObj?.compareFunction === GreaterEqualCompare || this._overrideSunReversed) ? this._samplerCmpGE : this._samplerCmp;
      const sampler = tb.isComparison ? cmpSamp : (tb.nonFiltering ? this._samplerNearest : (up?.sampler ?? this._samplerLinear));
      resolvedTex[i] = { tb, view, sampler };
      texIds[i] = texObj?.id ?? 0;
      texVers[i] = up?.viewGen ?? (texObj?.version ?? 0);
      bgKey += `|${texIds[i]}:${texVers[i]}`;
    }

    if (drawState.compiledRef !== compiled || drawState.ringGen !== this._uboRingGen) {
      drawState.bgCache = new Map();
      drawState.selfBgCache = null;
    }
    let bg = drawState.bgCache?.get(bgKey);
    if (!bg) {
      const entries = [];
      if (compiled.hasUbo) {
        entries.push({ binding: res.uniformBinding?.binding ?? 0, resource: { buffer: this._uboRingBuf, offset: 0, size: compiled.uboSize } });
      }
      if (res.vertexPullLayout) {
        entries.push({ binding: res.vertexPullLayout.binding ?? 1, resource: { buffer: drawState.pullBuf } });
      }
      for (let i = 0; i < nTb; i++) {
        const { tb, view, sampler } = resolvedTex[i];
        entries.push({ binding: tb.textureBinding, resource: view });
        if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) {
          entries.push({ binding: tb.samplerBinding, resource: sampler });
        }
      }
      bg = d.createBindGroup({ layout: compiled.group2Bgl, entries });
      if (!drawState.bgCache) drawState.bgCache = new Map();
      if (drawState.bgCache.size >= 24) drawState.bgCache.clear();
      drawState.bgCache.set(bgKey, bg);
    }
    drawState.group2Bg = bg;
    drawState.bgKey = bgKey;
    drawState.compiledRef = compiled;
    drawState.ringGen = this._uboRingGen;
    drawState.shTexId = shTexId;
    drawState.texIds = texIds;
    drawState.texVers = texVers;
    drawState.resolvedTex = resolvedTex;
    return uboOffset;
  }

  _resolveCompiledFast(obj, geom, mat, renderer, sceneLightInfo, isDepthPass, isOffscreenRt = false, flipY = isOffscreenRt) {
    if (mat.isNodeMaterial) {
      const sunSh = sceneLightInfo?.sunLight?.shadow;
      const shTex = (!isDepthPass && obj?.receiveShadow && sunSh?.map?.depthTexture) ? sunSh.map.depthTexture : null;
      const fogType = sceneLightInfo?.fogType ?? null;
      const hasSunShadow = Boolean(shTex);
      const isInstanced = Boolean(obj?.isInstancedMesh);
      const hasInstanceColor = Boolean(isInstanced && obj?.instanceColor);
      if (!isDepthPass) {
        const hit = mat._g4TslHit;
        if (hit && hit.mgr === this && hit.ver === mat.version && hit.sh === hasSunShadow && hit.shTex === shTex && hit.fog === fogType && hit.inst === isInstanced && hit.ic === hasInstanceColor) {
          return hit.res;
        }
        const compiled = this._getOrCompileTsl(mat, {
          isQuadPass: false,
          isDepthPass: false,
          isInstanced,
          hasInstanceColor,
          scene: sceneLightInfo?.scene ?? null,
          renderer,
          hasSunShadow,
          sunShadowTex: shTex,
          fogType,
        });
        const res = { compiledOrProm: compiled, shaderUniforms: null };
        mat._g4TslHit = { mgr: this, ver: mat.version, sh: hasSunShadow, shTex, fog: fogType, inst: isInstanced, ic: hasInstanceColor, res };
        return res;
      }
      return {
        compiledOrProm: this._getOrCompileTsl(mat, {
          isQuadPass: false,
          isDepthPass: true,
          isInstanced,
          hasInstanceColor,
          scene: sceneLightInfo?.scene ?? null,
          renderer,
          hasSunShadow: false,
          sunShadowTex: null,
          fogType,
        }),
        shaderUniforms: null,
      };
    }
    const envTex = mat.envMap ?? sceneLightInfo?.scene?.environment ?? null;
    const hasEnvCube = Boolean(!isDepthPass && !mat.isShaderMaterial && !mat.isRawShaderMaterial && envTex?.isTexture && envTex.viewDimension === 'cube');
    const flags = (obj.isInstancedMesh ? 1 : 0)
      | (obj.instanceColor ? 2 : 0)
      | (obj.receiveShadow ? 4 : 0)
      | (renderer?.shadowMap?.enabled ? 8 : 0)
      | (sceneLightInfo?.hasSun ? 16 : 0)
      | (isDepthPass ? 32 : 0)
      | ((renderer?.toneMapping ?? 0) << 6)
      | ((sceneLightInfo?.fogType === 'exp2' ? 2 : sceneLightInfo?.fogType === 'linear' ? 1 : 0) << 10)
      | (isOffscreenRt ? (1 << 12) : 0)
      | (flipY ? (1 << 13) : 0)
      | (hasEnvCube ? (1 << 14) : 0)
      | (obj.isPoints ? (1 << 15) : 0);
    const cacheProp = isDepthPass ? '_g4DepthSpec' : isOffscreenRt ? '_g4RtSpec' : '_g4MainSpec';
    const oc = obj[cacheProp];
    if (oc && oc.mgr === this && oc.mat === mat && oc.matVer === mat.version && oc.geomId === geom.id && oc.flags === flags) {
      if (typeof oc.hit.compiledOrProm?.then === 'function') {
        const resolved = this._compiledCache.get(oc.hit.key);
        if (resolved && typeof resolved.then !== 'function') oc.hit.compiledOrProm = resolved;
      }
      return oc.hit;
    }
    const fKey = `${mat.id}:${mat.version}:${geom.id}:${flags}`;
    let hit = this._specCache.get(fKey);
    if (hit) {
      if (typeof hit.compiledOrProm?.then === 'function') {
        const resolved = this._compiledCache.get(hit.key);
        if (resolved && typeof resolved.then !== 'function') hit.compiledOrProm = resolved;
      }
      obj[cacheProp] = { mgr: this, mat, matVer: mat.version, geomId: geom.id, flags, hit };
      return hit;
    }
    const spec = this._buildCompileSpec(obj, geom, mat, renderer, sceneLightInfo, isDepthPass, isOffscreenRt, flipY);
    const compiledOrProm = this._getOrCompile(spec.key, spec.request, { isPointQuad: spec.isPointQuad, isFlipY: spec.isFlipY });
    hit = { key: spec.key, compiledOrProm, shaderUniforms: spec.shaderUniforms };
    this._specCache.set(fKey, hit);
    obj[cacheProp] = { mgr: this, mat, matVer: mat.version, geomId: geom.id, flags, hit };
    return hit;
  }

  /** Queue a single custom shadow caster (used both by main pass & offscreen RT passes when shadowMap updates). */
  queueShadowCaster(obj, geom, mat, camera, renderer, sceneLightInfo, topology = 'triangle-list', registerG4Shadow = true, flipY = false) {
    if (this.disposed || !geom?.attributes?.position) return;
    if (!obj.castShadow || !renderer?.shadowMap?.enabled) return;
    if (!obj.customDepthMaterial && (mat.transparent || mat.isShaderMaterial || mat.isRawShaderMaterial)) return;
    if (registerG4Shadow) this._ensureGelatinPasses(false, true);
    const dMat = obj.customDepthMaterial ?? mat;
    const { compiledOrProm: dComp, shaderUniforms: dUniforms } = this._resolveCompiledFast(obj, geom, dMat, renderer, sceneLightInfo, true, false, flipY);
    if (!dComp || dComp.then || !dComp.ok) return;
    let sState = (obj._g4ShMgr === this && obj._g4ShMatId === dMat.id && !obj._g4ShState?.destroyed) ? obj._g4ShState : null;
    if (!sState) {
      const skey = `sh:${obj.id}:${dMat.id}`;
      sState = this._objectDraws.get(skey);
      if (!sState || sState.destroyed) {
        sState = { objId: obj.id, obj, destroyed: false, vertexBufs: null, indexBuf: null, indexVer: '', pullBuf: null, pullVer: '', group2Bg: null, compiledRef: null, ringGen: 0, shTexId: -1, texIds: null, texVers: null, resolvedTex: null };
        this._objectDraws.set(skey, sState);
      } else {
        sState.obj = obj;
      }
      obj._g4ShMgr = this; obj._g4ShMatId = dMat.id; obj._g4ShState = sState;
    }
    this._syncVertexAndPullBuffers(sState, dComp, obj, geom);
    const sTotalElems = sState.indexCount > 0 ? sState.indexCount : sState.vertexCount;
    const sDrStart = Math.max(0, Math.min(sTotalElems, (geom?.drawRange?.start ?? 0) | 0));
    const sDrRaw = geom?.drawRange?.count ?? Infinity;
    const sDrCount = Math.max(0, Math.min(sTotalElems - sDrStart, Number.isFinite(sDrRaw) ? (sDrRaw | 0) : sTotalElems));
    if (sDrCount <= 0) return;
    if (!sState.group2Bg || sState.compiledRef !== dComp || sState.ringGen !== this._uboRingGen) {
      const sUniforms = this._buildMergedUniformValues(obj, dMat, dUniforms, camera, sceneLightInfo, dComp, renderer, null);
      this._updateUniformsAndBindGroup(sState, dComp, sUniforms, false);
    }
    this._shadowFrameQueue.push({
      compiled: dComp,
      drawState: sState,
      obj,
      mat: dMat,
      shaderUniforms: dUniforms,
      camera,
      sceneLightInfo,
      renderer,
      topology,
      drawStart: sDrStart,
      drawCount: sDrCount,
    });
    this._frameShadowCastSig += `${obj.id}:${sState.instanceCount}:${sDrStart}:${sDrCount},`;
  }

  /** Pre-allocate Three.js DirectionalLight.shadow.map + depthTexture before compileAsync so materials compile ONCE with shadows enabled! */
  ensureSunShadowTarget(sunLight, renderer = null) {
    if (this.disposed || !sunLight?.shadow) return null;
    const sh = sunLight.shadow;
    const maxDim = this.device.limits?.maxTextureDimension2D || 8192;
    const w = Math.min(maxDim, Math.max(256, (sh.mapSize?.width || 2048) | 0));
    const h = Math.min(maxDim, Math.max(256, (sh.mapSize?.height || w) | 0));
    const reversedDepth = Boolean(renderer?.reversedDepthBuffer);
    const depthFmt = reversedDepth || w > 2048 || h > 2048 ? 'depth32float' : 'depth16unorm';
    if (!sh.map || sh.map.width !== w || sh.map.height !== h || !sh.map.depthTexture) {
      let shadowMap = null;
      let depthTex = null;
      if (sh.shadowNode && typeof sh.shadowNode.setupRenderTarget === 'function' && renderer?._createRenderTarget) {
        try {
          const built = sh.shadowNode.setupRenderTarget(sh, {
            renderer,
            createRenderTarget: (rw, rh, opts) => renderer._createRenderTarget(rw, rh, opts),
          });
          shadowMap = built?.shadowMap ?? null;
          depthTex = built?.depthTexture ?? shadowMap?.depthTexture ?? null;
        } catch { /* fall back */ }
      }
      if (!shadowMap) {
        shadowMap = renderer?._createRenderTarget
          ? renderer._createRenderTarget(w, h, { count: 0, depthBuffer: true })
          : { id: -9000 - (sunLight.id | 0), width: w, height: h, textures: [], depthBuffer: true, depthTexture: null, dispose() {} };
      }
      if (!depthTex) {
        depthTex = new DepthTexture(w, h);
        depthTex.name = 'ShadowDepthTexture';
      }
      depthTex.compareFunction = reversedDepth ? GreaterEqualCompare : LessEqualCompare;
      depthTex.userData._renderTarget = shadowMap;
      shadowMap.depthTexture = depthTex;
      sh.map = shadowMap;
    }
    let rtRec = this._rtCache.get(sh.map.id);
    if (!rtRec || rtRec.width !== w || rtRec.height !== h || rtRec.depthFormat !== depthFmt) {
      if (rtRec) {
        for (const t of rtRec.colorTextures) this._retireGpuResource(t);
        this._retireGpuResource(rtRec.depthTexture);
      }
      const depthTexture = this.device.createTexture({
        size: [w, h, 1],
        format: depthFmt,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      const depthView = depthTexture.createView({ dimension: '2d' });
      rtRec = { width: w, height: h, colorFormats: [], colorTextures: [], colorViews: [], depthTexture, depthView, depthFormat: depthFmt };
      this._rtCache.set(sh.map.id, rtRec);
      sh.map.depthTexture.version++;
    }
    return { w, h, reversedDepth, depthFmt, rtRec };
  }

  /** Immediately render Three.js DirectionalLight.shadow.camera into a dedicated WebGPU shadow map (supports depth-only RT, non-square 8192x4096, and Reversed-Z!). */
  renderSunShadowsImmediate(sunLight, renderer = null) {
    if (this.disposed || !sunLight?.shadow?.camera || !this._shadowFrameQueue.length) return false;
    if (this._frameEncoder) this._flushFrameEncoder(false);
    const sh = sunLight.shadow;
    const sc = sh.camera;
    const alloc = this.ensureSunShadowTarget(sunLight, renderer);
    if (!alloc) return false;
    const { w, reversedDepth, depthFmt, rtRec } = alloc;

    if (reversedDepth) {
      sc.coordinateSystem = WebGPUCoordinateSystem;
      sc._reversedDepth = true;
      sc.updateProjectionMatrix();
    }
    sc.position.setFromMatrixPosition(sunLight.matrixWorld);
    _sunTargetTmp.setFromMatrixPosition(sunLight.target.matrixWorld);
    sc.lookAt(_sunTargetTmp);
    sc.updateMatrixWorld();
    sc.matrixWorldInverse.copy(sc.matrixWorld).invert();
    _sunVpTmp.multiplyMatrices(sc.projectionMatrix, sc.matrixWorldInverse);

    // Build WebGPU clip-space VP (`[0, 1]` or Reversed-Z `[1, 0]`)
    if (!this._overrideSunMat) this._overrideSunMat = new Float32Array(16);
    const src = _sunVpTmp.elements;
    this._overrideSunMat.set(src);
    if (sc.coordinateSystem !== WebGPUCoordinateSystem) {
      this._overrideSunMat[2] = (src[2] + src[3]) * 0.5;
      this._overrideSunMat[6] = (src[6] + src[7]) * 0.5;
      this._overrideSunMat[10] = (src[10] + src[11]) * 0.5;
      this._overrideSunMat[14] = (src[14] + src[15]) * 0.5;
    }
    // Three.js `shadow.matrix` = biasMatrix * proj_webgpu * view (maps world -> [0..1] XY GL-up, [0..1] Z WebGPU!)
    sh.matrix.elements.set(this._overrideSunMat);
    sh.matrix.premultiply(_shadowBiasMat);

    this._overrideSunTex = rtRec.depthTexture;
    this._overrideSunView = rtRec.depthView;
    this._overrideSunSize = w;
    this._overrideSunReversed = reversedDepth;
    this._overrideSunThreeMat = sh.matrix;
    this._overrideSunFlipY = Boolean(this._shadowFrameQueue.some((q) => q?.compiled?.isFlipY));
    this._overrideSunBias = this._overrideSunFlipY ? (sh.bias ?? -0.0004) : Math.max(0.00055, Math.abs(sh.bias || 0) * 1.6);
    this._overrideSunNormalBias = sh.normalBias ?? 0.0;

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: rtRec.depthView,
        depthClearValue: reversedDepth ? 0.0 : 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    this._executeShadowQueue(pass, { shadowViewProj: this._overrideSunMat, depthFormat: depthFmt, reversedDepth }, this._shadowFrameQueue);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    sh.needsUpdate = false;
    return true;
  }

  clearOverrideSunShadow() {
    this._overrideSunMat = null;
    this._overrideSunView = null;
    this._retireGpuResource(this._overrideSunTex);
    this._overrideSunTex = null;
    this._overrideSunSize = 0;
  }

  /** Reset shadow queue for an explicit shadowMap update pass (e.g. during offscreen RT render before resolve). */
  beginShadowUpdate() {
    this._shadowFrameQueue.length = 0;
    this._frameShadowCastSig = '';
    if (this.g4Renderer) this.g4Renderer._sunShadowInvalid = true;
  }

  /** Queue one custom-shader or TSL NodeMaterial object for rendering on the active Gelatin WebGPU frame (or offscreen MRT RT). */
  queueObject(obj, geom, mat, camera, renderer, sceneLightInfo, targetRt = null) {
    if (this.disposed || !geom?.attributes?.position) return null;
    const wantsShadowCast = Boolean(!targetRt && obj.castShadow && renderer?.shadowMap?.enabled && (obj.customDepthMaterial || (!mat.transparent && !mat.isShaderMaterial && !mat.isRawShaderMaterial)));
    if (!targetRt) this._ensureGelatinPasses(Boolean(mat.transparent), wantsShadowCast);

    const { compiledOrProm, shaderUniforms } = this._resolveCompiledFast(obj, geom, mat, renderer, sceneLightInfo, false, Boolean(targetRt));
    if (!compiledOrProm || typeof compiledOrProm.then === 'function' || !compiledOrProm.ok) {
      return null; // Still compiling async on frame 0; renderer will re-draw once ready
    }

    let drawState = (!targetRt && obj._g4DrawMgr === this && obj._g4DrawMatId === mat.id && !obj._g4DrawState?.destroyed)
      ? obj._g4DrawState
      : (targetRt && obj._g4RtDrawMgr === this && obj._g4RtDrawMatId === mat.id && obj._g4RtDrawTargetId === targetRt.id && !obj._g4RtDrawState?.destroyed)
        ? obj._g4RtDrawState
        : null;
    if (!drawState) {
      const objKey = `${obj.id}:${mat.id}:${targetRt?.id ?? 0}`;
      drawState = this._objectDraws.get(objKey);
      if (!drawState || drawState.destroyed) {
        drawState = { objId: obj.id, obj, destroyed: false, vertexBufs: null, indexBuf: null, indexVer: '', pullBuf: null, pullVer: '', group2Bg: null, compiledRef: null, ringGen: 0, shTexId: -1, texIds: null, texVers: null, resolvedTex: null };
        this._objectDraws.set(objKey, drawState);
      } else {
        drawState.obj = obj;
      }
      if (!targetRt) { obj._g4DrawMgr = this; obj._g4DrawMatId = mat.id; obj._g4DrawState = drawState; }
      else { obj._g4RtDrawMgr = this; obj._g4RtDrawMatId = mat.id; obj._g4RtDrawTargetId = targetRt.id; obj._g4RtDrawState = drawState; }
    }

    this._syncVertexAndPullBuffers(drawState, compiledOrProm, obj, geom);
    const totalElems = drawState.indexCount > 0 ? drawState.indexCount : drawState.vertexCount;
    const drStart = Math.max(0, Math.min(totalElems, (geom?.drawRange?.start ?? 0) | 0));
    const drRaw = geom?.drawRange?.count ?? Infinity;
    const drCount = Math.max(0, Math.min(totalElems - drStart, Number.isFinite(drRaw) ? (drRaw | 0) : totalElems));
    if (drCount <= 0) return null;
    const mergedUniforms = this._buildMergedUniformValues(obj, mat, shaderUniforms, camera, sceneLightInfo, compiledOrProm, renderer, targetRt);
    const uboOffset = this._updateUniformsAndBindGroup(drawState, compiledOrProm, mergedUniforms, true);

    const drawItem = {
      compiled: compiledOrProm,
      drawState,
      mat,
      geomId: geom.id,
      renderOrder: obj.renderOrder ?? 0,
      uboOffset,
      topology: compiledOrProm.isPointQuad ? 'triangle-list' : obj.isPoints ? 'point-list' : (obj.isLineSegments || obj.isLine) ? 'line-list' : 'triangle-list',
      drawStart: compiledOrProm.isPointQuad ? 0 : drStart,
      drawCount: compiledOrProm.isPointQuad ? 6 : drCount,
    };

    if (targetRt) return drawItem;

    if (mat.transparent) this._transparentFrameQueue.push(drawItem);
    else this._opaqueFrameQueue.push(drawItem);

    // Queue custom shadow caster pass (respects shadowMap.autoUpdate!)
    if (wantsShadowCast && (renderer.shadowMap.autoUpdate !== false || renderer.shadowMap.needsUpdate)) {
      this.queueShadowCaster(obj, geom, mat, camera, renderer, sceneLightInfo, drawItem.topology);
    }
    return drawItem;
  }

  /** Compile and execute a fullscreen `QuadMesh(NodeMaterial)` post-FX / MRT / swapchain pass (e.g. `norio/tokyo-platform`). */
  queueQuadPass(quadMesh, renderer, targetRt = null) {
    if (this.disposed || !quadMesh?.material) return null;
    const mat = quadMesh.material;
    if (!mat.isNodeMaterial) return null;

    const compiled = this._getOrCompileTsl(mat, { isQuadPass: true, renderer });
    if (!compiled || !compiled.ok) return null;

    const qId = quadMesh._quadId ?? (quadMesh._quadId = -(this._objectDraws.size + 1));
    const qKey = `quad:${qId}:${mat.id}:${targetRt?.id ?? 0}`;
    let drawState = this._objectDraws.get(qKey);
    if (!drawState) {
      drawState = { objId: qId, vertexBufs: [], indexBuf: null, indexVer: '', pullBuf: null, pullVer: '', group2Bg: null, texSig: '', compiledRef: null, ringGen: 0 };
      this._objectDraws.set(qKey, drawState);
    }

    this._syncVertexAndPullBuffers(drawState, compiled, quadMesh, null);
    const mergedUniforms = this._buildMergedUniformValues(null, mat, null, quadMesh.camera, null, compiled, renderer, targetRt);
    const uboOffset = this._updateUniformsAndBindGroup(drawState, compiled, mergedUniforms);

    const drawItem = { compiled, drawState, mat, geomId: -1, uboOffset, topology: 'triangle-list' };
    if (targetRt) {
      this.renderToRenderTarget(targetRt, [drawItem], renderer?._clearColor, renderer?._clearAlpha ?? 1, renderer?._activeCubeFace ?? 0, Boolean(renderer?.reversedDepthBuffer));
    } else {
      this.renderQuadToSwapchain(drawItem, renderer?._clearColor, renderer?._clearAlpha ?? 1);
    }
    return drawItem;
  }

  /** Render a fullscreen QuadMesh pass directly into the WebGPU canvas swapchain (`renderer.setRenderTarget(null); quad.render(renderer)`). */
  renderQuadToSwapchain(item, clearColor, clearAlpha = 1) {
    if (this.disposed || !item?.drawState?.group2Bg) return;
    const g4 = this.g4Renderer;
    const ctx = g4?.context ?? g4?.ctx;
    if (!ctx) return;
    if (item.drawState.ringGen !== this._uboRingGen) {
      const entries = [];
      if (item.compiled.hasUbo) entries.push({ binding: item.compiled.res.uniformBinding?.binding ?? 0, resource: { buffer: this._uboRingBuf, offset: 0, size: item.compiled.uboSize } });
      if (item.compiled.res.vertexPullLayout) entries.push({ binding: item.compiled.res.vertexPullLayout.binding ?? 1, resource: { buffer: item.drawState.pullBuf } });
      for (const { tb, view, sampler } of item.drawState.resolvedTex ?? []) {
        entries.push({ binding: tb.textureBinding, resource: view });
        if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) entries.push({ binding: tb.samplerBinding, resource: sampler });
      }
      item.drawState.group2Bg = this.device.createBindGroup({ layout: item.compiled.group2Bgl, entries });
      item.drawState.ringGen = this._uboRingGen;
    }
    const swapFmt = g4.swapFormat || g4.fmt || 'bgra8unorm';
    let pipe = item.drawState.cachedSwapPipe;
    if (!pipe || item.drawState.swapPipeFmt !== swapFmt || item.drawState.swapPipeComp !== item.compiled) {
      pipe = this._getPipeline(item.compiled, {
        colorFormats: [swapFmt],
        sampleCount: 1,
        depthFormat: null,
        depthWrite: false,
        depthCompare: 'always',
        cullMode: 'none',
        blend: mapBlendState(item.mat),
        topology: 'triangle-list',
      });
      item.drawState.cachedSwapPipe = pipe;
      item.drawState.swapPipeFmt = swapFmt;
      item.drawState.swapPipeComp = item.compiled;
    }
    const view = ctx.getCurrentTexture().createView();
    const enc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
    let tsWrites;
    if (this._trackTimestamp && this._tsQuerySet && !this._tsMapping) {
      tsWrites = this._frameTsBeginWritten
        ? { querySet: this._tsQuerySet, endOfPassWriteIndex: 1 }
        : { querySet: this._tsQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
      this._frameTsBeginWritten = true;
      this._frameTsEndWritten = true;
    }
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: { r: clearColor?.r ?? 0, g: clearColor?.g ?? 0, b: clearColor?.b ?? 0, a: clearAlpha },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      ...(tsWrites ? { timestampWrites: tsWrites } : {}),
    });
    pass.setBindGroup(0, this.emptyBg);
    pass.setBindGroup(1, this.emptyBg);
    pass.setPipeline(pipe);
    if (item.compiled.hasUbo) { _dynOfs[0] = item.uboOffset ?? 0; pass.setBindGroup(2, item.drawState.group2Bg, _dynOfs); }
    else pass.setBindGroup(2, item.drawState.group2Bg);
    pass.draw(3, 1, 0, 0);
    pass.end();
    // Submit ALL batched offscreen render passes + final swapchain present in ONE single writeBuffer + queue.submit!
    this._flushFrameEncoder(true);
  }

  /** Render a fullscreen RawShaderMaterial/ShaderMaterial Mesh directly into the WebGPU canvas swapchain (e.g. PostFX composite). */
  renderFullscreenMeshToSwapchain(mesh, camera, renderer) {
    if (this.disposed || !mesh?.material || !mesh.geometry?.attributes?.position) return false;
    const g4 = this.g4Renderer;
    const ctx = g4?.context ?? g4?.ctx;
    if (!ctx) return false;
    const mat = mesh.material;
    const geom = mesh.geometry;
    const { compiledOrProm, shaderUniforms } = this._resolveCompiledFast(mesh, geom, mat, renderer, null, false, false, false);
    if (!compiledOrProm || typeof compiledOrProm.then === 'function' || !compiledOrProm.ok) return false;

    const sKey = `swapfs:${mesh.id}:${mat.id}`;
    let ds = this._objectDraws.get(sKey);
    if (!ds) {
      ds = { objId: -(mesh.id + 100000), vertexBufs: null, indexBuf: null, indexVer: '', pullBuf: null, pullVer: '', group2Bg: null, compiledRef: null, ringGen: 0, shTexId: -1, texIds: null, texVers: null, resolvedTex: null };
      this._objectDraws.set(sKey, ds);
    }
    this._syncVertexAndPullBuffers(ds, compiledOrProm, mesh, geom);
    const mergedUniforms = this._buildMergedUniformValues(mesh, mat, shaderUniforms, camera, null, compiledOrProm, renderer, null);
    const uboOffset = this._updateUniformsAndBindGroup(ds, compiledOrProm, mergedUniforms, true);
    if (!ds.group2Bg) return false;
    if (ds.ringGen !== this._uboRingGen) {
      const entries = [];
      if (compiledOrProm.hasUbo) entries.push({ binding: compiledOrProm.res.uniformBinding?.binding ?? 0, resource: { buffer: this._uboRingBuf, offset: 0, size: compiledOrProm.uboSize } });
      if (compiledOrProm.res.vertexPullLayout) entries.push({ binding: compiledOrProm.res.vertexPullLayout.binding ?? 1, resource: { buffer: ds.pullBuf } });
      for (const { tb, view, sampler } of ds.resolvedTex ?? []) {
        entries.push({ binding: tb.textureBinding, resource: view });
        if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) entries.push({ binding: tb.samplerBinding, resource: sampler });
      }
      ds.group2Bg = this.device.createBindGroup({ layout: compiledOrProm.group2Bgl, entries });
      ds.ringGen = this._uboRingGen;
    }
    const swapFmt = g4.swapFormat || g4.fmt || 'bgra8unorm';
    let pipe = ds.cachedSwapPipe;
    if (!pipe || ds.swapPipeFmt !== swapFmt || ds.swapPipeComp !== compiledOrProm || ds.swapPipeMatVer !== mat.version) {
      pipe = this._getPipeline(compiledOrProm, {
        colorFormats: [swapFmt],
        sampleCount: 1,
        depthFormat: null,
        depthWrite: false,
        depthCompare: 'always',
        cullMode: 'none',
        blend: mapBlendState(mat),
        topology: 'triangle-list',
        frontFace: 'ccw',
      });
      ds.cachedSwapPipe = pipe;
      ds.swapPipeFmt = swapFmt;
      ds.swapPipeComp = compiledOrProm;
      ds.swapPipeMatVer = mat.version;
    }
    const view = ctx.getCurrentTexture().createView();
    const enc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
    const cc = renderer?._clearColor;
    const ca = renderer?._clearAlpha ?? 1;
    let tsWrites;
    if (this._trackTimestamp && this._tsQuerySet && !this._tsMapping) {
      tsWrites = this._frameTsBeginWritten
        ? { querySet: this._tsQuerySet, endOfPassWriteIndex: 1 }
        : { querySet: this._tsQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
      this._frameTsBeginWritten = true;
      this._frameTsEndWritten = true;
    }
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: { r: cc?.r ?? 0, g: cc?.g ?? 0, b: cc?.b ?? 0, a: ca },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      ...(tsWrites ? { timestampWrites: tsWrites } : {}),
    });
    pass.setBindGroup(0, this.emptyBg);
    pass.setBindGroup(1, this.emptyBg);
    pass.setPipeline(pipe);
    if (compiledOrProm.hasUbo) { _dynOfs[0] = uboOffset; pass.setBindGroup(2, ds.group2Bg, _dynOfs); }
    else pass.setBindGroup(2, ds.group2Bg);
    for (let b = 0; b < ds.vertexBufs.length; b++) {
      const vb = ds.vertexBufs[b];
      pass.setVertexBuffer(b, vb.shared ? (vb.isWhite ? this._sharedWhiteVBuf : this._sharedZeroVBuf) : vb.buf);
    }
    if (ds.indexCount > 0 && ds.indexBuf) {
      pass.setIndexBuffer(ds.indexBuf, ds.indexFormat || 'uint32');
      pass.drawIndexed(ds.indexCount, ds.instanceCount, 0, 0, 0);
    } else {
      pass.draw(ds.vertexCount, ds.instanceCount, 0, 0);
    }
    pass.end();
    this._flushFrameEncoder(true);
    return true;
  }

  endFrameSync() {
    if (this._frameShadowCastSig !== this._lastShadowCastSig) {
      this._lastShadowCastSig = this._frameShadowCastSig;
      if (this.g4Renderer) this.g4Renderer._sunShadowInvalid = true;
    }
  }

  _executeQueue(pass, queue, colorFormat, sampleCount) {
    if (!queue.length) return;
    const isOpaque = queue === this._opaqueFrameQueue;
    // Sort opaque queue: BackSide skyboxes LAST for Hardware Early-Z rejection, and group by (compiled.cid, geomId) to kill redundant setPipeline/setVertexBuffer switches!
    if (isOpaque && queue.length > 1) {
      queue.sort((a, b) => {
        const aSky = a.mat.side === BackSide ? 1 : 0;
        const bSky = b.mat.side === BackSide ? 1 : 0;
        if (aSky !== bSky) return aSky - bSky;
        if (a.compiled.cid !== b.compiled.cid) return a.compiled.cid - b.compiled.cid;
        return (a.geomId ?? 0) - (b.geomId ?? 0);
      });
    } else if (!isOpaque && queue.length > 1) {
      queue.sort((a, b) => (a.renderOrder ?? 0) - (b.renderOrder ?? 0));
    }

    const g4 = this.g4Renderer;
    const liveShadowPatch = (this._overrideSunView && this._overrideSunMat)
      ? {
          uG4ShadowMatrix0: this._overrideSunMat,
          uG4ShadowMatrix1: this._overrideSunMat,
          uG4ShadowParams: [this._overrideSunSize || 2048, this._overrideSunBias || 0.0006, 1e9, 1.0],
        }
      : (g4?._sunMatrices?.[0]
        ? {
            uG4ShadowMatrix0: g4._sunMatrices[0],
            uG4ShadowMatrix1: g4._sunMatrices[1] ?? g4._sunMatrices[0],
            uG4ShadowParams: [
              g4._shadowSize || 1024,
              g4._fF?.[126] ? Math.max(g4._fF[126], 0.00045) : 0.00055,
              g4._fF?.[288] || 1e9,
              g4._shadowArea ? (g4._fF?.[127] ?? 1.0) : 0.0,
            ],
          }
        : null);

    // Patch live current-frame shadow matrices into CPU ring slice BEFORE 1 single bulk writeBuffer!
    if (liveShadowPatch) {
      for (let i = 0; i < queue.length; i++) {
        const { compiled, uboOffset } = queue[i];
        if (!compiled.hasUbo || !compiled.res.uniformLayout?.length) continue;
        let shadowFields = compiled._shadowFields;
        if (shadowFields === undefined) {
          shadowFields = compiled.res.uniformLayout.filter((f) => f.name === 'uG4ShadowMatrix0' || f.name === 'uG4ShadowMatrix1' || f.name === 'uG4ShadowParams');
          compiled._shadowFields = shadowFields.length ? shadowFields : null;
        }
        if (shadowFields) {
          packUniformsToUboViews(shadowFields, liveShadowPatch, this._uboRingDv, this._uboRingF32, this._uboRingU32, this._uboRingI32, uboOffset);
        }
      }
    }
    this._flushUboRing();

    pass.setBindGroup(0, this.emptyBg);
    pass.setBindGroup(1, this.emptyBg);
    let lastPipe = null;
    let lastIdxBuf = null;
    let lastVBufs = null;
    for (let i = 0; i < queue.length; i++) {
      const { compiled, drawState, mat, uboOffset, topology } = queue[i];
      if (!drawState.group2Bg) continue;
      if (drawState.ringGen !== this._uboRingGen) {
        const entries = [];
        if (compiled.hasUbo) entries.push({ binding: compiled.res.uniformBinding?.binding ?? 0, resource: { buffer: this._uboRingBuf, offset: 0, size: compiled.uboSize } });
        if (compiled.res.vertexPullLayout) entries.push({ binding: compiled.res.vertexPullLayout.binding ?? 1, resource: { buffer: drawState.pullBuf } });
        for (const { tb, view, sampler } of drawState.resolvedTex ?? []) {
          entries.push({ binding: tb.textureBinding, resource: view });
          if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) entries.push({ binding: tb.samplerBinding, resource: sampler });
        }
        drawState.group2Bg = this.device.createBindGroup({ layout: compiled.group2Bgl, entries });
        drawState.ringGen = this._uboRingGen;
      }
      let pipe = drawState.cachedPipe;
      if (!pipe || drawState.pipeFmt !== colorFormat || drawState.pipeMs !== sampleCount || drawState.pipeMatVer !== mat.version || drawState.pipeComp !== compiled) {
        pipe = this._getPipeline(compiled, {
          colorFormats: [colorFormat],
          sampleCount,
          depthFormat: 'depth32float',
          depthWrite: !compiled.isQuadPass && mat.depthWrite !== false && (!mat.transparent || mat.depthFunc === AlwaysDepth),
          depthCompare: (compiled.isQuadPass || mat.depthTest === false || mat.depthFunc === AlwaysDepth) ? 'always' : 'greater-equal',
          cullMode: compiled.isQuadPass ? 'none' : mapCullMode(mat),
          blend: mapBlendState(mat),
          topology,
        });
        drawState.cachedPipe = pipe;
        drawState.pipeFmt = colorFormat;
        drawState.pipeMs = sampleCount;
        drawState.pipeMatVer = mat.version;
        drawState.pipeComp = compiled;
      }
      if (pipe !== lastPipe) { pass.setPipeline(pipe); lastPipe = pipe; }
      if (compiled.hasUbo) { _dynOfs[0] = uboOffset; pass.setBindGroup(2, drawState.group2Bg, _dynOfs); }
      else pass.setBindGroup(2, drawState.group2Bg);
      if (drawState.vertexBufs !== lastVBufs) {
        for (let b = 0; b < drawState.vertexBufs.length; b++) {
          const vb = drawState.vertexBufs[b];
          pass.setVertexBuffer(b, vb.shared ? (vb.isWhite ? this._sharedWhiteVBuf : this._sharedZeroVBuf) : vb.buf);
        }
        lastVBufs = drawState.vertexBufs;
      }
      if (drawState.indexCount > 0 && drawState.indexBuf) {
        if (drawState.indexBuf !== lastIdxBuf) { pass.setIndexBuffer(drawState.indexBuf, drawState.indexFormat || 'uint32'); lastIdxBuf = drawState.indexBuf; }
        const cnt = queue[i].drawCount ?? drawState.indexCount;
        if (cnt > 0) pass.drawIndexed(cnt, drawState.instanceCount, queue[i].drawStart ?? 0, 0, 0);
      } else {
        const cnt = queue[i].drawCount ?? drawState.vertexCount;
        if (cnt > 0) pass.draw(cnt, drawState.instanceCount, queue[i].drawStart ?? 0, 0);
      }
    }
  }

  _executeShadowQueue(pass, ctx, queue) {
    if (!queue.length) return;
    const svp = ctx?.shadowViewProj;
    let hasProj = false;
    if (svp && svp.length >= 16) {
      // Convert WebGPU [0,1] ortho shadowViewProj -> OpenGL [-1,1] so glsl-bridge's opengl-to-webgpu remap restores [0,1] bit-identically!
      const pe = _glShadowProj.elements;
      pe.set(svp);
      pe[2] = 2 * svp[2] - svp[3];
      pe[6] = 2 * svp[6] - svp[7];
      pe[10] = 2 * svp[10] - svp[11];
      pe[14] = 2 * svp[14] - svp[15];
      hasProj = true;
    }

    // Pack all shadow casters for this cascade contiguously into shared dynamic UBO ring -> 1 single writeBuffer!
    const offsets = new Uint32Array(queue.length);
    for (let i = 0; i < queue.length; i++) {
      const { compiled, drawState, obj, mat, shaderUniforms, camera, sceneLightInfo, renderer } = queue[i];
      const sUniforms = this._buildMergedUniformValues(obj, mat, shaderUniforms, camera, sceneLightInfo, compiled, renderer, null);
      this._updateUniformsAndBindGroup(drawState, compiled, sUniforms, false);
      if (!compiled.hasUbo) continue;
      const off = this._allocUboSlice(compiled.uboStride);
      offsets[i] = off;
      this._uboRingBytes.fill(0, off, off + compiled.uboSize);
      if (hasProj) {
        const mw = obj?.matrixWorld ?? _idMat4;
        sUniforms.viewMatrix = _idMat4;
        sUniforms.modelMatrix = mw;
        sUniforms.modelWorldMatrix = mw;
        sUniforms.modelViewMatrix = mw;
        sUniforms.projectionMatrix = compiled.isTsl ? svp : _glShadowProj;
      }
      packUniformsToUboViews(compiled.res.uniformLayout, sUniforms, this._uboRingDv, this._uboRingF32, this._uboRingU32, this._uboRingI32, off);
    }
    this._flushUboRing();

    const shDepthFmt = ctx?.depthFormat || 'depth16unorm';
    const shDepthCmp = ctx?.reversedDepth ? 'greater-equal' : 'less-equal';
    pass.setBindGroup(0, this.emptyBg);
    pass.setBindGroup(1, this.emptyBg);
    let lastPipe = null;
    let lastIdxBuf = null;
    let lastVBufs = null;
    for (let i = 0; i < queue.length; i++) {
      const { compiled, drawState, mat, topology } = queue[i];
      if (!drawState.group2Bg) continue;
      if (drawState.ringGen !== this._uboRingGen) {
        const entries = [];
        if (compiled.hasUbo) entries.push({ binding: compiled.res.uniformBinding?.binding ?? 0, resource: { buffer: this._uboRingBuf, offset: 0, size: compiled.uboSize } });
        if (compiled.res.vertexPullLayout) entries.push({ binding: compiled.res.vertexPullLayout.binding ?? 1, resource: { buffer: drawState.pullBuf } });
        for (const { tb, view, sampler } of drawState.resolvedTex ?? []) {
          entries.push({ binding: tb.textureBinding, resource: view });
          if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) entries.push({ binding: tb.samplerBinding, resource: sampler });
        }
        drawState.group2Bg = this.device.createBindGroup({ layout: compiled.group2Bgl, entries });
        drawState.ringGen = this._uboRingGen;
      }
      const pipe = this._getPipeline(compiled, {
        colorFormats: [],
        sampleCount: 1,
        depthFormat: shDepthFmt,
        depthWrite: true,
        depthCompare: shDepthCmp,
        cullMode: (compiled.isTsl || compiled.isFlipY) ? mapShadowCullMode(mat) : mapCullMode(mat),
        blend: undefined,
        topology,
        alphaTestDepth: (mat.alphaTest ?? 0) > 0,
        frontFace: compiled.isFlipY ? 'cw' : 'ccw',
      });
      if (pipe !== lastPipe) { pass.setPipeline(pipe); lastPipe = pipe; }
      if (compiled.hasUbo) { _dynOfs[0] = offsets[i]; pass.setBindGroup(2, drawState.group2Bg, _dynOfs); }
      else pass.setBindGroup(2, drawState.group2Bg);
      if (drawState.vertexBufs !== lastVBufs) {
        for (let b = 0; b < drawState.vertexBufs.length; b++) {
          const vb = drawState.vertexBufs[b];
          pass.setVertexBuffer(b, vb.shared ? (vb.isWhite ? this._sharedWhiteVBuf : this._sharedZeroVBuf) : vb.buf);
        }
        lastVBufs = drawState.vertexBufs;
      }
      if (drawState.indexCount > 0 && drawState.indexBuf) {
        if (drawState.indexBuf !== lastIdxBuf) { pass.setIndexBuffer(drawState.indexBuf, drawState.indexFormat || 'uint32'); lastIdxBuf = drawState.indexBuf; }
        const cnt = queue[i].drawCount ?? drawState.indexCount;
        if (cnt > 0) pass.drawIndexed(cnt, drawState.instanceCount, queue[i].drawStart ?? 0, 0, 0);
      } else {
        const cnt = queue[i].drawCount ?? drawState.vertexCount;
        if (cnt > 0) pass.draw(cnt, drawState.instanceCount, queue[i].drawStart ?? 0, 0);
      }
    }
  }

  // --- Offscreen MRT WebGLRenderTarget (`count: N`) & Async/Sync Readback ---

  disposeTexture(tex) {
    if (!tex) return;
    if (tex._g4TexRec?.mgr === this) tex._g4TexRec = null;
    const rec = this._textureCache.get(tex.id);
    if (!rec) return;
    this._textureCache.delete(tex.id);
    if (rec.owned) {
      if (this._frameEncoder) this._flushFrameEncoder(false);
      this._retireGpuResource(rec.texture);
    }
  }

  disposeRenderTarget(rt) {
    if (!rt) return;
    const rec = this._rtCache.get(rt.id);
    if (!rec) return;
    if (rec.pendingClear) { rec.pendingClear = null; this._pendingClearRecs.delete(rec); }
    if (this._frameEncoder) this._flushFrameEncoder(false);
    this._rtCache.delete(rt.id);
    this._destroyRtRec(rec, false);
  }

  _destroyRtRec(rec, immediate = false) {
    if (!rec) return;
    for (const t of rec.colorTextures ?? []) this._retireGpuResource(t, immediate);
    for (const t of rec.msaaColorTextures ?? []) this._retireGpuResource(t, immediate);
    for (const t of rec.readColorTextures ?? []) this._retireGpuResource(t, immediate);
    this._retireGpuResource(rec.depthTexture, immediate);
    this._retireGpuResource(rec.msaaDepthTexture, immediate);
    this._retireGpuResource(rec.readDepthTexture, immediate);
  }

  _ensureRenderTargetGpu(rt) {
    let rec = this._rtCache.get(rt.id);
    const w = Math.max(1, rt.width | 0), h = Math.max(1, rt.height | 0);
    const count = rt.textures ? rt.textures.length : 0;
    const isCube = Boolean(rt.isCubeRenderTarget);
    const samples = (!isCube && (rt.samples | 0) > 1) ? 4 : 1;
    const maxMips = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const wantMips = isCube
      ? wantsMipChain(rt.texture)
      : (rt.textures ?? []).some((t) => wantsMipChain(t));
    const mipLevels = wantMips
      ? (isCube && Array.isArray(rt.texture?.mipmaps) && rt.texture.mipmaps.length > 1
        ? Math.min(rt.texture.mipmaps.length, maxMips)
        : maxMips)
      : 1;
    if (rec && rec.width === w && rec.height === h && rec.colorTextures.length === count
      && Boolean(rec.isCube) === isCube && (rec.mipLevels || 1) === mipLevels && (rec.samples || 1) === samples) {
      return rec;
    }

    if (rec) {
      if (this._frameEncoder) this._flushFrameEncoder(false);
      this._destroyRtRec(rec);
    }

    const d = this.device;
    const colorFormats = [];
    const colorTextures = [];
    const colorViews = [];
    const colorMip0Views = [];
    const msaaColorTextures = [];
    const msaaColorViews = [];
    let cubeView = null;
    let faceViews = null;
    const isPow2 = (w & (w - 1)) === 0 && (h & (h - 1)) === 0;
    const colorComputeMip = [];
    for (let i = 0; i < count; i++) {
      const fmt = rtTextureGpuFormat(rt.textures[i], d);
      // 1 = pow2 4-mip workgroup compute shader; 2 = non-pow2 bilinear compute shader (rgba16float baseline STORAGE_BINDING!)
      const csMipMode = (!isCube && mipLevels > 1 && fmt === 'rgba16float') ? (isPow2 ? 1 : 2) : 0;
      colorComputeMip.push(csMipMode);
      const tex = d.createTexture({
        size: [w, h, isCube ? 6 : 1],
        mipLevelCount: mipLevels,
        format: fmt,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | (csMipMode ? GPUTextureUsage.STORAGE_BINDING : 0),
      });
      colorFormats.push(fmt);
      colorTextures.push(tex);
      if (isCube && i === 0) {
        cubeView = tex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: mipLevels, baseArrayLayer: 0, arrayLayerCount: 6 });
        faceViews = Array.from({ length: 6 }, (_, f) => tex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: f, arrayLayerCount: 1 }));
        colorViews.push(faceViews[0]);
        colorMip0Views.push(faceViews[0]);
      } else {
        colorViews.push(tex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: mipLevels }));
        colorMip0Views.push(tex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 }));
      }
      if (samples > 1) {
        const mTex = d.createTexture({
          size: [w, h, 1],
          sampleCount: samples,
          format: fmt,
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        msaaColorTextures.push(mTex);
        msaaColorViews.push(mTex.createView());
      } else {
        msaaColorTextures.push(null);
        msaaColorViews.push(null);
      }
    }
    let depthTexture = null, depthView = null, msaaDepthTexture = null, msaaDepthView = null;
    if (rt.depthBuffer !== false) {
      depthTexture = d.createTexture({
        size: [w, h, 1],
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
      });
      depthView = depthTexture.createView();
      if (samples > 1) {
        msaaDepthTexture = d.createTexture({
          size: [w, h, 1],
          sampleCount: samples,
          format: 'depth32float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        msaaDepthView = msaaDepthTexture.createView();
      }
    }
    rec = {
      width: w, height: h, samples, colorFormats, colorComputeMip, colorTextures, colorViews, colorMip0Views,
      msaaColorTextures, msaaColorViews,
      readColorTextures: new Array(count).fill(null), readColorViews: new Array(count).fill(null),
      readColorMip0Views: new Array(count).fill(null), colorSwapBits: new Uint8Array(count),
      depthTexture, depthView, msaaDepthTexture, msaaDepthView, readDepthTexture: null, readDepthView: null,
      isCube, cubeView, faceViews, mipLevels, mipCaches: new Array(Math.max(1, count)).fill(null), depthResolveBg: null,
      rtFmtKey: `${colorFormats.join(',')}|s${samples}`,
      rtGen: (rec?.rtGen ?? 0) + 1, initialized: false, isGlFlipY: false, pendingClear: null,
    };
    this._rtCache.set(rt.id, rec);
    rt._g4OnDispose = () => this.disposeRenderTarget(rt);
    // Bump attachment texture versions so downstream bindGroups (e.g. OIT resolve) pick up resized views!
    for (let i = 0; i < count; i++) { if (rt.textures[i]) rt.textures[i].version++; }
    if (rt.depthTexture) rt.depthTexture.version++;
    return rec;
  }

  _flushPendingClear(rec, enc) {
    const pc = rec?.pendingClear;
    if (!pc) return;
    rec.pendingClear = null;
    this._pendingClearRecs.delete(rec);
    const cv = { r: pc.r, g: pc.g, b: pc.b, a: pc.a };
    const colorAttachments = [];
    if (rec.colorTextures.length > 0) {
      for (let i = 0; i < rec.colorTextures.length; i++) {
        if (rec.samples > 1) {
          colorAttachments.push({
            view: rec.msaaColorViews[i],
            resolveTarget: rec.colorMip0Views[i],
            clearValue: cv,
            loadOp: pc.color ? 'clear' : 'load',
            storeOp: 'store',
          });
        } else {
          colorAttachments.push({
            view: rec.colorMip0Views[i],
            clearValue: cv,
            loadOp: pc.color ? 'clear' : 'load',
            storeOp: 'store',
          });
        }
      }
    }
    const dView = rec.samples > 1 ? rec.msaaDepthView : rec.depthView;
    const dClear = pc.reversedDepth ? 0.0 : 1.0;
    const pass = enc.beginRenderPass({
      colorAttachments,
      ...(dView ? {
        depthStencilAttachment: { view: dView, depthClearValue: dClear, depthLoadOp: (pc.depth || !rec.initialized) ? 'clear' : 'load', depthStoreOp: 'store' },
      } : {}),
    });
    pass.end();
    if (pc.depth && rec.samples > 1 && rec.depthView) {
      const dp = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: rec.depthView, depthClearValue: dClear, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      dp.end();
    }
    rec.initialized = true;
  }

  /** Explicitly clear an offscreen RenderTarget (color and/or depth). Non-cube clears are deferred and folded into the next render pass's loadOp='clear' to avoid redundant MSAA clear+reload bandwidth! */
  clearRenderTarget(rt, clearColor, clearAlpha = 1, clearColorFlag = true, clearDepthFlag = true, activeCubeFace = 0, reversedDepth = false) {
    if (this.disposed || !rt) return;
    const rec = this._ensureRenderTargetGpu(rt);
    if (!rec.isCube) {
      const r = clearColor?.r ?? 0, g = clearColor?.g ?? 0, b = clearColor?.b ?? 0;
      if (rec.pendingClear) {
        if (clearColorFlag) { rec.pendingClear.color = true; rec.pendingClear.r = r; rec.pendingClear.g = g; rec.pendingClear.b = b; rec.pendingClear.a = clearAlpha; }
        if (clearDepthFlag) { rec.pendingClear.depth = true; rec.pendingClear.reversedDepth = Boolean(reversedDepth); }
      } else {
        rec.pendingClear = { color: Boolean(clearColorFlag), depth: Boolean(clearDepthFlag), r, g, b, a: clearAlpha, reversedDepth: Boolean(reversedDepth) };
      }
      this._pendingClearRecs.add(rec);
      if (!this._frameFlushQueued) {
        this._frameFlushQueued = true;
        queueMicrotask(() => { if (!this.disposed && (this._frameEncoder || this._pendingClearRecs.size > 0)) this._flushFrameEncoder(false); });
      }
      return;
    }
    const enc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
    const face = Math.max(0, Math.min(5, activeCubeFace | 0));
    const cv = { r: clearColor?.r ?? 0, g: clearColor?.g ?? 0, b: clearColor?.b ?? 0, a: clearAlpha };
    const colorAttachments = [];
    if (rec.colorTextures.length > 0 && rec.faceViews) {
      colorAttachments.push({ view: rec.faceViews[face], clearValue: cv, loadOp: clearColorFlag ? 'clear' : 'load', storeOp: 'store' });
    }
    const dView = rec.depthView;
    const dClear = reversedDepth ? 0.0 : 1.0;
    const pass = enc.beginRenderPass({
      colorAttachments,
      ...(dView ? {
        depthStencilAttachment: { view: dView, depthClearValue: dClear, depthLoadOp: (clearDepthFlag || !rec.initialized) ? 'clear' : 'load', depthStoreOp: 'store' },
      } : {}),
    });
    pass.end();
    rec.initialized = true;
  }

  /** Prefilter a captured CubeRenderTarget into a GGX hemispherical PMREM CubeRenderTarget (mip-0 U-flip + 64-128 sample GGX IS across all 6 faces!). */
  prefilterCubeToTarget(srcCubeTex, dstCubeRt) {
    if (this.disposed || !srcCubeTex || !dstCubeRt) return;
    if (this._frameEncoder) this._flushFrameEncoder(false);
    const srcRt = srcCubeTex.userData?._renderTarget;
    const srcRec = srcRt ? this._rtCache.get(srcRt.id) : null;
    const dstRec = this._ensureRenderTargetGpu(dstCubeRt);
    if (!srcRec?.colorTextures?.[0] || !dstRec?.colorTextures?.[0]) return;
    const d = this.device;
    const srcTex = srcRec.colorTextures[0];
    const dstTex = dstRec.colorTextures[0];
    const fmt = dstRec.colorFormats[0];
    if (!this._mipBgl) {
      this._mipMod = d.createShaderModule({ code: MIP_BLIT_WGSL });
      this._mipBgl = d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this._mipSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    }
    if (!this._pmremCopyMod) {
      this._pmremCopyMod = d.createShaderModule({ code: PMREM_COPY_FLIP_WGSL });
    }
    let copyPipe = this._pmremCopyPipes.get(fmt);
    if (!copyPipe) {
      copyPipe = d.createRenderPipeline({
        layout: d.createPipelineLayout({ bindGroupLayouts: [this._mipBgl] }),
        vertex: { module: this._pmremCopyMod, entryPoint: 'vs_pmrem' },
        fragment: { module: this._pmremCopyMod, entryPoint: 'fs_copy_flip', targets: [{ format: fmt }] },
      });
      this._pmremCopyPipes.set(fmt, copyPipe);
    }
    if (!this._pmremGgxBgl) {
      this._pmremGgxMod = d.createShaderModule({ code: PMREM_GGX_WGSL });
      this._pmremGgxBgl = d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: 'cube' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true } },
        ],
      });
      this._pmremUboBuf = d.createBuffer({ label: 'g4-bridge-pmrem-ubo', size: 64 * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    let ggxPipe = this._pmremGgxPipes.get(fmt);
    if (!ggxPipe) {
      ggxPipe = d.createRenderPipeline({
        layout: d.createPipelineLayout({ bindGroupLayouts: [this._pmremGgxBgl] }),
        vertex: { module: this._pmremGgxMod, entryPoint: 'vs_pmrem' },
        fragment: { module: this._pmremGgxMod, entryPoint: 'fs_ggx_fis', targets: [{ format: fmt }] },
      });
      this._pmremGgxPipes.set(fmt, ggxPipe);
    }
    let intPipe = this._pmremIntPipes.get(fmt);
    if (!intPipe) {
      intPipe = d.createRenderPipeline({
        layout: d.createPipelineLayout({ bindGroupLayouts: [this._pmremGgxBgl] }),
        vertex: { module: this._pmremGgxMod, entryPoint: 'vs_pmrem' },
        fragment: { module: this._pmremGgxMod, entryPoint: 'fs_ggx_integrate', targets: [{ format: fmt }] },
      });
      this._pmremIntPipes.set(fmt, intPipe);
    }

    const enc = d.createCommandEncoder();
    const size = Math.max(1, dstRec.width | 0);
    const mipCount = dstRec.mipLevels || 1;
    const srcMipCount = mipCount > 1 ? (Math.floor(Math.log2(size)) + 1) : 1;
    const srcMipCube = d.createTexture({
      size: [size, size, 6],
      mipLevelCount: srcMipCount,
      format: fmt,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    // Pass 1: Copy+U-flip all 6 faces of srcTex -> srcMipCube mip 0 (right-handed CubeCamera -> standard WebGPU cubemap!)
    for (let f = 0; f < 6; f++) {
      const srcFaceView = srcTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: f, arrayLayerCount: 1 });
      const dstM0View = srcMipCube.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: f, arrayLayerCount: 1 });
      const bg0 = d.createBindGroup({
        layout: this._mipBgl,
        entries: [{ binding: 0, resource: srcFaceView }, { binding: 1, resource: this._mipSamp }],
      });
      const p0 = enc.beginRenderPass({ colorAttachments: [{ view: dstM0View, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      p0.setPipeline(copyPipe); p0.setBindGroup(0, bg0); p0.draw(3); p0.end();
    }
    enc.copyTextureToTexture({ texture: srcMipCube, mipLevel: 0 }, { texture: dstTex, mipLevel: 0 }, [size, size, 6]);

    // Pass 2: Build full source mipmap chain & prefilter matching Three.js r187 PMREMGenerator
    // Sharp mips (lod <= maxLod - 3): 256-sample VNDF Filtered Importance Sampling; Rough mips: exact 16x16 all-texel integration!
    if (mipCount > 1) {
      if (srcMipCount > 1) this._encodeMipmaps(enc, srcMipCube, srcMipCount, fmt, 6);
      const maxLod = Math.max(1, mipCount - 1);
      const GGX_SAMPLES = 256;
      const INTEGRATION_SIZE = Math.min(16, size);
      const INTEGRATION_LEVELS = 3;
      const sourceLod = Math.max(0, Math.log2(size / INTEGRATION_SIZE));
      const uboStaging = new ArrayBuffer(64 * 256);
      const u32 = new Uint32Array(uboStaging);
      const f32 = new Float32Array(uboStaging);
      let slot = 0;
      const jobs = [];
      for (let m = 1; m < mipCount; m++) {
        const t = Math.min(1, m / maxLod);
        const rough = Math.max(0.0, 1.0 - Math.sqrt(Math.max(0, 1.0 - t)));
        const useIntegrate = m > maxLod - INTEGRATION_LEVELS;
        const sampleCount = useIntegrate ? INTEGRATION_SIZE : GGX_SAMPLES;
        const lodParam = useIntegrate
          ? sourceLod
          : (rough > 0 ? Math.log2(size) + 0.5 * Math.log2(6 / (GGX_SAMPLES * Math.pow(rough, 4))) + 0.5 : 0);
        for (let f = 0; f < 6; f++) {
          const base = (slot * 256) >> 2;
          u32[base] = f;
          u32[base + 1] = sampleCount;
          f32[base + 2] = rough;
          f32[base + 3] = lodParam;
          jobs.push({ m, f, offset: slot * 256, pipe: useIntegrate ? intPipe : ggxPipe });
          slot++;
        }
      }
      d.queue.writeBuffer(this._pmremUboBuf, 0, uboStaging, 0, slot * 256);
      const srcCubeFull = srcMipCube.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: srcMipCount, baseArrayLayer: 0, arrayLayerCount: 6 });
      const ggxBg = d.createBindGroup({
        layout: this._pmremGgxBgl,
        entries: [
          { binding: 0, resource: srcCubeFull },
          { binding: 1, resource: this._samplerClampLinear },
          { binding: 2, resource: { buffer: this._pmremUboBuf, offset: 0, size: 16 } },
        ],
      });
      for (let i = 0; i < jobs.length; i++) {
        const { m, f, offset, pipe } = jobs[i];
        const dstMipView = dstTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: f, arrayLayerCount: 1 });
        const pm = enc.beginRenderPass({ colorAttachments: [{ view: dstMipView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        pm.setPipeline(pipe);
        pm.setBindGroup(0, ggxBg, [offset]);
        pm.draw(3);
        pm.end();
      }
    }
    d.queue.submit([enc.finish()]);
    d.queue.onSubmittedWorkDone?.().then(() => { try { srcMipCube.destroy(); } catch {} });
    this._uboRingCursor = 0;
    this._uboUploadedEnd = 0;
    dstCubeRt.texture.version++;
  }

  renderToRenderTarget(rt, drawItems, clearColor, clearAlpha = 1, activeCubeFace = 0, reversedDepth = false, clearOpts = null) {
    if (this.disposed || !rt) return;
    const rec = this._ensureRenderTargetGpu(rt);
    // Sort opaque before transparent (and BackSide skyboxes last among opaques!), then by renderOrder (skip sort if already ordered!)
    let ordered = drawItems;
    if (drawItems.length > 1) {
      let sorted = true;
      let prevKey = -1e15;
      for (let i = 0; i < drawItems.length; i++) {
        const m = drawItems[i].mat;
        const k = (m?.transparent ? 2e9 : (m?.side === BackSide ? 1e9 : 0)) + (drawItems[i].renderOrder ?? 0);
        if (k < prevKey) { sorted = false; break; }
        prevKey = k;
      }
      if (!sorted) {
        const scratch = this._rtOrderedScratch ?? (this._rtOrderedScratch = []);
        scratch.length = drawItems.length;
        for (let i = 0; i < drawItems.length; i++) scratch[i] = drawItems[i];
        scratch.sort((a, b) => {
          const at = a.mat?.transparent ? 1 : 0;
          const bt = b.mat?.transparent ? 1 : 0;
          if (at !== bt) return at - bt;
          if (!at) {
            const aSky = a.mat?.side === BackSide ? 1 : 0;
            const bSky = b.mat?.side === BackSide ? 1 : 0;
            if (aSky !== bSky) return aSky - bSky;
          }
          return (a.renderOrder ?? 0) - (b.renderOrder ?? 0);
        });
        ordered = scratch;
      }
    }
    const face = Math.max(0, Math.min(5, activeCubeFace | 0));
    const enc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
    if (!rec.isCube && !this._frameFlushQueued) {
      this._frameFlushQueued = true;
      queueMicrotask(() => { if (!this.disposed && this._frameEncoder) this._flushFrameEncoder(false); });
    }
    // Flush any deferred clears on OTHER render targets before this pass potentially samples them!
    if (this._pendingClearRecs.size > 0) {
      for (const other of this._pendingClearRecs) {
        if (other !== rec && other.pendingClear) this._flushPendingClear(other, enc);
      }
    }

    // Detect self-sampling RT passes (zero Map allocations in the common single-target non-self-sampling case!)
    // For MSAA non-mipmapped RTs, resolve directly into an A/B twin texture (ZERO copyTextureToTexture!) and swap after pass.end().
    const canPingPongMsaa = rec.samples > 1 && rec.mipLevels === 1 && !rec.isCube;
    const texCount = rt.textures?.length ?? 0;
    const selfColorId0 = texCount === 1 ? (rt.textures[0]?.id ?? -1) : -1;
    let selfColorIds = null;
    if (texCount > 1) {
      selfColorIds = new Map();
      for (let i = 0; i < texCount; i++) {
        if (rt.textures[i]?.id) selfColorIds.set(rt.textures[i].id, i);
      }
    }
    const selfDepthId = (rec.samples > 1) ? -1 : (rt.depthTexture?.id ?? -1);
    let copiedColorMask = 0;
    let pingPongMask = 0;
    let copiedDepth = false;
    let selfBgs = null;
    if (selfColorId0 > 0 || selfColorIds || selfDepthId > 0) {
      for (let i = 0; i < ordered.length; i++) {
        const item = ordered[i];
        const ds = item?.drawState;
        const ids = ds?.texIds;
        if (!ids || !ds.resolvedTex) continue;
        let needsCopyRemap = false;
        let touchesSelf = false;
        for (let t = 0; t < ids.length; t++) {
          const tid = ids[t];
          if (tid > 0 && (tid === selfColorId0 || tid === selfDepthId || (selfColorIds && selfColorIds.has(tid)))) {
            touchesSelf = true;
            if (!canPingPongMsaa || tid === selfDepthId) { needsCopyRemap = true; break; }
          }
        }
        if (!touchesSelf) continue;
        if (rec.pendingClear) this._flushPendingClear(rec, enc);
        // Ensure ping-pong resolve twin or snapshot read textures exist
        for (let t = 0; t < ds.resolvedTex.length; t++) {
          const tid = ids[t];
          const ci = tid > 0 ? (tid === selfColorId0 ? 0 : (selfColorIds ? (selfColorIds.get(tid) ?? -1) : -1)) : -1;
          if (ci >= 0) {
            if (canPingPongMsaa) {
              if (!rec.readColorTextures[ci]) {
                const twin = this.device.createTexture({
                  size: [rec.width, rec.height, 1],
                  format: rec.colorFormats[ci],
                  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
                });
                rec.readColorTextures[ci] = twin;
                rec.readColorViews[ci] = twin.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 });
                rec.readColorMip0Views[ci] = twin.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 });
              }
              pingPongMask |= (1 << ci);
            } else {
              if (!rec.readColorTextures[ci]) {
                rec.readColorTextures[ci] = this.device.createTexture({
                  size: [rec.width, rec.height, 1],
                  format: rec.colorFormats[ci],
                  usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
                });
                rec.readColorViews[ci] = rec.readColorTextures[ci].createView();
              }
              if (!(copiedColorMask & (1 << ci))) {
                copiedColorMask |= (1 << ci);
                enc.copyTextureToTexture({ texture: rec.colorTextures[ci], mipLevel: 0 }, { texture: rec.readColorTextures[ci], mipLevel: 0 }, [rec.width, rec.height, 1]);
              }
            }
          } else if (tid > 0 && tid === selfDepthId && rec.depthTexture) {
            if (!rec.readDepthTexture) {
              rec.readDepthTexture = this.device.createTexture({
                size: [rec.width, rec.height, 1],
                format: 'depth32float',
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
              });
              rec.readDepthView = rec.readDepthTexture.createView();
            }
            if (!copiedDepth) {
              copiedDepth = true;
              enc.copyTextureToTexture({ texture: rec.depthTexture }, { texture: rec.readDepthTexture }, [rec.width, rec.height, 1]);
            }
          }
        }
        if (!needsCopyRemap) continue;
        const selfKey = `${rt.id}:${rec.rtGen}:${this._uboRingGen}:${ds.bgKey ?? ''}`;
        let sBg = ds.selfBgCache?.get(selfKey);
        if (!sBg) {
          const entries = [];
          if (item.compiled.hasUbo) entries.push({ binding: item.compiled.res.uniformBinding?.binding ?? 0, resource: { buffer: this._uboRingBuf, offset: 0, size: item.compiled.uboSize } });
          if (item.compiled.res.vertexPullLayout) entries.push({ binding: item.compiled.res.vertexPullLayout.binding ?? 1, resource: { buffer: ds.pullBuf } });
          for (let t = 0; t < ds.resolvedTex.length; t++) {
            const { tb, view, sampler } = ds.resolvedTex[t];
            const tid = ids[t];
            let useView = view;
            const ci = tid > 0 ? (tid === selfColorId0 ? 0 : (selfColorIds ? (selfColorIds.get(tid) ?? -1) : -1)) : -1;
            if (ci >= 0 && !canPingPongMsaa) useView = rec.readColorViews[ci];
            else if (tid > 0 && tid === selfDepthId && rec.readDepthView) useView = rec.readDepthView;
            entries.push({ binding: tb.textureBinding, resource: useView });
            if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) entries.push({ binding: tb.samplerBinding, resource: sampler });
          }
          sBg = this.device.createBindGroup({ layout: item.compiled.group2Bgl, entries });
          if (!ds.selfBgCache) ds.selfBgCache = new Map();
          if (ds.selfBgCache.size >= 8) ds.selfBgCache.clear();
          ds.selfBgCache.set(selfKey, sBg);
        }
        if (!selfBgs) selfBgs = new Map();
        selfBgs.set(i, sBg);
      }
    }

    // Consume any deferred pendingClear on this target and fold it straight into loadOp='clear'!
    const pc = rec.pendingClear;
    if (pc) { rec.pendingClear = null; this._pendingClearRecs.delete(rec); }
    const doAutoClear = clearOpts ? Boolean(clearOpts.autoClear) : true;
    const clearColorOp = (!rec.initialized || pc?.color || (doAutoClear && (clearOpts?.autoClearColor !== false))) ? 'clear' : 'load';
    const clearDepthOp = (!rec.initialized || pc?.depth || (doAutoClear && (clearOpts?.autoClearDepth !== false))) ? 'clear' : 'load';
    const cv = pc?.color
      ? { r: pc.r, g: pc.g, b: pc.b, a: pc.a }
      : { r: clearColor?.r ?? 0, g: clearColor?.g ?? 0, b: clearColor?.b ?? 0, a: clearAlpha };

    const colorAttachments = [];
    if (rec.isCube && rec.faceViews) {
      colorAttachments.push({ view: rec.faceViews[face], clearValue: cv, loadOp: clearColorOp, storeOp: 'store' });
    } else {
      for (let i = 0; i < rec.colorTextures.length; i++) {
        if (rec.samples > 1) {
          colorAttachments.push({
            view: rec.msaaColorViews[i],
            resolveTarget: (pingPongMask & (1 << i)) ? rec.readColorMip0Views[i] : rec.colorMip0Views[i],
            clearValue: cv,
            loadOp: clearColorOp,
            storeOp: 'store',
          });
        } else {
          colorAttachments.push({
            view: rec.colorMip0Views[i],
            clearValue: cv,
            loadOp: clearColorOp,
            storeOp: 'store',
          });
        }
      }
    }
    const dView = rec.samples > 1 ? rec.msaaDepthView : rec.depthView;
    let tsWrites;
    if (!rec.isCube && this._trackTimestamp && this._tsQuerySet && !this._tsMapping && !this._frameTsBeginWritten) {
      tsWrites = { querySet: this._tsQuerySet, beginningOfPassWriteIndex: 0 };
      this._frameTsBeginWritten = true;
    }
    const pass = enc.beginRenderPass({
      colorAttachments,
      ...(dView ? {
        depthStencilAttachment: { view: dView, depthClearValue: reversedDepth ? 0.0 : 1.0, depthLoadOp: clearDepthOp, depthStoreOp: 'store' },
      } : {}),
      ...(tsWrites ? { timestampWrites: tsWrites } : {}),
    });
    pass.setBindGroup(0, this.emptyBg);
    pass.setBindGroup(1, this.emptyBg);
    if (rt.scissorTest && rt.scissor) {
      const rx = Math.max(0, Math.min(rec.width, Math.floor(rt.scissor.x)));
      const rw = Math.max(0, Math.min(rec.width - rx, Math.ceil(rt.scissor.z)));
      const ryGl = Math.max(0, Math.min(rec.height, Math.floor(rt.scissor.y)));
      const rh = Math.max(0, Math.min(rec.height - ryGl, Math.ceil(rt.scissor.w)));
      // Offscreen RTs default to GL-Y-flipped vertex coordinates, so row 0 is already OpenGL y=0
      const useGlY = Boolean(ordered.some((it) => it?.compiled?.isFlipY) || rec.isGlFlipY);
      const ry = useGlY ? ryGl : Math.max(0, rec.height - ryGl - rh);
      if (rw > 0 && rh > 0) pass.setScissorRect(rx, ry, rw, rh);
    }
    const defaultDepthCmp = reversedDepth ? 'greater-equal' : 'less-equal';
    const rtFmtKey = rec.rtFmtKey ?? (rec.rtFmtKey = `${rec.colorFormats.join(',')}|s${rec.samples}`);
    const rtHasDepth = Boolean(dView);
    let lastPipe = null;
    let lastVBufs = null;
    let lastIdxBuf = null;
    let sawFlipY = false;
    for (let i = 0; i < ordered.length; i++) {
      const item = ordered[i];
      const ds = item?.drawState;
      if (!ds?.group2Bg) continue;
      if (item.compiled.isFlipY) sawFlipY = true;
      if ((!selfBgs || !selfBgs.has(i)) && ds.ringGen !== this._uboRingGen) {
        const entries = [];
        if (item.compiled.hasUbo) entries.push({ binding: item.compiled.res.uniformBinding?.binding ?? 0, resource: { buffer: this._uboRingBuf, offset: 0, size: item.compiled.uboSize } });
        if (item.compiled.res.vertexPullLayout) entries.push({ binding: item.compiled.res.vertexPullLayout.binding ?? 1, resource: { buffer: ds.pullBuf } });
        for (const { tb, view, sampler } of ds.resolvedTex ?? []) {
          entries.push({ binding: tb.textureBinding, resource: view });
          if (tb.needsSampler && tb.samplerBinding !== undefined && tb.samplerBinding !== null) entries.push({ binding: tb.samplerBinding, resource: sampler });
        }
        ds.group2Bg = this.device.createBindGroup({ layout: item.compiled.group2Bgl, entries });
        ds.ringGen = this._uboRingGen;
      }
      let pipe = ds.cachedRtPipe;
      if (!pipe || ds.rtPipeFmt !== rtFmtKey || ds.rtPipeDepth !== rtHasDepth || ds.rtPipeRev !== reversedDepth || ds.rtPipeMatVer !== item.mat.version || ds.rtPipeComp !== item.compiled) {
        pipe = this._getPipeline(item.compiled, {
          colorFormats: rec.colorFormats,
          sampleCount: rec.samples,
          depthFormat: rtHasDepth ? 'depth32float' : null,
          depthWrite: !item.compiled.isQuadPass && item.mat.depthWrite !== false,
          depthCompare: (item.compiled.isQuadPass || item.mat.depthTest === false || item.mat.depthFunc === AlwaysDepth) ? 'always' : defaultDepthCmp,
          cullMode: item.compiled.isQuadPass ? 'none' : mapCullMode(item.mat),
          blend: mapBlendState(item.mat),
          topology: item.topology,
          frontFace: item.compiled.isFlipY ? 'cw' : 'ccw',
          colorWrite: item.mat.colorWrite !== false,
        });
        ds.cachedRtPipe = pipe;
        ds.rtPipeFmt = rtFmtKey;
        ds.rtPipeDepth = rtHasDepth;
        ds.rtPipeRev = reversedDepth;
        ds.rtPipeMatVer = item.mat.version;
        ds.rtPipeComp = item.compiled;
      }
      if (pipe !== lastPipe) { pass.setPipeline(pipe); lastPipe = pipe; }
      const bg = (selfBgs ? selfBgs.get(i) : null) ?? ds.group2Bg;
      if (item.compiled.hasUbo) { _dynOfs[0] = item.uboOffset ?? 0; pass.setBindGroup(2, bg, _dynOfs); }
      else pass.setBindGroup(2, bg);
      if (ds.vertexBufs !== lastVBufs) {
        for (let b = 0; b < ds.vertexBufs.length; b++) {
          const vb = ds.vertexBufs[b];
          pass.setVertexBuffer(b, vb.shared ? (vb.isWhite ? this._sharedWhiteVBuf : this._sharedZeroVBuf) : vb.buf);
        }
        lastVBufs = ds.vertexBufs;
      }
      if (ds.indexCount > 0 && ds.indexBuf) {
        if (ds.indexBuf !== lastIdxBuf) { pass.setIndexBuffer(ds.indexBuf, ds.indexFormat || 'uint32'); lastIdxBuf = ds.indexBuf; }
        const cnt = item.drawCount ?? ds.indexCount;
        if (cnt > 0) pass.drawIndexed(cnt, ds.instanceCount, item.drawStart ?? 0, 0, 0);
      } else {
        const cnt = item.drawCount ?? ds.vertexCount;
        if (cnt > 0) pass.draw(cnt, ds.instanceCount, item.drawStart ?? 0, 0);
      }
    }
    pass.end();
    rec.initialized = true;
    if (sawFlipY) rec.isGlFlipY = true;

    // Complete zero-copy A/B resolve ping-pong swap so downstream passes sample the freshly resolved texture!
    if (pingPongMask !== 0) {
      for (let i = 0; i < rec.colorTextures.length; i++) {
        if (!(pingPongMask & (1 << i))) continue;
        const tmpT = rec.colorTextures[i]; rec.colorTextures[i] = rec.readColorTextures[i]; rec.readColorTextures[i] = tmpT;
        const tmpV = rec.colorViews[i]; rec.colorViews[i] = rec.readColorViews[i]; rec.readColorViews[i] = tmpV;
        const tmpM = rec.colorMip0Views[i]; rec.colorMip0Views[i] = rec.readColorMip0Views[i]; rec.readColorMip0Views[i] = tmpM;
        rec.colorSwapBits[i] ^= 1;
      }
    }

    // Resolve MSAA depth -> single-sampled depthTexture when resolveDepthBuffer !== false
    if (rec.samples > 1 && rec.msaaDepthView && rec.depthView) {
      if (rt.resolveDepthBuffer !== false) {
        this._encodeResolveMsaaDepth(enc, rec.msaaDepthView, rec.depthView, rec);
      } else if (pc?.depth) {
        const dp = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: rec.depthView, depthClearValue: reversedDepth ? 0.0 : 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        dp.end();
      }
    }

    // Generate mipmaps automatically for 2D & Cube RenderTargets when enabled!
    if (rec.mipLevels > 1) {
      if (rec.isCube) {
        if (rt.texture?.generateMipmaps) {
          this._encodeMipmaps(enc, rec.colorTextures[0], rec.mipLevels, rec.colorFormats[0], 6, rec.mipCaches, 0);
        }
      } else {
        let csPass = null;
        let csPassPipe = null;
        for (let i = 0; i < rec.colorTextures.length; i++) {
          if (rt.textures[i]?.generateMipmaps) {
            const csMode = rec.colorComputeMip?.[i] || 0;
            if (csMode === 1 || csMode === 2) {
              const pipe = csMode === 1 ? this._ensureMipComputeResources() : this._ensureMipComputeNpotResources();
              if (!csPass) csPass = enc.beginComputePass();
              if (csPassPipe !== pipe) { csPass.setPipeline(pipe); csPassPipe = pipe; }
              if (csMode === 1) {
                this._encodeMipmapsComputeIntoPass(csPass, rec.colorTextures[i], rec.width, rec.height, rec.mipLevels, rec.mipCaches, i);
              } else {
                this._encodeMipmapsComputeNpotIntoPass(csPass, rec.colorTextures[i], rec.width, rec.height, rec.mipLevels, rec.mipCaches, i);
              }
            } else {
              if (csPass) { csPass.end(); csPass = null; csPassPipe = null; }
              this._encodeMipmaps(enc, rec.colorTextures[i], rec.mipLevels, rec.colorFormats[i], 1, rec.mipCaches, i);
            }
          }
        }
        if (csPass) csPass.end();
      }
    }

    if (rec.isCube) this._flushFrameEncoder(false);
  }

  async readRenderTargetPixelsAsync(rt, x, y, width, height, buffer, attachmentIndex = 0) {
    if (!rt || !buffer) return buffer;
    const rec = this._rtCache.get(rt.id);
    if (rec?.pendingClear) {
      const cEnc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
      this._flushPendingClear(rec, cEnc);
    }
    const tex = rec?.colorTextures?.[attachmentIndex];
    if (!tex) {
      if (rt._cpuPixels) buffer.set(rt._cpuPixels.subarray(0, buffer.length));
      else buffer.fill(0);
      return buffer;
    }
    const fmt = rec.colorFormats[attachmentIndex] ?? 'rgba8unorm';
    const bpp = bytesPerPixelForFormat(fmt);
    const bytesPerRow = Math.ceil((width * bpp) / 256) * 256;
    const byteSize = bytesPerRow * height;
    let pool = this._readbackPool.get(byteSize);
    let staging = pool && pool.length > 0 ? pool.pop() : this.device.createBuffer({
      label: 'g4-bridge-rt-readback',
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    let keepStaging = false;
    try {
      const originY = rec.isGlFlipY ? (y | 0) : Math.max(0, rec.height - y - height);
      const enc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
      enc.copyTextureToBuffer(
        { texture: tex, origin: [x | 0, originY | 0, 0] },
        { buffer: staging, bytesPerRow, rowsPerImage: height },
        [width | 0, height | 0, 1],
      );
      // Submit the render + copy immediately (matching WebGL2 readRenderTargetPixelsAsync's immediate
      // gl.flush() + fenceSync) so GPU->CPU readbacks execute mid-frame without stalling behind later
      // scene passes and resolve cleanly before end-of-frame fences.
      this._flushFrameEncoder(false);
      await staging.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(staging.getMappedRange());
      const dstBytes = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
      const rowBytes = width * bpp;
      for (let row = 0; row < height; row++) {
        // If RT used GL flipY, row 0 IS OpenGL bottom row 0; otherwise flip WebGPU top-down -> WebGL bottom-up
        const srcRow = (rec.isGlFlipY ? row : (height - 1 - row)) * bytesPerRow;
        const dstRow = row * rowBytes;
        if (dstRow + rowBytes <= dstBytes.byteLength) {
          dstBytes.set(mapped.subarray(srcRow, srcRow + rowBytes), dstRow);
        }
      }
      staging.unmap();
      keepStaging = !this.disposed;
    } finally {
      if (keepStaging) {
        let curPool = this._readbackPool.get(byteSize);
        if (!curPool) { curPool = []; this._readbackPool.set(byteSize, curPool); }
        if (curPool.length < 4) curPool.push(staging);
        else { try { staging.destroy(); } catch {} }
      } else {
        try { staging.destroy(); } catch {}
      }
    }
    return buffer;
  }

  _ensureSyncReadbackResources(format) {
    if (this._syncReadPipe && this._syncReadFmt === format) return true;
    const d = this.device;
    if (!d) return false;
    const mod = d.createShaderModule({ code: SYNC_READBACK_BLIT_WGSL });
    this._syncReadBgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    this._syncReadPipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [this._syncReadBgl] }),
      vertex: { module: mod, entryPoint: 'vs_srb' },
      fragment: { module: mod, entryPoint: 'fs_srb', targets: [{ format }] },
    });
    if (!this._syncReadUbo) {
      this._syncReadUbo = d.createBuffer({ label: 'g4-bridge-sync-read-ubo', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    this._syncReadFmt = format;
    return true;
  }

  /**
   * Synchronous WebGPU RT pixel readback for untouched Three.js `renderer.readRenderTargetPixels()`
   * (e.g. Sprite & Sheet preview capture and G-buffer lighting map readback).
   * Flushes any queued WebGPU RT passes, then blits the target attachment via two opaque WebGPU passes
   * (RGB + Alpha, zero premultiply corruption) onto a cached WebGPU canvas and reads back synchronously via 2D canvas.
   */
  readRenderTargetPixelsSyncFallback(rt, x, y, width, height, buffer, telemetry, activeCubeFaceIndex = 0, textureIndex = 0) {
    const w = Math.max(0, width | 0);
    const h = Math.max(0, height | 0);
    if (!buffer || w <= 0 || h <= 0) return;

    const rec = rt ? this._rtCache.get(rt.id) : null;
    if (rec?.pendingClear) {
      const cEnc = this._frameEncoder ?? (this._frameEncoder = this.device.createCommandEncoder());
      this._flushPendingClear(rec, cEnc);
    }
    if (this._frameEncoder) {
      this._flushFrameEncoder(false);
    }

    const attIdx = Math.max(0, textureIndex | 0);
    const faceIdx = Math.max(0, Math.min(5, activeCubeFaceIndex | 0));
    const srcView = rec
      ? (rec.isCube && rec.faceViews ? rec.faceViews[faceIdx] : (rec.colorMip0Views?.[attIdx] ?? rec.colorViews?.[attIdx] ?? null))
      : null;

    if (srcView && this.device && (typeof OffscreenCanvas !== 'undefined' || typeof document !== 'undefined')) {
      try {
        const fmt = (typeof navigator !== 'undefined' && navigator.gpu?.getPreferredCanvasFormat)
          ? navigator.gpu.getPreferredCanvasFormat()
          : 'bgra8unorm';
        if (!this._syncReadGpuCanvas || this._syncReadGpuCanvas.width !== w || this._syncReadGpuCanvas.height !== h) {
          if (typeof OffscreenCanvas !== 'undefined') {
            this._syncReadGpuCanvas = new OffscreenCanvas(w, h);
            this._syncRead2dCanvas = new OffscreenCanvas(w, h);
          } else {
            this._syncReadGpuCanvas = document.createElement('canvas');
            this._syncReadGpuCanvas.width = w;
            this._syncReadGpuCanvas.height = h;
            this._syncRead2dCanvas = document.createElement('canvas');
            this._syncRead2dCanvas.width = w;
            this._syncRead2dCanvas.height = h;
          }
          this._syncReadGpuCtx = this._syncReadGpuCanvas.getContext('webgpu');
          this._syncRead2dCtx = this._syncRead2dCanvas.getContext('2d', { willReadFrequently: true });
          if (this._syncReadGpuCtx) {
            this._syncReadGpuCtx.configure({
              device: this.device,
              format: fmt,
              alphaMode: 'opaque',
              usage: GPUTextureUsage.RENDER_ATTACHMENT,
            });
          }
        }
        if (this._syncReadGpuCtx && this._syncRead2dCtx && this._ensureSyncReadbackResources(fmt)) {
          const isSrgb = Boolean(rec.colorFormats?.[attIdx]?.endsWith?.('-srgb'));
          const isGlFlipY = Boolean(rec.isGlFlipY);
          const baseFlags = (isSrgb ? 2 : 0) | (isGlFlipY ? 4 : 0);
          const uboData = new Uint32Array([Math.max(0, x | 0), Math.max(0, y | 0), rec.height | 0, baseFlags]);
          const bg = this.device.createBindGroup({
            layout: this._syncReadBgl,
            entries: [
              { binding: 0, resource: srcView },
              { binding: 1, resource: { buffer: this._syncReadUbo } },
            ],
          });

          const blitPass = (alphaPass) => {
            uboData[3] = baseFlags | (alphaPass ? 1 : 0);
            this.device.queue.writeBuffer(this._syncReadUbo, 0, uboData);
            const enc = this.device.createCommandEncoder();
            const dstView = this._syncReadGpuCtx.getCurrentTexture().createView();
            const pass = enc.beginRenderPass({
              colorAttachments: [{ view: dstView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
            });
            pass.setPipeline(this._syncReadPipe);
            pass.setBindGroup(0, bg);
            pass.draw(3);
            pass.end();
            this.device.queue.submit([enc.finish()]);
            this._syncRead2dCtx.clearRect(0, 0, w, h);
            this._syncRead2dCtx.drawImage(this._syncReadGpuCanvas, 0, 0);
            return this._syncRead2dCtx.getImageData(0, 0, w, h).data;
          };

          const rgbData = blitPass(false);
          const alphaData = blitPass(true);
          const n = Math.min(w * h * 4, buffer.length);
          if (buffer instanceof Float32Array) {
            const inv = 1 / 255;
            for (let i = 0; i < n; i += 4) {
              buffer[i] = rgbData[i] * inv;
              buffer[i + 1] = rgbData[i + 1] * inv;
              buffer[i + 2] = rgbData[i + 2] * inv;
              buffer[i + 3] = alphaData[i] * inv;
            }
          } else {
            for (let i = 0; i < n; i += 4) {
              buffer[i] = rgbData[i];
              buffer[i + 1] = rgbData[i + 1];
              buffer[i + 2] = rgbData[i + 2];
              buffer[i + 3] = alphaData[i];
            }
          }
          if (telemetry?.drawCalls) telemetry.drawCalls.syncBake = (telemetry.drawCalls.syncBake ?? 0);
          return;
        }
      } catch { /* fall through to CPU snapshot */ }
    }

    if (rt?._cpuPixels && rt._cpuPixels.length >= buffer.length) {
      buffer.set(rt._cpuPixels.subarray(0, buffer.length));
      return;
    }
    buffer.fill(0);
  }

  pruneUnused(activeObjIds) {
    for (const [k, st] of this._objectDraws) {
      if (st.objId < 0) continue; // Keep cached QuadMesh fullscreen pass states
      if (!activeObjIds.has(st.objId)) {
        this._destroyDrawState(st, false);
        this._objectDraws.delete(k);
      }
    }
  }

  _destroyDrawState(st, immediate = false) {
    if (!st) return;
    st.destroyed = true;
    const obj = st.obj;
    if (obj) {
      if (obj._g4DrawState === st) { obj._g4DrawState = null; obj._g4DrawMgr = null; }
      if (obj._g4RtDrawState === st) { obj._g4RtDrawState = null; obj._g4RtDrawMgr = null; }
      if (obj._g4ShState === st) { obj._g4ShState = null; obj._g4ShMgr = null; }
      st.obj = null;
    }
    // vertexBufs & indexBuf are owned by this._geomCache (shared across cloned meshes!)
    this._retireGpuResource(st.pullBuf, immediate);
    this._retireGpuResource(st.uboBuf, immediate);
    if (st.cascadeUbos) {
      for (const b of st.cascadeUbos) this._retireGpuResource(b, immediate);
    }
    st.pullBuf = null;
    st.pullVer = '';
    st.uboBuf = null;
    st.cascadeUbos = null;
    st.group2Bg = null;
    st.bgCache = null;
    st.selfBgCache = null;
    st.compiledRef = null;
    st.resolvedTex = null;
    st._syncGeom = null;
    st._syncComp = null;
  }

  dispose() {
    if (this.disposed) return;
    if (this._frameEncoder) { try { this._flushFrameEncoder(true); } catch { this._frameEncoder = null; } }
    this.disposed = true;
    for (const st of this._objectDraws.values()) this._destroyDrawState(st, true);
    this._objectDraws.clear();
    for (const b of this._ownedAttrBufs) { try { b?.destroy(); } catch {} }
    this._ownedAttrBufs.clear();
    try { this._sharedZeroVBuf?.destroy(); } catch {}
    this._sharedZeroVBuf = null;
    try { this._sharedWhiteVBuf?.destroy(); } catch {}
    this._sharedWhiteVBuf = null;
    this._geomCache.clear();
    this._specCache.clear();
    for (const rec of this._textureCache.values()) { if (rec.owned) { try { rec.texture?.destroy(); } catch {} } }
    this._textureCache.clear();
    for (const rec of this._rtCache.values()) {
      this._destroyRtRec(rec, true);
    }
    this._rtCache.clear();
    for (const t of [this._fallback2d, this._fallbackCube, this._fallback3d, this._fallbackDepth]) {
      try { t?.destroy(); } catch {}
    }
    try { this._uboRingBuf?.destroy(); } catch {}
    try { this._tsQuerySet?.destroy(); } catch {}
    try { this._tsResolveBuf?.destroy(); } catch {}
    try { this._tsReadBuf?.destroy(); } catch {}
    this._tsQuerySet = this._tsResolveBuf = this._tsReadBuf = null;
    try { this._pmremUboBuf?.destroy(); } catch {}
    this._pmremUboBuf = null;
    try { this._overrideSunTex?.destroy(); } catch {}
    this._overrideSunTex = null;
    this._overrideSunView = null;
    for (const b of this._retiredRingBufs) { try { b?.destroy(); } catch {} }
    this._retiredRingBufs.length = 0;
    for (const r of this._pendingRetireAfterSubmit) { try { r?.destroy(); } catch {} }
    this._pendingRetireAfterSubmit.length = 0;
    this._pendingClearRecs.clear();
    for (const u of this._mipCsUbos.values()) { try { u?.destroy(); } catch {} }
    this._mipCsUbos.clear();
    for (const u of this._mipCsNpotUbos.values()) { try { u?.destroy(); } catch {} }
    this._mipCsNpotUbos.clear();
    try { this._mipCsDummy?.destroy(); } catch {}
    this._mipCsDummy = null;
    try { this._syncReadUbo?.destroy(); } catch {}
    this._syncReadUbo = null;
    this._syncReadPipe = null;
    this._syncReadBgl = null;
    this._syncReadGpuCtx = null;
    this._syncReadGpuCanvas = null;
    this._syncRead2dCtx = null;
    this._syncRead2dCanvas = null;
    for (const list of this._readbackPool.values()) {
      for (const b of list) { try { b?.destroy(); } catch {} }
    }
    this._readbackPool.clear();
    try { this.g4Renderer?.removeCustomPass?.('__three_bridge_custom_opaque__'); } catch {}
    try { this.g4Renderer?.removeCustomPass?.('__three_bridge_custom_transparent__'); } catch {}
    try { this.g4Renderer?.removeCustomPass?.('__three_bridge_custom_shadow__'); } catch {}
  }
}
