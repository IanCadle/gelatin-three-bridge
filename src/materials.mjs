// Three.js r187 Material hierarchy + direct 1:1 Gelatin v1.3 PBR/KHR mapper + onBeforeCompile hook resolver.
import {
  AddEquation, AdditiveBlending, AlwaysStencilFunc, BasicDepthPacking, ClampToEdgeWrapping, ConstantAlphaFactor,
  ConstantColorFactor, CustomBlending, DecrementStencilOp, DecrementWrapStencilOp, DoubleSide, DstAlphaFactor,
  DstColorFactor, EqualStencilFunc, FrontSide, GLSL1, GreaterEqualStencilFunc, GreaterStencilFunc, IncrementStencilOp,
  IncrementWrapStencilOp, InvertStencilOp, KeepStencilOp, LessEqualDepth, LessEqualStencilFunc, LessStencilFunc,
  MaxEquation, MinEquation, MirroredRepeatWrapping, MultiplyBlending, NeverStencilFunc, NoBlending, NormalBlending,
  NotEqualStencilFunc, OneFactor, OneMinusConstantAlphaFactor, OneMinusConstantColorFactor, OneMinusDstAlphaFactor,
  OneMinusDstColorFactor, OneMinusSrcAlphaFactor, OneMinusSrcColorFactor, RepeatWrapping, ReplaceStencilOp,
  ReverseSubtractEquation, SrcAlphaFactor, SrcAlphaSaturateFactor, SrcColorFactor, SubtractEquation,
  SubtractiveBlending, TangentSpaceNormalMap, ZeroFactor, ZeroStencilOp,
} from './constants.mjs';
import { mapThreeTexFormat } from './textures.mjs';
import { Color, EventDispatcher, MathUtils, Vector2 } from './math.mjs';
import { ShaderChunk, ShaderLib, cloneUniforms } from './shader-chunks.mjs';
import { normalView } from './tsl-compiler.mjs';

let _matId = 1;
const DEFAULT_ON_BEFORE_COMPILE = function () {};

function _cloneUserData(u) {
  if (!u || typeof u !== 'object') return {};
  try {
    return JSON.parse(JSON.stringify(u));
  } catch {
    return { ...u };
  }
}

export class Material extends EventDispatcher {
  constructor(params) {
    super();
    this.isMaterial = true;
    this.id = _matId++;
    this.uuid = MathUtils.generateUUID();
    this.name = '';
    this.type = 'Material';
    this.blending = NormalBlending;
    this.side = FrontSide;
    this.vertexColors = false;
    this.opacity = 1;
    this.transparent = false;
    this.alphaHash = false;
    this.blendSrc = SrcAlphaFactor;
    this.blendDst = OneMinusSrcAlphaFactor;
    this.blendEquation = AddEquation;
    this.depthFunc = LessEqualDepth;
    this.depthTest = true;
    this.depthWrite = true;
    this.colorWrite = true;
    this.stencilWrite = false;
    this.stencilWriteMask = 0xff;
    this.stencilFunc = AlwaysStencilFunc;
    this.stencilRef = 0;
    this.stencilFuncMask = 0xff;
    this.stencilFail = KeepStencilOp;
    this.stencilZFail = KeepStencilOp;
    this.stencilZPass = KeepStencilOp;
    this.clippingPlanes = null;
    this.clipIntersection = false;
    this.clipShadows = false;
    this.polygonOffset = false;
    this.polygonOffsetFactor = 0;
    this.polygonOffsetUnits = 0;
    this.dithering = false;
    this.alphaTest = 0;
    this.alphaToCoverage = false;
    this.premultipliedAlpha = false;
    this.forceSinglePass = false;
    this.toneMapped = true;
    this.visible = true;
    this.userData = {};
    this.defines = undefined;
    this.version = 0;
    this.onBeforeCompile = DEFAULT_ON_BEFORE_COMPILE;
    if (params) this.setValues(params);
  }
  set needsUpdate(v) { if (v) this.version++; }
  customProgramCacheKey() { return this.onBeforeCompile === DEFAULT_ON_BEFORE_COMPILE ? '' : this.onBeforeCompile.toString(); }
  _hasCustomOnBeforeCompile() { return typeof this.onBeforeCompile === 'function' && this.onBeforeCompile !== DEFAULT_ON_BEFORE_COMPILE; }
  setValues(values) {
    if (!values) return;
    for (const key of Object.keys(values)) {
      const v = values[key];
      if (v === undefined) continue;
      const cur = this[key];
      if (cur?.isColor) cur.set(v);
      else if (cur?.isVector2 && v?.isVector2) cur.copy(v);
      else if (cur?.isVector3 && v?.isVector3) cur.copy(v);
      else this[key] = v;
    }
  }
  copy(src) {
    this.name = src.name;
    this.blending = src.blending;
    this.side = src.side;
    this.vertexColors = src.vertexColors;
    this.opacity = src.opacity;
    this.transparent = src.transparent;
    this.alphaHash = src.alphaHash;
    this.blendSrc = src.blendSrc;
    this.blendDst = src.blendDst;
    this.blendEquation = src.blendEquation;
    this.blendSrcAlpha = src.blendSrcAlpha;
    this.blendDstAlpha = src.blendDstAlpha;
    this.blendEquationAlpha = src.blendEquationAlpha;
    this.depthFunc = src.depthFunc;
    this.depthTest = src.depthTest;
    this.depthWrite = src.depthWrite;
    this.colorWrite = src.colorWrite;
    this.stencilWrite = src.stencilWrite;
    this.stencilWriteMask = src.stencilWriteMask;
    this.stencilFunc = src.stencilFunc;
    this.stencilRef = src.stencilRef;
    this.stencilFuncMask = src.stencilFuncMask;
    this.stencilFail = src.stencilFail;
    this.stencilZFail = src.stencilZFail;
    this.stencilZPass = src.stencilZPass;
    this.clippingPlanes = Array.isArray(src.clippingPlanes) ? src.clippingPlanes.map((p) => (typeof p?.clone === 'function' ? p.clone() : p)) : src.clippingPlanes;
    this.clipIntersection = Boolean(src.clipIntersection);
    this.clipShadows = src.clipShadows;
    this.polygonOffset = src.polygonOffset;
    this.polygonOffsetFactor = src.polygonOffsetFactor;
    this.polygonOffsetUnits = src.polygonOffsetUnits;
    this.dithering = src.dithering;
    this.alphaTest = src.alphaTest;
    this.alphaToCoverage = Boolean(src.alphaToCoverage);
    this.premultipliedAlpha = src.premultipliedAlpha;
    this.forceSinglePass = src.forceSinglePass;
    this.toneMapped = src.toneMapped;
    this.visible = src.visible;
    this.userData = _cloneUserData(src.userData);
    this.onBeforeCompile = src.onBeforeCompile;
    if (src.defines) this.defines = { ...src.defines };
    return this;
  }
  clone() { return new this.constructor().copy(this); }
  dispose() { this.dispatchEvent({ type: 'dispose' }); }
}

export class MeshBasicMaterial extends Material {
  constructor(params) {
    super();
    this.isMeshBasicMaterial = true;
    this.type = 'MeshBasicMaterial';
    this.color = new Color(0xffffff);
    this.map = null;
    this.lightMap = null;
    this.lightMapIntensity = 1;
    this.alphaMap = null;
    this.aoMap = null;
    this.aoMapIntensity = 1;
    this.envMap = null;
    this.wireframe = false;
    this.fog = true;
    if (params) this.setValues(params);
  }
  copy(s) { super.copy(s); this.color.copy(s.color); this.map = s.map; this.lightMap = s.lightMap; this.lightMapIntensity = s.lightMapIntensity; this.alphaMap = s.alphaMap; this.aoMap = s.aoMap; this.aoMapIntensity = s.aoMapIntensity; this.envMap = s.envMap; this.wireframe = s.wireframe; this.fog = s.fog; return this; }
}

export class MeshStandardMaterial extends Material {
  constructor(params) {
    super();
    this.isMeshStandardMaterial = true;
    this.type = 'MeshStandardMaterial';
    this.color = new Color(0xffffff);
    this.roughness = 1;
    this.metalness = 0;
    this.map = null;
    this.lightMap = null;
    this.lightMapIntensity = 1;
    this.aoMap = null;
    this.aoMapIntensity = 1;
    this.emissive = new Color(0x000000);
    this.emissiveIntensity = 1;
    this.emissiveMap = null;
    this.bumpMap = null;
    this.bumpScale = 1;
    this.normalMap = null;
    this.normalMapType = TangentSpaceNormalMap;
    this.normalScale = new Vector2(1, 1);
    this.displacementMap = null;
    this.displacementScale = 1;
    this.roughnessMap = null;
    this.metalnessMap = null;
    this.alphaMap = null;
    this.envMap = null;
    this.envMapIntensity = 1;
    this.wireframe = false;
    this.flatShading = false;
    this.fog = true;
    if (params) this.setValues(params);
  }
  copy(s) {
    super.copy(s);
    this.color.copy(s.color); this.roughness = s.roughness; this.metalness = s.metalness;
    this.map = s.map; this.lightMap = s.lightMap; this.lightMapIntensity = s.lightMapIntensity;
    this.aoMap = s.aoMap; this.aoMapIntensity = s.aoMapIntensity;
    this.emissive.copy(s.emissive); this.emissiveIntensity = s.emissiveIntensity; this.emissiveMap = s.emissiveMap;
    this.bumpMap = s.bumpMap; this.bumpScale = s.bumpScale;
    this.normalMap = s.normalMap; this.normalMapType = s.normalMapType; this.normalScale.copy(s.normalScale);
    this.displacementMap = s.displacementMap; this.displacementScale = s.displacementScale;
    this.roughnessMap = s.roughnessMap; this.metalnessMap = s.metalnessMap; this.alphaMap = s.alphaMap;
    this.envMap = s.envMap; this.envMapIntensity = s.envMapIntensity;
    this.wireframe = s.wireframe; this.flatShading = s.flatShading; this.fog = s.fog;
    return this;
  }
}

export class MeshPhysicalMaterial extends MeshStandardMaterial {
  constructor(params) {
    super();
    this.isMeshPhysicalMaterial = true;
    this.type = 'MeshPhysicalMaterial';
    this.clearcoat = 0;
    this.clearcoatMap = null;
    this.clearcoatRoughness = 0;
    this.clearcoatRoughnessMap = null;
    this.clearcoatNormalScale = new Vector2(1, 1);
    this.clearcoatNormalMap = null;
    this.ior = 1.5;
    this.reflectivity = 0.5;
    this.iridescence = 0;
    this.iridescenceMap = null;
    this.iridescenceIOR = 1.3;
    this.iridescenceThicknessRange = [100, 400];
    this.iridescenceThicknessMap = null;
    this.sheen = 0;
    this.sheenRoughness = 1;
    this.sheenRoughnessMap = null;
    this.sheenColor = new Color(0x000000);
    this.sheenColorMap = null;
    this.specularIntensity = 1;
    this.specularColor = new Color(0xffffff);
    this.transmission = 0;
    this.transmissionMap = null;
    this.thickness = 0;
    this.thicknessMap = null;
    this.attenuationDistance = Infinity;
    this.attenuationColor = new Color(0xffffff);
    this.dispersion = 0;
    this.anisotropy = 0;
    this.anisotropyRotation = 0;
    this.anisotropyMap = null;
    if (params) this.setValues(params);
  }
  copy(s) {
    super.copy(s);
    this.clearcoat = s.clearcoat; this.clearcoatRoughness = s.clearcoatRoughness;
    this.clearcoatNormalMap = s.clearcoatNormalMap; this.ior = s.ior;
    this.iridescence = s.iridescence; this.iridescenceIOR = s.iridescenceIOR;
    this.iridescenceThicknessRange = s.iridescenceThicknessRange.slice();
    this.sheen = s.sheen; this.sheenRoughness = s.sheenRoughness; this.sheenColor.copy(s.sheenColor);
    this.specularIntensity = s.specularIntensity; this.specularColor.copy(s.specularColor);
    this.transmission = s.transmission; this.transmissionMap = s.transmissionMap;
    this.thickness = s.thickness; this.thicknessMap = s.thicknessMap;
    this.attenuationDistance = s.attenuationDistance; this.attenuationColor.copy(s.attenuationColor);
    this.dispersion = s.dispersion; this.anisotropy = s.anisotropy;
    this.anisotropyRotation = s.anisotropyRotation; this.anisotropyMap = s.anisotropyMap;
    return this;
  }
}

export class MeshLambertMaterial extends MeshStandardMaterial {
  constructor(params) { super({ roughness: 0.9, metalness: 0, ...params }); this.isMeshLambertMaterial = true; this.type = 'MeshLambertMaterial'; }
}
export class MeshPhongMaterial extends MeshStandardMaterial {
  constructor(params) {
    const shininess = params?.shininess ?? 30;
    const roughness = Math.max(0.05, Math.min(1, Math.sqrt(2 / (shininess + 2))));
    super({ roughness, metalness: 0, ...params });
    this.isMeshPhongMaterial = true; this.type = 'MeshPhongMaterial';
    this.specular = new Color(params?.specular ?? 0x111111);
    this.shininess = shininess;
  }
}
export class MeshDepthMaterial extends Material {
  constructor(params) {
    super();
    this.isMeshDepthMaterial = true; this.type = 'MeshDepthMaterial';
    this.depthPacking = BasicDepthPacking;
    this.map = null; this.alphaMap = null;
    if (params) this.setValues(params);
  }
}
export class MeshDistanceMaterial extends Material {
  constructor(params) {
    super();
    this.isMeshDistanceMaterial = true; this.type = 'MeshDistanceMaterial';
    this.map = null; this.alphaMap = null;
    if (params) this.setValues(params);
  }
}
export class MeshNormalMaterial extends Material { constructor(p) { super(p); this.isMeshNormalMaterial = true; this.type = 'MeshNormalMaterial'; } }
export class MeshMatcapMaterial extends MeshStandardMaterial { constructor(p) { super(p); this.isMeshMatcapMaterial = true; this.type = 'MeshMatcapMaterial'; this.matcap = p?.matcap ?? null; } }
export class ShadowMaterial extends Material { constructor(p) { super({ transparent: true, ...p }); this.isShadowMaterial = true; this.type = 'ShadowMaterial'; this.color = new Color(p?.color ?? 0x000000); } }
export class SpriteMaterial extends MeshBasicMaterial { constructor(p) { super({ transparent: true, ...p }); this.isSpriteMaterial = true; this.type = 'SpriteMaterial'; this.rotation = p?.rotation ?? 0; this.sizeAttenuation = p?.sizeAttenuation ?? true; } }

export class ShaderMaterial extends Material {
  constructor(params) {
    super();
    this.isShaderMaterial = true;
    this.type = 'ShaderMaterial';
    this.defines = {};
    this.uniforms = {};
    this.vertexShader = ShaderLib.basic.vertexShader;
    this.fragmentShader = ShaderLib.basic.fragmentShader;
    this.glslVersion = GLSL1;
    this.lights = false;
    this.clipping = false;
    this.fog = false;
    this.extensions = {};
    if (params) {
      if (params.uniforms) this.uniforms = params.uniforms;
      const rest = { ...params }; delete rest.uniforms;
      this.setValues(rest);
    }
  }
  copy(s) {
    super.copy(s);
    this.vertexShader = s.vertexShader; this.fragmentShader = s.fragmentShader;
    this.uniforms = cloneUniforms(s.uniforms); this.defines = { ...s.defines };
    this.glslVersion = s.glslVersion; this.lights = s.lights;
    return this;
  }
}

export class RawShaderMaterial extends ShaderMaterial {
  constructor(params) { super(params); this.isRawShaderMaterial = true; this.type = 'RawShaderMaterial'; }
}

export class PointsMaterial extends Material {
  constructor(params) {
    super();
    this.isPointsMaterial = true; this.type = 'PointsMaterial';
    this.color = new Color(0xffffff); this.map = null; this.alphaMap = null;
    this.size = 1; this.sizeAttenuation = true;
    if (params) this.setValues(params);
  }
}

export class LineBasicMaterial extends Material {
  constructor(params) {
    super();
    this.isLineBasicMaterial = true; this.type = 'LineBasicMaterial';
    this.color = new Color(0xffffff); this.linewidth = 1;
    if (params) this.setValues(params);
  }
}
export class LineDashedMaterial extends LineBasicMaterial {
  constructor(params) { super(params); this.isLineDashedMaterial = true; this.type = 'LineDashedMaterial'; this.scale = params?.scale ?? 1; this.dashSize = params?.dashSize ?? 3; this.gapSize = params?.gapSize ?? 1; }
}

// NodeMaterial hierarchy for three/webgpu + three/tsl (supports Three.js r187 subclass hooks!)
export class NodeMaterial extends MeshStandardMaterial {
  constructor(params) {
    super(params);
    this.isNodeMaterial = true; this.type = 'NodeMaterial';
    this.colorNode = null; this.opacityNode = null; this.alphaTestNode = null;
    this.normalNode = null; this.emissiveNode = null; this.roughnessNode = null;
    this.metalnessNode = null; this.aoNode = null; this.positionNode = null;
    this.castShadowPositionNode = null; this.receivedShadowPositionNode = null;
    this.fragmentNode = null; this.vertexNode = null; this.outputNode = null;
    this.envNode = null; this.environmentNode = null; this.lightsNode = null;
    this.lightingModel = null; this.mrtNode = null;
  }
  setupObserver(_builder) { return { hasNode: true, needsRefresh: () => false }; }
  setupEnvironment(builder) { return this.environmentNode ?? this.envNode ?? (builder?.scene?.environment ? null : null); }
  setupLightingModel(_builder) { return this.lightingModel ?? null; }
  setupDiffuseColor(builder) {
    if (builder && this.colorNode) builder._resolvedColorNode = this.colorNode;
  }
  setupVariants(_builder) {}
  setupNormal(_builder) { return this.normalNode ?? normalView; }
}
export class MeshBasicNodeMaterial extends NodeMaterial { constructor(p) { super(p); this.isMeshBasicNodeMaterial = true; this.type = 'MeshBasicNodeMaterial'; } }
export class MeshStandardNodeMaterial extends NodeMaterial { constructor(p) { super(p); this.isMeshStandardNodeMaterial = true; this.type = 'MeshStandardNodeMaterial'; } }
export class MeshPhysicalNodeMaterial extends MeshPhysicalMaterial {
  constructor(p) {
    super(p);
    this.isNodeMaterial = true; this.isMeshPhysicalNodeMaterial = true; this.type = 'MeshPhysicalNodeMaterial';
    this.colorNode = null; this.positionNode = null; this.roughnessNode = null; this.normalNode = null; this.outputNode = null;
  }
}
export class SpriteNodeMaterial extends NodeMaterial { constructor(p) { super({ transparent: true, ...p }); this.isSpriteNodeMaterial = true; this.type = 'SpriteNodeMaterial'; } }

const wrapToGelatin = (w) => (w === ClampToEdgeWrapping ? 'clamp' : w === MirroredRepeatWrapping ? 'mirror' : 'repeat');

/** Convert a Three.js Texture (including ExternalTexture raw GPUTexture!) to a Gelatin texture descriptor. */
export function toGelatinTexture(tex) {
  if (!tex) return null;
  const xf = {};
  if (tex.offset && (tex.offset.x !== 0 || tex.offset.y !== 0)) xf.uvOffset = [tex.offset.x, tex.offset.y];
  if (tex.repeat && (tex.repeat.x !== 1 || tex.repeat.y !== 1)) xf.uvScale = [tex.repeat.x, tex.repeat.y];
  if (tex.rotation) xf.uvRotation = tex.rotation;
  if (tex.channel) xf.texCoord = tex.channel;
  if (tex.wrapS !== undefined) xf.wrapS = wrapToGelatin(tex.wrapS);
  if (tex.wrapT !== undefined) xf.wrapT = wrapToGelatin(tex.wrapT);

  // ExternalTexture: pass raw GPUTexture straight to Gelatin's isGpuTexRef()!
  if (tex.isExternalTexture && tex.sourceTexture) {
    return Object.keys(xf).length ? { texture: tex.sourceTexture, ...xf } : tex.sourceTexture;
  }
  const img = tex.image;
  // VideoTexture, VideoFrame, HTMLVideoElement, CanvasTexture, and explicit dynamic textures
  const isVideo = Boolean(tex.isVideoTexture)
    || (typeof HTMLVideoElement !== 'undefined' && img instanceof HTMLVideoElement)
    || (typeof VideoFrame !== 'undefined' && img instanceof VideoFrame);
  const isDynCanvas = Boolean(tex.isCanvasTexture);
  if (img && (isVideo || isDynCanvas || tex.dynamic)) {
    return {
      source: img,
      bitmap: img,
      dynamic: true,
      ...(isVideo ? { isVideoTexture: true, dimension: 'external', autoUpdate: true } : {}),
      ...(isDynCanvas ? { isCanvasTexture: true, autoUpdate: false } : {}),
      width: tex.width || img.videoWidth || img.displayWidth || img.codedWidth || img.width || 0,
      height: tex.height || img.videoHeight || img.displayHeight || img.codedHeight || img.height || 0,
      flipY: Boolean(tex.flipY),
      ...xf,
    };
  }
  if ((tex.isDataArrayTexture || tex.isData3DTexture) && img?.data && img.width > 0 && img.height > 0) {
    return {
      data: img.data,
      width: img.width,
      height: img.height,
      depthOrArrayLayers: img.depth ?? 1,
      dimension: tex.isDataArrayTexture ? '2d-array' : '3d',
      viewDimension: tex.isDataArrayTexture ? '2d-array' : '3d',
      format: mapThreeTexFormat(tex.format, tex.type, tex.colorSpace),
      ...xf,
    };
  }
  if (tex.isDataTexture && img?.data && img.width > 0 && img.height > 0) {
    return { rgba: img.data, width: img.width, height: img.height, ...xf };
  }
  // Real loaded browser drawable (HTMLImageElement, ImageBitmap, HTMLCanvasElement, OffscreenCanvas)
  if (img && typeof img === 'object') {
    const isHtmlImg = typeof HTMLImageElement !== 'undefined' && img instanceof HTMLImageElement;
    const isBitmap = typeof ImageBitmap !== 'undefined' && img instanceof ImageBitmap;
    const isCanvas = (typeof HTMLCanvasElement !== 'undefined' && img instanceof HTMLCanvasElement)
      || (typeof OffscreenCanvas !== 'undefined' && img instanceof OffscreenCanvas);
    if (isHtmlImg) {
      if (img.complete && img.naturalWidth > 0) {
        return Object.keys(xf).length ? { bitmap: img, ...xf } : img;
      }
      return null; // Still loading asynchronously; renderer updates material on tex.version bump
    }
    if (isBitmap || isCanvas) {
      return Object.keys(xf).length ? { bitmap: img, ...xf } : img;
    }
    if (img.bytes && img.bytes.byteLength > 0) {
      return { bytes: img.bytes, mimeType: img.mimeType, ...xf };
    }
  }
  const g4Tex = tex.userData?._g4Texture;
  if (g4Tex && (g4Tex.bytes || g4Tex.rgba || g4Tex.bitmap)) {
    return Object.keys(xf).length ? { ...g4Tex, ...xf } : g4Tex;
  }
  return null;
}

/** True when a material can take Gelatin's zero-overhead native PBR/Basic Fast Path (no GLSL bridge needed). */
export function isFastPathMaterial(mat) {
  if (!mat) return true;
  if (mat.isShaderMaterial || mat.isRawShaderMaterial || mat.isNodeMaterial || mat.isShadowMaterial) return false;
  if (mat._hasCustomOnBeforeCompile?.()) return false;
  return true;
}

const BLEND_FACTOR_MAP = {
  [ZeroFactor]: 'zero',
  [OneFactor]: 'one',
  [SrcColorFactor]: 'src',
  [OneMinusSrcColorFactor]: 'one-minus-src',
  [SrcAlphaFactor]: 'src-alpha',
  [OneMinusSrcAlphaFactor]: 'one-minus-src-alpha',
  [DstColorFactor]: 'dst',
  [OneMinusDstColorFactor]: 'one-minus-dst',
  [DstAlphaFactor]: 'dst-alpha',
  [OneMinusDstAlphaFactor]: 'one-minus-dst-alpha',
  [SrcAlphaSaturateFactor]: 'src-alpha-saturated',
  [ConstantColorFactor]: 'constant',
  [OneMinusConstantColorFactor]: 'one-minus-constant',
  [ConstantAlphaFactor]: 'constant',
  [OneMinusConstantAlphaFactor]: 'one-minus-constant',
};
const BLEND_OP_MAP = {
  [AddEquation]: 'add',
  [SubtractEquation]: 'subtract',
  [ReverseSubtractEquation]: 'reverse-subtract',
  [MinEquation]: 'min',
  [MaxEquation]: 'max',
};
const STENCIL_COMPARE_MAP = {
  [NeverStencilFunc]: 'never',
  [LessStencilFunc]: 'less',
  [EqualStencilFunc]: 'equal',
  [LessEqualStencilFunc]: 'less-equal',
  [GreaterStencilFunc]: 'greater',
  [NotEqualStencilFunc]: 'not-equal',
  [GreaterEqualStencilFunc]: 'greater-equal',
  [AlwaysStencilFunc]: 'always',
};
const STENCIL_OP_MAP = {
  [ZeroStencilOp]: 'zero',
  [KeepStencilOp]: 'keep',
  [ReplaceStencilOp]: 'replace',
  [IncrementStencilOp]: 'increment-clamp',
  [DecrementStencilOp]: 'decrement-clamp',
  [IncrementWrapStencilOp]: 'increment-wrap',
  [DecrementWrapStencilOp]: 'decrement-wrap',
  [InvertStencilOp]: 'invert',
};

const INCLUDE_RE = /^[ \t]*#include +<([\w\d./]+)>/gm;

/** Expand `#include <chunk>` directives recursively against the live `ShaderChunk` registry. */
export function expandShaderIncludes(source, depth = 0) {
  if (!source || depth > 8) return source ?? '';
  return source.replace(INCLUDE_RE, (_match, name) => {
    const chunk = ShaderChunk[name];
    return chunk === undefined ? '' : expandShaderIncludes(chunk, depth + 1);
  });
}

/** Resolve chained `onBeforeCompile(shader, renderer)` without expanding `#include` (for WASM GLSL bridge Pass 1A). */
export function resolveOnBeforeCompileRaw(mat, renderer = null) {
  const libKey = mat.isMeshPhysicalMaterial ? 'physical' : mat.isMeshStandardMaterial ? 'standard' : mat.isShadowMaterial ? 'shadow' : mat.isMeshDepthMaterial ? 'depth' : mat.isMeshDistanceMaterial ? 'distanceRGBA' : 'basic';
  const base = ShaderLib[libKey] ?? ShaderLib.standard;
  const shader = {
    uniforms: cloneUniforms(base.uniforms),
    vertexShader: base.vertexShader,
    fragmentShader: base.fragmentShader,
    defines: { ...(mat.defines ?? {}) },
  };
  if (mat._hasCustomOnBeforeCompile?.()) mat.onBeforeCompile(shader, renderer);
  return shader;
}

/** Resolve chained `onBeforeCompile(shader, renderer)` while keeping live JS getter uniforms intact, then expand `#include` chunks. */
export function resolveOnBeforeCompile(mat, renderer = null) {
  const shader = resolveOnBeforeCompileRaw(mat, renderer);
  shader.vertexShader = expandShaderIncludes(shader.vertexShader);
  shader.fragmentShader = expandShaderIncludes(shader.fragmentShader);
  return shader;
}

/** Map any standard Three.js material directly into a Gelatin Wave 5 material descriptor (full Khronos PBR + render-state parity!). */
export function toGelatinMaterial(mat) {
  if (!mat) return { color: [0.8, 0.8, 0.8], roughness: 0.5 };
  const c = mat.color ?? { r: 1, g: 1, b: 1 };
  const isGlass = (mat.transmission ?? 0) > 0.05;
  const hasCustomBlend = mat.blending === AdditiveBlending || mat.blending === MultiplyBlending
    || mat.blending === SubtractiveBlending || mat.blending === CustomBlending;
  const layer = isGlass
    ? 'glass'
    : mat.alphaTest > 0 || mat.alphaHash
      ? 'cutout'
      : hasCustomBlend
        ? 'blend'
        : mat.transparent || mat.opacity < 0.999
          ? 'wboit'
          : 'opaque';
  const out = {
    id: `three_mat_${mat.id}`,
    ...(mat.name ? { name: mat.name } : {}),
    layer,
    color: [c.r, c.g, c.b],
    roughness: mat.isMeshBasicMaterial ? 1 : (mat.roughness ?? 0.5),
    metallic: mat.isMeshBasicMaterial ? 0 : (mat.metalness ?? 0),
    opacity: mat.opacity ?? 1,
    alphaCutoff: mat.alphaTest ?? 0,
    doubleSided: mat.side === DoubleSide,
    unlit: Boolean(mat.isMeshBasicMaterial || mat.isLineBasicMaterial || mat.isLineMaterial || mat.isPointsMaterial || mat.isSpriteMaterial),
  };
  if (mat.depthTest === false) out.depthTest = false;
  if (mat.depthWrite === false || (mat.depthWrite === true && layer !== 'opaque' && layer !== 'cutout')) {
    out.depthWrite = Boolean(mat.depthWrite);
  }
  if (mat.colorWrite === false) out.colorWrite = false;
  if (mat.blending === AdditiveBlending) out.blending = 'additive';
  else if (mat.blending === MultiplyBlending) out.blending = 'multiply';
  else if (mat.blending === SubtractiveBlending) out.blending = 'subtractive';
  else if (mat.blending === CustomBlending) {
    out.blending = 'custom';
    out.blend = {
      color: {
        srcFactor: BLEND_FACTOR_MAP[mat.blendSrc] ?? 'src-alpha',
        dstFactor: BLEND_FACTOR_MAP[mat.blendDst] ?? 'one-minus-src-alpha',
        operation: BLEND_OP_MAP[mat.blendEquation] ?? 'add',
      },
      alpha: {
        srcFactor: BLEND_FACTOR_MAP[mat.blendSrcAlpha ?? mat.blendSrc] ?? 'one',
        dstFactor: BLEND_FACTOR_MAP[mat.blendDstAlpha ?? mat.blendDst] ?? 'one-minus-src-alpha',
        operation: BLEND_OP_MAP[mat.blendEquationAlpha ?? mat.blendEquation] ?? 'add',
      },
    };
  } else if (mat.premultipliedAlpha && mat.blending !== NoBlending) {
    out.blending = 'premultiplied';
  }
  if (mat.polygonOffset) {
    out.polygonOffset = true;
    out.polygonOffsetFactor = Number(mat.polygonOffsetFactor) || 0;
    out.polygonOffsetUnits = Number(mat.polygonOffsetUnits) || 0;
  }
  if (mat.wireframe) {
    out.wireframe = true;
    if (mat.wireframeLinewidth != null && mat.wireframeLinewidth > 0) out.wireframeWidth = mat.wireframeLinewidth;
  }
  if (Array.isArray(mat.clippingPlanes) && mat.clippingPlanes.length > 0) {
    out.clipPlanes = mat.clippingPlanes.map((p) => (
      Array.isArray(p) || ArrayBuffer.isView(p)
        ? [p[0], p[1], p[2], p[3]]
        : [p.normal?.x ?? 0, p.normal?.y ?? 1, p.normal?.z ?? 0, p.constant ?? 0]
    ));
    if (mat.clipIntersection) out.clipIntersection = true;
  }
  if (mat.stencilWrite || (mat.stencilFunc != null && mat.stencilFunc !== AlwaysStencilFunc)) {
    out.stencil = {
      compare: STENCIL_COMPARE_MAP[mat.stencilFunc] ?? 'always',
      failOp: STENCIL_OP_MAP[mat.stencilFail] ?? 'keep',
      depthFailOp: STENCIL_OP_MAP[mat.stencilZFail] ?? 'keep',
      passOp: STENCIL_OP_MAP[mat.stencilZPass] ?? 'keep',
      readMask: mat.stencilFuncMask ?? 0xff,
      writeMask: mat.stencilWrite ? (mat.stencilWriteMask ?? 0xff) : 0,
      reference: (mat.stencilRef ?? 0) & 0xff,
    };
  }
  if (mat.isPointsMaterial) {
    out.pointSize = Number(mat.size) > 0 ? mat.size : 4;
    out.sizeAttenuation = Boolean(mat.sizeAttenuation);
    if (mat.pointShape) out.pointShape = mat.pointShape;
  }
  if (mat.isLineBasicMaterial || mat.isLineDashedMaterial || mat.isLineMaterial) {
    out.lineWidth = Number(mat.linewidth) > 0 ? mat.linewidth : 1;
    if (mat.worldUnits) out.lineWorldUnits = true;
    if (mat.isLineDashedMaterial || mat.dashed) {
      out.lineDash = [Number(mat.dashSize) || 3, Number(mat.gapSize) || 1];
    }
  }
  if (mat.isSpriteMaterial) {
    out.billboard = true;
    out.spriteRotation = Number(mat.rotation) || 0;
    out.sizeAttenuation = mat.sizeAttenuation !== false;
  }
  if (mat.emissive) {
    out.emissive = [mat.emissive.r, mat.emissive.g, mat.emissive.b];
    out.emissiveIntensity = mat.emissiveIntensity ?? 1;
  }
  if (mat.normalScale) out.normalStrength = mat.normalScale.x;
  if (mat.aoMapIntensity !== undefined) out.aoStrength = mat.aoMapIntensity;
  if (mat.lightMap || (mat.lightMapIntensity !== undefined && mat.lightMapIntensity !== 1)) {
    out.lightmapIntensity = mat.lightMapIntensity ?? 1;
    if (mat.lightMap?.channel !== undefined && mat.lightMap.channel !== 0) {
      out.lightmapTexCoord = mat.lightMap.channel;
    }
    if (mat.userData?.lightmapReplacesAmbient !== undefined) {
      out.lightmapReplacesAmbient = Boolean(mat.userData.lightmapReplacesAmbient);
    }
  }
  if (mat.clearcoat) { out.clearcoat = mat.clearcoat; out.clearcoatRoughness = mat.clearcoatRoughness ?? 0.08; }
  if (mat.ior !== undefined) out.ior = mat.ior;
  if (isGlass) {
    out.transmission = mat.transmission;
    out.thickness = mat.thickness ?? 0;
    out.dispersion = mat.dispersion ?? 0;
    const dist = mat.attenuationDistance;
    const ac = mat.attenuationColor;
    if (ac && Number.isFinite(dist) && dist > 0) {
      out.absorption = [ac.r, ac.g, ac.b].map((v) => (v < 1 ? -Math.log(Math.max(v, 1e-6)) / dist : 0));
    }
  }
  if (mat.sheen > 0 && mat.sheenColor) {
    out.sheenColor = [mat.sheenColor.r * mat.sheen, mat.sheenColor.g * mat.sheen, mat.sheenColor.b * mat.sheen];
    out.sheenRoughness = mat.sheenRoughness ?? 1;
  }
  if (mat.iridescence > 0) {
    out.iridescence = mat.iridescence;
    out.iridescenceIor = mat.iridescenceIOR ?? 1.3;
    out.iridescenceThicknessRange = mat.iridescenceThicknessRange ?? [100, 400];
  }
  if (mat.anisotropy) {
    out.anisotropy = mat.anisotropy;
    out.anisoAngle = mat.anisotropyRotation ?? 0;
  }
  if (mat.specularIntensity !== undefined) out.specularFactor = mat.specularIntensity;
  if (mat.specularColor) out.specularColor = [mat.specularColor.r, mat.specularColor.g, mat.specularColor.b];

  const slots = [
    ['map', 'baseColorTexture'],
    ['normalMap', 'normalTexture'],
    ['roughnessMap', 'metallicRoughnessTexture'],
    ['aoMap', 'occlusionTexture'],
    ['lightMap', 'lightmapTexture'],
    ['emissiveMap', 'emissiveTexture'],
    ['transmissionMap', 'transmissionTexture'],
    ['anisotropyMap', 'anisotropyTexture'],
    ['thicknessMap', 'thicknessTexture'],
    ['clearcoatNormalMap', 'clearcoatNormalTexture'],
  ];
  for (const [srcK, dstK] of slots) {
    const tex = mat[srcK] ?? (srcK === 'roughnessMap' ? mat.metalnessMap : null);
    if (!tex) continue;
    const gTex = toGelatinTexture(tex);
    if (gTex) out[dstK] = gTex;
  }
  if (mat.map) {
    if (mat.map.repeat) out.uvScale = [mat.map.repeat.x, mat.map.repeat.y];
    if (mat.map.offset) out.uvOffset = [mat.map.offset.x, mat.map.offset.y];
    if (mat.map.rotation) out.uvRotation = mat.map.rotation;
    out.wrapS = wrapToGelatin(mat.map.wrapS);
    out.wrapT = wrapToGelatin(mat.map.wrapT);
  }
  return out;
}
