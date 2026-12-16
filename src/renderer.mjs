// @gelatin/three-bridge WebGLRenderer & WebGPURenderer:
// Direct WebGpuCinemaRenderer fast-path (PBR/CLOD/Clustered-Lights/GPU-Cull/Flat-Slab)
// + Live WebGPU GLSL-to-WGSL CustomShaderManager + MRT RenderTarget + Gate 1-5 Telemetry.
import { createScene } from '@gelatin/engine';
import { WebGpuCinemaRenderer } from '@gelatin/engine/gpu';
import {
  ACESFilmicToneMapping, AgXToneMapping, GreaterEqualCompare, LessEqualCompare, LinearFilter,
  NeutralToneMapping, NoToneMapping, RGBAFormat, SRGBColorSpace, UnsignedByteType, WebGPUCoordinateSystem,
} from './constants.mjs';
import { CustomShaderManager } from './custom-shader-pass.mjs';
import { loadGlslBridge } from './glsl-bridge-loader.mjs';
import { NeutralToneMapPass } from './neutral-tonemap-pass.mjs';
import { AlphaCompositePass } from './alpha-composite-pass.mjs';
import { toGelatinMesh } from './geometry.mjs';
import { isFastPathMaterial, resolveOnBeforeCompile, toGelatinMaterial, toGelatinTexture } from './materials.mjs';
import { Box3, Color, Frustum, Matrix4, Quaternion, Sphere, Vector2, Vector3, Vector4, srgbToLinear } from './math.mjs';
import { Raycaster, warmupRaycasterBvh } from './raycaster.mjs';
import { Camera, PerspectiveCamera, WORLD_SLAB, loadXformWasm } from './scene-graph.mjs';
import { DepthTexture, Texture } from './textures.mjs';
import { compileNodeMaterial } from './tsl-compiler.mjs';

let _rtId = 1;
const _tmpV3a = new Vector3();
const _tmpV3b = new Vector3();
const _tmpM4a = new Matrix4();
const _tmpM4b = new Matrix4();
const _tmpQuat = new Quaternion();
const _tmpProjRz = new Float32Array(16);
const _frustum = new Frustum();
const _projScreenMat = new Matrix4();
const _tmpSphere = new Sphere();
const _ZERO_SOFTBOXES = Object.freeze([]);
const _ZERO_ENV_HDRI = Object.freeze({ width: 4, height: 2, data: new Float32Array(4 * 2 * 4) });
const _EMPTY_RT_LIGHT_INFO = Object.freeze({
  scene: null,
  sunLight: null,
  environmentIntensity: 1,
  hasSun: false,
  sunDir: Object.freeze([0.4, 0.8, 0.4]),
  sunColor: Object.freeze([1, 1, 1]),
  sunIntensity: 0,
  rimDir: Object.freeze([0, 1, 0]),
  rimColor: Object.freeze([0, 0, 0]),
  ambientColor: Object.freeze([0, 0, 0]),
  hemiSkyColor: Object.freeze([0, 0, 0]),
  hemiGroundColor: Object.freeze([0, 0, 0]),
  fogType: null,
  fogColor: Object.freeze([0, 0, 0]),
  fogDensity: 0,
  fogNear: 1,
  fogFar: 1000,
});
const _texMeanCache = new WeakMap();
let _meanCanvas = null;
let _meanCtx = null;

function getTextureMeanLinearColor(tex) {
  const img = tex?.image;
  if (!img || typeof img !== 'object') return null;
  const cached = _texMeanCache.get(img);
  if (cached) return cached;
  const isHtml = typeof HTMLImageElement !== 'undefined' && img instanceof HTMLImageElement;
  if (isHtml && (!img.complete || !img.naturalWidth)) return null;
  const isDrawable = isHtml
    || (typeof ImageBitmap !== 'undefined' && img instanceof ImageBitmap)
    || (typeof HTMLCanvasElement !== 'undefined' && img instanceof HTMLCanvasElement)
    || (typeof OffscreenCanvas !== 'undefined' && img instanceof OffscreenCanvas);
  if (!isDrawable) return null;
  try {
    if (!_meanCtx) {
      if (typeof OffscreenCanvas !== 'undefined') _meanCanvas = new OffscreenCanvas(8, 8);
      else if (typeof document !== 'undefined') { _meanCanvas = document.createElement('canvas'); _meanCanvas.width = 8; _meanCanvas.height = 8; }
      _meanCtx = _meanCanvas?.getContext?.('2d', { willReadFrequently: true }) ?? null;
    }
    if (!_meanCtx) return null;
    _meanCtx.drawImage(img, 0, 0, 8, 8);
    const d = _meanCtx.getImageData(0, 0, 8, 8).data;
    const isSrgb = tex.colorSpace === SRGBColorSpace;
    let r = 0, g = 0, b = 0;
    for (let i = 0; i < d.length; i += 4) {
      const cr = d[i] / 255, cg = d[i + 1] / 255, cb = d[i + 2] / 255;
      r += isSrgb ? srgbToLinear(cr) : cr;
      g += isSrgb ? srgbToLinear(cg) : cg;
      b += isSrgb ? srgbToLinear(cb) : cb;
    }
    const n = d.length >>> 2;
    const res = [r / n, g / n, b / n];
    _texMeanCache.set(img, res);
    return res;
  } catch {
    return null;
  }
}

export class WebGLRenderTarget {
  constructor(width = 1, height = 1, options = {}) {
    this.isWebGLRenderTarget = true;
    this.isRenderTarget = true;
    this.id = _rtId++;
    this.width = Math.max(1, width | 0);
    this.height = Math.max(1, height | 0);
    this.depth = options.depth ?? 1;
    this.scissor = new Vector4(0, 0, this.width, this.height);
    this.scissorTest = false;
    this.viewport = new Vector4(0, 0, this.width, this.height);
    this.samples = options.samples ?? 0;
    this.depthBuffer = options.depthBuffer !== false;
    this.resolveDepthBuffer = options.resolveDepthBuffer !== false;
    this.stencilBuffer = Boolean(options.stencilBuffer);
    this._depthTexture = null;
    if (options.depthTexture) this.depthTexture = options.depthTexture;
    const count = options.count !== undefined ? Math.max(0, options.count | 0) : 1;
    this.textures = [];
    for (let i = 0; i < count; i++) {
      const tex = new Texture(
        { width: this.width, height: this.height },
        undefined, options.wrapS, options.wrapT,
        options.magFilter ?? LinearFilter, options.minFilter ?? LinearFilter,
        options.format ?? RGBAFormat, options.type ?? UnsignedByteType,
        options.anisotropy ?? 1, options.colorSpace,
      );
      tex.isRenderTargetTexture = true;
      tex.generateMipmaps = Boolean(options.generateMipmaps);
      tex.userData._renderTarget = this;
      tex.userData._attachmentIndex = i;
      this.textures.push(tex);
    }
    this._cpuPixels = null;
  }
  get texture() { return this.textures[0] ?? null; }
  set texture(t) { this.textures[0] = t; }
  get depthTexture() { return this._depthTexture; }
  set depthTexture(t) {
    this._depthTexture = t ?? null;
    if (t) {
      t.userData._renderTarget = this;
      t.isDepthTexture = true;
    }
  }
  setSize(width, height, depth = 1) {
    const nw = Math.max(1, width | 0);
    const nh = Math.max(1, height | 0);
    const changed = nw !== this.width || nh !== this.height || depth !== this.depth;
    this.width = nw;
    this.height = nh;
    this.depth = depth;
    this.viewport.set(0, 0, this.width, this.height);
    this.scissor.set(0, 0, this.width, this.height);
    for (const t of this.textures) {
      t.image = { width: this.width, height: this.height };
      if (changed) t.version++;
    }
    if (this.depthTexture) {
      this.depthTexture.image = { width: this.width, height: this.height };
      if (changed) this.depthTexture.version++;
    }
  }
  clone() {
    const t0 = this.textures[0];
    return new WebGLRenderTarget(this.width, this.height, {
      count: this.textures.length,
      samples: this.samples,
      depthBuffer: this.depthBuffer,
      resolveDepthBuffer: this.resolveDepthBuffer,
      stencilBuffer: this.stencilBuffer,
      format: t0?.format ?? RGBAFormat,
      type: t0?.type ?? UnsignedByteType,
      minFilter: t0?.minFilter ?? LinearFilter,
      magFilter: t0?.magFilter ?? LinearFilter,
      wrapS: t0?.wrapS,
      wrapT: t0?.wrapT,
      anisotropy: t0?.anisotropy ?? 1,
      colorSpace: t0?.colorSpace,
      generateMipmaps: t0?.generateMipmaps ?? false,
    });
  }
  dispose() {
    if (this._g4OnDispose) { try { this._g4OnDispose(); } catch {} this._g4OnDispose = null; }
    for (const t of this.textures) t.dispose();
    this.depthTexture?.dispose?.();
  }
}

export class RenderTarget extends WebGLRenderTarget {}

export class WebGLCubeRenderTarget extends WebGLRenderTarget {
  constructor(size = 256, options = {}) {
    super(size, size, options);
    this.isWebGLCubeRenderTarget = true;
    this.isCubeRenderTarget = true;
    this.texture.viewDimension = 'cube';
  }
  fromEquirectangularTexture(_renderer, texture) {
    this.texture.userData._g4HdriSource = texture.userData?._g4HdriSource ?? texture;
    return this;
  }
}
export class CubeRenderTarget extends WebGLCubeRenderTarget {}

const _CUBE_FACE_DIRS = [
  [[1, 0, 0], [0, 1, 0]],
  [[-1, 0, 0], [0, 1, 0]],
  [[0, 1, 0], [0, 0, -1]],
  [[0, -1, 0], [0, 0, 1]],
  [[0, 0, 1], [0, 1, 0]],
  [[0, 0, -1], [0, 1, 0]],
];

export class CubeCamera {
  constructor(near = 0.1, far = 1000, renderTarget = new CubeRenderTarget(256)) {
    this.isCubeCamera = true;
    this.position = new Vector3();
    this.renderTarget = renderTarget;
    this.near = near; this.far = far;
    this.children = _CUBE_FACE_DIRS.map(([dir, up]) => {
      const cam = new PerspectiveCamera(90, 1, near, far);
      cam.up.set(up[0], up[1], up[2]);
      cam.lookAt(dir[0], dir[1], dir[2]);
      return cam;
    });
  }
  updateMatrixWorld() {}
  update(renderer, scene) {
    if (!renderer || !scene) return;
    const g4 = renderer._g4Renderer;
    if (g4?.initialized && typeof g4.renderToCubemap === 'function') {
      renderer._syncScene?.(scene, this.children[0]);
      const rt = this.renderTarget;
      const nowSec = typeof performance !== 'undefined' ? performance.now() * 0.001 : 0;
      const handle = g4.renderToCubemap([this.position.x, this.position.y, this.position.z], nowSec, {
        size: rt?.width ?? 256,
        near: this.near,
        far: this.far,
        pmrem: Boolean(rt?.texture?.generateMipmaps),
        target: this._g4CubeHandle ?? null,
      });
      if (handle && rt?.texture) {
        this._g4CubeHandle = handle;
        rt.texture.sourceTexture = handle.texture;
        rt.texture.userData._g4Cubemap = handle;
        rt.texture.userData._g4GpuTexture = handle.texture;
        rt.texture.needsUpdate = true;
        return;
      }
    }
    const prevRt = renderer.getRenderTarget();
    const prevFace = renderer.getActiveCubeFace();
    const prevMip = renderer.getActiveMipmapLevel();
    const rev = Boolean(renderer.reversedDepthBuffer);
    for (let f = 0; f < 6; f++) {
      const cam = this.children[f];
      const [dir, up] = _CUBE_FACE_DIRS[f];
      cam.coordinateSystem = WebGPUCoordinateSystem;
      cam._reversedDepth = rev;
      cam.updateProjectionMatrix();
      cam.position.copy(this.position);
      cam.up.set(up[0], up[1], up[2]);
      cam.lookAt(this.position.x + dir[0], this.position.y + dir[1], this.position.z + dir[2]);
      cam.updateMatrixWorld(true);
      renderer.setRenderTarget(this.renderTarget, f);
      renderer.render(scene, cam);
    }
    renderer.setRenderTarget(prevRt, prevFace, prevMip);
  }
}

export class PMREMGenerator {
  constructor(renderer) {
    this._renderer = renderer;
    this._cache = new WeakMap();
  }
  compileEquirectangularShader() {}
  compileCubemapShader() {}
  fromEquirectangular(equirectangular) {
    if (this._cache.has(equirectangular)) return this._cache.get(equirectangular);
    const rt = new WebGLRenderTarget(256, 128, { format: RGBAFormat });
    rt.texture.userData._g4Pmrem = true;
    rt.texture.userData._g4HdriSource = equirectangular?.userData?._g4HdriSource ?? equirectangular;
    this._cache.set(equirectangular, rt);
    return rt;
  }
  fromCubemap(cubemap, renderTarget = null) {
    if (renderTarget) {
      this._renderer?._customPassMgr?.prefilterCubeToTarget?.(cubemap, renderTarget);
      return renderTarget;
    }
    const rt = new WebGLRenderTarget(256, 128, { format: RGBAFormat });
    rt.texture.userData._g4Pmrem = true;
    rt.texture.userData._g4HdriSource = cubemap?.userData?._g4HdriSource ?? cubemap;
    return rt;
  }
  fromScene(scene) {
    const rt = new WebGLRenderTarget(256, 128, { format: RGBAFormat });
    rt.texture.userData._g4Pmrem = true;
    rt.texture.userData._g4HdriScene = scene;
    return rt;
  }
  dispose() {}
}

export class QuadMesh {
  constructor(material = null) {
    this.isQuadMesh = true;
    this.material = material;
    this.camera = new Camera();
  }
  render(renderer) {
    renderer?._recordQuadPass?.(this);
  }
}

export class PostProcessing {
  constructor(renderer, outputNode = null) {
    this.renderer = renderer;
    this.outputNode = outputNode;
  }
  render() { this.renderer?._flushNativePost?.(); }
  async renderAsync() { this.render(); }
}

function linearToSrgbCh(c) {
  const x = Math.max(0, c);
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}
function linearToSrgb3(rgb) {
  return [linearToSrgbCh(rgb[0]), linearToSrgbCh(rgb[1]), linearToSrgbCh(rgb[2])];
}

function agxCurve(x) {
  const v = Math.max(0, Math.min(1, (Math.log2(Math.max(x, 1e-6)) + 12.47393) / 16.5));
  const v2 = v * v, v4 = v2 * v2;
  return 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
}
function evalG4Agx(c) {
  const v0 = agxCurve(0.84248 * c[0] + 0.07843 * c[1] + 0.07922 * c[2]);
  const v1 = agxCurve(0.04233 * c[0] + 0.87847 * c[1] + 0.07917 * c[2]);
  const v2 = agxCurve(0.04238 * c[0] + 0.07843 * c[1] + 0.87914 * c[2]);
  return [
    Math.max(0, Math.min(1, 1.19688 * v0 - 0.09802 * v1 - 0.09903 * v2)),
    Math.max(0, Math.min(1, -0.0529 * v0 + 1.1519 * v1 - 0.09896 * v2)),
    Math.max(0, Math.min(1, -0.05297 * v0 - 0.09804 * v1 + 1.15107 * v2)),
  ];
}
function evalThreeAgxSrgb(c) {
  const v0 = agxCurve(0.856627153315983 * c[0] + 0.0951212405381588 * c[1] + 0.0482516061458583 * c[2]);
  const v1 = agxCurve(0.137318972929847 * c[0] + 0.761241990602591 * c[1] + 0.101439036467562 * c[2]);
  const v2 = agxCurve(0.11189821299995 * c[0] + 0.0767994186031903 * c[1] + 0.811302368396859 * c[2]);
  const o0 = Math.max(0, 1.1271005818144368 * v0 - 0.11060664309660323 * v1 - 0.016493938717834573 * v2);
  const o1 = Math.max(0, -0.1413297634984383 * v0 + 1.157823702216272 * v1 - 0.016493938717834257 * v2);
  const o2 = Math.max(0, -0.14132976349843826 * v0 - 0.11060664309660294 * v1 + 1.2519364065950405 * v2);
  return [
    linearToSrgbCh(Math.pow(o0, 2.2)),
    linearToSrgbCh(Math.pow(o1, 2.2)),
    linearToSrgbCh(Math.pow(o2, 2.2)),
  ];
}
const _agxBgCache = new Map();
/** Match Gelatin's AGX_CORE solid background output exactly to Three.js r187 AgXToneMapping + linearToSrgb. */
function matchThreeAgxBg(rawBg, threeExp, g4Exp) {
  const key = `${rawBg[0].toFixed(6)}|${rawBg[1].toFixed(6)}|${rawBg[2].toFixed(6)}|${threeExp.toFixed(4)}|${g4Exp.toFixed(4)}`;
  const hit = _agxBgCache.get(key);
  if (hit) return hit;
  const target = evalThreeAgxSrgb([rawBg[0] * threeExp, rawBg[1] * threeExp, rawBg[2] * threeExp]);
  const lo = [0, 0, 0], hi = [4, 4, 4], cur = [rawBg[0], rawBg[1], rawBg[2]];
  for (let it = 0; it < 20; it++) {
    const out = evalG4Agx([cur[0] * g4Exp, cur[1] * g4Exp, cur[2] * g4Exp]);
    for (let k = 0; k < 3; k++) {
      if (out[k] < target[k]) lo[k] = cur[k]; else hi[k] = cur[k];
      cur[k] = 0.5 * (lo[k] + hi[k]);
    }
  }
  if (_agxBgCache.size > 64) _agxBgCache.clear();
  _agxBgCache.set(key, cur);
  return cur;
}

function mapToneMapping(tm) {
  if (tm === NoToneMapping) return 'none';
  if (tm === NeutralToneMapping) return 'pbr-neutral';
  if (tm === AgXToneMapping || tm === ACESFilmicToneMapping) return 'agx';
  return 'agx';
}

/**
 * Extract camera pose & BIT-EXACT Reversed-Z projection matrix directly from Three.js camera matrices
 * (`P_rz.row2 = (P.row3 - P.row2) * 0.5`) so perspective, ortho, zoom & sub-frustum offsets match 1:1!
 */
function extractCameraPose(camera) {
  camera.updateWorldMatrix(true, false);
  const eye = _tmpV3a.setFromMatrixPosition(camera.matrixWorld);
  const fwd = camera.getWorldDirection(_tmpV3b);
  const e = camera.matrixWorld.elements;
  const up = [e[4], e[5], e[6]];
  const upLen = Math.hypot(up[0], up[1], up[2]) || 1;
  up[0] /= upLen; up[1] /= upLen; up[2] /= upLen;

  const pe = camera.projectionMatrix.elements;
  _tmpProjRz.set(pe);
  // OpenGL [-w, +w] -> WebGPU Reversed-Z [w, 0]: z_rz = (w - z_gl) * 0.5
  _tmpProjRz[2] = (pe[3] - pe[2]) * 0.5;
  _tmpProjRz[6] = (pe[7] - pe[6]) * 0.5;
  _tmpProjRz[10] = (pe[11] - pe[10]) * 0.5;
  _tmpProjRz[14] = (pe[15] - pe[14]) * 0.5;

  return {
    eye: [eye.x, eye.y, eye.z],
    target: [eye.x + fwd.x * 5, eye.y + fwd.y * 5, eye.z + fwd.z * 5],
    up,
    near: camera.near ?? 0.1,
    far: camera.far ?? 2000,
    fovY: camera.isOrthographicCamera ? (45 * Math.PI) / 180 : ((camera.fov ?? 50) / (camera.zoom || 1)) * (Math.PI / 180),
    view: camera.matrixWorldInverse.elements,
    projReversedZ: _tmpProjRz,
    layerMask: (camera.layers?.mask ?? 1) >>> 0,
  };
}

function buildStructuralSnapshot(scene, camera) {
  if (!scene || !camera) return null;
  scene.updateMatrixWorld();
  camera.updateWorldMatrix(true, false);

  let drawnTriangles = 0;
  let visibleMeshes = 0;
  const passClasses = { opaque: 0, transparent: 0, cutout: 0, custom: 0 };
  const worldBox = new Box3();
  const objBox = new Box3();

  scene.traverseVisible((obj) => {
    if (!obj.isMesh || !obj.geometry?.attributes?.position) return;
    const geom = obj.geometry;
    const mat = scene.overrideMaterial ?? (Array.isArray(obj.material) ? obj.material[0] : obj.material);
    if (mat && mat.visible === false) return;

    const idxCount = geom.index ? geom.index.count : geom.attributes.position.count;
    const baseTris = Math.floor(idxCount / 3);
    const count = obj.isInstancedMesh ? obj.count : 1;
    let activeInstances = count;
    if (obj.isInstancedMesh && obj.instanceColor) {
      const col = obj.instanceColor.array;
      activeInstances = 0;
      for (let k = 0; k < count; k++) if (col[k * 3] >= 0) activeInstances++;
    }
    drawnTriangles += baseTris * activeInstances;
    visibleMeshes += 1;

    if (!isFastPathMaterial(mat)) passClasses.custom++;
    else if (mat?.alphaTest > 0) passClasses.cutout++;
    else if (mat?.transparent || (mat?.transmission ?? 0) > 0.05) passClasses.transparent++;
    else passClasses.opaque++;

    if (!geom.boundingBox) geom.computeBoundingBox();
    if (geom.boundingBox && !geom.boundingBox.isEmpty()) {
      if (obj.isInstancedMesh) {
        for (let k = 0; k < count; k++) {
          if (obj.instanceColor && obj.instanceColor.array[k * 3] < 0) continue;
          obj.getMatrixAt(k, _tmpM4a);
          _tmpM4b.multiplyMatrices(obj.matrixWorld, _tmpM4a);
          objBox.copy(geom.boundingBox).applyMatrix4(_tmpM4b);
          worldBox.union(objBox);
        }
      } else {
        objBox.copy(geom.boundingBox).applyMatrix4(obj.matrixWorld);
        worldBox.union(objBox);
      }
    }
  });

  const vp = _tmpM4a.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const pos = _tmpV3a.setFromMatrixPosition(camera.matrixWorld);
  const quat = camera.getWorldQuaternion(_tmpQuat);
  return {
    drawnTriangles,
    visibleMeshes,
    cameraViewProj: Array.from(vp.elements),
    cameraPosition: [pos.x, pos.y, pos.z],
    cameraQuaternion: [quat.x, quat.y, quat.z, quat.w],
    worldAABB: worldBox.isEmpty() ? null : {
      min: [worldBox.min.x, worldBox.min.y, worldBox.min.z],
      max: [worldBox.max.x, worldBox.max.y, worldBox.max.z],
    },
    passClasses,
  };
}

function runRaycastGrid5x5(scene, camera) {
  if (!scene || !camera) return null;
  const rc = new Raycaster();
  const coords = new Vector2();
  const grid = [-0.6, -0.3, 0, 0.3, 0.6];
  const out = [];
  for (let iy = 0; iy < grid.length; iy++) {
    for (let ix = 0; ix < grid.length; ix++) {
      coords.set(grid[ix], grid[iy]);
      rc.setFromCamera(coords, camera);
      const hits = rc.intersectObjects(scene.children, true);
      if (hits.length > 0) {
        const h = hits[0];
        out.push({
          hit: true,
          distance: +h.distance.toFixed(6),
          objectName: h.object?.name || '',
          instanceId: h.instanceId ?? null,
        });
      } else {
        out.push({ hit: false, distance: null, objectName: null, instanceId: null });
      }
    }
  }
  return out;
}

export class WebGLRenderer {
  constructor(parameters = {}) {
    this.isWebGLRenderer = true;
    this.parameters = parameters;
    this.domElement = parameters.canvas ?? (typeof document !== 'undefined' ? document.createElement('canvas') : {
      width: 300, height: 150, style: {}, addEventListener() {}, removeEventListener() {}, getBoundingClientRect: () => ({ width: 300, height: 150, left: 0, top: 0 }),
    });
    this.autoClear = true;
    this.autoClearColor = true;
    this.autoClearDepth = true;
    this.autoClearStencil = true;
    this.sortObjects = true;
    this.clippingPlanes = [];
    this.localClippingEnabled = false;
    this.outputColorSpace = SRGBColorSpace;
    this.toneMapping = parameters.toneMapping ?? NoToneMapping;
    this.toneMappingExposure = parameters.toneMappingExposure ?? 1.0;
    this.reversedDepthBuffer = Boolean(parameters.reversedDepthBuffer);
    this.shadowMap = { enabled: false, type: 2, autoUpdate: true, needsUpdate: false };
    this.info = {
      render: { frame: 0, calls: 0, drawCalls: 0, triangles: 0, points: 0, lines: 0 },
      memory: { geometries: 0, textures: 0 },
      programs: [],
      autoReset: true,
      reset() { this.render.calls = 0; this.render.drawCalls = 0; this.render.triangles = 0; this.render.points = 0; this.render.lines = 0; },
    };
    this.capabilities = {
      isWebGL2: true, maxTextures: 16, maxVertexTextures: 16, maxTextureSize: 8192,
      maxCubemapSize: 8192, maxAttributes: 16, maxAnisotropy: 16,
      logarithmicDepthBuffer: Boolean(parameters.logarithmicDepthBuffer),
      precision: 'highp',
      getMaxAnisotropy: () => 16,
    };
    this.debug = { checkShaderErrors: true, onShaderError: null };
    this.xr = {
      enabled: false,
      isPresenting: false,
      setAnimationLoop() {},
      getCamera(c) { return c; },
    };
    this._activeCubeFace = 0;
    this._activeMipmapLevel = 0;

    this._width = this.domElement.width || 300;
    this._height = this.domElement.height || 150;
    this._pixelRatio = 1;
    this._clearColor = new Color(0x000000);
    this._clearAlpha = parameters.alpha ? 0 : 1;
    this._renderTarget = null;
    this._viewport = new Vector4(0, 0, this._width, this._height);
    this._scissor = new Vector4(0, 0, this._width, this._height);
    this._scissorTest = false;
    this._animLoop = null;
    this._rafId = 0;
    this._disposed = false;
    this._autoPromoteClodTris = parameters.autoPromoteClodTris ?? 50000;

    // Direct WebGpuCinemaRenderer backing state
    this._g4Renderer = null;
    this._g4InitProm = null;
    this._g4Scene = null;
    this._g4SceneUploaded = false;
    this._g4Objects = new Map(); // bridgeId -> { obj, g4Id, worldVer, matVer, instVer, geomId, visible }
    this._g4MatCache = new Map(); // matId -> Gelatin material object (prevents duplicate-id collision across frames/LODs)
    this._g4FastOrderSig = '';
    this._g4CustomShaders = new WeakMap();
    this._customPassMgr = null;
    this._g4HdriRef = null;
    this._g4ToneApplied = null;
    this._g4GpuResources = new WeakMap();
    this._g4DynamicTextures = new WeakMap();
    this._nativePostFx = { bloomStrength: 0, bloomThreshold: 1.0, ssao: false, ssr: false, taa: false, outputToneMapped: false, unrealBloomPass: null, selection: null };
    this._lastSelectionKey = '';
    this._lastCamLayerMask = -1;
    this._activePreHookBound = false;
    this._activePreHookKind = 'none';
    this._lastPostBloomStr = -1;
    this._lastPostBloomThr = -1;
    this._neutralTmPass = null;
    this._alphaCompositePass = null;
    this._lastFastDraws = 0;
    this._lastTimestampMs = 0;
    this._lastScene = null;
    this._lastCamera = null;
    this._lastSwapScene = null;
    this._lastSwapCamera = null;
    this._preInitOps = [];
    this._preInitSeenRts = new Set();
    this._preInitSwapSeen = false;
    this._glShim = null;
    this._lastEnvPatch = null;
    this._lastEnvKey = '';
    this._lastLightsKey = '';
    this._lastAreaLightsKey = '';
    this._drsScale = 1.0;
    this._hasCustomObjects = false;
    this._dirtyPosIds = [];
    this._dirtyPosBuf = new Float32Array(256 * 3);
    this._seenFastIds = new Set();
    this._activeCustomIds = new Set();
    this._bootTimeMs = typeof performance !== 'undefined' ? performance.now() : 0;

    const self = this;
    this._telemetry = {
      activeBackend: 'gelatin-webgpu',
      bridgeVersion: '0.1.0',
      owningContext: false,
      syncBakeCompanionActive: false,
      fastPathDraws: 0,
      customShaderDraws: 0,
      fieldGraphDraws: 0,
      clodMeshes: 0,
      coalescedGroups: 0,
      drawCalls: { fastPath: 0, tsl: 0, glslBridge: 0, syncBake: 0 },
      totalDrawCalls: 0,
      triangles: 0,
      frames: 0,
      quadPasses: 0,
      gpuFrameTimesMs: [],
      getStructuralSnapshot: () => buildStructuralSnapshot(self._lastScene, self._lastCamera),
      raycastGrid5x5: () => runRaycastGrid5x5(self._lastScene, self._lastCamera),
    };

    // Raw GPUDevice interop object (tokyo-platform compatible!)
    this.backend = {
      isWebGPUBackend: true,
      trackTimestamp: false,
      get device() { return self._g4Renderer?.device ?? self._mockDevice ?? null; },
      get(resource) { return self._g4GpuResources.get(resource) ?? {}; },
      getBufferAttribute(attr) { return self._g4GpuResources.get(attr) ?? {}; },
      hasFeature(name) { return self.hasFeature(name); },
    };
    // Three.js WebGLRenderer.extensions surface backed by native WebGPU capabilities (zero WebGL2 context creation!)
    const _extSupported = new Set([
      'EXT_color_buffer_float',
      'EXT_color_buffer_half_float',
      'OES_texture_float_linear',
      'OES_texture_half_float_linear',
      'EXT_texture_filter_anisotropic',
      'WEBGL_depth_texture',
      'OES_standard_derivatives',
      'OES_element_index_uint',
      'EXT_frag_depth',
      'WEBGL_draw_buffers',
    ]);
    this.extensions = {
      has(name) {
        if (name === 'WEBGL_compressed_texture_s3tc' || name === 'WEBGL_compressed_texture_s3tc_srgb') {
          return self.hasFeature('texture-compression-bc');
        }
        return _extSupported.has(name);
      },
      get(name) {
        return this.has(name) ? {} : null;
      },
      init() {},
    };
    this._publishTelemetry();
    // Eagerly kick off WebGPU + WASM initialization immediately at construction so frame 0 renders synchronously!
    if (typeof navigator !== 'undefined' && navigator.gpu && this.domElement?.getContext) {
      this.init().catch(() => {});
    }
  }

  _publishTelemetry() {
    globalThis.__GELATIN_BRIDGE_TELEMETRY__ = this._telemetry;
  }

  hasFeature(name) {
    const feats = this.backend.device?.features;
    if (feats && typeof feats.has === 'function') return feats.has(name);
    return name === 'rg11b10ufloat-renderable' || name === 'timestamp-query';
  }

  async init() {
    if (this._g4Renderer?.initialized) return this;
    if (this._g4InitProm) { await this._g4InitProm; return this; }
    if (typeof navigator === 'undefined' || !navigator.gpu || !this.domElement?.getContext) return this;

    const bw = Math.max(1, Math.round(this._width * this._pixelRatio));
    const bh = Math.max(1, Math.round(this._height * this._pixelRatio));
    const wantMsaa = (this.parameters.antialias === false || this._nativePostFx.smaa) ? 1 : 4;
    const fusedBloomAgx = Boolean(this._nativePostFx.unrealBloomPass && this.toneMapping === AgXToneMapping);
    const useNeutralHook = Boolean(!this._nativePostFx.unrealBloomPass && this.toneMapping === NeutralToneMapping);
    const toneName = (fusedBloomAgx || useNeutralHook) ? 'none' : mapToneMapping(this.toneMapping);

    const preLightingHook = this._nativePostFx.unrealBloomPass
      ? ({ encoder, targets }) => {
          const ub = this._nativePostFx.unrealBloomPass;
          const useFusedAgx = Boolean(ub && this.toneMapping === AgXToneMapping);
          if (ub && this._g4Renderer?.device) ub._encodeGpu(this._g4Renderer.device, encoder, targets, useFusedAgx, this.toneMappingExposure);
        }
      : useNeutralHook
        ? ({ encoder, targets }) => {
            if (this._g4Renderer?.device) {
              this._neutralTmPass ??= new NeutralToneMapPass();
              this._neutralTmPass.encode(this._g4Renderer.device, encoder, targets, this.toneMappingExposure);
            }
          }
        : null;
    this._activePreHookBound = Boolean(preLightingHook);
    this._activePreHookKind = this._nativePostFx.unrealBloomPass ? 'bloom' : (useNeutralHook ? 'neutral' : 'none');

    const gpuProm = (async () => {
      const windows = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
      const adapter = (await navigator.gpu.requestAdapter(windows ? undefined : { powerPreference: this.parameters.powerPreference ?? 'high-performance' }))
        ?? (windows ? null : await navigator.gpu.requestAdapter());
      if (!adapter) throw new Error('No WebGPU adapter');
      const has = adapter.limits ?? {}, requiredLimits = {};
      for (const [name, standard, most] of [
        ['maxTextureArrayLayers', 256, 2048],
        ['maxTextureDimension2D', 8192, 8192],
        ['maxStorageBufferBindingSize', 134217728, 1073741824],
        ['maxBufferSize', 268435456, 2147483648],
      ]) {
        if (has[name] > standard && most > standard) requiredLimits[name] = Math.min(most, has[name]);
      }
      const wantedFeatures = [
        'texture-compression-bc', 'texture-compression-etc2', 'texture-compression-astc',
        'subgroups', 'shader-f16', 'primitive-index',
        'rg11b10ufloat-renderable', 'float32-filterable',
        ...((this.parameters.trackTimestamp || this.parameters.timestampQueries) ? ['timestamp-query'] : []),
      ];
      const requiredFeatures = wantedFeatures.filter((f) => adapter.features?.has?.(f));
      const desc = {};
      if (Object.keys(requiredLimits).length) desc.requiredLimits = requiredLimits;
      if (requiredFeatures.length) desc.requiredFeatures = requiredFeatures;
      const device = await adapter.requestDevice(desc);
      return { adapter, device, ownsDevice: true };
    })();

    const g4 = new WebGpuCinemaRenderer({
      gpu: gpuProm,
      alphaMode: this.parameters.alpha ? 'premultiplied' : 'opaque',
      msaa: wantMsaa,
      ssao: Boolean(this._nativePostFx.ssao),
      ssgi: false,
      ssr: Boolean(this._nativePostFx.ssr),
      taa: Boolean(this._nativePostFx.taa),
      shadows: true,
      shadowSize: 2048,
      toneMapping: toneName,
      timestampQueries: Boolean(this.parameters.trackTimestamp || this.parameters.timestampQueries),
      pbrLayers: [],
      ...(preLightingHook ? { preLightingHook } : {}),
      environment: this._lastEnvPatch ?? {
        preset: 'studio',
        softboxes: _ZERO_SOFTBOXES,
        sunIntensity: 0,
        ambientIntensity: 0.05,
        bloomStrength: this._nativePostFx.unrealBloomPass ? 0 : this._nativePostFx.bloomStrength,
        bloomThreshold: this._nativePostFx.bloomThreshold,
        vignette: 0,
        exposure: this.toneMappingExposure,
        backgroundColor: [this._clearColor.r, this._clearColor.g, this._clearColor.b],
      },
    });

    this._telemetry.owningContext = true;
    this._publishTelemetry();
    // Kick off WASM shader & transform modules in parallel with WebGPU init (raycaster BVH warms up in background!)
    warmupRaycasterBvh().catch(() => false);
    const wasmPreload = Promise.all([
      loadGlslBridge().catch(() => false),
      loadXformWasm().catch(() => false),
    ]);
    this._g4InitProm = g4.init(this.domElement, { width: bw, height: bh }).then(async () => {
      this._telemetry.owningContext = false;
      if (this._disposed) { g4.dispose(); return null; }
      const customMgr = new CustomShaderManager(g4.device, g4);
      // Prewarm Gelatin HDR frame graph & WASM compiler BEFORE publishing _g4Renderer/_customPassMgr (zero half-ready race!)
      if (this.parameters.alpha) {
        customMgr._ensureGelatinPasses(true, false);
      }
      await Promise.all([
        wasmPreload,
        customMgr.whenIdle().catch(() => false),
        g4._hdrReady ? g4._hdrReady.catch(() => false) : null,
      ]);
      if (g4._hdrReady) await g4._hdrReady.catch(() => false);
      if (this._disposed) { customMgr.dispose(); g4.dispose(); return null; }

      // Publish renderer + custom pass manager atomically once 100% ready!
      this._g4Renderer = g4;
      this._g4ToneApplied = toneName;
      this._customPassMgr = customMgr;
      this.backend.trackTimestamp = customMgr.setTrackTimestamp(Boolean(this.parameters.trackTimestamp));
      // Apply any setSize() / setPixelRatio() that occurred while g4.init() was in-flight!
      const curBw = Math.max(1, Math.round(this._width * this._pixelRatio));
      const curBh = Math.max(1, Math.round(this._height * this._pixelRatio));
      if (curBw !== g4.width || curBh !== g4.height) {
        g4.resize(curBw, curBh);
      }
      this._telemetry.activeBackend = 'gelatin-webgpu';
      this._publishTelemetry();

      // Replay any synchronous startup offscreen RT bakes / clears recorded before WebGPU init completed!
      if (this._preInitOps.length > 0) {
        this._replayPreInitOps();
        this._customPassMgr._flushFrameEncoder(false);
        await g4.device?.queue?.onSubmittedWorkDone?.();
      }

      // Upload initial scene & HDRI cleanly if render() already ran before WebGPU finished booting!
      // Mark `_g4SceneUploaded = true` BEFORE awaiting `g4.setScene()` so concurrent RAF renders
      // cannot issue a duplicate `setScene()` while the first upload is still in flight.
      if (this._g4Scene) {
        this._g4SceneUploaded = true;
        await g4.setScene(this._g4Scene);
      }
      if (this._lastSwapScene?.environment) {
        const hdriSrc = this._lastSwapScene.environment.userData?._g4HdriSource ?? null;
        if (hdriSrc) {
          this._g4HdriRef = hdriSrc;
          await g4.setHDRI(hdriSrc, {
            intensity: this._lastSwapScene.environmentIntensity ?? 1,
            background: this._lastSwapScene.background === this._lastSwapScene.environment,
          });
        }
      } else if (this._lastSwapScene && this.toneMapping !== NoToneMapping) {
        this._g4HdriRef = _ZERO_ENV_HDRI;
        await g4.setHDRI(_ZERO_ENV_HDRI, { intensity: 0, background: false });
      }
      // Wait for initial Gelatin pipelines + textures + HDRI + WASM custom shaders to settle, then render first frame!
      if (this._lastSwapScene && this._lastSwapCamera) {
        this._syncScene(this._lastSwapScene, this._lastSwapCamera);
        await this._customPassMgr.whenIdle();
        await g4.whenTexturesReady?.();
        await g4.whenHdriReady?.();
        if (!this._disposed) {
          this.render(this._lastSwapScene, this._lastSwapCamera);
          await g4.device?.queue?.onSubmittedWorkDone?.();
        }
      } else {
        await g4.whenTexturesReady?.();
      }
      if (!this._disposed) globalThis.__GELATIN_BRIDGE_READY_FLAG__ = true;
      return g4;
    }).catch((err) => {
      this._telemetry.owningContext = false;
      console.error('[gelatin-three-bridge] WebGPU init failed:', err);
      return null;
    });

    globalThis.__GELATIN_BRIDGE_READY__ = this._g4InitProm;
    await this._g4InitProm;
    return this;
  }

  /** Wait until WebGPU device, scene upload, HDRI PMREM & any custom WASM shaders are completely ready! */
  async whenReady() {
    if (this._g4InitProm) await this._g4InitProm;
    if (this._g4Renderer?.whenTexturesReady) await this._g4Renderer.whenTexturesReady();
    if (this._g4Renderer?.whenHdriReady) await this._g4Renderer.whenHdriReady();
    if (this._customPassMgr) await this._customPassMgr.whenIdle();
    if (this._g4Renderer?.device?.queue?.onSubmittedWorkDone) {
      await this._g4Renderer.device.queue.onSubmittedWorkDone();
    }
    return true;
  }

  /** Eagerly stage a Texture (or ExternalTexture raw GPUTexture) onto WebGPU! */
  initTexture(texture) {
    if (!texture) return;
    if (texture.isExternalTexture && texture.sourceTexture) {
      this._g4GpuResources.set(texture, { texture: texture.sourceTexture, uploaded: true });
      return;
    }
    if (this._customPassMgr) {
      const up = this._customPassMgr._uploadThreeTexture(texture);
      if (up?.texture) {
        this._g4GpuResources.set(texture, { texture: up.texture, uploaded: true });
        this.info.memory.textures++;
        return;
      }
    }
    this.info.memory.textures++;
  }

  _createRenderTarget(width, height, options = {}) {
    return new WebGLRenderTarget(width, height, options);
  }

  initRenderTarget(rt) {
    if (!rt) return;
    if (this._customPassMgr) this._customPassMgr._ensureRenderTargetGpu(rt);
    for (const t of rt.textures) this.initTexture(t);
    if (rt.depthTexture) this.initTexture(rt.depthTexture);
  }

  /** Pre-compile pipelines & upload textures for a scene without polluting main swapchain g4Scene. */
  async compileAsync(scene, camera) {
    await this.init();
    if (!scene) return;
    if (!this._customPassMgr) {
      // Headless / Node CPU staging fallback
      scene.traverse?.((obj) => {
        if (obj.geometry) {
          for (const attr of Object.values(obj.geometry.attributes ?? {})) {
            if (attr && !this._g4GpuResources.has(attr)) {
              const copy = attr.array ? new attr.array.constructor(attr.array) : null;
              this._g4GpuResources.set(attr, { buffer: { size: attr.array?.byteLength ?? 0, _g4BridgeOwned: true }, cpuCopy: copy });
            }
          }
          if (obj.geometry.index && !this._g4GpuResources.has(obj.geometry.index)) {
            const idx = obj.geometry.index;
            this._g4GpuResources.set(idx, { buffer: { size: idx.array?.byteLength ?? 0, _g4BridgeOwned: true }, cpuCopy: idx.array ? new idx.array.constructor(idx.array) : null });
          }
        }
        const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
        for (const m of mats) {
          for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
            if (m[k] && !this._g4GpuResources.has(m[k])) this.initTexture(m[k]);
          }
        }
      });
      if (camera && !this._renderTarget) this._syncScene(scene, camera);
      await this.whenReady();
      return;
    }
    let sunLightObj = null;
    scene.traverseVisible?.((obj) => {
      if (obj.isDirectionalLight && obj.castShadow && !sunLightObj) sunLightObj = obj;
    });
    if (sunLightObj && this.shadowMap.enabled) {
      this._customPassMgr.ensureSunShadowTarget(sunLightObj, this);
    }
    const lightInfo = {
      scene,
      sunLight: sunLightObj,
      fogType: scene.fog?.isFogExp2 ? 'exp2' : scene.fog?.isFog ? 'linear' : null,
      environmentIntensity: scene.environmentIntensity ?? 1,
    };
    scene.traverse?.((obj) => {
      if (!obj.isMesh && !obj.isLine && !obj.isPoints) return;
      const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
      for (const m of mats) {
        if (!m) continue;
        if (m.isNodeMaterial) {
          const isInstanced = Boolean(obj.isInstancedMesh);
          const hasInstanceColor = Boolean(isInstanced && obj.instanceColor);
          this._customPassMgr._getOrCompileTsl(m, {
            isQuadPass: false,
            isDepthPass: false,
            isInstanced,
            hasInstanceColor,
            scene,
            renderer: this,
            hasSunShadow: Boolean(obj.receiveShadow && sunLightObj?.shadow?.map?.depthTexture),
            sunShadowTex: sunLightObj?.shadow?.map?.depthTexture ?? null,
            fogType: lightInfo.fogType,
          });
        }
        for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
          if (m[k]) this._customPassMgr._uploadThreeTexture(m[k]);
        }
      }
    });
    if (camera && !this._renderTarget) this._syncScene(scene, camera);
    await this.whenReady();
  }

  compile(scene, camera) { this.compileAsync(scene, camera); }

  async resolveTimestampsAsync() {
    if (this._customPassMgr?.hasTimestampResults?.()) {
      this._lastTimestampMs = await this._customPassMgr.resolveTimestampMs();
      return this._lastTimestampMs;
    }
    const tel = this._g4Renderer?.getTelemetry?.();
    this._lastTimestampMs = tel?.frameMs ?? tel?.cpuSubmitMs ?? 0;
    return this._lastTimestampMs;
  }

  setPixelRatio(r) { this._pixelRatio = Math.max(0.25, Number(r) || 1); this.setSize(this._width, this._height, false); }
  getPixelRatio() { return this._pixelRatio; }
  setDrsScale(scale) {
    const s = Math.max(0.5, Math.min(1.0, Number(scale) || 1.0));
    this._drsScale = s;
    return this._g4Renderer?.setDrsScale?.(s) ?? s;
  }
  getDrsScale() { return this._g4Renderer?.getDrsScale?.() ?? this._drsScale ?? 1.0; }
  setSize(width, height, updateStyle = true) {
    this._width = Math.max(1, width | 0);
    this._height = Math.max(1, height | 0);
    const bw = Math.round(this._width * this._pixelRatio), bh = Math.round(this._height * this._pixelRatio);
    this.domElement.width = bw;
    this.domElement.height = bh;
    if (updateStyle && this.domElement.style) { this.domElement.style.width = `${this._width}px`; this.domElement.style.height = `${this._height}px`; }
    this._viewport.set(0, 0, this._width, this._height);
    this._g4Renderer?.resize?.(bw, bh);
  }
  getSize(t = new Vector2()) { return t.set(this._width, this._height); }
  getDrawingBufferSize(t = new Vector2()) { return t.set(Math.round(this._width * this._pixelRatio), Math.round(this._height * this._pixelRatio)); }
  setViewport(x, y, w, h) { if (x?.isVector4) this._viewport.copy(x); else this._viewport.set(x, y, w, h); }
  getViewport(t = new Vector4()) { return t.copy(this._viewport); }
  setScissor(x, y, w, h) { if (x?.isVector4) this._scissor.copy(x); else this._scissor.set(x, y, w, h); }
  setScissorTest(b) { this._scissorTest = Boolean(b); }
  setClearColor(color, alpha = 1) { this._clearColor.set(color); this._clearAlpha = alpha; }
  getClearColor(t = new Color()) { return t.copy(this._clearColor); }
  setClearAlpha(a) { this._clearAlpha = a; }
  getClearAlpha() { return this._clearAlpha; }
  setRenderTarget(rt, activeCubeFace = 0, activeMipmapLevel = 0) {
    this._renderTarget = rt ?? null;
    this._activeCubeFace = activeCubeFace | 0;
    this._activeMipmapLevel = activeMipmapLevel | 0;
  }
  getRenderTarget() { return this._renderTarget; }
  getActiveCubeFace() { return this._activeCubeFace ?? 0; }
  getActiveMipmapLevel() { return this._activeMipmapLevel ?? 0; }
  clear(color = true, depth = true, stencil = true) {
    if (!this._renderTarget) return;
    if (this._customPassMgr) {
      this._customPassMgr.clearRenderTarget(
        this._renderTarget, this._clearColor, this._clearAlpha,
        Boolean(color), Boolean(depth), this._activeCubeFace, this.reversedDepthBuffer,
      );
      return;
    }
    const rtKey = `${this._renderTarget.id}:${this._activeCubeFace}:c`;
    if (!this._preInitSwapSeen || !this._preInitSeenRts.has(rtKey)) {
      this._preInitSeenRts.add(rtKey);
      if (this._preInitOps.length < 256) {
        this._preInitOps.push({
          op: 'clear',
          rt: this._renderTarget,
          clearColor: this._clearColor.clone(),
          clearAlpha: this._clearAlpha,
          color: Boolean(color),
          depth: Boolean(depth),
          activeCubeFace: this._activeCubeFace,
          reversedDepth: this.reversedDepthBuffer,
        });
      }
    }
  }
  clearColor() { this.clear(true, false, false); }
  clearDepth() { this.clear(false, true, false); }
  clearStencil() { this.clear(false, false, true); }
  forceContextLoss() {}
  getContext() {
    if (this._glShim) return this._glShim;
    const self = this;
    const DEBUG_EXT = { UNMASKED_VENDOR_WEBGL: 0x9245, UNMASKED_RENDERER_WEBGL: 0x9246 };
    this._glShim = {
      MAX_COMBINED_TEXTURE_IMAGE_UNITS: 0x8B4D,
      MAX_TEXTURE_IMAGE_UNITS: 0x8872,
      MAX_VERTEX_TEXTURE_IMAGE_UNITS: 0x8B4C,
      MAX_TEXTURE_SIZE: 0x0D33,
      SYNC_GPU_COMMANDS_COMPLETE: 0x9117,
      TIMEOUT_EXPIRED: 0x911B,
      ALREADY_SIGNALED: 0x911A,
      CONDITION_SATISFIED: 0x911C,
      WAIT_FAILED: 0x911D,
      getParameter(p) {
        if (p === 0x8B4D) return 32; // MAX_COMBINED_TEXTURE_IMAGE_UNITS
        if (p === 0x9246) return self._g4Renderer?.adapter?.info?.description || 'Gelatin WebGPU';
        if (p === 0x9245) return self._g4Renderer?.adapter?.info?.vendor || 'Gelatin';
        if (p === 0x0D33) return self._g4Renderer?.device?.limits?.maxTextureDimension2D || 8192;
        return 16;
      },
      getExtension(name) {
        if (name === 'WEBGL_debug_renderer_info') return DEBUG_EXT;
        return null;
      },
      fenceSync() {
        const s = { done: false };
        const q = self._g4Renderer?.device?.queue;
        if (q?.onSubmittedWorkDone) {
          self._customPassMgr?._flushFrameEncoder?.(false);
          q.onSubmittedWorkDone().then(() => { s.done = true; }).catch(() => { s.done = true; });
        } else {
          s.done = true;
        }
        return s;
      },
      clientWaitSync(s) { return (!s || s.done) ? 0x911A : 0x911B; },
      deleteSync() {},
      flush() { self._customPassMgr?._flushFrameEncoder?.(false); },
      finish() { self._customPassMgr?._flushFrameEncoder?.(false); },
    };
    return this._glShim;
  }

  _ensureSunShadowMapPlaceholder(scene) {
    if (!this.shadowMap.enabled || !scene?.traverseVisible) return;
    scene.traverseVisible((obj) => {
      if (obj.isDirectionalLight && obj.castShadow && obj.shadow && !obj.shadow.map) {
        const w = Math.max(256, (obj.shadow.mapSize?.width || 2048) | 0);
        const h = Math.max(256, (obj.shadow.mapSize?.height || w) | 0);
        const sm = this._createRenderTarget(w, h, { count: 0, depthBuffer: true });
        const dt = new DepthTexture(w, h);
        dt.name = 'ShadowDepthTexture';
        dt.compareFunction = this.reversedDepthBuffer ? GreaterEqualCompare : LessEqualCompare;
        dt.userData._renderTarget = sm;
        sm.depthTexture = dt;
        obj.shadow.map = sm;
        obj.shadow.needsUpdate = true;
        this.shadowMap.needsUpdate = true;
      }
    });
  }

  _snapshotSceneUniforms(scene) {
    const snaps = [];
    const matRefs = [];
    const seen = new Set();
    const cloneVal = (v) => {
      if (v === null || v === undefined || typeof v !== 'object') return v;
      if (v.isTexture) return v;
      if (typeof v.clone === 'function') return v.clone();
      if (Array.isArray(v)) return v.map(cloneVal);
      if (ArrayBuffer.isView(v)) return new v.constructor(v);
      return v;
    };
    scene?.traverseVisible?.((obj) => {
      if (obj.isMesh || obj.isPoints || obj.isLine) {
        matRefs.push({ obj, material: obj.material });
      }
      const m = scene.overrideMaterial ?? (Array.isArray(obj.material) ? obj.material[0] : obj.material);
      if (!m || seen.has(m) || !m.uniforms) return;
      seen.add(m);
      const uSnap = {};
      for (const k of Object.keys(m.uniforms)) {
        const entry = m.uniforms[k];
        if (!entry || typeof entry !== 'object') continue;
        const desc = Object.getOwnPropertyDescriptor(entry, 'value');
        if (desc && (desc.get || desc.set)) continue;
        uSnap[k] = cloneVal(entry.value);
      }
      snaps.push({ mat: m, uniforms: uSnap });
    });
    return { snaps, matRefs };
  }

  _replayPreInitOps() {
    const ops = this._preInitOps.splice(0);
    this._preInitSeenRts.clear();
    const savedRt = this._renderTarget;
    const savedFace = this._activeCubeFace;
    const savedMip = this._activeMipmapLevel;
    const savedColor = this._clearColor.clone();
    const savedAlpha = this._clearAlpha;
    const savedAuto = this.autoClear;
    const savedAutoC = this.autoClearColor;
    const savedAutoD = this.autoClearDepth;
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      if (!op?.rt) continue;
      this._renderTarget = op.rt;
      this._activeCubeFace = op.activeCubeFace ?? 0;
      this._activeMipmapLevel = op.activeMipmapLevel ?? 0;
      this._clearColor.copy(op.clearColor);
      this._clearAlpha = op.clearAlpha;
      if (op.op === 'clear') {
        this._customPassMgr.clearRenderTarget(op.rt, op.clearColor, op.clearAlpha, op.color, op.depth, op.activeCubeFace, op.reversedDepth);
      } else if (op.op === 'render') {
        this.autoClear = op.autoClear;
        this.autoClearColor = op.autoClearColor;
        this.autoClearDepth = op.autoClearDepth;
        const prevMips = op.rt.textures.map((t) => Boolean(t?.generateMipmaps));
        for (let t = 0; t < op.generateMipmaps.length && t < op.rt.textures.length; t++) {
          if (op.rt.textures[t]) op.rt.textures[t].generateMipmaps = op.generateMipmaps[t];
        }
        const savedMatRefs = [];
        for (const { obj, material } of op.matRefs ?? []) {
          savedMatRefs.push({ obj, prev: obj.material });
          obj.material = material;
        }
        const savedUniformEntries = [];
        const seenUniformEntries = new Set();
        for (const { mat, uniforms } of op.matSnapshots ?? []) {
          for (const k of Object.keys(uniforms)) {
            const entry = mat.uniforms?.[k];
            if (entry && typeof entry === 'object' && 'value' in entry && !seenUniformEntries.has(entry)) {
              seenUniformEntries.add(entry);
              savedUniformEntries.push({ entry, prev: entry.value });
              entry.value = uniforms[k];
            }
          }
        }
        try {
          this._renderOffscreenTarget(op.scene, op.camera, op.rt);
        } finally {
          for (let j = savedUniformEntries.length - 1; j >= 0; j--) {
            savedUniformEntries[j].entry.value = savedUniformEntries[j].prev;
          }
          for (let j = savedMatRefs.length - 1; j >= 0; j--) {
            savedMatRefs[j].obj.material = savedMatRefs[j].prev;
          }
          for (let t = 0; t < prevMips.length && t < op.rt.textures.length; t++) {
            if (op.rt.textures[t]) op.rt.textures[t].generateMipmaps = prevMips[t];
          }
        }
      }
    }
    this._renderTarget = savedRt;
    this._activeCubeFace = savedFace;
    this._activeMipmapLevel = savedMip;
    this._clearColor.copy(savedColor);
    this._clearAlpha = savedAlpha;
    this.autoClear = savedAuto;
    this.autoClearColor = savedAutoC;
    this.autoClearDepth = savedAutoD;
  }

  readRenderTargetPixels(rt, x, y, width, height, buffer, activeCubeFaceIndex = 0, textureIndex = 0) {
    if (!buffer) return;
    if (this._customPassMgr) {
      this._customPassMgr.readRenderTargetPixelsSyncFallback(rt, x, y, width, height, buffer, this._telemetry, activeCubeFaceIndex, textureIndex);
    } else if (rt?._cpuPixels && rt._cpuPixels.length >= buffer.length) {
      buffer.set(rt._cpuPixels.subarray(0, buffer.length));
    } else {
      buffer.fill(0);
    }
  }

  async readRenderTargetPixelsAsync(rt, x, y, width, height, buffer, attachmentIndex = 0) {
    if (!buffer) return buffer;
    if (this._customPassMgr) {
      return this._customPassMgr.readRenderTargetPixelsAsync(rt, x, y, width, height, buffer, attachmentIndex);
    }
    this.readRenderTargetPixels(rt, x, y, width, height, buffer);
    return buffer;
  }

  _recordQuadPass(quadMesh) {
    this._telemetry.quadPasses++;
    const mat = quadMesh?.material;
    if (mat?.isNodeMaterial) {
      if (!this._g4CustomShaders.has(mat)) {
        this._g4CustomShaders.set(mat, compileNodeMaterial(mat, { isQuadPass: true }));
      }
      this._telemetry.fieldGraphDraws++;
      this._telemetry.drawCalls.tsl++;
      if (this._customPassMgr) {
        this._customPassMgr.queueQuadPass(quadMesh, this, this._renderTarget);
      }
      this.info.render.calls++;
      this.info.render.drawCalls++;
      this.info.render.triangles += 1;
      if (!this._renderTarget) this.info.render.frame++;
    }
    if (!this._g4Renderer && !this._g4InitProm && typeof navigator !== 'undefined' && navigator.gpu && this.domElement?.getContext) {
      this._publishTelemetry();
      this.init().catch(() => {});
    }
  }
  _flushNativePost() {
    const g4 = this._g4Renderer;
    if (!g4?.initialized) return;
    const p = this._nativePostFx;
    const wantPreHook = Boolean(p.unrealBloomPass || this.toneMapping === NeutralToneMapping);
    const hookKind = p.unrealBloomPass ? 'bloom' : (this.toneMapping === NeutralToneMapping ? 'neutral' : 'none');
    if (hookKind !== this._activePreHookKind) {
      this._activePreHookKind = hookKind;
      this._activePreHookBound = wantPreHook;
      g4.setPreLightingHook?.(wantPreHook
        ? ({ encoder, targets }) => {
            const ub = this._nativePostFx.unrealBloomPass;
            if (ub && this._g4Renderer?.device) {
              const useFusedAgx = Boolean(this.toneMapping === AgXToneMapping);
              ub._encodeGpu(this._g4Renderer.device, encoder, targets, useFusedAgx, this.toneMappingExposure);
            } else if (this.toneMapping === NeutralToneMapping && this._g4Renderer?.device) {
              this._neutralTmPass ??= new NeutralToneMapPass();
              this._neutralTmPass.encode(this._g4Renderer.device, encoder, targets, this.toneMappingExposure);
            }
          }
        : null);
    }
    const bs = p.unrealBloomPass ? 0 : p.bloomStrength;
    const bt = p.bloomThreshold;
    if (bs !== this._lastPostBloomStr || bt !== this._lastPostBloomThr) {
      this._lastPostBloomStr = bs;
      this._lastPostBloomThr = bt;
      g4.setEnvironment?.({ bloomStrength: bs, bloomThreshold: bt });
    }
    if (p.ssao && !g4._settings?.ssao) g4._setPost?.('ssao', true);
    if (p.ssr && !g4._settings?.ssr) g4.setSSR?.(true);
    if (p.taa && !g4._settings?.taa) g4.setTAA?.(true);
    if (p.smaa && g4._settings?.msaa > 1) g4._rebuildForMsaa?.(1);
    const sel = p.selection;
    const selKey = sel && Array.isArray(sel.ids) && sel.ids.length > 0 ? JSON.stringify(sel) : '';
    if (selKey !== this._lastSelectionKey) {
      this._lastSelectionKey = selKey;
      if (selKey) {
        g4.setSelection?.(sel.ids, {
          color: sel.color,
          occludedColor: sel.occludedColor,
          width: sel.width,
          strength: sel.strength,
          glow: sel.glow,
          opacity: sel.opacity,
          pulsePeriod: sel.pulsePeriod,
        });
      } else {
        g4.setSelection?.([]);
      }
    }
  }

  _getObjectGelatinId(obj) {
    return obj ? `three_obj_${obj.id}` : '';
  }

  _syncDynamicTexture(tex, g4, objId, slotName) {
    if (!tex || !(tex.isVideoTexture || tex.isCanvasTexture || tex.dynamic)) return;
    let state = this._g4DynamicTextures.get(tex);
    if (!state) {
      let handle = null;
      let pending = null;
      if (typeof g4?.createExternalTexture === 'function') {
        const res = g4.createExternalTexture(tex.image, {
          id: `${objId}_${slotName}`,
          autoUpdate: Boolean(tex.isVideoTexture),
          flipY: Boolean(tex.flipY),
          isVideoTexture: Boolean(tex.isVideoTexture),
          isCanvasTexture: Boolean(tex.isCanvasTexture),
          width: tex.width,
          height: tex.height,
        });
        if (res && typeof res.then === 'function') {
          pending = res;
        } else {
          handle = res;
        }
      }
      state = { handle, pending, lastVer: tex.version, source: tex.image, registered: Boolean(handle || pending) };
      this._g4DynamicTextures.set(tex, state);
      if (pending) {
        pending.then((resolved) => {
          if (state.pending === pending) state.pending = null;
          if (this._disposed) { resolved?.dispose?.(); return; }
          state.handle = resolved ?? null;
        }, () => { if (state.pending === pending) state.pending = null; });
      }
      return;
    }
    const verChanged = tex.version !== state.lastVer || tex.image !== state.source;
    const liveVideoTick = Boolean(tex.isVideoTexture && tex.image && tex.image.readyState >= 2);
    if (verChanged || liveVideoTick) {
      state.lastVer = tex.version;
      state.source = tex.image;
      const h = state.handle;
      if (h && typeof h.update === 'function') {
        // Real Gelatin ExternalTextureHandle.update(device?) takes an optional GPUDevice (never tex.image!),
        // while test mocks take (nextSrc). Detect via Gelatin's `getExternalTexture` method.
        if (typeof h.getExternalTexture === 'function') {
          h.update();
          g4?.updateTexture?.(objId, slotName);
        } else {
          h.update(tex.image);
        }
      } else if (typeof g4?.updateTexture === 'function') {
        g4.updateTexture(h ?? tex.image, slotName);
      }
    }
  }

  setAnimationLoop(callback) {
    this._animLoop = callback ?? null;
    if (typeof cancelAnimationFrame === 'function' && this._rafId) { cancelAnimationFrame(this._rafId); this._rafId = 0; }
    if (!this._animLoop || typeof requestAnimationFrame !== 'function') return;
    const step = (ts) => {
      if (this._disposed || !this._animLoop) return;
      this._animLoop(ts);
      this._rafId = requestAnimationFrame(step);
    };
    this._rafId = requestAnimationFrame(step);
  }

  _syncScene(scene, camera) {
    if (!scene) return;
    this._lastScene = scene;
    this._lastCamera = camera ?? this._lastCamera;
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera && camera.parent === null && camera.matrixWorldAutoUpdate !== false) camera.updateMatrixWorld();
    scene.onBeforeRender?.(this, scene, camera, this._renderTarget);

    const g4 = this._g4Renderer;
    const isNoTone = this.toneMapping === NoToneMapping;
    const g4Scene = (this._g4Scene ??= createScene({
      preset: 'studio',
      softboxes: _ZERO_SOFTBOXES,
      sunIntensity: 0,
      ambientIntensity: 0.05,
      vignette: 0,
      exposure: this.toneMappingExposure,
      bloomStrength: this._nativePostFx.unrealBloomPass ? 0 : this._nativePostFx.bloomStrength,
      bloomThreshold: this._nativePostFx.bloomThreshold,
      backgroundColor: isNoTone
        ? linearToSrgb3([this._clearColor.r, this._clearColor.g, this._clearColor.b])
        : [this._clearColor.r, this._clearColor.g, this._clearColor.b],
    }));

    const lights = this._syncLights ?? (this._syncLights = []); lights.length = 0;
    const areaLights = this._syncAreaLights ?? (this._syncAreaLights = []); areaLights.length = 0;
    let sunDir = null, sunColor = [1, 1, 1], sunIntensity = 0, sunCastShadow = false, sunLightObj = null;
    let rimDir = null, rimColor = [0, 0, 0];
    let ambR = 0, ambG = 0, ambB = 0;
    let hemiSkyR = 0, hemiSkyG = 0, hemiSkyB = 0;
    let hemiGndR = 0, hemiGndG = 0, hemiGndB = 0;
    let fastDraws = 0, customDraws = 0, fieldDraws = 0, clodMeshes = 0, totalTris = 0;
    const coalesceBuckets = this._syncCoalesce ?? (this._syncCoalesce = new Map()); coalesceBuckets.clear();
    const seenFastIds = this._seenFastIds; seenFastIds.clear();
    const activeCustomObjIds = this._activeCustomIds; activeCustomObjIds.clear();
    const dirtyPosIds = this._dirtyPosIds; dirtyPosIds.length = 0;
    let dirtyPosCount = 0;
    const customQueue = this._syncCustomQueue ?? (this._syncCustomQueue = []); customQueue.length = 0;
    const newFastQueue = this._syncNewFast ?? (this._syncNewFast = []); newFastQueue.length = 0;
    const dirtyMatQueue = this._syncDirtyMat ?? (this._syncDirtyMat = []); dirtyMatQueue.length = 0;
    let fastTopologyChanged = false;
    const isDynTex = (t) => Boolean(t && (t.isVideoTexture || t.isCanvasTexture || t.dynamic));
    const staticTexVer = (t) => (isDynTex(t) ? 0 : (t?.version ?? 0));
    const matVerKey = (m) => {
      if (!m) return 0;
      return ((m.version | 0) * 16777619)
        ^ (staticTexVer(m.map) * 31)
        ^ (staticTexVer(m.normalMap) * 131)
        ^ (staticTexVer(m.roughnessMap) * 521)
        ^ (staticTexVer(m.metalnessMap) * 1031)
        ^ (staticTexVer(m.aoMap) * 2053)
        ^ (staticTexVer(m.lightMap) * 3079)
        ^ (staticTexVer(m.emissiveMap) * 4099)
        ^ (staticTexVer(m.alphaMap) * 8209)
        ^ (m.depthTest === false ? 1 << 17 : 0)
        ^ (m.depthWrite === false ? 1 << 18 : 0)
        ^ (m.colorWrite === false ? 1 << 19 : 0)
        ^ ((m.blending | 0) << 20)
        ^ (m.wireframe ? 1 << 24 : 0)
        ^ (m.polygonOffset ? 1 << 25 : 0)
        ^ (m.stencilWrite ? 1 << 26 : 0)
        ^ (((m.stencilRef | 0) & 0xff) << 2)
        ^ ((m.clippingPlanes?.length ?? 0) << 10);
    };
    const matListVerKey = (mList, singleMat) => {
      if (!mList) return matVerKey(singleMat);
      let h = mList.length;
      for (let i = 0; i < mList.length; i++) h ^= Math.imul(matVerKey(mList[i]), 31 + i * 17);
      return h;
    };
    const syncMatDynamicTextures = (m, objId) => {
      if (!m || !g4?.initialized) return;
      if (isDynTex(m.map)) this._syncDynamicTexture(m.map, g4, objId, 'baseColorTexture');
      if (isDynTex(m.normalMap)) this._syncDynamicTexture(m.normalMap, g4, objId, 'normalTexture');
      if (isDynTex(m.roughnessMap)) this._syncDynamicTexture(m.roughnessMap, g4, objId, 'metallicRoughnessTexture');
      if (isDynTex(m.emissiveMap)) this._syncDynamicTexture(m.emissiveMap, g4, objId, 'emissiveTexture');
      if (isDynTex(m.aoMap)) this._syncDynamicTexture(m.aoMap, g4, objId, 'occlusionTexture');
      if (isDynTex(m.lightMap)) this._syncDynamicTexture(m.lightMap, g4, objId, 'lightmapTexture');
    };
    const extractLightExtras = (l) => {
      const extras = { layerMask: (l.layers?.mask ?? 1) >>> 0 };
      const cookieTex = l.map ?? l.cookie ?? null;
      if (cookieTex) {
        extras.cookie = cookieTex.isTexture ? (toGelatinTexture(cookieTex) ?? cookieTex) : cookieTex;
        if (l.cookieIntensity !== undefined && l.cookieIntensity !== 1) extras.cookieIntensity = l.cookieIntensity;
        if (l.cookieSize != null) extras.cookieSize = l.cookieSize;
        if (l.cookieMatrix != null) extras.cookieMatrix = l.cookieMatrix;
      }
      if (l.ies != null) {
        extras.ies = l.ies;
        if (l.iesIntensityScale !== undefined && l.iesIntensityScale !== 1) extras.iesIntensityScale = l.iesIntensityScale;
      }
      return extras;
    };
    const lightExtrasHash = (l) => {
      const lm = (l.layers?.mask ?? 1) >>> 0;
      const ck = l.map ?? l.cookie;
      const ckTag = ck ? `c${ck.id ?? 1}:${ck.version ?? 0}:${l.cookieIntensity ?? 1}` : '';
      const iesTag = l.ies ? `i${l.ies.id ?? 1}:${l.iesIntensityScale ?? 1}` : '';
      return (lm !== 1 ? `m${lm}` : '') + ckTag + iesTag;
    };
    const camLayerMask = (camera?.layers?.mask ?? 1) >>> 0;
    if (g4?.initialized && camLayerMask !== this._lastCamLayerMask) {
      this._lastCamLayerMask = camLayerMask;
      g4.setCameraLayerMask?.(camLayerMask);
    }
    const nativeLayerFiltering = typeof g4?.setCameraLayerMask === 'function';
    const geomVerKey = (g) => {
      const a = g?.attributes;
      if (!a) return 0;
      return ((a.position?.version ?? 0) * 31)
        ^ ((a.normal?.version ?? 0) * 131)
        ^ ((a.uv?.version ?? 0) * 521)
        ^ ((a.uv1?.version ?? a.uv2?.version ?? 0) * 1031)
        ^ ((a.color?.version ?? 0) * 2053)
        ^ ((a.tangent?.version ?? 0) * 4099)
        ^ ((a.size?.version ?? 0) * 8209);
    };

    // Sync global renderer.clippingPlanes -> g4.setClipPlanes(...)
    const globalPlanes = Array.isArray(this.clippingPlanes) && this.clippingPlanes.length > 0
      ? this.clippingPlanes.map((p) => (
        Array.isArray(p) || ArrayBuffer.isView(p)
          ? [p[0], p[1], p[2], p[3]]
          : [p.normal?.x ?? 0, p.normal?.y ?? 1, p.normal?.z ?? 0, p.constant ?? 0]
      ))
      : null;
    const clipHash = globalPlanes ? globalPlanes.map((p) => p.map((v) => Number(v).toFixed(5)).join(',')).join('|') : '';
    if (clipHash !== (this._lastClipHash ?? '')) {
      this._lastClipHash = clipHash;
      g4?.setClipPlanes?.(globalPlanes);
    }

    let lightsHash = '';
    let areaLightsHash = '';
    const hasFrustum = Boolean(camera && !this._renderTarget);
    if (hasFrustum) {
      _projScreenMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      _frustum.setFromProjectionMatrix(_projScreenMat, camera.coordinateSystem);
    }
    // Single-pass traversal over visible scene graph (zero redundant traversal on 2,000+ mesh scenes!)
    scene.traverseVisible((obj) => {
      if (obj.isLOD && obj.autoUpdate && camera) {
        obj.update(camera);
      }
      if (obj.isTransformControls) {
        const bound = obj._bindGelatinRenderer?.(this, g4);
        if (bound && obj._gizmo) obj._gizmo.visible = false;
        return;
      }
      if (obj.isReflector) {
        obj._syncToGelatin?.(this, g4, camera);
      }
      if (obj.isDirectionalLight) {
        const p = obj.getWorldPosition(_tmpV3a);
        const t = obj.target?.getWorldPosition?.(_tmpV3b) ?? _tmpV3b.set(0, 0, 0);
        const dir = p.sub(t).normalize();
        const lExtras = extractLightExtras(obj);
        if (!sunDir || obj.intensity > sunIntensity) {
          if (sunDir && sunIntensity > 0) {
            rimDir = sunDir;
            rimColor = [sunColor[0] * sunIntensity, sunColor[1] * sunIntensity, sunColor[2] * sunIntensity];
            lights.push({ type: 'directional', dir: [-sunDir[0], -sunDir[1], -sunDir[2]], color: sunColor, intensity: sunIntensity });
          }
          sunDir = [dir.x, dir.y, dir.z];
          sunColor = [obj.color.r, obj.color.g, obj.color.b];
          sunIntensity = obj.intensity;
          sunCastShadow = Boolean(obj.castShadow);
          if (obj.castShadow) sunLightObj = obj;
          if (lExtras.cookie || lExtras.ies || lExtras.layerMask !== 1) {
            lights.push({ type: 'directional', dir: [-dir.x, -dir.y, -dir.z], color: sunColor, intensity: sunIntensity, castShadow: sunCastShadow, ...lExtras });
            lightsHash += `sd${dir.x.toFixed(3)},${dir.y.toFixed(3)},${dir.z.toFixed(3)},${obj.intensity.toFixed(2)},${lightExtrasHash(obj)};`;
          }
        } else {
          if (!rimDir) {
            rimDir = [dir.x, dir.y, dir.z];
            rimColor = [obj.color.r * obj.intensity, obj.color.g * obj.intensity, obj.color.b * obj.intensity];
          }
          if (!sunLightObj && obj.castShadow) sunLightObj = obj;
          lights.push({ type: 'directional', dir: [-dir.x, -dir.y, -dir.z], color: [obj.color.r, obj.color.g, obj.color.b], intensity: obj.intensity, ...lExtras });
          lightsHash += `d${dir.x.toFixed(3)},${dir.y.toFixed(3)},${dir.z.toFixed(3)},${obj.intensity.toFixed(2)},${lightExtrasHash(obj)};`;
        }
        return;
      }
      if (obj.isPointLight) {
        const p = obj.getWorldPosition(_tmpV3a);
        const px = p.x, py = p.y, pz = p.z;
        const rn = obj.distance || 50;
        lights.push({ type: 'point', pos: [px, py, pz], color: [obj.color.r, obj.color.g, obj.color.b], intensity: obj.intensity, range: rn, castShadow: obj.castShadow, ...extractLightExtras(obj) });
        lightsHash += `p${px.toFixed(3)},${py.toFixed(3)},${pz.toFixed(3)},${obj.intensity.toFixed(2)},${lightExtrasHash(obj)};`;
        return;
      }
      if (obj.isSpotLight) {
        const p = obj.getWorldPosition(_tmpV3a);
        const px = p.x, py = p.y, pz = p.z;
        const t = obj.target?.getWorldPosition?.(_tmpV3b) ?? _tmpV3b.set(0, 0, 0);
        const d = t.sub(p).normalize();
        const outer = obj.angle ?? Math.PI / 3;
        lights.push({ type: 'spot', pos: [px, py, pz], dir: [d.x, d.y, d.z], color: [obj.color.r, obj.color.g, obj.color.b], intensity: obj.intensity, range: obj.distance || 50, outerCone: outer, innerCone: outer * (1 - (obj.penumbra ?? 0)), castShadow: obj.castShadow, ...extractLightExtras(obj) });
        lightsHash += `s${px.toFixed(3)},${py.toFixed(3)},${pz.toFixed(3)},${d.x.toFixed(3)},${d.y.toFixed(3)},${obj.intensity.toFixed(2)},${lightExtrasHash(obj)};`;
        return;
      }
      if (obj.isRectAreaLight) {
        const p = obj.getWorldPosition(_tmpV3a);
        const px = p.x, py = p.y, pz = p.z;
        const w = obj.width ?? 10;
        const h = obj.height ?? 10;
        areaLights.push({
          type: 'rect',
          pos: [px, py, pz],
          color: [obj.color.r, obj.color.g, obj.color.b],
          intensity: obj.intensity ?? 1,
          width: w,
          height: h,
          layerMask: (obj.layers?.mask ?? 1) >>> 0,
        });
        areaLightsHash += `a${px.toFixed(3)},${py.toFixed(3)},${pz.toFixed(3)},${w.toFixed(2)},${h.toFixed(2)},${(obj.intensity ?? 1).toFixed(2)},${(obj.layers?.mask ?? 1) >>> 0};`;
        return;
      }
      if (obj.isAmbientLight) {
        ambR += obj.color.r * obj.intensity;
        ambG += obj.color.g * obj.intensity;
        ambB += obj.color.b * obj.intensity;
        return;
      }
      if (obj.isHemisphereLight) {
        const gc = obj.groundColor ?? obj.color;
        hemiSkyR += obj.color.r * obj.intensity;
        hemiSkyG += obj.color.g * obj.intensity;
        hemiSkyB += obj.color.b * obj.intensity;
        hemiGndR += gc.r * obj.intensity;
        hemiGndG += gc.g * obj.intensity;
        hemiGndB += gc.b * obj.intensity;
        return;
      }
      if (!obj.isMesh && !obj.isLine && !obj.isPoints && !obj.isSprite && !obj.isLine2 && !obj.isLineSegments2) return;
      if (!nativeLayerFiltering && camera?.layers && obj.layers && !camera.layers.test(obj.layers)) return;
      const geom = obj.isSprite
        ? (this._spriteQuadGeom ?? (this._spriteQuadGeom = {
          id: -9001,
          attributes: {
            position: { array: new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]), itemSize: 3, count: 4, version: 0 },
            normal: { array: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), itemSize: 3, count: 4, version: 0 },
            uv: { array: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), itemSize: 2, count: 4, version: 0 },
          },
          index: { array: new Uint32Array([0, 1, 2, 0, 2, 3]), count: 6, version: 0 },
        }))
        : obj.geometry;
      if (!geom?.attributes?.position && !(geom?.attributes?.instanceStart && geom?.attributes?.instanceEnd)) return;

      const isMultiMat = !scene.overrideMaterial && Array.isArray(obj.material) && obj.material.length > 0 && Array.isArray(geom.groups) && geom.groups.length > 0;
      const matList = isMultiMat ? obj.material : null;
      const mat = scene.overrideMaterial ?? (Array.isArray(obj.material) ? obj.material[0] : obj.material);
      if (mat && mat.visible === false && !isMultiMat) return;
      obj.onBeforeRender?.(this, scene, camera, geom, mat, null);

      const topology = obj.isSprite
        ? 'sprite'
        : obj.isPoints
          ? 'point-list'
          : (obj.isLineSegments || obj.isLineSegments2)
            ? 'line-list'
            : obj.isLineLoop
              ? 'line-loop'
              : (obj.isLine || obj.isLine2)
                ? 'line-strip'
                : 'triangle-list';
      const fast = (isMultiMat ? matList.every((m) => isFastPathMaterial(m)) : isFastPathMaterial(mat)) && !(obj.isSkinnedMesh && obj.skeleton);
      const isInst = Boolean(obj.isInstancedMesh);
      const count = isInst ? obj.count : 1;

      if (!fast) {
        activeCustomObjIds.add(obj.id);
        // Standard Three.js CPU frustum culling on non-instanced custom-shader meshes (caches world bounding sphere per _worldVersion!)
        if (hasFrustum && obj.frustumCulled !== false && !isInst) {
          if (!geom.boundingSphere) geom.computeBoundingSphere();
          const bs = geom.boundingSphere;
          if (bs && !bs.isEmpty()) {
            let ws = obj._g4WorldSphere;
            if (!ws || obj._g4WorldSphereVer !== obj._worldVersion || obj._g4WorldSphereGeom !== geom.id) {
              if (!ws) ws = (obj._g4WorldSphere = new Sphere());
              ws.copy(bs).applyMatrix4(obj.matrixWorld);
              obj._g4WorldSphereVer = obj._worldVersion;
              obj._g4WorldSphereGeom = geom.id;
            }
            if (!_frustum.intersectsSphere(ws)) {
              obj.onAfterRender?.(this, scene, camera, geom, mat, null);
              return;
            }
          }
        }
        customDraws++;
        if (mat?.isNodeMaterial) fieldDraws++;
        const idxCount = geom.index ? geom.index.count : geom.attributes.position.count;
        totalTris += (topology === 'triangle-list' ? Math.floor(idxCount / 3) : 0) * count;
        if (!this._g4CustomShaders.has(mat)) {
          this._g4CustomShaders.set(
            mat,
            mat?.isNodeMaterial ? compileNodeMaterial(mat, { isQuadPass: false }) : resolveOnBeforeCompile(mat, this),
          );
        }
        if (this._customPassMgr && camera) {
          customQueue.push({ obj, geom, mat });
        }
        obj.onAfterRender?.(this, scene, camera, geom, mat, null);
        return;
      }

      const idxCount = geom.index ? geom.index.count : geom.attributes.position.count;
      const triCount = topology === 'triangle-list' ? Math.floor(idxCount / 3) : 0;

      fastDraws++;
      const bucketKey = `${geom.id}:${mat?.id ?? 0}`;
      coalesceBuckets.set(bucketKey, (coalesceBuckets.get(bucketKey) ?? 0) + 1);
      if (!isInst && !obj.isSkinnedMesh && triCount >= this._autoPromoteClodTris) clodMeshes++;

      const id = `three_obj_${obj.id}`;
      totalTris += triCount * count;

      if (isInst) {
        const colAttr = obj.instanceColor;
        let instIds = obj._g4InstIds;
        if (!instIds || instIds.length < obj.count) {
          instIds = new Array(obj.count);
          for (let k = 0; k < obj.count; k++) instIds[k] = `${id}#${k}`;
          obj._g4InstIds = instIds;
        }
        for (let k = 0; k < obj.count; k++) {
          const iid = instIds[k];
          if (colAttr && colAttr.array[k * 3] < 0) continue; // Signed negative float sentinel hides instance!
          seenFastIds.add(iid);
          const rec = this._g4Objects.get(iid);
          if (!rec) {
            obj.getMatrixAt(k, _tmpM4a);
            _tmpM4b.multiplyMatrices(obj.matrixWorld, _tmpM4a);
            newFastQueue.push({
              id: iid, obj, geom, mat, matList, topology,
              matrix: Float32Array.from(_tmpM4b.elements),
              instColor: colAttr ? [colAttr.array[k * 3], colAttr.array[k * 3 + 1], colAttr.array[k * 3 + 2]] : null,
              instIdx: k,
            });
            fastTopologyChanged = true;
          } else if (rec.worldVer !== obj._worldVersion || rec.instVer !== obj.instanceMatrix.version) {
            rec.worldVer = obj._worldVersion; rec.instVer = obj.instanceMatrix.version;
            obj.getMatrixAt(k, _tmpM4a);
            _tmpM4b.multiplyMatrices(obj.matrixWorld, _tmpM4a);
            g4?.updateTransform?.(iid, { matrix: Float32Array.from(_tmpM4b.elements) });
          }
        }
      } else {
        seenFastIds.add(id);
        const rec = this._g4Objects.get(id);
        const slotDirty = WORLD_SLAB.isDirty(obj._g4Slot);
        if (!rec) {
          newFastQueue.push({
            id, obj, geom, mat, matList, topology,
            matrix: Float32Array.from(obj.matrixWorld.elements),
            instColor: null, instIdx: -1,
          });
          if (matList) {
            for (let mi = 0; mi < matList.length; mi++) syncMatDynamicTextures(matList[mi], id);
          } else {
            syncMatDynamicTextures(mat, id);
          }
          WORLD_SLAB.clearDirty(obj._g4Slot);
          fastTopologyChanged = true;
        } else {
          const curRo = obj.renderOrder ?? 0;
          if (rec.renderOrder !== curRo) {
            rec.renderOrder = curRo;
            if (rec.g4Entry) rec.g4Entry.renderOrder = curRo;
            g4?.setRenderOrder?.(id, curRo);
          }
          const curLm = (obj.layers?.mask ?? 1) >>> 0;
          if (rec.layerMask !== curLm) {
            rec.layerMask = curLm;
            if (rec.g4Entry) rec.g4Entry.layerMask = curLm;
            g4?.setLayerMask?.(id, curLm);
          }
          if (matList) {
            for (let mi = 0; mi < matList.length; mi++) syncMatDynamicTextures(matList[mi], id);
          } else {
            syncMatDynamicTextures(mat, id);
          }
          if (slotDirty || rec.worldVer !== obj._worldVersion) {
            rec.worldVer = obj._worldVersion;
            WORLD_SLAB.clearDirty(obj._g4Slot);
            const e = obj.matrixWorld.elements;
            if (e[0] === 1 && e[5] === 1 && e[10] === 1 && e[1] === 0 && e[2] === 0 && e[4] === 0 && e[6] === 0 && e[8] === 0 && e[9] === 0) {
              dirtyPosIds.push(id);
              const need = (dirtyPosCount + 1) * 3;
              if (need > this._dirtyPosBuf.length) {
                const next = new Float32Array(Math.max(need, this._dirtyPosBuf.length * 2));
                next.set(this._dirtyPosBuf);
                this._dirtyPosBuf = next;
              }
              this._dirtyPosBuf[dirtyPosCount * 3] = e[12];
              this._dirtyPosBuf[dirtyPosCount * 3 + 1] = e[13];
              this._dirtyPosBuf[dirtyPosCount * 3 + 2] = e[14];
              dirtyPosCount++;
            } else {
              g4?.updateTransform?.(id, { matrix: Float32Array.from(e) });
            }
          }
          const gv = geomVerKey(geom);
          if (rec.geomId === geom.id && rec.geomVer !== gv) {
            rec.geomVer = gv;
            const a = geom.attributes;
            const patch = {};
            const attrsToClear = [];
            const checkAttr = (srcKey, dstKey) => {
              const attr = a[srcKey];
              if (!attr) return;
              const prevV = rec.attrVers?.[srcKey] ?? -1;
              if (attr.version !== prevV) {
                if (rec.attrVers) rec.attrVers[srcKey] = attr.version;
                patch[dstKey] = attr.array;
                attrsToClear.push(attr);
              }
            };
            checkAttr('position', 'positions');
            checkAttr('normal', 'normals');
            checkAttr('uv', 'uvs');
            checkAttr('uv1', 'uvs1');
            checkAttr('color', 'colors');
            checkAttr('tangent', 'tangents');
            checkAttr('size', 'sizes');
            if (Object.keys(patch).length > 0 && typeof g4?.updateMeshVertices === 'function') {
              const primaryAttr = a.position ?? attrsToClear[0];
              const ranges = primaryAttr?.updateRanges;
              if (Array.isArray(ranges) && ranges.length > 0) {
                const stride = primaryAttr.itemSize || 3;
                for (let rIdx = 0; rIdx < ranges.length; rIdx++) {
                  const rg = ranges[rIdx];
                  const startVertex = Math.floor((rg.start ?? 0) / stride);
                  const vertexCount = rg.count > 0 ? Math.floor(rg.count / stride) : undefined;
                  g4.updateMeshVertices(id, patch, { startVertex, ...(vertexCount !== undefined ? { vertexCount } : {}) });
                }
              } else {
                g4.updateMeshVertices(id, patch);
              }
              for (let cIdx = 0; cIdx < attrsToClear.length; cIdx++) attrsToClear[cIdx].clearUpdateRanges?.();
            }
          }
          const mv = matListVerKey(matList, mat);
          if ((mat || matList) && rec.matVer !== mv) {
            rec.matVer = mv;
            dirtyMatQueue.push({ id, mat, matList });
          }
        }
      }
      obj.onAfterRender?.(this, scene, camera, geom, mat, null);
    });

    const hasHdri = Boolean(scene.environment?.userData?._g4HdriSource);
    const fusedBloomAgx = Boolean(this._nativePostFx.unrealBloomPass && this.toneMapping === AgXToneMapping);
    const useNeutralHook = Boolean(!this._nativePostFx.unrealBloomPass && this.toneMapping === NeutralToneMapping);
    // Align Gelatin's AgX curve with Three.js r187 AgXToneMapping (skip when UnrealBloomPass or NeutralToneMapPass runs!)
    const calibratedExposure = (fusedBloomAgx || useNeutralHook)
      ? 1.0
      : (this.toneMapping === AgXToneMapping ? this.toneMappingExposure * 1.08 : this.toneMappingExposure);

    const makeGMat = (mat) => {
      const gm = toGelatinMaterial(mat);
      if (isNoTone && gm.color) {
        // Under NoToneMapping (Gelatin raw passthrough), compensate albedo + shadowed ambient floor to sRGB space
        const raw = gm.color;
        const srgb = linearToSrgb3(raw);
        if (!hasHdri && (ambR > 0 || ambG > 0 || ambB > 0)) {
          const diel = 1 - (gm.metallic ?? 0);
          const ambLin = [
            (raw[0] * ambR * diel) / Math.PI,
            (raw[1] * ambG * diel) / Math.PI,
            (raw[2] * ambB * diel) / Math.PI,
          ];
          const ambSrgb = linearToSrgb3(ambLin);
          const baseEm = gm.emissive ?? [0, 0, 0];
          const baseEmI = gm.emissiveIntensity ?? 1;
          gm.emissive = [
            baseEm[0] * baseEmI + ambSrgb[0] * 0.85,
            baseEm[1] * baseEmI + ambSrgb[1] * 0.85,
            baseEm[2] * baseEmI + ambSrgb[2] * 0.85,
          ];
          gm.emissiveIntensity = 1;
          gm.color = [Math.min(1, srgb[0] * 1.18), Math.min(1, srgb[1] * 1.18), Math.min(1, srgb[2] * 1.18)];
        } else {
          gm.color = [Math.min(1, srgb[0] * 1.30), Math.min(1, srgb[1] * 1.30), Math.min(1, srgb[2] * 1.30)];
        }
      } else if (gm.color) {
        // Energy-conserving intermediate-metal calibration (0 < mt < 1):
        // Gelatin multiplies diffuse by (1 - F_blended) instead of Three.js (1 - F_dielectric), shifting energy from diffuse -> specular.
        // Preserves mt=0 (dielectrics) and mt=1 (pure metals) bit-identically!
        const mtRaw = gm.metallic ?? 0;
        if (mtRaw > 0.01 && mtRaw < 0.99) {
          gm.metallic = Math.max(0, mtRaw * (1 - 0.24 * (1 - mtRaw)));
        }
        if (!hasHdri && (ambR > 0 || ambG > 0 || ambB > 0)) {
          // When Three.js scene has no environment HDRI, AmbientLight contributes strictly diffuse (no fake studio IBL reflection!)
          const diel = 1 - mtRaw;
          if (diel > 0.001) {
            const texMean = mat?.map ? getTextureMeanLinearColor(mat.map) : null;
            const mr = texMean ? texMean[0] : 1;
            const mg = texMean ? texMean[1] : 1;
            const mb = texMean ? texMean[2] : 1;
            const ambDiff = [
              (gm.color[0] * mr * ambR * diel) / Math.PI,
              (gm.color[1] * mg * ambG * diel) / Math.PI,
              (gm.color[2] * mb * ambB * diel) / Math.PI,
            ];
            const ambAdd = (this.toneMapping === AgXToneMapping && !fusedBloomAgx)
              ? matchThreeAgxBg(ambDiff, this.toneMappingExposure, calibratedExposure)
              : ambDiff;
            if (ambAdd[0] > 1e-4 || ambAdd[1] > 1e-4 || ambAdd[2] > 1e-4) {
              const baseEm = gm.emissive ?? [0, 0, 0];
              const baseEmI = gm.emissiveIntensity ?? 1;
              gm.emissive = [
                baseEm[0] * baseEmI + ambAdd[0],
                baseEm[1] * baseEmI + ambAdd[1],
                baseEm[2] * baseEmI + ambAdd[2],
              ];
              gm.emissiveIntensity = 1;
            }
          }
        }
      }
      return gm;
    };

    if (newFastQueue.length > 0) {
      const meshCache = new Map();
      const getOrBuildGMat = (m) => {
        const matKey = m?.id ?? -1;
        const mv = matVerKey(m);
        let cachedMat = this._g4MatCache.get(matKey);
        if (!cachedMat || cachedMat.ver !== mv) {
          const gmNew = makeGMat(m);
          if (cachedMat?.gm) {
            Object.assign(cachedMat.gm, gmNew);
            cachedMat.ver = mv;
          } else {
            cachedMat = { ver: mv, gm: gmNew };
            this._g4MatCache.set(matKey, cachedMat);
          }
        }
        return cachedMat.gm;
      };
      for (let i = 0; i < newFastQueue.length; i++) {
        const it = newFastQueue[i];
        const mKey = `${it.geom.id}:${it.topology}`;
        let mesh = meshCache.get(mKey);
        if (mesh === undefined) { mesh = toGelatinMesh(it.geom, it.topology); meshCache.set(mKey, mesh); }
        if (!mesh) continue;
        const mv = matListVerKey(it.matList, it.mat);
        const baseGm = getOrBuildGMat(it.mat);
        const gm = it.instColor
          ? { ...baseGm, id: `${it.id}_ic`, color: it.instColor }
          : (it.obj.isSprite && it.obj.center
            ? { ...baseGm, id: `${it.id}_sp`, spriteCenter: [it.obj.center.x, it.obj.center.y] }
            : baseGm);
        const g4Entry = g4Scene.add(it.id, mesh, gm, { matrix: it.matrix, castShadow: it.obj.castShadow, receiveShadow: it.obj.receiveShadow });
        const ro = it.obj.renderOrder ?? 0;
        const lm = (it.obj.layers?.mask ?? 1) >>> 0;
        if (g4Entry) {
          g4Entry.renderOrder = ro;
          g4Entry.layerMask = lm;
          if (it.matList && it.matList.length > 0) {
            const gmList = it.matList.map((m) => getOrBuildGMat(m));
            const matIndices = gmList.map((gItem) => g4Scene.addMaterial(gItem));
            g4Entry.material = gmList;
            g4Entry.materials = gmList;
            g4Entry.materialIndices = matIndices;
          }
        }
        if (ro !== 0) g4?.setRenderOrder?.(it.id, ro);
        if (lm !== 1) g4?.setLayerMask?.(it.id, lm);
        const ga = it.geom?.attributes ?? {};
        this._g4Objects.set(it.id, {
          obj: it.obj, g4Id: it.id, g4Entry, worldVer: it.obj._worldVersion,
          matVer: mv, instVer: it.obj.instanceMatrix?.version ?? 0, geomId: it.geom.id,
          geomVer: geomVerKey(it.geom),
          renderOrder: ro,
          layerMask: lm,
          attrVers: {
            position: ga.position?.version ?? -1,
            normal: ga.normal?.version ?? -1,
            uv: ga.uv?.version ?? -1,
            uv1: ga.uv1?.version ?? ga.uv2?.version ?? -1,
            color: ga.color?.version ?? -1,
            tangent: ga.tangent?.version ?? -1,
            size: ga.size?.version ?? -1,
          },
        });
      }
    }
    if (dirtyMatQueue.length > 0 && g4?.initialized) {
      for (let i = 0; i < dirtyMatQueue.length; i++) {
        const dm = dirtyMatQueue[i];
        if (dm.matList) {
          const gmList = dm.matList.map((m) => {
            const gm = makeGMat(m);
            const prev = this._g4MatCache.get(m?.id ?? -1);
            if (prev?.gm) { Object.assign(prev.gm, gm); prev.ver = matVerKey(m); }
            return gm;
          });
          g4.updateMaterial?.(dm.id, gmList);
        } else {
          const gm = makeGMat(dm.mat);
          const mk = dm.mat?.id ?? -1;
          const prev = this._g4MatCache.get(mk);
          if (prev?.gm) { Object.assign(prev.gm, gm); prev.ver = matVerKey(dm.mat); }
          g4.updateMaterial?.(dm.id, gm);
        }
      }
    }

    // Remove deleted / hidden fast-path objects cleanly (supports Gate 4 rebuild/dispose!)
    if (this._g4Objects.size !== seenFastIds.size) {
      for (const [id] of [...this._g4Objects.entries()]) {
        if (!seenFastIds.has(id)) {
          this._g4Objects.delete(id);
          const idx = g4Scene.objects.findIndex((o) => o.id === id);
          if (idx >= 0) g4Scene.objects.splice(idx, 1);
          fastTopologyChanged = true;
        }
      }
    }

    const sceneLightInfo = {
      scene,
      sunLight: sunLightObj,
      environmentIntensity: scene.environmentIntensity ?? 1,
      hasSun: Boolean(sunDir && sunIntensity > 0),
      sunDir: sunDir ?? [0.4, 0.8, 0.4],
      sunColor,
      sunIntensity,
      rimDir: rimDir ?? [0, 1, 0],
      rimColor,
      ambientColor: [ambR, ambG, ambB],
      hemiSkyColor: [hemiSkyR, hemiSkyG, hemiSkyB],
      hemiGroundColor: [hemiGndR, hemiGndG, hemiGndB],
      fogType: scene.fog?.isFogExp2 ? 'exp2' : scene.fog?.isFog ? 'linear' : null,
      fogColor: scene.fog?.color ? [scene.fog.color.r, scene.fog.color.g, scene.fog.color.b] : [0, 0, 0],
      fogDensity: scene.fog?.density ?? 0,
      fogNear: scene.fog?.near ?? 1,
      fogFar: scene.fog?.far ?? 1000,
    };

    // Queue custom shaders into WebGPU CustomShaderManager (and prune removed ones to prevent leaks)
    this._customPassMgr?.beginFrame(camera, sceneLightInfo, this);
    if (this._customPassMgr) {
      this._customPassMgr.pruneUnused(activeCustomObjIds);
      // If all casters are custom shaders and shadowMap needs an update on a direct swapchain pass, render exact Three.js sun.shadow.camera immediately!
      if (fastDraws > 0 && this._customPassMgr._overrideSunView) {
        this._customPassMgr.clearOverrideSunShadow();
      }
      const wantsDirectSunShadow = Boolean(fastDraws === 0 && sunLightObj && this.shadowMap.enabled && (this.shadowMap.autoUpdate || this.shadowMap.needsUpdate));
      if (wantsDirectSunShadow) {
        let hasCasters = false;
        for (let i = 0; i < customQueue.length; i++) {
          const { obj, geom, mat } = customQueue[i];
          if (!obj.castShadow) continue;
          const topo = obj.isPoints ? 'point-list' : (obj.isLineSegments || obj.isLine) ? 'line-list' : 'triangle-list';
          this._customPassMgr.queueShadowCaster(obj, geom, mat, camera, this, sceneLightInfo, topo, false);
          hasCasters = true;
        }
        if (hasCasters && this._customPassMgr.renderSunShadowsImmediate(sunLightObj, this)) {
          this.shadowMap.needsUpdate = false;
        }
      }
      for (let i = 0; i < customQueue.length; i++) {
        const { obj, geom, mat } = customQueue[i];
        this._customPassMgr.queueObject(obj, geom, mat, camera, this, sceneLightInfo, null);
      }
      if (fastDraws > 0 && sunLightObj?.shadow?.camera && g4?.registerShadowBounds) {
        const sc = sunLightObj.shadow.camera;
        const st = sunLightObj.target?.getWorldPosition?.(_tmpV3b) ?? _tmpV3b.set(0, 0, 0);
        const rad = Math.max(Math.abs((sc.right ?? 10) - (sc.left ?? -10)), Math.abs((sc.top ?? 10) - (sc.bottom ?? -10))) * 0.5;
        if (rad > 0.5) {
          this._sunShadowBounds = { center: [st.x, st.y, st.z], radius: rad };
          if (!this._sunShadowBoundsReg) {
            this._sunShadowBoundsReg = true;
            g4.registerShadowBounds('__three_sun_shadow__', () => this._sunShadowBounds);
          }
        }
      }
      this._customPassMgr.endFrameSync();
    }

    // Calibrate Three.js AmbientLight + HemisphereLight -> Gelatin studio ambientIntensity (when no HDRI active)
    const totAmbR = ambR + (hemiSkyR + hemiGndR) * 0.5;
    const totAmbG = ambG + (hemiSkyG + hemiGndG) * 0.5;
    const totAmbB = ambB + (hemiSkyB + hemiGndB) * 0.5;
    const ambLum = totAmbR * 0.2126 + totAmbG * 0.7152 + totAmbB * 0.0722;
    const calibratedAmbient = hasHdri ? 1.0 : Math.max(0.001, ambLum * 1.72);
    const bgIsHdri = Boolean(hasHdri && scene.background === scene.environment);
    const isAlphaBg = Boolean(this.parameters.alpha && !scene.background && this._clearAlpha < 1);
    const rawBg = isAlphaBg
      ? [0, 0, 0]
      : (scene.background?.isColor
        ? [scene.background.r, scene.background.g, scene.background.b]
        : (scene.fog?.color ? [scene.fog.color.r, scene.fog.color.g, scene.fog.color.b] : [this._clearColor.r, this._clearColor.g, this._clearColor.b]));
    const bgCol = isNoTone
      ? linearToSrgb3(rawBg)
      : ((this.toneMapping === AgXToneMapping && !fusedBloomAgx)
        ? matchThreeAgxBg(rawBg, this.toneMappingExposure, calibratedExposure)
        : rawBg);

    const hasFog = Boolean(scene.fog?.isFogExp2 || scene.fog?.isFog);
    const fogRgb = hasFog ? [scene.fog.color.r, scene.fog.color.g, scene.fog.color.b] : null;
    const envPatch = {
      preset: hasFog ? 'outdoor' : 'studio',
      softboxes: _ZERO_SOFTBOXES,
      vignette: 0,
      exposure: calibratedExposure,
      sunIntensity: sunDir ? sunIntensity : 0,
      sunColor,
      ...(sunDir ? { sunDir } : {}),
      shadowStrength: (this.shadowMap.enabled && sunCastShadow) ? 1.0 : 0.0,
      ambientIntensity: calibratedAmbient,
      bloomStrength: this._nativePostFx.unrealBloomPass ? 0 : this._nativePostFx.bloomStrength,
      bloomThreshold: this._nativePostFx.bloomThreshold,
      backgroundColor: bgIsHdri ? null : bgCol,
      ...(hasFog ? {
        cloudCoverage: 0,
        skyZenith: [fogRgb[0] * 0.88, fogRgb[1] * 0.88, fogRgb[2] * 0.88],
        skyHorizon: [fogRgb[0] * 0.88, fogRgb[1] * 0.88, fogRgb[2] * 0.88],
        groundColor: fogRgb,
        fogHeightFalloff: 0.0001,
        waterLevel: 100000,
        fogDensity: scene.fog.isFogExp2 ? scene.fog.density * 0.22 : (0.5 / Math.max(scene.fog.far, 1)),
      } : {}),
    };
    this._lastEnvPatch = envPatch;
    Object.assign(g4Scene.environment, envPatch);
    g4Scene.lights = lights;
    if (areaLights.length > 0 || g4Scene.areaLights?.length) g4Scene.areaLights = areaLights;

    const envKey = `${envPatch.exposure}|${envPatch.sunIntensity}|${sunDir ? `${sunDir[0].toFixed(4)},${sunDir[1].toFixed(4)},${sunDir[2].toFixed(4)}` : ''}|${envPatch.shadowStrength}|${calibratedAmbient.toFixed(4)}|${envPatch.bloomStrength}|${envPatch.bloomThreshold}|${bgCol[0].toFixed(4)},${bgCol[1].toFixed(4)},${bgCol[2].toFixed(4)}|${bgIsHdri ? 1 : 0}|${envPatch.fogDensity ?? 0}`;

    if (g4?.initialized) {
      if (fastTopologyChanged || !this._g4SceneUploaded) {
        this._g4SceneUploaded = true;
        this._lastEnvKey = envKey;
        this._lastLightsKey = lightsHash;
        this._lastAreaLightsKey = areaLightsHash;
        g4.setScene(g4Scene);
      } else {
        if (dirtyPosCount > 0) {
          g4.updatePositions(dirtyPosIds, this._dirtyPosBuf.subarray(0, dirtyPosCount * 3));
        }
        if (envKey !== this._lastEnvKey) {
          this._lastEnvKey = envKey;
          g4.setEnvironment(envPatch);
        }
        if (lightsHash !== this._lastLightsKey) {
          this._lastLightsKey = lightsHash;
          g4.setLights(lights);
        }
        if (areaLightsHash !== this._lastAreaLightsKey) {
          this._lastAreaLightsKey = areaLightsHash;
          g4.setAreaLights?.(areaLights);
        }
      }
      if (useNeutralHook) this._flushNativePost();
      const wantTone = (fusedBloomAgx || useNeutralHook) ? 'none' : mapToneMapping(this.toneMapping);
      if (wantTone !== this._g4ToneApplied) {
        this._g4ToneApplied = wantTone;
        g4.setToneMapping?.(wantTone);
      }
      const hdriSrc = scene.environment?.userData?._g4HdriSource ?? (!isNoTone ? _ZERO_ENV_HDRI : null);
      if (hdriSrc && hdriSrc !== this._g4HdriRef) {
        this._g4HdriRef = hdriSrc;
        const isZeroEnv = hdriSrc === _ZERO_ENV_HDRI;
        g4.setHDRI(hdriSrc, { intensity: isZeroEnv ? 0 : (scene.environmentIntensity ?? 1), background: !isZeroEnv && bgIsHdri });
      }
    }

    // Offscreen RT passes run in _renderOffscreenTarget() so main g4Scene/queues are never clobbered.

    let coalescedGroups = 0;
    for (const n of coalesceBuckets.values()) if (n > 1) coalescedGroups++;

    const g4Tel = g4?.initialized ? g4.getTelemetry() : null;
    this._lastFastDraws = fastDraws;
    this._telemetry.fastPathDraws = fastDraws;
    this._telemetry.customShaderDraws = customDraws;
    this._telemetry.fieldGraphDraws = fieldDraws;
    this._telemetry.clodMeshes = clodMeshes;
    this._telemetry.coalescedGroups = coalescedGroups;
    this._telemetry.drawCalls = {
      fastPath: fastDraws,
      tsl: fieldDraws,
      glslBridge: Math.max(0, customDraws - fieldDraws),
      syncBake: this._telemetry.syncBakeCompanionActive ? 1 : 0,
    };
    this._telemetry.totalDrawCalls = g4Tel ? g4Tel.drawCalls : (fastDraws + customDraws);
    this._telemetry.triangles = totalTris;
    this._telemetry.frames++;
    this._publishTelemetry();

    this.info.render.frame++;
    if (this.info.autoReset) {
      this.info.render.calls = this._telemetry.totalDrawCalls;
      this.info.render.drawCalls = this._telemetry.totalDrawCalls;
      this.info.render.triangles = totalTris;
    } else {
      this.info.render.calls += this._telemetry.totalDrawCalls;
      this.info.render.drawCalls += this._telemetry.totalDrawCalls;
      this.info.render.triangles += totalTris;
    }
    this.info.memory.geometries = Math.max(this._g4Objects.size, this._customPassMgr?._geomCache?.size ?? 0);
    this.info.memory.textures = this._customPassMgr?._textureCache?.size ?? 0;
  }

  _renderOffscreenTarget(scene, camera, rt) {
    if (!scene || !rt || !this._customPassMgr) return;
    // Ultra-lean zero-allocation fast path for single-mesh ShaderMaterial/RawShaderMaterial fullscreen passes (FFT, PostFX, Underwater, WaterQuery!)
    const singleObj = scene.isMesh
      ? (scene.children.length === 0 ? scene : null)
      : (scene.isScene && !scene.overrideMaterial && scene.children.length === 1 && scene.children[0]?.isMesh && scene.children[0].children.length === 0 ? scene.children[0] : null);
    const singleMat = singleObj && !Array.isArray(singleObj.material) ? singleObj.material : null;
    if (singleObj && singleMat && singleObj.visible && singleMat.visible !== false
      && (singleMat.isRawShaderMaterial || singleMat.isShaderMaterial) && !singleMat.isNodeMaterial
      && (!camera?.layers || !singleObj.layers || camera.layers.test(singleObj.layers))) {
      const geom = singleObj.geometry;
      if (geom?.attributes?.position) {
        if (scene.matrixWorldAutoUpdate !== false && (scene._localDirty || singleObj._localDirty || singleObj._worldVersion === 0)) {
          scene.updateMatrixWorld();
        }
        if (camera && (camera._localDirty || camera._g4InvVer !== camera._worldVersion)) {
          camera.updateMatrixWorld();
          camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
          camera._g4InvVer = camera._worldVersion;
        }
        scene.onBeforeRender?.(this, scene, camera, rt);
        singleObj.onBeforeRender?.(this, scene, camera, geom, singleMat, null);
        const item = this._customPassMgr.queueObject(singleObj, geom, singleMat, camera, this, _EMPTY_RT_LIGHT_INFO, rt);
        singleObj.onAfterRender?.(this, scene, camera, geom, singleMat, null);
        const one = this._rtSingleDraw ?? (this._rtSingleDraw = []);
        one.length = 0;
        if (item) one.push(item);
        const co = this._rtClearOpts ?? (this._rtClearOpts = { autoClear: true, autoClearColor: true, autoClearDepth: true });
        co.autoClear = this.autoClear; co.autoClearColor = this.autoClearColor; co.autoClearDepth = this.autoClearDepth;
        this._customPassMgr.renderToRenderTarget(rt, one, this._clearColor, this._clearAlpha, this._activeCubeFace, this.reversedDepthBuffer, co);
        return;
      }
    }
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (camera) {
      camera.updateMatrixWorld();
      camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
      camera._g4InvVer = camera._worldVersion;
    }
    scene.onBeforeRender?.(this, scene, camera, rt);
    let sunDir = null, sunColor = [1, 1, 1], sunIntensity = 0, sunLightObj = null;
    let rimDir = null, rimColor = [0, 0, 0];
    let ambR = 0, ambG = 0, ambB = 0;
    let hemiSkyR = 0, hemiSkyG = 0, hemiSkyB = 0;
    let hemiGndR = 0, hemiGndG = 0, hemiGndB = 0;
    const drawObjs = this._rtDrawObjs ?? (this._rtDrawObjs = []);
    const drawGeoms = this._rtDrawGeoms ?? (this._rtDrawGeoms = []);
    const drawMats = this._rtDrawMats ?? (this._rtDrawMats = []);
    drawObjs.length = 0; drawGeoms.length = 0; drawMats.length = 0;
    scene.traverseVisible((obj) => {
      if (obj.isDirectionalLight) {
        const p = obj.getWorldPosition(_tmpV3a);
        const t = obj.target?.getWorldPosition?.(_tmpV3b) ?? _tmpV3b.set(0, 0, 0);
        const dir = p.sub(t).normalize();
        if (!sunDir || obj.intensity > sunIntensity) {
          if (sunDir && sunIntensity > 0) {
            rimDir = sunDir;
            rimColor = [sunColor[0] * sunIntensity, sunColor[1] * sunIntensity, sunColor[2] * sunIntensity];
          }
          sunDir = [dir.x, dir.y, dir.z];
          sunColor = [obj.color.r, obj.color.g, obj.color.b];
          sunIntensity = obj.intensity;
          if (obj.castShadow) sunLightObj = obj;
        } else if (!rimDir) {
          rimDir = [dir.x, dir.y, dir.z];
          rimColor = [obj.color.r * obj.intensity, obj.color.g * obj.intensity, obj.color.b * obj.intensity];
          if (!sunLightObj && obj.castShadow) sunLightObj = obj;
        }
        return;
      }
      if (obj.isAmbientLight) {
        ambR += obj.color.r * obj.intensity; ambG += obj.color.g * obj.intensity; ambB += obj.color.b * obj.intensity;
        return;
      }
      if (obj.isHemisphereLight) {
        const gc = obj.groundColor ?? obj.color;
        hemiSkyR += obj.color.r * obj.intensity; hemiSkyG += obj.color.g * obj.intensity; hemiSkyB += obj.color.b * obj.intensity;
        hemiGndR += gc.r * obj.intensity; hemiGndG += gc.g * obj.intensity; hemiGndB += gc.b * obj.intensity;
        return;
      }
      if (!obj.isMesh && !obj.isLine && !obj.isPoints) return;
      if (camera?.layers && obj.layers && !camera.layers.test(obj.layers)) return;
      const geom = obj.geometry;
      if (!geom?.attributes?.position) return;
      const mat = scene.overrideMaterial ?? (Array.isArray(obj.material) ? obj.material[0] : obj.material);
      if (!mat || mat.visible === false) return;
      drawObjs.push(obj);
      drawGeoms.push(geom);
      drawMats.push(mat);
    });

    if (!rt.isCubeRenderTarget && scene.isScene && rt.width >= 64 && rt.height >= 64 && (!camera?.layers || camera.layers.mask === 1)) {
      this._lastScene = scene;
      this._lastCamera = camera ?? this._lastCamera;
    }
    const sceneLightInfo = {
      scene,
      sunLight: sunLightObj,
      environmentIntensity: scene.environmentIntensity ?? 1,
      hasSun: Boolean(sunDir && sunIntensity > 0),
      sunDir: sunDir ?? [0.4, 0.8, 0.4],
      sunColor,
      sunIntensity,
      rimDir: rimDir ?? [0, 1, 0],
      rimColor,
      ambientColor: [ambR, ambG, ambB],
      hemiSkyColor: [hemiSkyR, hemiSkyG, hemiSkyB],
      hemiGroundColor: [hemiGndR, hemiGndG, hemiGndB],
      fogType: scene.fog?.isFogExp2 ? 'exp2' : scene.fog?.isFog ? 'linear' : null,
      fogColor: scene.fog?.color ? [scene.fog.color.r, scene.fog.color.g, scene.fog.color.b] : [0, 0, 0],
      fogDensity: scene.fog?.density ?? 0,
      fogNear: scene.fog?.near ?? 1,
      fogFar: scene.fog?.far ?? 1000,
    };

    const isPrimaryLayer = !camera?.layers || camera.layers.mask === 1;
    const wantsShadowUpdate = Boolean(
      isPrimaryLayer && this.shadowMap.enabled && sunLightObj && (
        sunLightObj.shadow.autoUpdate !== false || sunLightObj.shadow.needsUpdate || !sunLightObj.shadow.map
      ) && (this.shadowMap.autoUpdate || this.shadowMap.needsUpdate || sunLightObj.shadow.needsUpdate || !sunLightObj.shadow.map)
    );
    if (wantsShadowUpdate) {
      this._customPassMgr.beginShadowUpdate();
      for (let i = 0; i < drawObjs.length; i++) {
        const obj = drawObjs[i];
        if (!obj.castShadow) continue;
        const geom = drawGeoms[i];
        const mat = drawMats[i];
        const topo = obj.isPoints ? 'point-list' : (obj.isLineSegments || obj.isLine) ? 'line-list' : 'triangle-list';
        this._customPassMgr.queueShadowCaster(obj, geom, mat, camera, this, sceneLightInfo, topo, false, !mat.isNodeMaterial);
      }
      const rendered = sunLightObj ? this._customPassMgr.renderSunShadowsImmediate(sunLightObj, this) : false;
      this._customPassMgr.endFrameSync();
      if (rendered) {
        this.shadowMap.needsUpdate = false;
        if (sunLightObj?.shadow) sunLightObj.shadow.needsUpdate = false;
      }
    }

    this._customPassMgr.prepareCameraLights(camera, sceneLightInfo);
    const rtCustomDraws = this._rtCustomDraws ?? (this._rtCustomDraws = []);
    rtCustomDraws.length = 0;
    for (let i = 0; i < drawObjs.length; i++) {
      const obj = drawObjs[i], geom = drawGeoms[i], mat = drawMats[i];
      obj.onBeforeRender?.(this, scene, camera, geom, mat, null);
      const item = this._customPassMgr.queueObject(obj, geom, mat, camera, this, sceneLightInfo, rt);
      if (item) rtCustomDraws.push(item);
      obj.onAfterRender?.(this, scene, camera, geom, mat, null);
    }
    const co = this._rtClearOpts ?? (this._rtClearOpts = { autoClear: true, autoClearColor: true, autoClearDepth: true });
    co.autoClear = this.autoClear; co.autoClearColor = this.autoClearColor; co.autoClearDepth = this.autoClearDepth;
    this._customPassMgr.renderToRenderTarget(
      rt, rtCustomDraws, this._clearColor, this._clearAlpha, this._activeCubeFace, this.reversedDepthBuffer, co,
    );
    if (!rt.isCubeRenderTarget && scene.isScene) {
      let tslCount = 0;
      let rtTris = 0;
      for (let i = 0; i < rtCustomDraws.length; i++) {
        const it = rtCustomDraws[i];
        if (it.mat?.isNodeMaterial) tslCount++;
        if (it.topology === 'triangle-list') {
          const ic = Math.max(1, it.drawState?.instanceCount ?? 1);
          rtTris += Math.floor((it.drawCount ?? 0) / 3) * ic;
        }
      }
      this._telemetry.customShaderDraws = rtCustomDraws.length;
      this._telemetry.fieldGraphDraws = tslCount;
      this._telemetry.drawCalls = { fastPath: 0, tsl: tslCount, glslBridge: Math.max(0, rtCustomDraws.length - tslCount), syncBake: 0 };
      this._telemetry.totalDrawCalls = rtCustomDraws.length;
      this._telemetry.triangles = rtTris;
      this._telemetry.frames++;
      this._publishTelemetry();
      if (this.info.autoReset) this.info.reset();
      this.info.render.frame++;
      this.info.render.calls += rtCustomDraws.length;
      this.info.render.drawCalls += rtCustomDraws.length;
      this.info.render.triangles += rtTris;
      this.info.memory.geometries = Math.max(this._g4Objects.size, this._customPassMgr?._geomCache?.size ?? 0);
      this.info.memory.textures = this._customPassMgr?._textureCache?.size ?? 0;
    }
  }

  render(scene, camera) {
    if (this._disposed) return;

    // Dedicated offscreen WebGLRenderTarget path (MRT OIT, impostor capture, depth prepass) — never mutates main g4Scene!
    if (this._renderTarget) {
      if (!this._customPassMgr) {
        this._ensureSunShadowMapPlaceholder(scene);
        const rt = this._renderTarget;
        const rtKey = `${rt.id}:${this._activeCubeFace}:r`;
        if (!this._preInitSwapSeen || !this._preInitSeenRts.has(rtKey)) {
          this._preInitSeenRts.add(rtKey);
          if (this._preInitOps.length < 512) {
            const snap = this._snapshotSceneUniforms(scene);
            this._preInitOps.push({
              op: 'render',
              rt,
              scene,
              camera: camera?.clone ? camera.clone() : camera,
              clearColor: this._clearColor.clone(),
              clearAlpha: this._clearAlpha,
              autoClear: this.autoClear,
              autoClearColor: this.autoClearColor,
              autoClearDepth: this.autoClearDepth,
              activeCubeFace: this._activeCubeFace,
              activeMipmapLevel: this._activeMipmapLevel,
              generateMipmaps: rt.textures.map((t) => Boolean(t?.generateMipmaps)),
              matSnapshots: snap.snaps,
              matRefs: snap.matRefs,
            });
          }
        }
        if (!this._g4Renderer && !this._g4InitProm && typeof navigator !== 'undefined' && navigator.gpu && this.domElement?.getContext) {
          this.init();
        }
        return;
      }
      this._renderOffscreenTarget(scene, camera, this._renderTarget);
      return;
    }

    // Fast direct swapchain path for fullscreen RawShaderMaterial post-FX present passes (e.g. PostFX.matComp)!
    const isDirectSwapFullscreen = Boolean(
      scene?.isMesh && (scene.material?.isRawShaderMaterial || scene.material?.isShaderMaterial)
      && scene.material.depthTest === false && scene.material.depthWrite === false,
    );
    if (isDirectSwapFullscreen) {
      if (!this._customPassMgr) {
        this._preInitSwapSeen = true;
        if (!this._g4Renderer && !this._g4InitProm && typeof navigator !== 'undefined' && navigator.gpu && this.domElement?.getContext) {
          this.init();
        }
        return;
      }
      if (this._customPassMgr.renderFullscreenMeshToSwapchain(scene, camera, this)) {
        this._telemetry.frames++;
        this.info.render.frame++;
        this._publishTelemetry();
      }
      return;
    }

    this._lastSwapScene = scene;
    this._lastSwapCamera = camera ?? this._lastSwapCamera;
    this._syncScene(scene, camera);

    // Lazily auto-boot WebGPU on first synchronous WebGLRenderer.render() in browser!
    if (!this._g4Renderer && !this._g4InitProm && typeof navigator !== 'undefined' && navigator.gpu && this.domElement?.getContext) {
      this.init();
      return;
    }

    // Offscreen RT already submitted inside _syncScene(); only submit swapchain render when _renderTarget is null
    if (!this._renderTarget && this._g4Renderer?.initialized && camera) {
      const nowSec = typeof performance !== 'undefined' ? (performance.now() - this._bootTimeMs) * 0.001 : 0;
      // Avoid dropping getCurrentTexture() during fast uncapped RAF + onSubmittedWorkDone IPC (prevents Chromium 60Hz idle sleep!)
      // while still bounding GPU queue depth cleanly at 5 in-flight frames.
      const isStepped = Boolean(globalThis.__gelatinGetBootMetrics?.().steppedMode);
      const shouldDraw = isStepped || (this._g4Renderer._inFlight ?? 0) < 5;
      const isAlphaBg = Boolean(this.parameters.alpha && !scene?.background && this._clearAlpha < 1);
      if (isAlphaBg && this._customPassMgr) this._customPassMgr._ensureGelatinPasses(true, false);
      this._g4Renderer.render(extractCameraPose(camera), nowSec, shouldDraw ? { force: true } : undefined);
      if (isAlphaBg && this._g4Renderer.device) {
        this._alphaCompositePass ??= new AlphaCompositePass();
        this._alphaCompositePass.encode(this._g4Renderer.device, this._g4Renderer, this.toneMapping, this.toneMappingExposure, this._lastFastDraws > 0);
      }
      if (this.shadowMap.needsUpdate && (this._customPassMgr?._shadowFrameQueue?.length > 0 || this._lastFastDraws > 0)) {
        this.shadowMap.needsUpdate = false;
      }
      const g4Tel = this._g4Renderer.getTelemetry();
      if (g4Tel) {
        this._telemetry.totalDrawCalls = g4Tel.drawCalls;
        this.info.render.calls = g4Tel.drawCalls;
      }
    }
  }

  async renderAsync(scene, camera) {
    if (!this._g4Renderer?.initialized && typeof navigator !== 'undefined' && navigator.gpu) await this.init();
    this.render(scene, camera);
  }

  dispose() {
    this._disposed = true;
    this.setAnimationLoop(null);
    this._nativePostFx.unrealBloomPass?.dispose?.();
    this._nativePostFx.unrealBloomPass = null;
    this._neutralTmPass?.dispose?.();
    this._neutralTmPass = null;
    this._alphaCompositePass?.dispose?.();
    this._alphaCompositePass = null;
    this._customPassMgr?.dispose?.();
    this._customPassMgr = null;
    this._g4Renderer?.dispose?.();
    this._g4Renderer = null;
    this._g4Objects.clear();
  }
}

export class WebGPURenderer extends WebGLRenderer {
  constructor(parameters = {}) {
    super(parameters);
    this.isWebGPURenderer = true;
  }
}
