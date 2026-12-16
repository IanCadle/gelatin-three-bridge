// Three.js r187 spec-compatible Texture hierarchy including Data3DTexture ('3d') & ExternalTexture (raw GPUTexture).
import {
  ClampToEdgeWrapping, DepthFormat, FloatType, HalfFloatType, LinearFilter, LinearMipmapLinearFilter, NearestFilter,
  NoColorSpace, RedFormat, RepeatWrapping, RGBAFormat, RGFormat, SRGBColorSpace, UnsignedByteType, UnsignedIntType, UVMapping,
} from './constants.mjs';
import { EventDispatcher, Matrix3, MathUtils, Vector2 } from './math.mjs';

let _texId = 1;

export class LoadingManager {
  constructor(onLoad, onProgress, onError) {
    this.onStart = undefined; this.onLoad = onLoad; this.onProgress = onProgress; this.onError = onError;
    this._itemsLoaded = 0; this._itemsTotal = 0;
    this._urlMod = null; this._handlers = [];
  }
  itemStart(url) { this._itemsTotal++; if (this._itemsTotal === 1) this.onStart?.(url, this._itemsLoaded, this._itemsTotal); }
  itemEnd(url) { this._itemsLoaded++; this.onProgress?.(url, this._itemsLoaded, this._itemsTotal); if (this._itemsLoaded === this._itemsTotal) this.onLoad?.(); }
  itemError(url) { this.onError?.(url); }
  resolveURL(url) { return this._urlMod ? this._urlMod(url) : url; }
  setURLModifier(fn) { this._urlMod = fn; return this; }
  addHandler(regex, loader) { this._handlers.push(regex, loader); return this; }
  getHandler(file) { for (let i = 0; i < this._handlers.length; i += 2) if (this._handlers[i].test(file)) return this._handlers[i + 1]; return null; }
}
export const DefaultLoadingManager = new LoadingManager();

export const Cache = {
  enabled: false, files: Object.create(null),
  add(k, f) { if (this.enabled) this.files[k] = f; },
  get(k) { return this.enabled ? this.files[k] : undefined; },
  remove(k) { delete this.files[k]; },
  clear() { this.files = Object.create(null); },
};

export class Source {
  constructor(data = null) {
    this.isSource = true;
    this.uuid = MathUtils.generateUUID();
    this.data = data;
    this.version = 0;
  }
  set needsUpdate(v) { if (v) this.version++; }
}

export class Texture extends EventDispatcher {
  static DEFAULT_MAPPING = UVMapping;
  static DEFAULT_ANISOTROPY = 1;

  constructor(
    image = null, mapping = Texture.DEFAULT_MAPPING,
    wrapS = ClampToEdgeWrapping, wrapT = ClampToEdgeWrapping,
    magFilter = LinearFilter, minFilter = LinearMipmapLinearFilter,
    format = RGBAFormat, type = UnsignedByteType,
    anisotropy = Texture.DEFAULT_ANISOTROPY, colorSpace = NoColorSpace,
  ) {
    super();
    this.isTexture = true;
    this.id = _texId++;
    this.uuid = MathUtils.generateUUID();
    this.name = '';
    this.source = new Source(image);
    this.mipmaps = [];
    this.mapping = mapping;
    this.channel = 0;
    this.wrapS = wrapS;
    this.wrapT = wrapT;
    this.magFilter = magFilter;
    this.minFilter = minFilter;
    this.anisotropy = anisotropy;
    this.format = format;
    this.internalFormat = null;
    this.type = type;
    this.offset = new Vector2(0, 0);
    this.repeat = new Vector2(1, 1);
    this.center = new Vector2(0, 0);
    this.rotation = 0;
    this.matrixAutoUpdate = true;
    this.matrix = new Matrix3();
    this.generateMipmaps = true;
    this.premultiplyAlpha = false;
    this.flipY = true;
    this.unpackAlignment = 4;
    this.colorSpace = colorSpace;
    this.userData = {};
    this.version = 0;
    this.viewDimension = '2d';
    this.isRenderTargetTexture = false;
    this.dynamic = false;
  }
  get image() { return this.source.data; }
  set image(v) { this.source.data = v; }
  get width() { return this.image?.width ?? 0; }
  get height() { return this.image?.height ?? 0; }
  set needsUpdate(v) { if (v) { this.version++; this.source.version++; } }
  updateMatrix() { this.matrix.setUvTransform(this.offset.x, this.offset.y, this.repeat.x, this.repeat.y, this.rotation, this.center.x, this.center.y); }
  clone() { return new this.constructor().copy(this); }
  copy(src) {
    this.name = src.name; this.source = src.source; this.mipmaps = src.mipmaps.slice();
    this.mapping = src.mapping; this.channel = src.channel;
    this.wrapS = src.wrapS; this.wrapT = src.wrapT; this.magFilter = src.magFilter; this.minFilter = src.minFilter;
    this.anisotropy = src.anisotropy; this.format = src.format; this.internalFormat = src.internalFormat; this.type = src.type;
    this.offset.copy(src.offset); this.repeat.copy(src.repeat); this.center.copy(src.center); this.rotation = src.rotation;
    this.matrixAutoUpdate = src.matrixAutoUpdate; this.matrix.copy(src.matrix);
    this.generateMipmaps = src.generateMipmaps; this.premultiplyAlpha = src.premultiplyAlpha;
    this.flipY = src.flipY; this.colorSpace = src.colorSpace; this.viewDimension = src.viewDimension;
    this.dynamic = Boolean(src.dynamic);
    return this;
  }
  dispose() {
    if (this._g4OnDispose) { try { this._g4OnDispose(); } catch {} this._g4OnDispose = null; }
    this.dispatchEvent({ type: 'dispose' });
  }
}

export class DataTexture extends Texture {
  constructor(data = null, width = 1, height = 1, format = RGBAFormat, type = UnsignedByteType, mapping, wrapS, wrapT, magFilter = NearestFilter, minFilter = NearestFilter, anisotropy, colorSpace) {
    super({ data, width, height }, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy, colorSpace);
    this.isDataTexture = true;
    this.generateMipmaps = false;
    this.flipY = false;
    this.unpackAlignment = 1;
  }
}

/** Map Three.js `(format, type, colorSpace)` to a WebGPU 1.0 `GPUTextureFormat` string. */
export function mapThreeTexFormat(format = RGBAFormat, type = UnsignedByteType, colorSpace = NoColorSpace) {
  if (format === RedFormat) {
    if (type === FloatType) return 'r32float';
    if (type === HalfFloatType) return 'r16float';
    return 'r8unorm';
  }
  if (format === RGFormat) {
    if (type === FloatType) return 'rg32float';
    if (type === HalfFloatType) return 'rg16float';
    return 'rg8unorm';
  }
  if (type === FloatType) return 'rgba32float';
  if (type === HalfFloatType) return 'rgba16float';
  return colorSpace === SRGBColorSpace ? 'rgba8unorm-srgb' : 'rgba8unorm';
}

export class DataArrayTexture extends Texture {
  constructor(data = null, width = 1, height = 1, depth = 1) {
    super({ data, width, height, depth }, undefined, ClampToEdgeWrapping, ClampToEdgeWrapping, NearestFilter, NearestFilter);
    this.isDataArrayTexture = true;
    this.viewDimension = '2d-array';
    this.generateMipmaps = false;
    this.flipY = false;
  }
  toGelatinUploadDesc() {
    const img = this.image ?? {};
    return {
      data: img.data,
      width: img.width ?? 1,
      height: img.height ?? 1,
      depthOrArrayLayers: img.depth ?? 1,
      dimension: '2d-array',
      viewDimension: '2d-array',
      format: mapThreeTexFormat(this.format, this.type, this.colorSpace),
      mipmaps: Boolean(this.generateMipmaps),
    };
  }
}

export class Data3DTexture extends Texture {
  constructor(data = null, width = 1, height = 1, depth = 1) {
    super({ data, width, height, depth }, undefined, ClampToEdgeWrapping, ClampToEdgeWrapping, NearestFilter, NearestFilter);
    this.isData3DTexture = true;
    this.viewDimension = '3d';
    this.wrapR = ClampToEdgeWrapping;
    this.generateMipmaps = false;
    this.flipY = false;
  }
  toGelatinUploadDesc() {
    const img = this.image ?? {};
    return {
      data: img.data,
      width: img.width ?? 1,
      height: img.height ?? 1,
      depthOrArrayLayers: img.depth ?? 1,
      dimension: '3d',
      viewDimension: '3d',
      format: mapThreeTexFormat(this.format, this.type, this.colorSpace),
      mipmaps: Boolean(this.generateMipmaps),
    };
  }
}

export class CanvasTexture extends Texture {
  constructor(canvas, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy) {
    super(canvas, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy);
    this.isCanvasTexture = true;
    this.dynamic = true;
    this.needsUpdate = true;
  }
  get width() { return this.image?.width ?? 0; }
  get height() { return this.image?.height ?? 0; }
  toGelatinExternalDesc() {
    return {
      source: this.image,
      dynamic: true,
      isCanvasTexture: true,
      width: this.width,
      height: this.height,
      flipY: Boolean(this.flipY),
      autoUpdate: false,
    };
  }
}

export class CubeTexture extends Texture {
  constructor(images = [], mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy, colorSpace) {
    super(images, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy, colorSpace);
    this.isCubeTexture = true;
    this.viewDimension = 'cube';
    this.flipY = false;
  }
  get images() { return this.image; }
  set images(v) { this.image = v; }
}

export class CompressedTexture extends Texture {
  constructor(mipmaps = [], width = 0, height = 0, format, type, mapping, wrapS, wrapT, magFilter, minFilter, anisotropy, colorSpace) {
    super({ width, height }, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy, colorSpace);
    this.isCompressedTexture = true;
    this.mipmaps = mipmaps;
    this.flipY = false;
    this.generateMipmaps = false;
  }
}

export class DepthTexture extends Texture {
  constructor(width = 1, height = 1, type = UnsignedIntType, mapping, wrapS, wrapT, magFilter = NearestFilter, minFilter = NearestFilter, anisotropy, format = DepthFormat) {
    super({ width, height }, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy);
    this.isDepthTexture = true;
    this.compareFunction = null;
    this.flipY = false;
    this.generateMipmaps = false;
  }
}

/**
 * Wraps a raw WebGPU `GPUTexture` (e.g. from `gputex/three` or custom WGSL KTX2 decode) directly
 * into Gelatin's `isGpuTexRef()` texture pipeline with zero CPU copy!
 */
export class ExternalTexture extends Texture {
  constructor(sourceTexture = null) {
    super(sourceTexture, undefined, RepeatWrapping, RepeatWrapping, LinearFilter, LinearMipmapLinearFilter);
    this.isExternalTexture = true;
    this.sourceTexture = sourceTexture;
    this.generateMipmaps = false;
    this.flipY = false;
  }
  get width() { return this.sourceTexture?.width ?? 0; }
  get height() { return this.sourceTexture?.height ?? 0; }
}

export class VideoTexture extends Texture {
  constructor(video, mapping, wrapS, wrapT, magFilter = LinearFilter, minFilter = LinearFilter, format, type, anisotropy) {
    super(video, mapping, wrapS, wrapT, magFilter, minFilter, format, type, anisotropy);
    this.isVideoTexture = true;
    this.dynamic = true;
    this.generateMipmaps = false;
    this.needsUpdate = true;
  }
  get width() {
    const v = this.image;
    return v?.videoWidth ?? v?.displayWidth ?? v?.codedWidth ?? v?.width ?? 0;
  }
  get height() {
    const v = this.image;
    return v?.videoHeight ?? v?.displayHeight ?? v?.codedHeight ?? v?.height ?? 0;
  }
  update() {
    const v = this.image;
    if (!v || v.readyState === undefined || v.readyState >= (v.HAVE_CURRENT_DATA ?? 2)) {
      this.needsUpdate = true;
    }
  }
  toGelatinExternalDesc() {
    return {
      source: this.image,
      dynamic: true,
      isVideoTexture: true,
      dimension: 'external',
      width: this.width,
      height: this.height,
      flipY: Boolean(this.flipY),
      autoUpdate: true,
    };
  }
}

export class FramebufferTexture extends Texture {
  constructor(width, height) {
    super({ width, height }, undefined, ClampToEdgeWrapping, ClampToEdgeWrapping, NearestFilter, NearestFilter);
    this.isFramebufferTexture = true;
    this.generateMipmaps = false;
  }
}

export class Loader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.crossOrigin = 'anonymous';
    this.withCredentials = false;
    this.path = '';
    this.resourcePath = '';
    this.requestHeader = {};
  }
  load() {}
  loadAsync(url, onProgress) {
    return new Promise((resolve, reject) => {
      this.load(url, resolve, onProgress, reject);
    });
  }
  parse() {}
  setCrossOrigin(crossOrigin) { this.crossOrigin = crossOrigin; return this; }
  setWithCredentials(value) { this.withCredentials = Boolean(value); return this; }
  setPath(path) { this.path = path; return this; }
  setResourcePath(resourcePath) { this.resourcePath = resourcePath; return this; }
  setRequestHeader(requestHeader) { this.requestHeader = requestHeader ?? {}; return this; }
}
Loader.DEFAULT_MATERIAL_NAME = '__DEFAULT';

export class ImageLoader extends Loader {
  constructor(manager = DefaultLoadingManager) {
    super(manager);
  }
  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    this.manager.itemStart(full);
    if (typeof Image !== 'undefined') {
      const img = new Image();
      img.crossOrigin = this.crossOrigin;
      img.onload = () => { onLoad?.(img); this.manager.itemEnd(full); };
      img.onerror = (e) => { onError?.(e); this.manager.itemError(full); this.manager.itemEnd(full); };
      img.src = full;
      return img;
    }
    const stub = { src: full, width: 1, height: 1, naturalWidth: 1, naturalHeight: 1, complete: true };
    queueMicrotask(() => { onLoad?.(stub); this.manager.itemEnd(full); });
    return stub;
  }
}

export class TextureLoader extends Loader {
  constructor(manager = DefaultLoadingManager) { super(manager); }
  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    const tex = new Texture({ url: full });
    tex.userData.url = full;
    this.manager.itemStart(full);
    if (typeof Image !== 'undefined') {
      const img = new Image();
      img.crossOrigin = this.crossOrigin;
      img.onload = () => { tex.image = img; tex.needsUpdate = true; onLoad?.(tex); this.manager.itemEnd(full); };
      img.onerror = (e) => { onError?.(e); this.manager.itemError(full); this.manager.itemEnd(full); };
      img.src = full;
    } else {
      queueMicrotask(() => { onLoad?.(tex); this.manager.itemEnd(full); });
    }
    return tex;
  }
}

export class CubeTextureLoader extends Loader {
  constructor(manager = DefaultLoadingManager) { super(manager); }
  load(urls, onLoad) {
    const tex = new CubeTexture(urls.map((u) => ({ url: this.path + u })));
    queueMicrotask(() => onLoad?.(tex));
    return tex;
  }
}
