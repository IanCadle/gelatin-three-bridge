// Real Three.js r187 DRACOLoader supporting both GLTFLoader (`KHR_draco_mesh_compression`) and standalone `.drc` files.
import { BufferAttribute, BufferGeometry, Uint32BufferAttribute } from '../../geometry.mjs';
import { DefaultLoadingManager, Loader } from '../../textures.mjs';

const _moduleCache = new Map();

async function loadDracoModule(decoderPath, decoderConfig = {}) {
  const base = decoderPath && !decoderPath.endsWith('/') ? `${decoderPath}/` : (decoderPath || '');
  const useJs = decoderConfig.type === 'js' || typeof WebAssembly !== 'object';
  const cacheKey = `${base}|${useJs ? 'js' : 'wasm'}`;
  if (_moduleCache.has(cacheKey)) return _moduleCache.get(cacheKey);

  const promise = (async () => {
    const jsFile = useJs ? 'draco_decoder.js' : 'draco_wasm_wrapper.js';
    const [jsResp, wasmResp] = await Promise.all([
      fetch(`${base}${jsFile}`),
      useJs ? Promise.resolve(null) : fetch(`${base}draco_decoder.wasm`),
    ]);
    if (!jsResp.ok) throw new Error(`DRACOLoader: HTTP ${jsResp.status} fetching ${base}${jsFile}`);
    const jsText = await jsResp.text();
    const wasmBinary = wasmResp && wasmResp.ok ? await wasmResp.arrayBuffer() : undefined;

    const factory = new Function(`${jsText}\nreturn typeof DracoDecoderModule !== 'undefined' ? DracoDecoderModule : null;`)();
    if (typeof factory !== 'function') {
      throw new Error(`DRACOLoader: DracoDecoderModule not found in ${base}${jsFile}`);
    }
    return await new Promise((resolve, reject) => {
      try {
        const opts = {
          ...(wasmBinary ? { wasmBinary } : {}),
          onModuleLoaded(mod) {
            resolve(mod);
          },
        };
        const ret = factory(opts);
        if (ret && typeof ret.then === 'function') {
          ret.then(resolve, reject);
        } else if (ret && typeof ret.Decoder === 'function') {
          resolve(ret);
        }
      } catch (err) {
        reject(err);
      }
    });
  })();

  _moduleCache.set(cacheKey, promise);
  return promise;
}

function decodeDracoBufferWithModule(draco, bytes, attrMap = null) {
  const decoder = new draco.Decoder();
  const buffer = new draco.DecoderBuffer();
  const u8 = bytes instanceof Uint8Array
    ? bytes
    : new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength ?? bytes.length);
  buffer.Init(new Int8Array(u8.buffer, u8.byteOffset, u8.byteLength), u8.byteLength);

  let dracoGeometry = null;
  try {
    const geomType = decoder.GetEncodedGeometryType(buffer);
    let status;
    if (geomType === draco.TRIANGULAR_MESH) {
      dracoGeometry = new draco.Mesh();
      status = decoder.DecodeBufferToMesh(buffer, dracoGeometry);
    } else if (geomType === draco.POINT_CLOUD) {
      dracoGeometry = new draco.PointCloud();
      status = decoder.DecodeBufferToPointCloud(buffer, dracoGeometry);
    } else {
      throw new Error('DRACOLoader: unknown Draco geometry type');
    }
    if (!status.ok() || dracoGeometry.ptr === 0) {
      throw new Error(`DRACOLoader: decode failed (${status.error_msg()})`);
    }

    const numPoints = dracoGeometry.num_points();
    const attributes = {};

    const readAttribute = (attr, gltfName) => {
      if (!attr || attr.ptr === 0) return null;
      const numComponents = attr.num_components();
      const numValues = numPoints * numComponents;
      if (gltfName === 'JOINTS_0' || gltfName === 'JOINTS_1') {
        const da = new draco.DracoUInt16Array();
        try {
          decoder.GetAttributeUInt16ForAllPoints(dracoGeometry, attr, da);
          const out = new Uint16Array(numValues);
          for (let i = 0; i < numValues; i++) out[i] = da.GetValue(i);
          return { array: out, itemSize: numComponents };
        } finally {
          draco.destroy(da);
        }
      }
      const da = new draco.DracoFloat32Array();
      try {
        decoder.GetAttributeFloatForAllPoints(dracoGeometry, attr, da);
        const out = new Float32Array(numValues);
        for (let i = 0; i < numValues; i++) out[i] = da.GetValue(i);
        return { array: out, itemSize: numComponents };
      } finally {
        draco.destroy(da);
      }
    };

    if (attrMap && typeof attrMap === 'object') {
      for (const [name, uniqueId] of Object.entries(attrMap)) {
        const attr = decoder.GetAttributeByUniqueId(dracoGeometry, uniqueId);
        const decoded = readAttribute(attr, name);
        if (decoded) attributes[name] = decoded.array;
      }
    } else {
      const defaults = [
        ['POSITION', draco.POSITION],
        ['NORMAL', draco.NORMAL],
        ['TEXCOORD_0', draco.TEX_COORD],
        ['COLOR_0', draco.COLOR],
      ];
      for (const [name, typeId] of defaults) {
        const id = decoder.GetAttributeId(dracoGeometry, typeId);
        if (id >= 0) {
          const attr = decoder.GetAttribute(dracoGeometry, id);
          const decoded = readAttribute(attr, name);
          if (decoded) attributes[name] = decoded.array;
        }
      }
    }

    let indices = null;
    if (geomType === draco.TRIANGULAR_MESH) {
      const numFaces = dracoGeometry.num_faces();
      const numIndices = numFaces * 3;
      const ia = new draco.DracoInt32Array();
      indices = new Uint32Array(numIndices);
      try {
        for (let i = 0; i < numFaces; i++) {
          decoder.GetFaceFromMesh(dracoGeometry, i, ia);
          const base = i * 3;
          indices[base] = ia.GetValue(0);
          indices[base + 1] = ia.GetValue(1);
          indices[base + 2] = ia.GetValue(2);
        }
      } finally {
        draco.destroy(ia);
      }
    }

    return { attributes, indices };
  } finally {
    if (dracoGeometry) draco.destroy(dracoGeometry);
    draco.destroy(decoder);
    draco.destroy(buffer);
  }
}

export class DRACOLoader extends Loader {
  constructor(manager = DefaultLoadingManager) {
    super(manager);
    this.decoderPath = '';
    this.decoderConfig = {};
    this.workerLimit = 4;
    this._customDecoder = null;
  }

  static releaseDecoderModule() {
    _moduleCache.clear();
  }

  setDecoderPath(path) { this.decoderPath = path ?? ''; return this; }
  setDecoderConfig(config) { this.decoderConfig = { ...config }; return this; }
  setWorkerLimit(n) { this.workerLimit = Math.max(1, n | 0); return this; }
  setDecoder(fn) { this._customDecoder = fn; return this; }

  preload() {
    if (typeof fetch === 'function' && this.decoderPath) {
      loadDracoModule(this.decoderPath, this.decoderConfig).catch(() => {});
    }
    return this;
  }

  async decode(bytes, ext, prim, json) {
    if (typeof this._customDecoder === 'function') {
      return this._customDecoder(bytes, ext, prim, json);
    }
    if (typeof fetch !== 'function') return null;
    const draco = await loadDracoModule(this.decoderPath, this.decoderConfig);
    return decodeDracoBufferWithModule(draco, bytes, ext?.attributes ?? null);
  }

  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    this.manager.itemStart(full);
    fetch(full)
      .then((res) => {
        if (!res.ok) throw new Error(`DRACOLoader: HTTP ${res.status} for ${full}`);
        return res.arrayBuffer();
      })
      .then((buf) => this.decode(new Uint8Array(buf)))
      .then((res) => {
        const geom = new BufferGeometry();
        if (res?.attributes?.POSITION) geom.setAttribute('position', new BufferAttribute(res.attributes.POSITION, 3));
        if (res?.attributes?.NORMAL) geom.setAttribute('normal', new BufferAttribute(res.attributes.NORMAL, 3));
        if (res?.attributes?.TEXCOORD_0) geom.setAttribute('uv', new BufferAttribute(res.attributes.TEXCOORD_0, 2));
        if (res?.attributes?.COLOR_0) geom.setAttribute('color', new BufferAttribute(res.attributes.COLOR_0, 3));
        if (res?.indices) geom.setIndex(new Uint32BufferAttribute(res.indices, 1));
        if (!geom.attributes.normal && geom.attributes.position) geom.computeVertexNormals();
        geom.computeBoundingBox();
        geom.computeBoundingSphere();
        onLoad?.(geom);
        this.manager.itemEnd(full);
      })
      .catch((err) => {
        onError?.(err);
        this.manager.itemError(full);
        this.manager.itemEnd(full);
      });
  }

  dispose() { return this; }
}
