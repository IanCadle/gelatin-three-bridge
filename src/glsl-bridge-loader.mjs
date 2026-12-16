// Bundler-safe ESM loader & zero-allocation UBO / SSBO vertex-pulling packers
// for `crates/gelatin-glsl-bridge` (Rust/WASM Naga GLSL 100/300 -> WebGPU 1.0 WGSL compiler).
import {
  injectMissingColorSpaceHelpers,
  preprocessGlslForNaga,
  specializeSamplerParamFunctions,
} from './glsl-preprocess.mjs';

export {
  injectMissingColorSpaceHelpers,
  preprocessGlslForNaga,
  specializeSamplerParamFunctions,
};

const WASM_URL = new URL('../dist/gelatin_glsl_bridge.wasm', import.meta.url);
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export const GLSL_BRIDGE_CACHE_VERSION = 'g4-wgsl-v2';
const STORAGE_PREFIX = `${GLSL_BRIDGE_CACHE_VERSION}:`;
const STORAGE_INDEX_KEY = `${GLSL_BRIDGE_CACHE_VERSION}:__index__`;
const MAX_MEM_CACHE_ENTRIES = 256;
const MAX_STORAGE_CACHE_ENTRIES = 64;
const MAX_STORAGE_ENTRY_CHARS = 131072; // 128 KB per cached compiled shader

let _bridgePromise = null;
let _bridgeInstance = null;

const _memCache = new Map();
const _inFlightCompiles = new Map();
const _cacheStats = {
  memHits: 0,
  storageHits: 0,
  dedupHits: 0,
  misses: 0,
};

function getPersistentStorage() {
  if (typeof globalThis === 'undefined') return null;
  for (const name of ['localStorage', 'sessionStorage']) {
    try {
      const store = globalThis[name];
      if (store && typeof store.getItem === 'function' && typeof store.setItem === 'function') {
        return store;
      }
    } catch {
      /* storage blocked (e.g. opaque origin or private mode) */
    }
  }
  return null;
}

function hashState() {
  return { h1: 0x811c9dc5, h2: 0x9e3779b9, len: 0 };
}

function hashFeedStr(st, str) {
  let h1 = st.h1;
  let h2 = st.h2;
  let len = st.len;
  const n = str.length;
  for (let i = 0; i < n; i++) {
    const c = str.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= (c + (((len + i) & 255) << 1)) & 0xffff;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  // Field separator sentinel
  h1 ^= 0x1f;
  h1 = Math.imul(h1, 0x01000193) >>> 0;
  h2 ^= 0x1f;
  h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  st.h1 = h1;
  st.h2 = h2;
  st.len = len + n + 1;
}

function hashFinish(st) {
  let h1 = st.h1 ^ (st.h1 >>> 16);
  h1 = Math.imul(h1, 0x85ebca6b) >>> 0;
  let h2 = st.h2 ^ (st.h2 >>> 13);
  h2 = Math.imul(h2, 0xc2b2ae35) >>> 0;
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}_${st.len.toString(36)}`;
}

const INCLUDE_RE = /#include\s+<([^>\s]+)>/g;

/**
 * Transitively retain only the `#include <chunk>` entries actually referenced by `vertexGlsl` or `fragmentGlsl`.
 * Eliminates serializing ~26 KB of unused `ShaderChunk` entries into JSON / WASM on every compile!
 */
function collectUsedChunkNames(vertexGlsl, fragmentGlsl, chunks) {
  if (!chunks || typeof chunks !== 'object') return null;
  const queue = [];
  const seen = new Set();
  const scan = (src) => {
    if (!src || typeof src !== 'string' || src.indexOf('#include') === -1) return;
    INCLUDE_RE.lastIndex = 0;
    let m;
    while ((m = INCLUDE_RE.exec(src)) !== null) {
      const name = m[1];
      if (!seen.has(name) && Object.hasOwn(chunks, name)) {
        seen.add(name);
        queue.push(name);
      }
    }
  };
  scan(vertexGlsl);
  scan(fragmentGlsl);
  let qi = 0;
  while (qi < queue.length) {
    scan(chunks[queue[qi++]]);
  }
  if (queue.length > 1) queue.sort();
  return queue;
}

function canonicalizeObject(obj) {
  if (!obj || typeof obj !== 'object') return obj;
  if (Array.isArray(obj)) return obj;
  const keys = Object.keys(obj);
  if (keys.length <= 1) return obj;
  keys.sort();
  const out = {};
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    out[k] = obj[k];
  }
  return out;
}

/**
 * Compute a deterministic versioned 64-bit content hash key without allocating full JSON on cache hits,
 * plus a lazy `toJson()` builder that serializes only the transitively referenced `#include` chunks on misses.
 */
function prepareCompileRequest(request) {
  if (typeof request === 'string') {
    const st = hashState();
    hashFeedStr(st, 'raw');
    hashFeedStr(st, request);
    return {
      cacheKey: `${STORAGE_PREFIX}${hashFinish(st)}`,
      toJson: () => request,
    };
  }
  const vertexGlsl = preprocessGlslForNaga(request?.vertexGlsl ?? '', request?.chunks);
  const fragmentGlsl = preprocessGlslForNaga(request?.fragmentGlsl ?? '', request?.chunks);
  const usedChunkNames = request?.chunks ? collectUsedChunkNames(vertexGlsl, fragmentGlsl, request.chunks) : null;
  const st = hashState();
  hashFeedStr(st, vertexGlsl);
  hashFeedStr(st, fragmentGlsl);
  hashFeedStr(st, String(request?.glslVersion ?? '100'));
  hashFeedStr(st, request?.reversedZ ? '1' : '0');
  hashFeedStr(st, String(request?.remapVertexDepth ?? ''));
  hashFeedStr(st, request?.isRawShaderMaterial ? '1' : '0');
  hashFeedStr(st, request?.includeDebugGlsl ? '1' : '0');

  if (request?.defines && typeof request.defines === 'object') {
    const dKeys = Object.keys(request.defines);
    if (dKeys.length > 1) dKeys.sort();
    for (let i = 0; i < dKeys.length; i++) {
      const k = dKeys[i];
      hashFeedStr(st, k);
      hashFeedStr(st, String(request.defines[k]));
    }
  }
  hashFeedStr(st, '|c|');
  if (usedChunkNames && usedChunkNames.length > 0) {
    for (let i = 0; i < usedChunkNames.length; i++) {
      const k = usedChunkNames[i];
      hashFeedStr(st, k);
      hashFeedStr(st, String(request.chunks[k] ?? ''));
    }
  }
  hashFeedStr(st, '|a|');
  if (request?.customAttributes?.length) {
    for (let i = 0; i < request.customAttributes.length; i++) {
      const a = request.customAttributes[i];
      hashFeedStr(st, `${a.name}:${a.glslType}`);
    }
  }
  hashFeedStr(st, '|i|');
  if (request?.instancedAttributes?.length) {
    for (let i = 0; i < request.instancedAttributes.length; i++) {
      const a = request.instancedAttributes[i];
      hashFeedStr(st, `${a.name}:${a.glslType}:${a.divisor ?? 1}`);
    }
  }
  hashFeedStr(st, '|n|');
  if (request?.nonFilteringTextures?.length) {
    const nf = request.nonFilteringTextures.length > 1
      ? [...request.nonFilteringTextures].sort()
      : request.nonFilteringTextures;
    for (let i = 0; i < nf.length; i++) hashFeedStr(st, String(nf[i]));
  }

  const cacheKey = `${STORAGE_PREFIX}${hashFinish(st)}`;
  let _cachedJson = null;
  const toJson = () => {
    if (_cachedJson !== null) return _cachedJson;
    let prunedChunks;
    if (usedChunkNames && usedChunkNames.length > 0) {
      prunedChunks = {};
      for (let i = 0; i < usedChunkNames.length; i++) {
        const k = usedChunkNames[i];
        prunedChunks[k] = request.chunks[k];
      }
    }
    const canonical = {
      vertexGlsl,
      fragmentGlsl,
      ...(request?.glslVersion !== undefined ? { glslVersion: request.glslVersion } : {}),
      ...(request?.defines ? { defines: canonicalizeObject(request.defines) } : {}),
      ...(prunedChunks ? { chunks: prunedChunks } : {}),
      ...(request?.customAttributes?.length ? { customAttributes: request.customAttributes } : {}),
      ...(request?.instancedAttributes?.length ? { instancedAttributes: request.instancedAttributes } : {}),
      ...(request?.reversedZ !== undefined ? { reversedZ: Boolean(request.reversedZ) } : {}),
      ...(request?.remapVertexDepth !== undefined ? { remapVertexDepth: request.remapVertexDepth } : {}),
      ...(request?.isRawShaderMaterial ? { isRawShaderMaterial: true } : {}),
      ...(request?.nonFilteringTextures?.length ? { nonFilteringTextures: [...request.nonFilteringTextures].sort() } : {}),
      ...(request?.includeDebugGlsl ? { includeDebugGlsl: true } : {}),
    };
    _cachedJson = JSON.stringify(canonical);
    return _cachedJson;
  };
  return { cacheKey, toJson };
}

function memCacheSet(key, val) {
  if (_memCache.has(key)) _memCache.delete(key);
  _memCache.set(key, val);
  if (_memCache.size > MAX_MEM_CACHE_ENTRIES) {
    const oldest = _memCache.keys().next().value;
    if (oldest !== undefined) _memCache.delete(oldest);
  }
}

function readStorageCache(key) {
  const store = getPersistentStorage();
  if (!store) return null;
  try {
    const raw = store.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed && parsed.ok === true && typeof parsed.vertexWgsl === 'string' && typeof parsed.fragmentWgsl === 'string') {
      return parsed;
    }
  } catch {
    /* ignore malformed or inaccessible storage entry */
  }
  return null;
}

function writeStorageCache(key, res) {
  if (!res || res.ok !== true) return;
  const store = getPersistentStorage();
  if (!store) return;
  try {
    const payload = JSON.stringify(res);
    if (payload.length > MAX_STORAGE_ENTRY_CHARS) return;

    let idx = [];
    try {
      const rawIdx = store.getItem(STORAGE_INDEX_KEY);
      if (rawIdx) {
        const parsed = JSON.parse(rawIdx);
        if (Array.isArray(parsed)) idx = parsed;
      }
    } catch {
      idx = [];
    }

    const pos = idx.indexOf(key);
    if (pos !== -1) idx.splice(pos, 1);
    idx.push(key);
    while (idx.length > MAX_STORAGE_CACHE_ENTRIES) {
      const evictKey = idx.shift();
      try { store.removeItem(evictKey); } catch { /* ignore storage removal errors */ }
    }

    try {
      store.setItem(key, payload);
      store.setItem(STORAGE_INDEX_KEY, JSON.stringify(idx));
    } catch {
      // QuotaExceededError: evict half the oldest cached shaders and retry once
      const dropCount = Math.max(1, idx.length >> 1);
      for (let i = 0; i < dropCount && idx.length > 1; i++) {
        const evictKey = idx.shift();
        try { store.removeItem(evictKey); } catch { /* ignore */ }
      }
      try {
        store.setItem(key, payload);
        store.setItem(STORAGE_INDEX_KEY, JSON.stringify(idx));
      } catch {
        /* persistent storage full or unavailable; in-memory cache still holds result */
      }
    }
  } catch {
    /* persistent storage unavailable */
  }
}

function lookupCachedCompile(cacheKey, allowStorage = true) {
  const mem = _memCache.get(cacheKey);
  if (mem) {
    _cacheStats.memHits++;
    return mem;
  }
  if (allowStorage) {
    const persisted = readStorageCache(cacheKey);
    if (persisted) {
      memCacheSet(cacheKey, persisted);
      _cacheStats.storageHits++;
      return persisted;
    }
  }
  return null;
}

/** Return GLSL->WGSL cache telemetry counters. */
export function getGlslBridgeCacheStats() {
  let storageEntries = 0;
  const store = getPersistentStorage();
  if (store) {
    try {
      const rawIdx = store.getItem(STORAGE_INDEX_KEY);
      if (rawIdx) {
        const parsed = JSON.parse(rawIdx);
        if (Array.isArray(parsed)) storageEntries = parsed.length;
      }
    } catch {
      storageEntries = 0;
    }
  }
  return {
    ..._cacheStats,
    memSize: _memCache.size,
    storageEntries,
  };
}

/** Clear in-memory (and optional persistent storage) compiled WGSL cache entries and reset stats. */
export function clearGlslBridgeCache({ storage = true } = {}) {
  _memCache.clear();
  _inFlightCompiles.clear();
  _cacheStats.memHits = 0;
  _cacheStats.storageHits = 0;
  _cacheStats.dedupHits = 0;
  _cacheStats.misses = 0;
  if (storage) {
    const store = getPersistentStorage();
    if (store) {
      try {
        const rawIdx = store.getItem(STORAGE_INDEX_KEY);
        if (rawIdx) {
          const parsed = JSON.parse(rawIdx);
          if (Array.isArray(parsed)) {
            for (const k of parsed) {
              try { store.removeItem(k); } catch { /* ignore */ }
            }
          }
        }
        store.removeItem(STORAGE_INDEX_KEY);
      } catch {
        /* ignore storage clear errors */
      }
    }
  }
}

async function fetchWasmBytes(customUrl) {
  const url = customUrl ?? WASM_URL;
  if (typeof process !== 'undefined' && process.versions?.node && url.protocol === 'file:') {
    const fsMod = 'node:fs/promises';
    const urlMod = 'node:url';
    const fs = await import(/* @vite-ignore */ fsMod);
    const { fileURLToPath } = await import(/* @vite-ignore */ urlMod);
    return await fs.readFile(fileURLToPath(url));
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`[gelatin-glsl-bridge] Failed to fetch WASM (${resp.status}): ${url}`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

async function instantiateBridgeWasm(opts) {
  if (opts.wasmBytes) {
    const bytes = opts.wasmBytes instanceof Uint8Array ? opts.wasmBytes : new Uint8Array(opts.wasmBytes);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return instance;
  }
  const url = opts.wasmUrl ?? WASM_URL;
  const isNodeFile = typeof process !== 'undefined' && process.versions?.node && url.protocol === 'file:';
  if (!isNodeFile && typeof WebAssembly.instantiateStreaming === 'function' && typeof fetch === 'function') {
    try {
      const { instance } = await WebAssembly.instantiateStreaming(fetch(url), {});
      return instance;
    } catch {
      /* fall back to arrayBuffer() when MIME type is not application/wasm */
    }
  }
  const bytes = await fetchWasmBytes(url);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return instance;
}

function invokeCompileJsonSync(exports, jsonIn) {
  const inBytes = textEncoder.encode(jsonIn);
  const inPtr = exports.alloc(inBytes.length);
  try {
    new Uint8Array(exports.memory.buffer, inPtr, inBytes.length).set(inBytes);
    const outLen = exports.compile_glsl_bridge(inPtr, inBytes.length);
    const outPtr = exports.result_ptr();
    const outBytes = new Uint8Array(exports.memory.buffer, outPtr, outLen);
    // Copy slice out of WASM linear memory before decoding
    const jsonOut = textDecoder.decode(outBytes.slice());
    return JSON.parse(jsonOut);
  } finally {
    exports.dealloc(inPtr, inBytes.length);
  }
}

function compileWithCacheSync(exports, request, opts = {}) {
  const useCache = opts.cache !== false && opts.noCache !== true;
  const allowStorage = useCache && opts.persistCache !== false;
  const { cacheKey, toJson } = prepareCompileRequest(request);
  if (useCache) {
    const hit = lookupCachedCompile(cacheKey, allowStorage);
    if (hit) return hit;
  }
  _cacheStats.misses++;
  const res = invokeCompileJsonSync(exports, toJson());
  if (useCache && res?.ok === true) {
    memCacheSet(cacheKey, res);
    if (allowStorage) writeStorageCache(cacheKey, res);
  }
  return res;
}

function invokeValidateWgslSync(exports, wgsl) {
  const inBytes = textEncoder.encode(String(wgsl ?? ''));
  const inPtr = exports.alloc(inBytes.length);
  try {
    new Uint8Array(exports.memory.buffer, inPtr, inBytes.length).set(inBytes);
    const outLen = exports.validate_wgsl_bridge(inPtr, inBytes.length);
    const outPtr = exports.result_ptr();
    const outBytes = new Uint8Array(exports.memory.buffer, outPtr, outLen);
    return JSON.parse(textDecoder.decode(outBytes.slice()));
  } finally {
    exports.dealloc(inPtr, inBytes.length);
  }
}

/**
 * Load and instantiate `dist/gelatin_glsl_bridge.wasm` (singleton, cached, streaming in browsers).
 * @param {{ wasmBytes?: Uint8Array | ArrayBuffer, wasmUrl?: URL }} [opts]
 */
export async function loadGlslBridge(opts = {}) {
  const isDefault = !opts.wasmBytes && !opts.wasmUrl;
  if (_bridgeInstance && isDefault) {
    return _bridgeInstance;
  }
  if (_bridgePromise && isDefault) {
    return _bridgePromise;
  }
  const p = (async () => {
    const instance = await instantiateBridgeWasm(opts);
    const exports = instance.exports;
    const api = {
      exports,
      memory: exports.memory,
      compileGlslToWgsl(request, compileOpts) {
        return compileWithCacheSync(exports, request, isDefault ? compileOpts : { cache: false, ...compileOpts });
      },
      validateWgsl(wgsl) {
        return invokeValidateWgslSync(exports, wgsl);
      },
    };
    if (isDefault) {
      _bridgeInstance = api;
    }
    return api;
  })();
  if (isDefault) {
    _bridgePromise = p;
    p.catch(() => {
      if (_bridgePromise === p) _bridgePromise = null;
    });
  }
  return p;
}

/**
 * Validate any WGSL module against WebGPU 1.0 default capabilities via real `naga 31.0.1` WASM.
 */
export async function validateWgsl(wgsl, opts) {
  const bridge = await loadGlslBridge(opts);
  return bridge.validateWgsl(wgsl);
}

export function validateWgslSync(wgsl) {
  if (!_bridgeInstance) {
    throw new Error('[gelatin-glsl-bridge] WASM not loaded yet; await loadGlslBridge() first.');
  }
  return _bridgeInstance.validateWgsl(wgsl);
}

/**
 * Compile GLSL 100 / 300 es vertex & fragment shaders into validated WebGPU 1.0 WGSL
 * with std140 UBO layout, separated texture/sampler bindings, SSBO vertex-pulling manifest,
 * and 2-tier content-hashed WGSL caching (in-memory + browser localStorage/sessionStorage).
 */
export async function compileGlslToWgsl(request, opts = {}) {
  const isDefault = !opts?.wasmBytes && !opts?.wasmUrl;
  const useCache = isDefault && opts?.cache !== false && opts?.noCache !== true;
  const allowStorage = useCache && opts?.persistCache !== false;
  if (useCache) {
    const { cacheKey, toJson } = prepareCompileRequest(request);
    const hit = lookupCachedCompile(cacheKey, allowStorage);
    if (hit) return hit;

    const inflight = _inFlightCompiles.get(cacheKey);
    if (inflight) {
      _cacheStats.dedupHits++;
      return inflight;
    }

    const p = (async () => {
      const bridge = await loadGlslBridge();
      // Re-check cache in case a synchronous compile finished while awaiting WASM load
      const hitAfterLoad = lookupCachedCompile(cacheKey, false);
      if (hitAfterLoad) return hitAfterLoad;
      _cacheStats.misses++;
      const res = invokeCompileJsonSync(bridge.exports, toJson());
      if (res?.ok === true) {
        memCacheSet(cacheKey, res);
        if (allowStorage) writeStorageCache(cacheKey, res);
      }
      return res;
    })();
    _inFlightCompiles.set(cacheKey, p);
    p.finally(() => {
      if (_inFlightCompiles.get(cacheKey) === p) _inFlightCompiles.delete(cacheKey);
    });
    return p;
  }

  const bridge = await loadGlslBridge(opts);
  return bridge.compileGlslToWgsl(request, { cache: false });
}

/**
 * Synchronous GLSL->WGSL compile: checks content-hashed in-memory & browser persistent WGSL cache
 * first (returning instantly even before WASM finishes loading!), otherwise compiles synchronously if WASM is ready.
 */
export function tryCompileGlslToWgslSync(request, opts = {}) {
  const useCache = opts?.cache !== false && opts?.noCache !== true;
  const allowStorage = useCache && opts?.persistCache !== false;
  if (useCache) {
    const { cacheKey, toJson } = prepareCompileRequest(request);
    const hit = lookupCachedCompile(cacheKey, allowStorage);
    if (hit) return hit;
    if (!_bridgeInstance) return null;
    _cacheStats.misses++;
    const res = invokeCompileJsonSync(_bridgeInstance.exports, toJson());
    if (res?.ok === true) {
      memCacheSet(cacheKey, res);
      if (allowStorage) writeStorageCache(cacheKey, res);
    }
    return res;
  }
  return _bridgeInstance ? _bridgeInstance.compileGlslToWgsl(request, opts) : null;
}

/**
 * Synchronous variant — returns immediately from cache when warm, otherwise requires `await loadGlslBridge()`.
 */
export function compileGlslToWgslSync(request, opts = {}) {
  const useCache = opts?.cache !== false && opts?.noCache !== true;
  if (useCache) {
    const cached = tryCompileGlslToWgslSync(request, opts);
    if (cached) return cached;
  }
  if (!_bridgeInstance) {
    throw new Error('[gelatin-glsl-bridge] WASM not loaded yet; await loadGlslBridge() first.');
  }
  return _bridgeInstance.compileGlslToWgsl(request, opts);
}

// ============================================================================
// O(1) std140 UBO Packer (Supports live JS getters `{ get value() { ... } }`)
// ============================================================================

function unwrapUniformValue(entry) {
  if (entry == null) return undefined;
  // Three.js uniform wrapper `{ value: ... }` or `{ get value() { ... } }`
  if (typeof entry === 'object' && 'value' in entry) {
    return entry.value;
  }
  return entry;
}

function writeSingleUniformValue(glslType, val, dv, f32, u32, i32, byteOffset, isBool) {
  const fOff = byteOffset >>> 2;
  if (val == null) return;

  if (isBool || glslType === 'bool') {
    u32[fOff] = val ? 1 : 0;
    return;
  }
  switch (glslType) {
    case 'float':
      f32[fOff] = Number(val) || 0;
      return;
    case 'int':
      i32[fOff] = val | 0;
      return;
    case 'uint':
      u32[fOff] = val >>> 0;
      return;
    case 'vec2':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        f32[fOff] = val[0] ?? 0;
        f32[fOff + 1] = val[1] ?? 0;
      } else {
        f32[fOff] = val.x ?? val.r ?? 0;
        f32[fOff + 1] = val.y ?? val.g ?? 0;
      }
      return;
    case 'ivec2':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        i32[fOff] = val[0] | 0;
        i32[fOff + 1] = val[1] | 0;
      } else {
        i32[fOff] = (val.x ?? 0) | 0;
        i32[fOff + 1] = (val.y ?? 0) | 0;
      }
      return;
    case 'uvec2':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        u32[fOff] = val[0] >>> 0;
        u32[fOff + 1] = val[1] >>> 0;
      } else {
        u32[fOff] = (val.x ?? 0) >>> 0;
        u32[fOff + 1] = (val.y ?? 0) >>> 0;
      }
      return;
    case 'vec3':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        f32[fOff] = val[0] ?? 0;
        f32[fOff + 1] = val[1] ?? 0;
        f32[fOff + 2] = val[2] ?? 0;
      } else {
        f32[fOff] = val.x ?? val.r ?? 0;
        f32[fOff + 1] = val.y ?? val.g ?? 0;
        f32[fOff + 2] = val.z ?? val.b ?? 0;
      }
      return;
    case 'ivec3':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        i32[fOff] = val[0] | 0;
        i32[fOff + 1] = val[1] | 0;
        i32[fOff + 2] = val[2] | 0;
      } else {
        i32[fOff] = (val.x ?? 0) | 0;
        i32[fOff + 1] = (val.y ?? 0) | 0;
        i32[fOff + 2] = (val.z ?? 0) | 0;
      }
      return;
    case 'uvec3':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        u32[fOff] = val[0] >>> 0;
        u32[fOff + 1] = val[1] >>> 0;
        u32[fOff + 2] = val[2] >>> 0;
      } else {
        u32[fOff] = (val.x ?? 0) >>> 0;
        u32[fOff + 1] = (val.y ?? 0) >>> 0;
        u32[fOff + 2] = (val.z ?? 0) >>> 0;
      }
      return;
    case 'vec4':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        f32[fOff] = val[0] ?? 0;
        f32[fOff + 1] = val[1] ?? 0;
        f32[fOff + 2] = val[2] ?? 0;
        f32[fOff + 3] = val[3] ?? 0;
      } else {
        f32[fOff] = val.x ?? val.r ?? 0;
        f32[fOff + 1] = val.y ?? val.g ?? 0;
        f32[fOff + 2] = val.z ?? val.b ?? 0;
        f32[fOff + 3] = val.w ?? val.a ?? 1;
      }
      return;
    case 'ivec4':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        i32[fOff] = val[0] | 0;
        i32[fOff + 1] = val[1] | 0;
        i32[fOff + 2] = val[2] | 0;
        i32[fOff + 3] = val[3] | 0;
      } else {
        i32[fOff] = (val.x ?? 0) | 0;
        i32[fOff + 1] = (val.y ?? 0) | 0;
        i32[fOff + 2] = (val.z ?? 0) | 0;
        i32[fOff + 3] = (val.w ?? 0) | 0;
      }
      return;
    case 'uvec4':
      if (Array.isArray(val) || ArrayBuffer.isView(val)) {
        u32[fOff] = val[0] >>> 0;
        u32[fOff + 1] = val[1] >>> 0;
        u32[fOff + 2] = val[2] >>> 0;
        u32[fOff + 3] = val[3] >>> 0;
      } else {
        u32[fOff] = (val.x ?? 0) >>> 0;
        u32[fOff + 1] = (val.y ?? 0) >>> 0;
        u32[fOff + 2] = (val.z ?? 0) >>> 0;
        u32[fOff + 3] = (val.w ?? 0) >>> 0;
      }
      return;
    case 'mat2': {
      const e = val.elements ?? val;
      if (e && e.length >= 4) {
        f32[fOff + 0] = e[0]; f32[fOff + 1] = e[1]; f32[fOff + 2] = 0; f32[fOff + 3] = 0;
        f32[fOff + 4] = e[2]; f32[fOff + 5] = e[3]; f32[fOff + 6] = 0; f32[fOff + 7] = 0;
      }
      return;
    }
    case 'mat3': {
      // std140 mat3: 3 columns, each padded to 16 bytes (4 floats)
      const e = val.elements ?? val;
      if (e && e.length >= 9) {
        f32[fOff + 0] = e[0]; f32[fOff + 1] = e[1]; f32[fOff + 2] = e[2]; f32[fOff + 3] = 0;
        f32[fOff + 4] = e[3]; f32[fOff + 5] = e[4]; f32[fOff + 6] = e[5]; f32[fOff + 7] = 0;
        f32[fOff + 8] = e[6]; f32[fOff + 9] = e[7]; f32[fOff + 10] = e[8]; f32[fOff + 11] = 0;
      }
      return;
    }
    case 'mat4': {
      const e = val.elements ?? val;
      if (e && e.length >= 16) {
        for (let k = 0; k < 16; k++) f32[fOff + k] = e[k];
      }
      return;
    }
    default: {
      // Raw TypedArray / flat numeric array fallback (e.g. custom packed struct)
      if (ArrayBuffer.isView(val)) {
        const src = new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
        new Uint8Array(dv.buffer, dv.byteOffset + byteOffset, src.byteLength).set(src);
      }
    }
  }
}

/**
 * Zero-allocation UBO packer writing directly into pre-allocated ring views at `baseByteOffset`.
 */
export function packUniformsToUboViews(uniformLayout, uniformValues, dv, f32, u32, i32, baseByteOffset = 0) {
  if (!uniformLayout || uniformLayout.length === 0) return;
  for (let i = 0; i < uniformLayout.length; i++) {
    const field = uniformLayout[i];
    const raw = uniformValues?.[field.name];
    if (raw === undefined) continue;
    const val = unwrapUniformValue(raw);
    if (val === undefined || val === null) continue;

    if (field.arrayLen > 0) {
      const stride = field.elemStride || 16;
      const count = Math.min(field.arrayLen, val.length ?? 0);
      for (let k = 0; k < count; k++) {
        writeSingleUniformValue(
          field.glslType,
          val[k],
          dv,
          f32,
          u32,
          i32,
          baseByteOffset + field.offset + k * stride,
          field.isBool,
        );
      }
    } else {
      writeSingleUniformValue(
        field.glslType,
        val,
        dv,
        f32,
        u32,
        i32,
        baseByteOffset + field.offset,
        field.isBool,
      );
    }
  }
}

/**
 * Pack Three.js uniform dictionary (supporting `{ value }` and live JS getters `{ get value() }`)
 * into a std140 UBO `Uint8Array` according to `compileResp.uniformLayout`.
 */
export function packUniformsToUbo(uniformLayout, uniformValues, dstBytes, uniformBufferSize) {
  const size = uniformBufferSize ?? (dstBytes ? dstBytes.byteLength : 0);
  const out = dstBytes ?? new Uint8Array(size);
  if (!uniformLayout || uniformLayout.length === 0 || out.byteLength === 0) return out;

  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const f32 = new Float32Array(out.buffer, out.byteOffset, out.byteLength >>> 2);
  const u32 = new Uint32Array(out.buffer, out.byteOffset, out.byteLength >>> 2);
  const i32 = new Int32Array(out.buffer, out.byteOffset, out.byteLength >>> 2);
  packUniformsToUboViews(uniformLayout, uniformValues, dv, f32, u32, i32, 0);
  return out;
}

/**
 * Pack arbitrary custom vertex & instanced attributes (including negative signed float
 * `instanceColor` sentinels like `-1.0`!) into one contiguous `@group(2) @binding(1)`
 * `ThreeVertexPullArena` storage buffer matching `compileResp.vertexPullLayout`.
 *
 * @param {object} vertexPullLayout - `compileResp.vertexPullLayout`
 * @param {Record<string, { array: ArrayLike<number>, itemSize?: number } | ArrayLike<number>>} attributesByName
 * @param {number} [vertexCount=1]
 * @param {number} [instanceCount=1]
 * @returns {Uint8Array}
 */
export function packVertexPullBuffer(vertexPullLayout, attributesByName, vertexCount = 1, instanceCount = 1) {
  if (!vertexPullLayout || !vertexPullLayout.attributes?.length) {
    return new Uint8Array(16);
  }
  const attrs = vertexPullLayout.attributes;
  const headerBytes = vertexPullLayout.headerBytes;

  // Compute total float payload size
  const slices = new Array(attrs.length);
  let totalFloats = 0;
  for (let i = 0; i < attrs.length; i++) {
    const a = attrs[i];
    const srcObj = attributesByName?.[a.name];
    const srcArr = srcObj && typeof srcObj === 'object' && 'array' in srcObj ? srcObj.array : srcObj;
    const isInst = a.stepMode === 'instance' || Boolean(srcObj?.isInstancedBufferAttribute);
    const effDivisor = isInst ? Math.max(1, (srcObj?.meshPerAttribute ?? a.divisor ?? 1) | 0) : 0;
    const expectedCount = isInst
      ? Math.max(1, Math.ceil(instanceCount / effDivisor))
      : Math.max(1, vertexCount);
    const strideFloats = a.components;
    const neededFloats = expectedCount * strideFloats;
    const baseFloatOffset = totalFloats;
    slices[i] = {
      baseFloatOffset,
      strideFloats,
      isInstanced: isInst ? 1 : 0,
      divisor: effDivisor,
      srcArr,
      normalized: Boolean(srcObj?.normalized),
      neededFloats,
    };
    totalFloats += neededFloats;
  }

  // Ensure at least 4 bytes of data array after header (WebGPU min binding size)
  const payloadFloats = Math.max(4, totalFloats);
  const totalBytes = ((headerBytes + payloadFloats * 4 + 15) & ~15);
  const out = new Uint8Array(totalBytes);
  const headerU32 = new Uint32Array(out.buffer, 0, headerBytes >>> 2);
  const dataF32 = new Float32Array(out.buffer, headerBytes, payloadFloats);

  for (let i = 0; i < slices.length; i++) {
    const s = slices[i];
    headerU32[i * 4 + 0] = s.baseFloatOffset >>> 0;
    headerU32[i * 4 + 1] = s.strideFloats >>> 0;
    headerU32[i * 4 + 2] = s.isInstanced >>> 0;
    headerU32[i * 4 + 3] = s.divisor >>> 0;

    if (s.srcArr && s.srcArr.length > 0) {
      const copyLen = Math.min(s.neededFloats, s.srcArr.length);
      if (s.srcArr instanceof Float32Array) {
        dataF32.set(s.srcArr.subarray(0, copyLen), s.baseFloatOffset);
      } else if (s.normalized) {
        const arr = s.srcArr;
        let inv = 1;
        let signed = false;
        if (arr instanceof Uint8Array || arr instanceof Uint8ClampedArray) inv = 1 / 255;
        else if (arr instanceof Int8Array) { inv = 1 / 127; signed = true; }
        else if (arr instanceof Uint16Array) inv = 1 / 65535;
        else if (arr instanceof Int16Array) { inv = 1 / 32767; signed = true; }
        else if (arr instanceof Uint32Array) inv = 1 / 4294967295;
        else if (arr instanceof Int32Array) { inv = 1 / 2147483647; signed = true; }
        if (signed) {
          for (let k = 0; k < copyLen; k++) {
            const v = arr[k] * inv;
            dataF32[s.baseFloatOffset + k] = v < -1 ? -1 : v;
          }
        } else {
          for (let k = 0; k < copyLen; k++) {
            dataF32[s.baseFloatOffset + k] = arr[k] * inv;
          }
        }
      } else {
        for (let k = 0; k < copyLen; k++) {
          dataF32[s.baseFloatOffset + k] = Number(s.srcArr[k]);
        }
      }
    }
  }
  return out;
}
