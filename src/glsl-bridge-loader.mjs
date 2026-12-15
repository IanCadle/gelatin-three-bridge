// Bundler-safe ESM loader & zero-allocation UBO / SSBO vertex-pulling packers
// for `crates/gelatin-glsl-bridge` (Rust/WASM Naga GLSL 100/300 -> WebGPU 1.0 WGSL compiler).

const WASM_URL = new URL('../dist/gelatin_glsl_bridge.wasm', import.meta.url);
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

let _bridgePromise = null;
let _bridgeInstance = null;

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

function invokeCompileSync(exports, request) {
  const jsonIn = typeof request === 'string' ? request : JSON.stringify(request);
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
 * Load and instantiate `dist/gelatin_glsl_bridge.wasm` (singleton, cached).
 * @param {{ wasmBytes?: Uint8Array | ArrayBuffer, wasmUrl?: URL }} [opts]
 */
export async function loadGlslBridge(opts = {}) {
  if (_bridgeInstance && !opts.wasmBytes && !opts.wasmUrl) {
    return _bridgeInstance;
  }
  if (_bridgePromise && !opts.wasmBytes && !opts.wasmUrl) {
    return _bridgePromise;
  }
  const p = (async () => {
    const bytes = opts.wasmBytes
      ? (opts.wasmBytes instanceof Uint8Array ? opts.wasmBytes : new Uint8Array(opts.wasmBytes))
      : await fetchWasmBytes(opts.wasmUrl);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const exports = instance.exports;
    const api = {
      exports,
      memory: exports.memory,
      compileGlslToWgsl(request) {
        return invokeCompileSync(exports, request);
      },
      validateWgsl(wgsl) {
        return invokeValidateWgslSync(exports, wgsl);
      },
    };
    if (!opts.wasmBytes && !opts.wasmUrl) {
      _bridgeInstance = api;
    }
    return api;
  })();
  if (!opts.wasmBytes && !opts.wasmUrl) {
    _bridgePromise = p;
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
 * with std140 UBO layout, separated texture/sampler bindings, and SSBO vertex-pulling manifest.
 */
export async function compileGlslToWgsl(request, opts) {
  const bridge = await loadGlslBridge(opts);
  return bridge.compileGlslToWgsl(request);
}

/** Synchronous GLSL->WGSL compile once WASM has finished loading (returns null if still loading). */
export function tryCompileGlslToWgslSync(request) {
  return _bridgeInstance ? _bridgeInstance.compileGlslToWgsl(request) : null;
}

/**
 * Synchronous variant — requires `await loadGlslBridge()` to have completed once at startup.
 */
export function compileGlslToWgslSync(request) {
  if (!_bridgeInstance) {
    throw new Error('[gelatin-glsl-bridge] WASM not loaded yet; await loadGlslBridge() first.');
  }
  return _bridgeInstance.compileGlslToWgsl(request);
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
