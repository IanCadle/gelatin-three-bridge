// Bundler-safe ESM wrapper for `#![no_std]` SIMD128 `dist/gelatin_xform.wasm`
// (Dirty-Hierarchy Transform & World-Matrix Slab Kernel, with bit-exact pure-JS fallback).

const XFORM_WASM_URL = new URL('../dist/gelatin_xform.wasm', import.meta.url);

let _wasmBytesPromise = null;

async function fetchXformBytes(customUrl) {
  const url = customUrl ?? XFORM_WASM_URL;
  if (typeof process !== 'undefined' && process.versions?.node && url.protocol === 'file:') {
    const fsMod = 'node:fs/promises';
    const urlMod = 'node:url';
    const fs = await import(/* @vite-ignore */ fsMod);
    const { fileURLToPath } = await import(/* @vite-ignore */ urlMod);
    return await fs.readFile(fileURLToPath(url));
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`[gelatin-xform] Failed to fetch WASM (${resp.status}): ${url}`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

/**
 * Pure-JS fallback matching `crates/gelatin-xform` bit-for-bit in `f32` (`Math.fround` / `Float32Array`).
 */
export function updateHierarchyJs(
  count,
  parentIdx,
  dirtyBits,
  worldDirtyBits,
  pos,
  quat,
  scale,
  localMat,
  worldMat,
  { composeTrs = true, topoOrder = null } = {},
) {
  const words = (count + 31) >>> 5;
  worldDirtyBits.fill(0, 0, words);
  let updated = 0;

  const f = Math.fround;
  for (let step = 0; step < count; step++) {
    const i = topoOrder ? topoOrder[step] : step;
    const w = i >>> 5;
    const mask = 1 << (i & 31);
    const localDirty = (dirtyBits[w] & mask) !== 0;
    const p = parentIdx[i];
    const parentDirty = p >= 0 && p < count && (worldDirtyBits[p >>> 5] & (1 << (p & 31))) !== 0;
    if (!localDirty && !parentDirty) continue;

    const mOff = i * 16;
    if (localDirty) {
      dirtyBits[w] &= ~mask;
      if (composeTrs) {
        const p3 = i * 3;
        const q4 = i * 4;
        const x = quat[q4], y = quat[q4 + 1], z = quat[q4 + 2], qw = quat[q4 + 3];
        const x2 = f(x + x), y2 = f(y + y), z2 = f(z + z);
        const xx = f(x * x2), xy = f(x * y2), xz = f(x * z2);
        const yy = f(y * y2), yz = f(y * z2), zz = f(z * z2);
        const wx = f(qw * x2), wy = f(qw * y2), wz = f(qw * z2);
        const sx = scale[p3], sy = scale[p3 + 1], sz = scale[p3 + 2];

        localMat[mOff + 0] = f(f(1 - f(yy + zz)) * sx);
        localMat[mOff + 1] = f(f(xy + wz) * sx);
        localMat[mOff + 2] = f(f(xz - wy) * sx);
        localMat[mOff + 3] = 0;

        localMat[mOff + 4] = f(f(xy - wz) * sy);
        localMat[mOff + 5] = f(f(1 - f(xx + zz)) * sy);
        localMat[mOff + 6] = f(f(yz + wx) * sy);
        localMat[mOff + 7] = 0;

        localMat[mOff + 8] = f(f(xz + wy) * sz);
        localMat[mOff + 9] = f(f(yz - wx) * sz);
        localMat[mOff + 10] = f(f(1 - f(xx + yy)) * sz);
        localMat[mOff + 11] = 0;

        localMat[mOff + 12] = pos[p3];
        localMat[mOff + 13] = pos[p3 + 1];
        localMat[mOff + 14] = pos[p3 + 2];
        localMat[mOff + 15] = 1;
      }
    }

    if (p < 0 || p >= count || p === i) {
      for (let k = 0; k < 16; k++) worldMat[mOff + k] = localMat[mOff + k];
    } else {
      const pOff = p * 16;
      const a0 = worldMat[pOff + 0], a1 = worldMat[pOff + 1], a2 = worldMat[pOff + 2], a3 = worldMat[pOff + 3];
      const a4 = worldMat[pOff + 4], a5 = worldMat[pOff + 5], a6 = worldMat[pOff + 6], a7 = worldMat[pOff + 7];
      const a8 = worldMat[pOff + 8], a9 = worldMat[pOff + 9], a10 = worldMat[pOff + 10], a11 = worldMat[pOff + 11];
      const a12 = worldMat[pOff + 12], a13 = worldMat[pOff + 13], a14 = worldMat[pOff + 14], a15 = worldMat[pOff + 15];
      for (let c = 0; c < 16; c += 4) {
        const b0 = localMat[mOff + c], b1 = localMat[mOff + c + 1], b2 = localMat[mOff + c + 2], b3 = localMat[mOff + c + 3];
        worldMat[mOff + c + 0] = f(f(f(a0 * b0) + f(a4 * b1)) + f(f(a8 * b2) + f(a12 * b3)));
        worldMat[mOff + c + 1] = f(f(f(a1 * b0) + f(a5 * b1)) + f(f(a9 * b2) + f(a13 * b3)));
        worldMat[mOff + c + 2] = f(f(f(a2 * b0) + f(a6 * b1)) + f(f(a10 * b2) + f(a14 * b3)));
        worldMat[mOff + c + 3] = f(f(f(a3 * b0) + f(a7 * b1)) + f(f(a11 * b2) + f(a15 * b3)));
      }
    }
    worldDirtyBits[w] |= mask;
    updated++;
  }
  return updated;
}

/**
 * Zero-copy WASM SIMD128 SoA Hierarchy Slab (with automatic pure-JS fallback).
 * Direct TypedArray views (`parentIdx`, `dirtyBits`, `worldDirtyBits`, `pos`, `quat`, `scale`,
 * `localMat`, `worldMat`, `topoOrder`) map directly onto WASM linear memory!
 */
export class XformSlab {
  constructor(capacity, wasmExports = null) {
    this._exports = wasmExports;
    this.backend = wasmExports ? 'wasm-simd128' : 'js';
    this.capacity = 0;
    this.parentIdx = null;
    this.dirtyBits = null;
    this.worldDirtyBits = null;
    this.pos = null;
    this.quat = null;
    this.scale = null;
    this.localMat = null;
    this.worldMat = null;
    this.topoOrder = null;
    this._alloc(Math.max(64, capacity | 0));
  }

  _alloc(cap) {
    if (this._exports) {
      const actualCap = this._exports.xform_init(cap);
      if (!actualCap) throw new Error('[gelatin-xform] WASM linear memory allocation failed');
      this.capacity = actualCap;
      this._bindWasmViews();
    } else {
      const words = (cap + 31) >>> 5;
      this.capacity = cap;
      this.parentIdx = new Int32Array(cap).fill(-1);
      this.dirtyBits = new Uint32Array(words);
      this.worldDirtyBits = new Uint32Array(words);
      this.pos = new Float32Array(cap * 3);
      this.quat = new Float32Array(cap * 4);
      this.scale = new Float32Array(cap * 3);
      this.localMat = new Float32Array(cap * 16);
      this.worldMat = new Float32Array(cap * 16);
      this.topoOrder = new Uint32Array(cap);
    }
    // Initialize defaults: parent = -1, identity quaternion & unit scale
    this.parentIdx.fill(-1);
    for (let i = 0; i < this.capacity; i++) {
      this.quat[i * 4 + 3] = 1;
      this.scale[i * 3 + 0] = 1;
      this.scale[i * 3 + 1] = 1;
      this.scale[i * 3 + 2] = 1;
      const m = i * 16;
      this.localMat[m] = this.localMat[m + 5] = this.localMat[m + 10] = this.localMat[m + 15] = 1;
      this.worldMat[m] = this.worldMat[m + 5] = this.worldMat[m + 10] = this.worldMat[m + 15] = 1;
    }
  }

  _bindWasmViews() {
    const e = this._exports;
    const buf = e.memory.buffer;
    const cap = this.capacity;
    const words = (cap + 31) >>> 5;
    this.parentIdx = new Int32Array(buf, e.xform_parent_ptr(), cap);
    this.dirtyBits = new Uint32Array(buf, e.xform_dirty_ptr(), words);
    this.worldDirtyBits = new Uint32Array(buf, e.xform_world_dirty_ptr(), words);
    this.pos = new Float32Array(buf, e.xform_pos_ptr(), cap * 3);
    this.quat = new Float32Array(buf, e.xform_quat_ptr(), cap * 4);
    this.scale = new Float32Array(buf, e.xform_scale_ptr(), cap * 3);
    this.localMat = new Float32Array(buf, e.xform_local_ptr(), cap * 16);
    this.worldMat = new Float32Array(buf, e.xform_world_ptr(), cap * 16);
    this.topoOrder = new Uint32Array(buf, e.xform_topo_ptr(), cap);
  }

  markDirty(slot) {
    this.dirtyBits[slot >>> 5] |= 1 << (slot & 31);
  }

  markAllDirty(count) {
    const words = (count + 31) >>> 5;
    this.dirtyBits.fill(0xffffffff, 0, words);
    const rem = count & 31;
    if (rem !== 0) this.dirtyBits[words - 1] = (1 << rem) - 1;
  }

  isWorldDirty(slot) {
    return (this.worldDirtyBits[slot >>> 5] & (1 << (slot & 31))) !== 0;
  }

  setTRS(slot, px, py, pz, qx, qy, qz, qw, sx, sy, sz, parent = undefined) {
    const p3 = slot * 3, q4 = slot * 4;
    this.pos[p3] = px; this.pos[p3 + 1] = py; this.pos[p3 + 2] = pz;
    this.quat[q4] = qx; this.quat[q4 + 1] = qy; this.quat[q4 + 2] = qz; this.quat[q4 + 3] = qw;
    this.scale[p3] = sx; this.scale[p3 + 1] = sy; this.scale[p3 + 2] = sz;
    if (parent !== undefined) this.parentIdx[slot] = parent;
    this.markDirty(slot);
  }

  buildTopoOrder(count) {
    if (this._exports) {
      return this._exports.xform_build_topo(count >>> 0);
    }
    const state = new Uint8Array(count);
    const stack = new Uint32Array(count);
    let outLen = 0;
    for (let root = 0; root < count; root++) {
      if (state[root] !== 0) continue;
      let sp = 0;
      let cur = root;
      while (cur >= 0 && cur < count && state[cur] === 0) {
        state[cur] = 1;
        stack[sp++] = cur;
        cur = this.parentIdx[cur];
      }
      while (sp > 0) {
        const node = stack[--sp];
        state[node] = 2;
        this.topoOrder[outLen++] = node;
      }
    }
    return outLen;
  }

  /**
   * Update dirty subtrees in-place.
   * @param {number} count
   * @param {{ composeTrs?: boolean, useTopoOrder?: boolean }} [opts]
   * @returns {number} Number of nodes updated
   */
  update(count, { composeTrs = true, useTopoOrder = false } = {}) {
    if (this._exports) {
      const flags = (composeTrs ? 1 : 0) | (useTopoOrder ? 2 : 0);
      return this._exports.xform_update(count >>> 0, flags);
    }
    return updateHierarchyJs(
      count,
      this.parentIdx,
      this.dirtyBits,
      this.worldDirtyBits,
      this.pos,
      this.quat,
      this.scale,
      this.localMat,
      this.worldMat,
      { composeTrs, topoOrder: useTopoOrder ? this.topoOrder : null },
    );
  }
}

/**
 * Create a SIMD128 WASM-backed `XformSlab` (falling back seamlessly to pure JS if `forceJs` or WASM unavailable).
 */
export async function createXformSlab(capacity = 512, opts = {}) {
  if (opts.forceJs) {
    return new XformSlab(capacity, null);
  }
  try {
    if (!_wasmBytesPromise && !opts.wasmBytes && !opts.wasmUrl) {
      _wasmBytesPromise = fetchXformBytes();
    }
    const bytes = opts.wasmBytes
      ? (opts.wasmBytes instanceof Uint8Array ? opts.wasmBytes : new Uint8Array(opts.wasmBytes))
      : await (opts.wasmUrl ? fetchXformBytes(opts.wasmUrl) : _wasmBytesPromise);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new XformSlab(capacity, instance.exports);
  } catch {
    return new XformSlab(capacity, null);
  }
}
