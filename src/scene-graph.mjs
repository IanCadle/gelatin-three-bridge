// Three.js r187 Object3D scene graph backed by an SoA dirty-bit WorldMatrixSlab
// (optionally accelerated by `#![no_std]` SIMD128 `dist/gelatin_xform.wasm`, with seamless JS fallback).
import { AttachedBindMode, FloatType, RGBAFormat, WebGLCoordinateSystem } from './constants.mjs';
import {
  BufferAttribute, BufferGeometry, CylinderGeometry,
  Float32BufferAttribute, InstancedBufferAttribute,
} from './geometry.mjs';
import { LineBasicMaterial, MeshBasicMaterial, PointsMaterial } from './materials.mjs';
import { Box3, Color, Euler, EventDispatcher, Matrix3, Matrix4, MathUtils, Quaternion, Sphere, Vector2, Vector3 } from './math.mjs';
import { DataTexture } from './textures.mjs';
import { createXformSlab } from './xform-wasm.mjs';

let _objId = 1;

/**
 * Flat SoA world-matrix slab + dirty bitset shared across Object3Ds.
 * Each Object3D owns `_g4Slot` -> `slab.matrices.subarray(slot * 16, slot * 16 + 16)`.
 * Static subtrees leave dirty bits 0 and skip matrix recomputation & GPU uploads completely.
 * When `loadXformWasm()` initializes `dist/gelatin_xform.wasm`, `matrices` aliases WASM linear memory directly!
 */
export class WorldMatrixSlab {
  constructor(initialCap = 256) {
    this.cap = initialCap;
    this.count = 0;
    this.free = [];
    this.matrices = new Float32Array(initialCap * 16);
    this.parentIdx = new Int32Array(initialCap).fill(-1);
    this.dirtyBits = new Uint32Array(Math.ceil(initialCap / 32));
    this.owners = new Array(initialCap);
    this.slotGen = new Uint32Array(initialCap);
    this.version = 0;
    this.xformSlab = null;
    this.backend = 'js';
    this._topoDirty = true;
    this._topoVersion = 1;
    this._hasWeakRef = typeof WeakRef === 'function';
    this._finalizer = typeof FinalizationRegistry === 'function'
      ? new FinalizationRegistry(({ slot, gen }) => {
          if (slot >= 0 && slot < this.cap && this.slotGen[slot] === gen) {
            this.release(slot);
          }
        })
      : null;
  }

  _getOwner(slot) {
    const ref = this.owners[slot];
    if (!ref) return null;
    return this._hasWeakRef ? (ref.deref() ?? null) : ref;
  }

  attachXformSlab(slab) {
    if (!slab) return;
    const targetCap = Math.max(this.cap, slab.capacity);
    if (slab.capacity < targetCap) slab._alloc(targetCap);

    // Preserve existing world matrices, parent links, and live owner TRS inside the SIMD slab
    slab.worldMat.set(this.matrices.subarray(0, this.count * 16));
    slab.parentIdx.set(this.parentIdx.subarray(0, this.count));
    for (let i = 0; i < this.count; i++) {
      const o = this._getOwner(i);
      if (!o) continue;
      const p3 = i * 3, q4 = i * 4, mOff = i * 16;
      slab.pos[p3] = o.position.x; slab.pos[p3 + 1] = o.position.y; slab.pos[p3 + 2] = o.position.z;
      slab.quat[q4] = o.quaternion._x; slab.quat[q4 + 1] = o.quaternion._y; slab.quat[q4 + 2] = o.quaternion._z; slab.quat[q4 + 3] = o.quaternion._w;
      slab.scale[p3] = o.scale.x; slab.scale[p3 + 1] = o.scale.y; slab.scale[p3 + 2] = o.scale.z;
      slab.localMat.set(o.matrix.elements, mOff);
      if (o._localDirty || o.matrixWorldNeedsUpdate) slab.markDirty(i);
    }

    this.xformSlab = slab;
    this.backend = slab.backend;
    this.cap = slab.capacity;
    this.matrices = slab.worldMat;
    this.parentIdx = slab.parentIdx;
    if (this.dirtyBits.length < Math.ceil(this.cap / 32)) {
      const nextD = new Uint32Array(Math.ceil(this.cap / 32));
      nextD.set(this.dirtyBits);
      this.dirtyBits = nextD;
    }
    if (this.slotGen.length < this.cap) {
      const nextG = new Uint32Array(this.cap);
      nextG.set(this.slotGen);
      this.slotGen = nextG;
    }
    if (this.owners.length < this.cap) this.owners.length = this.cap;
    this._topoDirty = true;

    // Rebind live Object3D Matrix4 views directly onto zero-copy WASM linear memory!
    for (let i = 0; i < this.count; i++) {
      const o = this._getOwner(i);
      if (o) o.matrixWorld.elements = this.matrices.subarray(i * 16, i * 16 + 16);
    }
  }

  alloc(owner) {
    let slot;
    if (this.free.length) {
      slot = this.free.pop();
    } else {
      slot = this.count++;
      if (slot >= this.cap) this._grow(this.cap * 2);
    }
    const off = slot * 16;
    const m = this.matrices;
    m.fill(0, off, off + 16);
    m[off] = m[off + 5] = m[off + 10] = m[off + 15] = 1;
    this.parentIdx[slot] = -1;
    if (this.xformSlab) {
      const s = this.xformSlab;
      s.pos[slot * 3] = 0; s.pos[slot * 3 + 1] = 0; s.pos[slot * 3 + 2] = 0;
      s.quat[slot * 4] = 0; s.quat[slot * 4 + 1] = 0; s.quat[slot * 4 + 2] = 0; s.quat[slot * 4 + 3] = 1;
      s.scale[slot * 3] = 1; s.scale[slot * 3 + 1] = 1; s.scale[slot * 3 + 2] = 1;
      s.localMat.fill(0, off, off + 16);
      s.localMat[off] = s.localMat[off + 5] = s.localMat[off + 10] = s.localMat[off + 15] = 1;
      s.markDirty(slot);
    }
    const gen = ((this.slotGen[slot] + 1) >>> 0) || 1;
    this.slotGen[slot] = gen;
    this.owners[slot] = this._hasWeakRef ? new WeakRef(owner) : owner;
    if (this._finalizer) this._finalizer.register(owner, { slot, gen }, owner);
    this._topoDirty = true;
    this.markDirty(slot);
    return slot;
  }

  release(slot) {
    if (slot < 0 || slot >= this.cap || !this.owners[slot]) return;
    const owner = this._getOwner(slot);
    if (owner && this._finalizer) {
      try { this._finalizer.unregister(owner); } catch {}
    }
    this.slotGen[slot] = ((this.slotGen[slot] + 1) >>> 0) || 1;
    this.owners[slot] = null;
    this.parentIdx[slot] = -1;
    this.clearDirty(slot);
    if (this.xformSlab) {
      this.xformSlab.dirtyBits[slot >>> 5] &= ~(1 << (slot & 31));
    }
    this._topoDirty = true;
    this.free.push(slot);
  }

  setParent(slot, parentSlot) {
    if (slot < 0 || slot >= this.cap) return;
    const p = parentSlot >= 0 ? parentSlot : -1;
    if (this.parentIdx[slot] !== p) {
      this.parentIdx[slot] = p;
      this._topoDirty = true;
      this._topoVersion++;
    }
  }

  _grow(nextCap) {
    if (this.xformSlab) {
      const s = this.xformSlab;
      const oldCount = this.count;
      const snapPos = s.pos.slice(0, oldCount * 3);
      const snapQuat = s.quat.slice(0, oldCount * 4);
      const snapScale = s.scale.slice(0, oldCount * 3);
      const snapLocal = s.localMat.slice(0, oldCount * 16);
      const snapWorld = s.worldMat.slice(0, oldCount * 16);
      const snapParent = s.parentIdx.slice(0, oldCount);
      const snapXDirty = s.dirtyBits.slice(0, (oldCount + 31) >>> 5);

      s._alloc(nextCap);
      s.pos.set(snapPos);
      s.quat.set(snapQuat);
      s.scale.set(snapScale);
      s.localMat.set(snapLocal);
      s.worldMat.set(snapWorld);
      s.parentIdx.set(snapParent);
      s.dirtyBits.set(snapXDirty);

      this.matrices = s.worldMat;
      this.parentIdx = s.parentIdx;
      this.cap = s.capacity;
    } else {
      const nextM = new Float32Array(nextCap * 16);
      nextM.set(this.matrices);
      this.matrices = nextM;
      const nextP = new Int32Array(nextCap).fill(-1);
      nextP.set(this.parentIdx);
      this.parentIdx = nextP;
      this.cap = nextCap;
    }
    const nextD = new Uint32Array(Math.ceil(this.cap / 32));
    nextD.set(this.dirtyBits);
    this.dirtyBits = nextD;
    const nextG = new Uint32Array(this.cap);
    nextG.set(this.slotGen);
    this.slotGen = nextG;
    this.owners.length = this.cap;
    this._topoDirty = true;
    // Rebind live Object3D Matrix4 views to the grown slab buffer.
    for (let i = 0; i < this.count; i++) {
      const o = this._getOwner(i);
      if (o) o.matrixWorld.elements = this.matrices.subarray(i * 16, i * 16 + 16);
    }
  }

  /**
   * Run dirty-subtree hierarchy solve via WASM SIMD128 `XformSlab` (if loaded) or JS fallback,
   * scanning ONLY the live `nodes` list when provided (never iterating orphaned temporary Object3Ds!).
   */
  updateSceneHierarchy(nodes, force = false) {
    const s = this.xformSlab;
    const count = this.count;
    const nLen = nodes ? nodes.length : 0;
    if (!s || count === 0 || nLen === 0) return 0;

    let anyDirty = force;
    let allAutoUpdate = true;
    for (let k = 0; k < nLen; k++) {
      const o = nodes[k];
      const i = o._g4Slot;
      if (i < 0 || (!force && !o.matrixWorldAutoUpdate)) continue;
      if (o.matrixAutoUpdate) {
        const posChanged = o._checkPosScaleDirty();
        if (force || posChanged || o._localDirty || o.matrixWorldNeedsUpdate) {
          const p3 = i * 3, q4 = i * 4;
          s.pos[p3] = o.position.x; s.pos[p3 + 1] = o.position.y; s.pos[p3 + 2] = o.position.z;
          s.quat[q4] = o.quaternion._x; s.quat[q4 + 1] = o.quaternion._y; s.quat[q4 + 2] = o.quaternion._z; s.quat[q4 + 3] = o.quaternion._w;
          s.scale[p3] = o.scale.x; s.scale[p3 + 1] = o.scale.y; s.scale[p3 + 2] = o.scale.z;
          s.markDirty(i);
          o._localDirty = false;
          o.matrixWorldNeedsUpdate = false;
          anyDirty = true;
        }
      } else {
        if (force || o._localDirty || o.matrixWorldNeedsUpdate) {
          allAutoUpdate = false;
          s.localMat.set(o.matrix.elements, i * 16);
          s.markDirty(i);
          o._localDirty = false;
          o.matrixWorldNeedsUpdate = false;
          anyDirty = true;
        }
      }
    }
    if (!anyDirty) return 0;

    if (!allAutoUpdate) {
      for (let k = 0; k < nLen; k++) {
        const o = nodes[k];
        const i = o._g4Slot;
        if (i >= 0 && o.matrixAutoUpdate && ((s.dirtyBits[i >>> 5] & (1 << (i & 31))) !== 0)) {
          o.matrix.compose(o.position, o.quaternion, o.scale);
          s.localMat.set(o.matrix.elements, i * 16);
        }
      }
    }

    if (this._topoDirty) {
      s.buildTopoOrder(count);
      this._topoDirty = false;
    }

    const updated = s.update(count, { composeTrs: allAutoUpdate, useTopoOrder: true });
    if (updated > 0) {
      const words = (count + 31) >>> 5;
      const wd = s.worldDirtyBits;
      for (let w = 0; w < words; w++) {
        let bits = wd[w];
        while (bits !== 0) {
          const tz = 31 - Math.clz32(bits & -bits);
          bits &= bits - 1;
          const idx = (w << 5) + tz;
          if (idx >= count) break;
          const o = this._getOwner(idx);
          if (o) {
            if (allAutoUpdate && o.matrixAutoUpdate) {
              o.matrix.elements.set(s.localMat.subarray(idx * 16, idx * 16 + 16));
            }
            o._worldVersion++;
            this.markDirty(idx);
          }
        }
      }
    }
    return updated;
  }

  /**
   * Run dirty-subtree hierarchy solve via WASM SIMD128 `XformSlab` (if loaded) or JS fallback.
   * Updates `matrixWorld` in-place directly in slab memory, skipping clean subtrees in O(words).
   */
  updateHierarchy(force = false) {
    const s = this.xformSlab;
    const count = this.count;
    if (!s || count === 0) return 0;

    let anyDirty = force;
    let allAutoUpdate = true;
    for (let i = 0; i < count; i++) {
      const o = this._getOwner(i);
      if (!o || (!force && !o.matrixWorldAutoUpdate)) continue;
      if (o.matrixAutoUpdate) {
        const posChanged = o._checkPosScaleDirty();
        if (force || posChanged || o._localDirty || o.matrixWorldNeedsUpdate) {
          const p3 = i * 3, q4 = i * 4;
          s.pos[p3] = o.position.x; s.pos[p3 + 1] = o.position.y; s.pos[p3 + 2] = o.position.z;
          s.quat[q4] = o.quaternion._x; s.quat[q4 + 1] = o.quaternion._y; s.quat[q4 + 2] = o.quaternion._z; s.quat[q4 + 3] = o.quaternion._w;
          s.scale[p3] = o.scale.x; s.scale[p3 + 1] = o.scale.y; s.scale[p3 + 2] = o.scale.z;
          s.markDirty(i);
          o._localDirty = false;
          o.matrixWorldNeedsUpdate = false;
          anyDirty = true;
        }
      } else {
        if (force || o._localDirty || o.matrixWorldNeedsUpdate) {
          allAutoUpdate = false;
          s.localMat.set(o.matrix.elements, i * 16);
          s.markDirty(i);
          o._localDirty = false;
          o.matrixWorldNeedsUpdate = false;
          anyDirty = true;
        }
      }
    }
    if (!anyDirty) return 0;

    if (!allAutoUpdate) {
      // Mixed auto/manual local matrices: compose dirty auto nodes into localMat, then run SIMD multiply pass
      for (let i = 0; i < count; i++) {
        const o = this._getOwner(i);
        if (o && o.matrixAutoUpdate && ((s.dirtyBits[i >>> 5] & (1 << (i & 31))) !== 0)) {
          o.matrix.compose(o.position, o.quaternion, o.scale);
          s.localMat.set(o.matrix.elements, i * 16);
        }
      }
    }

    if (this._topoDirty) {
      s.buildTopoOrder(count);
      this._topoDirty = false;
    }

    const updated = s.update(count, { composeTrs: allAutoUpdate, useTopoOrder: true });
    if (updated > 0) {
      const words = (count + 31) >>> 5;
      const wd = s.worldDirtyBits;
      for (let w = 0; w < words; w++) {
        let bits = wd[w];
        while (bits !== 0) {
          const tz = 31 - Math.clz32(bits & -bits);
          bits &= bits - 1;
          const idx = (w << 5) + tz;
          if (idx >= count) break;
          const o = this._getOwner(idx);
          if (o) {
            if (allAutoUpdate && o.matrixAutoUpdate) {
              o.matrix.elements.set(s.localMat.subarray(idx * 16, idx * 16 + 16));
            }
            o._worldVersion++;
            this.markDirty(idx);
          }
        }
      }
    }
    return updated;
  }

  markDirty(slot) {
    this.dirtyBits[slot >>> 5] |= 1 << (slot & 31);
    this.version++;
  }
  isDirty(slot) { return (this.dirtyBits[slot >>> 5] & (1 << (slot & 31))) !== 0; }
  clearDirty(slot) { this.dirtyBits[slot >>> 5] &= ~(1 << (slot & 31)); }
  view(slot) { return this.matrices.subarray(slot * 16, slot * 16 + 16); }
}

export const WORLD_SLAB = new WorldMatrixSlab(512);

let _xformLoadProm = null;

/**
 * Initialize and attach `#![no_std]` SIMD128 `dist/gelatin_xform.wasm` onto `WORLD_SLAB`
 * (seamless pure-JS fallback before init or when WASM is unavailable).
 */
export async function loadXformWasm(opts = {}) {
  if (WORLD_SLAB.xformSlab && !opts.forceReload) {
    return { backend: WORLD_SLAB.backend, slab: WORLD_SLAB.xformSlab };
  }
  if (!_xformLoadProm || opts.forceReload) {
    _xformLoadProm = createXformSlab(Math.max(WORLD_SLAB.cap, 512), opts).then((slab) => {
      WORLD_SLAB.attachXformSlab(slab);
      return { backend: WORLD_SLAB.backend, slab };
    });
  }
  return _xformLoadProm;
}

export class Layers {
  constructor() { this.mask = 1; }
  set(c) { this.mask = (1 << c) >>> 0; }
  enable(c) { this.mask = (this.mask | (1 << c)) >>> 0; }
  enableAll() { this.mask = 0xffffffff >>> 0; }
  toggle(c) { this.mask = (this.mask ^ (1 << c)) >>> 0; }
  disable(c) { this.mask = (this.mask & ~(1 << c)) >>> 0; }
  disableAll() { this.mask = 0; }
  test(l) { return l ? ((this.mask & l.mask) >>> 0) !== 0 : false; }
  isEnabled(c) { return ((this.mask & (1 << c)) >>> 0) !== 0; }
  copy(src) { if (src) this.mask = src.mask >>> 0; return this; }
  clone() { return new Layers().copy(this); }
}

export class Object3D extends EventDispatcher {
  static DEFAULT_UP = new Vector3(0, 1, 0);
  static DEFAULT_MATRIX_AUTO_UPDATE = true;
  static DEFAULT_MATRIX_WORLD_AUTO_UPDATE = true;

  constructor() {
    super();
    this.isObject3D = true;
    this.id = _objId++;
    this.uuid = MathUtils.generateUUID();
    this.name = '';
    this.type = 'Object3D';
    this.parent = null;
    this.children = [];
    this.up = Object3D.DEFAULT_UP.clone();

    this.position = new Vector3();
    this.rotation = new Euler();
    this.quaternion = new Quaternion();
    this.scale = new Vector3(1, 1, 1);

    this.rotation._onChange(() => { this.quaternion.setFromEuler(this.rotation, false); this._markLocalDirty(); });
    this.quaternion._onChange(() => { this.rotation.setFromQuaternion(this.quaternion, undefined, false); this._markLocalDirty(); });

    this.modelViewMatrix = new Matrix4();
    this.normalMatrix = new Matrix3();
    this.matrix = new Matrix4();
    this._g4Slot = WORLD_SLAB.alloc(this);
    this.matrixWorld = new Matrix4(WORLD_SLAB.view(this._g4Slot));
    this.matrixAutoUpdate = Object3D.DEFAULT_MATRIX_AUTO_UPDATE;
    this.matrixWorldAutoUpdate = Object3D.DEFAULT_MATRIX_WORLD_AUTO_UPDATE;
    this.matrixWorldNeedsUpdate = true;
    this._localDirty = true;
    this._lastPos = [0, 0, 0];
    this._lastScale = [1, 1, 1];
    this._worldVersion = 0;

    this.layers = new Layers();
    this.visible = true;
    this.castShadow = false;
    this.receiveShadow = false;
    this.frustumCulled = true;
    this.renderOrder = 0;
    this.animations = [];
    this.userData = {};
    this.customDepthMaterial = undefined;
    this.customDistanceMaterial = undefined;
  }

  _markLocalDirty() {
    this._localDirty = true;
    this.matrixWorldNeedsUpdate = true;
    WORLD_SLAB.markDirty(this._g4Slot);
  }

  _checkPosScaleDirty() {
    const p = this.position, s = this.scale, lp = this._lastPos, ls = this._lastScale;
    if (p.x !== lp[0] || p.y !== lp[1] || p.z !== lp[2] || s.x !== ls[0] || s.y !== ls[1] || s.z !== ls[2]) {
      lp[0] = p.x; lp[1] = p.y; lp[2] = p.z;
      ls[0] = s.x; ls[1] = s.y; ls[2] = s.z;
      this._localDirty = true;
      return true;
    }
    return false;
  }

  onBeforeRender() {}
  onAfterRender() {}

  applyMatrix4(m) {
    if (this.matrixAutoUpdate) this.updateMatrix();
    this.matrix.premultiply(m);
    this.matrix.decompose(this.position, this.quaternion, this.scale);
    this._markLocalDirty();
  }
  applyQuaternion(q) { this.quaternion.premultiply(q); return this; }
  setRotationFromAxisAngle(axis, angle) { this.quaternion.setFromAxisAngle(axis, angle); }
  setRotationFromEuler(e) { this.quaternion.setFromEuler(e, true); }
  setRotationFromMatrix(m) { this.quaternion.setFromRotationMatrix(m); }
  setRotationFromQuaternion(q) { this.quaternion.copy(q); }
  rotateOnAxis(axis, angle) { _q1.setFromAxisAngle(axis, angle); this.quaternion.multiply(_q1); return this; }
  rotateOnWorldAxis(axis, angle) { _q1.setFromAxisAngle(axis, angle); this.quaternion.premultiply(_q1); return this; }
  rotateX(a) { return this.rotateOnAxis(_xAxis, a); }
  rotateY(a) { return this.rotateOnAxis(_yAxis, a); }
  rotateZ(a) { return this.rotateOnAxis(_zAxis, a); }
  translateOnAxis(axis, d) { _v1.copy(axis).applyQuaternion(this.quaternion); this.position.add(_v1.multiplyScalar(d)); this._markLocalDirty(); return this; }
  translateX(d) { return this.translateOnAxis(_xAxis, d); }
  translateY(d) { return this.translateOnAxis(_yAxis, d); }
  translateZ(d) { return this.translateOnAxis(_zAxis, d); }

  localToWorld(v) { this.updateWorldMatrix(true, false); return v.applyMatrix4(this.matrixWorld); }
  worldToLocal(v) { this.updateWorldMatrix(true, false); return v.applyMatrix4(_m1.copy(this.matrixWorld).invert()); }
  lookAt(x, y, z) {
    if (x?.isVector3) _target.copy(x); else _target.set(x, y, z);
    this.updateWorldMatrix(true, false);
    _pos.setFromMatrixPosition(this.matrixWorld);
    if (this.isCamera || this.isLight) _m1.lookAt(_pos, _target, this.up);
    else _m1.lookAt(_target, _pos, this.up);
    this.quaternion.setFromRotationMatrix(_m1);
    if (this.parent) {
      _m1.extractRotation?.(this.parent.matrixWorld);
      _q1.setFromRotationMatrix(this.parent.matrixWorld);
      this.quaternion.premultiply(_q1.invert());
    }
  }

  add(...objs) {
    for (const obj of objs) {
      if (!obj || obj === this) continue;
      if (obj.parent) obj.parent.remove(obj);
      obj.parent = this;
      this.children.push(obj);
      WORLD_SLAB.setParent(obj._g4Slot, this._g4Slot);
      obj._markLocalDirty();
      obj.dispatchEvent({ type: 'added' });
    }
    return this;
  }
  remove(...objs) {
    for (const obj of objs) {
      const i = this.children.indexOf(obj);
      if (i !== -1) {
        obj.parent = null;
        this.children.splice(i, 1);
        WORLD_SLAB.setParent(obj._g4Slot, -1);
        obj.dispatchEvent({ type: 'removed' });
      }
    }
    return this;
  }
  removeFromParent() { if (this.parent) this.parent.remove(this); return this; }
  clear() { return this.remove(...this.children); }
  attach(obj) {
    this.updateWorldMatrix(true, false);
    _m1.copy(this.matrixWorld).invert();
    if (obj.parent) { obj.parent.updateWorldMatrix(true, false); _m1.multiply(obj.parent.matrixWorld); }
    obj.applyMatrix4(_m1);
    obj.removeFromParent();
    obj.parent = this;
    this.children.push(obj);
    WORLD_SLAB.setParent(obj._g4Slot, this._g4Slot);
    obj.updateWorldMatrix(false, true);
    return this;
  }

  getObjectById(id) { return this.getObjectByProperty('id', id); }
  getObjectByName(name) { return this.getObjectByProperty('name', name); }
  getObjectByProperty(name, value) {
    if (this[name] === value) return this;
    for (const c of this.children) { const r = c.getObjectByProperty(name, value); if (r !== undefined) return r; }
    return undefined;
  }
  traverse(cb) { cb(this); for (const c of this.children) c.traverse(cb); }
  traverseVisible(cb) { if (!this.visible) return; cb(this); for (const c of this.children) c.traverseVisible(cb); }
  traverseAncestors(cb) { if (this.parent) { cb(this.parent); this.parent.traverseAncestors(cb); } }

  updateMatrix() {
    this._checkPosScaleDirty();
    this.matrix.compose(this.position, this.quaternion, this.scale);
    this._localDirty = false;
    this.matrixWorldNeedsUpdate = true;
    if (WORLD_SLAB.xformSlab && this._g4Slot >= 0) {
      WORLD_SLAB.xformSlab.localMat.set(this.matrix.elements, this._g4Slot * 16);
    }
    WORLD_SLAB.markDirty(this._g4Slot);
  }

  _collectSubtree(out) {
    out.push(this);
    const ch = this.children;
    for (let i = 0; i < ch.length; i++) ch[i]._collectSubtree(out);
  }

  _updateSubtreeDirect(force = false) {
    const posChanged = this.matrixAutoUpdate && this._checkPosScaleDirty();
    if (this.matrixAutoUpdate && (posChanged || this._localDirty)) {
      this.matrix.compose(this.position, this.quaternion, this.scale);
      this._localDirty = false;
      this.matrixWorldNeedsUpdate = true;
      if (WORLD_SLAB.xformSlab && this._g4Slot >= 0) {
        WORLD_SLAB.xformSlab.localMat.set(this.matrix.elements, this._g4Slot * 16);
      }
    }
    if (this.matrixWorldNeedsUpdate || force) {
      if (this.parent === null) this.matrixWorld.copy(this.matrix);
      else this.matrixWorld.multiplyMatrices(this.parent.matrixWorld, this.matrix);
      this.matrixWorldNeedsUpdate = false;
      this._worldVersion++;
      WORLD_SLAB.markDirty(this._g4Slot);
      force = true;
    }
    const ch = this.children;
    for (let i = 0; i < ch.length; i++) {
      if (ch[i].matrixWorldAutoUpdate || force) ch[i].updateMatrixWorld(force);
    }
  }

  updateMatrixWorld(force = false) {
    if (this.isScene && this.parent === null) {
      if (WORLD_SLAB.xformSlab) {
        if (this._flatTopoVer !== WORLD_SLAB._topoVersion || !this._flatNodes) {
          const flat = [];
          this._collectSubtree(flat);
          this._flatNodes = flat;
          this._flatTopoVer = WORLD_SLAB._topoVersion;
        }
        // Only dispatch WASM SIMD128 slab when slab is compact relative to this live scene;
        // otherwise traverse ONLY this scene's live subtree (never scanning orphaned temp Object3Ds!).
        if (this._flatNodes.length >= 256 && WORLD_SLAB.count <= this._flatNodes.length * 2) {
          WORLD_SLAB.updateSceneHierarchy(this._flatNodes, force);
          return;
        }
      }
      this._updateSubtreeDirect(force);
      return;
    }
    this._updateSubtreeDirect(force);
  }

  updateWorldMatrix(updateParents = false, updateChildren = false) {
    if (updateParents && this.parent) this.parent.updateWorldMatrix(true, false);
    if (this.matrixAutoUpdate) this.updateMatrix();
    if (this.parent === null) this.matrixWorld.copy(this.matrix);
    else this.matrixWorld.multiplyMatrices(this.parent.matrixWorld, this.matrix);
    this.matrixWorldNeedsUpdate = false;
    this._worldVersion++;
    WORLD_SLAB.markDirty(this._g4Slot);
    if (updateChildren) for (const c of this.children) c.updateWorldMatrix(false, true);
  }

  getWorldPosition(t = new Vector3()) { this.updateWorldMatrix(true, false); return t.setFromMatrixPosition(this.matrixWorld); }
  getWorldQuaternion(t = new Quaternion()) { this.updateWorldMatrix(true, false); this.matrixWorld.decompose(_pos, t, _scale); return t; }
  getWorldScale(t = new Vector3()) { this.updateWorldMatrix(true, false); this.matrixWorld.decompose(_pos, _q1, t); return t; }
  getWorldDirection(t = new Vector3()) {
    this.updateWorldMatrix(true, false);
    const e = this.matrixWorld.elements;
    return t.set(e[8], e[9], e[10]).normalize();
  }

  copy(src, recursive = true) {
    this.name = src.name; this.up.copy(src.up);
    this.position.copy(src.position); this.rotation.order = src.rotation.order; this.quaternion.copy(src.quaternion); this.scale.copy(src.scale);
    this.matrix.copy(src.matrix); this.matrixWorld.copy(src.matrixWorld);
    this.matrixAutoUpdate = src.matrixAutoUpdate; this.matrixWorldAutoUpdate = src.matrixWorldAutoUpdate;
    this.visible = src.visible; this.castShadow = src.castShadow; this.receiveShadow = src.receiveShadow;
    this.frustumCulled = src.frustumCulled; this.renderOrder = src.renderOrder;
    if (src.layers) this.layers.copy(src.layers);
    this.userData = JSON.parse(JSON.stringify(src.userData ?? {}));
    if (recursive) for (const c of src.children) this.add(c.clone());
    return this;
  }
  clone(recursive = true) { return new this.constructor().copy(this, recursive); }
  _releaseSlab() { WORLD_SLAB.release(this._g4Slot); this._g4Slot = -1; }
}

export class Group extends Object3D {
  constructor() { super(); this.isGroup = true; this.type = 'Group'; }
}

export class Fog {
  constructor(color, near = 1, far = 1000) {
    this.isFog = true; this.name = '';
    this.color = new Color(color); this.near = near; this.far = far;
  }
  clone() { return new Fog(this.color, this.near, this.far); }
}

export class FogExp2 {
  constructor(color, density = 0.00025) {
    this.isFogExp2 = true; this.name = '';
    this.color = new Color(color); this.density = density;
  }
  clone() { return new FogExp2(this.color, this.density); }
}

export class Scene extends Object3D {
  constructor() {
    super();
    this.isScene = true; this.type = 'Scene';
    this.background = null;
    this.backgroundBlurriness = 0;
    this.backgroundIntensity = 1;
    this.backgroundRotation = new Euler();
    this.environment = null;
    this.environmentIntensity = 1;
    this.environmentRotation = new Euler();
    this.fog = null;
    this.overrideMaterial = null;
  }
}

export class Mesh extends Object3D {
  constructor(geometry = new BufferGeometry(), material = new MeshBasicMaterial()) {
    super();
    this.isMesh = true; this.type = 'Mesh';
    this.geometry = geometry ?? new BufferGeometry();
    this.material = material ?? new MeshBasicMaterial();
    this.morphTargetInfluences = undefined;
    this.morphTargetDictionary = undefined;
    this.updateMorphTargets();
  }
  updateMorphTargets() {
    const mPos = this.geometry?.morphAttributes?.position;
    if (mPos?.length) {
      this.morphTargetInfluences = new Array(mPos.length).fill(0);
      this.morphTargetDictionary = Object.create(null);
      for (let i = 0; i < mPos.length; i++) this.morphTargetDictionary[mPos[i].name || String(i)] = i;
    }
  }
  copy(src, recursive) {
    super.copy(src, recursive);
    this.geometry = src.geometry; this.material = src.material;
    if (src.morphTargetInfluences) this.morphTargetInfluences = src.morphTargetInfluences.slice();
    if (src.morphTargetDictionary) this.morphTargetDictionary = { ...src.morphTargetDictionary };
    return this;
  }
}

export class InstancedMesh extends Mesh {
  constructor(geometry, material, count = 0) {
    super(geometry, material);
    this.isInstancedMesh = true; this.type = 'InstancedMesh';
    const n = Math.max(0, (count | 0));
    this.count = n;
    this.instanceMatrix = new InstancedBufferAttribute(new Float32Array(n * 16), 16);
    for (let i = 0; i < n; i++) {
      const o = i * 16;
      this.instanceMatrix.array[o] = this.instanceMatrix.array[o + 5] = this.instanceMatrix.array[o + 10] = this.instanceMatrix.array[o + 15] = 1;
    }
    this.instanceColor = null;
    this.morphTexture = null;
    this.boundingBox = null;
    this.boundingSphere = null;
  }
  copy(src, recursive) {
    super.copy(src, recursive);
    this.instanceMatrix = src.instanceMatrix.clone();
    if (src.instanceColor !== null) this.instanceColor = src.instanceColor.clone();
    this.count = src.count;
    if (src.boundingBox !== null) this.boundingBox = src.boundingBox.clone();
    if (src.boundingSphere !== null) this.boundingSphere = src.boundingSphere.clone();
    return this;
  }
  clone(recursive) {
    return new this.constructor(this.geometry, this.material, this.count).copy(this, recursive);
  }
  setMatrixAt(i, m) { m.toArray(this.instanceMatrix.array, i * 16); this.instanceMatrix.needsUpdate = true; }
  getMatrixAt(i, m) { m.fromArray(this.instanceMatrix.array, i * 16); }
  /** Preserves signed Float32 values (e.g. ProcThreeTree's negative `-1` visibility sentinel!). */
  setColorAt(i, c) {
    if (!this.instanceColor) this.instanceColor = new InstancedBufferAttribute(new Float32Array(this.instanceMatrix.count * 3).fill(1), 3);
    this.instanceColor.setXYZ(i, c.r, c.g, c.b);
    this.instanceColor.needsUpdate = true;
  }
  getColorAt(i, c) {
    if (this.instanceColor) c.fromArray(this.instanceColor.array, i * 3);
  }
  computeBoundingBox() {
    if (!this.boundingBox) this.boundingBox = new Box3();
    if (!this.geometry.boundingBox) this.geometry.computeBoundingBox();
    this.boundingBox.makeEmpty();
    const m = new Matrix4(), b = new Box3();
    for (let i = 0; i < this.count; i++) {
      this.getMatrixAt(i, m);
      b.copy(this.geometry.boundingBox).applyMatrix4(m);
      this.boundingBox.union(b);
    }
  }
  computeBoundingSphere() {
    this.computeBoundingBox();
    this.boundingSphere = this.boundingBox.getBoundingSphere(this.boundingSphere ?? new Sphere());
  }
  dispose() { this.dispatchEvent({ type: 'dispose' }); }
}

export class Bone extends Object3D {
  constructor() { super(); this.isBone = true; this.type = 'Bone'; }
}

export class Skeleton {
  constructor(bones = [], boneInverses = []) {
    this.uuid = MathUtils.generateUUID();
    this.bones = bones.slice();
    this.boneInverses = boneInverses.slice();
    this.boneMatrices = new Float32Array(this.bones.length * 16);
    this.boneTexture = null;
    if (this.boneInverses.length === 0) this.calculateInverses();
  }
  calculateInverses() {
    this.boneInverses.length = 0;
    for (const b of this.bones) {
      const m = new Matrix4();
      if (b) { b.updateWorldMatrix(true, false); m.copy(b.matrixWorld).invert(); }
      this.boneInverses.push(m);
    }
  }
  pose() {
    for (let i = 0; i < this.bones.length; i++) {
      const b = this.bones[i];
      if (b) b.matrixWorld.copy(this.boneInverses[i]).invert();
    }
    for (let i = 0; i < this.bones.length; i++) {
      const b = this.bones[i];
      if (!b) continue;
      if (b.parent?.isBone) { b.matrix.copy(b.parent.matrixWorld).invert().multiply(b.matrixWorld); }
      else b.matrix.copy(b.matrixWorld);
      b.matrix.decompose(b.position, b.quaternion, b.scale);
    }
  }
  computeBoneTexture() {
    let size = Math.sqrt(Math.max(1, this.bones.length) * 4);
    size = Math.max(4, Math.ceil(size / 4) * 4);
    const data = new Float32Array(size * size * 4);
    data.set(this.boneMatrices.subarray(0, Math.min(this.boneMatrices.length, data.length)));
    this.boneMatrices = data;
    this.boneTexture = new DataTexture(data, size, size, RGBAFormat, FloatType);
    this.boneTexture.needsUpdate = true;
    return this;
  }
  update() {
    for (let i = 0; i < this.bones.length; i++) {
      const b = this.bones[i];
      _m1.multiplyMatrices(b ? b.matrixWorld : _idMat, this.boneInverses[i] ?? _idMat);
      _m1.toArray(this.boneMatrices, i * 16);
    }
    if (this.boneTexture) this.boneTexture.needsUpdate = true;
  }
  dispose() {
    this.boneTexture?.dispose?.();
    this.boneTexture = null;
  }
}

export class SkinnedMesh extends Mesh {
  constructor(geometry, material) {
    super(geometry, material);
    this.isSkinnedMesh = true; this.type = 'SkinnedMesh';
    this.bindMode = AttachedBindMode;
    this.bindMatrix = new Matrix4();
    this.bindMatrixInverse = new Matrix4();
    this.skeleton = null;
  }
  bind(skeleton, bindMatrix) {
    this.skeleton = skeleton;
    if (!bindMatrix) { this.updateMatrixWorld(true); this.skeleton.calculateInverses(); bindMatrix = this.matrixWorld; }
    this.bindMatrix.copy(bindMatrix);
    this.bindMatrixInverse.copy(bindMatrix).invert();
  }
  pose() { this.skeleton?.pose(); }
  normalizeSkinWeights() {
    const sw = this.geometry?.attributes?.skinWeight;
    if (!sw) return;
    for (let i = 0; i < sw.count; i++) {
      const x = sw.getX(i), y = sw.getY(i), z = sw.getZ(i), w = sw.getW(i);
      const s = Math.abs(x) + Math.abs(y) + Math.abs(z) + Math.abs(w);
      if (s > 0) sw.setXYZW(i, x / s, y / s, z / s, w / s); else sw.setXYZW(i, 1, 0, 0, 0);
    }
  }
}

export class Points extends Object3D {
  constructor(geometry = new BufferGeometry(), material = new PointsMaterial()) {
    super(); this.isPoints = true; this.type = 'Points';
    this.geometry = geometry ?? new BufferGeometry();
    this.material = material ?? new PointsMaterial();
  }
}
export class Line extends Object3D {
  constructor(geometry = new BufferGeometry(), material = new LineBasicMaterial()) {
    super(); this.isLine = true; this.type = 'Line';
    this.geometry = geometry ?? new BufferGeometry();
    this.material = material ?? new LineBasicMaterial();
  }
}
export class LineLoop extends Line { constructor(g, m) { super(g, m); this.isLineLoop = true; this.type = 'LineLoop'; } }
export class LineSegments extends Line { constructor(g, m) { super(g, m); this.isLineSegments = true; this.type = 'LineSegments'; } }

export class LOD extends Object3D {
  constructor() { super(); this.isLOD = true; this.type = 'LOD'; this.levels = []; this.autoUpdate = true; this._currentLevel = 0; }
  addLevel(object, distance = 0, hysteresis = 0) {
    distance = Math.abs(distance);
    let l = 0;
    for (; l < this.levels.length; l++) if (distance < this.levels[l].distance) break;
    this.levels.splice(l, 0, { distance, hysteresis, object });
    this.add(object);
    return this;
  }
  getCurrentLevel() { return this._currentLevel; }
  update(camera) {
    if (this.levels.length < 2) return;
    _v1.setFromMatrixPosition(camera.matrixWorld);
    _v2.setFromMatrixPosition(this.matrixWorld);
    const d = _v1.distanceTo(_v2) / (camera.zoom || 1);
    let active = 0;
    for (let i = 1; i < this.levels.length; i++) if (d >= this.levels[i].distance) active = i;
    this._currentLevel = active;
    for (let i = 0; i < this.levels.length; i++) this.levels[i].object.visible = i === active;
  }
}

export class Sprite extends Object3D {
  constructor(material = null) { super(); this.isSprite = true; this.type = 'Sprite'; this.material = material; this.center = new Vector2(0.5, 0.5); }
}

export class Camera extends Object3D {
  constructor() {
    super();
    this.isCamera = true; this.type = 'Camera';
    this.matrixWorldInverse = new Matrix4();
    this.projectionMatrix = new Matrix4();
    this.projectionMatrixInverse = new Matrix4();
    this.coordinateSystem = WebGLCoordinateSystem;
    this._reversedDepth = false;
    this.zoom = 1;
  }
  get reversedDepth() { return this._reversedDepth; }
  set reversedDepth(v) { this._reversedDepth = Boolean(v); }
  updateMatrixWorld(force) {
    super.updateMatrixWorld(force);
    this.matrixWorldInverse.copy(this.matrixWorld).invert();
  }
  updateWorldMatrix(up, uc) {
    super.updateWorldMatrix(up, uc);
    this.matrixWorldInverse.copy(this.matrixWorld).invert();
  }
  getWorldDirection(t = new Vector3()) {
    this.updateWorldMatrix(true, false);
    const e = this.matrixWorld.elements;
    return t.set(-e[8], -e[9], -e[10]).normalize();
  }
  copy(src, recursive) {
    super.copy(src, recursive);
    this.matrixWorldInverse.copy(src.matrixWorldInverse);
    this.projectionMatrix.copy(src.projectionMatrix);
    this.projectionMatrixInverse.copy(src.projectionMatrixInverse);
    this.coordinateSystem = src.coordinateSystem;
    this._reversedDepth = src._reversedDepth;
    this.zoom = src.zoom;
    return this;
  }
}

export class PerspectiveCamera extends Camera {
  constructor(fov = 50, aspect = 1, near = 0.1, far = 2000) {
    super();
    this.isPerspectiveCamera = true; this.type = 'PerspectiveCamera';
    this.fov = fov; this.aspect = aspect; this.near = near; this.far = far;
    this.view = null;
    this.updateProjectionMatrix();
  }
  copy(src, recursive) {
    super.copy(src, recursive);
    this.fov = src.fov; this.aspect = src.aspect; this.near = src.near; this.far = src.far;
    this.view = src.view ? { ...src.view } : null;
    return this;
  }
  updateProjectionMatrix() {
    const top = (this.near * Math.tan(MathUtils.DEG2RAD * 0.5 * this.fov)) / this.zoom;
    const height = 2 * top, width = this.aspect * height;
    const left = -0.5 * width;
    this.projectionMatrix.makePerspective(left, left + width, top, top - height, this.near, this.far, this.coordinateSystem, this._reversedDepth);
    this.projectionMatrixInverse.copy(this.projectionMatrix).invert();
  }
}

export class OrthographicCamera extends Camera {
  constructor(left = -1, right = 1, top = 1, bottom = -1, near = 0.1, far = 2000) {
    super();
    this.isOrthographicCamera = true; this.type = 'OrthographicCamera';
    this.left = left; this.right = right; this.top = top; this.bottom = bottom; this.near = near; this.far = far;
    this.view = null;
    this.updateProjectionMatrix();
  }
  copy(src, recursive) {
    super.copy(src, recursive);
    this.left = src.left; this.right = src.right; this.top = src.top; this.bottom = src.bottom;
    this.near = src.near; this.far = src.far;
    this.view = src.view ? { ...src.view } : null;
    return this;
  }
  updateProjectionMatrix() {
    const dx = (this.right - this.left) / (2 * this.zoom), dy = (this.top - this.bottom) / (2 * this.zoom);
    const cx = (this.right + this.left) / 2, cy = (this.top + this.bottom) / 2;
    this.projectionMatrix.makeOrthographic(cx - dx, cx + dx, cy + dy, cy - dy, this.near, this.far, this.coordinateSystem, this._reversedDepth);
    this.projectionMatrixInverse.copy(this.projectionMatrix).invert();
  }
}

export class LightShadow {
  constructor(camera = new OrthographicCamera(-5, 5, 5, -5, 0.5, 500)) {
    this.camera = camera;
    this.bias = 0; this.normalBias = 0; this.radius = 1;
    this.intensity = 1;
    this.mapSize = new Vector2(512, 512);
    this.map = null; this.matrix = new Matrix4();
  }
  dispose() { this.map?.dispose?.(); }
}

export class DirectionalLightShadow extends LightShadow {
  constructor() {
    super(new OrthographicCamera(-5, 5, 5, -5, 0.5, 500));
    this.isDirectionalLightShadow = true;
  }
}

export class Light extends Object3D {
  constructor(color = 0xffffff, intensity = 1) {
    super();
    this.isLight = true; this.type = 'Light';
    this.color = new Color(color);
    this.intensity = intensity;
    this.cookie = null;
    this.cookieIntensity = 1;
    this.cookieSize = null;
    this.cookieMatrix = null;
    this.ies = null;
    this.iesIntensityScale = 1;
  }
  dispose() {}
}
export class AmbientLight extends Light { constructor(c, i) { super(c, i); this.isAmbientLight = true; this.type = 'AmbientLight'; } }
export class HemisphereLight extends Light {
  constructor(skyColor, groundColor = 0x444444, intensity = 1) {
    super(skyColor, intensity);
    this.isHemisphereLight = true; this.type = 'HemisphereLight';
    this.groundColor = new Color(groundColor);
    this.position.set(0, 1, 0);
  }
}
export class DirectionalLight extends Light {
  constructor(c, i) {
    super(c, i);
    this.isDirectionalLight = true; this.type = 'DirectionalLight';
    this.position.set(0, 1, 0);
    this.target = new Object3D();
    this.shadow = new DirectionalLightShadow();
  }
}
export class PointLight extends Light {
  constructor(c, i, distance = 0, decay = 2) {
    super(c, i);
    this.isPointLight = true; this.type = 'PointLight';
    this.distance = distance; this.decay = decay;
    this.shadow = new LightShadow(new PerspectiveCamera(90, 1, 0.5, 500));
  }
}
export class SpotLight extends Light {
  constructor(c, i, distance = 0, angle = Math.PI / 3, penumbra = 0, decay = 2) {
    super(c, i);
    this.isSpotLight = true; this.type = 'SpotLight';
    this.position.set(0, 1, 0);
    this.target = new Object3D();
    this.distance = distance; this.angle = angle; this.penumbra = penumbra; this.decay = decay;
    this.map = null;
    this.shadow = new LightShadow(new PerspectiveCamera(50, 1, 0.5, 500));
  }
}
export class RectAreaLight extends Light {
  constructor(c, i, width = 10, height = 10) {
    super(c, i);
    this.isRectAreaLight = true; this.type = 'RectAreaLight';
    this.width = width; this.height = height;
  }
}

export class Box3Helper extends LineSegments {
  constructor(box = new Box3(), color = 0xffff00) {
    const indices = new Uint16Array([0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7]);
    const positions = [1, 1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, -1, 1, -1, -1];
    const geometry = new BufferGeometry();
    geometry.setIndex(new BufferAttribute(indices, 1));
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    super(geometry, new LineBasicMaterial({ color, toneMapped: false }));
    this.type = 'Box3Helper';
    this.box = box;
    this.geometry.computeBoundingSphere();
  }
  updateMatrixWorld(force) {
    const box = this.box;
    if (box.isEmpty()) return;
    box.getCenter(this.position);
    box.getSize(this.scale);
    this.scale.multiplyScalar(0.5);
    super.updateMatrixWorld(force);
  }
  dispose() {
    this.geometry.dispose();
    this.material.dispose();
  }
}

export class AxesHelper extends LineSegments {
  constructor(size = 1) {
    const vertices = [0, 0, 0, size, 0, 0, 0, 0, 0, 0, size, 0, 0, 0, 0, 0, 0, size];
    const colors = [1, 0, 0, 1, 0.6, 0, 0, 1, 0, 0.6, 1, 0, 0, 0, 1, 0, 0.6, 1];
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(vertices, 3));
    geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
    super(geometry, new LineBasicMaterial({ vertexColors: true, toneMapped: false }));
    this.type = 'AxesHelper';
  }
  setColors(xAxisColor, yAxisColor, zAxisColor) {
    const c = new Color();
    const arr = this.geometry.attributes.color.array;
    c.set(xAxisColor); c.toArray(arr, 0); c.toArray(arr, 3);
    c.set(yAxisColor); c.toArray(arr, 6); c.toArray(arr, 9);
    c.set(zAxisColor); c.toArray(arr, 12); c.toArray(arr, 15);
    this.geometry.attributes.color.needsUpdate = true;
    return this;
  }
  dispose() {
    this.geometry.dispose();
    this.material.dispose();
  }
}

export class ArrowHelper extends Object3D {
  constructor(dir = new Vector3(0, 0, 1), origin = new Vector3(0, 0, 0), length = 1, color = 0xffff00, headLength = length * 0.2, headWidth = headLength * 0.2) {
    super();
    this.type = 'ArrowHelper';
    const lineGeom = new BufferGeometry();
    lineGeom.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 0, 1, 0], 3));
    const coneGeom = new CylinderGeometry(0, 0.5, 1, 5, 1);
    coneGeom.translate(0, -0.5, 0);
    this.position.copy(origin);
    this.line = new Line(lineGeom, new LineBasicMaterial({ color, toneMapped: false }));
    this.line.matrixAutoUpdate = false;
    this.add(this.line);
    this.cone = new Mesh(coneGeom, new MeshBasicMaterial({ color, toneMapped: false }));
    this.cone.matrixAutoUpdate = false;
    this.add(this.cone);
    this.setDirection(dir);
    this.setLength(length, headLength, headWidth);
  }
  setDirection(dir) {
    if (dir.y > 0.99999) {
      this.quaternion.set(0, 0, 0, 1);
    } else if (dir.y < -0.99999) {
      this.quaternion.set(1, 0, 0, 0);
    } else {
      const axis = _v1.set(dir.z, 0, -dir.x).normalize();
      const radians = Math.acos(MathUtils.clamp(dir.y, -1, 1));
      this.quaternion.setFromAxisAngle(axis, radians);
    }
  }
  setLength(length, headLength = length * 0.2, headWidth = headLength * 0.2) {
    this.line.scale.set(1, Math.max(0.0001, length - headLength), 1);
    this.line.updateMatrix();
    this.cone.scale.set(headWidth, headLength, headWidth);
    this.cone.position.y = length;
    this.cone.updateMatrix();
  }
  setColor(color) {
    this.line.material.color.set(color);
    this.cone.material.color.set(color);
  }
  dispose() {
    this.line.geometry.dispose();
    this.line.material.dispose();
    this.cone.geometry.dispose();
    this.cone.material.dispose();
  }
}

const _xAxis = new Vector3(1, 0, 0), _yAxis = new Vector3(0, 1, 0), _zAxis = new Vector3(0, 0, 1);
const _v1 = new Vector3(), _v2 = new Vector3(), _pos = new Vector3(), _target = new Vector3(), _scale = new Vector3();
const _q1 = new Quaternion(), _m1 = new Matrix4(), _idMat = new Matrix4();
