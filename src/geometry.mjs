// Three.js r187 spec-compatible BufferAttribute, BufferGeometry, InstancedBufferGeometry & procedural shapes.
import { StaticDrawUsage } from './constants.mjs';
import {
  Box3, CatmullRomCurve3, CubicBezierCurve, CubicBezierCurve3, Curve, EventDispatcher,
  LineCurve3, Matrix3, Matrix4, MathUtils, NURBSCurve, QuadraticBezierCurve,
  QuadraticBezierCurve3, ShapeUtils, Sphere, Vector2, Vector3,
} from './math.mjs';

export {
  CatmullRomCurve3, CubicBezierCurve, CubicBezierCurve3, Curve,
  LineCurve3, NURBSCurve, QuadraticBezierCurve, QuadraticBezierCurve3,
};

let _geomId = 1;

export class BufferAttribute {
  constructor(array, itemSize, normalized = false) {
    this.isBufferAttribute = true;
    this.name = '';
    this.array = array;
    this.itemSize = itemSize;
    this.count = array ? Math.floor(array.length / itemSize) : 0;
    this.normalized = Boolean(normalized);
    this.usage = StaticDrawUsage;
    this.updateRanges = [];
    this.gpuType = 0;
    this.version = 0;
  }
  set needsUpdate(v) { if (v) this.version++; }
  addUpdateRange(start, count) { this.updateRanges.push({ start, count }); }
  clearUpdateRanges() { this.updateRanges.length = 0; }
  setUsage(u) { this.usage = u; return this; }
  copy(src) {
    this.name = src.name; this.array = new src.array.constructor(src.array);
    this.itemSize = src.itemSize; this.count = src.count; this.normalized = src.normalized;
    this.usage = src.usage; return this;
  }
  clone() { return new this.constructor(new this.array.constructor(this.array), this.itemSize, this.normalized); }
  getX(i) { const v = this.array[i * this.itemSize]; return this.normalized ? MathUtils.denormalize(v, this.array) : v; }
  setX(i, v) { this.array[i * this.itemSize] = this.normalized ? MathUtils.normalize(v, this.array) : v; return this; }
  getY(i) { const v = this.array[i * this.itemSize + 1]; return this.normalized ? MathUtils.denormalize(v, this.array) : v; }
  setY(i, v) { this.array[i * this.itemSize + 1] = this.normalized ? MathUtils.normalize(v, this.array) : v; return this; }
  getZ(i) { const v = this.array[i * this.itemSize + 2]; return this.normalized ? MathUtils.denormalize(v, this.array) : v; }
  setZ(i, v) { this.array[i * this.itemSize + 2] = this.normalized ? MathUtils.normalize(v, this.array) : v; return this; }
  getW(i) { const v = this.array[i * this.itemSize + 3]; return this.normalized ? MathUtils.denormalize(v, this.array) : v; }
  setW(i, v) { this.array[i * this.itemSize + 3] = this.normalized ? MathUtils.normalize(v, this.array) : v; return this; }
  setXY(i, x, y) { const o = i * this.itemSize; this.array[o] = x; this.array[o + 1] = y; return this; }
  setXYZ(i, x, y, z) { const o = i * this.itemSize; this.array[o] = x; this.array[o + 1] = y; this.array[o + 2] = z; return this; }
  setXYZW(i, x, y, z, w) { const o = i * this.itemSize; this.array[o] = x; this.array[o + 1] = y; this.array[o + 2] = z; this.array[o + 3] = w; return this; }
  set(value, offset = 0) { this.array.set(value, offset); return this; }
  applyMatrix4(m) {
    const v = new Vector3();
    for (let i = 0; i < this.count; i++) { v.fromBufferAttribute(this, i).applyMatrix4(m); this.setXYZ(i, v.x, v.y, v.z); }
    return this;
  }
  applyNormalMatrix(m) {
    const v = new Vector3();
    for (let i = 0; i < this.count; i++) { v.fromBufferAttribute(this, i).applyNormalMatrix(m); this.setXYZ(i, v.x, v.y, v.z); }
    return this;
  }
}

export class Float32BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Float32Array ? a : new Float32Array(a), s, n); } }
export class Float16BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Uint16Array ? a : new Uint16Array(a), s, n); } }
export class Uint16BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Uint16Array ? a : new Uint16Array(a), s, n); } }
export class Uint32BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Uint32Array ? a : new Uint32Array(a), s, n); } }
export class Int32BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Int32Array ? a : new Int32Array(a), s, n); } }
export class Int16BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Int16Array ? a : new Int16Array(a), s, n); } }
export class Int8BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Int8Array ? a : new Int8Array(a), s, n); } }
export class Uint8BufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Uint8Array ? a : new Uint8Array(a), s, n); } }
export class Uint8ClampedBufferAttribute extends BufferAttribute { constructor(a, s, n) { super(a instanceof Uint8ClampedArray ? a : new Uint8ClampedArray(a), s, n); } }

export class InstancedBufferAttribute extends BufferAttribute {
  constructor(array, itemSize, normalized = false, meshPerAttribute = 1) {
    super(array, itemSize, normalized);
    this.isInstancedBufferAttribute = true;
    this.meshPerAttribute = meshPerAttribute;
  }
  clone() { return new InstancedBufferAttribute(new this.array.constructor(this.array), this.itemSize, this.normalized, this.meshPerAttribute); }
}

export class StorageBufferAttribute extends BufferAttribute {
  constructor(countOrArr, itemSize, typeClass = Float32Array) {
    const arr = ArrayBuffer.isView(countOrArr) ? countOrArr : new typeClass(countOrArr * itemSize);
    super(arr, itemSize, false);
    this.isStorageBufferAttribute = true;
  }
}

export class StorageInstancedBufferAttribute extends InstancedBufferAttribute {
  constructor(countOrArr, itemSize, typeClass = Float32Array) {
    const arr = ArrayBuffer.isView(countOrArr) ? countOrArr : new typeClass(countOrArr * itemSize);
    super(arr, itemSize, false, 1);
    this.isStorageBufferAttribute = true;
  }
}

export class InterleavedBuffer {
  constructor(array, stride) {
    this.isInterleavedBuffer = true;
    this.array = array;
    this.stride = stride;
    this.count = array ? Math.floor(array.length / stride) : 0;
    this.usage = StaticDrawUsage;
    this.updateRanges = [];
    this.version = 0;
  }
  set needsUpdate(v) { if (v) this.version++; }
  addUpdateRange(start, count) { this.updateRanges.push({ start, count }); }
  clearUpdateRanges() { this.updateRanges.length = 0; }
}

export class InterleavedBufferAttribute {
  constructor(data, itemSize, offset, normalized = false) {
    this.isInterleavedBufferAttribute = true;
    this.data = data; this.itemSize = itemSize; this.offset = offset; this.normalized = normalized;
  }
  get count() { return this.data.count; }
  get array() { return this.data.array; }
  getX(i) { return this.data.array[i * this.data.stride + this.offset]; }
  getY(i) { return this.data.array[i * this.data.stride + this.offset + 1]; }
  getZ(i) { return this.data.array[i * this.data.stride + this.offset + 2]; }
  getW(i) { return this.data.array[i * this.data.stride + this.offset + 3]; }
  setXYZ(i, x, y, z) { const o = i * this.data.stride + this.offset; this.data.array[o] = x; this.data.array[o + 1] = y; this.data.array[o + 2] = z; return this; }
}

export class BufferGeometry extends EventDispatcher {
  constructor() {
    super();
    this.isBufferGeometry = true;
    this.id = _geomId++;
    this.uuid = MathUtils.generateUUID();
    this.name = '';
    this.type = 'BufferGeometry';
    this.index = null;
    this.attributes = Object.create(null);
    this.morphAttributes = Object.create(null);
    this.morphTargetsRelative = false;
    this.groups = [];
    this.boundingBox = null;
    this.boundingSphere = null;
    this.drawRange = { start: 0, count: Infinity };
    this.userData = {};
    this._g4Cache = null;
    this._bvhCache = null;
  }
  getIndex() { return this.index; }
  setIndex(idx) {
    if (Array.isArray(idx)) {
      const mx = idx.reduce((a, b) => (b > a ? b : a), 0);
      this.index = new BufferAttribute(mx > 65535 ? new Uint32Array(idx) : new Uint16Array(idx), 1);
    } else {
      this.index = idx;
    }
    this._g4Cache = null; this._bvhCache = null;
    return this;
  }
  setAttribute(name, attr) { this.attributes[name] = attr; this._g4Cache = null; if (name === 'position') this._bvhCache = null; return this; }
  getAttribute(name) { return this.attributes[name]; }
  deleteAttribute(name) { delete this.attributes[name]; this._g4Cache = null; return this; }
  hasAttribute(name) { return this.attributes[name] !== undefined; }
  addGroup(start, count, materialIndex = 0) { this.groups.push({ start, count, materialIndex }); this._g4Cache = null; }
  clearGroups() { this.groups.length = 0; this._g4Cache = null; }
  setDrawRange(start, count) { this.drawRange.start = start; this.drawRange.count = count; }

  applyMatrix4(m) {
    const pos = this.attributes.position;
    if (pos) { pos.applyMatrix4(m); pos.needsUpdate = true; }
    const nrm = this.attributes.normal;
    if (nrm) { nrm.applyNormalMatrix(new Matrix3().getNormalMatrix(m)); nrm.needsUpdate = true; }
    if (this.boundingBox) this.computeBoundingBox();
    if (this.boundingSphere) this.computeBoundingSphere();
    this._g4Cache = null; this._bvhCache = null;
    return this;
  }
  translate(x, y, z) { return this.applyMatrix4(new Matrix4().makeTranslation(x, y, z)); }
  rotateX(a) { return this.applyMatrix4(new Matrix4().makeRotationX(a)); }
  rotateY(a) { return this.applyMatrix4(new Matrix4().makeRotationY(a)); }
  rotateZ(a) { return this.applyMatrix4(new Matrix4().makeRotationZ(a)); }
  scale(x, y, z) { return this.applyMatrix4(new Matrix4().makeScale(x, y, z)); }
  center() {
    this.computeBoundingBox();
    const c = this.boundingBox.getCenter(new Vector3()).negate();
    return this.translate(c.x, c.y, c.z);
  }

  computeBoundingBox() {
    if (!this.boundingBox) this.boundingBox = new Box3();
    const pos = this.attributes.position;
    if (pos) this.boundingBox.setFromBufferAttribute(pos);
    else this.boundingBox.makeEmpty();
    return this.boundingBox;
  }
  computeBoundingSphere() {
    if (!this.boundingSphere) this.boundingSphere = new Sphere();
    const pos = this.attributes.position;
    if (!pos || pos.count === 0) { this.boundingSphere.makeEmpty(); return this.boundingSphere; }
    const box = this.computeBoundingBox();
    const c = box.getCenter(this.boundingSphere.center);
    let maxR2 = 0;
    const v = new Vector3();
    for (let i = 0; i < pos.count; i++) { v.fromBufferAttribute(pos, i); maxR2 = Math.max(maxR2, c.distanceToSquared(v)); }
    this.boundingSphere.radius = Math.sqrt(maxR2);
    return this.boundingSphere;
  }

  computeVertexNormals() {
    const pos = this.attributes.position;
    if (!pos) return;
    const vc = pos.count, nrm = new Float32Array(vc * 3);
    const idx = this.index?.array;
    const triCount = idx ? Math.floor(idx.length / 3) : Math.floor(vc / 3);
    for (let t = 0; t < triCount; t++) {
      const a = idx ? idx[t * 3] : t * 3, b = idx ? idx[t * 3 + 1] : t * 3 + 1, c = idx ? idx[t * 3 + 2] : t * 3 + 2;
      const ax = pos.getX(a), ay = pos.getY(a), az = pos.getZ(a);
      const abx = pos.getX(b) - ax, aby = pos.getY(b) - ay, abz = pos.getZ(b) - az;
      const acx = pos.getX(c) - ax, acy = pos.getY(c) - ay, acz = pos.getZ(c) - az;
      const nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
      nrm[a * 3] += nx; nrm[a * 3 + 1] += ny; nrm[a * 3 + 2] += nz;
      nrm[b * 3] += nx; nrm[b * 3 + 1] += ny; nrm[b * 3 + 2] += nz;
      nrm[c * 3] += nx; nrm[c * 3 + 1] += ny; nrm[c * 3 + 2] += nz;
    }
    for (let i = 0; i < vc; i++) {
      const o = i * 3, l = Math.hypot(nrm[o], nrm[o + 1], nrm[o + 2]);
      if (l > 1e-12) { nrm[o] /= l; nrm[o + 1] /= l; nrm[o + 2] /= l; } else { nrm[o + 1] = 1; }
    }
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
  }

  computeTangents() {
    const pos = this.attributes.position, nrm = this.attributes.normal, uv = this.attributes.uv;
    if (!pos || !nrm || !uv) return;
    const vc = pos.count, tan1 = new Float32Array(vc * 3), tan2 = new Float32Array(vc * 3), out = new Float32Array(vc * 4);
    const idx = this.index?.array, triCount = idx ? Math.floor(idx.length / 3) : Math.floor(vc / 3);
    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx[t * 3] : t * 3, i1 = idx ? idx[t * 3 + 1] : t * 3 + 1, i2 = idx ? idx[t * 3 + 2] : t * 3 + 2;
      const x1 = pos.getX(i1) - pos.getX(i0), y1 = pos.getY(i1) - pos.getY(i0), z1 = pos.getZ(i1) - pos.getZ(i0);
      const x2 = pos.getX(i2) - pos.getX(i0), y2 = pos.getY(i2) - pos.getY(i0), z2 = pos.getZ(i2) - pos.getZ(i0);
      const s1 = uv.getX(i1) - uv.getX(i0), t1 = uv.getY(i1) - uv.getY(i0);
      const s2 = uv.getX(i2) - uv.getX(i0), t2 = uv.getY(i2) - uv.getY(i0);
      const d = s1 * t2 - s2 * t1;
      if (Math.abs(d) < 1e-10) continue;
      const r = 1 / d;
      const sx = (t2 * x1 - t1 * x2) * r, sy = (t2 * y1 - t1 * y2) * r, sz = (t2 * z1 - t1 * z2) * r;
      const tx = (s1 * x2 - s2 * x1) * r, ty = (s1 * y2 - s2 * y1) * r, tz = (s1 * z2 - s2 * z1) * r;
      for (const k of [i0, i1, i2]) {
        tan1[k * 3] += sx; tan1[k * 3 + 1] += sy; tan1[k * 3 + 2] += sz;
        tan2[k * 3] += tx; tan2[k * 3 + 1] += ty; tan2[k * 3 + 2] += tz;
      }
    }
    for (let i = 0; i < vc; i++) {
      const nx = nrm.getX(i), ny = nrm.getY(i), nz = nrm.getZ(i);
      const tx = tan1[i * 3], ty = tan1[i * 3 + 1], tz = tan1[i * 3 + 2];
      const dot = nx * tx + ny * ty + nz * tz;
      let ox = tx - nx * dot, oy = ty - ny * dot, oz = tz - nz * dot;
      const l = Math.hypot(ox, oy, oz) || 1;
      ox /= l; oy /= l; oz /= l;
      const cx = ny * tz - nz * ty, cy = nz * tx - nx * tz, cz = nx * ty - ny * tx;
      const w = (cx * tan2[i * 3] + cy * tan2[i * 3 + 1] + cz * tan2[i * 3 + 2]) < 0 ? -1 : 1;
      out[i * 4] = ox; out[i * 4 + 1] = oy; out[i * 4 + 2] = oz; out[i * 4 + 3] = w;
    }
    this.setAttribute('tangent', new Float32BufferAttribute(out, 4));
  }

  toNonIndexed() {
    if (!this.index) return this.clone();
    const g = new BufferGeometry(), idx = this.index.array, n = idx.length;
    for (const [k, a] of Object.entries(this.attributes)) {
      const s = a.itemSize, dst = new a.array.constructor(n * s);
      for (let i = 0; i < n; i++) {
        const src = idx[i] * s;
        for (let c = 0; c < s; c++) dst[i * s + c] = a.array[src + c];
      }
      g.setAttribute(k, new BufferAttribute(dst, s, a.normalized));
    }
    return g;
  }

  copy(src) {
    this.name = src.name;
    this.index = src.index ? src.index.clone() : null;
    this.attributes = Object.create(null);
    for (const [k, a] of Object.entries(src.attributes)) this.attributes[k] = a.clone();
    this.morphAttributes = Object.create(null);
    for (const [k, list] of Object.entries(src.morphAttributes)) this.morphAttributes[k] = list.map((a) => a.clone());
    this.morphTargetsRelative = src.morphTargetsRelative;
    this.groups = src.groups.map((g) => ({ ...g }));
    this.boundingBox = src.boundingBox?.clone() ?? null;
    this.boundingSphere = src.boundingSphere?.clone() ?? null;
    this.drawRange = { ...src.drawRange };
    return this;
  }
  clone() { return new BufferGeometry().copy(this); }
  dispose() { this._g4Cache = null; this._bvhCache = null; this.dispatchEvent({ type: 'dispose' }); }
}

export class InstancedBufferGeometry extends BufferGeometry {
  constructor() {
    super();
    this.isInstancedBufferGeometry = true;
    this.type = 'InstancedBufferGeometry';
    this.instanceCount = Infinity;
  }
}

function makeIndexed(pos, nrm, uv, idx) {
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uv, 2));
  g.setIndex(idx.length > 65535 ? new Uint32BufferAttribute(idx, 1) : new Uint16BufferAttribute(idx, 1));
  return g;
}

export class BoxGeometry extends BufferGeometry {
  constructor(width = 1, height = 1, depth = 1, ws = 1, hs = 1, ds = 1) {
    super();
    this.type = 'BoxGeometry';
    this.parameters = { width, height, depth, widthSegments: ws, heightSegments: hs, depthSegments: ds };
    const pos = [], nrm = [], uv = [], idx = [];
    let vc = 0;
    const plane = (u, v, w, ud, vd, wLen, hLen, dLen, gx, gy, matIdx) => {
      const segW = wLen / gx, segH = hLen / gy, hw = wLen / 2, hh = hLen / 2, hd = dLen / 2;
      const base = vc, start = idx.length;
      const vec = [0, 0, 0];
      for (let iy = 0; iy <= gy; iy++) {
        const y = iy * segH - hh;
        for (let ix = 0; ix <= gx; ix++) {
          const x = ix * segW - hw;
          vec[u] = x * ud; vec[v] = y * vd; vec[w] = hd; pos.push(vec[0], vec[1], vec[2]);
          vec[u] = 0; vec[v] = 0; vec[w] = dLen > 0 ? 1 : -1; nrm.push(vec[0], vec[1], vec[2]);
          uv.push(ix / gx, 1 - iy / gy);
          vc++;
        }
      }
      for (let iy = 0; iy < gy; iy++) for (let ix = 0; ix < gx; ix++) {
        const a = base + ix + (gx + 1) * iy, b = base + ix + (gx + 1) * (iy + 1);
        const c = base + (ix + 1) + (gx + 1) * (iy + 1), d = base + (ix + 1) + (gx + 1) * iy;
        idx.push(a, b, d, b, c, d);
      }
      this.addGroup(start, idx.length - start, matIdx);
    };
    plane(2, 1, 0, -1, -1, depth, height, width, ds, hs, 0);
    plane(2, 1, 0, 1, -1, depth, height, -width, ds, hs, 1);
    plane(0, 2, 1, 1, 1, width, depth, height, ws, ds, 2);
    plane(0, 2, 1, 1, -1, width, depth, -height, ws, ds, 3);
    plane(0, 1, 2, 1, -1, width, height, depth, ws, hs, 4);
    plane(0, 1, 2, -1, -1, width, height, -depth, ws, hs, 5);
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class PlaneGeometry extends BufferGeometry {
  constructor(width = 1, height = 1, ws = 1, hs = 1) {
    super();
    this.type = 'PlaneGeometry';
    this.parameters = { width, height, widthSegments: ws, heightSegments: hs };
    const hw = width / 2, hh = height / 2, pos = [], nrm = [], uv = [], idx = [];
    for (let iy = 0; iy <= hs; iy++) {
      const y = (iy / hs) * height - hh;
      for (let ix = 0; ix <= ws; ix++) {
        pos.push((ix / ws) * width - hw, -y, 0);
        nrm.push(0, 0, 1);
        uv.push(ix / ws, 1 - iy / hs);
      }
    }
    for (let iy = 0; iy < hs; iy++) for (let ix = 0; ix < ws; ix++) {
      const a = ix + (ws + 1) * iy, b = ix + (ws + 1) * (iy + 1), c = ix + 1 + (ws + 1) * (iy + 1), d = ix + 1 + (ws + 1) * iy;
      idx.push(a, b, d, b, c, d);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class SphereGeometry extends BufferGeometry {
  constructor(radius = 1, ws = 32, hs = 16, phiStart = 0, phiLength = Math.PI * 2, thetaStart = 0, thetaLength = Math.PI) {
    super();
    this.type = 'SphereGeometry';
    this.parameters = { radius, widthSegments: ws, heightSegments: hs };
    ws = Math.max(3, Math.floor(ws)); hs = Math.max(2, Math.floor(hs));
    const pos = [], nrm = [], uv = [], idx = [];
    for (let iy = 0; iy <= hs; iy++) {
      const v = iy / hs, th = thetaStart + v * thetaLength, st = Math.sin(th), ct = Math.cos(th);
      for (let ix = 0; ix <= ws; ix++) {
        const u = ix / ws, ph = phiStart + u * phiLength;
        const nx = -Math.cos(ph) * st, ny = ct, nz = Math.sin(ph) * st;
        pos.push(nx * radius, ny * radius, nz * radius);
        nrm.push(nx, ny, nz);
        uv.push(u, 1 - v);
      }
    }
    for (let iy = 0; iy < hs; iy++) for (let ix = 0; ix < ws; ix++) {
      const a = iy * (ws + 1) + ix + 1, b = iy * (ws + 1) + ix, c = (iy + 1) * (ws + 1) + ix, d = (iy + 1) * (ws + 1) + ix + 1;
      if (iy !== 0 || thetaStart > 0) idx.push(a, b, d);
      if (iy !== hs - 1 || thetaStart + thetaLength < Math.PI) idx.push(b, c, d);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class CylinderGeometry extends BufferGeometry {
  constructor(rt = 1, rb = 1, h = 1, rs = 32, hs = 1, openEnded = false, ts = 0, tl = Math.PI * 2) {
    super();
    this.type = 'CylinderGeometry';
    this.parameters = { radiusTop: rt, radiusBottom: rb, height: h, radialSegments: rs, heightSegments: hs, openEnded };
    const pos = [], nrm = [], uv = [], idx = [], hh = h / 2, slope = (rb - rt) / h;
    for (let y = 0; y <= hs; y++) {
      const v = y / hs, r = v * (rb - rt) + rt;
      for (let x = 0; x <= rs; x++) {
        const u = x / rs, th = u * tl + ts, st = Math.sin(th), ct = Math.cos(th);
        pos.push(r * st, -v * h + hh, r * ct);
        const l = Math.hypot(st, slope, ct) || 1;
        nrm.push(st / l, slope / l, ct / l);
        uv.push(u, 1 - v);
      }
    }
    for (let x = 0; x < rs; x++) for (let y = 0; y < hs; y++) {
      const a = y * (rs + 1) + x, b = (y + 1) * (rs + 1) + x, c = (y + 1) * (rs + 1) + x + 1, d = y * (rs + 1) + x + 1;
      idx.push(a, b, d, b, c, d);
    }
    this.addGroup(0, idx.length, 0);
    const cap = (top) => {
      const r = top ? rt : rb; if (r <= 0) return;
      const capStart = idx.length;
      const ci = pos.length / 3, sign = top ? 1 : -1;
      pos.push(0, hh * sign, 0); nrm.push(0, sign, 0); uv.push(0.5, 0.5);
      const start = pos.length / 3;
      for (let x = 0; x <= rs; x++) {
        const th = (x / rs) * tl + ts, st = Math.sin(th), ct = Math.cos(th);
        pos.push(r * st, hh * sign, r * ct); nrm.push(0, sign, 0); uv.push(st * 0.5 + 0.5, ct * 0.5 * sign + 0.5);
      }
      for (let x = 0; x < rs; x++) idx.push(top ? start + x : start + x + 1, top ? start + x + 1 : start + x, ci);
      this.addGroup(capStart, idx.length - capStart, top ? 1 : 2);
    };
    if (!openEnded) { cap(true); cap(false); }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class ConeGeometry extends CylinderGeometry {
  constructor(radius = 1, height = 1, rs = 32, hs = 1, openEnded = false, ts = 0, tl = Math.PI * 2) {
    super(0, radius, height, rs, hs, openEnded, ts, tl);
    this.type = 'ConeGeometry';
  }
}

export class TorusGeometry extends BufferGeometry {
  constructor(R = 1, r = 0.4, rs = 12, ts = 48, arc = Math.PI * 2) {
    super();
    this.type = 'TorusGeometry';
    const pos = [], nrm = [], uv = [], idx = [];
    for (let j = 0; j <= rs; j++) for (let i = 0; i <= ts; i++) {
      const u = (i / ts) * arc, v = (j / rs) * Math.PI * 2;
      const cx = R * Math.cos(u), cy = R * Math.sin(u);
      const x = (R + r * Math.cos(v)) * Math.cos(u), y = (R + r * Math.cos(v)) * Math.sin(u), z = r * Math.sin(v);
      pos.push(x, y, z);
      const nx = x - cx, ny = y - cy, nl = Math.hypot(nx, ny, z) || 1;
      nrm.push(nx / nl, ny / nl, z / nl);
      uv.push(i / ts, j / rs);
    }
    for (let j = 1; j <= rs; j++) for (let i = 1; i <= ts; i++) {
      const a = (ts + 1) * j + i - 1, b = (ts + 1) * (j - 1) + i - 1, c = (ts + 1) * (j - 1) + i, d = (ts + 1) * j + i;
      idx.push(a, b, d, b, c, d);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class TorusKnotGeometry extends BufferGeometry {
  constructor(radius = 1, tube = 0.4, ts = 64, rs = 8, p = 2, q = 3) {
    super();
    this.type = 'TorusKnotGeometry';
    const pt = (u, out) => {
      const cu = Math.cos(u), su = Math.sin(u), qp = (q / p) * u, cqp = Math.cos(qp);
      out.set(radius * (2 + cqp) * 0.5 * cu, radius * (2 + cqp) * 0.5 * su, radius * Math.sin(qp) * 0.5);
    };
    const pos = [], nrm = [], uv = [], idx = [], P1 = new Vector3(), P2 = new Vector3(), B = new Vector3(), T = new Vector3(), N = new Vector3();
    for (let i = 0; i <= ts; i++) {
      const u = (i / ts) * p * Math.PI * 2;
      pt(u, P1); pt(u + 0.01, P2);
      T.subVectors(P2, P1); N.addVectors(P2, P1); B.crossVectors(T, N); N.crossVectors(B, T);
      B.normalize(); N.normalize();
      for (let j = 0; j <= rs; j++) {
        const v = (j / rs) * Math.PI * 2, cx = -tube * Math.cos(v), cy = tube * Math.sin(v);
        const vx = P1.x + cx * N.x + cy * B.x, vy = P1.y + cx * N.y + cy * B.y, vz = P1.z + cx * N.z + cy * B.z;
        pos.push(vx, vy, vz);
        const nl = Math.hypot(vx - P1.x, vy - P1.y, vz - P1.z) || 1;
        nrm.push((vx - P1.x) / nl, (vy - P1.y) / nl, (vz - P1.z) / nl);
        uv.push(i / ts, j / rs);
      }
    }
    for (let j = 1; j <= ts; j++) for (let i = 1; i <= rs; i++) {
      const a = (rs + 1) * (j - 1) + (i - 1), b = (rs + 1) * j + (i - 1), c = (rs + 1) * j + i, d = (rs + 1) * (j - 1) + i;
      idx.push(a, b, d, b, c, d);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class CircleGeometry extends BufferGeometry {
  constructor(radius = 1, segs = 32, ts = 0, tl = Math.PI * 2) {
    super();
    this.type = 'CircleGeometry';
    const pos = [0, 0, 0], nrm = [0, 0, 1], uv = [0.5, 0.5], idx = [];
    for (let s = 0; s <= segs; s++) {
      const a = ts + (s / segs) * tl, c = Math.cos(a), sn = Math.sin(a);
      pos.push(radius * c, radius * sn, 0); nrm.push(0, 0, 1); uv.push((c + 1) / 2, (sn + 1) / 2);
      if (s > 0) idx.push(s, s + 1, 0);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class RingGeometry extends BufferGeometry {
  constructor(ir = 0.5, or = 1, ts = 32, ps = 1, t0 = 0, tl = Math.PI * 2) {
    super();
    this.type = 'RingGeometry';
    const pos = [], nrm = [], uv = [], idx = [];
    for (let j = 0; j <= ps; j++) {
      const r = ir + (or - ir) * (j / ps);
      for (let i = 0; i <= ts; i++) {
        const a = t0 + (i / ts) * tl, x = r * Math.cos(a), y = r * Math.sin(a);
        pos.push(x, y, 0); nrm.push(0, 0, 1); uv.push((x / or + 1) / 2, (y / or + 1) / 2);
      }
    }
    for (let j = 0; j < ps; j++) for (let i = 0; i < ts; i++) {
      const a = j * (ts + 1) + i, b = a + ts + 1, c = b + 1, d = a + 1;
      idx.push(a, b, d, b, c, d);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class PolyhedronGeometry extends BufferGeometry {
  constructor(vertices = [], indices = [], radius = 1, detail = 0) {
    super();
    this.type = 'PolyhedronGeometry';
    this.parameters = { vertices, indices, radius, detail };

    const vertexBuffer = [];
    const uvBuffer = [];
    const getVert = (i) => new Vector3(vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2]);

    const pushVert = (v) => {
      const p = v.clone().normalize().multiplyScalar(radius);
      vertexBuffer.push(p.x, p.y, p.z);
      const u = Math.atan2(p.z, -p.x) / (2 * Math.PI) + 0.5;
      const vCoord = Math.atan2(-p.y, Math.sqrt(p.x * p.x + p.z * p.z)) / Math.PI + 0.5;
      uvBuffer.push(u, 1 - vCoord);
    };

    const subdivideFace = (a, b, c, cols) => {
      const grid = [];
      for (let i = 0; i <= cols; i++) {
        grid[i] = [];
        const aj = a.clone().lerp(c, i / cols);
        const bj = b.clone().lerp(c, i / cols);
        const rows = cols - i;
        for (let j = 0; j <= rows; j++) {
          grid[i][j] = (j === 0 && i === cols) ? aj : aj.clone().lerp(bj, rows === 0 ? 0 : j / rows);
        }
      }
      for (let i = 0; i < cols; i++) {
        for (let j = 0; j < 2 * (cols - i) - 1; j++) {
          const k = Math.floor(j / 2);
          if (j % 2 === 0) {
            pushVert(grid[i][k + 1]);
            pushVert(grid[i + 1][k]);
            pushVert(grid[i][k]);
          } else {
            pushVert(grid[i][k + 1]);
            pushVert(grid[i + 1][k + 1]);
            pushVert(grid[i + 1][k]);
          }
        }
      }
    };

    const cols = Math.max(1, Math.floor(detail) + 1);
    for (let i = 0; i < indices.length; i += 3) {
      subdivideFace(getVert(indices[i]), getVert(indices[i + 1]), getVert(indices[i + 2]), cols);
    }

    this.setAttribute('position', new Float32BufferAttribute(vertexBuffer, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uvBuffer, 2));
    if (detail === 0) {
      this.computeVertexNormals();
    } else {
      const nrm = new Float32Array(vertexBuffer.length);
      for (let i = 0; i < vertexBuffer.length; i += 3) {
        const l = Math.hypot(vertexBuffer[i], vertexBuffer[i + 1], vertexBuffer[i + 2]) || 1;
        nrm[i] = vertexBuffer[i] / l;
        nrm[i + 1] = vertexBuffer[i + 1] / l;
        nrm[i + 2] = vertexBuffer[i + 2] / l;
      }
      this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    }
  }
}

export class TetrahedronGeometry extends PolyhedronGeometry {
  constructor(radius = 1, detail = 0) {
    const vertices = [1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1];
    const indices = [2, 1, 0, 0, 3, 2, 1, 3, 0, 2, 3, 1];
    super(vertices, indices, radius, detail);
    this.type = 'TetrahedronGeometry';
    this.parameters = { radius, detail };
  }
}

export class OctahedronGeometry extends PolyhedronGeometry {
  constructor(radius = 1, detail = 0) {
    const vertices = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1];
    const indices = [0, 2, 4, 0, 4, 3, 0, 3, 5, 0, 5, 2, 1, 2, 5, 1, 5, 3, 1, 3, 4, 1, 4, 2];
    super(vertices, indices, radius, detail);
    this.type = 'OctahedronGeometry';
    this.parameters = { radius, detail };
  }
}

export class DodecahedronGeometry extends PolyhedronGeometry {
  constructor(radius = 1, detail = 0) {
    const t = (1 + Math.sqrt(5)) / 2;
    const r = 1 / t;
    const vertices = [
      -1, -1, -1, -1, -1, 1, -1, 1, -1, -1, 1, 1,
      1, -1, -1, 1, -1, 1, 1, 1, -1, 1, 1, 1,
      0, -r, -t, 0, -r, t, 0, r, -t, 0, r, t,
      -r, -t, 0, -r, t, 0, r, -t, 0, r, t, 0,
      -t, 0, -r, t, 0, -r, -t, 0, r, t, 0, r,
    ];
    const indices = [
      3, 11, 7, 3, 7, 15, 3, 15, 13,
      7, 19, 17, 7, 17, 6, 7, 6, 15,
      17, 4, 8, 17, 8, 10, 17, 10, 6,
      8, 0, 16, 8, 16, 2, 8, 2, 10,
      0, 12, 1, 0, 1, 18, 0, 18, 16,
      6, 10, 2, 6, 2, 13, 6, 13, 15,
      2, 16, 18, 2, 18, 3, 2, 3, 13,
      18, 1, 9, 18, 9, 11, 18, 11, 3,
      4, 14, 12, 4, 12, 0, 4, 0, 8,
      11, 9, 5, 11, 5, 19, 11, 19, 7,
      19, 5, 14, 19, 14, 4, 19, 4, 17,
      1, 12, 14, 1, 14, 5, 1, 5, 9,
    ];
    super(vertices, indices, radius, detail);
    this.type = 'DodecahedronGeometry';
    this.parameters = { radius, detail };
  }
}

export class IcosahedronGeometry extends PolyhedronGeometry {
  constructor(radius = 1, detail = 0) {
    const t = (1 + Math.sqrt(5)) / 2;
    const vertices = [
      -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0,
      0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t,
      t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1,
    ];
    const indices = [
      0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11,
      1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
      3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9,
      4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
    ];
    super(vertices, indices, radius, detail);
    this.type = 'IcosahedronGeometry';
    this.parameters = { radius, detail };
  }
}

export class CapsuleGeometry extends BufferGeometry {
  constructor(radius = 1, length = 1, capSegments = 4, radialSegments = 8, heightSegments = 1) {
    super();
    this.type = 'CapsuleGeometry';
    this.parameters = { radius, length, capSegments, radialSegments, heightSegments };
    const halfLen = length * 0.5;
    const cs = Math.max(1, Math.floor(capSegments));
    const rs = Math.max(3, Math.floor(radialSegments));
    const hs = Math.max(1, Math.floor(heightSegments));
    const profile = [];
    // Bottom hemisphere (-PI/2 to 0)
    for (let i = 0; i <= cs; i++) {
      const a = -Math.PI * 0.5 + (i / cs) * (Math.PI * 0.5);
      profile.push([Math.cos(a) * radius, Math.sin(a) * radius - halfLen, Math.cos(a), Math.sin(a)]);
    }
    // Cylinder middle segments
    for (let i = 1; i < hs; i++) {
      const y = -halfLen + (i / hs) * length;
      profile.push([radius, y, 1, 0]);
    }
    // Top hemisphere (0 to PI/2)
    for (let i = 0; i <= cs; i++) {
      const a = (i / cs) * (Math.PI * 0.5);
      profile.push([Math.cos(a) * radius, Math.sin(a) * radius + halfLen, Math.cos(a), Math.sin(a)]);
    }
    const pos = [], nrm = [], uv = [], idx = [];
    const rows = profile.length;
    for (let j = 0; j < rows; j++) {
      const [pr, py, nr, ny] = profile[j];
      const v = j / Math.max(1, rows - 1);
      for (let i = 0; i <= rs; i++) {
        const u = i / rs;
        const phi = u * Math.PI * 2;
        const sin = Math.sin(phi), cos = Math.cos(phi);
        pos.push(pr * sin, py, pr * cos);
        nrm.push(nr * sin, ny, nr * cos);
        uv.push(u, v);
      }
    }
    const stride = rs + 1;
    for (let j = 0; j < rows - 1; j++) {
      for (let i = 0; i < rs; i++) {
        const a = j * stride + i, b = a + stride, c = b + 1, d = a + 1;
        idx.push(a, d, b, b, d, c);
      }
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class TubeGeometry extends BufferGeometry {
  constructor(path, tubularSegments = 64, radius = 1, radialSegments = 8, closed = false) {
    super();
    this.type = 'TubeGeometry';
    this.parameters = { path, tubularSegments, radius, radialSegments, closed };
    const frames = path.computeFrenetFrames(tubularSegments, closed);
    const pos = [], nrm = [], uv = [], idx = [], P = new Vector3();
    for (let i = 0; i <= tubularSegments; i++) {
      const u = i / tubularSegments;
      path.getPointAt(u, P);
      const r = typeof radius === 'function' ? radius(u) : radius;
      const N = frames.normals[i], B = frames.binormals[i];
      for (let j = 0; j <= radialSegments; j++) {
        const v = (j / radialSegments) * Math.PI * 2, sin = Math.sin(v), cos = -Math.cos(v);
        const nx = cos * N.x + sin * B.x, ny = cos * N.y + sin * B.y, nz = cos * N.z + sin * B.z;
        nrm.push(nx, ny, nz); pos.push(P.x + r * nx, P.y + r * ny, P.z + r * nz); uv.push(u, j / radialSegments);
      }
    }
    for (let j = 1; j <= tubularSegments; j++) for (let i = 1; i <= radialSegments; i++) {
      const a = (radialSegments + 1) * (j - 1) + (i - 1), b = (radialSegments + 1) * j + (i - 1), c = (radialSegments + 1) * j + i, d = (radialSegments + 1) * (j - 1) + i;
      idx.push(a, b, d, b, c, d);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
  }
}

export class LatheGeometry extends BufferGeometry {
  constructor(points = [new Vector2(0, -0.5), new Vector2(0.5, 0), new Vector2(0, 0.5)], segs = 12, ps = 0, pl = Math.PI * 2) {
    super();
    this.type = 'LatheGeometry';
    const pos = [], uv = [], idx = [];
    for (let i = 0; i <= segs; i++) {
      const phi = ps + (i / segs) * pl, sin = Math.sin(phi), cos = Math.cos(phi);
      for (let j = 0; j < points.length; j++) {
        pos.push(points[j].x * sin, points[j].y, points[j].x * cos);
        uv.push(i / segs, j / Math.max(1, points.length - 1));
      }
    }
    for (let i = 0; i < segs; i++) for (let j = 0; j < points.length - 1; j++) {
      const base = j + i * points.length;
      idx.push(base, base + points.length, base + 1, base + points.length, base + points.length + 1, base + 1);
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
    this.computeVertexNormals();
  }
}

export class ExtrudeGeometry extends BufferGeometry {
  constructor(shapes, options = {}) {
    super();
    this.type = 'ExtrudeGeometry';
    const list = Array.isArray(shapes) ? shapes : [shapes];
    const depth = options.depth ?? 1;
    const pos = [], uv = [], idx = [];
    for (const sh of list) {
      const pts = sh.getPoints();
      if (pts.length > 1 && pts[0].equals(pts.at(-1))) pts.pop();
      if (pts.length < 3) continue;
      const faces = ShapeUtils.triangulateShape(pts);
      const b0 = pos.length / 3;
      for (const p of pts) { pos.push(p.x, p.y, 0); uv.push(p.x, p.y); }
      const b1 = pos.length / 3;
      for (const p of pts) { pos.push(p.x, p.y, depth); uv.push(p.x, p.y); }
      for (const [a, b, c] of faces) { idx.push(b0 + a, b0 + c, b0 + b, b1 + a, b1 + b, b1 + c); }
      for (let i = 0; i < pts.length; i++) {
        const j = (i + 1) % pts.length, s = pos.length / 3;
        pos.push(pts[i].x, pts[i].y, 0, pts[j].x, pts[j].y, 0, pts[j].x, pts[j].y, depth, pts[i].x, pts[i].y, depth);
        uv.push(0, 0, 1, 0, 1, 1, 0, 1);
        idx.push(s, s + 1, s + 2, s, s + 2, s + 3);
      }
    }
    this.setAttribute('position', new Float32BufferAttribute(pos, 3));
    this.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    this.setIndex(idx);
    this.computeVertexNormals();
  }
}

export class ShapeGeometry extends ExtrudeGeometry {
  constructor(shapes) { super(shapes, { depth: 0 }); this.type = 'ShapeGeometry'; }
}

export class EdgesGeometry extends BufferGeometry {
  constructor(geometry) {
    super();
    this.type = 'EdgesGeometry';
    const pos = geometry?.attributes?.position;
    if (!pos) return;
    const out = [], idx = geometry.index?.array;
    const tc = idx ? Math.floor(idx.length / 3) : Math.floor(pos.count / 3);
    const seen = new Set();
    for (let t = 0; t < tc; t++) {
      const tri = [idx ? idx[t * 3] : t * 3, idx ? idx[t * 3 + 1] : t * 3 + 1, idx ? idx[t * 3 + 2] : t * 3 + 2];
      for (let e = 0; e < 3; e++) {
        const a = tri[e], b = tri[(e + 1) % 3], k = a < b ? `${a}_${b}` : `${b}_${a}`;
        if (seen.has(k)) continue;
        seen.add(k);
        out.push(pos.getX(a), pos.getY(a), pos.getZ(a), pos.getX(b), pos.getY(b), pos.getZ(b));
      }
    }
    this.setAttribute('position', new Float32BufferAttribute(out, 3));
  }
}

export class RoundedBoxGeometry extends BoxGeometry {
  constructor(width = 1, height = 1, depth = 1, segments = 2, radius = 0.1) {
    const totalSegments = Math.max(1, (segments | 0) * 2 + 1);
    const r = Math.min(radius, width / 2, height / 2, depth / 2);
    super(1, 1, 1, totalSegments, totalSegments, totalSegments);
    this.type = 'RoundedBoxGeometry';
    this.parameters = { width, height, depth, segments, radius: r };
    const pos = this.attributes.position, nrm = this.attributes.normal;
    if (totalSegments === 1) {
      for (let i = 0; i < pos.count; i++) {
        pos.setXYZ(i, pos.getX(i) * width, pos.getY(i) * height, pos.getZ(i) * depth);
      }
      return;
    }
    const halfSeg = 0.5 / totalSegments;
    const bx = width / 2 - r, by = height / 2 - r, bz = depth / 2 - r;
    for (let i = 0; i < pos.count; i++) {
      const px = pos.getX(i), py = pos.getY(i), pz = pos.getZ(i);
      const sx = Math.sign(px), sy = Math.sign(py), sz = Math.sign(pz);
      let nx = px - sx * halfSeg;
      let ny = py - sy * halfSeg;
      let nz = pz - sz * halfSeg;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      pos.setXYZ(i, bx * sx + nx * r, by * sy + ny * r, bz * sz + nz * r);
      nrm.setXYZ(i, nx, ny, nz);
    }
  }
}

/** Convert a Three.js BufferGeometry into a Gelatin mesh descriptor (cached until attribute versions change). */
export function toGelatinMesh(geometry, topology = 'triangle-list') {
  if (!geometry?.attributes) return null;
  // Support LineSegmentsGeometry / LineGeometry (`instanceStart`/`instanceEnd`) cleanly on Gelatin's RibbonLineDrawer!
  if (geometry.attributes.instanceStart && geometry.attributes.instanceEnd) {
    const aStart = geometry.attributes.instanceStart;
    const aEnd = geometry.attributes.instanceEnd;
    const segCount = Math.min(aStart.count, aEnd.count);
    if (segCount <= 0) return null;
    const positions = new Float32Array(segCount * 6);
    for (let i = 0; i < segCount; i++) {
      const o = i * 6;
      positions[o] = aStart.getX(i); positions[o + 1] = aStart.getY(i); positions[o + 2] = aStart.getZ(i);
      positions[o + 3] = aEnd.getX(i); positions[o + 4] = aEnd.getY(i); positions[o + 5] = aEnd.getZ(i);
    }
    let colors = null;
    const cStart = geometry.attributes.instanceColorStart;
    const cEnd = geometry.attributes.instanceColorEnd;
    if (cStart && cEnd) {
      colors = new Float32Array(segCount * 8);
      for (let i = 0; i < segCount; i++) {
        const o = i * 8;
        colors[o] = cStart.getX(i); colors[o + 1] = cStart.getY(i); colors[o + 2] = cStart.getZ(i); colors[o + 3] = 1;
        colors[o + 4] = cEnd.getX(i); colors[o + 5] = cEnd.getY(i); colors[o + 6] = cEnd.getZ(i); colors[o + 7] = 1;
      }
    }
    const indices = new Uint32Array(segCount * 2);
    for (let i = 0; i < segCount * 2; i++) indices[i] = i;
    return { positions, ...(colors ? { colors } : {}), indices, topology: 'line-list' };
  }
  const posAttr = geometry.attributes.position;
  if (!posAttr || posAttr.count === 0) return null;
  const drStart = Math.max(0, (geometry.drawRange?.start ?? 0) | 0);
  const drRawCount = geometry.drawRange?.count ?? Infinity;
  const drCount = Number.isFinite(drRawCount) ? Math.max(0, drRawCount | 0) : -1;
  const rawGroups = Array.isArray(geometry.groups) && geometry.groups.length > 0 ? geometry.groups : null;
  const groupsKey = rawGroups ? rawGroups.map((g) => `${g.start},${g.count},${g.materialIndex ?? 0}`).join(';') : '';
  const ver = `${posAttr.version}:${geometry.attributes.normal?.version ?? -1}:${geometry.attributes.uv?.version ?? -1}:${geometry.attributes.uv1?.version ?? geometry.attributes.uv2?.version ?? -1}:${geometry.attributes.color?.version ?? -1}:${geometry.attributes.size?.version ?? -1}:${geometry.index?.version ?? -1}:${drStart}:${drCount}:${groupsKey}:${topology}`;
  if (geometry._g4Cache?.ver === ver) return geometry._g4Cache.mesh;

  const vc = posAttr.count;
  const toF32 = (attr, itemSize) => {
    if (!attr) return null;
    if (attr.array instanceof Float32Array && !attr.isInterleavedBufferAttribute && attr.itemSize === itemSize) return attr.array;
    const out = new Float32Array(vc * itemSize);
    for (let i = 0; i < vc; i++) {
      out[i * itemSize] = attr.getX(i);
      if (itemSize > 1) out[i * itemSize + 1] = attr.getY(i);
      if (itemSize > 2) out[i * itemSize + 2] = attr.getZ(i);
      if (itemSize > 3) out[i * itemSize + 3] = attr.getW(i);
    }
    return out;
  };

  if (!geometry.attributes.normal && topology === 'triangle-list') geometry.computeVertexNormals();
  const positions = toF32(posAttr, 3);
  const normals = toF32(geometry.attributes.normal, 3);
  const uvs = toF32(geometry.attributes.uv, 2);
  const uvs1 = toF32(geometry.attributes.uv1 ?? geometry.attributes.uv2, 2);
  const tangents = toF32(geometry.attributes.tangent, 4);
  const sizes = toF32(geometry.attributes.size, 1);
  let colors = null;
  if (geometry.attributes.color) {
    const ca = geometry.attributes.color;
    colors = new Float32Array(vc * 4);
    for (let i = 0; i < vc; i++) {
      colors[i * 4] = ca.getX(i); colors[i * 4 + 1] = ca.getY(i); colors[i * 4 + 2] = ca.getZ(i);
      colors[i * 4 + 3] = ca.itemSize >= 4 ? ca.getW(i) : 1;
    }
  }
  let indices;
  if (geometry.index) {
    indices = geometry.index.array instanceof Uint32Array ? geometry.index.array : Uint32Array.from(geometry.index.array);
  } else {
    indices = new Uint32Array(vc);
    for (let i = 0; i < vc; i++) indices[i] = i;
  }
  if (drStart > 0 || (drCount >= 0 && drCount < indices.length)) {
    const s = Math.min(drStart, indices.length);
    const e = drCount >= 0 ? Math.min(indices.length, s + drCount) : indices.length;
    if (e <= s) {
      geometry._g4Cache = { ver, mesh: null };
      return null;
    }
    indices = indices.slice(s, e);
  }
  let joints = null, weights = null;
  if (geometry.attributes.skinIndex && geometry.attributes.skinWeight) {
    const ji = geometry.attributes.skinIndex;
    joints = ji.array instanceof Uint16Array ? ji.array : Uint16Array.from(ji.array);
    weights = toF32(geometry.attributes.skinWeight, 4);
  }
  const morphTargets = [];
  const mPos = geometry.morphAttributes?.position ?? [];
  const mNrm = geometry.morphAttributes?.normal ?? [];
  for (let t = 0; t < mPos.length; t++) {
    const dp = toF32(mPos[t], 3);
    const dn = mNrm[t] ? toF32(mNrm[t], 3) : null;
    if (!geometry.morphTargetsRelative && dp) {
      const rel = new Float32Array(dp.length);
      for (let k = 0; k < dp.length; k++) rel[k] = dp[k] - positions[k];
      morphTargets.push({ positions: rel, ...(dn ? { normals: dn } : {}) });
    } else {
      morphTargets.push({ positions: dp, ...(dn ? { normals: dn } : {}) });
    }
  }
  let outTopology = topology;
  if (topology === 'line-loop') {
    outTopology = 'line-strip';
    if (indices.length >= 2 && indices[indices.length - 1] !== indices[0]) {
      const closed = new Uint32Array(indices.length + 1);
      closed.set(indices, 0);
      closed[indices.length] = indices[0];
      indices = closed;
    }
  }
  const groups = rawGroups
    ? rawGroups.map((g) => ({ start: g.start, count: g.count, materialIndex: g.materialIndex ?? 0 }))
    : null;
  const mesh = {
    positions,
    ...(normals ? { normals } : {}),
    ...(uvs ? { uvs } : {}),
    ...(uvs1 ? { uvs1 } : {}),
    ...(colors ? { colors } : {}),
    ...(tangents ? { tangents } : {}),
    ...(sizes ? { sizes } : {}),
    ...(joints ? { joints, weights } : {}),
    ...(morphTargets.length ? { morphTargets } : {}),
    ...(groups ? { groups } : {}),
    indices,
    topology: outTopology,
  };
  geometry._g4Cache = { ver, mesh };
  return mesh;
}
