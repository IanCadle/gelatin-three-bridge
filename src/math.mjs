// Three.js r187 spec-compatible math primitives, curves, shapes & EventDispatcher.
import { LinearSRGBColorSpace, SRGBColorSpace, WebGLCoordinateSystem, WebGPUCoordinateSystem } from './constants.mjs';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
let _uuidSeed = 1;
let _seed = 1234567;

export const MathUtils = {
  DEG2RAD,
  RAD2DEG,
  generateUUID() {
    const n = (_uuidSeed++).toString(16).padStart(12, '0');
    return `00000000-0000-4000-8000-${n}`;
  },
  clamp(v, min, max) { return Math.max(min, Math.min(max, v)); },
  euclideanModulo(n, m) { return ((n % m) + m) % m; },
  mapLinear(x, a1, a2, b1, b2) { return b1 + ((x - a1) * (b2 - b1)) / (a2 - a1); },
  inverseLerp(x, y, v) { return x !== y ? (v - x) / (y - x) : 0; },
  lerp(x, y, t) { return (1 - t) * x + t * y; },
  damp(x, y, lambda, dt) { return x + (y - x) * (1 - Math.exp(-lambda * dt)); },
  pingpong(x, length = 1) { return length - Math.abs(MathUtils.euclideanModulo(x, length * 2) - length); },
  smoothstep(x, min, max) {
    if (x <= min) return 0;
    if (x >= max) return 1;
    x = (x - min) / (max - min);
    return x * x * (3 - 2 * x);
  },
  smootherstep(x, min, max) {
    if (x <= min) return 0;
    if (x >= max) return 1;
    x = (x - min) / (max - min);
    return x * x * x * (x * (x * 6 - 15) + 10);
  },
  randInt(low, high) { return low + Math.floor(Math.random() * (high - low + 1)); },
  randFloat(low, high) { return low + Math.random() * (high - low); },
  randFloatSpread(range) { return range * (0.5 - Math.random()); },
  seededRandom(s) {
    if (s !== undefined) _seed = s;
    let t = (_seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  },
  degToRad(d) { return d * DEG2RAD; },
  radToDeg(r) { return r * RAD2DEG; },
  isPowerOfTwo(v) { return (v & (v - 1)) === 0 && v !== 0; },
  ceilPowerOfTwo(v) { return Math.pow(2, Math.ceil(Math.log(v) / Math.LN2)); },
  floorPowerOfTwo(v) { return Math.pow(2, Math.floor(Math.log(v) / Math.LN2)); },
  denormalize(v, arr) {
    if (arr instanceof Float32Array) return v;
    if (arr instanceof Uint8Array || arr instanceof Uint8ClampedArray) return v / 255;
    if (arr instanceof Uint16Array) return v / 65535;
    if (arr instanceof Int8Array) return Math.max(v / 127, -1);
    if (arr instanceof Int16Array) return Math.max(v / 32767, -1);
    return v;
  },
  normalize(v, arr) {
    if (arr instanceof Float32Array) return v;
    if (arr instanceof Uint8Array || arr instanceof Uint8ClampedArray) return Math.round(v * 255);
    if (arr instanceof Uint16Array) return Math.round(v * 65535);
    if (arr instanceof Int8Array) return Math.round(v * 127);
    if (arr instanceof Int16Array) return Math.round(v * 32767);
    return v;
  },
};

export const {
  generateUUID,
  clamp,
  euclideanModulo,
  mapLinear,
  inverseLerp,
  lerp,
  damp,
  pingpong,
  smoothstep,
  smootherstep,
  randInt,
  randFloat,
  randFloatSpread,
  seededRandom,
  degToRad,
  radToDeg,
  isPowerOfTwo,
  ceilPowerOfTwo,
  floorPowerOfTwo,
  denormalize,
  normalize,
} = MathUtils;
export { DEG2RAD, RAD2DEG };

const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

export const DataUtils = {
  toHalfFloat(val) {
    if (val > 65504) return 0x7bff;
    if (val < -65504) return 0xfbff;
    _f32View[0] = val;
    const x = _u32View[0];
    const sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xff) - 112;
    let mant = x & 0x007fffff;
    if (exp <= 0) {
      if (exp < -10) return sign;
      mant = (mant | 0x00800000) >>> (1 - exp);
      if (mant & 0x00001000) mant += 0x00002000;
      return sign | (mant >>> 13);
    }
    if (exp === 143) {
      if (mant === 0) return sign | 0x7c00;
      mant >>>= 13;
      return sign | 0x7c00 | mant | (mant === 0 ? 1 : 0);
    }
    if (mant & 0x00001000) {
      mant += 0x00002000;
      if (mant & 0x00800000) { mant = 0; return sign | ((exp + 1) << 10); }
    }
    if (exp > 30) return sign | 0x7bff;
    return sign | (exp << 10) | (mant >>> 13);
  },
  fromHalfFloat(h) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >>> 10) & 0x1f;
    const mant = h & 0x03ff;
    if (exp === 0) {
      if (mant === 0) return sign ? -0 : 0;
      let m = mant, e = -1;
      while ((m & 0x0400) === 0) { m <<= 1; e--; }
      _u32View[0] = sign | ((e + 127 - 14) << 23) | ((m & 0x03ff) << 13);
      return _f32View[0];
    }
    if (exp === 31) {
      _u32View[0] = sign | 0x7f800000 | (mant << 13);
      return _f32View[0];
    }
    _u32View[0] = sign | ((exp + 112) << 23) | (mant << 13);
    return _f32View[0];
  },
};

export class EventDispatcher {
  addEventListener(type, listener) {
    const l = (this._listeners ??= Object.create(null));
    const arr = (l[type] ??= []);
    if (!arr.includes(listener)) arr.push(listener);
  }
  hasEventListener(type, listener) {
    const arr = this._listeners?.[type];
    return Boolean(arr && arr.includes(listener));
  }
  removeEventListener(type, listener) {
    const arr = this._listeners?.[type];
    if (!arr) return;
    const i = arr.indexOf(listener);
    if (i !== -1) arr.splice(i, 1);
  }
  dispatchEvent(event) {
    const arr = this._listeners?.[event.type];
    if (!arr?.length) return;
    event.target = this;
    for (const fn of arr.slice()) fn.call(this, event);
    event.target = null;
  }
}

export class Clock {
  constructor(autoStart = true) {
    this.autoStart = autoStart;
    this.startTime = 0;
    this.oldTime = 0;
    this.elapsedTime = 0;
    this.running = false;
  }
  start() {
    this.startTime = (typeof performance !== 'undefined' ? performance : Date).now();
    this.oldTime = this.startTime;
    this.elapsedTime = 0;
    this.running = true;
  }
  stop() { this.getElapsedTime(); this.running = false; this.autoStart = false; }
  getElapsedTime() { this.getDelta(); return this.elapsedTime; }
  getDelta() {
    let diff = 0;
    if (this.autoStart && !this.running) { this.start(); return 0; }
    if (this.running) {
      const now = (typeof performance !== 'undefined' ? performance : Date).now();
      diff = (now - this.oldTime) / 1000;
      this.oldTime = now;
      this.elapsedTime += diff;
    }
    return diff;
  }
}

export function srgbToLinear(c) { return c < 0.04045 ? c * 0.0773993808 : Math.pow(c * 0.9478672986 + 0.0521327014, 2.4); }
export function linearToSrgb(c) { return c < 0.0031308 ? c * 12.92 : 1.055 * Math.pow(Math.max(c, 0), 0.41666) - 0.055; }

const NAMED_COLORS = {
  black: 0x000000, white: 0xffffff, red: 0xff0000, green: 0x008000, lime: 0x00ff00, blue: 0x0000ff,
  yellow: 0xffff00, cyan: 0x00ffff, magenta: 0xff00ff, gray: 0x808080, grey: 0x808080, silver: 0xc0c0c0,
  orange: 0xffa500, purple: 0x800080, pink: 0xffc0cb, brown: 0xa52a2a, gold: 0xffd700, navy: 0x000080,
  teal: 0x008080, olive: 0x808000, maroon: 0x800000, skyblue: 0x87ceeb, coral: 0xff7f50, indigo: 0x4b0082,
};

export class Color {
  constructor(r, g, b) {
    this.r = 1; this.g = 1; this.b = 1;
    if (g === undefined && b === undefined) {
      if (r !== undefined) this.set(r);
    } else {
      this.setRGB(r, g, b);
    }
  }
  set(v) {
    if (v?.isColor) return this.copy(v);
    if (typeof v === 'number') return this.setHex(v);
    if (typeof v === 'string') return this.setStyle(v);
    return this;
  }
  setScalar(s) { this.r = this.g = this.b = s; return this; }
  setHex(hex, colorSpace = SRGBColorSpace) {
    hex = Math.floor(hex);
    this.r = ((hex >> 16) & 255) / 255;
    this.g = ((hex >> 8) & 255) / 255;
    this.b = (hex & 255) / 255;
    if (colorSpace === SRGBColorSpace) this.convertSRGBToLinear();
    return this;
  }
  setRGB(r, g, b, colorSpace = LinearSRGBColorSpace) {
    this.r = r; this.g = g; this.b = b;
    if (colorSpace === SRGBColorSpace) this.convertSRGBToLinear();
    return this;
  }
  setHSL(h, s, l, colorSpace = LinearSRGBColorSpace) {
    h = MathUtils.euclideanModulo(h, 1);
    s = MathUtils.clamp(s, 0, 1); l = MathUtils.clamp(l, 0, 1);
    if (s === 0) { this.r = this.g = this.b = l; } else {
      const p = l <= 0.5 ? l * (1 + s) : l + s - l * s;
      const q = 2 * l - p;
      const hue = (t) => {
        if (t < 0) t += 1; if (t > 1) t -= 1;
        if (t < 1 / 6) return q + (p - q) * 6 * t;
        if (t < 1 / 2) return p;
        if (t < 2 / 3) return q + (p - q) * 6 * (2 / 3 - t);
        return q;
      };
      this.r = hue(h + 1 / 3); this.g = hue(h); this.b = hue(h - 1 / 3);
    }
    if (colorSpace === SRGBColorSpace) this.convertSRGBToLinear();
    return this;
  }
  setStyle(style, colorSpace = SRGBColorSpace) {
    const s = String(style).trim().toLowerCase();
    if (s.startsWith('#')) {
      const hex = s.slice(1);
      if (hex.length === 3 || hex.length === 4) {
        const r = parseInt(hex[0] + hex[0], 16), g = parseInt(hex[1] + hex[1], 16), b = parseInt(hex[2] + hex[2], 16);
        return this.setRGB(r / 255, g / 255, b / 255, colorSpace);
      }
      if (hex.length >= 6) return this.setHex(parseInt(hex.slice(0, 6), 16), colorSpace);
    }
    const rgb = s.match(/^rgba?\(\s*([\d.]+%?)\s*[,\s]\s*([\d.]+%?)\s*[,\s]\s*([\d.]+%?)/);
    if (rgb) {
      const p = (x) => (x.endsWith('%') ? parseFloat(x) / 100 : parseFloat(x) / 255);
      return this.setRGB(p(rgb[1]), p(rgb[2]), p(rgb[3]), colorSpace);
    }
    if (s in NAMED_COLORS) return this.setHex(NAMED_COLORS[s], colorSpace);
    return this;
  }
  convertSRGBToLinear() { this.r = srgbToLinear(this.r); this.g = srgbToLinear(this.g); this.b = srgbToLinear(this.b); return this; }
  convertLinearToSRGB() { this.r = linearToSrgb(this.r); this.g = linearToSrgb(this.g); this.b = linearToSrgb(this.b); return this; }
  getHex(colorSpace = SRGBColorSpace) {
    const r = colorSpace === SRGBColorSpace ? linearToSrgb(this.r) : this.r;
    const g = colorSpace === SRGBColorSpace ? linearToSrgb(this.g) : this.g;
    const b = colorSpace === SRGBColorSpace ? linearToSrgb(this.b) : this.b;
    return (MathUtils.clamp(Math.round(r * 255), 0, 255) << 16) ^ (MathUtils.clamp(Math.round(g * 255), 0, 255) << 8) ^ MathUtils.clamp(Math.round(b * 255), 0, 255);
  }
  getHSL(target = { h: 0, s: 0, l: 0 }) {
    const r = this.r, g = this.g, b = this.b;
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    let h = 0, s = 0;
    const l = (min + max) * 0.5;
    if (min !== max) {
      const d = max - min;
      s = l <= 0.5 ? d / (max + min) : d / (2 - max - min);
      if (max === r) h = (g - b) / d + (g < b ? 6 : 0);
      else if (max === g) h = (b - r) / d + 2;
      else h = (r - g) / d + 4;
      h /= 6;
    }
    target.h = h; target.s = s; target.l = l;
    return target;
  }
  getHexString(cs = SRGBColorSpace) { return ('000000' + this.getHex(cs).toString(16)).slice(-6); }
  getStyle(cs = SRGBColorSpace) { return `#${this.getHexString(cs)}`; }
  copy(c) { this.r = c.r; this.g = c.g; this.b = c.b; return this; }
  clone() { return new Color(this.r, this.g, this.b); }
  add(c) { this.r += c.r; this.g += c.g; this.b += c.b; return this; }
  addScalar(s) { this.r += s; this.g += s; this.b += s; return this; }
  sub(c) { this.r = Math.max(0, this.r - c.r); this.g = Math.max(0, this.g - c.g); this.b = Math.max(0, this.b - c.b); return this; }
  multiply(c) { this.r *= c.r; this.g *= c.g; this.b *= c.b; return this; }
  multiplyScalar(s) { this.r *= s; this.g *= s; this.b *= s; return this; }
  lerp(c, a) { this.r += (c.r - this.r) * a; this.g += (c.g - this.g) * a; this.b += (c.b - this.b) * a; return this; }
  lerpColors(c1, c2, a) { this.r = c1.r + (c2.r - c1.r) * a; this.g = c1.g + (c2.g - c1.g) * a; this.b = c1.b + (c2.b - c1.b) * a; return this; }
  equals(c) { return c.r === this.r && c.g === this.g && c.b === this.b; }
  fromArray(a, o = 0) { this.r = a[o]; this.g = a[o + 1]; this.b = a[o + 2]; return this; }
  toArray(a = [], o = 0) { a[o] = this.r; a[o + 1] = this.g; a[o + 2] = this.b; return a; }
  *[Symbol.iterator]() { yield this.r; yield this.g; yield this.b; }
}

export class Vector2 {
  constructor(x = 0, y = 0) { this.x = x; this.y = y; }
  get width() { return this.x; } set width(v) { this.x = v; }
  get height() { return this.y; } set height(v) { this.y = v; }
  set(x, y) { this.x = x; this.y = y; return this; }
  setScalar(s) { this.x = this.y = s; return this; }
  copy(v) { this.x = v.x; this.y = v.y; return this; }
  clone() { return new Vector2(this.x, this.y); }
  add(v) { this.x += v.x; this.y += v.y; return this; }
  addScalar(s) { this.x += s; this.y += s; return this; }
  addVectors(a, b) { this.x = a.x + b.x; this.y = a.y + b.y; return this; }
  addScaledVector(v, s) { this.x += v.x * s; this.y += v.y * s; return this; }
  sub(v) { this.x -= v.x; this.y -= v.y; return this; }
  subVectors(a, b) { this.x = a.x - b.x; this.y = a.y - b.y; return this; }
  multiply(v) { this.x *= v.x; this.y *= v.y; return this; }
  multiplyScalar(s) { this.x *= s; this.y *= s; return this; }
  divideScalar(s) { return this.multiplyScalar(1 / s); }
  min(v) { this.x = Math.min(this.x, v.x); this.y = Math.min(this.y, v.y); return this; }
  max(v) { this.x = Math.max(this.x, v.x); this.y = Math.max(this.y, v.y); return this; }
  clamp(mn, mx) { this.x = MathUtils.clamp(this.x, mn.x, mx.x); this.y = MathUtils.clamp(this.y, mn.y, mx.y); return this; }
  floor() { this.x = Math.floor(this.x); this.y = Math.floor(this.y); return this; }
  ceil() { this.x = Math.ceil(this.x); this.y = Math.ceil(this.y); return this; }
  round() { this.x = Math.round(this.x); this.y = Math.round(this.y); return this; }
  roundToZero() { this.x = Math.trunc(this.x); this.y = Math.trunc(this.y); return this; }
  negate() { this.x = -this.x; this.y = -this.y; return this; }
  dot(v) { return this.x * v.x + this.y * v.y; }
  cross(v) { return this.x * v.y - this.y * v.x; }
  lengthSq() { return this.x * this.x + this.y * this.y; }
  length() { return Math.hypot(this.x, this.y); }
  normalize() { return this.divideScalar(this.length() || 1); }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y); }
  distanceToSquared(v) { const dx = this.x - v.x, dy = this.y - v.y; return dx * dx + dy * dy; }
  lerp(v, a) { this.x += (v.x - this.x) * a; this.y += (v.y - this.y) * a; return this; }
  lerpVectors(v1, v2, a) { this.x = v1.x + (v2.x - v1.x) * a; this.y = v1.y + (v2.y - v1.y) * a; return this; }
  equals(v) { return v.x === this.x && v.y === this.y; }
  fromArray(a, o = 0) { this.x = a[o]; this.y = a[o + 1]; return this; }
  toArray(a = [], o = 0) { a[o] = this.x; a[o + 1] = this.y; return a; }
  fromBufferAttribute(attr, i) { this.x = attr.getX(i); this.y = attr.getY(i); return this; }
  *[Symbol.iterator]() { yield this.x; yield this.y; }
}

export class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  set(x, y, z = this.z) { this.x = x; this.y = y; this.z = z; return this; }
  setScalar(s) { this.x = this.y = this.z = s; return this; }
  setX(x) { this.x = x; return this; }
  setY(y) { this.y = y; return this; }
  setZ(z) { this.z = z; return this; }
  setComponent(i, v) { if (i === 0) this.x = v; else if (i === 1) this.y = v; else this.z = v; return this; }
  getComponent(i) { return i === 0 ? this.x : i === 1 ? this.y : this.z; }
  copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
  clone() { return new Vector3(this.x, this.y, this.z); }
  add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
  addScalar(s) { this.x += s; this.y += s; this.z += s; return this; }
  addVectors(a, b) { this.x = a.x + b.x; this.y = a.y + b.y; this.z = a.z + b.z; return this; }
  addScaledVector(v, s) { this.x += v.x * s; this.y += v.y * s; this.z += v.z * s; return this; }
  sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
  subScalar(s) { this.x -= s; this.y -= s; this.z -= s; return this; }
  subVectors(a, b) { this.x = a.x - b.x; this.y = a.y - b.y; this.z = a.z - b.z; return this; }
  multiply(v) { this.x *= v.x; this.y *= v.y; this.z *= v.z; return this; }
  multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; return this; }
  multiplyVectors(a, b) { this.x = a.x * b.x; this.y = a.y * b.y; this.z = a.z * b.z; return this; }
  divide(v) { this.x /= v.x; this.y /= v.y; this.z /= v.z; return this; }
  divideScalar(s) { return this.multiplyScalar(1 / s); }
  min(v) { this.x = Math.min(this.x, v.x); this.y = Math.min(this.y, v.y); this.z = Math.min(this.z, v.z); return this; }
  max(v) { this.x = Math.max(this.x, v.x); this.y = Math.max(this.y, v.y); this.z = Math.max(this.z, v.z); return this; }
  clamp(mn, mx) { this.x = MathUtils.clamp(this.x, mn.x, mx.x); this.y = MathUtils.clamp(this.y, mn.y, mx.y); this.z = MathUtils.clamp(this.z, mn.z, mx.z); return this; }
  clampLength(mn, mx) { const l = this.length(); return this.divideScalar(l || 1).multiplyScalar(MathUtils.clamp(l, mn, mx)); }
  floor() { this.x = Math.floor(this.x); this.y = Math.floor(this.y); this.z = Math.floor(this.z); return this; }
  ceil() { this.x = Math.ceil(this.x); this.y = Math.ceil(this.y); this.z = Math.ceil(this.z); return this; }
  round() { this.x = Math.round(this.x); this.y = Math.round(this.y); this.z = Math.round(this.z); return this; }
  roundToZero() { this.x = Math.trunc(this.x); this.y = Math.trunc(this.y); this.z = Math.trunc(this.z); return this; }
  negate() { this.x = -this.x; this.y = -this.y; this.z = -this.z; return this; }
  dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
  lengthSq() { return this.x * this.x + this.y * this.y + this.z * this.z; }
  length() { return Math.hypot(this.x, this.y, this.z); }
  manhattanLength() { return Math.abs(this.x) + Math.abs(this.y) + Math.abs(this.z); }
  normalize() { return this.divideScalar(this.length() || 1); }
  setLength(l) { return this.normalize().multiplyScalar(l); }
  lerp(v, a) { this.x += (v.x - this.x) * a; this.y += (v.y - this.y) * a; this.z += (v.z - this.z) * a; return this; }
  lerpVectors(v1, v2, a) { this.x = v1.x + (v2.x - v1.x) * a; this.y = v1.y + (v2.y - v1.y) * a; this.z = v1.z + (v2.z - v1.z) * a; return this; }
  cross(v) { return this.crossVectors(this, v); }
  crossVectors(a, b) {
    const ax = a.x, ay = a.y, az = a.z, bx = b.x, by = b.y, bz = b.z;
    this.x = ay * bz - az * by; this.y = az * bx - ax * bz; this.z = ax * by - ay * bx; return this;
  }
  angleTo(v) {
    const d = Math.sqrt(this.lengthSq() * v.lengthSq());
    return d === 0 ? Math.PI / 2 : Math.acos(MathUtils.clamp(this.dot(v) / d, -1, 1));
  }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
  distanceToSquared(v) { const dx = this.x - v.x, dy = this.y - v.y, dz = this.z - v.z; return dx * dx + dy * dy + dz * dz; }
  projectOnVector(v) { const d = v.lengthSq(); if (d === 0) return this.set(0, 0, 0); return this.copy(v).multiplyScalar(v.dot(this) / d); }
  projectOnPlane(n) { _v3a.copy(this).projectOnVector(n); return this.sub(_v3a); }
  reflect(n) { return this.sub(_v3a.copy(n).multiplyScalar(2 * this.dot(n))); }
  applyEuler(e) { return this.applyQuaternion(_q1.setFromEuler(e)); }
  applyAxisAngle(axis, angle) { return this.applyQuaternion(_q1.setFromAxisAngle(axis, angle)); }
  applyMatrix3(m) {
    const x = this.x, y = this.y, z = this.z, e = m.elements;
    this.x = e[0] * x + e[3] * y + e[6] * z;
    this.y = e[1] * x + e[4] * y + e[7] * z;
    this.z = e[2] * x + e[5] * y + e[8] * z;
    return this;
  }
  applyNormalMatrix(m) { return this.applyMatrix3(m).normalize(); }
  applyMatrix4(m) {
    const x = this.x, y = this.y, z = this.z, e = m.elements;
    const w = 1 / (e[3] * x + e[7] * y + e[11] * z + e[15]);
    this.x = (e[0] * x + e[4] * y + e[8] * z + e[12]) * w;
    this.y = (e[1] * x + e[5] * y + e[9] * z + e[13]) * w;
    this.z = (e[2] * x + e[6] * y + e[10] * z + e[14]) * w;
    return this;
  }
  transformDirection(m) {
    const x = this.x, y = this.y, z = this.z, e = m.elements;
    this.x = e[0] * x + e[4] * y + e[8] * z;
    this.y = e[1] * x + e[5] * y + e[9] * z;
    this.z = e[2] * x + e[6] * y + e[10] * z;
    return this.normalize();
  }
  applyQuaternion(q) {
    const vx = this.x, vy = this.y, vz = this.z, qx = q._x, qy = q._y, qz = q._z, qw = q._w;
    const tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
    this.x = vx + qw * tx + qy * tz - qz * ty;
    this.y = vy + qw * ty + qz * tx - qx * tz;
    this.z = vz + qw * tz + qx * ty - qy * tx;
    return this;
  }
  project(cam) { return this.applyMatrix4(cam.matrixWorldInverse).applyMatrix4(cam.projectionMatrix); }
  unproject(cam) { return this.applyMatrix4(cam.projectionMatrixInverse).applyMatrix4(cam.matrixWorld); }
  setFromMatrixPosition(m) { const e = m.elements; this.x = e[12]; this.y = e[13]; this.z = e[14]; return this; }
  setFromMatrixScale(m) {
    const sx = this.setFromMatrixColumn(m, 0).length();
    const sy = this.setFromMatrixColumn(m, 1).length();
    const sz = this.setFromMatrixColumn(m, 2).length();
    return this.set(sx, sy, sz);
  }
  setFromMatrixColumn(m, i) { return this.fromArray(m.elements, i * 4); }
  setFromSpherical(s) { return this.setFromSphericalCoords(s.radius, s.phi, s.theta); }
  setFromSphericalCoords(r, phi, theta) {
    const sp = Math.sin(phi) * r;
    this.x = sp * Math.sin(theta); this.y = Math.cos(phi) * r; this.z = sp * Math.cos(theta); return this;
  }
  equals(v) { return v.x === this.x && v.y === this.y && v.z === this.z; }
  fromArray(a, o = 0) { this.x = a[o]; this.y = a[o + 1]; this.z = a[o + 2]; return this; }
  toArray(a = [], o = 0) { a[o] = this.x; a[o + 1] = this.y; a[o + 2] = this.z; return a; }
  fromBufferAttribute(attr, i) { this.x = attr.getX(i); this.y = attr.getY(i); this.z = attr.getZ(i); return this; }
  *[Symbol.iterator]() { yield this.x; yield this.y; yield this.z; }
}

export class Vector4 {
  constructor(x = 0, y = 0, z = 0, w = 1) { this.x = x; this.y = y; this.z = z; this.w = w; }
  get width() { return this.z; } set width(v) { this.z = v; }
  get height() { return this.w; } set height(v) { this.w = v; }
  set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
  setScalar(s) { this.x = this.y = this.z = this.w = s; return this; }
  copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; this.w = v.w ?? 1; return this; }
  clone() { return new Vector4(this.x, this.y, this.z, this.w); }
  add(v) { this.x += v.x; this.y += v.y; this.z += v.z; this.w += v.w; return this; }
  sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; this.w -= v.w; return this; }
  multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; this.w *= s; return this; }
  divideScalar(s) { return this.multiplyScalar(1 / s); }
  floor() { this.x = Math.floor(this.x); this.y = Math.floor(this.y); this.z = Math.floor(this.z); this.w = Math.floor(this.w); return this; }
  ceil() { this.x = Math.ceil(this.x); this.y = Math.ceil(this.y); this.z = Math.ceil(this.z); this.w = Math.ceil(this.w); return this; }
  round() { this.x = Math.round(this.x); this.y = Math.round(this.y); this.z = Math.round(this.z); this.w = Math.round(this.w); return this; }
  roundToZero() { this.x = Math.trunc(this.x); this.y = Math.trunc(this.y); this.z = Math.trunc(this.z); this.w = Math.trunc(this.w); return this; }
  dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z + this.w * v.w; }
  lengthSq() { return this.dot(this); }
  length() { return Math.sqrt(this.lengthSq()); }
  normalize() { return this.divideScalar(this.length() || 1); }
  lerp(v, a) { this.x += (v.x - this.x) * a; this.y += (v.y - this.y) * a; this.z += (v.z - this.z) * a; this.w += (v.w - this.w) * a; return this; }
  applyMatrix4(m) {
    const x = this.x, y = this.y, z = this.z, w = this.w, e = m.elements;
    this.x = e[0] * x + e[4] * y + e[8] * z + e[12] * w;
    this.y = e[1] * x + e[5] * y + e[9] * z + e[13] * w;
    this.z = e[2] * x + e[6] * y + e[10] * z + e[14] * w;
    this.w = e[3] * x + e[7] * y + e[11] * z + e[15] * w;
    return this;
  }
  equals(v) { return v.x === this.x && v.y === this.y && v.z === this.z && v.w === this.w; }
  fromArray(a, o = 0) { this.x = a[o]; this.y = a[o + 1]; this.z = a[o + 2]; this.w = a[o + 3]; return this; }
  toArray(a = [], o = 0) { a[o] = this.x; a[o + 1] = this.y; a[o + 2] = this.z; a[o + 3] = this.w; return a; }
  fromBufferAttribute(attr, i) { this.x = attr.getX(i); this.y = attr.getY(i); this.z = attr.getZ(i); this.w = attr.getW(i); return this; }
  *[Symbol.iterator]() { yield this.x; yield this.y; yield this.z; yield this.w; }
}

export class Euler {
  static DEFAULT_ORDER = 'XYZ';
  constructor(x = 0, y = 0, z = 0, order = Euler.DEFAULT_ORDER) {
    this._x = x; this._y = y; this._z = z; this._order = order;
    this._onChangeCallback = () => {};
  }
  get x() { return this._x; } set x(v) { this._x = v; this._onChangeCallback(); }
  get y() { return this._y; } set y(v) { this._y = v; this._onChangeCallback(); }
  get z() { return this._z; } set z(v) { this._z = v; this._onChangeCallback(); }
  get order() { return this._order; } set order(v) { this._order = v; this._onChangeCallback(); }
  _onChange(cb) { this._onChangeCallback = cb; return this; }
  set(x, y, z, order = this._order) { this._x = x; this._y = y; this._z = z; this._order = order; this._onChangeCallback(); return this; }
  clone() { return new Euler(this._x, this._y, this._z, this._order); }
  copy(e) { this._x = e._x; this._y = e._y; this._z = e._z; this._order = e._order; this._onChangeCallback(); return this; }
  setFromRotationMatrix(m, order = this._order, update = true) {
    const te = m.elements, m11 = te[0], m12 = te[4], m13 = te[8], m21 = te[1], m22 = te[5], m23 = te[9], m31 = te[2], m32 = te[6], m33 = te[10];
    const c = MathUtils.clamp;
    switch (order) {
      case 'XYZ':
        this._y = Math.asin(c(m13, -1, 1));
        if (Math.abs(m13) < 0.9999999) { this._x = Math.atan2(-m23, m33); this._z = Math.atan2(-m12, m11); }
        else { this._x = Math.atan2(m32, m22); this._z = 0; }
        break;
      case 'YXZ':
        this._x = Math.asin(-c(m23, -1, 1));
        if (Math.abs(m23) < 0.9999999) { this._y = Math.atan2(m13, m33); this._z = Math.atan2(m21, m22); }
        else { this._y = Math.atan2(-m31, m11); this._z = 0; }
        break;
      case 'ZXY':
        this._x = Math.asin(c(m32, -1, 1));
        if (Math.abs(m32) < 0.9999999) { this._y = Math.atan2(-m31, m33); this._z = Math.atan2(-m12, m22); }
        else { this._y = 0; this._z = Math.atan2(m21, m11); }
        break;
      case 'ZYX':
        this._y = Math.asin(-c(m31, -1, 1));
        if (Math.abs(m31) < 0.9999999) { this._x = Math.atan2(m32, m33); this._z = Math.atan2(m21, m11); }
        else { this._x = 0; this._z = Math.atan2(-m12, m22); }
        break;
      case 'YZX':
        this._z = Math.asin(c(m21, -1, 1));
        if (Math.abs(m21) < 0.9999999) { this._x = Math.atan2(-m23, m22); this._y = Math.atan2(-m31, m11); }
        else { this._x = 0; this._y = Math.atan2(m13, m33); }
        break;
      case 'XZY':
        this._z = Math.asin(-c(m12, -1, 1));
        if (Math.abs(m12) < 0.9999999) { this._x = Math.atan2(m32, m22); this._y = Math.atan2(m13, m11); }
        else { this._x = Math.atan2(-m23, m33); this._y = 0; }
        break;
    }
    this._order = order;
    if (update) this._onChangeCallback();
    return this;
  }
  setFromQuaternion(q, order, update = true) { _m4a.makeRotationFromQuaternion(q); return this.setFromRotationMatrix(_m4a, order, update); }
  setFromVector3(v, order = this._order) { return this.set(v.x, v.y, v.z, order); }
  reorder(newOrder) { _q1.setFromEuler(this); return this.setFromQuaternion(_q1, newOrder); }
  equals(e) { return e._x === this._x && e._y === this._y && e._z === this._z && e._order === this._order; }
  fromArray(a) { this._x = a[0]; this._y = a[1]; this._z = a[2]; if (a[3] !== undefined) this._order = a[3]; this._onChangeCallback(); return this; }
  toArray(a = [], o = 0) { a[o] = this._x; a[o + 1] = this._y; a[o + 2] = this._z; a[o + 3] = this._order; return a; }
}

export class Quaternion {
  constructor(x = 0, y = 0, z = 0, w = 1) {
    this._x = x; this._y = y; this._z = z; this._w = w;
    this._onChangeCallback = () => {};
  }
  get x() { return this._x; } set x(v) { this._x = v; this._onChangeCallback(); }
  get y() { return this._y; } set y(v) { this._y = v; this._onChangeCallback(); }
  get z() { return this._z; } set z(v) { this._z = v; this._onChangeCallback(); }
  get w() { return this._w; } set w(v) { this._w = v; this._onChangeCallback(); }
  _onChange(cb) { this._onChangeCallback = cb; return this; }
  set(x, y, z, w) { this._x = x; this._y = y; this._z = z; this._w = w; this._onChangeCallback(); return this; }
  clone() { return new Quaternion(this._x, this._y, this._z, this._w); }
  copy(q) { this._x = q._x; this._y = q._y; this._z = q._z; this._w = q._w; this._onChangeCallback(); return this; }
  identity() { return this.set(0, 0, 0, 1); }
  setFromEuler(e, update = true) {
    const x = e._x, y = e._y, z = e._z, order = e._order;
    const c1 = Math.cos(x / 2), c2 = Math.cos(y / 2), c3 = Math.cos(z / 2);
    const s1 = Math.sin(x / 2), s2 = Math.sin(y / 2), s3 = Math.sin(z / 2);
    switch (order) {
      case 'XYZ': this._x = s1 * c2 * c3 + c1 * s2 * s3; this._y = c1 * s2 * c3 - s1 * c2 * s3; this._z = c1 * c2 * s3 + s1 * s2 * c3; this._w = c1 * c2 * c3 - s1 * s2 * s3; break;
      case 'YXZ': this._x = s1 * c2 * c3 + c1 * s2 * s3; this._y = c1 * s2 * c3 - s1 * c2 * s3; this._z = c1 * c2 * s3 - s1 * s2 * c3; this._w = c1 * c2 * c3 + s1 * s2 * s3; break;
      case 'ZXY': this._x = s1 * c2 * c3 - c1 * s2 * s3; this._y = c1 * s2 * c3 + s1 * c2 * s3; this._z = c1 * c2 * s3 + s1 * s2 * c3; this._w = c1 * c2 * c3 - s1 * s2 * s3; break;
      case 'ZYX': this._x = s1 * c2 * c3 - c1 * s2 * s3; this._y = c1 * s2 * c3 + s1 * c2 * s3; this._z = c1 * c2 * s3 - s1 * s2 * c3; this._w = c1 * c2 * c3 + s1 * s2 * s3; break;
      case 'YZX': this._x = s1 * c2 * c3 + c1 * s2 * s3; this._y = c1 * s2 * c3 + s1 * c2 * s3; this._z = c1 * c2 * s3 - s1 * s2 * c3; this._w = c1 * c2 * c3 - s1 * s2 * s3; break;
      case 'XZY': this._x = s1 * c2 * c3 - c1 * s2 * s3; this._y = c1 * s2 * c3 - s1 * c2 * s3; this._z = c1 * c2 * s3 + s1 * s2 * c3; this._w = c1 * c2 * c3 + s1 * s2 * s3; break;
    }
    if (update) this._onChangeCallback();
    return this;
  }
  setFromAxisAngle(axis, angle) {
    const h = angle / 2, s = Math.sin(h);
    this._x = axis.x * s; this._y = axis.y * s; this._z = axis.z * s; this._w = Math.cos(h);
    this._onChangeCallback(); return this;
  }
  setFromRotationMatrix(m) {
    const te = m.elements, m11 = te[0], m12 = te[4], m13 = te[8], m21 = te[1], m22 = te[5], m23 = te[9], m31 = te[2], m32 = te[6], m33 = te[10];
    const tr = m11 + m22 + m33;
    if (tr > 0) { const s = 0.5 / Math.sqrt(tr + 1); this._w = 0.25 / s; this._x = (m32 - m23) * s; this._y = (m13 - m31) * s; this._z = (m21 - m12) * s; }
    else if (m11 > m22 && m11 > m33) { const s = 2 * Math.sqrt(1 + m11 - m22 - m33); this._w = (m32 - m23) / s; this._x = 0.25 * s; this._y = (m12 + m21) / s; this._z = (m13 + m31) / s; }
    else if (m22 > m33) { const s = 2 * Math.sqrt(1 + m22 - m11 - m33); this._w = (m13 - m31) / s; this._x = (m12 + m21) / s; this._y = 0.25 * s; this._z = (m23 + m32) / s; }
    else { const s = 2 * Math.sqrt(1 + m33 - m11 - m22); this._w = (m21 - m12) / s; this._x = (m13 + m31) / s; this._y = (m23 + m32) / s; this._z = 0.25 * s; }
    this._onChangeCallback(); return this;
  }
  setFromUnitVectors(vFrom, vTo) {
    let r = vFrom.dot(vTo) + 1;
    if (r < 1e-6) {
      r = 0;
      if (Math.abs(vFrom.x) > Math.abs(vFrom.z)) { this._x = -vFrom.y; this._y = vFrom.x; this._z = 0; this._w = 0; }
      else { this._x = 0; this._y = -vFrom.z; this._z = vFrom.y; this._w = 0; }
    } else {
      this._x = vFrom.y * vTo.z - vFrom.z * vTo.y;
      this._y = vFrom.z * vTo.x - vFrom.x * vTo.z;
      this._z = vFrom.x * vTo.y - vFrom.y * vTo.x;
      this._w = r;
    }
    return this.normalize();
  }
  angleTo(q) {
    return 2 * Math.acos(Math.abs(MathUtils.clamp(this.dot(q), -1, 1)));
  }
  rotateTowards(q, step) {
    const angle = this.angleTo(q);
    if (angle === 0) return this;
    const t = Math.min(1, step / angle);
    this.slerp(q, t);
    return this;
  }
  invert() { return this.conjugate(); }
  conjugate() { this._x = -this._x; this._y = -this._y; this._z = -this._z; this._onChangeCallback(); return this; }
  dot(v) { return this._x * v._x + this._y * v._y + this._z * v._z + this._w * v._w; }
  lengthSq() { return this.dot(this); }
  length() { return Math.sqrt(this.lengthSq()); }
  normalize() {
    let l = this.length();
    if (l === 0) { this._x = this._y = this._z = 0; this._w = 1; }
    else { l = 1 / l; this._x *= l; this._y *= l; this._z *= l; this._w *= l; }
    this._onChangeCallback(); return this;
  }
  multiply(q) { return this.multiplyQuaternions(this, q); }
  premultiply(q) { return this.multiplyQuaternions(q, this); }
  multiplyQuaternions(a, b) {
    const qax = a._x, qay = a._y, qaz = a._z, qaw = a._w, qbx = b._x, qby = b._y, qbz = b._z, qbw = b._w;
    this._x = qax * qbw + qaw * qbx + qay * qbz - qaz * qby;
    this._y = qay * qbw + qaw * qby + qaz * qbx - qax * qbz;
    this._z = qaz * qbw + qaw * qbz + qax * qby - qay * qbx;
    this._w = qaw * qbw - qax * qbx - qay * qby - qaz * qbz;
    this._onChangeCallback(); return this;
  }
  slerp(qb, t) {
    if (t === 0) return this;
    if (t === 1) return this.copy(qb);
    const x = this._x, y = this._y, z = this._z, w = this._w;
    let cosH = w * qb._w + x * qb._x + y * qb._y + z * qb._z;
    if (cosH < 0) { this._w = -qb._w; this._x = -qb._x; this._y = -qb._y; this._z = -qb._z; cosH = -cosH; }
    else this.copy(qb);
    if (cosH >= 1) { this._w = w; this._x = x; this._y = y; this._z = z; return this; }
    const sqrSinH = 1 - cosH * cosH;
    if (sqrSinH <= Number.EPSILON) {
      const s = 1 - t;
      this._w = s * w + t * this._w; this._x = s * x + t * this._x; this._y = s * y + t * this._y; this._z = s * z + t * this._z;
      return this.normalize();
    }
    const sinH = Math.sqrt(sqrSinH), half = Math.atan2(sinH, cosH), rA = Math.sin((1 - t) * half) / sinH, rB = Math.sin(t * half) / sinH;
    this._w = w * rA + this._w * rB; this._x = x * rA + this._x * rB; this._y = y * rA + this._y * rB; this._z = z * rA + this._z * rB;
    this._onChangeCallback(); return this;
  }
  slerpQuaternions(qa, qb, t) { return this.copy(qa).slerp(qb, t); }
  equals(q) { return q._x === this._x && q._y === this._y && q._z === this._z && q._w === this._w; }
  fromArray(a, o = 0) { this._x = a[o]; this._y = a[o + 1]; this._z = a[o + 2]; this._w = a[o + 3]; this._onChangeCallback(); return this; }
  toArray(a = [], o = 0) { a[o] = this._x; a[o + 1] = this._y; a[o + 2] = this._z; a[o + 3] = this._w; return a; }
}

export class Matrix3 {
  constructor() {
    this.isMatrix3 = true;
    this.elements = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  }
  set(n11, n12, n13, n21, n22, n23, n31, n32, n33) {
    const te = this.elements;
    te[0] = n11; te[1] = n21; te[2] = n31; te[3] = n12; te[4] = n22; te[5] = n32; te[6] = n13; te[7] = n23; te[8] = n33;
    return this;
  }
  identity() { return this.set(1, 0, 0, 0, 1, 0, 0, 0, 1); }
  copy(m) { const te = this.elements, me = m.elements; for (let i = 0; i < 9; i++) te[i] = me[i]; return this; }
  clone() { return new Matrix3().copy(this); }
  setFromMatrix4(m) { const e = m.elements; return this.set(e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]); }
  multiply(m) { return this.multiplyMatrices(this, m); }
  premultiply(m) { return this.multiplyMatrices(m, this); }
  multiplyMatrices(a, b) {
    const ae = a.elements, be = b.elements, te = this.elements;
    const a11 = ae[0], a12 = ae[3], a13 = ae[6];
    const a21 = ae[1], a22 = ae[4], a23 = ae[7];
    const a31 = ae[2], a32 = ae[5], a33 = ae[8];
    const b11 = be[0], b12 = be[3], b13 = be[6];
    const b21 = be[1], b22 = be[4], b23 = be[7];
    const b31 = be[2], b32 = be[5], b33 = be[8];
    te[0] = a11 * b11 + a12 * b21 + a13 * b31;
    te[3] = a11 * b12 + a12 * b22 + a13 * b32;
    te[6] = a11 * b13 + a12 * b23 + a13 * b33;
    te[1] = a21 * b11 + a22 * b21 + a23 * b31;
    te[4] = a21 * b12 + a22 * b22 + a23 * b32;
    te[7] = a21 * b13 + a22 * b23 + a23 * b33;
    te[2] = a31 * b11 + a32 * b21 + a33 * b31;
    te[5] = a31 * b12 + a32 * b22 + a33 * b32;
    te[8] = a31 * b13 + a32 * b23 + a33 * b33;
    return this;
  }
  multiplyScalar(s) { const te = this.elements; for (let i = 0; i < 9; i++) te[i] *= s; return this; }
  determinant() {
    const te = this.elements;
    const a = te[0], b = te[1], c = te[2], d = te[3], e = te[4], f = te[5], g = te[6], h = te[7], i = te[8];
    return a * e * i - a * f * h - b * d * i + b * f * g + c * d * h - c * e * g;
  }
  fromArray(a, o = 0) { const te = this.elements; for (let i = 0; i < 9; i++) te[i] = a[o + i]; return this; }
  invert() {
    const te = this.elements, n11 = te[0], n21 = te[1], n31 = te[2], n12 = te[3], n22 = te[4], n32 = te[5], n13 = te[6], n23 = te[7], n33 = te[8];
    const t11 = n33 * n22 - n32 * n23, t12 = n32 * n13 - n33 * n12, t13 = n23 * n12 - n22 * n13;
    const det = n11 * t11 + n21 * t12 + n31 * t13;
    if (det === 0) return this.set(0, 0, 0, 0, 0, 0, 0, 0, 0);
    const id = 1 / det;
    te[0] = t11 * id; te[1] = (n31 * n23 - n33 * n21) * id; te[2] = (n32 * n21 - n31 * n22) * id;
    te[3] = t12 * id; te[4] = (n33 * n11 - n31 * n13) * id; te[5] = (n31 * n12 - n32 * n11) * id;
    te[6] = t13 * id; te[7] = (n21 * n13 - n23 * n11) * id; te[8] = (n22 * n11 - n21 * n12) * id;
    return this;
  }
  transpose() {
    const m = this.elements; let t;
    t = m[1]; m[1] = m[3]; m[3] = t; t = m[2]; m[2] = m[6]; m[6] = t; t = m[5]; m[5] = m[7]; m[7] = t;
    return this;
  }
  getNormalMatrix(m4) { return this.setFromMatrix4(m4).invert().transpose(); }
  setUvTransform(tx, ty, sx, sy, rot, cx, cy) {
    const c = Math.cos(rot), s = Math.sin(rot);
    return this.set(
      sx * c, sx * s, -sx * (c * cx + s * cy) + cx + tx,
      -sy * s, sy * c, -sy * (-s * cx + c * cy) + cy + ty,
      0, 0, 1,
    );
  }
  toArray(a = [], o = 0) { const te = this.elements; for (let i = 0; i < 9; i++) a[o + i] = te[i]; return a; }
}

export class Matrix4 {
  constructor(backing = null) {
    this.elements = backing ?? new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  }
  set(n11, n12, n13, n14, n21, n22, n23, n24, n31, n32, n33, n34, n41, n42, n43, n44) {
    const te = this.elements;
    te[0] = n11; te[4] = n12; te[8] = n13; te[12] = n14;
    te[1] = n21; te[5] = n22; te[9] = n23; te[13] = n24;
    te[2] = n31; te[6] = n32; te[10] = n33; te[14] = n34;
    te[3] = n41; te[7] = n42; te[11] = n43; te[15] = n44;
    return this;
  }
  identity() { return this.set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1); }
  clone() { return new Matrix4().copy(this); }
  copy(m) { this.elements.set(m.elements); return this; }
  copyPosition(m) { const te = this.elements, me = m.elements; te[12] = me[12]; te[13] = me[13]; te[14] = me[14]; return this; }
  setPosition(x, y, z) {
    const te = this.elements;
    if (x?.isVector3) { te[12] = x.x; te[13] = x.y; te[14] = x.z; }
    else { te[12] = x; te[13] = y; te[14] = z; }
    return this;
  }
  makeBasis(xA, yA, zA) { return this.set(xA.x, yA.x, zA.x, 0, xA.y, yA.y, zA.y, 0, xA.z, yA.z, zA.z, 0, 0, 0, 0, 1); }
  extractBasis(xA, yA, zA) { xA.setFromMatrixColumn(this, 0); yA.setFromMatrixColumn(this, 1); zA.setFromMatrixColumn(this, 2); return this; }
  makeTranslation(x, y, z) {
    if (x?.isVector3) return this.set(1, 0, 0, x.x, 0, 1, 0, x.y, 0, 0, 1, x.z, 0, 0, 0, 1);
    return this.set(1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1);
  }
  makeRotationX(t) { const c = Math.cos(t), s = Math.sin(t); return this.set(1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0, 0, 0, 0, 1); }
  makeRotationY(t) { const c = Math.cos(t), s = Math.sin(t); return this.set(c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0, 0, 0, 0, 1); }
  makeRotationZ(t) { const c = Math.cos(t), s = Math.sin(t); return this.set(c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1); }
  makeRotationAxis(axis, angle) {
    const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c, x = axis.x, y = axis.y, z = axis.z, tx = t * x, ty = t * y;
    return this.set(tx * x + c, tx * y - s * z, tx * z + s * y, 0, tx * y + s * z, ty * y + c, ty * z - s * x, 0, tx * z - s * y, ty * z + s * x, t * z * z + c, 0, 0, 0, 0, 1);
  }
  makeScale(x, y, z) { return this.set(x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1); }
  makeRotationFromEuler(e) { return this.makeRotationFromQuaternion(_q1.setFromEuler(e, false)); }
  makeRotationFromQuaternion(q) { return this.compose(_zero3, q, _one3); }
  lookAt(eye, target, up) {
    const te = this.elements;
    _v3z.subVectors(eye, target);
    if (_v3z.lengthSq() === 0) _v3z.z = 1;
    _v3z.normalize();
    _v3x.crossVectors(up, _v3z);
    if (_v3x.lengthSq() === 0) { if (Math.abs(up.z) === 1) _v3z.x += 1e-4; else _v3z.z += 1e-4; _v3z.normalize(); _v3x.crossVectors(up, _v3z); }
    _v3x.normalize();
    _v3y.crossVectors(_v3z, _v3x);
    te[0] = _v3x.x; te[4] = _v3y.x; te[8] = _v3z.x;
    te[1] = _v3x.y; te[5] = _v3y.y; te[9] = _v3z.y;
    te[2] = _v3x.z; te[6] = _v3y.z; te[10] = _v3z.z;
    return this;
  }
  multiply(m) { return this.multiplyMatrices(this, m); }
  premultiply(m) { return this.multiplyMatrices(m, this); }
  multiplyMatrices(a, b) {
    const ae = a.elements, be = b.elements, te = this.elements;
    const a11 = ae[0], a12 = ae[4], a13 = ae[8], a14 = ae[12], a21 = ae[1], a22 = ae[5], a23 = ae[9], a24 = ae[13];
    const a31 = ae[2], a32 = ae[6], a33 = ae[10], a34 = ae[14], a41 = ae[3], a42 = ae[7], a43 = ae[11], a44 = ae[15];
    const b11 = be[0], b12 = be[4], b13 = be[8], b14 = be[12], b21 = be[1], b22 = be[5], b23 = be[9], b24 = be[13];
    const b31 = be[2], b32 = be[6], b33 = be[10], b34 = be[14], b41 = be[3], b42 = be[7], b43 = be[11], b44 = be[15];
    te[0] = a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41; te[4] = a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42;
    te[8] = a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43; te[12] = a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44;
    te[1] = a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41; te[5] = a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42;
    te[9] = a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43; te[13] = a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44;
    te[2] = a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41; te[6] = a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42;
    te[10] = a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43; te[14] = a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44;
    te[3] = a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41; te[7] = a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42;
    te[11] = a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43; te[15] = a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44;
    return this;
  }
  determinant() {
    const te = this.elements;
    const n11 = te[0], n12 = te[4], n13 = te[8], n14 = te[12], n21 = te[1], n22 = te[5], n23 = te[9], n24 = te[13];
    const n31 = te[2], n32 = te[6], n33 = te[10], n34 = te[14], n41 = te[3], n42 = te[7], n43 = te[11], n44 = te[15];
    return (
      n41 * (+n14 * n23 * n32 - n13 * n24 * n32 - n14 * n22 * n33 + n12 * n24 * n33 + n13 * n22 * n34 - n12 * n23 * n34) +
      n42 * (+n11 * n23 * n34 - n11 * n24 * n33 + n14 * n21 * n33 - n13 * n21 * n34 + n13 * n24 * n31 - n14 * n23 * n31) +
      n43 * (+n11 * n24 * n32 - n11 * n22 * n34 - n14 * n21 * n32 + n12 * n21 * n34 + n14 * n22 * n31 - n12 * n24 * n31) +
      n44 * (-n13 * n22 * n31 - n11 * n23 * n32 + n11 * n22 * n33 + n13 * n21 * n32 - n12 * n21 * n33 + n12 * n23 * n31)
    );
  }
  transpose() {
    const te = this.elements; let t;
    t = te[1]; te[1] = te[4]; te[4] = t; t = te[2]; te[2] = te[8]; te[8] = t; t = te[6]; te[6] = te[9]; te[9] = t;
    t = te[3]; te[3] = te[12]; te[12] = t; t = te[7]; te[7] = te[13]; te[13] = t; t = te[11]; te[11] = te[14]; te[14] = t;
    return this;
  }
  invert() {
    const te = this.elements;
    const n11 = te[0], n21 = te[1], n31 = te[2], n41 = te[3], n12 = te[4], n22 = te[5], n32 = te[6], n42 = te[7];
    const n13 = te[8], n23 = te[9], n33 = te[10], n43 = te[11], n14 = te[12], n24 = te[13], n34 = te[14], n44 = te[15];
    const t11 = n23 * n34 * n42 - n24 * n33 * n42 + n24 * n32 * n43 - n22 * n34 * n43 - n23 * n32 * n44 + n22 * n33 * n44;
    const t12 = n14 * n33 * n42 - n13 * n34 * n42 - n14 * n32 * n43 + n12 * n34 * n43 + n13 * n32 * n44 - n12 * n33 * n44;
    const t13 = n13 * n24 * n42 - n14 * n23 * n42 + n14 * n22 * n43 - n12 * n24 * n43 - n13 * n22 * n44 + n12 * n23 * n44;
    const t14 = n14 * n23 * n32 - n13 * n24 * n32 - n14 * n22 * n33 + n12 * n24 * n33 + n13 * n22 * n34 - n12 * n23 * n34;
    const det = n11 * t11 + n21 * t12 + n31 * t13 + n41 * t14;
    if (det === 0) return this.set(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const id = 1 / det;
    te[0] = t11 * id; te[1] = (n24 * n33 * n41 - n23 * n34 * n41 - n24 * n31 * n43 + n21 * n34 * n43 + n23 * n31 * n44 - n21 * n33 * n44) * id;
    te[2] = (n22 * n34 * n41 - n24 * n32 * n41 + n24 * n31 * n42 - n21 * n34 * n42 - n22 * n31 * n44 + n21 * n32 * n44) * id;
    te[3] = (n23 * n32 * n41 - n22 * n33 * n41 - n23 * n31 * n42 + n21 * n33 * n42 + n22 * n31 * n43 - n21 * n32 * n43) * id;
    te[4] = t12 * id; te[5] = (n13 * n34 * n41 - n14 * n33 * n41 + n14 * n31 * n43 - n11 * n34 * n43 - n13 * n31 * n44 + n11 * n33 * n44) * id;
    te[6] = (n14 * n32 * n41 - n12 * n34 * n41 - n14 * n31 * n42 + n11 * n34 * n42 + n12 * n31 * n44 - n11 * n32 * n44) * id;
    te[7] = (n12 * n33 * n41 - n13 * n32 * n41 + n13 * n31 * n42 - n11 * n33 * n42 - n12 * n31 * n43 + n11 * n32 * n43) * id;
    te[8] = t13 * id; te[9] = (n14 * n23 * n41 - n13 * n24 * n41 - n14 * n21 * n43 + n11 * n24 * n43 + n13 * n21 * n44 - n11 * n23 * n44) * id;
    te[10] = (n12 * n24 * n41 - n14 * n22 * n41 + n14 * n21 * n42 - n11 * n24 * n42 - n12 * n21 * n44 + n11 * n22 * n44) * id;
    te[11] = (n13 * n22 * n41 - n12 * n23 * n41 - n13 * n21 * n42 + n11 * n23 * n42 + n12 * n21 * n43 - n11 * n22 * n43) * id;
    te[12] = t14 * id; te[13] = (n13 * n24 * n31 - n14 * n23 * n31 + n14 * n21 * n33 - n11 * n24 * n33 - n13 * n21 * n34 + n11 * n23 * n34) * id;
    te[14] = (n14 * n22 * n31 - n12 * n24 * n31 - n14 * n21 * n32 + n11 * n24 * n32 + n12 * n21 * n34 - n11 * n22 * n34) * id;
    te[15] = (n12 * n23 * n31 - n13 * n22 * n31 + n13 * n21 * n32 - n11 * n23 * n32 - n12 * n21 * n33 + n11 * n22 * n33) * id;
    return this;
  }
  scale(v) {
    const te = this.elements, x = v.x, y = v.y, z = v.z;
    te[0] *= x; te[4] *= y; te[8] *= z; te[1] *= x; te[5] *= y; te[9] *= z;
    te[2] *= x; te[6] *= y; te[10] *= z; te[3] *= x; te[7] *= y; te[11] *= z;
    return this;
  }
  extractRotation(m) {
    const te = this.elements, me = m.elements;
    const lx = Math.hypot(me[0], me[1], me[2]);
    const ly = Math.hypot(me[4], me[5], me[6]);
    const lz = Math.hypot(me[8], me[9], me[10]);
    const sx = lx > 0 ? 1 / lx : 0;
    const sy = ly > 0 ? 1 / ly : 0;
    const sz = lz > 0 ? 1 / lz : 0;
    te[0] = me[0] * sx; te[1] = me[1] * sx; te[2] = me[2] * sx; te[3] = 0;
    te[4] = me[4] * sy; te[5] = me[5] * sy; te[6] = me[6] * sy; te[7] = 0;
    te[8] = me[8] * sz; te[9] = me[9] * sz; te[10] = me[10] * sz; te[11] = 0;
    te[12] = 0; te[13] = 0; te[14] = 0; te[15] = 1;
    return this;
  }
  getMaxScaleOnAxis() {
    const te = this.elements;
    return Math.sqrt(Math.max(te[0] * te[0] + te[1] * te[1] + te[2] * te[2], te[4] * te[4] + te[5] * te[5] + te[6] * te[6], te[8] * te[8] + te[9] * te[9] + te[10] * te[10]));
  }
  compose(pos, q, s) {
    const te = this.elements, x = q._x, y = q._y, z = q._z, w = q._w;
    const x2 = x + x, y2 = y + y, z2 = z + z, xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2, wx = w * x2, wy = w * y2, wz = w * z2;
    const sx = s.x, sy = s.y, sz = s.z;
    te[0] = (1 - (yy + zz)) * sx; te[1] = (xy + wz) * sx; te[2] = (xz - wy) * sx; te[3] = 0;
    te[4] = (xy - wz) * sy; te[5] = (1 - (xx + zz)) * sy; te[6] = (yz + wx) * sy; te[7] = 0;
    te[8] = (xz + wy) * sz; te[9] = (yz - wx) * sz; te[10] = (1 - (xx + yy)) * sz; te[11] = 0;
    te[12] = pos.x; te[13] = pos.y; te[14] = pos.z; te[15] = 1;
    return this;
  }
  decompose(pos, q, s) {
    const te = this.elements;
    let sx = Math.hypot(te[0], te[1], te[2]), sy = Math.hypot(te[4], te[5], te[6]), sz = Math.hypot(te[8], te[9], te[10]);
    if (this.determinant() < 0) sx = -sx;
    pos.x = te[12]; pos.y = te[13]; pos.z = te[14];
    _m4b.copy(this);
    const invSX = sx !== 0 ? 1 / sx : 0, invSY = sy !== 0 ? 1 / sy : 0, invSZ = sz !== 0 ? 1 / sz : 0;
    const e = _m4b.elements;
    e[0] *= invSX; e[1] *= invSX; e[2] *= invSX;
    e[4] *= invSY; e[5] *= invSY; e[6] *= invSY;
    e[8] *= invSZ; e[9] *= invSZ; e[10] *= invSZ;
    q.setFromRotationMatrix(_m4b);
    s.x = sx; s.y = sy; s.z = sz;
    return this;
  }
  makePerspective(left, right, top, bottom, near, far, coordinateSystem = WebGLCoordinateSystem, reversedDepth = false) {
    const te = this.elements, x = (2 * near) / (right - left), y = (2 * near) / (top - bottom);
    const a = (right + left) / (right - left), b = (top + bottom) / (top - bottom);
    let c, d;
    if (reversedDepth) {
      c = near / (far - near);
      d = (far * near) / (far - near);
    } else if (coordinateSystem === WebGPUCoordinateSystem) {
      c = -far / (far - near);
      d = -(far * near) / (far - near);
    } else {
      c = -(far + near) / (far - near);
      d = (-2 * far * near) / (far - near);
    }
    te[0] = x; te[4] = 0; te[8] = a; te[12] = 0;
    te[1] = 0; te[5] = y; te[9] = b; te[13] = 0;
    te[2] = 0; te[6] = 0; te[10] = c; te[14] = d;
    te[3] = 0; te[7] = 0; te[11] = -1; te[15] = 0;
    return this;
  }
  makeOrthographic(left, right, top, bottom, near, far, coordinateSystem = WebGLCoordinateSystem, reversedDepth = false) {
    const te = this.elements, w = 1 / (right - left), h = 1 / (top - bottom), p = 1 / (far - near);
    const x = (right + left) * w, y = (top + bottom) * h;
    let z, c;
    if (reversedDepth) {
      c = p;
      z = far * p;
    } else if (coordinateSystem === WebGPUCoordinateSystem) {
      c = -p;
      z = -near * p;
    } else {
      c = -2 * p;
      z = -(far + near) * p;
    }
    te[0] = 2 * w; te[4] = 0; te[8] = 0; te[12] = -x;
    te[1] = 0; te[5] = 2 * h; te[9] = 0; te[13] = -y;
    te[2] = 0; te[6] = 0; te[10] = c; te[14] = z;
    te[3] = 0; te[7] = 0; te[11] = 0; te[15] = 1;
    return this;
  }
  equals(m) { for (let i = 0; i < 16; i++) if (this.elements[i] !== m.elements[i]) return false; return true; }
  fromArray(a, o = 0) { for (let i = 0; i < 16; i++) this.elements[i] = a[o + i]; return this; }
  toArray(a = [], o = 0) { const te = this.elements; for (let i = 0; i < 16; i++) a[o + i] = te[i]; return a; }
}

export class Box2 {
  constructor(min = new Vector2(Infinity, Infinity), max = new Vector2(-Infinity, -Infinity)) {
    this.min = min; this.max = max;
  }
  set(mn, mx) { this.min.copy(mn); this.max.copy(mx); return this; }
  makeEmpty() { this.min.set(Infinity, Infinity); this.max.set(-Infinity, -Infinity); return this; }
  isEmpty() { return this.max.x < this.min.x || this.max.y < this.min.y; }
  expandByPoint(p) { this.min.min(p); this.max.max(p); return this; }
  getCenter(t) { return this.isEmpty() ? t.set(0, 0) : t.addVectors(this.min, this.max).multiplyScalar(0.5); }
  getSize(t) { return this.isEmpty() ? t.set(0, 0) : t.subVectors(this.max, this.min); }
  clone() { return new Box2().copy(this); }
  copy(b) { this.min.copy(b.min); this.max.copy(b.max); return this; }
}

export class Box3 {
  constructor(min = new Vector3(Infinity, Infinity, Infinity), max = new Vector3(-Infinity, -Infinity, -Infinity)) {
    this.min = min; this.max = max;
  }
  set(mn, mx) { this.min.copy(mn); this.max.copy(mx); return this; }
  makeEmpty() { this.min.set(Infinity, Infinity, Infinity); this.max.set(-Infinity, -Infinity, -Infinity); return this; }
  isEmpty() { return this.max.x < this.min.x || this.max.y < this.min.y || this.max.z < this.min.z; }
  copy(b) { this.min.copy(b.min); this.max.copy(b.max); return this; }
  clone() { return new Box3().copy(this); }
  expandByPoint(p) { this.min.min(p); this.max.max(p); return this; }
  expandByScalar(s) { this.min.addScalar(-s); this.max.addScalar(s); return this; }
  setFromPoints(pts) { this.makeEmpty(); for (const p of pts) this.expandByPoint(p); return this; }
  setFromBufferAttribute(attr) {
    this.makeEmpty();
    for (let i = 0; i < attr.count; i++) this.expandByPoint(_v3a.fromBufferAttribute(attr, i));
    return this;
  }
  setFromObject(obj) { this.makeEmpty(); return this.expandByObject(obj); }
  expandByObject(obj) {
    obj.updateWorldMatrix?.(false, false);
    if (obj.geometry) {
      if (!obj.geometry.boundingBox) obj.geometry.computeBoundingBox();
      if (obj.geometry.boundingBox && !obj.geometry.boundingBox.isEmpty()) {
        const b = obj.geometry.boundingBox.clone().applyMatrix4(obj.matrixWorld);
        this.union(b);
      }
    }
    for (const c of obj.children ?? []) this.expandByObject(c);
    return this;
  }
  union(b) { this.min.min(b.min); this.max.max(b.max); return this; }
  applyMatrix4(m) {
    if (this.isEmpty()) return this;
    const mn = this.min, mx = this.max;
    const pts = [
      [mn.x, mn.y, mn.z], [mn.x, mn.y, mx.z], [mn.x, mx.y, mn.z], [mn.x, mx.y, mx.z],
      [mx.x, mn.y, mn.z], [mx.x, mn.y, mx.z], [mx.x, mx.y, mn.z], [mx.x, mx.y, mx.z],
    ];
    this.makeEmpty();
    for (const [x, y, z] of pts) this.expandByPoint(_v3a.set(x, y, z).applyMatrix4(m));
    return this;
  }
  getCenter(t = new Vector3()) { return this.isEmpty() ? t.set(0, 0, 0) : t.addVectors(this.min, this.max).multiplyScalar(0.5); }
  getSize(t = new Vector3()) { return this.isEmpty() ? t.set(0, 0, 0) : t.subVectors(this.max, this.min); }
  getBoundingSphere(t = new Sphere()) {
    if (this.isEmpty()) t.makeEmpty();
    else { this.getCenter(t.center); t.radius = this.getSize(_v3a).length() * 0.5; }
    return t;
  }
  containsPoint(p) { return p.x >= this.min.x && p.x <= this.max.x && p.y >= this.min.y && p.y <= this.max.y && p.z >= this.min.z && p.z <= this.max.z; }
  clampPoint(p, t = new Vector3()) {
    return t.set(
      Math.max(this.min.x, Math.min(this.max.x, p.x)),
      Math.max(this.min.y, Math.min(this.max.y, p.y)),
      Math.max(this.min.z, Math.min(this.max.z, p.z)),
    );
  }
  distanceToPoint(p) { return this.clampPoint(p, _v3a).distanceTo(p); }
  intersectsBox(b) { return !(b.max.x < this.min.x || b.min.x > this.max.x || b.max.y < this.min.y || b.min.y > this.max.y || b.max.z < this.min.z || b.min.z > this.max.z); }
}

export class Sphere {
  constructor(center = new Vector3(), radius = -1) { this.center = center; this.radius = radius; }
  set(c, r) { this.center.copy(c); this.radius = r; return this; }
  makeEmpty() { this.center.set(0, 0, 0); this.radius = -1; return this; }
  isEmpty() { return this.radius < 0; }
  copy(s) { this.center.copy(s.center); this.radius = s.radius; return this; }
  clone() { return new Sphere().copy(this); }
  applyMatrix4(m) { this.center.applyMatrix4(m); this.radius *= m.getMaxScaleOnAxis(); return this; }
  union(s) {
    if (s.isEmpty()) return this;
    if (this.isEmpty()) return this.copy(s);
    const d = this.center.distanceTo(s.center);
    if (this.radius >= d + s.radius) return this;
    if (s.radius >= d + this.radius) return this.copy(s);
    const nr = (d + this.radius + s.radius) * 0.5;
    if (d > 0) this.center.lerp(s.center, (nr - this.radius) / d);
    this.radius = nr;
    return this;
  }
}

export class Plane {
  constructor(normal = new Vector3(1, 0, 0), constant = 0) { this.normal = normal; this.constant = constant; }
  set(n, c) { this.normal.copy(n); this.constant = c; return this; }
  setComponents(x, y, z, w) { this.normal.set(x, y, z); this.constant = w; return this; }
  setFromNormalAndCoplanarPoint(n, p) { this.normal.copy(n); this.constant = -p.dot(this.normal); return this; }
  normalize() { const inv = 1 / this.normal.length(); this.normal.multiplyScalar(inv); this.constant *= inv; return this; }
  distanceToPoint(p) { return this.normal.dot(p) + this.constant; }
  coplanarPoint(target = new Vector3()) { return target.copy(this.normal).multiplyScalar(-this.constant); }
  applyMatrix4(matrix, optionalNormalMatrix) {
    const normalMatrix = optionalNormalMatrix || _m3a.getNormalMatrix(matrix);
    const referencePoint = this.coplanarPoint(_v3a).applyMatrix4(matrix);
    const normal = this.normal.applyMatrix3(normalMatrix).normalize();
    this.constant = -referencePoint.dot(normal);
    return this;
  }
  copy(p) { this.normal.copy(p.normal); this.constant = p.constant; return this; }
  clone() { return new Plane().copy(this); }
}

export class Ray {
  constructor(origin = new Vector3(), direction = new Vector3(0, 0, -1)) { this.origin = origin; this.direction = direction; }
  set(o, d) { this.origin.copy(o); this.direction.copy(d); return this; }
  copy(r) { this.origin.copy(r.origin); this.direction.copy(r.direction); return this; }
  clone() { return new Ray().copy(this); }
  at(t, target = new Vector3()) { return target.copy(this.origin).addScaledVector(this.direction, t); }
  applyMatrix4(m) { this.origin.applyMatrix4(m); this.direction.transformDirection(m); return this; }
  intersectsSphere(s) {
    _v3a.subVectors(s.center, this.origin);
    const tca = _v3a.dot(this.direction);
    const d2 = _v3a.dot(_v3a) - tca * tca;
    const r2 = s.radius * s.radius;
    if (d2 > r2) return false;
    const thc = Math.sqrt(r2 - d2);
    return tca + thc >= 0;
  }
  intersectBox(box, target = new Vector3()) {
    const o = this.origin, d = this.direction;
    const invx = 1 / d.x, invy = 1 / d.y, invz = 1 / d.z;
    let tmin = ((invx >= 0 ? box.min.x : box.max.x) - o.x) * invx;
    let tmax = ((invx >= 0 ? box.max.x : box.min.x) - o.x) * invx;
    const tymin = ((invy >= 0 ? box.min.y : box.max.y) - o.y) * invy;
    const tymax = ((invy >= 0 ? box.max.y : box.min.y) - o.y) * invy;
    if (tmin > tymax || tymin > tmax) return null;
    if (tymin > tmin || Number.isNaN(tmin)) tmin = tymin;
    if (tymax < tmax || Number.isNaN(tmax)) tmax = tymax;
    const tzmin = ((invz >= 0 ? box.min.z : box.max.z) - o.z) * invz;
    const tzmax = ((invz >= 0 ? box.max.z : box.min.z) - o.z) * invz;
    if (tmin > tzmax || tzmin > tmax) return null;
    if (tzmin > tmin || Number.isNaN(tmin)) tmin = tzmin;
    if (tzmax < tmax || Number.isNaN(tmax)) tmax = tzmax;
    if (tmax < 0) return null;
    return this.at(tmin >= 0 ? tmin : tmax, target);
  }
  intersectsBox(box) { return this.intersectBox(box, _v3b) !== null; }
  intersectPlane(plane, target = new Vector3()) {
    const denom = plane.normal.dot(this.direction);
    if (denom === 0) return plane.distanceToPoint(this.origin) === 0 ? target.copy(this.origin) : null;
    const t = -(this.origin.dot(plane.normal) + plane.constant) / denom;
    return t >= 0 ? this.at(t, target) : null;
  }
}

export class Line3 {
  constructor(start = new Vector3(), end = new Vector3()) { this.start = start; this.end = end; }
  set(s, e) { this.start.copy(s); this.end.copy(e); return this; }
  copy(l) { this.start.copy(l.start); this.end.copy(l.end); return this; }
  clone() { return new Line3().copy(this); }
  delta(t = new Vector3()) { return t.subVectors(this.end, this.start); }
  distance() { return this.start.distanceTo(this.end); }
  at(t, target = new Vector3()) { return this.delta(target).multiplyScalar(t).add(this.start); }
  closestPointToPointParameter(pt, clampToLine) {
    _v3a.subVectors(pt, this.start); _v3b.subVectors(this.end, this.start);
    const l2 = _v3b.dot(_v3b);
    let t = l2 > 0 ? _v3b.dot(_v3a) / l2 : 0;
    return clampToLine ? MathUtils.clamp(t, 0, 1) : t;
  }
  closestPointToPoint(pt, clampToLine, target = new Vector3()) {
    return this.delta(target).multiplyScalar(this.closestPointToPointParameter(pt, clampToLine)).add(this.start);
  }
}

export class Triangle {
  constructor(a = new Vector3(), b = new Vector3(), c = new Vector3()) { this.a = a; this.b = b; this.c = c; }
  set(a, b, c) { this.a.copy(a); this.b.copy(b); this.c.copy(c); return this; }
  getNormal(t = new Vector3()) {
    t.subVectors(this.c, this.b); _v3a.subVectors(this.a, this.b); t.cross(_v3a);
    const l2 = t.lengthSq(); return l2 > 0 ? t.multiplyScalar(1 / Math.sqrt(l2)) : t.set(0, 0, 0);
  }
  getArea() { _v3a.subVectors(this.c, this.b); _v3b.subVectors(this.a, this.b); return _v3a.cross(_v3b).length() * 0.5; }
}

export class Frustum {
  constructor(p0 = new Plane(), p1 = new Plane(), p2 = new Plane(), p3 = new Plane(), p4 = new Plane(), p5 = new Plane()) {
    this.planes = [p0, p1, p2, p3, p4, p5];
  }
  setFromProjectionMatrix(m, coordinateSystem = WebGLCoordinateSystem) {
    const p = this.planes, me = m.elements;
    const me0 = me[0], me1 = me[1], me2 = me[2], me3 = me[3], me4 = me[4], me5 = me[5], me6 = me[6], me7 = me[7];
    const me8 = me[8], me9 = me[9], me10 = me[10], me11 = me[11], me12 = me[12], me13 = me[13], me14 = me[14], me15 = me[15];
    p[0].setComponents(me3 - me0, me7 - me4, me11 - me8, me15 - me12).normalize();
    p[1].setComponents(me3 + me0, me7 + me4, me11 + me8, me15 + me12).normalize();
    p[2].setComponents(me3 + me1, me7 + me5, me11 + me9, me15 + me13).normalize();
    p[3].setComponents(me3 - me1, me7 - me5, me11 - me9, me15 - me13).normalize();
    p[4].setComponents(me3 - me2, me7 - me6, me11 - me10, me15 - me14).normalize();
    if (coordinateSystem === WebGPUCoordinateSystem) {
      p[5].setComponents(me2, me6, me10, me14).normalize();
    } else {
      p[5].setComponents(me3 + me2, me7 + me6, me11 + me10, me15 + me14).normalize();
    }
    return this;
  }
  intersectsSphere(s) {
    for (let i = 0; i < 6; i++) if (this.planes[i].distanceToPoint(s.center) < -s.radius) return false;
    return true;
  }
  intersectsBox(b) {
    for (let i = 0; i < 6; i++) {
      const pl = this.planes[i];
      _v3a.set(pl.normal.x > 0 ? b.max.x : b.min.x, pl.normal.y > 0 ? b.max.y : b.min.y, pl.normal.z > 0 ? b.max.z : b.min.z);
      if (pl.distanceToPoint(_v3a) < 0) return false;
    }
    return true;
  }
  containsPoint(pt) { for (let i = 0; i < 6; i++) if (this.planes[i].distanceToPoint(pt) < 0) return false; return true; }
}

export class Spherical {
  constructor(radius = 1, phi = 0, theta = 0) { this.radius = radius; this.phi = phi; this.theta = theta; }
  set(r, p, t) { this.radius = r; this.phi = p; this.theta = t; return this; }
  copy(s) { this.radius = s.radius; this.phi = s.phi; this.theta = s.theta; return this; }
  makeSafe() { this.phi = MathUtils.clamp(this.phi, 1e-6, Math.PI - 1e-6); return this; }
  setFromVector3(v) { return this.setFromCartesianCoords(v.x, v.y, v.z); }
  setFromCartesianCoords(x, y, z) {
    this.radius = Math.hypot(x, y, z);
    if (this.radius === 0) { this.theta = 0; this.phi = 0; }
    else { this.theta = Math.atan2(x, z); this.phi = Math.acos(MathUtils.clamp(y / this.radius, -1, 1)); }
    return this;
  }
}

export class Curve {
  constructor() {
    this.arcLengthDivisions = 200;
    this.cacheArcLengths = null;
    this.needsUpdate = false;
  }
  getPoint() { return new Vector3(); }
  getPointAt(u, out) {
    const t = this.getUtoTmapping(MathUtils.clamp(u, 0, 1));
    return this.getPoint(t, out);
  }
  getPoints(divisions = 5) {
    const pts = [];
    for (let d = 0; d <= divisions; d++) pts.push(this.getPoint(d / divisions));
    return pts;
  }
  getSpacedPoints(divisions = 5) {
    const pts = [];
    for (let d = 0; d <= divisions; d++) pts.push(this.getPointAt(d / divisions));
    return pts;
  }
  getLength() {
    const lengths = this.getLengths();
    return lengths[lengths.length - 1];
  }
  getLengths(divisions = this.arcLengthDivisions) {
    if (this.cacheArcLengths && this.cacheArcLengths.length === divisions + 1 && !this.needsUpdate) {
      return this.cacheArcLengths;
    }
    this.needsUpdate = false;
    const cache = [0];
    let last = this.getPoint(0);
    let sum = 0;
    for (let p = 1; p <= divisions; p++) {
      const current = this.getPoint(p / divisions);
      const dx = current.x - last.x;
      const dy = current.y - last.y;
      const dz = (current.z ?? 0) - (last.z ?? 0);
      sum += Math.hypot(dx, dy, dz);
      cache.push(sum);
      last = current;
    }
    this.cacheArcLengths = cache;
    return cache;
  }
  updateArcLengths() {
    this.needsUpdate = true;
    this.getLengths();
  }
  getUtoTmapping(u, distance) {
    const arcLengths = this.getLengths();
    const il = arcLengths.length;
    const totalLength = arcLengths[il - 1];
    if (totalLength <= 1e-12) return MathUtils.clamp(u, 0, 1);
    const targetArcLength = distance !== undefined ? distance : u * totalLength;
    if (targetArcLength <= 0) return 0;
    if (targetArcLength >= totalLength) return 1;
    let low = 0, high = il - 1;
    while (low <= high) {
      const mid = (low + high) >> 1;
      const cmp = arcLengths[mid] - targetArcLength;
      if (cmp < 0) low = mid + 1;
      else if (cmp > 0) high = mid - 1;
      else return mid / (il - 1);
    }
    const i = Math.max(0, Math.min(il - 2, high));
    const lenBefore = arcLengths[i];
    const segLen = arcLengths[i + 1] - lenBefore;
    const frac = segLen > 1e-12 ? (targetArcLength - lenBefore) / segLen : 0;
    return (i + frac) / (il - 1);
  }
  getTangent(t, out = new Vector3()) {
    const d = 1e-4, t1 = Math.max(0, t - d), t2 = Math.min(1, t + d);
    const p1 = this.getPoint(t1), p2 = this.getPoint(t2);
    out.set(p2.x - p1.x, p2.y - p1.y, (p2.z ?? 0) - (p1.z ?? 0));
    if (out.lengthSq() > 1e-16) return out.normalize();
    return out.set(1, 0, 0);
  }
  getTangentAt(u, out) {
    const t = this.getUtoTmapping(MathUtils.clamp(u, 0, 1));
    return this.getTangent(t, out);
  }
  /**
   * Compute twist-free Rotation-Minimizing Frames (RMF) using Wang-Jüttler-Zheng-Liu (2008)
   * double reflection, avoiding Frenet-Serret inflection flips. Closed loops apply uniform
   * end-to-end twist correction so frame 0 and frame `segments` match smoothly.
   */
  computeFrenetFrames(segments, closed = false) {
    const segs = Math.max(1, Math.floor(segments));
    const positions = new Array(segs + 1);
    const tangents = new Array(segs + 1);
    const normals = new Array(segs + 1);
    const binormals = new Array(segs + 1);
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      positions[i] = this.getPointAt(u, new Vector3());
      tangents[i] = this.getTangentAt(u, new Vector3());
    }
    // Initial normal orthogonal to t0 using the least-aligned cardinal axis
    const t0 = tangents[0];
    const ax = Math.abs(t0.x), ay = Math.abs(t0.y), az = Math.abs(t0.z);
    const refAxis = (ax <= ay && ax <= az)
      ? new Vector3(1, 0, 0)
      : (ay <= az ? new Vector3(0, 1, 0) : new Vector3(0, 0, 1));
    const n0 = new Vector3().crossVectors(t0, refAxis).normalize();
    normals[0] = n0;
    binormals[0] = new Vector3().crossVectors(t0, n0).normalize();

    const v1 = new Vector3(), rL = new Vector3(), tL = new Vector3(), v2 = new Vector3();
    for (let i = 0; i < segs; i++) {
      const prevN = normals[i];
      const prevT = tangents[i];
      const curT = tangents[i + 1];
      v1.subVectors(positions[i + 1], positions[i]);
      const c1 = v1.dot(v1);
      let nextN;
      if (c1 > 1e-12) {
        const k1 = (2 / c1) * v1.dot(prevN);
        rL.copy(prevN).addScaledVector(v1, -k1);
        const k2 = (2 / c1) * v1.dot(prevT);
        tL.copy(prevT).addScaledVector(v1, -k2);
        v2.subVectors(curT, tL);
        const c2 = v2.dot(v2);
        nextN = c2 > 1e-12
          ? rL.clone().addScaledVector(v2, -(2 / c2) * v2.dot(rL))
          : rL.clone();
      } else {
        nextN = prevN.clone();
      }
      // Gram-Schmidt re-orthogonalize against curT
      nextN.addScaledVector(curT, -nextN.dot(curT));
      if (nextN.lengthSq() > 1e-12) nextN.normalize();
      else {
        const alt = Math.abs(curT.x) < 0.9 ? new Vector3(1, 0, 0) : new Vector3(0, 1, 0);
        nextN.crossVectors(curT, alt).normalize();
      }
      normals[i + 1] = nextN;
      binormals[i + 1] = new Vector3().crossVectors(curT, nextN).normalize();
    }

    if (closed) {
      let theta = Math.acos(MathUtils.clamp(normals[0].dot(normals[segs]), -1, 1)) / segs;
      const cross0 = new Vector3().crossVectors(normals[0], normals[segs]);
      if (tangents[0].dot(cross0) > 0) theta = -theta;
      for (let i = 1; i <= segs; i++) {
        normals[i].applyAxisAngle(tangents[i], theta * i).normalize();
        binormals[i].crossVectors(tangents[i], normals[i]).normalize();
      }
    }
    return { tangents, normals, binormals };
  }
}

export class LineCurve3 extends Curve {
  constructor(v1 = new Vector3(), v2 = new Vector3()) { super(); this.isLineCurve3 = true; this.type = 'LineCurve3'; this.v1 = v1; this.v2 = v2; }
  getPoint(t, out = new Vector3()) { return out.lerpVectors(this.v1, this.v2, t); }
}

export class QuadraticBezierCurve extends Curve {
  constructor(v0 = new Vector2(), v1 = new Vector2(), v2 = new Vector2()) {
    super();
    this.isQuadraticBezierCurve = true;
    this.type = 'QuadraticBezierCurve';
    this.v0 = v0;
    this.v1 = v1;
    this.v2 = v2;
  }
  getPoint(t, out = new Vector2()) {
    const u = 1 - t;
    const uu = u * u, twoUt = 2 * u * t, tt = t * t;
    return out.set(
      uu * this.v0.x + twoUt * this.v1.x + tt * this.v2.x,
      uu * this.v0.y + twoUt * this.v1.y + tt * this.v2.y,
    );
  }
}

export class CubicBezierCurve extends Curve {
  constructor(v0 = new Vector2(), v1 = new Vector2(), v2 = new Vector2(), v3 = new Vector2()) {
    super();
    this.isCubicBezierCurve = true;
    this.type = 'CubicBezierCurve';
    this.v0 = v0;
    this.v1 = v1;
    this.v2 = v2;
    this.v3 = v3;
  }
  getPoint(t, out = new Vector2()) {
    const u = 1 - t;
    const u3 = u * u * u, u2t = 3 * u * u * t, ut2 = 3 * u * t * t, t3 = t * t * t;
    return out.set(
      u3 * this.v0.x + u2t * this.v1.x + ut2 * this.v2.x + t3 * this.v3.x,
      u3 * this.v0.y + u2t * this.v1.y + ut2 * this.v2.y + t3 * this.v3.y,
    );
  }
}

export class QuadraticBezierCurve3 extends Curve {
  constructor(v0 = new Vector3(), v1 = new Vector3(), v2 = new Vector3()) {
    super();
    this.isQuadraticBezierCurve3 = true;
    this.type = 'QuadraticBezierCurve3';
    this.v0 = v0;
    this.v1 = v1;
    this.v2 = v2;
  }
  getPoint(t, out = new Vector3()) {
    const u = 1 - t;
    const uu = u * u, twoUt = 2 * u * t, tt = t * t;
    return out.set(
      uu * this.v0.x + twoUt * this.v1.x + tt * this.v2.x,
      uu * this.v0.y + twoUt * this.v1.y + tt * this.v2.y,
      uu * (this.v0.z ?? 0) + twoUt * (this.v1.z ?? 0) + tt * (this.v2.z ?? 0),
    );
  }
}

export class CubicBezierCurve3 extends Curve {
  constructor(v0 = new Vector3(), v1 = new Vector3(), v2 = new Vector3(), v3 = new Vector3()) {
    super();
    this.isCubicBezierCurve3 = true;
    this.type = 'CubicBezierCurve3';
    this.v0 = v0;
    this.v1 = v1;
    this.v2 = v2;
    this.v3 = v3;
  }
  getPoint(t, out = new Vector3()) {
    const u = 1 - t;
    const u3 = u * u * u, u2t = 3 * u * u * t, ut2 = 3 * u * t * t, t3 = t * t * t;
    return out.set(
      u3 * this.v0.x + u2t * this.v1.x + ut2 * this.v2.x + t3 * this.v3.x,
      u3 * this.v0.y + u2t * this.v1.y + ut2 * this.v2.y + t3 * this.v3.y,
      u3 * (this.v0.z ?? 0) + u2t * (this.v1.z ?? 0) + ut2 * (this.v2.z ?? 0) + t3 * (this.v3.z ?? 0),
    );
  }
  getTangent(t, out = new Vector3()) {
    const u = 1 - t;
    const a = 3 * u * u, b = 6 * u * t, c = 3 * t * t;
    out.set(
      a * (this.v1.x - this.v0.x) + b * (this.v2.x - this.v1.x) + c * (this.v3.x - this.v2.x),
      a * (this.v1.y - this.v0.y) + b * (this.v2.y - this.v1.y) + c * (this.v3.y - this.v2.y),
      a * ((this.v1.z ?? 0) - (this.v0.z ?? 0)) + b * ((this.v2.z ?? 0) - (this.v1.z ?? 0)) + c * ((this.v3.z ?? 0) - (this.v2.z ?? 0)),
    );
    if (out.lengthSq() > 1e-14) return out.normalize();
    return super.getTangent(t, out);
  }
}

export class Timer {
  constructor() {
    this._previousTime = 0;
    this._currentTime = 0;
    this._startTime = (typeof performance !== 'undefined' ? performance.now() : Date.now());
    this._delta = 0;
    this._elapsed = 0;
    this._timescale = 1;
    this._document = null;
    this._pageVisibilityHandler = null;
    this._useFixedDelta = false;
    this._fixedDelta = 16.67;
    this._usePageVisibilityAPI = false;
  }
  connect(documentRef) {
    this._document = documentRef ?? null;
    if (this._document && typeof this._document.addEventListener === 'function') {
      this._usePageVisibilityAPI = true;
      this._pageVisibilityHandler = () => {
        if (this._document.hidden === false) this.reset();
      };
      this._document.addEventListener('visibilitychange', this._pageVisibilityHandler, false);
    }
    return this;
  }
  disconnect() {
    if (this._document && this._pageVisibilityHandler && typeof this._document.removeEventListener === 'function') {
      this._document.removeEventListener('visibilitychange', this._pageVisibilityHandler);
    }
    this._document = null;
    this._pageVisibilityHandler = null;
    this._usePageVisibilityAPI = false;
    return this;
  }
  getDelta() { return this._delta / 1000; }
  getElapsed() { return this._elapsed / 1000; }
  getTimescale() { return this._timescale; }
  setTimescale(timescale) { this._timescale = timescale; return this; }
  reset() {
    this._currentTime = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - this._startTime;
    this._previousTime = this._currentTime;
    return this;
  }
  dispose() { this.disconnect(); }
  update(timestamp) {
    if (this._usePageVisibilityAPI && this._document?.hidden) {
      this._delta = 0;
      return this;
    }
    this._previousTime = this._currentTime;
    this._currentTime = (timestamp !== undefined ? timestamp : (typeof performance !== 'undefined' ? performance.now() : Date.now())) - this._startTime;
    this._delta = (this._currentTime - this._previousTime) * this._timescale;
    this._elapsed += this._delta;
    return this;
  }
}

function _evalHermiteCubic(x0, x1, x2, x3, w, dt0, dt1, dt2, uniformTension) {
  let t1, t2;
  if (uniformTension !== null) {
    t1 = uniformTension * (x2 - x0);
    t2 = uniformTension * (x3 - x1);
  } else {
    t1 = ((x1 - x0) / dt0 - (x2 - x0) / (dt0 + dt1) + (x2 - x1) / dt1) * dt1;
    t2 = ((x2 - x1) / dt1 - (x3 - x1) / (dt1 + dt2) + (x3 - x2) / dt2) * dt1;
  }
  const c0 = x1;
  const c1 = t1;
  const c2 = -3 * x1 + 3 * x2 - t2 - 2 * t1;
  const c3 = 2 * x1 - 2 * x2 + t2 + t1;
  return ((c3 * w + c2) * w + c1) * w + c0;
}

export class CatmullRomCurve3 extends Curve {
  constructor(points = [], closed = false, curveType = 'centripetal', tension = 0.5) {
    super();
    this.isCatmullRomCurve3 = true;
    this.type = 'CatmullRomCurve3';
    this.points = points;
    this.closed = closed;
    this.curveType = curveType;
    this.tension = tension;
  }
  getPoint(t, out = new Vector3()) {
    const pts = this.points, l = pts.length;
    if (l === 0) return out.set(0, 0, 0);
    if (l === 1) return out.copy(pts[0]);
    const tc = MathUtils.clamp(t, 0, 1);
    const p = (l - (this.closed ? 0 : 1)) * tc;
    let i = Math.floor(p), w = p - i;
    if (this.closed) {
      i = ((i % l) + l) % l;
    } else if (w === 0 && i === l - 1) {
      i = l - 2; w = 1;
    }
    const p1 = pts[i % l];
    const p2 = pts[(i + 1) % l];
    let p0, p3;
    if (this.closed || i > 0) {
      p0 = pts[(i - 1 + l) % l];
    } else {
      p0 = new Vector3().subVectors(p1, p2).add(p1);
    }
    if (this.closed || i + 2 < l) {
      p3 = pts[(i + 2) % l];
    } else {
      p3 = new Vector3().subVectors(p2, p1).add(p2);
    }
    if (this.curveType === 'centripetal' || this.curveType === 'chordal') {
      const pow = this.curveType === 'chordal' ? 0.5 : 0.25;
      let dt0 = Math.pow(p0.distanceToSquared(p1), pow);
      let dt1 = Math.pow(p1.distanceToSquared(p2), pow);
      let dt2 = Math.pow(p2.distanceToSquared(p3), pow);
      if (dt1 < 1e-4) dt1 = 1.0;
      if (dt0 < 1e-4) dt0 = dt1;
      if (dt2 < 1e-4) dt2 = dt1;
      return out.set(
        _evalHermiteCubic(p0.x, p1.x, p2.x, p3.x, w, dt0, dt1, dt2, null),
        _evalHermiteCubic(p0.y, p1.y, p2.y, p3.y, w, dt0, dt1, dt2, null),
        _evalHermiteCubic(p0.z, p1.z, p2.z, p3.z, w, dt0, dt1, dt2, null),
      );
    }
    const tension = this.tension ?? 0.5;
    return out.set(
      _evalHermiteCubic(p0.x, p1.x, p2.x, p3.x, w, 1, 1, 1, tension),
      _evalHermiteCubic(p0.y, p1.y, p2.y, p3.y, w, 1, 1, 1, tension),
      _evalHermiteCubic(p0.z, p1.z, p2.z, p3.z, w, 1, 1, 1, tension),
    );
  }
}

function _buildClampedKnots(nPoints, degree) {
  const m = nPoints + degree + 1;
  const knots = new Array(m);
  const interior = nPoints - degree;
  for (let i = 0; i < m; i++) {
    if (i <= degree) knots[i] = 0;
    else if (i >= nPoints) knots[i] = 1;
    else knots[i] = (i - degree) / Math.max(1, interior);
  }
  return knots;
}

function _nurbsFindSpan(p, u, U) {
  const n = U.length - p - 2;
  if (u >= U[n + 1]) return n;
  if (u <= U[p]) return p;
  let low = p, high = n + 1;
  let mid = (low + high) >> 1;
  while (u < U[mid] || u >= U[mid + 1]) {
    if (u < U[mid]) high = mid;
    else low = mid;
    mid = (low + high) >> 1;
  }
  return mid;
}

function _nurbsBasisFunctions(span, u, p, U) {
  const N = new Array(p + 1).fill(0);
  const left = new Array(p + 1).fill(0);
  const right = new Array(p + 1).fill(0);
  N[0] = 1;
  for (let j = 1; j <= p; j++) {
    left[j] = u - U[span + 1 - j];
    right[j] = U[span + j] - u;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      const denom = right[r + 1] + left[j - r];
      const temp = denom !== 0 ? N[r] / denom : 0;
      N[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    N[j] = saved;
  }
  return N;
}

/**
 * Rational B-Spline (NURBS) curve supporting both Three.js `new NURBSCurve(degree, knots, controlPoints, startKnot, endKnot)`
 * and auto-clamped knot vectors when `knots` is omitted/null. Evaluated via Cox-de Boor recursion.
 */
export class NURBSCurve extends Curve {
  constructor(degree = 3, knots = null, controlPoints = [], startKnot = 0, endKnot = null) {
    super();
    this.isNURBSCurve = true;
    this.type = 'NURBSCurve';
    this.controlPoints = (controlPoints ?? []).map((p) => ({
      x: p.x ?? p[0] ?? 0,
      y: p.y ?? p[1] ?? 0,
      z: p.z ?? p[2] ?? 0,
      w: p.w ?? p[3] ?? 1,
    }));
    const n = this.controlPoints.length;
    this.degree = n > 0 ? Math.max(1, Math.min(Math.floor(degree), n - 1)) : Math.max(1, Math.floor(degree));
    this.knots = Array.isArray(knots) && knots.length >= n + this.degree + 1
      ? knots.slice()
      : (n > 0 ? _buildClampedKnots(n, this.degree) : []);
    this.startKnot = startKnot ?? 0;
    this.endKnot = endKnot ?? Math.max(0, this.knots.length - 1);
  }
  getPoint(t, out = new Vector3()) {
    const P = this.controlPoints;
    const n = P.length;
    if (n === 0) return out.set(0, 0, 0);
    if (n === 1) return out.set(P[0].x, P[0].y, P[0].z);
    const U = this.knots;
    const p = this.degree;
    const uMin = U[this.startKnot] ?? U[p] ?? 0;
    const uMax = U[this.endKnot] ?? U[n] ?? 1;
    const u = MathUtils.clamp(uMin + MathUtils.clamp(t, 0, 1) * (uMax - uMin), U[p], U[n]);
    const span = _nurbsFindSpan(p, u, U);
    const N = _nurbsBasisFunctions(span, u, p, U);
    let hx = 0, hy = 0, hz = 0, hw = 0;
    for (let j = 0; j <= p; j++) {
      const cp = P[span - p + j];
      const bw = N[j] * (cp.w ?? 1);
      hx += bw * cp.x;
      hy += bw * cp.y;
      hz += bw * cp.z;
      hw += bw;
    }
    const invW = Math.abs(hw) > 1e-12 ? 1 / hw : 1;
    return out.set(hx * invW, hy * invW, hz * invW);
  }
}

export class Path {
  constructor(points = []) { this.currentPoint = new Vector2(); this._pts = points.map((p) => p.clone()); }
  moveTo(x, y) { this.currentPoint.set(x, y); this._pts.push(new Vector2(x, y)); return this; }
  lineTo(x, y) { this.currentPoint.set(x, y); this._pts.push(new Vector2(x, y)); return this; }
  quadraticCurveTo(cx, cy, x, y) {
    const x0 = this.currentPoint.x, y0 = this.currentPoint.y;
    for (let i = 1; i <= 8; i++) {
      const t = i / 8, u = 1 - t;
      this._pts.push(new Vector2(u * u * x0 + 2 * u * t * cx + t * t * x, u * u * y0 + 2 * u * t * cy + t * t * y));
    }
    this.currentPoint.set(x, y); return this;
  }
  bezierCurveTo(c1x, c1y, c2x, c2y, x, y) {
    const x0 = this.currentPoint.x, y0 = this.currentPoint.y;
    for (let i = 1; i <= 12; i++) {
      const t = i / 12, u = 1 - t;
      this._pts.push(new Vector2(u * u * u * x0 + 3 * u * u * t * c1x + 3 * u * t * t * c2x + t * t * t * x, u * u * u * y0 + 3 * u * u * t * c1y + 3 * u * t * t * c2y + t * t * t * y));
    }
    this.currentPoint.set(x, y); return this;
  }
  absarc(ax, ay, r, sA, eA, cw = false) {
    let delta = eA - sA;
    if (cw && delta > 0) delta -= Math.PI * 2;
    if (!cw && delta < 0) delta += Math.PI * 2;
    const steps = Math.max(8, Math.ceil((Math.abs(delta) / (Math.PI * 2)) * 24));
    for (let i = 0; i <= steps; i++) {
      const a = sA + (delta * i) / steps;
      this._pts.push(new Vector2(ax + Math.cos(a) * r, ay + Math.sin(a) * r));
    }
    this.currentPoint.copy(this._pts.at(-1)); return this;
  }
  closePath() { if (this._pts.length > 1 && !this._pts[0].equals(this._pts.at(-1))) this._pts.push(this._pts[0].clone()); return this; }
  getPoints() { return this._pts.map((p) => p.clone()); }
}

export class Shape extends Path {
  constructor(points = []) { super(points); this.holes = []; }
  extractPoints(divs = 12) { return { shape: this.getPoints(divs), holes: this.holes.map((h) => h.getPoints(divs)) }; }
}

export class ShapePath {
  constructor() {
    this.type = 'ShapePath';
    this.color = new Color();
    this.subPaths = [];
    this.currentPath = null;
  }
  moveTo(x, y) { this.currentPath = new Path(); this.subPaths.push(this.currentPath); this.currentPath.moveTo(x, y); return this; }
  lineTo(x, y) { if (!this.currentPath) this.moveTo(0, 0); this.currentPath.lineTo(x, y); return this; }
  quadraticCurveTo(aCPx, aCPy, aX, aY) { if (!this.currentPath) this.moveTo(0, 0); this.currentPath.quadraticCurveTo(aCPx, aCPy, aX, aY); return this; }
  bezierCurveTo(aCP1x, aCP1y, aCP2x, aCP2y, aX, aY) { if (!this.currentPath) this.moveTo(0, 0); this.currentPath.bezierCurveTo(aCP1x, aCP1y, aCP2x, aCP2y, aX, aY); return this; }
  toShapes(isCCW = false) {
    const subPaths = this.subPaths;
    if (subPaths.length === 0) return [];
    const ptInPoly = (pt, poly) => {
      let inside = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
        const intersect = ((yi > pt.y) !== (yj > pt.y)) && (pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-12) + xi);
        if (intersect) inside = !inside;
      }
      return inside;
    };
    const solids = [];
    const holes = [];
    for (const sp of subPaths) {
      const pts = sp.getPoints();
      if (pts.length < 3) continue;
      const cw = ShapeUtils.isClockWise(pts);
      const isSolid = isCCW ? !cw : cw;
      if (isSolid) {
        const s = new Shape(pts);
        solids.push({ shape: s, pts });
      } else {
        holes.push({ path: sp, pts });
      }
    }
    if (solids.length === 0) {
      return holes.map((h) => new Shape(h.pts));
    }
    for (const h of holes) {
      let attached = false;
      for (const sol of solids) {
        if (ptInPoly(h.pts[0], sol.pts)) {
          sol.shape.holes.push(h.path);
          attached = true;
          break;
        }
      }
      if (!attached) solids.push({ shape: new Shape(h.pts), pts: h.pts });
    }
    return solids.map((s) => s.shape);
  }
}

export const ShapeUtils = {
  area(contour) {
    const n = contour.length; let a = 0;
    for (let p = n - 1, q = 0; q < n; p = q++) a += contour[p].x * contour[q].y - contour[q].x * contour[p].y;
    return a * 0.5;
  },
  isClockWise(pts) { return ShapeUtils.area(pts) < 0; },
  triangulateShape(contour) {
    const pts = contour.slice();
    if (pts.length > 1 && pts[0].equals(pts.at(-1))) pts.pop();
    const n = pts.length;
    if (n < 3) return [];
    const idx = Array.from({ length: n }, (_, i) => i);
    if (ShapeUtils.area(pts) < 0) idx.reverse();
    const faces = [];
    const ptInTri = (p, a, b, c) => {
      const c1 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
      const c2 = (c.x - b.x) * (p.y - b.y) - (c.y - b.y) * (p.x - b.x);
      const c3 = (a.x - c.x) * (p.y - c.y) - (a.y - c.y) * (p.x - c.x);
      return c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9;
    };
    let guard = n * n;
    while (idx.length > 3 && guard-- > 0) {
      let cut = false;
      for (let i = 0; i < idx.length; i++) {
        const ia = idx[(i - 1 + idx.length) % idx.length], ib = idx[i], ic = idx[(i + 1) % idx.length];
        const a = pts[ia], b = pts[ib], c = pts[ic];
        if ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) <= 1e-10) continue;
        let inside = false;
        for (let j = 0; j < idx.length; j++) {
          const ij = idx[j];
          if (ij !== ia && ij !== ib && ij !== ic && ptInTri(pts[ij], a, b, c)) { inside = true; break; }
        }
        if (!inside) { faces.push([ia, ib, ic]); idx.splice(i, 1); cut = true; break; }
      }
      if (!cut) break;
    }
    if (idx.length === 3) faces.push([idx[0], idx[1], idx[2]]);
    return faces;
  },
};

Color.prototype.isColor = true;
Vector2.prototype.isVector2 = true;
Vector3.prototype.isVector3 = true;
Vector4.prototype.isVector4 = true;
Euler.prototype.isEuler = true;
Quaternion.prototype.isQuaternion = true;
Matrix3.prototype.isMatrix3 = true;
Matrix4.prototype.isMatrix4 = true;
Box2.prototype.isBox2 = true;
Box3.prototype.isBox3 = true;
Sphere.prototype.isSphere = true;
Plane.prototype.isPlane = true;

const _v3a = new Vector3(), _v3b = new Vector3(), _v3x = new Vector3(), _v3y = new Vector3(), _v3z = new Vector3();
const _zero3 = new Vector3(0, 0, 0), _one3 = new Vector3(1, 1, 1);
const _q1 = new Quaternion();
const _m3a = new Matrix3();
const _m4a = new Matrix4(), _m4b = new Matrix4();
