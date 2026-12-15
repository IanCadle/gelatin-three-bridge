// Two-Tier `three/webgpu` + `three/tsl` Node-Graph AST & WebGPU 1.0 WGSL Compiler
// Powers `ProcThreeTree/src/webgpu.js`, `boytchev/tsl-textures`, and `norio/tokyo-platform`
// (imperative Fn/If/ElseIf/Else/Loop/Switch/Break/Continue/Discard/Var, MaterialX noise,
// texture2D/texture3D/pmremTexture/depth-compare, SSBO vertex pulling, live std140 UBOs,
// and subclassable PhysicalLightingModel / EnvironmentNode / QuadMesh passes).

const SWIZZLE_RE = /^[xyzw]{1,4}$|^[rgba]{1,4}$/;
const RGBA_TO_XYZW = { r: 'x', g: 'y', b: 'z', a: 'w' };

const WGSL_TYPE_MAP = {
  f32: 'f32',
  float: 'f32',
  i32: 'i32',
  int: 'i32',
  u32: 'u32',
  uint: 'u32',
  bool: 'bool',
  vec2: 'vec2<f32>',
  vec3: 'vec3<f32>',
  vec4: 'vec4<f32>',
  ivec2: 'vec2<i32>',
  ivec3: 'vec3<i32>',
  ivec4: 'vec4<i32>',
  uvec2: 'vec2<u32>',
  uvec3: 'vec3<u32>',
  uvec4: 'vec4<u32>',
  bvec2: 'vec2<bool>',
  bvec3: 'vec3<bool>',
  bvec4: 'vec4<bool>',
  mat2: 'mat2x2<f32>',
  mat3: 'mat3x3<f32>',
  mat4: 'mat4x4<f32>',
  color: 'vec3<f32>',
};

function normType(t) {
  if (!t) return 'f32';
  const k = String(t);
  if (k === 'float' || k === 'f32') return 'f32';
  if (k === 'int' || k === 'i32') return 'i32';
  if (k === 'uint' || k === 'u32') return 'u32';
  if (k === 'bool') return 'bool';
  if (k === 'color') return 'vec3';
  if (k === 'mat2' || k === 'mat2x2') return 'mat2';
  if (k === 'mat3' || k === 'mat3x3') return 'mat3';
  if (k === 'mat4' || k === 'mat4x4') return 'mat4';
  if (/^[iub]?vec[234]$/.test(k)) return k;
  return 'f32';
}

function wgslType(t) {
  return WGSL_TYPE_MAP[normType(t)] ?? 'f32';
}

function typeWidth(t) {
  const n = normType(t);
  if (n === 'f32' || n === 'i32' || n === 'u32' || n === 'bool') return 1;
  if (n === 'mat2') return 4;
  if (n === 'mat3') return 9;
  if (n === 'mat4') return 16;
  if (n.endsWith('2')) return 2;
  if (n.endsWith('3')) return 3;
  if (n.endsWith('4')) return 4;
  return 1;
}

function scalarKind(t) {
  const n = normType(t);
  if (n === 'i32' || n.startsWith('ivec')) return 'i32';
  if (n === 'u32' || n.startsWith('uvec')) return 'u32';
  if (n === 'bool' || n.startsWith('bvec')) return 'bool';
  return 'f32';
}

function makeVecType(scalar, width) {
  if (width <= 1) return scalar;
  const p = scalar === 'i32' ? 'ivec' : scalar === 'u32' ? 'uvec' : scalar === 'bool' ? 'bvec' : 'vec';
  return `${p}${width}`;
}

function fmtFloat(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '0.0';
  const s = String(n);
  return s.includes('.') || s.includes('e') || s.includes('E') ? s : `${s}.0`;
}

function inferUniformType(val) {
  if (typeof val === 'boolean') return 'bool';
  if (typeof val === 'number') return 'f32';
  if (val && typeof val === 'object') {
    if (val.isMatrix4 || (val.elements && val.elements.length === 16)) return 'mat4';
    if (val.isMatrix3 || (val.elements && val.elements.length === 9)) return 'mat3';
    if (val.isColor) return 'vec3';
    if (val.isVector4 || 'w' in val) return 'vec4';
    if (val.isVector3 || 'z' in val) return 'vec3';
    if (val.isVector2 || 'y' in val) return 'vec2';
    if (Array.isArray(val) || ArrayBuffer.isView(val)) {
      if (val.length === 16) return 'mat4';
      if (val.length === 9) return 'mat3';
      if (val.length === 4) return 'vec4';
      if (val.length === 3) return 'vec3';
      if (val.length === 2) return 'vec2';
    }
  }
  return 'f32';
}

function parseColorInput(args) {
  if (args.length === 1) {
    const a = args[0];
    if (a?.isNode) return a;
    if (typeof a === 'number') {
      const r = ((a >> 16) & 255) / 255;
      const g = ((a >> 8) & 255) / 255;
      const b = (a & 255) / 255;
      return makeNode('vec3', [float(r), float(g), float(b)], undefined, 'vec3');
    }
    if (typeof a === 'string') {
      const hex = a.startsWith('#') ? parseInt(a.slice(1), 16) : parseInt(a, 16);
      if (Number.isFinite(hex)) {
        return makeNode('vec3', [float(((hex >> 16) & 255) / 255), float(((hex >> 8) & 255) / 255), float((hex & 255) / 255)], undefined, 'vec3');
      }
    }
    if (a && typeof a === 'object' && 'r' in a) {
      return makeNode('vec3', [float(a.r), float(a.g), float(a.b)], undefined, 'vec3');
    }
  }
  if (args.length >= 3) {
    return makeNode('vec3', [wrap(args[0]), wrap(args[1]), wrap(args[2])], undefined, 'vec3');
  }
  return makeNode('vec3', [float(1), float(1), float(1)], undefined, 'vec3');
}

// ============================================================================
// Active Imperative Statement Block Stack (for Fn / If / Loop / Switch / Var)
// ============================================================================

const _blockStack = [];
let _nextVarId = 1;
let _nextUniformId = 1;
let _nextFnId = 1;

function currentBlock() {
  return _blockStack.length > 0 ? _blockStack[_blockStack.length - 1] : null;
}

function pushStatement(stmt) {
  const blk = currentBlock();
  if (blk) blk.push(stmt);
}

function captureBlock(fn, ...args) {
  const stmts = [];
  _blockStack.push(stmts);
  let ret;
  try {
    ret = fn(...args);
  } finally {
    _blockStack.pop();
  }
  return { stmts, ret };
}

// ============================================================================
// TslNode AST with Proxy Swizzles & Full Method Chaining
// ============================================================================

const SWIZZLE_PROXY_HANDLER = {
  get(target, prop, receiver) {
    if (prop in target || typeof prop === 'symbol') {
      return Reflect.get(target, prop, receiver);
    }
    if (typeof prop === 'string' && SWIZZLE_RE.test(prop)) {
      const mapped = prop.replace(/[rgba]/g, (c) => RGBA_TO_XYZW[c]);
      const baseT = target._hintType;
      const sk = baseT ? scalarKind(baseT) : 'f32';
      return makeNode('swizzle', [receiver], mapped, makeVecType(sk, mapped.length));
    }
    return undefined;
  },
};

export class TslNode {
  constructor(op, args = [], value = undefined, hintType = null) {
    this.isNode = true;
    this.op = op;
    this.args = args;
    this.value = value;
    this._hintType = hintType ? normType(hintType) : null;
    if (op === 'uniform' || op === 'uniformArray') {
      this._uniformId = _nextUniformId++;
      this._uniformName = value?.name ?? `u_tsl_${this._uniformId}`;
      this.group = null;
      // Preserve live `.value` getter/setter on UniformNode directly
      const initDesc = value && typeof value === 'object' && 'value' in value
        ? Object.getOwnPropertyDescriptor(value, 'value')
        : null;
      if (initDesc && (initDesc.get || initDesc.set)) {
        Object.defineProperty(this, 'value', initDesc);
      } else {
        this.value = value && typeof value === 'object' && 'value' in value ? value.value : value;
      }
    } else if (op === 'texture2d' || op === 'texture3d' || op === 'cubeTexture' || op === 'textureLoad' || op === 'pmremTexture') {
      this._texCfg = value?.texBox ? value : { ...value, texBox: { tex: value?.tex ?? null }, dynamic: Boolean(value?.dynamic) };
      Object.defineProperty(this, 'value', {
        enumerable: true,
        configurable: true,
        get: () => this._texCfg.texBox.tex,
        set: (v) => {
          this._texCfg.texBox.tex = v;
          this._texCfg.dynamic = true;
        },
      });
    }
  }

  setGroup(group) {
    this.group = group;
    return this;
  }

  setName(name) {
    if (this.op === 'uniform' || this.op === 'uniformArray') {
      this._uniformName = String(name).replace(/[^a-zA-Z0-9_]/g, '_');
    }
    this.name = name;
    return this;
  }

  // Arithmetic (supports multi-arg chaining matching Three.js TSL: `a.mul(b, c)`, `a.add(b, c)`)
  add(x, ...rest) { return rest.reduce((acc, v) => makeNode('add', [acc, wrap(v)]), makeNode('add', [this, wrap(x)])); }
  sub(x, ...rest) { return rest.reduce((acc, v) => makeNode('sub', [acc, wrap(v)]), makeNode('sub', [this, wrap(x)])); }
  mul(x, ...rest) { return rest.reduce((acc, v) => makeNode('mul', [acc, wrap(v)]), makeNode('mul', [this, wrap(x)])); }
  div(x, ...rest) { return rest.reduce((acc, v) => makeNode('div', [acc, wrap(v)]), makeNode('div', [this, wrap(x)])); }
  mod(x) { return makeNode('mod', [this, wrap(x)]); }
  negate() { return makeNode('neg', [this]); }
  oneMinus() { return makeNode('oneMinus', [this]); }
  reciprocal() { return makeNode('div', [float(1), this]); }

  // Math
  abs() { return makeNode('abs', [this]); }
  sign() { return makeNode('sign', [this]); }
  floor() { return makeNode('floor', [this]); }
  ceil() { return makeNode('ceil', [this]); }
  round() { return makeNode('round', [this]); }
  trunc() { return makeNode('trunc', [this]); }
  fract() { return makeNode('fract', [this]); }
  min(b) { return makeNode('min', [this, wrap(b)]); }
  max(b) { return makeNode('max', [this, wrap(b)]); }
  clamp(a = 0, b = 1) { return makeNode('clamp', [this, wrap(a), wrap(b)]); }
  saturate() { return makeNode('saturate', [this]); }
  mix(b, t) { return makeNode('mix', [this, wrap(b), wrap(t)]); }
  smoothstep(e0, e1) { return makeNode('smoothstep', [wrap(e0), wrap(e1), this]); }
  step(edge) { return makeNode('step', [wrap(edge), this]); }
  sin() { return makeNode('sin', [this]); }
  cos() { return makeNode('cos', [this]); }
  tan() { return makeNode('tan', [this]); }
  asin() { return makeNode('asin', [this]); }
  acos() { return makeNode('acos', [this]); }
  atan(b) { return b !== undefined ? makeNode('atan2', [this, wrap(b)]) : makeNode('atan', [this]); }
  pow(e) { return makeNode('pow', [this, wrap(e)]); }
  pow2() { return this.mul(this); }
  pow3() { return this.mul(this).mul(this); }
  pow4() { const s = this.mul(this); return s.mul(s); }
  exp() { return makeNode('exp', [this]); }
  exp2() { return makeNode('exp2', [this]); }
  log() { return makeNode('log', [this]); }
  log2() { return makeNode('log2', [this]); }
  sqrt() { return makeNode('sqrt', [this]); }
  inversesqrt() { return makeNode('inversesqrt', [this]); }
  inverseSqrt() { return makeNode('inversesqrt', [this]); }
  dot(b) { return makeNode('dot', [this, wrap(b)], undefined, 'f32'); }
  cross(b) { return makeNode('cross', [this, wrap(b)], undefined, 'vec3'); }
  length() { return makeNode('length', [this], undefined, 'f32'); }
  distance(b) { return makeNode('distance', [this, wrap(b)], undefined, 'f32'); }
  normalize() { return makeNode('normalize', [this]); }
  reflect(n) { return makeNode('reflect', [this, wrap(n)]); }
  refract(n, eta) { return makeNode('refract', [this, wrap(n), wrap(eta)]); }
  dFdx() { return makeNode('dFdx', [this]); }
  dFdy() { return makeNode('dFdy', [this]); }
  fwidth() { return makeNode('fwidth', [this]); }
  radians() { return makeNode('radians', [this]); }
  transformDirection(m) {
    return makeNode('mul', [makeNode('mat3', [wrap(m)], undefined, 'mat3'), this.toVec3()], undefined, 'vec3').normalize();
  }
  remap(inLow, inHigh, outLow = 0, outHigh = 1) {
    return makeNode('remap', [this, wrap(inLow), wrap(inHigh), wrap(outLow), wrap(outHigh)]);
  }
  remapClamp(inLow, inHigh, outLow = 0, outHigh = 1) {
    return makeNode('remapClamp', [this, wrap(inLow), wrap(inHigh), wrap(outLow), wrap(outHigh)]);
  }
  sRGBTransferOETF() { return makeNode('sRGBTransferOETF', [this]); }

  // Comparisons & logic
  equal(b) { return makeNode('eq', [this, wrap(b)], undefined, 'bool'); }
  notEqual(b) { return makeNode('ne', [this, wrap(b)], undefined, 'bool'); }
  lessThan(b) { return makeNode('lt', [this, wrap(b)], undefined, 'bool'); }
  lessThanEqual(b) { return makeNode('le', [this, wrap(b)], undefined, 'bool'); }
  greaterThan(b) { return makeNode('gt', [this, wrap(b)], undefined, 'bool'); }
  greaterThanEqual(b) { return makeNode('ge', [this, wrap(b)], undefined, 'bool'); }
  and(b) { return makeNode('and', [this, wrap(b)], undefined, 'bool'); }
  or(b) { return makeNode('or', [this, wrap(b)], undefined, 'bool'); }
  not() { return makeNode('not', [this], undefined, 'bool'); }
  bitAnd(b) { return makeNode('bitAnd', [this, wrap(b)]); }
  bitOr(b) { return makeNode('bitOr', [this, wrap(b)]); }
  bitXor(b) { return makeNode('bitXor', [this, wrap(b)]); }
  shiftLeft(b) { return makeNode('shl', [this, wrap(b)]); }
  shiftRight(b) { return makeNode('shr', [this, wrap(b)]); }

  // Select (TSL: `cond.select(trueVal, falseVal)` -> WGSL: `select(falseVal, trueVal, cond)`)
  select(trueVal, falseVal) {
    return makeNode('select', [this, wrap(trueVal), wrap(falseVal)]);
  }

  // Indexing (vectors & matrices: e.g. `modelWorldMatrix.element(0)`)
  element(idx) {
    return makeNode('element', [this, wrap(idx)]);
  }

  // Type conversions
  toFloat() { return makeNode('cast', [this], 'f32', 'f32'); }
  toInt() { return makeNode('cast', [this], 'i32', 'i32'); }
  toUint() { return makeNode('cast', [this], 'u32', 'u32'); }
  toBool() { return makeNode('cast', [this], 'bool', 'bool'); }
  toVec2() { return makeNode('vec2', [this], undefined, 'vec2'); }
  toVec3() { return makeNode('vec3', [this], undefined, 'vec3'); }
  toVec4() { return makeNode('vec4', [this], undefined, 'vec4'); }

  // Texture modifiers (`.sample(uv)`, `.level(lod)`, `.grad(dx, dy)`, `.compare(z)`)
  sample(uvNode) {
    if (this.op === 'texture2d' || this.op === 'texture3d' || this.op === 'cubeTexture') {
      return makeNode(this.op, [wrap(uvNode)], { ...this._texCfg }, 'vec4');
    }
    return makeNode('textureSample', [this, wrap(uvNode)], undefined, 'vec4');
  }
  level(lodNode) {
    if (this.op === 'texture2d' || this.op === 'texture3d' || this.op === 'cubeTexture' || this.op === 'textureLoad') {
      return makeNode(this.op, this.args, { ...this._texCfg, lod: wrap(lodNode) }, this._hintType || 'vec4');
    }
    return makeNode('textureLevel', [this, wrap(lodNode)], undefined, 'vec4');
  }
  grad(ddxNode, ddyNode) {
    if (this.op === 'texture2d') {
      return makeNode('texture2d', this.args, { ...this._texCfg, ddx: wrap(ddxNode), ddy: wrap(ddyNode) }, 'vec4');
    }
    return this;
  }
  compare(zNode) {
    if (this.op === 'texture2d') {
      return makeNode('texture2d', this.args, { ...this._texCfg, compare: wrap(zNode) }, 'f32');
    }
    return makeNode('textureCompare', [this, wrap(zNode)], undefined, 'f32');
  }

  // Imperative mutable locals & assignments
  toVar(name = '') {
    const id = _nextVarId++;
    const safeName = name ? String(name).replace(/[^a-zA-Z0-9_]/g, '_') : `v_${id}`;
    const vNode = makeNode('varRef', [], { id, name: `${safeName}_${id}`, init: this }, this._hintType);
    if (currentBlock()) {
      pushStatement({ kind: 'varDecl', id, name: `${safeName}_${id}`, init: this, varNode: vNode });
    }
    return vNode;
  }
  toConst(name = '') {
    return this.toVar(name);
  }
  assign(rhs) {
    const r = wrap(rhs);
    pushStatement({ kind: 'assign', op: '=', target: this, rhs: r });
    return this;
  }
  addAssign(rhs, ...rest) {
    const r = rest.reduce((acc, v) => acc.add(v), wrap(rhs));
    pushStatement({ kind: 'assign', op: '+=', target: this, rhs: r });
    return this;
  }
  subAssign(rhs, ...rest) {
    const r = rest.reduce((acc, v) => acc.sub(v), wrap(rhs));
    pushStatement({ kind: 'assign', op: '-=', target: this, rhs: r });
    return this;
  }
  mulAssign(rhs, ...rest) {
    const r = rest.reduce((acc, v) => acc.mul(v), wrap(rhs));
    pushStatement({ kind: 'assign', op: '*=', target: this, rhs: r });
    return this;
  }
  divAssign(rhs, ...rest) {
    const r = rest.reduce((acc, v) => acc.div(v), wrap(rhs));
    pushStatement({ kind: 'assign', op: '/=', target: this, rhs: r });
    return this;
  }
}

export function makeNode(op, args = [], value = undefined, hintType = null) {
  return new Proxy(new TslNode(op, args, value, hintType), SWIZZLE_PROXY_HANDLER);
}

export function wrap(v) {
  if (v && v.isNode) return v;
  if (typeof v === 'boolean') return makeNode('const', [], v, 'bool');
  if (typeof v === 'number') return makeNode('const', [], v, 'f32');
  if (v && typeof v === 'object') {
    if (v.isColor) return makeNode('vec3', [float(v.r), float(v.g), float(v.b)], undefined, 'vec3');
    if (v.isVector4) return makeNode('vec4', [float(v.x), float(v.y), float(v.z), float(v.w)], undefined, 'vec4');
    if (v.isVector3) return makeNode('vec3', [float(v.x), float(v.y), float(v.z)], undefined, 'vec3');
    if (v.isVector2) return makeNode('vec2', [float(v.x), float(v.y)], undefined, 'vec2');
  }
  return makeNode('const', [], 0, 'f32');
}

// ============================================================================
// Public TSL Constructors, Built-ins, Math, Noise & Control Flow
// ============================================================================

export const float = (v = 0) => (v?.isNode ? v.toFloat() : makeNode('const', [], Number(v) || 0, 'f32'));
export const int = (v = 0) => (v?.isNode ? v.toInt() : makeNode('const', [], (Number(v) | 0), 'i32'));
export const uint = (v = 0) => (v?.isNode ? v.toUint() : makeNode('const', [], (Number(v) >>> 0), 'u32'));
export const bool = (v = false) => (v?.isNode ? v.toBool() : makeNode('const', [], Boolean(v), 'bool'));
export const vec2 = (...a) => makeNode('vec2', a.length ? a.map(wrap) : [float(0)], undefined, 'vec2');
export const vec3 = (...a) => makeNode('vec3', a.length ? a.map(wrap) : [float(0)], undefined, 'vec3');
export const vec4 = (...a) => makeNode('vec4', a.length ? a.map(wrap) : [float(0)], undefined, 'vec4');
export const ivec2 = (...a) => makeNode('ivec2', a.length ? a.map(wrap) : [int(0)], undefined, 'ivec2');
export const ivec3 = (...a) => makeNode('ivec3', a.length ? a.map(wrap) : [int(0)], undefined, 'ivec3');
export const ivec4 = (...a) => makeNode('ivec4', a.length ? a.map(wrap) : [int(0)], undefined, 'ivec4');
export const uvec2 = (...a) => makeNode('uvec2', a.length ? a.map(wrap) : [uint(0)], undefined, 'uvec2');
export const uvec3 = (...a) => makeNode('uvec3', a.length ? a.map(wrap) : [uint(0)], undefined, 'uvec3');
export const uvec4 = (...a) => makeNode('uvec4', a.length ? a.map(wrap) : [uint(0)], undefined, 'uvec4');
export const mat2 = (...a) => makeNode('mat2', a.map(wrap), undefined, 'mat2');
export const mat3 = (...a) => makeNode('mat3', a.map(wrap), undefined, 'mat3');
export const mat4 = (...a) => makeNode('mat4', a.map(wrap), undefined, 'mat4');
export const color = (...a) => parseColorInput(a);

export const renderGroup = Object.freeze({ name: 'render', isNodeUniformsGroup: true });

export const uniform = (val, type) => {
  const unwrapped = val && typeof val === 'object' && 'value' in val ? val.value : val;
  const t = type ? normType(type) : inferUniformType(unwrapped);
  return makeNode('uniform', [t], val, t);
};
export const uniformArray = (arr, type = null) => {
  const list = Array.isArray(arr) ? arr : (arr?.value ?? []);
  const elemT = type ? normType(type) : (list.length > 0 ? inferUniformType(list[0]) : 'vec4');
  const len = Math.max(1, list.length | 0);
  return makeNode('uniformArray', [elemT, len], arr, elemT);
};
export const attribute = (name, type = 'vec4') => makeNode('attribute', [normType(type)], { name: String(name), instanced: false, divisor: 0 }, normType(type));
export const instancedBufferAttribute = (attrOrName, type = 'vec4') => {
  const name = typeof attrOrName === 'string' ? attrOrName : (attrOrName?.name || 'instAttr');
  const divisor = typeof attrOrName === 'object' && attrOrName?.meshPerAttribute ? attrOrName.meshPerAttribute : 1;
  return makeNode('attribute', [normType(type)], { name, instanced: true, divisor, ref: attrOrName }, normType(type));
};
export const varying = (node, name = '') => makeNode('varying', [wrap(node)], name || `v_tsl_${_nextVarId++}`);
export const varyingProperty = (type = 'vec3', name = '') => {
  const vName = name || `vp_tsl_${_nextVarId++}`;
  return makeNode('varyingProperty', [normType(type)], vName, normType(type));
};

export const texture = (tex, uvNode = null) =>
  makeNode('texture2d', uvNode ? [wrap(uvNode)] : [uv(0)], { tex, lod: null, ddx: null, ddy: null, compare: null, dynamic: uvNode === null }, 'vec4');
export const texture3D = (tex, uvwNode) =>
  makeNode('texture3d', [wrap(uvwNode)], { tex, lod: null }, 'vec4');
export const cubeTexture = (tex, dirNode = normalWorld, lodNode = null) =>
  makeNode('cubeTexture', [wrap(dirNode)], { tex, lod: lodNode ? wrap(lodNode) : null }, 'vec4');
export const textureLoad = (tex, coordNode, levelNode = null) =>
  makeNode('textureLoad', [wrap(coordNode)], { tex, lod: levelNode ? wrap(levelNode) : null }, 'vec4');
export const pmremTexture = (tex, dirNode, roughnessNode = float(0)) =>
  makeNode('pmremTexture', [wrap(dirNode), wrap(roughnessNode)], { tex }, 'vec4');
export const shadow = (light, lightShadow = light?.shadow ?? null) => {
  const n = makeNode('shadow', [], { light, shadow: lightShadow }, 'f32');
  n.light = light;
  n.shadow = lightShadow;
  n.setupRenderTarget = (s, builder) => {
    const w = s?.mapSize?.width || 1024;
    const h = s?.mapSize?.height || 1024;
    const shadowMap = builder?.createRenderTarget ? builder.createRenderTarget(w, h, { count: 0 }) : { width: w, height: h };
    return { shadowMap, depthTexture: shadowMap.depthTexture ?? null };
  };
  return n;
};

// Surface, Camera, Material & Scene Built-ins
export const positionLocal = makeNode('builtin', [], 'positionLocal', 'vec3');
export const positionGeometry = makeNode('builtin', [], 'positionGeometry', 'vec3');
export const positionWorld = makeNode('builtin', [], 'positionWorld', 'vec3');
export const positionView = makeNode('builtin', [], 'positionView', 'vec3');
export const positionViewDirection = makeNode('builtin', [], 'positionViewDirection', 'vec3');
export const normalLocal = makeNode('builtin', [], 'normalLocal', 'vec3');
export const normalWorld = makeNode('builtin', [], 'normalWorld', 'vec3');
export const normalWorldGeometry = makeNode('builtin', [], 'normalWorldGeometry', 'vec3');
export const normalView = makeNode('builtin', [], 'normalView', 'vec3');
export const tangentLocal = makeNode('builtin', [], 'tangentLocal', 'vec3');
export const tangentWorld = makeNode('builtin', [], 'tangentWorld', 'vec3');
export const cameraPosition = makeNode('builtin', [], 'cameraPosition', 'vec3');
export const cameraViewMatrix = makeNode('builtin', [], 'cameraViewMatrix', 'mat4');
export const cameraProjectionMatrix = makeNode('builtin', [], 'cameraProjectionMatrix', 'mat4');
export const cameraWorldMatrix = makeNode('builtin', [], 'cameraWorldMatrix', 'mat4');
export const time = makeNode('builtin', [], 'time', 'f32');
export const screenUV = makeNode('builtin', [], 'screenUV', 'vec2');
export const screenCoordinate = makeNode('builtin', [], 'screenCoordinate', 'vec2');
export const screenSize = makeNode('builtin', [], 'screenSize', 'vec2');
export const viewportSize = screenSize;
export const frontFacing = makeNode('builtin', [], 'frontFacing', 'bool');
export const modelWorldMatrix = makeNode('builtin', [], 'modelWorldMatrix', 'mat4');
export const modelNormalMatrix = makeNode('builtin', [], 'modelNormalMatrix', 'mat3');
export const modelViewMatrix = makeNode('builtin', [], 'modelViewMatrix', 'mat4');
export const projectionMatrix = makeNode('builtin', [], 'projectionMatrix', 'mat4');
export const vertexIndex = makeNode('builtin', [], 'vertexIndex', 'u32');
export const instanceIndex = makeNode('builtin', [], 'instanceIndex', 'u32');
export const output = makeNode('builtin', [], 'output', 'vec4');
export const velocity = makeNode('builtin', [], 'velocity', 'vec2');
export const matcapUV = makeNode('builtin', [], 'matcapUV', 'vec2');
export const diffuseColor = makeNode('builtin', [], 'diffuseColor', 'vec4');
export const roughness = makeNode('builtin', [], 'roughness', 'f32');
export const materialRoughness = makeNode('builtin', [], 'materialRoughness', 'f32');
export const materialMetalness = makeNode('builtin', [], 'materialMetalness', 'f32');
export const materialEmissive = makeNode('builtin', [], 'materialEmissive', 'vec3');
export const materialEnvIntensity = makeNode('builtin', [], 'materialEnvIntensity', 'f32');
export const materialReference = (propName, type = 'float') => {
  const refType = String(type || 'float');
  const hint = refType === 'texture' ? 'vec4' : normType(refType);
  return makeNode('materialRef', [refType], { propName: String(propName), refType }, hint);
};
export const vertexColor = (idx = 0) => makeNode('builtin', [idx | 0], 'vertexColor', 'vec4');
export const uv = (idx = 0) => makeNode('uv', [], idx | 0, 'vec2');
export const equirectUV = (dir) => makeNode('equirectUV', [wrap(dir)], undefined, 'vec2');
export const transformNormalToView = (n) => makeNode('transformNormalToView', [wrap(n)], undefined, 'vec3');
export const sRGBTransferOETF = (c) => makeNode('sRGBTransferOETF', [wrap(c)]);
export const transpose = (m) => makeNode('transpose', [wrap(m)]);
export const rotate = (pos, rot) => makeNode('rotate', [wrap(pos), wrap(rot)]);

// Standalone Math Functions
export const add = (a, b, ...rest) => rest.reduce((acc, x) => acc.add(x), wrap(a).add(b));
export const sub = (a, b, ...rest) => rest.reduce((acc, x) => acc.sub(x), wrap(a).sub(b));
export const mul = (a, b, ...rest) => rest.reduce((acc, x) => acc.mul(x), wrap(a).mul(b));
export const div = (a, b, ...rest) => rest.reduce((acc, x) => acc.div(x), wrap(a).div(b));
export const mod = (a, b) => wrap(a).mod(b);
export const abs = (x) => wrap(x).abs();
export const sign = (x) => wrap(x).sign();
export const floor = (x) => wrap(x).floor();
export const ceil = (x) => wrap(x).ceil();
export const round = (x) => wrap(x).round();
export const trunc = (x) => wrap(x).trunc();
export const fract = (x) => wrap(x).fract();
export const min = (a, b) => wrap(a).min(b);
export const max = (a, b) => wrap(a).max(b);
export const clamp = (x, a = 0, b = 1) => wrap(x).clamp(a, b);
export const saturate = (x) => wrap(x).saturate();
export const oneMinus = (x) => wrap(x).oneMinus();
export const mix = (a, b, t) => wrap(a).mix(b, t);
export const smoothstep = (e0, e1, x) => makeNode('smoothstep', [wrap(e0), wrap(e1), wrap(x)]);
export const step = (edge, x) => makeNode('step', [wrap(edge), wrap(x)]);
export const sin = (x) => wrap(x).sin();
export const cos = (x) => wrap(x).cos();
export const tan = (x) => wrap(x).tan();
export const asin = (x) => wrap(x).asin();
export const acos = (x) => wrap(x).acos();
export const atan = (y, x) => (x !== undefined ? makeNode('atan2', [wrap(y), wrap(x)]) : wrap(y).atan());
export const atan2 = (y, x) => makeNode('atan2', [wrap(y), wrap(x)]);
export const pow = (a, b) => wrap(a).pow(b);
export const pow2 = (x) => wrap(x).pow2();
export const pow3 = (x) => wrap(x).pow3();
export const pow4 = (x) => wrap(x).pow4();
export const exp = (x) => wrap(x).exp();
export const exp2 = (x) => wrap(x).exp2();
export const log = (x) => wrap(x).log();
export const log2 = (x) => wrap(x).log2();
export const sqrt = (x) => wrap(x).sqrt();
export const inversesqrt = (x) => wrap(x).inversesqrt();
export const inverseSqrt = inversesqrt;
export const radians = (x) => wrap(x).radians();
export const reciprocal = (x) => wrap(x).reciprocal();
export const or = (a, b, ...rest) => rest.reduce((acc, x) => acc.or(x), wrap(a).or(b));
export const and = (a, b, ...rest) => rest.reduce((acc, x) => acc.and(x), wrap(a).and(b));
export const not = (a) => wrap(a).not();
export const dot = (a, b) => wrap(a).dot(b);
export const cross = (a, b) => wrap(a).cross(b);
export const length = (x) => wrap(x).length();
export const distance = (a, b) => wrap(a).distance(b);
export const normalize = (x) => wrap(x).normalize();
export const reflect = (i, n) => wrap(i).reflect(n);
export const refract = (i, n, eta) => wrap(i).refract(n, eta);
export const dFdx = (x) => wrap(x).dFdx();
export const dFdy = (x) => wrap(x).dFdy();
export const fwidth = (x) => wrap(x).fwidth();
export const remap = (x, inLow, inHigh, outLow = 0, outHigh = 1) => wrap(x).remap(inLow, inHigh, outLow, outHigh);
export const remapClamp = (x, inLow, inHigh, outLow = 0, outHigh = 1) => wrap(x).remapClamp(inLow, inHigh, outLow, outHigh);
export const select = (cond, trueVal, falseVal) => wrap(cond).select(trueVal, falseVal);

// MaterialX Procedural Noise Built-ins (`boytchev/tsl-textures`)
export const mx_noise_float = (p, amplitude = 1, pivot = 0) =>
  makeNode('mx_noise_float', [wrap(p), wrap(amplitude), wrap(pivot)], undefined, 'f32');
export const mx_noise_vec3 = (p, amplitude = 1, pivot = 0) =>
  makeNode('mx_noise_vec3', [wrap(p), wrap(amplitude), wrap(pivot)], undefined, 'vec3');
export const mx_fractal_noise_float = (p, octaves = 3, lacunarity = 2, diminish = 0.5, amplitude = 1) =>
  makeNode('mx_fractal_noise_float', [wrap(p), wrap(octaves), wrap(lacunarity), wrap(diminish), wrap(amplitude)], undefined, 'f32');
export const mx_fractal_noise_vec3 = (p, octaves = 3, lacunarity = 2, diminish = 0.5, amplitude = 1) =>
  makeNode('mx_fractal_noise_vec3', [wrap(p), wrap(octaves), wrap(lacunarity), wrap(diminish), wrap(amplitude)], undefined, 'vec3');
export const mx_worley_noise_float = (p, jitter = 1) =>
  makeNode('mx_worley_noise_float', [wrap(p), wrap(jitter)], undefined, 'f32');
export const mx_worley_noise_vec2 = (p, jitter = 1) =>
  makeNode('mx_worley_noise_vec2', [wrap(p), wrap(jitter)], undefined, 'vec2');
export const mx_worley_noise_vec3 = (p, jitter = 1) =>
  makeNode('mx_worley_noise_vec3', [wrap(p), wrap(jitter)], undefined, 'vec3');
export const mx_cell_noise_float = (p) =>
  makeNode('mx_cell_noise_float', [wrap(p)], undefined, 'f32');

// Imperative Control Flow Builders
export const Var = (node, name) => wrap(node).toVar(name);

export function If(cond, thenFn) {
  const { stmts } = captureBlock(() => thenFn?.());
  const stmt = { kind: 'if', branches: [{ cond: wrap(cond), body: stmts }], elseBody: null };
  pushStatement(stmt);
  const chain = {
    ElseIf(c2, b2) {
      const { stmts: s2 } = captureBlock(() => b2?.());
      stmt.branches.push({ cond: wrap(c2), body: s2 });
      return chain;
    },
    Else(b3) {
      const { stmts: s3 } = captureBlock(() => b3?.());
      stmt.elseBody = s3;
      return chain;
    },
  };
  return chain;
}

const LOOP_DIM_NAMES = ['i', 'j', 'k', 'l', 'm', 'n'];

function parseLoopSpec(params, defaultName = 'i') {
  let start = int(0);
  let end = int(1);
  let varType = 'i32';
  let condition = '<';
  let update = '+=';
  let stepVal = null;
  let name = defaultName;
  let whileCond = null;

  if (typeof params === 'number') {
    end = int(params);
  } else if (params?.isNode) {
    if (params._hintType === 'bool') {
      whileCond = params;
    } else {
      end = params.toInt();
    }
  } else if (params && typeof params === 'object') {
    varType = normType(params.type ?? 'i32');
    const castCtor = varType === 'u32' ? uint : varType === 'f32' ? float : int;
    start = params.start !== undefined ? castCtor(params.start) : castCtor(0);
    end = params.end !== undefined ? castCtor(params.end) : castCtor(1);
    condition = params.condition ?? '<';
    update = params.update ?? '+=';
    stepVal = params.step !== undefined ? castCtor(params.step) : castCtor(1);
    name = params.name ?? defaultName;
  }
  if (!stepVal) {
    stepVal = varType === 'u32' ? uint(1) : varType === 'f32' ? float(1) : int(1);
  }
  return { start, end, varType, condition, update, stepVal, name, whileCond };
}

export function Loop(...rawArgs) {
  if (rawArgs.length === 0) return;
  const bodyFn = typeof rawArgs[rawArgs.length - 1] === 'function' ? rawArgs[rawArgs.length - 1] : null;
  const specArgs = bodyFn ? rawArgs.slice(0, -1) : rawArgs;
  if (specArgs.length === 0) return;

  const specs = specArgs.map((p, idx) => parseLoopSpec(p, LOOP_DIM_NAMES[idx] ?? `i${idx}`));
  const ctx = {};
  const vars = specs.map((sp) => {
    const id = _nextVarId++;
    const varName = `${sp.name}_${id}`;
    const varNode = makeNode('varRef', [], { id, name: varName, isLoopVar: true }, sp.varType);
    ctx[sp.name] = varNode;
    return { ...sp, varName, varNode };
  });
  if (!ctx.i && vars.length > 0) ctx.i = vars[0].varNode;

  const { stmts: innerBody } = captureBlock(() => bodyFn?.(ctx));

  // Build nested loop AST from innermost to outermost
  let body = innerBody;
  for (let d = vars.length - 1; d >= 0; d--) {
    const v = vars[d];
    const stmt = {
      kind: 'loop',
      whileCond: v.whileCond,
      varName: v.varName,
      varType: v.varType,
      start: v.start,
      end: v.end,
      condition: v.condition,
      update: v.update,
      stepVal: v.stepVal,
      body,
    };
    body = [stmt];
  }
  pushStatement(body[0]);
}

export function Switch(selector, bodyFn) {
  const cases = [];
  let defaultBody = null;
  const ctx = {
    Case(val, fn) {
      const vals = Array.isArray(val) ? val : [val];
      const { stmts } = captureBlock(() => fn?.());
      cases.push({ values: vals.map((v) => (typeof v === 'number' ? (v | 0) : Number(v) | 0)), body: stmts });
      return ctx;
    },
    Default(fn) {
      const { stmts } = captureBlock(() => fn?.());
      defaultBody = stmts;
      return ctx;
    },
  };
  if (typeof bodyFn === 'function') {
    bodyFn(ctx);
  }
  pushStatement({ kind: 'switch', selector: wrap(selector), cases, defaultBody });
  return ctx;
}

export function Break() {
  pushStatement({ kind: 'break' });
}

export function Continue() {
  pushStatement({ kind: 'continue' });
}

export function Discard(cond) {
  if (cond !== undefined) {
    If(cond, () => { pushStatement({ kind: 'discard' }); });
  } else {
    pushStatement({ kind: 'discard' });
  }
}

export function Fn(jsFn, layout = null) {
  const fnId = _nextFnId++;
  const callable = (...rawArgs) => {
    const wrappedArgs = rawArgs.map(wrap);
    return makeNode('fnCall', wrappedArgs, { fnId, jsFn, get layout() { return callable.layout; } });
  };
  callable.isTslFn = true;
  callable.fnId = fnId;
  callable.jsFn = jsFn;
  callable.layout = layout;
  callable.setLayout = (l) => {
    callable.layout = l;
    return callable;
  };
  return callable;
}

export const mrt = (outputs) => makeNode('mrt', [], outputs, 'vec4');
export const pass = (scene, camera) => makeNode('pass', [scene, camera], undefined, 'vec4');

// ============================================================================
// Subclassable `LightingModel`, `PhysicalLightingModel`, & `EnvironmentNode`
// (Enables `norio/tokyo-platform`'s StationLightingModel & RadianceOnlyEnvironmentNode!)
// ============================================================================

export class LightingModel {
  constructor() {
    this.isLightingModel = true;
  }
  start(_builder) {}
  direct(_lightData, _builder) {}
  indirectDiffuse(_builder) {}
  indirectSpecular(_builder) {}
  finish(_builder) {}
}

export class PhysicalLightingModel extends LightingModel {
  _computeMultiscattering(dfg, f0) {
    // Fdez-Agüera (2019) multi-scattering microfacet IBL (matches Three.js r187 PhysicalLightingModel)
    const FssEss = f0.mul(dfg.x).add(dfg.y);
    const Ess = dfg.x.add(dfg.y).clamp(0.001, 1.0);
    const Ems = Ess.oneMinus();
    const Favg = f0.add(f0.oneMinus().mul(0.047619));
    const Fms = FssEss.mul(Favg).div(max(Ems.mul(Favg).oneMinus(), 0.001));
    return { single: FssEss, multi: Fms.mul(Ems), Ess };
  }

  start(builder) {
    builder.context.reflectedLight = {
      directDiffuse: vec3(0, 0, 0).toVar('directDiffuse'),
      directSpecular: vec3(0, 0, 0).toVar('directSpecular'),
      indirectDiffuse: vec3(0, 0, 0).toVar('indirectDiffuse'),
      indirectSpecular: vec3(0, 0, 0).toVar('indirectSpecular'),
    };
    const N = builder.context.normalView ?? builder.context.normalWorld;
    const V = builder.context.viewDirView ?? builder.context.viewDir;
    const ndv = dot(N, V).clamp(0.001, 1.0);
    const rough = clamp(builder.context.roughness, 0.045, 1.0);
    const metal = clamp(builder.context.metalness, 0.0, 1.0);
    const baseCol = builder.context.diffuseColor;

    // Karis/Lazarov analytical DFG LUT (matches Three.js r187 16x16 DFG LUT with zero extra texture slot!)
    const r = vec4(-1.0, -0.0275, -0.572, 0.022).mul(rough).add(vec4(1.0, 0.0425, 1.04, -0.04));
    const a004 = min(r.x.mul(r.x), ndv.mul(-9.28).exp2()).mul(r.x).add(r.y);
    this.dfg = vec2(-1.04, 1.04).mul(a004).add(vec2(r.z, r.w)).clamp(0.0, 1.0).toVar('dfg');

    const dielec = this._computeMultiscattering(this.dfg, vec3(0.04, 0.04, 0.04));
    this.singleScatteringDielectric = dielec.single.toVar('singleScatteringDielectric');
    this.multiScatteringDielectric = dielec.multi.toVar('multiScatteringDielectric');

    const f0Blended = mix(vec3(0.04, 0.04, 0.04), baseCol, metal);
    this.multiScatteringCompensation = f0Blended.mul(dielec.Ess.reciprocal().sub(1.0)).add(1.0).toVar('multiScatteringComp');
  }

  direct(lightData, builder) {
    const N = builder.context.normalView ?? builder.context.normalWorld;
    const V = builder.context.viewDirView ?? builder.context.viewDir;
    const L = normalize(lightData.lightDirection);
    const H = normalize(L.add(V));
    const ndl = dot(N, L).clamp(0.0, 1.0);
    const ndh = dot(N, H).clamp(0.0, 1.0);
    const ndv = dot(N, V).clamp(0.001, 1.0);
    const vdh = dot(V, H).clamp(0.0, 1.0);

    const rough = clamp(builder.context.roughness, 0.045, 1.0);
    const metal = clamp(builder.context.metalness, 0.0, 1.0);
    const baseCol = builder.context.diffuseColor;

    // Three.js r187 BRDF_GGX: D_GGX + V_GGX_SmithCorrelated + F_Schlick + multiScatteringCompensation
    const alpha = rough.mul(rough);
    const a2 = alpha.mul(alpha);
    const dDenom = ndh.pow2().mul(a2.sub(1.0)).add(1.0);
    const D = a2.div(max(dDenom.pow2().mul(3.14159265), 1e-6));
    const gv = ndl.mul(a2.add(a2.oneMinus().mul(ndv.pow2())).sqrt());
    const gl = ndv.mul(a2.add(a2.oneMinus().mul(ndl.pow2())).sqrt());
    const V_ggx = float(0.5).div(max(gv.add(gl), 1e-5));

    const fres5 = pow(vdh.oneMinus(), 5.0);
    const f0Dielec = vec3(0.04, 0.04, 0.04);
    const f0Blended = mix(f0Dielec, baseCol, metal);
    const F_dielec = f0Dielec.add(vec3(1.0, 1.0, 1.0).sub(f0Dielec).mul(fres5));
    const F_spec = f0Blended.add(vec3(1.0, 1.0, 1.0).sub(f0Blended).mul(fres5));
    const spec = F_spec.mul(D.mul(V_ggx)).mul(this.multiScatteringCompensation ?? float(1.0));

    const diff = baseCol.mul(metal.oneMinus()).mul(0.31830988).mul(F_dielec.oneMinus());
    const irradiance = lightData.lightColor.mul(ndl);
    builder.context.reflectedLight.directDiffuse.addAssign(diff.mul(irradiance));
    builder.context.reflectedLight.directSpecular.addAssign(spec.mul(irradiance));
  }

  indirectDiffuse(builder) {
    if (!builder.context.irradiance) return;
    const metal = clamp(builder.context.metalness, 0.0, 1.0);
    const ao = builder.context.ao ?? float(1.0);
    const totalDielec = (this.singleScatteringDielectric ?? vec3(0.04, 0.04, 0.04))
      .add(this.multiScatteringDielectric ?? vec3(0, 0, 0));
    builder.context.reflectedLight.indirectDiffuse.addAssign(
      builder.context.irradiance
        .mul(builder.context.diffuseColor)
        .mul(metal.oneMinus())
        .mul(totalDielec.oneMinus())
        .mul(0.31830988)
        .mul(ao),
    );
  }

  indirectSpecular(builder) {
    const N = builder.context.normalView ?? builder.context.normalWorld;
    const V = builder.context.viewDirView ?? builder.context.viewDir;
    const ndv = dot(N, V).clamp(0.001, 1.0);
    const rough = clamp(builder.context.roughness, 0.045, 1.0);
    const metal = clamp(builder.context.metalness, 0.0, 1.0);
    const ao = builder.context.ao ?? float(1.0);
    const baseCol = builder.context.diffuseColor;

    const dfg = this.dfg ?? vec2(0.5, 0.04);
    const singleDielec = this.singleScatteringDielectric ?? vec3(0.04, 0.04, 0.04);
    const multiDielec = this.multiScatteringDielectric ?? vec3(0, 0, 0);
    const met = this._computeMultiscattering(dfg, baseCol);

    const singleScatter = mix(singleDielec, met.single, metal);
    const multiScatter = mix(multiDielec, met.multi, metal);
    const totalDielec = singleDielec.add(multiDielec);

    const iblIrr = builder.context.iblIrradiance ?? vec3(0.18, 0.2, 0.24);
    const cosineWeightedIrr = iblIrr.mul(0.31830988);
    const rad = builder.context.radiance ?? builder.context.iblRadiance ?? vec3(0.0, 0.0, 0.0);

    // Lagarde specular occlusion (Three.js r187 computeSpecularOcclusion)
    const specOcc = clamp(pow(ndv.add(ao), rough.mul(-16.0).sub(1.0).exp2()).sub(1.0).add(ao), 0.0, 1.0);
    builder.context.reflectedLight.indirectSpecular.addAssign(
      rad.mul(singleScatter).add(multiScatter.mul(cosineWeightedIrr)).mul(specOcc),
    );
    builder.context.reflectedLight.indirectDiffuse.addAssign(
      baseCol.mul(metal.oneMinus()).mul(totalDielec.oneMinus()).mul(cosineWeightedIrr).mul(ao),
    );
  }

  finish(builder) {
    const rl = builder.context.reflectedLight;
    const out = rl.directDiffuse
      .add(rl.directSpecular)
      .add(rl.indirectDiffuse)
      .add(rl.indirectSpecular)
      .add(builder.context.emissive ?? vec3(0, 0, 0));
    builder.context.outgoingLight = out.toVar('outgoingLight');
  }
}

export class EnvironmentNode {
  constructor(envMap = null) {
    this.isEnvironmentNode = true;
    this.envMap = envMap;
  }
  setup(builder) {
    if (!this.envMap) return vec3(0.12, 0.14, 0.18);
    const R = reflect(builder.context.viewDir.negate(), builder.context.normalWorld);
    return pmremTexture(this.envMap, R, builder.context.roughness).rgb;
  }
}

// ============================================================================
// MaterialX Noise & Helper WGSL Library (Tree-Shaken)
// ============================================================================

const TSL_HELPERS_WGSL = {
  pcg3d: `fn tsl_pcg3d(v_in: vec3<u32>) -> vec3<u32> {
  var v = v_in * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3<u32>(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}`,
  grad3: `fn tsl_grad3(p: vec3<i32>, f: vec3<f32>) -> f32 {
  let h = tsl_pcg3d(bitcast<vec3<u32>>(p));
  let g = vec3<f32>(h & vec3<u32>(0x7fffffu)) * (2.0 / 8388607.0) - vec3<f32>(1.0);
  return dot(normalize(g + vec3<f32>(1e-5)), f);
}`,
  mx_noise_float: `fn tsl_mx_noise_f32(p: vec3<f32>, amp: f32, pivot: f32) -> f32 {
  let i = vec3<i32>(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let n000 = tsl_grad3(i + vec3<i32>(0, 0, 0), f - vec3<f32>(0.0, 0.0, 0.0));
  let n100 = tsl_grad3(i + vec3<i32>(1, 0, 0), f - vec3<f32>(1.0, 0.0, 0.0));
  let n010 = tsl_grad3(i + vec3<i32>(0, 1, 0), f - vec3<f32>(0.0, 1.0, 0.0));
  let n110 = tsl_grad3(i + vec3<i32>(1, 1, 0), f - vec3<f32>(1.0, 1.0, 0.0));
  let n001 = tsl_grad3(i + vec3<i32>(0, 0, 1), f - vec3<f32>(0.0, 0.0, 1.0));
  let n101 = tsl_grad3(i + vec3<i32>(1, 0, 1), f - vec3<f32>(1.0, 0.0, 1.0));
  let n011 = tsl_grad3(i + vec3<i32>(0, 1, 1), f - vec3<f32>(0.0, 1.0, 1.0));
  let n111 = tsl_grad3(i + vec3<i32>(1, 1, 1), f - vec3<f32>(1.0, 1.0, 1.0));
  let nx00 = mix(n000, n100, u.x); let nx10 = mix(n010, n110, u.x);
  let nx01 = mix(n001, n101, u.x); let nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z) * amp + pivot;
}`,
  mx_noise_vec3: `fn tsl_mx_noise_vec3(p: vec3<f32>, amp: f32, pivot: f32) -> vec3<f32> {
  return vec3<f32>(
    tsl_mx_noise_f32(p, amp, pivot),
    tsl_mx_noise_f32(p + vec3<f32>(31.7, 17.3, 47.1), amp, pivot),
    tsl_mx_noise_f32(p + vec3<f32>(73.1, 59.9, 13.7), amp, pivot)
  );
}`,
  mx_fractal_noise_float: `fn tsl_mx_fbm_f32(p_in: vec3<f32>, oct: i32, lac: f32, dim: f32, amp_in: f32) -> f32 {
  var p = p_in;
  var sum = 0.0;
  var amp = amp_in;
  let n = clamp(oct, 1, 12);
  for (var k: i32 = 0; k < n; k = k + 1) {
    sum += tsl_mx_noise_f32(p, amp, 0.0);
    p *= lac;
    amp *= dim;
  }
  return sum;
}`,
  mx_fractal_noise_vec3: `fn tsl_mx_fbm_vec3(p_in: vec3<f32>, oct: i32, lac: f32, dim: f32, amp_in: f32) -> vec3<f32> {
  var p = p_in;
  var sum = vec3<f32>(0.0);
  var amp = amp_in;
  let n = clamp(oct, 1, 12);
  for (var k: i32 = 0; k < n; k = k + 1) {
    sum += tsl_mx_noise_vec3(p, amp, 0.0);
    p *= lac;
    amp *= dim;
  }
  return sum;
}`,
  mx_worley: `fn tsl_mx_worley_f32(p: vec3<f32>, jitter: f32) -> f32 {
  let cell = vec3<i32>(floor(p));
  let local = fract(p);
  var minD = 8.0;
  for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        let off = vec3<i32>(dx, dy, dz);
        let h = tsl_pcg3d(bitcast<vec3<u32>>(cell + off));
        let rnd = vec3<f32>(h & vec3<u32>(0x7fffffu)) * (1.0 / 8388607.0);
        let diff = vec3<f32>(off) + rnd * jitter - local;
        minD = min(minD, dot(diff, diff));
      }
    }
  }
  return sqrt(minD);
}`,
  mx_worley_vec2: `fn tsl_mx_worley_vec2(p: vec3<f32>, jitter: f32) -> vec2<f32> {
  let cell = vec3<i32>(floor(p));
  let local = fract(p);
  var d1 = 8.0;
  var d2 = 8.0;
  for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        let off = vec3<i32>(dx, dy, dz);
        let h = tsl_pcg3d(bitcast<vec3<u32>>(cell + off));
        let rnd = vec3<f32>(h & vec3<u32>(0x7fffffu)) * (1.0 / 8388607.0);
        let diff = vec3<f32>(off) + rnd * jitter - local;
        let d = dot(diff, diff);
        if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
      }
    }
  }
  return vec2<f32>(sqrt(d1), sqrt(d2));
}`,
  mx_worley_vec3: `fn tsl_mx_worley_vec3(p: vec3<f32>, jitter: f32) -> vec3<f32> {
  let cell = vec3<i32>(floor(p));
  let local = fract(p);
  var d1 = 8.0;
  var d2 = 8.0;
  var d3 = 8.0;
  for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        let off = vec3<i32>(dx, dy, dz);
        let h = tsl_pcg3d(bitcast<vec3<u32>>(cell + off));
        let rnd = vec3<f32>(h & vec3<u32>(0x7fffffu)) * (1.0 / 8388607.0);
        let diff = vec3<f32>(off) + rnd * jitter - local;
        let d = dot(diff, diff);
        if (d < d1) { d3 = d2; d2 = d1; d1 = d; }
        else if (d < d2) { d3 = d2; d2 = d; }
        else if (d < d3) { d3 = d; }
      }
    }
  }
  return vec3<f32>(sqrt(d1), sqrt(d2), sqrt(d3));
}`,
  mx_cell: `fn tsl_mx_cell_f32(p: vec3<f32>) -> f32 {
  let h = tsl_pcg3d(bitcast<vec3<u32>>(vec3<i32>(floor(p))));
  return f32(h.x & 0x7fffffu) * (1.0 / 8388607.0);
}`,
  equirectUV: `fn tsl_equirect_uv(dir_in: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir_in);
  return vec2<f32>(atan2(d.z, d.x) * 0.15915494 + 0.5, asin(clamp(d.y, -1.0, 1.0)) * 0.31830988 + 0.5);
}`,
  srgb_oetf: `fn tsl_srgb_oetf(c_in: vec3<f32>) -> vec3<f32> {
  let c = max(c_in, vec3<f32>(0.0));
  let lo = c * 12.92;
  let hi = pow(c, vec3<f32>(1.0 / 2.4)) * 1.055 - vec3<f32>(0.055);
  return select(hi, lo, c <= vec3<f32>(0.0031308));
}`,
  rotate2d: `fn tsl_rotate2d(p: vec2<f32>, a: f32) -> vec2<f32> {
  let c = cos(a);
  let s = sin(a);
  return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}`,
  rotate3d: `fn tsl_rotate3d(p: vec3<f32>, e: vec3<f32>) -> vec3<f32> {
  let cx = cos(e.x); let sx = sin(e.x);
  let cy = cos(e.y); let sy = sin(e.y);
  let cz = cos(e.z); let sz = sin(e.z);
  let p1 = vec3<f32>(p.x, cx * p.y - sx * p.z, sx * p.y + cx * p.z);
  let p2 = vec3<f32>(cy * p1.x + sy * p1.z, p1.y, -sy * p1.x + cy * p1.z);
  return vec3<f32>(cz * p2.x - sz * p2.y, sz * p2.x + cz * p2.y, p2.z);
}`,
  matcap_uv: `fn tsl_matcap_uv(viewDir: vec3<f32>, viewNrm: vec3<f32>) -> vec2<f32> {
  let x = normalize(vec3<f32>(viewDir.z, 0.0, -viewDir.x) + vec3<f32>(1e-6, 0.0, 0.0));
  let y = cross(viewDir, x);
  return vec2<f32>(dot(x, viewNrm), dot(y, viewNrm)) * 0.495 + vec2<f32>(0.5);
}`,
  pull_arena: `fn g4_pull_f32(slot: u32, idx: u32) -> f32 {
  let d = tslPull.desc[slot];
  return tslPull.data[d.x + idx * d.y];
}
fn g4_pull_vec2(slot: u32, idx: u32) -> vec2<f32> {
  let d = tslPull.desc[slot];
  let o = d.x + idx * d.y;
  return vec2<f32>(tslPull.data[o], tslPull.data[o + 1u]);
}
fn g4_pull_vec3(slot: u32, idx: u32) -> vec3<f32> {
  let d = tslPull.desc[slot];
  let o = d.x + idx * d.y;
  return vec3<f32>(tslPull.data[o], tslPull.data[o + 1u], tslPull.data[o + 2u]);
}
fn g4_pull_vec4(slot: u32, idx: u32) -> vec4<f32> {
  let d = tslPull.desc[slot];
  let o = d.x + idx * d.y;
  return vec4<f32>(tslPull.data[o], tslPull.data[o + 1u], tslPull.data[o + 2u], tslPull.data[o + 3u]);
}
fn g4_pull_mat4(slot: u32, idx: u32) -> mat4x4<f32> {
  let d = tslPull.desc[slot];
  let o = d.x + idx * d.y;
  return mat4x4<f32>(
    vec4<f32>(tslPull.data[o + 0u],  tslPull.data[o + 1u],  tslPull.data[o + 2u],  tslPull.data[o + 3u]),
    vec4<f32>(tslPull.data[o + 4u],  tslPull.data[o + 5u],  tslPull.data[o + 6u],  tslPull.data[o + 7u]),
    vec4<f32>(tslPull.data[o + 8u],  tslPull.data[o + 9u],  tslPull.data[o + 10u], tslPull.data[o + 11u]),
    vec4<f32>(tslPull.data[o + 12u], tslPull.data[o + 13u], tslPull.data[o + 14u], tslPull.data[o + 15u]),
  );
}
fn g4_inst_normal(m: mat4x4<f32>, n: vec3<f32>) -> vec3<f32> {
  let c0 = m[0].xyz;
  let c1 = m[1].xyz;
  let c2 = m[2].xyz;
  let r0 = cross(c1, c2);
  let r1 = cross(c2, c0);
  let r2 = cross(c0, c1);
  let det = dot(c0, r0);
  let adj = mat3x3<f32>(r0, r1, r2) * select(-1.0, 1.0, det >= 0.0);
  let outN = adj * n;
  let len2 = dot(outN, outN);
  return select(n, outN * inverseSqrt(len2), len2 > 1e-12);
}`,
};

// ============================================================================
// Shared std140 UBO Layout, SSBO Vertex Pull & WGSL Emitter Context
// ============================================================================

function std140Layout(type) {
  const n = normType(type);
  switch (n) {
    case 'f32': case 'i32': case 'u32': case 'bool': return [4, 4];
    case 'vec2': case 'ivec2': case 'uvec2': return [8, 8];
    case 'vec3': case 'ivec3': case 'uvec3': return [16, 12];
    case 'vec4': case 'ivec4': case 'uvec4': return [16, 16];
    case 'mat2': return [8, 16];
    case 'mat3': return [16, 48];
    case 'mat4': return [16, 64];
    default: return [16, 16];
  }
}

function wgslZero(type) {
  const n = normType(type);
  if (n === 'bool') return 'false';
  if (n === 'i32') return '0i';
  if (n === 'u32') return '0u';
  if (n === 'f32') return '0.0';
  return `${wgslType(n)}()`;
}

function alignUp(v, a) {
  return (v + a - 1) & ~(a - 1);
}

class TslWgslCompiler {
  constructor() {
    this.uniforms = new Map(); // name -> { name, glslType, isBool, isBuiltin, isArray, arrayLen, elemStride, packType, node, stages: Set }
    this.textures = new Map(); // key -> { name, texRef, dim, isComparison, nonFiltering, needsSampler, texBinding, sampBinding, stages: Set }
    this.nextTexBinding = 2;
    this.pullAttrs = new Map(); // name -> { name, glslType, slot, components, stepMode, divisor }
    this.varyings = new Map(); // name -> { name, node, type, location, isProperty }
    this.nextVaryingLoc = 8; // 0..7 reserved for worldPos/worldNormal/uv0/uv1/localPos/localNrm/tangent/vCol
    this.vHelpers = new Set();
    this.fHelpers = new Set();
    this.vFnDecls = [];
    this.fFnDecls = [];
    this.fnCache = new Map(); // `${stage}:${fnId}:${argTypes}` -> { name, retType }
    this.stage = 'fragment';
    this.nonUniformDepth = 0;
    this.sawDiscard = false;
    this.hasImperativeControlFlow = false;
    this.hasCustomVertex = false;
    this.hasTexture3D = false;
    this.hasMrt = false;
    this.hasCustomLightingModel = false;
    this.material = null;
    this.hasDiffuseVar = false;
    this.hasRoughnessVar = false;
    this.hasNormalViewVar = false;
    this.hasNormalWorldVar = false;
    this.varTypes = new Map(); // varId -> normType
    this.exprCache = new Map(); // scoped DAG CSE memoization (kills exponential WGSL blowup!)
  }

  registerUniform(name, glslType, node = null, isBuiltin = false) {
    const t = normType(glslType);
    if (!this.uniforms.has(name)) {
      this.uniforms.set(name, {
        name,
        glslType: t,
        isBool: t === 'bool',
        isBuiltin,
        isArray: false,
        arrayLen: 0,
        elemStride: 0,
        packType: null,
        node,
        stages: new Set(),
      });
    }
    this.uniforms.get(name).stages.add(this.stage);
    return this.uniforms.get(name);
  }

  registerUniformArray(name, elemType, arrayLen, node = null) {
    const t = normType(elemType);
    const len = Math.max(1, arrayLen | 0);
    if (!this.uniforms.has(name)) {
      let packType;
      let elemStride;
      if (t === 'mat4') { packType = 'mat4x4<f32>'; elemStride = 64; }
      else if (t === 'mat3') { packType = 'mat3x3<f32>'; elemStride = 48; }
      else {
        const sk = scalarKind(t);
        packType = sk === 'i32' ? 'vec4<i32>' : (sk === 'u32' || sk === 'bool') ? 'vec4<u32>' : 'vec4<f32>';
        elemStride = 16;
      }
      this.uniforms.set(name, {
        name,
        glslType: t,
        isBool: t === 'bool',
        isBuiltin: false,
        isArray: true,
        arrayLen: len,
        elemStride,
        packType,
        node,
        stages: new Set(),
      });
    }
    this.uniforms.get(name).stages.add(this.stage);
    return this.uniforms.get(name);
  }

  registerTexture(texRef, dim, isComparison = false, needsSampler = true, texBox = null, isDepth = false, isDynamic = false) {
    const depthFlag = Boolean(isComparison || isDepth);
    const dynFlag = Boolean(isDynamic && texBox);
    let key = null;
    for (const [k, v] of this.textures.entries()) {
      const sameSrc = dynFlag
        ? (v.dynamic && v.texBox === texBox)
        : (!v.dynamic && v.texRef === texRef);
      if (sameSrc && v.dim === dim && v.isComparison === isComparison && v.isDepth === depthFlag) {
        key = k;
        break;
      }
    }
    if (!key) {
      const idx = this.textures.size;
      const base = (texRef?.name ? String(texRef.name).replace(/[^a-zA-Z0-9_]/g, '_') : `tex_${idx}`);
      key = `tsl_${base}_${idx}`;
      const texBinding = this.nextTexBinding++;
      const sampBinding = needsSampler ? this.nextTexBinding++ : -1;
      const nonFilt = !depthFlag && (!needsSampler || Boolean(texRef?.type === 1015));
      this.textures.set(key, {
        name: key,
        texRef,
        texBox: dynFlag ? texBox : null,
        dynamic: dynFlag,
        dim,
        isComparison,
        isDepth: depthFlag,
        nonFiltering: nonFilt,
        needsSampler,
        texBinding,
        sampBinding,
        stages: new Set(),
      });
    } else if (needsSampler && !this.textures.get(key).needsSampler) {
      const tb = this.textures.get(key);
      tb.needsSampler = true;
      tb.sampBinding = this.nextTexBinding++;
      tb.nonFiltering = !depthFlag && Boolean(texRef?.type === 1015);
    }
    this.textures.get(key).stages.add(this.stage);
    return this.textures.get(key);
  }

  registerPullAttr(name, glslType, instanced, divisor) {
    const t = normType(glslType);
    if (!this.pullAttrs.has(name)) {
      const slot = this.pullAttrs.size;
      this.pullAttrs.set(name, {
        name,
        glslType: t,
        slot,
        components: typeWidth(t),
        stepMode: instanced ? 'instance' : 'vertex',
        divisor: instanced ? Math.max(1, divisor | 0) : 0,
      });
    }
    this.vHelpers.add('pull_arena');
    return this.pullAttrs.get(name);
  }

  addHelper(h) {
    const set = this.stage === 'vertex' ? this.vHelpers : this.fHelpers;
    if (h === 'mx_noise_float') { set.add('pcg3d'); set.add('grad3'); set.add('mx_noise_float'); }
    else if (h === 'mx_noise_vec3') { set.add('pcg3d'); set.add('grad3'); set.add('mx_noise_float'); set.add('mx_noise_vec3'); }
    else if (h === 'mx_fractal_noise_float') { set.add('pcg3d'); set.add('grad3'); set.add('mx_noise_float'); set.add('mx_fractal_noise_float'); }
    else if (h === 'mx_fractal_noise_vec3') { set.add('pcg3d'); set.add('grad3'); set.add('mx_noise_float'); set.add('mx_noise_vec3'); set.add('mx_fractal_noise_vec3'); }
    else if (h === 'mx_worley') { set.add('pcg3d'); set.add('mx_worley'); }
    else if (h === 'mx_worley_vec2') { set.add('pcg3d'); set.add('mx_worley_vec2'); }
    else if (h === 'mx_worley_vec3') { set.add('pcg3d'); set.add('mx_worley_vec3'); }
    else if (h === 'mx_cell') { set.add('pcg3d'); set.add('mx_cell'); }
    else set.add(h);
  }

  coerce(expr, fromT, toT) {
    const f = normType(fromT);
    const t = normType(toT);
    if (f === t) return expr;
    const fw = typeWidth(f), tw = typeWidth(t);
    const fk = scalarKind(f), tk = scalarKind(t);

    if (fw === 1 && tw === 1) {
      if (tk === 'bool') return fk === 'bool' ? expr : `(${expr} != ${fk === 'i32' ? '0i' : fk === 'u32' ? '0u' : '0.0'})`;
      if (fk === 'bool') return `select(${tk === 'i32' ? '0i, 1i' : tk === 'u32' ? '0u, 1u' : '0.0, 1.0'}, ${expr})`;
      return `${wgslType(t)}(${expr})`;
    }
    if (fw === 1 && tw > 1) {
      const s = this.coerce(expr, f, tk);
      return `${wgslType(t)}(${s})`;
    }
    if (fw === tw) {
      return `${wgslType(t)}(${expr})`;
    }
    if (fw > tw && tw > 1) {
      const sw = 'xyzw'.slice(0, tw);
      const sliced = `(${expr}).${sw}`;
      return fk === tk ? sliced : `${wgslType(t)}(${sliced})`;
    }
    if (fw > 1 && tw === 1) {
      const x = `(${expr}).x`;
      return this.coerce(x, fk, tk);
    }
    if (fw < tw && fw > 1) {
      const pad = Array(tw - fw).fill(tk === 'i32' ? '0i' : tk === 'u32' ? '0u' : '0.0');
      const base = fk === tk ? expr : `${wgslType(makeVecType(tk, fw))}(${expr})`;
      return `${wgslType(t)}(${base}, ${pad.join(', ')})`;
    }
    return expr;
  }

  /**
   * Emit a TSL node as `{ code: string, type: string }` in the current stage with scoped DAG CSE `let`-hoisting.
   */
  emitExpr(rawNode, preLines) {
    const node = wrap(rawNode);
    const op = node.op;
    const canCache = Array.isArray(preLines)
      && op !== 'const' && op !== 'varRef' && op !== 'uniform' && op !== 'uniformArray'
      && op !== 'uv' && op !== 'builtin' && op !== 'swizzle' && op !== 'element'
      && op !== 'varying' && op !== 'varyingProperty' && op !== 'materialRef';
    if (canCache && this.exprCache.has(node)) {
      return this.exprCache.get(node);
    }
    const res = this._emitExprUncached(node, preLines);
    if (canCache && res && !res.isUniformArray && res.type && res.type !== 'void') {
      const tmp = `tsl_e_${_nextVarId++}`;
      preLines.push(`  let ${tmp}: ${wgslType(res.type)} = ${res.code};`);
      const cached = { code: tmp, type: res.type };
      this.exprCache.set(node, cached);
      return cached;
    }
    return res;
  }

  _emitExprUncached(node, preLines) {
    switch (node.op) {
      case 'const': {
        const t = normType(node._hintType || 'f32');
        if (t === 'bool') return { code: node.value ? 'true' : 'false', type: 'bool' };
        if (t === 'i32') return { code: `${node.value | 0}i`, type: 'i32' };
        if (t === 'u32') return { code: `${node.value >>> 0}u`, type: 'u32' };
        return { code: fmtFloat(node.value), type: 'f32' };
      }

      case 'varRef': {
        const t = this.varTypes.get(node.value.id) ?? node._hintType ?? 'f32';
        return { code: node.value.name, type: t };
      }

      case 'uniform': {
        const u = this.registerUniform(node._uniformName, node.args[0] || node._hintType || 'f32', node, false);
        if (u.isBool) return { code: `(tslU.${u.name} != 0u)`, type: 'bool' };
        return { code: `tslU.${u.name}`, type: u.glslType };
      }

      case 'uniformArray': {
        const elemT = node.args[0] || node._hintType || 'vec4';
        const len = Math.max(1, (node.args[1] | 0) || 1);
        const u = this.registerUniformArray(node._uniformName, elemT, len, node);
        return { code: `tslU.${u.name}`, type: u.glslType, isUniformArray: true, arrayLen: u.arrayLen };
      }

      case 'materialRef': {
        const { propName, refType } = node.value;
        if (refType === 'texture') {
          const tex = this.material?.[propName] ?? null;
          if (tex) return this.emitExpr(texture(tex, uv(0)), preLines);
          return { code: 'vec4<f32>(1.0)', type: 'vec4' };
        }
        if (propName === 'color') {
          this.registerUniform('materialColor', 'vec3', null, true);
          return { code: 'tslU.materialColor', type: 'vec3' };
        }
        if (propName === 'roughness') {
          this.registerUniform('materialRoughness', 'f32', null, true);
          return { code: 'tslU.materialRoughness', type: 'f32' };
        }
        if (propName === 'metalness') {
          this.registerUniform('materialMetalness', 'f32', null, true);
          return { code: 'tslU.materialMetalness', type: 'f32' };
        }
        if (propName === 'aoMapIntensity') {
          this.registerUniform('aoMapIntensity', 'f32', null, true);
          return { code: 'tslU.aoMapIntensity', type: 'f32' };
        }
        if (propName === 'emissive') {
          this.registerUniform('materialEmissive', 'vec3', null, true);
          return { code: 'tslU.materialEmissive', type: 'vec3' };
        }
        if (propName === 'opacity') {
          this.registerUniform('opacity', 'f32', null, true);
          return { code: 'tslU.opacity', type: 'f32' };
        }
        const safe = `matRef_${String(propName).replace(/[^a-zA-Z0-9_]/g, '_')}`;
        const t = normType(refType);
        const u = this.registerUniform(safe, t, { isMaterialReference: true, propName }, false);
        return { code: `tslU.${u.name}`, type: u.glslType };
      }

      case 'attribute': {
        const { name, instanced, divisor } = node.value;
        const t = normType(node.args[0] || node._hintType || 'vec4');
        const stdVert = { position: 'inV.pos', normal: 'inV.nrm', uv: 'inV.uv0', uv1: 'inV.uv1', color: 'inV.col', tangent: 'inV.tan' };
        if (this.stage === 'vertex') {
          if (!instanced && name in stdVert) {
            const baseT = name === 'uv' || name === 'uv1' ? 'vec2' : name === 'tangent' || name === 'color' ? 'vec4' : 'vec3';
            return { code: this.coerce(stdVert[name], baseT, t), type: t };
          }
          const pa = this.registerPullAttr(name, t, instanced, divisor);
          const idxExpr = `select(inV.vertIdx, inV.instIdx / max(tslPull.desc[${pa.slot}u].w, 1u), tslPull.desc[${pa.slot}u].z != 0u)`;
          const fn = pa.components === 1 ? 'g4_pull_f32' : `g4_pull_vec${pa.components}`;
          const raw = `${fn}(${pa.slot}u, ${idxExpr})`;
          const rawT = pa.components === 1 ? 'f32' : `vec${pa.components}`;
          return { code: this.coerce(raw, rawT, t), type: t };
        }
        // Fragment reading an attribute -> auto-pass through varying!
        const vName = `v_attr_${name}`;
        if (!this.varyings.has(vName)) {
          this.varyings.set(vName, { name: vName, node, type: t, location: this.nextVaryingLoc++ });
        }
        return { code: `inF.${vName}`, type: t };
      }

      case 'varying': {
        const vName = String(node.value).replace(/[^a-zA-Z0-9_]/g, '_');
        if (this.stage === 'vertex') {
          return this.emitExpr(node.args[0], preLines);
        }
        if (!this.varyings.has(vName)) {
          // Infer type by dry-evaluating or hint
          const t = this.inferType(node.args[0]);
          this.varyings.set(vName, { name: vName, node: node.args[0], type: t, location: this.nextVaryingLoc++, isProperty: false });
        }
        return { code: `inF.${vName}`, type: this.varyings.get(vName).type };
      }

      case 'varyingProperty': {
        const vName = String(node.value).replace(/[^a-zA-Z0-9_]/g, '_');
        const t = normType(node.args[0] || node._hintType || 'vec3');
        if (!this.varyings.has(vName)) {
          this.varyings.set(vName, { name: vName, node: null, type: t, location: this.nextVaryingLoc++, isProperty: true });
        }
        const entry = this.varyings.get(vName);
        if (this.stage === 'vertex') {
          return { code: `tsl_vp_${entry.name}`, type: entry.type };
        }
        return { code: `inF.${entry.name}`, type: entry.type };
      }

      case 'uv': {
        const idx = (node.value | 0) === 1 ? 1 : 0;
        return { code: this.stage === 'vertex' ? `inV.uv${idx}` : `inF.uv${idx}`, type: 'vec2' };
      }

      case 'builtin': {
        const b = node.value;
        switch (b) {
          case 'positionLocal':
          case 'positionGeometry':
            return { code: this.stage === 'vertex' ? 'inV.pos' : 'inF.localPos', type: 'vec3' };
          case 'positionWorld':
            if (this.stage === 'vertex') {
              this.registerUniform('modelWorldMatrix', 'mat4', null, true);
              return {
                code: this.isInstanced
                  ? '(tslU.modelWorldMatrix * (tsl_instMat * vec4<f32>(inV.pos, 1.0))).xyz'
                  : '(tslU.modelWorldMatrix * vec4<f32>(inV.pos, 1.0)).xyz',
                type: 'vec3',
              };
            }
            return { code: 'inF.worldPos', type: 'vec3' };
          case 'positionView':
            if (this.stage === 'vertex') {
              if (this.isInstanced) {
                this.registerUniform('viewMatrix', 'mat4', null, true);
                this.registerUniform('modelWorldMatrix', 'mat4', null, true);
                return { code: '(tslU.viewMatrix * (tslU.modelWorldMatrix * (tsl_instMat * vec4<f32>(inV.pos, 1.0)))).xyz', type: 'vec3' };
              }
              this.registerUniform('modelViewMatrix', 'mat4', null, true);
              return { code: '(tslU.modelViewMatrix * vec4<f32>(inV.pos, 1.0)).xyz', type: 'vec3' };
            }
            this.registerUniform('viewMatrix', 'mat4', null, true);
            return { code: '(tslU.viewMatrix * vec4<f32>(inF.worldPos, 1.0)).xyz', type: 'vec3' };
          case 'positionViewDirection':
            if (this.stage === 'vertex') {
              if (this.isInstanced) {
                this.registerUniform('viewMatrix', 'mat4', null, true);
                this.registerUniform('modelWorldMatrix', 'mat4', null, true);
                return { code: 'normalize(-(tslU.viewMatrix * (tslU.modelWorldMatrix * (tsl_instMat * vec4<f32>(inV.pos, 1.0)))).xyz)', type: 'vec3' };
              }
              this.registerUniform('modelViewMatrix', 'mat4', null, true);
              return { code: 'normalize(-(tslU.modelViewMatrix * vec4<f32>(inV.pos, 1.0)).xyz)', type: 'vec3' };
            }
            this.registerUniform('viewMatrix', 'mat4', null, true);
            return { code: 'normalize(-(tslU.viewMatrix * vec4<f32>(inF.worldPos, 1.0)).xyz)', type: 'vec3' };
          case 'normalLocal':
            return { code: this.stage === 'vertex' ? 'inV.nrm' : 'normalize(inF.localNrm)', type: 'vec3' };
          case 'normalWorld':
            if (this.hasNormalWorldVar && this.stage === 'fragment') {
              return { code: 'tsl_normalWorld', type: 'vec3' };
            }
            if (this.stage === 'vertex') {
              this.registerUniform('modelNormalMatrix', 'mat3', null, true);
              return {
                code: this.isInstanced
                  ? 'normalize(tslU.modelNormalMatrix * g4_inst_normal(tsl_instMat, inV.nrm))'
                  : 'normalize(tslU.modelNormalMatrix * inV.nrm)',
                type: 'vec3',
              };
            }
            return { code: 'normalize(inF.worldNrm)', type: 'vec3' };
          case 'normalWorldGeometry':
            if (this.stage === 'vertex') {
              this.registerUniform('modelNormalMatrix', 'mat3', null, true);
              return {
                code: this.isInstanced
                  ? 'normalize(tslU.modelNormalMatrix * g4_inst_normal(tsl_instMat, inV.nrm))'
                  : 'normalize(tslU.modelNormalMatrix * inV.nrm)',
                type: 'vec3',
              };
            }
            return { code: 'normalize(inF.worldNrm)', type: 'vec3' };
          case 'normalView':
            if (this.hasNormalViewVar && this.stage === 'fragment') {
              return { code: 'tsl_normalView', type: 'vec3' };
            }
            this.registerUniform('viewMatrix', 'mat4', null, true);
            if (this.stage === 'vertex' && this.isInstanced) {
              this.registerUniform('modelNormalMatrix', 'mat3', null, true);
              return { code: 'normalize((tslU.viewMatrix * vec4<f32>(tslU.modelNormalMatrix * g4_inst_normal(tsl_instMat, inV.nrm), 0.0)).xyz)', type: 'vec3' };
            }
            return {
              code: this.stage === 'vertex'
                ? 'normalize((tslU.viewMatrix * vec4<f32>(inV.nrm, 0.0)).xyz)'
                : 'normalize((tslU.viewMatrix * vec4<f32>(inF.worldNrm, 0.0)).xyz)',
              type: 'vec3',
            };
          case 'tangentLocal':
            return { code: this.stage === 'vertex' ? 'inV.tan.xyz' : 'normalize(inF.tangent)', type: 'vec3' };
          case 'tangentWorld':
            if (this.stage === 'vertex') {
              this.registerUniform('modelWorldMatrix', 'mat4', null, true);
              return {
                code: this.isInstanced
                  ? 'normalize((tslU.modelWorldMatrix * (tsl_instMat * vec4<f32>(inV.tan.xyz, 0.0))).xyz)'
                  : 'normalize((tslU.modelWorldMatrix * vec4<f32>(inV.tan.xyz, 0.0)).xyz)',
                type: 'vec3',
              };
            }
            return { code: 'normalize(inF.tangent)', type: 'vec3' };
          case 'cameraPosition':
            this.registerUniform('cameraPosition', 'vec3', null, true);
            return { code: 'tslU.cameraPosition', type: 'vec3' };
          case 'cameraViewMatrix':
            this.registerUniform('viewMatrix', 'mat4', null, true);
            return { code: 'tslU.viewMatrix', type: 'mat4' };
          case 'cameraProjectionMatrix':
            this.registerUniform('projectionMatrix', 'mat4', null, true);
            return { code: 'tslU.projectionMatrix', type: 'mat4' };
          case 'cameraWorldMatrix':
            this.registerUniform('cameraWorldMatrix', 'mat4', null, true);
            return { code: 'tslU.cameraWorldMatrix', type: 'mat4' };
          case 'matcapUV': {
            this.addHelper('matcap_uv');
            this.registerUniform('viewMatrix', 'mat4', null, true);
            const vDir = this.stage === 'vertex'
              ? (this.registerUniform('modelViewMatrix', 'mat4', null, true), 'normalize(-(tslU.modelViewMatrix * vec4<f32>(inV.pos, 1.0)).xyz)')
              : 'normalize(-(tslU.viewMatrix * vec4<f32>(inF.worldPos, 1.0)).xyz)';
            const vNrm = this.stage === 'vertex'
              ? 'normalize((tslU.viewMatrix * vec4<f32>(inV.nrm, 0.0)).xyz)'
              : 'normalize((tslU.viewMatrix * vec4<f32>(inF.worldNrm, 0.0)).xyz)';
            return { code: `tsl_matcap_uv(${vDir}, ${vNrm})`, type: 'vec2' };
          }
          case 'diffuseColor':
            if (this.hasDiffuseVar && this.stage === 'fragment') {
              return { code: 'tsl_diffuseColor', type: 'vec4' };
            }
            this.registerUniform('materialColor', 'vec3', null, true);
            return { code: 'vec4<f32>(tslU.materialColor, 1.0)', type: 'vec4' };
          case 'roughness':
            if (this.hasRoughnessVar && this.stage === 'fragment') {
              return { code: 'tsl_roughness', type: 'f32' };
            }
            this.registerUniform('materialRoughness', 'f32', null, true);
            return { code: 'tslU.materialRoughness', type: 'f32' };
          case 'materialRoughness': {
            this.registerUniform('materialRoughness', 'f32', null, true);
            if (this.stage === 'fragment' && this.material?.roughnessMap) {
              const rmE = this.emitExpr(texture(this.material.roughnessMap, uv(0)), preLines);
              return { code: `(tslU.materialRoughness * (${rmE.code}).y)`, type: 'f32' };
            }
            return { code: 'tslU.materialRoughness', type: 'f32' };
          }
          case 'materialMetalness': {
            this.registerUniform('materialMetalness', 'f32', null, true);
            if (this.stage === 'fragment' && this.material?.metalnessMap) {
              const mmE = this.emitExpr(texture(this.material.metalnessMap, uv(0)), preLines);
              return { code: `(tslU.materialMetalness * (${mmE.code}).z)`, type: 'f32' };
            }
            return { code: 'tslU.materialMetalness', type: 'f32' };
          }
          case 'materialEmissive': {
            this.registerUniform('materialEmissive', 'vec3', null, true);
            if (this.stage === 'fragment' && this.material?.emissiveMap) {
              const emE = this.emitExpr(texture(this.material.emissiveMap, uv(0)), preLines);
              return { code: `(tslU.materialEmissive * (${emE.code}).xyz)`, type: 'vec3' };
            }
            return { code: 'tslU.materialEmissive', type: 'vec3' };
          }
          case 'materialEnvIntensity':
            this.registerUniform('materialEnvIntensity', 'f32', null, true);
            return { code: 'tslU.materialEnvIntensity', type: 'f32' };
          case 'vertexColor':
            return { code: this.stage === 'vertex' ? 'inV.col' : 'inF.vCol', type: 'vec4' };
          case 'time':
            this.registerUniform('time', 'f32', null, true);
            return { code: 'tslU.time', type: 'f32' };
          case 'screenSize':
            this.registerUniform('screenSize', 'vec2', null, true);
            return { code: 'tslU.screenSize', type: 'vec2' };
          case 'screenCoordinate':
            return { code: this.stage === 'fragment' ? 'inF.fragPos.xy' : 'vec2<f32>(0.0)', type: 'vec2' };
          case 'screenUV':
            this.registerUniform('screenSize', 'vec2', null, true);
            return { code: this.stage === 'fragment' ? '(inF.fragPos.xy / max(tslU.screenSize, vec2<f32>(1.0)))' : 'inV.uv0', type: 'vec2' };
          case 'frontFacing':
            return { code: this.stage === 'fragment' ? 'inF.frontFacing' : 'true', type: 'bool' };
          case 'modelWorldMatrix':
            this.registerUniform('modelWorldMatrix', 'mat4', null, true);
            return { code: 'tslU.modelWorldMatrix', type: 'mat4' };
          case 'modelNormalMatrix':
            this.registerUniform('modelNormalMatrix', 'mat3', null, true);
            return { code: 'tslU.modelNormalMatrix', type: 'mat3' };
          case 'modelViewMatrix':
            this.registerUniform('modelViewMatrix', 'mat4', null, true);
            return { code: 'tslU.modelViewMatrix', type: 'mat4' };
          case 'projectionMatrix':
            this.registerUniform('projectionMatrix', 'mat4', null, true);
            return { code: 'tslU.projectionMatrix', type: 'mat4' };
          case 'vertexIndex':
            return { code: this.stage === 'vertex' ? 'inV.vertIdx' : '0u', type: 'u32' };
          case 'instanceIndex':
            return { code: this.stage === 'vertex' ? 'inV.instIdx' : '0u', type: 'u32' };
          default:
            return { code: 'vec4<f32>(0.0)', type: 'vec4' };
        }
      }

      case 'vec2': case 'vec3': case 'vec4':
      case 'ivec2': case 'ivec3': case 'ivec4':
      case 'uvec2': case 'uvec3': case 'uvec4': {
        const target = normType(node.op);
        const sk = scalarKind(target);
        const tw = typeWidth(target);
        const parts = node.args.map((a) => this.emitExpr(a, preLines));
        if (parts.length === 1 && typeWidth(parts[0].type) === 1) {
          return { code: `${wgslType(target)}(${this.coerce(parts[0].code, parts[0].type, sk)})`, type: target };
        }
        if (parts.length === 1 && typeWidth(parts[0].type) >= tw) {
          return { code: this.coerce(parts[0].code, parts[0].type, target), type: target };
        }
        const argsCode = [];
        let totalW = 0;
        for (const p of parts) {
          const pw = typeWidth(p.type);
          const need = makeVecType(sk, pw);
          argsCode.push(this.coerce(p.code, p.type, need));
          totalW += pw;
        }
        while (totalW < tw) {
          argsCode.push(sk === 'i32' ? '0i' : sk === 'u32' ? '0u' : (totalW === 3 ? '1.0' : '0.0'));
          totalW++;
        }
        return { code: `${wgslType(target)}(${argsCode.join(', ')})`, type: target };
      }

      case 'mat2': {
        const parts = node.args.map((a) => this.emitExpr(a, preLines));
        if (parts.length === 1 && (parts[0].type === 'mat3' || parts[0].type === 'mat4')) {
          const m = parts[0].code;
          return { code: `mat2x2<f32>((${m})[0].xy, (${m})[1].xy)`, type: 'mat2' };
        }
        return { code: `mat2x2<f32>(${parts.map((p) => p.code).join(', ')})`, type: 'mat2' };
      }

      case 'mat3': {
        const parts = node.args.map((a) => this.emitExpr(a, preLines));
        if (parts.length === 1 && parts[0].type === 'mat4') {
          const m = parts[0].code;
          return { code: `mat3x3<f32>((${m})[0].xyz, (${m})[1].xyz, (${m})[2].xyz)`, type: 'mat3' };
        }
        return { code: `mat3x3<f32>(${parts.map((p) => p.code).join(', ')})`, type: 'mat3' };
      }

      case 'mat4': {
        const parts = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `mat4x4<f32>(${parts.map((p) => p.code).join(', ')})`, type: 'mat4' };
      }

      case 'transpose': {
        const m = this.emitExpr(node.args[0], preLines);
        return { code: `transpose(${m.code})`, type: m.type };
      }

      case 'cast': {
        const a = this.emitExpr(node.args[0], preLines);
        const target = normType(node.value);
        return { code: this.coerce(a.code, a.type, target), type: target };
      }

      case 'swizzle': {
        const a = this.emitExpr(node.args[0], preLines);
        const sw = node.value;
        const sk = scalarKind(a.type);
        const outT = makeVecType(sk, sw.length);
        if (typeWidth(a.type) === 1) {
          return { code: sw.length === 1 ? a.code : `${wgslType(outT)}(${a.code})`, type: outT };
        }
        const safeIdent = /^[a-zA-Z_][a-zA-Z0-9_.]*$/.test(a.code);
        return { code: safeIdent ? `${a.code}.${sw}` : `(${a.code}).${sw}`, type: outT };
      }

      case 'element': {
        const a = this.emitExpr(node.args[0], preLines);
        const idx = this.emitExpr(node.args[1], preLines);
        if (a.isUniformArray) {
          const maxIdx = Math.max(0, (a.arrayLen | 0) - 1);
          const idxU = idx.type === 'u32'
            ? `min(${idx.code}, ${maxIdx}u)`
            : idx.type === 'i32'
              ? `u32(clamp(${idx.code}, 0i, ${maxIdx}i))`
              : `u32(clamp(i32(${idx.code}), 0i, ${maxIdx}i))`;
          const elem = `(${a.code})[${idxU}]`;
          if (a.type === 'mat4' || a.type === 'mat3') return { code: elem, type: a.type };
          if (a.type === 'bool') return { code: `((${elem}).x != 0u)`, type: 'bool' };
          const w = typeWidth(a.type);
          if (w === 4) return { code: elem, type: a.type };
          const sw = 'xyzw'.slice(0, w);
          return { code: `(${elem}).${sw}`, type: a.type };
        }
        const idxU = idx.type === 'i32' || idx.type === 'u32' ? idx.code : `u32(${idx.code})`;
        let outT = scalarKind(a.type);
        if (a.type === 'mat4') outT = 'vec4';
        else if (a.type === 'mat3') outT = 'vec3';
        else if (a.type === 'mat2') outT = 'vec2';
        return { code: `(${a.code})[${idxU}]`, type: outT };
      }

      case 'add': case 'sub': case 'mul': case 'div': case 'mod': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const sym = { add: '+', sub: '-', mul: '*', div: '/', mod: '%' }[node.op];
        // Matrix * Vector, Vector * Matrix, Matrix * Matrix, or Matrix * Scalar
        if (node.op === 'mul' && (a.type === 'mat4' || a.type === 'mat3' || a.type === 'mat2')) {
          if (b.type === a.type) return { code: `(${a.code} * ${b.code})`, type: a.type };
          if (typeWidth(b.type) === 1) return { code: `(${a.code} * ${this.coerce(b.code, b.type, 'f32')})`, type: a.type };
          const vt = a.type === 'mat4' ? 'vec4' : a.type === 'mat3' ? 'vec3' : 'vec2';
          return { code: `(${a.code} * ${this.coerce(b.code, b.type, vt)})`, type: vt };
        }
        if (node.op === 'mul' && (b.type === 'mat4' || b.type === 'mat3' || b.type === 'mat2')) {
          if (typeWidth(a.type) === 1) return { code: `(${this.coerce(a.code, a.type, 'f32')} * ${b.code})`, type: b.type };
          const vt = b.type === 'mat4' ? 'vec4' : b.type === 'mat3' ? 'vec3' : 'vec2';
          return { code: `(${this.coerce(a.code, a.type, vt)} * ${b.code})`, type: vt };
        }
        const aw = typeWidth(a.type), bw = typeWidth(b.type);
        const sk = (scalarKind(a.type) === 'f32' || scalarKind(b.type) === 'f32')
          ? 'f32'
          : (scalarKind(a.type) === 'u32' || scalarKind(b.type) === 'u32') ? 'u32' : 'i32';
        const outW = Math.max(aw, bw);
        const outT = makeVecType(sk, outW);
        if (node.op === 'mod' && sk === 'f32') {
          // GLSL mod(x, y) = x - y * floor(x / y) (WGSL `%` is truncated remainder, not GLSL floor mod)
          const ca = this.coerce(a.code, a.type, outT);
          const cb = this.coerce(b.code, b.type, outT);
          return { code: `(${ca} - ${cb} * floor(${ca} / ${cb}))`, type: outT };
        }
        // In WGSL, vec * scalar is legal, but vec + scalar or vec - scalar requires splat!
        const ca = (aw === 1 && bw > 1 && (sym === '+' || sym === '-')) ? this.coerce(a.code, a.type, outT) : this.coerce(a.code, a.type, makeVecType(sk, aw));
        const cb = (bw === 1 && aw > 1 && (sym === '+' || sym === '-')) ? this.coerce(b.code, b.type, outT) : this.coerce(b.code, b.type, makeVecType(sk, bw));
        return { code: `(${ca} ${sym} ${cb})`, type: outT };
      }

      case 'neg': {
        const a = this.emitExpr(node.args[0], preLines);
        return { code: `(-(${a.code}))`, type: a.type };
      }

      case 'oneMinus': {
        const a = this.emitExpr(node.args[0], preLines);
        const one = typeWidth(a.type) === 1 ? '1.0' : `${wgslType(a.type)}(1.0)`;
        return { code: `(${one} - ${a.code})`, type: a.type };
      }

      case 'eq': case 'ne': case 'lt': case 'le': case 'gt': case 'ge': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const sym = { eq: '==', ne: '!=', lt: '<', le: '<=', gt: '>', ge: '>=' }[node.op];
        const sk = (scalarKind(a.type) === 'f32' || scalarKind(b.type) === 'f32')
          ? 'f32'
          : (scalarKind(a.type) === 'u32' || scalarKind(b.type) === 'u32') ? 'u32' : scalarKind(a.type);
        const w = Math.max(typeWidth(a.type), typeWidth(b.type));
        const cmpT = makeVecType(sk, w);
        const ca = this.coerce(a.code, a.type, cmpT);
        const cb = this.coerce(b.code, b.type, cmpT);
        return { code: `(${ca} ${sym} ${cb})`, type: makeVecType('bool', w) };
      }

      case 'and': case 'or': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const sym = node.op === 'and' ? '&&' : '||';
        return { code: `(${this.coerce(a.code, a.type, 'bool')} ${sym} ${this.coerce(b.code, b.type, 'bool')})`, type: 'bool' };
      }

      case 'not': {
        const a = this.emitExpr(node.args[0], preLines);
        return { code: `(!(${this.coerce(a.code, a.type, 'bool')}))`, type: 'bool' };
      }

      case 'bitAnd': case 'bitOr': case 'bitXor': case 'shl': case 'shr': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const sym = { bitAnd: '&', bitOr: '|', bitXor: '^', shl: '<<', shr: '>>' }[node.op];
        const cb = (node.op === 'shl' || node.op === 'shr') ? this.coerce(b.code, b.type, 'u32') : this.coerce(b.code, b.type, a.type);
        return { code: `(${a.code} ${sym} ${cb})`, type: a.type };
      }

      case 'select': {
        // TSL: cond.select(trueVal, falseVal) -> WGSL: select(falseVal, trueVal, cond)
        const c = this.emitExpr(node.args[0], preLines);
        const t = this.emitExpr(node.args[1], preLines);
        const f = this.emitExpr(node.args[2], preLines);
        const outW = Math.max(typeWidth(t.type), typeWidth(f.type));
        const sk = scalarKind(t.type) === 'f32' || scalarKind(f.type) === 'f32' ? 'f32' : scalarKind(t.type);
        const outT = makeVecType(sk, outW);
        const ct = this.coerce(t.code, t.type, outT);
        const cf = this.coerce(f.code, f.type, outT);
        const cc = typeWidth(c.type) === outW ? c.code : this.coerce(c.code, c.type, 'bool');
        return { code: `select(${cf}, ${ct}, ${cc})`, type: outT };
      }

      // Unary math builtins
      case 'abs': case 'sign': case 'floor': case 'ceil': case 'round': case 'trunc':
      case 'fract': case 'saturate': case 'sin': case 'cos': case 'tan':
      case 'asin': case 'acos': case 'atan': case 'exp': case 'exp2': case 'log':
      case 'log2': case 'sqrt': case 'normalize': case 'radians': {
        const a = this.emitExpr(node.args[0], preLines);
        const wgslName = node.op === 'inversesqrt' ? 'inverseSqrt' : node.op;
        const needF = !matchesIntSafe(node.op) && scalarKind(a.type) !== 'f32';
        const outT = needF ? makeVecType('f32', typeWidth(a.type)) : a.type;
        return { code: `${wgslName}(${this.coerce(a.code, a.type, outT)})`, type: outT };
      }
      case 'inversesqrt': {
        const a = this.emitExpr(node.args[0], preLines);
        const outT = makeVecType('f32', typeWidth(a.type));
        return { code: `inverseSqrt(${this.coerce(a.code, a.type, outT)})`, type: outT };
      }
      case 'dFdx': case 'dFdy': case 'fwidth': {
        const a = this.emitExpr(node.args[0], preLines);
        const fn = node.op === 'dFdx' ? 'dpdx' : node.op === 'dFdy' ? 'dpdy' : 'fwidth';
        if (this.stage === 'vertex' || this.nonUniformDepth > 0 || this.sawDiscard) {
          return { code: `${wgslType(a.type)}(0.0)`, type: a.type };
        }
        const raw = `${fn}(${a.code})`;
        return { code: node.op === 'dFdy' ? `(-${raw})` : raw, type: a.type };
      }

      // Binary math builtins
      case 'min': case 'max': case 'pow': case 'atan2': case 'step': case 'reflect': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const outW = Math.max(typeWidth(a.type), typeWidth(b.type));
        const sk = (node.op === 'min' || node.op === 'max')
          ? (scalarKind(a.type) === 'f32' || scalarKind(b.type) === 'f32' ? 'f32' : scalarKind(a.type))
          : 'f32';
        const outT = makeVecType(sk, outW);
        return { code: `${node.op}(${this.coerce(a.code, a.type, outT)}, ${this.coerce(b.code, b.type, outT)})`, type: outT };
      }

      case 'dot': case 'distance': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const outW = Math.max(typeWidth(a.type), typeWidth(b.type));
        const vt = makeVecType('f32', Math.max(2, outW));
        return { code: `${node.op}(${this.coerce(a.code, a.type, vt)}, ${this.coerce(b.code, b.type, vt)})`, type: 'f32' };
      }

      case 'cross': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        return { code: `cross(${this.coerce(a.code, a.type, 'vec3')}, ${this.coerce(b.code, b.type, 'vec3')})`, type: 'vec3' };
      }

      case 'length': {
        const a = this.emitExpr(node.args[0], preLines);
        const vt = makeVecType('f32', typeWidth(a.type));
        return { code: `length(${this.coerce(a.code, a.type, vt)})`, type: 'f32' };
      }

      // Ternary math builtins
      case 'clamp': case 'smoothstep': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const c = this.emitExpr(node.args[2], preLines);
        const outW = Math.max(typeWidth(a.type), typeWidth(b.type), typeWidth(c.type));
        const sk = node.op === 'smoothstep' ? 'f32'
          : (scalarKind(a.type) === 'f32' || scalarKind(b.type) === 'f32' || scalarKind(c.type) === 'f32' ? 'f32' : scalarKind(a.type));
        const outT = makeVecType(sk, outW);
        return {
          code: `${node.op}(${this.coerce(a.code, a.type, outT)}, ${this.coerce(b.code, b.type, outT)}, ${this.coerce(c.code, c.type, outT)})`,
          type: outT,
        };
      }

      case 'mix': {
        const a = this.emitExpr(node.args[0], preLines);
        const b = this.emitExpr(node.args[1], preLines);
        const t = this.emitExpr(node.args[2], preLines);
        const outW = Math.max(typeWidth(a.type), typeWidth(b.type), typeWidth(t.type));
        const outT = makeVecType('f32', outW);
        const ct = typeWidth(t.type) === 1 ? this.coerce(t.code, t.type, 'f32') : this.coerce(t.code, t.type, outT);
        return { code: `mix(${this.coerce(a.code, a.type, outT)}, ${this.coerce(b.code, b.type, outT)}, ${ct})`, type: outT };
      }

      case 'refract': {
        const i = this.emitExpr(node.args[0], preLines);
        const n = this.emitExpr(node.args[1], preLines);
        const eta = this.emitExpr(node.args[2], preLines);
        const outT = makeVecType('f32', Math.max(2, typeWidth(i.type), typeWidth(n.type)));
        return { code: `refract(${this.coerce(i.code, i.type, outT)}, ${this.coerce(n.code, n.type, outT)}, ${this.coerce(eta.code, eta.type, 'f32')})`, type: outT };
      }

      case 'remap': {
        const [x, iL, iH, oL, oH] = node.args.map((a) => this.emitExpr(a, preLines));
        const outW = Math.max(typeWidth(x.type), typeWidth(oL.type), typeWidth(oH.type));
        const outT = makeVecType('f32', outW);
        const cx = this.coerce(x.code, x.type, outT);
        const cIL = this.coerce(iL.code, iL.type, outT);
        const cIH = this.coerce(iH.code, iH.type, outT);
        const cOL = this.coerce(oL.code, oL.type, outT);
        const cOH = this.coerce(oH.code, oH.type, outT);
        return { code: `mix(${cOL}, ${cOH}, (${cx} - ${cIL}) / (${cIH} - ${cIL}))`, type: outT };
      }

      case 'remapClamp': {
        const [x, iL, iH, oL, oH] = node.args.map((a) => this.emitExpr(a, preLines));
        const outW = Math.max(typeWidth(x.type), typeWidth(oL.type), typeWidth(oH.type));
        const outT = makeVecType('f32', outW);
        const cx = this.coerce(x.code, x.type, outT);
        const cIL = this.coerce(iL.code, iL.type, outT);
        const cIH = this.coerce(iH.code, iH.type, outT);
        const cOL = this.coerce(oL.code, oL.type, outT);
        const cOH = this.coerce(oH.code, oH.type, outT);
        return { code: `mix(${cOL}, ${cOH}, saturate((${cx} - ${cIL}) / (${cIH} - ${cIL})))`, type: outT };
      }

      case 'sRGBTransferOETF': {
        this.addHelper('srgb_oetf');
        const c = this.emitExpr(node.args[0], preLines);
        if (typeWidth(c.type) === 4) {
          const tmp = `tsl_srgb_${_nextVarId++}`;
          preLines.push(`  let ${tmp}: vec4<f32> = ${this.coerce(c.code, c.type, 'vec4')};`);
          return { code: `vec4<f32>(tsl_srgb_oetf(${tmp}.xyz), ${tmp}.w)`, type: 'vec4' };
        }
        return { code: `tsl_srgb_oetf(${this.coerce(c.code, c.type, 'vec3')})`, type: 'vec3' };
      }

      case 'rotate': {
        const p = this.emitExpr(node.args[0], preLines);
        const r = this.emitExpr(node.args[1], preLines);
        if (typeWidth(p.type) === 2) {
          this.addHelper('rotate2d');
          return { code: `tsl_rotate2d(${this.coerce(p.code, p.type, 'vec2')}, ${this.coerce(r.code, r.type, 'f32')})`, type: 'vec2' };
        }
        this.addHelper('rotate3d');
        return { code: `tsl_rotate3d(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(r.code, r.type, 'vec3')})`, type: 'vec3' };
      }

      case 'transformNormalToView': {
        this.registerUniform('viewMatrix', 'mat4', null, true);
        this.registerUniform('modelNormalMatrix', 'mat3', null, true);
        const n = this.emitExpr(node.args[0], preLines);
        return { code: `normalize((tslU.viewMatrix * vec4<f32>(tslU.modelNormalMatrix * ${this.coerce(n.code, n.type, 'vec3')}, 0.0)).xyz)`, type: 'vec3' };
      }

      case 'equirectUV': {
        this.addHelper('equirectUV');
        const d = this.emitExpr(node.args[0], preLines);
        return { code: `tsl_equirect_uv(${this.coerce(d.code, d.type, 'vec3')})`, type: 'vec2' };
      }

      // MaterialX noise
      case 'mx_noise_float': {
        this.addHelper('mx_noise_float');
        const [p, amp, piv] = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `tsl_mx_noise_f32(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(amp.code, amp.type, 'f32')}, ${this.coerce(piv.code, piv.type, 'f32')})`, type: 'f32' };
      }
      case 'mx_noise_vec3': {
        this.addHelper('mx_noise_vec3');
        const [p, amp, piv] = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `tsl_mx_noise_vec3(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(amp.code, amp.type, 'f32')}, ${this.coerce(piv.code, piv.type, 'f32')})`, type: 'vec3' };
      }
      case 'mx_fractal_noise_float': {
        this.addHelper('mx_fractal_noise_float');
        const [p, oct, lac, dim, amp] = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `tsl_mx_fbm_f32(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(oct.code, oct.type, 'i32')}, ${this.coerce(lac.code, lac.type, 'f32')}, ${this.coerce(dim.code, dim.type, 'f32')}, ${this.coerce(amp.code, amp.type, 'f32')})`, type: 'f32' };
      }
      case 'mx_fractal_noise_vec3': {
        this.addHelper('mx_fractal_noise_vec3');
        const [p, oct, lac, dim, amp] = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `tsl_mx_fbm_vec3(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(oct.code, oct.type, 'i32')}, ${this.coerce(lac.code, lac.type, 'f32')}, ${this.coerce(dim.code, dim.type, 'f32')}, ${this.coerce(amp.code, amp.type, 'f32')})`, type: 'vec3' };
      }
      case 'mx_worley_noise_float': {
        this.addHelper('mx_worley');
        const [p, j] = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `tsl_mx_worley_f32(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(j.code, j.type, 'f32')})`, type: 'f32' };
      }
      case 'mx_worley_noise_vec2': {
        this.addHelper('mx_worley_vec2');
        const [p, j] = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `tsl_mx_worley_vec2(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(j.code, j.type, 'f32')})`, type: 'vec2' };
      }
      case 'mx_worley_noise_vec3': {
        this.addHelper('mx_worley_vec3');
        const [p, j] = node.args.map((a) => this.emitExpr(a, preLines));
        return { code: `tsl_mx_worley_vec3(${this.coerce(p.code, p.type, 'vec3')}, ${this.coerce(j.code, j.type, 'f32')})`, type: 'vec3' };
      }
      case 'mx_cell_noise_float': {
        this.addHelper('mx_cell');
        const p = this.emitExpr(node.args[0], preLines);
        return { code: `tsl_mx_cell_f32(${this.coerce(p.code, p.type, 'vec3')})`, type: 'f32' };
      }

      // Textures (2D, Depth Compare, 3D, Cube, textureLoad, PMREM) with automatic WebGPU 1.0 uniformity legalization!
      case 'texture2d': {
        const cfg = node._texCfg;
        const texRef = cfg.texBox ? cfg.texBox.tex : cfg.tex;
        const isCmp = Boolean(cfg.compare);
        const isDepthOnly = !isCmp && Boolean(texRef?.isDepthTexture);
        const tb = this.registerTexture(texRef, '2d', isCmp, !isDepthOnly, cfg.texBox ?? null, isDepthOnly, Boolean(cfg.dynamic));
        const uvE = this.emitExpr(node.args[0], preLines);
        const uv2 = this.coerce(uvE.code, uvE.type, 'vec2');
        const nonUniform = this.stage === 'vertex' || this.nonUniformDepth > 0 || this.sawDiscard;

        if (isCmp) {
          const zE = this.emitExpr(cfg.compare, preLines);
          const zf = this.coerce(zE.code, zE.type, 'f32');
          if (nonUniform) {
            return { code: `textureSampleCompareLevel(${tb.name}_tex, ${tb.name}_samp, ${uv2}, ${zf})`, type: 'f32' };
          }
          return { code: `textureSampleCompare(${tb.name}_tex, ${tb.name}_samp, ${uv2}, ${zf})`, type: 'f32' };
        }
        if (isDepthOnly) {
          const dims = `textureDimensions(${tb.name}_tex, 0)`;
          const ic = `clamp(vec2<i32>(${uv2} * vec2<f32>(${dims})), vec2<i32>(0), vec2<i32>(${dims}) - vec2<i32>(1))`;
          return { code: `vec4<f32>(textureLoad(${tb.name}_tex, ${ic}, 0), 0.0, 0.0, 1.0)`, type: 'vec4' };
        }
        if (cfg.lod) {
          const lE = this.emitExpr(cfg.lod, preLines);
          return { code: `textureSampleLevel(${tb.name}_tex, ${tb.name}_samp, ${uv2}, ${this.coerce(lE.code, lE.type, 'f32')})`, type: 'vec4' };
        }
        if (cfg.ddx && cfg.ddy) {
          const dx = this.emitExpr(cfg.ddx, preLines);
          const dy = this.emitExpr(cfg.ddy, preLines);
          return { code: `textureSampleGrad(${tb.name}_tex, ${tb.name}_samp, ${uv2}, ${this.coerce(dx.code, dx.type, 'vec2')}, ${this.coerce(dy.code, dy.type, 'vec2')})`, type: 'vec4' };
        }
        if (nonUniform) {
          return { code: `textureSampleLevel(${tb.name}_tex, ${tb.name}_samp, ${uv2}, 0.0)`, type: 'vec4' };
        }
        return { code: `textureSample(${tb.name}_tex, ${tb.name}_samp, ${uv2})`, type: 'vec4' };
      }

      case 'texture3d': {
        this.hasTexture3D = true;
        const cfg = node._texCfg;
        const texRef = cfg.texBox ? cfg.texBox.tex : cfg.tex;
        const tb = this.registerTexture(texRef, '3d', false, true, cfg.texBox ?? null, false, Boolean(cfg.dynamic));
        const uvwE = this.emitExpr(node.args[0], preLines);
        const uvw3 = this.coerce(uvwE.code, uvwE.type, 'vec3');
        const nonUniform = this.stage === 'vertex' || this.nonUniformDepth > 0 || this.sawDiscard;
        if (cfg.lod) {
          const lE = this.emitExpr(cfg.lod, preLines);
          return { code: `textureSampleLevel(${tb.name}_tex, ${tb.name}_samp, ${uvw3}, ${this.coerce(lE.code, lE.type, 'f32')})`, type: 'vec4' };
        }
        if (nonUniform) {
          return { code: `textureSampleLevel(${tb.name}_tex, ${tb.name}_samp, ${uvw3}, 0.0)`, type: 'vec4' };
        }
        return { code: `textureSample(${tb.name}_tex, ${tb.name}_samp, ${uvw3})`, type: 'vec4' };
      }

      case 'cubeTexture': {
        const cfg = node._texCfg;
        const texRef = cfg.texBox ? cfg.texBox.tex : cfg.tex;
        const tb = this.registerTexture(texRef, 'cube', false, true, cfg.texBox ?? null, false, Boolean(cfg.dynamic));
        const dirE = this.emitExpr(node.args[0], preLines);
        const dir3 = `normalize(${this.coerce(dirE.code, dirE.type, 'vec3')})`;
        const nonUniform = this.stage === 'vertex' || this.nonUniformDepth > 0 || this.sawDiscard;
        if (cfg.lod) {
          const lE = this.emitExpr(cfg.lod, preLines);
          return { code: `textureSampleLevel(${tb.name}_tex, ${tb.name}_samp, ${dir3}, ${this.coerce(lE.code, lE.type, 'f32')})`, type: 'vec4' };
        }
        if (nonUniform) {
          return { code: `textureSampleLevel(${tb.name}_tex, ${tb.name}_samp, ${dir3}, 0.0)`, type: 'vec4' };
        }
        return { code: `textureSample(${tb.name}_tex, ${tb.name}_samp, ${dir3})`, type: 'vec4' };
      }

      case 'textureLoad': {
        const cfg = node._texCfg;
        const texRef = cfg.texBox ? cfg.texBox.tex : cfg.tex;
        const isDepthOnly = Boolean(texRef?.isDepthTexture);
        const tb = this.registerTexture(texRef, '2d', false, false, cfg.texBox ?? null, isDepthOnly, Boolean(cfg.dynamic));
        const cE = this.emitExpr(node.args[0], preLines);
        const coord2 = this.coerce(cE.code, cE.type, 'ivec2');
        let lodCode = '0i';
        if (cfg.lod) {
          const lE = this.emitExpr(cfg.lod, preLines);
          lodCode = this.coerce(lE.code, lE.type, 'i32');
        }
        const rawLoad = `textureLoad(${tb.name}_tex, clamp(${coord2}, vec2<i32>(0), vec2<i32>(textureDimensions(${tb.name}_tex, ${lodCode})) - vec2<i32>(1)), ${lodCode})`;
        if (isDepthOnly) {
          return { code: `vec4<f32>(${rawLoad}, 0.0, 0.0, 1.0)`, type: 'vec4' };
        }
        return { code: rawLoad, type: 'vec4' };
      }

      case 'pmremTexture': {
        const cfg = node._texCfg;
        const texRef = cfg.texBox ? cfg.texBox.tex : cfg.tex;
        const tb = this.registerTexture(texRef, 'cube', false, true, cfg.texBox ?? null, false, Boolean(cfg.dynamic));
        const dE = this.emitExpr(node.args[0], preLines);
        const rE = this.emitExpr(node.args[1], preLines);
        const dir3 = `normalize(${this.coerce(dE.code, dE.type, 'vec3')})`;
        const rClamped = `clamp(${this.coerce(rE.code, rE.type, 'f32')}, 0.0, 1.0)`;
        const maxLod = Array.isArray(texRef?.mipmaps) && texRef.mipmaps.length > 1 ? (texRef.mipmaps.length - 1) : 5;
        const lod = `(${fmtFloat(maxLod)} * ${rClamped} * (2.0 - ${rClamped}))`;
        return { code: `textureSampleLevel(${tb.name}_tex, ${tb.name}_samp, ${dir3}, ${lod})`, type: 'vec4' };
      }

      case 'shadow': {
        return { code: '1.0', type: 'f32' };
      }

      case 'fnCall': {
        const { fnId, jsFn, layout } = node.value;
        const argEmits = node.args.map((a, idx) => {
          const e = this.emitExpr(a, preLines);
          const declT = layout?.inputs?.[idx]?.type ? normType(layout.inputs[idx].type) : null;
          if (declT && declT !== e.type) {
            return { code: this.coerce(e.code, e.type, declT), type: declT };
          }
          return e;
        });
        const sigKey = `${this.stage}:${fnId}:${argEmits.map((a) => a.type).join(',')}`;
        if (!this.fnCache.has(sigKey)) {
          // Compile TSL Fn() body into an imperative WGSL helper (copying params into mutable locals!)
          const paramNodes = argEmits.map((a, idx) => {
            const pId = _nextVarId++;
            this.varTypes.set(pId, a.type);
            return makeNode('varRef', [], { id: pId, name: `p_${idx}` }, a.type);
          });
          const savedNonUniform = this.nonUniformDepth;
          const savedDiscard = this.sawDiscard;
          const savedCache = this.exprCache;
          const { stmts, ret } = captureBlock(() => jsFn(paramNodes, { stage: this.stage }));
          if (stmts.length > 0) this.hasImperativeControlFlow = true;

          const fnName = `tsl_fn_${fnId}_${this.fnCache.size}`;
          const inParam = this.stage === 'vertex' ? 'inV: TslVertCtx' : 'inF: TslFragCtx';
          const paramsSig = [inParam, ...argEmits.map((a, idx) => `p_${idx}_in: ${wgslType(a.type)}`)].join(', ');

          const bodyLines = argEmits.map((a, idx) => `  var p_${idx}: ${wgslType(a.type)} = p_${idx}_in;`);
          this.nonUniformDepth = 0;
          this.sawDiscard = false;
          this.exprCache = new Map();
          this.emitBlock(stmts, bodyLines, '  ');
          let retType = layout?.type ? normType(layout.type) : 'f32';
          if (ret !== undefined) {
            const rE = this.emitExpr(ret, bodyLines);
            if (!layout?.type) retType = rE.type;
            bodyLines.push(`  return ${this.coerce(rE.code, rE.type, retType)};`);
          } else {
            bodyLines.push(`  return ${wgslZero(retType)};`);
          }
          this.nonUniformDepth = savedNonUniform;
          this.sawDiscard = savedDiscard;
          this.exprCache = savedCache;

          const fnDecl = `fn ${fnName}(${paramsSig}) -> ${wgslType(retType)} {\n${bodyLines.join('\n')}\n}`;
          if (this.stage === 'vertex') this.vFnDecls.push(fnDecl);
          else this.fFnDecls.push(fnDecl);
          this.fnCache.set(sigKey, { name: fnName, retType });
        }
        const entry = this.fnCache.get(sigKey);
        const inArg = this.stage === 'vertex' ? 'inV' : 'inF';
        const callArgs = [inArg, ...argEmits.map((a) => a.code)].join(', ');
        return { code: `${entry.name}(${callArgs})`, type: entry.retType };
      }

      default:
        return { code: '0.0', type: 'f32' };
    }
  }

  inferType(node) {
    const n = wrap(node);
    if (n._hintType) return n._hintType;
    if (n.op === 'vec2' || n.op === 'vec3' || n.op === 'vec4' || n.op === 'mat3' || n.op === 'mat4') return n.op;
    if (n.op === 'add' || n.op === 'sub' || n.op === 'mul' || n.op === 'div' || n.op === 'mix') {
      const a = this.inferType(n.args[0]), b = this.inferType(n.args[1]);
      return makeVecType('f32', Math.max(typeWidth(a), typeWidth(b)));
    }
    return 'vec3';
  }

  _collectMutatedVars(stmts, outSet) {
    for (const s of stmts) {
      if (s.kind === 'varDecl') {
        outSet.add(s.id);
      } else if (s.kind === 'assign') {
        let t = s.target;
        while (t && (t.op === 'swizzle' || t.op === 'element')) t = t.args[0];
        if (t?.op === 'varRef') outSet.add(t.value.id);
      } else if (s.kind === 'if') {
        for (const br of s.branches) this._collectMutatedVars(br.body, outSet);
        if (s.elseBody) this._collectMutatedVars(s.elseBody, outSet);
      } else if (s.kind === 'loop') {
        if (s.varName) outSet.add(Number(s.varName.split('_').pop()));
        this._collectMutatedVars(s.body, outSet);
      } else if (s.kind === 'switch') {
        for (const c of s.cases) this._collectMutatedVars(c.body, outSet);
        if (s.defaultBody) this._collectMutatedVars(s.defaultBody, outSet);
      }
    }
  }

  _analyzeLoopInvariant(rawNode, mutatedIds, memo) {
    const node = wrap(rawNode);
    if (memo.has(node)) return memo.get(node);
    const op = node.op;
    let res;
    if (op === 'const' || op === 'uniform' || op === 'uniformArray' || op === 'builtin' || op === 'uv' || op === 'varying' || op === 'varyingProperty' || op === 'materialRef') {
      res = { inv: true, hasTex: false };
    } else if (op === 'varRef') {
      res = { inv: !mutatedIds.has(node.value.id), hasTex: false };
    } else if (op === 'fnCall') {
      res = { inv: false, hasTex: true };
    } else {
      let inv = true;
      let hasTex = op === 'texture2d' || op === 'texture3d' || op === 'cubeTexture' || op === 'textureLoad' || op === 'pmremTexture' || op === 'shadow';
      for (const a of node.args ?? []) {
        const sub = this._analyzeLoopInvariant(a, mutatedIds, memo);
        if (!sub.inv) inv = false;
        if (sub.hasTex) hasTex = true;
      }
      const cfg = node._texCfg;
      if (cfg) {
        for (const k of ['lod', 'ddx', 'ddy', 'compare']) {
          if (cfg[k]) {
            const sub = this._analyzeLoopInvariant(cfg[k], mutatedIds, memo);
            if (!sub.inv) inv = false;
            if (sub.hasTex) hasTex = true;
          }
        }
      }
      res = { inv, hasTex };
    }
    memo.set(node, res);
    return res;
  }

  _hoistLoopExpr(rawNode, mutatedIds, memo, lines, allowTex) {
    const node = wrap(rawNode);
    const info = this._analyzeLoopInvariant(node, mutatedIds, memo);
    const op = node.op;
    if (info.inv && (allowTex || !info.hasTex)) {
      const canCache = op !== 'const' && op !== 'varRef' && op !== 'uniform' && op !== 'uniformArray'
        && op !== 'uv' && op !== 'builtin' && op !== 'swizzle' && op !== 'element'
        && op !== 'varying' && op !== 'varyingProperty' && op !== 'materialRef';
      if (canCache && !this.exprCache.has(node)) {
        this.emitExpr(node, lines);
      }
      return;
    }
    if (op === 'fnCall') {
      for (const a of node.args ?? []) this._hoistLoopExpr(a, mutatedIds, memo, lines, allowTex);
      return;
    }
    for (const a of node.args ?? []) this._hoistLoopExpr(a, mutatedIds, memo, lines, allowTex);
    const cfg = node._texCfg;
    if (cfg) {
      for (const k of ['lod', 'ddx', 'ddy', 'compare']) {
        if (cfg[k]) this._hoistLoopExpr(cfg[k], mutatedIds, memo, lines, allowTex);
      }
    }
  }

  _hoistLoopStmts(stmts, mutatedIds, memo, lines, allowTex) {
    let uncond = allowTex;
    for (const st of stmts) {
      if (st.kind === 'break' || st.kind === 'continue' || st.kind === 'discard') {
        uncond = false;
      } else if (st.kind === 'varDecl') {
        this._hoistLoopExpr(st.init, mutatedIds, memo, lines, uncond);
      } else if (st.kind === 'assign') {
        this._hoistLoopExpr(st.rhs, mutatedIds, memo, lines, uncond);
      } else if (st.kind === 'if') {
        if (st.branches.length > 0) this._hoistLoopExpr(st.branches[0].cond, mutatedIds, memo, lines, uncond);
        for (let bi = 1; bi < st.branches.length; bi++) this._hoistLoopExpr(st.branches[bi].cond, mutatedIds, memo, lines, false);
        for (const br of st.branches) this._hoistLoopStmts(br.body, mutatedIds, memo, lines, false);
        if (st.elseBody) this._hoistLoopStmts(st.elseBody, mutatedIds, memo, lines, false);
        uncond = false;
      } else if (st.kind === 'loop') {
        this._hoistLoopStmts(st.body, mutatedIds, memo, lines, false);
        uncond = false;
      } else if (st.kind === 'switch') {
        this._hoistLoopExpr(st.selector, mutatedIds, memo, lines, uncond);
        for (const c of st.cases) this._hoistLoopStmts(c.body, mutatedIds, memo, lines, false);
        if (st.defaultBody) this._hoistLoopStmts(st.defaultBody, mutatedIds, memo, lines, false);
        uncond = false;
      }
    }
  }

  emitBlock(stmts, lines, indent) {
    for (const s of stmts) {
      switch (s.kind) {
        case 'varDecl': {
          const initE = this.emitExpr(s.init, lines);
          this.varTypes.set(s.id, initE.type);
          s.varNode._hintType = initE.type;
          lines.push(`${indent}var ${s.name}: ${wgslType(initE.type)} = ${initE.code};`);
          break;
        }
        case 'assign': {
          const lhs = this.emitExpr(s.target, lines);
          const rhs = this.emitExpr(s.rhs, lines);
          const coerced = this.coerce(rhs.code, rhs.type, lhs.type);
          if (s.op === '=') {
            lines.push(`${indent}${lhs.code} = ${coerced};`);
          } else {
            const bin = s.op[0];
            lines.push(`${indent}${lhs.code} = (${lhs.code} ${bin} ${coerced});`);
          }
          break;
        }
        case 'if': {
          this.hasImperativeControlFlow = true;
          const parentCache = this.exprCache;
          let extraClose = 0;
          for (let bi = 0; bi < s.branches.length; bi++) {
            const br = s.branches[bi];
            if (bi === 0) {
              const cE = this.emitExpr(br.cond, lines);
              lines.push(`${indent}if (${this.coerce(cE.code, cE.type, 'bool')}) {`);
            } else {
              lines.push(`${indent}} else {`);
              extraClose++;
              this.exprCache = new Map(parentCache);
              const cE = this.emitExpr(br.cond, lines);
              lines.push(`${indent}  if (${this.coerce(cE.code, cE.type, 'bool')}) {`);
            }
            this.nonUniformDepth++;
            this.exprCache = new Map(parentCache);
            this.emitBlock(br.body, lines, `${indent}  `);
            this.nonUniformDepth--;
          }
          if (s.elseBody) {
            lines.push(`${indent}} else {`);
            this.nonUniformDepth++;
            this.exprCache = new Map(parentCache);
            this.emitBlock(s.elseBody, lines, `${indent}  `);
            this.nonUniformDepth--;
          }
          lines.push(`${indent}}`);
          for (let k = 0; k < extraClose; k++) lines.push(`${indent}}`);
          this.exprCache = parentCache;
          break;
        }
        case 'loop': {
          this.hasImperativeControlFlow = true;
          const mutatedIds = new Set();
          if (s.varName) mutatedIds.add(Number(s.varName.split('_').pop()));
          this._collectMutatedVars(s.body, mutatedIds);
          const invMemo = new Map();
          const guaranteedOnce = !s.whileCond && s.start?.op === 'const' && s.end?.op === 'const'
            && ((s.condition === '<' && s.start.value < s.end.value)
              || (s.condition === '<=' && s.start.value <= s.end.value)
              || (s.condition === '>' && s.start.value > s.end.value)
              || (s.condition === '>=' && s.start.value >= s.end.value));
          this._hoistLoopStmts(s.body, mutatedIds, invMemo, lines, guaranteedOnce);
          const preLoopCache = this.exprCache;
          const loopBodyCache = new Map();
          for (const [k, v] of preLoopCache) {
            if (this._analyzeLoopInvariant(k, mutatedIds, invMemo).inv) loopBodyCache.set(k, v);
          }
          if (s.whileCond) {
            lines.push(`${indent}loop {`);
            this.nonUniformDepth++;
            this.exprCache = new Map(loopBodyCache);
            const cE = this.emitExpr(s.whileCond, lines);
            lines.push(`${indent}  if (!(${this.coerce(cE.code, cE.type, 'bool')})) { break; }`);
            this.emitBlock(s.body, lines, `${indent}  `);
            this.nonUniformDepth--;
            lines.push(`${indent}}`);
          } else {
            const stE = this.emitExpr(s.start, lines);
            const enE = this.emitExpr(s.end, lines);
            const stepE = this.emitExpr(s.stepVal, lines);
            const vt = s.varType;
            this.varTypes.set(Number(s.varName.split('_').pop()), vt);
            const initCode = this.coerce(stE.code, stE.type, vt);
            const endCode = this.coerce(enE.code, enE.type, vt);
            const stepCode = this.coerce(stepE.code, stepE.type, vt);
            const updOp = s.update === '-=' ? '-' : '+';
            lines.push(
              `${indent}for (var ${s.varName}: ${wgslType(vt)} = ${initCode}; ${s.varName} ${s.condition} ${endCode}; ${s.varName} = ${s.varName} ${updOp} ${stepCode}) {`,
            );
            this.nonUniformDepth++;
            this.exprCache = new Map(loopBodyCache);
            this.emitBlock(s.body, lines, `${indent}  `);
            this.nonUniformDepth--;
            lines.push(`${indent}}`);
          }
          this.exprCache = loopBodyCache;
          break;
        }
        case 'switch': {
          this.hasImperativeControlFlow = true;
          const selE = this.emitExpr(s.selector, lines);
          const selI = selE.type === 'i32' || selE.type === 'u32' ? selE.code : `i32(${selE.code})`;
          const suffix = selE.type === 'u32' ? 'u' : 'i';
          const parentCache = this.exprCache;
          lines.push(`${indent}switch (${selI}) {`);
          this.nonUniformDepth++;
          for (const c of s.cases) {
            const lbls = c.values.map((v) => `${v}${suffix}`).join(', ');
            lines.push(`${indent}  case ${lbls}: {`);
            this.exprCache = new Map(parentCache);
            this.emitBlock(c.body, lines, `${indent}    `);
            lines.push(`${indent}  }`);
          }
          lines.push(`${indent}  default: {`);
          this.exprCache = new Map(parentCache);
          if (s.defaultBody) this.emitBlock(s.defaultBody, lines, `${indent}    `);
          lines.push(`${indent}  }`);
          this.nonUniformDepth--;
          lines.push(`${indent}}`);
          this.exprCache = parentCache;
          break;
        }
        case 'break':
          lines.push(`${indent}break;`);
          break;
        case 'continue':
          lines.push(`${indent}continue;`);
          break;
        case 'discard':
          this.hasImperativeControlFlow = true;
          this.sawDiscard = true;
          lines.push(`${indent}discard;`);
          break;
      }
    }
  }

  buildUniformStruct() {
    // Always include standard matrices so vertex/fragment share ONE consistent std140 UBO!
    const layout = [];
    const fields = [];
    let off = 0;
    for (const u of this.uniforms.values()) {
      if (u.isArray) {
        off = alignUp(off, 16);
        const totalArrBytes = u.elemStride * u.arrayLen;
        fields.push(`  ${u.name}: array<${u.packType}, ${u.arrayLen}>,`);
        layout.push({
          name: u.name,
          glslType: u.glslType,
          offset: off,
          size: totalArrBytes,
          arrayLen: u.arrayLen,
          elemStride: u.elemStride,
          isBool: u.isBool,
          isBuiltin: u.isBuiltin,
          stages: Array.from(u.stages),
          uniformNode: u.node,
        });
        off += totalArrBytes;
      } else {
        const [align, size] = std140Layout(u.glslType);
        off = alignUp(off, align);
        const wgslT = u.isBool ? 'u32' : wgslType(u.glslType);
        fields.push(`  ${u.name}: ${wgslT},`);
        layout.push({
          name: u.name,
          glslType: u.glslType,
          offset: off,
          size,
          arrayLen: 0,
          elemStride: 0,
          isBool: u.isBool,
          isBuiltin: u.isBuiltin,
          stages: Array.from(u.stages),
          uniformNode: u.node,
        });
        off += size;
      }
    }
    const totalSize = off === 0 ? 0 : alignUp(off, 16);
    const structCode = fields.length
      ? `struct ThreeUserUniforms {\n${fields.join('\n')}\n};\n@group(2) @binding(0) var<uniform> tslU: ThreeUserUniforms;\n`
      : '';
    return { structCode, layout, totalSize };
  }

  buildTextureDecls(stageName) {
    const lines = [];
    for (const tb of this.textures.values()) {
      if (!tb.stages.has(stageName)) continue;
      const texType = (tb.isComparison || tb.isDepth)
        ? 'texture_depth_2d'
        : tb.dim === '3d'
          ? 'texture_3d<f32>'
          : tb.dim === 'cube'
            ? 'texture_cube<f32>'
            : 'texture_2d<f32>';
      lines.push(`@group(2) @binding(${tb.texBinding}) var ${tb.name}_tex: ${texType};`);
      if (tb.needsSampler) {
        const sampType = tb.isComparison ? 'sampler_comparison' : 'sampler';
        lines.push(`@group(2) @binding(${tb.sampBinding}) var ${tb.name}_samp: ${sampType};`);
      }
    }
    return lines.join('\n');
  }

  buildPullArenaDecl() {
    if (this.pullAttrs.size === 0) return '';
    return `struct ThreeVertexPullArena {\n  desc: array<vec4<u32>, ${this.pullAttrs.size}>,\n  data: array<f32>,\n};\n@group(2) @binding(1) var<storage, read> tslPull: ThreeVertexPullArena;\n`;
  }

  buildHelpersCode(set) {
    const order = [
      'pcg3d',
      'grad3',
      'mx_noise_float',
      'mx_noise_vec3',
      'mx_fractal_noise_float',
      'mx_fractal_noise_vec3',
      'mx_worley',
      'mx_worley_vec2',
      'mx_worley_vec3',
      'mx_cell',
      'equirectUV',
      'srgb_oetf',
      'rotate2d',
      'rotate3d',
      'matcap_uv',
      'pull_arena',
    ];
    return order.filter((k) => set.has(k)).map((k) => TSL_HELPERS_WGSL[k]).join('\n');
  }
}

function matchesIntSafe(op) {
  return op === 'abs' || op === 'sign';
}

/**
 * Compile a Three.js `NodeMaterial` (`MeshStandardNodeMaterial`, `MeshPhysicalNodeMaterial`,
 * `MeshBasicNodeMaterial`, or `QuadMesh` post-FX `NodeMaterial`) into complete, WebGPU 1.0
 * validated vertex + fragment WGSL shaders and exact binding manifests.
 *
 * Supports BOTH:
 * - Tier 1 (`tier: 'field-graph'`): simple fragment PBR node expressions eligible for native FieldGraph
 * - Tier 2 (`tier: 'wgsl-node-builder'`): imperative Fn/If/Loop/Switch/Discard, custom vertex `positionNode`,
 *   custom SSBO `attribute()`, `texture3D()`, `mrt()`, `QuadMesh` `fragmentNode`, and subclassed
 *   `PhysicalLightingModel` / `EnvironmentNode`!
 */
export function compileNodeMaterial(material = {}, opts = {}) {
  const c = new TslWgslCompiler();
  c.material = material;
  const isQuadPass = Boolean(opts.isQuadPass);
  const isDepthPass = Boolean(opts.isDepthPass);
  const isInstanced = Boolean(!isQuadPass && opts.isInstanced);
  const hasInstanceColor = Boolean(isInstanced && opts.hasInstanceColor);
  c.isInstanced = isInstanced;
  const isUnlit = Boolean(material.isMeshBasicNodeMaterial || material.unlit || isQuadPass || material.fragmentNode);

  // Ensure standard camera/model matrices are registered in UBO
  if (!isQuadPass) {
    c.registerUniform('modelWorldMatrix', 'mat4', null, true);
    c.registerUniform('modelNormalMatrix', 'mat3', null, true);
    c.registerUniform('viewMatrix', 'mat4', null, true);
    c.registerUniform('projectionMatrix', 'mat4', null, true);
    c.registerUniform('cameraPosition', 'vec3', null, true);
  }

  // ------------------------------------------------------------------
  // 1. Compile Fragment Stage FIRST (so any `varying(...)` / `attribute(...)`
  //    referenced in fragment gets registered for vertex emission!)
  // ------------------------------------------------------------------
  c.stage = 'fragment';
  const fragBody = [];
  let fragOutputs = [{ name: 'color', glslType: 'vec4', location: 0 }];
  let fragOutStruct = '';
  let fragRetStmt = '';

  if (material.mrtNode && material.mrtNode.op === 'mrt') {
    c.hasMrt = true;
    const entries = Object.entries(material.mrtNode.value || {});
    fragOutputs = [];
    const fields = [];
    const retComps = [];
    entries.forEach(([k, valNode], loc) => {
      const e = c.emitExpr(valNode, fragBody);
      const v4 = c.coerce(e.code, e.type, 'vec4');
      const fname = `out_${String(k).replace(/[^a-zA-Z0-9_]/g, '_')}`;
      fields.push(`  @location(${loc}) ${fname}: vec4<f32>,`);
      retComps.push(v4);
      fragOutputs.push({ name: k, glslType: 'vec4', location: loc });
    });
    fragOutStruct = `struct TslFragOut {\n${fields.join('\n')}\n};`;
    fragRetStmt = `  return TslFragOut(${retComps.join(', ')});`;
  } else if (material.fragmentNode) {
    const fE = c.emitExpr(material.fragmentNode, fragBody);
    const f4 = c.coerce(fE.code, fE.type, 'vec4');
    fragOutStruct = `struct TslFragOut {\n  @location(0) color: vec4<f32>,\n};`;
    fragRetStmt = `  return TslFragOut(${f4});`;
  } else {
    const builder = {
      stage: 'fragment',
      material,
      scene: opts.scene ?? null,
      renderer: opts.renderer ?? null,
      _resolvedColorNode: null,
      context: {
        diffuseColor: null,
        roughness: null,
        metalness: null,
        ao: null,
        emissive: null,
        normalWorld: null,
        normalView: null,
        viewDir: null,
        viewDirView: null,
        iblIrradiance: null,
        iblRadiance: null,
        radiance: null,
        reflectedLight: null,
        outgoingLight: null,
      },
    };

    // 1a. Subclassable setupDiffuseColor(builder) (e.g. StationNodeMaterial atlas reuse & clipFloor)
    const { stmts: diffStmts } = captureBlock(() => {
      if (typeof material.setupDiffuseColor === 'function') {
        material.setupDiffuseColor(builder);
      }
    });
    if (diffStmts.length > 0) c.emitBlock(diffStmts, fragBody, '  ');

    // Resolve base color & opacity BEFORE optional alphaTest discard so textureSample runs in uniform control flow
    let colNode = builder._resolvedColorNode ?? material.colorNode;
    if (!colNode) {
      const baseCol = material.color ? materialReference('color', 'color') : vec3(0.8, 0.8, 0.8);
      if (material.map) {
        const sMap = texture(material.map, uv(0));
        colNode = vec4(baseCol.mul(sMap.rgb), sMap.a);
      } else {
        colNode = vec4(baseCol, float(1.0));
      }
    }
    const opacityNode = material.opacityNode ?? float(material.opacity ?? 1.0);
    const colE = c.emitExpr(colNode, fragBody);
    const opE = c.emitExpr(opacityNode, fragBody);
    const baseRgb = typeWidth(colE.type) === 4 ? `(${colE.code}).xyz` : c.coerce(colE.code, colE.type, 'vec3');
    const tintedRgb = (material.vertexColors || hasInstanceColor) ? `(${baseRgb} * inF.vCol.xyz)` : baseRgb;
    const baseAlpha = typeWidth(colE.type) === 4
      ? `((${colE.code}).w * ${c.coerce(opE.code, opE.type, 'f32')})`
      : c.coerce(opE.code, opE.type, 'f32');
    fragBody.push(`  var tsl_diffuseColor: vec4<f32> = vec4<f32>(${tintedRgb}, ${baseAlpha});`);
    c.hasDiffuseVar = true;

    // Optional alphaTest discard
    if (material.alphaTestNode || (material.alphaTest && material.alphaTest > 0)) {
      const cut = material.alphaTestNode ?? float(material.alphaTest);
      const cutE = c.emitExpr(cut, fragBody);
      fragBody.push(`  if (tsl_diffuseColor.w < ${c.coerce(cutE.code, cutE.type, 'f32')}) {`);
      fragBody.push('    discard;');
      fragBody.push('  }');
      c.hasImperativeControlFlow = true;
      c.sawDiscard = true;
    }

    if (isDepthPass) {
      fragOutStruct = '';
      fragRetStmt = '';
    } else if (isUnlit) {
      fragOutStruct = `struct TslFragOut {\n  @location(0) color: vec4<f32>,\n};`;
      fragRetStmt = `  return TslFragOut(tsl_diffuseColor);`;
    } else {
      // 1b. Subclassable setupVariants(builder) (e.g. StationNodeMaterial paving tiles, patina, agedSurfaceTSL)
      const prevRough = material.roughnessNode;
      const prevMetal = material.metalnessNode;
      const { stmts: varStmts } = captureBlock(() => {
        if (typeof material.setupVariants === 'function') {
          material.setupVariants(builder);
        }
      });
      if (varStmts.length > 0) c.emitBlock(varStmts, fragBody, '  ');

      const roughNode = material.roughnessNode ?? (material.roughnessMap ? materialReference('roughness', 'float').mul(texture(material.roughnessMap, uv(0)).g) : float(material.roughness ?? 0.5));
      const metalNode = material.metalnessNode ?? (material.metalnessMap ? materialReference('metalness', 'float').mul(texture(material.metalnessMap, uv(0)).b) : float(material.metalness ?? 0.0));
      const aoNode = material.aoNode ?? (material.aoMap ? mix(float(1.0), texture(material.aoMap, uv(1)).r, materialReference('aoMapIntensity', 'float')) : float(1.0));
      const emissiveNode = material.emissiveNode ?? (material.emissiveMap ? materialEmissive.mul(texture(material.emissiveMap, uv(0)).rgb) : (material.emissive ? materialEmissive : vec3(0, 0, 0)));

      const rE = c.emitExpr(roughNode, fragBody);
      const mE = c.emitExpr(metalNode, fragBody);
      const aoE = c.emitExpr(aoNode, fragBody);
      fragBody.push(`  var tsl_roughness: f32 = ${c.coerce(rE.code, rE.type, 'f32')};`);
      fragBody.push(`  var tsl_metalness: f32 = ${c.coerce(mE.code, mE.type, 'f32')};`);
      fragBody.push(`  var tsl_ao: f32 = ${c.coerce(aoE.code, aoE.type, 'f32')};`);
      c.hasRoughnessVar = true;

      // 1c. Subclassable setupNormal(builder) (view-space normal, with optional normalMap + relief/paving slope!)
      c.registerUniform('viewMatrix', 'mat4', null, true);
      c.registerUniform('cameraWorldMatrix', 'mat4', null, true);
      // Base geometric view-space normal (flipped for backfaces on DoubleSide/BackSide)
      fragBody.push(`  var tsl_normalView: vec3<f32> = normalize((tslU.viewMatrix * vec4<f32>(inF.worldNrm, 0.0)).xyz);`);
      if (material.side === 2 /* DoubleSide */) {
        fragBody.push(`  if (!inF.frontFacing) { tsl_normalView = -tsl_normalView; }`);
      }
      if (material.normalMap && !material.normalNode && !c.sawDiscard) {
        const nmE = c.emitExpr(texture(material.normalMap, uv(0)), fragBody);
        const nmFmt = material.normalMap.format;
        const isRGNormal = nmFmt === 1030 /* RGFormat */ || nmFmt === 33779 /* RED_GREEN_RGTC2_Format */ || nmFmt === 37490 /* RG11_EAC_Format */;
        c.registerUniform('normalScale', 'vec2', null, true);
        fragBody.push(`  {`);
        fragBody.push(`    let nmSample = (${nmE.code});`);
        fragBody.push(`    let nmXY = nmSample.xy * 2.0 - vec2<f32>(1.0);`);
        fragBody.push(`    let nmZRec = sqrt(max(1.0 - dot(nmXY, nmXY), 0.0));`);
        fragBody.push(`    let nmZ = ${isRGNormal ? 'nmZRec' : 'select(nmSample.z * 2.0 - 1.0, nmZRec, nmSample.z < 0.001)'};`);
        fragBody.push(`    let nmScaled = vec3<f32>(nmXY * tslU.normalScale, nmZ);`);
        fragBody.push(`    let q0 = dpdx((tslU.viewMatrix * vec4<f32>(inF.worldPos, 1.0)).xyz);`);
        fragBody.push(`    let q1 = -dpdy((tslU.viewMatrix * vec4<f32>(inF.worldPos, 1.0)).xyz);`);
        fragBody.push(`    let st0 = dpdx(inF.uv0);`);
        fragBody.push(`    let st1 = -dpdy(inF.uv0);`);
        fragBody.push(`    let N_nm = tsl_normalView;`);
        fragBody.push(`    let q1p = cross(q1, N_nm);`);
        fragBody.push(`    let q0p = cross(N_nm, q0);`);
        fragBody.push(`    let T_nm = q1p * st0.x + q0p * st1.x;`);
        fragBody.push(`    let B_nm = q1p * st0.y + q0p * st1.y;`);
        fragBody.push(`    let invMax = inverseSqrt(max(dot(T_nm, T_nm), dot(B_nm, B_nm)) + 1e-8);`);
        fragBody.push(`    tsl_normalView = normalize(T_nm * (nmScaled.x * invMax) + B_nm * (nmScaled.y * invMax) + N_nm * nmScaled.z);`);
        fragBody.push(`  }`);
      }
      c.hasNormalViewVar = true;

      const { stmts: nrmStmts, ret: customViewN } = captureBlock(() => {
        if (typeof material.setupNormal === 'function') {
          return material.setupNormal(builder);
        }
        return material.normalNode ? normalize(material.normalNode) : null;
      });
      if (nrmStmts.length > 0) c.emitBlock(nrmStmts, fragBody, '  ');
      if (customViewN && customViewN !== normalView) {
        const nvE = c.emitExpr(customViewN, fragBody);
        fragBody.push(`  tsl_normalView = normalize(${c.coerce(nvE.code, nvE.type, 'vec3')});`);
      }
      fragBody.push(`  let tsl_normalWorld: vec3<f32> = normalize((tslU.cameraWorldMatrix * vec4<f32>(tsl_normalView, 0.0)).xyz);`);
      c.hasNormalWorldVar = true;

      // Restore roughnessNode/metalnessNode if setupVariants mutated them
      material.roughnessNode = prevRough;
      material.metalnessNode = prevMetal;

      // 1d. Subclassable LightingModel + EnvironmentNode + Sun Shadow + Scene Fog
      const lm = (typeof material.setupLightingModel === 'function' ? material.setupLightingModel(builder) : null)
        ?? material.lightingModel
        ?? new PhysicalLightingModel();
      if (lm.constructor !== PhysicalLightingModel) {
        c.hasCustomLightingModel = true;
      }
      const envNode = (typeof material.setupEnvironment === 'function' ? material.setupEnvironment(builder) : null)
        ?? material.environmentNode
        ?? (material.envMap ? new EnvironmentNode(material.envMap) : null);
      if (envNode && envNode.constructor !== EnvironmentNode) {
        c.hasCustomLightingModel = true;
      }

      c.registerUniform('sunDir', 'vec3', null, true);
      c.registerUniform('sunColor', 'vec3', null, true);
      c.registerUniform('uG4SunDir', 'vec3', null, true);

      const baseColRefId = _nextVarId++;
      c.varTypes.set(baseColRefId, 'vec3');
      const baseColRef = makeNode('varRef', [], { id: baseColRefId, name: 'tsl_diffuseColor.xyz' }, 'vec3');
      const alphaRefId = _nextVarId++;
      c.varTypes.set(alphaRefId, 'f32');
      const alphaRef = makeNode('varRef', [], { id: alphaRefId, name: 'tsl_diffuseColor.w' }, 'f32');
      const roughRefId = _nextVarId++;
      c.varTypes.set(roughRefId, 'f32');
      const roughRef = makeNode('varRef', [], { id: roughRefId, name: 'tsl_roughness' }, 'f32');
      const metalRefId = _nextVarId++;
      c.varTypes.set(metalRefId, 'f32');
      const metalRef = makeNode('varRef', [], { id: metalRefId, name: 'tsl_metalness' }, 'f32');
      const aoRefId = _nextVarId++;
      c.varTypes.set(aoRefId, 'f32');
      const aoRef = makeNode('varRef', [], { id: aoRefId, name: 'tsl_ao' }, 'f32');
      const nrmWorldRefId = _nextVarId++;
      c.varTypes.set(nrmWorldRefId, 'vec3');
      const nrmWorldRef = makeNode('varRef', [], { id: nrmWorldRefId, name: 'tsl_normalWorld' }, 'vec3');
      const nrmViewRefId = _nextVarId++;
      c.varTypes.set(nrmViewRefId, 'vec3');
      const nrmViewRef = makeNode('varRef', [], { id: nrmViewRefId, name: 'tsl_normalView' }, 'vec3');

      // Optional sun shadow 9-tap PCF evaluation on receivedShadowPositionNode / positionWorld + normalBias!
      let sunShadowRef = null;
      if (opts.hasSunShadow && opts.sunShadowTex) {
        c.registerUniform('uG4ShadowMatrix0', 'mat4', null, true);
        c.registerUniform('uG4ShadowParams', 'vec4', null, true);
        const shPosBase = material.receivedShadowPositionNode
          ? (() => { const e = c.emitExpr(material.receivedShadowPositionNode, fragBody); return c.coerce(e.code, e.type, 'vec3'); })()
          : 'inF.worldPos';
        // Three.js r187 ShadowNode always offsets receivedShadowPositionNode ?? positionWorld by normalWorld * shadow.normalBias!
        const shPosCode = `(${shPosBase} + tsl_normalWorld * tslU.uG4ShadowParams.z)`;
        const shTb = c.registerTexture(opts.sunShadowTex, '2d', true, true, opts.sunShadowBox ?? null, true);
        const shVar = `tsl_sunVis_${_nextVarId++}`;
        fragBody.push(`  var ${shVar}: f32 = 1.0;`);
        fragBody.push(`  {`);
        fragBody.push(`    let shC = tslU.uG4ShadowMatrix0 * vec4<f32>(${shPosCode}, 1.0);`);
        fragBody.push(`    let shN = shC.xyz / max(shC.w, 1e-6);`);
        fragBody.push(`    let shUV = vec2<f32>(shN.x, 1.0 - shN.y);`);
        const allowNdotLSkip = material.side !== 2 && !material.receivedShadowPositionNode;
        if (allowNdotLSkip) c.registerUniform('uG4SunDir', 'vec3', null, true);
        fragBody.push(`    let inSh = shUV.x >= 0.001 && shUV.x <= 0.999 && shUV.y >= 0.001 && shUV.y <= 0.999 && shN.z >= 0.0 && shN.z <= 1.0${allowNdotLSkip ? ' && dot(tsl_normalView, tslU.uG4SunDir) > 0.0' : ''};`);
        fragBody.push(`    if (inSh) {`);
        fragBody.push(`      let tx = (vec2<f32>(1.0) / max(vec2<f32>(textureDimensions(${shTb.name}_tex, 0)), vec2<f32>(1.0))) * max(tslU.uG4ShadowParams.w, 0.5);`);
        fragBody.push(`      let biasZ = shN.z + tslU.uG4ShadowParams.y;`);
        fragBody.push(`      let shPhi = fract(52.9829189 * fract(dot(inF.fragPos.xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.28318530718;`);
        fragBody.push(`      let shRot = mat2x2<f32>(vec2<f32>(cos(shPhi), sin(shPhi)), vec2<f32>(-sin(shPhi), cos(shPhi)));`);
        fragBody.push(`      var shSum: f32 = 0.0;`);
        fragBody.push(`      shSum += textureSampleCompareLevel(${shTb.name}_tex, ${shTb.name}_samp, clamp(shUV + (shRot * vec2<f32>( 0.3162278,  0.0000000)) * tx, vec2<f32>(0.0), vec2<f32>(1.0)), biasZ);`);
        fragBody.push(`      shSum += textureSampleCompareLevel(${shTb.name}_tex, ${shTb.name}_samp, clamp(shUV + (shRot * vec2<f32>(-0.4038735,  0.3699813)) * tx, vec2<f32>(0.0), vec2<f32>(1.0)), biasZ);`);
        fragBody.push(`      shSum += textureSampleCompareLevel(${shTb.name}_tex, ${shTb.name}_samp, clamp(shUV + (shRot * vec2<f32>( 0.0618193, -0.7043993)) * tx, vec2<f32>(0.0), vec2<f32>(1.0)), biasZ);`);
        fragBody.push(`      shSum += textureSampleCompareLevel(${shTb.name}_tex, ${shTb.name}_samp, clamp(shUV + (shRot * vec2<f32>( 0.5177453,  0.6572213)) * tx, vec2<f32>(0.0), vec2<f32>(1.0)), biasZ);`);
        fragBody.push(`      shSum += textureSampleCompareLevel(${shTb.name}_tex, ${shTb.name}_samp, clamp(shUV + (shRot * vec2<f32>(-0.9229084, -0.2196363)) * tx, vec2<f32>(0.0), vec2<f32>(1.0)), biasZ);`);
        fragBody.push(`      ${shVar} = shSum * 0.2;`);
        fragBody.push(`    }`);
        fragBody.push(`  }`);
        const shId = _nextVarId++;
        c.varTypes.set(shId, 'f32');
        sunShadowRef = makeNode('varRef', [], { id: shId, name: shVar }, 'f32');
      }

      const { stmts: litStmts, ret: finalColorNode } = captureBlock(() => {
        const viewDirW = normalize(cameraPosition.sub(positionWorld));
        builder.context.diffuseColor = baseColRef;
        builder.context.roughness = roughRef;
        builder.context.metalness = metalRef;
        builder.context.ao = aoRef;
        builder.context.emissive = emissiveNode.toVar('emissive');
        builder.context.normalWorld = nrmWorldRef;
        builder.context.normalView = nrmViewRef;
        builder.context.viewDir = viewDirW.toVar('viewDir');
        builder.context.viewDirView = positionViewDirection.toVar('viewDirView');
        builder.context.iblIrradiance = vec3(0.56, 0.62, 0.75).toVar('iblIrradiance');
        builder.context.radiance = vec3(0.0, 0.0, 0.0).toVar('radiance');
        builder.context.iblRadiance = builder.context.radiance;

        if (envNode && typeof envNode.setup === 'function') {
          const envOut = envNode.setup(builder);
          if (envOut) builder.context.radiance.addAssign(envOut);
        }
        lm.start(builder);
        const sunViewDirNode = makeNode('uniform', ['vec3'], { name: 'uG4SunDir', value: [0.5, 0.8, 0.3] }, 'vec3');
        sunViewDirNode._uniformName = 'uG4SunDir';
        const sunColNode = makeNode('uniform', ['vec3'], { name: 'sunColor', value: [2.5, 2.4, 2.2] }, 'vec3');
        sunColNode._uniformName = 'sunColor';
        const litSunCol = sunShadowRef ? sunColNode.mul(sunShadowRef) : sunColNode;
        lm.direct({
          lightDirection: sunViewDirNode,
          lightColor: litSunCol,
          reflectedLight: builder.context.reflectedLight,
        }, builder);
        // Run indirectDiffuse BEFORE indirectSpecular (matches Three.js r187 PhysicalLightingModel.indirect()!)
        lm.indirectDiffuse(builder);
        lm.indirectSpecular(builder);
        lm.finish(builder);

        if (material.fog !== false && opts.fogType) {
          const fogColU = makeNode('uniform', ['vec3'], { name: 'fogColor', value: [0.5, 0.5, 0.5] }, 'vec3');
          fogColU._uniformName = 'fogColor';
          const fogDepth = length(positionView);
          if (opts.fogType === 'exp2') {
            const fogDenU = makeNode('uniform', ['f32'], { name: 'fogDensity', value: 0.0076 }, 'f32');
            fogDenU._uniformName = 'fogDensity';
            const fd = fogDenU.mul(fogDepth);
            const fogFactor = float(1.0).sub(exp(fd.mul(fd).negate())).clamp(0.0, 1.0);
            builder.context.outgoingLight.assign(mix(builder.context.outgoingLight, fogColU, fogFactor));
          } else {
            const fogNearU = makeNode('uniform', ['f32'], { name: 'fogNear', value: 1.0 }, 'f32');
            fogNearU._uniformName = 'fogNear';
            const fogFarU = makeNode('uniform', ['f32'], { name: 'fogFar', value: 1000.0 }, 'f32');
            fogFarU._uniformName = 'fogFar';
            const fogFactor = smoothstep(fogNearU, fogFarU, fogDepth);
            builder.context.outgoingLight.assign(mix(builder.context.outgoingLight, fogColU, fogFactor));
          }
        }
        return vec4(builder.context.outgoingLight, alphaRef);
      });

      c.emitBlock(litStmts, fragBody, '  ');
      const outE = c.emitExpr(finalColorNode, fragBody);
      fragOutStruct = `struct TslFragOut {\n  @location(0) color: vec4<f32>,\n};`;
      fragRetStmt = `  return TslFragOut(${c.coerce(outE.code, outE.type, 'vec4')});`;
    }
  }

  // ------------------------------------------------------------------
  // 2. Compile Vertex Stage (positionNode / vertexNode + varyings + SSBO pulls)
  // ------------------------------------------------------------------
  c.stage = 'vertex';
  c.exprCache = new Map();
  const vertBody = [];
  if (material.positionNode || material.vertexNode || (isDepthPass && material.castShadowPositionNode)) {
    c.hasCustomVertex = true;
  }

  let clipPosExpr = '';
  let worldPosExpr = '';
  let worldNrmExpr = '';
  let localPosExpr = 'inV.pos';
  let localNrmExpr = 'inV.nrm';

  if (isQuadPass) {
    // Fullscreen triangle / quad pass (`QuadMesh(NodeMaterial)` — `norio/tokyo-platform`)
    vertBody.push('  let qx = f32((inV.vertIdx << 1u) & 2u) * 2.0 - 1.0;');
    vertBody.push('  let qy = f32(inV.vertIdx & 2u) * 2.0 - 1.0;');
    clipPosExpr = 'vec4<f32>(qx, qy, 0.0, 1.0)';
    worldPosExpr = 'vec3<f32>(qx, qy, 0.0)';
    worldNrmExpr = 'vec3<f32>(0.0, 0.0, 1.0)';
    localPosExpr = 'vec3<f32>(qx, qy, 0.0)';
    localNrmExpr = 'vec3<f32>(0.0, 0.0, 1.0)';
  } else {
    if (isInstanced) {
      const instPa = c.registerPullAttr('instanceMatrix', 'mat4', true, 1);
      vertBody.push(`  let tsl_instMat: mat4x4<f32> = g4_pull_mat4(${instPa.slot}u, inV.instIdx);`);
    }
    if (hasInstanceColor) {
      const icPa = c.registerPullAttr('instanceColor', 'vec3', true, 1);
      vertBody.push(`  let tsl_instCol: vec3<f32> = g4_pull_vec3(${icPa.slot}u, inV.instIdx);`);
    }
    const posSrc = (isDepthPass && material.castShadowPositionNode) ? material.castShadowPositionNode : (material.positionNode ?? positionLocal);
    const posE = c.emitExpr(posSrc, vertBody);
    const localP3 = c.coerce(posE.code, posE.type, 'vec3');
    vertBody.push(`  let tsl_localPos: vec3<f32> = ${localP3};`);
    if (isInstanced) {
      vertBody.push('  let tsl_worldPos4: vec4<f32> = tslU.modelWorldMatrix * (tsl_instMat * vec4<f32>(tsl_localPos, 1.0));');
      vertBody.push('  let tsl_worldNrm: vec3<f32> = normalize(tslU.modelNormalMatrix * g4_inst_normal(tsl_instMat, inV.nrm));');
    } else {
      vertBody.push('  let tsl_worldPos4: vec4<f32> = tslU.modelWorldMatrix * vec4<f32>(tsl_localPos, 1.0);');
      vertBody.push('  let tsl_worldNrm: vec3<f32> = normalize(tslU.modelNormalMatrix * inV.nrm);');
    }
    if (material.vertexNode && !isDepthPass) {
      const vnE = c.emitExpr(material.vertexNode, vertBody);
      clipPosExpr = c.coerce(vnE.code, vnE.type, 'vec4');
    } else {
      clipPosExpr = 'tslU.projectionMatrix * (tslU.viewMatrix * tsl_worldPos4)';
    }
    worldPosExpr = 'tsl_worldPos4.xyz';
    worldNrmExpr = 'tsl_worldNrm';
    localPosExpr = 'tsl_localPos';
    localNrmExpr = 'inV.nrm';
  }

  // Emit custom varyings & varyingProperty declarations in vertex shader
  const customVaryingIoFields = [];
  const customVaryingCtxFields = [];
  const customVaryingAssigns = [];
  const customVaryingCtxCopy = [];
  const vertPropDecls = [];
  for (const v of c.varyings.values()) {
    const flatQ = scalarKind(v.type) === 'i32' || scalarKind(v.type) === 'u32' ? '@interpolate(flat) ' : '';
    customVaryingIoFields.push(`  @location(${v.location}) ${flatQ}${v.name}: ${wgslType(v.type)},`);
    customVaryingCtxFields.push(`  ${v.name}: ${wgslType(v.type)},`);
    if (v.isProperty) {
      vertPropDecls.push(`var<private> tsl_vp_${v.name}: ${wgslType(v.type)} = ${wgslZero(v.type)};`);
      customVaryingAssigns.push(`  outV.${v.name} = tsl_vp_${v.name};`);
    } else {
      const ve = c.emitExpr(v.node, vertBody);
      customVaryingAssigns.push(`  outV.${v.name} = ${c.coerce(ve.code, ve.type, v.type)};`);
    }
    customVaryingCtxCopy.push(`io.${v.name}`);
  }

  // ------------------------------------------------------------------
  // 3. Assemble Complete WebGPU 1.0 Vertex & Fragment WGSL Modules
  // ------------------------------------------------------------------
  const { structCode: uboStructCode, layout: uniformLayout, totalSize: uniformBufferSize } = c.buildUniformStruct();
  const vTexDecls = c.buildTextureDecls('vertex');
  const fTexDecls = c.buildTextureDecls('fragment');
  const pullDecl = c.buildPullArenaDecl();

  const vertInIoStruct = isQuadPass
    ? `struct TslVertInIO {\n  @builtin(vertex_index) vertIdx: u32,\n  @builtin(instance_index) instIdx: u32,\n};`
    : `struct TslVertInIO {\n  @builtin(vertex_index) vertIdx: u32,\n  @builtin(instance_index) instIdx: u32,\n  @location(0) pos: vec3<f32>,\n  @location(1) nrm: vec3<f32>,\n  @location(2) uv0: vec2<f32>,\n  @location(3) uv1: vec2<f32>,\n  @location(4) col: vec4<f32>,\n  @location(5) tan: vec4<f32>,\n};`;

  const vertCtxStruct = isQuadPass
    ? `struct TslVertCtx {\n  vertIdx: u32,\n  instIdx: u32,\n};`
    : `struct TslVertCtx {\n  vertIdx: u32,\n  instIdx: u32,\n  pos: vec3<f32>,\n  nrm: vec3<f32>,\n  uv0: vec2<f32>,\n  uv1: vec2<f32>,\n  col: vec4<f32>,\n  tan: vec4<f32>,\n};`;

  const vertCtxInit = isQuadPass
    ? '  let inV = TslVertCtx(io.vertIdx, io.instIdx);'
    : '  let inV = TslVertCtx(io.vertIdx, io.instIdx, io.pos, io.nrm, io.uv0, io.uv1, io.col, io.tan);';

  const commonIoVaryings = [
    '  @location(0) worldPos: vec3<f32>,',
    '  @location(1) worldNrm: vec3<f32>,',
    '  @location(2) uv0: vec2<f32>,',
    '  @location(3) uv1: vec2<f32>,',
    '  @location(4) localPos: vec3<f32>,',
    '  @location(5) localNrm: vec3<f32>,',
    '  @location(6) tangent: vec3<f32>,',
    '  @location(7) vCol: vec4<f32>,',
    ...customVaryingIoFields,
  ];
  const commonCtxVaryings = [
    '  worldPos: vec3<f32>,',
    '  worldNrm: vec3<f32>,',
    '  uv0: vec2<f32>,',
    '  uv1: vec2<f32>,',
    '  localPos: vec3<f32>,',
    '  localNrm: vec3<f32>,',
    '  tangent: vec3<f32>,',
    '  vCol: vec4<f32>,',
    ...customVaryingCtxFields,
  ];

  const vertOutStruct = `struct TslVertOut {\n  @builtin(position) clipPos: vec4<f32>,\n${commonIoVaryings.join('\n')}\n};`;
  const fragInIoStruct = `struct TslFragInIO {\n  @builtin(position) fragPos: vec4<f32>,\n  @builtin(front_facing) frontFacing: bool,\n${commonIoVaryings.join('\n')}\n};`;
  const fragCtxStruct = `struct TslFragCtx {\n  fragPos: vec4<f32>,\n  frontFacing: bool,\n${commonCtxVaryings.join('\n')}\n};`;
  const fragCtxInit = `  let inF = TslFragCtx(io.fragPos, io.frontFacing, io.worldPos, io.worldNrm, io.uv0, io.uv1, io.localPos, io.localNrm, io.tangent, io.vCol${customVaryingCtxCopy.length ? `, ${customVaryingCtxCopy.join(', ')}` : ''});`;

  const vertexWgsl = [
    uboStructCode,
    pullDecl,
    vTexDecls,
    vertPropDecls.join('\n'),
    vertInIoStruct,
    vertCtxStruct,
    vertOutStruct,
    c.buildHelpersCode(c.vHelpers),
    c.vFnDecls.join('\n\n'),
    `@vertex\nfn vs_main(io: TslVertInIO) -> TslVertOut {\n${vertCtxInit}\n${vertBody.join('\n')}\n  var outV: TslVertOut;\n  outV.clipPos = ${clipPosExpr};\n  outV.worldPos = ${worldPosExpr};\n  outV.worldNrm = ${worldNrmExpr};\n  outV.uv0 = ${isQuadPass ? 'vec2<f32>(qx * 0.5 + 0.5, 0.5 - qy * 0.5)' : 'inV.uv0'};\n  outV.uv1 = ${isQuadPass ? 'vec2<f32>(qx * 0.5 + 0.5, 0.5 - qy * 0.5)' : 'inV.uv1'};\n  outV.localPos = ${localPosExpr};\n  outV.localNrm = ${localNrmExpr};\n  outV.tangent = ${isQuadPass ? 'vec3<f32>(1.0, 0.0, 0.0)' : 'inV.tan.xyz'};\n  outV.vCol = ${isQuadPass ? 'vec4<f32>(1.0)' : hasInstanceColor ? 'vec4<f32>(inV.col.rgb * tsl_instCol, inV.col.a)' : 'inV.col'};\n${customVaryingAssigns.join('\n')}\n  return outV;\n}`,
  ].filter(Boolean).join('\n\n');

  const fragFnSig = fragOutStruct
    ? `@fragment\nfn fs_main(io: TslFragInIO) -> TslFragOut {\n${fragCtxInit}\n${fragBody.join('\n')}\n${fragRetStmt}\n}`
    : `@fragment\nfn fs_main(io: TslFragInIO) {\n${fragCtxInit}\n${fragBody.join('\n')}\n}`;
  const fragmentWgsl = [
    uboStructCode,
    fTexDecls,
    fragInIoStruct,
    fragCtxStruct,
    fragOutStruct,
    c.buildHelpersCode(c.fHelpers),
    c.fFnDecls.join('\n\n'),
    fragFnSig,
  ].filter(Boolean).join('\n\n');

  const needsTier2 =
    c.hasCustomVertex ||
    c.hasImperativeControlFlow ||
    c.hasTexture3D ||
    c.hasMrt ||
    c.hasCustomLightingModel ||
    c.pullAttrs.size > 0 ||
    isQuadPass;

  const textureBindings = Array.from(c.textures.values()).map((tb) => ({
    name: tb.name,
    texRef: tb.texRef,
    texBox: tb.texBox ?? null,
    dimension: tb.dim,
    group: 2,
    textureBinding: tb.texBinding,
    samplerBinding: tb.sampBinding,
    isComparison: tb.isComparison,
    isDepth: Boolean(tb.isDepth),
    nonFiltering: tb.nonFiltering,
    needsSampler: tb.needsSampler,
    stages: Array.from(tb.stages),
  }));

  const vertexPullLayout = c.pullAttrs.size > 0
    ? {
        group: 2,
        binding: 1,
        headerBytes: c.pullAttrs.size * 16,
        attributes: Array.from(c.pullAttrs.values()),
      }
    : null;

  const vertexInputs = isQuadPass
    ? []
    : [
        { name: 'position', glslType: 'vec3', location: 0 },
        { name: 'normal', glslType: 'vec3', location: 1 },
        { name: 'uv', glslType: 'vec2', location: 2 },
        { name: 'uv1', glslType: 'vec2', location: 3 },
        { name: 'color', glslType: 'vec4', location: 4 },
        { name: 'tangent', glslType: 'vec4', location: 5 },
      ];

  return {
    ok: true,
    tier: needsTier2 ? 'wgsl-node-builder' : 'field-graph',
    vertexWgsl,
    fragmentWgsl,
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    uniformBufferSize,
    uniformBinding: { group: 2, binding: 0 },
    uniformLayout,
    textureBindings,
    vertexInputs,
    vertexPullLayout,
    fragmentOutputs: fragOutputs,
  };
}
