// @gelatin/three-bridge/migrate — Tier-1 Deterministic AST Lowerer: Geometry, Materials, Lights, HDRI, GLTF & Raycasting
// Shared contract: `lowerGeomMat(ctx)` where `ctx = { sourceFile, ts, checker, symbolTable, patches, imports, workItems, diagnostics, options }`.

import {
  addImport,
  emitPatch,
  emitRemoveLine,
  getThreeBindingInfo,
  getDuckTypedParamsForFile,
  resolveThreeCtorName,
  resolveExprThreeType,
  collectLocalThreeTypes,
  lowerColorExpression,
  lowerVec3Expression,
  lowerMathSubExpr,
  lowerEulerToQuatExpression,
  formatHexColorLiteral,
} from './tier1-scene-math.mjs';
import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

const THREE_TEXTURE_PROP_MAP = new Map([
  ['map', 'baseColorTexture'],
  ['normalMap', 'normalTexture'],
  ['roughnessMap', 'metallicRoughnessTexture'],
  ['metalnessMap', 'metallicRoughnessTexture'],
  ['aoMap', 'occlusionTexture'],
  ['lightMap', 'lightmapTexture'],
  ['emissiveMap', 'emissiveTexture'],
  ['transmissionMap', 'transmissionTexture'],
  ['thicknessMap', 'thicknessTexture'],
  ['clearcoatNormalMap', 'clearcoatNormalTexture'],
  ['sheenColorMap', 'sheenColorTexture'],
  ['sheenRoughnessMap', 'sheenRoughnessTexture'],
  ['iridescenceMap', 'iridescenceTexture'],
  ['iridescenceThicknessMap', 'iridescenceThicknessTexture'],
  ['anisotropyMap', 'anisotropyTexture'],
]);

const PBR_MATERIAL_CTORS = new Set([
  'MeshStandardMaterial',
  'MeshPhysicalMaterial',
  'MeshBasicMaterial',
  'MeshLambertMaterial',
  'MeshPhongMaterial',
  'ShadowMaterial',
  'LineBasicMaterial',
]);

const BUILTIN_GEOM_CTORS = new Set([
  'BoxGeometry',
  'SphereGeometry',
  'CylinderGeometry',
  'ConeGeometry',
  'PlaneGeometry',
  'TorusGeometry',
  'OctahedronGeometry',
  'DodecahedronGeometry',
  'IcosahedronGeometry',
  'TubeGeometry',
  'LatheGeometry',
  'ExtrudeGeometry',
  'ShapeGeometry',
]);

const GEOM_THREE_TYPES = new Set([
  'BufferGeometry',
  ...BUILTIN_GEOM_CTORS,
]);

const BUFFER_ATTR_FIELD_MAP = new Map([
  ['position', 'positions'],
  ['normal', 'normals'],
  ['uv', 'uvs'],
  ['uv1', 'uvs1'],
  ['uv2', 'uvs1'],
  ['color', 'colors'],
  ['tangent', 'tangents'],
  ['size', 'sizes'],
  ['attr', 'attributes'],
]);

const BUFFER_ATTR_DEFAULT_ITEM_SIZE = new Map([
  ['position', 3],
  ['normal', 3],
  ['color', 3],
  ['uv', 2],
  ['uv1', 2],
  ['uv2', 2],
  ['tangent', 4],
  ['size', 1],
  ['attr', 4],
]);

function mapThreeBlendPreset(text) {
  const s = String(text ?? '');
  if (/AdditiveBlending/.test(s)) return `'additive'`;
  if (/MultiplyBlending/.test(s)) return `'multiply'`;
  if (/SubtractiveBlending/.test(s)) return `'subtractive'`;
  if (/CustomBlending/.test(s)) return `'custom'`;
  if (/NormalBlending|NoBlending/.test(s)) return `'normal'`;
  return null;
}

function mapThreeBlendFactor(text) {
  const s = String(text ?? '');
  if (/OneMinusSrcAlphaFactor/.test(s)) return `'one-minus-src-alpha'`;
  if (/SrcAlphaSaturateFactor/.test(s)) return `'src-alpha-saturated'`;
  if (/SrcAlphaFactor/.test(s)) return `'src-alpha'`;
  if (/OneMinusDstAlphaFactor/.test(s)) return `'one-minus-dst-alpha'`;
  if (/DstAlphaFactor/.test(s)) return `'dst-alpha'`;
  if (/OneMinusSrcColorFactor/.test(s)) return `'one-minus-src'`;
  if (/SrcColorFactor/.test(s)) return `'src'`;
  if (/OneMinusDstColorFactor/.test(s)) return `'one-minus-dst'`;
  if (/DstColorFactor/.test(s)) return `'dst'`;
  if (/OneFactor/.test(s)) return `'one'`;
  if (/ZeroFactor/.test(s)) return `'zero'`;
  return null;
}

function mapThreeBlendOp(text) {
  const s = String(text ?? '');
  if (/ReverseSubtractEquation/.test(s)) return `'reverse-subtract'`;
  if (/SubtractEquation/.test(s)) return `'subtract'`;
  if (/MinEquation/.test(s)) return `'min'`;
  if (/MaxEquation/.test(s)) return `'max'`;
  if (/AddEquation/.test(s)) return `'add'`;
  return null;
}

function mapThreeStencilCompare(text) {
  const s = String(text ?? '');
  if (/NeverStencilFunc/.test(s)) return `'never'`;
  if (/LessEqualStencilFunc/.test(s)) return `'less-equal'`;
  if (/LessStencilFunc/.test(s)) return `'less'`;
  if (/GreaterEqualStencilFunc/.test(s)) return `'greater-equal'`;
  if (/GreaterStencilFunc/.test(s)) return `'greater'`;
  if (/NotEqualStencilFunc/.test(s)) return `'not-equal'`;
  if (/EqualStencilFunc/.test(s)) return `'equal'`;
  if (/AlwaysStencilFunc/.test(s)) return `'always'`;
  return null;
}

function mapThreeStencilOp(text) {
  const s = String(text ?? '');
  if (/IncrementWrapStencilOp/.test(s)) return `'increment-wrap'`;
  if (/DecrementWrapStencilOp/.test(s)) return `'decrement-wrap'`;
  if (/IncrementStencilOp/.test(s)) return `'increment-clamp'`;
  if (/DecrementStencilOp/.test(s)) return `'decrement-clamp'`;
  if (/ReplaceStencilOp/.test(s)) return `'replace'`;
  if (/ZeroStencilOp/.test(s)) return `'zero'`;
  if (/InvertStencilOp/.test(s)) return `'invert'`;
  if (/KeepStencilOp/.test(s)) return `'keep'`;
  return null;
}

const BUFFER_ATTR_CTORS = new Set([
  'BufferAttribute',
  'Float32BufferAttribute',
  'Uint32BufferAttribute',
  'Uint16BufferAttribute',
  'Int32BufferAttribute',
  'Int16BufferAttribute',
  'Uint8BufferAttribute',
  'Int8BufferAttribute',
  'InterleavedBufferAttribute',
]);

function isNumericPositiveLiteral(ts, node) {
  if (!node) return false;
  if (ts.isNumericLiteral(node)) return Number(node.text) > 0;
  return false;
}

function isZeroNumericLiteral(ts, node) {
  if (!node) return true;
  if (ts.isNumericLiteral(node)) return Number(node.text) === 0;
  if (ts.isPrefixUnaryExpression(node) && ts.isNumericLiteral(node.operand)) {
    return Number(node.operand.text) === 0;
  }
  return false;
}

function wrapWithParametersIfNeeded(expr, paramsEntries, preserveParams) {
  if (!preserveParams || !paramsEntries || paramsEntries.length === 0) return expr;
  return `Object.assign(${expr}, { parameters: { ${paramsEntries.join(', ')} } })`;
}

/**
 * Pure, composable lowerer for built-in Three.js geometries -> tree-shakeable `@gelatin/engine` named imports.
 * Preserves XY-vertical (`+Z` normal) orientation for `PlaneGeometry` and `TorusGeometry` via `transformMesh`,
 * and optionally preserves `geometry.parameters` when accessed in the project.
 */
export function lowerGeometryExpression(node, ctx, bindings, opts = {}) {
  const { ts, checker, sourceFile } = ctx;
  if (!node || !ts.isNewExpression(node)) return null;
  const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
  if (!ctor || !BUILTIN_GEOM_CTORS.has(ctor)) return null;
  const args = node.arguments ?? [];
  const arg = (i, def) => (args[i] ? args[i].getText(sourceFile) : def);
  const preserveParams = Boolean(opts.preserveParameters || ctx.options?.preserveGeometryParameters || ctx.symbolTable?.readsGeometryParameters);

  if (ctor === 'BoxGeometry') {
    addImport(ctx, '@gelatin/engine', 'bevelBox');
    const w = arg(0, '1'), h = arg(1, '1'), d = arg(2, '1');
    return wrapWithParametersIfNeeded(`bevelBox(${w}, ${h}, ${d}, 0)`, [`width: ${w}`, `height: ${h}`, `depth: ${d}`], preserveParams);
  }
  if (ctor === 'SphereGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    const r = arg(0, '1'), ws = arg(1, '32'), hs = arg(2, '16');
    return wrapWithParametersIfNeeded(`sphere(${r}, ${ws}, ${hs})`, [`radius: ${r}`, `widthSegments: ${ws}`, `heightSegments: ${hs}`], preserveParams);
  }
  if (ctor === 'CylinderGeometry') {
    addImport(ctx, '@gelatin/engine', 'cylinder');
    const rt = arg(0, '1'), rb = arg(1, '1'), h = arg(2, '1'), seg = arg(3, '32');
    return wrapWithParametersIfNeeded(`cylinder(${rt}, ${rb}, ${h}, ${seg}, 0)`, [`radiusTop: ${rt}`, `radiusBottom: ${rb}`, `height: ${h}`], preserveParams);
  }
  if (ctor === 'ConeGeometry') {
    addImport(ctx, '@gelatin/engine', 'cylinder');
    const r = arg(0, '1'), h = arg(1, '1'), seg = arg(2, '32');
    return wrapWithParametersIfNeeded(`cylinder(0, ${r}, ${h}, ${seg}, 0)`, [`radius: ${r}`, `height: ${h}`], preserveParams);
  }
  if (ctor === 'PlaneGeometry') {
    // Three.js PlaneGeometry lies on XY facing +Z; Gelatin plane() lies on XZ facing +Y -> rotate +PI/2 around X!
    addImport(ctx, '@gelatin/engine', 'plane');
    addImport(ctx, '@gelatin/engine', 'transformMesh');
    addImport(ctx, '@gelatin/engine', 'mat4');
    const w = arg(0, '1'), h = arg(1, '1'), sx = arg(2, '1'), sy = arg(3, '1');
    const expr = `transformMesh(plane(${w}, ${h}, ${sx}, ${sy}), mat4.fromTRS(null, [Math.PI / 2, 0, 0]))`;
    return wrapWithParametersIfNeeded(expr, [`width: ${w}`, `height: ${h}`, `widthSegments: ${sx}`, `heightSegments: ${sy}`], preserveParams);
  }
  if (ctor === 'TorusGeometry') {
    // Three.js: (radius, tube, radialSegments, tubularSegments) lying in XY plane around Z axis
    // Gelatin:  torus(majorR, minorR, majorSegs, minorSegs) lying in XZ plane around Y axis -> rotate +PI/2 around X!
    addImport(ctx, '@gelatin/engine', 'torus');
    addImport(ctx, '@gelatin/engine', 'transformMesh');
    addImport(ctx, '@gelatin/engine', 'mat4');
    const r = arg(0, '1'), tube = arg(1, '0.4'), rad = arg(2, '12'), tub = arg(3, '48');
    const expr = `transformMesh(torus(${r}, ${tube}, ${tub}, ${rad}), mat4.fromTRS(null, [Math.PI / 2, 0, 0]))`;
    return wrapWithParametersIfNeeded(expr, [`radius: ${r}`, `tube: ${tube}`], preserveParams);
  }
  if (ctor === 'OctahedronGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    const r = arg(0, '1');
    const detail = args[1] && !isZeroNumericLiteral(ts, args[1]) ? args[1].getText(sourceFile) : null;
    const expr = detail
      ? `sphere(${r}, Math.max(4, 4 << (${detail})), Math.max(2, 2 << (${detail})))`
      : `sphere(${r}, 4, 2)`;
    return wrapWithParametersIfNeeded(expr, [`radius: ${r}`, `detail: ${detail ?? '0'}`], preserveParams);
  }
  if (ctor === 'DodecahedronGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    const r = arg(0, '1');
    const detail = args[1] && !isZeroNumericLiteral(ts, args[1]) ? args[1].getText(sourceFile) : null;
    const expr = detail
      ? `sphere(${r}, Math.max(6, 6 << (${detail})), Math.max(4, 4 << (${detail})))`
      : `sphere(${r}, 6, 4)`;
    return wrapWithParametersIfNeeded(expr, [`radius: ${r}`, `detail: ${detail ?? '0'}`], preserveParams);
  }
  if (ctor === 'IcosahedronGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    const r = arg(0, '1');
    const detail = args[1] && !isZeroNumericLiteral(ts, args[1]) ? args[1].getText(sourceFile) : null;
    const expr = detail
      ? `sphere(${r}, Math.max(5, 5 << (${detail})), Math.max(3, 3 << (${detail})))`
      : `sphere(${r}, 5, 3)`;
    return wrapWithParametersIfNeeded(expr, [`radius: ${r}`, `detail: ${detail ?? '0'}`], preserveParams);
  }
  if (ctor === 'TubeGeometry') {
    addImport(ctx, '@gelatin/engine/geom', 'tubeFromCurve');
    const curve = arg(0, '[]');
    const tubularSegs = arg(1, '64');
    const radius = arg(2, '0.1');
    const radialSegs = arg(3, '8');
    const closed = arg(4, 'false');
    return `tubeFromCurve(${curve}, { tubularSegments: ${tubularSegs}, radius: ${radius}, radialSegments: ${radialSegs}, closed: ${closed} })`;
  }
  if (ctor === 'LatheGeometry') {
    addImport(ctx, '@gelatin/engine', 'lathe');
    return `lathe(${arg(0, '[]')}, ${arg(1, '16')})`;
  }
  if (ctor === 'ExtrudeGeometry') {
    addImport(ctx, '@gelatin/engine', 'extrude2D');
    const shape = arg(0, '[]');
    const optsArg = args[1];
    let depth = '1';
    if (optsArg && ts.isObjectLiteralExpression(optsArg)) {
      for (const p of optsArg.properties) {
        if (ts.isPropertyAssignment(p) && ts.isIdentifier(p.name) && p.name.text === 'depth') {
          depth = p.initializer.getText(sourceFile);
        }
      }
    }
    return `extrude2D(typeof ${shape}?.getPoints === 'function' ? ${shape}.getPoints() : ${shape}, ${depth})`;
  }
  if (ctor === 'ShapeGeometry') {
    addImport(ctx, '@gelatin/engine', 'extrude2D');
    const shape = arg(0, '[]');
    return `extrude2D(typeof ${shape}?.getPoints === 'function' ? ${shape}.getPoints() : ${shape}, 0.001, { axis: 'z', centerZ: true })`;
  }
  return null;
}

/**
 * Pure, composable lowerer for standard Three.js PBR/Basic/Shadow materials -> declarative Gelatin `MaterialInput`.
 */
export function lowerMaterialExpression(node, ctx, bindings, localTypes = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node || !ts.isNewExpression(node)) return null;
  const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
  if (!ctor || !PBR_MATERIAL_CTORS.has(ctor)) return null;

  const props = [];
  const seenKeys = new Set();
  const pushProp = (k, v) => {
    if (seenKeys.has(k)) return;
    seenKeys.add(k);
    props.push(`${k}: ${v}`);
  };

  let hasAlphaTest = false;
  let hasTransmission = false;
  let isTransparent = false;
  const customBlend = { src: null, dst: null, eq: null, srcA: null, dstA: null, eqA: null };
  const stencilParts = { write: null, writeMask: null, readMask: null, ref: null, compare: null, failOp: null, depthFailOp: null, passOp: null };
  let hasStencil = false;

  const arg0 = node.arguments?.[0];
  if (arg0 && ts.isObjectLiteralExpression(arg0)) {
    for (const p of arg0.properties) {
      if (ts.isSpreadAssignment(p)) {
        props.push(`...${p.expression.getText(sourceFile)}`);
        continue;
      }
      if (!ts.isPropertyAssignment(p) && !ts.isShorthandPropertyAssignment(p)) continue;
      const key = ts.isIdentifier(p.name) || ts.isStringLiteral(p.name) ? p.name.text : null;
      if (!key) continue;
      const valNode = ts.isPropertyAssignment(p) ? p.initializer : p.name;
      const valText = valNode.getText(sourceFile);

      if (key === 'color' || key === 'emissive' || key === 'sheenColor' || key === 'specularColor') {
        pushProp(key, lowerColorExpression(valNode, ctx, bindings, localTypes));
      } else if (key === 'metalness') {
        pushProp('metallic', valText);
      } else if (key === 'side') {
        if (/\bDoubleSide\b/.test(valText)) pushProp('doubleSided', 'true');
      } else if (key === 'alphaTest') {
        if (isNumericPositiveLiteral(ts, valNode) || !ts.isNumericLiteral(valNode)) {
          hasAlphaTest = true;
          pushProp('layer', `'cutout'`);
          pushProp('alphaCutoff', valText);
        }
      } else if (key === 'transmission') {
        if (isNumericPositiveLiteral(ts, valNode) || !ts.isNumericLiteral(valNode)) {
          hasTransmission = true;
        }
        pushProp('transmission', valText);
      } else if (key === 'transparent') {
        if (valText === 'true') isTransparent = true;
      } else if (key === 'iridescenceIOR') {
        pushProp('iridescenceIor', valText);
      } else if (key === 'normalScale') {
        pushProp('normalStrength', valText);
      } else if (key === 'aoMapIntensity') {
        pushProp('aoStrength', valText);
      } else if (key === 'lightMapIntensity') {
        pushProp('lightmapIntensity', valText);
      } else if (key === 'wireframeLinewidth') {
        pushProp('wireframeWidth', valText);
      } else if (key === 'clippingPlanes') {
        pushProp('clipPlanes', lowerMathSubExpr(valNode, ctx, bindings, localTypes));
      } else if (key === 'blending') {
        const preset = mapThreeBlendPreset(valText);
        if (preset) pushProp('blending', preset);
      } else if (key === 'blendSrc') {
        customBlend.src = mapThreeBlendFactor(valText);
      } else if (key === 'blendDst') {
        customBlend.dst = mapThreeBlendFactor(valText);
      } else if (key === 'blendEquation') {
        customBlend.eq = mapThreeBlendOp(valText);
      } else if (key === 'blendSrcAlpha') {
        customBlend.srcA = mapThreeBlendFactor(valText);
      } else if (key === 'blendDstAlpha') {
        customBlend.dstA = mapThreeBlendFactor(valText);
      } else if (key === 'blendEquationAlpha') {
        customBlend.eqA = mapThreeBlendOp(valText);
      } else if (key === 'stencilWrite') {
        hasStencil = true;
        stencilParts.write = valText;
      } else if (key === 'stencilWriteMask') {
        hasStencil = true;
        stencilParts.writeMask = valText;
      } else if (key === 'stencilFuncMask') {
        hasStencil = true;
        stencilParts.readMask = valText;
      } else if (key === 'stencilRef') {
        hasStencil = true;
        stencilParts.ref = valText;
      } else if (key === 'stencilFunc') {
        hasStencil = true;
        stencilParts.compare = mapThreeStencilCompare(valText) ?? `'always'`;
      } else if (key === 'stencilFail') {
        hasStencil = true;
        stencilParts.failOp = mapThreeStencilOp(valText) ?? `'keep'`;
      } else if (key === 'stencilZFail') {
        hasStencil = true;
        stencilParts.depthFailOp = mapThreeStencilOp(valText) ?? `'keep'`;
      } else if (key === 'stencilZPass') {
        hasStencil = true;
        stencilParts.passOp = mapThreeStencilOp(valText) ?? `'keep'`;
      } else if (key === 'linewidth') {
        pushProp('lineWidth', valText);
      } else if (THREE_TEXTURE_PROP_MAP.has(key)) {
        pushProp(THREE_TEXTURE_PROP_MAP.get(key), valText);
      } else if (
        key === 'name' || key === 'id' || key === 'roughness' || key === 'opacity' ||
        key === 'clearcoat' || key === 'clearcoatRoughness' || key === 'ior' ||
        key === 'thickness' || key === 'dispersion' || key === 'emissiveIntensity' ||
        key === 'sheenRoughness' || key === 'iridescence' || key === 'iridescenceThicknessRange' ||
        key === 'specularFactor' || key === 'anisotropy' ||
        key === 'depthTest' || key === 'depthWrite' || key === 'colorWrite' ||
        key === 'polygonOffset' || key === 'polygonOffsetFactor' || key === 'polygonOffsetUnits' ||
        key === 'wireframe' || key === 'clipIntersection'
      ) {
        pushProp(key, valText);
      }
    }
  }

  if (customBlend.src || customBlend.dst || customBlend.eq || customBlend.srcA || customBlend.dstA || customBlend.eqA) {
    const colFields = [
      `srcFactor: ${customBlend.src ?? `'src-alpha'`}`,
      `dstFactor: ${customBlend.dst ?? `'one-minus-src-alpha'`}`,
      `operation: ${customBlend.eq ?? `'add'`}`,
    ];
    const alphaFields = [
      `srcFactor: ${customBlend.srcA ?? customBlend.src ?? `'one'`}`,
      `dstFactor: ${customBlend.dstA ?? customBlend.dst ?? `'one-minus-src-alpha'`}`,
      `operation: ${customBlend.eqA ?? customBlend.eq ?? `'add'`}`,
    ];
    pushProp('blend', `{ color: { ${colFields.join(', ')} }, alpha: { ${alphaFields.join(', ')} } }`);
  }

  if (hasStencil) {
    const sf = [];
    if (stencilParts.ref !== null) sf.push(`reference: ${stencilParts.ref}`);
    if (stencilParts.readMask !== null) sf.push(`readMask: ${stencilParts.readMask}`);
    if (stencilParts.writeMask !== null) sf.push(`writeMask: ${stencilParts.writeMask}`);
    else if (stencilParts.write === 'false') sf.push(`writeMask: 0`);
    else if (stencilParts.write === 'true') sf.push(`writeMask: 0xff`);
    if (stencilParts.compare !== null) sf.push(`compare: ${stencilParts.compare}`);
    if (stencilParts.failOp !== null) sf.push(`failOp: ${stencilParts.failOp}`);
    if (stencilParts.depthFailOp !== null) sf.push(`depthFailOp: ${stencilParts.depthFailOp}`);
    if (stencilParts.passOp !== null) sf.push(`passOp: ${stencilParts.passOp}`);
    pushProp('stencil', `{ ${sf.join(', ')} }`);
  }

  if (ctor === 'ShadowMaterial') {
    pushProp('shadowCatcher', 'true');
  } else if (ctor === 'MeshBasicMaterial' || ctor === 'LineBasicMaterial') {
    pushProp('unlit', 'true');
  } else if (ctor === 'MeshLambertMaterial') {
    pushProp('roughness', '0.9');
    pushProp('metallic', '0');
  }

  if (hasTransmission && !seenKeys.has('layer')) {
    pushProp('layer', `'glass'`);
  } else if (isTransparent && !hasAlphaTest && !hasTransmission && ctor !== 'ShadowMaterial' && !seenKeys.has('layer')) {
    pushProp('alphaMode', `'BLEND'`);
  }

  return `{ ${props.join(', ')} }`;
}

function unwrapBufferAttrArg(ts, sourceFile, checker, bindings, argNode) {
  if (!argNode) return null;
  if (ts.isNewExpression(argNode)) {
    const ctor = resolveThreeCtorName(argNode.expression, ts, checker, bindings);
    if (ctor && (ctor === 'BufferAttribute' || ctor === 'Float32BufferAttribute' || ctor === 'Uint32BufferAttribute' || ctor === 'Uint16BufferAttribute')) {
      return argNode.arguments?.[0]?.getText(sourceFile) ?? argNode.getText(sourceFile);
    }
  }
  return argNode.getText(sourceFile);
}

function mapThreeTexFormat(formatText = '', typeText = '', dataExprText = '') {
  const f = String(formatText || '');
  const t = String(typeText || '');
  const d = String(dataExprText || '');
  if (/HalfFloatType/.test(t)) {
    if (/RGFormat/.test(f)) return 'rg16float';
    if (/RedFormat/.test(f)) return 'r16float';
    return 'rgba16float';
  }
  if (/FloatType/.test(t)) {
    if (/RedFormat/.test(f)) return 'r32float';
    if (/RGFormat/.test(f)) return 'rg32float';
    if (/RGBAFormat/.test(f)) return 'rgba32float';
    return 'rgba16float';
  }
  if (/RedFormat/.test(f)) return 'r8unorm';
  if (/RGFormat/.test(f)) return 'rg8unorm';
  if (!f && !t) {
    if (/\bUint16Array\b/.test(d)) return 'rgba16float';
    if (/\bFloat32Array\b/.test(d)) return 'rgba32float';
  }
  return 'rgba8unorm';
}

function makeRtWorkId(relFile, line) {
  const slug = String(relFile || 'file')
    .replace(/^.*\//, '')
    .replace(/\.[^.]+$/, '')
    .replace(/[^A-Za-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .toUpperCase()
    .slice(0, 18) || 'FILE';
  return `MIG-RT-${slug}-L${line}`;
}

function lowerDepthTextureExpr(node, ctx, bindings, localTypes) {
  const { ts, sourceFile } = ctx;
  const args = node.arguments ?? [];
  const w = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes) : '1';
  const h = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes) : '1';
  return `{ width: ${w}, height: ${h}, format: 'depth32float', dimension: '2d' }`;
}

function lowerRenderTargetExpr(node, ctor, ctx, bindings, localTypes) {
  const { ts, checker, sourceFile } = ctx;
  const args = node.arguments ?? [];
  const isCube = ctor === 'WebGLCubeRenderTarget' || ctor === 'CubeRenderTarget';
  const w = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes) : '256';
  const h = isCube ? w : (args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes) : '256');
  const optsNode = isCube ? args[1] : args[2];

  let formatText = '';
  let typeText = '';
  let mipmaps = 'true';
  let samples = null;
  let depthTexExpr = null;

  if (optsNode && ts.isObjectLiteralExpression(optsNode)) {
    for (const p of optsNode.properties) {
      if (!ts.isPropertyAssignment(p) && !ts.isShorthandPropertyAssignment(p)) continue;
      const key = ts.isIdentifier(p.name) || ts.isStringLiteral(p.name) ? p.name.text : null;
      if (!key) continue;
      const val = ts.isPropertyAssignment(p) ? p.initializer : p.name;
      const txt = val.getText(sourceFile);
      if (key === 'format') formatText = txt;
      else if (key === 'type') typeText = txt;
      else if (key === 'generateMipmaps') mipmaps = txt;
      else if (key === 'samples') samples = txt;
      else if (key === 'depthTexture') {
        if (ts.isNewExpression(val) && resolveThreeCtorName(val.expression, ts, checker, bindings) === 'DepthTexture') {
          depthTexExpr = lowerDepthTextureExpr(val, ctx, bindings, localTypes);
        } else {
          depthTexExpr = lowerMathSubExpr(val, ctx, bindings, localTypes);
        }
      }
    }
  }

  const gpuFmt = mapThreeTexFormat(formatText, typeText);
  const fields = [
    `width: ${w}`,
    `height: ${h}`,
    `format: '${gpuFmt}'`,
    `mipmaps: ${mipmaps}`,
    `gpuTexture: true`,
  ];
  if (isCube) fields.push(`dimension: 'cube'`);
  if (samples) fields.push(`samples: ${samples}`);
  if (depthTexExpr) fields.push(`depthTexture: ${depthTexExpr}`);

  const lc = sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile));
  const line = lc.line + 1;
  const relFile = ctx.relFile ?? sourceFile.fileName.replaceAll('\\', '/');
  const workId = makeRtWorkId(relFile, line);
  const marker = formatBlockingMarker(workId);

  if (Array.isArray(ctx.workItems)) {
    ctx.workItems.push(createWorkItem({
      id: workId,
      category: 'custom_postfx_pass',
      files: [relFile],
      legacyConstructs: [`new ${ctor}(${w}, ${h})`],
      targetGelatinApi: ['@gelatin/engine/viewer#renderToTexture', '@gelatin/engine/gpu#addComputePass'],
      invariants: ['zero_copy_gpu_texture', 'webgpu_baseline_format'],
      blockingGate0Marker: marker,
      notes: `Imperative ${ctor} converted to descriptor; wire into viewer.renderToTexture() or native frame-graph stage pass.`,
    }));
  }

  return `/* ${marker} */ { ${fields.join(', ')} }`;
}

/** Collect all identifier names referenced inside an AST subtree. */
function collectReferencedIdentifiers(ts, node, out = new Set()) {
  if (!node) return out;
  if (ts.isIdentifier(node)) {
    const p = node.parent;
    // Skip property names on `obj.prop` (except computed `obj[prop]`) and declaration names
    if (p && ts.isPropertyAccessExpression(p) && p.name === node) return out;
    out.add(node.text);
    return out;
  }
  ts.forEachChild(node, (ch) => { collectReferencedIdentifiers(ts, ch, out); });
  return out;
}

function buildShapeHelperExpr(ptsExpr) {
  return `{ points: ${ptsExpr}, holes: [], moveTo(x, y) { this.points.push([x, y]); return this; }, lineTo(x, y) { this.points.push([x, y]); return this; }, absarc(ax, ay, r, s, e) { for (let i = 0; i <= 16; i++) { const a = s + (e - s) * (i / 16); this.points.push([ax + Math.cos(a) * r, ay + Math.sin(a) * r]); } return this; }, quadraticCurveTo(cx, cy, x, y) { const p = this.points.at(-1) ?? [0, 0]; for (let i = 1; i <= 8; i++) { const t = i / 8, m = 1 - t; this.points.push([m * m * p[0] + 2 * m * t * cx + t * t * x, m * m * p[1] + 2 * m * t * cy + t * t * y]); } return this; }, bezierCurveTo(c1x, c1y, c2x, c2y, x, y) { const p = this.points.at(-1) ?? [0, 0]; for (let i = 1; i <= 12; i++) { const t = i / 12, m = 1 - t; this.points.push([m * m * m * p[0] + 3 * m * m * t * c1x + 3 * m * t * t * c2x + t * t * t * x, m * m * m * p[1] + 3 * m * m * t * c1y + 3 * m * t * t * c2y + t * t * t * y]); } return this; }, closePath() { return this; }, getPoints() { return this.points; } }`;
}

function buildCatmullRomHelperExpr(ptsExpr, closedExpr) {
  return `{ points: ${ptsExpr}, closed: ${closedExpr}, getPoints(divisions = 32) { const pts = this.points; if (!pts || pts.length < 2) return pts ? pts.slice() : []; const out = []; const n = this.closed ? pts.length : pts.length - 1; for (let i = 0; i <= divisions; i++) { const u = (i / divisions) * n; const seg = Math.min(Math.floor(u), n - 1); const t = u - seg; const at = (k) => pts[this.closed ? ((k % pts.length) + pts.length) % pts.length : Math.max(0, Math.min(pts.length - 1, k))]; const p0 = at(seg - 1), p1 = at(seg), p2 = at(seg + 1), p3 = at(seg + 2); const t2 = t * t, t3 = t2 * t; out.push([0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3), 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3), 0.5 * ((2 * p1[2]) + (-p0[2] + p2[2]) * t + (2 * p0[2] - 5 * p1[2] + 4 * p2[2] - p3[2]) * t2 + (-p0[2] + 3 * p1[2] - 3 * p2[2] + p3[2]) * t3)]); } return out; } }`;
}

function buildTriangulateShapeExpr(contourExpr, holesExpr) {
  return `((_c, _h) => { const pts = _c.map((p) => Array.isArray(p) ? p : [p.x, p.y]); const idx = pts.map((_, i) => i); const area = pts.reduce((s, p, i) => { const q = pts[(i + 1) % pts.length]; return s + (p[0] * q[1] - q[0] * p[1]); }, 0); if (area < 0) idx.reverse(); const tris = []; let guard = idx.length * idx.length + 4; while (idx.length > 3 && guard-- > 0) { let ear = -1; for (let i = 0; i < idx.length; i++) { const a = pts[idx[(i - 1 + idx.length) % idx.length]], b = pts[idx[i]], c = pts[idx[(i + 1) % idx.length]]; if ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 0) continue; let inside = false; for (let j = 0; j < idx.length; j++) { if (j === i || j === (i - 1 + idx.length) % idx.length || j === (i + 1) % idx.length) continue; const p = pts[idx[j]]; const c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]); const c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]); const c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]); if (c1 >= 0 && c2 >= 0 && c3 >= 0) { inside = true; break; } } if (!inside) { ear = i; break; } } if (ear < 0) ear = 0; tris.push([idx[(ear - 1 + idx.length) % idx.length], idx[ear], idx[(ear + 1) % idx.length]]); idx.splice(ear, 1); } if (idx.length === 3) tris.push([idx[0], idx[1], idx[2]]); void _h; return tris; })(${contourExpr}, ${holesExpr})`;
}

/**
 * Tier-1 Geometry, Material, Light, HDRI, GLTF/Animation & Raycaster AST Lowerer.
 */
export function lowerGeomMat(ctx) {
  const { sourceFile, ts, checker } = ctx;
  const bindings = getThreeBindingInfo(sourceFile, ts);
  const duckTypedParams = getDuckTypedParamsForFile(ctx);
  const localTypes = collectLocalThreeTypes(sourceFile, ts, checker, bindings, duckTypedParams);
  const stats = {
    geometriesLowered: 0,
    bufferGeomsCollapsed: 0,
    materialsLowered: 0,
    lightsLowered: 0,
    hdriLowered: 0,
    gltfLowered: 0,
    raycastersLowered: 0,
    meshesLowered: 0,
    texturesLowered: 0,
    renderTargetsLowered: 0,
  };

  const enclosingScopeOf = (node) => {
    let cur = node?.parent;
    while (cur) {
      if (ts.isBlock(cur) || ts.isSourceFile(cur) || ts.isModuleBlock(cur)) return cur;
      cur = cur.parent;
    }
    return sourceFile;
  };
  const enclosingVarStmtOf = (varDecl) => {
    const stmt = varDecl?.parent?.parent;
    return stmt && ts.isVariableStatement(stmt) ? stmt : null;
  };

  // Pre-pass 1: Collect scoped `const g = new THREE.BufferGeometry()` + `g.setAttribute(...)` / `g.setIndex(...)`
  // statements, BufferAttribute locals, Mesh transforms, Lights, Loaders, and `.parameters` accesses!
  const bufGeomByScope = new Map(); // scopeNode -> Map<varName, info>
  const allBufGeomBuilders = [];
  const scopeDeclPos = new Map();   // scopeNode -> Map<identName, declStartPos>
  const lightVarNodes = new Map();  // varName -> { ctor, newNode, posExpr, isEnvLight, removeStmts: [] }
  const meshVarNodes = new Map();   // varName -> { newNode, posExpr, rotArgs, scaleExpr, removeStmts: [] }
  const raycasterInfo = new Map();  // varName -> { mode: 'screen'|'world', argsText, setStmt }
  const bufferAttrVars = new Map(); // varName -> { itemSize, field, geomExpr, meshRef, mutated, dynamicUsage, updateRange }
  const geomToMeshId = new Map();   // geomVarName -> meshVarName
  const dynamicAttrUpdates = new Map(); // stmtNode -> { targetRef, field, attrExpr, itemSize, updateRange, recomputeNormals }
  const dataTexVars = new Set();
  const dataTexMeta = new Map();    // varName -> { newNode, formatText, typeText }
  const gltfLoaderVars = new Set();
  const rgbeLoaderVars = new Set();
  const imageLoaderVars = new Set();
  const pmremVars = new Set();
  const dracoBoilerplateStmts = new Set();
  let fileReadsGeomParams = false;
  let fileHasViewer = false;
  let defaultViewerVar = 'viewer';
  const candidateAttrNeedsUpdates = []; // { stmt, attrVar, field, attrExpr, geomExpr, meshRef, itemSize }
  const standaloneRenderOrderStmts = []; // { stmt, objName, expr }
  const standaloneLayerCallNodes = [];   // { node, objName, method, argExpr }
  const standaloneLightCookieStmts = []; // { stmt, lightName, prop, rhsExpr }

  const findScopedBufGeom = (node, varName) => {
    let cur = enclosingScopeOf(node);
    while (cur) {
      const m = bufGeomByScope.get(cur);
      if (m && m.has(varName)) return m.get(varName);
      cur = cur.parent ? enclosingScopeOf(cur) : null;
      if (cur === sourceFile && bufGeomByScope.has(sourceFile)) {
        const hit = bufGeomByScope.get(sourceFile).get(varName);
        if (hit) return hit;
        break;
      }
    }
    return null;
  };

  const recordScopeDecl = (scope, name, pos) => {
    let m = scopeDeclPos.get(scope);
    if (!m) {
      m = new Map();
      scopeDeclPos.set(scope, m);
    }
    if (!m.has(name)) m.set(name, pos);
  };

  const preScan = (node) => {
    if (ts.isPropertyAccessExpression(node) && node.name.text === 'parameters') {
      fileReadsGeomParams = true;
    }

    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name)) {
      const scope = enclosingScopeOf(node);
      const vName = node.name.text;
      recordScopeDecl(scope, vName, node.getStart(sourceFile));

      if (node.initializer && ts.isNewExpression(node.initializer)) {
        const ctor = resolveThreeCtorName(node.initializer.expression, ts, checker, bindings);
        if (ctor === 'BufferGeometry') {
          const varStmt = enclosingVarStmtOf(node);
          const entry = {
            varName: vName,
            varDecl: node,
            varStmt,
            scope,
            declPos: varStmt ? varStmt.getStart(sourceFile) : node.getStart(sourceFile),
            newNode: node.initializer,
            fields: new Map(),
            groups: [],
            fieldArgNodes: [],
            removeStmts: [],
            lastBuilderStmt: null,
          };
          let sm = bufGeomByScope.get(scope);
          if (!sm) { sm = new Map(); bufGeomByScope.set(scope, sm); }
          sm.set(vName, entry);
          allBufGeomBuilders.push(entry);
        } else if (ctor && BUFFER_ATTR_CTORS.has(ctor)) {
          const szNode = node.initializer.arguments?.[1];
          const sz = szNode && ts.isNumericLiteral(szNode) ? Number(szNode.text) : 3;
          bufferAttrVars.set(vName, { itemSize: sz > 0 ? sz : 3, field: 'positions', geomExpr: null, meshRef: null, mutated: false, dynamicUsage: false, updateRange: null });
        } else if (ctor === 'Mesh') {
          const gArg = node.initializer.arguments?.[0];
          if (gArg && ts.isIdentifier(gArg)) geomToMeshId.set(gArg.text, vName);
          meshVarNodes.set(vName, {
            newNode: node.initializer,
            posExpr: null,
            rotArgs: null, // [rxNode, ryNode, rzNode]
            rotAxisMap: { x: null, y: null, z: null },
            scaleExpr: null,
            renderOrderExpr: null,
            layerMaskExpr: null,
            sceneAddPos: Infinity,
            postAddRenderOrderStmts: [],
            postAddLayerCalls: [],
            removeStmts: [],
          });
        } else if (ctor === 'WebGLRenderer' || ctor === 'WebGPURenderer') {
          fileHasViewer = true;
          defaultViewerVar = vName;
        } else if (ctor === 'DirectionalLight' || ctor === 'HemisphereLight' || ctor === 'AmbientLight' || ctor === 'PointLight' || ctor === 'SpotLight' || ctor === 'RectAreaLight') {
          const isEnvLight = ctor === 'DirectionalLight' || ctor === 'HemisphereLight' || ctor === 'AmbientLight';
          lightVarNodes.set(vName, {
            ctor,
            newNode: node.initializer,
            posExpr: null,
            isEnvLight,
            cookieExpr: null,
            cookieIntensityExpr: null,
            iesExpr: null,
            layerMaskExpr: null,
            shadowAutoUpdate: null,
            shadowNormalBias: null,
            shadowBounds: { left: null, right: null, bottom: null, top: null, near: null, far: null },
            removeStmts: [],
          });
        } else if (ctor === 'GLTFLoader') {
          gltfLoaderVars.add(vName);
        } else if (ctor === 'RGBELoader' || ctor === 'EXRLoader') {
          rgbeLoaderVars.add(vName);
        } else if (ctor === 'ImageLoader') {
          imageLoaderVars.add(vName);
        } else if (ctor === 'PMREMGenerator') {
          pmremVars.add(vName);
          if (ts.isVariableStatement(node.parent?.parent)) dracoBoilerplateStmts.add(node.parent.parent);
        } else if (ctor === 'DRACOLoader') {
          if (ts.isVariableStatement(node.parent?.parent)) dracoBoilerplateStmts.add(node.parent.parent);
        } else if (ctor === 'DataTexture' || ctor === 'Data3DTexture' || ctor === 'DataArrayTexture') {
          dataTexVars.add(vName);
          dataTexMeta.set(vName, { newNode: node.initializer, formatText: '', typeText: '' });
        } else if (ctor === 'Raycaster') {
          raycasterInfo.set(vName, { declStmt: ts.isVariableStatement(node.parent?.parent) ? node.parent.parent : null, mode: null, args: [], setStmt: null });
        }
      } else if (node.initializer) {
        // Track `const pos = geom.attributes.position` or `const pos = geom.getAttribute('position')`
        if (
          ts.isPropertyAccessExpression(node.initializer) &&
          ts.isPropertyAccessExpression(node.initializer.expression) &&
          node.initializer.expression.name.text === 'attributes' &&
          BUFFER_ATTR_FIELD_MAP.has(node.initializer.name.text)
        ) {
          const attrName = node.initializer.name.text;
          const geomNode = node.initializer.expression.expression;
          const geomExpr = geomNode.getText(sourceFile);
          const meshRef = (ts.isPropertyAccessExpression(geomNode) && geomNode.name.text === 'geometry')
            ? geomNode.expression.getText(sourceFile)
            : null;
          bufferAttrVars.set(vName, {
            itemSize: BUFFER_ATTR_DEFAULT_ITEM_SIZE.get(attrName) ?? 3,
            field: BUFFER_ATTR_FIELD_MAP.get(attrName),
            geomExpr,
            meshRef,
            mutated: false,
            dynamicUsage: false,
            updateRange: null,
          });
        } else if (
          ts.isCallExpression(node.initializer) &&
          ts.isPropertyAccessExpression(node.initializer.expression) &&
          node.initializer.expression.name.text === 'getAttribute' &&
          node.initializer.arguments?.[0] &&
          ts.isStringLiteral(node.initializer.arguments[0])
        ) {
          const attrName = node.initializer.arguments[0].text;
          const geomNode = node.initializer.expression.expression;
          const geomExpr = geomNode.getText(sourceFile);
          const meshRef = (ts.isPropertyAccessExpression(geomNode) && geomNode.name.text === 'geometry')
            ? geomNode.expression.getText(sourceFile)
            : null;
          bufferAttrVars.set(vName, {
            itemSize: BUFFER_ATTR_DEFAULT_ITEM_SIZE.get(attrName) ?? 3,
            field: BUFFER_ATTR_FIELD_MAP.get(attrName) ?? 'positions',
            geomExpr,
            meshRef,
            mutated: false,
            dynamicUsage: false,
            updateRange: null,
          });
        }
      }
    }

    if (ts.isParameter(node) && ts.isIdentifier(node.name) && (node.name.text === 'viewer' || node.name.text === 'renderer')) {
      fileHasViewer = true;
    }

    if (ts.isExpressionStatement(node) && ts.isCallExpression(node.expression) && ts.isPropertyAccessExpression(node.expression.expression)) {
      const recv = node.expression.expression.expression;
      const method = node.expression.expression.name.text;
      const args = node.expression.arguments ?? [];

      // BufferGeometry.setAttribute / setIndex / computeVertexNormals (scoped!)
      if (ts.isIdentifier(recv)) {
        if (method === 'setAttribute' && args.length >= 2 && ts.isStringLiteral(args[0]) && ts.isIdentifier(args[1]) && bufferAttrVars.has(args[1].text)) {
          const ai = bufferAttrVars.get(args[1].text);
          const f = BUFFER_ATTR_FIELD_MAP.get(args[0].text);
          if (f) ai.field = f;
          ai.geomExpr = recv.text;
        }
        if (bufferAttrVars.has(recv.text)) {
          const ai = bufferAttrVars.get(recv.text);
          if (method === 'setUsage') {
            if (/DynamicDrawUsage|StreamDrawUsage/.test(args[0]?.getText(sourceFile) ?? '')) ai.dynamicUsage = true;
            dracoBoilerplateStmts.add(node);
          } else if (method === 'addUpdateRange' && args.length >= 2) {
            ai.updateRange = { startExpr: args[0].getText(sourceFile), countExpr: args[1].getText(sourceFile) };
            ai.mutated = true;
            dracoBoilerplateStmts.add(node);
          } else if (method === 'clearUpdateRanges') {
            dracoBoilerplateStmts.add(node);
          } else if (/^set(?:X|Y|Z|XY|XYZ|XYZW)?$/.test(method)) {
            ai.mutated = true;
          }
        }
        const b = findScopedBufGeom(node, recv.text);
        if (b && enclosingScopeOf(node) === b.scope) {
          if (method === 'setAttribute' && args.length >= 2 && ts.isStringLiteral(args[0])) {
            const field = BUFFER_ATTR_FIELD_MAP.get(args[0].text);
            if (field) {
              b.fields.set(field, unwrapBufferAttrArg(ts, sourceFile, checker, bindings, args[1]));
              b.fieldArgNodes.push(args[1]);
              b.removeStmts.push(node);
              b.lastBuilderStmt = node;
            }
          } else if (method === 'setIndex' && args.length >= 1) {
            b.fields.set('indices', unwrapBufferAttrArg(ts, sourceFile, checker, bindings, args[0]));
            b.fieldArgNodes.push(args[0]);
            b.removeStmts.push(node);
            b.lastBuilderStmt = node;
          } else if (method === 'addGroup' && args.length >= 2) {
            const startE = args[0].getText(sourceFile);
            const countE = args[1].getText(sourceFile);
            const matIdxE = args[2] ? args[2].getText(sourceFile) : '0';
            b.groups.push({ start: startE, count: countE, materialIndex: matIdxE });
            b.fieldArgNodes.push(args[0], args[1]);
            if (args[2]) b.fieldArgNodes.push(args[2]);
            b.removeStmts.push(node);
            b.lastBuilderStmt = node;
          } else if (method === 'computeVertexNormals' || method === 'computeBoundingSphere' || method === 'computeBoundingBox') {
            b.removeStmts.push(node);
            if (b.fields.size > 0) b.lastBuilderStmt = node;
          }
        }
      }

      // Light position (`light.position.set(x, y, z)`) and shadow camera setup (`sun.shadow.camera.updateProjectionMatrix()`, `sun.shadow.mapSize.set(...)`)
      if (ts.isPropertyAccessExpression(recv) && recv.name.text === 'position' && ts.isIdentifier(recv.expression) && lightVarNodes.has(recv.expression.text) && method === 'set' && args.length >= 3) {
        const info = lightVarNodes.get(recv.expression.text);
        info.posExpr = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        info.removeStmts.push(node);
      }
      if (
        ts.isPropertyAccessExpression(recv) &&
        recv.name.text === 'camera' &&
        ts.isPropertyAccessExpression(recv.expression) &&
        recv.expression.name.text === 'shadow' &&
        ts.isIdentifier(recv.expression.expression) &&
        lightVarNodes.has(recv.expression.expression.text) &&
        method === 'updateProjectionMatrix'
      ) {
        lightVarNodes.get(recv.expression.expression.text).removeStmts.push(node);
      }
      if (
        ts.isPropertyAccessExpression(recv) &&
        recv.name.text === 'mapSize' &&
        ts.isPropertyAccessExpression(recv.expression) &&
        recv.expression.name.text === 'shadow' &&
        ts.isIdentifier(recv.expression.expression) &&
        lightVarNodes.has(recv.expression.expression.text) &&
        method === 'set'
      ) {
        lightVarNodes.get(recv.expression.expression.text).removeStmts.push(node);
      }
      // `Object.assign(sun.shadow.camera, { left, right, top, bottom, near, far })`
      if (
        ts.isIdentifier(recv) && recv.text === 'Object' && method === 'assign' && args.length >= 2 &&
        ts.isPropertyAccessExpression(args[0]) && args[0].name.text === 'camera' &&
        ts.isPropertyAccessExpression(args[0].expression) && args[0].expression.name.text === 'shadow' &&
        ts.isIdentifier(args[0].expression.expression) && lightVarNodes.has(args[0].expression.expression.text) &&
        ts.isObjectLiteralExpression(args[1])
      ) {
        const info = lightVarNodes.get(args[0].expression.expression.text);
        let matchedAny = false;
        for (const p of args[1].properties) {
          if (!ts.isPropertyAssignment(p) && !ts.isShorthandPropertyAssignment(p)) continue;
          const k = ts.isIdentifier(p.name) || ts.isStringLiteral(p.name) ? p.name.text : null;
          if (k && Object.prototype.hasOwnProperty.call(info.shadowBounds, k)) {
            info.shadowBounds[k] = ts.isPropertyAssignment(p) ? p.initializer.getText(sourceFile) : p.name.text;
            matchedAny = true;
          }
        }
        if (matchedAny) info.removeStmts.push(node);
      }

      // Track `scene.add(meshVar)` source position so pre-add vs post-add `renderOrder` / `layers` split cleanly
      if (method === 'add' && args.length === 1 && ts.isIdentifier(args[0]) && meshVarNodes.has(args[0].text)) {
        const mInfo = meshVarNodes.get(args[0].text);
        const addPos = node.getStart(sourceFile);
        if (addPos < mInfo.sceneAddPos) mInfo.sceneAddPos = addPos;
      }

      // Mesh / Light / Object3D `.layers.{set,enable,disable,toggle,enableAll,disableAll}`
      if (
        ts.isPropertyAccessExpression(recv) &&
        recv.name.text === 'layers' &&
        (method === 'set' || method === 'enable' || method === 'disable' || method === 'toggle' || method === 'enableAll' || method === 'disableAll')
      ) {
        const ownerNode = recv.expression;
        const ownerName = ts.isIdentifier(ownerNode) ? ownerNode.text : ownerNode.getText(sourceFile);
        const chArg = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '0';
        const computeLayerMask = (prevExpr) => {
          if (method === 'set') return `((1 << (${chArg})) >>> 0)`;
          if (method === 'enable') return `(((${prevExpr ?? '1'}) | (1 << (${chArg}))) >>> 0)`;
          if (method === 'disable') return `(((${prevExpr ?? '1'}) & ~(1 << (${chArg}))) >>> 0)`;
          if (method === 'toggle') return `(((${prevExpr ?? '1'}) ^ (1 << (${chArg}))) >>> 0)`;
          if (method === 'enableAll') return `0xffffffff`;
          if (method === 'disableAll') return `0`;
          return null;
        };
        if (ts.isIdentifier(ownerNode) && meshVarNodes.has(ownerName)) {
          const mInfo = meshVarNodes.get(ownerName);
          if (node.getStart(sourceFile) < mInfo.sceneAddPos) {
            mInfo.layerMaskExpr = computeLayerMask(mInfo.layerMaskExpr);
            mInfo.removeStmts.push(node);
          } else {
            mInfo.postAddLayerCalls.push({ stmt: node, ownerName, method, argExpr: chArg });
          }
        } else if (ts.isIdentifier(ownerNode) && lightVarNodes.has(ownerName)) {
          const lInfo = lightVarNodes.get(ownerName);
          lInfo.layerMaskExpr = computeLayerMask(lInfo.layerMaskExpr);
          lInfo.removeStmts.push(node);
        } else {
          const ownerType = resolveExprThreeType(ownerNode, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
          const isCam = ownerType === 'Camera' || ownerType === 'PerspectiveCamera' || ownerType === 'OrthographicCamera' || /^cam(?:era)?$/i.test(ownerName);
          if (!isCam && ownerType !== 'Layers') {
            standaloneLayerCallNodes.push({ stmt: node, ownerName, method, argExpr: chArg });
          }
        }
      }

      // Mesh transform (`mesh.position.set`, `mesh.rotation.set`, `mesh.scale.set`)
      if (ts.isPropertyAccessExpression(recv) && ts.isIdentifier(recv.expression) && meshVarNodes.has(recv.expression.text) && method === 'set' && args.length >= 3) {
        const info = meshVarNodes.get(recv.expression.text);
        const triple = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        if (recv.name.text === 'position') { info.posExpr = triple; info.removeStmts.push(node); }
        else if (recv.name.text === 'rotation') { info.rotArgs = [args[0], args[1], args[2]]; info.removeStmts.push(node); }
        else if (recv.name.text === 'scale') { info.scaleExpr = triple; info.removeStmts.push(node); }
      }

      // DRACOLoader / GLTFLoader boilerplate (`draco.setDecoderPath(...)`, `loader.setDRACOLoader(...)`, `loader.setMeshoptDecoder(...)`)
      if (method === 'setDecoderPath' || method === 'setDRACOLoader' || method === 'setMeshoptDecoder' || method === 'setKTX2Loader') {
        dracoBoilerplateStmts.add(node);
      }
      if (ts.isIdentifier(recv) && pmremVars.has(recv.text) && (method === 'compileEquirectangularShader' || method === 'dispose')) {
        dracoBoilerplateStmts.add(node);
      }

      // Raycaster setup (`raycaster.setFromCamera(ndc, camera)` or `raycaster.set(origin, dir)`)
      if (ts.isIdentifier(recv) && raycasterInfo.has(recv.text)) {
        const rc = raycasterInfo.get(recv.text);
        if (method === 'setFromCamera' && args.length >= 2) {
          rc.mode = 'screen';
          rc.args = args.map((a) => a.getText(sourceFile));
          rc.setStmt = node;
        } else if (method === 'set' && args.length >= 2) {
          rc.mode = 'world';
          rc.args = [
            lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams),
            lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams),
          ];
          rc.setStmt = node;
        }
      }
    }

    // `mesh.rotation.{x,y,z} = val` and `dataTex.needsUpdate = true` / `attr.needsUpdate = true`
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left)
    ) {
      const lhs = node.expression.left;
      const rhs = node.expression.right;
      // Track direct `pos.array[i] = ...` mutation
      if (ts.isElementAccessExpression(lhs)) {
        const arrExpr = lhs.expression;
        if (ts.isPropertyAccessExpression(arrExpr) && arrExpr.name.text === 'array' && ts.isIdentifier(arrExpr.expression) && bufferAttrVars.has(arrExpr.expression.text)) {
          bufferAttrVars.get(arrExpr.expression.text).mutated = true;
        }
      }
      // Track `dataTex.format = ...` / `dataTex.type = ...` so Data3DTexture/DataArrayTexture use the exact format
      if (ts.isIdentifier(lhs.expression) && dataTexMeta.has(lhs.expression.text)) {
        const meta = dataTexMeta.get(lhs.expression.text);
        if (lhs.name.text === 'format') { meta.formatText = rhs.getText(sourceFile); dracoBoilerplateStmts.add(node); }
        else if (lhs.name.text === 'type') { meta.typeText = rhs.getText(sourceFile); dracoBoilerplateStmts.add(node); }
      }
      if (lhs.name.text === 'needsUpdate' && ts.isIdentifier(lhs.expression) && dataTexVars.has(lhs.expression.text)) {
        dracoBoilerplateStmts.add(node);
      } else if (lhs.name.text === 'needsUpdate' && rhs.getText(sourceFile).trim() === 'true') {
        if (ts.isIdentifier(lhs.expression) && bufferAttrVars.has(lhs.expression.text)) {
          const ai = bufferAttrVars.get(lhs.expression.text);
          candidateAttrNeedsUpdates.push({ stmt: node, attrVar: lhs.expression.text, ai, attrExpr: lhs.expression.text });
        } else if (
          ts.isPropertyAccessExpression(lhs.expression) &&
          ts.isPropertyAccessExpression(lhs.expression.expression) &&
          lhs.expression.expression.name.text === 'attributes' &&
          BUFFER_ATTR_FIELD_MAP.has(lhs.expression.name.text)
        ) {
          const attrName = lhs.expression.name.text;
          const field = BUFFER_ATTR_FIELD_MAP.get(attrName);
          const geomNode = lhs.expression.expression.expression;
          const geomExpr = geomNode.getText(sourceFile);
          const meshRef = (ts.isPropertyAccessExpression(geomNode) && geomNode.name.text === 'geometry')
            ? geomNode.expression.getText(sourceFile)
            : null;
          candidateAttrNeedsUpdates.push({
            stmt: node,
            attrVar: null,
            ai: { itemSize: BUFFER_ATTR_DEFAULT_ITEM_SIZE.get(attrName) ?? 3, field, geomExpr, meshRef, mutated: true, dynamicUsage: Boolean(meshRef), updateRange: null },
            attrExpr: `${geomExpr}.${field}`,
          });
        }
      }
      if (
        (lhs.name.text === 'x' || lhs.name.text === 'y' || lhs.name.text === 'z') &&
        ts.isPropertyAccessExpression(lhs.expression) &&
        lhs.expression.name.text === 'rotation' &&
        ts.isIdentifier(lhs.expression.expression) &&
        meshVarNodes.has(lhs.expression.expression.text)
      ) {
        const info = meshVarNodes.get(lhs.expression.expression.text);
        info.rotAxisMap[lhs.name.text] = rhs;
        info.removeStmts.push(node);
      }
      // `mesh.renderOrder = N` (pre-add folded into `scene.add`; post-add or standalone -> `viewer.setRenderOrder(...)`)
      if (lhs.name.text === 'renderOrder') {
        const ownerNode = lhs.expression;
        const ownerName = ts.isIdentifier(ownerNode) ? ownerNode.text : ownerNode.getText(sourceFile);
        const rhsExpr = rhs.getText(sourceFile);
        if (ts.isIdentifier(ownerNode) && meshVarNodes.has(ownerName)) {
          const mInfo = meshVarNodes.get(ownerName);
          if (node.getStart(sourceFile) < mInfo.sceneAddPos) {
            mInfo.renderOrderExpr = rhsExpr;
            mInfo.removeStmts.push(node);
          } else {
            mInfo.postAddRenderOrderStmts.push({ stmt: node, objName: ownerName, expr: rhsExpr });
          }
        } else {
          standaloneRenderOrderStmts.push({ stmt: node, objName: ownerName, expr: rhsExpr });
        }
      }

      // Light cookies & IES profiles (`spot.map = tex`, `light.cookie = tex`, `light.cookieIntensity = ...`, `light.ies = prof`)
      if (
        (lhs.name.text === 'map' || lhs.name.text === 'cookie' || lhs.name.text === 'cookieIntensity' || lhs.name.text === 'ies') &&
        ts.isIdentifier(lhs.expression) &&
        lightVarNodes.has(lhs.expression.text)
      ) {
        const lInfo = lightVarNodes.get(lhs.expression.text);
        if (lhs.name.text === 'map' || lhs.name.text === 'cookie') {
          lInfo.cookieExpr = rhs.getText(sourceFile);
          lInfo.removeStmts.push(node);
        } else if (lhs.name.text === 'cookieIntensity') {
          lInfo.cookieIntensityExpr = rhs.getText(sourceFile);
          lInfo.removeStmts.push(node);
        } else if (lhs.name.text === 'ies') {
          lInfo.iesExpr = rhs.getText(sourceFile);
          lInfo.removeStmts.push(node);
        }
      } else if (lhs.name.text === 'map' && ts.isIdentifier(lhs.expression)) {
        const lType = resolveExprThreeType(lhs.expression, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
        if (lType === 'SpotLight' || lType === 'PointLight' || lType === 'DirectionalLight') {
          standaloneLightCookieStmts.push({ stmt: node, lightName: lhs.expression.text, prop: 'cookie', rhsExpr: rhs.getText(sourceFile) });
        }
      }

      // Static sun shadow configuration on DirectionalLight:
      // `sun.castShadow = true`, `sun.shadow.autoUpdate = false`, `sun.shadow.normalBias = ...`,
      // `sun.shadow.camera.{left,right,top,bottom,near,far} = ...`
      if (lhs.name.text === 'castShadow' && ts.isIdentifier(lhs.expression) && lightVarNodes.has(lhs.expression.text)) {
        lightVarNodes.get(lhs.expression.text).removeStmts.push(node);
      }
      if (
        (lhs.name.text === 'autoUpdate' || lhs.name.text === 'normalBias' || lhs.name.text === 'bias') &&
        ts.isPropertyAccessExpression(lhs.expression) &&
        lhs.expression.name.text === 'shadow' &&
        ts.isIdentifier(lhs.expression.expression) &&
        lightVarNodes.has(lhs.expression.expression.text)
      ) {
        const info = lightVarNodes.get(lhs.expression.expression.text);
        if (lhs.name.text === 'autoUpdate') info.shadowAutoUpdate = rhs.getText(sourceFile);
        else if (lhs.name.text === 'normalBias') info.shadowNormalBias = rhs.getText(sourceFile);
        info.removeStmts.push(node);
      }
      if (
        (lhs.name.text === 'left' || lhs.name.text === 'right' || lhs.name.text === 'top' || lhs.name.text === 'bottom' || lhs.name.text === 'near' || lhs.name.text === 'far') &&
        ts.isPropertyAccessExpression(lhs.expression) &&
        lhs.expression.name.text === 'camera' &&
        ts.isPropertyAccessExpression(lhs.expression.expression) &&
        lhs.expression.expression.name.text === 'shadow' &&
        ts.isIdentifier(lhs.expression.expression.expression) &&
        lightVarNodes.has(lhs.expression.expression.expression.text)
      ) {
        const info = lightVarNodes.get(lhs.expression.expression.expression.text);
        info.shadowBounds[lhs.name.text] = rhs.getText(sourceFile);
        info.removeStmts.push(node);
      }
    }

    ts.forEachChild(node, preScan);
  };
  preScan(sourceFile);

  // Resolve dynamic BufferAttribute `needsUpdate = true` -> `viewer.updateMeshVertices(...)`
  // vs static geometry utility boilerplate stripping (e.g. standalone `processMesh(g)` with no viewer/mesh/DynamicDrawUsage)
  for (const cand of candidateAttrNeedsUpdates) {
    const ai = cand.ai;
    const mappedMesh = ai.geomExpr && geomToMeshId.has(ai.geomExpr) ? geomToMeshId.get(ai.geomExpr) : null;
    const isDynamic = Boolean(ai.dynamicUsage || ai.updateRange || ai.meshRef || mappedMesh || fileHasViewer);
    if (!isDynamic || !(ai.mutated || ai.dynamicUsage || ai.updateRange)) {
      dracoBoilerplateStmts.add(cand.stmt);
      continue;
    }
    let recomputeNormals = false;
    const parent = cand.stmt.parent;
    if (parent && Array.isArray(parent.statements)) {
      const idx = parent.statements.indexOf(cand.stmt);
      const next = idx >= 0 ? parent.statements[idx + 1] : null;
      if (
        next &&
        ts.isExpressionStatement(next) &&
        ts.isCallExpression(next.expression) &&
        ts.isPropertyAccessExpression(next.expression.expression) &&
        next.expression.expression.name.text === 'computeVertexNormals'
      ) {
        const nextGeom = next.expression.expression.expression.getText(sourceFile);
        if (!ai.geomExpr || nextGeom === ai.geomExpr) {
          recomputeNormals = true;
          dracoBoilerplateStmts.add(next);
        }
      }
    }
    let targetRef = `'mesh'`;
    if (mappedMesh) targetRef = `'${mappedMesh}'`;
    else if (ai.meshRef) targetRef = meshVarNodes.has(ai.meshRef) ? `'${ai.meshRef}'` : `(${ai.meshRef}.mesh ?? ${ai.meshRef})`;
    else if (ai.geomExpr) targetRef = ai.geomExpr;

    dynamicAttrUpdates.set(cand.stmt, {
      targetRef,
      field: ai.field || 'positions',
      attrExpr: cand.attrExpr,
      itemSize: ai.itemSize || 3,
      updateRange: ai.updateRange,
      recomputeNormals,
    });
  }

  const preserveParams = fileReadsGeomParams || Boolean(ctx.symbolTable?.readsGeometryParameters) || Boolean(ctx.options?.preserveGeometryParameters);

  // Classify each BufferGeometry builder: inline collapse vs deferred collapse (TDZ-safe & loop-safe!)
  const deferredBufGeomDecls = new Map();   // varStmt -> { builder, hasInterveningRef }
  const deferredBufGeomAnchors = new Map(); // lastBuilderStmt -> { builder, hasInterveningRef }
  const removeStmtSet = new Set(dracoBoilerplateStmts);

  for (const b of allBufGeomBuilders) {
    if (b.fields.size === 0 && b.groups.length === 0) continue;

    // 1. Check if any identifier used in `setAttribute`/`setIndex` is declared AFTER `b.declPos` in same scope (TDZ!)
    const declMap = scopeDeclPos.get(b.scope);
    const refIds = new Set();
    for (const argNode of b.fieldArgNodes) collectReferencedIdentifiers(ts, argNode, refIds);
    let hasTdzOperand = false;
    if (declMap) {
      for (const id of refIds) {
        const pos = declMap.get(id);
        if (pos !== undefined && pos > b.declPos) {
          hasTdzOperand = true;
          break;
        }
      }
    }

    // 2. Check for any intervening non-removed statements between `b.varStmt` and `b.lastBuilderStmt` (e.g. `for` loop or helper!)
    const bRemoveSet = new Set(b.removeStmts);
    let hasInterveningStmt = false;
    let hasInterveningRef = false;
    const stmts = b.scope?.statements;
    if (stmts && b.varStmt && b.lastBuilderStmt) {
      const startIdx = stmts.indexOf(b.varStmt);
      const endIdx = stmts.indexOf(b.lastBuilderStmt);
      if (startIdx >= 0 && endIdx > startIdx) {
        for (let i = startIdx + 1; i < endIdx; i++) {
          const st = stmts[i];
          if (!bRemoveSet.has(st)) {
            hasInterveningStmt = true;
            const ids = collectReferencedIdentifiers(ts, st);
            if (ids.has(b.varName)) hasInterveningRef = true;
          }
        }
      }
    }

    const canDefer = Boolean(
      (hasTdzOperand || hasInterveningStmt) &&
      b.varStmt &&
      b.lastBuilderStmt &&
      b.varStmt.declarationList.declarations.length === 1,
    );

    if (canDefer) {
      b.deferred = true;
      deferredBufGeomDecls.set(b.varStmt, { builder: b, hasInterveningRef });
      deferredBufGeomAnchors.set(b.lastBuilderStmt, { builder: b, hasInterveningRef });
      for (const s of b.removeStmts) {
        if (s !== b.lastBuilderStmt) removeStmtSet.add(s);
      }
    } else {
      for (const s of b.removeStmts) removeStmtSet.add(s);
    }
  }

  for (const l of lightVarNodes.values()) {
    for (const s of l.removeStmts) removeStmtSet.add(s);
  }
  for (const m of meshVarNodes.values()) {
    for (const s of m.removeStmts) removeStmtSet.add(s);
  }
  for (const rc of raycasterInfo.values()) {
    if (rc.mode) {
      if (rc.declStmt) removeStmtSet.add(rc.declStmt);
      if (rc.setStmt) removeStmtSet.add(rc.setStmt);
    }
  }

  const getAttrItemSize = (expr) => {
    if (ts.isIdentifier(expr) && bufferAttrVars.has(expr.text)) {
      return bufferAttrVars.get(expr.text).itemSize;
    }
    const t = resolveExprThreeType(expr, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
    if (t && BUFFER_ATTR_CTORS.has(t)) return 3;
    return null;
  };

  const isGeomReceiver = (expr) => {
    const t = resolveExprThreeType(expr, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
    if (t && GEOM_THREE_TYPES.has(t)) return true;
    if (ts.isPropertyAccessExpression(expr) && expr.name.text === 'geometry') return true;
    return false;
  };

  const formatRawEntries = (b) => {
    const entries = [...b.fields.entries()].map(([k, v]) => `${k}: ${v}`);
    if (b.groups.length > 0) {
      const gList = b.groups.map((g) => `{ start: ${g.start}, count: ${g.count}, materialIndex: ${g.materialIndex} }`).join(', ');
      entries.push(`groups: [${gList}]`);
    }
    return entries.join(', ');
  };

  const renderOrderPatchMap = new Map();
  for (const s of standaloneRenderOrderStmts) renderOrderPatchMap.set(s.stmt, s);
  for (const m of meshVarNodes.values()) {
    for (const s of m.postAddRenderOrderStmts) renderOrderPatchMap.set(s.stmt, s);
  }
  const layerCallPatchMap = new Map();
  for (const s of standaloneLayerCallNodes) layerCallPatchMap.set(s.stmt, s);
  for (const m of meshVarNodes.values()) {
    for (const s of m.postAddLayerCalls) layerCallPatchMap.set(s.stmt, s);
  }
  const lightCookiePatchMap = new Map();
  for (const s of standaloneLightCookieStmts) lightCookiePatchMap.set(s.stmt, s);

  const visit = (node) => {
    // 0a. TDZ-safe deferred BufferGeometry declaration (`const g = new BufferGeometry()` -> `let g = null;`)
    if (deferredBufGeomDecls.has(node)) {
      const { builder: b, hasInterveningRef } = deferredBufGeomDecls.get(node);
      addImport(ctx, '@gelatin/engine', 'raw');
      const init = hasInterveningRef
        ? `let ${b.varName} = raw({ positions: new Float32Array(0) });`
        : `let ${b.varName} = null;`;
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), init, `BufferGeometry->deferDecl:${b.varName}`)) {
        return;
      }
    }

    // 0b. TDZ-safe deferred BufferGeometry anchor (`g.setIndex(index)` -> `g = raw({ positions, indices: index });`)
    if (deferredBufGeomAnchors.has(node)) {
      const { builder: b, hasInterveningRef } = deferredBufGeomAnchors.get(node);
      addImport(ctx, '@gelatin/engine', 'raw');
      const entries = formatRawEntries(b);
      const rep = hasInterveningRef
        ? `${b.varName} = raw({ ...${b.varName}, ${entries} });`
        : `${b.varName} = raw({ ${entries} });`;
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `BufferGeometry->rawAfterTdz:${b.varName}`)) {
        stats.bufferGeomsCollapsed++;
        return;
      }
    }

    if (renderOrderPatchMap.has(node)) {
      const ro = renderOrderPatchMap.get(node);
      const rep = `${defaultViewerVar}.setRenderOrder?.(${JSON.stringify(ro.objName)}, ${ro.expr});`;
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Object3D.renderOrder->setRenderOrder')) {
        stats.meshesLowered++;
        return;
      }
    }

    if (layerCallPatchMap.has(node)) {
      const lc = layerCallPatchMap.get(node);
      let maskExpr = `((1 << (${lc.argExpr})) >>> 0)`;
      if (lc.method === 'enable') maskExpr = `(((${lc.ownerName}.layerMask ?? 1) | (1 << (${lc.argExpr}))) >>> 0)`;
      else if (lc.method === 'disable') maskExpr = `(((${lc.ownerName}.layerMask ?? 1) & ~(1 << (${lc.argExpr}))) >>> 0)`;
      else if (lc.method === 'toggle') maskExpr = `(((${lc.ownerName}.layerMask ?? 1) ^ (1 << (${lc.argExpr}))) >>> 0)`;
      else if (lc.method === 'enableAll') maskExpr = `0xffffffff`;
      else if (lc.method === 'disableAll') maskExpr = `0`;
      const rep = `${defaultViewerVar}.setLayerMask?.(${JSON.stringify(lc.ownerName)}, ${maskExpr});`;
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `Object3D.layers.${lc.method}->setLayerMask`)) {
        stats.meshesLowered++;
        return;
      }
    }

    if (lightCookiePatchMap.has(node)) {
      const ck = lightCookiePatchMap.get(node);
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${ck.lightName}.cookie = ${ck.rhsExpr};`, 'SpotLight.map->cookie')) {
        stats.lightsLowered++;
        return;
      }
    }

    if (dynamicAttrUpdates.has(node)) {
      const u = dynamicAttrUpdates.get(node);
      const optParts = [];
      if (u.updateRange) {
        const sv = u.itemSize > 1 ? `Math.floor((${u.updateRange.startExpr}) / ${u.itemSize})` : u.updateRange.startExpr;
        const vc = u.itemSize > 1 ? `Math.floor((${u.updateRange.countExpr}) / ${u.itemSize})` : u.updateRange.countExpr;
        optParts.push(`startVertex: ${sv}`, `vertexCount: ${vc}`);
      }
      if (u.recomputeNormals) optParts.push(`recomputeNormals: true`);
      const optsArg = optParts.length > 0 ? `, { ${optParts.join(', ')} }` : '';
      const rep = `viewer.updateMeshVertices(${u.targetRef}, { ${u.field}: ${u.attrExpr} }${optsArg});`;
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'BufferAttribute.needsUpdate->updateMeshVertices')) {
        stats.geometriesLowered++;
        return;
      }
    }

    if (removeStmtSet.has(node)) {
      emitRemoveLine(ctx, node.getStart(sourceFile), node.getEnd(), 'remove-collapsed-setup');
      return;
    }

    // 0c. Static sun shadow invalidation & standalone shadowAutoUpdate lowering:
    // `light.shadow.needsUpdate = true` / `renderer.shadowMap.needsUpdate = true` -> `viewer.invalidateSunShadow()`
    // `renderer.shadowMap.autoUpdate = false` / standalone `light.shadow.autoUpdate = false` -> `viewer.setEnvironment({ shadowAutoUpdate: false })`
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left)
    ) {
      const lhs = node.expression.left;
      const rhsText = node.expression.right.getText(sourceFile).trim();
      if (
        lhs.name.text === 'needsUpdate' &&
        rhsText === 'true' &&
        ts.isPropertyAccessExpression(lhs.expression) &&
        (lhs.expression.name.text === 'shadow' || lhs.expression.name.text === 'shadowMap')
      ) {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), 'viewer.invalidateSunShadow();', 'staticShadow:needsUpdate->invalidateSunShadow')) {
          stats.lightsLowered++;
          return;
        }
      }
      if (
        lhs.name.text === 'autoUpdate' &&
        ts.isPropertyAccessExpression(lhs.expression) &&
        (lhs.expression.name.text === 'shadow' || lhs.expression.name.text === 'shadowMap')
      ) {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `viewer.setEnvironment({ shadowAutoUpdate: ${rhsText} });`, 'staticShadow:autoUpdate->setEnvironment')) {
          stats.lightsLowered++;
          return;
        }
      }
    }

    // 1. Loader, Scene.add, Raycaster, ShapeUtils, BufferGeometry & BufferAttribute method calls
    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
      const recv = node.expression.expression;
      const method = node.expression.name.text;
      const args = node.arguments ?? [];
      const recvName = ts.isIdentifier(recv) ? recv.text : null;
      const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);

      // `THREE.ShapeUtils.triangulateShape(contour, holes)` / `ShapeUtils.triangulateShape(...)`
      const isShapeUtils =
        (ts.isPropertyAccessExpression(recv) && ts.isIdentifier(recv.expression) && bindings.namespaces.has(recv.expression.text) && recv.name.text === 'ShapeUtils') ||
        (ts.isIdentifier(recv) && bindings.named.get(recv.text)?.importedName === 'ShapeUtils');
      if (isShapeUtils && method === 'triangulateShape' && args.length >= 1) {
        const contour = lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams);
        const holes = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes, duckTypedParams) : '[]';
        const rep = buildTriangulateShapeExpr(contour, holes);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ShapeUtils.triangulateShape')) {
          stats.geometriesLowered++;
          return;
        }
      }

      // `scene.add(meshVar)` -> `scene.add('meshVar', meshVar.mesh, meshVar.material, transform?)`
      // Respects Three.js default `'XYZ'` Euler order: single-axis keeps `rot: [...]`, multi-axis emits exact `'XYZ'` `quat:`!
      if (method === 'add' && args.length === 1 && ts.isIdentifier(args[0]) && (recvType === 'Scene' || localTypes.get(recvName) === 'Scene')) {
        const argName = args[0].text;
        const sceneExpr = recv.getText(sourceFile);
        if (meshVarNodes.has(argName)) {
          const m = meshVarNodes.get(argName);
          const xformParts = [];
          if (m.posExpr) xformParts.push(`pos: ${m.posExpr}`);
          const rotNodes = m.rotArgs ?? (
            (m.rotAxisMap.x || m.rotAxisMap.y || m.rotAxisMap.z)
              ? [m.rotAxisMap.x, m.rotAxisMap.y, m.rotAxisMap.z]
              : null
          );
          if (rotNodes) {
            const rxText = rotNodes[0] ? rotNodes[0].getText(sourceFile) : '0';
            const ryText = rotNodes[1] ? rotNodes[1].getText(sourceFile) : '0';
            const rzText = rotNodes[2] ? rotNodes[2].getText(sourceFile) : '0';
            const activeCount = rotNodes.filter((n) => n && !isZeroNumericLiteral(ts, n)).length;
            if (activeCount > 1) {
              xformParts.push(`quat: ${lowerEulerToQuatExpression(rxText, ryText, rzText, 'XYZ', ctx)}`);
            } else {
              xformParts.push(`rot: [${rxText}, ${ryText}, ${rzText}]`);
            }
          }
          if (m.scaleExpr) xformParts.push(`scale: ${m.scaleExpr}`);
          if (m.renderOrderExpr !== null && m.renderOrderExpr !== undefined) xformParts.push(`renderOrder: ${m.renderOrderExpr}`);
          if (m.layerMaskExpr !== null && m.layerMaskExpr !== undefined) xformParts.push(`layerMask: ${m.layerMaskExpr}`);
          const xformArg = xformParts.length ? `, { ${xformParts.join(', ')} }` : '';
          const rep = `${sceneExpr}.add('${argName}', ${argName}.mesh, ${argName}.material${xformArg})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `scene.add:${argName}`)) return;
        } else if (lightVarNodes.has(argName)) {
          const l = lightVarNodes.get(argName);
          const rep = l.isEnvLight
            ? `Object.assign(${sceneExpr}.environment, ${argName})`
            : l.ctor === 'RectAreaLight'
              ? `${sceneExpr}.addAreaLight(${argName})`
              : `${sceneExpr}.addLight(${argName})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `scene.addLight:${argName}`)) return;
        }
      }

      // Non-collapsed `BufferGeometry` methods (`g.getAttribute('position')`, `g.computeVertexNormals()`)
      if (isGeomReceiver(recv)) {
        const gText = recv.getText(sourceFile);
        if (method === 'getAttribute' && args[0] && ts.isStringLiteral(args[0]) && BUFFER_ATTR_FIELD_MAP.has(args[0].text)) {
          const field = BUFFER_ATTR_FIELD_MAP.get(args[0].text);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${gText}.${field}`, `BufferGeometry.getAttribute->${field}`)) {
            return;
          }
        }
        if (method === 'computeVertexNormals') {
          addImport(ctx, '@gelatin/engine', 'computeNormals');
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `computeNormals(${gText})`, 'BufferGeometry.computeVertexNormals')) {
            return;
          }
        }
        if (method === 'addGroup' && args.length >= 2) {
          const s = args[0].getText(sourceFile), c = args[1].getText(sourceFile), mi = args[2]?.getText(sourceFile) ?? '0';
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `(${gText}.groups ??= []).push({ start: ${s}, count: ${c}, materialIndex: ${mi} })`, 'BufferGeometry.addGroup->groups')) {
            stats.geometriesLowered++;
            return;
          }
        }
      }

      // `BufferAttribute` loops (`pos.getX/Y/Z/W(i)`, `pos.setX/Y/Z(i, v)`, `pos.setXY(i, x, y)`, `pos.setXYZ(i, x, y, z)`)
      const attrItemSize = getAttrItemSize(recv);
      if (attrItemSize !== null) {
        const aText = recv.getText(sourceFile);
        const sub = (n) => lowerMathSubExpr(n, ctx, bindings, localTypes, duckTypedParams);
        let rep = null;
        if (method === 'getX' && args[0]) rep = `${aText}[(${sub(args[0])}) * ${attrItemSize}]`;
        else if (method === 'getY' && args[0]) rep = `${aText}[(${sub(args[0])}) * ${attrItemSize} + 1]`;
        else if (method === 'getZ' && args[0]) rep = `${aText}[(${sub(args[0])}) * ${attrItemSize} + 2]`;
        else if (method === 'getW' && args[0]) rep = `${aText}[(${sub(args[0])}) * ${attrItemSize} + 3]`;
        else if (method === 'setX' && args.length >= 2) rep = `(${aText}[(${sub(args[0])}) * ${attrItemSize}] = ${sub(args[1])})`;
        else if (method === 'setY' && args.length >= 2) rep = `(${aText}[(${sub(args[0])}) * ${attrItemSize} + 1] = ${sub(args[1])})`;
        else if (method === 'setZ' && args.length >= 2) rep = `(${aText}[(${sub(args[0])}) * ${attrItemSize} + 2] = ${sub(args[1])})`;
        else if (method === 'setXY' && args.length >= 3) {
          rep = `((_o) => (${aText}[_o] = ${sub(args[1])}, ${aText}[_o + 1] = ${sub(args[2])}))((${sub(args[0])}) * ${attrItemSize})`;
        } else if (method === 'setXYZ' && args.length >= 4) {
          rep = `((_o) => (${aText}[_o] = ${sub(args[1])}, ${aText}[_o + 1] = ${sub(args[2])}, ${aText}[_o + 2] = ${sub(args[3])}))((${sub(args[0])}) * ${attrItemSize})`;
        }
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `BufferAttribute.${method}`)) {
          return;
        }
      }

      // `gltfLoader.loadAsync(url)` -> `loadGLB(url)`
      if ((recvType === 'GLTFLoader' || (recvName && gltfLoaderVars.has(recvName))) && (method === 'loadAsync' || method === 'load') && args.length >= 1) {
        addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
        const rep = `loadGLB(${args[0].getText(sourceFile)})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'GLTFLoader->loadGLB')) {
          stats.gltfLowered++;
          return;
        }
      }

      // `imageLoader.loadAsync(url)` -> `fetch(url).then(...).then(createImageBitmap)`
      if ((recvType === 'ImageLoader' || (recvName && imageLoaderVars.has(recvName))) && (method === 'loadAsync' || method === 'load') && args.length >= 1) {
        const rep = `fetch(${args[0].getText(sourceFile)}).then((r) => r.blob()).then((b) => createImageBitmap(b))`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ImageLoader->createImageBitmap')) {
          stats.texturesLowered++;
          return;
        }
      }

      // `rgbeLoader.loadAsync(url)` / `pmrem.fromEquirectangular(tex)` -> `viewer.setHDRI(url)`
      if ((recvType === 'RGBELoader' || recvType === 'EXRLoader' || (recvName && rgbeLoaderVars.has(recvName))) && (method === 'loadAsync' || method === 'load') && args.length >= 1) {
        const rep = `viewer.setHDRI(${args[0].getText(sourceFile)})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'RGBELoader->viewer.setHDRI')) {
          stats.hdriLowered++;
          return;
        }
      }
      if ((recvType === 'PMREMGenerator' || (recvName && pmremVars.has(recvName))) && method === 'fromEquirectangular' && args.length >= 1) {
        const rep = `await viewer.setHDRI(${args[0].getText(sourceFile)})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'PMREM->viewer.setHDRI')) {
          stats.hdriLowered++;
          return;
        }
      }

      // `raycaster.intersectObjects(targets)` / `raycaster.intersectObject(mesh)`
      if ((recvType === 'Raycaster' || (recvName && raycasterInfo.has(recvName))) && (method === 'intersectObjects' || method === 'intersectObject') && args.length >= 1) {
        const rc = recvName ? raycasterInfo.get(recvName) : null;
        if (rc?.mode === 'world') {
          addImport(ctx, '@gelatin/engine/sim', 'buildTrimeshBVH');
          addImport(ctx, '@gelatin/engine/sim', 'raycast');
          const target = args[0].getText(sourceFile);
          const rep = `raycast(buildTrimeshBVH(${target}), ${rc.args[0]}, ${rc.args[1]})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Raycaster->bvh.raycast')) {
            stats.raycastersLowered++;
            return;
          }
        } else {
          const ndcExpr = rc?.args?.[0] ?? 'pointer';
          const rep = `await viewer.pickAt(${ndcExpr}.x ?? ${ndcExpr}[0], ${ndcExpr}.y ?? ${ndcExpr}[1], { space: 'css' })`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Raycaster->viewer.pickAt')) {
            stats.raycastersLowered++;
            return;
          }
        }
      }
    }

    // 1b. Property accesses on BufferGeometry (`g.attributes.position`, `g.boundingBox`), BufferAttribute (`pos.count`, `pos.array`), and DataTexture (`tex.image.data`)
    if (ts.isPropertyAccessExpression(node)) {
      const prop = node.name.text;
      const base = node.expression;

      // `g.attributes.position` -> `g.positions`
      if (
        BUFFER_ATTR_FIELD_MAP.has(prop) &&
        ts.isPropertyAccessExpression(base) &&
        base.name.text === 'attributes' &&
        isGeomReceiver(base.expression)
      ) {
        const field = BUFFER_ATTR_FIELD_MAP.get(prop);
        const gText = base.expression.getText(sourceFile);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${gText}.${field}`, `BufferGeometry.attributes.${prop}->${field}`)) {
          return;
        }
      }

      // `g.boundingBox` -> `(g.bounds ?? computeBounds(g.positions))`
      if (prop === 'boundingBox' && isGeomReceiver(base)) {
        addImport(ctx, '@gelatin/engine', 'computeBounds');
        const gText = base.getText(sourceFile);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `(${gText}.bounds ?? computeBounds(${gText}.positions))`, 'BufferGeometry.boundingBox')) {
          return;
        }
      }

      // `tex.image.data` / `tex.image.width` / `tex.image.height` on DataTexture / Data3DTexture
      if (
        (prop === 'data' || prop === 'width' || prop === 'height') &&
        ts.isPropertyAccessExpression(base) &&
        base.name.text === 'image'
      ) {
        const texExpr = base.expression;
        const texType = resolveExprThreeType(texExpr, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
        const isDataTex =
          texType === 'DataTexture' ||
          texType === 'Data3DTexture' ||
          texType === 'DataArrayTexture' ||
          (ts.isIdentifier(texExpr) && dataTexVars.has(texExpr.text));
        if (isDataTex) {
          const tText = texExpr.getText(sourceFile);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${tText}.${prop}`, `DataTexture.image.${prop}->${prop}`)) {
            return;
          }
        }
      }

      // `pos.count` -> `(pos.length / 3)`, `pos.array` -> `pos`
      if (prop === 'count' || prop === 'array') {
        const sz = getAttrItemSize(base);
        if (sz !== null) {
          const aText = base.getText(sourceFile);
          const rep = prop === 'count' ? `(${aText}.length / ${sz})` : aText;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `BufferAttribute.${prop}`)) {
            return;
          }
        }
      }
    }

    // 2. Constructors
    if (ts.isNewExpression(node)) {
      const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
      const args = node.arguments ?? [];

      // Built-in Geometries
      if (ctor && BUILTIN_GEOM_CTORS.has(ctor)) {
        const rep = lowerGeometryExpression(node, ctx, bindings, { preserveParameters: preserveParams });
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `geom:${ctor}`)) {
          stats.geometriesLowered++;
          return;
        }
      }

      // `new THREE.Shape(pts?)` -> pure-JS 2D contour builder object
      if (ctor === 'Shape') {
        const ptsExpr = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '[]';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), buildShapeHelperExpr(ptsExpr), 'Shape->contourBuilder')) {
          stats.geometriesLowered++;
          return;
        }
      }

      // `new THREE.CatmullRomCurve3(pts, closed?, curveType?, tension?)` -> `@gelatin/engine/geom#catmullRomSpline`
      if (ctor === 'CatmullRomCurve3') {
        addImport(ctx, '@gelatin/engine/geom', 'catmullRomSpline');
        const ptsExpr = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '[]';
        const optParts = [];
        if (args[1]) optParts.push(`closed: ${args[1].getText(sourceFile)}`);
        if (args[2]) optParts.push(`type: ${args[2].getText(sourceFile)}`);
        if (args[3]) optParts.push(`tension: ${args[3].getText(sourceFile)}`);
        const rep = optParts.length > 0 ? `catmullRomSpline(${ptsExpr}, { ${optParts.join(', ')} })` : `catmullRomSpline(${ptsExpr})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'CatmullRomCurve3->catmullRomSpline')) {
          stats.geometriesLowered++;
          return;
        }
      }

      // `new THREE.CubicBezierCurve3(v0, v1, v2, v3)` -> `@gelatin/engine/geom#cubicBezierSpline`
      if (ctor === 'CubicBezierCurve3') {
        addImport(ctx, '@gelatin/engine/geom', 'cubicBezierSpline');
        const p0 = args[0] ? lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams) : '[0, 0, 0]';
        const p1 = args[1] ? lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams) : '[0, 0, 0]';
        const p2 = args[2] ? lowerVec3Expression(args[2], ctx, bindings, localTypes, duckTypedParams) : '[0, 0, 0]';
        const p3 = args[3] ? lowerVec3Expression(args[3], ctx, bindings, localTypes, duckTypedParams) : '[0, 0, 0]';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `cubicBezierSpline(${p0}, ${p1}, ${p2}, ${p3})`, 'CubicBezierCurve3->cubicBezierSpline')) {
          stats.geometriesLowered++;
          return;
        }
      }

      // `new NURBSCurve(degree, knots, controlPoints)` -> `@gelatin/engine/geom#nurbsSpline`
      if (ctor === 'NURBSCurve') {
        addImport(ctx, '@gelatin/engine/geom', 'nurbsSpline');
        const deg = args[0] ? args[0].getText(sourceFile) : '3';
        const knots = args[1] ? args[1].getText(sourceFile) : 'null';
        const cps = args[2] ? lowerMathSubExpr(args[2], ctx, bindings, localTypes, duckTypedParams) : '[]';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `nurbsSpline(${cps}, { degree: ${deg}, knots: ${knots} })`, 'NURBSCurve->nurbsSpline')) {
          stats.geometriesLowered++;
          return;
        }
      }

      // BufferGeometry -> raw({ positions, normals, uvs, indices, groups })
      if (ctor === 'BufferGeometry') {
        let matched = null;
        for (const b of allBufGeomBuilders) {
          if (b.newNode === node) { matched = b; break; }
        }
        if (matched?.deferred) return;
        addImport(ctx, '@gelatin/engine', 'raw');
        if (matched && (matched.fields.size > 0 || matched.groups.length > 0)) {
          const entries = formatRawEntries(matched);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `raw({ ${entries} })`, 'BufferGeometry->raw')) {
            stats.bufferGeomsCollapsed++;
            return;
          }
        } else {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), 'raw({ positions: new Float32Array(0) })', 'BufferGeometry->rawEmpty')) {
            stats.bufferGeomsCollapsed++;
            return;
          }
        }
      }

      // Standalone BufferAttribute -> raw typed array
      if (ctor && BUFFER_ATTR_CTORS.has(ctor)) {
        const arr = args[0]?.getText(sourceFile) ?? 'new Float32Array(0)';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), arr, 'BufferAttribute->TypedArray')) {
          return;
        }
      }

      // Materials -> MaterialInput
      if (ctor && PBR_MATERIAL_CTORS.has(ctor)) {
        const rep = lowerMaterialExpression(node, ctx, bindings, localTypes);
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `material:${ctor}`)) {
          stats.materialsLowered++;
          return;
        }
      }

      // Mesh(geom, mat | [mat0, mat1]) -> declarative scene entry `{ mesh, material }`
      if (ctor === 'Mesh') {
        const gNode = args[0];
        const mNode = args[1];
        const gText = gNode ? (lowerGeometryExpression(gNode, ctx, bindings, { preserveParameters: preserveParams }) ?? gNode.getText(sourceFile)) : 'null';
        let mText = '{}';
        if (mNode && ts.isArrayLiteralExpression(mNode)) {
          const loweredElems = mNode.elements.map((el) => lowerMaterialExpression(el, ctx, bindings, localTypes) ?? el.getText(sourceFile));
          mText = `[${loweredElems.join(', ')}]`;
        } else if (mNode) {
          mText = lowerMaterialExpression(mNode, ctx, bindings, localTypes) ?? mNode.getText(sourceFile);
        }
        const rep = `{ mesh: ${gText}, material: ${mText} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Mesh->entry')) {
          stats.meshesLowered++;
          return;
        }
      }

      if (ctor === 'Group') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ children: [], pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] }', 'Group->node')) {
          stats.meshesLowered++;
          return;
        }
      }

      // Lights -> Environment or Clustered Forward+ LightDesc
      if (ctor === 'DirectionalLight') {
        const color = args[0] ? lowerColorExpression(args[0], ctx, bindings, localTypes, duckTypedParams) : `'#ffffff'`;
        const intensity = args[1]?.getText(sourceFile) ?? '3';
        let lightInfo = null;
        for (const l of lightVarNodes.values()) if (l.newNode === node) lightInfo = l;
        const fields = [`sunColor: ${color}`, `sunIntensity: ${intensity}`];
        if (lightInfo?.posExpr) fields.push(`sunDir: ${lightInfo.posExpr}`);
        if (lightInfo?.shadowAutoUpdate !== null && lightInfo?.shadowAutoUpdate !== undefined) {
          fields.push(`shadowAutoUpdate: ${lightInfo.shadowAutoUpdate}`);
        }
        if (lightInfo?.shadowNormalBias !== null && lightInfo?.shadowNormalBias !== undefined) {
          fields.push(`shadowNormalBias: ${lightInfo.shadowNormalBias}`);
        }
        if (lightInfo?.shadowBounds) {
          const sbParts = [];
          for (const k of ['left', 'right', 'bottom', 'top', 'near', 'far']) {
            if (lightInfo.shadowBounds[k] != null) sbParts.push(`${k}: ${lightInfo.shadowBounds[k]}`);
          }
          if (sbParts.length > 0) fields.push(`shadowBounds: { ${sbParts.join(', ')} }`);
        }
        if (lightInfo?.cookieExpr) fields.push(`cookie: ${lightInfo.cookieExpr}`);
        if (lightInfo?.cookieIntensityExpr) fields.push(`cookieIntensity: ${lightInfo.cookieIntensityExpr}`);
        if (lightInfo?.iesExpr) fields.push(`ies: ${lightInfo.iesExpr}`);
        if (lightInfo?.layerMaskExpr) fields.push(`layerMask: ${lightInfo.layerMaskExpr}`);
        const rep = `{ ${fields.join(', ')} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'DirectionalLight->env')) {
          stats.lightsLowered++;
          return;
        }
      }
      if (ctor === 'HemisphereLight') {
        const sky = args[0] ? lowerColorExpression(args[0], ctx, bindings, localTypes, duckTypedParams) : `'#9ec8ff'`;
        const ground = args[1] ? lowerColorExpression(args[1], ctx, bindings, localTypes, duckTypedParams) : `'#3a342c'`;
        const intensity = args[2]?.getText(sourceFile) ?? '0.5';
        const rep = `{ skyHorizon: ${sky}, groundAlbedo: ${ground}, ambientIntensity: ${intensity} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'HemisphereLight->env')) {
          stats.lightsLowered++;
          return;
        }
      }
      if (ctor === 'AmbientLight') {
        const intensity = args[1]?.getText(sourceFile) ?? '0.35';
        const rep = `{ ambientIntensity: ${intensity} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'AmbientLight->env')) {
          stats.lightsLowered++;
          return;
        }
      }
      if (ctor === 'PointLight' || ctor === 'SpotLight' || ctor === 'RectAreaLight') {
        const color = args[0] ? lowerColorExpression(args[0], ctx, bindings, localTypes, duckTypedParams) : `'#ffffff'`;
        const intensity = args[1]?.getText(sourceFile) ?? '1';
        let lightInfo = null;
        for (const l of lightVarNodes.values()) if (l.newNode === node) lightInfo = l;
        const posExpr = lightInfo?.posExpr ?? '[0, 2, 0]';
        const fields = [
          `type: '${ctor === 'PointLight' ? 'point' : ctor === 'SpotLight' ? 'spot' : 'rect'}'`,
          `color: ${color}`,
          `intensity: ${intensity}`,
          `pos: ${posExpr}`,
        ];
        if (ctor === 'PointLight' || ctor === 'SpotLight') {
          if (args[2]) fields.push(`range: ${args[2].getText(sourceFile)}`);
        }
        if (ctor === 'SpotLight' && args[3]) {
          fields.push(`outerCone: ${args[3].getText(sourceFile)}`);
        }
        if (ctor === 'RectAreaLight') {
          if (args[2]) fields.push(`width: ${args[2].getText(sourceFile)}`);
          if (args[3]) fields.push(`height: ${args[3].getText(sourceFile)}`);
        }
        if (lightInfo?.cookieExpr) fields.push(`cookie: ${lightInfo.cookieExpr}`);
        if (lightInfo?.cookieIntensityExpr) fields.push(`cookieIntensity: ${lightInfo.cookieIntensityExpr}`);
        if (lightInfo?.iesExpr) fields.push(`ies: ${lightInfo.iesExpr}`);
        if (lightInfo?.layerMaskExpr) fields.push(`layerMask: ${lightInfo.layerMaskExpr}`);
        const rep = `{ ${fields.join(', ')} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `${ctor}->LightDesc`)) {
          stats.lightsLowered++;
          return;
        }
      }

      // AnimationMixer -> createAnimationMixer
      if (ctor === 'AnimationMixer') {
        addImport(ctx, '@gelatin/engine/anim', 'createAnimationMixer');
        const root = args[0]?.getText(sourceFile) ?? 'asset';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `createAnimationMixer(${root})`, 'AnimationMixer->createAnimationMixer')) {
          stats.gltfLowered++;
          return;
        }
      }

      // GLTFLoader / RGBELoader / ImageLoader lightweight placeholder lowering when assigned
      if (ctor === 'GLTFLoader') {
        addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ loadAsync: loadGLB }', 'GLTFLoader->loadGLB')) {
          stats.gltfLowered++;
          return;
        }
      }
      if (ctor === 'ImageLoader') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ loadAsync: (url) => fetch(url).then((r) => r.blob()).then((b) => createImageBitmap(b)) }', 'ImageLoader->createImageBitmap')) {
          stats.texturesLowered++;
          return;
        }
      }
      if (ctor === 'RGBELoader' || ctor === 'EXRLoader') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ loadAsync: (url) => viewer.setHDRI(url) }', `${ctor}->setHDRI`)) {
          stats.hdriLowered++;
          return;
        }
      }
      if (ctor === 'Raycaster') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ pick: (x, y) => viewer.pickAt(x, y, { space: \'css\' }) }', 'Raycaster->pickAt')) {
          stats.raycastersLowered++;
          return;
        }
      }

      // DataTexture / Data3DTexture / DataArrayTexture -> Gelatin texture descriptor / uploadTexture
      const findDataTexMeta = () => {
        for (const m of dataTexMeta.values()) if (m.newNode === node) return m;
        return null;
      };
      if (ctor === 'DataTexture') {
        const meta = findDataTexMeta();
        const dataExpr = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : 'new Uint8Array(4)';
        const w = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes, duckTypedParams) : '1';
        const h = args[2] ? lowerMathSubExpr(args[2], ctx, bindings, localTypes, duckTypedParams) : '1';
        const fmt = mapThreeTexFormat(meta?.formatText || args[3]?.getText(sourceFile), meta?.typeText || args[4]?.getText(sourceFile), dataExpr);
        const rep = `{ data: ${dataExpr}, rgba: ${dataExpr}, width: ${w}, height: ${h}, format: '${fmt}', dimension: '2d' }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'DataTexture->descriptor')) {
          stats.texturesLowered++;
          return;
        }
      }
      if (ctor === 'Data3DTexture') {
        const meta = findDataTexMeta();
        const dataExpr = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : 'new Uint16Array(4)';
        const w = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes, duckTypedParams) : '1';
        const h = args[2] ? lowerMathSubExpr(args[2], ctx, bindings, localTypes, duckTypedParams) : '1';
        const d = args[3] ? lowerMathSubExpr(args[3], ctx, bindings, localTypes, duckTypedParams) : '1';
        const fmt = mapThreeTexFormat(meta?.formatText || args[4]?.getText(sourceFile), meta?.typeText || args[5]?.getText(sourceFile), dataExpr);
        const rep = `{ data: ${dataExpr}, width: ${w}, height: ${h}, depthOrArrayLayers: ${d}, format: '${fmt}', dimension: '3d' }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Data3DTexture->descriptor')) {
          stats.texturesLowered++;
          return;
        }
      }
      if (ctor === 'DataArrayTexture') {
        const meta = findDataTexMeta();
        addImport(ctx, '@gelatin/engine/compute', 'uploadTexture');
        const dataExpr = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : 'new Uint8Array(4)';
        const w = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes, duckTypedParams) : '1';
        const h = args[2] ? lowerMathSubExpr(args[2], ctx, bindings, localTypes, duckTypedParams) : '1';
        const d = args[3] ? lowerMathSubExpr(args[3], ctx, bindings, localTypes, duckTypedParams) : '1';
        const fmt = mapThreeTexFormat(meta?.formatText || args[4]?.getText(sourceFile), meta?.typeText || args[5]?.getText(sourceFile), dataExpr);
        const rep = `uploadTexture(viewer.device, { data: ${dataExpr}, width: ${w}, height: ${h}, depthOrArrayLayers: ${d}, dimension: '2d-array', format: '${fmt}' })`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'DataArrayTexture->uploadTexture')) {
          stats.texturesLowered++;
          return;
        }
      }
      if (ctor === 'DepthTexture') {
        const rep = lowerDepthTextureExpr(node, ctx, bindings, localTypes);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'DepthTexture->descriptor')) {
          stats.texturesLowered++;
          return;
        }
      }
      if (ctor === 'WebGLRenderTarget' || ctor === 'RenderTarget' || ctor === 'WebGLMultipleRenderTargets' || ctor === 'WebGLCubeRenderTarget' || ctor === 'CubeRenderTarget') {
        const spanKey = `${node.getStart(sourceFile)}:${node.getEnd()}`;
        if (ctx.liftedRtSpans?.has(spanKey)) return;
        const rep = lowerRenderTargetExpr(node, ctor, ctx, bindings, localTypes);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `${ctor}->tier3Descriptor`)) {
          stats.renderTargetsLowered++;
          return;
        }
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sourceFile);
  return stats;
}
