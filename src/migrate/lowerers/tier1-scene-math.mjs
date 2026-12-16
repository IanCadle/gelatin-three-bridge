// @gelatin/three-bridge/migrate — Tier-1 Deterministic AST Lowerer: Scene, Renderer, Camera, Controls & Math
// Shared contract: `lowerSceneMath(ctx)` where `ctx = { sourceFile, ts, checker, symbolTable, patches, imports, workItems, diagnostics, options }`.
// 100% order-independent via nested-span superseding in `emitPatch`.

import { resolveThreeTypeFromType } from '../frontend/symbol-table.mjs';

const THREE_DECL_RE = /(?:[\\/]@types[\\/]three[\\/]|[\\/]three[\\/](?:build|src|examples)[\\/])/i;

export function isThreeDeclarationFile(fileName) {
  return Boolean(fileName && THREE_DECL_RE.test(String(fileName)));
}

/** Add a required named import into `ctx.imports` (`Map<specifier, Set<name>>`). */
export function addImport(ctx, specifier, name) {
  if (!ctx.imports) ctx.imports = new Map();
  let set = ctx.imports.get(specifier);
  if (!set) {
    set = new Set();
    ctx.imports.set(specifier, set);
  }
  set.add(name);
}

/** Push a structured migration diagnostic. */
export function addDiagnostic(ctx, level, code, message, node = null) {
  if (!ctx.diagnostics) ctx.diagnostics = [];
  let line = 1;
  let col = 1;
  if (node && ctx.sourceFile) {
    const lc = ctx.sourceFile.getLineAndCharacterOfPosition(node.getStart(ctx.sourceFile));
    line = lc.line + 1;
    col = lc.character + 1;
  }
  ctx.diagnostics.push({
    level,
    code,
    message,
    file: ctx.sourceFile?.fileName?.replaceAll('\\', '/') ?? '',
    line,
    col,
  });
}

/**
 * Emit a span-preserving surgical patch into `ctx.patches` (`PatchSet`).
 * Guarantees order-independence across Tier-1 lowerers:
 *  - If an existing outer edit already covers `[start, end]`, skips cleanly.
 *  - If `[start, end]` strictly contains smaller inner edits (already lowered inside `replacement`),
 *    supersedes those inner edits cleanly so `PatchSet.apply()` never sees an overlap.
 */
export function emitPatch(ctx, start, end, replacement, label = null) {
  const edits = ctx.patches?.edits;
  if (!Array.isArray(edits)) return false;

  for (const e of edits) {
    if (e.start <= start && end <= e.end) {
      return false; // Already covered by an outer lowered expression
    }
    const partialOverlap = (e.start < start && start < e.end && e.end < end) || (start < e.start && e.start < end && end < e.end);
    if (partialOverlap) {
      addDiagnostic(ctx, 'warn', 'partial-span-overlap', `Skipped overlapping edit "${label}" [${start},${end}] vs "${e.label}" [${e.start},${e.end}]`);
      return false;
    }
  }

  // Remove any strictly contained inner edits superseded by this outer lowering
  for (let i = edits.length - 1; i >= 0; i--) {
    const e = edits[i];
    if (start <= e.start && e.end <= end) {
      edits.splice(i, 1);
    }
  }

  ctx.patches.replace(start, end, replacement, label);
  return true;
}

/** Emit a full-line removal if not already covered/overlapping. */
export function emitRemoveLine(ctx, start, end, label = null) {
  const edits = ctx.patches?.edits;
  if (!Array.isArray(edits)) return false;
  for (const e of edits) {
    if (e.start <= start && end <= e.end) return false;
    if (e.start < end && start < e.end) return false;
  }
  ctx.patches.removeLine(start, end, label);
  return true;
}

/** Build fast file-local map of Three.js namespace & named imports. */
export function getThreeBindingInfo(sourceFile, ts) {
  const namespaces = new Map();
  const named = new Map();
  for (const stmt of sourceFile.statements) {
    if (!ts.isImportDeclaration(stmt) || !ts.isStringLiteral(stmt.moduleSpecifier)) continue;
    const spec = stmt.moduleSpecifier.text;
    if (spec !== 'three' && !spec.startsWith('three/')) continue;
    const clause = stmt.importClause;
    if (!clause) continue;
    if (clause.name) namespaces.set(clause.name.text, spec);
    if (clause.namedBindings) {
      if (ts.isNamespaceImport(clause.namedBindings)) {
        namespaces.set(clause.namedBindings.name.text, spec);
      } else if (ts.isNamedImports(clause.namedBindings)) {
        for (const el of clause.namedBindings.elements) {
          const importedName = el.propertyName ? el.propertyName.text : el.name.text;
          named.set(el.name.text, { importedName, specifier: spec });
        }
      }
    }
  }
  return { namespaces, named };
}

/** Resolve a Three.js constructor/symbol expression (`THREE.Vector3`, `T.BoxGeometry`, `Color`, etc.). */
export function resolveThreeCtorName(expr, ts, checker, bindings) {
  if (!expr) return null;
  if (ts.isIdentifier(expr)) {
    const hit = bindings.named.get(expr.text);
    if (hit) return hit.importedName;
  } else if (ts.isPropertyAccessExpression(expr) && ts.isIdentifier(expr.expression)) {
    if (bindings.namespaces.has(expr.expression.text)) {
      return expr.name.text;
    }
  }
  if (checker) {
    try {
      const t = checker.getTypeAtLocation(expr);
      const cSigs = t?.getConstructSignatures?.() ?? [];
      for (const sig of cSigs) {
        const hit = resolveThreeTypeFromType(ts, checker, isThreeDeclarationFile, sig.getReturnType());
        if (hit) return hit.threeType;
      }
    } catch {
      // ignore checker fallback errors on partial ASTs
    }
  }
  return null;
}

/** Resolve the Three.js nominal class name of an arbitrary value expression via TypeChecker + local hints. */
export function resolveExprThreeType(expr, ts, checker, bindings, localTypes = null) {
  if (!expr) return null;
  if (ts.isNewExpression(expr)) {
    const ctor = resolveThreeCtorName(expr.expression, ts, checker, bindings);
    if (ctor) return ctor;
  }
  if (ts.isIdentifier(expr) && localTypes?.has(expr.text)) {
    return localTypes.get(expr.text);
  }
  if (checker) {
    try {
      const t = checker.getTypeAtLocation(expr);
      const hit = resolveThreeTypeFromType(ts, checker, isThreeDeclarationFile, t);
      if (hit) return hit.threeType;
    } catch {
      // ignore
    }
  }
  return null;
}

/** Collect simple `const x = new THREE.Foo(...)` local variable types in a file (complements TypeChecker for plain JS). */
export function collectLocalThreeTypes(sourceFile, ts, checker, bindings) {
  const map = new Map();
  const visit = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
      if (ts.isNewExpression(node.initializer)) {
        const ctor = resolveThreeCtorName(node.initializer.expression, ts, checker, bindings);
        if (ctor) map.set(node.name.text, ctor);
      } else {
        const hit = resolveExprThreeType(node.initializer, ts, checker, bindings, map);
        if (hit) map.set(node.name.text, hit);
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(sourceFile);
  return map;
}

/** Format a numeric hex literal like `0xff8800` or `0x80` as a canonical `'#rrggbb'` sRGB CSS hex string. */
export function formatHexColorLiteral(node, sourceFile, ts) {
  if (!node) return null;
  if (ts.isNumericLiteral(node)) {
    const raw = node.getText(sourceFile).trim();
    if (/^0[xX][0-9a-fA-F_]+$/.test(raw)) {
      const val = Number(raw.replaceAll('_', '')) & 0xffffff;
      return `'#${val.toString(16).padStart(6, '0')}'`;
    }
  }
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
    return JSON.stringify(node.text).replace(/^"|"$/g, "'");
  }
  return null;
}

/**
 * Pure, composable lowerer for Three.js `Color` arguments & expressions.
 * Preserves exact sRGB vs linear semantics (Trap 5):
 *  - `new Color(0x808080)` / `0x808080` -> `'#808080'` (sRGB CSS hex, decoded sRGB->linear by Gelatin)
 *  - `new Color('#ff8800')` -> `'#ff8800'`
 *  - `new Color(r, g, b)` -> `[r, g, b]` (linear float triple, zero 2.2x gamma drift!)
 *  - `new Color()` -> `[1, 1, 1]`
 */
export function lowerColorExpression(node, ctx, bindings, localTypes = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node) return '[1, 1, 1]';

  const hexOrCss = formatHexColorLiteral(node, sourceFile, ts);
  if (hexOrCss) return hexOrCss;

  if (ts.isNewExpression(node)) {
    const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
    if (ctor === 'Color') {
      const args = node.arguments ?? [];
      if (args.length === 0) return '[1, 1, 1]';
      if (args.length === 1) {
        const lit = formatHexColorLiteral(args[0], sourceFile, ts);
        if (lit) return lit;
        addImport(ctx, '@gelatin/engine', 'parseColorLinear');
        return `parseColorLinear(${args[0].getText(sourceFile)})`;
      }
      if (args.length >= 3) {
        return `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
      }
    }
  }

  // Handle `color.setRGB(r, g, b)`, `color.setHex(0x...)`, `color.setStyle('#...')`
  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
    const method = node.expression.name.text;
    const recvType = resolveExprThreeType(node.expression.expression, ts, checker, bindings, localTypes);
    if (recvType === 'Color') {
      const args = node.arguments ?? [];
      if (method === 'setRGB' && args.length >= 3) {
        return `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
      }
      if ((method === 'setHex' || method === 'setStyle' || method === 'set') && args.length === 1) {
        const lit = formatHexColorLiteral(args[0], sourceFile, ts);
        addImport(ctx, '@gelatin/engine', 'parseColorLinear');
        return `parseColorLinear(${lit ?? args[0].getText(sourceFile)})`;
      }
      if (method === 'clone') {
        return `[...${node.expression.expression.getText(sourceFile)}]`;
      }
    }
  }

  return node.getText(sourceFile);
}

/**
 * Pure, composable lowerer for Three.js `Euler(rx, ry, rz, order)` -> exact unit quaternion `[qx, qy, qz, qw]`.
 * Gelatin's native `eulerToQuat(rx, ry, rz)` uses intrinsic `'YXZ'`.
 * Three.js's `Euler` defaults to `'XYZ'`, so ALL 6 intrinsic orders (`XYZ`, `YXZ`, `ZXY`, `ZYX`, `YZX`, `XZY`)
 * are lowered with mathematically exact half-angle formulas!
 */
export function lowerEulerToQuatExpression(rxText, ryText, rzText, order = 'XYZ', ctx) {
  const ord = String(order || 'XYZ').toUpperCase();
  if (ord === 'YXZ') {
    addImport(ctx, '@gelatin/engine', 'eulerToQuat');
    return `eulerToQuat(${rxText}, ${ryText}, ${rzText})`;
  }
  // Exact Three.js Quaternion.setFromEuler formulas for all remaining 5 intrinsic orders
  const formulas = {
    XYZ: '[s1 * c2 * c3 + c1 * s2 * s3, c1 * s2 * c3 - s1 * c2 * s3, c1 * c2 * s3 + s1 * s2 * c3, c1 * c2 * c3 - s1 * s2 * s3]',
    ZXY: '[s1 * c2 * c3 - c1 * s2 * s3, c1 * s2 * c3 + s1 * c2 * s3, c1 * c2 * s3 + s1 * s2 * c3, c1 * c2 * c3 - s1 * s2 * s3]',
    ZYX: '[s1 * c2 * c3 - c1 * s2 * s3, c1 * s2 * c3 + s1 * c2 * s3, c1 * c2 * s3 - s1 * s2 * c3, c1 * c2 * c3 + s1 * s2 * s3]',
    YZX: '[s1 * c2 * c3 + c1 * s2 * s3, c1 * s2 * c3 + s1 * c2 * s3, c1 * c2 * s3 - s1 * s2 * c3, c1 * c2 * c3 - s1 * s2 * s3]',
    XZY: '[s1 * c2 * c3 - c1 * s2 * s3, c1 * s2 * c3 - s1 * c2 * s3, c1 * c2 * s3 + s1 * s2 * c3, c1 * c2 * c3 + s1 * s2 * s3]',
  };
  const expr = formulas[ord] ?? formulas.XYZ;
  return `((x, y, z) => { const c1 = Math.cos(x * 0.5), s1 = Math.sin(x * 0.5), c2 = Math.cos(y * 0.5), s2 = Math.sin(y * 0.5), c3 = Math.cos(z * 0.5), s3 = Math.sin(z * 0.5); return ${expr}; })(${rxText}, ${ryText}, ${rzText})`;
}

/**
 * Pure, composable lowerer for `THREE.Vector3` constructors and method chains (`add`, `sub`, `multiplyScalar`, `normalize`, `dot`, `cross`, `lerp`, etc.).
 */
export function lowerVec3Expression(node, ctx, bindings, localTypes = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node) return '[0, 0, 0]';

  if (ts.isNewExpression(node)) {
    const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
    if (ctor === 'Vector3') {
      const args = node.arguments ?? [];
      if (args.length === 0) return '[0, 0, 0]';
      if (args.length === 1) {
        const v = args[0].getText(sourceFile);
        return `[${v}, ${v}, ${v}]`;
      }
      const x = args[0]?.getText(sourceFile) ?? '0';
      const y = args[1]?.getText(sourceFile) ?? '0';
      const z = args[2]?.getText(sourceFile) ?? '0';
      return `[${x}, ${y}, ${z}]`;
    }
    if (ctor === 'Vector2') {
      const args = node.arguments ?? [];
      if (args.length === 0) return '[0, 0]';
      return `[${args[0]?.getText(sourceFile) ?? '0'}, ${args[1]?.getText(sourceFile) ?? '0'}]`;
    }
    if (ctor === 'Vector4') {
      const args = node.arguments ?? [];
      if (args.length === 0) return '[0, 0, 0, 1]';
      return `[${args[0]?.getText(sourceFile) ?? '0'}, ${args[1]?.getText(sourceFile) ?? '0'}, ${args[2]?.getText(sourceFile) ?? '0'}, ${args[3]?.getText(sourceFile) ?? '1'}]`;
    }
  }

  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
    const method = node.expression.name.text;
    const recv = node.expression.expression;
    const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes);
    if (recvType === 'Vector3') {
      const a = lowerVec3Expression(recv, ctx, bindings, localTypes);
      const args = node.arguments ?? [];
      const b = args[0] ? lowerVec3Expression(args[0], ctx, bindings, localTypes) : null;
      if (method === 'add' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.add(${a}, ${b})`; }
      if (method === 'sub' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.sub(${a}, ${b})`; }
      if (method === 'addVectors' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.add(${lowerVec3Expression(args[0], ctx, bindings, localTypes)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes)})`;
      }
      if (method === 'subVectors' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.sub(${lowerVec3Expression(args[0], ctx, bindings, localTypes)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes)})`;
      }
      if (method === 'multiplyScalar' && args[0]) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.scale(${a}, ${args[0].getText(sourceFile)})`; }
      if (method === 'divideScalar' && args[0]) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.scale(${a}, 1 / (${args[0].getText(sourceFile)}))`; }
      if (method === 'dot' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.dot(${a}, ${b})`; }
      if (method === 'cross' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.cross(${a}, ${b})`; }
      if (method === 'length') { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.len(${a})`; }
      if (method === 'distanceTo' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.dist(${a}, ${b})`; }
      if (method === 'normalize') { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.normalize(${a})`; }
      if (method === 'lerp' && args.length >= 2) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.lerp(${a}, ${b}, ${args[1].getText(sourceFile)})`; }
      if (method === 'clone') return `[...${a}]`;
      if (method === 'applyMatrix4' && args[0]) { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.transformPoint(${args[0].getText(sourceFile)}, ${a})`; }
      if (method === 'setFromMatrixPosition' && args[0]) {
        const m = args[0].getText(sourceFile);
        return `[${m}[12], ${m}[13], ${m}[14]]`;
      }
      if (method === 'set' && args.length >= 3) {
        const x = args[0].getText(sourceFile), y = args[1].getText(sourceFile), z = args[2].getText(sourceFile);
        if (ts.isExpressionStatement(node.parent)) {
          return `${a}[0] = ${x}; ${a}[1] = ${y}; ${a}[2] = ${z}`;
        }
        return `[${x}, ${y}, ${z}]`;
      }
      if (method === 'copy' && b) {
        if (ts.isExpressionStatement(node.parent)) {
          return `${a}[0] = ${b}[0]; ${a}[1] = ${b}[1]; ${a}[2] = ${b}[2]`;
        }
        return `[...${b}]`;
      }
    }
  }

  return node.getText(sourceFile);
}

/** Lower `Matrix4` constructor or method call into `@gelatin/engine` `mat4.*`. */
export function lowerMat4Expression(node, ctx, bindings, localTypes = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node) return null;

  if (ts.isNewExpression(node)) {
    const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
    if (ctor === 'Matrix4') {
      addImport(ctx, '@gelatin/engine', 'mat4');
      return 'mat4.identity()';
    }
  }

  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
    const method = node.expression.name.text;
    const recv = node.expression.expression;
    const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes);
    if (recvType === 'Matrix4') {
      const m = lowerMat4Expression(recv, ctx, bindings, localTypes) ?? recv.getText(sourceFile);
      const args = node.arguments ?? [];
      if (method === 'identity') { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.identity(${m})`; }
      if (method === 'multiplyMatrices' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.multiply(${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${m})`;
      }
      if (method === 'multiply' && args.length >= 1) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.multiply(${m}, ${args[0].getText(sourceFile)}, ${m})`;
      }
      if (method === 'invert') { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.invert(${m}, ${m})`; }
      if (method === 'compose' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        const p = lowerVec3Expression(args[0], ctx, bindings, localTypes);
        const q = args[1].getText(sourceFile);
        const s = lowerVec3Expression(args[2], ctx, bindings, localTypes);
        return `mat4.compose(${p}, ${q}, ${s}, ${m})`;
      }
      if (method === 'decompose') { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.decompose(${m})`; }
      if (method === 'makeTranslation' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS([${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}], null, null, null, ${m})`;
      }
      if (method === 'makeScale' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, null, [${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}], null, ${m})`;
      }
      if (method === 'makeRotationX' && args[0]) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, [${args[0].getText(sourceFile)}, 0, 0], null, null, ${m})`;
      }
      if (method === 'makeRotationY' && args[0]) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, [0, ${args[0].getText(sourceFile)}, 0], null, null, ${m})`;
      }
      if (method === 'makeRotationZ' && args[0]) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, [0, 0, ${args[0].getText(sourceFile)}], null, null, ${m})`;
      }
      if (method === 'lookAt' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.lookAt(${lowerVec3Expression(args[0], ctx, bindings, localTypes)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes)}, ${lowerVec3Expression(args[2], ctx, bindings, localTypes)}, ${m})`;
      }
      if (method === 'clone') return `Float32Array.from(${m})`;
    }
  }
  return null;
}

function getObjectProp(ts, objLit, propName) {
  if (!objLit || !ts.isObjectLiteralExpression(objLit)) return null;
  for (const p of objLit.properties) {
    if (ts.isPropertyAssignment(p)) {
      const n = ts.isIdentifier(p.name) || ts.isStringLiteral(p.name) ? p.name.text : null;
      if (n === propName) return p.initializer;
    } else if (ts.isShorthandPropertyAssignment(p) && p.name.text === propName) {
      return p.name;
    }
  }
  return null;
}

const TS_TYPE_LOWER_MAP = new Map([
  ['Vector2', '[number, number]'],
  ['Vector3', '[number, number, number]'],
  ['Vector4', '[number, number, number, number]'],
  ['Matrix3', 'Float32Array'],
  ['Matrix4', 'Float32Array'],
  ['Quaternion', '[number, number, number, number]'],
  ['Euler', '[number, number, number, number]'],
  ['Color', 'string | [number, number, number]'],
  ['Box3', 'Bounds'],
  ['Scene', 'ReturnType<typeof createScene>'],
  ['PerspectiveCamera', 'CameraPose'],
  ['OrthographicCamera', 'CameraPose'],
  ['Camera', 'CameraPose'],
  ['WebGLRenderer', 'ViewerHandle'],
  ['WebGPURenderer', 'ViewerHandle'],
  ['OrbitControls', 'OrbitCameraController'],
  ['BufferGeometry', 'MeshData'],
  ['BoxGeometry', 'MeshData'],
  ['SphereGeometry', 'MeshData'],
  ['PlaneGeometry', 'MeshData'],
  ['CylinderGeometry', 'MeshData'],
  ['TorusGeometry', 'MeshData'],
  ['Material', 'MaterialInput'],
  ['MeshStandardMaterial', 'MaterialInput'],
  ['MeshPhysicalMaterial', 'MaterialInput'],
  ['MeshBasicMaterial', 'MaterialInput'],
  ['ShadowMaterial', 'MaterialInput'],
]);

/**
 * Tier-1 Scene, Renderer, Camera, OrbitControls, Multi-Viewport & Math AST Lowerer.
 */
export function lowerSceneMath(ctx) {
  const { sourceFile, ts, checker } = ctx;
  const bindings = getThreeBindingInfo(sourceFile, ts);
  const localTypes = collectLocalThreeTypes(sourceFile, ts, checker, bindings);
  const stats = {
    renderersLowered: 0,
    scenesLowered: 0,
    camerasLowered: 0,
    controlsLowered: 0,
    viewportsLowered: 0,
    mathOpsLowered: 0,
    colorsLowered: 0,
    eulersLowered: 0,
    tsTypesLowered: 0,
  };

  // Detect renderer + scene + camera + loop variables in each lexical block so
  // `new WebGLRenderer(...)` + `setAnimationLoop(fn)` collapses cleanly into `mountViewer(...)`.
  const rendererInfo = new Map(); // rendererVar -> { containerExpr, sceneVar, cameraVar, tickFnText, removeStmts[] }
  let firstSceneVar = null;
  let firstCameraVar = null;

  const preScan = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer && ts.isNewExpression(node.initializer)) {
      const ctor = resolveThreeCtorName(node.initializer.expression, ts, checker, bindings);
      if (ctor === 'Scene' && !firstSceneVar) firstSceneVar = node.name.text;
      if ((ctor === 'PerspectiveCamera' || ctor === 'OrthographicCamera') && !firstCameraVar) firstCameraVar = node.name.text;
      if (ctor === 'WebGLRenderer' || ctor === 'WebGPURenderer') {
        const arg0 = node.initializer.arguments?.[0];
        const canvasExpr = getObjectProp(ts, arg0, 'canvas');
        const aaExpr = getObjectProp(ts, arg0, 'antialias');
        rendererInfo.set(node.name.text, {
          varName: node.name.text,
          ctor,
          node: node.initializer,
          containerExpr: canvasExpr ? canvasExpr.getText(sourceFile) : 'document.body',
          antialiasExpr: aaExpr ? aaExpr.getText(sourceFile) : null,
          sceneVar: null,
          cameraVar: null,
          tickFnText: null,
          shadowsEnabled: null,
          toneMapping: null,
          boilerplateStmts: [],
        });
      }
    }
    if (ts.isExpressionStatement(node) && ts.isCallExpression(node.expression) && ts.isPropertyAccessExpression(node.expression.expression)) {
      const recv = node.expression.expression.expression;
      const method = node.expression.expression.name.text;
      const args = node.expression.arguments ?? [];
      // `container.appendChild(renderer.domElement)` -> capture real container & remove boilerplate line!
      if (method === 'appendChild' && args.length === 1 && ts.isPropertyAccessExpression(args[0]) && args[0].name.text === 'domElement' && ts.isIdentifier(args[0].expression)) {
        const info = rendererInfo.get(args[0].expression.text);
        if (info) {
          info.containerExpr = recv.getText(sourceFile);
          info.boilerplateStmts.push(node);
        }
      }
      if (ts.isIdentifier(recv) && rendererInfo.has(recv.text)) {
        const info = rendererInfo.get(recv.text);
        if (method === 'setPixelRatio' || method === 'setSize' || method === 'setScissorTest' || method === 'setScissor') {
          info.boilerplateStmts.push(node);
        } else if (method === 'setAnimationLoop' && args.length >= 1) {
          info.tickFnText = args[0].getText(sourceFile);
          info.boilerplateStmts.push(node);
        } else if (method === 'render' && args.length >= 2) {
          if (ts.isIdentifier(args[0]) && !info.sceneVar) info.sceneVar = args[0].text;
          if (ts.isIdentifier(args[1]) && !info.cameraVar) info.cameraVar = args[1].text;
          info.boilerplateStmts.push(node);
        }
      }
    }
    // `renderer.shadowMap.enabled = true`, `renderer.toneMapping = THREE.ACESFilmicToneMapping`, `renderer.outputColorSpace = ...`
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left)
    ) {
      const lhs = node.expression.left;
      const rhsText = node.expression.right.getText(sourceFile);
      if (ts.isIdentifier(lhs.expression) && rendererInfo.has(lhs.expression.text)) {
        const info = rendererInfo.get(lhs.expression.text);
        if (lhs.name.text === 'toneMapping') {
          if (/ACES/i.test(rhsText)) info.toneMapping = 'aces';
          else if (/AgX/i.test(rhsText)) info.toneMapping = 'agx';
          else if (/Neutral/i.test(rhsText)) info.toneMapping = 'neutral';
          info.boilerplateStmts.push(node);
        } else if (lhs.name.text === 'outputColorSpace' || lhs.name.text === 'toneMappingExposure') {
          info.boilerplateStmts.push(node);
        }
      } else if (
        ts.isPropertyAccessExpression(lhs.expression) &&
        lhs.expression.name.text === 'shadowMap' &&
        ts.isIdentifier(lhs.expression.expression) &&
        rendererInfo.has(lhs.expression.expression.text)
      ) {
        const info = rendererInfo.get(lhs.expression.expression.text);
        if (lhs.name.text === 'enabled') info.shadowsEnabled = rhsText === 'true';
        info.boilerplateStmts.push(node);
      }
    }
    ts.forEachChild(node, preScan);
  };
  preScan(sourceFile);

  // Track which variables were lowered as `WebGLRenderer`/`WebGPURenderer` so `renderer.setViewport` knows the viewer var name
  const viewerVarNames = new Set(rendererInfo.keys());

  const visit = (node) => {
    // 1. TypeScript type references (`THREE.Vector3`, `THREE.Scene`, etc.)
    if (ts.isTypeReferenceNode(node)) {
      let typeName = null;
      if (ts.isQualifiedName(node.typeName) && ts.isIdentifier(node.typeName.left) && bindings.namespaces.has(node.typeName.left.text)) {
        typeName = node.typeName.right.text;
      } else if (ts.isIdentifier(node.typeName) && bindings.named.has(node.typeName.text)) {
        typeName = bindings.named.get(node.typeName.text).importedName;
      }
      if (typeName && TS_TYPE_LOWER_MAP.has(typeName)) {
        const mapped = TS_TYPE_LOWER_MAP.get(typeName);
        if (mapped === 'ReturnType<typeof createScene>') addImport(ctx, '@gelatin/engine', 'createScene');
        if (mapped === 'OrbitCameraController') addImport(ctx, '@gelatin/engine', 'OrbitCameraController');
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), mapped, `ts-type:${typeName}`)) {
          stats.tsTypesLowered++;
        }
        return;
      }
    }

    // 2. Boilerplate renderer lines (`setPixelRatio`, `setSize`, `appendChild(renderer.domElement)`, `setAnimationLoop`)
    for (const info of rendererInfo.values()) {
      if (info.boilerplateStmts.includes(node)) {
        emitRemoveLine(ctx, node.getStart(sourceFile), node.getEnd(), `remove-renderer-boilerplate:${info.varName}`);
        return;
      }
    }

    // 3. `renderer.setViewport(x, y, w, h)` -> `viewer.setViews([{ rect: [...] }])`
    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
      const method = node.expression.name.text;
      const recv = node.expression.expression;
      const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes);
      const recvText = recv.getText(sourceFile);
      const args = node.arguments ?? [];

      if (method === 'setViewport' && (recvType === 'WebGLRenderer' || recvType === 'WebGPURenderer' || viewerVarNames.has(recvText)) && args.length >= 4) {
        const [x, y, w, h] = args.map((a) => a.getText(sourceFile));
        const rep = `${recvText}.setViews([{ rect: [(${x}) / ${recvText}.canvas.width, 1 - ((${y}) + (${h})) / ${recvText}.canvas.height, (${w}) / ${recvText}.canvas.width, (${h}) / ${recvText}.canvas.height] }])`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'setViewport->setViews')) {
          stats.viewportsLowered++;
          return;
        }
      }

      // `THREE.MathUtils.*`
      const isMathUtils =
        (ts.isPropertyAccessExpression(recv) && ts.isIdentifier(recv.expression) && bindings.namespaces.has(recv.expression.text) && recv.name.text === 'MathUtils') ||
        (ts.isIdentifier(recv) && bindings.named.get(recv.text)?.importedName === 'MathUtils');
      if (isMathUtils) {
        let rep = null;
        if (method === 'degToRad' && args.length === 1) rep = `((${args[0].getText(sourceFile)}) * Math.PI / 180)`;
        else if (method === 'radToDeg' && args.length === 1) rep = `((${args[0].getText(sourceFile)}) * 180 / Math.PI)`;
        else if (method === 'clamp' && args.length === 3) rep = `Math.max(${args[1].getText(sourceFile)}, Math.min(${args[2].getText(sourceFile)}, ${args[0].getText(sourceFile)}))`;
        else if (method === 'lerp' && args.length === 3) rep = `((${args[0].getText(sourceFile)}) + ((${args[1].getText(sourceFile)}) - (${args[0].getText(sourceFile)})) * (${args[2].getText(sourceFile)}))`;
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `MathUtils.${method}`)) {
          stats.mathOpsLowered++;
          return;
        }
      }

      // `Vector3` chained method calls (only at the outermost call of a chain!)
      const parentIsChained = ts.isPropertyAccessExpression(node.parent) && ts.isCallExpression(node.parent.parent) && node.parent.parent.expression === node.parent;
      if (recvType === 'Vector3' && !parentIsChained) {
        const lowered = lowerVec3Expression(node, ctx, bindings, localTypes);
        if (lowered !== node.getText(sourceFile)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowered, `vec3.${method}`)) {
            stats.mathOpsLowered++;
            return;
          }
        }
      }

      // `Matrix4` method calls
      if (recvType === 'Matrix4' && !parentIsChained) {
        const lowered = lowerMat4Expression(node, ctx, bindings, localTypes);
        if (lowered && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowered, `mat4.${method}`)) {
          stats.mathOpsLowered++;
          return;
        }
      }

      // `Quaternion` method calls
      if (recvType === 'Quaternion' && !parentIsChained) {
        let rep = null;
        if (method === 'normalize') {
          addImport(ctx, '@gelatin/engine', 'quatNormalize');
          rep = `quatNormalize(${recvText})`;
        } else if (method === 'slerp' && args.length >= 2) {
          addImport(ctx, '@gelatin/engine', 'quatSlerp');
          rep = `quatSlerp(${recvText}, ${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)})`;
        } else if (method === 'setFromEuler' && args.length >= 1) {
          if (ts.isNewExpression(args[0]) && resolveThreeCtorName(args[0].expression, ts, checker, bindings) === 'Euler') {
            const eArgs = args[0].arguments ?? [];
            const rx = eArgs[0]?.getText(sourceFile) ?? '0';
            const ry = eArgs[1]?.getText(sourceFile) ?? '0';
            const rz = eArgs[2]?.getText(sourceFile) ?? '0';
            const ord = eArgs[3] && ts.isStringLiteral(eArgs[3]) ? eArgs[3].text : 'XYZ';
            rep = lowerEulerToQuatExpression(rx, ry, rz, ord, ctx);
            stats.eulersLowered++;
          } else {
            const eText = args[0].getText(sourceFile);
            addImport(ctx, '@gelatin/engine', 'eulerToQuat');
            rep = `eulerToQuat(${eText}[0], ${eText}[1], ${eText}[2])`;
          }
        }
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `quat.${method}`)) {
          stats.mathOpsLowered++;
          return;
        }
      }

      // `Color` method calls (`setHex`, `setRGB`, `setStyle`, `set`, `clone`)
      if (recvType === 'Color' && !parentIsChained) {
        const lowered = lowerColorExpression(node, ctx, bindings, localTypes);
        if (lowered !== node.getText(sourceFile)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowered, `color.${method}`)) {
            stats.colorsLowered++;
            return;
          }
        }
      }

      // `Box3` method calls (`setFromObject`, `setFromBufferAttribute`, `setFromArray`)
      if (recvType === 'Box3' && (method === 'setFromObject' || method === 'setFromBufferAttribute' || method === 'setFromArray') && args.length >= 1) {
        addImport(ctx, '@gelatin/engine', 'computeBounds');
        const target = args[0].getText(sourceFile);
        const rep = method === 'setFromObject' ? `computeBounds(${target}.positions ?? ${target}.mesh.positions)` : `computeBounds(${target})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `box3.${method}`)) {
          stats.mathOpsLowered++;
          return;
        }
      }
    }

    // 4. `new THREE.*(...)` constructors
    if (ts.isNewExpression(node)) {
      const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
      const args = node.arguments ?? [];

      if (ctor === 'Scene') {
        addImport(ctx, '@gelatin/engine', 'createScene');
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `createScene('studio')`, 'Scene->createScene')) {
          stats.scenesLowered++;
          return;
        }
      }

      if (ctor === 'WebGLRenderer' || ctor === 'WebGPURenderer') {
        addImport(ctx, '@gelatin/engine', 'mountViewer');
        let info = null;
        for (const v of rendererInfo.values()) {
          if (v.node === node) { info = v; break; }
        }
        const container = info?.containerExpr ?? (getObjectProp(ts, args[0], 'canvas')?.getText(sourceFile) ?? 'document.body');
        const sceneExpr = info?.sceneVar ?? firstSceneVar ?? `createScene('studio')`;
        if (sceneExpr === `createScene('studio')`) addImport(ctx, '@gelatin/engine', 'createScene');
        const optParts = [`quality: 'cinema'`];
        if (info?.antialiasExpr === 'false') optParts.push('msaa: 1');
        else if (info?.antialiasExpr === 'true') optParts.push('msaa: 4');
        if (info?.shadowsEnabled === true) optParts.push('shadows: true');
        else if (info?.shadowsEnabled === false) optParts.push('shadows: false');
        if (info?.toneMapping) optParts.push(`environment: { toneMapping: '${info.toneMapping}' }`);
        const camVar = info?.cameraVar ?? firstCameraVar;
        if (camVar) optParts.push(`camera: ${camVar}`);
        if (info?.tickFnText) {
          optParts.push(`onTick: ${info.tickFnText}`);
        }
        const rep = `await mountViewer(${container}, ${sceneExpr}, { ${optParts.join(', ')} })`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `${ctor}->mountViewer`)) {
          stats.renderersLowered++;
          return;
        }
      }

      if (ctor === 'PerspectiveCamera') {
        const fovDeg = args[0]?.getText(sourceFile) ?? '50';
        const near = args[2]?.getText(sourceFile) ?? '0.1';
        const far = args[3]?.getText(sourceFile) ?? '2000';
        const rep = `{ fovY: ((${fovDeg}) * Math.PI) / 180, near: ${near}, far: ${far} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'PerspectiveCamera->CameraPose')) {
          stats.camerasLowered++;
          return;
        }
      }

      if (ctor === 'OrthographicCamera') {
        const top = args[2]?.getText(sourceFile) ?? '1';
        const bottom = args[3]?.getText(sourceFile) ?? '-1';
        const near = args[4]?.getText(sourceFile) ?? '0.1';
        const far = args[5]?.getText(sourceFile) ?? '2000';
        const rep = `{ ortho: true, orthoHeight: (${top}) - (${bottom}), near: ${near}, far: ${far} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'OrthographicCamera->CameraPose')) {
          stats.camerasLowered++;
          return;
        }
      }

      if (ctor === 'OrbitControls') {
        addImport(ctx, '@gelatin/engine', 'OrbitCameraController');
        const camArg = args[0] ? `{ ...${args[0].getText(sourceFile)} }` : '{}';
        const rep = `new OrbitCameraController(${camArg})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'OrbitControls->OrbitCameraController')) {
          stats.controlsLowered++;
          return;
        }
      }

      if (ctor === 'Vector3' || ctor === 'Vector2' || ctor === 'Vector4') {
        const parentIsChained = ts.isPropertyAccessExpression(node.parent) && ts.isCallExpression(node.parent.parent) && node.parent.parent.expression === node.parent;
        if (!parentIsChained) {
          const rep = lowerVec3Expression(node, ctx, bindings, localTypes);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `${ctor}->array`)) {
            stats.mathOpsLowered++;
            return;
          }
        }
      }

      if (ctor === 'Matrix4') {
        const parentIsChained = ts.isPropertyAccessExpression(node.parent) && ts.isCallExpression(node.parent.parent) && node.parent.parent.expression === node.parent;
        if (!parentIsChained) {
          const rep = lowerMat4Expression(node, ctx, bindings, localTypes);
          if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Matrix4->mat4.identity')) {
            stats.mathOpsLowered++;
            return;
          }
        }
      }

      if (ctor === 'Quaternion') {
        const rep = args.length >= 4
          ? `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}, ${args[3].getText(sourceFile)}]`
          : '[0, 0, 0, 1]';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Quaternion->array')) {
          stats.mathOpsLowered++;
          return;
        }
      }

      if (ctor === 'Euler') {
        const rx = args[0]?.getText(sourceFile) ?? '0';
        const ry = args[1]?.getText(sourceFile) ?? '0';
        const rz = args[2]?.getText(sourceFile) ?? '0';
        const ord = args[3] && ts.isStringLiteral(args[3]) ? args[3].text : 'XYZ';
        const rep = lowerEulerToQuatExpression(rx, ry, rz, ord, ctx);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `Euler(${ord})->quat`)) {
          stats.eulersLowered++;
          return;
        }
      }

      if (ctor === 'Color') {
        const rep = lowerColorExpression(node, ctx, bindings, localTypes);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Color->linearOrCss')) {
          stats.colorsLowered++;
          return;
        }
      }

      if (ctor === 'Box3') {
        const rep = '{ min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] }';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Box3->bounds')) {
          stats.mathOpsLowered++;
          return;
        }
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sourceFile);
  return stats;
}
