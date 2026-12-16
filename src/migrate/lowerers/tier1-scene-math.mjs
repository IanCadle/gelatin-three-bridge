// @gelatin/three-bridge/migrate — Tier-1 Deterministic AST Lowerer: Scene, Renderer, Camera, Controls & Math
// Shared contract: `lowerSceneMath(ctx)` where `ctx = { sourceFile, ts, checker, symbolTable, patches, imports, workItems, diagnostics, options }`.
// 100% order-independent via nested-span superseding in `emitPatch`.

import { resolveThreeTypeFromType } from '../frontend/symbol-table.mjs';

const THREE_DECL_RE = /(?:[\\/]@types[\\/]three[\\/]|[\\/]three[\\/](?:build|src|examples)[\\/])/i;

export function isThreeDeclarationFile(fileName) {
  return Boolean(fileName && THREE_DECL_RE.test(String(fileName)));
}

const SUBPATH_SYMBOL_MAP = new Map([
  ['vec3', '@gelatin/engine/core'],
  ['mat4', '@gelatin/engine/core'],
  ['quatNormalize', '@gelatin/engine/core'],
  ['quatSlerp', '@gelatin/engine/core'],
  ['eulerToQuat', '@gelatin/engine/core'],
  ['parseColorLinear', '@gelatin/engine/core'],
  ['linearToSrgb', '@gelatin/engine/core'],
  ['srgbToLinear', '@gelatin/engine/core'],
  ['computeBounds', '@gelatin/engine/core'],
  ['createScene', '@gelatin/engine/core'],
  ['packCompactScatterFlat', '@gelatin/engine/core'],
  ['mountViewer', '@gelatin/engine/viewer'],
  ['OrbitCameraController', '@gelatin/engine/viewer'],
  ['bevelBox', '@gelatin/engine/geom'],
  ['sphere', '@gelatin/engine/geom'],
  ['cylinder', '@gelatin/engine/geom'],
  ['plane', '@gelatin/engine/geom'],
  ['torus', '@gelatin/engine/geom'],
  ['tubeSpline', '@gelatin/engine/geom'],
  ['createSpline', '@gelatin/engine/geom'],
  ['catmullRomSpline', '@gelatin/engine/geom'],
  ['cubicBezierSpline', '@gelatin/engine/geom'],
  ['nurbsSpline', '@gelatin/engine/geom'],
  ['tubeFromCurve', '@gelatin/engine/geom'],
  ['lathe', '@gelatin/engine/geom'],
  ['extrude2D', '@gelatin/engine/geom'],
  ['raw', '@gelatin/engine/geom'],
  ['transformMesh', '@gelatin/engine/geom'],
  ['computeNormals', '@gelatin/engine/geom'],
]);

const LOWERABLE_ALIAS_CTORS = new Set([
  'Vector2', 'Vector3', 'Vector4', 'Color', 'Matrix4', 'Quaternion', 'Euler', 'Box3', 'Plane',
  'Scene', 'PerspectiveCamera', 'OrthographicCamera', 'WebGLRenderer', 'WebGPURenderer', 'CubeCamera',
  'BufferGeometry', 'BufferAttribute', 'Float32BufferAttribute', 'Uint32BufferAttribute', 'Uint16BufferAttribute',
  'BoxGeometry', 'SphereGeometry', 'CylinderGeometry', 'ConeGeometry', 'PlaneGeometry', 'TorusGeometry',
  'OctahedronGeometry', 'DodecahedronGeometry', 'IcosahedronGeometry', 'TubeGeometry', 'LatheGeometry',
  'ExtrudeGeometry', 'Shape', 'ShapeGeometry', 'CatmullRomCurve3', 'CubicBezierCurve3', 'NURBSCurve', 'ShapeUtils',
  'Layers', 'Mesh', 'Group', 'InstancedMesh', 'Points', 'Sprite', 'Line', 'LineSegments', 'LineLoop',
  'Line2', 'LineSegments2', 'LineGeometry', 'LineSegmentsGeometry', 'Raycaster', 'Reflector', 'TransformControls', 'OutlinePass',
  'MeshStandardMaterial', 'MeshPhysicalMaterial', 'MeshBasicMaterial', 'MeshLambertMaterial', 'MeshPhongMaterial',
  'ShadowMaterial', 'LineBasicMaterial', 'LineMaterial', 'PointsMaterial', 'SpriteMaterial',
  'DataTexture', 'Data3DTexture', 'DataArrayTexture', 'DepthTexture', 'VideoTexture', 'CanvasTexture', 'ExternalTexture', 'WebGLMultipleRenderTargets',
  'DirectionalLight', 'HemisphereLight', 'AmbientLight', 'PointLight', 'SpotLight', 'RectAreaLight',
  'MathUtils', 'ImageLoader', 'AnimationMixer',
]);

/** Returns true when `stmtNode` is the direct unbraced body of an if/else/for/while/do/with statement. */
export function isUnbracedControlFlowBody(ts, stmtNode) {
  const p = stmtNode?.parent;
  if (!p) return false;
  if (ts.isIfStatement(p)) return p.thenStatement === stmtNode || p.elseStatement === stmtNode;
  if (
    ts.isForStatement(p) ||
    ts.isForInStatement(p) ||
    ts.isForOfStatement(p) ||
    ts.isWhileStatement(p) ||
    ts.isDoStatement(p) ||
    ts.isWithStatement(p)
  ) {
    return p.statement === stmtNode;
  }
  return false;
}

/** Look up cross-module duck-typed parameter metadata for a sourceFile from `ctx.symbolTable`. */
export function getDuckTypedParamsForFile(ctx) {
  const byFile = ctx?.symbolTable?.byFile;
  if (!byFile) return null;
  if (ctx.relFile && byFile[ctx.relFile]?.duckTypedParams?.length) {
    return byFile[ctx.relFile].duckTypedParams;
  }
  const sfName = ctx?.sourceFile?.fileName?.replaceAll('\\', '/') ?? '';
  if (!sfName) return null;
  for (const [rel, rec] of Object.entries(byFile)) {
    if (!rec?.duckTypedParams?.length) continue;
    if (sfName === rel || sfName.endsWith(`/${rel}`)) return rec.duckTypedParams;
  }
  return null;
}

/** Resolve whether `identNode` matches a scoped cross-module duck-typed parameter in `duckTypedParams`. */
export function resolveDuckTypedParamType(identNode, sourceFile, duckTypedParams) {
  if (!identNode || !duckTypedParams || duckTypedParams.length === 0) return null;
  const name = identNode.text;
  const pos = identNode.getStart(sourceFile);
  for (const dp of duckTypedParams) {
    if (dp.paramName === name && pos >= dp.fnStart && pos <= dp.fnEnd) {
      return dp.threeType;
    }
  }
  return null;
}

/** Add a required named import into `ctx.imports` (`Map<specifier, Set<name>>`). */
export function addImport(ctx, specifier, name) {
  if (!ctx.imports) ctx.imports = new Map();
  const targetSpec = (specifier === '@gelatin/engine' && ctx.options?.preferSubpaths && SUBPATH_SYMBOL_MAP.has(name))
    ? SUBPATH_SYMBOL_MAP.get(name)
    : specifier;
  let set = ctx.imports.get(targetSpec);
  if (!set) {
    set = new Set();
    ctx.imports.set(targetSpec, set);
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

/** Emit a point insertion if not strictly inside an already-replaced span. */
export function emitInsert(ctx, pos, text, label = null) {
  const edits = ctx.patches?.edits;
  if (!Array.isArray(edits)) return false;
  for (const e of edits) {
    if (e.start < pos && pos < e.end) return false;
    if (e.start === pos && e.end === pos && e.replacement === text) return false;
  }
  ctx.patches.insert(pos, text, label);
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

/** Build fast file-local map of Three.js namespace, named imports, and local aliases (`const V = T.Vector3`, `const { Vector3 } = T`). */
export function getThreeBindingInfo(sourceFile, ts) {
  const namespaces = new Map();
  const named = new Map();
  const aliasStmts = new Set();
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

  // Scan variable statements for namespace aliases like `const V = T.Vector3;` or `const { Vector3: V, Color } = THREE;`
  if (namespaces.size > 0) {
    const scanAliases = (node) => {
      if (ts.isVariableStatement(node)) {
        const decls = node.declarationList.declarations;
        let allLowerableAliases = decls.length > 0;
        for (const d of decls) {
          if (
            ts.isIdentifier(d.name) &&
            d.initializer &&
            ts.isPropertyAccessExpression(d.initializer) &&
            ts.isIdentifier(d.initializer.expression) &&
            namespaces.has(d.initializer.expression.text)
          ) {
            const importedName = d.initializer.name.text;
            const spec = namespaces.get(d.initializer.expression.text);
            named.set(d.name.text, { importedName, specifier: spec, isAlias: true });
            if (!LOWERABLE_ALIAS_CTORS.has(importedName)) allLowerableAliases = false;
          } else if (
            ts.isObjectBindingPattern(d.name) &&
            d.initializer &&
            ts.isIdentifier(d.initializer) &&
            namespaces.has(d.initializer.text)
          ) {
            const spec = namespaces.get(d.initializer.text);
            let allElemsLowerable = d.name.elements.length > 0;
            for (const el of d.name.elements) {
              if (!ts.isIdentifier(el.name) || el.dotDotDotToken) {
                allElemsLowerable = false;
                continue;
              }
              const importedName = el.propertyName && ts.isIdentifier(el.propertyName) ? el.propertyName.text : el.name.text;
              named.set(el.name.text, { importedName, specifier: spec, isAlias: true });
              if (!LOWERABLE_ALIAS_CTORS.has(importedName)) allElemsLowerable = false;
            }
            if (!allElemsLowerable) allLowerableAliases = false;
          } else {
            allLowerableAliases = false;
          }
        }
        if (allLowerableAliases) aliasStmts.add(node);
      }
      ts.forEachChild(node, scanAliases);
    };
    scanAliases(sourceFile);
  }

  return { namespaces, named, aliasStmts };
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

const VEC_CHAIN_METHODS = new Set([
  'normalize', 'add', 'sub', 'addVectors', 'subVectors', 'crossVectors',
  'multiplyScalar', 'divideScalar', 'multiply', 'negate', 'lerp', 'lerpVectors',
  'clone', 'set', 'copy', 'cross', 'applyMatrix4', 'applyQuaternion', 'applyEuler',
  'setX', 'setY', 'setZ', 'setScalar', 'setComponent', 'addScaledVector',
  'fromArray', 'fromBufferAttribute', 'setFromMatrixPosition', 'min', 'max',
]);

const COLOR_CHAIN_METHODS = new Set([
  'set', 'setHex', 'setRGB', 'setStyle', 'clone', 'copy',
  'lerp', 'multiplyScalar', 'multiply', 'add',
  'convertLinearToSRGB', 'convertSRGBToLinear', 'fromArray',
]);

const QUAT_CHAIN_METHODS = new Set([
  'normalize', 'slerp', 'setFromEuler', 'setFromAxisAngle', 'setFromRotationMatrix',
  'setFromUnitVectors', 'clone', 'copy', 'multiply', 'premultiply', 'invert', 'fromArray',
]);

/** Resolve the Three.js nominal class name of an arbitrary value expression via TypeChecker + local hints + duck-typed params. */
export function resolveExprThreeType(expr, ts, checker, bindings, localTypes = null, duckTypedParams = null, sourceFile = null) {
  if (!expr) return null;
  if (ts.isParenthesizedExpression(expr)) {
    return resolveExprThreeType(expr.expression, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
  }
  if (ts.isNewExpression(expr)) {
    const ctor = resolveThreeCtorName(expr.expression, ts, checker, bindings);
    if (ctor) return ctor;
  }
  if (ts.isCallExpression(expr)) {
    if (ts.isIdentifier(expr.expression) && localTypes?.has?.(`fn:${expr.expression.text}`)) {
      return localTypes.get(`fn:${expr.expression.text}`);
    }
    if (ts.isPropertyAccessExpression(expr.expression)) {
      const m = expr.expression.name.text;
      if (m === 'getDrawingBufferSize') return 'Vector2';
      const recvType = resolveExprThreeType(expr.expression.expression, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
      if ((recvType === 'Vector2' || recvType === 'Vector3' || recvType === 'Vector4') && VEC_CHAIN_METHODS.has(m)) {
        return recvType;
      }
      if (recvType === 'Color' && COLOR_CHAIN_METHODS.has(m)) {
        return 'Color';
      }
      if (recvType === 'Quaternion' && QUAT_CHAIN_METHODS.has(m)) {
        return 'Quaternion';
      }
    }
  }
  if (ts.isIdentifier(expr)) {
    if (duckTypedParams && sourceFile) {
      const dpType = resolveDuckTypedParamType(expr, sourceFile, duckTypedParams);
      if (dpType) return dpType;
    }
    if (localTypes?.has(expr.text)) {
      return localTypes.get(expr.text);
    }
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

/** Collect simple `const x = new THREE.Foo(...)` local variable types & helper function return types in a file. */
export function collectLocalThreeTypes(sourceFile, ts, checker, bindings, duckTypedParams = null) {
  const map = new Map();
  // Pass 1: infer simple helper function return types (e.g. `function coast() { return new THREE.Vector2(...); }`)
  const scanFns = (node) => {
    if (ts.isFunctionDeclaration(node) && node.name && node.body) {
      let retType = null;
      const scanRet = (n) => {
        if (retType) return;
        if (n !== node && (ts.isFunctionDeclaration(n) || ts.isFunctionExpression(n) || ts.isArrowFunction(n))) return;
        if (ts.isReturnStatement(n) && n.expression) {
          retType = resolveExprThreeType(n.expression, ts, checker, bindings, map, duckTypedParams, sourceFile);
        }
        ts.forEachChild(n, scanRet);
      };
      scanRet(node.body);
      if (retType) map.set(`fn:${node.name.text}`, retType);
    } else if (
      ts.isVariableDeclaration(node) &&
      ts.isIdentifier(node.name) &&
      node.initializer &&
      (ts.isArrowFunction(node.initializer) || ts.isFunctionExpression(node.initializer))
    ) {
      const fnBody = node.initializer.body;
      if (ts.isBlock(fnBody)) {
        let retType = null;
        const scanRet = (n) => {
          if (retType) return;
          if (n !== fnBody && (ts.isFunctionDeclaration(n) || ts.isFunctionExpression(n) || ts.isArrowFunction(n))) return;
          if (ts.isReturnStatement(n) && n.expression) {
            retType = resolveExprThreeType(n.expression, ts, checker, bindings, map, duckTypedParams, sourceFile);
          }
          ts.forEachChild(n, scanRet);
        };
        scanRet(fnBody);
        if (retType) map.set(`fn:${node.name.text}`, retType);
      } else {
        const retType = resolveExprThreeType(fnBody, ts, checker, bindings, map, duckTypedParams, sourceFile);
        if (retType) map.set(`fn:${node.name.text}`, retType);
      }
    }
    ts.forEachChild(node, scanFns);
  };
  scanFns(sourceFile);

  // Pass 2: collect variable declarations (`const x = new THREE.Vector2(...)`, `const c = coast(...)`, `const out = new THREE.Vector2(...).normalize()`)
  const visit = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
      if (ts.isNewExpression(node.initializer)) {
        const ctor = resolveThreeCtorName(node.initializer.expression, ts, checker, bindings);
        if (ctor) map.set(node.name.text, ctor);
      } else {
        const hit = resolveExprThreeType(node.initializer, ts, checker, bindings, map, duckTypedParams, sourceFile);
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

/** Ensure a lowered color expression evaluates to a linear `[r, g, b]` array when consumed by math ops. */
function ensureLinearColorArray(exprText, ctx) {
  if (/^'[^']*'$/.test(exprText) || /^"[^"]*"$/.test(exprText)) {
    addImport(ctx, '@gelatin/engine', 'parseColorLinear');
    return `parseColorLinear(${exprText})`;
  }
  return exprText;
}

/**
 * Pure, composable lowerer for Three.js `Color` arguments & expressions.
 * Preserves exact sRGB vs linear semantics (Trap 5):
 *  - `new Color(0x808080)` / `0x808080` -> `'#808080'` (sRGB CSS hex, decoded sRGB->linear by Gelatin)
 *  - `new Color('#ff8800')` -> `'#ff8800'`
 *  - `new Color(r, g, b)` -> `[r, g, b]` (linear float triple, zero 2.2x gamma drift!)
 *  - `new Color()` -> `[1, 1, 1]`
 */
export function lowerColorExpression(node, ctx, bindings, localTypes = null, duckTypedParams = null) {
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

  // Handle `Color` method chains (`setRGB`, `setHex`, `setStyle`, `set`, `clone`, `copy`, `lerp`, `multiplyScalar`, `convertLinearToSRGB`, `fromArray`, `toArray`, etc.)
  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
    const method = node.expression.name.text;
    const recv = node.expression.expression;
    const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
    if (recvType === 'Color') {
      const args = node.arguments ?? [];
      const sub = (n) => lowerMathSubExpr(n, ctx, bindings, localTypes, duckTypedParams);
      const recvLow = () => ensureLinearColorArray(lowerColorExpression(recv, ctx, bindings, localTypes, duckTypedParams), ctx);
      const argCol = (n) => ensureLinearColorArray(lowerColorExpression(n, ctx, bindings, localTypes, duckTypedParams), ctx);

      if (method === 'setRGB' && args.length >= 3) {
        return `[${sub(args[0])}, ${sub(args[1])}, ${sub(args[2])}]`;
      }
      if ((method === 'setHex' || method === 'setStyle' || method === 'set') && args.length === 1) {
        const lit = formatHexColorLiteral(args[0], sourceFile, ts);
        addImport(ctx, '@gelatin/engine', 'parseColorLinear');
        return `parseColorLinear(${lit ?? sub(args[0])})`;
      }
      if (method === 'clone') {
        return `[...${recvLow()}]`;
      }
      if (method === 'copy' && args.length >= 1) {
        return `[...${argCol(args[0])}]`;
      }
      if (method === 'lerp' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.lerp(${recvLow()}, ${argCol(args[0])}, ${sub(args[1])})`;
      }
      if (method === 'multiplyScalar' && args.length >= 1) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.scale(${recvLow()}, ${sub(args[0])})`;
      }
      if (method === 'multiply' && args.length >= 1) {
        const c1 = recvLow();
        const c2 = argCol(args[0]);
        return `((_a, _b) => [_a[0] * _b[0], _a[1] * _b[1], _a[2] * _b[2]])(${c1}, ${c2})`;
      }
      if (method === 'add' && args.length >= 1) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.add(${recvLow()}, ${argCol(args[0])})`;
      }
      if (method === 'convertLinearToSRGB') {
        addImport(ctx, '@gelatin/engine', 'linearToSrgb');
        return `((_c) => [linearToSrgb(_c[0]), linearToSrgb(_c[1]), linearToSrgb(_c[2])])(${recvLow()})`;
      }
      if (method === 'convertSRGBToLinear') {
        addImport(ctx, '@gelatin/engine', 'srgbToLinear');
        return `((_c) => [srgbToLinear(_c[0]), srgbToLinear(_c[1]), srgbToLinear(_c[2])])(${recvLow()})`;
      }
      if (method === 'fromArray' && args.length >= 1) {
        const arr = sub(args[0]);
        if (args[1]) return `((_a, _o) => [_a[_o], _a[_o + 1], _a[_o + 2]])(${arr}, ${sub(args[1])})`;
        return `[${arr}[0], ${arr}[1], ${arr}[2]]`;
      }
      if (method === 'toArray') {
        const c = recvLow();
        if (args.length === 0) return `[...${c}]`;
        const arr = sub(args[0]);
        if (args.length === 1) return `((_c, _t) => (_t[0] = _c[0], _t[1] = _c[1], _t[2] = _c[2], _t))(${c}, ${arr})`;
        return `((_c, _t, _o) => (_t[_o] = _c[0], _t[_o + 1] = _c[1], _t[_o + 2] = _c[2], _t))(${c}, ${arr}, ${sub(args[1])})`;
      }
      if (method === 'getHex') {
        return `((_c) => ((Math.round(Math.min(1, Math.max(0, _c[0])) * 255) << 16) | (Math.round(Math.min(1, Math.max(0, _c[1])) * 255) << 8) | Math.round(Math.min(1, Math.max(0, _c[2])) * 255)))(${recvLow()})`;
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

const VEC_COMPONENT_INDEX = { x: 0, y: 1, z: 2, w: 3 };
const VEC_COMPONENT_LIMIT = { Vector2: 2, Vector3: 3, Vector4: 4 };

function emitRotateVecByQuat(vExpr, qExpr) {
  return `((_v, _q) => { const _tx = 2 * (_q[1] * _v[2] - _q[2] * _v[1]), _ty = 2 * (_q[2] * _v[0] - _q[0] * _v[2]), _tz = 2 * (_q[0] * _v[1] - _q[1] * _v[0]); return [_v[0] + _q[3] * _tx + (_q[1] * _tz - _q[2] * _ty), _v[1] + _q[3] * _ty + (_q[2] * _tx - _q[0] * _tz), _v[2] + _q[3] * _tz + (_q[0] * _ty - _q[1] * _tx)]; })(${vExpr}, ${qExpr})`;
}

/**
 * Returns the `[0..3]` tuple index if `node` is a `.x`/`.y`/`.z`/`.w` (or `?.x`/`?.y`/`?.z`/`?.w`) access
 * on a lowered `Vector2` / `Vector3` / `Vector4` local identifier, constructor, call result, or duck-typed param.
 * Deliberately skips property-access bases (e.g. `camera.position.x`, `sky.sunColor.x`) and
 * plain objects (e.g. `heroRock.x`) to avoid false rewrites.
 */
export function resolveLoweredVectorComponent(node, ts, checker, bindings, localTypes, duckTypedParams = null, sourceFile = null) {
  if (!node || !ts.isPropertyAccessExpression(node)) return null;
  const prop = node.name.text;
  const idx = VEC_COMPONENT_INDEX[prop];
  if (idx === undefined) return null;
  if (ts.isCallExpression(node.parent) && node.parent.expression === node) return null;
  const base = node.expression;
  if (!ts.isIdentifier(base) && !ts.isNewExpression(base) && !ts.isCallExpression(base) && !ts.isParenthesizedExpression(base)) {
    return null;
  }
  const vecType = resolveExprThreeType(base, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
  const limit = VEC_COMPONENT_LIMIT[vecType];
  if (!limit || idx >= limit) return null;
  return { base, idx, vecType, optional: Boolean(node.questionDotToken) };
}

/**
 * Recursively render an expression while lowering nested `Vector2`/`Vector3`/`Vector4`/`Color`/`Quaternion`
 * constructors, method chains, and `.x`/`.y`/`.z`/`.w` (or `?.x`...) tuple accesses (e.g. `-out.y` -> `-out[1]`).
 */
export function lowerPlaneExpression(node, ctx, bindings, localTypes = null, duckTypedParams = null) {
  const { ts } = ctx;
  const args = node?.arguments ?? [];
  const nExpr = args[0] ? lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams) : '[1, 0, 0]';
  const cExpr = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes, duckTypedParams) : '0';
  const trimmed = nExpr.trim();
  if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
    const inner = trimmed.slice(1, -1).trim();
    return inner ? `[${inner}, ${cExpr}]` : `[1, 0, 0, ${cExpr}]`;
  }
  return `[...${nExpr}, ${cExpr}]`;
}

export function lowerMathSubExpr(node, ctx, bindings, localTypes = null, duckTypedParams = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node) return '';

  if (ts.isSpreadElement(node)) {
    return `...${lowerMathSubExpr(node.expression, ctx, bindings, localTypes, duckTypedParams)}`;
  }
  if (ts.isArrayLiteralExpression(node)) {
    return `[${node.elements.map((el) => lowerMathSubExpr(el, ctx, bindings, localTypes, duckTypedParams)).join(', ')}]`;
  }
  const comp = resolveLoweredVectorComponent(node, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
  if (comp) {
    return `${lowerMathSubExpr(comp.base, ctx, bindings, localTypes, duckTypedParams)}${comp.optional ? '?.' : ''}[${comp.idx}]`;
  }
  if (ts.isParenthesizedExpression(node)) {
    return `(${lowerMathSubExpr(node.expression, ctx, bindings, localTypes, duckTypedParams)})`;
  }
  if (ts.isPrefixUnaryExpression(node)) {
    const op = ts.tokenToString(node.operator);
    return `${op}${lowerMathSubExpr(node.operand, ctx, bindings, localTypes, duckTypedParams)}`;
  }
  if (ts.isBinaryExpression(node)) {
    const left = lowerMathSubExpr(node.left, ctx, bindings, localTypes, duckTypedParams);
    const right = lowerMathSubExpr(node.right, ctx, bindings, localTypes, duckTypedParams);
    const op = node.operatorToken.getText(sourceFile);
    return `${left} ${op} ${right}`;
  }
  if (ts.isNewExpression(node)) {
    const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
    if (ctor === 'Vector2' || ctor === 'Vector3' || ctor === 'Vector4') {
      return lowerVec3Expression(node, ctx, bindings, localTypes, duckTypedParams);
    }
    if (ctor === 'Plane') {
      return lowerPlaneExpression(node, ctx, bindings, localTypes, duckTypedParams);
    }
    if (ctor === 'Color') {
      return lowerColorExpression(node, ctx, bindings, localTypes, duckTypedParams);
    }
    if (ctor === 'Quaternion') {
      return lowerQuatExpression(node, ctx, bindings, localTypes, duckTypedParams) ?? node.getText(sourceFile);
    }
    if (ctor === 'Euler') {
      const args = node.arguments ?? [];
      const rx = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '0';
      const ry = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes, duckTypedParams) : '0';
      const rz = args[2] ? lowerMathSubExpr(args[2], ctx, bindings, localTypes, duckTypedParams) : '0';
      const ord = args[3] && ts.isStringLiteral(args[3]) ? args[3].text : 'XYZ';
      return lowerEulerToQuatExpression(rx, ry, rz, ord, ctx);
    }
  }
  if (ts.isCallExpression(node)) {
    if (ts.isPropertyAccessExpression(node.expression)) {
      const recvType = resolveExprThreeType(node.expression.expression, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
      if (recvType === 'Vector2' || recvType === 'Vector3') {
        const lowered = lowerVec3Expression(node, ctx, bindings, localTypes, duckTypedParams);
        if (lowered !== node.getText(sourceFile)) return lowered;
      } else if (recvType === 'Color') {
        const lowered = lowerColorExpression(node, ctx, bindings, localTypes, duckTypedParams);
        if (lowered !== node.getText(sourceFile)) return lowered;
      } else if (recvType === 'Quaternion') {
        const lowered = lowerQuatExpression(node, ctx, bindings, localTypes, duckTypedParams);
        if (lowered) return lowered;
      } else if (recvType === 'Matrix4') {
        const lowered = lowerMat4Expression(node, ctx, bindings, localTypes, duckTypedParams);
        if (lowered) return lowered;
      }
    }
    if (node.arguments && node.arguments.length > 0) {
      const rawArgs = node.arguments.map((a) => a.getText(sourceFile));
      const lowArgs = node.arguments.map((a) => lowerMathSubExpr(a, ctx, bindings, localTypes, duckTypedParams));
      if (lowArgs.some((v, idx) => v !== rawArgs[idx])) {
        return `${lowerMathSubExpr(node.expression, ctx, bindings, localTypes, duckTypedParams)}(${lowArgs.join(', ')})`;
      }
    }
  }
  return node.getText(sourceFile);
}

/**
 * Pure, composable lowerer for `THREE.Vector2` / `THREE.Vector3` / `THREE.Vector4` constructors
 * and method chains (`add`, `sub`, `multiplyScalar`, `normalize`, `dot`, `cross`, `length`, `set`, `lerp`,
 * `fromArray`, `toArray`, `fromBufferAttribute`, `applyQuaternion`, `applyEuler`, `setX/Y/Z`, etc.).
 */
export function lowerVec3Expression(node, ctx, bindings, localTypes = null, duckTypedParams = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node) return '[0, 0, 0]';

  const sub = (n, fallback = '0') => (n ? lowerMathSubExpr(n, ctx, bindings, localTypes, duckTypedParams) : fallback);

  if (ts.isNewExpression(node)) {
    const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
    if (ctor === 'Vector3') {
      const args = node.arguments ?? [];
      if (args.length === 0) return '[0, 0, 0]';
      if (args.length === 1) {
        if (ts.isSpreadElement(args[0])) {
          return `[...${sub(args[0].expression)}]`;
        }
        const v = sub(args[0]);
        return `[${v}, ${v}, ${v}]`;
      }
      if (args.some((a) => ts.isSpreadElement(a))) {
        return `[${args.map((a) => (ts.isSpreadElement(a) ? `...${sub(a.expression)}` : sub(a))).join(', ')}]`;
      }
      return `[${sub(args[0])}, ${sub(args[1])}, ${sub(args[2])}]`;
    }
    if (ctor === 'Vector2') {
      const args = node.arguments ?? [];
      if (args.length === 0) return '[0, 0]';
      if (args.length === 1) {
        if (ts.isSpreadElement(args[0])) {
          return `[...${sub(args[0].expression)}]`;
        }
        const v = sub(args[0]);
        return `[${v}, ${v}]`;
      }
      if (args.some((a) => ts.isSpreadElement(a))) {
        return `[${args.map((a) => (ts.isSpreadElement(a) ? `...${sub(a.expression)}` : sub(a))).join(', ')}]`;
      }
      return `[${sub(args[0])}, ${sub(args[1])}]`;
    }
    if (ctor === 'Vector4') {
      const args = node.arguments ?? [];
      if (args.length === 0) return '[0, 0, 0, 1]';
      if (args.length === 1 && ts.isSpreadElement(args[0])) {
        return `[...${sub(args[0].expression)}]`;
      }
      if (args.some((a) => ts.isSpreadElement(a))) {
        return `[${args.map((a) => (ts.isSpreadElement(a) ? `...${sub(a.expression)}` : sub(a))).join(', ')}]`;
      }
      return `[${sub(args[0])}, ${sub(args[1])}, ${sub(args[2])}, ${sub(args[3], '1')}]`;
    }
  }

  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
    const method = node.expression.name.text;
    const recv = node.expression.expression;
    const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
    const inExprStmt = ts.isExpressionStatement(node.parent);
    const unbraced = inExprStmt && isUnbracedControlFlowBody(ts, node.parent);

    if (recvType === 'Vector2') {
      const a = lowerVec3Expression(recv, ctx, bindings, localTypes, duckTypedParams);
      const args = node.arguments ?? [];
      const b = args[0] ? lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams) : null;
      if (method === 'normalize') return `((v) => { const l = Math.hypot(v[0], v[1]) || 1; return [v[0] / l, v[1] / l]; })(${a})`;
      if (method === 'length') return `Math.hypot(${a}[0], ${a}[1])`;
      if (method === 'lengthSq') return `(${a}[0] * ${a}[0] + ${a}[1] * ${a}[1])`;
      if (method === 'dot' && b) return `(${a}[0] * ${b}[0] + ${a}[1] * ${b}[1])`;
      if (method === 'add' && b) return `[${a}[0] + ${b}[0], ${a}[1] + ${b}[1]]`;
      if (method === 'sub' && b) return `[${a}[0] - ${b}[0], ${a}[1] - ${b}[1]]`;
      if (method === 'addVectors' && args.length >= 2) {
        const u = lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams);
        const v = lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams);
        return `[${u}[0] + ${v}[0], ${u}[1] + ${v}[1]]`;
      }
      if (method === 'subVectors' && args.length >= 2) {
        const u = lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams);
        const v = lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams);
        return `[${u}[0] - ${v}[0], ${u}[1] - ${v}[1]]`;
      }
      if (method === 'multiplyScalar' && args[0]) {
        const s = sub(args[0]);
        return `[${a}[0] * (${s}), ${a}[1] * (${s})]`;
      }
      if (method === 'divideScalar' && args[0]) {
        const s = sub(args[0]);
        return `[${a}[0] / (${s}), ${a}[1] / (${s})]`;
      }
      if (method === 'negate') return `[-${a}[0], -${a}[1]]`;
      if (method === 'addScaledVector' && args.length >= 2) {
        const s = sub(args[1]);
        return `[${a}[0] + ${b}[0] * (${s}), ${a}[1] + ${b}[1] * (${s})]`;
      }
      if (method === 'distanceTo' && b) return `Math.hypot(${a}[0] - ${b}[0], ${a}[1] - ${b}[1])`;
      if (method === 'lerp' && args.length >= 2) {
        const t = sub(args[1]);
        return `[${a}[0] + (${b}[0] - ${a}[0]) * (${t}), ${a}[1] + (${b}[1] - ${a}[1]) * (${t})]`;
      }
      if (method === 'setX' && args[0]) {
        const val = sub(args[0]);
        if (inExprStmt) return ts.isIdentifier(recv) ? `${a}[0] = ${val}` : `((v) => (v[0] = ${val}, v))(${a})`;
        return `((v) => [${val}, v[1]])(${a})`;
      }
      if (method === 'setY' && args[0]) {
        const val = sub(args[0]);
        if (inExprStmt) return ts.isIdentifier(recv) ? `${a}[1] = ${val}` : `((v) => (v[1] = ${val}, v))(${a})`;
        return `((v) => [v[0], ${val}])(${a})`;
      }
      if (method === 'setScalar' && args[0]) return `((_s) => [_s, _s])(${sub(args[0])})`;
      if (method === 'fromArray' && args[0]) {
        const arr = sub(args[0]);
        if (args[1]) return `((_a, _o) => [_a[_o], _a[_o + 1]])(${arr}, ${sub(args[1])})`;
        return `[${arr}[0], ${arr}[1]]`;
      }
      if (method === 'toArray') {
        if (args.length === 0) return `[${a}[0], ${a}[1]]`;
        const arr = sub(args[0]);
        if (args.length === 1) return `((_v, _t) => (_t[0] = _v[0], _t[1] = _v[1], _t))(${a}, ${arr})`;
        return `((_v, _t, _o) => (_t[_o] = _v[0], _t[_o + 1] = _v[1], _t))(${a}, ${arr}, ${sub(args[1])})`;
      }
      if (method === 'clone') return `[${a}[0], ${a}[1]]`;
      if (method === 'set' && args.length >= 2) {
        const x = sub(args[0]), y = sub(args[1]);
        if (inExprStmt) {
          return unbraced ? `(${a}[0] = ${x}, ${a}[1] = ${y})` : `${a}[0] = ${x}; ${a}[1] = ${y}`;
        }
        return `[${x}, ${y}]`;
      }
      if (method === 'copy' && b) {
        if (inExprStmt) {
          if (unbraced) return `(${a}[0] = ${b}[0], ${a}[1] = ${b}[1])`;
          return `${a}[0] = ${b}[0]; ${a}[1] = ${b}[1]`;
        }
        return `[${b}[0], ${b}[1]]`;
      }
    }

    if (recvType === 'Vector3') {
      const a = lowerVec3Expression(recv, ctx, bindings, localTypes, duckTypedParams);
      const args = node.arguments ?? [];
      const b = args[0] ? lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams) : null;
      if (method === 'add' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.add(${a}, ${b})`; }
      if (method === 'sub' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.sub(${a}, ${b})`; }
      if (method === 'addVectors' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.add(${lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams)})`;
      }
      if (method === 'subVectors' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.sub(${lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams)})`;
      }
      if (method === 'crossVectors' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.cross(${lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams)})`;
      }
      if (method === 'multiplyScalar' && args[0]) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.scale(${a}, ${sub(args[0])})`; }
      if (method === 'divideScalar' && args[0]) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.scale(${a}, 1 / (${sub(args[0])}))`; }
      if (method === 'multiply' && b) return `((_u, _v) => [_u[0] * _v[0], _u[1] * _v[1], _u[2] * _v[2]])(${a}, ${b})`;
      if (method === 'negate') { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.scale(${a}, -1)`; }
      if (method === 'dot' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.dot(${a}, ${b})`; }
      if (method === 'cross' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.cross(${a}, ${b})`; }
      if (method === 'length') { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.len(${a})`; }
      if (method === 'lengthSq') return `((_v) => _v[0] * _v[0] + _v[1] * _v[1] + _v[2] * _v[2])(${a})`;
      if (method === 'distanceTo' && b) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.dist(${a}, ${b})`; }
      if (method === 'distanceToSquared' && b) return `((_u, _v) => { const _dx = _u[0] - _v[0], _dy = _u[1] - _v[1], _dz = _u[2] - _v[2]; return _dx * _dx + _dy * _dy + _dz * _dz; })(${a}, ${b})`;
      if (method === 'normalize') { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.normalize(${a})`; }
      if (method === 'lerp' && args.length >= 2) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.lerp(${a}, ${b}, ${sub(args[1])})`; }
      if (method === 'lerpVectors' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'vec3');
        return `vec3.lerp(${lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams)}, ${sub(args[2])})`;
      }
      if (method === 'addScaledVector' && args.length >= 2) { addImport(ctx, '@gelatin/engine', 'vec3'); return `vec3.add(${a}, vec3.scale(${b}, ${sub(args[1])}))`; }
      if (method === 'setX' && args[0]) {
        const val = sub(args[0]);
        if (inExprStmt) return ts.isIdentifier(recv) ? `${a}[0] = ${val}` : `((v) => (v[0] = ${val}, v))(${a})`;
        return `((v) => [${val}, v[1], v[2]])(${a})`;
      }
      if (method === 'setY' && args[0]) {
        const val = sub(args[0]);
        if (inExprStmt) return ts.isIdentifier(recv) ? `${a}[1] = ${val}` : `((v) => (v[1] = ${val}, v))(${a})`;
        return `((v) => [v[0], ${val}, v[2]])(${a})`;
      }
      if (method === 'setZ' && args[0]) {
        const val = sub(args[0]);
        if (inExprStmt) return ts.isIdentifier(recv) ? `${a}[2] = ${val}` : `((v) => (v[2] = ${val}, v))(${a})`;
        return `((v) => [v[0], v[1], ${val}])(${a})`;
      }
      if (method === 'setScalar' && args[0]) return `((_s) => [_s, _s, _s])(${sub(args[0])})`;
      if (method === 'min' && b) return `((_u, _v) => [Math.min(_u[0], _v[0]), Math.min(_u[1], _v[1]), Math.min(_u[2], _v[2])])(${a}, ${b})`;
      if (method === 'max' && b) return `((_u, _v) => [Math.max(_u[0], _v[0]), Math.max(_u[1], _v[1]), Math.max(_u[2], _v[2])])(${a}, ${b})`;
      if (method === 'clone') return `[...${a}]`;
      if (method === 'applyMatrix4' && args[0]) { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.transformPoint(${sub(args[0])}, ${a})`; }
      if (method === 'applyQuaternion' && args[0]) {
        const q = lowerQuatExpression(args[0], ctx, bindings, localTypes, duckTypedParams) ?? sub(args[0]);
        return emitRotateVecByQuat(a, q);
      }
      if (method === 'applyEuler' && args[0]) {
        let qExpr;
        if (ts.isNewExpression(args[0]) && resolveThreeCtorName(args[0].expression, ts, checker, bindings) === 'Euler') {
          const eArgs = args[0].arguments ?? [];
          const rx = eArgs[0] ? sub(eArgs[0]) : '0';
          const ry = eArgs[1] ? sub(eArgs[1]) : '0';
          const rz = eArgs[2] ? sub(eArgs[2]) : '0';
          const ord = eArgs[3] && ts.isStringLiteral(eArgs[3]) ? eArgs[3].text : 'XYZ';
          qExpr = lowerEulerToQuatExpression(rx, ry, rz, ord, ctx);
        } else {
          qExpr = sub(args[0]);
        }
        return emitRotateVecByQuat(a, qExpr);
      }
      if (method === 'fromArray' && args[0]) {
        const arr = sub(args[0]);
        if (args[1]) return `((_a, _o) => [_a[_o], _a[_o + 1], _a[_o + 2]])(${arr}, ${sub(args[1])})`;
        return `[${arr}[0], ${arr}[1], ${arr}[2]]`;
      }
      if (method === 'toArray') {
        if (args.length === 0) return `[...${a}]`;
        const arr = sub(args[0]);
        if (args.length === 1) return `((_v, _t) => (_t[0] = _v[0], _t[1] = _v[1], _t[2] = _v[2], _t))(${a}, ${arr})`;
        return `((_v, _t, _o) => (_t[_o] = _v[0], _t[_o + 1] = _v[1], _t[_o + 2] = _v[2], _t))(${a}, ${arr}, ${sub(args[1])})`;
      }
      if (method === 'fromBufferAttribute' && args.length >= 2) {
        return `((_a, _i) => [_a[_i * 3], _a[_i * 3 + 1], _a[_i * 3 + 2]])(${sub(args[0])}, ${sub(args[1])})`;
      }
      if (method === 'getComponent' && args[0]) return `${a}[${sub(args[0])}]`;
      if (method === 'setComponent' && args.length >= 2) return `((_v) => (_v[${sub(args[0])}] = ${sub(args[1])}, _v))(${a})`;
      if (method === 'setFromMatrixPosition' && args[0]) {
        const m = sub(args[0]);
        return `[${m}[12], ${m}[13], ${m}[14]]`;
      }
      if (method === 'set' && args.length >= 3) {
        const x = sub(args[0]), y = sub(args[1]), z = sub(args[2]);
        if (inExprStmt) {
          return unbraced ? `(${a}[0] = ${x}, ${a}[1] = ${y}, ${a}[2] = ${z})` : `${a}[0] = ${x}; ${a}[1] = ${y}; ${a}[2] = ${z}`;
        }
        return `[${x}, ${y}, ${z}]`;
      }
      if (method === 'copy' && b) {
        if (inExprStmt) {
          if (unbraced) return `(${a}[0] = ${b}[0], ${a}[1] = ${b}[1], ${a}[2] = ${b}[2])`;
          return `${a}[0] = ${b}[0]; ${a}[1] = ${b}[1]; ${a}[2] = ${b}[2]`;
        }
        return `[...${b}]`;
      }
    }
  }

  if (ts.isCallExpression(node) && node.arguments && node.arguments.length > 0) {
    const rawArgs = node.arguments.map((a) => a.getText(sourceFile));
    const lowArgs = node.arguments.map((a) => lowerMathSubExpr(a, ctx, bindings, localTypes, duckTypedParams));
    if (lowArgs.some((v, idx) => v !== rawArgs[idx])) {
      return `${node.expression.getText(sourceFile)}(${lowArgs.join(', ')})`;
    }
  }
  return node.getText(sourceFile);
}

/** Pure, composable lowerer for `Quaternion` constructors and chained ops. */
export function lowerQuatExpression(node, ctx, bindings, localTypes = null, duckTypedParams = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node) return null;
  const sub = (n, fallback = '0') => (n ? lowerMathSubExpr(n, ctx, bindings, localTypes, duckTypedParams) : fallback);

  if (ts.isNewExpression(node)) {
    const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
    if (ctor === 'Quaternion') {
      const args = node.arguments ?? [];
      return args.length >= 4
        ? `[${sub(args[0])}, ${sub(args[1])}, ${sub(args[2])}, ${sub(args[3], '1')}]`
        : '[0, 0, 0, 1]';
    }
  }

  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
    const method = node.expression.name.text;
    const recv = node.expression.expression;
    const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
    if (recvType === 'Quaternion') {
      const q = lowerQuatExpression(recv, ctx, bindings, localTypes, duckTypedParams) ?? recv.getText(sourceFile);
      const args = node.arguments ?? [];
      if (method === 'normalize') {
        addImport(ctx, '@gelatin/engine', 'quatNormalize');
        return `quatNormalize(${q})`;
      }
      if (method === 'slerp' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'quatSlerp');
        const q2 = lowerQuatExpression(args[0], ctx, bindings, localTypes, duckTypedParams) ?? sub(args[0]);
        return `quatSlerp(${q}, ${q2}, ${sub(args[1])})`;
      }
      if (method === 'setFromEuler' && args.length >= 1) {
        if (ts.isNewExpression(args[0]) && resolveThreeCtorName(args[0].expression, ts, checker, bindings) === 'Euler') {
          const eArgs = args[0].arguments ?? [];
          const rx = eArgs[0] ? sub(eArgs[0]) : '0';
          const ry = eArgs[1] ? sub(eArgs[1]) : '0';
          const rz = eArgs[2] ? sub(eArgs[2]) : '0';
          const ord = eArgs[3] && ts.isStringLiteral(eArgs[3]) ? eArgs[3].text : 'XYZ';
          return lowerEulerToQuatExpression(rx, ry, rz, ord, ctx);
        }
        const argType = resolveExprThreeType(args[0], ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
        const eText = sub(args[0]);
        if (argType === 'Euler') return `[...${eText}]`;
        return lowerEulerToQuatExpression(`${eText}[0]`, `${eText}[1]`, `${eText}[2]`, 'XYZ', ctx);
      }
      if (method === 'setFromAxisAngle' && args.length >= 2) {
        const axis = lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams);
        const angle = sub(args[1]);
        return `((_ax, _a) => { const _h = (_a) * 0.5, _s = Math.sin(_h); return [_ax[0] * _s, _ax[1] * _s, _ax[2] * _s, Math.cos(_h)]; })(${axis}, ${angle})`;
      }
      if (method === 'setFromRotationMatrix' && args.length >= 1) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        const matExpr = lowerMat4Expression(args[0], ctx, bindings, localTypes, duckTypedParams) ?? sub(args[0]);
        return `mat4.decompose(${matExpr}).quat`;
      }
      if (method === 'setFromUnitVectors' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'quatNormalize');
        const u = lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams);
        const v = lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams);
        return `((_u, _v) => { const _r = _u[0] * _v[0] + _u[1] * _v[1] + _u[2] * _v[2] + 1; if (_r < 1e-6) return Math.abs(_u[0]) > Math.abs(_u[2]) ? quatNormalize([-_u[1], _u[0], 0, 0]) : quatNormalize([0, -_u[2], _u[1], 0]); return quatNormalize([_u[1] * _v[2] - _u[2] * _v[1], _u[2] * _v[0] - _u[0] * _v[2], _u[0] * _v[1] - _u[1] * _v[0], _r]); })(${u}, ${v})`;
      }
      if (method === 'clone') return `[...${q}]`;
      if (method === 'copy' && args[0]) return `[...${lowerQuatExpression(args[0], ctx, bindings, localTypes, duckTypedParams) ?? sub(args[0])}]`;
      if (method === 'invert') return `((_q) => [-_q[0], -_q[1], -_q[2], _q[3]])(${q})`;
      if (method === 'multiply' && args[0]) {
        const b = lowerQuatExpression(args[0], ctx, bindings, localTypes, duckTypedParams) ?? sub(args[0]);
        return `((_a, _b) => [_a[3] * _b[0] + _a[0] * _b[3] + _a[1] * _b[2] - _a[2] * _b[1], _a[3] * _b[1] - _a[0] * _b[2] + _a[1] * _b[3] + _a[2] * _b[0], _a[3] * _b[2] + _a[0] * _b[1] - _a[1] * _b[0] + _a[2] * _b[3], _a[3] * _b[3] - _a[0] * _b[0] - _a[1] * _b[1] - _a[2] * _b[2]])(${q}, ${b})`;
      }
      if (method === 'premultiply' && args[0]) {
        const b = lowerQuatExpression(args[0], ctx, bindings, localTypes, duckTypedParams) ?? sub(args[0]);
        return `((_a, _b) => [_a[3] * _b[0] + _a[0] * _b[3] + _a[1] * _b[2] - _a[2] * _b[1], _a[3] * _b[1] - _a[0] * _b[2] + _a[1] * _b[3] + _a[2] * _b[0], _a[3] * _b[2] + _a[0] * _b[1] - _a[1] * _b[0] + _a[2] * _b[3], _a[3] * _b[3] - _a[0] * _b[0] - _a[1] * _b[1] - _a[2] * _b[2]])(${b}, ${q})`;
      }
      if (method === 'fromArray' && args[0]) {
        const arr = sub(args[0]);
        if (args[1]) return `((_a, _o) => [_a[_o], _a[_o + 1], _a[_o + 2], _a[_o + 3]])(${arr}, ${sub(args[1])})`;
        return `[${arr}[0], ${arr}[1], ${arr}[2], ${arr}[3]]`;
      }
      if (method === 'toArray') {
        if (args.length === 0) return `[...${q}]`;
        const arr = sub(args[0]);
        if (args.length === 1) return `((_q, _t) => (_t[0] = _q[0], _t[1] = _q[1], _t[2] = _q[2], _t[3] = _q[3], _t))(${q}, ${arr})`;
        return `((_q, _t, _o) => (_t[_o] = _q[0], _t[_o + 1] = _q[1], _t[_o + 2] = _q[2], _t[_o + 3] = _q[3], _t))(${q}, ${arr}, ${sub(args[1])})`;
      }
    }
  }
  return null;
}

/** Lower `Matrix4` constructor or method call into `@gelatin/engine` `mat4.*`. */
export function lowerMat4Expression(node, ctx, bindings, localTypes = null, duckTypedParams = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node) return null;
  const sub = (n, fallback = '0') => (n ? lowerMathSubExpr(n, ctx, bindings, localTypes, duckTypedParams) : fallback);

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
    const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
    if (recvType === 'Matrix4') {
      const m = lowerMat4Expression(recv, ctx, bindings, localTypes, duckTypedParams) ?? recv.getText(sourceFile);
      const args = node.arguments ?? [];
      if (method === 'identity') { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.identity(${m})`; }
      if (method === 'multiplyMatrices' && args.length >= 2) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.multiply(${sub(args[0])}, ${sub(args[1])}, ${m})`;
      }
      if (method === 'multiply' && args.length >= 1) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.multiply(${m}, ${sub(args[0])}, ${m})`;
      }
      if (method === 'invert') { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.invert(${m}, ${m})`; }
      if (method === 'compose' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        const p = lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams);
        const q = lowerQuatExpression(args[1], ctx, bindings, localTypes, duckTypedParams) ?? sub(args[1]);
        const s = lowerVec3Expression(args[2], ctx, bindings, localTypes, duckTypedParams);
        return `mat4.compose(${p}, ${q}, ${s}, ${m})`;
      }
      if (method === 'decompose') { addImport(ctx, '@gelatin/engine', 'mat4'); return `mat4.decompose(${m})`; }
      if (method === 'makeTranslation' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS([${sub(args[0])}, ${sub(args[1])}, ${sub(args[2])}], null, null, null, ${m})`;
      }
      if (method === 'makeScale' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, null, [${sub(args[0])}, ${sub(args[1])}, ${sub(args[2])}], null, ${m})`;
      }
      if (method === 'makeRotationX' && args[0]) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, [${sub(args[0])}, 0, 0], null, null, ${m})`;
      }
      if (method === 'makeRotationY' && args[0]) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, [0, ${sub(args[0])}, 0], null, null, ${m})`;
      }
      if (method === 'makeRotationZ' && args[0]) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.fromTRS(null, [0, 0, ${sub(args[0])}], null, null, ${m})`;
      }
      if (method === 'makeRotationFromEuler' && args[0]) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        const qExpr = sub(args[0]);
        return `mat4.compose([0, 0, 0], ${qExpr}, [1, 1, 1], ${m})`;
      }
      if (method === 'makeBasis' && args.length >= 3) {
        const bx = lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams);
        const by = lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams);
        const bz = lowerVec3Expression(args[2], ctx, bindings, localTypes, duckTypedParams);
        return `((_m, _x, _y, _z) => (_m[0]=_x[0],_m[1]=_x[1],_m[2]=_x[2],_m[3]=0,_m[4]=_y[0],_m[5]=_y[1],_m[6]=_y[2],_m[7]=0,_m[8]=_z[0],_m[9]=_z[1],_m[10]=_z[2],_m[11]=0,_m[12]=0,_m[13]=0,_m[14]=0,_m[15]=1,_m))(${m}, ${bx}, ${by}, ${bz})`;
      }
      if (method === 'copy' && args[0]) return `(${m}.set(${sub(args[0])}), ${m})`;
      if (method === 'lookAt' && args.length >= 3) {
        addImport(ctx, '@gelatin/engine', 'mat4');
        return `mat4.lookAt(${lowerVec3Expression(args[0], ctx, bindings, localTypes, duckTypedParams)}, ${lowerVec3Expression(args[1], ctx, bindings, localTypes, duckTypedParams)}, ${lowerVec3Expression(args[2], ctx, bindings, localTypes, duckTypedParams)}, ${m})`;
      }
      if (method === 'clone') return `Float32Array.from(${m})`;
    }
  }
  return null;
}

function getChainRootIdentifier(ts, callNode) {
  let cur = callNode;
  while (ts.isCallExpression(cur) && ts.isPropertyAccessExpression(cur.expression)) {
    cur = cur.expression.expression;
  }
  return ts.isIdentifier(cur) ? cur : null;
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
  ['Plane', '[number, number, number, number]'],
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

const COLOR_CHANNEL_INDEX = { r: 0, g: 1, b: 2 };
const VEC_CHANNEL_INDEX = { x: 0, y: 1, z: 2, w: 3 };
const VEC_CHANNEL_TYPES = new Set(['Vector2', 'Vector3', 'Vector4', 'Quaternion']);

/**
 * Checks whether `arrLit` is a string-literal channel array like `['r', 'g', 'b']`,
 * `['x', 'y', 'z']`, `['x', 'y']`, or `['x', 'y', 'z', 'w']`.
 * Returns `{ family: 'color'|'vec', indices: number[], maxIdx: number }` or `null`.
 */
function parseChannelArrayLiteral(ts, arrLit) {
  if (!arrLit || !ts.isArrayLiteralExpression(arrLit) || arrLit.elements.length < 2) return null;
  const keys = [];
  for (const el of arrLit.elements) {
    if (!ts.isStringLiteral(el) && !ts.isNoSubstitutionTemplateLiteral(el)) return null;
    keys.push(el.text);
  }
  if (keys.every((k) => COLOR_CHANNEL_INDEX[k] !== undefined)) {
    const indices = keys.map((k) => COLOR_CHANNEL_INDEX[k]);
    return { family: 'color', indices, maxIdx: Math.max(...indices) };
  }
  if (keys.every((k) => VEC_CHANNEL_INDEX[k] !== undefined)) {
    const indices = keys.map((k) => VEC_CHANNEL_INDEX[k]);
    return { family: 'vec', indices, maxIdx: Math.max(...indices) };
  }
  return null;
}

/**
 * Inspects a loop/callback body to confirm `loopVarName` indexes ONLY lowered Three.js
 * Color/Vector objects matching `chanInfo.family`, returning `{ matched: boolean, colorVars: Set<string> }`.
 */
function analyzeChannelLoopUsage(ts, bodyNode, loopVarName, chanInfo, checker, bindings, localTypes, duckTypedParams, sourceFile) {
  let matchedThreeCount = 0;
  let nonThreeCount = 0;
  const colorVars = new Set();

  const walk = (n) => {
    if (ts.isElementAccessExpression(n) && n.argumentExpression && ts.isIdentifier(n.argumentExpression) && n.argumentExpression.text === loopVarName) {
      const target = n.expression;
      const t = resolveExprThreeType(target, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
      if (chanInfo.family === 'color') {
        if (t === 'Color') {
          matchedThreeCount++;
          if (ts.isIdentifier(target)) colorVars.add(target.text);
        } else {
          nonThreeCount++;
        }
      } else if (chanInfo.family === 'vec') {
        const limit = t === 'Vector2' ? 2 : t === 'Vector3' ? 3 : (t === 'Vector4' || t === 'Quaternion') ? 4 : 0;
        if (VEC_CHANNEL_TYPES.has(t) && chanInfo.maxIdx < limit) {
          matchedThreeCount++;
        } else {
          nonThreeCount++;
        }
      }
    }
    ts.forEachChild(n, walk);
  };
  walk(bodyNode);

  return { matched: matchedThreeCount > 0 && nonThreeCount === 0, colorVars };
}

/**
 * Tier-1 Scene, Renderer, Camera, OrbitControls, Multi-Viewport & Math AST Lowerer.
 */
export function lowerSceneMath(ctx) {
  const { sourceFile, ts, checker } = ctx;
  const bindings = getThreeBindingInfo(sourceFile, ts);
  const duckTypedParams = getDuckTypedParamsForFile(ctx);
  const localTypes = collectLocalThreeTypes(sourceFile, ts, checker, bindings, duckTypedParams);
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
    channelLoopsLowered: 0,
  };

  // Detect renderer + scene + camera + loop variables with lexical scope & declaration order
  // so `new WebGLRenderer(...)` + `setAnimationLoop(fn)` collapses cleanly into `mountViewer(...)`
  // WITHOUT ever hoisting `mountViewer` into a Temporal Dead Zone (TDZ) before `scene` or `camera`!
  const rendererInfo = new Map(); // rendererVar -> { containerExpr, sceneVar, cameraVar, scope, varStmt, declPos, ... }
  const sceneDecls = new Map();   // sceneVar -> { name, scope, varStmt, declPos, stmtEnd }
  const cameraDecls = new Map();  // cameraVar -> { name, scope, varStmt, declPos, stmtEnd }
  const colorConstDecls = new Map(); // colorVar -> { varStmt, declList }
  const reassignedColorVars = new Set();
  const channelIndexedColorVars = new Set();
  const channelLoopRewrites = new Map(); // ArrayLiteralExpression -> `[0, 1, 2]` replacement string

  const enclosingScopeOf = (node) => {
    let cur = node?.parent;
    while (cur) {
      if (ts.isBlock(cur) || ts.isSourceFile(cur) || ts.isModuleBlock(cur)) return cur;
      cur = cur.parent;
    }
    return sourceFile;
  };
  const enclosingVarStmtOf = (varDecl) => {
    const list = varDecl?.parent;
    const stmt = list?.parent;
    if (stmt && ts.isVariableStatement(stmt)) return stmt;
    return null;
  };
  const lineIndentAt = (pos) => {
    const text = sourceFile.getFullText();
    let i = pos;
    while (i > 0 && text[i - 1] !== '\n' && text[i - 1] !== '\r') i--;
    let j = i;
    while (j < pos && (text[j] === ' ' || text[j] === '\t')) j++;
    return text.slice(i, j);
  };
  const isScopeVisibleFrom = (declScope, useScope) => {
    let cur = useScope;
    while (cur) {
      if (cur === declScope) return true;
      cur = cur.parent;
    }
    return false;
  };
  const findVisibleDecl = (preferredName, declMap, targetScope) => {
    if (preferredName && declMap.has(preferredName)) {
      const entry = declMap.get(preferredName);
      if (isScopeVisibleFrom(entry.scope, targetScope)) return entry;
    }
    let sameScopeMatch = null;
    let outerMatch = null;
    for (const entry of declMap.values()) {
      if (entry.scope === targetScope) {
        if (!sameScopeMatch) sameScopeMatch = entry;
      } else if (isScopeVisibleFrom(entry.scope, targetScope)) {
        if (!outerMatch) outerMatch = entry;
      }
    }
    return sameScopeMatch ?? outerMatch;
  };

  const preScan = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer && ts.isNewExpression(node.initializer)) {
      const ctor = resolveThreeCtorName(node.initializer.expression, ts, checker, bindings);
      const scope = enclosingScopeOf(node);
      const varStmt = enclosingVarStmtOf(node);
      const declPos = varStmt ? varStmt.getStart(sourceFile) : node.getStart(sourceFile);
      const stmtEnd = varStmt ? varStmt.getEnd() : node.getEnd();
      if (ctor === 'Scene' && !sceneDecls.has(node.name.text)) {
        sceneDecls.set(node.name.text, { name: node.name.text, scope, varStmt, declPos, stmtEnd });
      }
      if ((ctor === 'PerspectiveCamera' || ctor === 'OrthographicCamera') && !cameraDecls.has(node.name.text)) {
        cameraDecls.set(node.name.text, { name: node.name.text, scope, varStmt, declPos, stmtEnd });
      }
      if (ctor === 'Color' && varStmt && varStmt.declarationList.declarations.length === 1 && (varStmt.declarationList.flags & ts.NodeFlags.Const)) {
        colorConstDecls.set(node.name.text, { varStmt, declList: varStmt.declarationList });
      }
      if (ctor === 'WebGLRenderer' || ctor === 'WebGPURenderer') {
        const arg0 = node.initializer.arguments?.[0];
        const canvasExpr = getObjectProp(ts, arg0, 'canvas');
        const aaExpr = getObjectProp(ts, arg0, 'antialias');
        const alphaExpr = getObjectProp(ts, arg0, 'alpha');
        const tsExpr = getObjectProp(ts, arg0, 'trackTimestamp') ?? getObjectProp(ts, arg0, 'timestampQueries');
        rendererInfo.set(node.name.text, {
          varName: node.name.text,
          ctor,
          node: node.initializer,
          varDecl: node,
          varStmt,
          scope,
          declPos,
          stmtEnd,
          indent: lineIndentAt(declPos),
          containerExpr: canvasExpr ? canvasExpr.getText(sourceFile) : 'document.body',
          antialiasExpr: aaExpr ? aaExpr.getText(sourceFile) : null,
          alphaEnabled: alphaExpr ? alphaExpr.getText(sourceFile) === 'true' : null,
          timestampQueries: tsExpr ? tsExpr.getText(sourceFile) === 'true' : null,
          drsEnabled: null,
          sceneVar: null,
          cameraVar: null,
          tickFnText: null,
          shadowsEnabled: null,
          toneMapping: null,
          boilerplateStmts: [],
        });
      }
    }
    // Detect `for (const c of ['r', 'g', 'b']) col[c] = ...` / `['x', 'y', 'z']` / `['x', 'y']` dynamic channel loops
    if (ts.isForOfStatement(node) && ts.isArrayLiteralExpression(node.expression)) {
      const chanInfo = parseChannelArrayLiteral(ts, node.expression);
      if (chanInfo) {
        let loopVar = null;
        if (ts.isVariableDeclarationList(node.initializer) && node.initializer.declarations.length === 1 && ts.isIdentifier(node.initializer.declarations[0].name)) {
          loopVar = node.initializer.declarations[0].name.text;
        } else if (ts.isIdentifier(node.initializer)) {
          loopVar = node.initializer.text;
        }
        if (loopVar) {
          const usage = analyzeChannelLoopUsage(ts, node.statement, loopVar, chanInfo, checker, bindings, localTypes, duckTypedParams, sourceFile);
          if (usage.matched) {
            channelLoopRewrites.set(node.expression, `[${chanInfo.indices.join(', ')}]`);
            for (const cv of usage.colorVars) channelIndexedColorVars.add(cv);
          }
        }
      }
    }
    // Also detect `['r', 'g', 'b'].forEach((c) => { col[c] = ...; })` / `.map((k) => v[k])`
    if (
      ts.isCallExpression(node) &&
      ts.isPropertyAccessExpression(node.expression) &&
      (node.expression.name.text === 'forEach' || node.expression.name.text === 'map') &&
      ts.isArrayLiteralExpression(node.expression.expression) &&
      node.arguments.length >= 1 &&
      (ts.isArrowFunction(node.arguments[0]) || ts.isFunctionExpression(node.arguments[0]))
    ) {
      const arrNode = node.expression.expression;
      const fnArg = node.arguments[0];
      const chanInfo = parseChannelArrayLiteral(ts, arrNode);
      const param0 = fnArg.parameters?.[0];
      if (chanInfo && param0 && ts.isIdentifier(param0.name)) {
        const usage = analyzeChannelLoopUsage(ts, fnArg.body, param0.name.text, chanInfo, checker, bindings, localTypes, duckTypedParams, sourceFile);
        if (usage.matched) {
          channelLoopRewrites.set(arrNode, `[${chanInfo.indices.join(', ')}]`);
          for (const cv of usage.colorVars) channelIndexedColorVars.add(cv);
        }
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
        if (method === 'setPixelRatio') {
          const argText = args[0]?.getText(sourceFile) ?? '';
          // Static DPR initialization (`window.devicePixelRatio`) is handled natively by `mountViewer`;
          // dynamic resolution scaling (`renderer.setPixelRatio(drsScale)` / `0.75`) lowers to `setDrsScale(...)`!
          if (!argText || /devicePixelRatio/i.test(argText)) {
            info.boilerplateStmts.push(node);
          } else {
            info.drsEnabled = true;
          }
        } else if (method === 'setSize' || method === 'setScissorTest' || method === 'setScissor') {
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
      // Track bare-statement Color mutations (e.g. `c.setHex(h);`) so `const c` widens safely to `let c`
      const recvTypeStmt = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
      if (recvTypeStmt === 'Color' && COLOR_CHAIN_METHODS.has(method)) {
        const root = getChainRootIdentifier(ts, node.expression);
        if (root) reassignedColorVars.add(root.text);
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
          if (/NoToneMapping/i.test(rhsText)) info.toneMapping = 'none';
          else if (/ACES/i.test(rhsText)) info.toneMapping = 'aces';
          else if (/AgX/i.test(rhsText)) info.toneMapping = 'agx';
          else if (/Neutral/i.test(rhsText)) info.toneMapping = 'neutral';
          info.boilerplateStmts.push(node);
        } else if (lhs.name.text === 'outputColorSpace' || lhs.name.text === 'toneMappingExposure' || lhs.name.text === 'localClippingEnabled') {
          info.boilerplateStmts.push(node);
        }
      } else if (
        lhs.name.text === 'trackTimestamp' &&
        ts.isPropertyAccessExpression(lhs.expression) &&
        lhs.expression.name.text === 'backend' &&
        ts.isIdentifier(lhs.expression.expression) &&
        rendererInfo.has(lhs.expression.expression.text)
      ) {
        const info = rendererInfo.get(lhs.expression.expression.text);
        info.timestampQueries = rhsText === 'true';
        info.boilerplateStmts.push(node);
      } else if (
        ts.isPropertyAccessExpression(lhs.expression) &&
        lhs.expression.name.text === 'shadowMap' &&
        ts.isIdentifier(lhs.expression.expression) &&
        rendererInfo.has(lhs.expression.expression.text)
      ) {
        const info = rendererInfo.get(lhs.expression.expression.text);
        if (lhs.name.text === 'enabled') {
          info.shadowsEnabled = rhsText === 'true';
          info.boilerplateStmts.push(node);
        } else if (lhs.name.text === 'autoUpdate') {
          info.shadowAutoUpdate = rhsText;
          info.boilerplateStmts.push(node);
        } else if (lhs.name.text === 'type') {
          info.boilerplateStmts.push(node);
        }
        // Note: `renderer.shadowMap.needsUpdate = true` is intentionally NOT stripped so `tier1-geom-mat.mjs` lowers it to `viewer.invalidateSunShadow()`!
      }
    }
    ts.forEachChild(node, preScan);
  };
  preScan(sourceFile);

  // Widen `const c = new THREE.Color(...)` -> `let c = ...` when bare `c.setHex(...)` reassignments occur
  for (const cVar of reassignedColorVars) {
    const info = colorConstDecls.get(cVar);
    if (!info) continue;
    const dlStart = info.declList.getStart(sourceFile);
    if (sourceFile.getFullText().slice(dlStart, dlStart + 5) === 'const') {
      emitPatch(ctx, dlStart, dlStart + 5, 'let', `color-widen-const:${cVar}`);
    }
  }

  // Track which variables were lowered as `WebGLRenderer`/`WebGPURenderer` so `renderer.setViewport` knows the viewer var name
  const viewerVarNames = new Set(rendererInfo.keys());
  const cameraVarNames = new Set(cameraDecls.keys());
  const defaultViewerVar = rendererInfo.size === 1 ? [...rendererInfo.keys()][0] : 'viewer';

  const visit = (node) => {
    // 0. Remove pure Three.js constructor alias statements (`const V = T.Vector3;`, `const { Vector3 } = T;`)
    if (bindings.aliasStmts?.has(node)) {
      emitRemoveLine(ctx, node.getStart(sourceFile), node.getEnd(), 'remove-three-ctor-alias');
      return;
    }

    // 0b. Dynamic channel-loop array rewrites (`['r', 'g', 'b']` -> `[0, 1, 2]`, `['x', 'y', 'z']` -> `[0, 1, 2]`)
    if (channelLoopRewrites.has(node)) {
      const rep = channelLoopRewrites.get(node);
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'channel-loop->numeric-indices')) {
        stats.channelLoopsLowered++;
        return;
      }
    }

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

    // 2b. `renderer.clippingPlanes = [...]` -> `viewer.setClipPlanes([...])` & `renderer.localClippingEnabled = ...` strip
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left)
    ) {
      const lhs = node.expression.left;
      const recv = lhs.expression;
      const recvText = recv.getText(sourceFile);
      const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
      const isRendererRecv =
        recvType === 'WebGLRenderer' ||
        recvType === 'WebGPURenderer' ||
        viewerVarNames.has(recvText) ||
        recvText === 'renderer' ||
        recvText === 'viewer';
      if (isRendererRecv && lhs.name.text === 'clippingPlanes') {
        const planesExpr = lowerMathSubExpr(node.expression.right, ctx, bindings, localTypes, duckTypedParams);
        const targetVar = viewerVarNames.has(recvText) ? recvText : (recvText === 'renderer' ? 'viewer' : recvText);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${targetVar}.setClipPlanes(${planesExpr});`, 'renderer.clippingPlanes->setClipPlanes')) {
          stats.viewportsLowered++;
          return;
        }
      }
      if (isRendererRecv && lhs.name.text === 'localClippingEnabled') {
        emitRemoveLine(ctx, node.getStart(sourceFile), node.getEnd(), 'remove-localClippingEnabled');
        return;
      }
    }

    // 3. `renderer.setViewport(x, y, w, h)` -> `viewer.setViews([{ rect: [...] }])`
    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
      const method = node.expression.name.text;
      const recv = node.expression.expression;
      const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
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

      // Dynamic `renderer.setPixelRatio(scale)` (non-DPR) / `renderer.setDrsScale(scale)` -> viewport sub-rect `setDrsScale(scale)`
      if (
        (method === 'setPixelRatio' || method === 'setDrsScale') &&
        (recvType === 'WebGLRenderer' || recvType === 'WebGPURenderer' || viewerVarNames.has(recvText)) &&
        args.length >= 1 &&
        !/devicePixelRatio/i.test(args[0].getText(sourceFile))
      ) {
        const scaleArg = lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams);
        const rep = `${recvText}.renderer?.setDrsScale?.(${scaleArg})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'setPixelRatio->setDrsScale')) {
          stats.viewportsLowered++;
          return;
        }
      }

      // `renderer.getDrawingBufferSize(new Vector2())` -> `[renderer.canvas.width, renderer.canvas.height]`
      if (
        method === 'getDrawingBufferSize' &&
        (recvType === 'WebGLRenderer' || recvType === 'WebGPURenderer' || viewerVarNames.has(recvText) ||
          (args[0] && resolveExprThreeType(args[0], ts, checker, bindings, localTypes, duckTypedParams, sourceFile) === 'Vector2'))
      ) {
        const rep = `[${recvText}.canvas.width, ${recvText}.canvas.height]`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'getDrawingBufferSize->canvasSize')) {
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

      // `Vector2` / `Vector3` chained method calls (only at the outermost call of a chain!)
      const parentIsChained = ts.isPropertyAccessExpression(node.parent) && ts.isCallExpression(node.parent.parent) && node.parent.parent.expression === node.parent;
      if ((recvType === 'Vector2' || recvType === 'Vector3') && !parentIsChained) {
        let lowered = lowerVec3Expression(node, ctx, bindings, localTypes, duckTypedParams);
        if (lowered !== node.getText(sourceFile)) {
          // Bare mutating statement on a Vector3/Vector2 identifier (e.g. `z.normalize();`, `z.crossVectors(a, b);`,
          // `y.copy(dir).normalize();`): write components back into root array in-place (works on `const` AND unbraced `if/else`!)
          if (ts.isExpressionStatement(node.parent) && VEC_CHAIN_METHODS.has(method)) {
            const root = getChainRootIdentifier(ts, node);
            const alreadyInPlace =
              root === recv &&
              (method === 'set' || method === 'copy' || method === 'setX' || method === 'setY' || method === 'setZ' || method === 'setComponent');
            if (root && !alreadyInPlace) {
              const rName = root.text;
              lowered = recvType === 'Vector2'
                ? `((_r) => (${rName}[0] = _r[0], ${rName}[1] = _r[1]))(${lowered})`
                : `((_r) => (${rName}[0] = _r[0], ${rName}[1] = _r[1], ${rName}[2] = _r[2]))(${lowered})`;
            }
          }
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowered, `${recvType === 'Vector2' ? 'vec2' : 'vec3'}.${method}`)) {
            stats.mathOpsLowered++;
            return;
          }
        } else if (ts.isIdentifier(recv) && resolveDuckTypedParamType(recv, sourceFile, duckTypedParams)) {
          addDiagnostic(ctx, 'warn', 'duck-typed-unlowered-method', `Duck-typed ${recvType} parameter "${recv.text}" calls unlowered method .${method}()`, node);
        }
      }

      // `Matrix4` method calls
      if (recvType === 'Matrix4' && !parentIsChained) {
        const lowered = lowerMat4Expression(node, ctx, bindings, localTypes, duckTypedParams);
        if (lowered && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowered, `mat4.${method}`)) {
          stats.mathOpsLowered++;
          return;
        }
      }

      // `Quaternion` method calls
      if (recvType === 'Quaternion' && !parentIsChained) {
        let rep = lowerQuatExpression(node, ctx, bindings, localTypes, duckTypedParams);
        if (rep) {
          if (method === 'setFromEuler') stats.eulersLowered++;
          if (ts.isExpressionStatement(node.parent) && QUAT_CHAIN_METHODS.has(method)) {
            const root = getChainRootIdentifier(ts, node);
            if (root) {
              const rName = root.text;
              rep = `((_q) => (${rName}[0] = _q[0], ${rName}[1] = _q[1], ${rName}[2] = _q[2], ${rName}[3] = _q[3]))(${rep})`;
            }
          }
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `quat.${method}`)) {
            stats.mathOpsLowered++;
            return;
          }
        }
      }

      // `Color` method calls (`setHex`, `setRGB`, `setStyle`, `set`, `clone`, `copy`, `lerp`, `multiplyScalar`, `convertLinearToSRGB`, etc.)
      if (recvType === 'Color' && !parentIsChained) {
        let lowered = lowerColorExpression(node, ctx, bindings, localTypes, duckTypedParams);
        if (lowered !== node.getText(sourceFile)) {
          // Bare Color statement (`c.setHex(h);`, `c.setRGB(...);`, `c.convertLinearToSRGB();`):
          // MUST assign back to `c = ...` so the lowered color value is NEVER silently discarded!
          if (ts.isExpressionStatement(node.parent) && COLOR_CHAIN_METHODS.has(method)) {
            const root = getChainRootIdentifier(ts, node);
            if (root) {
              lowered = `${root.text} = ${lowered}`;
            }
          }
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowered, `color.${method}`)) {
            stats.colorsLowered++;
            return;
          }
        } else if (ts.isIdentifier(recv) && resolveDuckTypedParamType(recv, sourceFile, duckTypedParams)) {
          addDiagnostic(ctx, 'warn', 'duck-typed-unlowered-method', `Duck-typed Color parameter "${recv.text}" calls unlowered method .${method}()`, node);
        }
      }

      // `camera.layers.{set,enable,disable,toggle,enableAll,disableAll}` -> `viewer.setCameraLayerMask(...)`
      // and standalone `layers.{set,enable,disable,toggle,enableAll,disableAll,test,isEnabled}` bitmask ops
      if (
        (method === 'set' || method === 'enable' || method === 'disable' || method === 'toggle' || method === 'enableAll' || method === 'disableAll' || method === 'test' || method === 'isEnabled') &&
        ts.isPropertyAccessExpression(recv) &&
        recv.name.text === 'layers'
      ) {
        const ownerNode = recv.expression;
        const ownerText = ownerNode.getText(sourceFile);
        const ownerType = resolveExprThreeType(ownerNode, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
        const isCamOwner =
          ownerType === 'Camera' ||
          ownerType === 'PerspectiveCamera' ||
          ownerType === 'OrthographicCamera' ||
          cameraVarNames.has(ownerText) ||
          /^cam(?:era)?$/i.test(ownerText);
        if (isCamOwner && method !== 'test' && method !== 'isEnabled') {
          const chArg = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '0';
          let maskExpr = null;
          if (method === 'set') maskExpr = `((1 << (${chArg})) >>> 0)`;
          else if (method === 'enable') maskExpr = `(((${ownerText}.layerMask ?? 1) | (1 << (${chArg}))) >>> 0)`;
          else if (method === 'disable') maskExpr = `(((${ownerText}.layerMask ?? 1) & ~(1 << (${chArg}))) >>> 0)`;
          else if (method === 'toggle') maskExpr = `(((${ownerText}.layerMask ?? 1) ^ (1 << (${chArg}))) >>> 0)`;
          else if (method === 'enableAll') maskExpr = `0xffffffff`;
          else if (method === 'disableAll') maskExpr = `0`;
          if (maskExpr) {
            const rep = `(${ownerText}.layerMask = ${maskExpr}, ${defaultViewerVar}?.setCameraLayerMask?.(${ownerText}.layerMask))`;
            if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `camera.layers.${method}->setCameraLayerMask`)) {
              stats.camerasLowered++;
              return;
            }
          }
        }
      }
      if (
        recvType === 'Layers' &&
        (method === 'set' || method === 'enable' || method === 'disable' || method === 'toggle' || method === 'enableAll' || method === 'disableAll' || method === 'test' || method === 'isEnabled')
      ) {
        const chArg = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '0';
        let rep = null;
        if (method === 'set') rep = `(${recvText}.mask = (1 << (${chArg})) >>> 0)`;
        else if (method === 'enable') rep = `(${recvText}.mask = (${recvText}.mask | (1 << (${chArg}))) >>> 0)`;
        else if (method === 'disable') rep = `(${recvText}.mask = (${recvText}.mask & ~(1 << (${chArg}))) >>> 0)`;
        else if (method === 'toggle') rep = `(${recvText}.mask = (${recvText}.mask ^ (1 << (${chArg}))) >>> 0)`;
        else if (method === 'enableAll') rep = `(${recvText}.mask = 0xffffffff)`;
        else if (method === 'disableAll') rep = `(${recvText}.mask = 0)`;
        else if (method === 'test' && args[0]) rep = `(((${recvText}.mask & ${args[0].getText(sourceFile)}.mask) >>> 0) !== 0)`;
        else if (method === 'isEnabled') rep = `(((${recvText}.mask & (1 << (${chArg}))) >>> 0) !== 0)`;
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `Layers.${method}`)) {
          stats.mathOpsLowered++;
          return;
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
        const targetScope = info?.scope ?? enclosingScopeOf(node);
        const sceneMatch = findVisibleDecl(info?.sceneVar, sceneDecls, targetScope);
        const camMatch = findVisibleDecl(info?.cameraVar, cameraDecls, targetScope);
        const container = info?.containerExpr ?? (getObjectProp(ts, args[0], 'canvas')?.getText(sourceFile) ?? 'document.body');
        const sceneExpr = sceneMatch?.name ?? `createScene('studio')`;
        if (sceneExpr === `createScene('studio')`) addImport(ctx, '@gelatin/engine', 'createScene');
        const optParts = [`quality: 'cinema'`];
        if (info?.antialiasExpr === 'false') optParts.push('msaa: 1');
        else if (info?.antialiasExpr === 'true') optParts.push('msaa: 4');
        const alphaEnabled = info?.alphaEnabled ?? (getObjectProp(ts, args[0], 'alpha')?.getText(sourceFile) === 'true' ? true : null);
        if (alphaEnabled === true) optParts.push(`alphaMode: 'premultiplied'`);
        if (info?.shadowsEnabled === true) optParts.push('shadows: true');
        else if (info?.shadowsEnabled === false) optParts.push('shadows: false');
        if (info?.timestampQueries === true) optParts.push('timestampQueries: true');
        if (info?.drsEnabled === true) optParts.push('drs: true');
        const ecoPostFx = ctx.ecosystemPostFx ?? null;
        if (ecoPostFx?.ssao === 'true') optParts.push('ssao: true');
        const effectiveToneMapping = info?.toneMapping ?? (ecoPostFx?.toneMapping ? ecoPostFx.toneMapping.replace(/^['"]|['"]$/g, '') : null) ?? (alphaEnabled === true ? 'none' : null);
        const envParts = [];
        if (effectiveToneMapping) envParts.push(`toneMapping: '${effectiveToneMapping}'`);
        if (info?.shadowAutoUpdate != null) envParts.push(`shadowAutoUpdate: ${info.shadowAutoUpdate}`);
        if (ecoPostFx?.environment) {
          for (const [k, v] of Object.entries(ecoPostFx.environment)) {
            if (k === 'toneMapping' && effectiveToneMapping) continue;
            envParts.push(`${k}: ${v}`);
          }
        }
        if (envParts.length > 0) optParts.push(`environment: { ${envParts.join(', ')} }`);
        if (ecoPostFx?.postFx && Object.keys(ecoPostFx.postFx).length > 0) {
          const pfxEntries = Object.entries(ecoPostFx.postFx).map(([k, v]) => `${k}: ${v}`);
          optParts.push(`postFx: { ${pfxEntries.join(', ')} }`);
        }
        const camVar = camMatch?.name ?? null;
        if (camVar) optParts.push(`camera: ${camVar}`);
        if (info?.tickFnText) {
          optParts.push(`onTick: ${info.tickFnText}`);
        }
        const mountCall = `await mountViewer(${container}, ${sceneExpr}, { ${optParts.join(', ')} })`;

        // Build live Wave 3 renderer calls (`setXeGTAO`, `setDoF`, `setFroxelFog`, `setAutoExposure`, `setStyle`, `setPreSkin`, `setDecals`, `setAreaLights`)
        const w3 = ecoPostFx?.wave3 ?? null;
        const buildWave3Lines = (vExpr) => {
          if (!w3) return [];
          const out = [];
          if (w3.xegtao) out.push(`${vExpr}.renderer?.setXeGTAO?.(${w3.xegtao});`);
          if (w3.dof) out.push(`${vExpr}.renderer?.setDoF?.(${w3.dof});`);
          if (w3.froxelFog) out.push(`${vExpr}.renderer?.setFroxelFog?.(${w3.froxelFog});`);
          if (w3.autoExposure) out.push(`${vExpr}.renderer?.setAutoExposure?.(${w3.autoExposure});`);
          if (w3.style) out.push(`${vExpr}.renderer?.setStyle?.(${w3.style});`);
          if (w3.selection) out.push(`${vExpr}.setSelection?.(${w3.selection.ids}, ${w3.selection.opts});`);
          if (w3.preSkin) out.push(`${vExpr}.renderer?.setPreSkin?.(true);`);
          if (w3.hasDecals && sceneMatch?.name) out.push(`if (${sceneMatch.name}.decals?.length) ${vExpr}.renderer?.setDecals?.(${sceneMatch.name}.decals);`);
          if (w3.hasAreaLights && sceneMatch?.name) out.push(`if (${sceneMatch.name}.areaLights?.length) ${vExpr}.renderer?.setAreaLights?.(${sceneMatch.name}.areaLights);`);
          return out;
        };

        // Prevent TDZ ReferenceError: if `scene` or `camera` is declared AFTER `renderer` in the same scope,
        // defer `mountViewer(...)` until right after the later declaration instead of hoisting it into TDZ!
        const deferredDecls = [sceneMatch, camMatch].filter(
          (d) => d && info?.varStmt && d.scope === info.scope && d.declPos > info.declPos && d.varStmt,
        );
        if (deferredDecls.length > 0 && info?.varStmt?.declarationList?.declarations?.length === 1) {
          deferredDecls.sort((a, b) => b.stmtEnd - a.stmtEnd);
          const anchor = deferredDecls[0];
          const indent = info.indent ?? '';
          const declReplaced = emitPatch(
            ctx,
            info.varStmt.getStart(sourceFile),
            info.varStmt.getEnd(),
            `let ${info.varName} = null;`,
            `${ctor}->deferDecl`,
          );
          if (declReplaced) {
            const w3Lines = buildWave3Lines(info.varName);
            const suffix = w3Lines.length > 0 ? `\n${w3Lines.map((l) => `${indent}${l}`).join('\n')}` : '';
            emitInsert(
              ctx,
              anchor.stmtEnd,
              `\n${indent}${info.varName} = ${mountCall};${suffix}`,
              `${ctor}->mountViewerAfterTdz`,
            );
            stats.renderersLowered++;
            return;
          }
        }

        if (info?.varStmt && info.varStmt.declarationList.declarations.length === 1) {
          const w3Lines = buildWave3Lines(info.varName);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), mountCall, `${ctor}->mountViewer`)) {
            if (w3Lines.length > 0) {
              const indent = info.indent ?? '';
              emitInsert(
                ctx,
                info.varStmt.getEnd(),
                `\n${w3Lines.map((l) => `${indent}${l}`).join('\n')}`,
                `${ctor}->wave3PostMount`,
              );
            }
            stats.renderersLowered++;
            return;
          }
        }

        const inlineW3 = buildWave3Lines('_v');
        const finalExpr = inlineW3.length > 0
          ? `await (async (_v) => { ${inlineW3.join(' ')} return _v; })(${mountCall})`
          : mountCall;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), finalExpr, `${ctor}->mountViewer`)) {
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
          const rep = lowerVec3Expression(node, ctx, bindings, localTypes, duckTypedParams);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `${ctor}->array`)) {
            stats.mathOpsLowered++;
            return;
          }
        }
      }

      if (ctor === 'Plane') {
        const rep = lowerPlaneExpression(node, ctx, bindings, localTypes, duckTypedParams);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Plane->vec4')) {
          stats.mathOpsLowered++;
          return;
        }
      }

      if (ctor === 'Matrix4') {
        const parentIsChained = ts.isPropertyAccessExpression(node.parent) && ts.isCallExpression(node.parent.parent) && node.parent.parent.expression === node.parent;
        if (!parentIsChained) {
          const rep = lowerMat4Expression(node, ctx, bindings, localTypes, duckTypedParams);
          if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Matrix4->mat4.identity')) {
            stats.mathOpsLowered++;
            return;
          }
        }
      }

      if (ctor === 'Quaternion') {
        const parentIsChained = ts.isPropertyAccessExpression(node.parent) && ts.isCallExpression(node.parent.parent) && node.parent.parent.expression === node.parent;
        if (!parentIsChained) {
          const rep = lowerQuatExpression(node, ctx, bindings, localTypes, duckTypedParams);
          if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Quaternion->array')) {
            stats.mathOpsLowered++;
            return;
          }
        }
      }

      if (ctor === 'Euler') {
        const rx = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '0';
        const ry = args[1] ? lowerMathSubExpr(args[1], ctx, bindings, localTypes, duckTypedParams) : '0';
        const rz = args[2] ? lowerMathSubExpr(args[2], ctx, bindings, localTypes, duckTypedParams) : '0';
        const ord = args[3] && ts.isStringLiteral(args[3]) ? args[3].text : 'XYZ';
        const rep = lowerEulerToQuatExpression(rx, ry, rz, ord, ctx);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `Euler(${ord})->quat`)) {
          stats.eulersLowered++;
          return;
        }
      }

      if (ctor === 'Color') {
        const parentIsChained = ts.isPropertyAccessExpression(node.parent) && ts.isCallExpression(node.parent.parent) && node.parent.parent.expression === node.parent;
        if (!parentIsChained) {
          let rep = lowerColorExpression(node, ctx, bindings, localTypes, duckTypedParams);
          // If this Color variable is indexed by a rewritten channel loop (`for (const c of [0, 1, 2]) col[c] = ...`),
          // ensure hex/CSS string literals are decoded into mutable linear `[r, g, b]` arrays instead of immutable strings!
          if (ts.isVariableDeclaration(node.parent) && ts.isIdentifier(node.parent.name) && channelIndexedColorVars.has(node.parent.name.text)) {
            rep = ensureLinearColorArray(rep, ctx);
          }
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Color->linearOrCss')) {
            stats.colorsLowered++;
            return;
          }
        }
      }

      if (ctor === 'Box3') {
        const rep = '{ min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] }';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Box3->bounds')) {
          stats.mathOpsLowered++;
          return;
        }
      }

      if (ctor === 'Layers') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ mask: 1 }', 'Layers->mask')) {
          stats.mathOpsLowered++;
          return;
        }
      }
    }

    // 5. Lowered Vector2/Vector3/Vector4 tuple component reads/writes (`.x` -> `[0]`, `?.x` -> `?.[0]`, etc.)
    // Patch ONLY the trailing `.x` / `?.x` property span so `visit` continues descending into `node.expression`
    // (preserving nested TS `as THREE.Vector3` casts, nested calls, etc.!).
    if (ts.isPropertyAccessExpression(node)) {
      const comp = resolveLoweredVectorComponent(node, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
      if (comp) {
        const accessor = comp.optional ? `?.[${comp.idx}]` : `[${comp.idx}]`;
        if (emitPatch(ctx, node.expression.getEnd(), node.getEnd(), accessor, `${comp.vecType}.${node.name.text}->${accessor}`)) {
          stats.mathOpsLowered++;
        }
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sourceFile);
  return stats;
}
