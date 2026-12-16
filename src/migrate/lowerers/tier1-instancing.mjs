// @gelatin/three-bridge/migrate — Tier-1 Deterministic AST Lowerer: Static & Dynamic Instancing
// Shared contract: `lowerInstancing(ctx)` where `ctx = { sourceFile, ts, checker, symbolTable, patches, imports, workItems, diagnostics, options }`.
//  - Static `InstancedMesh` -> `packCompactScatterFlat` + `scene.addScatter(...)` (1 GPU-culled indirect draw)
//  - Dynamic `InstancedMesh`:
//      * Translation-only per-frame updates -> `viewer.updatePositions(ids, positions)`
//      * Full TRS / per-instance RGB tint updates -> `packCompactScatterFlat({ ..., tints })` + in-place `viewer.updateScatter(id, packed, 0)` (Gap G6 RGB555 tint!)

import {
  addImport,
  emitPatch,
  emitRemoveLine,
  getThreeBindingInfo,
  getDuckTypedParamsForFile,
  collectLocalThreeTypes,
  resolveThreeCtorName,
  resolveExprThreeType,
  lowerVec3Expression,
  lowerColorExpression,
} from './tier1-scene-math.mjs';
import { lowerGeometryExpression, lowerMaterialExpression } from './tier1-geom-mat.mjs';

const PER_FRAME_FN_RE = /(?:tick|update|animate|render|step|frame|loop)/i;

function isInsidePerFrameCallback(ts, node) {
  let cur = node.parent;
  while (cur) {
    if (ts.isFunctionDeclaration(cur) && cur.name && PER_FRAME_FN_RE.test(cur.name.text)) return true;
    if (ts.isMethodDeclaration(cur) && ts.isIdentifier(cur.name) && PER_FRAME_FN_RE.test(cur.name.text)) return true;
    if (ts.isVariableDeclaration(cur) && ts.isIdentifier(cur.name) && PER_FRAME_FN_RE.test(cur.name.text)) return true;
    if (ts.isPropertyAssignment(cur) && ts.isIdentifier(cur.name) && PER_FRAME_FN_RE.test(cur.name.text)) return true;
    if (ts.isCallExpression(cur)) {
      const callee = cur.expression;
      if (ts.isIdentifier(callee) && callee.text === 'requestAnimationFrame') return true;
      if (ts.isPropertyAccessExpression(callee) && (callee.name.text === 'setAnimationLoop' || callee.name.text === 'onTick')) return true;
    }
    cur = cur.parent;
  }
  return false;
}

function isTranslationOnlyMatrixCall(ts, stmtText) {
  return /\bmakeTranslation\s*\(/.test(stmtText) && !/\b(?:compose|makeRotation|makeScale|setFromEuler|setFromAxisAngle|setColorAt)\b/.test(stmtText);
}

/**
 * Tier-1 `InstancedMesh` Lowerer (Static -> `packCompactScatterFlat` + `addScatter`;
 * Dynamic -> `viewer.updatePositions` or `viewer.updateScatter` + Gap G6 `RGB555` tint).
 */
export function lowerInstancing(ctx) {
  const { sourceFile, ts, checker } = ctx;
  const bindings = getThreeBindingInfo(sourceFile, ts);
  const duckTypedParams = getDuckTypedParamsForFile(ctx);
  const localTypes = collectLocalThreeTypes(sourceFile, ts, checker, bindings, duckTypedParams);
  const stats = {
    staticInstancedLowered: 0,
    dynamicPositionInstancedLowered: 0,
    dynamicScatterInstancedLowered: 0,
    setMatrixAtLowered: 0,
    setColorAtLowered: 0,
  };

  // Pass 1: Discover all `InstancedMesh` declarations and classify static vs dynamic + tint usage
  const instMeshes = new Map(); // varName -> info
  const externalSetColorCalls = []; // { stmt, recvText } for typed/duck-typed InstancedMesh parameters

  const discover = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer && ts.isNewExpression(node.initializer)) {
      const ctor = resolveThreeCtorName(node.initializer.expression, ts, checker, bindings);
      if (ctor === 'InstancedMesh') {
        const args = node.initializer.arguments ?? [];
        instMeshes.set(node.name.text, {
          varName: node.name.text,
          newNode: node.initializer,
          geomNode: args[0] ?? null,
          matNode: args[1] ?? null,
          countText: args[2]?.getText(sourceFile) ?? '0',
          isDynamic: false,
          hasColorAt: false,
          hasNonTranslationUpdate: false,
          hasTranslationUpdate: false,
          usageStmts: [],
          needsUpdateStmts: [],
          perFrameSetMatrixCalls: [],
          setupSetMatrixCalls: [],
          setColorCalls: [],
          sceneAddStmt: null,
          sceneVarName: null,
        });
      }
    }
    ts.forEachChild(node, discover);
  };
  discover(sourceFile);

  // Pass 2: Inspect every reference to each InstancedMesh variable (and typed/duck-typed InstancedMesh params) across the file
  const inspect = (node) => {
    // `inst.instanceMatrix.setUsage(THREE.DynamicDrawUsage)`
    if (ts.isExpressionStatement(node) && ts.isCallExpression(node.expression) && ts.isPropertyAccessExpression(node.expression.expression)) {
      const callee = node.expression.expression;
      const method = callee.name.text;
      const args = node.expression.arguments ?? [];

      if (method === 'setUsage' && ts.isPropertyAccessExpression(callee.expression) && ts.isIdentifier(callee.expression.expression)) {
        const info = instMeshes.get(callee.expression.expression.text);
        if (info) {
          if (args[0] && /\bDynamicDrawUsage\b/.test(args[0].getText(sourceFile))) {
            info.isDynamic = true;
          }
          info.usageStmts.push(node);
        }
      }

      // `scene.add(inst)`
      if (method === 'add' && args.length === 1 && ts.isIdentifier(args[0]) && instMeshes.has(args[0].text)) {
        const info = instMeshes.get(args[0].text);
        if (!info.sceneAddStmt) {
          info.sceneAddStmt = node;
          info.sceneVarName = callee.expression.getText(sourceFile);
        }
      }

      // `inst.setMatrixAt(i, m)` / `inst.setColorAt(i, c)`
      if (ts.isIdentifier(callee.expression) && instMeshes.has(callee.expression.text)) {
        const info = instMeshes.get(callee.expression.text);
        const perFrame = isInsidePerFrameCallback(ts, node);
        if (method === 'setMatrixAt' && args.length >= 2) {
          if (perFrame) {
            info.isDynamic = true;
            info.perFrameSetMatrixCalls.push(node);
            const blockText = node.parent?.getText?.(sourceFile) ?? '';
            if (isTranslationOnlyMatrixCall(ts, blockText)) info.hasTranslationUpdate = true;
            else info.hasNonTranslationUpdate = true;
          } else {
            info.setupSetMatrixCalls.push(node);
          }
        } else if (method === 'setColorAt' && args.length >= 2) {
          info.hasColorAt = true;
          if (perFrame) {
            info.isDynamic = true;
            info.hasNonTranslationUpdate = true;
          }
          info.setColorCalls.push({ stmt: node, perFrame });
        }
      } else if (method === 'setColorAt' && args.length >= 2) {
        const recvType = resolveExprThreeType(callee.expression, ts, checker, bindings, localTypes, duckTypedParams, sourceFile);
        if (recvType === 'InstancedMesh') {
          externalSetColorCalls.push({ stmt: node, recvText: callee.expression.getText(sourceFile) });
        }
      }
    }

    // `inst.instanceMatrix.needsUpdate = true` / `inst.instanceColor.needsUpdate = true`
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left) &&
      node.expression.left.name.text === 'needsUpdate' &&
      ts.isPropertyAccessExpression(node.expression.left.expression) &&
      ts.isIdentifier(node.expression.left.expression.expression)
    ) {
      const vName = node.expression.left.expression.expression.text;
      const prop = node.expression.left.expression.name.text;
      if (instMeshes.has(vName) && (prop === 'instanceMatrix' || prop === 'instanceColor')) {
        const info = instMeshes.get(vName);
        const perFrame = isInsidePerFrameCallback(ts, node);
        if (perFrame) info.isDynamic = true;
        info.needsUpdateStmts.push({ stmt: node, perFrame, prop });
      }
    }

    ts.forEachChild(node, inspect);
  };
  inspect(sourceFile);

  // Pass 3: Lower each InstancedMesh cleanly according to static vs dynamic translation vs dynamic TRS/tint!
  for (const info of instMeshes.values()) {
    const geomText = info.geomNode
      ? (lowerGeometryExpression(info.geomNode, ctx, bindings) ?? info.geomNode.getText(sourceFile))
      : 'null';
    const matText = info.matNode
      ? (lowerMaterialExpression(info.matNode, ctx, bindings) ?? info.matNode.getText(sourceFile))
      : '{}';

    const translationOnlyDynamic =
      info.isDynamic &&
      !info.hasColorAt &&
      info.hasTranslationUpdate &&
      !info.hasNonTranslationUpdate;

    // Remove `instanceMatrix.setUsage(DynamicDrawUsage)` boilerplate
    for (const st of info.usageStmts) {
      emitRemoveLine(ctx, st.getStart(sourceFile), st.getEnd(), `instancing:remove-setUsage:${info.varName}`);
    }

    if (translationOnlyDynamic) {
      // Dynamic translation-only path: `viewer.updatePositions(ids, positionsFloat32)`
      const id = info.varName;
      const initExpr = `{ id: '${id}', mesh: ${geomText}, material: ${matText}, count: ${info.countText}, ids: Array.from({ length: ${info.countText} }, (_, i) => \`${id}_\${i}\`), positions: new Float32Array((${info.countText}) * 3) }`;
      if (emitPatch(ctx, info.newNode.getStart(sourceFile), info.newNode.getEnd(), initExpr, `instancing:dynamic-pos:${id}`)) {
        stats.dynamicPositionInstancedLowered++;
      }
      if (info.sceneAddStmt && info.sceneVarName) {
        const addCall = `for (let _i = 0; _i < ${id}.count; _i++) ${info.sceneVarName}.add(${id}.ids[_i], ${id}.mesh, ${id}.material, { pos: [${id}.positions[_i * 3], ${id}.positions[_i * 3 + 1], ${id}.positions[_i * 3 + 2]] });`;
        emitPatch(ctx, info.sceneAddStmt.getStart(sourceFile), info.sceneAddStmt.getEnd(), addCall, `instancing:add-dynamic-pos:${id}`);
      }
      for (const st of [...info.setupSetMatrixCalls, ...info.perFrameSetMatrixCalls]) {
        const args = st.expression.arguments;
        const idx = args[0].getText(sourceFile);
        const m = args[1].getText(sourceFile);
        const rep = `${id}.positions[(${idx}) * 3] = ${m}[12]; ${id}.positions[(${idx}) * 3 + 1] = ${m}[13]; ${id}.positions[(${idx}) * 3 + 2] = ${m}[14];`;
        if (emitPatch(ctx, st.getStart(sourceFile), st.getEnd(), rep, `instancing:pos-write:${id}`)) {
          stats.setMatrixAtLowered++;
        }
      }
      for (const { stmt, perFrame } of info.needsUpdateStmts) {
        if (perFrame) {
          emitPatch(ctx, stmt.getStart(sourceFile), stmt.getEnd(), `viewer.updatePositions(${id}.ids, ${id}.positions);`, `instancing:updatePositions:${id}`);
        } else {
          emitRemoveLine(ctx, stmt.getStart(sourceFile), stmt.getEnd(), `instancing:remove-setup-needsUpdate:${id}`);
        }
      }
      continue;
    }

    // Static scatter OR dynamic full-TRS / RGB555-tinted scatter (`packCompactScatterFlat` + `addScatter` / `viewer.updateScatter`)
    addImport(ctx, '@gelatin/engine', 'packCompactScatterFlat');
    addImport(ctx, '@gelatin/engine', 'mat4');
    const id = info.varName;
    const tintFields = info.hasColorAt ? `, tints: new Float32Array((${info.countText}) * 3).fill(1)` : '';
    const initExpr = `{ id: '${id}', mesh: ${geomText}, material: ${matText}, count: ${info.countText}, positions: new Float32Array((${info.countText}) * 3), scales: new Float32Array(${info.countText}).fill(1), quats: new Float32Array((${info.countText}) * 4)${tintFields} }`;
    if (emitPatch(ctx, info.newNode.getStart(sourceFile), info.newNode.getEnd(), initExpr, `instancing:scatter-init:${id}`)) {
      if (info.isDynamic) stats.dynamicScatterInstancedLowered++;
      else stats.staticInstancedLowered++;
    }

    const packOpts = info.hasColorAt
      ? `{ count: ${id}.count, positions: ${id}.positions, scales: ${id}.scales, quats: ${id}.quats, tints: ${id}.tints }`
      : `{ count: ${id}.count, positions: ${id}.positions, scales: ${id}.scales, quats: ${id}.quats }`;

    // Lower `scene.add(inst)` -> `scene.addScatter(id, mesh, material, packCompactScatterFlat(...), count)`
    if (info.sceneAddStmt && info.sceneVarName) {
      const rep = `${info.sceneVarName}.addScatter('${id}', ${id}.mesh, ${id}.material, packCompactScatterFlat(${packOpts}), ${id}.count);`;
      emitPatch(ctx, info.sceneAddStmt.getStart(sourceFile), info.sceneAddStmt.getEnd(), rep, `instancing:addScatter:${id}`);
    }

    // Lower `inst.setMatrixAt(i, m)` -> `mat4.decompose(m)` into SoA `positions`/`scales`/`quats`
    for (const st of [...info.setupSetMatrixCalls, ...info.perFrameSetMatrixCalls]) {
      const args = st.expression.arguments;
      const idx = args[0].getText(sourceFile);
      const m = args[1].getText(sourceFile);
      const rep = `{ const _d = mat4.decompose(${m}); ${id}.positions.set(_d.pos, (${idx}) * 3); ${id}.scales[${idx}] = _d.scale[0]; ${id}.quats.set(_d.quat, (${idx}) * 4); }`;
      if (emitPatch(ctx, st.getStart(sourceFile), st.getEnd(), rep, `instancing:decompose-setMatrixAt:${id}`)) {
        stats.setMatrixAtLowered++;
      }
    }

    // Lower `inst.setColorAt(i, color)` -> write RGB tint into SoA `tints` (packed as Gap G6 RGB555 + bit 31 hasTint!)
    for (const { stmt } of info.setColorCalls) {
      const args = stmt.expression.arguments;
      const idx = args[0].getText(sourceFile);
      const colExpr = lowerColorExpression(args[1], ctx, bindings, localTypes, duckTypedParams);
      const isArrayLit = colExpr.startsWith('[');
      const isStringLit = /^['"]/.test(colExpr);
      let resolvedCol;
      if (isArrayLit) {
        resolvedCol = colExpr;
      } else if (isStringLit) {
        addImport(ctx, '@gelatin/engine', 'parseColorLinear');
        resolvedCol = `parseColorLinear(${colExpr}) ?? [1, 1, 1]`;
      } else {
        addImport(ctx, '@gelatin/engine', 'parseColorLinear');
        resolvedCol = `Array.isArray(${colExpr}) ? ${colExpr} : (parseColorLinear(${colExpr}) ?? [1, 1, 1])`;
      }
      const rep = `{ const _c = ${resolvedCol}; ${id}.tints[(${idx}) * 3] = _c[0]; ${id}.tints[(${idx}) * 3 + 1] = _c[1]; ${id}.tints[(${idx}) * 3 + 2] = _c[2]; }`;
      if (emitPatch(ctx, stmt.getStart(sourceFile), stmt.getEnd(), rep, `instancing:setColorAt-tint:${id}`)) {
        stats.setColorAtLowered++;
      }
    }

    // Lower `inst.instanceMatrix.needsUpdate = true` / `inst.instanceColor.needsUpdate = true`:
    //  - Inside per-frame update -> single in-place `viewer.updateScatter(id, packCompactScatterFlat(...), 0)` (0 reallocs!)
    //  - Outside per-frame setup -> remove redundant flag assignment (already packed in `addScatter`)
    let emittedPerFrameUpdate = false;
    for (const { stmt, perFrame } of info.needsUpdateStmts) {
      if (perFrame && !emittedPerFrameUpdate) {
        emittedPerFrameUpdate = true;
        const rep = `viewer.updateScatter('${id}', packCompactScatterFlat(${packOpts}), 0);`;
        emitPatch(ctx, stmt.getStart(sourceFile), stmt.getEnd(), rep, `instancing:updateScatter:${id}`);
      } else {
        emitRemoveLine(ctx, stmt.getStart(sourceFile), stmt.getEnd(), `instancing:remove-needsUpdate:${id}`);
      }
    }
  }

  // Lower `inst.setColorAt(i, color)` on typed/duck-typed InstancedMesh parameters passed across module boundaries
  for (const { stmt, recvText } of externalSetColorCalls) {
    const args = stmt.expression.arguments;
    const idx = args[0].getText(sourceFile);
    const colExpr = lowerColorExpression(args[1], ctx, bindings, localTypes, duckTypedParams);
    const isArrayLit = colExpr.startsWith('[');
    const isStringLit = /^['"]/.test(colExpr);
    let resolvedCol;
    if (isArrayLit) {
      resolvedCol = colExpr;
    } else if (isStringLit) {
      addImport(ctx, '@gelatin/engine', 'parseColorLinear');
      resolvedCol = `parseColorLinear(${colExpr}) ?? [1, 1, 1]`;
    } else {
      addImport(ctx, '@gelatin/engine', 'parseColorLinear');
      resolvedCol = `Array.isArray(${colExpr}) ? ${colExpr} : (parseColorLinear(${colExpr}) ?? [1, 1, 1])`;
    }
    const rep = `{ const _c = ${resolvedCol}; if (!${recvText}.tints) ${recvText}.tints = new Float32Array(${recvText}.count * 3).fill(1); ${recvText}.tints[(${idx}) * 3] = _c[0]; ${recvText}.tints[(${idx}) * 3 + 1] = _c[1]; ${recvText}.tints[(${idx}) * 3 + 2] = _c[2]; }`;
    if (emitPatch(ctx, stmt.getStart(sourceFile), stmt.getEnd(), rep, `instancing:param-setColorAt:${recvText}`)) {
      stats.setColorAtLowered++;
    }
  }

  return stats;
}
