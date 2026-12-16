// @gelatin/three-bridge/migrate — Whole-Program RenderTarget / QuadMesh / EffectComposer Pass-DAG Analyzer
// Traces every WebGLRenderTarget / RenderTarget / EffectComposer / QuadMesh / setRenderTarget / rt.texture
// producer->consumer edge and ping-pong loop into a deterministic FramePassDag.

import { resolveThreeTypeFromType } from './symbol-table.mjs';

const RT_TYPES = new Set([
  'WebGLRenderTarget',
  'RenderTarget',
  'WebGLCubeRenderTarget',
  'CubeRenderTarget',
  'WebGL3DRenderTarget',
  'WebGLArrayRenderTarget',
]);

const COMPOSER_PASS_RE = /(?:Pass|Shader)$/;

function stripThisPrefix(name) {
  return name.startsWith('this.') ? name.slice(5) : name;
}

function getPropName(ts, nameNode) {
  if (!nameNode) return null;
  if (ts.isIdentifier(nameNode) || ts.isStringLiteral(nameNode) || ts.isNumericLiteral(nameNode)) {
    return nameNode.text;
  }
  return null;
}

function unwrapExpr(ts, expr) {
  let cur = expr;
  while (cur) {
    if (ts.isParenthesizedExpression(cur) || ts.isAsExpression(cur) || ts.isNonNullExpression(cur) || ts.isTypeAssertionExpression?.(cur)) {
      cur = cur.expression;
    } else {
      break;
    }
  }
  return cur;
}

function exprRootName(ts, expr) {
  const e = unwrapExpr(ts, expr);
  if (!e) return null;
  if (ts.isIdentifier(e)) return e.text;
  if (ts.isPropertyAccessExpression(e)) {
    if (e.expression.kind === ts.SyntaxKind.ThisKeyword) return `this.${e.name.text}`;
    const base = exprRootName(ts, e.expression);
    return base ? `${base}.${e.name.text}` : e.name.text;
  }
  if (ts.isElementAccessExpression(e)) {
    return exprRootName(ts, e.expression);
  }
  return null;
}

function getNumericLiteral(ts, expr) {
  const e = unwrapExpr(ts, expr);
  if (!e) return null;
  if (ts.isNumericLiteral(e)) return Number(e.text);
  if (ts.isPrefixUnaryExpression(e) && e.operator === ts.SyntaxKind.MinusToken && ts.isNumericLiteral(e.operand)) {
    return -Number(e.operand.text);
  }
  return null;
}

function getBooleanLiteral(ts, expr) {
  const e = unwrapExpr(ts, expr);
  if (!e) return null;
  if (e.kind === ts.SyntaxKind.TrueKeyword) return true;
  if (e.kind === ts.SyntaxKind.FalseKeyword) return false;
  return null;
}

/**
 * Extracts render target option fields (`count`, `samples`, `generateMipmaps`, `type`, `format`, `depthBuffer`, `depthTexture`)
 * recursively expanding spread references (`{ ...fft, count: 2 }`) from local object literals.
 */
function extractRtOptions(ts, expr, localObjects, sf, seen = new Set()) {
  const meta = {
    mrtCount: 1,
    samples: 0,
    generateMipmaps: null,
    depthBuffer: true,
    hasDepthTexture: false,
    type: null,
    format: null,
  };
  const e = unwrapExpr(ts, expr);
  if (!e) return meta;

  if (ts.isIdentifier(e) && localObjects.has(e.text) && !seen.has(e.text)) {
    seen.add(e.text);
    return extractRtOptions(ts, localObjects.get(e.text), localObjects, sf, seen);
  }
  if (!ts.isObjectLiteralExpression(e)) return meta;

  for (const prop of e.properties) {
    if (ts.isSpreadAssignment(prop)) {
      const sub = extractRtOptions(ts, prop.expression, localObjects, sf, seen);
      Object.assign(meta, sub);
    } else if (ts.isPropertyAssignment(prop) || ts.isShorthandPropertyAssignment(prop)) {
      const key = getPropName(ts, prop.name);
      const val = ts.isPropertyAssignment(prop) ? prop.initializer : prop.name;
      if (key === 'count') {
        const n = getNumericLiteral(ts, val);
        if (n && n > 1) meta.mrtCount = n;
      } else if (key === 'samples') {
        const n = getNumericLiteral(ts, val);
        if (n !== null) meta.samples = n;
      } else if (key === 'generateMipmaps') {
        const b = getBooleanLiteral(ts, val);
        if (b !== null) meta.generateMipmaps = b;
      } else if (key === 'depthBuffer') {
        const b = getBooleanLiteral(ts, val);
        if (b !== null) meta.depthBuffer = b;
      } else if (key === 'depthTexture') {
        const u = unwrapExpr(ts, val);
        if (u && u.kind !== ts.SyntaxKind.NullKeyword && u.kind !== ts.SyntaxKind.UndefinedKeyword) {
          meta.hasDepthTexture = true;
        }
      } else if (key === 'type') {
        meta.type = val.getText(sf);
      } else if (key === 'format') {
        meta.format = val.getText(sf);
      }
    }
  }
  return meta;
}

function isRenderTargetType(ts, checker, isFromThreeDeclaration, type) {
  if (!type) return null;
  const hit = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, type);
  if (hit && RT_TYPES.has(hit.threeType)) return hit.threeType;

  // Check array / tuple element types (e.g. RenderTarget[] or RenderTarget[][])
  if (checker.isArrayType?.(type) || checker.isTupleType?.(type)) {
    const typeArgs = checker.getTypeArguments?.(type) ?? [];
    for (const arg of typeArgs) {
      const sub = isRenderTargetType(ts, checker, isFromThreeDeclaration, arg);
      if (sub) return sub;
    }
  }
  return null;
}

/**
 * Finds the nearest assignment target name for a RenderTarget allocation expression.
 */
function findAllocationBinding(ts, node) {
  let cur = node;
  let isArray = false;
  let arrayLength = null;
  let depth = 0;

  while (cur.parent && depth < 8) {
    const p = cur.parent;
    if (ts.isArrayLiteralExpression(p)) {
      isArray = true;
      arrayLength = p.elements.length;
    } else if (ts.isCallExpression(p) && ts.isPropertyAccessExpression(p.expression)) {
      const m = p.expression.name.text;
      if (m === 'push' || m === 'map' || m === 'from') {
        isArray = true;
        if (m === 'push') {
          const arrName = exprRootName(ts, p.expression.expression);
          if (arrName) return { name: arrName, isArray: true, arrayLength };
        }
        if (m === 'from' && p.arguments[0] && ts.isObjectLiteralExpression(p.arguments[0])) {
          for (const prop of p.arguments[0].properties) {
            if (ts.isPropertyAssignment(prop) && getPropName(ts, prop.name) === 'length') {
              const n = getNumericLiteral(ts, prop.initializer);
              if (n !== null) arrayLength = n;
            }
          }
        }
        if (m === 'map' && ts.isArrayLiteralExpression(p.expression.expression)) {
          arrayLength = p.expression.expression.elements.length;
        }
      }
    } else if (ts.isVariableDeclaration(p) && ts.isIdentifier(p.name)) {
      return { name: p.name.text, isArray, arrayLength };
    } else if (
      ts.isBinaryExpression(p) &&
      p.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      p.right === cur
    ) {
      const lhs = exprRootName(ts, p.left);
      if (lhs) return { name: lhs, isArray, arrayLength };
    } else if (ts.isPropertyAssignment(p)) {
      const key = getPropName(ts, p.name);
      if (key) return { name: key, isArray, arrayLength };
    } else if (ts.isReturnStatement(p)) {
      // Returned directly from a factory helper (like `function makeTarget(...) { return new T.RenderTarget(...); }`)
      return { name: null, isFactoryReturn: true, isArray, arrayLength };
    }
    cur = p;
    depth++;
  }
  return { name: null, isArray, arrayLength };
}

function getEnclosingFunctionName(ts, node) {
  let cur = node.parent;
  while (cur) {
    if (ts.isMethodDeclaration(cur) || ts.isFunctionDeclaration(cur)) {
      return cur.name ? cur.name.getText() : '<anonymous>';
    }
    if (ts.isConstructorDeclaration(cur)) return 'constructor';
    if (ts.isArrowFunction(cur) || ts.isFunctionExpression(cur)) {
      if (cur.parent && ts.isVariableDeclaration(cur.parent) && ts.isIdentifier(cur.parent.name)) {
        return cur.parent.name.text;
      }
      if (cur.parent && ts.isPropertyAssignment(cur.parent)) {
        return getPropName(ts, cur.parent.name) ?? '<anonymous>';
      }
    }
    cur = cur.parent;
  }
  return '<top-level>';
}

/**
 * Analyzes all files in `programCtx` to build a deterministic `FramePassDag`:
 * targets, passes, producer->consumer edges, ping-pong loops, composers, readbacks, and structural pattern tags.
 */
export function analyzePassGraph(programCtx) {
  const { ts, checker, sourceFiles, getRelativePath, getLineAndCol, isFromThreeDeclaration } = programCtx;

  const targets = [];
  const targetsById = new Map();
  const passes = [];
  const edges = [];
  const pingPongLoops = [];
  const composers = [];
  const readbacks = [];
  const cubeProbes = [];
  const patterns = new Set();

  for (const sf of sourceFiles) {
    const relFile = getRelativePath(sf.fileName);

    // Local maps for this file
    const localObjects = new Map();    // varName -> ObjectLiteralExpression
    const rtFactories = new Set();     // function names returning a RenderTarget
    const fileTargets = new Map();     // bareName (and this.name) -> target record
    const quadOrMatReads = new Map();  // varName/this.name -> Set<{ targetId, attachment }>
    const helperPassMeta = new Map();  // fn/method name -> { targetParamIdx, matParamIdx, srcParamIdx }
    const quadRenderWrappers = new Set(); // varNames holding FullscreenQuad / QuadMesh instances
    const fileCubeProbes = new Map();  // varName -> cubeProbe record

    const registerTarget = (rec) => {
      if (targetsById.has(rec.id)) {
        // Merge array metadata if repeated allocation (e.g. [makeTarget(), makeTarget()])
        const existing = targetsById.get(rec.id);
        existing.isArray = existing.isArray || rec.isArray;
        if (rec.arrayLength && (!existing.arrayLength || rec.arrayLength > existing.arrayLength)) {
          existing.arrayLength = rec.arrayLength;
        }
        existing.mrtCount = Math.max(existing.mrtCount, rec.mrtCount);
        existing.hasDepthTexture = existing.hasDepthTexture || rec.hasDepthTexture;
        return existing;
      }
      targets.push(rec);
      targetsById.set(rec.id, rec);
      fileTargets.set(rec.name, rec);
      fileTargets.set(stripThisPrefix(rec.name), rec);
      if (!rec.name.startsWith('this.')) fileTargets.set(`this.${rec.name}`, rec);
      return rec;
    };

    // ------------------------------------------------------------------
    // Pass 1: Collect local option object literals, RT factories, and RT allocations
    // ------------------------------------------------------------------
    function collectDeclarations(node) {
      if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
        const init = unwrapExpr(ts, node.initializer);
        if (init && ts.isObjectLiteralExpression(init)) {
          localObjects.set(node.name.text, init);
        }
      }

      // Detect factory functions like `function makeTarget(...) { return new T.RenderTarget(...); }`
      if (ts.isFunctionDeclaration(node) && node.name && node.body) {
        const sig = checker.getSignatureFromDeclaration(node);
        const ret = sig?.getReturnType();
        if (isRenderTargetType(ts, checker, isFromThreeDeclaration, ret)) {
          rtFactories.add(node.name.text);
        }
      } else if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
        const init = unwrapExpr(ts, node.initializer);
        if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) {
          const sig = checker.getSignatureFromDeclaration(init);
          const ret = sig?.getReturnType();
          if (isRenderTargetType(ts, checker, isFromThreeDeclaration, ret)) {
            rtFactories.add(node.name.text);
          }
        }
      }

      // Detect FullscreenQuad / QuadMesh instances
      if (ts.isNewExpression(node)) {
        const exprText = node.expression.getText(sf);
        const instType = checker.getTypeAtLocation(node);
        const resolved = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, instType);
        const threeName = resolved?.threeType ?? null;

        if (threeName === 'QuadMesh' || threeName === 'FullScreenQuad' || /\bFullscreenQuad\b|\bQuadMesh\b/.test(exprText)) {
          const bind = findAllocationBinding(ts, node);
          if (bind.name) {
            quadRenderWrappers.add(bind.name);
            quadRenderWrappers.add(stripThisPrefix(bind.name));
          }
        }

        // EffectComposer allocation
        if (threeName === 'EffectComposer' || /\bEffectComposer\b/.test(exprText)) {
          const bind = findAllocationBinding(ts, node);
          const { line } = getLineAndCol(sf, node.getStart(sf));
          composers.push({
            id: `${relFile}::${bind.name ?? `composer_L${line}`}`,
            name: bind.name ?? `composer_L${line}`,
            file: relFile,
            line,
            passes: [],
          });
          patterns.add('composer-chain');
        }

        // CubeCamera allocation (`new THREE.CubeCamera(near, far, cubeRenderTarget)`)
        if (threeName === 'CubeCamera' || /\bCubeCamera\b/.test(exprText)) {
          const bind = findAllocationBinding(ts, node);
          const { line } = getLineAndCol(sf, node.getStart(sf));
          const name = bind.name ?? `cubeCam_L${line}`;
          const probe = {
            id: `${relFile}::${stripThisPrefix(name)}`,
            name,
            kind: 'CubeCamera',
            file: relFile,
            line,
            nearExpr: node.arguments?.[0]?.getText(sf) ?? null,
            farExpr: node.arguments?.[1]?.getText(sf) ?? null,
            targetName: node.arguments?.[2] ? exprRootName(ts, node.arguments[2]) : null,
            position: null,
            hasUpdateCall: false,
            hasPmremPrefilter: false,
          };
          cubeProbes.push(probe);
          fileCubeProbes.set(name, probe);
          fileCubeProbes.set(stripThisPrefix(name), probe);
          patterns.add('cube-pmrem-bake');
        }
      }

      ts.forEachChild(node, collectDeclarations);
    }
    collectDeclarations(sf);

    // Track `cubeCam.position.set(x, y, z)`, `cubeCam.update(renderer, scene)`, and `pmrem.fromCubemap/fromScene(...)`
    function collectCubeProbeOps(node) {
      if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
        const method = node.expression.name.text;
        const recv = node.expression.expression;
        const args = node.arguments ?? [];

        if (method === 'set' && args.length >= 3 && ts.isPropertyAccessExpression(recv) && recv.name.text === 'position') {
          const root = exprRootName(ts, recv.expression);
          const probe = root ? (fileCubeProbes.get(root) ?? fileCubeProbes.get(stripThisPrefix(root))) : null;
          if (probe) {
            probe.position = [args[0].getText(sf), args[1].getText(sf), args[2].getText(sf)];
          }
        } else if (method === 'update' && args.length >= 2) {
          const root = exprRootName(ts, recv);
          const probe = root ? (fileCubeProbes.get(root) ?? fileCubeProbes.get(stripThisPrefix(root))) : null;
          if (probe) probe.hasUpdateCall = true;
        } else if (method === 'fromCubemap' || method === 'fromScene') {
          const recvType = checker.getTypeAtLocation(recv);
          const resolved = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, recvType);
          const recvText = recv.getText(sf);
          const isPmrem = resolved?.threeType === 'PMREMGenerator' || /pmrem|filter/i.test(recvText);
          if (isPmrem) {
            if (fileCubeProbes.size > 0) {
              for (const p of fileCubeProbes.values()) p.hasPmremPrefilter = true;
            } else {
              const { line } = getLineAndCol(sf, node.getStart(sf));
              const probe = {
                id: `${relFile}::pmrem_${method}_L${line}`,
                name: `${recvText}.${method}`,
                kind: `PMREMGenerator.${method}`,
                file: relFile,
                line,
                nearExpr: null,
                farExpr: null,
                targetName: args[0] ? exprRootName(ts, args[0]) : null,
                position: null,
                hasUpdateCall: false,
                hasPmremPrefilter: true,
              };
              cubeProbes.push(probe);
              fileCubeProbes.set(probe.name, probe);
              patterns.add('cube-pmrem-bake');
            }
          }
        }
      }
      ts.forEachChild(node, collectCubeProbeOps);
    }
    collectCubeProbeOps(sf);

    // Collect RenderTargets (both direct `new *RenderTarget(...)` and factory calls `makeTarget(...)`)
    let anonRtIdx = 0;
    function collectTargets(node) {
      if (ts.isNewExpression(node)) {
        const instType = checker.getTypeAtLocation(node);
        const resolved = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, instType);
        const exprName = node.expression.getText(sf).split('.').pop();
        const kind = resolved && RT_TYPES.has(resolved.threeType)
          ? resolved.threeType
          : RT_TYPES.has(exprName)
            ? exprName
            : null;

        if (kind) {
          const bind = findAllocationBinding(ts, node);
          if (!bind.isFactoryReturn) {
            const { line } = getLineAndCol(sf, node.getStart(sf));
            const name = bind.name ?? `rt_${++anonRtIdx}`;
            const isCubeRt = kind === 'WebGLCubeRenderTarget' || kind === 'CubeRenderTarget';
            const optsArg = isCubeRt ? node.arguments?.[1] : node.arguments?.[2];
            const meta = extractRtOptions(ts, optsArg, localObjects, sf);
            registerTarget({
              id: `${relFile}::${stripThisPrefix(name)}`,
              name,
              file: relFile,
              line,
              kind,
              isArray: bind.isArray,
              arrayLength: bind.arrayLength,
              widthExpr: node.arguments?.[0]?.getText(sf) ?? null,
              heightExpr: isCubeRt ? (node.arguments?.[0]?.getText(sf) ?? null) : (node.arguments?.[1]?.getText(sf) ?? null),
              ...meta,
            });
          }
        }
      } else if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) && rtFactories.has(node.expression.text)) {
        const bind = findAllocationBinding(ts, node);
        if (!bind.isFactoryReturn && bind.name) {
          const { line } = getLineAndCol(sf, node.getStart(sf));
          const retType = checker.getTypeAtLocation(node);
          const kind = isRenderTargetType(ts, checker, isFromThreeDeclaration, retType) ?? 'RenderTarget';
          registerTarget({
            id: `${relFile}::${stripThisPrefix(bind.name)}`,
            name: bind.name,
            file: relFile,
            line,
            kind,
            isArray: bind.isArray,
            arrayLength: bind.arrayLength,
            widthExpr: null,
            heightExpr: null,
            mrtCount: 1,
            samples: 0,
            generateMipmaps: null,
            depthBuffer: true,
            hasDepthTexture: false,
            type: null,
            format: null,
          });
        }
      }

      // Track post-allocation `.depthTexture = new DepthTexture(...)`
      if (
        ts.isBinaryExpression(node) &&
        node.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
        ts.isPropertyAccessExpression(node.left) &&
        node.left.name.text === 'depthTexture'
      ) {
        const root = exprRootName(ts, node.left.expression);
        const rec = root ? fileTargets.get(root) ?? fileTargets.get(stripThisPrefix(root)) : null;
        if (rec) rec.hasDepthTexture = true;
      }

      ts.forEachChild(node, collectTargets);
    }
    collectTargets(sf);

    // Helper: resolve any AST expression to a target in `fileTargets` (using optional local alias map)
    function resolveTargetExpr(expr, aliasMap = new Map()) {
      const e = unwrapExpr(ts, expr);
      if (!e) return null;
      if (e.kind === ts.SyntaxKind.NullKeyword || e.kind === ts.SyntaxKind.UndefinedKeyword) {
        return { id: 'screen', isScreen: true };
      }
      // Handle conditional expressions like `after ? flooded : frame` -> return all branches via resolveTargetExprs
      const root = exprRootName(ts, e);
      if (!root) return null;
      const bare = stripThisPrefix(root);
      if (aliasMap.has(root)) return aliasMap.get(root);
      if (aliasMap.has(bare)) return aliasMap.get(bare);
      const hit = fileTargets.get(root) ?? fileTargets.get(bare);
      if (hit) return { id: hit.id, rec: hit };
      return null;
    }

    function resolveTargetExprs(expr, aliasMap = new Map()) {
      const e = unwrapExpr(ts, expr);
      if (!e) return [];
      if (ts.isConditionalExpression(e)) {
        return [...resolveTargetExprs(e.whenTrue, aliasMap), ...resolveTargetExprs(e.whenFalse, aliasMap)];
      }
      const single = resolveTargetExpr(e, aliasMap);
      return single ? [single] : [];
    }

    // Helper: scan a subtree for any `.texture` / `.textures[k]` / `.depthTexture` target reads
    function scanReadsInNode(rootNode, aliasMap = new Map(), visitedFns = new Set()) {
      const found = [];
      const seenKey = new Set();
      const addRead = (targetId, attachment) => {
        const k = `${targetId}#${attachment}`;
        if (!seenKey.has(k)) {
          seenKey.add(k);
          found.push({ targetId, attachment });
        }
      };

      function walk(n) {
        if (!n) return;
        if (ts.isPropertyAccessExpression(n)) {
          const prop = n.name.text;
          if (prop === 'texture' || prop === 'depthTexture') {
            for (const t of resolveTargetExprs(n.expression, aliasMap)) {
              if (!t.isScreen) addRead(t.id, prop === 'depthTexture' ? 'depth' : 'color');
            }
          } else if (prop === 'textures') {
            let idx = '0';
            if (n.parent && ts.isElementAccessExpression(n.parent) && n.parent.expression === n) {
              const num = getNumericLiteral(ts, n.parent.argumentExpression);
              idx = num !== null ? String(num) : n.parent.argumentExpression.getText(sf);
            }
            for (const t of resolveTargetExprs(n.expression, aliasMap)) {
              if (!t.isScreen) addRead(t.id, `color[${idx}]`);
            }
          }
        }
        // Also resolve references to variables holding pre-bound textures (e.g. `sceneHDR`, `dryTex`, `blurTex`)
        if (ts.isIdentifier(n) && quadOrMatReads.has(n.text)) {
          for (const r of quadOrMatReads.get(n.text)) addRead(r.targetId, r.attachment);
        } else if (ts.isPropertyAccessExpression(n) && n.expression.kind === ts.SyntaxKind.ThisKeyword) {
          const k = `this.${n.name.text}`;
          if (quadOrMatReads.has(k)) {
            for (const r of quadOrMatReads.get(k)) addRead(r.targetId, r.attachment);
          }
        }
        // Follow calls to local helper functions (1-hop, e.g. `readLinearZ(u)` -> reads `linearZ.texture`)
        if (ts.isCallExpression(n) && ts.isIdentifier(n.expression) && !visitedFns.has(n.expression.text)) {
          const fnKey = `fn:${n.expression.text}`;
          if (quadOrMatReads.has(fnKey)) {
            visitedFns.add(n.expression.text);
            for (const r of quadOrMatReads.get(fnKey)) addRead(r.targetId, r.attachment);
          }
        }
        ts.forEachChild(n, walk);
      }
      walk(rootNode);
      return found;
    }

    // ------------------------------------------------------------------
    // Pass 2: Collect static material / quad / texture-var / helper-fn read bindings
    // ------------------------------------------------------------------
    // Run 2 fixed-point iterations so chained helpers (e.g. `readLinearZ` -> `point` -> `aoPass`) propagate cleanly!
    for (let iter = 0; iter < 3; iter++) {
      function collectStaticBindings(node) {
        if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
          const reads = scanReadsInNode(node.initializer);
          if (reads.length > 0) {
            const set = quadOrMatReads.get(node.name.text) ?? [];
            const keys = new Set(set.map((x) => `${x.targetId}#${x.attachment}`));
            for (const r of reads) {
              const k = `${r.targetId}#${r.attachment}`;
              if (!keys.has(k)) { keys.add(k); set.push(r); }
            }
            quadOrMatReads.set(node.name.text, set);
            // Also index as `fn:<name>` when initializer is a function/Fn
            quadOrMatReads.set(`fn:${node.name.text}`, set);
          }
        } else if (
          ts.isBinaryExpression(node) &&
          node.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
          ts.isPropertyAccessExpression(node.left) &&
          node.left.expression.kind === ts.SyntaxKind.ThisKeyword
        ) {
          const reads = scanReadsInNode(node.right);
          if (reads.length > 0) {
            const key = `this.${node.left.name.text}`;
            quadOrMatReads.set(key, reads);
            quadOrMatReads.set(node.left.name.text, reads);
          }
        } else if (ts.isFunctionDeclaration(node) && node.name && node.body) {
          const reads = scanReadsInNode(node.body);
          if (reads.length > 0) quadOrMatReads.set(`fn:${node.name.text}`, reads);
        }
        ts.forEachChild(node, collectStaticBindings);
      }
      collectStaticBindings(sf);
    }

    // ------------------------------------------------------------------
    // Pass 3: Detect pass-helper methods (`_pass(mat, target)`, `_blit(mat, src, texel, target)`)
    // ------------------------------------------------------------------
    function collectHelperMethods(node) {
      if ((ts.isMethodDeclaration(node) || ts.isFunctionDeclaration(node)) && node.name && node.body) {
        const fnName = getPropName(ts, node.name);
        const paramNames = node.parameters.map((p) => (ts.isIdentifier(p.name) ? p.name.text : null));
        let targetParamIdx = -1;
        let matParamIdx = -1;

        function scan(n) {
          if (
            ts.isCallExpression(n) &&
            ts.isPropertyAccessExpression(n.expression) &&
            n.expression.name.text === 'setRenderTarget' &&
            n.arguments.length >= 1 &&
            ts.isIdentifier(n.arguments[0])
          ) {
            const idx = paramNames.indexOf(n.arguments[0].text);
            if (idx >= 0) targetParamIdx = idx;
          }
          if (
            ts.isBinaryExpression(n) &&
            n.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
            ts.isPropertyAccessExpression(n.left) &&
            n.left.name.text === 'material' &&
            ts.isIdentifier(n.right)
          ) {
            const idx = paramNames.indexOf(n.right.text);
            if (idx >= 0) matParamIdx = idx;
          }
          ts.forEachChild(n, scan);
        }
        scan(node.body);

        if (fnName && targetParamIdx >= 0) {
          helperPassMeta.set(fnName, { targetParamIdx, matParamIdx, srcParamIdx: -1 });
        }
      }
      ts.forEachChild(node, collectHelperMethods);
    }
    collectHelperMethods(sf);

    // 1-hop transitive wrapper discovery (e.g. `_blit(mat, src, texel, target)` calling `this._pass(mat, target)`)
    function collectWrapperHelpers(node) {
      if ((ts.isMethodDeclaration(node) || ts.isFunctionDeclaration(node)) && node.name && node.body) {
        const fnName = getPropName(ts, node.name);
        if (!fnName || helperPassMeta.has(fnName)) return;
        const paramNames = node.parameters.map((p) => (ts.isIdentifier(p.name) ? p.name.text : null));
        let targetParamIdx = -1;
        let matParamIdx = -1;
        let srcParamIdx = -1;

        function scan(n) {
          if (ts.isCallExpression(n)) {
            const callee = ts.isPropertyAccessExpression(n.expression)
              ? n.expression.name.text
              : ts.isIdentifier(n.expression)
                ? n.expression.text
                : null;
            if (callee && helperPassMeta.has(callee)) {
              const inner = helperPassMeta.get(callee);
              if (inner.targetParamIdx >= 0 && n.arguments[inner.targetParamIdx] && ts.isIdentifier(n.arguments[inner.targetParamIdx])) {
                targetParamIdx = paramNames.indexOf(n.arguments[inner.targetParamIdx].text);
              }
              if (inner.matParamIdx >= 0 && n.arguments[inner.matParamIdx] && ts.isIdentifier(n.arguments[inner.matParamIdx])) {
                matParamIdx = paramNames.indexOf(n.arguments[inner.matParamIdx].text);
              }
            }
          }
          if (
            ts.isBinaryExpression(n) &&
            n.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
            ts.isIdentifier(n.right) &&
            n.left.getText(sf).includes('.value')
          ) {
            const idx = paramNames.indexOf(n.right.text);
            if (idx >= 0 && idx !== matParamIdx && idx !== targetParamIdx && srcParamIdx < 0) {
              srcParamIdx = idx;
            }
          }
          ts.forEachChild(n, scan);
        }
        scan(node.body);

        if (targetParamIdx >= 0) {
          helperPassMeta.set(fnName, { targetParamIdx, matParamIdx, srcParamIdx });
        }
      }
      ts.forEachChild(node, collectWrapperHelpers);
    }
    collectWrapperHelpers(sf);

    // ------------------------------------------------------------------
    // Pass 4: Walk each function/method body in control-flow order to emit Passes & Ping-Pong Loops
    // ------------------------------------------------------------------
    let passCounter = 0;

    function analyzeFunctionBody(fnNode, fnName) {
      // Skip the tiny helper bodies themselves (`_pass`, `_blit`) — we trace their call sites!
      if (helperPassMeta.has(fnName)) return;

      const aliasMap = new Map();        // localVar -> { id, rec } | { id: 'screen', isScreen: true }
      const aliasMulti = new Map();      // localVar -> array of targets (for `let src = this.ping; [src, dst] = [dst, src]`)
      const matReadsLive = new Map();    // matKey -> Map<targetId#att, {targetId, attachment}>
      const varReadsLive = new Map();    // uniformVar -> Array<{targetId, attachment}>
      let activeTarget = [{ id: 'screen', isScreen: true }];
      let activeMaterial = null;
      let pendingReads = [];
      let loopDepth = 0;
      const loopHistory = [];

      const recordPendingRead = (reads) => {
        for (const r of reads) pendingReads.push(r);
      };

      const recordMatRead = (matKey, reads) => {
        if (!matKey || !reads.length) return;
        const k = stripThisPrefix(matKey);
        if (!matReadsLive.has(k)) matReadsLive.set(k, new Map());
        const m = matReadsLive.get(k);
        for (const r of reads) m.set(`${r.targetId}#${r.attachment}`, r);
      };

      const collectMaterialReads = (matKey) => {
        const out = [];
        const seen = new Set();
        const add = (r) => {
          const k = `${r.targetId}#${r.attachment}`;
          if (!seen.has(k)) { seen.add(k); out.push(r); }
        };
        if (matKey) {
          const bare = stripThisPrefix(matKey);
          for (const r of quadOrMatReads.get(matKey) ?? []) add(r);
          for (const r of quadOrMatReads.get(bare) ?? []) add(r);
          for (const r of quadOrMatReads.get(`this.${bare}`) ?? []) add(r);
          if (matReadsLive.has(bare)) {
            for (const r of matReadsLive.get(bare).values()) add(r);
          }
        }
        for (const r of pendingReads) add(r);
        return out;
      };

      const emitPass = (node, kind, writeTargets, materialOrQuad, extraReads = []) => {
        const { line } = getLineAndCol(sf, node.getStart(sf));
        const writes = [];
        const writeSet = new Set();
        let mrtCount = 1;
        for (const t of writeTargets) {
          const id = t.isScreen ? 'screen' : t.id;
          if (!writeSet.has(id)) {
            writeSet.add(id);
            writes.push(id);
            if (t.rec?.mrtCount) mrtCount = Math.max(mrtCount, t.rec.mrtCount);
          }
        }
        if (writes.length === 0) writes.push('screen');

        const reads = [];
        const readSeen = new Set();
        for (const r of [...collectMaterialReads(materialOrQuad), ...extraReads]) {
          const k = `${r.targetId}#${r.attachment}`;
          if (!readSeen.has(k)) {
            readSeen.add(k);
            reads.push(r);
          }
        }
        pendingReads = [];

        const passId = `${relFile}::${fnName}#${++passCounter}`;
        passes.push({
          id: passId,
          file: relFile,
          line,
          functionName: fnName,
          kind,
          materialOrQuad: materialOrQuad ?? null,
          writes,
          reads,
          inLoop: loopDepth > 0,
          loopDepth,
          mrtCount,
        });

        // Detect MRT WBOIT pattern (count >= 3 + depthTexture)
        if (mrtCount >= 3) {
          for (const t of writeTargets) {
            if (t.rec?.hasDepthTexture) patterns.add('mrt-wboit');
          }
        }
      };

      const resolveTargetsWithMulti = (expr) => {
        const e = unwrapExpr(ts, expr);
        if (!e) return [];
        const root = exprRootName(ts, e);
        if (root && aliasMulti.has(root)) return aliasMulti.get(root);
        if (root && aliasMulti.has(stripThisPrefix(root))) return aliasMulti.get(stripThisPrefix(root));
        return resolveTargetExprs(e, aliasMap);
      };

      const scanReadsWithAliases = (expr) => {
        const out = scanReadsInNode(expr, aliasMap);
        // Also pick up reads through multi-aliases (ping/pong swap variables `src.textures[0]`)
        const seen = new Set(out.map((x) => `${x.targetId}#${x.attachment}`));
        function walk(n) {
          if (!n) return;
          if (ts.isPropertyAccessExpression(n) && (n.name.text === 'texture' || n.name.text === 'textures' || n.name.text === 'depthTexture')) {
            const root = exprRootName(ts, n.expression);
            const multi = root ? (aliasMulti.get(root) ?? aliasMulti.get(stripThisPrefix(root))) : null;
            if (multi) {
              let att = n.name.text === 'depthTexture' ? 'depth' : 'color';
              if (n.name.text === 'textures' && n.parent && ts.isElementAccessExpression(n.parent) && n.parent.expression === n) {
                const num = getNumericLiteral(ts, n.parent.argumentExpression);
                att = `color[${num !== null ? num : n.parent.argumentExpression.getText(sf)}]`;
              }
              for (const t of multi) {
                if (!t.isScreen) {
                  const k = `${t.id}#${att}`;
                  if (!seen.has(k)) { seen.add(k); out.push({ targetId: t.id, attachment: att }); }
                }
              }
            }
          }
          if (ts.isIdentifier(n) && varReadsLive.has(n.text)) {
            for (const r of varReadsLive.get(n.text)) {
              const k = `${r.targetId}#${r.attachment}`;
              if (!seen.has(k)) { seen.add(k); out.push(r); }
            }
          }
          ts.forEachChild(n, walk);
        }
        walk(expr);
        return out;
      };

      function walkStmt(node) {
        if (!node) return;

        // Track variable declarations for aliases (`let src = this.ping`, `const L = this.levels`, `const { target, resolve } = buffers`, `const fu = this.fftMat.uniforms`)
        if (ts.isVariableDeclaration(node) && node.initializer) {
          if (ts.isIdentifier(node.name)) {
            const vname = node.name.text;
            const targetsHit = resolveTargetsWithMulti(node.initializer);
            if (targetsHit.length === 1) aliasMap.set(vname, targetsHit[0]);
            if (targetsHit.length > 0) aliasMulti.set(vname, targetsHit);

            // Track uniform object alias: `const fu = this.fftMat.uniforms` -> alias `fu` -> `fftMat`
            const initUnwrapped = unwrapExpr(ts, node.initializer);
            if (initUnwrapped && ts.isPropertyAccessExpression(initUnwrapped) && initUnwrapped.name.text === 'uniforms') {
              const owner = exprRootName(ts, initUnwrapped.expression);
              if (owner) aliasMap.set(`uniforms:${vname}`, owner);
            }
          } else if (ts.isObjectBindingPattern(node.name)) {
            for (const el of node.name.elements) {
              if (ts.isIdentifier(el.name)) {
                const prop = el.propertyName ? getPropName(ts, el.propertyName) : el.name.text;
                if (prop && fileTargets.has(prop)) {
                  aliasMap.set(el.name.text, { id: fileTargets.get(prop).id, rec: fileTargets.get(prop) });
                }
              }
            }
          }
        }

        // Track loops (for, for..of, while) and ping-pong swaps inside loops!
        if (ts.isForStatement(node) || ts.isForOfStatement(node) || ts.isWhileStatement(node)) {
          // If `for (const rt of blur)`, bind `rt` to `blur` target!
          if (ts.isForOfStatement(node)) {
            const iterTargets = resolveTargetsWithMulti(node.expression);
            if (iterTargets.length > 0 && ts.isVariableDeclarationList(node.initializer)) {
              const decl = node.initializer.declarations[0];
              if (decl && ts.isIdentifier(decl.name)) {
                aliasMap.set(decl.name.text, iterTargets[0]);
                aliasMulti.set(decl.name.text, iterTargets);
              }
            }
          }

          // Pre-scan loop body for swap destructuring `[a, b] = [b, a]` so both ping and pong link to each other!
          const swapsInLoop = [];
          function findSwaps(n) {
            if (
              ts.isBinaryExpression(n) &&
              n.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
              ts.isArrayLiteralExpression(n.left) &&
              ts.isArrayLiteralExpression(n.right) &&
              n.left.elements.length === 2 &&
              n.right.elements.length === 2 &&
              ts.isIdentifier(n.left.elements[0]) &&
              ts.isIdentifier(n.left.elements[1]) &&
              ts.isIdentifier(n.right.elements[0]) &&
              ts.isIdentifier(n.right.elements[1]) &&
              n.left.elements[0].text === n.right.elements[1].text &&
              n.left.elements[1].text === n.right.elements[0].text
            ) {
              swapsInLoop.push([n.left.elements[0].text, n.left.elements[1].text, n]);
            }
            ts.forEachChild(n, findSwaps);
          }
          findSwaps(node.statement);

          for (const [va, vb, swapNode] of swapsInLoop) {
            const ta = aliasMulti.get(va) ?? (aliasMap.has(va) ? [aliasMap.get(va)] : []);
            const tb = aliasMulti.get(vb) ?? (aliasMap.has(vb) ? [aliasMap.get(vb)] : []);
            const combined = [...ta, ...tb].filter((t) => t && !t.isScreen);
            if (combined.length >= 2) {
              const dedup = [...new Map(combined.map((t) => [t.id, t])).values()];
              aliasMulti.set(va, dedup);
              aliasMulti.set(vb, dedup);
              const { line } = getLineAndCol(sf, swapNode.getStart(sf));
              const bodyText = node.getText(sf);
              const kind = /fft|uSub|uVertical|1\s*<<|butterfly/i.test(bodyText)
                ? 'fft-ping-pong'
                : 'custom-ping-pong';
              pingPongLoops.push({
                id: `${relFile}::pingpong_L${line}`,
                file: relFile,
                line,
                functionName: fnName,
                mechanism: 'swap-destructuring',
                kind,
                targets: dedup.map((t) => t.id),
                loopDepth: loopDepth + 1,
              });
              patterns.add(kind);
            }
          }

          // Pre-scan loop body for loop-carried target variable updates (`src = rt` where `rt` is a loop target)
          function findLoopCarriedAliases(n) {
            if (
              ts.isBinaryExpression(n) &&
              n.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
              ts.isIdentifier(n.left)
            ) {
              const rhsTargets = resolveTargetsWithMulti(n.right);
              if (rhsTargets.length > 0) {
                const prev = aliasMulti.get(n.left.text) ?? (aliasMap.has(n.left.text) ? [aliasMap.get(n.left.text)] : []);
                const merged = [...prev, ...rhsTargets].filter((t) => t && !t.isScreen);
                if (merged.length > 0) {
                  aliasMulti.set(n.left.text, [...new Map(merged.map((t) => [t.id, t])).values()]);
                }
              }
            }
            ts.forEachChild(n, findLoopCarriedAliases);
          }
          findLoopCarriedAliases(node.statement);

          loopDepth++;
          const beforePassCount = passes.length;
          walkStmt(node.statement);
          loopDepth--;

          // Detect cascading mip-pyramid loops (reading & writing the same array RT inside a loop, e.g. `levels[i-1] -> levels[i]` or `for (const rt of blur)`)
          const loopPasses = passes.slice(beforePassCount);
          const loopArrayTargets = new Set();
          for (const lp of loopPasses) {
            for (const wid of lp.writes) {
              const trec = targetsById.get(wid);
              if (trec?.isArray && lp.reads.some((r) => r.targetId === wid)) {
                loopArrayTargets.add(wid);
              }
            }
          }
          for (const tid of loopArrayTargets) {
            const trec = targetsById.get(tid);
            const alreadyRecorded = pingPongLoops.some((l) => l.file === relFile && l.targets.includes(tid) && l.functionName === fnName);
            if (!alreadyRecorded) {
              const { line } = getLineAndCol(sf, node.getStart(sf));
              const loopText = node.getText(sf);
              const kind = trec.arrayLength === 2 || /parity|\^\s*1|1\s*-/i.test(loopText)
                ? 'temporal-ping-pong'
                : 'mip-pyramid';
              pingPongLoops.push({
                id: `${relFile}::loop_L${line}_${stripThisPrefix(trec.name)}`,
                file: relFile,
                line,
                functionName: fnName,
                mechanism: kind === 'mip-pyramid' ? 'array-cascade' : 'parity-flip',
                kind,
                targets: [tid],
                loopDepth: loopDepth + 1,
              });
              patterns.add(kind);
            }
          }
          loopHistory.push(node);
          return;
        }

        // Track assignments:
        // 1. `q.material = matExpr` / `this.mesh.material = matExpr`
        // 2. `uniform.value = rt.texture` / `mat.uniforms.X.value = rt.texture`
        // 3. `src = rt` (e.g. `for (const rt of blur) { ...; src = rt; }`)
        if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
          const lhs = node.left;
          const rhs = node.right;

          if (ts.isPropertyAccessExpression(lhs) && lhs.name.text === 'material') {
            activeMaterial = exprRootName(ts, rhs) ?? rhs.getText(sf);
          } else if (ts.isPropertyAccessExpression(lhs) && lhs.name.text === 'value') {
            const reads = scanReadsWithAliases(rhs);
            if (reads.length > 0) {
              const lhsText = lhs.getText(sf);
              // Check `mat.uniforms.uX.value = ...` or `fu.uIn0.value = ...`
              const mUniforms = /^([\w.]+)\.uniforms\.[\w]+\.value$/.exec(lhsText);
              if (mUniforms) {
                recordMatRead(mUniforms[1], reads);
              } else {
                const root = exprRootName(ts, lhs.expression);
                const aliasedOwner = root ? aliasMap.get(`uniforms:${root.split('.')[0]}`) : null;
                if (aliasedOwner) recordMatRead(aliasedOwner, reads);
                else {
                  recordPendingRead(reads);
                  if (root) varReadsLive.set(root.split('.')[0], reads);
                }
              }
            }
          } else if (ts.isIdentifier(lhs)) {
            const rhsTargets = resolveTargetsWithMulti(rhs);
            if (rhsTargets.length === 1) aliasMap.set(lhs.text, rhsTargets[0]);
            if (rhsTargets.length > 0) {
              const prev = aliasMulti.get(lhs.text) ?? [];
              const merged = [...prev, ...rhsTargets].filter((t) => t && !t.isScreen);
              if (merged.length > 0) aliasMulti.set(lhs.text, [...new Map(merged.map((t) => [t.id, t])).values()]);
            }
          }
        }

        // Track calls!
        if (ts.isCallExpression(node)) {
          const expr = node.expression;

          // A. `renderer.setRenderTarget(rt)`
          if (ts.isPropertyAccessExpression(expr) && expr.name.text === 'setRenderTarget') {
            const arg0 = node.arguments[0];
            if (!arg0 || arg0.kind === ts.SyntaxKind.NullKeyword || arg0.kind === ts.SyntaxKind.UndefinedKeyword) {
              activeTarget = [{ id: 'screen', isScreen: true }];
            } else {
              const resolved = resolveTargetsWithMulti(arg0);
              activeTarget = resolved.length > 0 ? resolved : [{ id: arg0.getText(sf), isScreen: false }];
            }
          }
          // B. `composer.addPass(new *Pass(...))`
          else if (ts.isPropertyAccessExpression(expr) && expr.name.text === 'addPass') {
            const compName = exprRootName(ts, expr.expression);
            const comp = composers.find((c) => c.file === relFile && (c.name === compName || stripThisPrefix(c.name) === stripThisPrefix(compName ?? '')));
            if (comp && node.arguments[0]) {
              const arg0 = unwrapExpr(ts, node.arguments[0]);
              let passName = arg0.getText(sf).slice(0, 40);
              if (ts.isNewExpression(arg0)) {
                passName = arg0.expression.getText(sf).split('.').pop();
              } else if (ts.isIdentifier(arg0)) {
                // Resolve local `const ao = new N8AOPostPass(...)` declaration constructor name
                const sym = checker.getSymbolAtLocation(arg0);
                const decl = sym?.valueDeclaration ?? sym?.getDeclarations?.()?.[0];
                if (decl && ts.isVariableDeclaration(decl) && decl.initializer && ts.isNewExpression(decl.initializer)) {
                  passName = decl.initializer.expression.getText(sf).split('.').pop();
                }
              }
              comp.passes.push(passName);
              emitPass(node, 'composer-pass', [{ id: comp.id, isScreen: false }], passName);
            }
          }
          // C. `renderer.readRenderTargetPixels(rt, ...)` / `readRenderTargetPixelsAsync(rt, ...)`
          else if (
            ts.isPropertyAccessExpression(expr) &&
            (expr.name.text === 'readRenderTargetPixels' || expr.name.text === 'readRenderTargetPixelsAsync')
          ) {
            const { line } = getLineAndCol(sf, node.getStart(sf));
            const arg0 = node.arguments[0];
            const tHit = arg0 ? resolveTargetsWithMulti(arg0) : [];
            readbacks.push({
              file: relFile,
              line,
              functionName: fnName,
              method: expr.name.text,
              isAsync: expr.name.text.endsWith('Async'),
              targetId: tHit[0]?.id ?? (arg0 ? arg0.getText(sf) : null),
            });
            patterns.add(expr.name.text.endsWith('Async') ? 'async-readback' : 'sync-readback');
          }
          // D. Local helper pass call: `this._pass(mat, target)` or `this._blit(mat, src, texel, target)`
          else if (
            (ts.isPropertyAccessExpression(expr) && helperPassMeta.has(expr.name.text)) ||
            (ts.isIdentifier(expr) && helperPassMeta.has(expr.text))
          ) {
            const hName = ts.isPropertyAccessExpression(expr) ? expr.name.text : expr.text;
            const meta = helperPassMeta.get(hName);
            const tArg = node.arguments[meta.targetParamIdx];
            const mArg = meta.matParamIdx >= 0 ? node.arguments[meta.matParamIdx] : null;
            const sArg = meta.srcParamIdx >= 0 ? node.arguments[meta.srcParamIdx] : null;
            const writeTargets = tArg ? resolveTargetsWithMulti(tArg) : [{ id: 'screen', isScreen: true }];
            const matName = mArg ? (exprRootName(ts, mArg) ?? mArg.getText(sf)) : activeMaterial;
            const extraReads = sArg ? scanReadsWithAliases(sArg) : [];
            emitPass(node, 'fullscreen-pass', writeTargets.length ? writeTargets : [{ id: 'screen', isScreen: true }], matName, extraReads);
          }
          // E. `.render(...)` calls (renderer.render, quadMesh.render(renderer), fullscreenQuad.render(renderer, rt))
          else if (ts.isPropertyAccessExpression(expr) && expr.name.text === 'render') {
            const recv = expr.expression;
            const recvName = exprRootName(ts, recv) ?? recv.getText(sf);
            const recvBare = stripThisPrefix(recvName);
            const recvType = checker.getTypeAtLocation(recv);
            const resolvedRecv = resolveThreeTypeFromType(ts, checker, isFromThreeDeclaration, recvType);
            const recvThreeType = resolvedRecv?.threeType ?? null;

            // Case E1: 2-arg FullscreenQuad-style `q.render(renderer, targetRt)`
            if (
              node.arguments.length >= 2 &&
              (quadRenderWrappers.has(recvName) || quadRenderWrappers.has(recvBare) || resolveTargetsWithMulti(node.arguments[1]).some((t) => !t.isScreen))
            ) {
              const tTargets = resolveTargetsWithMulti(node.arguments[1]);
              if (tTargets.length > 0 && !tTargets.every((t) => t.isScreen)) {
                emitPass(node, 'fullscreen-pass', tTargets, activeMaterial ?? recvBare);
              } else {
                emitPass(node, 'scene-render', activeTarget, activeMaterial ?? node.arguments[0]?.getText(sf));
              }
            }
            // Case E2: 1-arg QuadMesh `quad.render(renderer)` (including conditional `(cond ? blurFirst : blurNext).render(renderer)`)
            else if (
              node.arguments.length === 1 &&
              (recvThreeType === 'QuadMesh' || recvThreeType === 'FullScreenQuad' || quadRenderWrappers.has(recvBare) || ts.isConditionalExpression(unwrapExpr(ts, recv)) || quadOrMatReads.has(recvBare))
            ) {
              const unwrappedRecv = unwrapExpr(ts, recv);
              const quadNames = ts.isConditionalExpression(unwrappedRecv)
                ? [unwrappedRecv.whenTrue.getText(sf), unwrappedRecv.whenFalse.getText(sf)]
                : [recvBare];
              const extraReads = [];
              for (const qn of quadNames) {
                for (const r of quadOrMatReads.get(qn) ?? []) extraReads.push(r);
              }
              emitPass(node, 'quad-mesh', activeTarget, quadNames.join('|'), extraReads);
            }
            // Case E3: Standard `renderer.render(scene, camera)`
            else if (node.arguments.length >= 2) {
              // Check if a resolve mesh with pre-bound RT textures was added to scene (e.g. `foliage-pass.js`)
              const extraReads = [];
              if (activeTarget.every((t) => t.isScreen)) {
                for (const [k, reads] of quadOrMatReads.entries()) {
                  if (!k.startsWith('fn:') && !k.startsWith('this.') && fnNode.getText(sf).includes(`add(${k})`)) {
                    for (const r of reads) extraReads.push(r);
                  }
                }
              }
              emitPass(node, 'scene-render', activeTarget, activeMaterial ?? node.arguments[0]?.getText(sf), extraReads);
            }
          }
        }

        ts.forEachChild(node, walkStmt);
      }

      walkStmt(fnNode);

      // Post-function check: detect non-loop temporal parity flips on 2-element RT arrays
      // (e.g. `PostFX._meterExposure` using `adapt[this._cur]` -> `adapt[this._cur ^ 1]`, or `optics.ts` `taaHistory[taaIndex]` -> `taaHistory[1 - taaIndex]`)
      const fnText = fnNode.getText(sf);
      for (const trec of fileTargets.values()) {
        if (!trec.isArray) continue;
        const already = pingPongLoops.some((l) => l.file === relFile && l.targets.includes(trec.id) && l.functionName === fnName);
        if (already) continue;
        const fnPasses = passes.filter((p) => p.file === relFile && p.functionName === fnName);
        const selfReadWrite = fnPasses.some((p) => p.writes.includes(trec.id) && p.reads.some((r) => r.targetId === trec.id));
        if (selfReadWrite && (/\^\s*=?\s*1|\b1\s*-\s*[a-zA-Z_$]|parity/i.test(fnText) || trec.arrayLength === 2)) {
          const { line } = getLineAndCol(sf, fnNode.getStart(sf));
          pingPongLoops.push({
            id: `${relFile}::temporal_L${line}_${stripThisPrefix(trec.name)}`,
            file: relFile,
            line,
            functionName: fnName,
            mechanism: 'parity-flip',
            kind: 'temporal-ping-pong',
            targets: [trec.id],
            loopDepth: 0,
          });
          patterns.add('temporal-ping-pong');
        }
      }
    }

    // Visit every function/method/constructor in the file (skipping nested callbacks already walked by parent)
    function visitFunctions(node) {
      if (ts.isMethodDeclaration(node) || ts.isFunctionDeclaration(node) || ts.isConstructorDeclaration(node)) {
        const fnName = ts.isConstructorDeclaration(node)
          ? 'constructor'
          : (getPropName(ts, node.name) ?? '<anonymous>');
        if (node.body) {
          analyzeFunctionBody(node.body, fnName);
          // Also check named nested functions inside factory functions (like `renderWorld` inside `optics()`, `draw` inside `foliagePass()`)
          function findNestedNamedFns(n) {
            if (ts.isFunctionDeclaration(n) && n.name && n.body) {
              analyzeFunctionBody(n.body, n.name.text);
              return;
            }
            if (ts.isFunctionExpression(n) && n.name && n.body) {
              analyzeFunctionBody(n.body, n.name.text);
              return;
            }
            if (ts.isMethodDeclaration(n) && n.name && n.body) {
              analyzeFunctionBody(n.body, getPropName(ts, n.name) ?? '<method>');
              return;
            }
            ts.forEachChild(n, findNestedNamedFns);
          }
          ts.forEachChild(node.body, findNestedNamedFns);
          return;
        }
      }
      ts.forEachChild(node, visitFunctions);
    }
    visitFunctions(sf);

    // Also analyze top-level statements for simple script-style Three.js apps (not wrapped in functions/classes)
    const topStmts = sf.statements.filter(
      (s) => !ts.isFunctionDeclaration(s) && !ts.isClassDeclaration(s) && !ts.isImportDeclaration(s),
    );
    if (topStmts.length > 0) {
      const hasTopCalls = topStmts.some((s) => /setRenderTarget|addPass|\.render\s*\(/.test(s.getText(sf)));
      if (hasTopCalls) {
        analyzeFunctionBody(sf, '<module>');
      }
    }
  }

  // ------------------------------------------------------------------
  // Pass 5: Build deterministic producer -> consumer edges across the whole program
  // ------------------------------------------------------------------
  const writersByTarget = new Map(); // targetId -> Pass[]
  for (const p of passes) {
    for (const w of p.writes) {
      if (w === 'screen') continue;
      if (!writersByTarget.has(w)) writersByTarget.set(w, []);
      writersByTarget.get(w).push(p);
    }
  }

  const edgeKeys = new Set();
  for (const consumer of passes) {
    for (const r of consumer.reads) {
      const producers = writersByTarget.get(r.targetId) ?? [];
      for (const producer of producers) {
        const kind = producer.id === consumer.id ? 'feedback' : 'dataflow';
        const key = `${producer.id}->${consumer.id}@${r.targetId}#${r.attachment}`;
        if (!edgeKeys.has(key)) {
          edgeKeys.add(key);
          edges.push({
            fromPassId: producer.id,
            toPassId: consumer.id,
            targetId: r.targetId,
            attachment: r.attachment,
            kind,
          });
        }
      }
    }
  }

  // Composer sequential pass edges
  for (const comp of composers) {
    const compPasses = passes.filter((p) => p.kind === 'composer-pass' && p.writes.includes(comp.id));
    for (let i = 1; i < compPasses.length; i++) {
      const key = `${compPasses[i - 1].id}->${compPasses[i].id}@${comp.id}#composer`;
      if (!edgeKeys.has(key)) {
        edgeKeys.add(key);
        edges.push({
          fromPassId: compPasses[i - 1].id,
          toPassId: compPasses[i].id,
          targetId: comp.id,
          attachment: 'composer',
          kind: 'dataflow',
        });
      }
    }
  }

  // Deterministic ordering across all output arrays
  targets.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line || a.id.localeCompare(b.id));
  passes.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line || a.id.localeCompare(b.id));
  edges.sort((a, b) => a.fromPassId.localeCompare(b.fromPassId) || a.toPassId.localeCompare(b.toPassId) || a.targetId.localeCompare(b.targetId));
  pingPongLoops.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line || a.id.localeCompare(b.id));
  composers.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line || a.id.localeCompare(b.id));
  readbacks.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line);
  cubeProbes.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line || a.id.localeCompare(b.id));

  return {
    targets,
    passes,
    edges,
    pingPongLoops,
    composers,
    readbacks,
    cubeProbes,
    patterns: [...patterns].sort(),
    summary: {
      targetCount: targets.length,
      passCount: passes.length,
      edgeCount: edges.length,
      pingPongLoopCount: pingPongLoops.length,
      composerCount: composers.length,
      readbackCount: readbacks.length,
      cubeProbeCount: cubeProbes.length,
      patterns: [...patterns].sort(),
    },
  };
}
