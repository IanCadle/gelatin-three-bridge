// @gelatin/three-bridge/migrate — Tier-2 TSL (`three/tsl` NodeMaterial) -> Native `defineMaterial()` FieldGraph Lifter
// Translates Three.js TSL Node AST into clean, human-editable `@gelatin/engine` `defineMaterial()` JS/TS source code
// supporting Var/If/Loop/positionOffset, uniforms, and @group(2) external textures — NEVER dumping raw WGSL blobs!
// Honestly routes unsupported PhysicalLightingModel / LightingModel / EnvironmentNode subclasses to Tier-3 workItems.

import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

const NODE_MATERIAL_TYPES = new Set([
  'MeshStandardNodeMaterial',
  'MeshPhysicalNodeMaterial',
  'MeshBasicNodeMaterial',
  'MeshLambertNodeMaterial',
  'MeshPhongNodeMaterial',
  'NodeMaterial',
]);

const TSL_SLOT_TO_CHANNEL = new Map([
  ['colorNode', 'color'],
  ['roughnessNode', 'roughness'],
  ['metalnessNode', 'metallic'],
  ['emissiveNode', 'emissive'],
  ['aoNode', 'ao'],
  ['clearcoatNode', 'clearcoat'],
  ['clearcoatRoughnessNode', 'clearcoatRoughness'],
  ['normalNode', 'normalOffset'],
  ['opacityNode', 'opacity'],
  ['positionNode', 'positionOffset'],
  ['fragmentNode', 'color'],
]);

const TSL_IDENT_MAP = new Map([
  ['positionLocal', 'f.pos'],
  ['positionWorld', 'f.pos'],
  ['positionGeometry', 'f.pos'],
  ['normalLocal', 'f.normal'],
  ['normalWorld', 'f.normal'],
  ['normalGeometry', 'f.normal'],
  ['cameraPosition', 'f.cameraPos'],
  ['time', 'f.time'],
  ['vertexColor', 'f.vertexColor'],
]);

const TSL_ZERO_ARG_FN_MAP = new Map([
  ['uv', 'f.uv'],
  ['timerLocal', 'f.time'],
  ['timerGlobal', 'f.time'],
  ['positionLocal', 'f.pos'],
  ['positionWorld', 'f.pos'],
  ['normalLocal', 'f.normal'],
  ['normalWorld', 'f.normal'],
]);

const TSL_PREFIX_FN_MAP = new Map([
  ['float', 'f.float'],
  ['vec2', 'f.vec2'],
  ['vec3', 'f.vec3'],
  ['vec4', 'f.vec4'],
  ['color', 'f.color'],
  ['mix', 'f.mix'],
  ['smoothstep', 'f.smoothstep'],
  ['clamp', 'f.clamp'],
  ['saturate', 'f.saturate'],
  ['step', 'f.step'],
  ['dot', 'f.dot'],
  ['cross', 'f.cross'],
  ['sin', 'f.sin'],
  ['cos', 'f.cos'],
  ['tan', 'f.tan'],
  ['abs', 'f.abs'],
  ['min', 'f.min'],
  ['max', 'f.max'],
  ['pow', 'f.pow'],
  ['exp', 'f.exp'],
  ['log', 'f.log'],
  ['sqrt', 'f.sqrt'],
  ['floor', 'f.floor'],
  ['ceil', 'f.ceil'],
  ['round', 'f.round'],
  ['fract', 'f.fract'],
  ['sign', 'f.sign'],
  ['normalize', 'f.normalize'],
  ['length', 'f.length'],
  ['distance', 'f.distance'],
  ['reflect', 'f.reflect'],
  ['atan', 'f.atan'],
  ['atan2', 'f.atan2'],
  ['mod', 'f.mod'],
  ['Var', 'f.Var'],
]);

const TSL_METHOD_RENAME = new Map([
  ['negate', 'neg'],
  ['lessThan', 'lt'],
  ['lessThanEqual', 'le'],
  ['greaterThan', 'gt'],
  ['greaterThanEqual', 'ge'],
  ['equal', 'eq'],
  ['notEqual', 'ne'],
  ['assign', 'assign'],
  ['addAssign', 'addAssign'],
  ['subAssign', 'subAssign'],
  ['mulAssign', 'mulAssign'],
  ['divAssign', 'divAssign'],
  ['add', 'add'],
  ['sub', 'sub'],
  ['mul', 'mul'],
  ['div', 'div'],
  ['pow', 'pow'],
  ['abs', 'abs'],
  ['min', 'min'],
  ['max', 'max'],
  ['clamp', 'clamp'],
  ['saturate', 'saturate'],
  ['mix', 'mix'],
  ['smoothstep', 'smoothstep'],
  ['step', 'step'],
  ['fract', 'fract'],
  ['floor', 'floor'],
  ['ceil', 'ceil'],
  ['round', 'round'],
  ['sin', 'sin'],
  ['cos', 'cos'],
  ['dot', 'dot'],
  ['cross', 'cross'],
  ['normalize', 'normalize'],
  ['length', 'length'],
  ['distance', 'distance'],
  ['reflect', 'reflect'],
  ['sqrt', 'sqrt'],
  ['exp', 'exp'],
  ['log', 'log'],
]);

const VALID_SWIZZLE_RE = /^[xyzwrgba]{1,4}$/;

function addImport(importsMap, specifier, name) {
  if (!importsMap.has(specifier)) importsMap.set(specifier, new Set());
  importsMap.get(specifier).add(name);
}

function sanitizeIdent(raw, fallback = 'tex') {
  const clean = String(raw ?? '').replace(/[^A-Za-z0-9_]/g, '_').replace(/^_+/, '');
  return clean || fallback;
}

/**
 * Translates a single Three.js TSL AST expression node into clean Gelatin `FieldBuilderContext` (`f.*`) source code.
 */
export function translateTslExprToFieldGraph(node, state) {
  const { ts, sf, uniforms, textures, tslAliases } = state;
  if (!node) return '0';

  if (ts.isParenthesizedExpression(node)) {
    return `(${translateTslExprToFieldGraph(node.expression, state)})`;
  }
  if (ts.isAsExpression(node) || ts.isNonNullExpression(node)) {
    return translateTslExprToFieldGraph(node.expression, state);
  }
  if (ts.isNumericLiteral(node) || ts.isStringLiteral(node)) {
    return node.getText(sf);
  }
  if (node.kind === ts.SyntaxKind.TrueKeyword) return 'true';
  if (node.kind === ts.SyntaxKind.FalseKeyword) return 'false';
  if (ts.isPrefixUnaryExpression(node)) {
    const op = node.operator === ts.SyntaxKind.MinusToken ? '-' : node.operator === ts.SyntaxKind.PlusToken ? '+' : '!';
    return `${op}${translateTslExprToFieldGraph(node.operand, state)}`;
  }

  // Identifiers (built-in TSL inputs, hoisted uniforms, or local vars)
  if (ts.isIdentifier(node)) {
    const name = node.text;
    const orig = tslAliases.get(name) ?? name;
    if (TSL_IDENT_MAP.has(orig)) return TSL_IDENT_MAP.get(orig);
    if (uniforms.has(name)) {
      const u = uniforms.get(name);
      return `f.uniform(${JSON.stringify(name)}, ${u.defaultExpr})`;
    }
    return name;
  }

  // Property access (swizzles `.xyz`, `.r`, `.xy` or nested property)
  if (ts.isPropertyAccessExpression(node)) {
    const prop = node.name.text;
    const base = translateTslExprToFieldGraph(node.expression, state);
    if (VALID_SWIZZLE_RE.test(prop)) {
      return `${base}.${prop}`;
    }
    return `${base}.${prop}`;
  }

  // Call expressions
  if (ts.isCallExpression(node)) {
    const expr = node.expression;

    // 1. Immediately invoked `Fn(() => { ... })()`
    if (
      ts.isCallExpression(expr) &&
      ts.isIdentifier(expr.expression) &&
      (tslAliases.get(expr.expression.text) ?? expr.expression.text) === 'Fn' &&
      expr.arguments.length >= 1
    ) {
      const fnArg = expr.arguments[0];
      if (ts.isArrowFunction(fnArg) || ts.isFunctionExpression(fnArg)) {
        if (!ts.isBlock(fnArg.body)) {
          return translateTslExprToFieldGraph(fnArg.body, state);
        }
        return translateTslBlockToIife(fnArg.body, state);
      }
    }

    // 2. Direct TSL function calls (`uv()`, `vec3(...)`, `mix(...)`, `select(...)`, `uniform(...)`, `texture(...)`, `texture3D(...)`)
    if (ts.isIdentifier(expr)) {
      const rawName = expr.text;
      const fnName = tslAliases.get(rawName) ?? rawName;

      if (TSL_ZERO_ARG_FN_MAP.has(fnName) && node.arguments.length === 0) {
        return TSL_ZERO_ARG_FN_MAP.get(fnName);
      }

      if (fnName === 'select' && node.arguments.length === 3) {
        const cond = translateTslExprToFieldGraph(node.arguments[0], state);
        const a = translateTslExprToFieldGraph(node.arguments[1], state);
        const b = translateTslExprToFieldGraph(node.arguments[2], state);
        return `(${cond}).select(${a}, ${b})`;
      }

      if (fnName === 'uniform' && node.arguments.length >= 1) {
        const defaultExpr = lowerUniformDefault(node.arguments[0], ts, sf);
        const uName = `u_${uniforms.size}`;
        uniforms.set(uName, { name: uName, defaultExpr, type: inferUniformType(node.arguments[0], ts, sf) });
        return `f.uniform(${JSON.stringify(uName)}, ${defaultExpr})`;
      }

      if ((fnName === 'texture' || fnName === 'texture3D') && node.arguments.length >= 1) {
        const texRaw = node.arguments[0].getText(sf);
        const texKey = sanitizeIdent(texRaw.split('.').pop(), `tex${textures.size}`);
        const dim = fnName === 'texture3D' ? '3d' : '2d';
        if (!textures.has(texKey)) {
          textures.set(texKey, { name: texKey, dimension: dim, sourceExpr: texRaw });
        }
        const uvExpr = node.arguments[1] ? translateTslExprToFieldGraph(node.arguments[1], state) : 'f.uv';
        return `f.sampleTexture(${uvExpr}, { texture: ${JSON.stringify(texKey)} })`;
      }

      if (TSL_PREFIX_FN_MAP.has(fnName)) {
        const args = node.arguments.map((a) => translateTslExprToFieldGraph(a, state));
        return `${TSL_PREFIX_FN_MAP.get(fnName)}(${args.join(', ')})`;
      }

      const args = node.arguments.map((a) => translateTslExprToFieldGraph(a, state));
      return `${rawName}(${args.join(', ')})`;
    }

    // 3. Chained method calls (`a.add(b)`, `x.oneMinus()`, `x.toVar()`, `cond.and(b)`, `tex.sample(u)`)
    if (ts.isPropertyAccessExpression(expr)) {
      const m = expr.name.text;
      const recv = translateTslExprToFieldGraph(expr.expression, state);
      const args = node.arguments.map((a) => translateTslExprToFieldGraph(a, state));

      if (m === 'oneMinus' && args.length === 0) {
        return `f.sub(1, ${recv})`;
      }
      if (m === 'toVar') {
        return `f.Var(${recv})`;
      }
      if (m === 'and' && args.length === 1) {
        return `f.and(${recv}, ${args[0]})`;
      }
      if (m === 'or' && args.length === 1) {
        return `f.or(${recv}, ${args[0]})`;
      }
      if (m === 'not' && args.length === 0) {
        return `f.not(${recv})`;
      }
      if (m === 'reciprocal' && args.length === 0) {
        return `f.div(1, ${recv})`;
      }
      if (m === 'sample' && args.length >= 1) {
        const texKey = sanitizeIdent(expr.expression.getText(sf).split('.').pop(), `tex${textures.size}`);
        if (!textures.has(texKey)) {
          textures.set(texKey, { name: texKey, dimension: '2d', sourceExpr: expr.expression.getText(sf) });
        }
        return `f.sampleTexture(${args[0]}, { texture: ${JSON.stringify(texKey)} })`;
      }
      if (TSL_METHOD_RENAME.has(m)) {
        return `${recv}.${TSL_METHOD_RENAME.get(m)}(${args.join(', ')})`;
      }
      return `${recv}.${m}(${args.join(', ')})`;
    }
  }

  // Binary JS arithmetic expressions
  if (ts.isBinaryExpression(node)) {
    const l = translateTslExprToFieldGraph(node.left, state);
    const r = translateTslExprToFieldGraph(node.right, state);
    return `${l} ${node.operatorToken.getText(sf)} ${r}`;
  }

  return node.getText(sf);
}

function translateTslStatement(stmt, state, indent = '    ') {
  const { ts, sf, tslAliases } = state;

  if (ts.isVariableStatement(stmt)) {
    const kw = stmt.declarationList.flags & ts.NodeFlags.Const ? 'const' : 'let';
    const decls = stmt.declarationList.declarations.map((d) => {
      const name = d.name.getText(sf);
      const init = d.initializer ? translateTslExprToFieldGraph(d.initializer, state) : 'undefined';
      return `${name} = ${init}`;
    });
    return `${indent}${kw} ${decls.join(', ')};`;
  }

  if (ts.isReturnStatement(stmt)) {
    return `${indent}return ${stmt.expression ? translateTslExprToFieldGraph(stmt.expression, state) : ''};`;
  }

  if (ts.isExpressionStatement(stmt)) {
    const e = stmt.expression;
    // Handle `If(cond, () => { ... }).Else(() => { ... })` and `Loop(N, ({ i }) => { ... })`
    if (ts.isCallExpression(e)) {
      const text = translateTslControlCall(e, state, indent);
      if (text) return `${indent}${text};`;
    }
    return `${indent}${translateTslExprToFieldGraph(e, state)};`;
  }

  return `${indent}${stmt.getText(sf)}`;
}

function translateTslControlCall(callExpr, state, indent) {
  const { ts, sf, tslAliases } = state;
  const expr = callExpr.expression;

  // Chained `.ElseIf(...)` / `.Else(...)` on `If(...)`
  if (ts.isPropertyAccessExpression(expr) && (expr.name.text === 'Else' || expr.name.text === 'ElseIf')) {
    const base = ts.isCallExpression(expr.expression) ? translateTslControlCall(expr.expression, state, indent) : null;
    if (!base) return null;
    if (expr.name.text === 'Else' && callExpr.arguments[0] && (ts.isArrowFunction(callExpr.arguments[0]) || ts.isFunctionExpression(callExpr.arguments[0]))) {
      const body = formatArrowBody(callExpr.arguments[0], state, indent);
      return `${base}.Else(() => ${body})`;
    }
    if (expr.name.text === 'ElseIf' && callExpr.arguments.length >= 2) {
      const cond = translateTslExprToFieldGraph(callExpr.arguments[0], state);
      const body = formatArrowBody(callExpr.arguments[1], state, indent);
      return `${base}.ElseIf(${cond}, () => ${body})`;
    }
  }

  if (ts.isIdentifier(expr)) {
    const fnName = tslAliases.get(expr.text) ?? expr.text;
    if (fnName === 'If' && callExpr.arguments.length >= 2) {
      const cond = translateTslExprToFieldGraph(callExpr.arguments[0], state);
      const body = formatArrowBody(callExpr.arguments[1], state, indent);
      return `f.If(${cond}, () => ${body})`;
    }
    if (fnName === 'Loop' && callExpr.arguments.length >= 2) {
      const count = translateTslExprToFieldGraph(callExpr.arguments[0], state);
      const cb = callExpr.arguments[1];
      if (ts.isArrowFunction(cb) || ts.isFunctionExpression(cb)) {
        const paramText = cb.parameters.length > 0 ? cb.parameters.map((p) => p.getText(sf)).join(', ') : '';
        const body = formatArrowBody(cb, state, indent);
        return `f.Loop(${count}, (${paramText}) => ${body})`;
      }
    }
  }
  return null;
}

function formatArrowBody(fnNode, state, indent) {
  const { ts } = state;
  if (ts.isBlock(fnNode.body)) {
    const inner = fnNode.body.statements.map((s) => translateTslStatement(s, state, `${indent}  `)).join('\n');
    return `{\n${inner}\n${indent}}`;
  }
  return `{ ${translateTslExprToFieldGraph(fnNode.body, state)}; }`;
}

function translateTslBlockToIife(block, state) {
  const lines = block.statements.map((s) => translateTslStatement(s, state, '      '));
  return `(() => {\n${lines.join('\n')}\n    })()`;
}

function lowerUniformDefault(argNode, ts, sf) {
  if (ts.isNumericLiteral(argNode)) return argNode.text;
  if (ts.isPrefixUnaryExpression(argNode) && ts.isNumericLiteral(argNode.operand)) return argNode.getText(sf);
  if (ts.isNewExpression(argNode)) {
    const name = argNode.expression.getText(sf).split('.').pop();
    const args = (argNode.arguments ?? []).map((a) => a.getText(sf));
    if (name === 'Vector2') return `[${args[0] ?? '0'}, ${args[1] ?? '0'}]`;
    if (name === 'Vector3') return `[${args[0] ?? '0'}, ${args[1] ?? '0'}, ${args[2] ?? '0'}]`;
    if (name === 'Vector4') return `[${args[0] ?? '0'}, ${args[1] ?? '0'}, ${args[2] ?? '0'}, ${args[3] ?? '0'}]`;
    if (name === 'Color') {
      if (args.length === 3) return `[${args[0]}, ${args[1]}, ${args[2]}]`;
      if (args.length === 1 && /^0x[0-9a-f]+$/i.test(args[0])) {
        const hex = Number(args[0]);
        return `[${(((hex >> 16) & 255) / 255).toFixed(4)}, ${(((hex >> 8) & 255) / 255).toFixed(4)}, ${((hex & 255) / 255).toFixed(4)}]`;
      }
      return '[1, 1, 1]';
    }
  }
  return argNode.getText(sf);
}

function inferUniformType(argNode, ts, sf) {
  if (ts.isNumericLiteral(argNode) || ts.isPrefixUnaryExpression(argNode)) return 'f32';
  if (ts.isNewExpression(argNode)) {
    const name = argNode.expression.getText(sf).split('.').pop();
    if (name === 'Vector2') return 'vec2f';
    if (name === 'Vector3' || name === 'Color') return 'vec3f';
    if (name === 'Vector4') return 'vec4f';
    if (name === 'Matrix4') return 'mat4x4f';
  }
  return 'f32';
}

function extractInlineMaterialDefaults(ts, newExpr, sf) {
  const defaults = {};
  const arg0 = newExpr.arguments?.[0];
  if (!arg0 || !ts.isObjectLiteralExpression(arg0)) return defaults;
  for (const prop of arg0.properties) {
    if (!ts.isPropertyAssignment(prop)) continue;
    const key = ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name) ? prop.name.text : null;
    if (!key) continue;
    if (key === 'roughness' || key === 'opacity' || key === 'clearcoat') {
      defaults[key] = prop.initializer.getText(sf);
    } else if (key === 'metalness') {
      defaults.metallic = prop.initializer.getText(sf);
    } else if (key === 'color') {
      const txt = prop.initializer.getText(sf);
      defaults.color = /^0x([0-9a-f]{6})$/i.test(txt) ? `'#${txt.slice(2)}'` : txt;
    } else if (key === 'side' && /DoubleSide/.test(prop.initializer.getText(sf))) {
      defaults.doubleSided = 'true';
    }
  }
  return defaults;
}

/**
 * Lifts Three.js TSL NodeMaterials in `ctx.sourceFile` to clean native `defineMaterial()` FieldGraph
 * JS/TS code, and routes unsupported `PhysicalLightingModel` / `LightingModel` subclasses to Tier-3 `workItems`.
 */
export function liftTslMaterials(ctx) {
  const { sourceFile: sf, ts, symbolTable, patches, imports, workItems } = ctx;
  const relFile = ctx.relFile ?? sf.fileName.replace(/\\/g, '/');
  const fileSym = symbolTable?.byFile?.[relFile] ?? null;

  const liftedMaterials = [];
  let workItemCount = 0;

  // 1. Collect TSL alias map (`import { Fn as myFn, ... } from 'three/tsl'`)
  const tslAliases = new Map();
  for (const imp of fileSym?.imports ?? []) {
    if (imp.family === 'three-tsl') {
      for (const b of imp.bindings) tslAliases.set(b.localName, b.importedName);
    }
  }

  // 2. Honestly route Tier-3 lighting model subclasses (`PhysicalLightingModel`, `LightingModel`, `EnvironmentNode`)
  for (const cls of fileSym?.classes ?? []) {
    if (cls.tier === 'tier3' && /LightingModel|EnvironmentNode|Node$/.test(cls.baseThreeType)) {
      const id = `MIG-TSL-LM-${cls.className}`;
      const marker = formatBlockingMarker(id);
      workItems.push(
        createWorkItem({
          id,
          category: 'custom_lighting_model',
          files: [relFile],
          legacyConstructs: [`class ${cls.className} extends ${cls.baseThreeType}`],
          extractedUniforms: [],
          targetGelatinApi: [
            '@gelatin/engine#defineMaterial',
            '@gelatin/engine/compute#uploadTexture',
            '@gelatin/engine#viewer.setMaterialTextures',
          ],
          invariants: [
            'preserve_pbr_energy_conservation',
            'bind_external_textures_group2_max_16_sampled',
            'zero_three_tsl_runtime_shim',
          ],
          blockingGate0Marker: marker,
          description: `Custom Three.js lighting model subclass ${cls.className} (extends ${cls.baseThreeType}) in ${relFile} requires native Gelatin defineMaterial() + @group(2) probe texture re-architecture.`,
        }),
      );
      workItemCount++;
      patches.insert(cls.start, `/* ${marker}: re-architect ${cls.className} onto defineMaterial() + @group(2) textures */\n`, `tier3-tsl-${cls.className}`);
    }
  }

  // 3. Discover top-level / block-level `const uFoo = uniform(...)` declarations
  const uniforms = new Map();
  const uniformDeclSpans = [];
  function scanUniforms(node) {
    if (ts.isVariableStatement(node)) {
      for (const d of node.declarationList.declarations) {
        if (
          ts.isIdentifier(d.name) &&
          d.initializer &&
          ts.isCallExpression(d.initializer) &&
          ts.isIdentifier(d.initializer.expression) &&
          (tslAliases.get(d.initializer.expression.text) ?? d.initializer.expression.text) === 'uniform' &&
          d.initializer.arguments.length >= 1
        ) {
          uniforms.set(d.name.text, {
            name: d.name.text,
            defaultExpr: lowerUniformDefault(d.initializer.arguments[0], ts, sf),
            type: inferUniformType(d.initializer.arguments[0], ts, sf),
          });
          if (node.declarationList.declarations.length === 1) {
            uniformDeclSpans.push({ name: d.name.text, start: node.getStart(sf), end: node.getEnd() });
          }
        }
      }
    }
    ts.forEachChild(node, scanUniforms);
  }
  scanUniforms(sf);

  // 4. Find `const mat = new MeshStandardNodeMaterial(...)` + its `mat.<slot>Node = ...` assignments in the same statement list
  const usedUniformNames = new Set();

  function processStatementList(stmts) {
    const matNodes = new Map(); // varName -> { declStmt, decl, newExpr, threeType, defaults, slots: [], slotStmts: [] }

    for (const stmt of stmts) {
      if (ts.isVariableStatement(stmt) && stmt.declarationList.declarations.length === 1) {
        const d = stmt.declarationList.declarations[0];
        if (ts.isIdentifier(d.name) && d.initializer && ts.isNewExpression(d.initializer)) {
          const ctorName = d.initializer.expression.getText(sf).split('.').pop();
          if (NODE_MATERIAL_TYPES.has(ctorName)) {
            matNodes.set(d.name.text, {
              varName: d.name.text,
              declStmt: stmt,
              decl: d,
              newExpr: d.initializer,
              threeType: ctorName,
              defaults: extractInlineMaterialDefaults(ts, d.initializer, sf),
              slots: [],
              slotStmts: [],
            });
          }
        }
      } else if (
        ts.isExpressionStatement(stmt) &&
        ts.isBinaryExpression(stmt.expression) &&
        stmt.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
        ts.isPropertyAccessExpression(stmt.expression.left) &&
        ts.isIdentifier(stmt.expression.left.expression)
      ) {
        const targetVar = stmt.expression.left.expression.text;
        const prop = stmt.expression.left.name.text;
        const rec = matNodes.get(targetVar);
        if (rec && TSL_SLOT_TO_CHANNEL.has(prop)) {
          rec.slots.push({ slot: prop, channel: TSL_SLOT_TO_CHANNEL.get(prop), rhs: stmt.expression.right });
          rec.slotStmts.push(stmt);
        }
      }
    }

    // Emit clean `defineMaterial(...)` for every NodeMaterial that has at least one lifted TSL slot
    for (const rec of matNodes.values()) {
      if (rec.slots.length === 0) continue;

      const textures = new Map();
      const localUniforms = new Map(uniforms);
      const state = { ts, sf, uniforms: localUniforms, textures, tslAliases };

      const channels = { ...rec.defaults };
      const bodyLines = [];
      let hasVertexStage = false;

      for (const s of rec.slots) {
        if (s.channel === 'positionOffset') hasVertexStage = true;
        // Track which hoisted uniforms are referenced inside this material
        const rhsText = s.rhs.getText(sf);
        for (const uName of uniforms.keys()) {
          if (new RegExp(`\\b${uName}\\b`).test(rhsText)) usedUniformNames.add(uName);
        }
        const translated = translateTslExprToFieldGraph(s.rhs, state);
        channels[s.channel] = translated;
      }

      const channelEntries = Object.entries(channels).map(([k, v]) => `    ${k}: ${v},`);
      const builderBody = bodyLines.length > 0
        ? `{\n${bodyLines.join('\n')}\n  return {\n${channelEntries.join('\n')}\n  };\n}`
        : `({\n${channelEntries.join('\n')}\n})`;

      const optsParts = [];
      if (textures.size > 0) {
        const texDefs = [...textures.values()]
          .map((t) => `${JSON.stringify(t.name)}: { dimension: ${JSON.stringify(t.dimension)} }`)
          .join(', ');
        optsParts.push(`textures: { ${texDefs} }`);
      }
      if (rec.threeType === 'MeshBasicNodeMaterial') {
        optsParts.push('unlit: true');
      }
      const optsArg = optsParts.length > 0 ? `, { ${optsParts.join(', ')} }` : '';
      const replacement = `defineMaterial(${JSON.stringify(rec.varName)}, (f) => ${builderBody}${optsArg})`;

      patches.replace(rec.newExpr.getStart(sf), rec.newExpr.getEnd(), replacement, `lift-tsl:${rec.varName}`);
      for (const slotStmt of rec.slotStmts) {
        patches.removeLine(slotStmt.getStart(sf), slotStmt.getEnd(), `remove-tsl-slot:${rec.varName}`);
      }

      addImport(imports, '@gelatin/engine', 'defineMaterial');
      liftedMaterials.push({
        varName: rec.varName,
        threeType: rec.threeType,
        channels: Object.keys(channels),
        hasVertexStage,
        textures: [...textures.values()],
        code: replacement,
      });
    }
  }

  function walkBlocks(node) {
    if (ts.isSourceFile(node) || ts.isBlock(node)) {
      processStatementList(node.statements);
    }
    ts.forEachChild(node, walkBlocks);
  }
  walkBlocks(sf);

  // Remove hoisted `const uFoo = uniform(...)` declarations that were fully absorbed into lifted materials
  for (const u of uniformDeclSpans) {
    if (usedUniformNames.has(u.name)) {
      patches.removeLine(u.start, u.end, `remove-tsl-uniform:${u.name}`);
    }
  }

  return {
    liftedCount: liftedMaterials.length,
    workItemCount,
    liftedMaterials,
  };
}
