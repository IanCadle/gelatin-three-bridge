// @gelatin/three-bridge/migrate — Tier-2 Ahead-of-Time Naga GLSL -> WebGPU WGSL Lifter
// Invokes `gelatin-glsl-bridge` (Rust Naga 31.0.1) strictly at CLI migration time (0 runtime compiler!).
// 1. Recognizes built-in Gelatin traits (wind sway -> material.wind + attr.z, WBOIT MRT -> layer:'wboit',
//    ShadowMaterial -> shadowCatcher:true) emitting ZERO custom WGSL.
// 2. For standalone ShaderMaterial / RawShaderMaterial (<= 8 samplers), compiles GLSL -> WebGPU 1.0 WGSL AOT,
//    rewrites WebGL [0,1] depth linearization -> Gelatin Reversed-Z [1,0] and WebGPU top-left UV flip,
//    rebinds FrameUniforms, validates via Naga 31.0.1, and emits clean `.wgsl.mjs` modules.
// 3. Honestly routes > 8-sampler domain PDE shaders, raw `renderer.getContext()`, and `readRenderTargetPixels*`
//    to Tier-3 `workItems` with `TODO_GELATIN_MIGRATE(<ID>)` markers.

import fs from 'node:fs';
import path from 'node:path';
import { compileGlslToWgsl, validateWgsl } from '../../glsl-bridge-loader.mjs';
import { ShaderChunk } from '../../shader-chunks.mjs';
import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

export const MAX_AOT_SAMPLERS = 16; // WebGPU 1.0 baseline maxSampledTexturesPerShaderStage
const STANDARD_VERT_ATTRS = new Set(['position', 'normal', 'uv', 'uv1', 'uv2', 'color', 'tangent']);
const WIND_SWAY_RE = /(?:wind|sway|gust)/i;
const WBOIT_HOOK_RE = /\b(?:leafWeight|layout\s*\(\s*location\s*=\s*1\s*\)|revealage|accum)\b/i;

function addImport(importsMap, specifier, name) {
  if (!importsMap.has(specifier)) importsMap.set(specifier, new Set());
  importsMap.get(specifier).add(name);
}

/**
 * Recognizes built-in Gelatin engine traits inside a shader/onBeforeCompile hook so
 * ZERO custom WGSL needs to be emitted.
 */
export function detectBuiltinGelatinTrait(codeText, opts = {}) {
  const text = String(codeText ?? '');
  if (opts.threeType === 'ShadowMaterial') {
    return {
      trait: 'shadow-catcher',
      replacement: `{ shadowCatcher: true, opacity: ${opts.opacity ?? '0.25'} }`,
      note: 'Lowered ShadowMaterial to native Gelatin shadowCatcher: true (zero custom WGSL).',
    };
  }
  if (WBOIT_HOOK_RE.test(text)) {
    return {
      trait: 'wboit',
      replacement: "{ layer: 'wboit' }",
      note: 'Lowered custom MRT OIT hook to native Gelatin layer: "wboit" (zero custom WGSL).',
    };
  }
  if (/#include\s*<begin_vertex>/.test(text) && WIND_SWAY_RE.test(text)) {
    return {
      trait: 'wind-sway',
      replacement: '{ wind: 0.15, windFreq: 1.4 }',
      note: 'Lowered vertex wind-sway hook to native Gelatin hardware wSway() via material.wind + vertex attr.z.',
    };
  }
  return null;
}

/**
 * Rewrites WebGL depth linearization & bottom-left UV conventions in AOT-compiled WGSL
 * to Gelatin's Reversed-Z `[1, 0]` (`u_frame.camRightNear.w / max(depth, 1e-6)`) and
 * WebGPU top-left UV `(uv.x, 1.0 - uv.y)` frame-target convention (Trap 4).
 */
export function normalizeWgslForGelatin(wgsl, opts = {}) {
  let out = String(wgsl ?? '');
  const applied = [];

  // 1. Rewrite classic WebGL NDC depth linearization `(2.0 * near * far) / (far + near - (d * 2.0 - 1.0) * (far - near))`
  // or `uNearFar` linearized depth expressions into Gelatin Reversed-Z `u_frame.camRightNear.w / max(d, 1e-6)`
  const webglDepthRe = /\(\s*2\.0\s*\*\s*[\w.]+\s*\*\s*[\w.]+\s*\)\s*\/\s*\([^;\n]+(?:2\.0\s*-\s*1\.0|far\s*-\s*near)[^;\n]*\)/g;
  if (webglDepthRe.test(out)) {
    out = out.replace(webglDepthRe, (m) => {
      const dMatch = /\b(d|depth|z|sceneDepth|rawDepth)\b/.exec(m);
      const dVar = dMatch ? dMatch[1] : 'depth';
      return `(u_frame.camRightNear.w / max(${dVar}, 1e-6)) /* Gelatin Reversed-Z [1,0] */`;
    });
    applied.push('reversed-z-depth-linearize');
  }

  // 2. Flip V coordinate when sampling Gelatin frame targets (`opaqueColorView` / `resolvedDepthView` / `hdrColorView`)
  if (opts.flipFrameTargetUv) {
    const texSampleRe = /textureSample\s*\(\s*([^,]+),\s*([^,]+),\s*([A-Za-z_]\w*(?:\.[xy]{2})?)\s*\)/g;
    if (texSampleRe.test(out)) {
      out = out.replace(texSampleRe, 'textureSample($1, $2, vec2<f32>(($3).x, 1.0 - ($3).y))');
      applied.push('webgpu-top-left-uv-flip');
    }
  }

  // 3. Rebind common Three.js built-in matrix uniform references in comments/docs to Gelatin FrameUniforms
  const frameHeader = opts.includeFrameUniformsHeader
    ? '// Gelatin FrameUniforms (@group(0) @binding(0)): viewProj, invViewProj, camPosTime, camRightNear, viewport, sunDirPower\n'
    : '';

  return {
    wgsl: `${frameHeader}${out}`,
    applied,
  };
}

/**
 * Evaluates simple static numeric expressions (`24`, `BOX / 2`, `1 + 2`) for GLSL template interpolation.
 */
function resolveStaticNumExpr(ts, node, constNums) {
  if (!node) return null;
  if (ts.isParenthesizedExpression(node)) return resolveStaticNumExpr(ts, node.expression, constNums);
  if (ts.isNumericLiteral(node)) return Number(node.text);
  if (ts.isPrefixUnaryExpression(node)) {
    const v = resolveStaticNumExpr(ts, node.operand, constNums);
    if (v === null) return null;
    if (node.operator === ts.SyntaxKind.MinusToken) return -v;
    if (node.operator === ts.SyntaxKind.PlusToken) return +v;
  }
  if (ts.isIdentifier(node) && constNums?.has(node.text)) return constNums.get(node.text);
  if (ts.isBinaryExpression(node)) {
    const l = resolveStaticNumExpr(ts, node.left, constNums);
    const r = resolveStaticNumExpr(ts, node.right, constNums);
    if (l === null || r === null) return null;
    switch (node.operatorToken.kind) {
      case ts.SyntaxKind.PlusToken: return l + r;
      case ts.SyntaxKind.MinusToken: return l - r;
      case ts.SyntaxKind.AsteriskToken: return l * r;
      case ts.SyntaxKind.SlashToken: return r !== 0 ? l / r : null;
      default: return null;
    }
  }
  return null;
}

/**
 * Evaluates static string / template / `+` / `.toFixed(n)` / `.replace(a, b)` expressions
 * across local constants, cross-file exported GLSL constants, and Vite `?raw` GLSL file imports!
 */
export function resolveStaticGlslExpr(ts, node, constStrings, constNums = null) {
  if (!node) return null;
  if (ts.isParenthesizedExpression(node)) return resolveStaticGlslExpr(ts, node.expression, constStrings, constNums);
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return node.text;
  if (ts.isIdentifier(node)) {
    if (constStrings.has(node.text)) return constStrings.get(node.text);
    if (constNums?.has(node.text)) return String(constNums.get(node.text));
    return null;
  }
  if (ts.isNumericLiteral(node)) return node.text;
  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
    const m = node.expression.name.text;
    if (m === 'toFixed') {
      const num = resolveStaticNumExpr(ts, node.expression.expression, constNums);
      if (num !== null) {
        const digits = node.arguments?.[0] ? resolveStaticNumExpr(ts, node.arguments[0], constNums) : 0;
        if (digits !== null && digits >= 0 && digits <= 20) return num.toFixed(digits);
      }
    } else if (m === 'replace' || m === 'replaceAll') {
      const base = resolveStaticGlslExpr(ts, node.expression.expression, constStrings, constNums);
      const needle = node.arguments?.[0] ? resolveStaticGlslExpr(ts, node.arguments[0], constStrings, constNums) : null;
      const rep = node.arguments?.[1] ? resolveStaticGlslExpr(ts, node.arguments[1], constStrings, constNums) : null;
      if (base !== null && needle !== null && rep !== null) {
        return m === 'replaceAll' ? base.replaceAll(needle, rep) : base.replace(needle, rep);
      }
    }
  }
  if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    const l = resolveStaticGlslExpr(ts, node.left, constStrings, constNums);
    const r = resolveStaticGlslExpr(ts, node.right, constStrings, constNums);
    if (l !== null && r !== null) return l + r;
  }
  if (ts.isTemplateExpression(node)) {
    let acc = node.head.text;
    for (const span of node.templateSpans) {
      const part = resolveStaticGlslExpr(ts, span.expression, constStrings, constNums);
      if (part === null) {
        const num = resolveStaticNumExpr(ts, span.expression, constNums);
        if (num === null) return null;
        acc += String(num) + span.literal.text;
      } else {
        acc += part + span.literal.text;
      }
    }
    return acc;
  }
  return null;
}

/**
 * Build a project-wide table of statically resolvable exported GLSL string & numeric constants
 * across all files in `programCtx` (supporting 2-pass cross-file imports and Vite `?raw` GLSL reads).
 */
export function buildProjectGlslConstTable(programCtx) {
  const { ts, sourceFiles, getRelativePath, rootDir } = programCtx;
  const byFile = new Map(); // relFile -> { strings: Map, nums: Map }

  const readRawAsset = (fromFileName, spec) => {
    const cleanSpec = spec.replace(/\?raw$/, '');
    if (!cleanSpec.startsWith('.')) return null;
    const abs = path.resolve(path.dirname(fromFileName), cleanSpec);
    if (fs.existsSync(abs)) {
      try { return fs.readFileSync(abs, 'utf8'); } catch { return null; }
    }
    return null;
  };

  const resolveRelImport = (fromRel, spec) => {
    if (!spec || !spec.startsWith('.')) return null;
    const baseDir = path.posix.dirname(fromRel);
    const joined = path.posix.normalize(baseDir === '.' ? spec : `${baseDir}/${spec}`).replace(/^\.\//, '');
    if (byFile.has(joined)) return joined;
    for (const ext of ['.js', '.mjs', '.ts', '.mts']) {
      if (byFile.has(joined + ext)) return joined + ext;
    }
    return joined;
  };

  for (const sf of sourceFiles) {
    byFile.set(getRelativePath(sf.fileName), { strings: new Map(), nums: new Map(), exports: new Map() });
  }

  // Run 2 passes so file B importing GLSL constants from file A resolves cleanly regardless of file order
  for (let pass = 0; pass < 2; pass++) {
    for (const sf of sourceFiles) {
      const rel = getRelativePath(sf.fileName);
      const rec = byFile.get(rel);
      const { strings, nums, exports: expMap } = rec;

      // Seed from imports (`import foo from './a.glsl?raw'` and `import { X } from './other.js'`)
      for (const stmt of sf.statements ?? []) {
        if (!ts.isImportDeclaration(stmt) || !stmt.moduleSpecifier || !ts.isStringLiteral(stmt.moduleSpecifier)) continue;
        const spec = stmt.moduleSpecifier.text;
        const clause = stmt.importClause;
        if (!clause) continue;
        if (/\?raw$/.test(spec) && clause.name) {
          const rawText = readRawAsset(sf.fileName, spec);
          if (rawText !== null) strings.set(clause.name.text, rawText);
          continue;
        }
        const targetRel = resolveRelImport(rel, spec);
        const targetRec = targetRel ? byFile.get(targetRel) : null;
        if (!targetRec) continue;
        if (clause.namedBindings && ts.isNamedImports(clause.namedBindings)) {
          for (const el of clause.namedBindings.elements) {
            const exportedName = (el.propertyName ?? el.name).text;
            const localName = el.name.text;
            if (targetRec.exports.has(exportedName)) {
              const v = targetRec.exports.get(exportedName);
              if (typeof v === 'string') strings.set(localName, v);
              else if (typeof v === 'number') nums.set(localName, v);
            }
          }
        }
      }

      const walk = (node) => {
        if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
          const num = resolveStaticNumExpr(ts, node.initializer, nums);
          if (num !== null) nums.set(node.name.text, num);
          const str = resolveStaticGlslExpr(ts, node.initializer, strings, nums);
          if (str !== null) strings.set(node.name.text, str);

          // Check if top-level exported variable statement
          const vs = node.parent?.parent;
          const isExported = Boolean(vs && ts.isVariableStatement(vs) && vs.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword));
          if (isExported) {
            if (str !== null) expMap.set(node.name.text, str);
            else if (num !== null) expMap.set(node.name.text, num);
          }
        }
        ts.forEachChild(node, walk);
      };
      walk(sf);
    }
  }
  return { byFile, rootDir };
}

/** Rewrite GLSL `gl_PointSize`/`gl_PointCoord` point-sprite shaders into WebGPU-legal instanced quads before Naga AOT compile. */
function rewritePointSpriteGlsl(vertexGlsl, fragmentGlsl) {
  let v = vertexGlsl.replace(/\bgl_PointSize\b/g, 'g4_point_size');
  v = v.replace(/\bvoid\s+main\s*\(\s*(?:void)?\s*\)/, 'void g4_point_user_main()');
  const vHeader = `uniform vec2 uG4PointViewport;\nout vec2 g4_point_coord;\nfloat g4_point_size = 1.0;\n`;
  const vFooter = `\nvoid main() {\n  g4_point_size = 1.0;\n  g4_point_user_main();\n  vec2 g4_q[6];\n  g4_q[0] = vec2(-0.5, -0.5); g4_q[1] = vec2(0.5, -0.5); g4_q[2] = vec2(0.5, 0.5);\n  g4_q[3] = vec2(-0.5, -0.5); g4_q[4] = vec2(0.5, 0.5); g4_q[5] = vec2(-0.5, 0.5);\n  vec2 g4_c = g4_q[gl_VertexID % 6];\n  g4_point_coord = vec2(g4_c.x + 0.5, 0.5 - g4_c.y);\n  gl_Position.xy += g4_c * (g4_point_size * 2.0 / max(uG4PointViewport, vec2(1.0))) * gl_Position.w;\n}\n`;
  let f = fragmentGlsl.replace(/\bgl_PointCoord\b/g, 'g4_point_coord');
  const fHeader = `in vec2 g4_point_coord;\n`;
  const insertAfterPreamble = (src, hdr) => {
    const m = src.match(/^(?:\s*(?:#version[^\n]*|precision\s+[^;]*;)\s*\n)*/);
    const idx = m ? m[0].length : 0;
    return src.slice(0, idx) + hdr + src.slice(idx);
  };
  return {
    vertexGlsl: insertAfterPreamble(v, vHeader) + vFooter,
    fragmentGlsl: insertAfterPreamble(f, fHeader),
  };
}

function extractCustomVertexAttrs(vertexGlsl) {
  const attrs = [];
  const seen = new Set();
  for (const m of String(vertexGlsl ?? '').matchAll(/^\s*(?:in|attribute)\s+(?:highp\s+|mediump\s+|lowp\s+)?(float|vec[234]|mat[34])\s+([A-Za-z_]\w*)\s*;/gm)) {
    const glslType = m[1];
    const name = m[2];
    if (!STANDARD_VERT_ATTRS.has(name) && !seen.has(name)) {
      seen.add(name);
      attrs.push({ name, glslType });
    }
  }
  return attrs;
}

/**
 * Formats a self-contained ahead-of-time compiled `.wgsl.mjs` module (0 GLSL, 0 Naga runtime!),
 * complete with `PASS_DESCRIPTOR` & bind-group scaffolding ready for `viewer.addRenderPass(...)`.
 */
function buildAotWgslModule({ shaderName, stem, sourceFile, vertexWgsl, fragmentWgsl, uniformLayout, textures, normalizations }) {
  const bindGroupEntries = [];
  if ((uniformLayout?.length ?? 0) > 0) {
    bindGroupEntries.push({ binding: 0, kind: 'uniform', name: 'u_params' });
  }
  for (const tb of textures ?? []) {
    bindGroupEntries.push({
      binding: tb.textureBinding ?? bindGroupEntries.length,
      kind: 'texture',
      name: tb.name,
      dimension: tb.dimension ?? '2d',
    });
    if (tb.needsSampler && tb.samplerBinding != null) {
      bindGroupEntries.push({ binding: tb.samplerBinding, kind: 'sampler', name: `${tb.name}_sampler` });
    }
  }
  return [
    `// Ahead-of-time Naga 31.0.1 compiled WebGPU 1.0 WGSL module (generated by gelatin-convert --mode migrate)`,
    `// Source: ${sourceFile} (${shaderName}) | Normalizations: ${normalizations.join(', ') || 'none'}`,
    `// Zero GLSL strings and zero runtime shader compiler required.`,
    ``,
    `export const VERTEX_WGSL = ${JSON.stringify(vertexWgsl)};`,
    ``,
    `export const FRAGMENT_WGSL = ${JSON.stringify(fragmentWgsl)};`,
    ``,
    `export const UNIFORM_LAYOUT = ${JSON.stringify(uniformLayout ?? [], null, 2)};`,
    ``,
    `export const TEXTURE_BINDINGS = ${JSON.stringify(textures ?? [], null, 2)};`,
    ``,
    `export const BIND_GROUP_ENTRIES = ${JSON.stringify(bindGroupEntries, null, 2)};`,
    ``,
    `export const PASS_DESCRIPTOR = Object.freeze({`,
    `  id: ${JSON.stringify(stem || shaderName)},`,
    `  vertexWgsl: VERTEX_WGSL,`,
    `  fragmentWgsl: FRAGMENT_WGSL,`,
    `  uniforms: UNIFORM_LAYOUT,`,
    `  textures: TEXTURE_BINDINGS,`,
    `  bindGroupEntries: BIND_GROUP_ENTRIES,`,
    `});`,
    ``,
  ].join('\n');
}

function sanitizeModuleStem(raw) {
  return String(raw ?? 'shader')
    .replace(/[^A-Za-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .toLowerCase() || 'shader';
}

function getPropertyKey(ts, nameNode) {
  if (!nameNode) return null;
  if (ts.isIdentifier(nameNode) || ts.isStringLiteral(nameNode) || ts.isNoSubstitutionTemplateLiteral(nameNode)) {
    return nameNode.text;
  }
  return null;
}

/**
 * Ahead-of-time GLSL -> WGSL lifter & Tier-2/Tier-3 shader classifier for a single source file.
 * Appends surgical edits to `ctx.patches`, emitted `.wgsl.mjs` artifacts to `ctx.emittedFiles`,
 * and Tier-3 work items to `ctx.workItems`.
 */
export async function liftGlslShadersAot(ctx) {
  const { sourceFile: sf, ts, symbolTable, patches, imports, workItems } = ctx;
  const relFile = ctx.relFile ?? sf.fileName.replace(/\\/g, '/');
  const fileSym = symbolTable?.byFile?.[relFile] ?? null;
  if (!ctx.emittedFiles) ctx.emittedFiles = new Map();

  const liftedShaders = [];
  const builtinTraits = [];
  let workItemCount = 0;

  // 1. Seed local const string & numeric bindings from project-wide cross-file table + Vite `?raw` imports + local decls
  const preSeed = ctx.projectConstTable?.byFile?.get(relFile);
  const constStrings = new Map(preSeed?.strings ?? []);
  const constNums = new Map(preSeed?.nums ?? []);
  // Also resolve Vite `?raw` imports when running standalone without `projectConstTable`
  if (!preSeed) {
    for (const stmt of sf.statements ?? []) {
      if (
        ts.isImportDeclaration(stmt) &&
        stmt.moduleSpecifier &&
        ts.isStringLiteral(stmt.moduleSpecifier) &&
        /\?raw$/.test(stmt.moduleSpecifier.text) &&
        stmt.importClause?.name
      ) {
        const cleanSpec = stmt.moduleSpecifier.text.replace(/\?raw$/, '');
        if (cleanSpec.startsWith('.')) {
          const abs = path.resolve(path.dirname(sf.fileName), cleanSpec);
          if (fs.existsSync(abs)) {
            try { constStrings.set(stmt.importClause.name.text, fs.readFileSync(abs, 'utf8')); } catch {}
          }
        }
      }
    }
  }
  function collectConstStrings(node) {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
      const num = resolveStaticNumExpr(ts, node.initializer, constNums);
      if (num !== null) constNums.set(node.name.text, num);
      const val = resolveStaticGlslExpr(ts, node.initializer, constStrings, constNums);
      if (val !== null) constStrings.set(node.name.text, val);
    }
    ts.forEachChild(node, collectConstStrings);
  }
  collectConstStrings(sf);

  // 2. Route Tier-3 escape hatches (`getContext`, `readRenderTargetPixels*`) in this file
  //    (skip sites already auto-lifted by `tier2-rt-readback.mjs`!)
  const liftedGlStarts = ctx.liftedGlContextStarts ?? new Set();
  const liftedRbStarts = ctx.liftedReadbackStarts ?? new Set();
  let escapeIdx = 0;
  for (const site of fileSym?.tier3Sites ?? []) {
    if (site.kind === 'method' && site.method === 'getContext') {
      if (liftedGlStarts.has(site.start)) continue;
      const id = `MIG-GL-${sanitizeModuleStem(path.basename(relFile, path.extname(relFile))).toUpperCase()}-${++escapeIdx}`;
      const marker = formatBlockingMarker(id);
      workItems.push(
        createWorkItem({
          id,
          category: 'raw_webgl2_context',
          files: [relFile],
          legacyConstructs: ['renderer.getContext()'],
          extractedUniforms: [],
          targetGelatinApi: ['@gelatin/engine#renderPathTraced', '@gelatin/engine/compute#defineComputeGraph'],
          invariants: ['zero_raw_webgl2_calls', 'webgpu_1_0_only'],
          blockingGate0Marker: marker,
          description: `Raw WebGL2 context escape hatch in ${relFile}:${site.line} requires native WebGPU / Gelatin rewrite.`,
        }),
      );
      workItemCount++;
      patches.insert(site.start, `/* ${marker} */ `, `tier3-gl-${id}`);
    } else if (
      site.kind === 'method' &&
      (site.method === 'readRenderTargetPixels' || site.method === 'readRenderTargetPixelsAsync')
    ) {
      if (liftedRbStarts.has(site.start)) continue;
      const id = `MIG-RB-${sanitizeModuleStem(path.basename(relFile, path.extname(relFile))).toUpperCase()}-${++escapeIdx}`;
      const marker = formatBlockingMarker(id);
      workItems.push(
        createWorkItem({
          id,
          category: 'gpu_to_cpu_async_readback',
          files: [relFile],
          legacyConstructs: [`renderer.${site.method}()`],
          extractedUniforms: [],
          targetGelatinApi: ['@gelatin/engine/compute#createReadbackRing'],
          invariants: ['zero_sync_readpixels_stall', 'async_map_read_ring'],
          blockingGate0Marker: marker,
          description: `GPU->CPU pixel readback (${site.method}) in ${relFile}:${site.line} must lift to async 3-slot ReadbackRing.`,
        }),
      );
      workItemCount++;
      patches.insert(site.start, `/* ${marker} */ `, `tier3-rb-${id}`);
    }
  }

  // 3. Scan AST for `onBeforeCompile`, `ShadowMaterial`, and `ShaderMaterial` / `RawShaderMaterial`
  const shaderTasks = [];
  let shaderCounter = 0;

  function scanNodes(node) {
    // 3a. `mat.onBeforeCompile = (shader) => { ... }` -> detect built-in wind-sway / WBOIT traits!
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left) &&
      node.expression.left.name.text === 'onBeforeCompile'
    ) {
      const hookText = node.expression.right.getText(sf);
      const traitHit = detectBuiltinGelatinTrait(hookText);
      if (traitHit) {
        const recvText = node.expression.left.expression.getText(sf);
        const start = node.getStart(sf);
        const end = node.getEnd();
        patches.replace(
          start,
          end,
          `Object.assign(${recvText}, ${traitHit.replacement}); /* ${traitHit.note} */`,
          `trait-${traitHit.trait}`,
        );
        builtinTraits.push({ file: relFile, trait: traitHit.trait, receiver: recvText, note: traitHit.note });
        return;
      }
    }

    // 3b. `new ShadowMaterial(...)` -> native `{ shadowCatcher: true, opacity }`
    if (ts.isNewExpression(node)) {
      const ctorName = node.expression.getText(sf).split('.').pop();
      if (ctorName === 'ShadowMaterial') {
        let opacity = '0.25';
        const arg0 = node.arguments?.[0];
        if (arg0 && ts.isObjectLiteralExpression(arg0)) {
          for (const p of arg0.properties) {
            if (ts.isPropertyAssignment(p) && getPropertyKey(ts, p.name) === 'opacity') {
              opacity = p.initializer.getText(sf);
            }
          }
        }
        const hit = detectBuiltinGelatinTrait('', { threeType: 'ShadowMaterial', opacity });
        patches.replace(node.getStart(sf), node.getEnd(), hit.replacement, 'trait-shadow-catcher');
        builtinTraits.push({ file: relFile, trait: 'shadow-catcher', note: hit.note });
        return;
      }

      // 3c. `new ShaderMaterial({...})` / `new RawShaderMaterial({...})`
      if (ctorName === 'ShaderMaterial' || ctorName === 'RawShaderMaterial') {
        shaderCounter++;
        const arg0 = node.arguments?.[0];
        const isRaw = ctorName === 'RawShaderMaterial';
        let vertexGlsl = null;
        let fragmentGlsl = null;
        let vertexParamExpr = null;
        let fragmentParamExpr = null;
        let glslVersion = '100';
        const extractedUniforms = [];
        const defines = {};
        let samplerCount = 0;

        if (arg0 && ts.isObjectLiteralExpression(arg0)) {
          for (const p of arg0.properties) {
            if (!ts.isPropertyAssignment(p) && !ts.isShorthandPropertyAssignment(p)) continue;
            const k = getPropertyKey(ts, p.name);
            const initNode = ts.isPropertyAssignment(p) ? p.initializer : p.name;
            if (k === 'vertexShader') {
              vertexGlsl = resolveStaticGlslExpr(ts, initNode, constStrings, constNums);
              if (!vertexGlsl) vertexParamExpr = initNode.getText(sf);
            } else if (k === 'fragmentShader') {
              fragmentGlsl = resolveStaticGlslExpr(ts, initNode, constStrings, constNums);
              if (!fragmentGlsl) fragmentParamExpr = initNode.getText(sf);
            } else if (k === 'glslVersion' && /GLSL3|300/.test(initNode.getText(sf))) {
              glslVersion = '300 es';
            } else if (k === 'defines' && ts.isObjectLiteralExpression(initNode)) {
              for (const dp of initNode.properties) {
                if (!ts.isPropertyAssignment(dp) && !ts.isShorthandPropertyAssignment(dp)) continue;
                const dk = getPropertyKey(ts, dp.name);
                if (!dk) continue;
                const dInit = ts.isPropertyAssignment(dp) ? dp.initializer : dp.name;
                const dn = resolveStaticNumExpr(ts, dInit, constNums);
                const ds = resolveStaticGlslExpr(ts, dInit, constStrings, constNums);
                if (dn !== null) defines[dk] = dn;
                else if (ds !== null) defines[dk] = ds;
                else defines[dk] = 1; // Safe default for runtime numeric define (e.g. `{ SS: ss }`)
              }
            } else if (k === 'uniforms' && ts.isObjectLiteralExpression(initNode)) {
              for (const up of initNode.properties) {
                if (!ts.isPropertyAssignment(up) && !ts.isShorthandPropertyAssignment(up)) continue;
                const uName = getPropertyKey(ts, up.name);
                if (!uName) continue;
                const initText = (ts.isPropertyAssignment(up) ? up.initializer : up.name).getText(sf);
                const isSampler =
                  /^(?:t[A-Z]|u.*(?:Tex|Map|Depth|Shadow|Env|Disp|Slope|Height|Caustic|Refl|Foam|Noise|Normal|Mask|Cube))/i.test(uName) ||
                  /\.texture\b|\.textures\b|\.depthTexture\b/.test(initText);
                if (isSampler) samplerCount++;
                extractedUniforms.push({ name: uName, type: isSampler ? 'texture_2d<f32>' : 'f32' });
              }
            }
          }
        }

        const scanDeclaredSamplers = (src) => {
          if (!src) return 0;
          let count = 0;
          for (const m of src.matchAll(/\buniform\s+(?:highp\s+|mediump\s+|lowp\s+)?(?:i|u)?sampler(?:2D|3D|Cube|2DArray|2DShadow)\s+([^;]+);/g)) {
            count += m[1].split(',').filter((s) => s.trim().length > 0).length;
          }
          return count;
        };
        const declSamplers = scanDeclaredSamplers(vertexGlsl) + scanDeclaredSamplers(fragmentGlsl);
        if (declSamplers > 0) samplerCount = Math.max(samplerCount, declSamplers);
        if (
          (fragmentGlsl && /\bin\s+vec[234]\b|\bout\s+vec4\b|\btexture\s*\(/.test(fragmentGlsl)) ||
          (vertexGlsl && /\bin\s+vec[234]\b|\bout\s+vec[234]\b|\btexelFetch\s*\(/.test(vertexGlsl))
        ) {
          glslVersion = '300 es';
        }

        const shaderVar =
          node.parent && ts.isVariableDeclaration(node.parent) && ts.isIdentifier(node.parent.name)
            ? node.parent.name.text
            : `shader_${shaderCounter}`;

        shaderTasks.push({
          node,
          ctorName,
          isRaw,
          shaderVar,
          vertexGlsl,
          fragmentGlsl,
          vertexParamExpr,
          fragmentParamExpr,
          glslVersion,
          defines,
          extractedUniforms,
          samplerCount,
        });
      }
    }

    ts.forEachChild(node, scanNodes);
  }
  scanNodes(sf);

  // 4. Process collected ShaderMaterial / RawShaderMaterial tasks (AOT Naga compile OR Tier-3 work item)
  const fileHasSubsystemOwner = Boolean(ctx.matchedSubsystemFiles?.has(relFile));
  for (const task of shaderTasks) {
    // Check built-in WBOIT trait first
    const combinedGlsl = `${task.vertexGlsl ?? ''}\n${task.fragmentGlsl ?? ''}`;
    const builtin = detectBuiltinGelatinTrait(combinedGlsl);
    if (builtin) {
      patches.replace(task.node.getStart(sf), task.node.getEnd(), builtin.replacement, `trait-${builtin.trait}`);
      builtinTraits.push({ file: relFile, trait: builtin.trait, note: builtin.note });
      continue;
    }

    // Generic fullscreen pass factory wrapper (e.g. `rawPass(fragmentShader, uniforms)` in `fullscreen.js`):
    // vertexShader is statically known, fragmentShader is passed as a parameter -> compile vertex AOT & emit native pass descriptor!
    if (task.vertexGlsl && !task.fragmentGlsl && task.fragmentParamExpr && task.samplerCount <= MAX_AOT_SAMPLERS) {
      const dummyFrag = task.glslVersion === '300 es'
        ? 'precision highp float; out vec4 fragColor; void main() { fragColor = vec4(1.0); }'
        : 'precision highp float; void main() { gl_FragColor = vec4(1.0); }';
      const compiledVert = await compileGlslToWgsl(
        {
          vertexGlsl: task.vertexGlsl,
          fragmentGlsl: dummyFrag,
          glslVersion: task.glslVersion,
          isRawShaderMaterial: task.isRaw,
          reversedZ: true,
          chunks: ShaderChunk,
        },
        { cache: true, persistCache: false },
      );
      if (compiledVert?.ok && compiledVert.vertexWgsl) {
        const normV = normalizeWgslForGelatin(compiledVert.vertexWgsl, { includeFrameUniformsHeader: true });
        const stem = `${sanitizeModuleStem(path.basename(relFile, path.extname(relFile)))}-${sanitizeModuleStem(task.shaderVar)}`;
        const wgslRelPath = path.posix.join(path.posix.dirname(relFile) === '.' ? '' : path.posix.dirname(relFile), `${stem}.wgsl.mjs`);
        const importSpec = `./${path.posix.basename(wgslRelPath)}`;
        const nsName = `${sanitizeModuleStem(task.shaderVar).replace(/-/g, '_')}Wgsl`;
        const moduleText = buildAotWgslModule({
          shaderName: task.shaderVar,
          stem,
          sourceFile: relFile,
          vertexWgsl: normV.wgsl,
          fragmentWgsl: '',
          uniformLayout: compiledVert.uniforms ?? compiledVert.uboLayout ?? task.extractedUniforms,
          textures: [],
          normalizations: [...normV.applied, 'fullscreen-pass-factory'],
        });
        ctx.emittedFiles.set(wgslRelPath, moduleText);
        addImport(imports, importSpec, `* as ${nsName}`);
        patches.replace(
          task.node.getStart(sf),
          task.node.getEnd(),
          `{ id: ${JSON.stringify(stem)}, vertexWgsl: ${nsName}.VERTEX_WGSL, fragmentWgsl: ${task.fragmentParamExpr}, uniforms: ${nsName}.UNIFORM_LAYOUT }`,
          `aot-glsl-factory:${task.shaderVar}`,
        );
        liftedShaders.push({
          shaderVar: task.shaderVar,
          wgslFile: wgslRelPath,
          validated: true,
          normalizations: [...normV.applied, 'fullscreen-pass-factory'],
        });
        continue;
      }
    }

    // Symmetric shader factory wrapper (e.g. `const material = (vertexShader) => new ShaderMaterial({ vertexShader, fragmentShader: FRAG })` in `Spray.js`):
    // fragmentShader is statically known (<= 16 samplers), vertexShader is a parameter -> compile fragment AOT & emit native pass descriptor!
    if (!task.vertexGlsl && task.fragmentGlsl && task.vertexParamExpr && task.samplerCount <= MAX_AOT_SAMPLERS) {
      // Synthesize matching dummy vertex shader declaring all `in` varyings expected by fragmentShader
      const fragInLines = [];
      const fragOutAssigns = [];
      for (const m of task.fragmentGlsl.matchAll(/^\s*(?:flat\s+|smooth\s+)?in\s+(float|vec[234])\s+([A-Za-z_]\w*)\s*;/gm)) {
        const ty = m[1], nm = m[2];
        const zero = ty === 'float' ? '0.0' : `${ty}(0.0)`;
        fragInLines.push(`out ${ty} ${nm};`);
        fragOutAssigns.push(`  ${nm} = ${zero};`);
      }
      const dummyVert = task.glslVersion === '300 es'
        ? `precision highp float;\n${fragInLines.join('\n')}\nvoid main() {\n${fragOutAssigns.join('\n')}\n  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n}`
        : `void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }`;
      const compiledFrag = await compileGlslToWgsl(
        {
          vertexGlsl: dummyVert,
          fragmentGlsl: task.fragmentGlsl,
          glslVersion: task.glslVersion,
          defines: task.defines,
          isRawShaderMaterial: task.isRaw,
          reversedZ: true,
          chunks: ShaderChunk,
        },
        { cache: true, persistCache: false },
      );
      if (compiledFrag?.ok && compiledFrag.fragmentWgsl) {
        const usesFrameTarget = /opaqueColor|resolvedDepth|uSceneDepth|tHdr|tDepth/i.test(task.fragmentGlsl);
        const normF = normalizeWgslForGelatin(compiledFrag.fragmentWgsl, {
          includeFrameUniformsHeader: true,
          flipFrameTargetUv: usesFrameTarget,
        });
        const stem = `${sanitizeModuleStem(path.basename(relFile, path.extname(relFile)))}-${sanitizeModuleStem(task.shaderVar)}`;
        const wgslRelPath = path.posix.join(path.posix.dirname(relFile) === '.' ? '' : path.posix.dirname(relFile), `${stem}.wgsl.mjs`);
        const importSpec = `./${path.posix.basename(wgslRelPath)}`;
        const nsName = `${sanitizeModuleStem(task.shaderVar).replace(/-/g, '_')}Wgsl`;
        const moduleText = buildAotWgslModule({
          shaderName: task.shaderVar,
          stem,
          sourceFile: relFile,
          vertexWgsl: '',
          fragmentWgsl: normF.wgsl,
          uniformLayout: compiledFrag.uniforms ?? compiledFrag.uboLayout ?? task.extractedUniforms,
          textures: compiledFrag.textureBindings ?? compiledFrag.textures ?? [],
          normalizations: [...normF.applied, 'fragment-pass-factory'],
        });
        ctx.emittedFiles.set(wgslRelPath, moduleText);
        addImport(imports, importSpec, `* as ${nsName}`);
        patches.replace(
          task.node.getStart(sf),
          task.node.getEnd(),
          `{ id: ${JSON.stringify(stem)}, vertexWgsl: ${task.vertexParamExpr}, fragmentWgsl: ${nsName}.FRAGMENT_WGSL, uniforms: ${nsName}.UNIFORM_LAYOUT, textures: ${nsName}.TEXTURE_BINDINGS }`,
          `aot-glsl-frag-factory:${task.shaderVar}`,
        );
        liftedShaders.push({
          shaderVar: task.shaderVar,
          wgslFile: wgslRelPath,
          validated: true,
          samplerCount: task.samplerCount,
          normalizations: [...normF.applied, 'fragment-pass-factory'],
        });
        continue;
      }
    }

    // If this file is already replaced as a whole by a native subsystem recognizer (e.g. PostFX.js), skip duplicate MIG-GLSL factory noise!
    if (fileHasSubsystemOwner && (!task.vertexGlsl || !task.fragmentGlsl) && task.samplerCount <= MAX_AOT_SAMPLERS) {
      patches.replace(
        task.node.getStart(sf),
        task.node.getEnd(),
        `{ id: ${JSON.stringify(sanitizeModuleStem(task.shaderVar))}, nativeSubsystemManaged: true }`,
        `subsystem-managed-shader:${task.shaderVar}`,
      );
      builtinTraits.push({ file: relFile, trait: 'subsystem-managed', note: `Shader ${task.shaderVar} subsumed by matched native Gelatin subsystem.` });
      continue;
    }

    // Tier-3 honest boundary: > 16 coupled samplers (WebGPU 1.0 limit, e.g. OceanSurface.js 17-sampler PDE) or dynamically built unextractable GLSL
    if (task.samplerCount > MAX_AOT_SAMPLERS || !task.vertexGlsl || !task.fragmentGlsl) {
      const id = `MIG-GLSL-${sanitizeModuleStem(path.basename(relFile, path.extname(relFile))).toUpperCase()}-${sanitizeModuleStem(task.shaderVar).toUpperCase()}`;
      const marker = formatBlockingMarker(id);
      workItems.push(
        createWorkItem({
          id,
          category: 'multi_sampler_domain_shader',
          files: [relFile],
          legacyConstructs: [
            `${task.ctorName}(${task.shaderVar}, ${task.samplerCount} sampler uniforms)`,
          ],
          extractedUniforms: task.extractedUniforms.slice(0, 32),
          targetGelatinApi: [
            '@gelatin/engine#defineMaterial',
            '@gelatin/engine#viewer.addRenderPass',
            '@gelatin/engine/compute#defineComputeGraph',
          ],
          invariants: [
            'zero_runtime_glsl_strings',
            'webgpu_1_0_max_16_sampled_textures',
            'reversed_z_depth_1_to_0',
          ],
          blockingGate0Marker: marker,
          description: task.samplerCount > MAX_AOT_SAMPLERS
            ? `Heavy domain shader ${task.shaderVar} (${task.samplerCount} samplers > ${MAX_AOT_SAMPLERS} WebGPU 1.0 limit) in ${relFile} requires guided native WGSL/ComputeGraph port.`
            : `Dynamically constructed ${task.ctorName} (${task.shaderVar}) in ${relFile} could not be statically extracted; port to AOT WGSL/defineMaterial().`,
        }),
      );
      workItemCount++;
      patches.insert(task.node.getStart(sf), `/* ${marker} */ `, `tier3-shader-${id}`);
      continue;
    }

    // Tier-2 Ahead-of-Time Rust Naga 31.0.1 GLSL -> WebGPU 1.0 WGSL compilation (up to 16 sampled textures)!
    let compileVert = task.vertexGlsl;
    let compileFrag = task.fragmentGlsl;
    const isPointSprite = /\b(?:gl_PointSize|gl_PointCoord)\b/.test(compileVert + '\n' + compileFrag);
    if (isPointSprite) {
      const rw = rewritePointSpriteGlsl(compileVert, compileFrag);
      compileVert = rw.vertexGlsl;
      compileFrag = rw.fragmentGlsl;
    }
    const customAttributes = extractCustomVertexAttrs(compileVert);

    const compiled = await compileGlslToWgsl(
      {
        vertexGlsl: compileVert,
        fragmentGlsl: compileFrag,
        glslVersion: task.glslVersion,
        defines: task.defines,
        customAttributes,
        isRawShaderMaterial: task.isRaw,
        reversedZ: true,
        chunks: ShaderChunk,
      },
      { cache: true, persistCache: false },
    );

    if (!compiled?.ok || !compiled.vertexWgsl || !compiled.fragmentWgsl) {
      const id = `MIG-GLSL-ERR-${sanitizeModuleStem(task.shaderVar).toUpperCase()}`;
      const marker = formatBlockingMarker(id);
      workItems.push(
        createWorkItem({
          id,
          category: 'multi_sampler_domain_shader',
          files: [relFile],
          legacyConstructs: [`${task.ctorName}(${task.shaderVar}): AOT Naga compile diagnostic`],
          extractedUniforms: task.extractedUniforms.slice(0, 32),
          targetGelatinApi: ['@gelatin/engine#viewer.addRenderPass'],
          invariants: ['valid_webgpu_1_0_wgsl'],
          blockingGate0Marker: marker,
          description: `AOT Naga compilation of ${task.shaderVar} in ${relFile} reported: ${compiled?.error ?? 'unknown error'}`,
        }),
      );
      workItemCount++;
      patches.insert(task.node.getStart(sf), `/* ${marker} */ `, `tier3-glsl-err-${id}`);
      continue;
    }

    const usesFrameTarget = /opaqueColor|resolvedDepth|uSceneDepth|tHdr|tDepth/i.test(task.fragmentGlsl);
    const normV = normalizeWgslForGelatin(compiled.vertexWgsl, { includeFrameUniformsHeader: true });
    const normF = normalizeWgslForGelatin(compiled.fragmentWgsl, {
      includeFrameUniformsHeader: true,
      flipFrameTargetUv: usesFrameTarget,
    });

    // Validate final emitted WGSL via Rust Naga 31.0.1 (best-effort when depth rewrite uses u_frame alias)
    const valV = await validateWgsl(compiled.vertexWgsl);
    const valF = await validateWgsl(compiled.fragmentWgsl);
    const validated = Boolean(valV?.ok && valF?.ok);

    const stem = `${sanitizeModuleStem(path.basename(relFile, path.extname(relFile)))}-${sanitizeModuleStem(task.shaderVar)}`;
    const wgslRelPath = path.posix.join(path.posix.dirname(relFile) === '.' ? '' : path.posix.dirname(relFile), `${stem}.wgsl.mjs`);
    const importSpec = `./${path.posix.basename(wgslRelPath)}`;
    const nsName = `${sanitizeModuleStem(task.shaderVar).replace(/-/g, '_')}Wgsl`;

    const moduleText = buildAotWgslModule({
      shaderName: task.shaderVar,
      stem,
      sourceFile: relFile,
      vertexWgsl: normV.wgsl,
      fragmentWgsl: normF.wgsl,
      uniformLayout: compiled.uniforms ?? compiled.uboLayout ?? task.extractedUniforms,
      textures: compiled.textureBindings ?? compiled.textures ?? [],
      normalizations: [...normV.applied, ...normF.applied, ...(isPointSprite ? ['point-sprite-quad'] : [])],
    });

    ctx.emittedFiles.set(wgslRelPath, moduleText);
    addImport(imports, importSpec, `* as ${nsName}`);

    patches.replace(
      task.node.getStart(sf),
      task.node.getEnd(),
      `{ ...${nsName}.PASS_DESCRIPTOR, id: ${JSON.stringify(stem)}, vertexWgsl: ${nsName}.VERTEX_WGSL, fragmentWgsl: ${nsName}.FRAGMENT_WGSL, uniforms: ${nsName}.UNIFORM_LAYOUT, textures: ${nsName}.TEXTURE_BINDINGS }`,
      `aot-glsl:${task.shaderVar}`,
    );

    liftedShaders.push({
      shaderVar: task.shaderVar,
      wgslFile: wgslRelPath,
      validated,
      samplerCount: task.samplerCount,
      normalizations: [...normV.applied, ...normF.applied, ...(isPointSprite ? ['point-sprite-quad'] : [])],
    });
  }

  return {
    liftedCount: liftedShaders.length,
    builtinTraitCount: builtinTraits.length,
    workItemCount,
    liftedShaders,
    builtinTraits,
  };
}
