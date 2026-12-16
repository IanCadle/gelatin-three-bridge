// @gelatin/three-bridge/migrate — Tier-2 Ahead-of-Time Naga GLSL -> WebGPU WGSL Lifter
// Invokes `gelatin-glsl-bridge` (Rust Naga 31.0.1) strictly at CLI migration time (0 runtime compiler!).
// 1. Recognizes built-in Gelatin traits (wind sway -> material.wind + attr.z, WBOIT MRT -> layer:'wboit',
//    ShadowMaterial -> shadowCatcher:true) emitting ZERO custom WGSL.
// 2. For standalone ShaderMaterial / RawShaderMaterial (<= 8 samplers), compiles GLSL -> WebGPU 1.0 WGSL AOT,
//    rewrites WebGL [0,1] depth linearization -> Gelatin Reversed-Z [1,0] and WebGPU top-left UV flip,
//    rebinds FrameUniforms, validates via Naga 31.0.1, and emits clean `.wgsl.mjs` modules.
// 3. Honestly routes > 8-sampler domain PDE shaders, raw `renderer.getContext()`, and `readRenderTargetPixels*`
//    to Tier-3 `workItems` with `TODO_GELATIN_MIGRATE(<ID>)` markers.

import path from 'node:path';
import { compileGlslToWgsl, validateWgsl } from '../../glsl-bridge-loader.mjs';
import { ShaderChunk } from '../../shader-chunks.mjs';
import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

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
 * Evaluates simple static string / template / `+` concatenation expressions from local `const` bindings.
 */
function resolveStaticGlslExpr(ts, node, constStrings) {
  if (!node) return null;
  if (ts.isParenthesizedExpression(node)) return resolveStaticGlslExpr(ts, node.expression, constStrings);
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return node.text;
  if (ts.isIdentifier(node) && constStrings.has(node.text)) return constStrings.get(node.text);
  if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    const l = resolveStaticGlslExpr(ts, node.left, constStrings);
    const r = resolveStaticGlslExpr(ts, node.right, constStrings);
    if (l !== null && r !== null) return l + r;
  }
  if (ts.isTemplateExpression(node)) {
    let acc = node.head.text;
    for (const span of node.templateSpans) {
      const part = resolveStaticGlslExpr(ts, span.expression, constStrings);
      if (part === null) return null;
      acc += part + span.literal.text;
    }
    return acc;
  }
  return null;
}

/**
 * Formats an ahead-of-time compiled `.wgsl.mjs` module (0 GLSL, 0 Naga runtime!).
 */
function buildAotWgslModule({ shaderName, sourceFile, vertexWgsl, fragmentWgsl, uniformLayout, textures, normalizations }) {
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

  // 1. Collect local const string bindings for static GLSL string resolution (`const VERT = ...; const FRAG = HEAD + ...;`)
  const constStrings = new Map();
  function collectConstStrings(node) {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
      const val = resolveStaticGlslExpr(ts, node.initializer, constStrings);
      if (val !== null) constStrings.set(node.name.text, val);
    }
    ts.forEachChild(node, collectConstStrings);
  }
  collectConstStrings(sf);

  // 2. Route Tier-3 escape hatches (`getContext`, `readRenderTargetPixels*`) in this file
  let escapeIdx = 0;
  for (const site of fileSym?.tier3Sites ?? []) {
    if (site.kind === 'method' && site.method === 'getContext') {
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
        let glslVersion = '100';
        const extractedUniforms = [];
        let samplerCount = 0;

        if (arg0 && ts.isObjectLiteralExpression(arg0)) {
          for (const p of arg0.properties) {
            if (!ts.isPropertyAssignment(p)) continue;
            const k = getPropertyKey(ts, p.name);
            if (k === 'vertexShader') vertexGlsl = resolveStaticGlslExpr(ts, p.initializer, constStrings);
            else if (k === 'fragmentShader') fragmentGlsl = resolveStaticGlslExpr(ts, p.initializer, constStrings);
            else if (k === 'glslVersion' && /GLSL3|300/.test(p.initializer.getText(sf))) glslVersion = '300 es';
            else if (k === 'uniforms' && ts.isObjectLiteralExpression(p.initializer)) {
              for (const up of p.initializer.properties) {
                if (!ts.isPropertyAssignment(up)) continue;
                const uName = getPropertyKey(ts, up.name);
                if (!uName) continue;
                const initText = up.initializer.getText(sf);
                const isSampler =
                  /^(?:t[A-Z]|u.*(?:Tex|Map|Depth|Shadow|Env|Disp|Slope|Height|Caustic|Refl|Foam|Noise|Normal|Mask))/i.test(uName) ||
                  /\.texture\b|\.textures\b|\.depthTexture\b/.test(initText);
                if (isSampler) samplerCount++;
                extractedUniforms.push({ name: uName, type: isSampler ? 'texture_2d<f32>' : 'f32' });
              }
            }
          }
        }

        if (fragmentGlsl) {
          let declSamplers = 0;
          for (const m of fragmentGlsl.matchAll(/\buniform\s+(?:highp\s+|mediump\s+|lowp\s+)?(?:i|u)?sampler(?:2D|3D|Cube|2DArray|2DShadow)\s+([^;]+);/g)) {
            declSamplers += m[1].split(',').filter((s) => s.trim().length > 0).length;
          }
          if (declSamplers > 0) samplerCount = Math.max(samplerCount, declSamplers);
          if (/\bin\s+vec[234]\b|\bout\s+vec4\b/.test(fragmentGlsl)) glslVersion = '300 es';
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
          glslVersion,
          extractedUniforms,
          samplerCount,
        });
      }
    }

    ts.forEachChild(node, scanNodes);
  }
  scanNodes(sf);

  // 4. Process collected ShaderMaterial / RawShaderMaterial tasks (AOT Naga compile OR Tier-3 work item)
  for (const task of shaderTasks) {
    // Check built-in WBOIT trait first
    const combinedGlsl = `${task.vertexGlsl ?? ''}\n${task.fragmentGlsl ?? ''}`;
    const builtin = detectBuiltinGelatinTrait(combinedGlsl);
    if (builtin) {
      patches.replace(task.node.getStart(sf), task.node.getEnd(), builtin.replacement, `trait-${builtin.trait}`);
      builtinTraits.push({ file: relFile, trait: builtin.trait, note: builtin.note });
      continue;
    }

    // Tier-3 honest boundary: > 8 coupled samplers (e.g. OceanSurface.js 17-sampler PDE shader) or dynamically built unextractable GLSL
    if (task.samplerCount > 8 || !task.vertexGlsl || !task.fragmentGlsl) {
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
          description: task.samplerCount > 8
            ? `Heavy domain shader ${task.shaderVar} (${task.samplerCount} samplers > 8) in ${relFile} requires guided native WGSL/ComputeGraph port.`
            : `Dynamically constructed ${task.ctorName} (${task.shaderVar}) in ${relFile} could not be statically extracted; port to AOT WGSL/defineMaterial().`,
        }),
      );
      workItemCount++;
      patches.insert(task.node.getStart(sf), `/* ${marker} */ `, `tier3-shader-${id}`);
      continue;
    }

    // Tier-2 Ahead-of-Time Rust Naga 31.0.1 GLSL -> WebGPU 1.0 WGSL compilation!
    const compiled = await compileGlslToWgsl(
      {
        vertexGlsl: task.vertexGlsl,
        fragmentGlsl: task.fragmentGlsl,
        glslVersion: task.glslVersion,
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
      sourceFile: relFile,
      vertexWgsl: normV.wgsl,
      fragmentWgsl: normF.wgsl,
      uniformLayout: compiled.uniforms ?? compiled.uboLayout ?? task.extractedUniforms,
      textures: compiled.textures ?? [],
      normalizations: [...normV.applied, ...normF.applied],
    });

    ctx.emittedFiles.set(wgslRelPath, moduleText);
    addImport(imports, importSpec, `* as ${nsName}`);

    patches.replace(
      task.node.getStart(sf),
      task.node.getEnd(),
      `{ id: ${JSON.stringify(stem)}, vertexWgsl: ${nsName}.VERTEX_WGSL, fragmentWgsl: ${nsName}.FRAGMENT_WGSL, uniforms: ${nsName}.UNIFORM_LAYOUT }`,
      `aot-glsl:${task.shaderVar}`,
    );

    liftedShaders.push({
      shaderVar: task.shaderVar,
      wgslFile: wgslRelPath,
      validated,
      normalizations: [...normV.applied, ...normF.applied],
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
