// @gelatin/three-bridge/migrate — Main Source-to-Source Native Gelatin Compiler Orchestrator
// Pipeline:
//   createMigrationProgram -> buildSymbolTable -> analyzePassGraph -> Recognizers (OceanFFT, PostFX, WBOIT/Mirror)
//   -> Tier-2 Lifters (TSL->FieldGraph, AOT Naga GLSL->WGSL) -> Tier-1 Lowerers (Scene/Math, Geom/Mat, Instancing)
//   -> Deduplicated ESM Imports + PatchSet -> Config Rewriter -> gelatin-migrate.ir.json -> Gate 0 Purity Report.

import fs from 'node:fs';
import path from 'node:path';

import { createMigrationProgram, loadTypeScript, normalizePosix } from './frontend/ts-program.mjs';
import { buildSymbolTable } from './frontend/symbol-table.mjs';
import { analyzePassGraph } from './frontend/pass-graph-analyzer.mjs';
import { matchOceanFftPasses } from './recognizers/ocean-fft-matcher.mjs';
import { matchPostFxPasses } from './recognizers/postfx-matcher.mjs';
import { matchWboitAndMirrorPasses } from './recognizers/wboit-mirror-matcher.mjs';
import { liftTslMaterials } from './lowerers/tier2-tsl-lifter.mjs';
import { liftGlslShadersAot, buildProjectGlslConstTable } from './lowerers/tier2-glsl-aot.mjs';
import { liftRenderTargetsAndReadbacks } from './lowerers/tier2-rt-readback.mjs';
import { PatchSet, applyTextPatches, planImportEdits } from './codegen/patch-emitter.mjs';
import {
  rewritePackageJson,
  rewriteTsConfig,
  rewriteViteConfig,
  scanLegacyBuildScriptsAndHtml,
} from './codegen/pkg-bundler-rewriter.mjs';
import { buildMigrateIr, createPassDagNode, createWorkItem, formatBlockingMarker, serializeMigrateIr } from './ir/schema.mjs';
import { buildSolverPlan, formatSolverPlan } from './ir/solver-contract.mjs';
import { lintNativePurity, lintSourceText } from './ir/purity-linter.mjs';

const COPY_SKIP_DIRS = new Set([
  'node_modules',
  '.git',
  '.hg',
  '.svn',
  'dist',
  'build',
  'target',
  'coverage',
  '.vite',
  '.cache',
  'verify-convert-out',
  'bench-repos',
]);

async function loadOptionalTier1Lowerers() {
  const loaded = [];
  const specs = [
    { path: './lowerers/tier1-r3f-drei.mjs', fn: 'lowerR3fDrei' },
    { path: './lowerers/tier1-ecosystem.mjs', fn: 'lowerEcosystem' },
    { path: './lowerers/tier1-scene-math.mjs', fn: 'lowerSceneMath' },
    { path: './lowerers/tier1-geom-mat.mjs', fn: 'lowerGeomMat' },
    { path: './lowerers/tier1-instancing.mjs', fn: 'lowerInstancing' },
  ];
  for (const s of specs) {
    try {
      const mod = await import(s.path);
      if (typeof mod?.[s.fn] === 'function') {
        loaded.push({ name: s.fn, run: mod[s.fn] });
      }
    } catch (err) {
      if (err?.code !== 'ERR_MODULE_NOT_FOUND') throw err;
    }
  }
  return loaded;
}

/**
 * Merges a child `PatchSet` into an outer `PatchSet`, dropping only child edits whose spans
 * fall inside (or overlap) an already-claimed higher-tier macro replacement (e.g. a `new Color()`
 * nested inside a TSL `uniform(...)` or `NodeMaterial` already lifted to `defineMaterial()`).
 */
function mergeNonOverlappingEdits(targetPatchSet, candidateEdits) {
  const accepted = [];
  const skipped = [];
  for (const cand of candidateEdits) {
    const conflicts = targetPatchSet.edits.some((existing) => {
      // Exact point-insertion collision at same offset with same replacement
      if (cand.start === cand.end && existing.start === existing.end) {
        return cand.start === existing.start && cand.replacement === existing.replacement;
      }
      // Point insertion strictly inside an existing replaced/removed span
      if (cand.start === cand.end) {
        return cand.start > existing.start && cand.start < existing.end;
      }
      if (existing.start === existing.end) {
        return existing.start > cand.start && existing.start < cand.end;
      }
      // Non-empty spans overlap iff max(start) < min(end)
      return Math.max(cand.start, existing.start) < Math.min(cand.end, existing.end);
    });
    if (conflicts) {
      skipped.push(cand);
    } else {
      targetPatchSet.edits.push(cand);
      accepted.push(cand);
    }
  }
  return { accepted, skipped };
}

function importsMapToAddRequests(importsMap) {
  const out = [];
  for (const [from, namesSet] of importsMap.entries()) {
    const named = [];
    for (const item of namesSet) {
      const s = String(item).trim();
      if (!s) continue;
      if (s.startsWith('* as ')) {
        out.push({ from, namespace: s.slice(5).trim() });
      } else if (s.startsWith('default:')) {
        out.push({ from, defaultImport: s.slice(8).trim() });
      } else {
        named.push(s);
      }
    }
    if (named.length > 0) {
      out.push({ from, named });
    }
  }
  return out;
}

function copyTreeFiltered(srcDir, dstDir) {
  fs.mkdirSync(dstDir, { recursive: true });
  const entries = fs.readdirSync(srcDir, { withFileTypes: true });
  for (const ent of entries) {
    if (ent.isDirectory()) {
      if (COPY_SKIP_DIRS.has(ent.name)) continue;
      copyTreeFiltered(path.join(srcDir, ent.name), path.join(dstDir, ent.name));
    } else if (ent.isFile()) {
      fs.copyFileSync(path.join(srcDir, ent.name), path.join(dstDir, ent.name));
    }
  }
}

/**
 * Deduplicates work items by ID (merging file lists & legacy constructs cleanly) so IR schema validation always succeeds.
 */
function deduplicateWorkItems(items) {
  const byId = new Map();
  for (const w of items) {
    if (!w?.id) continue;
    if (!byId.has(w.id)) {
      byId.set(w.id, {
        ...w,
        files: [...(w.files ?? [])],
        legacyConstructs: [...(w.legacyConstructs ?? [])],
        extractedUniforms: [...(w.extractedUniforms ?? [])],
        targetGelatinApi: [...(w.targetGelatinApi ?? [])],
        invariants: [...(w.invariants ?? [])],
      });
    } else {
      const prev = byId.get(w.id);
      for (const f of w.files ?? []) if (!prev.files.includes(f)) prev.files.push(f);
      for (const c of w.legacyConstructs ?? []) if (!prev.legacyConstructs.includes(c)) prev.legacyConstructs.push(c);
    }
  }
  return [...byId.values()];
}

/**
 * Deduplicates FramePassDag nodes by ID.
 */
function deduplicateDagNodes(nodes) {
  const byId = new Map();
  for (const n of nodes) {
    if (!n?.id || byId.has(n.id)) continue;
    byId.set(n.id, n);
  }
  return [...byId.values()];
}

/**
 * Main Source-to-Source Native Gelatin Migration Orchestrator (`--mode migrate`).
 *
 * Accepts either:
 *   - `targetDir` (path on disk), OR
 *   - virtual `{ rootDir?, repoName?, files: Record<string, string> }` (for deterministic unit tests!).
 */
export async function migrateThreeRepo(input, opts = {}) {
  const isVirtual = typeof input === 'object' && input !== null && input.files && typeof input.files === 'object';
  const dryRun = Boolean(opts.dryRun);
  const emitIr = Boolean(opts.emitIr);
  const strictPure = Boolean(opts.strictPure);
  const outDir = opts.outDir ? path.resolve(opts.outDir) : null;
  const gelatinVersion = opts.gelatinVersion ?? '^1.4.0';

  // 1. Frontend: TypeScript Program + TypeChecker + Symbol Table + Pass-DAG
  const programCtx = await createMigrationProgram(input, opts.programOptions ?? {});
  const { ts, checker, sourceFiles, getRelativePath } = programCtx;
  const symbolTable = buildSymbolTable(programCtx);
  const passDag = analyzePassGraph(programCtx);

  // 2. Whole-Program Pass-DAG Recognizers & Build-Script / Prebuilt-HTML Hygiene Scan
  const oceanRes = matchOceanFftPasses(passDag, programCtx);
  const postfxRes = matchPostFxPasses(passDag, programCtx);
  const wboitMirrorRes = matchWboitAndMirrorPasses(passDag, programCtx);
  const scriptHtmlScan = scanLegacyBuildScriptsAndHtml(input);
  const projectConstTable = buildProjectGlslConstTable(programCtx);

  const matchedSubsystemFiles = new Set([
    ...oceanRes.matches.map((m) => m.file),
    ...postfxRes.matches.map((m) => m.file),
    ...wboitMirrorRes.wboitMatches.map((m) => m.file),
    ...wboitMirrorRes.mirrorMatches.map((m) => m.file),
  ]);
  const cubeProbeFiles = new Set((passDag.cubeProbes ?? []).map((p) => p.file));

  // 3. Load available Tier-1 lowerers (M3-A) alongside our Tier-2 lifters (M3-B)
  const tier1Lowerers = opts.skipTier1 ? [] : await loadOptionalTier1Lowerers();

  const allWorkItems = [
    ...oceanRes.workItems,
    ...postfxRes.workItems,
    ...wboitMirrorRes.workItems,
    ...scriptHtmlScan.workItems,
  ];
  const cubeProbeDagNodes = [];
  for (const probe of passDag.cubeProbes ?? []) {
    const slug = probe.file
      .replace(/^.*\//, '')
      .replace(/\.[^.]+$/, '')
      .replace(/[^A-Za-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .toUpperCase()
      .slice(0, 18) || 'PROBE';
    const workId = `MIG-CUBE-PMREM-${slug}-L${probe.line}`;
    const posNote = probe.position ? ` at [${probe.position.join(', ')}]` : '';
    const constructs = [`${probe.kind}${posNote}`];
    if (probe.hasPmremPrefilter) constructs.push('PMREMGenerator.fromCubemap/fromScene');
    allWorkItems.push(createWorkItem({
      id: workId,
      category: 'custom_postfx_pass',
      files: [probe.file],
      legacyConstructs: constructs,
      targetGelatinApi: [
        '@gelatin/engine/viewer#renderToTexture (6 cubemap faces at boot)',
        '@gelatin/engine/compute#defineComputeGraph (GGX PMREM prefilter)',
      ],
      invariants: ['boot_time_6face_cubemap_capture', 'ggx_pmrem_prefilter', 'zero_per_frame_cost'],
      blockingGate0Marker: formatBlockingMarker(workId),
      notes: `6-face ${probe.kind}${posNote} environment probe bake detected; capture 6 faces via viewer.renderToTexture() once at boot and GGX-prefilter into a cube PMREM texture so metallic/glass IBL reflections are never silently dropped.`,
    }));
    cubeProbeDagNodes.push(createPassDagNode({
      id: `cube_pmrem_${probe.file.replace(/[^A-Za-z0-9_]/g, '_')}_L${probe.line}`,
      legacyPasses: 6 + (probe.hasPmremPrefilter ? 6 : 0),
      producers: [],
      consumers: [probe.id],
      matchedSubsystem: null,
      recommendedPrimitive: '@gelatin/engine/viewer#renderToTexture (6 faces) + GGX PMREM compute',
      status: 'tier3_work_item',
    }));
  }
  const allDiagnostics = [];
  const emittedFiles = new Map(); // relPath -> text (.wgsl.mjs etc.)
  const fileResults = [];

  let tier1Files = 0;
  let tier2Files = 0;
  const rtLoweringTotals = {
    liftedRts: 0,
    escalatedRts: 0,
    liftedRtPasses: 0,
    liftedRtOps: 0,
    liftedReadbacks: 0,
    liftedTestHarnesses: 0,
    liftedCapQueries: 0,
  };

  // 4. Per-File Lowering Loop (Tier-2 first so macro shader/TSL/RT lifts claim outer spans, then Tier-1 non-overlapping!)
  for (const sf of sourceFiles) {
    const relFile = getRelativePath(sf.fileName);
    const fileSym = symbolTable.byFile[relFile];
    const originalText = sf.getFullText();

    const hasImplicitEcosystemOrXr =
      /\bnavigator\.xr\b|\.xr\.(?:enabled|setAnimationLoop)\b/.test(originalText) ||
      (/<[ \t]*(?:mesh|skinnedMesh|group|instancedMesh|boxGeometry|sphereGeometry|planeGeometry|cylinderGeometry|torusGeometry|meshStandardMaterial|meshPhysicalMaterial|meshBasicMaterial|ambientLight|directionalLight|pointLight|spotLight|rectAreaLight)\b/.test(originalText) &&
        /\.[jt]sx$/i.test(relFile));

    if (
      !hasImplicitEcosystemOrXr &&
      (!fileSym ||
        (fileSym.imports.length === 0 &&
          fileSym.constructors.length === 0 &&
          fileSym.classes.length === 0 &&
          fileSym.methodCalls.length === 0 &&
          (fileSym.duckTypedParams?.length ?? 0) === 0))
    ) {
      fileResults.push({
        file: relFile,
        changed: false,
        tier: 'none',
        text: originalText,
        editCount: 0,
      });
      continue;
    }

    const patches = new PatchSet(originalText);
    const imports = new Map();
    const fileWorkItems = [];
    const fileDiagnostics = [];

    const ctx = {
      sourceFile: sf,
      relFile,
      ts,
      checker,
      symbolTable,
      passDag,
      patches,
      imports,
      workItems: fileWorkItems,
      diagnostics: fileDiagnostics,
      emittedFiles,
      projectConstTable,
      matchedSubsystemFiles,
      cubeProbeFiles,
      liftedRtSpans: new Set(),
      liftedReadbackStarts: new Set(),
      liftedGlContextStarts: new Set(),
      extraRemoveModules: [],
      options: opts,
    };

    // Tier-2 lifters first (automated RT/readback/test-harness -> TSL -> AOT Naga 16-sampler GLSL->WGSL)
    const rtRes = liftRenderTargetsAndReadbacks(ctx);
    rtLoweringTotals.liftedRts += rtRes.liftedRts;
    rtLoweringTotals.escalatedRts += rtRes.escalatedRts;
    rtLoweringTotals.liftedRtPasses += rtRes.liftedRtPasses;
    rtLoweringTotals.liftedRtOps += rtRes.liftedRtOps;
    rtLoweringTotals.liftedReadbacks += rtRes.liftedReadbacks;
    rtLoweringTotals.liftedTestHarnesses += rtRes.liftedTestHarnesses;
    rtLoweringTotals.liftedCapQueries += rtRes.liftedCapQueries;

    const tslRes = liftTslMaterials(ctx);
    const glslRes = await liftGlslShadersAot(ctx);

    // Tier-1 lowerers share ONE staging PatchSet so nested-span superseding in `emitPatch`
    // works cleanly across lowerSceneMath / lowerGeomMat / lowerInstancing while Tier-2 outer spans stay protected
    const tier1StagePatches = new PatchSet(originalText);
    const t1Ctx = { ...ctx, patches: tier1StagePatches };
    for (const lowerer of tier1Lowerers) {
      await lowerer.run(t1Ctx);
    }
    const merged = mergeNonOverlappingEdits(patches, tier1StagePatches.edits);
    const tier1EditCount = merged.accepted.length;

    // Plan deduplicated ESM import rewrites (strip all `three*`, `@gelatin/three-bridge*`, R3F/Drei & lowered ecosystem modules; add used `@gelatin/engine*` / `.wgsl.mjs`)
    const importPlan = planImportEdits(sf, ts, {
      removeModules: [
        /^three(?:\/|$)/,
        /^@gelatin\/three-bridge(?:\/|$)/,
        /^@types\/three(?:\/|$)/,
        /^@react-three\/(?:fiber|drei|postprocessing|rapier)(?:\/|$)/,
        /^troika-three-text(?:\/|$)/,
        ...ctx.extraRemoveModules,
      ],
      addImports: importsMapToAddRequests(imports),
    });
    mergeNonOverlappingEdits(patches, importPlan.edits);

    const nextText = patches.size > 0 ? patches.apply() : originalText;
    const changed = nextText !== originalText;

    const hadTier2 =
      rtRes.liftedRts > 0 ||
      rtRes.liftedReadbacks > 0 ||
      tslRes.liftedCount > 0 ||
      glslRes.liftedCount > 0 ||
      glslRes.builtinTraitCount > 0 ||
      fileSym?.highestTier === 'tier2';
    if (hadTier2) tier2Files++;
    else if (tier1EditCount > 0 || importPlan.removedCount > 0 || fileSym?.highestTier === 'tier1') tier1Files++;

    allWorkItems.push(...fileWorkItems);
    allDiagnostics.push(...fileDiagnostics);

    fileResults.push({
      file: relFile,
      changed,
      tier: fileSym?.highestTier ?? (tier1EditCount > 0 ? 'tier1' : 'none'),
      text: nextText,
      originalText,
      editCount: patches.size,
      tslLifted: tslRes.liftedCount,
      glslAotLifted: glslRes.liftedCount,
      builtinTraits: glslRes.builtinTraitCount,
      tier3WorkItems: fileWorkItems.length,
    });
  }

  // Track lowered ecosystem packages (`cannon-es`, `postprocessing`, `n8ao`) for package.json stripping
  const loweredEcosystemPkgs = new Set();
  for (const imp of symbolTable.imports ?? []) {
    if (imp.family === 'cannon-es') loweredEcosystemPkgs.add('cannon-es');
    if (imp.family === 'postprocessing') {
      loweredEcosystemPkgs.add('postprocessing');
      loweredEcosystemPkgs.add('n8ao');
    }
  }
  const extraRemovedPackages = [...loweredEcosystemPkgs];

  // 5. Rewrite package.json, vite.config.*, tsconfig.json
  const configResults = [];
  if (!isVirtual) {
    const absRoot = path.resolve(String(input));
    const pkgPath = path.join(absRoot, 'package.json');
    if (fs.existsSync(pkgPath)) {
      const before = fs.readFileSync(pkgPath, 'utf8');
      const res = rewritePackageJson(before, { gelatinVersion, extraRemovedPackages });
      configResults.push({ file: 'package.json', ...res });
    }
    for (const name of ['vite.config.ts', 'vite.config.mts', 'vite.config.js', 'vite.config.mjs']) {
      const full = path.join(absRoot, name);
      if (!fs.existsSync(full)) continue;
      const before = fs.readFileSync(full, 'utf8');
      const res = rewriteViteConfig(before, ts, { fileName: name });
      configResults.push({ file: name, ...res });
    }
    const tsPath = path.join(absRoot, 'tsconfig.json');
    if (fs.existsSync(tsPath)) {
      const before = fs.readFileSync(tsPath, 'utf8');
      const res = rewriteTsConfig(before, ts, { fileName: 'tsconfig.json' });
      configResults.push({ file: 'tsconfig.json', ...res });
    }
  } else {
    if (typeof input.files['package.json'] === 'string') {
      const res = rewritePackageJson(input.files['package.json'], { gelatinVersion, extraRemovedPackages });
      configResults.push({ file: 'package.json', ...res });
    }
    for (const name of ['vite.config.ts', 'vite.config.mts', 'vite.config.js', 'vite.config.mjs']) {
      if (typeof input.files[name] === 'string') {
        const res = rewriteViteConfig(input.files[name], ts, { fileName: name });
        configResults.push({ file: name, ...res });
      }
    }
    if (typeof input.files['tsconfig.json'] === 'string') {
      const res = rewriteTsConfig(input.files['tsconfig.json'], ts, { fileName: 'tsconfig.json' });
      configResults.push({ file: 'tsconfig.json', ...res });
    }
  }

  // 6. Build validated `gelatin-migrate.ir.json`
  const repoName = isVirtual
    ? (input.repoName ?? 'virtual-repo')
    : (() => {
        const pkgPath = path.join(path.resolve(String(input)), 'package.json');
        if (fs.existsSync(pkgPath)) {
          try {
            const p = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
            if (p?.name) return p.name;
          } catch { /* fallback to basename */ }
        }
        return path.basename(path.resolve(String(input)));
      })();

  const rawDagNodes = [
    ...oceanRes.dagNodes,
    ...postfxRes.dagNodes,
    ...wboitMirrorRes.dagNodes,
    ...cubeProbeDagNodes,
  ];
  // Also summarize unmatched standalone render-target pass files into the DAG if present
  const coveredFiles = new Set([
    ...oceanRes.matches.map((m) => m.file),
    ...postfxRes.matches.map((m) => m.file),
    ...wboitMirrorRes.wboitMatches.map((m) => m.file),
    ...wboitMirrorRes.mirrorMatches.map((m) => m.file),
  ]);
  for (const t of passDag.targets) {
    if (!coveredFiles.has(t.file)) {
      const nodeId = `rt_${t.file.replace(/[^A-Za-z0-9_]/g, '_')}`;
      rawDagNodes.push(
        createPassDagNode({
          id: nodeId,
          legacyPasses: Math.max(1, passDag.passes.filter((p) => p.file === t.file).length),
          producers: [],
          consumers: [t.id],
          matchedSubsystem: null,
          recommendedPrimitive: '@gelatin/engine#viewer.renderToTexture or viewer.addRenderPass',
          status: 'tier3_work_item',
        }),
      );
      coveredFiles.add(t.file);
    }
  }

  const dedupWorkItems = deduplicateWorkItems(allWorkItems);
  const dedupDagNodes = deduplicateDagNodes(rawDagNodes);

  const ir = buildMigrateIr({
    sourceRepo: repoName,
    summary: {
      totalFiles: sourceFiles.length,
      tier1AutoLoweredFiles: tier1Files,
      tier2ShaderPassLiftedFiles: tier2Files,
      tier3GuidedWorkItems: dedupWorkItems.length,
    },
    framePassDag: dedupDagNodes,
    workItems: dedupWorkItems,
    metadata: {
      tier1LowerersActive: tier1Lowerers.map((l) => l.name),
      rtReadbackLowering: rtLoweringTotals,
      duckTypedParamsPropagated: symbolTable.duckTypedSites?.length ?? 0,
      buildScriptAndHtmlFindings: scriptHtmlScan.findings,
      recognizers: {
        oceanFft: oceanRes.matches.length,
        postFx: postfxRes.matches.length,
        wboit: wboitMirrorRes.wboitMatches.length,
        planarMirror: wboitMirrorRes.mirrorMatches.length,
        cubePmremProbes: passDag.cubeProbes?.length ?? 0,
      },
      mountViewerOptions: postfxRes.mountViewerOptions,
      passReduction: {
        estimatedLegacyPasses:
          oceanRes.estimatedLegacyPasses + postfxRes.estimatedLegacyPasses + wboitMirrorRes.estimatedLegacyPasses,
        estimatedNativePasses:
          oceanRes.estimatedNativePasses + postfxRes.estimatedNativePasses + wboitMirrorRes.estimatedNativePasses,
      },
    },
  });
  const irJson = serializeMigrateIr(ir);
  const pkgScripts = configResults.find((c) => c.file === 'package.json')?.pkg?.scripts ?? null;
  const solverPlan = buildSolverPlan(ir, { pkgScripts });
  const solverPlanJson = `${JSON.stringify(solverPlan, null, 2)}\n`;

  // 7. Write output directory when requested and `!dryRun`
  const writtenFiles = [];
  if (!dryRun && outDir) {
    if (!isVirtual) {
      copyTreeFiltered(path.resolve(String(input)), outDir);
    } else {
      fs.mkdirSync(outDir, { recursive: true });
    }
    for (const f of fileResults) {
      const dst = path.join(outDir, f.file);
      fs.mkdirSync(path.dirname(dst), { recursive: true });
      fs.writeFileSync(dst, f.text, 'utf8');
      if (f.changed) writtenFiles.push(f.file);
    }
    for (const [rel, text] of emittedFiles.entries()) {
      const dst = path.join(outDir, rel);
      fs.mkdirSync(path.dirname(dst), { recursive: true });
      fs.writeFileSync(dst, text, 'utf8');
      writtenFiles.push(rel);
    }
    for (const cfg of configResults) {
      if (cfg.changed || isVirtual) {
        const dst = path.join(outDir, cfg.file);
        fs.mkdirSync(path.dirname(dst), { recursive: true });
        fs.writeFileSync(dst, cfg.text, 'utf8');
        writtenFiles.push(cfg.file);
      }
    }
    if (emitIr || dedupWorkItems.length > 0) {
      fs.writeFileSync(path.join(outDir, 'gelatin-migrate.ir.json'), irJson, 'utf8');
      writtenFiles.push('gelatin-migrate.ir.json');
    }
    if (opts.solvePlan) {
      fs.writeFileSync(path.join(outDir, 'gelatin-solve-plan.json'), solverPlanJson, 'utf8');
      writtenFiles.push('gelatin-solve-plan.json');
    }
  }

  // 8. Gate 0 Static Native Purity Scan
  let purityReport;
  if (!dryRun && outDir && fs.existsSync(outDir)) {
    purityReport = await lintNativePurity(outDir, { checkIr: true, requireDist: false });
  } else {
    const violations = [];
    const tsSuppressions = [];
    for (const f of fileResults) {
      const r = lintSourceText(f.file, f.text, ts);
      violations.push(...r.violations);
      tsSuppressions.push(...r.tsSuppressions);
    }
    for (const [rel, text] of emittedFiles.entries()) {
      const r = lintSourceText(rel, text, ts);
      violations.push(...r.violations);
      tsSuppressions.push(...r.tsSuppressions);
    }
    const byRule = {};
    for (const v of violations) byRule[v.rule] = (byRule[v.rule] ?? 0) + 1;
    purityReport = {
      pass: violations.length === 0 && dedupWorkItems.length === 0,
      filesScanned: fileResults.length + emittedFiles.size,
      violations,
      byRule,
      tsSuppressions,
      irStatus: { present: true, valid: true, unresolvedWorkItems: dedupWorkItems.length, errors: [] },
    };
  }

  const strictPureFailed = strictPure && !purityReport.pass;

  return {
    mode: 'migrate',
    sourceRepo: repoName,
    dryRun,
    outDir,
    emitIr,
    strictPure,
    strictPureFailed,
    symbolSummary: symbolTable.summary,
    passDagSummary: passDag.summary,
    recognizers: {
      oceanFft: oceanRes,
      postFx: postfxRes,
      wboitMirror: wboitMirrorRes,
    },
    files: fileResults,
    emittedFiles: Object.fromEntries(emittedFiles.entries()),
    configs: configResults,
    writtenFiles,
    ir,
    irJson,
    solverPlan,
    solverPlanJson,
    purityReport,
    diagnostics: allDiagnostics,
  };
}

export { buildSolverPlan, formatSolverPlan };

/** Formats a concise human-readable report for `gelatin-convert --mode migrate`. */
export function formatMigrationReport(result) {
  const lines = [];
  lines.push(`====================================================================`);
  lines.push(` Gelatin Native Source-to-Source Migration (--mode migrate): ${result.sourceRepo}`);
  lines.push(`====================================================================`);
  lines.push(` Mode:            migrate | Dry-Run: ${result.dryRun}${result.outDir ? ` | Out: ${result.outDir}` : ''}`);
  lines.push(` Files Scanned:   ${result.ir.summary.totalFiles} (Three.js files: ${result.symbolSummary.filesWithThree})`);
  lines.push(` Tier Breakdown:  Tier 1 = ${result.ir.summary.tier1AutoLoweredFiles} file(s) | Tier 2 = ${result.ir.summary.tier2ShaderPassLiftedFiles} file(s) | Tier 3 = ${result.ir.summary.tier3GuidedWorkItems} work item(s) (runtime=${result.ir.summary.runtimeWorkItems ?? 0}, build=${result.ir.summary.buildWorkItems ?? 0}, test=${result.ir.summary.testWorkItems ?? 0})`);
  lines.push(` Pass-DAG Graph:  ${result.passDagSummary.targetCount} target(s), ${result.passDagSummary.passCount} pass(es), ${result.passDagSummary.edgeCount} edge(s), ${result.passDagSummary.pingPongLoopCount} ping-pong loop(s)`);
  lines.push(` AOT WGSL Files:  ${Object.keys(result.emittedFiles).length} emitted (.wgsl.mjs, 0 runtime Naga)`);
  lines.push(` Gate 0 Purity:   ${result.purityReport.pass ? 'PASS' : `BLOCKED (${result.purityReport.violations.length} violation(s), ${result.ir.summary.unresolvedWorkItems} unresolved Tier-3 item(s))`}`);
  if (result.ir.workItems.length > 0) {
    lines.push(``);
    lines.push(`--- Tier-3 Work Items (gelatin-migrate.ir.json) ---`);
    for (const w of result.ir.workItems) {
      lines.push(`  [${w.id}|${w.scope ?? 'runtime'}] (${w.category}) ${w.files.join(', ')} -> ${w.targetGelatinApi.join(', ')}`);
    }
  }
  lines.push(`====================================================================`);
  return lines.join('\n');
}
