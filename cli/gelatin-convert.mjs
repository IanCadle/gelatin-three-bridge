#!/usr/bin/env node
// gelatin-convert: Three.js -> @gelatin/three-bridge Compatibility Auditor & Converter CLI
// Pure Node 22 ESM, zero external dependencies.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const SKIP_DIRS = new Set([
  'node_modules', '.git', '.hg', '.svn', 'dist', 'build', 'out',
  '.next', '.nuxt', '.vite', '.cache', 'coverage', 'target', '.turbo',
]);

const SOURCE_EXTS = new Set(['.js', '.mjs', '.cjs', '.ts', '.mts', '.cts', '.jsx', '.tsx', '.html', '.htm']);
const CODE_EXTS = new Set(['.js', '.mjs', '.cjs', '.ts', '.mts', '.cts', '.jsx', '.tsx']);

export const THREE_SPECIFIER_BUCKETS = Object.freeze([
  { id: 'three', label: 'three (core)', match: (s) => s === 'three' },
  { id: 'three/webgpu', label: 'three/webgpu', match: (s) => s === 'three/webgpu' },
  { id: 'three/tsl', label: 'three/tsl', match: (s) => s === 'three/tsl' },
  { id: 'three/addons/*', label: 'three/addons/*', match: (s) => s.startsWith('three/addons/') },
  { id: 'three/examples/jsm/Addons.js', label: 'three/examples/jsm/Addons.js', match: (s) => s === 'three/examples/jsm/Addons.js' },
  { id: 'three/examples/jsm/*', label: 'three/examples/jsm/*', match: (s) => s.startsWith('three/examples/jsm/') && s !== 'three/examples/jsm/Addons.js' },
  { id: 'three/src/*', label: 'three/src/*', match: (s) => s.startsWith('three/src/') },
  { id: 'three-stdlib', label: 'three-stdlib (transitive)', match: (s) => s === 'three-stdlib' || s.startsWith('three-stdlib/') },
  { id: 'three-mesh-bvh', label: 'three-mesh-bvh (transitive)', match: (s) => s === 'three-mesh-bvh' || s.startsWith('three-mesh-bvh/') },
  { id: '@react-three/fiber', label: '@react-three/fiber', match: (s) => s === '@react-three/fiber' || s.startsWith('@react-three/fiber/') },
  { id: '@react-three/drei', label: '@react-three/drei', match: (s) => s === '@react-three/drei' || s.startsWith('@react-three/drei/') },
  { id: 'gputex/three', label: 'gputex/three', match: (s) => s === 'gputex/three' || s.startsWith('gputex') },
  { id: 'three-cdn', label: 'CDN Three.js URL', match: (s) => /(?:unpkg\.com|cdn\.jsdelivr\.net|esm\.sh|skypack\.dev)\/.*three/i.test(s) },
]);

export const FEATURE_RULES = Object.freeze([
  {
    id: 'shaderChunkMutation',
    label: 'THREE.ShaderChunk mutation',
    path: 'gelatin-glsl-bridge (Naga)',
    severity: 'bridge',
    regex: /\bShaderChunk\s*(?:\.[A-Za-z0-9_]+\s*=|\[[^\]]+\]\s*=)/g,
    note: 'Global ShaderChunk overrides captured at import time and expanded in gelatin-glsl-bridge.',
  },
  {
    id: 'onBeforeCompile',
    label: 'material.onBeforeCompile',
    path: 'gelatin-glsl-bridge (Naga)',
    severity: 'bridge',
    regex: /\bonBeforeCompile\b/g,
    note: 'Chained onBeforeCompile hooks + JS getter uniforms compiled via Naga GLSL->WGSL + UBO mirror.',
  },
  {
    id: 'shaderMaterial',
    label: 'ShaderMaterial / RawShaderMaterial',
    path: 'gelatin-glsl-bridge (Naga)',
    severity: 'bridge',
    regex: /\b(?:Raw)?ShaderMaterial\b/g,
    note: 'GLSL 100/300 es upgraded to GLSL 450, non-uniform texture loops legalized, compiled to WGSL.',
  },
  {
    id: 'customDepthDistanceMaterial',
    label: 'customDepthMaterial / customDistanceMaterial',
    path: 'gelatin-glsl-bridge (Naga)',
    severity: 'bridge',
    regex: /\bcustom(?:Depth|Distance)Material\b/g,
    note: 'Custom shadow-depth vertex displacement routed into Gelatin CSM depth pass.',
  },
  {
    id: 'renderTarget',
    label: 'WebGLRenderTarget / CubeRenderTarget (incl. MRT)',
    path: 'Native MRT / RenderTarget',
    severity: 'native',
    regex: /\b(?:WebGL(?:Cube|Array|3D)?RenderTarget|CubeRenderTarget|RenderTarget)\b/g,
    note: 'Backed by Gelatin multi-attachment GPUTexture targets & depth textures.',
  },
  {
    id: 'readRenderTargetPixels',
    label: 'renderer.readRenderTargetPixels (sync GPU->CPU)',
    path: 'Sync-Bake Companion / Async Upgrade',
    severity: 'warn',
    regex: /\breadRenderTargetPixels\b/g,
    note: 'WebGPU readback is async; bridge uses Sync-Bake Companion or idiomatic readRenderTargetPixelsAsync.',
  },
  {
    id: 'rendererGetContext',
    label: 'renderer.getContext() raw WebGL escape hatch',
    path: 'Sync-Bake Companion / Capability Shim',
    severity: 'warn',
    regex: /\.getContext\s*\(\s*\)/g,
    note: 'Raw WebGL2RenderingContext queries shimmed; raw gl.* draw calls require WebGPU port.',
  },
  {
    id: 'rawGpuDeviceInterop',
    label: 'renderer.backend.device / THREE.ExternalTexture',
    path: 'Direct GPUDevice Interop',
    severity: 'native',
    regex: /\b(?:backend\.device|isWebGPUBackend|ExternalTexture)\b/g,
    note: 'Directly shares Gelatin GPUDevice and binds external GPUTexture handles via isGpuTexRef().',
  },
  {
    id: 'data3DTexture',
    label: 'Data3DTexture / TSL texture3D',
    path: '3D Texture + FieldGraph/TSL',
    severity: 'native',
    regex: /\b(?:Data3DTexture|texture3D)\b/g,
    note: 'Maps to viewDimension:"3d" GPUTexture + texture_3d<f32> sampling.',
  },
  {
    id: 'customTslLightingOrQuad',
    label: 'PhysicalLightingModel / EnvironmentNode / QuadMesh',
    path: 'Two-Tier TSL (WGSLNodeBuilder)',
    severity: 'bridge',
    regex: /\b(?:PhysicalLightingModel|EnvironmentNode|QuadMesh)\b/g,
    note: 'Custom WebGPU TSL subclasses run via embedded WGSLNodeBuilder on Gelatin GPUDevice.',
  },
  {
    id: 'tslNodeMaterial',
    label: 'NodeMaterial / TSL shader nodes',
    path: 'FieldGraph / TSL Fast-Path',
    severity: 'native',
    regex: /\b(?:Mesh(?:Standard|Physical|Basic|Lambert|Phong)NodeMaterial|NodeMaterial|colorNode|positionNode|roughnessNode|normalNode)\b/g,
    note: 'Standard TSL material overrides compile to Gelatin FieldGraph/WGSL.',
  },
  {
    id: 'cubeCameraPmrem',
    label: 'CubeCamera / PMREMGenerator',
    path: 'Native Cubemap + Zero-Recompile IBL',
    severity: 'native',
    regex: /\b(?:CubeCamera|PMREMGenerator)\b/g,
    note: 'Routes into Gelatin setHDRI / cubemap environment filtering.',
  },
  {
    id: 'effectComposer',
    label: 'EffectComposer / Post-Processing Passes',
    path: 'Gelatin Native Post-FX Fast-Path',
    severity: 'native',
    regex: /\b(?:EffectComposer|UnrealBloomPass|SSAOPass|SSRPass|TAARenderPass|ShaderPass|OutputPass|RenderPass)\b/g,
    note: 'Standard passes accelerate onto Gelatin 1-pass compute bloom, SSAO, bilateral SSR, TAA & AgX.',
  },
  {
    id: 'instancing',
    label: 'InstancedMesh / InstancedBufferAttribute',
    path: 'SoA Flat-Slab Auto-Instancing Fast-Path',
    severity: 'native',
    regex: /\b(?:InstancedMesh|InstancedBufferAttribute|InstancedBufferGeometry)\b/g,
    note: 'Custom instanced attributes pull from @group(2) SSBO arena (preserving signed float sentinels).',
  },
  {
    id: 'skinnedMesh',
    label: 'SkinnedMesh / AnimationMixer',
    path: 'Gelatin GPU Skinning & Anim Fast-Path',
    severity: 'native',
    regex: /\b(?:SkinnedMesh|AnimationMixer)\b/g,
    note: 'Backed by Gelatin createAnimationMixer + GPU bone palette.',
  },
  {
    id: 'raycaster',
    label: 'Raycaster',
    path: 'SIMD bvh.wasm Fast-Path',
    severity: 'native',
    regex: /\bRaycaster\b/g,
    note: 'Accelerated by Gelatin SIMD Wasm BVH.',
  },
  {
    id: 'loadersAndControls',
    label: 'OrbitControls / GLTFLoader / DRACOLoader / KTX2Loader / RGBELoader',
    path: 'Bridge Native Addons',
    severity: 'native',
    regex: /\b(?:OrbitControls|GLTFLoader|DRACOLoader|KTX2Loader|RGBELoader|HDRLoader|EXRLoader)\b/g,
    note: 'Directly wired to Gelatin loadGltf, parseHDR, and bridge OrbitControls.',
  },
  {
    id: 'timestampQueries',
    label: 'resolveTimestampsAsync / trackTimestamp',
    path: 'Direct GPUDevice Interop',
    severity: 'native',
    regex: /\b(?:resolveTimestampsAsync|trackTimestamp)\b/g,
    note: 'Wired to WebGPU timestamp-query passes for Gate 5 hardware GPU profiling.',
  },
]);

function walkFiles(rootDir) {
  const out = [];
  const stack = [path.resolve(rootDir)];
  while (stack.length > 0) {
    const dir = stack.pop();
    let entries;
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { continue; }
    for (const ent of entries) {
      if (ent.name.startsWith('.') && ent.name !== '.env') {
        if (ent.isDirectory()) continue;
      }
      if (ent.isDirectory()) {
        if (SKIP_DIRS.has(ent.name)) continue;
        stack.push(path.join(dir, ent.name));
      } else if (ent.isFile()) {
        const ext = path.extname(ent.name).toLowerCase();
        if (SOURCE_EXTS.has(ext) || ent.name === 'package.json') {
          out.push(path.join(dir, ent.name));
        }
      }
    }
  }
  out.sort();
  return out;
}

function buildLineIndex(text) {
  const starts = [0];
  for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) === 10) starts.push(i + 1);
  return starts;
}

function lineNumberAt(lineStarts, index) {
  let lo = 0, hi = lineStarts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (lineStarts[mid] <= index) lo = mid;
    else hi = mid - 1;
  }
  return lo + 1;
}

function stripLineAndBlockComments(code) {
  // Replace comment characters with spaces (preserving newlines and exact byte offsets for line numbers!)
  return code
    .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, ' '))
    .replace(/(^|[^:\\])\/\/[^\n]*/g, (m, pre) => pre + ' '.repeat(m.length - pre.length));
}

function extractImportSpecifiers(text, ext, lineStarts = buildLineIndex(text)) {
  const specs = [];
  if (ext === '.html' || ext === '.htm') {
    // Parse <script type="importmap"> JSON and <script src="..."> / inline imports
    const mapRe = /<script[^>]*type\s*=\s*["']importmap["'][^>]*>([\s\S]*?)<\/script>/gi;
    let m;
    while ((m = mapRe.exec(text)) !== null) {
      try {
        const parsed = JSON.parse(m[1]);
        const imports = parsed?.imports ?? {};
        for (const [key, val] of Object.entries(imports)) {
          specs.push({ specifier: key, resolved: String(val), line: lineNumberAt(lineStarts, m.index), kind: 'importmap' });
          if (typeof val === 'string' && /three/i.test(val)) {
            specs.push({ specifier: val, line: lineNumberAt(lineStarts, m.index), kind: 'importmap-target' });
          }
        }
      } catch { /* invalid JSON importmap ignored */ }
    }
    const srcRe = /<script[^>]*src\s*=\s*["']([^"']+)["'][^>]*>/gi;
    while ((m = srcRe.exec(text)) !== null) {
      specs.push({ specifier: m[1], line: lineNumberAt(lineStarts, m.index), kind: 'script-src' });
    }
  }

  const clean = (ext === '.html' || ext === '.htm') ? text : stripLineAndBlockComments(text);
  // Linear O(N) non-backtracking patterns (never scan across `;` or string literals!)
  const patterns = [
    { kind: 'esm', re: /\b(?:import|export)\s+[^;"']{1,1200}\bfrom\s*["']([^"'\n]+)["']/g },
    { kind: 'esm-side-effect', re: /\bimport\s*["']([^"'\n]+)["']/g },
    { kind: 'dynamic-import', re: /\bimport\s*\(\s*["']([^"'\n]+)["']\s*\)/g },
    { kind: 'require', re: /\brequire\s*\(\s*["']([^"'\n]+)["']\s*\)/g },
  ];
  for (const { kind, re } of patterns) {
    let m;
    while ((m = re.exec(clean)) !== null) {
      specs.push({ specifier: m[1], line: lineNumberAt(lineStarts, m.index), kind });
    }
  }
  return specs;
}

/**
 * Scan a Three.js repository and produce a structured Compatibility Audit Report.
 */
export function auditThreeRepo(targetDir) {
  const rootDir = path.resolve(targetDir);
  if (!fs.existsSync(rootDir) || !fs.statSync(rootDir).isDirectory()) {
    throw new Error(`Target directory does not exist or is not a directory: ${rootDir}`);
  }

  const files = walkFiles(rootDir);
  let pkg = null;
  const pkgPath = path.join(rootDir, 'package.json');
  if (fs.existsSync(pkgPath)) {
    try { pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8')); } catch { pkg = null; }
  }

  const viteCandidates = [
    'vite.config.ts', 'vite.config.mts', 'vite.config.js', 'vite.config.mjs',
    'vite.app.config.ts', 'vite.app.config.mts', 'vite.app.config.js', 'vite.app.config.mjs',
  ]
    .map((f) => path.join(rootDir, f))
    .filter((p) => fs.existsSync(p));
  const indexHtmlCandidates = ['index.html', 'public/index.html']
    .map((f) => path.join(rootDir, f))
    .filter((p) => fs.existsSync(p));

  const specifierHits = new Map();
  const bucketCounts = Object.fromEntries(THREE_SPECIFIER_BUCKETS.map((b) => [b.id, 0]));
  const featureHits = new Map();
  const executionPaths = new Map();
  const filesWithThreeImports = new Set();

  let scannedSourceFiles = 0;

  for (const fullPath of files) {
    const ext = path.extname(fullPath).toLowerCase();
    if (!SOURCE_EXTS.has(ext)) continue;
    scannedSourceFiles++;

    const relPath = path.relative(rootDir, fullPath).replace(/\\/g, '/');
    const raw = fs.readFileSync(fullPath, 'utf8');
    const lineStarts = buildLineIndex(raw);

    // 1. Import specifiers
    const specs = extractImportSpecifiers(raw, ext, lineStarts);
    for (const s of specs) {
      const matchedBucket = THREE_SPECIFIER_BUCKETS.find((b) => b.match(s.specifier));
      if (!matchedBucket) continue;
      bucketCounts[matchedBucket.id]++;
      filesWithThreeImports.add(relPath);
      if (!specifierHits.has(s.specifier)) {
        specifierHits.set(s.specifier, { specifier: s.specifier, bucket: matchedBucket.id, count: 0, sites: [] });
      }
      const entry = specifierHits.get(s.specifier);
      entry.count++;
      if (entry.sites.length < 12) entry.sites.push(`${relPath}:${s.line}`);
    }

    // 2. Advanced Three.js feature patterns
    const clean = CODE_EXTS.has(ext) ? stripLineAndBlockComments(raw) : raw;
    for (const rule of FEATURE_RULES) {
      rule.regex.lastIndex = 0;
      let m;
      while ((m = rule.regex.exec(clean)) !== null) {
        if (!featureHits.has(rule.id)) {
          featureHits.set(rule.id, {
            id: rule.id,
            label: rule.label,
            path: rule.path,
            severity: rule.severity,
            note: rule.note,
            count: 0,
            sites: [],
          });
        }
        const fh = featureHits.get(rule.id);
        fh.count++;
        const site = `${relPath}:${lineNumberAt(lineStarts, m.index)}`;
        if (fh.sites.length < 10 && !fh.sites.includes(site)) fh.sites.push(site);
        executionPaths.set(rule.path, (executionPaths.get(rule.path) ?? 0) + 1);
      }
    }
  }

  // Also check package.json dependencies for Three ecosystem packages
  const allDeps = { ...(pkg?.dependencies ?? {}), ...(pkg?.devDependencies ?? {}) };
  const detectedPackages = {};
  for (const name of ['three', 'three-stdlib', 'three-mesh-bvh', '@react-three/fiber', '@react-three/drei', 'gputex', 'postprocessing', 'vite', '@gelatin/three-bridge']) {
    if (allDeps[name]) detectedPackages[name] = allDeps[name];
  }

  const features = [...featureHits.values()].sort((a, b) => b.count - a.count);
  const specifiers = [...specifierHits.values()].sort((a, b) => b.count - a.count);
  const warnings = features.filter((f) => f.severity === 'warn').map((f) => `${f.label} (${f.count}x, e.g. ${f.sites[0]}): ${f.note}`);
  const needsGlslBridge = features.some((f) => f.path.includes('gelatin-glsl-bridge'));
  const needsTwoTierTsl = features.some((f) => f.path.includes('Two-Tier TSL'));

  const bundler = viteCandidates.length > 0
    ? { type: 'vite', configPath: viteCandidates[0], relConfigPath: path.relative(rootDir, viteCandidates[0]).replace(/\\/g, '/') }
    : indexHtmlCandidates.length > 0
      ? { type: 'html-importmap', configPath: indexHtmlCandidates[0], relConfigPath: path.relative(rootDir, indexHtmlCandidates[0]).replace(/\\/g, '/') }
      : { type: 'unknown', configPath: null, relConfigPath: null };

  const readiness = warnings.length > 0
    ? 'compatible-with-notes'
    : (needsGlslBridge || needsTwoTierTsl)
      ? 'ready-with-bridge-compiler'
      : 'ready-fast-path';

  return {
    rootDir,
    repoName: pkg?.name ?? path.basename(rootDir),
    threeVersion: detectedPackages.three ?? null,
    detectedPackages,
    bundler,
    scannedSourceFiles,
    filesWithThreeImports: [...filesWithThreeImports].sort(),
    specifierBuckets: Object.fromEntries(Object.entries(bucketCounts).filter(([, v]) => v > 0)),
    specifiers,
    features,
    executionPathSummary: Object.fromEntries([...executionPaths.entries()].sort((a, b) => b[1] - a[1])),
    needsGlslBridge,
    needsTwoTierTsl,
    warnings,
    readiness,
  };
}

/** Format a human-readable CLI Compatibility Audit Report. */
export function formatAuditReport(audit) {
  const lines = [];
  lines.push(`====================================================================`);
  lines.push(` Gelatin Three-Bridge Compatibility Audit: ${audit.repoName}`);
  lines.push(`====================================================================`);
  lines.push(` Root:          ${audit.rootDir}`);
  lines.push(` Bundler:       ${audit.bundler.type}${audit.bundler.relConfigPath ? ` (${audit.bundler.relConfigPath})` : ''}`);
  lines.push(` Three.js Pkg:  ${audit.threeVersion ?? 'not declared in package.json (importmap/CDN/workspace)'}`);
  lines.push(` Source Files:  ${audit.scannedSourceFiles} scanned, ${audit.filesWithThreeImports.length} import Three.js`);
  lines.push(` Readiness:     ${audit.readiness.toUpperCase()}`);
  lines.push(``);

  lines.push(`--- Import Specifiers Detected ---`);
  const buckets = Object.entries(audit.specifierBuckets);
  if (buckets.length === 0) {
    lines.push(`  (none found)`);
  } else {
    for (const [id, count] of buckets) {
      lines.push(`  ${id.padEnd(32)} ${String(count).padStart(4)} import(s)`);
    }
  }
  lines.push(``);

  lines.push(`--- Advanced Features & Bridge Execution Paths ---`);
  if (audit.features.length === 0) {
    lines.push(`  Standard Three.js PBR/scene graph only -> 100% Gelatin Fast-Path Slab`);
  } else {
    for (const f of audit.features) {
      const tag = f.severity === 'warn' ? '[WARN]  ' : f.severity === 'bridge' ? '[BRIDGE]' : '[NATIVE]';
      lines.push(`  ${tag} ${f.label} (${f.count}x) -> ${f.path}`);
      lines.push(`           sites: ${f.sites.slice(0, 4).join(', ')}`);
    }
  }

  if (audit.warnings.length > 0) {
    lines.push(``);
    lines.push(`--- Advisories ---`);
    for (const w of audit.warnings) lines.push(`  ! ${w}`);
  }
  lines.push(`====================================================================`);
  return lines.join('\n');
}

// ---------------------------------------------------------------------------
// CLI Entrypoint (Source-to-Source Native @gelatin/engine Migration)
// ---------------------------------------------------------------------------

export function parseConvertArgs(argv) {
  const opts = {
    targetDir: null,
    mode: 'migrate',
    outDir: null,
    dryRun: false,
    emitIr: false,
    solvePlan: false,
    strictPure: false,
    auditOnly: false,
    json: false,
    gelatinVersion: undefined,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') opts.help = true;
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--emit-ir') opts.emitIr = true;
    else if (a === '--solve-plan') opts.solvePlan = true;
    else if (a === '--strict-pure') opts.strictPure = true;
    else if (a === '--audit-only') opts.auditOnly = true;
    else if (a === '--json') opts.json = true;
    else if (a === '--mode' && argv[i + 1]) opts.mode = argv[++i];
    else if (a.startsWith('--mode=')) opts.mode = a.slice('--mode='.length);
    else if (a === '--out' && argv[i + 1]) opts.outDir = argv[++i];
    else if (a.startsWith('--out=')) opts.outDir = a.slice('--out='.length);
    else if (a === '--gelatin-version' && argv[i + 1]) opts.gelatinVersion = argv[++i];
    else if (!a.startsWith('-') && !opts.targetDir) opts.targetDir = a;
  }
  return opts;
}

async function main() {
  const opts = parseConvertArgs(process.argv.slice(2));
  if (opts.help || !opts.targetDir) {
    console.log([
      `Usage: gelatin-convert <target-dir> [--out <dir>] [--emit-ir] [--solve-plan] [--strict-pure] [--audit-only] [--dry-run] [--json]`,
      ``,
      `Converts a Three.js / React Three Fiber / Drei project into standalone, idiomatic native @gelatin/engine code.`,
      ``,
      `Options:`,
      `  --out <dir>       Write the standalone native @gelatin/engine repository to <dir>.`,
      `  --emit-ir         Emit validated gelatin-migrate.ir.json (Pass-DAG + Tier-3 work items).`,
      `  --solve-plan      Emit deterministic machine-checkable per-task verification contracts (gelatin-solve-plan.json).`,
      `  --strict-pure     Exit with code 1 if Gate 0 static native purity fails or Tier-3 markers remain.`,
      `  --audit-only      Scan Three.js usage & shaders and print a compatibility report without emitting code.`,
      `  --dry-run         Analyze, lower, and preview Gate 0 / IR results without modifying disk.`,
    ].join('\n'));
    process.exit(opts.help ? 0 : 1);
  }

  if (opts.mode && opts.mode !== 'migrate') {
    throw new Error(`Unsupported --mode "${opts.mode}". @gelatin/three-bridge compiles directly to native @gelatin/engine (drop-in runtime mode was removed).`);
  }

  if (opts.auditOnly) {
    const audit = auditThreeRepo(opts.targetDir);
    if (opts.json) console.log(JSON.stringify(audit, null, 2));
    else console.log(formatAuditReport(audit));
    return;
  }

  const { migrateThreeRepo, formatMigrationReport, formatSolverPlan } = await import('../src/migrate/index.mjs');
  const result = await migrateThreeRepo(opts.targetDir, {
    outDir: opts.outDir,
    dryRun: opts.dryRun,
    emitIr: opts.emitIr,
    solvePlan: opts.solvePlan,
    strictPure: opts.strictPure,
    ...(opts.gelatinVersion ? { gelatinVersion: opts.gelatinVersion } : {}),
  });

  if (opts.json) {
    const compact = {
      mode: result.mode,
      sourceRepo: result.sourceRepo,
      dryRun: result.dryRun,
      outDir: result.outDir,
      strictPureFailed: result.strictPureFailed,
      symbolSummary: result.symbolSummary,
      passDagSummary: result.passDagSummary,
      emittedWgslFiles: Object.keys(result.emittedFiles),
      writtenFiles: result.writtenFiles,
      ir: result.ir,
      ...(opts.solvePlan ? { solverPlan: result.solverPlan } : {}),
      purityReport: result.purityReport,
    };
    console.log(JSON.stringify(compact, null, 2));
  } else {
    console.log(formatMigrationReport(result));
    if (opts.solvePlan) {
      console.log(`\n${formatSolverPlan(result.solverPlan)}`);
    }
    if (opts.emitIr && opts.dryRun) {
      console.log(`\n--- gelatin-migrate.ir.json (dry-run preview) ---`);
      console.log(result.irJson);
    }
    console.log(`\nNext step: verify 7-Gate native purity, telemetry, visual & ABBA performance parity with:`);
    console.log(`  node cli/gelatin-verify-convert.mjs --cand-repo <native-out-dir> --ref-url <three-url> --cand-url <gelatin-url> --out ./verify-out`);
  }

  if (result.strictPureFailed) {
    process.exit(1);
  }
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch((err) => {
    console.error(`[gelatin-convert] ${err?.stack || err}`);
    process.exit(1);
  });
}
