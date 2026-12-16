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
// Pure Patchers (Vite Alias Plugin, HTML Importmap, Idiomatic Rewriter, Diff)
// ---------------------------------------------------------------------------

/**
 * Non-destructively wire `@gelatin/three-bridge/vite-plugin` into a Vite config string.
 * Preserves existing plugins and config structure; idempotent if already wired.
 */
export function patchViteConfigContent(source, {
  pluginImportSpecifier = '@gelatin/three-bridge/vite-plugin',
  strictProvenance = true,
} = {}) {
  if (/gelatinThreeBridge\s*\(/.test(source) || source.includes(pluginImportSpecifier)) {
    return { changed: false, content: source, note: 'Vite config already references @gelatin/three-bridge/vite-plugin.' };
  }

  const importLine = `import gelatinThreeBridge from '${pluginImportSpecifier}';\n`;
  const pluginCall = `gelatinThreeBridge({ strictNoStockThree: ${strictProvenance ? 'true' : 'false'} })`;

  // Insert import after the last top-level import statement, or at top of file.
  let out = source;
  const importMatches = [...out.matchAll(/^[ \t]*import\s+[^\n;]+;?[ \t]*$/gm)];
  if (importMatches.length > 0) {
    const last = importMatches[importMatches.length - 1];
    const insertAt = last.index + last[0].length;
    out = out.slice(0, insertAt) + '\n' + importLine.trimEnd() + out.slice(insertAt);
  } else {
    out = importLine + out;
  }

  // Case 1: existing `plugins: [ ... ]`
  const pluginsRe = /(\bplugins\s*:\s*\[)/;
  if (pluginsRe.test(out)) {
    out = out.replace(pluginsRe, `$1 ${pluginCall},`);
    return { changed: true, content: out, note: 'Injected gelatinThreeBridge() at head of Vite plugins array.' };
  }

  // Case 2: `defineConfig({ ... })` or `export default { ... }`
  const defineObjRe = /(\bdefineConfig\s*\(\s*\{)/;
  if (defineObjRe.test(out)) {
    out = out.replace(defineObjRe, `$1\n  plugins: [${pluginCall}],`);
    return { changed: true, content: out, note: 'Added plugins: [gelatinThreeBridge()] inside defineConfig({...}).' };
  }

  const defineFnObjRe = /(\bdefineConfig\s*\(\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>\s*\(\s*\{)/;
  if (defineFnObjRe.test(out)) {
    out = out.replace(defineFnObjRe, `$1\n  plugins: [${pluginCall}],`);
    return { changed: true, content: out, note: 'Added plugins: [gelatinThreeBridge()] inside defineConfig(() => ({...})).' };
  }

  const exportObjRe = /(\bexport\s+default\s*\{)/;
  if (exportObjRe.test(out)) {
    out = out.replace(exportObjRe, `$1\n  plugins: [${pluginCall}],`);
    return { changed: true, content: out, note: 'Added plugins: [gelatinThreeBridge()] inside export default {...}.' };
  }

  const exportFnObjRe = /(\bexport\s+default\s+(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>\s*\(\s*\{)/;
  if (exportFnObjRe.test(out)) {
    out = out.replace(exportFnObjRe, `$1\n  plugins: [${pluginCall}],`);
    return { changed: true, content: out, note: 'Added plugins: [gelatinThreeBridge()] inside export default (...) => ({...}).' };
  }

  throw new Error('Could not locate a Vite config object (plugins / defineConfig / export default) to patch safely.');
}

/**
 * Inject or merge a `<script type="importmap">` pointing all 7 Three.js specifiers
 * at `@gelatin/three-bridge` for zero-bundler / vanilla HTML apps.
 */
export function patchImportMapHtml(html, {
  bridgeBaseUrl = './node_modules/@gelatin/three-bridge/src',
} = {}) {
  const base = bridgeBaseUrl.replace(/\/+$/, '');
  const desiredImports = {
    'three': `${base}/index.mjs`,
    'three/webgpu': `${base}/webgpu.mjs`,
    'three/tsl': `${base}/tsl.mjs`,
    'three/addons/': `${base}/addons/`,
    'three/examples/jsm/': `${base}/addons/`,
    'three/examples/jsm/Addons.js': `${base}/addons/Addons.mjs`,
    'three/src/': `${base}/`,
  };

  const mapRe = /(<script[^>]*type\s*=\s*["']importmap["'][^>]*>)([\s\S]*?)(<\/script>)/i;
  const match = mapRe.exec(html);
  if (match) {
    let parsed = { imports: {} };
    try { parsed = JSON.parse(match[2]); } catch { parsed = { imports: {} }; }
    parsed.imports = { ...(parsed.imports ?? {}), ...desiredImports };
    const nextJson = `\n${JSON.stringify(parsed, null, 2)}\n  `;
    const nextHtml = html.slice(0, match.index) + match[1] + nextJson + match[3] + html.slice(match.index + match[0].length);
    return { changed: nextHtml !== html, content: nextHtml, note: 'Merged @gelatin/three-bridge aliases into existing <script type="importmap">.' };
  }

  const tag = `  <script type="importmap">\n${JSON.stringify({ imports: desiredImports }, null, 2).split('\n').map((l) => '    ' + l).join('\n')}\n  </script>\n`;
  if (/<head[^>]*>/i.test(html)) {
    const nextHtml = html.replace(/(<head[^>]*>\r?\n?)/i, `$1${tag}`);
    return { changed: true, content: nextHtml, note: 'Inserted <script type="importmap"> for @gelatin/three-bridge into <head>.' };
  }
  return { changed: true, content: tag + html, note: 'Prepended <script type="importmap"> for @gelatin/three-bridge.' };
}

/**
 * Rewrite direct Three.js ES/dynamic imports in a source file for `--mode idiomatic`.
 */
export function rewriteSourceIdiomatic(source, { bridgeSpecifier = '@gelatin/three-bridge' } = {}) {
  const replacements = [];
  const rewriteSpec = (spec) => {
    if (spec === 'three') return bridgeSpecifier;
    if (spec === 'three/webgpu') return `${bridgeSpecifier}/webgpu`;
    if (spec === 'three/tsl') return `${bridgeSpecifier}/tsl`;
    if (spec.startsWith('three/addons/')) return `${bridgeSpecifier}/addons/${spec.slice('three/addons/'.length)}`;
    if (spec === 'three/examples/jsm/Addons.js') return `${bridgeSpecifier}/examples/jsm/Addons.js`;
    if (spec.startsWith('three/examples/jsm/')) return `${bridgeSpecifier}/examples/jsm/${spec.slice('three/examples/jsm/'.length)}`;
    if (spec.startsWith('three/src/')) return `${bridgeSpecifier}/src/${spec.slice('three/src/'.length)}`;
    return null;
  };

  let out = source.replace(
    /(\b(?:import|export)\s+[^;"']{1,1200}\bfrom\s*|\bimport\s*|\bimport\s*\(\s*|\brequire\s*\(\s*)(["'])([^"'\n]+)\2/g,
    (full, prefix, quote, spec, offset) => {
      const lineStart = source.lastIndexOf('\n', offset) + 1;
      if (/^\s*(?:\/\/|\/\*|\*)/.test(source.slice(lineStart, offset))) return full;
      const mapped = rewriteSpec(spec);
      if (!mapped) return full;
      replacements.push({ from: spec, to: mapped });
      return `${prefix}${quote}${mapped}${quote}`;
    },
  );

  // Flag synchronous readRenderTargetPixels calls with a clear inline migration hint (non-breaking).
  const syncReadbacks = (out.match(/\breadRenderTargetPixels\s*\(/g) ?? []).length;
  return {
    changed: out !== source,
    content: out,
    replacements,
    syncReadbacks,
  };
}

/** Generate a compact unified diff preview between two text strings. */
export function buildUnifiedDiff(relPath, before, after) {
  const a = before.split(/\r?\n/);
  const b = after.split(/\r?\n/);
  const lines = [`--- a/${relPath}`, `+++ b/${relPath}`];
  const maxLen = Math.max(a.length, b.length);
  let i = 0, j = 0;
  let hunks = 0;
  // Simple line-aligned LCS-lite diff for small config/import edits
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      i++; j++; continue;
    }
    const startA = Math.max(0, i - 1);
    const startB = Math.max(0, j - 1);
    // Find next resync point within lookahead 12
    let syncA = -1, syncB = -1;
    outer: for (let dist = 1; dist <= 12; dist++) {
      for (let da = 0; da <= dist; da++) {
        const db = dist - da;
        if (i + da < a.length && j + db < b.length && a[i + da] === b[j + db]) {
          syncA = i + da; syncB = j + db; break outer;
        }
      }
    }
    const endA = syncA >= 0 ? syncA : a.length;
    const endB = syncB >= 0 ? syncB : b.length;
    lines.push(`@@ -${startA + 1},${endA - startA + (syncA >= 0 ? 1 : 0)} +${startB + 1},${endB - startB + (syncB >= 0 ? 1 : 0)} @@`);
    if (startA < i) lines.push(` ${a[startA]}`);
    for (let k = i; k < endA; k++) lines.push(`-${a[k]}`);
    for (let k = j; k < endB; k++) lines.push(`+${b[k]}`);
    if (syncA >= 0) lines.push(` ${a[syncA]}`);
    i = syncA >= 0 ? syncA + 1 : a.length;
    j = syncB >= 0 ? syncB + 1 : b.length;
    hunks++;
    if (hunks > 40 || lines.length > 200) {
      lines.push(`... (diff truncated; total lines ${maxLen})`);
      break;
    }
  }
  return lines.join('\n');
}

function writeWithBackup(filePath, content, { dryRun, backup }) {
  if (dryRun) return { written: false, backupPath: null };
  let backupPath = null;
  if (backup && fs.existsSync(filePath)) {
    backupPath = `${filePath}.gelatin-backup`;
    if (!fs.existsSync(backupPath)) fs.copyFileSync(filePath, backupPath);
  }
  fs.writeFileSync(filePath, content, 'utf8');
  return { written: true, backupPath };
}

/**
 * Audit and convert a Three.js repository.
 * - `mode: 'drop-in'` (or backward-compatible `'alias'`, default): wires Vite alias plugin or HTML importmap with zero user-code mutation.
 * - `mode: 'migrate'` (replaces legacy `'idiomatic'`): runs the true TypeScript TypeChecker source-to-source native `@gelatin/engine` compiler.
 */
export function convertThreeRepo(targetDir, {
  mode = 'drop-in',
  dryRun = false,
  backup = true,
  bridgeSpecifier = '@gelatin/three-bridge',
  strictProvenance = true,
  bridgeBaseUrl = './node_modules/@gelatin/three-bridge/src',
} = {}) {
  const normalizedMode = mode === 'alias' ? 'drop-in' : mode;
  if (normalizedMode !== 'drop-in' && normalizedMode !== 'idiomatic') {
    if (normalizedMode === 'migrate') {
      throw new Error('Use async `migrateThreeRepo()` (or the CLI `--mode migrate`) for source-to-source native migration.');
    }
    throw new Error(`Invalid --mode "${mode}". Expected "drop-in" (alias) or "migrate".`);
  }

  const audit = auditThreeRepo(targetDir);
  const changes = [];
  const warnings = [...audit.warnings];
  let strategy = normalizedMode;

  if (normalizedMode === 'drop-in') {
    if (audit.bundler.type === 'vite' && audit.bundler.configPath) {
      strategy = 'vite-alias-plugin';
      const before = fs.readFileSync(audit.bundler.configPath, 'utf8');
      const res = patchViteConfigContent(before, {
        pluginImportSpecifier: `${bridgeSpecifier}/vite-plugin`,
        strictProvenance,
      });
      if (res.changed) {
        const io = writeWithBackup(audit.bundler.configPath, res.content, { dryRun, backup });
        changes.push({
          file: audit.bundler.relConfigPath,
          action: 'patch',
          note: res.note,
          written: io.written,
          backupPath: io.backupPath,
          diff: buildUnifiedDiff(audit.bundler.relConfigPath, before, res.content),
        });
      } else {
        changes.push({ file: audit.bundler.relConfigPath, action: 'noop', note: res.note, written: false, diff: '' });
      }
    } else if (audit.bundler.type === 'html-importmap' && audit.bundler.configPath) {
      strategy = 'html-importmap';
      const before = fs.readFileSync(audit.bundler.configPath, 'utf8');
      const res = patchImportMapHtml(before, { bridgeBaseUrl });
      if (res.changed) {
        const io = writeWithBackup(audit.bundler.configPath, res.content, { dryRun, backup });
        changes.push({
          file: audit.bundler.relConfigPath,
          action: 'patch',
          note: res.note,
          written: io.written,
          backupPath: io.backupPath,
          diff: buildUnifiedDiff(audit.bundler.relConfigPath, before, res.content),
        });
      } else {
        changes.push({ file: audit.bundler.relConfigPath, action: 'noop', note: res.note, written: false, diff: '' });
      }
    } else {
      strategy = 'new-vite-config';
      const outPath = path.join(audit.rootDir, 'vite.config.mjs');
      const content = [
        `import { defineConfig } from 'vite';`,
        `import gelatinThreeBridge from '${bridgeSpecifier}/vite-plugin';`,
        ``,
        `export default defineConfig({`,
        `  plugins: [gelatinThreeBridge({ strictNoStockThree: ${strictProvenance ? 'true' : 'false'} })],`,
        `});`,
        ``,
      ].join('\n');
      const io = writeWithBackup(outPath, content, { dryRun, backup: false });
      changes.push({
        file: 'vite.config.mjs',
        action: 'create',
        note: 'Generated standalone Vite config wiring @gelatin/three-bridge/vite-plugin.',
        written: io.written,
        backupPath: null,
        diff: buildUnifiedDiff('vite.config.mjs', '', content),
      });
    }
  } else {
    // Idiomatic mode: rewrite direct three* specifiers in source files
    strategy = 'idiomatic-source-rewrite';
    for (const relPath of audit.filesWithThreeImports) {
      const ext = path.extname(relPath).toLowerCase();
      if (!CODE_EXTS.has(ext)) continue;
      const fullPath = path.join(audit.rootDir, relPath);
      const before = fs.readFileSync(fullPath, 'utf8');
      const res = rewriteSourceIdiomatic(before, { bridgeSpecifier });
      if (res.syncReadbacks > 0) {
        warnings.push(`${relPath}: ${res.syncReadbacks} sync readRenderTargetPixels() call(s); consider switching to await renderer.readRenderTargetPixelsAsync().`);
      }
      if (res.changed) {
        const io = writeWithBackup(fullPath, res.content, { dryRun, backup });
        changes.push({
          file: relPath,
          action: 'rewrite',
          note: `Rewrote ${res.replacements.length} Three.js import(s) to ${bridgeSpecifier}.`,
          replacements: res.replacements,
          written: io.written,
          backupPath: io.backupPath,
          diff: buildUnifiedDiff(relPath, before, res.content),
        });
      }
    }
  }

  return {
    audit,
    mode,
    strategy,
    dryRun,
    changes,
    warnings,
  };
}

// ---------------------------------------------------------------------------
// CLI Entrypoint (Unified Dual-Mode: --mode drop-in | --mode migrate)
// ---------------------------------------------------------------------------

export function parseConvertArgs(argv) {
  const opts = {
    targetDir: null,
    mode: 'drop-in',
    outDir: null,
    dryRun: false,
    emitIr: false,
    solvePlan: false,
    strictPure: false,
    json: false,
    backup: true,
    bridgeUrl: undefined,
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
    else if (a === '--json') opts.json = true;
    else if (a === '--no-backup') opts.backup = false;
    else if (a === '--mode' && argv[i + 1]) opts.mode = argv[++i];
    else if (a.startsWith('--mode=')) opts.mode = a.slice('--mode='.length);
    else if (a === '--out' && argv[i + 1]) opts.outDir = argv[++i];
    else if (a.startsWith('--out=')) opts.outDir = a.slice('--out='.length);
    else if (a === '--bridge-url' && argv[i + 1]) opts.bridgeUrl = argv[++i];
    else if (a === '--gelatin-version' && argv[i + 1]) opts.gelatinVersion = argv[++i];
    else if (!a.startsWith('-') && !opts.targetDir) opts.targetDir = a;
  }
  return opts;
}

async function main() {
  const opts = parseConvertArgs(process.argv.slice(2));
  if (opts.help || !opts.targetDir) {
    console.log([
      `Usage: gelatin-convert <target-dir> [--mode drop-in|migrate] [--out <dir>] [--emit-ir] [--solve-plan] [--strict-pure] [--dry-run] [--json] [--no-backup] [--bridge-url <url>]`,
      ``,
      `Modes:`,
      `  --mode drop-in    (default; alias: --mode alias) Zero-edit runtime bridge via Vite plugin or HTML importmap.`,
      `  --mode migrate    (replaces --mode idiomatic) True source-to-source compiler rewriting Three.js -> pure @gelatin/engine.`,
      ``,
      `Migrate Options:`,
      `  --out <dir>       Write the pure native @gelatin/engine output repository to <dir>.`,
      `  --emit-ir         Emit validated gelatin-migrate.ir.json (Pass-DAG + Tier-3 work items).`,
      `  --solve-plan      Emit deterministic machine-checkable per-task verification contracts (gelatin-solve-plan.json).`,
      `  --strict-pure     Exit with code 1 if Gate 0 static native purity fails or Tier-3 markers remain.`,
      `  --dry-run         Analyze, lower, and preview Gate 0 / IR results without modifying disk.`,
    ].join('\n'));
    process.exit(opts.help ? 0 : 1);
  }

  const effectiveMode = opts.mode === 'alias'
    ? 'drop-in'
    : (opts.mode === 'idiomatic' ? 'migrate' : opts.mode);

  if (effectiveMode === 'migrate') {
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
      console.log(`  node cli/gelatin-verify-convert.mjs --mode migrate --ref-url <three-url> --cand-url <gelatin-url> --out ./verify-out`);
    }

    if (result.strictPureFailed) {
      process.exit(1);
    }
    return;
  }

  const result = convertThreeRepo(opts.targetDir, {
    mode: effectiveMode,
    dryRun: opts.dryRun,
    backup: opts.backup,
    ...(opts.bridgeUrl ? { bridgeBaseUrl: opts.bridgeUrl } : {}),
  });

  if (opts.json) {
    console.log(JSON.stringify(result, null, 2));
    return;
  }

  console.log(formatAuditReport(result.audit));
  console.log(`\nMode: ${result.mode} | Strategy: ${result.strategy} | Dry-Run: ${result.dryRun}`);
  if (result.changes.length === 0) {
    console.log(`No file changes required.`);
  } else {
    for (const ch of result.changes) {
      console.log(`\n[${ch.action.toUpperCase()}${result.dryRun ? ' PREVIEW' : ''}] ${ch.file} — ${ch.note}`);
      if (ch.backupPath) console.log(`  Backup saved: ${ch.backupPath}`);
      if (ch.diff) console.log(ch.diff);
    }
  }
  console.log(`\nNext step: verify 1:1 visual, structural, interactive & GPU parity with:`);
  console.log(`  node cli/gelatin-verify-convert.mjs --ref-url <three-url> --cand-url <gelatin-url> --out ./verify-out`);
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch((err) => {
    console.error(`[gelatin-convert] ${err?.stack || err}`);
    process.exit(1);
  });
}
