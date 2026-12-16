// @gelatin/three-bridge/migrate — Lazy TypeScript Compiler API + TypeChecker Frontend (CLI-only, 0 runtime bytes)
// Creates a full cross-file ts.Program + ts.TypeChecker over JS/MJS/TS/TSX repos with @types/three injection.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_ROOT = path.resolve(__dirname, '..', '..', '..');
const BRIDGE_TYPES_ROOT = path.join(BRIDGE_ROOT, 'node_modules', '@types');
const BRIDGE_THREE_TYPES = path.join(BRIDGE_TYPES_ROOT, 'three');

const DEFAULT_EXTENSIONS = new Set(['.ts', '.tsx', '.mts', '.cts', '.js', '.jsx', '.mjs', '.cjs']);
const DEFAULT_IGNORE_DIRS = new Set([
  'node_modules',
  'dist',
  'build',
  '.git',
  'target',
  'coverage',
  'verify-convert-out',
  'bench-repos',
  '.vite',
  '.cache',
]);

let _tsPromise = null;

/**
 * Lazily loads the JavaScript TypeScript Compiler API (`typescript@5.x`).
 * Never imported at runtime by `@gelatin/three-bridge`.
 */
export async function loadTypeScript() {
  if (!_tsPromise) {
    _tsPromise = import('typescript').then((mod) => {
      const ts = mod.default ?? mod;
      if (typeof ts?.createProgram !== 'function' || typeof ts?.createSourceFile !== 'function') {
        throw new Error(
          `Loaded typescript@${ts?.version ?? 'unknown'} does not expose the JS Compiler API (ts.createProgram). Install typescript@5.x in devDependencies.`,
        );
      }
      return ts;
    });
  }
  return _tsPromise;
}

export function normalizePosix(p) {
  return String(p).replace(/\\/g, '/');
}

function canonicalKey(p) {
  const norm = normalizePosix(path.resolve(p));
  return process.platform === 'win32' ? norm.toLowerCase() : norm;
}

/**
 * Walks a project directory deterministically, collecting JS/TS source files.
 */
export function discoverProjectFiles(rootDir, opts = {}) {
  const absRoot = path.resolve(rootDir);
  const exts = opts.extensions ? new Set(opts.extensions) : DEFAULT_EXTENSIONS;
  const ignoreDirs = new Set([...DEFAULT_IGNORE_DIRS, ...(opts.ignoreDirs ?? [])]);
  const out = [];

  function walk(dir) {
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of entries) {
      if (ent.isDirectory()) {
        if (ignoreDirs.has(ent.name)) continue;
        walk(path.join(dir, ent.name));
      } else if (ent.isFile()) {
        if (ent.name.endsWith('.d.ts') || ent.name.endsWith('.d.mts') || ent.name.endsWith('.d.cts')) continue;
        const ext = path.extname(ent.name).toLowerCase();
        if (exts.has(ext)) out.push(normalizePosix(path.join(dir, ent.name)));
      }
    }
  }

  walk(absRoot);
  return out;
}

/**
 * Resolves `three`, `three/webgpu`, `three/tsl`, `three/addons/*`, `three/examples/jsm/*`,
 * and `three/src/*` directly to `@types/three` declarations bundled in the CLI devDependencies.
 */
export function resolveThreeTypesFile(specifier, threeTypesDir = BRIDGE_THREE_TYPES) {
  if (!specifier || !fs.existsSync(threeTypesDir)) return null;

  const tryFile = (rel) => {
    const base = path.join(threeTypesDir, rel);
    const stripped = base.replace(/\.(m?js|cjs|tsx?)$/, '');
    const candidates = [
      base,
      `${stripped}.d.ts`,
      `${base}.d.ts`,
      path.join(base, 'index.d.ts'),
      path.join(stripped, 'index.d.ts'),
    ];
    for (const c of candidates) {
      if (fs.existsSync(c) && fs.statSync(c).isFile()) {
        return normalizePosix(c);
      }
    }
    return null;
  };

  if (specifier === 'three') {
    return tryFile('build/three.module.d.ts') ?? tryFile('index.d.ts');
  }
  if (specifier === 'three/webgpu') {
    return tryFile('build/three.webgpu.d.ts');
  }
  if (specifier === 'three/tsl') {
    return tryFile('build/three.tsl.d.ts');
  }
  if (specifier === 'three/addons') {
    return tryFile('examples/jsm/Addons.d.ts');
  }
  if (specifier.startsWith('three/addons/')) {
    return tryFile(`examples/jsm/${specifier.slice('three/addons/'.length)}`);
  }
  if (specifier.startsWith('three/examples/jsm/')) {
    return tryFile(`examples/jsm/${specifier.slice('three/examples/jsm/'.length)}`);
  }
  if (specifier.startsWith('three/src/')) {
    return tryFile(`src/${specifier.slice('three/src/'.length)}`);
  }
  return null;
}

/**
 * Resolves a relative module specifier against either the virtual file overlay or disk.
 */
function resolveRelativeFile(specifier, containingFile, virtualMap) {
  if (!specifier.startsWith('.')) return null;
  const dir = path.dirname(containingFile);
  const raw = path.resolve(dir, specifier);
  const stripped = raw.replace(/\.(m?js|cjs|jsx|tsx?)$/, '');
  const candidates = [
    raw,
    `${stripped}.ts`,
    `${stripped}.tsx`,
    `${stripped}.mts`,
    `${stripped}.js`,
    `${stripped}.mjs`,
    `${stripped}.jsx`,
    `${raw}.ts`,
    `${raw}.tsx`,
    `${raw}.js`,
    `${raw}.mjs`,
    path.join(raw, 'index.ts'),
    path.join(raw, 'index.tsx'),
    path.join(raw, 'index.js'),
    path.join(raw, 'index.mjs'),
  ];
  for (const c of candidates) {
    const key = canonicalKey(c);
    if (virtualMap.has(key)) {
      return virtualMap.get(key).fileName;
    }
    if (fs.existsSync(c) && fs.statSync(c).isFile()) {
      return normalizePosix(c);
    }
  }
  return null;
}

function readTargetTsConfigOptions(ts, rootDir) {
  const cfgPath = path.join(rootDir, 'tsconfig.json');
  if (!fs.existsSync(cfgPath)) return {};
  try {
    const raw = ts.readConfigFile(cfgPath, (p) => fs.readFileSync(p, 'utf8'));
    if (raw.error || !raw.config) return {};
    const parsed = ts.parseJsonConfigFileContent(raw.config, ts.sys, rootDir);
    const out = {};
    if (parsed.options.jsx !== undefined) out.jsx = parsed.options.jsx;
    if (parsed.options.paths) out.paths = parsed.options.paths;
    if (parsed.options.baseUrl) out.baseUrl = parsed.options.baseUrl;
    if (parsed.options.experimentalDecorators) out.experimentalDecorators = true;
    return out;
  } catch {
    return {};
  }
}

function inferExtension(ts, filePath) {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.d.ts' || ext === '.d.mts' || ext === '.d.cts') return ts.Extension.Dts;
  if (ext === '.tsx') return ts.Extension.Tsx;
  if (ext === '.ts' || ext === '.mts' || ext === '.cts') return ts.Extension.Ts;
  if (ext === '.jsx') return ts.Extension.Jsx;
  return ts.Extension.Js;
}

/**
 * Creates a TypeScript Program + TypeChecker over either a disk directory or an in-memory
 * virtual file map `{ rootDir?, files: Record<string, string> }`.
 *
 * Injects `@types/three` automatically so plain-JS Three.js projects get exact cross-file
 * nominal/structural type resolution.
 */
export async function createMigrationProgram(input, opts = {}) {
  const ts = await loadTypeScript();
  const isVirtual = typeof input === 'object' && input !== null && input.files && typeof input.files === 'object';
  const rootDir = normalizePosix(
    path.resolve(isVirtual ? (input.rootDir ?? path.join(BRIDGE_ROOT, '__virtual_migrate__')) : String(input)),
  );
  const threeTypesDir = opts.threeTypesDir ?? BRIDGE_THREE_TYPES;

  // Build virtual file map (normalized canonical path -> { fileName, text })
  const virtualMap = new Map();
  let rootFileNames = [];

  if (isVirtual) {
    const entries = Object.entries(input.files).sort(([a], [b]) => a.localeCompare(b));
    for (const [relOrAbs, text] of entries) {
      const full = normalizePosix(path.isAbsolute(relOrAbs) ? path.resolve(relOrAbs) : path.resolve(rootDir, relOrAbs));
      virtualMap.set(canonicalKey(full), { fileName: full, text: String(text) });
      if (!full.endsWith('.d.ts')) rootFileNames.push(full);
    }
  } else if (Array.isArray(opts.files) && opts.files.length > 0) {
    rootFileNames = opts.files
      .map((f) => normalizePosix(path.isAbsolute(f) ? path.resolve(f) : path.resolve(rootDir, f)))
      .sort();
  } else {
    rootFileNames = discoverProjectFiles(rootDir, opts);
  }

  const targetConfigOpts = !isVirtual ? readTargetTsConfigOptions(ts, rootDir) : {};
  const compilerOptions = {
    ...targetConfigOpts,
    allowJs: true,
    checkJs: true,
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    moduleDetection: ts.ModuleDetectionKind.Force,
    lib: ['lib.es2022.d.ts', 'lib.dom.d.ts', 'lib.dom.iterable.d.ts'],
    jsx: targetConfigOpts.jsx ?? ts.JsxEmit.Preserve,
    noEmit: true,
    skipLibCheck: true,
    esModuleInterop: true,
    allowSyntheticDefaultImports: true,
    resolveJsonModule: true,
    isolatedModules: false,
    typeRoots: [
      ...(fs.existsSync(path.join(rootDir, 'node_modules', '@types')) ? [normalizePosix(path.join(rootDir, 'node_modules', '@types'))] : []),
      ...(fs.existsSync(BRIDGE_TYPES_ROOT) ? [normalizePosix(BRIDGE_TYPES_ROOT)] : []),
    ],
    ...(opts.compilerOptions ?? {}),
  };

  const baseHost = ts.createCompilerHost(compilerOptions, true);
  const moduleResolutionCache = ts.createModuleResolutionCache(
    rootDir,
    (f) => canonicalKey(f),
    compilerOptions,
  );

  const host = {
    ...baseHost,
    getCurrentDirectory: () => rootDir,
    fileExists(fileName) {
      if (virtualMap.has(canonicalKey(fileName))) return true;
      return baseHost.fileExists(fileName);
    },
    readFile(fileName) {
      const v = virtualMap.get(canonicalKey(fileName));
      if (v) return v.text;
      return baseHost.readFile(fileName);
    },
    getSourceFile(fileName, languageVersionOrOptions, onError, shouldCreateNewSourceFile) {
      const v = virtualMap.get(canonicalKey(fileName));
      if (v) {
        return ts.createSourceFile(v.fileName, v.text, languageVersionOrOptions, true);
      }
      return baseHost.getSourceFile(fileName, languageVersionOrOptions, onError, shouldCreateNewSourceFile);
    },
    resolveModuleNameLiterals(moduleLiterals, containingFile, redirectedReference, options) {
      return moduleLiterals.map((lit) => {
        const spec = lit.text;

        // 1. Resolve all `three` and `three/*` specifiers via @types/three
        if (spec === 'three' || spec.startsWith('three/')) {
          const resolvedThree = resolveThreeTypesFile(spec, threeTypesDir);
          if (resolvedThree) {
            return {
              resolvedModule: {
                resolvedFileName: resolvedThree,
                extension: ts.Extension.Dts,
                isExternalLibraryImport: true,
                packageId: { name: '@types/three', subModuleName: spec, version: '0.187.0' },
              },
            };
          }
        }

        // 2. Resolve relative imports against virtual overlay / disk first
        const relHit = resolveRelativeFile(spec, containingFile, virtualMap);
        if (relHit) {
          return {
            resolvedModule: {
              resolvedFileName: relHit,
              extension: inferExtension(ts, relHit),
              isExternalLibraryImport: false,
            },
          };
        }

        // 3. Fall back to standard TypeScript bundler module resolution
        return ts.resolveModuleName(spec, containingFile, options, host, moduleResolutionCache, redirectedReference);
      });
    },
  };

  const program = ts.createProgram(rootFileNames, compilerOptions, host);
  const checker = program.getTypeChecker();

  const rootKeys = new Set(rootFileNames.map((f) => canonicalKey(f)));
  const sourceFiles = program
    .getSourceFiles()
    .filter((sf) => !sf.isDeclarationFile && rootKeys.has(canonicalKey(sf.fileName)))
    .sort((a, b) => normalizePosix(a.fileName).localeCompare(normalizePosix(b.fileName)));

  const byRel = new Map();
  const byCanon = new Map();
  for (const sf of sourceFiles) {
    const rel = normalizePosix(path.relative(rootDir, sf.fileName));
    byRel.set(rel, sf);
    byCanon.set(canonicalKey(sf.fileName), sf);
  }

  function getRelativePath(filePath) {
    const abs = path.isAbsolute(filePath) ? filePath : path.resolve(rootDir, filePath);
    return normalizePosix(path.relative(rootDir, abs));
  }

  function getSourceFile(filePath) {
    const norm = normalizePosix(filePath);
    if (byRel.has(norm)) return byRel.get(norm);
    return byCanon.get(canonicalKey(path.isAbsolute(filePath) ? filePath : path.resolve(rootDir, filePath))) ?? null;
  }

  function getLineAndCol(sf, pos) {
    const lc = sf.getLineAndCharacterOfPosition(pos);
    return { line: lc.line + 1, col: lc.character + 1 };
  }

  function isFromThreeDeclaration(filePath) {
    if (!filePath) return false;
    const norm = normalizePosix(filePath).toLowerCase();
    return norm.includes('/@types/three/') || norm.includes('/node_modules/three/');
  }

  return {
    ts,
    program,
    checker,
    rootDir,
    threeTypesDir: normalizePosix(threeTypesDir),
    sourceFiles,
    getSourceFile,
    getRelativePath,
    getLineAndCol,
    isFromThreeDeclaration,
    getSyntacticDiagnostics() {
      const diags = [];
      for (const sf of sourceFiles) {
        for (const d of program.getSyntacticDiagnostics(sf)) {
          diags.push({
            file: getRelativePath(sf.fileName),
            code: d.code,
            message: ts.flattenDiagnosticMessageText(d.messageText, '\n'),
          });
        }
      }
      return diags;
    },
  };
}
