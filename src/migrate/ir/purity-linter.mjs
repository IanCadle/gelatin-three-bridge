// Gate 0 Anti-"Fake Migration" Static AST & Bundle Purity Linter (`src/migrate/ir/purity-linter.mjs`).
// Lazily imports CLI-only `typescript` (`devDependencies`) so `@gelatin/three-bridge` runtime has 0 KB impact.

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { validateMigrateIr } from './schema.mjs';

let _tsPromise = null;
async function loadTypeScript() {
  if (!_tsPromise) {
    _tsPromise = import('typescript').then((m) => m.default ?? m);
  }
  return _tsPromise;
}

const SKIP_DIRS = new Set(['node_modules', '.git', 'dist', 'build', 'coverage', 'target', '.next', '.vite', '.cache']);
const SOURCE_EXTS = new Set(['.js', '.mjs', '.cjs', '.jsx', '.ts', '.tsx', '.mts', '.cts']);
const DIST_JS_EXTS = new Set(['.js', '.mjs', '.cjs']);

export const FORBIDDEN_PACKAGES = new Set(['three', '@types/three', '@gelatin/three-bridge']);

const FORBIDDEN_SPEC_RE = /^(?:three(?:\/.*)?|@types\/three(?:\/.*)?|@gelatin\/three-bridge(?:\/.*)?)$/i;
const FORBIDDEN_URL_SPEC_RE = /(?:(?:unpkg\.com|cdn\.jsdelivr\.net|esm\.sh|cdn\.skypack\.dev)\/[^"'\s]*three(?:@[^/]+)?(?:\/|$)|(?:^|[\\/])three\.(?:module|webgpu|core|cjs)\.m?js$|(?:^|[\\/])gelatin-three-bridge(?:[\\/]|$))/i;

export const FORBIDDEN_SHIM_CLASS_RE = /^(?:Vector[234]|Matrix[34]|Quaternion|Euler|Color|Box[23]|Sphere|Object3D|Group|Scene|Mesh|InstancedMesh|SkinnedMesh|BufferGeometry|InterleavedBufferAttribute|InstancedBufferAttribute|BufferAttribute|.*Material|WebGLRenderer|WebGPURenderer|WebGLRenderTarget|WebGLMultipleRenderTargets|RenderTarget|PerspectiveCamera|OrthographicCamera|Raycaster|EffectComposer|OrbitControls|QuadMesh|PMREMGenerator)$/;

export const FORBIDDEN_SHIM_FACTORY_NAMES = new Set([
  'Vector2', 'Vector3', 'Vector4',
  'Matrix3', 'Matrix4',
  'Quaternion', 'Euler', 'Color', 'Box2', 'Box3', 'Sphere',
  'Object3D', 'Group', 'Scene', 'Mesh', 'InstancedMesh', 'SkinnedMesh',
  'BufferGeometry', 'BufferAttribute', 'InstancedBufferAttribute', 'InterleavedBufferAttribute',
  'Material', 'ShaderMaterial', 'RawShaderMaterial', 'MeshStandardMaterial', 'MeshPhysicalMaterial',
  'MeshBasicMaterial', 'MeshLambertMaterial', 'MeshPhongMaterial', 'ShadowMaterial',
  'LineBasicMaterial', 'PointsMaterial', 'SpriteMaterial',
  'NodeMaterial', 'MeshStandardNodeMaterial', 'MeshPhysicalNodeMaterial', 'MeshBasicNodeMaterial',
  'WebGLRenderer', 'WebGPURenderer', 'WebGLRenderTarget', 'WebGLMultipleRenderTargets', 'RenderTarget',
  'PerspectiveCamera', 'OrthographicCamera', 'Raycaster', 'EffectComposer', 'OrbitControls', 'QuadMesh',
]);

export const FORBIDDEN_SHIM_FLAGS = new Set([
  'isVector2', 'isVector3', 'isVector4', 'isMatrix3', 'isMatrix4',
  'isQuaternion', 'isEuler', 'isColor', 'isBox2', 'isBox3',
  'isObject3D', 'isGroup', 'isScene', 'isMesh', 'isInstancedMesh', 'isSkinnedMesh',
  'isBufferGeometry', 'isBufferAttribute',
  'isMaterial', 'isShaderMaterial', 'isRawShaderMaterial',
  'isMeshStandardMaterial', 'isMeshPhysicalMaterial', 'isMeshBasicMaterial', 'isShadowMaterial', 'isNodeMaterial',
  'isWebGLRenderer', 'isWebGPURenderer', 'isWebGLRenderTarget', 'isRenderTarget',
  'isCamera', 'isPerspectiveCamera', 'isOrthographicCamera', 'isRaycaster',
]);

const TODO_MARKER_GLOBAL_RE = /\bTODO_GELATIN_MIGRATE(?:\(([^)]*)\))?/g;
const RUNTIME_GLSL_RE = /(?:#version\s+(?:300\s+es|100)\b|#include\s*<(?:common|begin_vertex|project_vertex|beginnormal_vertex|color_fragment|roughnessmap_fragment|metalnessmap_fragment|normal_fragment_maps|emissivemap_fragment|lights_fragment_begin|lights_fragment_end|output_fragment|dithering_fragment|tonemapping_fragment|colorspace_fragment|fog_fragment)>|gelatin_glsl_bridge)/;
const TS_SUPPRESSION_RE = /\/\/\s*(@ts-ignore|@ts-expect-error)\b(.*)$/gm;

const DIST_SIGNATURES = [
  { rule: 'dist-three-revision', re: /\bTHREE\.REVISION\b|\bREVISION\s*[:=]\s*["']1[5-9]\d["']/, desc: 'Three.js REVISION signature found in dist bundle' },
  { rule: 'dist-three-runtime', re: /\bTHREE\.(?:WebGLRenderer|WebGPURenderer|ShaderMaterial|MeshStandardMaterial)\b/, desc: 'Three.js runtime class found in dist bundle' },
  { rule: 'dist-three-bridge', re: /@gelatin\/three-bridge|__GELATIN_BRIDGE_TELEMETRY__|__GELATIN_BRIDGE__|gelatin_glsl_bridge/, desc: '@gelatin/three-bridge runtime reference found in dist bundle' },
  { rule: 'dist-unresolved-todo', re: /\bTODO_GELATIN_MIGRATE\b/, desc: 'Unresolved TODO_GELATIN_MIGRATE marker found in dist bundle' },
  { rule: 'dist-runtime-glsl', re: /#version\s+300\s+es\b/, desc: 'Runtime GLSL 300 es shader string found in dist bundle' },
];

/** Returns true if a module specifier targets `three`, `@types/three`, or `@gelatin/three-bridge`. */
export function isForbiddenModuleSpecifier(spec) {
  const s = String(spec ?? '').trim();
  if (!s) return false;
  return FORBIDDEN_SPEC_RE.test(s) || FORBIDDEN_URL_SPEC_RE.test(s);
}

function getLineCol(sf, pos) {
  const lc = sf.getLineAndCharacterOfPosition(Math.max(0, pos));
  return { line: lc.line + 1, column: lc.character + 1 };
}

function getLineColFromOffset(text, offset) {
  let line = 1;
  let lastNl = -1;
  for (let i = 0; i < offset && i < text.length; i++) {
    if (text.charCodeAt(i) === 10) { line++; lastNl = i; }
  }
  return { line, column: offset - lastNl };
}

function scriptKindForFile(filePath, ts) {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.tsx') return ts.ScriptKind.TSX;
  if (ext === '.ts' || ext === '.mts' || ext === '.cts') return ts.ScriptKind.TS;
  if (ext === '.jsx') return ts.ScriptKind.JSX;
  return ts.ScriptKind.JS;
}

function evalStaticString(node, ts, constStrings) {
  if (!node) return null;
  if (ts.isParenthesizedExpression(node)) return evalStaticString(node.expression, ts, constStrings);
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return node.text;
  if (ts.isIdentifier(node) && constStrings.has(node.text)) return constStrings.get(node.text);
  if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    const l = evalStaticString(node.left, ts, constStrings);
    const r = evalStaticString(node.right, ts, constStrings);
    if (l !== null && r !== null) return l + r;
  }
  if (ts.isTemplateExpression(node)) {
    let acc = node.head.text;
    for (const span of node.templateSpans) {
      const part = evalStaticString(span.expression, ts, constStrings);
      if (part === null) return null;
      acc += part + span.literal.text;
    }
    return acc;
  }
  return null;
}

function collectPropName(nameNode, ts) {
  if (!nameNode) return null;
  if (ts.isIdentifier(nameNode) || ts.isStringLiteral(nameNode) || ts.isNoSubstitutionTemplateLiteral(nameNode)) {
    return nameNode.text;
  }
  return null;
}

/**
 * AST-lint a single JS/TS source text for native Gelatin purity violations.
 * Synchronous when `ts` is passed; otherwise use `lintSourceTextAsync`.
 */
export function lintSourceText(filePath, sourceText, ts) {
  const relFile = String(filePath).replaceAll('\\', '/');
  const text = String(sourceText ?? '');
  const sf = ts.createSourceFile(relFile, text, ts.ScriptTarget.Latest, true, scriptKindForFile(relFile, ts));
  const violations = [];
  const tsSuppressions = [];

  const pushViolation = (rule, pos, message, snippet = '') => {
    const { line, column } = getLineCol(sf, pos);
    violations.push({ rule, file: relFile, line, column, message, snippet: snippet.slice(0, 140) });
  };

  // 1. Scan full text (including comments & trivia) for unresolved TODO_GELATIN_MIGRATE markers
  TODO_MARKER_GLOBAL_RE.lastIndex = 0;
  let todoMatch;
  while ((todoMatch = TODO_MARKER_GLOBAL_RE.exec(text)) !== null) {
    const { line, column } = getLineColFromOffset(text, todoMatch.index);
    violations.push({
      rule: 'unresolved-migrate-todo',
      file: relFile,
      line,
      column,
      message: `Unresolved Tier-3 migration marker "${todoMatch[0]}" blocks Gate 0`,
      snippet: todoMatch[0],
    });
  }

  // 2. Scan for @ts-ignore / @ts-expect-error comments (reported for Gate 5 Maintainability)
  TS_SUPPRESSION_RE.lastIndex = 0;
  let supMatch;
  while ((supMatch = TS_SUPPRESSION_RE.exec(text)) !== null) {
    const { line, column } = getLineColFromOffset(text, supMatch.index);
    tsSuppressions.push({
      file: relFile,
      line,
      column,
      directive: supMatch[1],
      text: supMatch[0].trim().slice(0, 140),
    });
  }

  // Track simple local string constants so `const pkg = 'three'; import(pkg)` is caught.
  const constStrings = new Map();
  const collectConsts = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
      const val = evalStaticString(node.initializer, ts, constStrings);
      if (val !== null) constStrings.set(node.name.text, val);
    }
    ts.forEachChild(node, collectConsts);
  };
  collectConsts(sf);

  const checkSpecifier = (spec, pos, kindLabel) => {
    if (spec && isForbiddenModuleSpecifier(spec)) {
      pushViolation('forbidden-import', pos, `Forbidden ${kindLabel} of "${spec}" (must use native @gelatin/engine only)`, spec);
    }
  };

  const checkRuntimeGlslLiteral = (strVal, pos) => {
    const m = RUNTIME_GLSL_RE.exec(strVal);
    if (m) {
      pushViolation('forbidden-runtime-glsl', pos, `Forbidden runtime GLSL / Three.js shader chunk pattern "${m[0]}"`, m[0]);
    }
  };

  const visit = (node) => {
    // A. Static ESM imports & re-exports
    if (ts.isImportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
      checkSpecifier(node.moduleSpecifier.text, node.moduleSpecifier.getStart(sf), 'static import');
    } else if (ts.isExportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
      checkSpecifier(node.moduleSpecifier.text, node.moduleSpecifier.getStart(sf), 're-export');
    } else if (ts.isImportEqualsDeclaration(node) && ts.isExternalModuleReference(node.moduleReference)) {
      const spec = evalStaticString(node.moduleReference.expression, ts, constStrings);
      if (spec) checkSpecifier(spec, node.getStart(sf), 'import=require');
    } else if (ts.isImportTypeNode(node) && ts.isLiteralTypeNode(node.argument) && ts.isStringLiteral(node.argument.literal)) {
      checkSpecifier(node.argument.literal.text, node.getStart(sf), 'type import');
    }

    // B. Dynamic import() and require() calls
    if (ts.isCallExpression(node)) {
      if (node.expression.kind === ts.SyntaxKind.ImportKeyword && node.arguments.length >= 1) {
        const spec = evalStaticString(node.arguments[0], ts, constStrings);
        if (spec) checkSpecifier(spec, node.getStart(sf), 'dynamic import()');
      } else if (ts.isIdentifier(node.expression) && node.expression.text === 'require' && node.arguments.length >= 1) {
        const spec = evalStaticString(node.arguments[0], ts, constStrings);
        if (spec) checkSpecifier(spec, node.getStart(sf), 'require()');
      } else if (
        ts.isCallExpression(node.expression) &&
        ts.isIdentifier(node.expression.expression) &&
        node.expression.expression.text === 'createRequire' &&
        node.arguments.length >= 1
      ) {
        const spec = evalStaticString(node.arguments[0], ts, constStrings);
        if (spec) checkSpecifier(spec, node.getStart(sf), 'createRequire()');
      }
    }

    // C. Anti-fake-migration: disguised Three.js mini-shim class declarations & expressions
    if (ts.isClassDeclaration(node) && node.name && FORBIDDEN_SHIM_CLASS_RE.test(node.name.text)) {
      pushViolation('forbidden-shim-class', node.name.getStart(sf), `Disguised Three.js mini-shim class "${node.name.text}" is forbidden in native migration`, `class ${node.name.text}`);
    } else if (ts.isClassExpression(node) && node.name && FORBIDDEN_SHIM_CLASS_RE.test(node.name.text)) {
      pushViolation('forbidden-shim-class', node.name.getStart(sf), `Disguised Three.js mini-shim class "${node.name.text}" is forbidden in native migration`, `class ${node.name.text}`);
    }

    // D. Anti-fake-migration: class expressions or factory functions assigned to Three.js class names
    if (ts.isFunctionDeclaration(node) && node.name && FORBIDDEN_SHIM_FACTORY_NAMES.has(node.name.text)) {
      pushViolation('forbidden-shim-factory', node.name.getStart(sf), `Disguised Three.js mini-shim factory function "${node.name.text}" is forbidden`, `function ${node.name.text}`);
    }
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
      const name = node.name.text;
      if (ts.isClassExpression(node.initializer) && FORBIDDEN_SHIM_CLASS_RE.test(name)) {
        pushViolation('forbidden-shim-class', node.name.getStart(sf), `Disguised Three.js mini-shim class "${name}" is forbidden in native migration`, `const ${name} = class`);
      } else if (
        (ts.isArrowFunction(node.initializer) || ts.isFunctionExpression(node.initializer)) &&
        FORBIDDEN_SHIM_FACTORY_NAMES.has(name)
      ) {
        pushViolation('forbidden-shim-factory', node.name.getStart(sf), `Disguised Three.js mini-shim factory "${name}" is forbidden`, `const ${name} = ...`);
      }
    }

    // E. Three.js shim flags (`isVector3`, `isMesh`, `isShaderMaterial`, ...) & `onBeforeCompile` hooks
    if (ts.isPropertyAssignment(node) || ts.isMethodDeclaration(node) || ts.isPropertyDeclaration(node) || ts.isGetAccessorDeclaration(node)) {
      const propName = collectPropName(node.name, ts);
      if (propName === 'onBeforeCompile') {
        pushViolation('forbidden-onbeforecompile', node.name.getStart(sf), 'Legacy Three.js "onBeforeCompile" shader hook is forbidden in native migration', 'onBeforeCompile');
      } else if (propName && FORBIDDEN_SHIM_FLAGS.has(propName)) {
        pushViolation('forbidden-shim-flag', node.name.getStart(sf), `Disguised Three.js type-tag shim property "${propName}" is forbidden`, propName);
      }
    }
    if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
      if (ts.isPropertyAccessExpression(node.left)) {
        const propName = node.left.name.text;
        if (propName === 'onBeforeCompile') {
          pushViolation('forbidden-onbeforecompile', node.left.getStart(sf), 'Legacy Three.js ".onBeforeCompile" assignment is forbidden in native migration', node.left.getText(sf));
        } else if (FORBIDDEN_SHIM_FLAGS.has(propName)) {
          pushViolation('forbidden-shim-flag', node.left.getStart(sf), `Disguised Three.js type-tag assignment ".${propName}" is forbidden`, node.left.getText(sf));
        }
      }
    }

    // F. Runtime GLSL 300 es / Three.js #include <...> shader-patching strings
    if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
      checkRuntimeGlslLiteral(node.text, node.getStart(sf));
    } else if (ts.isTemplateExpression(node)) {
      checkRuntimeGlslLiteral(node.head.text, node.head.getStart(sf));
      for (const span of node.templateSpans) {
        checkRuntimeGlslLiteral(span.literal.text, span.literal.getStart(sf));
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sf);
  return { file: relFile, violations, tsSuppressions };
}

/** Async wrapper loading TypeScript lazily and linting a single source string. */
export async function lintSourceTextAsync(filePath, sourceText) {
  const ts = await loadTypeScript();
  return lintSourceText(filePath, sourceText, ts);
}

/** Lint `package.json` and `package-lock.json` for forbidden Three.js / bridge dependencies. */
export function lintDependencies(repoDir) {
  const violations = [];
  const pkgPath = path.join(repoDir, 'package.json');
  if (fs.existsSync(pkgPath)) {
    try {
      const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
      const sections = ['dependencies', 'devDependencies', 'peerDependencies', 'optionalDependencies', 'overrides'];
      for (const sec of sections) {
        const map = pkg?.[sec];
        if (!map || typeof map !== 'object') continue;
        for (const [dep, spec] of Object.entries(map)) {
          if (FORBIDDEN_PACKAGES.has(dep) || isForbiddenModuleSpecifier(dep) || /gelatin-three-bridge/i.test(String(spec ?? ''))) {
            violations.push({
              rule: 'forbidden-package-dep',
              file: 'package.json',
              line: 1,
              column: 1,
              message: `Forbidden dependency "${dep}": "${spec}" in package.json.${sec}`,
              snippet: `"${dep}": "${spec}"`,
            });
          }
        }
      }
    } catch (err) {
      violations.push({
        rule: 'invalid-package-json',
        file: 'package.json',
        line: 1,
        column: 1,
        message: `Failed to parse package.json: ${err?.message || String(err)}`,
        snippet: '',
      });
    }
  }

  const lockPath = path.join(repoDir, 'package-lock.json');
  if (fs.existsSync(lockPath)) {
    try {
      const lock = JSON.parse(fs.readFileSync(lockPath, 'utf8'));
      const pkgs = lock?.packages ?? {};
      for (const [pkgKey, meta] of Object.entries(pkgs)) {
        const baseName = pkgKey.replace(/^.*node_modules\//, '');
        if (FORBIDDEN_PACKAGES.has(baseName)) {
          violations.push({
            rule: 'forbidden-lockfile-dep',
            file: 'package-lock.json',
            line: 1,
            column: 1,
            message: `Forbidden package "${pkgKey}" present in package-lock.json`,
            snippet: pkgKey,
          });
        }
        const sectionsToScan = pkgKey === ''
          ? ['dependencies', 'devDependencies', 'optionalDependencies']
          : ['dependencies', 'optionalDependencies'];
        for (const sec of sectionsToScan) {
          const deps = meta?.[sec];
          if (!deps || typeof deps !== 'object') continue;
          for (const dep of Object.keys(deps)) {
            if (FORBIDDEN_PACKAGES.has(dep)) {
              violations.push({
                rule: 'forbidden-lockfile-dep',
                file: 'package-lock.json',
                line: 1,
                column: 1,
                message: `Forbidden dependency "${dep}" referenced in package-lock.json (${pkgKey || 'root'}.${sec})`,
                snippet: dep,
              });
            }
          }
        }
      }
    } catch (err) {
      violations.push({
        rule: 'invalid-lockfile-json',
        file: 'package-lock.json',
        line: 1,
        column: 1,
        message: `Failed to parse package-lock.json: ${err?.message || String(err)}`,
        snippet: '',
      });
    }
  }

  return violations;
}

function walkFiles(dir, exts, { skipDirs = SKIP_DIRS } = {}) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  const stack = [dir];
  while (stack.length > 0) {
    const cur = stack.pop();
    const entries = fs.readdirSync(cur, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of entries) {
      const full = path.join(cur, ent.name);
      if (ent.isDirectory()) {
        if (!skipDirs.has(ent.name)) stack.push(full);
      } else if (ent.isFile() && exts.has(path.extname(ent.name).toLowerCase())) {
        out.push(full);
      }
    }
  }
  out.sort();
  return out;
}

const GELATIN_WEBGL2_CHUNK_NAME_RE = /(?:^|\/)webgl2(?:-[A-Za-z0-9_-]+)?\.m?js$/i;
const DORMANT_OPTIONAL_CHUNK_RE = /^(?:webgl2|software|fallback|gl-ibl|ir|ddgi-cascade|pathtrace|planet-atmo|rvt|vsm|gi-probes|ltc-decals|froxel-fog|sdf-mesh|style-toon|ocean-ifft|pre-skin|taau|xegtao|ssr-probes|world-passes|ribbon-lines|sky-baker)(?:-[A-Za-z0-9_-]+)?\.m?js$/i;

/**
 * Returns true ONLY for `@gelatin/engine`'s built-in lazy `WebGl2FallbackRenderer` chunk
 * (`webgl2-*.js` carrying Gelatin's internal `FrameBlock` + `g4_eval_material`/`uAnisoMap` markers).
 * User-authored GLSL chunks (even named `webgl2-*.js`) never match and remain strictly forbidden.
 */
export function isGelatinWebGl2FallbackChunk(relFile, text) {
  const norm = String(relFile ?? '').replaceAll('\\', '/');
  if (!GELATIN_WEBGL2_CHUNK_NAME_RE.test(norm)) return false;
  return /\bFrameBlock\b/.test(text) && (
    /\bg4_eval_material\b/.test(text) ||
    /\buAnisoMap\b/.test(text) ||
    /\bWebGl2FallbackRenderer\b/.test(text)
  );
}

function resolveDistRelPath(fromRel, spec) {
  if (!spec || typeof spec !== 'string') return null;
  if (spec.startsWith('/')) return spec.replace(/^\/+/, '');
  const baseDir = path.posix.dirname(fromRel);
  const joined = path.posix.normalize(baseDir === '.' ? spec : `${baseDir}/${spec}`);
  return joined.replace(/^\.\//, '');
}

function extractHtmlEntryAssets(distDir) {
  const htmlPath = path.join(distDir, 'index.html');
  if (!fs.existsSync(htmlPath)) return [];
  const html = fs.readFileSync(htmlPath, 'utf8');
  const roots = [];
  const seen = new Set();
  const addRef = (raw) => {
    const clean = String(raw || '').split(/[?#]/)[0].replace(/^\.\//, '').replace(/^\/+/, '');
    if (clean && /\.(?:m?js|cjs)$/i.test(clean) && !seen.has(clean)) {
      seen.add(clean);
      roots.push(clean);
    }
  };
  for (const m of html.matchAll(/<script\b[^>]*\bsrc\s*=\s*["']([^"']+)["'][^>]*>/gi)) addRef(m[1]);
  for (const m of html.matchAll(/<link\b[^>]*\brel\s*=\s*["']modulepreload["'][^>]*\bhref\s*=\s*["']([^"']+)["'][^>]*>/gi)) addRef(m[1]);
  for (const m of html.matchAll(/<link\b[^>]*\bhref\s*=\s*["']([^"']+)["'][^>]*\brel\s*=\s*["']modulepreload["'][^>]*>/gi)) addRef(m[1]);
  return roots;
}

function extractStaticJsImports(relFile, text) {
  const out = [];
  const seen = new Set();
  const add = (spec) => {
    const target = resolveDistRelPath(relFile, spec);
    if (target && !seen.has(target)) { seen.add(target); out.push(target); }
  };
  for (const m of text.matchAll(/\b(?:import|export)\s*(?:\{[^}]*\}|\*\s+as\s+[A-Za-z0-9_$]+|[A-Za-z0-9_$]+(?:\s*,\s*\{[^}]*\})?)?\s*from\s*["'](\.[^"']+\.m?js)["']/g)) {
    add(m[1]);
  }
  for (const m of text.matchAll(/(?:^|[;,\n\r{}()])import\s*["'](\.[^"']+\.m?js)["']/g)) {
    add(m[1]);
  }
  return out;
}

function extractDynamicJsImports(relFile, text) {
  const out = [];
  const seen = new Set();
  for (const m of text.matchAll(/\bimport\s*\(\s*["'`](\.[^"'`]+\.m?js)["'`]\s*\)/g)) {
    const target = resolveDistRelPath(relFile, m[1]);
    if (target && !seen.has(target)) { seen.add(target); out.push(target); }
  }
  return out;
}

/**
 * Measure total raw & Brotli-11 compressed byte size of all JS/MJS/CJS bundles in a directory,
 * plus entry (initial static import graph) and active-WebGPU runtime footprints (excluding dormant
 * lazy optional chunks like WebGL2/software fallbacks, pathtrace, DDGI, IR when not statically imported).
 */
export function measureDirBrotliBytes(distDir) {
  if (!distDir || !fs.existsSync(distDir)) {
    return {
      exists: false,
      fileCount: 0,
      rawBytes: 0,
      brotliBytes: 0,
      entryFileCount: 0,
      entryRawBytes: 0,
      entryBrotliBytes: 0,
      entryFiles: [],
      activeWebGpuFileCount: 0,
      activeWebGpuRawBytes: 0,
      activeWebGpuBrotliBytes: 0,
      activeWebGpuFiles: [],
      files: [],
    };
  }
  const files = walkFiles(distDir, DIST_JS_EXTS, { skipDirs: new Set(['.git']) });
  let rawBytes = 0;
  let brotliBytes = 0;
  const entries = [];
  const byRel = new Map();
  for (const full of files) {
    const rel = path.relative(distDir, full).replaceAll('\\', '/');
    const buf = fs.readFileSync(full);
    const br = zlib.brotliCompressSync(buf, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } });
    rawBytes += buf.length;
    brotliBytes += br.length;
    const rec = {
      file: rel,
      rawBytes: buf.length,
      brotliBytes: br.length,
    };
    entries.push(rec);
    byRel.set(rel, { ...rec, text: buf.toString('utf8') });
  }

  // 1. Entry static import closure (from index.html <script type="module"> / <link rel="modulepreload">, or all root entries)
  let entryRoots = extractHtmlEntryAssets(distDir).filter((r) => byRel.has(r));
  if (entryRoots.length === 0) {
    entryRoots = entries.map((e) => e.file).filter((f) => !DORMANT_OPTIONAL_CHUNK_RE.test(path.posix.basename(f)));
    if (entryRoots.length === 0) entryRoots = entries.map((e) => e.file);
  }

  const entrySet = new Set();
  const staticQueue = [...entryRoots];
  while (staticQueue.length > 0) {
    const cur = staticQueue.shift();
    if (entrySet.has(cur) || !byRel.has(cur)) continue;
    entrySet.add(cur);
    for (const dep of extractStaticJsImports(cur, byRel.get(cur).text)) {
      if (byRel.has(dep) && !entrySet.has(dep)) staticQueue.push(dep);
    }
  }

  // 2. Active WebGPU runtime closure: entrySet + dynamic imports that are NOT dormant optional subsystems
  const activeSet = new Set(entrySet);
  const activeQueue = [...entrySet];
  while (activeQueue.length > 0) {
    const cur = activeQueue.shift();
    const rec = byRel.get(cur);
    if (!rec) continue;
    for (const dep of extractStaticJsImports(cur, rec.text)) {
      if (byRel.has(dep) && !activeSet.has(dep)) {
        activeSet.add(dep);
        activeQueue.push(dep);
      }
    }
    for (const dep of extractDynamicJsImports(cur, rec.text)) {
      if (!byRel.has(dep) || activeSet.has(dep)) continue;
      if (DORMANT_OPTIONAL_CHUNK_RE.test(path.posix.basename(dep))) continue;
      activeSet.add(dep);
      activeQueue.push(dep);
    }
  }

  const sumForSet = (set) => {
    let raw = 0;
    let br = 0;
    const list = [];
    for (const e of entries) {
      if (set.has(e.file)) {
        raw += e.rawBytes;
        br += e.brotliBytes;
        list.push(e);
      }
    }
    return { count: list.length, rawBytes: raw, brotliBytes: br, files: list };
  };

  const entrySum = sumForSet(entrySet);
  const activeSum = sumForSet(activeSet);

  return {
    exists: true,
    fileCount: files.length,
    rawBytes,
    brotliBytes,
    entryFileCount: entrySum.count,
    entryRawBytes: entrySum.rawBytes,
    entryBrotliBytes: entrySum.brotliBytes,
    entryFiles: entrySum.files,
    activeWebGpuFileCount: activeSum.count,
    activeWebGpuRawBytes: activeSum.rawBytes,
    activeWebGpuBrotliBytes: activeSum.brotliBytes,
    activeWebGpuFiles: activeSum.files,
    files: entries,
  };
}

/** Scan built `dist/` JS bundles for leaked Three.js / bridge signatures and measure Brotli footprint. */
export function lintDistBundles(repoDir, distDir = path.join(repoDir, 'dist')) {
  const violations = [];
  if (!distDir || !fs.existsSync(distDir)) {
    return { scannedFiles: 0, violations, distStats: measureDirBrotliBytes(null) };
  }
  const files = walkFiles(distDir, DIST_JS_EXTS, { skipDirs: new Set(['.git']) });
  const distStats = measureDirBrotliBytes(distDir);
  for (const full of files) {
    const rel = path.relative(repoDir, full).replaceAll('\\', '/');
    const text = fs.readFileSync(full, 'utf8');
    const isGelatinFallback = isGelatinWebGl2FallbackChunk(rel, text);
    for (const sig of DIST_SIGNATURES) {
      if (isGelatinFallback && sig.rule === 'dist-runtime-glsl') continue;
      const m = sig.re.exec(text);
      if (m) {
        const { line, column } = getLineColFromOffset(text, m.index);
        violations.push({
          rule: sig.rule,
          file: rel,
          line,
          column,
          message: `${sig.desc} (${m[0]})`,
          snippet: m[0].slice(0, 140),
        });
      }
    }
  }
  return { scannedFiles: files.length, violations, distStats };
}

/**
 * Full Gate 0 static native purity scan across a migrated repository:
 *  - All JS/TS source files parsed via TypeScript AST
 *  - `package.json` & `package-lock.json` dependency graph
 *  - `dist/` production bundles (if present or `requireDist: true`)
 *  - `gelatin-migrate.ir.json` schema & unresolved work-item check (if present)
 */
export async function lintNativePurity(repoDir, {
  distDir = path.join(repoDir, 'dist'),
  requireDist = false,
  checkIr = true,
  ignoreFiles = [],
} = {}) {
  const absRepo = path.resolve(repoDir);
  const ts = await loadTypeScript();
  const ignoreSet = new Set(ignoreFiles.map((p) => String(p).replaceAll('\\', '/')));

  const violations = [];
  const tsSuppressions = [];

  // 1. Source AST scan
  const srcFiles = walkFiles(absRepo, SOURCE_EXTS, { skipDirs: SKIP_DIRS });
  let filesScanned = 0;
  for (const full of srcFiles) {
    const rel = path.relative(absRepo, full).replaceAll('\\', '/');
    if (ignoreSet.has(rel)) continue;
    filesScanned++;
    const text = fs.readFileSync(full, 'utf8');
    const res = lintSourceText(rel, text, ts);
    violations.push(...res.violations);
    tsSuppressions.push(...res.tsSuppressions);
  }

  // 2. Dependency scan (`package.json` + `package-lock.json`)
  violations.push(...lintDependencies(absRepo));

  // 3. Production `dist/` bundle scan
  const distRes = lintDistBundles(absRepo, distDir);
  violations.push(...distRes.violations);
  if (requireDist && !distRes.distStats.exists) {
    violations.push({
      rule: 'missing-dist',
      file: path.relative(absRepo, distDir).replaceAll('\\', '/'),
      line: 1,
      column: 1,
      message: 'Required production dist/ directory is missing',
      snippet: '',
    });
  }

  // 4. Optional `gelatin-migrate.ir.json` validation & unresolved Tier-3 check
  let irStatus = { present: false, valid: true, unresolvedWorkItems: 0, errors: [] };
  const irPath = path.join(absRepo, 'gelatin-migrate.ir.json');
  if (checkIr && fs.existsSync(irPath)) {
    irStatus.present = true;
    try {
      const ir = JSON.parse(fs.readFileSync(irPath, 'utf8'));
      const check = validateMigrateIr(ir);
      irStatus.valid = check.valid;
      irStatus.errors = check.errors;
      if (!check.valid) {
        for (const err of check.errors) {
          violations.push({
            rule: 'invalid-migrate-ir',
            file: 'gelatin-migrate.ir.json',
            line: 1,
            column: 1,
            message: err,
            snippet: '',
          });
        }
      }
      const unresolved = (ir.workItems ?? []).filter((w) => !w.resolved);
      irStatus.unresolvedWorkItems = unresolved.length;
      for (const w of unresolved) {
        violations.push({
          rule: 'unresolved-ir-work-item',
          file: 'gelatin-migrate.ir.json',
          line: 1,
          column: 1,
          message: `Unresolved Tier-3 IR work item "${w.id}" (${w.category}) blocks Gate 0`,
          snippet: w.blockingGate0Marker || w.id,
        });
      }
    } catch (err) {
      irStatus.valid = false;
      irStatus.errors = [err?.message || String(err)];
      violations.push({
        rule: 'invalid-migrate-ir',
        file: 'gelatin-migrate.ir.json',
        line: 1,
        column: 1,
        message: `Failed to parse gelatin-migrate.ir.json: ${err?.message || String(err)}`,
        snippet: '',
      });
    }
  }

  const byRule = {};
  for (const v of violations) byRule[v.rule] = (byRule[v.rule] ?? 0) + 1;

  return {
    pass: violations.length === 0,
    repoDir: absRepo,
    filesScanned,
    distFilesScanned: distRes.scannedFiles,
    violations,
    byRule,
    tsSuppressions,
    distStats: distRes.distStats,
    irStatus,
  };
}
