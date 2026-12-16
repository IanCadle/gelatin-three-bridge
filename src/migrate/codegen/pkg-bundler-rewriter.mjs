// @gelatin/three-bridge/migrate — Pure Native package.json, Vite Config & tsconfig.json Rewriter
// Strips `three`, `@types/three`, and `@gelatin/three-bridge` from package manifests and bundler configs,
// adding `@gelatin/engine` cleanly while preserving formatting and unrelated user settings.

import fs from 'node:fs';
import path from 'node:path';
import { PatchSet, applyTextPatches, planImportEdits } from './patch-emitter.mjs';
import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

const REMOVED_PACKAGES = new Set([
  'three',
  '@types/three',
  '@gelatin/three-bridge',
  'three-mesh-bvh',
  'three-stdlib',
  'three-bvh-csg',
  '@react-three/fiber',
  '@react-three/drei',
  '@react-three/postprocessing',
  '@react-three/rapier',
  'troika-three-text',
  'postprocessing',
  'n8ao',
]);
const DEP_SECTIONS = ['dependencies', 'devDependencies', 'peerDependencies', 'optionalDependencies'];
const OVERRIDE_SECTIONS = ['overrides', 'resolutions'];

/**
 * Returns true if `pkgName` is `three`, `@types/three`, `@gelatin/three-bridge*`,
 * or a transitive Three.js ecosystem package (`three-mesh-bvh`, `three-stdlib`,
 * `@comfyorg/fbx-exporter-three`, `@react-three/*`, `*-three*`).
 * Never matches `@gelatin/engine` or unrelated `@gelatin/*` packages.
 */
export function isForbiddenThreePackage(pkgName) {
  if (typeof pkgName !== 'string' || !pkgName) return false;
  if (REMOVED_PACKAGES.has(pkgName)) return true;
  if (pkgName === '@gelatin/three-bridge' || pkgName.startsWith('@gelatin/three-bridge/')) return true;
  if (pkgName.startsWith('@gelatin/')) return false;
  if (/^@react-three\//i.test(pkgName)) return true;
  if (/(?:^|[-_/])three(?:[-_/]|$)/i.test(pkgName)) return true;
  return false;
}

function detectJsonIndent(text) {
  const m = text.match(/^[ \t]+(?=")/m);
  return m ? m[0] : '  ';
}

function isBridgeOrThreeSpecifier(spec) {
  if (typeof spec !== 'string' || !spec) return false;
  if (
    spec === 'three' ||
    spec.startsWith('three/') ||
    spec === '@types/three' ||
    spec === '@gelatin/three-bridge' ||
    spec.startsWith('@gelatin/three-bridge/')
  ) {
    return true;
  }
  const rootPkg = spec.startsWith('@')
    ? spec.split('/').slice(0, 2).join('/')
    : spec.split('/')[0];
  return isForbiddenThreePackage(rootPkg);
}

/**
 * Rewrites `package.json` to remove `three`, `@types/three`, and `@gelatin/three-bridge`
 * across all dependency and override sections, and ensure `@gelatin/engine` is in `dependencies`.
 */
export function rewritePackageJson(pkgInput, opts = {}) {
  const rawText = typeof pkgInput === 'string' ? pkgInput : `${JSON.stringify(pkgInput, null, 2)}\n`;
  const indent = detectJsonIndent(rawText);
  const eol = /\r\n/.test(rawText) ? '\r\n' : '\n';
  const hadTrailingNewline = /\r?\n$/.test(rawText);
  const pkg = typeof pkgInput === 'string' ? JSON.parse(pkgInput) : structuredClone(pkgInput);

  const removed = [];
  const added = [];
  let changed = false;

  const extraRemoved = new Set(Array.isArray(opts.extraRemovedPackages) ? opts.extraRemovedPackages : []);

  for (const section of DEP_SECTIONS) {
    const map = pkg[section];
    if (!map || typeof map !== 'object') continue;
    for (const key of Object.keys(map)) {
      if (isForbiddenThreePackage(key) || extraRemoved.has(key)) {
        delete map[key];
        removed.push(`${section}.${key}`);
        changed = true;
      }
    }
    if (section !== 'dependencies' && Object.keys(map).length === 0) {
      delete pkg[section];
    }
  }

  for (const section of OVERRIDE_SECTIONS) {
    const map = pkg[section];
    if (!map || typeof map !== 'object') continue;
    for (const [key, val] of Object.entries(map)) {
      const valStr = typeof val === 'string' ? val : '';
      if (
        isForbiddenThreePackage(key) ||
        valStr.includes('@gelatin/three-bridge')
      ) {
        delete map[key];
        removed.push(`${section}.${key}`);
        changed = true;
      }
    }
    if (Object.keys(map).length === 0) {
      delete pkg[section];
    }
  }

  // Ensure `@gelatin/engine` is in `dependencies`
  if (!pkg.dependencies || typeof pkg.dependencies !== 'object') {
    pkg.dependencies = {};
  }
  const desiredVersion = opts.gelatinVersion ?? pkg.dependencies['@gelatin/engine'] ?? '^1.4.0';
  if (pkg.dependencies['@gelatin/engine'] !== desiredVersion) {
    pkg.dependencies['@gelatin/engine'] = desiredVersion;
    added.push(`dependencies.@gelatin/engine@${desiredVersion}`);
    changed = true;
  }

  // Sort dependencies keys alphabetically if we added `@gelatin/engine`
  if (added.length > 0) {
    const sorted = {};
    for (const k of Object.keys(pkg.dependencies).sort()) {
      sorted[k] = pkg.dependencies[k];
    }
    pkg.dependencies = sorted;
  }

  let out = JSON.stringify(pkg, null, indent).replace(/\n/g, eol);
  if (hadTrailingNewline) out += eol;

  return { text: out, pkg, changed, removed, added };
}

/**
 * Cleanly removes a set of element indices from an array or object literal without ever
 * producing overlapping spans or stray trailing commas (valid in both JS/TS and strict JSON).
 */
function removeListElementIndices(source, listElements, indices, patch, sf, label) {
  if (indices.length === 0) return;
  const sorted = [...new Set(indices)].sort((a, b) => a - b);
  const removeSet = new Set(sorted);

  // Find contiguous runs of removed indices
  const runs = [];
  for (const idx of sorted) {
    if (runs.length === 0 || runs[runs.length - 1].endIdx + 1 !== idx) {
      runs.push({ startIdx: idx, endIdx: idx });
    } else {
      runs[runs.length - 1].endIdx = idx;
    }
  }

  for (const run of runs) {
    const firstEl = listElements[run.startIdx];
    const lastEl = listElements[run.endIdx];
    const hasFollowingKept = run.endIdx < listElements.length - 1;
    const hasPrecedingKept = run.startIdx > 0 && !removeSet.has(run.startIdx - 1);

    if (hasFollowingKept) {
      // Remove from start of first removed element up through the comma (and line break if full line) after last removed element
      let start = firstEl.getStart(sf);
      let end = lastEl.getEnd();
      while (end < source.length && /[ \t]/.test(source[end])) end++;
      if (source[end] === ',') end++;

      // Swallow leading horizontal indent & trailing newline when owning full lines
      let lineStart = start;
      while (lineStart > 0 && (source[lineStart - 1] === ' ' || source[lineStart - 1] === '\t')) lineStart--;
      let lineEnd = end;
      while (lineEnd < source.length && (source[lineEnd] === ' ' || source[lineEnd] === '\t')) lineEnd++;
      if (
        (lineStart === 0 || source[lineStart - 1] === '\n') &&
        (source[lineEnd] === '\n' || (source[lineEnd] === '\r' && source[lineEnd + 1] === '\n'))
      ) {
        lineEnd += source[lineEnd] === '\r' ? 2 : 1;
        patch.remove(lineStart, lineEnd, label);
      } else {
        while (end < source.length && source[end] === ' ') end++;
        patch.remove(start, end, label);
      }
    } else if (hasPrecedingKept) {
      // Removing a tail run while keeping earlier elements: start right after the preceding kept element
      // (removing its trailing comma cleanly!) through the end of the last removed element (plus optional trailing comma).
      const prevEl = listElements[run.startIdx - 1];
      const start = prevEl.getEnd();
      let end = lastEl.getEnd();
      while (end < source.length && /[ \t]/.test(source[end])) end++;
      if (source[end] === ',') end++;
      patch.remove(start, end, label);
    } else {
      // Entire list removed (handled separately by caller, fallback here)
      patch.remove(firstEl.getStart(sf), lastEl.getEnd(), label);
    }
  }
}

function getPropertyKeyName(ts, nameNode) {
  if (!nameNode) return null;
  if (ts.isIdentifier(nameNode) || ts.isStringLiteral(nameNode) || ts.isNoSubstitutionTemplateLiteral(nameNode)) {
    return nameNode.text;
  }
  return null;
}

function isThreeAliasTarget(ts, expr, sf) {
  if (!expr) return false;
  if (ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr)) {
    return isBridgeOrThreeSpecifier(expr.text);
  }
  if (ts.isRegularExpressionLiteral(expr)) {
    return /three/.test(expr.text);
  }
  return /\bthree-bridge\b|['"]three(?:\/|['"])/.test(expr.getText(sf));
}

/**
 * Rewrites `vite.config.{js,mjs,ts,mts}` via TypeScript AST + surgical `PatchSet`,
 * stripping `@gelatin/three-bridge` plugins, `three` resolve aliases, and bridge optimizeDeps entries
 * while keeping all unrelated Vite configuration and comments untouched.
 */
export function rewriteViteConfig(sourceText, ts, opts = {}) {
  const fileName = opts.fileName ?? 'vite.config.ts';
  const sf = ts.createSourceFile(fileName, sourceText, ts.ScriptTarget.ES2022, true);
  const actions = [];
  const bridgeBindings = new Set(['gelatinThreeBridge']);

  // 1. Collect imported local identifiers from `@gelatin/three-bridge*`
  for (const stmt of sf.statements) {
    if (ts.isImportDeclaration(stmt) && ts.isStringLiteral(stmt.moduleSpecifier)) {
      const spec = stmt.moduleSpecifier.text;
      if (spec === '@gelatin/three-bridge' || spec.startsWith('@gelatin/three-bridge/')) {
        const clause = stmt.importClause;
        if (clause?.name) bridgeBindings.add(clause.name.text);
        if (clause?.namedBindings) {
          if (ts.isNamespaceImport(clause.namedBindings)) {
            bridgeBindings.add(clause.namedBindings.name.text);
          } else if (ts.isNamedImports(clause.namedBindings)) {
            for (const el of clause.namedBindings.elements) bridgeBindings.add(el.name.text);
          }
        }
      }
    }
  }

  const patch = new PatchSet(sourceText);

  // 2. Plan removal of `@gelatin/three-bridge*` imports
  const impPlan = planImportEdits(sf, ts, {
    removeModules: [/^@gelatin\/three-bridge(?:\/|$)/, /^three(?:\/|$)/],
  });
  patch.addAll(impPlan.edits);
  if (impPlan.removedCount > 0) actions.push(`removed ${impPlan.removedCount} bridge/three import(s)`);

  // 3. Walk AST for `plugins: [...]`, `resolve.alias`, and `optimizeDeps.{include,exclude}`
  function removeMatchingArrayElements(arrNode, predicate, actionLabel) {
    const els = arrNode.elements;
    const toRemove = [];
    for (let i = 0; i < els.length; i++) {
      if (predicate(els[i])) toRemove.push(i);
    }
    if (toRemove.length === 0) return;

    // If EVERY element in the array is removed, replace array literal content cleanly with `[]`
    if (toRemove.length === els.length) {
      patch.replace(arrNode.getStart(sf), arrNode.getEnd(), '[]', actionLabel);
      actions.push(`${actionLabel} (cleared ${toRemove.length})`);
      return;
    }

    removeListElementIndices(sourceText, els, toRemove, patch, sf, actionLabel);
    actions.push(`${actionLabel} (${toRemove.length})`);
  }

  function visit(node) {
    if (ts.isPropertyAssignment(node)) {
      const key = getPropertyKeyName(ts, node.name);

      // `plugins: [gelatinThreeBridge(...), react()]`
      if (key === 'plugins' && ts.isArrayLiteralExpression(node.initializer)) {
        removeMatchingArrayElements(
          node.initializer,
          (el) => {
            if (ts.isCallExpression(el)) {
              const callee = el.expression;
              if (ts.isIdentifier(callee) && bridgeBindings.has(callee.text)) return true;
              if (ts.isPropertyAccessExpression(callee) && ts.isIdentifier(callee.expression) && bridgeBindings.has(callee.expression.text)) {
                return true;
              }
            }
            if (ts.isIdentifier(el) && bridgeBindings.has(el.text)) return true;
            return false;
          },
          'remove-bridge-vite-plugin',
        );
      }

      // `alias: { three: ... }` or `alias: [{ find: 'three', replacement: ... }]`
      if (key === 'alias') {
        if (ts.isArrayLiteralExpression(node.initializer)) {
          removeMatchingArrayElements(
            node.initializer,
            (el) => {
              if (!ts.isObjectLiteralExpression(el)) return false;
              for (const p of el.properties) {
                if (!ts.isPropertyAssignment(p)) continue;
                const pk = getPropertyKeyName(ts, p.name);
                if ((pk === 'find' || pk === 'replacement') && isThreeAliasTarget(ts, p.initializer, sf)) {
                  return true;
                }
              }
              return false;
            },
            'remove-three-alias-entry',
          );
        } else if (ts.isObjectLiteralExpression(node.initializer)) {
          const props = node.initializer.properties;
          const matching = [];
          for (let i = 0; i < props.length; i++) {
            const p = props[i];
            if (!ts.isPropertyAssignment(p)) continue;
            const pk = getPropertyKeyName(ts, p.name);
            if (isBridgeOrThreeSpecifier(pk) || isThreeAliasTarget(ts, p.initializer, sf)) {
              matching.push(i);
            }
          }
          if (matching.length > 0 && matching.length === props.length) {
            patch.replace(node.initializer.getStart(sf), node.initializer.getEnd(), '{}', 'clear-three-aliases');
            actions.push(`cleared ${matching.length} three alias(es)`);
          } else if (matching.length > 0) {
            removeListElementIndices(sourceText, props, matching, patch, sf, 'remove-three-alias-prop');
            actions.push(`remove-three-alias-prop (${matching.length})`);
          }
        }
      }

      // `optimizeDeps: { include/exclude: ['three', ...] }`
      if ((key === 'include' || key === 'exclude') && ts.isArrayLiteralExpression(node.initializer)) {
        removeMatchingArrayElements(
          node.initializer,
          (el) => (ts.isStringLiteral(el) || ts.isNoSubstitutionTemplateLiteral(el)) && isBridgeOrThreeSpecifier(el.text),
          `remove-optimizeDeps-${key}`,
        );
      }

      // Rollup/Vite `manualChunks` (`{ 'three-core': ['three'], ... }` OR `(id) => { if (id.includes('three')) return 'three-core'; }`)
      if (key === 'manualChunks') {
        if (ts.isObjectLiteralExpression(node.initializer)) {
          const props = node.initializer.properties;
          const matching = [];
          for (let i = 0; i < props.length; i++) {
            const p = props[i];
            if (!ts.isPropertyAssignment(p)) continue;
            const pk = getPropertyKeyName(ts, p.name) ?? '';
            const pv = p.initializer.getText(sf);
            if (/three/i.test(pk) || /['"`](?:@react-three\/|three(?:[-/]|['"`]))/i.test(pv)) {
              matching.push(i);
            }
          }
          if (matching.length > 0 && matching.length === props.length) {
            patch.replace(node.initializer.getStart(sf), node.initializer.getEnd(), '{}', 'clear-three-manualChunks');
            actions.push(`cleared ${matching.length} three manualChunks entry(s)`);
          } else if (matching.length > 0) {
            removeListElementIndices(sourceText, props, matching, patch, sf, 'remove-three-manualChunks');
            actions.push(`remove-three-manualChunks (${matching.length})`);
          }
        } else if ((ts.isArrowFunction(node.initializer) || ts.isFunctionExpression(node.initializer)) && ts.isBlock(node.initializer.body)) {
          for (const st of node.initializer.body.statements) {
            if (ts.isIfStatement(st)) {
              const condText = st.expression.getText(sf);
              const thenText = st.thenStatement.getText(sf);
              if (!st.elseStatement && (/three/i.test(condText) || /return\s+['"`][^'"`]*three/i.test(thenText))) {
                patch.removeLine(st.getStart(sf), st.getEnd(), 'remove-three-manualChunks-branch');
                actions.push('remove-three-manualChunks-branch');
              }
            }
          }
        }
      }

      // Vite 8 / Rolldown `codeSplitting: { groups: [{ name: 'three-core', test: /three\.core\.js$/, ... }] }`
      if (key === 'groups' && ts.isArrayLiteralExpression(node.initializer)) {
        removeMatchingArrayElements(
          node.initializer,
          (el) => {
            if (!ts.isObjectLiteralExpression(el)) return false;
            for (const p of el.properties) {
              if (!ts.isPropertyAssignment(p)) continue;
              const pk = getPropertyKeyName(ts, p.name);
              const pv = p.initializer.getText(sf);
              if (pk === 'name' && /three/i.test(pv)) return true;
              if (pk === 'test' && /three/i.test(pv)) return true;
            }
            return false;
          },
          'remove-three-codeSplitting-group',
        );
      }
    }

    // Method shorthand `manualChunks(id) { if (id.includes('three')) return 'three-core'; }`
    if (ts.isMethodDeclaration(node) && getPropertyKeyName(ts, node.name) === 'manualChunks' && node.body) {
      for (const st of node.body.statements) {
        if (ts.isIfStatement(st) && !st.elseStatement) {
          const condText = st.expression.getText(sf);
          const thenText = st.thenStatement.getText(sf);
          if (/three/i.test(condText) || /return\s+['"`][^'"`]*three/i.test(thenText)) {
            patch.removeLine(st.getStart(sf), st.getEnd(), 'remove-three-manualChunks-branch');
            actions.push('remove-three-manualChunks-branch');
          }
        }
      }
    }

    ts.forEachChild(node, visit);
  }

  visit(sf);

  const text = patch.size > 0 ? patch.apply() : sourceText;
  return { text, changed: text !== sourceText, actions };
}

/**
 * Rewrites `tsconfig.json` (preserving JSONC comments) to remove `three` / `@gelatin/three-bridge`
 * from `compilerOptions.paths` and `compilerOptions.types`.
 */
export function rewriteTsConfig(sourceText, ts, opts = {}) {
  const sf = ts.parseJsonText(opts.fileName ?? 'tsconfig.json', sourceText);
  const patch = new PatchSet(sourceText);
  const actions = [];

  function visit(node) {
    if (ts.isPropertyAssignment(node)) {
      const key = getPropertyKeyName(ts, node.name);

      if (key === 'paths' && ts.isObjectLiteralExpression(node.initializer)) {
        const props = node.initializer.properties;
        const matching = [];
        for (let i = 0; i < props.length; i++) {
          const p = props[i];
          if (!ts.isPropertyAssignment(p)) continue;
          const pk = getPropertyKeyName(ts, p.name);
          const pv = p.initializer.getText(sf);
          if (isBridgeOrThreeSpecifier(pk) || /three-bridge/.test(pv)) {
            matching.push(i);
          }
        }
        if (matching.length > 0 && matching.length === props.length) {
          patch.replace(node.initializer.getStart(sf), node.initializer.getEnd(), '{}', 'clear-tsconfig-paths');
          actions.push(`cleared ${matching.length} tsconfig path(s)`);
        } else if (matching.length > 0) {
          removeListElementIndices(sourceText, props, matching, patch, sf, 'remove-tsconfig-path');
          actions.push(`remove-tsconfig-path (${matching.length})`);
        }
      }

      if (key === 'types' && ts.isArrayLiteralExpression(node.initializer)) {
        const els = node.initializer.elements;
        const matching = [];
        for (let i = 0; i < els.length; i++) {
          const el = els[i];
          if (ts.isStringLiteral(el) && isBridgeOrThreeSpecifier(el.text)) matching.push(i);
        }
        if (matching.length > 0 && matching.length === els.length) {
          patch.replace(node.initializer.getStart(sf), node.initializer.getEnd(), '[]', 'clear-tsconfig-types');
          actions.push(`cleared ${matching.length} tsconfig type(s)`);
        } else if (matching.length > 0) {
          removeListElementIndices(sourceText, els, matching, patch, sf, 'remove-tsconfig-type');
          actions.push(`remove-tsconfig-type (${matching.length})`);
        }
      }
    }
    ts.forEachChild(node, visit);
  }

  visit(sf);
  const text = patch.size > 0 ? patch.apply() : sourceText;
  return { text, changed: text !== sourceText, actions };
}

/**
 * Rewrites `package.json`, any `vite.config.{ts,mts,js,mjs}`, and `tsconfig.json` inside `repoDir`.
 * Supports `{ write: false }` (default dry-run) or `{ write: true }`.
 */
export function rewriteProjectConfigFiles(repoDir, ts, opts = {}) {
  const absRoot = path.resolve(repoDir);
  const write = Boolean(opts.write);
  const results = [];

  const pkgPath = path.join(absRoot, 'package.json');
  if (fs.existsSync(pkgPath)) {
    const before = fs.readFileSync(pkgPath, 'utf8');
    const res = rewritePackageJson(before, opts);
    if (write && res.changed) fs.writeFileSync(pkgPath, res.text, 'utf8');
    results.push({ file: 'package.json', fullPath: pkgPath, ...res });
  }

  for (const name of ['vite.config.ts', 'vite.config.mts', 'vite.config.js', 'vite.config.mjs']) {
    const full = path.join(absRoot, name);
    if (!fs.existsSync(full)) continue;
    const before = fs.readFileSync(full, 'utf8');
    const res = rewriteViteConfig(before, ts, { fileName: name });
    if (write && res.changed) fs.writeFileSync(full, res.text, 'utf8');
    results.push({ file: name, fullPath: full, ...res });
  }

  const tsPath = path.join(absRoot, 'tsconfig.json');
  if (fs.existsSync(tsPath)) {
    const before = fs.readFileSync(tsPath, 'utf8');
    const res = rewriteTsConfig(before, ts, { fileName: 'tsconfig.json' });
    if (write && res.changed) fs.writeFileSync(tsPath, res.text, 'utf8');
    results.push({ file: 'tsconfig.json', fullPath: tsPath, ...res });
  }

  return results;
}

const SCRIPT_SCAN_DIRS = new Set(['scripts', 'editor', 'tools', 'bin']);
const SCRIPT_EXT_RE = /\.(?:m?js|cjs|mts|ts)$/i;
const DIRECT_NODE_MODULES_THREE_RE = /node_modules[\\/]+(?:three(?:[\\/'"]|$)|@types[\\/]three|three-[a-z0-9-]+|[^'"\\/\s]*-three(?:[\\/'"]|$))/i;
const LICENSE_NODE_MODULES_RE = /node_modules[\\/]/i;
const THREE_PKG_LITERAL_RE = /['"`](?:three|@types\/three|three-mesh-bvh|three-stdlib|@comfyorg\/fbx-exporter-three|@react-three\/[^'"`]+|[^'"`\s/]+-three(?:-[^'"`\s/]+)?)['"`]/i;

function makeSlugId(prefix, relFile) {
  const slug = String(relFile || 'file')
    .replace(/^.*\//, '')
    .replace(/\.[^.]+$/, '')
    .replace(/[^A-Za-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .toUpperCase()
    .slice(0, 22) || 'FILE';
  return `${prefix}-${slug}`;
}

function inspectBuildScriptText(relFile, text) {
  if (!text) return null;
  if (DIRECT_NODE_MODULES_THREE_RE.test(text)) {
    return 'Direct node_modules/three reference in build/packaging script';
  }
  if (LICENSE_NODE_MODULES_RE.test(text) && THREE_PKG_LITERAL_RE.test(text)) {
    return 'Build/packaging script reads node_modules/* for three or transitive Three.js package';
  }
  return null;
}

function inspectPrebuiltHtmlText(relFile, text) {
  if (!text || text.length < 1024) return null;
  // Normal thin Vite entry HTML (`<script type="module" src="/src/main.js">`) has no embedded bundle.
  // Use O(1)-stack indexOf scanning (never greedy regexes over 25+ MB HTML bundles!).
  if (text.length < 65536) {
    const sIdx = text.search(/<script\b[^>]*>/i);
    if (sIdx < 0) return null;
    const gt = text.indexOf('>', sIdx);
    const closeIdx = gt >= 0 ? text.toLowerCase().indexOf('</script', gt) : -1;
    if (gt < 0 || closeIdx < 0 || closeIdx - gt < 512) return null;
  }
  // Fast linear-time signature scan (handles 25+ MB single-file standalone HTML bundles in <5 ms!)
  if (
    text.includes('__THREE__') ||
    text.includes('THREE.WebGLRenderer') ||
    text.includes('WebGLPrograms') ||
    text.includes('THREE.REVISION') ||
    text.includes('three.module.js') ||
    text.includes('three.module.min.js') ||
    (text.includes('WebGLRenderer') && (text.includes('MeshStandardMaterial') || text.includes('Three.js authors') || text.length >= 65536))
  ) {
    return `Prebuilt HTML bundle (${Math.round(text.length / 1024)} KB) embeds stock Three.js runtime`;
  }
  return null;
}

/**
 * Scans project build/packaging scripts (`scripts/`, `editor/`, root scripts) for `node_modules/three`
 * references and top-level `*.html` files for prebuilt embedded stock-Three.js bundles, returning
 * structured Tier-3 work items for `gelatin-migrate.ir.json`.
 */
export function scanLegacyBuildScriptsAndHtml(input) {
  const isVirtual = typeof input === 'object' && input !== null && input.files && typeof input.files === 'object';
  const workItems = [];
  const findings = [];

  const checkScript = (relFile, text) => {
    const reason = inspectBuildScriptText(relFile, text);
    if (!reason) return;
    const id = makeSlugId('MIG-BUILD-SCRIPT', relFile);
    findings.push({ kind: 'build-script', file: relFile, reason, workItemId: id });
    workItems.push(createWorkItem({
      id,
      category: 'unclassified_tier3',
      files: [relFile],
      legacyConstructs: [reason],
      targetGelatinApi: ['@gelatin/engine/package.json'],
      invariants: ['zero_three_build_dependency', 'gate0_pure_native'],
      blockingGate0Marker: formatBlockingMarker(id),
      notes: `Build/packaging script "${relFile}" references node_modules/three or a transitive Three.js package; update or remove Three.js paths before final packaging.`,
    }));
  };

  const checkHtml = (relFile, text) => {
    const reason = inspectPrebuiltHtmlText(relFile, text);
    if (!reason) return;
    const id = makeSlugId('MIG-PREBUILT-HTML', relFile);
    findings.push({ kind: 'prebuilt-html', file: relFile, reason, workItemId: id });
    workItems.push(createWorkItem({
      id,
      category: 'unclassified_tier3',
      files: [relFile],
      legacyConstructs: [reason],
      targetGelatinApi: ['vite build (clean native @gelatin/engine entry HTML)'],
      invariants: ['zero_stock_three_in_html', 'gate0_pure_native'],
      blockingGate0Marker: formatBlockingMarker(id),
      notes: `Prebuilt standalone HTML "${relFile}" embeds a bundled stock Three.js runtime; replace with a clean Vite entry HTML rebuilt from native @gelatin/engine.`,
    }));
  };

  if (isVirtual) {
    for (const [rawPath, text] of Object.entries(input.files)) {
      if (typeof text !== 'string') continue;
      const rel = rawPath.replace(/\\/g, '/').replace(/^\.\//, '');
      const top = rel.split('/')[0];
      if (rel.endsWith('.html') && !rel.includes('/')) {
        checkHtml(rel, text);
      } else if (SCRIPT_EXT_RE.test(rel) && (SCRIPT_SCAN_DIRS.has(top) || !rel.includes('/'))) {
        checkScript(rel, text);
      }
    }
    return { workItems, findings };
  }

  const absRoot = path.resolve(String(input));
  if (!fs.existsSync(absRoot)) return { workItems, findings };

  let rootEntries = [];
  try {
    rootEntries = fs.readdirSync(absRoot, { withFileTypes: true });
  } catch {
    return { workItems, findings };
  }

  const scanScriptDir = (dirAbs, relPrefix) => {
    let entries = [];
    try {
      entries = fs.readdirSync(dirAbs, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      if (ent.name === 'node_modules' || ent.name === 'dist' || ent.name.startsWith('.')) continue;
      const full = path.join(dirAbs, ent.name);
      const rel = `${relPrefix}/${ent.name}`;
      if (ent.isDirectory()) {
        scanScriptDir(full, rel);
      } else if (ent.isFile() && SCRIPT_EXT_RE.test(ent.name)) {
        try {
          const stat = fs.statSync(full);
          if (stat.size > 512 * 1024) continue;
          checkScript(rel, fs.readFileSync(full, 'utf8'));
        } catch {
          // ignore unreadable files
        }
      }
    }
  };

  for (const ent of rootEntries) {
    const full = path.join(absRoot, ent.name);
    if (ent.isFile()) {
      if (/\.html?$/i.test(ent.name)) {
        try {
          checkHtml(ent.name, fs.readFileSync(full, 'utf8'));
        } catch {
          // ignore
        }
      } else if (SCRIPT_EXT_RE.test(ent.name) && !/^vite\.config\./i.test(ent.name)) {
        try {
          const stat = fs.statSync(full);
          if (stat.size <= 512 * 1024) checkScript(ent.name, fs.readFileSync(full, 'utf8'));
        } catch {
          // ignore
        }
      }
    } else if (ent.isDirectory() && SCRIPT_SCAN_DIRS.has(ent.name)) {
      scanScriptDir(full, ent.name);
    }
  }

  return { workItems, findings };
}
