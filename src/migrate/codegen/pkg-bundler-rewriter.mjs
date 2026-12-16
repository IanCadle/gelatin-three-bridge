// @gelatin/three-bridge/migrate — Pure Native package.json, Vite Config & tsconfig.json Rewriter
// Strips `three`, `@types/three`, and `@gelatin/three-bridge` from package manifests and bundler configs,
// adding `@gelatin/engine` cleanly while preserving formatting and unrelated user settings.

import fs from 'node:fs';
import path from 'node:path';
import { PatchSet, applyTextPatches, planImportEdits } from './patch-emitter.mjs';

const REMOVED_PACKAGES = new Set(['three', '@types/three', '@gelatin/three-bridge']);
const DEP_SECTIONS = ['dependencies', 'devDependencies', 'peerDependencies', 'optionalDependencies'];
const OVERRIDE_SECTIONS = ['overrides', 'resolutions'];

function detectJsonIndent(text) {
  const m = text.match(/^[ \t]+(?=")/m);
  return m ? m[0] : '  ';
}

function isBridgeOrThreeSpecifier(spec) {
  if (typeof spec !== 'string') return false;
  return (
    spec === 'three' ||
    spec.startsWith('three/') ||
    spec === '@types/three' ||
    spec === '@gelatin/three-bridge' ||
    spec.startsWith('@gelatin/three-bridge/')
  );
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

  for (const section of DEP_SECTIONS) {
    const map = pkg[section];
    if (!map || typeof map !== 'object') continue;
    for (const key of Object.keys(map)) {
      if (REMOVED_PACKAGES.has(key) || key.startsWith('@gelatin/three-bridge')) {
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
        REMOVED_PACKAGES.has(key) ||
        key.startsWith('three') ||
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
