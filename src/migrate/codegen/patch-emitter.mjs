// @gelatin/three-bridge/migrate — Span-Preserving Surgical Source Patcher & ESM Import Manager
// Applies sorted non-overlapping [start, end, replacement] edits while preserving comments,
// blank lines, indentation, and formatting, plus AST-based deduplicated ESM import rewrites.

export class PatchOverlapError extends Error {
  constructor(a, b) {
    super(
      `Overlapping source patches: [${a.start}, ${a.end}] (${a.label ?? 'edit'}) overlaps [${b.start}, ${b.end}] (${b.label ?? 'edit'})`,
    );
    this.name = 'PatchOverlapError';
    this.first = a;
    this.second = b;
  }
}

/**
 * Detects file style conventions (EOL, quote character, semicolons, indentation).
 */
export function detectSourceStyle(source) {
  const eol = /\r\n/.test(source) ? '\r\n' : '\n';
  let singleQuotes = 0;
  let doubleQuotes = 0;
  let withSemi = 0;
  let withoutSemi = 0;

  for (const m of source.matchAll(/^\s*import\b[^\r\n]*from\s*(['"])[^'"]+\1(\s*;)?/gm)) {
    if (m[1] === "'") singleQuotes++;
    else doubleQuotes++;
    if (m[2]) withSemi++;
    else withoutSemi++;
  }

  let indent = '  ';
  const indentMatch = source.match(/^(?:\t| {2,4})(?=\S)/m);
  if (indentMatch) indent = indentMatch[0];

  return {
    eol,
    quote: doubleQuotes > singleQuotes ? '"' : "'",
    semi: withoutSemi > withSemi ? '' : ';',
    indent,
  };
}

/**
 * Expands a statement span `[start, end]` to cover its full line (leading horizontal space +
 * single trailing newline) ONLY when the statement owns the entire line.
 */
export function expandToFullLine(source, start, end) {
  let s = start;
  while (s > 0 && (source[s - 1] === ' ' || source[s - 1] === '\t')) s--;
  const startsLine = s === 0 || source[s - 1] === '\n';

  let e = end;
  while (e < source.length && (source[e] === ' ' || source[e] === '\t')) e++;
  let endsLine = false;
  if (e < source.length && source[e] === '\r' && source[e + 1] === '\n') {
    e += 2;
    endsLine = true;
  } else if (e < source.length && source[e] === '\n') {
    e += 1;
    endsLine = true;
  } else if (e === source.length) {
    endsLine = true;
  }

  if (startsLine && endsLine) return { start: s, end: e };
  return { start, end };
}

/**
 * Applies a list of `{ start, end, replacement, label? }` text edits onto `source`.
 * Validates bounds and rejects overlapping edits rather than silently corrupting code.
 */
export function applyTextPatches(source, edits) {
  if (!Array.isArray(edits) || edits.length === 0) return source;
  const len = source.length;

  const normalized = edits.map((e, seq) => {
    const start = e.start;
    const end = e.end;
    const replacement = String(e.replacement ?? '');
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start || end > len) {
      throw new RangeError(
        `Invalid patch span [${start}, ${end}] for source of length ${len} (${e.label ?? 'edit'})`,
      );
    }
    return { start, end, replacement, label: e.label ?? null, seq };
  });

  // Sort ascending by start, then end, then original registration order
  normalized.sort((a, b) => a.start - b.start || a.end - b.end || a.seq - b.seq);

  // Strict overlap validation
  for (let i = 1; i < normalized.length; i++) {
    const prev = normalized[i - 1];
    const curr = normalized[i];
    if (curr.start < prev.end) {
      throw new PatchOverlapError(prev, curr);
    }
  }

  // Splice left-to-right in O(N)
  const parts = [];
  let cursor = 0;
  for (const edit of normalized) {
    if (edit.start > cursor) parts.push(source.slice(cursor, edit.start));
    parts.push(edit.replacement);
    cursor = edit.end;
  }
  if (cursor < len) parts.push(source.slice(cursor));
  return parts.join('');
}

/**
 * Ergonomic builder for collecting span-preserving surgical edits on a single source file.
 */
export class PatchSet {
  constructor(source) {
    this.source = String(source);
    this.edits = [];
  }

  replace(start, end, replacement, label = null) {
    this.edits.push({ start, end, replacement: String(replacement), label });
    return this;
  }

  insert(pos, text, label = null) {
    this.edits.push({ start: pos, end: pos, replacement: String(text), label });
    return this;
  }

  remove(start, end, label = null) {
    this.edits.push({ start, end, replacement: '', label });
    return this;
  }

  removeLine(start, end, label = null) {
    const span = expandToFullLine(this.source, start, end);
    this.edits.push({ start: span.start, end: span.end, replacement: '', label });
    return this;
  }

  addAll(edits) {
    for (const e of edits) this.edits.push(e);
    return this;
  }

  get size() {
    return this.edits.length;
  }

  apply() {
    return applyTextPatches(this.source, this.edits);
  }
}

function matchesModuleRule(specifier, rules) {
  for (const rule of rules ?? []) {
    if (typeof rule === 'string' && specifier === rule) return true;
    if (rule instanceof RegExp && rule.test(specifier)) return true;
    if (typeof rule === 'function' && rule(specifier)) return true;
  }
  return false;
}

function normalizeNamedSpec(item) {
  if (typeof item === 'string') return { name: item, alias: null };
  return { name: item.name, alias: item.alias && item.alias !== item.name ? item.alias : null };
}

function formatNamedSpec(spec) {
  return spec.alias ? `${spec.name} as ${spec.alias}` : spec.name;
}

function formatImportLine(entry, style) {
  const q = style.quote;
  const semi = style.semi;
  const typeKw = entry.isTypeOnly ? 'type ' : '';

  if (entry.namespace) {
    return `import ${typeKw}* as ${entry.namespace} from ${q}${entry.from}${q}${semi}`;
  }

  const parts = [];
  if (entry.defaultImport) parts.push(entry.defaultImport);
  if (entry.named.length > 0) {
    const sorted = [...entry.named].sort((a, b) => a.name.localeCompare(b.name) || (a.alias ?? '').localeCompare(b.alias ?? ''));
    parts.push(`{ ${sorted.map(formatNamedSpec).join(', ')} }`);
  }

  if (parts.length === 0) {
    return `import ${q}${entry.from}${q}${semi}`;
  }
  return `import ${typeKw}${parts.join(', ')} from ${q}${entry.from}${q}${semi}`;
}

/**
 * Computes insertion offset after any leading shebang, header comments, and `"use strict"` directive.
 */
function computeTopInsertOffset(source, sourceFile, ts) {
  let pos = 0;
  // Shebang
  if (source.startsWith('#!')) {
    const nl = source.indexOf('\n');
    pos = nl >= 0 ? nl + 1 : source.length;
  }
  // Skip leading directive prologue (`'use strict';`)
  for (const stmt of sourceFile.statements) {
    if (
      ts.isExpressionStatement(stmt) &&
      ts.isStringLiteral(stmt.expression) &&
      stmt.expression.text === 'use strict'
    ) {
      const span = expandToFullLine(source, stmt.getStart(sourceFile), stmt.getEnd());
      pos = Math.max(pos, span.end);
      continue;
    }
    // Preserve leading header comments above the first statement
    const stmtStart = stmt.getStart(sourceFile);
    const leadingText = source.slice(pos, stmtStart);
    const commentMatches = [...leadingText.matchAll(/(?:\/\/[^\n]*(?:\r?\n|$)|\/\*[\s\S]*?\*\/[ \t]*(?:\r?\n|$))/g)];
    if (commentMatches.length > 0) {
      const last = commentMatches[commentMatches.length - 1];
      pos = pos + last.index + last[0].length;
    }
    break;
  }
  return pos;
}

/**
 * Plans AST-accurate, deduplicated ESM import removals, merges, and insertions.
 */
export function planImportEdits(sourceFile, ts, opts = {}) {
  const source = sourceFile.getFullText();
  const style = opts.style ?? detectSourceStyle(source);
  const removeModules = opts.removeModules ?? [];
  const rawAdds = opts.addImports ?? [];

  // 1. Consolidate & deduplicate requested additions by `(from, isTypeOnly, namespace)`
  const mergedAdds = new Map();
  for (const req of rawAdds) {
    const isTypeOnly = Boolean(req.isTypeOnly);
    const key = `${req.from}\0${isTypeOnly ? 'type' : 'val'}\0${req.namespace ?? ''}`;
    if (!mergedAdds.has(key)) {
      mergedAdds.set(key, {
        from: req.from,
        isTypeOnly,
        defaultImport: req.defaultImport ?? null,
        namespace: req.namespace ?? null,
        named: new Map(), // "name->alias" -> { name, alias }
      });
    }
    const bucket = mergedAdds.get(key);
    if (req.defaultImport && !bucket.defaultImport) bucket.defaultImport = req.defaultImport;
    for (const item of req.named ?? []) {
      const spec = normalizeNamedSpec(item);
      bucket.named.set(`${spec.name}\0${spec.alias ?? ''}`, spec);
    }
  }

  // 2. Scan top-level ImportDeclarations in AST
  const existingImports = [];
  for (const stmt of sourceFile.statements) {
    if (ts.isImportDeclaration(stmt) && ts.isStringLiteral(stmt.moduleSpecifier)) {
      const spec = stmt.moduleSpecifier.text;
      const start = stmt.getStart(sourceFile);
      const end = stmt.getEnd();
      const remove = matchesModuleRule(spec, removeModules);
      existingImports.push({ stmt, spec, start, end, remove });
    }
  }

  const edits = [];
  let removedCount = 0;
  let mergedCount = 0;
  const handledAddKeys = new Set();

  // Track where to insert brand-new imports:
  // prefer replacing at the first removed import line, else right after the last existing import, else top of file.
  let firstRemovedStart = null;
  let lastKeptEnd = null;

  for (const imp of existingImports) {
    if (imp.remove) {
      const lineSpan = expandToFullLine(source, imp.start, imp.end);
      if (firstRemovedStart === null) firstRemovedStart = lineSpan.start;
      edits.push({ start: lineSpan.start, end: lineSpan.end, replacement: '', label: `remove-import:${imp.spec}` });
      removedCount++;
      continue;
    }

    const keptLineSpan = expandToFullLine(source, imp.start, imp.end);
    lastKeptEnd = keptLineSpan.end;

    // Check if an added named import can merge into this kept import declaration
    const clause = imp.stmt.importClause;
    if (clause && !clause.namedBindings?.name) {
      const isTypeOnly = Boolean(clause.isTypeOnly);
      const key = `${imp.spec}\0${isTypeOnly ? 'type' : 'val'}\0`;
      const addBucket = mergedAdds.get(key);
      if (addBucket && !addBucket.namespace) {
        const existingNamed = new Map();
        const defaultName = clause.name?.text ?? addBucket.defaultImport ?? null;
        if (clause.namedBindings && ts.isNamedImports(clause.namedBindings)) {
          for (const el of clause.namedBindings.elements) {
            const name = el.propertyName ? el.propertyName.text : el.name.text;
            const alias = el.propertyName ? el.name.text : null;
            existingNamed.set(`${name}\0${alias ?? ''}`, { name, alias });
          }
        }
        let changed = defaultName !== (clause.name?.text ?? null);
        for (const [k, spec] of addBucket.named.entries()) {
          if (!existingNamed.has(k)) {
            existingNamed.set(k, spec);
            changed = true;
          }
        }
        handledAddKeys.add(key);
        if (changed) {
          const line = formatImportLine(
            {
              from: imp.spec,
              isTypeOnly,
              defaultImport: defaultName,
              namespace: null,
              named: [...existingNamed.values()],
            },
            style,
          );
          edits.push({ start: imp.start, end: imp.end, replacement: line, label: `merge-import:${imp.spec}` });
          mergedCount++;
        }
      }
    }
  }

  // 3. Emit remaining brand-new imports in deterministic sorted order
  const newLines = [];
  const remainingAdds = [...mergedAdds.entries()]
    .filter(([k]) => !handledAddKeys.has(k))
    .sort(([, a], [, b]) => a.from.localeCompare(b.from) || Number(a.isTypeOnly) - Number(b.isTypeOnly));

  for (const [, bucket] of remainingAdds) {
    newLines.push(
      formatImportLine(
        {
          from: bucket.from,
          isTypeOnly: bucket.isTypeOnly,
          defaultImport: bucket.defaultImport,
          namespace: bucket.namespace,
          named: [...bucket.named.values()],
        },
        style,
      ),
    );
  }

  if (newLines.length > 0) {
    const insertBlock = `${newLines.join(style.eol)}${style.eol}`;
    const insertPos =
      firstRemovedStart !== null
        ? firstRemovedStart
        : lastKeptEnd !== null
          ? lastKeptEnd
          : computeTopInsertOffset(source, sourceFile, ts);
    edits.push({ start: insertPos, end: insertPos, replacement: insertBlock, label: 'insert-imports' });
  }

  return {
    edits,
    addedCount: newLines.length,
    removedCount,
    mergedCount,
  };
}

/**
 * Convenience helper: parses `source` and applies import removals/merges/insertions directly.
 */
export function rewriteFileImports(source, ts, opts = {}) {
  const sf = ts.createSourceFile(opts.fileName ?? 'file.ts', source, ts.ScriptTarget.ES2022, true);
  const plan = planImportEdits(sf, ts, opts);
  const text = applyTextPatches(source, plan.edits);
  return { text, ...plan };
}
