// Deterministic schema builder & validator for `gelatin-migrate.ir.json` (Wave M2-A).
// Pure Node 22 ESM, zero external runtime dependencies.

export const MIGRATE_IR_SCHEMA_VERSION = '1.0.0';

export const WORK_ITEM_CATEGORIES = Object.freeze([
  'custom_lighting_model',
  'multi_sampler_domain_shader',
  'gpu_to_cpu_async_readback',
  'raw_webgl2_context',
  'custom_postfx_pass',
  'bespoke_tsl_node',
  'unclassified_tier3',
]);

export const WORK_ITEM_SCOPES = Object.freeze([
  'runtime',
  'test',
  'build',
]);

export const PASS_DAG_STATUSES = Object.freeze([
  'lifted_tier1',
  'lifted_tier2',
  'tier3_work_item',
  'collapsed',
  'passthrough',
]);

export const TODO_MARKER_PREFIX = 'TODO_GELATIN_MIGRATE';
export const BLOCKING_MARKER_RE = /^TODO_GELATIN_MIGRATE\(([A-Za-z0-9._-]+)\)$/;

const VALID_CATEGORY_SET = new Set(WORK_ITEM_CATEGORIES);
const VALID_SCOPE_SET = new Set(WORK_ITEM_SCOPES);
const VALID_PASS_STATUS_SET = new Set(PASS_DAG_STATUSES);

/** Infer whether a work item belongs to app `runtime`, `test` harness, or `build`/packaging scripts. */
export function inferWorkItemScope(files = [], id = '') {
  const cleanId = String(id ?? '');
  if (/^MIG-(?:BUILD-SCRIPT|PREBUILT-HTML)-/i.test(cleanId)) return 'build';
  const list = Array.isArray(files) ? files.map(normalizePosixPath).filter(Boolean) : [];
  if (list.length === 0) return 'runtime';
  const isTest = (f) => /(?:^|\/)(?:test|tests|__tests__|experiments)\//i.test(f) || /\.(?:test|spec)\.[cm]?[jt]sx?$/i.test(f);
  const isBuild = (f) =>
    /(?:^|\/)scripts\//i.test(f) ||
    /(?:^|\/)(?:standalone\.js|vite\.config\.[cm]?[jt]s|package\.json|index\.html)$/i.test(f);
  if (list.every(isTest)) return 'test';
  if (list.every(isBuild)) return 'build';
  return 'runtime';
}

function normalizePosixPath(p) {
  return String(p || '').replaceAll('\\', '/').replace(/^\.\//, '').trim();
}

function normalizeStringArray(arr, { sort = false, posixPaths = false } = {}) {
  if (!Array.isArray(arr)) return [];
  const seen = new Set();
  const out = [];
  for (const item of arr) {
    const val = posixPaths ? normalizePosixPath(item) : String(item ?? '').trim();
    if (!val || seen.has(val)) continue;
    seen.add(val);
    out.push(val);
  }
  if (sort) out.sort();
  return out;
}

/** Build the canonical Gate-0-blocking marker for a Tier-3 work item ID. */
export function formatBlockingMarker(id) {
  const clean = String(id ?? '').trim();
  if (!clean || !/^[A-Za-z0-9._-]+$/.test(clean)) {
    throw new RangeError(`Invalid work item id "${id}" (expected [A-Za-z0-9._-]+)`);
  }
  return `${TODO_MARKER_PREFIX}(${clean})`;
}

/** Normalize and build a single Tier-3 Migration Work Item. */
export function createWorkItem(input = {}) {
  const id = String(input.id ?? '').trim();
  const category = String(input.category ?? 'unclassified_tier3').trim();
  const files = normalizeStringArray(input.files, { sort: true, posixPaths: true });
  const legacyConstructs = normalizeStringArray(input.legacyConstructs);
  const extractedUniforms = Array.isArray(input.extractedUniforms)
    ? input.extractedUniforms.map((u) => {
        const entry = {
          name: String(u?.name ?? '').trim(),
          type: String(u?.type ?? '').trim(),
        };
        if (u && Object.prototype.hasOwnProperty.call(u, 'defaultValue')) {
          entry.defaultValue = u.defaultValue;
        }
        return entry;
      })
    : [];
  const targetGelatinApi = normalizeStringArray(input.targetGelatinApi);
  const invariants = normalizeStringArray(input.invariants);
  const blockingGate0Marker = input.blockingGate0Marker != null
    ? String(input.blockingGate0Marker).trim()
    : (id && /^[A-Za-z0-9._-]+$/.test(id) ? formatBlockingMarker(id) : '');

  const scope = input.scope != null && VALID_SCOPE_SET.has(String(input.scope).trim())
    ? String(input.scope).trim()
    : inferWorkItemScope(files, id);

  const item = {
    id,
    scope,
    category,
    files,
    legacyConstructs,
    extractedUniforms,
    targetGelatinApi,
    invariants,
    blockingGate0Marker,
    resolved: Boolean(input.resolved),
  };
  if (input.description != null && String(input.description).trim()) {
    item.description = String(input.description).trim();
  }
  return item;
}

/** Normalize and build a single Frame Pass DAG entry. */
export function createPassDagNode(input = {}) {
  const id = String(input.id ?? '').trim();
  const legacyPasses = Number.isInteger(input.legacyPasses) && input.legacyPasses >= 0
    ? input.legacyPasses
    : 0;
  const status = String(input.status ?? 'tier3_work_item').trim();
  return {
    id,
    legacyPasses,
    producers: normalizeStringArray(input.producers),
    consumers: normalizeStringArray(input.consumers),
    matchedSubsystem: input.matchedSubsystem != null ? String(input.matchedSubsystem).trim() : null,
    recommendedPrimitive: input.recommendedPrimitive != null ? String(input.recommendedPrimitive).trim() : null,
    status,
  };
}

/**
 * Validate a `gelatin-migrate.ir.json` object against schema v1.0.0.
 * Returns `{ valid: boolean, errors: string[] }`.
 */
export function validateMigrateIr(ir) {
  const errors = [];
  if (!ir || typeof ir !== 'object' || Array.isArray(ir)) {
    return { valid: false, errors: ['IR root must be a plain JSON object'] };
  }

  if (ir.schemaVersion !== MIGRATE_IR_SCHEMA_VERSION) {
    errors.push(`schemaVersion must be "${MIGRATE_IR_SCHEMA_VERSION}" (got ${JSON.stringify(ir.schemaVersion)})`);
  }
  if (typeof ir.sourceRepo !== 'string' || !ir.sourceRepo.trim()) {
    errors.push('sourceRepo must be a non-empty string');
  }

  // Summary checks
  if (!ir.summary || typeof ir.summary !== 'object' || Array.isArray(ir.summary)) {
    errors.push('summary must be an object');
  } else {
    for (const k of ['totalFiles', 'tier1AutoLoweredFiles', 'tier2ShaderPassLiftedFiles', 'tier3GuidedWorkItems']) {
      const v = ir.summary[k];
      if (!Number.isInteger(v) || v < 0) {
        errors.push(`summary.${k} must be a non-negative integer (got ${JSON.stringify(v)})`);
      }
    }
  }

  // Frame Pass DAG checks
  if (!Array.isArray(ir.framePassDag)) {
    errors.push('framePassDag must be an array');
  } else {
    const seenPassIds = new Set();
    for (let i = 0; i < ir.framePassDag.length; i++) {
      const p = ir.framePassDag[i];
      const pfx = `framePassDag[${i}]`;
      if (!p || typeof p !== 'object' || Array.isArray(p)) {
        errors.push(`${pfx} must be an object`);
        continue;
      }
      if (typeof p.id !== 'string' || !p.id.trim()) {
        errors.push(`${pfx}.id must be a non-empty string`);
      } else if (seenPassIds.has(p.id)) {
        errors.push(`${pfx}.id "${p.id}" is duplicated`);
      } else {
        seenPassIds.add(p.id);
      }
      if (!Number.isInteger(p.legacyPasses) || p.legacyPasses < 0) {
        errors.push(`${pfx}.legacyPasses must be a non-negative integer`);
      }
      if (!VALID_PASS_STATUS_SET.has(p.status)) {
        errors.push(`${pfx}.status "${p.status}" is not in [${PASS_DAG_STATUSES.join(', ')}]`);
      }
      if (p.producers !== undefined && (!Array.isArray(p.producers) || !p.producers.every((s) => typeof s === 'string'))) {
        errors.push(`${pfx}.producers must be an array of strings`);
      }
      if (p.consumers !== undefined && (!Array.isArray(p.consumers) || !p.consumers.every((s) => typeof s === 'string'))) {
        errors.push(`${pfx}.consumers must be an array of strings`);
      }
    }
  }

  // Work Items checks
  if (!Array.isArray(ir.workItems)) {
    errors.push('workItems must be an array');
  } else {
    const seenIds = new Set();
    for (let i = 0; i < ir.workItems.length; i++) {
      const w = ir.workItems[i];
      const pfx = `workItems[${i}]`;
      if (!w || typeof w !== 'object' || Array.isArray(w)) {
        errors.push(`${pfx} must be an object`);
        continue;
      }
      if (typeof w.id !== 'string' || !/^[A-Za-z0-9._-]+$/.test(w.id)) {
        errors.push(`${pfx}.id must match /^[A-Za-z0-9._-]+$/ (got ${JSON.stringify(w.id)})`);
      } else if (seenIds.has(w.id)) {
        errors.push(`${pfx}.id "${w.id}" is duplicated`);
      } else {
        seenIds.add(w.id);
      }
      if (w.scope !== undefined && !VALID_SCOPE_SET.has(w.scope)) {
        errors.push(`${pfx}.scope "${w.scope}" is not in [${WORK_ITEM_SCOPES.join(', ')}]`);
      }
      if (!VALID_CATEGORY_SET.has(w.category)) {
        errors.push(`${pfx}.category "${w.category}" is not in [${WORK_ITEM_CATEGORIES.join(', ')}]`);
      }
      if (!Array.isArray(w.files) || w.files.length === 0 || !w.files.every((f) => typeof f === 'string' && f.trim().length > 0)) {
        errors.push(`${pfx}.files must be a non-empty array of file paths`);
      }
      if (!Array.isArray(w.legacyConstructs) || !w.legacyConstructs.every((s) => typeof s === 'string')) {
        errors.push(`${pfx}.legacyConstructs must be an array of strings`);
      }
      if (!Array.isArray(w.extractedUniforms)) {
        errors.push(`${pfx}.extractedUniforms must be an array`);
      } else {
        for (let j = 0; j < w.extractedUniforms.length; j++) {
          const u = w.extractedUniforms[j];
          if (!u || typeof u !== 'object' || typeof u.name !== 'string' || !u.name.trim() || typeof u.type !== 'string' || !u.type.trim()) {
            errors.push(`${pfx}.extractedUniforms[${j}] must have non-empty string name and type`);
          }
        }
      }
      if (!Array.isArray(w.targetGelatinApi) || !w.targetGelatinApi.every((s) => typeof s === 'string' && s.trim().length > 0)) {
        errors.push(`${pfx}.targetGelatinApi must be an array of non-empty strings`);
      }
      if (!Array.isArray(w.invariants) || !w.invariants.every((s) => typeof s === 'string' && s.trim().length > 0)) {
        errors.push(`${pfx}.invariants must be an array of non-empty strings`);
      }
      const m = typeof w.blockingGate0Marker === 'string' ? BLOCKING_MARKER_RE.exec(w.blockingGate0Marker) : null;
      if (!m) {
        errors.push(`${pfx}.blockingGate0Marker must match TODO_GELATIN_MIGRATE(<id>) (got ${JSON.stringify(w.blockingGate0Marker)})`);
      } else if (w.id && m[1] !== w.id) {
        errors.push(`${pfx}.blockingGate0Marker ID "${m[1]}" does not match workItem.id "${w.id}"`);
      }
    }

    if (ir.summary && Number.isInteger(ir.summary.tier3GuidedWorkItems) && ir.summary.tier3GuidedWorkItems !== ir.workItems.length) {
      errors.push(`summary.tier3GuidedWorkItems (${ir.summary.tier3GuidedWorkItems}) must equal workItems.length (${ir.workItems.length})`);
    }
  }

  return { valid: errors.length === 0, errors };
}

/**
 * Deterministically build and validate a canonical `gelatin-migrate.ir.json` document.
 * Throws if validation fails.
 */
export function buildMigrateIr({
  sourceRepo,
  sourceCommit = null,
  summary = {},
  framePassDag = [],
  workItems = [],
  metadata = null,
} = {}) {
  const normalizedWorkItems = workItems.map(createWorkItem).sort((a, b) => a.id.localeCompare(b.id));
  const normalizedDag = framePassDag.map(createPassDagNode);
  const unresolvedWorkItems = normalizedWorkItems.filter((w) => !w.resolved).length;
  const runtimeWorkItems = normalizedWorkItems.filter((w) => w.scope === 'runtime').length;
  const testWorkItems = normalizedWorkItems.filter((w) => w.scope === 'test').length;
  const buildWorkItems = normalizedWorkItems.filter((w) => w.scope === 'build').length;

  const totalFiles = Number.isInteger(summary.totalFiles) ? summary.totalFiles : 0;
  const tier1AutoLoweredFiles = Number.isInteger(summary.tier1AutoLoweredFiles) ? summary.tier1AutoLoweredFiles : 0;
  const tier2ShaderPassLiftedFiles = Number.isInteger(summary.tier2ShaderPassLiftedFiles) ? summary.tier2ShaderPassLiftedFiles : 0;
  const tier3GuidedWorkItems = Number.isInteger(summary.tier3GuidedWorkItems)
    ? summary.tier3GuidedWorkItems
    : normalizedWorkItems.length;

  const ir = {
    schemaVersion: MIGRATE_IR_SCHEMA_VERSION,
    sourceRepo: String(sourceRepo ?? '').trim(),
    ...(sourceCommit ? { sourceCommit: String(sourceCommit).trim() } : {}),
    summary: {
      totalFiles,
      tier1AutoLoweredFiles,
      tier2ShaderPassLiftedFiles,
      tier3GuidedWorkItems,
      unresolvedWorkItems,
      runtimeWorkItems,
      testWorkItems,
      buildWorkItems,
    },
    framePassDag: normalizedDag,
    workItems: normalizedWorkItems,
    ...(metadata && typeof metadata === 'object' ? { metadata } : {}),
  };

  const check = validateMigrateIr(ir);
  if (!check.valid) {
    throw new Error(`Invalid gelatin-migrate.ir.json:\n  - ${check.errors.join('\n  - ')}`);
  }
  return ir;
}

/** Canonical deterministic JSON serialization with trailing newline. */
export function serializeMigrateIr(ir) {
  const check = validateMigrateIr(ir);
  if (!check.valid) {
    throw new Error(`Cannot serialize invalid gelatin-migrate.ir.json:\n  - ${check.errors.join('\n  - ')}`);
  }
  return `${JSON.stringify(ir, null, 2)}\n`;
}

/** Parse and validate JSON text into `{ ir, valid, errors }`. */
export function parseAndValidateMigrateIr(jsonText) {
  try {
    const ir = JSON.parse(String(jsonText));
    const check = validateMigrateIr(ir);
    return { ir, valid: check.valid, errors: check.errors };
  } catch (err) {
    return { ir: null, valid: false, errors: [`JSON parse error: ${err?.message || String(err)}`] };
  }
}
