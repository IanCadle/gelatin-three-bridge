// @gelatin/three-bridge/migrate — Deterministic Verified Solver Contract (`--solve-plan`)
// Generates a machine-checkable per-task verification contract for every remaining Tier-3 work item
// so an agentic or human solver can resolve the minimal domain core with zero regressions.

import fs from 'node:fs';
import path from 'node:path';
import { lintNativePurity } from './purity-linter.mjs';

export const SOLVER_PLAN_SCHEMA_VERSION = '1.0.0';

const PRIORITY_BY_CATEGORY = Object.freeze({
  custom_lighting_model: 1,
  multi_sampler_domain_shader: 1,
  gpu_to_cpu_async_readback: 2,
  custom_postfx_pass: 2,
  raw_webgl2_context: 2,
  bespoke_tsl_node: 3,
  unclassified_tier3: 4,
});

function defaultBehavioralChecksForItem(item) {
  const scope = item.scope ?? 'runtime';
  if (scope !== 'runtime') {
    return { required: false, checks: [] };
  }
  const checks = ['panelNonBlank', 'zeroErrors'];
  if (item.category === 'custom_postfx_pass' || item.category === 'multi_sampler_domain_shader' || item.category === 'raw_webgl2_context') {
    checks.push('actionChangedPixels');
  }
  if ((item.files ?? []).some((f) => /export|sprite|capture|impostor/i.test(f))) {
    checks.push('exportsValid');
  }
  return { required: true, checks };
}

function defaultVisualOracleForItem(item) {
  const scope = item.scope ?? 'runtime';
  if (scope !== 'runtime') {
    return { required: false, oracle: null };
  }
  return {
    required: true,
    oracle: 'native-cinema',
    edgeGradientSsimMin: 0.97,
    silhouetteIoUMin: 0.985,
    zeroBlackBlocks: true,
    zeroClippedBlocks: true,
  };
}

function inferRequiredTests(item, pkgScripts = null) {
  const cmds = [];
  if (pkgScripts?.build) cmds.push('npm run build');
  if (pkgScripts?.test) cmds.push('npm test');
  if (cmds.length === 0) cmds.push('npm test');
  for (const f of item.files ?? []) {
    if (/(?:^|\/)(?:test|tests)\//.test(f) && /\.[cm]?js$/.test(f)) {
      cmds.push(`node --test ${f}`);
    }
  }
  return [...new Set(cmds)];
}

/**
 * Build a deterministic, machine-checkable `--solve-plan` verification contract
 * from a `gelatin-migrate.ir.json` document (or `migrateThreeRepo()` result).
 */
export function buildSolverPlan(irOrResult, { pkgScripts = null } = {}) {
  const ir = irOrResult?.ir ?? irOrResult;
  const workItems = (ir?.workItems ?? []).filter((w) => !w.resolved);

  const tasks = workItems
    .map((w) => {
      const scope = w.scope ?? 'runtime';
      const scopeBoost = scope === 'runtime' ? 0 : scope === 'build' ? 10 : 20;
      const priority = (PRIORITY_BY_CATEGORY[w.category] ?? 5) + scopeBoost;
      return {
        id: w.id,
        scope,
        category: w.category,
        priority,
        targetFiles: [...(w.files ?? [])],
        blockingMarker: w.blockingGate0Marker,
        legacyConstructs: [...(w.legacyConstructs ?? [])],
        recommendedApis: [...(w.targetGelatinApi ?? [])],
        invariants: [...(w.invariants ?? [])],
        ...(w.description ? { description: w.description } : {}),
        verification: {
          gate0Purity: {
            required: true,
            checkContracts: true,
            checkScripts: true,
            zeroTodoMarkersIn: [...(w.files ?? [])],
          },
          requiredTests: inferRequiredTests(w, pkgScripts),
          behavioralJourney: defaultBehavioralChecksForItem(w),
          visualOracle: defaultVisualOracleForItem(w),
        },
      };
    })
    .sort((a, b) => a.priority - b.priority || a.id.localeCompare(b.id));

  const runtimeTasks = tasks.filter((t) => t.scope === 'runtime').length;
  const testTasks = tasks.filter((t) => t.scope === 'test').length;
  const buildTasks = tasks.filter((t) => t.scope === 'build').length;

  return {
    schemaVersion: SOLVER_PLAN_SCHEMA_VERSION,
    sourceRepo: ir?.sourceRepo ?? 'unknown',
    summary: {
      totalTasks: tasks.length,
      runtimeTasks,
      testTasks,
      buildTasks,
    },
    tasks,
  };
}

/**
 * Validate a solver plan document structurally.
 */
export function validateSolverPlan(plan) {
  const errors = [];
  if (!plan || typeof plan !== 'object') return { valid: false, errors: ['Solver plan must be an object'] };
  if (plan.schemaVersion !== SOLVER_PLAN_SCHEMA_VERSION) {
    errors.push(`schemaVersion must be "${SOLVER_PLAN_SCHEMA_VERSION}"`);
  }
  if (!Array.isArray(plan.tasks)) {
    errors.push('tasks must be an array');
  } else {
    for (let i = 0; i < plan.tasks.length; i++) {
      const t = plan.tasks[i];
      if (!t?.id) errors.push(`tasks[${i}].id missing`);
      if (!Array.isArray(t?.targetFiles) || t.targetFiles.length === 0) errors.push(`tasks[${i}].targetFiles must be non-empty`);
      if (!t?.verification?.gate0Purity?.required) errors.push(`tasks[${i}].verification.gate0Purity.required must be true`);
      if (!Array.isArray(t?.verification?.requiredTests) || t.verification.requiredTests.length === 0) {
        errors.push(`tasks[${i}].verification.requiredTests must be non-empty`);
      }
    }
  }
  return { valid: errors.length === 0, errors };
}

/**
 * Machine-check whether a single solver task contract has been honestly satisfied in `repoDir`:
 *  - All target files exist and contain ZERO occurrences of `task.blockingMarker`
 *  - Gate 0 `lintNativePurity` (incl. cross-module contract check + embedded script check) passes on `repoDir`
 *  - Optional behavioral journey report & visual oracle report pass when required by the contract
 */
export async function verifySolverTaskContract(task, repoDir, {
  behavioralReport = null,
  visualReport = null,
  checkRepoPurity = true,
} = {}) {
  const absRepo = path.resolve(repoDir);
  const checks = {};
  const failures = [];

  // 1. Blocking marker removed from all target files
  let markerCleared = true;
  for (const rel of task.targetFiles ?? []) {
    const full = path.join(absRepo, rel);
    if (!fs.existsSync(full)) {
      markerCleared = false;
      failures.push(`Target file missing: ${rel}`);
      continue;
    }
    const text = fs.readFileSync(full, 'utf8');
    if (task.blockingMarker && text.includes(task.blockingMarker)) {
      markerCleared = false;
      failures.push(`Blocking marker ${task.blockingMarker} still present in ${rel}`);
    }
  }
  checks.blockingMarkerRemoved = markerCleared;

  // 2. Gate 0 purity + cross-module contract + embedded script check
  let purityReport = null;
  if (checkRepoPurity) {
    purityReport = await lintNativePurity(absRepo, {
      checkIr: false,
      checkContracts: task.verification?.gate0Purity?.checkContracts !== false,
      checkScripts: task.verification?.gate0Purity?.checkScripts !== false,
    });
    const relevantViolations = purityReport.violations.filter((v) =>
      (task.targetFiles ?? []).includes(v.file) || v.rule.startsWith('contract-') || v.rule.startsWith('embedded-'),
    );
    checks.gate0Purity = relevantViolations.length === 0 && purityReport.pass;
    if (!checks.gate0Purity) {
      failures.push(`Gate 0 purity failed (${purityReport.violations.length} violation(s))`);
    }
  }

  // 3. Behavioral journey verification (when required & supplied, or hard-fail if missing when strictly enforced)
  if (task.verification?.behavioralJourney?.required) {
    if (behavioralReport) {
      checks.behavioralJourney = Boolean(behavioralReport.pass);
      if (!behavioralReport.pass) failures.push('Behavioral UI journey gate failed');
    } else {
      checks.behavioralJourney = false;
      failures.push('Required behavioralJourney report not supplied');
    }
  }

  // 4. Visual oracle verification (when required & supplied)
  if (task.verification?.visualOracle?.required) {
    if (visualReport) {
      checks.visualOracle = Boolean(visualReport.pass);
      if (!visualReport.pass) failures.push('Visual oracle gate failed');
    } else {
      checks.visualOracle = false;
      failures.push('Required visualOracle report not supplied');
    }
  }

  return {
    taskId: task.id,
    pass: failures.length === 0 && Object.values(checks).every(Boolean),
    checks,
    failures,
    purityReport,
  };
}

/** Human-readable CLI formatter for `--solve-plan`. */
export function formatSolverPlan(plan) {
  const lines = [];
  lines.push(`--- Verified Solver Plan (--solve-plan): ${plan.sourceRepo} ---`);
  lines.push(` Tasks: ${plan.summary.totalTasks} total (runtime=${plan.summary.runtimeTasks}, build=${plan.summary.buildTasks}, test=${plan.summary.testTasks})`);
  for (const t of plan.tasks) {
    lines.push(`  [P${t.priority}|${t.scope}] ${t.id} (${t.category}) -> ${t.targetFiles.join(', ')}`);
    lines.push(`       APIs: ${t.recommendedApis.join(', ')}`);
    lines.push(`       Verify: Gate0(contracts+scripts), Tests(${t.verification.requiredTests.join('; ')})${t.verification.behavioralJourney.required ? `, Behavioral(${t.verification.behavioralJourney.checks.join(',')})` : ''}${t.verification.visualOracle.required ? `, Visual(${t.verification.visualOracle.oracle})` : ''}`);
  }
  return lines.join('\n');
}
