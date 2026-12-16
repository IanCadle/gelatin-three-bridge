// Wave 1 Lane 1C — Strict Release Verifier Gate & CI workflow tests (Astra #3, 45.04-45.08)
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  evaluateReleaseVerdict,
  parseCliArgs,
} from '../cli/gelatin-verify-convert.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function makePassingDropInGates() {
  return {
    gate1: { pass: true },
    gate2: { pass: true },
    gate3: { pass: true },
    gate4: { skipped: false, pass: true },
    gate5: { skipped: false, pass: true },
  };
}

function makePassingMigrateGates() {
  return {
    gate0: { pass: true },
    gate1: { pass: true },
    gateB: { pass: true },
    gate2: { pass: true },
    gate3: { pass: true },
    gate4: { skipped: false, pass: true },
    gate5: { skipped: false, pass: true },
  };
}

test('(a) absent or skipped Gate 4 (interaction) yields PARTIAL and fails strict mode (exitCode 1)', () => {
  const absent = makePassingDropInGates();
  delete absent.gate4;
  const resAbsent = evaluateReleaseVerdict(absent, { verifyMode: 'drop-in' });
  assert.equal(resAbsent.verdict, 'PARTIAL');
  assert.equal(resAbsent.pass, false);
  assert.equal(resAbsent.strict, true);
  assert.equal(resAbsent.allowPartial, false);
  assert.deepEqual(resAbsent.skippedGates, ['interaction']);
  assert.deepEqual(resAbsent.failedGates, []);
  assert.equal(resAbsent.exitCode, 1);

  const skipped = { ...makePassingDropInGates(), gate4: { skipped: true, pass: null } };
  const resSkipped = evaluateReleaseVerdict(skipped, { verifyMode: 'drop-in' });
  assert.equal(resSkipped.verdict, 'PARTIAL');
  assert.equal(resSkipped.pass, false);
  assert.deepEqual(resSkipped.skippedGates, ['interaction']);
  assert.equal(resSkipped.exitCode, 1);
});

test('(b) explicit Gate 5 (timing) skip yields PARTIAL and fails strict mode (exitCode 1)', () => {
  const skippedTiming = { ...makePassingDropInGates(), gate5: { skipped: true, pass: null } };
  const res = evaluateReleaseVerdict(skippedTiming, { verifyMode: 'drop-in' });
  assert.equal(res.verdict, 'PARTIAL');
  assert.equal(res.pass, false);
  assert.equal(res.strict, true);
  assert.deepEqual(res.skippedGates, ['timing']);
  assert.deepEqual(res.failedGates, []);
  assert.equal(res.exitCode, 1);

  // Both interaction & timing skipped
  const bothSkipped = {
    ...makePassingDropInGates(),
    gate4: { skipped: true, pass: null },
    gate5: { skipped: true, pass: null },
  };
  const resBoth = evaluateReleaseVerdict(bothSkipped, { verifyMode: 'drop-in' });
  assert.equal(resBoth.verdict, 'PARTIAL');
  assert.deepEqual(resBoth.skippedGates, ['interaction', 'timing']);
  assert.equal(resBoth.exitCode, 1);
});

test('(c) explicit --allow-partial exits 0 on PARTIAL verdict without ever claiming PASS', () => {
  const skippedInteraction = { ...makePassingDropInGates(), gate4: { skipped: true, pass: null } };
  const res = evaluateReleaseVerdict(skippedInteraction, { verifyMode: 'drop-in', allowPartial: true });
  assert.equal(res.verdict, 'PARTIAL', 'verdict must remain PARTIAL, never PASS');
  assert.equal(res.pass, false);
  assert.equal(res.strict, false);
  assert.equal(res.allowPartial, true);
  assert.deepEqual(res.skippedGates, ['interaction']);
  assert.equal(res.exitCode, 0);

  // Verify CLI flag parsing defaults to strict (allowPartial: false) and parses --allow-partial
  const strictCli = parseCliArgs(['--ref-url', 'http://127.0.0.1:1', '--cand-url', 'http://127.0.0.1:2', '--skip-gate4']);
  assert.equal(strictCli.skipGate4, true);
  assert.equal(strictCli.allowPartial, false);

  const devCli = parseCliArgs([
    '--ref-url', 'http://127.0.0.1:1',
    '--cand-url', 'http://127.0.0.1:2',
    '--skip-gate4',
    '--skip-gate5',
    '--allow-partial',
  ]);
  assert.equal(devCli.skipGate4, true);
  assert.equal(devCli.skipGate5, true);
  assert.equal(devCli.allowPartial, true);
});

test('(d) all required gates run and pass yields PASS (exitCode 0) in drop-in and migrate modes', () => {
  const dropIn = evaluateReleaseVerdict(makePassingDropInGates(), { verifyMode: 'drop-in' });
  assert.equal(dropIn.verdict, 'PASS');
  assert.equal(dropIn.pass, true);
  assert.equal(dropIn.strict, true);
  assert.deepEqual(dropIn.skippedGates, []);
  assert.deepEqual(dropIn.failedGates, []);
  assert.equal(dropIn.exitCode, 0);

  const migrate = evaluateReleaseVerdict(makePassingMigrateGates(), { verifyMode: 'migrate' });
  assert.equal(migrate.verdict, 'PASS');
  assert.equal(migrate.pass, true);
  assert.equal(migrate.strict, true);
  assert.deepEqual(migrate.skippedGates, []);
  assert.deepEqual(migrate.failedGates, []);
  assert.equal(migrate.exitCode, 0);
});

test('(e) any executed gate failure yields FAIL and exitCode 1 even when --allow-partial is set', () => {
  const failedVisual = {
    ...makePassingDropInGates(),
    gate3: { pass: false },
    gate4: { skipped: true, pass: null },
  };
  const resVisual = evaluateReleaseVerdict(failedVisual, { verifyMode: 'drop-in', allowPartial: true });
  assert.equal(resVisual.verdict, 'FAIL');
  assert.equal(resVisual.pass, false);
  assert.deepEqual(resVisual.failedGates, ['gate3']);
  assert.deepEqual(resVisual.skippedGates, ['interaction']);
  assert.equal(resVisual.exitCode, 1);

  // Skipped Gate 5 whose executed bundle-hygiene sub-check explicitly failed (pass: false)
  const failedSubcheck = {
    ...makePassingMigrateGates(),
    gate5: { skipped: true, pass: false, bundleMaintainability: { pass: false } },
  };
  const resSub = evaluateReleaseVerdict(failedSubcheck, { verifyMode: 'migrate', allowPartial: true });
  assert.equal(resSub.verdict, 'FAIL');
  assert.deepEqual(resSub.failedGates, ['timing']);
  assert.deepEqual(resSub.skippedGates, ['timing']);
  assert.equal(resSub.exitCode, 1);

  // Missing mandatory Gate 0 in migrate mode is a hard FAIL
  const missingGate0 = makePassingMigrateGates();
  delete missingGate0.gate0;
  const resMissing = evaluateReleaseVerdict(missingGate0, { verifyMode: 'migrate', allowPartial: true });
  assert.equal(resMissing.verdict, 'FAIL');
  assert.deepEqual(resMissing.failedGates, ['gate0']);
  assert.equal(resMissing.exitCode, 1);
});

test('GitHub Actions CI workflow exists with ubuntu + windows Node 22 matrix and read-only permissions', () => {
  const ciPath = path.join(REPO_ROOT, '.github', 'workflows', 'ci.yml');
  assert.ok(fs.existsSync(ciPath), '.github/workflows/ci.yml must exist');
  const yml = fs.readFileSync(ciPath, 'utf8');
  assert.match(yml, /ubuntu-latest/);
  assert.match(yml, /windows-latest/);
  assert.match(yml, /node-version:\s*22/);
  assert.match(yml, /contents:\s*read/);
  assert.match(yml, /node --test/);
});
