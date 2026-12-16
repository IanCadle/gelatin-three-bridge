import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';

import {
  MIGRATE_IR_SCHEMA_VERSION,
  formatBlockingMarker,
  createWorkItem,
  createPassDagNode,
  buildMigrateIr,
  validateMigrateIr,
  serializeMigrateIr,
  parseAndValidateMigrateIr,
} from '../../src/migrate/ir/schema.mjs';
import {
  isForbiddenModuleSpecifier,
  lintSourceTextAsync,
  lintDependencies,
  lintDistBundles,
  lintEmbeddedScripts,
  lintCrossModuleContractsAsync,
  measureDirBrotliBytes,
  lintNativePurity,
} from '../../src/migrate/ir/purity-linter.mjs';
import {
  DEFAULT_NATIVE_CINEMA_THRESHOLDS,
  computeEdgeGradientSsim,
  computeSilhouetteIoU,
  computeQuadrantRadiometry,
  evaluateNativeCinemaOracle,
  evaluateVisualParity,
  evaluateAuditGate,
} from '../../cli/verify-metrics.mjs';
import {
  buildGate1ProvenanceScript,
  evaluateGate0NativePurity,
  evaluateGateBNativeTelemetry,
  evaluateGate5BundleMaintainability,
} from '../../cli/gelatin-verify-convert.mjs';

function makeTempRepo(files = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-purity-test-'));
  for (const [rel, content] of Object.entries(files)) {
    const full = path.join(dir, rel);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, typeof content === 'string' ? content : JSON.stringify(content, null, 2), 'utf8');
  }
  return dir;
}

function makeSceneImage(width, height, {
  bg = [24, 34, 52, 255],
  shiftX = 0,
  shiftY = 0,
  flipY = false,
  gamma = 1.0,
  gain = 1.0,
  chromaTint = [1, 1, 1],
  fullBleed = false,
  blackBox = null,
  clippedBox = null,
} = {}) {
  const rgba = new Uint8Array(width * height * 4);
  const clamp8 = (v) => Math.max(0, Math.min(255, Math.round(v)));
  const tone = (v, cIdx) => clamp8(Math.pow(Math.max(0, Math.min(1, (v / 255) * gain * chromaTint[cIdx])), gamma) * 255);

  for (let y = 0; y < height; y++) {
    const sy = flipY ? (height - 1 - y) : y;
    for (let x = 0; x < width; x++) {
      let r = bg[0], g = bg[1], b = bg[2], a = bg[3];
      if (fullBleed) {
        // Sky-to-ocean gradient with horizon and geometric structures
        if (sy < height * 0.45) {
          const t = sy / (height * 0.45);
          r = 65 + t * 90 + Math.sin(x * 0.09) * 14;
          g = 105 + t * 80 + Math.cos(x * 0.07) * 10;
          b = 170 + t * 55;
        } else {
          const t = (sy - height * 0.45) / (height * 0.55);
          r = 22 + t * 28 + Math.sin((x + sy) * 0.14) * 10;
          g = 68 + t * 44 + Math.cos((x - sy) * 0.11) * 12;
          b = 112 + t * 65;
        }
      }
      // Geometric foreground shape: shaded sphere + rectangular monolith
      const cx = width * 0.36 + shiftX;
      const cy = height * 0.52 + shiftY;
      const rad = Math.min(width, height) * 0.22;
      const dx = x - cx, dy = sy - cy;
      const d2 = dx * dx + dy * dy;
      if (d2 <= rad * rad) {
        const nz = Math.sqrt(Math.max(0, rad * rad - d2)) / rad;
        const nx = dx / rad, ny = dy / rad;
        const ndl = Math.max(0.15, nx * 0.45 - ny * 0.55 + nz * 0.7);
        r = 215 * ndl; g = 145 * ndl; b = 85 * ndl; a = 255;
      }
      const bx0 = Math.round(width * 0.62) + shiftX;
      const bx1 = Math.round(width * 0.82) + shiftX;
      const by0 = Math.round(height * 0.28) + shiftY;
      const by1 = Math.round(height * 0.76) + shiftY;
      if (x >= bx0 && x < bx1 && sy >= by0 && sy < by1) {
        const shade = 0.55 + 0.45 * ((x - bx0) / Math.max(1, bx1 - bx0));
        r = 70 * shade; g = 175 * shade; b = 195 * shade; a = 255;
      }

      const o = (y * width + x) * 4;
      rgba[o] = tone(r, 0);
      rgba[o + 1] = tone(g, 1);
      rgba[o + 2] = tone(b, 2);
      rgba[o + 3] = a;

      if (blackBox && x >= blackBox.x0 && x < blackBox.x1 && y >= blackBox.y0 && y < blackBox.y1) {
        rgba[o] = 0; rgba[o + 1] = 0; rgba[o + 2] = 0; rgba[o + 3] = 255;
      }
      if (clippedBox && x >= clippedBox.x0 && x < clippedBox.x1 && y >= clippedBox.y0 && y < clippedBox.y1) {
        rgba[o] = 255; rgba[o + 1] = 255; rgba[o + 2] = 255; rgba[o + 3] = 255;
      }
    }
  }
  return rgba;
}

describe('Wave M2-A — gelatin-migrate.ir.json Schema Builder & Validator', () => {
  it('1. builds deterministic sorted IR and round-trips through serialize/parse', () => {
    const ir = buildMigrateIr({
      sourceRepo: 'Ultra-Water',
      sourceCommit: '30ea65e',
      summary: { totalFiles: 24, tier1AutoLoweredFiles: 17, tier2ShaderPassLiftedFiles: 4 },
      framePassDag: [
        createPassDagNode({
          id: 'ocean_fft',
          legacyPasses: 37,
          producers: ['spectrum_init'],
          consumers: ['ocean_surface'],
          matchedSubsystem: 'viewer.setOceanIfft',
          status: 'lifted_tier2',
        }),
        createPassDagNode({
          id: 'water_query',
          legacyPasses: 1,
          producers: ['ocean_fft'],
          consumers: ['src/scene/floaters.js:updateFloaters'],
          recommendedPrimitive: 'ReadbackRing + @gelatin/engine/compute',
          status: 'tier3_work_item',
        }),
      ],
      workItems: [
        createWorkItem({
          id: 'MIG-UW-002',
          category: 'multi_sampler_domain_shader',
          files: ['src\\water\\OceanSurface.js', './src/water/OceanSurface.js'],
          legacyConstructs: ['ShaderMaterial(17 samplers)'],
          extractedUniforms: [{ name: 'uWaveChoppiness', type: 'f32', defaultValue: 1.4 }],
          targetGelatinApi: ['@gelatin/engine#defineMaterial'],
          invariants: ['y_up_world_metres'],
        }),
        createWorkItem({
          id: 'MIG-UW-001',
          category: 'gpu_to_cpu_async_readback',
          files: ['src/water/WaterQuery.js', 'src/scene/floaters.js'],
          legacyConstructs: ['WebGLRenderTarget(512,1,RGBAFloat)', 'readRenderTargetPixelsAsync'],
          extractedUniforms: [{ name: 'uQueryPoints', type: 'array<vec2f, 512>' }],
          targetGelatinApi: ['@gelatin/engine/compute#defineComputeGraph', '@gelatin/engine/compute#createReadbackRing'],
          invariants: ['zero_frame_stall', 'max_points_512'],
        }),
      ],
    });

    assert.equal(ir.schemaVersion, MIGRATE_IR_SCHEMA_VERSION);
    assert.equal(ir.summary.tier3GuidedWorkItems, 2);
    assert.equal(ir.summary.unresolvedWorkItems, 2);
    assert.deepEqual(ir.workItems.map((w) => w.id), ['MIG-UW-001', 'MIG-UW-002']);
    assert.deepEqual(ir.workItems[1].files, ['src/water/OceanSurface.js']);
    assert.equal(ir.workItems[0].blockingGate0Marker, 'TODO_GELATIN_MIGRATE(MIG-UW-001)');

    const serialized = serializeMigrateIr(ir);
    assert.ok(serialized.endsWith('\n'));
    const parsed = parseAndValidateMigrateIr(serialized);
    assert.equal(parsed.valid, true);
    assert.deepEqual(parsed.errors, []);
    assert.deepEqual(parsed.ir, ir);
  });

  it('2. rejects malformed IR documents with exact field diagnostics', () => {
    const bad = {
      schemaVersion: '0.9.0',
      sourceRepo: '',
      summary: { totalFiles: -1, tier1AutoLoweredFiles: 0, tier2ShaderPassLiftedFiles: 0, tier3GuidedWorkItems: 5 },
      framePassDag: [
        { id: 'p1', legacyPasses: -2, status: 'bogus_status' },
        { id: 'p1', legacyPasses: 1, status: 'collapsed' },
      ],
      workItems: [
        {
          id: 'MIG-001',
          category: 'not_a_real_category',
          files: [],
          legacyConstructs: ['x'],
          extractedUniforms: [{ name: '', type: 'f32' }],
          targetGelatinApi: [''],
          invariants: [],
          blockingGate0Marker: 'TODO_GELATIN_MIGRATE(WRONG-ID)',
        },
        {
          id: 'MIG-001',
          category: 'raw_webgl2_context',
          files: ['a.js'],
          legacyConstructs: [],
          extractedUniforms: [],
          targetGelatinApi: [],
          invariants: [],
          blockingGate0Marker: 'BAD_MARKER',
        },
      ],
    };
    const res = validateMigrateIr(bad);
    assert.equal(res.valid, false);
    assert.ok(res.errors.some((e) => e.includes('schemaVersion')));
    assert.ok(res.errors.some((e) => e.includes('sourceRepo')));
    assert.ok(res.errors.some((e) => e.includes('duplicated')));
    assert.ok(res.errors.some((e) => e.includes('category')));
    assert.ok(res.errors.some((e) => e.includes('blockingGate0Marker')));
    assert.ok(res.errors.some((e) => e.includes('tier3GuidedWorkItems')));
  });

  it('3. formatBlockingMarker enforces valid work-item IDs', () => {
    assert.equal(formatBlockingMarker('MIG-KP-01'), 'TODO_GELATIN_MIGRATE(MIG-KP-01)');
    assert.throws(() => formatBlockingMarker('bad id with spaces'), RangeError);
    assert.throws(() => formatBlockingMarker(''), RangeError);
  });
});

describe('Wave M2-A — Gate 0 Anti-"Fake Migration" AST & Bundle Purity Linter', () => {
  it('4. passes a clean 100% native @gelatin/engine JS + TS repo with zero false positives', async () => {
    const dir = makeTempRepo({
      'package.json': {
        name: 'clean-native-app',
        type: 'module',
        dependencies: { '@gelatin/engine': '^1.4.0' },
      },
      'package-lock.json': {
        name: 'clean-native-app',
        lockfileVersion: 3,
        packages: {
          '': { dependencies: { '@gelatin/engine': '^1.4.0' } },
          'node_modules/@gelatin/engine': { version: '1.4.0' },
        },
      },
      'src/main.ts': `
        import { mountViewer, createScene, box, vec3, mat4, defineMaterial } from '@gelatin/engine';
        import { defineComputeGraph, createReadbackRing } from '@gelatin/engine/compute';

        export function createOceanMaterial() {
          return defineMaterial({
            id: 'ocean',
            surface: (f) => ({ color: f.vec3(0.04, 0.22, 0.36), roughness: f.f32(0.08), metallic: f.f32(0) }),
          });
        }

        export async function boot(el: HTMLElement) {
          const scene = createScene('studio');
          const pos = vec3.add([0, 1, 0], [1, 0, 0]);
          const xf = mat4.fromTRS(pos, [0, 0, 0], [1, 1, 1]);
          scene.add('hero', box({ size: [1, 1, 1] }), createOceanMaterial(), { matrix: xf });
          return mountViewer(el, scene, { quality: 'cinema' });
        }
      `,
      'dist/app.js': 'export const app="clean-gelatin-native";console.log(app);\n',
      'gelatin-migrate.ir.json': buildMigrateIr({
        sourceRepo: 'clean-native-app',
        summary: { totalFiles: 1, tier1AutoLoweredFiles: 1, tier2ShaderPassLiftedFiles: 0 },
        workItems: [
          createWorkItem({
            id: 'MIG-001',
            category: 'gpu_to_cpu_async_readback',
            files: ['src/main.ts'],
            targetGelatinApi: ['@gelatin/engine/compute#createReadbackRing'],
            resolved: true,
          }),
        ],
      }),
    });

    try {
      const report = await lintNativePurity(dir, { requireDist: true });
      assert.equal(report.pass, true, `unexpected violations: ${JSON.stringify(report.violations)}`);
      assert.equal(report.filesScanned, 1);
      assert.equal(report.distFilesScanned, 1);
      assert.equal(report.tsSuppressions.length, 0);
      assert.ok(report.distStats.brotliBytes > 0);
      assert.equal(report.irStatus.valid, true);
      assert.equal(report.irStatus.unresolvedWorkItems, 0);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('5. rejects static ESM imports & re-exports of three, three/*, and @gelatin/three-bridge', async () => {
    const res = await lintSourceTextAsync('src/bad-imports.mjs', `
      import * as T from 'three';
      import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
      import { uniform } from 'three/tsl';
      import { gelatinThreeBridgePlugin } from '@gelatin/three-bridge/vite-plugin';
      export { WebGLRenderer } from 'three';
    `);
    const rules = res.violations.map((v) => v.rule);
    assert.equal(res.violations.length, 5);
    assert.ok(rules.every((r) => r === 'forbidden-import'));
    assert.equal(isForbiddenModuleSpecifier('@gelatin/engine'), false);
    assert.equal(isForbiddenModuleSpecifier('three/webgpu'), true);
    assert.equal(isForbiddenModuleSpecifier('@gelatin/three-bridge'), true);
  });

  it('6. rejects TypeScript type imports, import=require, and CDN three URLs', async () => {
    const res = await lintSourceTextAsync('src/ts-sneak.ts', `
      import type { Vector3 } from 'three';
      import type { Foo } from '@types/three';
      type Hidden = import('three').Matrix4;
      import Legacy = require('three');
      const cdn = await import('https://esm.sh/three@0.187.0/build/three.module.js');
    `);
    assert.equal(res.violations.filter((v) => v.rule === 'forbidden-import').length, 5);
  });

  it('7. rejects obfuscated dynamic import() and require() attacks (concatenation & const alias)', async () => {
    const res = await lintSourceTextAsync('src/dynamic-attack.mjs', `
      const a = await import('three');
      const b = await import(\`three/webgpu\`);
      const c = await import('thr' + 'ee');
      const hiddenPkg = '@gelatin/' + 'three-bridge';
      const d = await import(hiddenPkg);
      const e = require('three');
    `);
    assert.equal(res.violations.filter((v) => v.rule === 'forbidden-import').length, 5);
  });

  it('8. rejects unresolved TODO_GELATIN_MIGRATE markers in comments and code', async () => {
    const res = await lintSourceTextAsync('src/pending.ts', `
      // TODO_GELATIN_MIGRATE(MIG-UW-001): lift WaterQuery to ReadbackRing
      export function queryHeight() {
        throw new Error('TODO_GELATIN_MIGRATE(MIG-UW-002)');
      }
    `);
    const todos = res.violations.filter((v) => v.rule === 'unresolved-migrate-todo');
    assert.equal(todos.length, 2);
    assert.equal(todos[0].line, 2);
    assert.equal(todos[1].line, 4);
  });

  it('9. adversarial mini-shim class attack: rejects local Vector3, Matrix4, Mesh, *Material, WebGLRenderTarget, OrbitControls', async () => {
    const res = await lintSourceTextAsync('src/three-compat.ts', `
      export class Vector3 { constructor(public x = 0, public y = 0, public z = 0) {} }
      export class Matrix4 { elements = new Float32Array(16); }
      const Mesh = class { geometry: any; material: any; };
      class CustomShaderMaterial {}
      class WebGLRenderTarget {}
      class OrbitControls {}
    `);
    const shimClasses = res.violations.filter((v) => v.rule === 'forbidden-shim-class');
    assert.equal(shimClasses.length, 6);
  });

  it('10. adversarial mini-shim factory & type-tag attack: rejects Vector3() factory & isMesh/isShaderMaterial flags without false-positiving native helpers', async () => {
    const res = await lintSourceTextAsync('src/shim-factory.mjs', `
      function Vector3(x, y, z) { return { x, y, z, isVector3: true }; }
      const ShaderMaterial = (opts) => ({ ...opts, isShaderMaterial: true });
      const fake = {};
      fake.isObject3D = true;
      // Idiomatic native Gelatin helper should NOT trigger any violation:
      export function createBoatMaterial() { return { id: 'boat', roughness: 0.3 }; }
    `);
    assert.equal(res.violations.filter((v) => v.rule === 'forbidden-shim-factory').length, 2);
    assert.equal(res.violations.filter((v) => v.rule === 'forbidden-shim-flag').length, 3);
    assert.equal(res.violations.some((v) => v.snippet.includes('createBoatMaterial')), false);
  });

  it('11. adversarial onBeforeCompile and runtime GLSL 300 es / #include <...> string patching attack', async () => {
    const res = await lintSourceTextAsync('src/shader-hack.js', `
      const mat = { onBeforeCompile(shader) { return shader; } };
      mat.onBeforeCompile = (s) => s.replace('#include <begin_vertex>', 'transformed.y += 1.0;');
      const fsSrc = \`#version 300 es
        precision highp float;
        out vec4 fragColor;
        void main() { fragColor = vec4(1.0); }
      \`;
    `);
    assert.equal(res.violations.filter((v) => v.rule === 'forbidden-onbeforecompile').length, 2);
    assert.equal(res.violations.filter((v) => v.rule === 'forbidden-runtime-glsl').length, 2);
  });

  it('12. lintDependencies catches three, @types/three, and @gelatin/three-bridge in package.json and package-lock.json', () => {
    const dir = makeTempRepo({
      'package.json': {
        name: 'leaky-pkg',
        dependencies: { three: '^0.187.0', '@gelatin/three-bridge': 'file:../gelatin-three-bridge' },
        devDependencies: { '@types/three': '^0.187.0' },
      },
      'package-lock.json': {
        lockfileVersion: 3,
        packages: {
          '': { dependencies: { three: '^0.187.0' } },
          'node_modules/three': { version: '0.187.0' },
          'node_modules/@gelatin/three-bridge': { resolved: '../gelatin-three-bridge' },
        },
      },
    });
    try {
      const violations = lintDependencies(dir);
      assert.ok(violations.filter((v) => v.rule === 'forbidden-package-dep').length >= 3);
      assert.ok(violations.filter((v) => v.rule === 'forbidden-lockfile-dep').length >= 3);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('13. lintDistBundles catches THREE.REVISION, @gelatin/three-bridge, and TODO_GELATIN_MIGRATE inside dist/**/*.js', () => {
    const dir = makeTempRepo({
      'dist/assets/index-abc.js': `
        const REVISION = "187";
        window.THREE = { REVISION: "187" };
        console.log(THREE.REVISION, "__GELATIN_BRIDGE_TELEMETRY__", "TODO_GELATIN_MIGRATE(X)");
      `,
    });
    try {
      const res = lintDistBundles(dir);
      assert.equal(res.scannedFiles, 1);
      assert.ok(res.distStats.brotliBytes > 0);
      assert.ok(res.violations.some((v) => v.rule === 'dist-three-revision'));
      assert.ok(res.violations.some((v) => v.rule === 'dist-three-bridge'));
      assert.ok(res.violations.some((v) => v.rule === 'dist-unresolved-todo'));
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('14. lintNativePurity fails Gate 0 if gelatin-migrate.ir.json still has unresolved Tier-3 work items', async () => {
    const dir = makeTempRepo({
      'package.json': { name: 'half-migrated', dependencies: { '@gelatin/engine': '^1.4.0' } },
      'src/app.mjs': 'export const ok = 1;\n',
      'gelatin-migrate.ir.json': buildMigrateIr({
        sourceRepo: 'half-migrated',
        summary: { totalFiles: 1, tier1AutoLoweredFiles: 0, tier2ShaderPassLiftedFiles: 0 },
        workItems: [
          createWorkItem({
            id: 'MIG-KP-01',
            category: 'custom_lighting_model',
            files: ['src/app.mjs'],
            targetGelatinApi: ['@gelatin/engine#defineMaterial'],
            resolved: false,
          }),
        ],
      }),
    });
    try {
      const rep = await lintNativePurity(dir);
      assert.equal(rep.pass, false);
      assert.equal(rep.irStatus.unresolvedWorkItems, 1);
      assert.ok(rep.violations.some((v) => v.rule === 'unresolved-ir-work-item'));
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('Wave M2-A — Gate 0 Runtime, Gate B Native Telemetry & Gate 5 Maintainability Evaluators', () => {
  it('15. Gate 0 evaluator passes clean static + clean runtime purity', () => {
    const g0 = evaluateGate0NativePurity({
      staticPurity: { pass: true, violations: [], byRule: {}, tsSuppressions: [] },
      runtimePurity: { hasWindowThree: false, hasWindowBridge: false, bridgeUrls: [], stockThreeUrls: [] },
    });
    assert.equal(g0.pass, true);
    assert.deepEqual(g0.missedChecks, []);
  });

  it('16. Gate 0 VM harness catches window.THREE, window.__GELATIN_BRIDGE__, and three-bridge resource loads', () => {
    const sandbox = {
      console: { error() {} },
      performance: {
        now: () => 0,
        getEntriesByType: () => [
          { name: 'http://localhost:5173/@gelatin/three-bridge/src/renderer.mjs' },
          { name: 'http://localhost:5173/node_modules/three/build/three.module.js' },
        ],
      },
      document: { scripts: [] },
      THREE: { REVISION: '187' },
      __GELATIN_BRIDGE__: true,
    };
    sandbox.globalThis = sandbox;
    vm.runInNewContext(buildGate1ProvenanceScript({ role: 'candidate' }), sandbox);
    const rt = sandbox.__GELATIN_VERIFY_PROVENANCE__.detectNativeRuntimePurity();
    assert.equal(rt.hasWindowThree, true);
    assert.equal(rt.hasWindowBridge, true);
    assert.equal(rt.bridgeUrls.length, 1);
    assert.equal(rt.stockThreeUrls.length, 1);

    const g0 = evaluateGate0NativePurity({
      staticPurity: { pass: true, violations: [], byRule: {} },
      runtimePurity: rt,
    });
    assert.equal(g0.pass, false);
    assert.ok(g0.missedChecks.includes('windowThreeUndefined'));
    assert.ok(g0.missedChecks.includes('windowBridgeUndefined'));
    assert.ok(g0.missedChecks.includes('zeroBridgeNetworkLoads'));
    assert.ok(g0.missedChecks.includes('zeroStockThreeNetworkLoads'));
  });

  it('17. Gate B passes native WebGPU telemetry within pass & draw-call budgets', () => {
    const gB = evaluateGateBNativeTelemetry(
      {
        backend: 'webgpu',
        deviceLost: false,
        renderPasses: 4,
        computePasses: 3,
        totalDrawCalls: 11,
        drawCalls: { fastPath: 11, glslBridge: 0, tsl: 0, syncBake: 0 },
        loadErrors: [],
      },
      { maxPasses: 10, maxDrawCalls: 15 },
    );
    assert.equal(gB.pass, true);
    assert.equal(gB.summary.passCount, 7);
    assert.equal(gB.summary.totalDrawCalls, 11);
    assert.deepEqual(gB.missedChecks, []);
  });

  it('18. Gate B hard-fails on pass-budget violation, draw-call budget violation, bridge shim draws, deviceLost, or loadErrors', () => {
    const gB = evaluateGateBNativeTelemetry(
      {
        backend: 'webgl2',
        deviceLost: true,
        passCount: 63,
        totalDrawCalls: 57,
        glslBridge: 12,
        tslShim: 4,
        loadErrors: [{ materialId: 'water', message: 'missing texture' }],
      },
      { maxPasses: 10, maxDrawCalls: 15 },
    );
    assert.equal(gB.pass, false);
    assert.ok(gB.missedChecks.includes('backendIsWebGpu'));
    assert.ok(gB.missedChecks.includes('deviceNotLost'));
    assert.ok(gB.missedChecks.includes('zeroGlslBridgeDraws'));
    assert.ok(gB.missedChecks.includes('zeroTslShimDraws'));
    assert.ok(gB.missedChecks.includes('zeroLoadErrors'));
    assert.ok(gB.missedChecks.includes('passBudgetMet'));
    assert.ok(gB.missedChecks.includes('drawCallBudgetMet'));
  });

  it('19. Gate 5 maintainability fails on migrator-injected @ts-ignore / @ts-expect-error or oversized dist/ Brotli bundle', async () => {
    const refDir = makeTempRepo({
      'dist/app.js': 'export const x = ' + JSON.stringify('a'.repeat(400) + 'b'.repeat(400)) + ';\n',
    });
    const candDir = makeTempRepo({
      'package.json': { name: 'cand', dependencies: { '@gelatin/engine': '^1.4.0' } },
      'src/app.ts': `
        // @ts-ignore migrated hack
        export const v: number = 42;
        // @ts-expect-error another hack
        export const w: string = 'ok';
      `,
      'dist/app.js': `export const payload = ${JSON.stringify(Array.from({ length: 400 }, (_, i) => `tok_${i}_${(i * 2654435761) >>> 0}`).join('|'))};\n`,
    });
    try {
      const purity = await lintNativePurity(candDir);
      const refBr = measureDirBrotliBytes(path.join(refDir, 'dist')).brotliBytes;
      const g5Fail = evaluateGate5BundleMaintainability({
        purityReport: purity,
        refDistBrotliBytes: refBr,
      });
      assert.equal(g5Fail.pass, false);
      assert.equal(g5Fail.tsSuppressionsCount, 2);
      assert.ok(g5Fail.missedChecks.includes('zeroMigratorTsSuppressions'));
      assert.ok(g5Fail.missedChecks.includes('bundleSizeWithinReference'));

      const g5Pass = evaluateGate5BundleMaintainability({
        tsSuppressions: [],
        refDistBrotliBytes: 200_000,
        candDistBrotliBytes: 145_000,
      });
      assert.equal(g5Pass.pass, true);
      assert.equal(g5Pass.bundleSizeRatio, 0.725);
    } finally {
      fs.rmSync(refDir, { recursive: true, force: true });
      fs.rmSync(candDir, { recursive: true, force: true });
    }
  });
});

describe('Wave M2-A — Gate 3 Dual-Oracle (native-cinema vs parity-1to1)', () => {
  it('20. identical frames score 1.0 on Edge-Gradient SSIM & Silhouette IoU (both backdrop and full-bleed worlds)', () => {
    const W = 128, H = 96;
    const backdropImg = makeSceneImage(W, H, { fullBleed: false });
    const repBackdrop = evaluateNativeCinemaOracle(backdropImg, backdropImg, W, H);
    assert.equal(repBackdrop.pass, true);
    assert.equal(repBackdrop.oracle, 'native-cinema');
    assert.equal(repBackdrop.edgeGradientSsim, 1);
    assert.equal(repBackdrop.silhouette.silhouetteIoU, 1);
    assert.equal(repBackdrop.silhouette.mode, 'backdrop');
    assert.equal(repBackdrop.quadrants.maxLumaRelDelta, 0);
    assert.equal(repBackdrop.quadrants.maxChromaDelta, 0);

    const worldImg = makeSceneImage(W, H, { fullBleed: true });
    const repWorld = evaluateVisualParity(worldImg, worldImg, W, H, { oracle: 'native-cinema' });
    assert.equal(repWorld.pass, true);
    assert.equal(repWorld.oracle, 'native-cinema');
    assert.equal(repWorld.silhouette.mode, 'edge-contour');
    assert.equal(repWorld.edgeGradientSsim, 1);
    assert.equal(repWorld.silhouette.silhouetteIoU, 1);
  });

  it('21. mild AgX tone-curve / exposure lift with exact geometry PASSES native-cinema oracle', () => {
    const W = 128, H = 96;
    const ref = makeSceneImage(W, H, { fullBleed: true });
    const cand = makeSceneImage(W, H, { fullBleed: true, gamma: 0.96, gain: 1.04 });
    const rep = evaluateNativeCinemaOracle(ref, cand, W, H);
    assert.equal(rep.pass, true, `expected native-cinema PASS, missed: ${rep.missedChecks.join(', ')} (edgeSSIM=${rep.edgeGradientSsim}, silIoU=${rep.silhouette.silhouetteIoU}, luma=${rep.quadrants.maxLumaRelDelta}, msSsim=${rep.msSsim})`);
    assert.ok(rep.edgeGradientSsim >= DEFAULT_NATIVE_CINEMA_THRESHOLDS.edgeGradientSsimMin);
    assert.ok(rep.silhouette.silhouetteIoU >= DEFAULT_NATIVE_CINEMA_THRESHOLDS.silhouetteIoUMin);
    assert.ok(rep.quadrants.maxLumaRelDelta <= 0.12);
    assert.ok(rep.msSsim >= 0.90);
  });

  it('22. geometric shift or flipY FAILS native-cinema Edge-Gradient SSIM & Silhouette IoU', () => {
    const W = 128, H = 96;
    const ref = makeSceneImage(W, H, { fullBleed: false });
    const shifted = makeSceneImage(W, H, { fullBleed: false, shiftX: 12, shiftY: 8 });
    const repShift = evaluateNativeCinemaOracle(ref, shifted, W, H);
    assert.equal(repShift.pass, false);
    assert.ok(repShift.edgeGradientSsim < 0.97);
    assert.ok(repShift.silhouette.silhouetteIoU < 0.985);

    const flipped = makeSceneImage(W, H, { fullBleed: true, flipY: true });
    const repFlip = evaluateNativeCinemaOracle(makeSceneImage(W, H, { fullBleed: true }), flipped, W, H);
    assert.equal(repFlip.pass, false);
    assert.ok(repFlip.edgeGradientSsim < 0.70);
    assert.ok(repFlip.silhouette.silhouetteIoU < 0.70);
  });

  it('23. black anomaly block, clipped firefly block, strong chroma drift, and runtime errors FAIL native-cinema audit gate', () => {
    const W = 128, H = 96;
    const ref = makeSceneImage(W, H, { fullBleed: true });
    const withBlack = makeSceneImage(W, H, { fullBleed: true, blackBox: { x0: 0, y0: 0, x1: 24, y1: 24 } });
    const withClipped = makeSceneImage(W, H, { fullBleed: true, clippedBox: { x0: 32, y0: 48, x1: 56, y1: 72 } });
    const withChroma = makeSceneImage(W, H, { fullBleed: true, chromaTint: [1.5, 0.55, 0.55] });

    const rBlack = evaluateNativeCinemaOracle(ref, withBlack, W, H);
    assert.equal(rBlack.pass, false);
    assert.ok(rBlack.quadrants.blackAnomalyBlocks > 0);
    assert.ok(rBlack.missedChecks.includes('zeroBlackBlocks'));

    const rClip = evaluateNativeCinemaOracle(ref, withClipped, W, H);
    assert.equal(rClip.pass, false);
    assert.ok(rClip.quadrants.clippedAnomalyBlocks > 0);
    assert.ok(rClip.missedChecks.includes('zeroClippedBlocks'));

    const rChroma = computeQuadrantRadiometry(ref, withChroma, W, H);
    assert.ok(rChroma.maxChromaDelta > 0.12);

    // Identical visual frames STILL fail evaluateAuditGate if any WGSL/console error occurred!
    const cleanVis = evaluateNativeCinemaOracle(ref, ref, W, H);
    const gateErr = evaluateAuditGate({
      visual: cleanVis,
      oracle: 'native-cinema',
      errors: [{ type: 'console.error', text: 'WGSL validation error: invalid binding' }],
    });
    assert.equal(gateErr.pass, false);
    assert.ok(gateErr.missedChecks.includes('zeroErrors'));
    assert.ok(gateErr.missedChecks.includes('zeroShaderErrors'));
  });

  it('24. Trap 3 fixed: run-4repo-audit.mjs points to Desktop\\Gelatin (zero stale Gelatin4 paths)', () => {
    const auditScript = 'C:\\Users\\ianca\\.gemini\\antigravity\\brain\\e48ae33c-850b-422d-bc86-48db556b0388\\scratch\\bridge-audit-upstream\\run-4repo-audit.mjs';
    if (fs.existsSync(auditScript)) {
      const src = fs.readFileSync(auditScript, 'utf8');
      assert.equal(/Gelatin4|Gelatin 4/i.test(src), false, 'stale Gelatin4 reference found in run-4repo-audit.mjs');
      assert.ok(src.includes("C:\\\\Users\\\\ianca\\\\Desktop\\\\Gelatin"), 'ENGINE_ROOT should point to Desktop\\Gelatin');
    }
  });

  it('25. Wave M4-Feedback-1: lintDependencies ignores linked file:../Gelatin devDependencies while still rejecting root devDeps & installed three', () => {
    const cleanLinked = makeTempRepo({
      'package.json': { name: 'native-water', dependencies: { '@gelatin/engine': 'file:../Gelatin' } },
      'package-lock.json': {
        lockfileVersion: 3,
        packages: {
          '': { name: 'native-water', dependencies: { '@gelatin/engine': 'file:../Gelatin' } },
          '../Gelatin': { name: '@gelatin/engine', version: '1.4.0', devDependencies: { three: '^0.187.0', esbuild: '^0.25.0' } },
          'node_modules/@gelatin/engine': { resolved: '../Gelatin', link: true },
        },
      },
    });
    const dirtyRootDev = makeTempRepo({
      'package.json': { name: 'bad-root', dependencies: { '@gelatin/engine': 'file:../Gelatin' } },
      'package-lock.json': {
        lockfileVersion: 3,
        packages: {
          '': { devDependencies: { '@types/three': '^0.187.0' } },
          '../Gelatin': { dependencies: { three: '^0.187.0' } },
        },
      },
    });
    try {
      assert.deepEqual(lintDependencies(cleanLinked), [], 'linked ../Gelatin devDependencies must not false-positive');
      const v = lintDependencies(dirtyRootDev);
      assert.equal(v.filter((x) => x.rule === 'forbidden-lockfile-dep').length, 2, 'must still reject root devDeps and non-root runtime dependencies');
    } finally {
      fs.rmSync(cleanLinked, { recursive: true, force: true });
      fs.rmSync(dirtyRootDev, { recursive: true, force: true });
    }
  });

  it('26. Wave M4-Feedback-1: lintDistBundles exempts Gelatin lazy webgl2 fallback chunk from dist-runtime-glsl without weakening user GLSL or Three checks', () => {
    const dir = makeTempRepo({
      'dist/assets/index-abc.js': 'export const ok = 1;\n',
      'dist/assets/webgl2-lKdKXMOH.js': `
        const head = \`#version 300 es
        layout(std140) uniform FrameBlock{vec4 E[16];};
        uniform sampler2D uAnisoMap;
        vec3 g4_eval_material() { return vec3(1.0); }\`;
        export class WebGl2FallbackRenderer {}
      `,
    });
    const badUserGlsl = makeTempRepo({
      'dist/assets/index-abc.js': 'const fs = "#version 300 es\\nout vec4 c;";\n',
      'dist/assets/webgl2-spoof.js': 'const fs = "#version 300 es\\nvoid main(){}";\n',
      'dist/assets/webgl2-tainted.js': 'const h = "#version 300 es\\n FrameBlock g4_eval_material"; const r = THREE.REVISION;\n',
    });
    try {
      const ok = lintDistBundles(dir);
      assert.deepEqual(ok.violations, [], 'Gelatin built-in webgl2-*.js fallback chunk should not trigger dist-runtime-glsl');

      const bad = lintDistBundles(badUserGlsl);
      assert.equal(bad.violations.filter((v) => v.rule === 'dist-runtime-glsl').length, 2, 'user GLSL in index-*.js and spoofed webgl2-*.js must still fail');
      assert.equal(bad.violations.filter((v) => v.rule === 'dist-three-revision').length, 1, 'THREE.REVISION inside webgl2-*.js must still fail');
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
      fs.rmSync(badUserGlsl, { recursive: true, force: true });
    }
  });

  it('27. Wave M4-Feedback-1: measureDirBrotliBytes & Gate 5 report total, entry, and active-WebGPU Brotli footprints cleanly', () => {
    const huge = (seed, n) => JSON.stringify(Array.from({ length: n }, (_, i) => `${seed}_${i}_${(i * 2654435761) >>> 0}`).join('|'));
    const dir = makeTempRepo({
      'dist/index.html': '<!doctype html><script type="module" src="/assets/index-a1.js"></script><link rel="modulepreload" href="/assets/core-b2.js">',
      'dist/assets/index-a1.js': `import{a}from"./core-b2.js";export const boot=()=>Promise.all([import(\`./renderer-c3.js\`),import(\`./webgl2-d4.js\`),import(\`./ir-e5.js\`)]);console.log(a);`,
      'dist/assets/core-b2.js': `export const a = ${huge('core', 40)};`,
      'dist/assets/renderer-c3.js': `export const gpu = ${huge('gpu', 80)};`,
      'dist/assets/webgl2-d4.js': `export const gl = ${huge('gl', 400)};`,
      'dist/assets/ir-e5.js': `export const ir = ${huge('ir', 400)};`,
    });
    try {
      const stats = measureDirBrotliBytes(path.join(dir, 'dist'));
      assert.equal(stats.fileCount, 5);
      assert.equal(stats.entryFileCount, 2, 'entry closure = index + core');
      assert.equal(stats.activeWebGpuFileCount, 3, 'active WebGPU closure = index + core + renderer (excluding dormant webgl2 + ir)');
      assert.ok(stats.entryBrotliBytes < stats.activeWebGpuBrotliBytes);
      assert.ok(stats.activeWebGpuBrotliBytes < stats.brotliBytes);

      // Reference Three.js single bundle larger than active WebGPU runtime, smaller than total dist/ with dormant chunks:
      const refMid = Math.floor((stats.activeWebGpuBrotliBytes + stats.brotliBytes) / 2);
      const g5 = evaluateGate5BundleMaintainability({
        purityReport: { tsSuppressions: [], distStats: stats },
        refDistBrotliBytes: refMid,
      });
      assert.equal(g5.pass, true, 'Gate 5 should judge multi-chunk WebGPU apps by active WebGPU runtime closure');
      assert.ok(g5.activeWebGpuBundleRatio < 1.0);
      assert.ok(g5.bundleSizeRatio > 1.0);
      assert.equal(g5.candActiveWebGpuBrotliBytes, stats.activeWebGpuBrotliBytes);
      assert.equal(g5.candEntryBrotliBytes, stats.entryBrotliBytes);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('28. Wave A1 P0 Gate 0 Cross-Module Contract Verifier rejects non-callable factory objects, missing cross-module methods, and unlowered Three.js tuple methods', async () => {
    const brokenRepo = makeTempRepo({
      'package.json': { name: 'broken-contracts', type: 'module', dependencies: { '@gelatin/engine': '^1.4.0' } },
      'editor/sprites/panel.js': `
        export function spritePanel(host) {
          return { open() { return host; }, close() {} };
        }
      `,
      'editor/forest/navigation.js': `
        export function start() { return true; }
      `,
      'editor/rig-view.js': `
        export function rigView(host) {
          return { show(rig) { return [host, rig]; }, resize() {}, dispose() {} };
        }
      `,
      'editor/shader/preview.js': `
        export function createPreview() {
          return { update() {}, resize() {}, dispose() {} };
        }
      `,
      'editor/app.js': `
        import { spritePanel } from './sprites/panel.js';
        import * as navigation from './forest/navigation.js';
        import { rigView } from './rig-view.js';
        import { createPreview } from './shader/preview.js';

        export function boot(host) {
          const openSprites = spritePanel(host);
          openSprites();
          navigation.enter();
          const rv = rigView(host);
          rv.clear();
          rv.invalidate();
          rv.push();
          const preview = createPreview();
          preview.illuminate();
          preview.compare();
          preview.show();
        }
      `,
      'test/sprites.test.js': `
        export function checkVec() {
          const v = [1, 2, 3];
          return v.toArray();
        }
      `,
    });

    const cleanRepo = makeTempRepo({
      'package.json': { name: 'clean-contracts', type: 'module', dependencies: { '@gelatin/engine': '^1.4.0' } },
      'src/panel.js': `
        export function spritePanel(host) {
          return { open() { return host; }, close() {} };
        }
      `,
      'src/app.js': `
        import { spritePanel } from './panel.js';
        export function boot(host) {
          const panel = spritePanel(host);
          panel.open();
          if (panel.optionalExtra) return panel.optionalExtra;
          return panel.close();
        }
      `,
    });

    try {
      const broken = await lintNativePurity(brokenRepo);
      assert.equal(broken.pass, false, 'Broken cross-module contracts must HARD-FAIL Gate 0');
      assert.ok((broken.byRule['contract-not-callable'] ?? 0) >= 1, `expected contract-not-callable: ${JSON.stringify(broken.byRule)}`);
      assert.ok((broken.byRule['contract-missing-member'] ?? 0) >= 7, `expected >=7 missing member errors (navigation.enter, rigView.clear/invalidate/push, preview.illuminate/compare/show), got ${JSON.stringify(broken.byRule)}`);
      assert.ok((broken.byRule['contract-unlowered-three-method'] ?? 0) >= 1, `expected contract-unlowered-three-method for v.toArray(): ${JSON.stringify(broken.byRule)}`);

      const contractsDirect = await lintCrossModuleContractsAsync(brokenRepo);
      assert.ok(contractsDirect.violations.some((v) => v.message.includes('openSprites')));
      assert.ok(contractsDirect.violations.some((v) => v.message.includes('navigation.enter')));
      assert.ok(contractsDirect.violations.some((v) => v.message.includes('rv.clear')));
      assert.ok(contractsDirect.violations.some((v) => v.message.includes('preview.illuminate')));
      assert.ok(contractsDirect.violations.some((v) => v.message.includes('.toArray()')));

      const clean = await lintNativePurity(cleanRepo);
      assert.equal(clean.pass, true, `Clean multi-module repo must have 0 false positives: ${JSON.stringify(clean.violations)}`);
    } finally {
      fs.rmSync(brokenRepo, { recursive: true, force: true });
      fs.rmSync(cleanRepo, { recursive: true, force: true });
    }
  });

  it('29. Wave A1 P0 Embedded-Script Purity rejects Python/shell Three.js imports, dead node_modules/three reads, and embedded JS template Three imports', async () => {
    const dirtyScripts = makeTempRepo({
      'package.json': { name: 'dirty-scripts', type: 'module', dependencies: { '@gelatin/engine': '^1.4.0' } },
      'scripts/textures.py': `
hdr_reader = """
import {HDRLoader} from 'three/addons/loaders/HDRLoader.js'
"""
`,
      'scripts/blender-bridge.js': `
import { readFileSync } from 'node:fs';
export const notices = ['LICENSE', 'node_modules/three/LICENSE'].map((p) => readFileSync(p, 'utf8'));
`,
      'test/webgpu-gpu.js': `
export const clientCode = \`
import * as T from 'three/webgpu'
import { MeshletDrawingPipeline } from 'three/addons/pipelines/MeshletDrawingPipeline.js'
\`;
`,
    });

    try {
      const pyOnly = lintEmbeddedScripts(dirtyScripts);
      assert.equal(pyOnly.scriptsScanned, 1);
      assert.equal(pyOnly.violations.length, 1);
      assert.equal(pyOnly.violations[0].rule, 'embedded-script-three-import');

      const full = await lintNativePurity(dirtyScripts);
      assert.equal(full.pass, false);
      assert.equal(full.byRule['embedded-script-three-import'], 3, `expected Python + 2 embedded JS imports: ${JSON.stringify(full.violations)}`);
      assert.equal(full.byRule['embedded-three-path-ref'], 1, `expected node_modules/three/LICENSE read: ${JSON.stringify(full.violations)}`);
    } finally {
      fs.rmSync(dirtyScripts, { recursive: true, force: true });
    }
  });
});
