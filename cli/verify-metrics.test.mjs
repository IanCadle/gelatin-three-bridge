// Unit tests for cli/verify-metrics.mjs, cli/gelatin-convert.mjs, and cli/gelatin-verify-convert.mjs
// 100% CPU-only pure Node 22 tests (zero Chrome launches, zero external dependencies).
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';

import {
  encodePNG,
  decodePNG,
  deltaE2000,
  computeDeltaE2000,
  computeMsSsim,
  computeTileGridSsim,
  computeSobelEdgeIoU,
  analyzeRadiometry,
  computeMotionDelta,
  evaluateVisualParity,
  renderComparisonPng,
  summarizeTimingSamples,
  countIntervalsOver,
  classifyAuditErrors,
  evaluateAuditGate,
  evaluateHonestPerformance,
} from './verify-metrics.mjs';

import {
  auditThreeRepo,
  formatAuditReport,
  patchViteConfigContent,
  patchImportMapHtml,
  rewriteSourceIdiomatic,
  convertThreeRepo,
} from './gelatin-convert.mjs';

import {
  buildGate1ProvenanceScript,
  evaluateGate1Provenance,
  buildGate2LockstepScript,
  evaluateStructuralParity,
  evaluateCameraPoseParity,
  evaluateRaycasterParity,
  evaluateBehavioralJourneys,
  evaluateLeakCheck,
  aggregateAbbaReceipt,
} from './gelatin-verify-convert.mjs';

/** Render a deterministic synthetic 256x256 textured 3D-like scene (sky + checker floor + shaded sphere). */
function renderSyntheticScene(w = 256, h = 256, { sphereShiftX = 0, sphereShiftY = 0, brightnessOffset = 0, flipY = false } = {}) {
  const rgba = new Uint8Array(w * h * 4);
  const cx = w * 0.5 + sphereShiftX;
  const cy = h * 0.45 + sphereShiftY;
  const radius = Math.min(w, h) * 0.24;
  const horizon = Math.floor(h * 0.55);

  for (let y = 0; y < h; y++) {
    const sy = flipY ? (h - 1 - y) : y;
    for (let x = 0; x < w; x++) {
      let r, g, b;
      if (sy < horizon) {
        const t = sy / horizon;
        r = 65 + t * 110;
        g = 115 + t * 90;
        b = 205 + t * 35;
      } else {
        const dy = (sy - horizon + 1) / (h - horizon);
        const u = Math.floor((x - w * 0.5) / (14 * dy + 6));
        const v = Math.floor(18 / (dy + 0.15));
        const chk = ((u + v) & 1) === 0;
        r = chk ? 185 : 72;
        g = chk ? 175 : 76;
        b = chk ? 158 : 84;
      }

      // Shaded matte+specular sphere
      const dx = x - cx;
      const dy = sy - cy;
      const d2 = dx * dx + dy * dy;
      if (d2 <= radius * radius) {
        const nx = dx / radius;
        const ny = dy / radius;
        const nz = Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny));
        const ndl = Math.max(0, nx * -0.45 + ny * -0.55 + nz * 0.70);
        const spec = Math.pow(Math.max(0, nz * 0.85 - nx * 0.25 - ny * 0.35), 24);
        r = 45 + ndl * 170 + spec * 70;
        g = 82 + ndl * 125 + spec * 70;
        b = 60 + ndl * 95 + spec * 70;
      }

      const o = (y * w + x) * 4;
      rgba[o] = Math.max(0, Math.min(255, Math.round(r + brightnessOffset)));
      rgba[o + 1] = Math.max(0, Math.min(255, Math.round(g + brightnessOffset)));
      rgba[o + 2] = Math.max(0, Math.min(255, Math.round(b + brightnessOffset)));
      rgba[o + 3] = 255;
    }
  }
  return rgba;
}

describe('verify-metrics.mjs — Pure-Node PNG Codec', () => {
  it('round-trips RGBA gradients, alpha values, and odd dimensions bit-identically', () => {
    const w = 63, h = 47;
    const src = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 4;
        src[o] = (x * 4 + y) & 255;
        src[o + 1] = (y * 5 + ((x ^ y) << 2)) & 255;
        src[o + 2] = ((x * 13 + y * 7) % 256);
        src[o + 3] = ((x + y) % 5 === 0) ? 128 : 255;
      }
    }
    const png = encodePNG(src, w, h);
    assert.equal(png[0], 0x89);
    assert.equal(png[1], 0x50); // P
    assert.equal(png[2], 0x4e); // N
    assert.equal(png[3], 0x47); // G
    const dec = decodePNG(png);
    assert.equal(dec.width, w);
    assert.equal(dec.height, h);
    assert.deepEqual(dec.rgba, src);
  });
});

describe('verify-metrics.mjs — CIEDE2000 Exact Sharma-Wu-Dalal (2005) Vectors', () => {
  it('matches published Table 1 CIEDE2000 test pairs within 1e-4', () => {
    const vectors = [
      // [L1, a1, b1, L2, a2, b2, expectedDeltaE00]
      [50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425],
      [50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615],
      [50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000],
      [60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644],
      [63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630],
      [50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065],
      [50.0000, 0.0000, 0.0000, 50.0000, 0.0000, 0.0000, 0.0000],
    ];
    for (const [L1, a1, b1, L2, a2, b2, expected] of vectors) {
      const got = deltaE2000(L1, a1, b1, L2, a2, b2);
      assert.ok(Math.abs(got - expected) < 1e-4, `Expected ${expected}, got ${got}`);
    }
  });
});

describe('verify-metrics.mjs — Gate 3 Visual Oracles (MS-SSIM, 16x16 Tile-Grid, Edge-IoU, Diff PNG)', () => {
  it('passes identical and slightly exposure-shifted frames with high fidelity', () => {
    const ref = renderSyntheticScene(256, 256);
    const same = evaluateVisualParity(ref, ref, 256, 256);
    assert.equal(same.pass, true);
    assert.equal(same.msSsim, 1);
    assert.equal(same.deltaE.median, 0);
    assert.equal(same.tileGrid.p5, 1);
    assert.equal(same.tileGrid.min, 1);
    assert.equal(same.edge.edgeIoU, 1);

    const slight = renderSyntheticScene(256, 256, { brightnessOffset: 3 });
    const res = evaluateVisualParity(ref, slight, 256, 256);
    assert.equal(res.pass, true, `Expected slight shift to pass: ${JSON.stringify(res.checks)}`);
    assert.ok(res.msSsim >= 0.98);
    assert.ok(res.deltaE.median <= 2.5);
    assert.ok(res.tileGrid.p5 >= 0.95);
    assert.ok(res.edge.edgeIoU >= 0.98);
  });

  it('catches a 1% broken red shader square via 16x16 worst-tile SSIM even when global MS-SSIM >= 0.95', () => {
    const w = 256, h = 256;
    const ref = renderSyntheticScene(w, h);
    const cand = new Uint8Array(ref);

    // Paint a 26x26 bright red broken-shader error box (~1.03% of 256x256 pixels) at (32, 32)
    const boxX = 32, boxY = 32, boxSize = 26;
    for (let y = boxY; y < boxY + boxSize; y++) {
      for (let x = boxX; x < boxX + boxSize; x++) {
        const o = (y * w + x) * 4;
        cand[o] = 255;
        cand[o + 1] = 10;
        cand[o + 2] = 10;
        cand[o + 3] = 255;
      }
    }

    const res = evaluateVisualParity(ref, cand, w, h);
    // Global MS-SSIM & median deltaE remain deceptively high — proving why global metrics alone cheat!
    assert.ok(res.msSsim >= 0.94, `Global MS-SSIM should remain high (${res.msSsim})`);
    assert.ok(res.deltaE.median <= 0.1, `Median dE2000 should remain near 0 (${res.deltaE.median})`);
    // 16x16 tile-grid worst-tile immediately catches it and fails Gate 3!
    assert.ok(res.tileGrid.min < 0.30, `Worst tile SSIM should collapse (${res.tileGrid.min})`);
    assert.equal(res.checks.tileMinSsim, false);
    assert.equal(res.pass, false);
    // Worst tile coordinates accurately locate the corrupted error box [32..58, 32..58]
    assert.ok(res.tileGrid.worstTile.x >= 32 && res.tileGrid.worstTile.x < 58, `Worst tile X=${res.tileGrid.worstTile.x} outside box`);
    assert.ok(res.tileGrid.worstTile.y >= 32 && res.tileGrid.worstTile.y < 58, `Worst tile Y=${res.tileGrid.worstTile.y} outside box`);

    // Verify 4-panel visual diff PNG encodes & decodes cleanly at 4*w x h
    const diffPng = renderComparisonPng(ref, cand, w, h, res);
    const dec = decodePNG(diffPng);
    assert.equal(dec.width, w * 4);
    assert.equal(dec.height, h);
  });

  it('catches a 6% broken region via 16x16 tile-grid p5 SSIM (< 0.80)', () => {
    const w = 256, h = 256;
    const ref = renderSyntheticScene(w, h);
    const cand = new Uint8Array(ref);
    // 64x64 broken patch = 6.25% of image (16 full tiles out of 256)
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const o = (y * w + x) * 4;
        cand[o] = 240; cand[o + 1] = 20; cand[o + 2] = 220;
      }
    }
    const res = evaluateVisualParity(ref, cand, w, h);
    assert.ok(res.tileGrid.p5 < 0.50, `Expected tile p5 SSIM to fail (${res.tileGrid.p5})`);
    assert.equal(res.checks.tileP5Ssim, false);
    assert.equal(res.pass, false);
  });

  it('Sobel Edge-IoU tolerates 1px AA shift (>= 0.95) and rejects shifted (< 0.90) & flipY (< 0.30) silhouettes', () => {
    const w = 256, h = 256;
    const ref = renderSyntheticScene(w, h, { sphereShiftX: 16 });
    const shift1px = renderSyntheticScene(w, h, { sphereShiftX: 17 });
    const shiftedBig = renderSyntheticScene(w, h, { sphereShiftX: -28 });
    const flippedY = renderSyntheticScene(w, h, { sphereShiftX: 16, flipY: true });

    const aaRes = computeSobelEdgeIoU(ref, shift1px, w, h);
    assert.ok(aaRes.edgeIoU >= 0.95, `1px AA shift should pass Edge-IoU (got ${aaRes.edgeIoU})`);

    const bigRes = computeSobelEdgeIoU(ref, shiftedBig, w, h);
    assert.ok(bigRes.edgeIoU < 0.90, `Shifted foreground silhouette should fail Gate 3 Edge-IoU < 0.90 (got ${bigRes.edgeIoU})`);

    const flipRes = computeSobelEdgeIoU(ref, flippedY, w, h);
    assert.ok(flipRes.edgeIoU < 0.30, `Vertically flipped (flipY bug) scene should collapse Edge-IoU < 0.30 (got ${flipRes.edgeIoU})`);
  });

  it('detects pure-black radiometry failures and animated motion liveness', () => {
    const w = 64, h = 64;
    const black = new Uint8Array(w * h * 4);
    for (let i = 3; i < black.length; i += 4) black[i] = 255;
    const rad = analyzeRadiometry(black, w, h);
    assert.equal(rad.pureBlack, true);
    assert.equal(rad.flatBlank, true);

    const f0 = renderSyntheticScene(w, h, { sphereShiftX: 0 });
    const f1 = renderSyntheticScene(w, h, { sphereShiftX: 6 });
    assert.equal(computeMotionDelta(f0, f0, w, h).alive, false);
    assert.equal(computeMotionDelta(f0, f1, w, h).alive, true);
  });
});

describe('gelatin-convert.mjs — Repo Compatibility Auditor & Non-Destructive Converter', () => {
  it('audits & dry-run converts a ProcThreeTree-style Vite repo without mutating user source', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-conv-proc-'));
    try {
      fs.mkdirSync(path.join(tmp, 'src'), { recursive: true });
      fs.writeFileSync(path.join(tmp, 'package.json'), JSON.stringify({
        name: 'proc-tree-fixture',
        dependencies: { three: '^0.175.0', vite: '^6.0.0' },
      }, null, 2));
      const origVite = `import { defineConfig } from 'vite';\nexport default defineConfig({\n  plugins: [],\n});\n`;
      fs.writeFileSync(path.join(tmp, 'vite.config.js'), origVite);
      fs.writeFileSync(path.join(tmp, 'src/shaders.js'), [
        `import * as THREE from 'three';`,
        `import { OrbitControls } from 'three/addons/controls/OrbitControls.js';`,
        `// import * as IGNORED from 'three';`,
        `THREE.ShaderChunk.begin_vertex = '#include <begin_vertex>';`,
        `export function build(renderer) {`,
        `  const rt = new THREE.WebGLRenderTarget(256, 256, { count: 2 });`,
        `  const mat = new THREE.MeshStandardMaterial();`,
        `  mat.onBeforeCompile = (shader) => { shader.uniforms.uTime = { get value() { return 1; } }; };`,
        `  const sm = new THREE.ShaderMaterial({});`,
        `  const attr = new THREE.InstancedBufferAttribute(new Float32Array(12), 3);`,
        `  const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(), mat, 4);`,
        `  mesh.customDepthMaterial = sm;`,
        `  renderer.readRenderTargetPixels(rt, 0, 0, 1, 1, new Uint8Array(4));`,
        `  return { rt, attr, mesh, OrbitControls };`,
        `}`,
      ].join('\n'));

      const audit = auditThreeRepo(tmp);
      assert.equal(audit.bundler.type, 'vite');
      assert.equal(audit.specifierBuckets['three'], 1);
      assert.equal(audit.specifierBuckets['three/addons/*'], 1);
      assert.equal(audit.needsGlslBridge, true);
      const featureIds = new Set(audit.features.map((f) => f.id));
      for (const expected of ['shaderChunkMutation', 'onBeforeCompile', 'shaderMaterial', 'customDepthDistanceMaterial', 'renderTarget', 'readRenderTargetPixels', 'instancing', 'loadersAndControls']) {
        assert.ok(featureIds.has(expected), `Missing detected feature: ${expected}`);
      }
      assert.ok(audit.warnings.some((w) => w.includes('readRenderTargetPixels')));
      const reportText = formatAuditReport(audit);
      assert.ok(reportText.includes('proc-tree-fixture'));
      assert.ok(reportText.includes('gelatin-glsl-bridge'));

      // Dry-run alias mode must NOT touch disk
      const dryRes = convertThreeRepo(tmp, { mode: 'alias', dryRun: true });
      assert.equal(dryRes.strategy, 'vite-alias-plugin');
      assert.equal(dryRes.changes.length, 1);
      assert.equal(dryRes.changes[0].written, false);
      assert.ok(dryRes.changes[0].diff.includes('@gelatin/three-bridge/vite-plugin'));
      assert.equal(fs.readFileSync(path.join(tmp, 'vite.config.js'), 'utf8'), origVite);

      // Live alias mode creates backup and is idempotent on second run
      const liveRes = convertThreeRepo(tmp, { mode: 'alias', dryRun: false });
      assert.equal(liveRes.changes[0].written, true);
      assert.ok(fs.existsSync(path.join(tmp, 'vite.config.js.gelatin-backup')));
      const secondRun = convertThreeRepo(tmp, { mode: 'alias', dryRun: false });
      assert.equal(secondRun.changes[0].action, 'noop');

      // Idiomatic dry-run rewrites real imports but leaves commented import alone
      const idioRes = convertThreeRepo(tmp, { mode: 'idiomatic', dryRun: true });
      assert.equal(idioRes.changes.length, 1);
      assert.ok(idioRes.changes[0].diff.includes(`'@gelatin/three-bridge'`));
      assert.ok(idioRes.changes[0].diff.includes(`'@gelatin/three-bridge/addons/controls/OrbitControls.js'`));
      const rewrote = rewriteSourceIdiomatic(fs.readFileSync(path.join(tmp, 'src/shaders.js'), 'utf8'));
      assert.ok(rewrote.content.includes(`// import * as IGNORED from 'three';`));
      assert.equal(rewrote.syncReadbacks, 1);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('audits & patches a tokyo-platform-style WebGPU/TSL + vanilla HTML importmap fixture', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-conv-tokyo-'));
    try {
      fs.writeFileSync(path.join(tmp, 'index.html'), `<!doctype html><html><head><title>Tokyo</title></head><body><script type="module" src="./main.ts"></script></body></html>`);
      fs.writeFileSync(path.join(tmp, 'main.ts'), [
        `import * as THREE from 'three/webgpu';`,
        `import { texture3D, Fn } from 'three/tsl';`,
        `import { encode } from 'gputex/three';`,
        `class CustomLighting extends THREE.PhysicalLightingModel {}`,
        `const device = renderer.backend.device;`,
        `const ext = new THREE.ExternalTexture(gpuTex);`,
        `const vol = new THREE.Data3DTexture(buf, 16, 16, 16);`,
        `const qm = new THREE.QuadMesh(new THREE.MeshStandardNodeMaterial());`,
        `await renderer.resolveTimestampsAsync('render');`,
      ].join('\n'));

      const audit = auditThreeRepo(tmp);
      assert.equal(audit.bundler.type, 'html-importmap');
      assert.equal(audit.specifierBuckets['three/webgpu'], 1);
      assert.equal(audit.specifierBuckets['three/tsl'], 1);
      assert.equal(audit.specifierBuckets['gputex/three'], 1);
      assert.equal(audit.needsTwoTierTsl, true);
      const ids = new Set(audit.features.map((f) => f.id));
      for (const expected of ['rawGpuDeviceInterop', 'data3DTexture', 'customTslLightingOrQuad', 'tslNodeMaterial', 'timestampQueries']) {
        assert.ok(ids.has(expected), `Missing detected feature: ${expected}`);
      }

      const conv = convertThreeRepo(tmp, { mode: 'alias', dryRun: true });
      assert.equal(conv.strategy, 'html-importmap');
      assert.ok(conv.changes[0].diff.includes('"three/webgpu"'));
      assert.ok(conv.changes[0].diff.includes('"three/tsl"'));
      const patched = patchImportMapHtml(fs.readFileSync(path.join(tmp, 'index.html'), 'utf8'));
      assert.equal(patched.changed, true);
      assert.ok(patched.content.includes('<script type="importmap">'));

      // Verify patchViteConfigContent handles defineConfig(() => ({...})) too
      const fnVite = `import { defineConfig } from 'vite';\nexport default defineConfig(() => ({\n  base: './',\n}));\n`;
      const pv = patchViteConfigContent(fnVite);
      assert.equal(pv.changed, true);
      assert.ok(pv.content.includes('gelatinThreeBridge({ strictNoStockThree: true })'));
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('gelatin-verify-convert.mjs — Gates 1, 2, 3, 4 & 5 Pure Evaluators & VM Harness', () => {
  it('Gate 1 init script traps unowned WebGL2 contexts, stock-three leaks, and tracks GPU VRAM bytes', async () => {
    const mockCtx = {
      performance: {
        getEntriesByType: () => [
          { name: 'http://127.0.0.1:5173/node_modules/three/build/three.module.js' },
          { name: 'http://127.0.0.1:5173/node_modules/@gelatin/three-bridge/src/index.mjs' },
        ],
      },
      document: { scripts: [] },
      HTMLCanvasElement: function HTMLCanvasElement() {},
      GPUAdapter: function GPUAdapter() {},
      addEventListener() {},
    };
    mockCtx.HTMLCanvasElement.prototype.getContext = function getContext(type) { return { kind: type }; };
    mockCtx.GPUAdapter.prototype.requestDevice = async function requestDevice() {
      return {
        addEventListener() {},
        createBuffer(desc) { return { size: desc.size, destroy() {} }; },
        createTexture(desc) { return { desc, destroy() {} }; },
      };
    };
    mockCtx.globalThis = mockCtx;

    vm.runInNewContext(buildGate1ProvenanceScript({ role: 'candidate' }), mockCtx);

    // Create an unowned WebGL2 context
    const canvas = Object.assign(Object.create(mockCtx.HTMLCanvasElement.prototype), { width: 1280, height: 720 });
    canvas.getContext('webgl2');

    // Allocate and destroy GPU resources
    const adapter = Object.create(mockCtx.GPUAdapter.prototype);
    const dev = await adapter.requestDevice();
    const b1 = dev.createBuffer({ size: 1024 * 1024 });
    const t1 = dev.createTexture({ size: [256, 256, 1], format: 'rgba8unorm' });
    assert.equal(mockCtx.__GELATIN_VERIFY_PROVENANCE__.gpuResources.liveBufferBytes, 1048576);
    assert.equal(mockCtx.__GELATIN_VERIFY_PROVENANCE__.gpuResources.liveTextureBytes, 256 * 256 * 4);
    b1.destroy();
    t1.destroy();
    assert.equal(mockCtx.__GELATIN_VERIFY_PROVENANCE__.gpuResources.liveBufferBytes, 0);
    assert.equal(mockCtx.__GELATIN_VERIFY_PROVENANCE__.gpuResources.liveTextureBytes, 0);

    const leaked = mockCtx.__GELATIN_VERIFY_PROVENANCE__.detectStockThreeLeaks();
    assert.equal(leaked.length, 1);
    assert.ok(leaked[0].includes('node_modules/three'));

    // Hard fail when stock Three leaked or unowned WebGL2 created
    const badGate1 = evaluateGate1Provenance(
      { contexts: mockCtx.__GELATIN_VERIFY_PROVENANCE__.contexts, leakedStockThreeUrls: leaked },
      { activeBackend: 'gelatin-webgpu', drawCalls: { fastPath: 10 } },
    );
    assert.equal(badGate1.pass, false);
    assert.equal(badGate1.checks.noStockThreeLeak, false);
    assert.equal(badGate1.checks.noUnownedGpuContext, false);

    // Pass when clean Gelatin WebGPU provenance
    const goodGate1 = evaluateGate1Provenance(
      { contexts: [{ hostKind: 'HTMLCanvasElement', type: 'webgpu', ownedByGelatin: true }], leakedStockThreeUrls: [] },
      { activeBackend: 'gelatin-webgpu', drawCalls: { fastPath: 80, tsl: 10, glslBridge: 10, syncBake: 0 } },
    );
    assert.equal(goodGate1.pass, true);
    assert.equal(goodGate1.drawCallBreakdown.fastPathPct, 80);
    assert.equal(goodGate1.drawCallBreakdown.glslBridgePct, 10);
  });

  it('Gate 2 lockstep script yields bit-identical PRNG & exact integer-frame virtual clock across Ref & Cand', async () => {
    const makeSandbox = () => {
      let realNow = 100;
      const box = {
        Math: Object.create(Math),
        Date: { now: () => 1700000000000 },
        performance: { now: () => (realNow += 5) },
        setTimeout: () => 1,
        clearTimeout: () => {},
      };
      box.globalThis = box;
      vm.runInNewContext(buildGate2LockstepScript({ seed: 0x12345678, defaultDtMs: 1000 / 60 }), box);
      return box;
    };

    const refBox = makeSandbox();
    const candBox = makeSandbox();
    const refSeq = Array.from({ length: 10 }, () => refBox.Math.random());
    const candSeq = Array.from({ length: 10 }, () => candBox.Math.random());
    assert.deepEqual(candSeq, refSeq);

    refBox.__gelatinFreezeClock(0);
    candBox.__gelatinFreezeClock(0);

    let refTicks = 0, candTicks = 0;
    const refLoop = () => { refTicks++; refBox.requestAnimationFrame(refLoop); };
    const candLoop = () => { candTicks++; candBox.requestAnimationFrame(candLoop); };
    refBox.requestAnimationFrame(refLoop);
    candBox.requestAnimationFrame(candLoop);

    const rStep = await refBox.__gelatinStepFrames(60, 1000 / 60);
    const cStep = await candBox.__gelatinStepFrames(60, 1000 / 60);
    assert.equal(refTicks, 60);
    assert.equal(candTicks, 60);
    assert.equal(rStep.virtualPerfMs, 1000);
    assert.equal(cStep.virtualPerfMs, 1000);
    assert.equal(refBox.performance.now(), candBox.performance.now());
    assert.equal(refBox.Date.now(), candBox.Date.now());
  });

  it('Gates 3, 4 & 5 evaluators verify structural parity, antipodal pose parity, 5x5 raycast, leaks, and ABBA stats', () => {
    const structOk = evaluateStructuralParity(
      { drawnTriangles: 100000, visibleMeshes: 42, cameraViewProj: new Array(16).fill(1), worldAABB: { min: [-5, 0, -5], max: [5, 10, 5] }, passClasses: { opaque: 40, alpha: 2 } },
      { drawnTriangles: 100050, visibleMeshes: 42, cameraViewProj: new Array(16).fill(1 + 1e-7), worldAABB: { min: [-5, 0, -5], max: [5, 10, 5] }, passClasses: { opaque: 40, alpha: 2 } },
    );
    assert.equal(structOk.pass, true);
    assert.equal(structOk.evaluatedCount, 5);

    const structBad = evaluateStructuralParity(
      { drawnTriangles: 100000, visibleMeshes: 42 },
      { drawnTriangles: 95000, visibleMeshes: 41 },
    );
    assert.equal(structBad.pass, false);
    assert.equal(structBad.checks.drawnTriangles, false);
    assert.equal(structBad.checks.visibleMeshes, false);

    // Antipodal quaternion q === -q passes Gate 4 pose parity
    const poseOk = evaluateCameraPoseParity(
      { cameraPosition: [1, 2, 3], cameraQuaternion: [0, 0.70710678, 0, 0.70710678] },
      { cameraPosition: [1.00001, 2, 3], cameraQuaternion: [0, -0.70710678, 0, -0.70710678] },
    );
    assert.equal(poseOk.pass, true);

    const rayOk = evaluateRaycasterParity(
      [{ hit: true, objectName: 'trunk', instanceId: 3, distance: 12.345 }],
      [{ hit: true, objectName: 'trunk', instanceId: 3, distance: 12.3454 }],
    );
    assert.equal(rayOk.pass, true);

    const rayBad = evaluateRaycasterParity(
      [{ hit: true, objectName: 'trunk', instanceId: 3, distance: 12.345 }],
      [{ hit: true, objectName: 'leaf', instanceId: 3, distance: 12.345 }],
    );
    assert.equal(rayBad.pass, false);

    assert.equal(evaluateLeakCheck({ liveBufferBytes: 10e6, liveTextureBytes: 20e6 }, { liveBufferBytes: 10.2e6, liveTextureBytes: 20e6 }).pass, true);
    assert.equal(evaluateLeakCheck({ liveBufferBytes: 10e6, liveTextureBytes: 20e6 }, { liveBufferBytes: 25e6, liveTextureBytes: 20e6 }).pass, false);

    const abba = aggregateAbbaReceipt([
      { role: 'reference', label: 'Ref_A1', gpuMs: [8.0, 8.2, 8.4], cpuMs: [4.0, 4.1], coldBootMs: 1200, maxStartupGapMs: 90, drawCalls: 400, triangles: 200000, jsHeapMiB: 90, vramMiB: 180 },
      { role: 'candidate', label: 'Cand_B1', gpuMs: [2.0, 2.1, 2.2], cpuMs: [1.0, 1.1], coldBootMs: 950, maxStartupGapMs: 35, drawCalls: 12, triangles: 200000, jsHeapMiB: 62, vramMiB: 120 },
      { role: 'candidate', label: 'Cand_B2', gpuMs: [2.0, 2.1, 2.1], cpuMs: [1.0, 1.0], coldBootMs: 940, maxStartupGapMs: 32, drawCalls: 12, triangles: 200000, jsHeapMiB: 62, vramMiB: 120 },
      { role: 'reference', label: 'Ref_A2', gpuMs: [8.1, 8.3, 8.5], cpuMs: [4.1, 4.2], coldBootMs: 1210, maxStartupGapMs: 95, drawCalls: 400, triangles: 200000, jsHeapMiB: 92, vramMiB: 180 },
    ]);
    assert.deepEqual(abba.schedule, ['Ref_A1', 'Cand_B1', 'Cand_B2', 'Ref_A2']);
    assert.ok(abba.speedup.gpuMedianRatio >= 3.8 && abba.speedup.gpuMedianRatio <= 4.1);
    assert.equal(abba.candidate.drawCalls, 12);
    assert.equal(abba.pass, true);
  });

  it('Hard audit gate rejects visually identical frames when any shader, console, or WebGPU error is logged', () => {
    const ref = renderSyntheticScene(128, 128);
    const vis = evaluateVisualParity(ref, ref, 128, 128);
    assert.equal(vis.pass, true);

    const cleanGate = evaluateAuditGate({ visual: vis, errors: [], webgpuUncapturedErrors: [] });
    assert.equal(cleanGate.pass, true);
    assert.deepEqual(cleanGate.missedChecks, []);

    // Reproduces ProcThreeTree Bark: 0.995 MS-SSIM visual match MUST FAIL when Naga reports UnknownVariable("objectNormal")!
    const shaderErrGate = evaluateAuditGate({
      visual: vis,
      errors: [{ type: 'console.error', text: 'GLSL->WGSL compile failed: UnknownVariable("objectNormal")' }],
    });
    assert.equal(shaderErrGate.pass, false);
    assert.equal(shaderErrGate.checks.zeroErrors, false);
    assert.equal(shaderErrGate.checks.zeroShaderErrors, false);
    assert.ok(shaderErrGate.missedChecks.includes('zeroShaderErrors'));

    const webgpuErrGate = evaluateAuditGate({
      visual: vis,
      webgpuUncapturedErrors: ['Validation error: bind group layout mismatch'],
    });
    assert.equal(webgpuErrGate.pass, false);
    assert.equal(webgpuErrGate.checks.zeroWebgpuErrors, false);

    // Verify error classifier buckets
    const cls = classifyAuditErrors([
      { type: 'console.error', text: 'GLSL->WGSL compile failed' },
      { type: 'webgpu-uncaptured', text: 'WGSL validation error' },
      { type: 'window-error', text: 'ReferenceError: x is not defined' },
    ]);
    assert.equal(cls.total, 3);
    assert.equal(cls.shaderErrorCount, 2);
    assert.equal(cls.webgpuErrorCount, 1);
    assert.equal(cls.consoleErrorCount, 1);
    assert.equal(cls.pageErrorCount, 1);
  });

  it('Honest performance evaluator separates 48-frame batch, single-frame, CPU submit, and paced rAF (never fakes rAF speedup)', () => {
    // Reproduces Kōenji sunset: both hold ~60 FPS paced rAF, yet Gelatin batch (9.32 ms) is 2.53x slower than Three.js (3.68 ms)
    const abba = aggregateAbbaReceipt([
      {
        role: 'reference', label: 'T1',
        batchMsPerFrame: 3.80, batchCpuMsPerFrame: 1.25,
        singleFrameMsSamples: [5.8, 5.9, 6.0, 6.1], cpuSubmitMsSamples: [1.2, 1.3, 1.3, 1.4],
        pacedRaf: { draws: 120, fps: 59.9, intervalsOver25ms: 0 }, startupMs: 7740, errors: [],
      },
      {
        role: 'candidate', label: 'G1',
        batchMsPerFrame: 8.97, batchCpuMsPerFrame: 8.85,
        singleFrameMsSamples: [14.4, 14.5, 14.7, 14.9], cpuSubmitMsSamples: [9.3, 9.5, 9.5, 9.7],
        pacedRaf: { draws: 120, fps: 59.7, intervalsOver25ms: 2 }, startupMs: 17490, errors: [],
      },
      {
        role: 'candidate', label: 'G2',
        batchMsPerFrame: 9.67, batchCpuMsPerFrame: 9.55,
        singleFrameMsSamples: [14.3, 14.6, 14.6, 15.0], cpuSubmitMsSamples: [9.2, 9.5, 9.6, 9.8],
        pacedRaf: { draws: 120, fps: 60.0, intervalsOver25ms: 1 }, startupMs: 17510, errors: [],
      },
      {
        role: 'reference', label: 'T2',
        batchMsPerFrame: 3.56, batchCpuMsPerFrame: 1.30,
        singleFrameMsSamples: [5.7, 5.9, 6.0, 6.2], cpuSubmitMsSamples: [1.2, 1.3, 1.3, 1.4],
        pacedRaf: { draws: 120, fps: 60.1, intervalsOver25ms: 0 }, startupMs: 8850, errors: [],
      },
    ]);

    assert.equal(abba.methodology, 'honest-gpu-fenced-v2');
    assert.equal(abba.pass, true);
    assert.equal(abba.reference.batchMsPerFrame, 3.68);
    assert.equal(abba.candidate.batchMsPerFrame, 9.32);
    // G/T > 1 honestly shows Gelatin is 2.53x slower on batch despite both pacing at 60 FPS!
    assert.ok(Math.abs(abba.speedup.batchRatioGT - 2.533) < 0.01, `Expected G/T ~2.533, got ${abba.speedup.batchRatioGT}`);
    assert.equal(abba.reference.cpuSubmitMs, 1.3);
    assert.equal(abba.candidate.cpuSubmitMs, 9.5);
    assert.equal(abba.candidate.pacedRaf.intervalsOver25ms, 3);
    assert.equal(abba.reference.pacedRaf.intervalsOver25ms, 0);

    // Any error during candidate ABBA run must fail Gate 5
    const failedAbba = aggregateAbbaReceipt([
      { role: 'reference', label: 'T1', batchMsPerFrame: 4.0, errors: [] },
      { role: 'candidate', label: 'G1', batchMsPerFrame: 3.0, errors: [{ type: 'console.error', text: 'GLSL->WGSL compile failed' }] },
    ]);
    assert.equal(failedAbba.pass, false);
    assert.equal(failedAbba.zeroErrors, false);

    // Pure helpers sanity
    assert.equal(countIntervalsOver([0, 16.6, 33.2, 62.0, 78.6, 110.0], 25), 2);
    const stats = summarizeTimingSamples([1, 2, 3, 4, 5]);
    assert.equal(stats.median, 3);
    assert.equal(stats.mean, 3);
  });

  it('Gate 1 + Gate 2 VM harness invokes real WebGL2 fenceSync + WebGPU queue wait and separates batch vs paced rAF', async () => {
    let realClockMs = 0;
    let fenceCalls = 0, deleteSyncCalls = 0, queueWaits = 0, rafCounter = 0;
    const rafGaps = [16.6, 16.6, 32.0, 16.6, 16.6, 29.0, 16.6, 16.6, 16.6, 16.6, 16.6, 16.6];

    const box = {
      Math: Object.create(Math),
      Date: { now: () => 1700000000000 },
      performance: { now: () => realClockMs, getEntriesByType: () => [] },
      console: { error: () => {} },
      document: { scripts: [] },
      HTMLCanvasElement: function HTMLCanvasElement() {},
      GPUAdapter: function GPUAdapter() {},
      addEventListener() {},
      setTimeout: (fn, ms) => { if (ms === 0) Promise.resolve().then(fn); return 1; },
      clearTimeout: () => {},
      requestAnimationFrame: (cb) => {
        const gap = rafGaps[rafCounter % rafGaps.length];
        rafCounter++;
        realClockMs += gap;
        Promise.resolve().then(() => cb(realClockMs));
        return rafCounter;
      },
      cancelAnimationFrame: () => {},
    };
    box.HTMLCanvasElement.prototype.getContext = function getContext(type) {
      if (type === 'webgl2') {
        return {
          SYNC_GPU_COMMANDS_COMPLETE: 0x9117,
          TIMEOUT_EXPIRED: 0x911b,
          CONDITION_SATISFIED: 0x911c,
          fenceSync() { fenceCalls++; return { id: fenceCalls }; },
          flush() {},
          clientWaitSync() { realClockMs += 2.0; return 0x911c; },
          deleteSync() { deleteSyncCalls++; },
          finish() {},
        };
      }
      return { kind: type };
    };
    box.GPUAdapter.prototype.requestDevice = async function requestDevice() {
      return {
        queue: {
          async onSubmittedWorkDone() { queueWaits++; realClockMs += 1.5; },
        },
        addEventListener() {},
        createBuffer: (d) => ({ size: d.size, destroy() {} }),
        createTexture: (d) => ({ desc: d, destroy() {} }),
      };
    };
    box.globalThis = box;

    vm.runInNewContext(buildGate1ProvenanceScript({ role: 'candidate' }), box);
    vm.runInNewContext(buildGate2LockstepScript({ seed: 1592606784, defaultDtMs: 1000 / 60 }), box);

    // Create both a WebGL2 context and a WebGPU device to exercise both explicit fences
    const canvas = Object.create(box.HTMLCanvasElement.prototype);
    canvas.getContext('webgl2');
    const adapter = Object.create(box.GPUAdapter.prototype);
    await adapter.requestDevice();

    // Trap console.error shader failure
    box.console.error('GLSL->WGSL compile failed: UnknownVariable("objectNormal")');
    assert.equal(box.__GELATIN_VERIFY_PROVENANCE__.shaderErrors.length, 1);

    // Simulated app render loop: 0.8 ms CPU work inside render()
    const loop = () => {
      realClockMs += 0.8;
      box.requestAnimationFrame(loop);
    };
    box.requestAnimationFrame(loop);

    const res = await box.__gelatinMeasureHonestTiming({
      warmupFrames: 4,
      pacedFrames: 12,
      batchFrames: 8,
      singleFrames: 8,
    });

    assert.ok(fenceCalls >= 10, `Expected WebGL2 fenceSync calls, got ${fenceCalls}`);
    assert.equal(deleteSyncCalls, fenceCalls, 'Every WebGL2 fenceSync must be deleted');
    assert.ok(queueWaits >= 10, `Expected WebGPU queue waits, got ${queueWaits}`);
    assert.equal(res.batchFrames, 8);
    assert.equal(res.singleFrameMsSamples.length, 8);
    assert.equal(res.cpuSubmitMsSamples.length, 8);
    // Batch cost (8 * 0.8 + 2.0 + 1.5) / 8 = ~1.238 ms/frame — completely unpolluted by 16.6 ms rAF pacing!
    assert.ok(res.batchMsPerFrame < 2.0, `Batch ms/frame must NOT include 16.6ms rAF waits (got ${res.batchMsPerFrame})`);
    assert.ok(Math.abs(res.batchCpuMsPerFrame - 0.8) < 0.05, `Expected ~0.8ms batch CPU submit, got ${res.batchCpuMsPerFrame}`);
    assert.ok(Math.abs(res.cpuSubmitMsSamples[0] - 0.8) < 0.05);
    assert.ok(Math.abs(res.singleFrameMsSamples[0] - 4.3) < 0.05, `Expected 0.8 + 2.0 + 1.5 = 4.3ms single-frame, got ${res.singleFrameMsSamples[0]}`);
    assert.equal(res.pacedRaf.draws, 12);
    assert.equal(res.pacedRaf.intervalsOver25ms, 2);
  });

  it('Wave A1 Behavioral UI Journey Gate verifies non-blank panels, real pixel changes after interaction, zero swallowed errors, and valid non-blank exports', () => {
    const W = 64, H = 64;
    const before = renderSyntheticScene(W, H, { sphereShiftX: 0 });
    const afterMoved = renderSyntheticScene(W, H, { sphereShiftX: 10 });
    const blankTransparent = new Uint8Array(W * H * 4);
    const flatGrey = new Uint8Array(W * H * 4);
    for (let i = 0; i < flatGrey.length; i += 4) { flatGrey[i] = 128; flatGrey[i + 1] = 128; flatGrey[i + 2] = 128; flatGrey[i + 3] = 255; }

    const validPng1 = encodePNG(before, W, H);
    const validPng2 = encodePNG(afterMoved, W, H);
    const blankPng = encodePNG(blankTransparent, W, H);
    const validGlb = new Uint8Array(32);
    const dv = new DataView(validGlb.buffer);
    dv.setUint32(0, 0x46546c67, true); // 'glTF'
    dv.setUint32(4, 2, true);          // version 2
    dv.setUint32(8, 32, true);         // byteLength

    // 1. Healthy interactive journey PASSES
    const good = evaluateBehavioralJourneys([
      {
        name: 'rig-push-interaction',
        width: W,
        height: H,
        beforeRgba: before,
        afterRgba: afterMoved,
        consoleErrors: [],
        pageErrors: [],
        uiErrors: [],
      },
      {
        name: 'sprite-export-dialog',
        width: W,
        height: H,
        panelRgba: before,
        requireDistinctPayloads: true,
        exportedPayloads: [
          { name: 'frame-0.png', kind: 'png', bytes: validPng1 },
          { name: 'frame-1.png', kind: 'png', bytes: validPng2 },
          { name: 'tree.glb', kind: 'glb', bytes: validGlb },
        ],
      },
    ]);
    assert.equal(good.pass, true, `Expected valid journeys to pass: ${JSON.stringify(good.failures)}`);
    assert.equal(good.summary.passed, 2);

    // 2. Blank sprite dialog, no-op Push button, swallowed UI error banner, and blank/identical exports ALL FAIL
    const bad = evaluateBehavioralJourneys([
      { name: 'blank-sprite-dialog', width: W, height: H, panelRgba: blankTransparent },
      { name: 'flat-grey-panel', width: W, height: H, panelRgba: flatGrey },
      { name: 'noop-push-button', width: W, height: H, beforeRgba: before, afterRgba: before },
      { name: 'swallowed-shader-error', width: W, height: H, panelRgba: before, uiStatusText: 'GPU preview unavailable' },
      {
        name: 'corrupt-and-duplicate-exports',
        width: W,
        height: H,
        panelRgba: before,
        requireDistinctPayloads: true,
        exportedPayloads: [
          { name: 'blank.png', kind: 'png', bytes: blankPng },
          { name: 'bad.glb', kind: 'glb', bytes: new Uint8Array(20) },
        ],
      },
    ]);
    assert.equal(bad.pass, false);
    assert.equal(bad.summary.failed, 5);
    assert.ok(bad.failures.some((f) => f.journey === 'blank-sprite-dialog' && f.check === 'panelNonBlank'));
    assert.ok(bad.failures.some((f) => f.journey === 'flat-grey-panel' && f.check === 'panelNonBlank'));
    assert.ok(bad.failures.some((f) => f.journey === 'noop-push-button' && f.check === 'actionChangedPixels'));
    assert.ok(bad.failures.some((f) => f.journey === 'swallowed-shader-error' && f.check === 'zeroErrors'));
    assert.ok(bad.failures.some((f) => f.journey === 'corrupt-and-duplicate-exports' && f.check === 'exportsValid'));
  });
});
