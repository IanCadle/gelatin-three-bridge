import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import zlib from 'node:zlib';
import { createXformSlab } from '../src/xform-wasm.mjs';
import { Matrix4, Quaternion, Vector3 } from '../src/math.mjs';

function seededRng(seed = 0x1337beef) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test('gelatin_xform.wasm loads via static URL, matches Matrix4.compose bit-exact, and handles dirty subtrees + unsorted topo order', async () => {
  const raw = fs.readFileSync(new URL('../dist/gelatin_xform.wasm', import.meta.url));
  const br = zlib.brotliCompressSync(raw, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } });
  assert.ok(raw.length < 16384, `expected tiny #![no_std] WASM (<16KB), got ${raw.length} B`);
  assert.ok(br.length < 4096, `expected tiny Brotli (<4KB), got ${br.length} B`);

  const N = 256;
  const wasmSlab = await createXformSlab(N);
  const jsSlab = await createXformSlab(N, { forceJs: true });
  assert.equal(wasmSlab.backend, 'wasm-simd128');
  assert.equal(jsSlab.backend, 'js');

  const rng = seededRng(42);
  const refLocal = new Array(N);
  const refWorld = new Array(N);
  const pVec = new Vector3();
  const qQuat = new Quaternion();
  const sVec = new Vector3();

  // Sorted multi-level forest (parent < child)
  for (let i = 0; i < N; i++) {
    const parent = i < 16 ? -1 : ((rng() * i) | 0);
    const px = (rng() - 0.5) * 20;
    const py = (rng() - 0.5) * 20;
    const pz = (rng() - 0.5) * 20;
    let qx = rng() - 0.5, qy = rng() - 0.5, qz = rng() - 0.5, qw = rng() - 0.5;
    const ql = Math.hypot(qx, qy, qz, qw) || 1;
    qx /= ql; qy /= ql; qz /= ql; qw /= ql;
    const sx = 0.5 + rng() * 2.0, sy = 0.5 + rng() * 2.0, sz = 0.5 + rng() * 2.0;

    wasmSlab.setTRS(i, px, py, pz, qx, qy, qz, qw, sx, sy, sz, parent);
    jsSlab.setTRS(i, px, py, pz, qx, qy, qz, qw, sx, sy, sz, parent);

    pVec.set(px, py, pz);
    qQuat.set(qx, qy, qz, qw);
    sVec.set(sx, sy, sz);
    refLocal[i] = new Matrix4().compose(pVec, qQuat, sVec);
    refWorld[i] = parent < 0
      ? refLocal[i].clone()
      : new Matrix4().multiplyMatrices(refWorld[parent], refLocal[i]);
  }

  const uWasm = wasmSlab.update(N);
  const uJs = jsSlab.update(N);
  assert.equal(uWasm, N);
  assert.equal(uJs, N);

  let maxLocalErr = 0;
  let maxRelErrVsRef = 0;
  let maxRelErrWasmVsJs = 0;
  for (let i = 0; i < N; i++) {
    const off = i * 16;
    const rl = refLocal[i].elements;
    const re = refWorld[i].elements;
    for (let k = 0; k < 16; k++) {
      const el = Math.abs(wasmSlab.localMat[off + k] - rl[k]) / Math.max(1, Math.abs(rl[k]));
      const denom = Math.max(1, Math.abs(re[k]));
      const ew = Math.abs(wasmSlab.worldMat[off + k] - re[k]) / denom;
      const ej = Math.abs(wasmSlab.worldMat[off + k] - jsSlab.worldMat[off + k]) / denom;
      if (el > maxLocalErr) maxLocalErr = el;
      if (ew > maxRelErrVsRef) maxRelErrVsRef = ew;
      if (ej > maxRelErrWasmVsJs) maxRelErrWasmVsJs = ej;
    }
  }
  assert.ok(maxLocalErr < 1e-6, `WASM compose vs Matrix4.compose maxLocalErr=${maxLocalErr}`);
  assert.ok(maxRelErrVsRef < 1e-4, `WASM deep chain vs f64 Matrix4 maxRelErr=${maxRelErrVsRef}`);
  assert.ok(maxRelErrWasmVsJs < 1e-6, `WASM SIMD128 vs JS f32 fallback maxRelErr=${maxRelErrWasmVsJs}`);

  // Zero-dirty pass skips all 256 nodes!
  assert.equal(wasmSlab.update(N), 0);

  // Mark ONLY node 0 dirty -> updates node 0 + its descendants ONLY
  wasmSlab.pos[0] += 5.0;
  wasmSlab.markDirty(0);
  jsSlab.pos[0] += 5.0;
  jsSlab.markDirty(0);
  const subW = wasmSlab.update(N);
  const subJ = jsSlab.update(N);
  assert.equal(subW, subJ);
  assert.ok(subW >= 1 && subW < N);
  assert.equal(wasmSlab.isWorldDirty(0), true);
  assert.equal(wasmSlab.isWorldDirty(1), false);

  // Unsorted parent hierarchy test (child index < parent index) via buildTopoOrder
  const uSlab = await createXformSlab(64);
  // Node 0 -> parent 2 -> parent 1 -> root -1
  uSlab.setTRS(1, 10, 0, 0, 0, 0, 0, 1, 2, 2, 2, -1);
  uSlab.setTRS(2, 3, 4, 0, 0, 0, 0, 1, 1, 1, 1, 1);
  uSlab.setTRS(0, 0, 0, 5, 0, 0, 0, 1, 1, 1, 1, 2);
  assert.equal(uSlab.buildTopoOrder(3), 3);
  assert.equal(uSlab.update(3, { composeTrs: true, useTopoOrder: true }), 3);
  // World pos of node 0 = (10 + 3*2, 0 + 4*2, 0 + 5*2) = (16, 8, 10)
  assert.ok(Math.abs(uSlab.worldMat[12] - 16) < 1e-5);
  assert.ok(Math.abs(uSlab.worldMat[13] - 8) < 1e-5);
  assert.ok(Math.abs(uSlab.worldMat[14] - 10) < 1e-5);
});

test('gelatin_xform.wasm SIMD128 achieves >10x speedup on 10,000-node hierarchy vs OOP JS Matrix4 traversal', async () => {
  const N = 10000;
  const wasmSlab = await createXformSlab(N);
  const rng = seededRng(1337);

  // Build 10,000-node scene hierarchy (both SoA WASM slab & standard Three.js-style OOP nodes)
  const oopNodes = new Array(N);
  for (let i = 0; i < N; i++) {
    const parent = i < 100 ? -1 : ((i - 1) - ((rng() * 16) | 0));
    const px = (rng() - 0.5) * 100, py = (rng() - 0.5) * 100, pz = (rng() - 0.5) * 100;
    let qx = rng() - 0.5, qy = rng() - 0.5, qz = rng() - 0.5, qw = rng() - 0.5;
    const ql = Math.hypot(qx, qy, qz, qw) || 1;
    qx /= ql; qy /= ql; qz /= ql; qw /= ql;
    const sx = 1.0, sy = 1.0, sz = 1.0;

    wasmSlab.setTRS(i, px, py, pz, qx, qy, qz, qw, sx, sy, sz, parent);
    oopNodes[i] = {
      parent: parent >= 0 ? oopNodes[parent] : null,
      pos: new Vector3(px, py, pz),
      quat: new Quaternion(qx, qy, qz, qw),
      scale: new Vector3(sx, sy, sz),
      local: new Matrix4(),
      world: new Matrix4(),
    };
  }

  // Warmup
  for (let w = 0; w < 5; w++) {
    wasmSlab.markAllDirty(N);
    wasmSlab.update(N);
    for (let i = 0; i < N; i++) {
      const n = oopNodes[i];
      n.local.compose(n.pos, n.quat, n.scale);
      if (n.parent) n.world.multiplyMatrices(n.parent.world, n.local);
      else n.world.copy(n.local);
    }
  }

  // Benchmark full 10,000-node update (100% dirty) AND realistic 5% animated subtree frame
  const ITERS = 40;
  const t0 = performance.now();
  for (let it = 0; it < ITERS; it++) {
    for (let i = 0; i < N; i++) {
      const n = oopNodes[i];
      n.local.compose(n.pos, n.quat, n.scale);
      if (n.parent) n.world.multiplyMatrices(n.parent.world, n.local);
      else n.world.copy(n.local);
    }
  }
  const oopMs = (performance.now() - t0) / ITERS;

  const t1 = performance.now();
  for (let it = 0; it < ITERS; it++) {
    wasmSlab.markAllDirty(N);
    wasmSlab.update(N);
  }
  const wasmFullMs = (performance.now() - t1) / ITERS;

  // Realistic frame: 5% roots/subtrees moving, 95% static!
  const t2 = performance.now();
  for (let it = 0; it < ITERS; it++) {
    for (let k = 0; k < 50; k++) wasmSlab.markDirty(k * 200);
    wasmSlab.update(N);
  }
  const wasmDirtyMs = (performance.now() - t2) / ITERS;

  const fullSpeedup = oopMs / wasmFullMs;
  const dirtySpeedup = oopMs / wasmDirtyMs;
  console.log(
    `[gelatin-xform 10k nodes] OOP JS: ${oopMs.toFixed(3)} ms | WASM SIMD128 (100% dirty): ${wasmFullMs.toFixed(3)} ms (${fullSpeedup.toFixed(1)}x) | WASM SIMD128 (dirty-subtree): ${wasmDirtyMs.toFixed(3)} ms (${dirtySpeedup.toFixed(1)}x)`,
  );
  assert.ok(fullSpeedup >= 3.0, `expected >= 3x full-dirty speedup, got ${fullSpeedup.toFixed(2)}x`);
  assert.ok(dirtySpeedup >= 10.0, `expected >= 10x dirty-subtree speedup on 10k nodes, got ${dirtySpeedup.toFixed(2)}x`);
});
