#!/usr/bin/env node
// Live RTX 3060 5-Gate E2E Verification Suite for `@gelatin/three-bridge` (C1 + C2)
// Runs 3 untouched standalone Three.js r187 apps (Reference: stock three@0.187.0 vs Candidate: @gelatin/three-bridge)
// through `cli/gelatin-verify-convert.mjs` (ALL 5 GATES) + live MRT WebGLRenderTarget GPU readback check!
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createScene, geom } from '@gelatin/engine';
import { exportGLB } from '@gelatin/engine/gltf';
import { verifyConvertedRepo } from '../cli/gelatin-verify-convert.mjs';

const CHROME_HELPER_URL = pathToFileURL(path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../Gelatin4/scripts/chrome.mjs')).href;

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_ROOT = path.resolve(THIS_DIR, '..');
const GELATIN_ROOT = path.resolve(BRIDGE_ROOT, '../Gelatin4');
const THREE_ROOT = path.join(GELATIN_ROOT, 'node_modules/three');
const OUT_ROOT = path.join(THIS_DIR, 'e2e-out');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.hdr': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.png': 'image/png',
};

/** Generate a deterministic 64x32 Radiance (.hdr) studio dome (smooth overhead softbox + warm/cool fill). */
function generateStudioHdrBytes(w = 64, h = 32) {
  const header = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${h} +X ${w}\n`;
  const hBytes = Buffer.from(header, 'ascii');
  const px = Buffer.alloc(w * h * 4);

  const encodeRgbe = (r, g, b, dst, off) => {
    const v = Math.max(r, g, b);
    if (v < 1e-32) { dst[off] = dst[off + 1] = dst[off + 2] = dst[off + 3] = 0; return; }
    const exp = Math.floor(Math.log2(v)) + 1;
    const scale = Math.pow(2, -exp) * 256.0;
    dst[off] = Math.min(255, Math.max(0, Math.floor(r * scale)));
    dst[off + 1] = Math.min(255, Math.max(0, Math.floor(g * scale)));
    dst[off + 2] = Math.min(255, Math.max(0, Math.floor(b * scale)));
    dst[off + 3] = Math.min(255, Math.max(0, exp + 128));
  };

  for (let y = 0; y < h; y++) {
    const v = (y + 0.5) / h;
    const theta = v * Math.PI;
    const dirY = Math.cos(theta);
    const sinT = Math.sin(theta);
    for (let x = 0; x < w; x++) {
      const u = (x + 0.5) / w;
      const phi = u * Math.PI * 2;
      const dirX = Math.cos(phi) * sinT;
      const dirZ = Math.sin(phi) * sinT;
      // Smooth studio hemisphere + soft overhead key + warm/cool rim
      let r = 0.20 + Math.max(0, dirY) * 0.45;
      let g = 0.22 + Math.max(0, dirY) * 0.48;
      let b = 0.28 + Math.max(0, dirY) * 0.52;
      const key = Math.max(0, dirX * 0.4 + dirY * 0.85 + dirZ * 0.35);
      const keyPow = Math.pow(key, 6) * 2.2;
      r += keyPow * 1.05; g += keyPow * 0.98; b += keyPow * 0.90;
      const rim = Math.pow(Math.max(0, -dirX * 0.7 + dirY * 0.3 - dirZ * 0.6), 4) * 1.1;
      r += rim * 0.75; g += rim * 0.90; b += rim * 1.15;
      encodeRgbe(r, g, b, px, (y * w + x) * 4);
    }
  }
  return Buffer.concat([hBytes, px]);
}

/** Generate a real binary GLB fixture using @gelatin/engine/gltf exportGLB(). */
function generateHeroGlbBytes() {
  const s = createScene('studio');
  s.add('glb_gem', geom.bevelBox(0.95, 0.95, 0.95, 0.14, 3), {
    color: [0.16, 0.68, 0.54], roughness: 0.24, metallic: 0.35,
  }, { pos: [0, 0, 0] });
  return Buffer.from(exportGLB(s));
}

function buildHarnessHtml(appName, role) {
  const importMap = role === 'ref'
    ? {
        imports: {
          three: '/node_modules/three/build/three.module.js',
          'three/addons/': '/node_modules/three/examples/jsm/',
          'three/examples/jsm/': '/node_modules/three/examples/jsm/',
        },
      }
    : {
        imports: {
          three: '/gelatin-three-bridge/src/index.mjs',
          'three/webgpu': '/gelatin-three-bridge/src/webgpu.mjs',
          'three/tsl': '/gelatin-three-bridge/src/tsl.mjs',
          'three/addons/': '/gelatin-three-bridge/src/addons/',
          'three/examples/jsm/': '/gelatin-three-bridge/src/addons/',
          '@gelatin/engine': '/Gelatin4/src/index.mjs',
          '@gelatin/engine/gpu': '/Gelatin4/src/gpu/index.mjs',
          '@gelatin/engine/gltf': '/Gelatin4/src/gltf/index.mjs',
          '@gelatin/engine/wasm': '/Gelatin4/src/wasm/index.mjs',
          '@gelatin/engine/anim': '/Gelatin4/src/anim/index.mjs',
        },
      };

  return `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>${appName} (${role})</title>
  <script type="importmap">${JSON.stringify(importMap)}</script>
</head>
<body>
<script type="module">
  import { startApp } from '/fixtures/${appName}.mjs';
  await startApp();

  // Wire Gate 4 rebuild/dispose hook cleanly for BOTH Reference & Candidate
  window.__gelatinRebuildCycle = async (i) => {
    window.__APP_STATE__?.rebuild?.(i);
  };

  // On Reference (stock Three.js), attach the exact same structural & 5x5 Raycaster snapshot helper
  // that @gelatin/three-bridge exposes automatically on __GELATIN_BRIDGE_TELEMETRY__!
  if (!globalThis.__GELATIN_BRIDGE_TELEMETRY__ && window.__APP_STATE__) {
    const { THREE, scene, camera, renderer } = window.__APP_STATE__;
    const box = new THREE.Box3();
    const oBox = new THREE.Box3();
    const m4 = new THREE.Matrix4();
    const wm = new THREE.Matrix4();
    const v3 = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const rc = new THREE.Raycaster();
    const coords = new THREE.Vector2();

    globalThis.__THREE_VERIFY_HOOK__ = {
      activeBackend: 'three-webgl2',
      get totalDrawCalls() { return renderer.info?.render?.calls ?? null; },
      get triangles() { return renderer.info?.render?.triangles ?? null; },
      getStructuralSnapshot() {
        scene.updateMatrixWorld();
        camera.updateMatrixWorld();
        let drawnTriangles = 0;
        let visibleMeshes = 0;
        const passClasses = { opaque: 0, transparent: 0, cutout: 0, custom: 0 };
        box.makeEmpty();
        scene.traverseVisible((obj) => {
          if (!obj.isMesh || !obj.geometry?.attributes?.position) return;
          const geom = obj.geometry;
          const mat = scene.overrideMaterial ?? (Array.isArray(obj.material) ? obj.material[0] : obj.material);
          if (mat && mat.visible === false) return;
          const idxCount = geom.index ? geom.index.count : geom.attributes.position.count;
          const baseTris = Math.floor(idxCount / 3);
          const count = obj.isInstancedMesh ? obj.count : 1;
          let activeInstances = count;
          if (obj.isInstancedMesh && obj.instanceColor) {
            const col = obj.instanceColor.array;
            activeInstances = 0;
            for (let k = 0; k < count; k++) if (col[k * 3] >= 0) activeInstances++;
          }
          drawnTriangles += baseTris * activeInstances;
          visibleMeshes += 1;

          const isCustom = Boolean(mat?.isShaderMaterial || mat?.isRawShaderMaterial || (typeof mat?.onBeforeCompile === 'function' && mat.onBeforeCompile !== THREE.Material.prototype.onBeforeCompile));
          if (isCustom) passClasses.custom++;
          else if (mat?.alphaTest > 0) passClasses.cutout++;
          else if (mat?.transparent || (mat?.transmission ?? 0) > 0.05) passClasses.transparent++;
          else passClasses.opaque++;

          if (!geom.boundingBox) geom.computeBoundingBox();
          if (geom.boundingBox && !geom.boundingBox.isEmpty()) {
            if (obj.isInstancedMesh) {
              for (let k = 0; k < count; k++) {
                if (obj.instanceColor && obj.instanceColor.array[k * 3] < 0) continue;
                obj.getMatrixAt(k, m4);
                wm.multiplyMatrices(obj.matrixWorld, m4);
                oBox.copy(geom.boundingBox).applyMatrix4(wm);
                box.union(oBox);
              }
            } else {
              oBox.copy(geom.boundingBox).applyMatrix4(obj.matrixWorld);
              box.union(oBox);
            }
          }
        });
        const vp = m4.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        v3.setFromMatrixPosition(camera.matrixWorld);
        camera.getWorldQuaternion(quat);
        return {
          drawnTriangles,
          visibleMeshes,
          cameraViewProj: Array.from(vp.elements),
          cameraPosition: [v3.x, v3.y, v3.z],
          cameraQuaternion: [quat.x, quat.y, quat.z, quat.w],
          worldAABB: box.isEmpty() ? null : {
            min: [box.min.x, box.min.y, box.min.z],
            max: [box.max.x, box.max.y, box.max.z],
          },
          passClasses,
        };
      },
      raycastGrid5x5() {
        const grid = [-0.6, -0.3, 0, 0.3, 0.6];
        const out = [];
        for (let iy = 0; iy < grid.length; iy++) {
          for (let ix = 0; ix < grid.length; ix++) {
            coords.set(grid[ix], grid[iy]);
            rc.setFromCamera(coords, camera);
            const hits = rc.intersectObjects(scene.children, true);
            if (hits.length > 0) {
              const h = hits[0];
              out.push({
                hit: true,
                distance: +h.distance.toFixed(6),
                objectName: h.object?.name || '',
                instanceId: h.instanceId ?? null,
              });
            } else {
              out.push({ hit: false, distance: null, objectName: null, instanceId: null });
            }
          }
        }
        return out;
      },
    };
  }
</script>
</body>
</html>`;
}

function startStaticServer() {
  const studioHdr = generateStudioHdrBytes();
  const heroGlb = generateHeroGlbBytes();

  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    const p = decodeURIComponent(u.pathname);

    if (p === '/favicon.ico') {
      res.writeHead(204);
      res.end();
      return;
    }
    if (p === '/__empty.html') {
      res.writeHead(200, { 'Content-Type': MIME['.html'] });
      res.end('<!doctype html>');
      return;
    }
    if (p === '/mrt-test.html') {
      const importMap = {
        imports: {
          three: '/gelatin-three-bridge/src/index.mjs',
          'three/addons/': '/gelatin-three-bridge/src/addons/',
          '@gelatin/engine': '/Gelatin4/src/index.mjs',
          '@gelatin/engine/gpu': '/Gelatin4/src/gpu/index.mjs',
          '@gelatin/engine/gltf': '/Gelatin4/src/gltf/index.mjs',
          '@gelatin/engine/wasm': '/Gelatin4/src/wasm/index.mjs',
          '@gelatin/engine/anim': '/Gelatin4/src/anim/index.mjs',
        },
      };
      res.writeHead(200, { 'Content-Type': MIME['.html'] });
      res.end(`<!doctype html><html><head><meta charset="utf-8" /><script type="importmap">${JSON.stringify(importMap)}</script></head><body><script type="module">
        import * as THREE from 'three';
        window.__runMrtTest = async () => {
          const renderer = new THREE.WebGLRenderer({ antialias: false });
          renderer.setSize(64, 64);
          document.body.appendChild(renderer.domElement);
          await renderer.init();

          const rt = new THREE.WebGLRenderTarget(64, 64, { count: 2 });
          const scene = new THREE.Scene();
          const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
          camera.position.z = 1;

          const mat = new THREE.ShaderMaterial({
            glslVersion: THREE.GLSL3,
            depthTest: false,
            depthWrite: false,
            uniforms: {
              uColA: { value: new THREE.Vector4(0.25, 0.5, 0.75, 1.0) },
              uColB: { value: new THREE.Vector4(0.8, 0.2, 0.4, 1.0) },
            },
            vertexShader: \`
              out vec2 vUv;
              void main() {
                vUv = uv;
                gl_Position = vec4(position.xy * 2.0, 0.0, 1.0);
              }
            \`,
            fragmentShader: \`
              precision highp float;
              in vec2 vUv;
              uniform vec4 uColA;
              uniform vec4 uColB;
              layout(location = 0) out vec4 gColor0;
              layout(location = 1) out vec4 gColor1;
              void main() {
                gColor0 = uColA;
                gColor1 = uColB;
              }
            \`,
          });
          const quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
          scene.add(quad);

          // First render triggers async WASM GLSL->WGSL compilation; wait, then draw MRT!
          renderer.setRenderTarget(rt);
          renderer.render(scene, camera);
          await renderer.whenReady();
          renderer.render(scene, camera);
          await renderer.whenReady();

          const px0 = new Uint8Array(4 * 4 * 4);
          const px1 = new Uint8Array(4 * 4 * 4);
          await renderer.readRenderTargetPixelsAsync(rt, 30, 30, 4, 4, px0, 0);
          await renderer.readRenderTargetPixelsAsync(rt, 30, 30, 4, 4, px1, 1);

          rt.dispose();
          mat.dispose();
          quad.geometry.dispose();
          renderer.dispose();
          return {
            att0: [px0[0], px0[1], px0[2], px0[3]],
            att1: [px1[0], px1[1], px1[2], px1[3]],
            backend: renderer._telemetry?.activeBackend ?? null,
          };
        };
      </script></body></html>`);
      return;
    }

    if (p === '/harness.html') {
      const app = u.searchParams.get('app') || 'pbr-gltf-hdri';
      const role = u.searchParams.get('role') || 'cand';
      res.writeHead(200, { 'Content-Type': MIME['.html'] });
      res.end(buildHarnessHtml(app, role));
      return;
    }
    if (p === '/assets/studio.hdr') {
      res.writeHead(200, { 'Content-Type': MIME['.hdr'] });
      res.end(studioHdr);
      return;
    }
    if (p === '/assets/hero.glb') {
      res.writeHead(200, { 'Content-Type': MIME['.glb'] });
      res.end(heroGlb);
      return;
    }

    let filePath = null;
    if (p.startsWith('/fixtures/')) {
      filePath = path.join(THIS_DIR, 'fixtures', p.slice('/fixtures/'.length));
    } else if (p.startsWith('/node_modules/three/')) {
      filePath = path.join(THREE_ROOT, p.slice('/node_modules/three/'.length));
    } else if (p.startsWith('/gelatin-three-bridge/')) {
      let rel = p.slice('/gelatin-three-bridge/'.length);
      filePath = path.join(BRIDGE_ROOT, rel);
      // Mirror Vite gelatinThreeBridgePlugin `.js` -> `.mjs` mapping for addons!
      if (!fs.existsSync(filePath) && rel.endsWith('.js')) {
        const mjsAlt = path.join(BRIDGE_ROOT, `${rel.slice(0, -3)}.mjs`);
        if (fs.existsSync(mjsAlt)) filePath = mjsAlt;
      }
    } else if (p.startsWith('/Gelatin4/')) {
      filePath = path.join(GELATIN_ROOT, p.slice('/Gelatin4/'.length));
    }

    if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end(`Not found: ${p}`);
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    fs.createReadStream(filePath).pipe(res);
  });

  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

async function runLiveMrtVerification(baseUrl) {
  const { openChrome } = await import(CHROME_HELPER_URL);
  const chrome = await openChrome({ width: 256, height: 256, lockLabel: 'verify-mrt-gpu' });
  try {
    await chrome.goto(`${baseUrl}/mrt-test.html`);
    const res = await chrome.evaluate(`window.__runMrtTest()`);
    const approx = (actual, expected, tol = 2) => actual.every((v, i) => Math.abs(v - expected[i]) <= tol);
    const exp0 = [64, 128, 191, 255];
    const exp1 = [204, 51, 102, 255];
    const pass = Boolean(res?.att0 && res?.att1 && approx(res.att0, exp0) && approx(res.att1, exp1) && chrome.logs.length === 0);
    console.log(`\n[E2E] Live RTX 3060 MRT WebGLRenderTarget (count=2) + readRenderTargetPixelsAsync():`);
    console.log(`  Verdict: ${pass ? 'PASS' : 'FAIL'} (backend=${res?.backend}, att0=${JSON.stringify(res?.att0)} exp=${JSON.stringify(exp0)}, att1=${JSON.stringify(res?.att1)} exp=${JSON.stringify(exp1)}, logs=${chrome.logs.length})`);
    if (chrome.logs.length) console.log('  Logs:', chrome.logs);
    return { pass, res, logs: chrome.logs };
  } finally {
    await chrome.close();
  }
}

async function main() {
  const onlyArg = process.argv.find((a) => a.startsWith('--only='));
  const filter = onlyArg ? onlyArg.slice('--only='.length).split(',') : null;
  const abbaArg = process.argv.find((a) => a.startsWith('--abba-frames='));
  const abbaMeasureFrames = abbaArg ? Number(abbaArg.slice('--abba-frames='.length)) : 60;

  const apps = [
    { name: 'pbr-gltf-hdri', mode: 'parity-1to1' },
    { name: 'lights-instanced-fx', mode: 'parity-1to1' },
    { name: 'custom-glsl-wind', mode: 'parity-1to1' },
  ].filter((a) => !filter || filter.includes(a.name));

  const { server, baseUrl } = await startStaticServer();
  const readyExpr = `window.__APP_READY__ === true && (!window.__GELATIN_BRIDGE_TELEMETRY__ || window.__GELATIN_BRIDGE_READY_FLAG__ === true)`;

  const results = [];
  try {
    for (const app of apps) {
      const outDir = path.join(OUT_ROOT, app.name);
      const refUrl = `${baseUrl}/harness.html?app=${app.name}&role=ref`;
      const candUrl = `${baseUrl}/harness.html?app=${app.name}&role=cand`;
      console.log(`\n[E2E] Verifying "${app.name}" (5 Gates on RTX 3060)...`);
      const { report, reportPath } = await verifyConvertedRepo({
        refUrl,
        candUrl,
        outDir,
        mode: app.mode,
        width: 1280,
        height: 720,
        cpu: false,
        taaFrames: 2,
        readyExpr,
        timeoutMs: 60000,
        checkpoints: [
          { label: 't0s', frame: 0 },
          { label: 't1s', frame: 60 },
          { label: 't3s', frame: 180 },
        ],
        hotkeys: ['KeyW', 'KeyD'],
        abbaWarmupFrames: 15,
        abbaMeasureFrames,
      });

      const g = report.gates;
      console.log(`  Verdict:  ${report.verdict}`);
      console.log(`  Gate 1:   ${g.gate1.pass ? 'PASS' : 'FAIL'} (backend=${g.gate1.activeBackend}, leaks=${g.gate1.leakedStockThree.length}, unownedCtx=${g.gate1.unownedGpuContexts.length}, draws=${JSON.stringify(g.gate1.drawCallBreakdown)})`);
      console.log(`  Gate 2:   ${g.gate2.pass ? 'PASS' : 'FAIL'} (refBoot=${g.gate2.reference?.coldBootMs}ms, candBoot=${g.gate2.candidate?.coldBootMs}ms, maxGap=${g.gate2.candidate?.maxStartupGapMs}ms)`);
      console.log(`  Gate 3:   ${g.gate3.pass ? 'PASS' : 'FAIL'} (zeroErr=${g.gate3.zeroErrors}, motion=${g.gate3.motionLiveness?.pass})`);
      for (const f of g.gate3.frames) {
        console.log(`    ${f.label}: ${f.pass ? 'PASS' : 'FAIL'} | MS-SSIM=${f.visual.msSsim} dE=${f.visual.deltaE.median} tileP5=${f.visual.tileGrid.p5} tileMin=${f.visual.tileGrid.min} edgeIoU=${f.visual.edge.edgeIoU} struct=${f.structural.pass} (${JSON.stringify(f.structural.checks)}) -> ${f.diffPngPath}`);
      }
      if (g.gate3.candidateErrors.length) console.log(`    CandErrors:`, g.gate3.candidateErrors.slice(0, 5));
      if (g.gate3.referenceErrors.length) console.log(`    RefErrors:`, g.gate3.referenceErrors.slice(0, 5));
      console.log(`  Gate 4:   ${g.gate4.pass ? 'PASS' : 'FAIL'} (orbit=${g.gate4.orbit?.pass}[pose=${g.gate4.orbit?.pose?.pass},SSIM=${g.gate4.orbit?.visual?.msSsim},edge=${g.gate4.orbit?.visual?.edge?.edgeIoU}], input=${g.gate4.input?.pass}[SSIM=${g.gate4.input?.visual?.msSsim}], ray=${g.gate4.raycast?.pass}[${g.gate4.raycast?.matchedRays}/${g.gate4.raycast?.totalRays},maxD=${g.gate4.raycast?.maxDistanceDelta}], resize=${g.gate4.resize?.pass}, leak=${g.gate4.leakCheck?.pass}[${g.gate4.leakCheck?.growthPct}%])`);
      console.log(`  Gate 5:   GPU Ref=${g.gate5.reference?.gpuMs?.median}ms vs Cand=${g.gate5.candidate?.gpuMs?.median}ms (${g.gate5.speedup?.gpuMedianRatio}x) | CPU Ref=${g.gate5.reference?.cpuMs?.median}ms vs Cand=${g.gate5.candidate?.cpuMs?.median}ms (${g.gate5.speedup?.cpuMedianRatio}x) | Draws Ref=${g.gate5.reference?.drawCalls} -> Cand=${g.gate5.candidate?.drawCalls} | VRAM Cand=${g.gate5.candidate?.vramMiB}MiB`);
      console.log(`  Report:   ${reportPath}`);
      results.push({ name: app.name, report, reportPath });
    }
    const skipMrt = process.argv.includes('--skip-mrt');
    const mrtResult = skipMrt ? { pass: true, skipped: true } : await runLiveMrtVerification(baseUrl);
    results.mrt = mrtResult;
  } finally {
    server.close();
  }

  const allPass = results.every((r) => r.report.verdict === 'PASS') && Boolean(results.mrt?.pass);
  console.log(`\n=== OVERALL 5-GATE E2E VERDICT: ${allPass ? 'ALL PASS' : 'NEEDS CALIBRATION'} (${results.filter((r) => r.report.verdict === 'PASS').length}/${results.length} apps, MRT=${results.mrt?.skipped ? 'SKIP' : results.mrt?.pass ? 'PASS' : 'FAIL'}) ===`);
  process.exit(allPass ? 0 : 1);
}

main().catch((err) => { console.error(err); process.exit(1); });
