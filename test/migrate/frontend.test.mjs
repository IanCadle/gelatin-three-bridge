import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
  createMigrationProgram,
  loadTypeScript,
  resolveThreeTypesFile,
} from '../../src/migrate/frontend/ts-program.mjs';
import { buildSymbolTable } from '../../src/migrate/frontend/symbol-table.mjs';
import { analyzePassGraph } from '../../src/migrate/frontend/pass-graph-analyzer.mjs';
import {
  PatchOverlapError,
  PatchSet,
  applyTextPatches,
  rewriteFileImports,
} from '../../src/migrate/codegen/patch-emitter.mjs';
import {
  isForbiddenThreePackage,
  rewritePackageJson,
  rewriteProjectConfigFiles,
  rewriteTsConfig,
  rewriteViteConfig,
  scanLegacyBuildScriptsAndHtml,
} from '../../src/migrate/codegen/pkg-bundler-rewriter.mjs';

const SCRATCH_UPSTREAM =
  'C:\\Users\\ianca\\.gemini\\antigravity\\brain\\e48ae33c-850b-422d-bc86-48db556b0388\\scratch\\bridge-audit-upstream';

// ============================================================================
// 1. ts-program.mjs — Lazy TS 5.x Loader & @types/three Resolution
// ============================================================================

test('1. loadTypeScript() lazily loads TypeScript 5.x JS Compiler API', async () => {
  const ts = await loadTypeScript();
  assert.equal(typeof ts.createProgram, 'function');
  assert.equal(typeof ts.createSourceFile, 'function');
  assert.ok(ts.version.startsWith('5.'), `expected TS 5.x, got ${ts.version}`);
});

test('2. resolveThreeTypesFile() resolves core, webgpu, tsl, addons, and examples/jsm', () => {
  const core = resolveThreeTypesFile('three');
  const webgpu = resolveThreeTypesFile('three/webgpu');
  const tsl = resolveThreeTypesFile('three/tsl');
  const orbit = resolveThreeTypesFile('three/addons/controls/OrbitControls.js');
  const composer = resolveThreeTypesFile('three/examples/jsm/postprocessing/EffectComposer.js');

  assert.ok(core && core.endsWith('.d.ts'), `core: ${core}`);
  assert.ok(webgpu && webgpu.endsWith('three.webgpu.d.ts'), `webgpu: ${webgpu}`);
  assert.ok(tsl && tsl.endsWith('three.tsl.d.ts'), `tsl: ${tsl}`);
  assert.ok(orbit && orbit.endsWith('OrbitControls.d.ts'), `orbit: ${orbit}`);
  assert.ok(composer && composer.endsWith('EffectComposer.d.ts'), `composer: ${composer}`);
  assert.equal(resolveThreeTypesFile('not-three'), null);
});

test('3. createMigrationProgram() resolves cross-file plain-JS Three.js types via @types/three', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/math.js': `
        import * as T from 'three';
        export function makePoint(x, y, z) {
          return new T.Vector3(x, y, z);
        }
      `,
      'src/app.js': `
        import { makePoint } from './math.js';
        const p = makePoint(1, 2, 3);
        p.normalize();
        export { p };
      `,
    },
  });

  assert.equal(ctx.sourceFiles.length, 2);
  assert.equal(ctx.getSyntacticDiagnostics().length, 0);
  const sf = ctx.getSourceFile('src/app.js');
  assert.ok(sf);
});

test('4. createMigrationProgram() handles TS repos with three/webgpu, three/tsl, and .js -> .ts imports', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/util.ts': `
        import * as T from 'three';
        export function makeCam(): T.PerspectiveCamera {
          return new T.PerspectiveCamera(45, 1.77, 0.1, 100);
        }
      `,
      'src/main.ts': `
        import { NodeMaterial, QuadMesh, type WebGPURenderer } from 'three/webgpu';
        import { Fn, uv, vec4 } from 'three/tsl';
        import { makeCam } from './util.js';
        export function init(r: WebGPURenderer) {
          const cam = makeCam();
          cam.updateProjectionMatrix();
          const m = new NodeMaterial();
          m.fragmentNode = Fn(() => vec4(uv(), 0, 1))();
          return new QuadMesh(m);
        }
      `,
    },
  });

  assert.equal(ctx.sourceFiles.length, 2);
  assert.equal(ctx.getSyntacticDiagnostics().length, 0);
  const sym = buildSymbolTable(ctx);
  assert.ok(sym.methodCalls.some((m) => m.receiverType === 'PerspectiveCamera' && m.method === 'updateProjectionMatrix'));
  assert.ok(sym.tslCalls.some((c) => c.tslName === 'Fn'));
  assert.ok(sym.constructors.some((c) => c.threeType === 'QuadMesh' && c.tier === 'tier2'));
});

// ============================================================================
// 2. symbol-table.mjs — Imports, Disambiguation, Subclassing, Tier 1/2/3
// ============================================================================

test('5. buildSymbolTable() classifies namespace, named, addons, tsl, dynamic import, and require()', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/imports.js': `
        import * as T from 'three';
        import { WebGPURenderer } from 'three/webgpu';
        import { Fn, uniform } from 'three/tsl';
        import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
        export async function loadExtra() {
          const mod = await import('three/examples/jsm/loaders/GLTFLoader.js');
          const cjs = require('three');
          return { T, WebGPURenderer, Fn, uniform, OrbitControls, mod, cjs };
        }
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  assert.equal(sym.imports.length, 6);
  assert.deepEqual(
    sym.imports.map((i) => [i.family, i.kind]),
    [
      ['three-core', 'namespace'],
      ['three-webgpu', 'named'],
      ['three-tsl', 'named'],
      ['three-addons', 'named'],
      ['three-addons', 'dynamic'],
      ['three-core', 'require'],
    ],
  );
});

test('6. buildSymbolTable() disambiguates THREE.Vector3.set() vs Map.set(), Set.add() vs Scene.add(), and plain objects', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/disambig.js': `
        import * as T from 'three';
        const vec = new T.Vector3();
        vec.set(1, 2, 3);
        const scene = new T.Scene();
        const mesh = new T.Mesh(new T.BoxGeometry(1, 1, 1), new T.MeshStandardMaterial());
        scene.add(mesh);

        // Non-Three built-ins and custom objects with identical method names:
        const myMap = new Map();
        myMap.set('a', 1);
        myMap.clear();
        const mySet = new Set();
        mySet.add(42);
        const custom = { set(x) { return x; }, add(y) { return y; }, clone() { return this; } };
        custom.set(9);
        custom.add(10);
        custom.clone();
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  const setCalls = sym.methodCalls.filter((c) => c.method === 'set');
  assert.equal(setCalls.length, 1, `expected only Vector3.set, got ${JSON.stringify(setCalls)}`);
  assert.equal(setCalls[0].receiverType, 'Vector3');
  assert.equal(setCalls[0].receiverText, 'vec');
  assert.equal(setCalls[0].tier, 'tier1');

  const addCalls = sym.methodCalls.filter((c) => c.method === 'add');
  assert.equal(addCalls.length, 1, `expected only Scene.add, got ${JSON.stringify(addCalls)}`);
  assert.equal(addCalls[0].receiverType, 'Scene');
  assert.equal(addCalls[0].receiverText, 'scene');

  assert.equal(sym.methodCalls.filter((c) => c.method === 'clear' || c.method === 'clone').length, 0);
});

test('7. buildSymbolTable() resolves cross-file inferred Three.js return types in plain JS', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/factory.js': `
        import * as THREE from 'three';
        export function createOffset() {
          return new THREE.Vector3(0, 5, 0);
        }
        export function createMat() {
          return new THREE.Matrix4();
        }
      `,
      'src/consumer.js': `
        import { createOffset, createMat } from './factory.js';
        const v = createOffset();
        const m = createMat();
        v.set(3, 4, 5);
        v.applyMatrix4(m);
        const mMap = new Map();
        mMap.set('key', v);
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  const consumerCalls = sym.byFile['src/consumer.js'].methodCalls;
  assert.equal(consumerCalls.length, 2);
  assert.equal(consumerCalls[0].receiverType, 'Vector3');
  assert.equal(consumerCalls[0].method, 'set');
  assert.equal(consumerCalls[1].receiverType, 'Vector3');
  assert.equal(consumerCalls[1].method, 'applyMatrix4');
});

test('8. buildSymbolTable() tags Tier 1 constructors, static MathUtils calls, and namespace enums', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/scene.js': `
        import * as T from 'three';
        import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
        const cam = new T.PerspectiveCamera(50, 16 / 9, 0.1, 1000);
        const c = new T.Color(0x808080);
        const g = new T.InstancedMesh(new T.SphereGeometry(1), new T.MeshPhysicalMaterial({ side: T.DoubleSide }), 100);
        const l = new T.DirectionalLight(0xffffff, 2);
        const rad = T.MathUtils.degToRad(45);
        const ctrl = new OrbitControls(cam, document.createElement('canvas'));
        export { cam, c, g, l, rad, ctrl };
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  assert.equal(sym.byFile['src/scene.js'].highestTier, 'tier1');
  assert.ok(sym.constructors.some((c) => c.threeType === 'InstancedMesh' && c.tier === 'tier1'));
  assert.ok(sym.constructors.some((c) => c.threeType === 'OrbitControls' && c.tier === 'tier1'));
  assert.ok(sym.methodCalls.some((m) => m.receiverType === 'MathUtils' && m.method === 'degToRad' && m.tier === 'tier1'));
  assert.ok(sym.propertyAccesses.some((p) => p.property === 'DoubleSide' && p.isNamespaceMember && p.tier === 'tier1'));
});

test('9. buildSymbolTable() tags Tier 2 ShaderMaterial, onBeforeCompile, TSL Node slots, and setRenderTarget', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/shader.ts': `
        import * as T from 'three';
        import { MeshStandardNodeMaterial } from 'three/webgpu';
        import { Fn, uniform, uv, vec3 } from 'three/tsl';

        export function setup(renderer: T.WebGLRenderer) {
          const rt = new T.WebGLRenderTarget(512, 512);
          const sm = new T.ShaderMaterial({ vertexShader: '', fragmentShader: '' });
          const std = new T.MeshStandardMaterial();
          std.onBeforeCompile = (shader) => { shader.fragmentShader += ''; };
          const nm = new MeshStandardNodeMaterial();
          const tint = uniform(new T.Color(1, 0, 0));
          nm.colorNode = Fn(() => vec3(uv(), 1).mul(tint))();
          renderer.setRenderTarget(rt);
          return { sm, std, nm };
        }
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  assert.equal(sym.byFile['src/shader.ts'].highestTier, 'tier2');
  assert.ok(sym.constructors.some((c) => c.threeType === 'WebGLRenderTarget' && c.tier === 'tier2'));
  assert.ok(sym.constructors.some((c) => c.threeType === 'ShaderMaterial' && c.tier === 'tier2'));
  assert.ok(sym.constructors.some((c) => c.threeType === 'MeshStandardNodeMaterial' && c.tier === 'tier2'));
  assert.ok(sym.propertyAccesses.some((p) => p.property === 'onBeforeCompile' && p.isWrite && p.tier === 'tier2'));
  assert.ok(sym.propertyAccesses.some((p) => p.property === 'colorNode' && p.isWrite && p.tier === 'tier2'));
  assert.ok(sym.methodCalls.some((m) => m.receiverType === 'WebGLRenderer' && m.method === 'setRenderTarget' && m.tier === 'tier2'));
  assert.ok(sym.tslCalls.some((c) => c.tslName === 'uniform' && c.tier === 'tier2'));
});

test('10. buildSymbolTable() detects subclassing PhysicalLightingModel (tier3) and MeshStandardNodeMaterial (tier2)', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/materials.ts': `
        import { MeshStandardNodeMaterial, PhysicalLightingModel } from 'three/webgpu';

        export class StationLightingModel extends PhysicalLightingModel {
          direct(input: any, builder: any) { return super.direct(input, builder); }
        }

        export class StationNodeMaterial extends MeshStandardNodeMaterial {
          setupLightingModel() { return new StationLightingModel(); }
        }

        const mat = new StationNodeMaterial();
        mat.dispose();
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  const lm = sym.classes.find((c) => c.className === 'StationLightingModel');
  assert.ok(lm, 'expected StationLightingModel class entry');
  assert.equal(lm.baseThreeType, 'PhysicalLightingModel');
  assert.equal(lm.tier, 'tier3');

  const sm = sym.classes.find((c) => c.className === 'StationNodeMaterial');
  assert.ok(sm, 'expected StationNodeMaterial class entry');
  assert.equal(sm.baseThreeType, 'MeshStandardNodeMaterial');
  assert.equal(sm.tier, 'tier2');

  // Instance of user subclass resolves back to Three.js base type via TypeChecker!
  const disposeCall = sym.methodCalls.find((m) => m.method === 'dispose');
  assert.ok(disposeCall);
  assert.equal(disposeCall.userSubclass, 'StationNodeMaterial');
  assert.equal(disposeCall.receiverType, 'MeshStandardNodeMaterial');
});

test('11. buildSymbolTable() detects Tier 3 escape hatches (getContext, readRenderTargetPixels, >8 sampler ShaderMaterial)', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/heavy.ts': `
        import * as THREE from 'three';
        export function run(renderer: THREE.WebGLRenderer, rt: THREE.WebGLRenderTarget) {
          const gl = renderer.getContext();
          const buf = new Uint8Array(4);
          renderer.readRenderTargetPixels(rt, 0, 0, 1, 1, buf);
          const ocean = new THREE.ShaderMaterial({
            uniforms: {
              tDisp0: { value: null }, tDisp1: { value: null }, tDisp2: { value: null },
              tSlope0: { value: null }, tSlope1: { value: null }, tSlope2: { value: null },
              tCaustics: { value: null }, tRefl: { value: null }, tDepth: { value: null },
              tSkyEnv: { value: null },
            },
            vertexShader: '',
            fragmentShader: '',
          });
          return { gl, ocean };
        }
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  assert.equal(sym.byFile['src/heavy.ts'].highestTier, 'tier3');
  assert.ok(sym.tier3Sites.some((s) => s.kind === 'method' && s.method === 'getContext'));
  assert.ok(sym.tier3Sites.some((s) => s.kind === 'method' && s.method === 'readRenderTargetPixels'));
  const oceanCtor = sym.constructors.find((c) => c.threeType === 'ShaderMaterial');
  assert.equal(oceanCtor.tier, 'tier3');
  assert.equal(oceanCtor.samplerUniformCount, 10);
});

test('12. buildSymbolTable() handles union-typed TS targets and untyped JS parameter fallback without false positives', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/typed.ts': `
        import * as T from 'three';
        export function maybeSet(r: T.WebGLRenderer, target: T.RenderTarget | null) {
          if (target) target.setSize(100, 100);
          r.setRenderTarget(target);
        }
      `,
      'src/untyped.js': `
        import * as T from 'three';
        export function draw(renderer, bag) {
          const rt = new T.WebGLRenderTarget(64, 64);
          renderer.setRenderTarget(rt);
          bag.set('x', 1); // untyped 'any' calling generic 'set' MUST NOT false-positive!
        }
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  assert.ok(sym.byFile['src/typed.ts'].methodCalls.some((m) => m.receiverType === 'RenderTarget' && m.method === 'setSize'));
  const untypedCalls = sym.byFile['src/untyped.js'].methodCalls;
  assert.ok(untypedCalls.some((m) => m.method === 'setRenderTarget' && m.inferredFromAny === true && m.tier === 'tier2'));
  assert.equal(untypedCalls.filter((m) => m.method === 'set').length, 0);
});

// ============================================================================
// 3. pass-graph-analyzer.mjs — Ultra-Water, tokyo-platform, ProcThreeTree, Composer
// ============================================================================

test('13. analyzePassGraph() slices Ultra-Water OceanSim.js (MRT targets, Stockham FFT ping-pong, parity feedback)', async () => {
  const oceanFile = path.join(SCRATCH_UPSTREAM, 'Ultra-Water', 'src', 'water', 'OceanSim.js');
  const oceanCode = fs.existsSync(oceanFile)
    ? fs.readFileSync(oceanFile, 'utf8')
    : `
      import * as THREE from 'three';
      const N = 256, LOG_N = 8, CASCADE_LENGTHS = [600, 85, 12, 2.1];
      export class OceanSim {
        constructor(renderer) {
          this.renderer = renderer;
          this.parity = 0;
          const fft = { type: THREE.FloatType, depthBuffer: false, generateMipmaps: false };
          this.h0RT = new THREE.WebGLRenderTarget(N, N * 4, fft);
          const half = { ...fft, type: THREE.HalfFloatType, count: 2 };
          this.ping = new THREE.WebGLRenderTarget(N, N * 4, half);
          this.pong = new THREE.WebGLRenderTarget(N, N * 4, half);
          const out = { type: THREE.HalfFloatType, generateMipmaps: true, count: 2 };
          this.out = CASCADE_LENGTHS.map(() => [new THREE.WebGLRenderTarget(N, N, out), new THREE.WebGLRenderTarget(N, N, out)]);
          this.evolveMat = rawPass('', { uH0: { value: this.h0RT.texture } });
          this.fftMat = rawPass('', { uIn0: { value: null }, uIn1: { value: null } });
          this.assembleMat = rawPass('', { uIn0: { value: null }, uIn1: { value: null }, uPrev: { value: null } });
          this.quad = new FullscreenQuad(this.evolveMat);
        }
        update() {
          const r = this.renderer, q = this.quad;
          q.material = this.evolveMat;
          q.render(r, this.ping);
          let src = this.ping, dst = this.pong;
          const fu = this.fftMat.uniforms;
          q.material = this.fftMat;
          for (let dir = 0; dir < 2; dir++) {
            for (let s = 1; s <= LOG_N; s++) {
              fu.uSub.value = 1 << s;
              fu.uIn0.value = src.textures[0];
              fu.uIn1.value = src.textures[1];
              q.render(r, dst);
              [src, dst] = [dst, src];
            }
          }
          const au = this.assembleMat.uniforms;
          au.uIn0.value = src.textures[0];
          au.uIn1.value = src.textures[1];
          q.material = this.assembleMat;
          const next = this.parity ^ 1;
          for (let c = 0; c < this.out.length; c++) {
            au.uPrev.value = this.out[c][this.parity].textures[0];
            q.render(r, this.out[c][next]);
          }
          this.parity = next;
        }
      }
    `;

  const ctx = await createMigrationProgram({ files: { 'src/water/OceanSim.js': oceanCode } });
  const dag = analyzePassGraph(ctx);

  const tNames = dag.targets.map((t) => t.name);
  assert.ok(tNames.includes('this.h0RT'), `missing h0RT in ${tNames}`);
  assert.ok(tNames.includes('this.ping'), `missing ping in ${tNames}`);
  assert.ok(tNames.includes('this.pong'), `missing pong in ${tNames}`);
  assert.ok(tNames.includes('this.out'), `missing out in ${tNames}`);

  const ping = dag.targets.find((t) => t.name === 'this.ping');
  assert.equal(ping.mrtCount, 2, 'spread options should detect count: 2 MRT');

  const fftLoop = dag.pingPongLoops.find((l) => l.kind === 'fft-ping-pong');
  assert.ok(fftLoop, `expected fft-ping-pong loop, got ${JSON.stringify(dag.pingPongLoops)}`);
  assert.equal(fftLoop.mechanism, 'swap-destructuring');
  assert.ok(fftLoop.targets.some((id) => id.endsWith('::ping')));
  assert.ok(fftLoop.targets.some((id) => id.endsWith('::pong')));

  // Producer -> consumer edges: ping/pong -> assemble -> out, and out temporal feedback!
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::ping')));
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::out') && e.kind === 'feedback'));
});

test('14. analyzePassGraph() slices Ultra-Water PostFX.js (_pass/_blit helpers, adapt ping-pong, levels mip pyramid)', async () => {
  const postFile = path.join(SCRATCH_UPSTREAM, 'Ultra-Water', 'src', 'engine', 'PostFX.js');
  const postCode = fs.existsSync(postFile)
    ? fs.readFileSync(postFile, 'utf8')
    : `
      import * as THREE from 'three';
      const LEVELS = 6;
      export class PostFX {
        constructor(renderer) {
          this.renderer = renderer;
          this.mesh = new THREE.Mesh(new THREE.BufferGeometry());
          this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
          this.levels = [];
          for (let i = 0; i < LEVELS; i++) this.levels.push(new THREE.WebGLRenderTarget(1, 1));
          this.meterRT = new THREE.WebGLRenderTarget(32, 32);
          this.adapt = [0, 1].map(() => new THREE.WebGLRenderTarget(1, 1));
          this._cur = 0;
        }
        _pass(mat, target) {
          this.mesh.material = mat;
          this.renderer.setRenderTarget(target);
          this.renderer.render(this.mesh, this.camera);
        }
        _blit(mat, src, texel, target) {
          mat.uniforms.tSrc.value = src;
          this._pass(mat, target);
        }
        _meterExposure(hdr) {
          this._pass(this.matMeter, this.meterRT);
          this.matAdapt.uniforms.tSrc.value = this.meterRT.texture;
          this.matAdapt.uniforms.tPrev.value = this.adapt[this._cur].texture;
          this._cur ^= 1;
          this._pass(this.matAdapt, this.adapt[this._cur]);
        }
        render(hdrTexture) {
          const L = this.levels;
          this._meterExposure(hdrTexture);
          this._blit(this.matPre, hdrTexture, null, L[0]);
          for (let i = 1; i < LEVELS; i++) this._blit(this.matDown, L[i - 1].texture, null, L[i]);
          for (let i = LEVELS - 2; i >= 0; i--) this._blit(this.matUp, L[i + 1].texture, null, L[i]);
          this.matComp.uniforms.tBloom.value = L[0].texture;
          this.matComp.uniforms.tExp.value = this.adapt[this._cur].texture;
          this._pass(this.matComp, null);
        }
      }
    `;

  const ctx = await createMigrationProgram({ files: { 'src/engine/PostFX.js': postCode } });
  const dag = analyzePassGraph(ctx);

  assert.ok(dag.targets.some((t) => t.name === 'this.levels' && t.isArray));
  assert.ok(dag.targets.some((t) => t.name === 'this.meterRT'));
  assert.ok(dag.targets.some((t) => t.name === 'this.adapt' && t.isArray));

  assert.ok(dag.pingPongLoops.some((l) => l.kind === 'temporal-ping-pong' && l.targets.some((id) => id.endsWith('::adapt'))));
  assert.ok(dag.pingPongLoops.some((l) => l.kind === 'mip-pyramid' && l.targets.some((id) => id.endsWith('::levels'))));
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::meterRT')));
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::levels')));
  assert.ok(dag.passes.some((p) => p.writes.includes('screen') && p.reads.some((r) => r.targetId.endsWith('::levels'))));
});

test('15. analyzePassGraph() slices tokyo-platform optics.ts (makeTarget factory, QuadMesh, TAA ping-pong, blur cascade)', async () => {
  const opticsFile = path.join(SCRATCH_UPSTREAM, 'tokyo-platform', 'src', 'optics.ts');
  const opticsCode = fs.existsSync(opticsFile)
    ? fs.readFileSync(opticsFile, 'utf8')
    : `
      import * as T from 'three';
      import { NodeMaterial, QuadMesh, type WebGPURenderer } from 'three/webgpu';
      import { Fn, texture, textureLoad, uv, vec4, ivec2 } from 'three/tsl';
      function makeTarget(depthBuffer = false) {
        return new T.RenderTarget(1, 1, { depthBuffer });
      }
      export function optics(renderer: WebGPURenderer, camera: T.PerspectiveCamera, scene: T.Scene) {
        const frame = makeTarget(true);
        frame.depthTexture = new T.DepthTexture(1, 1, T.FloatType);
        const linearZ = new T.RenderTarget(1, 1);
        const taaHistory = [makeTarget(), makeTarget()];
        const blur = Array.from({ length: 5 }, () => makeTarget());
        const readLinearZ = () => textureLoad(linearZ.texture, ivec2(0, 0)).r;
        function quad(fn: any) { const m = new NodeMaterial(); m.fragmentNode = fn; return new QuadMesh(m); }
        const resolveZ = quad(Fn(() => vec4(texture(frame.depthTexture!, uv()).r, 0, 0, 1))());
        const aoPass = quad(Fn(() => vec4(readLinearZ(), 0, 0, 1))());
        const taaCurTex = texture(frame.texture);
        const taaHistTex = texture(taaHistory[0].texture);
        const taaPass = quad(Fn(() => taaCurTex.add(taaHistTex))());
        const downFrame = texture(frame.texture);
        const blurFirst = quad(Fn(() => downFrame)());
        const blurNext = quad(Fn(() => downFrame)());
        const film = quad(Fn(() => texture(blur[0].texture, uv()))());
        let taaIndex = 0;
        function renderWorld() {
          renderer.setRenderTarget(frame);
          renderer.render(scene, camera);
          renderer.setRenderTarget(linearZ);
          resolveZ.render(renderer);
          renderer.setRenderTarget(taaHistory[1 - taaIndex]);
          aoPass.render(renderer);
          taaCurTex.value = frame.texture;
          taaHistTex.value = taaHistory[taaIndex].texture;
          taaPass.render(renderer);
          taaIndex = 1 - taaIndex;
          let src = taaHistory[taaIndex];
          for (const rt of blur) {
            downFrame.value = src.texture;
            renderer.setRenderTarget(rt);
            (src === frame ? blurFirst : blurNext).render(renderer);
            src = rt;
          }
          renderer.setRenderTarget(null);
          film.render(renderer);
        }
        return { renderWorld };
      }
    `;

  const ctx = await createMigrationProgram({ files: { 'src/optics.ts': opticsCode } });
  const dag = analyzePassGraph(ctx);

  const tNames = dag.targets.map((t) => t.name);
  assert.ok(tNames.includes('frame'), `missing factory target frame in ${tNames}`);
  assert.ok(tNames.includes('linearZ'), `missing linearZ in ${tNames}`);
  assert.ok(tNames.includes('taaHistory'), `missing taaHistory in ${tNames}`);
  assert.ok(tNames.includes('blur'), `missing blur in ${tNames}`);

  const frameTarget = dag.targets.find((t) => t.name === 'frame');
  assert.equal(frameTarget.hasDepthTexture, true);

  assert.ok(dag.passes.some((p) => p.kind === 'quad-mesh' && p.materialOrQuad === 'resolveZ'));
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::frame') && e.attachment === 'depth'));
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::linearZ')));
  assert.ok(dag.pingPongLoops.some((l) => l.targets.some((id) => id.endsWith('::taaHistory')) && l.kind === 'temporal-ping-pong'));
  assert.ok(dag.pingPongLoops.some((l) => l.targets.some((id) => id.endsWith('::blur')) && l.kind === 'mip-pyramid'));
});

test('16. analyzePassGraph() slices ProcThreeTree foliage-pass.js (3-MRT WBOIT + depthTexture resolve)', async () => {
  const foliageFile = path.join(SCRATCH_UPSTREAM, 'ProcThreeTree', 'editor', 'foliage-pass.js');
  const foliageCode = fs.existsSync(foliageFile)
    ? fs.readFileSync(foliageFile, 'utf8')
    : `
      import * as T from 'three';
      function makeBuffers() {
        const target = new T.WebGLRenderTarget(1, 1, {
          count: 3,
          depthTexture: new T.DepthTexture(1, 1),
          type: T.HalfFloatType,
        });
        const resolve = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({
          uniforms: {
            colour: { value: target.textures[0] },
            weights: { value: target.textures[1] },
            wood: { value: target.textures[2] },
            woodDepth: { value: target.depthTexture },
          },
        }));
        return { target, resolve };
      }
      export function foliagePass(renderer) {
        let buffers;
        return function draw(scene, camera) {
          buffers ??= makeBuffers();
          const { target, resolve } = buffers;
          renderer.setRenderTarget(target);
          renderer.render(scene, camera);
          renderer.setRenderTarget(null);
          scene.add(resolve);
          renderer.render(scene, camera);
        };
      }
    `;

  const ctx = await createMigrationProgram({ files: { 'editor/foliage-pass.js': foliageCode } });
  const dag = analyzePassGraph(ctx);

  const target = dag.targets.find((t) => t.name === 'target');
  assert.ok(target, 'expected MRT target');
  assert.equal(target.mrtCount, 3);
  assert.equal(target.hasDepthTexture, true);
  assert.ok(dag.patterns.includes('mrt-wboit'), `expected mrt-wboit pattern, got ${JSON.stringify(dag.patterns)}`);
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::target') && e.attachment === 'depth'));
  assert.ok(dag.edges.some((e) => e.targetId.endsWith('::target') && e.attachment === 'color[0]'));
});

test('17. analyzePassGraph() tracks EffectComposer chains and sync/async readRenderTargetPixels readbacks', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/composer.ts': `
        import * as THREE from 'three';
        import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
        import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
        import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
        import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

        export async function build(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
          const composer = new EffectComposer(renderer);
          composer.addPass(new RenderPass(scene, camera));
          composer.addPass(new UnrealBloomPass(new THREE.Vector2(512, 512), 0.5, 0.4, 0.85));
          composer.addPass(new OutputPass());

          const queryRT = new THREE.WebGLRenderTarget(64, 1);
          const out = new Float32Array(256);
          await renderer.readRenderTargetPixelsAsync(queryRT, 0, 0, 64, 1, out);
          return composer;
        }
      `,
    },
  });

  const dag = analyzePassGraph(ctx);
  assert.equal(dag.composers.length, 1);
  assert.deepEqual(dag.composers[0].passes, ['RenderPass', 'UnrealBloomPass', 'OutputPass']);
  assert.ok(dag.patterns.includes('composer-chain'));
  assert.ok(dag.patterns.includes('async-readback'));
  assert.equal(dag.readbacks.length, 1);
  assert.equal(dag.readbacks[0].isAsync, true);
  assert.ok(dag.readbacks[0].targetId.endsWith('::queryRT'));
  assert.equal(dag.edges.filter((e) => e.attachment === 'composer').length, 2);
});

test('18. analyzePassGraph() is 100% deterministic across repeated runs', async () => {
  const files = {
    'src/a.js': `
      import * as T from 'three';
      export function run(r, s, c) {
        const rtA = new T.WebGLRenderTarget(64, 64);
        const rtB = new T.WebGLRenderTarget(64, 64);
        r.setRenderTarget(rtA); r.render(s, c);
        r.setRenderTarget(rtB); r.render(s, c);
      }
    `,
    'src/b.js': `
      import * as T from 'three';
      export function run2(r, s, c) {
        const rtC = new T.WebGLRenderTarget(32, 32);
        r.setRenderTarget(rtC); r.render(s, c);
      }
    `,
  };
  const d1 = analyzePassGraph(await createMigrationProgram({ files }));
  const d2 = analyzePassGraph(await createMigrationProgram({ files }));
  assert.equal(JSON.stringify(d1), JSON.stringify(d2));
});

// ============================================================================
// 4. patch-emitter.mjs — Surgical Patching & Deduplicated ESM Imports
// ============================================================================

test('19. PatchSet / applyTextPatches preserves comments, blank lines, CRLF, and adjacent edits', () => {
  const src = '// header comment\r\n\r\nconst a = oldA + oldB;\r\n// trailing note\r\n';
  const iA = src.indexOf('oldA');
  const iB = src.indexOf('oldB');
  const patch = new PatchSet(src);
  // Register intentionally out of order + adjacent insertion at end of oldA
  patch.replace(iB, iB + 4, 'newB', 'b');
  patch.replace(iA, iA + 4, 'newA', 'a');
  patch.insert(iA + 4, ' /* ok */', 'adj');

  const out = patch.apply();
  assert.equal(out, '// header comment\r\n\r\nconst a = newA /* ok */ + newB;\r\n// trailing note\r\n');
});

test('20. applyTextPatches rejects overlapping edits and out-of-bounds spans', () => {
  assert.throws(
    () =>
      applyTextPatches('const x = 12345;', [
        { start: 6, end: 12, replacement: 'a', label: 'first' },
        { start: 10, end: 15, replacement: 'b', label: 'second' },
      ]),
    PatchOverlapError,
  );

  assert.throws(
    () => applyTextPatches('abc', [{ start: 0, end: 5, replacement: 'x' }]),
    RangeError,
  );
});

test('21. rewriteFileImports removes three imports, merges existing @gelatin/engine, deduplicates, and preserves comments & style', async () => {
  const ts = await loadTypeScript();
  const src = [
    '// License MIT',
    'import * as THREE from "three"',
    'import { OrbitControls } from "three/addons/controls/OrbitControls.js"',
    'import { vec3 } from "@gelatin/engine"',
    'import { helper } from "./helper"',
    '',
    '// keep me!',
    'export const x = helper(vec3.create())',
    '',
  ].join('\n');

  const res = rewriteFileImports(src, ts, {
    fileName: 'app.ts',
    removeModules: [/^three(\/|$)/],
    addImports: [
      { from: '@gelatin/engine', named: ['mountViewer', 'vec3', { name: 'box', alias: 'makeBox' }] },
      { from: '@gelatin/engine/compute', named: ['defineComputeGraph', 'defineComputeGraph'] },
    ],
  });

  assert.equal(res.removedCount, 2);
  assert.equal(res.mergedCount, 1);
  assert.equal(res.addedCount, 1);
  assert.ok(!res.text.includes('three'), `three import leaked:\n${res.text}`);
  assert.ok(res.text.includes('// License MIT\n'));
  assert.ok(res.text.includes('// keep me!\n'));
  // Style preserved: double quotes, no semicolons
  assert.ok(res.text.includes('import { defineComputeGraph } from "@gelatin/engine/compute"\n'), res.text);
  assert.ok(res.text.includes('import { box as makeBox, mountViewer, vec3 } from "@gelatin/engine"\n'), res.text);
});

// ============================================================================
// 5. pkg-bundler-rewriter.mjs — package.json, vite.config.*, tsconfig.json
// ============================================================================

test('22. rewritePackageJson strips three, @types/three, @gelatin/three-bridge & overrides, adds @gelatin/engine', () => {
  const input = JSON.stringify(
    {
      name: 'demo-app',
      version: '1.0.0',
      scripts: { dev: 'vite', build: 'vite build' },
      dependencies: {
        'lil-gui': '^0.21.0',
        three: '^0.186.1',
        '@gelatin/three-bridge': 'file:../gelatin-three-bridge',
      },
      devDependencies: {
        '@types/three': '^0.186.0',
        vite: '^6.0.0',
      },
      overrides: {
        three: '$@gelatin/three-bridge',
      },
    },
    null,
    2,
  ) + '\n';

  const res = rewritePackageJson(input, { gelatinVersion: '^1.4.0' });
  assert.equal(res.changed, true);
  assert.equal(res.pkg.dependencies.three, undefined);
  assert.equal(res.pkg.dependencies['@gelatin/three-bridge'], undefined);
  assert.equal(res.pkg.dependencies['@gelatin/engine'], '^1.4.0');
  assert.equal(res.pkg.dependencies['lil-gui'], '^0.21.0');
  assert.equal(res.pkg.devDependencies['@types/three'], undefined);
  assert.equal(res.pkg.devDependencies.vite, '^6.0.0');
  assert.equal(res.pkg.overrides, undefined);
  assert.deepEqual(res.pkg.scripts, { dev: 'vite', build: 'vite build' });
  assert.ok(res.text.endsWith('\n'));
});

test('23. rewriteViteConfig removes bridge plugin, three aliases, and optimizeDeps while preserving unrelated config & comments', async () => {
  const ts = await loadTypeScript();
  const src = `// Custom Vite config
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { gelatinThreeBridge } from '@gelatin/three-bridge/vite-plugin';

export default defineConfig({
  base: './',
  plugins: [
    gelatinThreeBridge({ strictNoStockThree: true }),
    react(),
  ],
  resolve: {
    alias: {
      '@': '/src',
      three: '@gelatin/three-bridge',
    },
  },
  optimizeDeps: {
    exclude: ['three', 'my-wasm'],
  },
});
`;

  const res = rewriteViteConfig(src, ts, { fileName: 'vite.config.ts' });
  assert.equal(res.changed, true);
  assert.ok(!res.text.includes('@gelatin/three-bridge'), res.text);
  assert.ok(!res.text.includes('gelatinThreeBridge'), res.text);
  assert.ok(!res.text.includes("'three'"), res.text);
  assert.ok(res.text.includes('// Custom Vite config'));
  assert.ok(res.text.includes('react()'));
  assert.ok(res.text.includes("'@': '/src'"));
  assert.ok(res.text.includes("'my-wasm'"));

  // Verify rewritten config is still valid TypeScript with 0 syntax errors!
  const checkCtx = await createMigrationProgram({ files: { 'vite.config.ts': res.text } });
  assert.equal(checkCtx.getSyntacticDiagnostics().length, 0, res.text);
});

test('24. rewriteTsConfig strips three paths & types while preserving JSONC comments and unrelated aliases', async () => {
  const ts = await loadTypeScript();
  const src = `{
  // Keep compiler comments
  "compilerOptions": {
    "target": "ES2022",
    "types": ["three", "vite/client"],
    "paths": {
      "@/*": ["./src/*"],
      "three": ["./node_modules/@gelatin/three-bridge"],
      "three/*": ["./node_modules/@gelatin/three-bridge/*"]
    }
  }
}
`;

  const res = rewriteTsConfig(src, ts);
  assert.equal(res.changed, true);
  assert.ok(res.text.includes('// Keep compiler comments'), res.text);
  assert.ok(res.text.includes('"vite/client"'), res.text);
  assert.ok(res.text.includes('"@/*": ["./src/*"]'), res.text);
  assert.ok(!res.text.includes('"three"'), res.text);
  assert.ok(!res.text.includes('three-bridge'), res.text);

  // Verify output parses cleanly via ts.parseConfigFileTextToJson
  const parsed = ts.parseConfigFileTextToJson('tsconfig.json', res.text);
  assert.equal(parsed.error, undefined, res.text);
  assert.deepEqual(parsed.config.compilerOptions.types, ['vite/client']);
  assert.deepEqual(Object.keys(parsed.config.compilerOptions.paths), ['@/*']);
});

test('25. rewriteProjectConfigFiles() rewrites package.json, vite.config.js, and tsconfig.json cleanly on disk', async () => {
  const ts = await loadTypeScript();
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-migrate-cfg-'));
  try {
    fs.writeFileSync(
      path.join(tmpDir, 'package.json'),
      JSON.stringify({ name: 'tmp-app', dependencies: { three: '^0.187.0' } }, null, 2) + '\n',
    );
    fs.writeFileSync(
      path.join(tmpDir, 'vite.config.js'),
      `import { defineConfig } from 'vite';\nimport { gelatinThreeBridge } from '@gelatin/three-bridge/vite-plugin';\nexport default defineConfig({ plugins: [gelatinThreeBridge()] });\n`,
    );
    fs.writeFileSync(
      path.join(tmpDir, 'tsconfig.json'),
      `{\n  "compilerOptions": { "paths": { "three": ["./shim"] } }\n}\n`,
    );

    const dry = rewriteProjectConfigFiles(tmpDir, ts, { write: false, gelatinVersion: '^1.4.0' });
    assert.equal(dry.length, 3);
    assert.ok(dry.every((r) => r.changed));
    // Dry run must not mutate disk
    assert.ok(fs.readFileSync(path.join(tmpDir, 'package.json'), 'utf8').includes('"three"'));

    const applied = rewriteProjectConfigFiles(tmpDir, ts, { write: true, gelatinVersion: '^1.4.0' });
    assert.equal(applied.length, 3);
    const pkgAfter = JSON.parse(fs.readFileSync(path.join(tmpDir, 'package.json'), 'utf8'));
    assert.equal(pkgAfter.dependencies.three, undefined);
    assert.equal(pkgAfter.dependencies['@gelatin/engine'], '^1.4.0');
    const viteAfter = fs.readFileSync(path.join(tmpDir, 'vite.config.js'), 'utf8');
    assert.ok(!viteAfter.includes('gelatinThreeBridge'));
    assert.ok(viteAfter.includes('plugins: []'));
    const tsAfter = fs.readFileSync(path.join(tmpDir, 'tsconfig.json'), 'utf8');
    assert.ok(!tsAfter.includes('"three"'));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('26. Wave M4-Feedback-2 (#5c): buildSymbolTable propagates cross-module duck-typed Vector3/Color params into zero-Three helper modules', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/rocks/field.js': `
        export function project(face, u, v, out) {
          return out.set(1, v, -u).multiplyScalar(0.5);
        }
        export function tintHelper(col) {
          return col.convertLinearToSRGB();
        }
      `,
      'src/rocks/mesh.js': `
        import * as T from 'three';
        import { project, tintHelper } from './field.js';
        export function buildRock() {
          const p = project(0, 0.2, 0.3, new T.Vector3());
          const c = tintHelper(new T.Color(0.5, 0.4, 0.3));
          return { p, c };
        }
      `,
    },
  });

  const sym = buildSymbolTable(ctx);
  const fieldRec = sym.byFile['src/rocks/field.js'];
  assert.equal(fieldRec.imports.length, 0, 'helper module has zero direct three imports');
  assert.equal(fieldRec.duckTypedParams.length, 2, `expected 2 duck-typed params, got ${JSON.stringify(fieldRec.duckTypedParams)}`);
  assert.ok(fieldRec.duckTypedParams.some((d) => d.paramName === 'out' && d.threeType === 'Vector3' && d.functionName === 'project'));
  assert.ok(fieldRec.duckTypedParams.some((d) => d.paramName === 'col' && d.threeType === 'Color' && d.functionName === 'tintHelper'));
  assert.equal(fieldRec.highestTier, 'tier1');
  assert.equal(sym.summary.duckTypedParamsCount, 2);
});

test('27. Wave M4-Feedback-2 (#6a): rewritePackageJson strips transitive Three.js packages and rewriteViteConfig strips manualChunks & Rolldown codeSplitting.groups', async () => {
  assert.equal(isForbiddenThreePackage('three-mesh-bvh'), true);
  assert.equal(isForbiddenThreePackage('three-stdlib'), true);
  assert.equal(isForbiddenThreePackage('@comfyorg/fbx-exporter-three'), true);
  assert.equal(isForbiddenThreePackage('@react-three/fiber'), true);
  assert.equal(isForbiddenThreePackage('@gelatin/engine'), false);
  assert.equal(isForbiddenThreePackage('ktx-parse'), false);

  const pkgIn = JSON.stringify({
    name: 'koenji-like',
    dependencies: { three: '^0.187.0', 'three-stdlib': '^2.30.0', 'ktx-parse': '1.1.0' },
    devDependencies: {
      '@types/three': '^0.187.0',
      'three-mesh-bvh': '^0.10.1',
      '@comfyorg/fbx-exporter-three': '1.0.2',
      vite: '^8.4.1',
    },
    peerDependencies: { three: '^0.187.0' },
  }, null, 2);
  const pkgRes = rewritePackageJson(pkgIn, { gelatinVersion: '^1.4.0' });
  assert.equal(pkgRes.pkg.dependencies.three, undefined);
  assert.equal(pkgRes.pkg.dependencies['three-stdlib'], undefined);
  assert.equal(pkgRes.pkg.dependencies['ktx-parse'], '1.1.0');
  assert.equal(pkgRes.pkg.devDependencies['three-mesh-bvh'], undefined);
  assert.equal(pkgRes.pkg.devDependencies['@comfyorg/fbx-exporter-three'], undefined);
  assert.equal(pkgRes.pkg.devDependencies.vite, '^8.4.1');
  assert.equal(pkgRes.pkg.peerDependencies, undefined);

  const ts = await loadTypeScript();
  const viteIn = `import { defineConfig } from 'vite';
export default defineConfig({
  resolve: { alias: [{ find: /^three$/, replacement: 'three/webgpu' }] },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          'three-core': ['three'],
          vendor: ['ktx-parse'],
        },
      },
    },
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'three-core', test: /three\\.core\\.js$/, priority: 3 },
            { name: 'three-tsl', test: /three\\.tsl\\.js$/, priority: 2 },
            { name: 'app-ui', test: /ui\\.js$/, priority: 1 },
          ],
        },
      },
    },
  },
});
`;
  const viteRes = rewriteViteConfig(viteIn, ts, { fileName: 'vite.config.ts' });
  assert.equal(viteRes.changed, true);
  assert.ok(!viteRes.text.includes('three-core'), viteRes.text);
  assert.ok(!viteRes.text.includes('three-tsl'), viteRes.text);
  assert.ok(viteRes.text.includes("vendor: ['ktx-parse']"), viteRes.text);
  assert.ok(viteRes.text.includes("name: 'app-ui'"), viteRes.text);
  const parsed = ts.createSourceFile('vite.config.ts', viteRes.text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
  assert.equal(parsed.parseDiagnostics.length, 0, viteRes.text);
});

test('28. Wave M4-Feedback-2 (#6b): scanLegacyBuildScriptsAndHtml flags node_modules/three build scripts and prebuilt stock-Three index.html', () => {
  const res = scanLegacyBuildScriptsAndHtml({
    files: {
      'editor/standalone.js': `
        import { readFileSync } from 'node:fs';
        const licenses = ['three', '@comfyorg/fbx-exporter-three', 'fflate']
          .map((name) => readFileSync('node_modules/' + name + '/LICENSE', 'utf8'));
      `,
      'scripts/clean.mjs': `console.log('pure native script');`,
      'index.html': `<!doctype html><html><body><script type="module">${'/*x*/'.repeat(200)} const __THREE__ = "187"; class WebGLRenderer {}</script></body></html>`,
    },
  });
  assert.equal(res.findings.length, 2, JSON.stringify(res.findings));
  assert.ok(res.workItems.some((w) => w.id === 'MIG-BUILD-SCRIPT-STANDALONE' && w.files.includes('editor/standalone.js')));
  assert.ok(res.workItems.some((w) => w.id === 'MIG-PREBUILT-HTML-INDEX' && w.files.includes('index.html')));

  // Clean Vite entry index.html must NOT false-positive!
  const cleanRes = scanLegacyBuildScriptsAndHtml({
    files: {
      'index.html': '<!doctype html><html><body><script type="module" src="/src/main.js"></script></body></html>',
    },
  });
  assert.equal(cleanRes.findings.length, 0);
});

test('29. Wave M4-Feedback-Ship: analyzePassGraph detects CubeCamera + CubeRenderTarget + PMREMGenerator.fromCubemap probe bakes', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/illumination.ts': `
        import * as T from 'three';
        import { CubeRenderTarget, PMREMGenerator, type WebGPURenderer } from 'three/webgpu';
        export function bakeProbe(scene: T.Scene, renderer: WebGPURenderer, filter: PMREMGenerator) {
          const cube = new CubeRenderTarget(384, { type: T.HalfFloatType });
          const capture = new T.CubeCamera(0.05, 385, cube);
          capture.position.set(2, 1.57, 8.4);
          const radiance = new CubeRenderTarget(256, { type: T.HalfFloatType });
          capture.update(renderer as any, scene);
          filter.fromCubemap(cube.texture, radiance as any);
          return radiance;
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  assert.ok(dag.patterns.includes('cube-pmrem-bake'), `expected cube-pmrem-bake pattern, got ${JSON.stringify(dag.patterns)}`);
  assert.equal(dag.cubeProbes.length, 1);
  assert.equal(dag.summary.cubeProbeCount, 1);
  assert.equal(dag.cubeProbes[0].kind, 'CubeCamera');
  assert.deepEqual(dag.cubeProbes[0].position, ['2', '1.57', '8.4']);
  assert.equal(dag.cubeProbes[0].hasUpdateCall, true);
  assert.equal(dag.cubeProbes[0].hasPmremPrefilter, true);
  assert.ok(dag.targets.some((t) => t.kind === 'CubeRenderTarget' && t.name === 'cube'));
});
