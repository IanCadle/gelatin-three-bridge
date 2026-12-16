import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { defineMaterial } from '@gelatin/engine';

import { createMigrationProgram, loadTypeScript } from '../../src/migrate/frontend/ts-program.mjs';
import { buildSymbolTable } from '../../src/migrate/frontend/symbol-table.mjs';
import { analyzePassGraph } from '../../src/migrate/frontend/pass-graph-analyzer.mjs';
import { matchOceanFftPasses } from '../../src/migrate/recognizers/ocean-fft-matcher.mjs';
import { matchPostFxPasses } from '../../src/migrate/recognizers/postfx-matcher.mjs';
import { matchWboitAndMirrorPasses } from '../../src/migrate/recognizers/wboit-mirror-matcher.mjs';
import { liftTslMaterials } from '../../src/migrate/lowerers/tier2-tsl-lifter.mjs';
import {
  detectBuiltinGelatinTrait,
  liftGlslShadersAot,
  normalizeWgslForGelatin,
  MAX_AOT_SAMPLERS,
} from '../../src/migrate/lowerers/tier2-glsl-aot.mjs';
import { validateSolverPlan, verifySolverTaskContract } from '../../src/migrate/ir/solver-contract.mjs';
import { PatchSet } from '../../src/migrate/codegen/patch-emitter.mjs';
import { migrateThreeRepo } from '../../src/migrate/index.mjs';
import { validateMigrateIr } from '../../src/migrate/ir/schema.mjs';
import { lintNativePurity } from '../../src/migrate/ir/purity-linter.mjs';
import { convertThreeRepo, parseConvertArgs } from '../../cli/gelatin-convert.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_ROOT = path.resolve(__dirname, '..', '..');
const CLI_PATH = path.join(BRIDGE_ROOT, 'cli', 'gelatin-convert.mjs');
const SCRATCH_UPSTREAM =
  'C:\\Users\\ianca\\.gemini\\antigravity\\brain\\e48ae33c-850b-422d-bc86-48db556b0388\\scratch\\bridge-audit-upstream';

// ============================================================================
// 1. Recognizers: Ocean FFT, PostFX, WBOIT & Planar Mirror (Tests 1-11)
// ============================================================================

test('1. ocean-fft-matcher detects 4-cascade Stockham FFT + mipchain -> ComputeGraph workgroup SRAM plan', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/OceanSim.js': `
        import * as THREE from 'three';
        const N = 256, LOG_N = 8;
        export const CASCADE_LENGTHS = [600, 85, 12, 2.1];
        const FFT_FRAG = '/* Stockham */';
        export class OceanSim {
          constructor(renderer) {
            this.renderer = renderer;
            const half = { type: THREE.HalfFloatType, count: 2 };
            this.ping = new THREE.WebGLRenderTarget(N, N * 4, half);
            this.pong = new THREE.WebGLRenderTarget(N, N * 4, half);
            this.out = CASCADE_LENGTHS.map(() => [
              new THREE.WebGLRenderTarget(N, N, { generateMipmaps: true, count: 2 }),
              new THREE.WebGLRenderTarget(N, N, { generateMipmaps: true, count: 2 }),
            ]);
            this.quad = new FullscreenQuad(this.fftMat);
          }
          update() {
            let src = this.ping, dst = this.pong;
            for (let dir = 0; dir < 2; dir++) {
              for (let s = 1; s <= LOG_N; s++) {
                this.fftMat.uniforms.uSub.value = 1 << s;
                this.fftMat.uniforms.uIn0.value = src.textures[0];
                this.quad.render(this.renderer, dst);
                [src, dst] = [dst, src];
              }
            }
          }
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchOceanFftPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.matches.length, 1);
  assert.equal(res.matches[0].cascades, 4);
  assert.equal(res.matches[0].hasCustomMultiCascade, true);
  assert.equal(res.matches[0].recommendedApi, '@gelatin/engine/compute#defineComputeGraph');
  assert.ok(res.estimatedLegacyPasses >= 50, `expected >= 50 legacy passes, got ${res.estimatedLegacyPasses}`);
  assert.ok(res.estimatedNativePasses <= 2);
  assert.equal(res.workItems.length, 1);
  assert.equal(res.workItems[0].id, 'MIG-OCEAN-FFT-1');
});

test('2. ocean-fft-matcher collapses standard 2-cascade JONSWAP FFT -> viewer.setOceanIfft() (tier2)', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/SimpleOcean.js': `
        import * as THREE from 'three';
        const N = 256, LOG_N = 8;
        const CASCADE_LENGTHS = [250, 35];
        export class SimpleOcean {
          constructor(r) {
            this.r = r;
            this.ping = new THREE.WebGLRenderTarget(N, N);
            this.pong = new THREE.WebGLRenderTarget(N, N);
            this.quad = new FullscreenQuad(this.fftMat);
          }
          step() {
            let src = this.ping, dst = this.pong;
            for (let s = 1; s <= LOG_N; s++) {
              this.fftMat.uniforms.uSub.value = 1 << s;
              this.fftMat.uniforms.uIn0.value = src.texture;
              this.quad.render(this.r, dst);
              [src, dst] = [dst, src];
            }
          }
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchOceanFftPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.matches[0].hasCustomMultiCascade, false);
  assert.equal(res.matches[0].recommendedApi, '@gelatin/engine#viewer.setOceanIfft');
  assert.equal(res.workItems.length, 0);
  assert.equal(res.dagNodes[0].status, 'lifted_tier2');
});

test('3. ocean-fft-matcher detects companion Caustics.js and WaterQuery.js async buoyancy readback', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/OceanSim.js': `
        import * as THREE from 'three';
        const N = 256, LOG_N = 8;
        export class OceanSim {
          constructor(r) {
            this.r = r;
            this.ping = new THREE.WebGLRenderTarget(N, N);
            this.pong = new THREE.WebGLRenderTarget(N, N);
            this.quad = new FullscreenQuad(this.fftMat);
          }
          step() {
            let src = this.ping, dst = this.pong;
            for (let s = 1; s <= LOG_N; s++) {
              this.fftMat.uniforms.uSub.value = 1 << s;
              this.quad.render(this.r, dst);
              [src, dst] = [dst, src];
            }
          }
        }
      `,
      'src/Caustics.js': `
        import * as THREE from 'three';
        export function makeCaustics() {
          return new THREE.WebGLRenderTarget(512, 512, { generateMipmaps: true });
        }
      `,
      'src/WaterQuery.js': `
        import * as THREE from 'three';
        export async function waterQuery(renderer) {
          const rt = new THREE.WebGLRenderTarget(512, 1);
          const buf = new Float32Array(2048);
          await renderer.readRenderTargetPixelsAsync(rt, 0, 0, 512, 1, buf);
          return buf;
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchOceanFftPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.ok(res.dagNodes.some((n) => n.matchedSubsystem === 'ComputeGraph.caustics'));
  assert.ok(res.workItems.some((w) => w.category === 'gpu_to_cpu_async_readback'));
});

test('4. postfx-matcher collapses standard EffectComposer passes into native mountViewer options', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/post.ts': `
        import * as THREE from 'three';
        import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
        import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
        import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
        import { SSAOPass } from 'three/addons/postprocessing/SSAOPass.js';
        import { TAARenderPass } from 'three/addons/postprocessing/TAARenderPass.js';
        import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
        export function setup(r: THREE.WebGLRenderer, s: THREE.Scene, c: THREE.PerspectiveCamera) {
          const composer = new EffectComposer(r);
          composer.addPass(new RenderPass(s, c));
          composer.addPass(new SSAOPass(s, c, 1280, 720));
          composer.addPass(new TAARenderPass(s, c));
          composer.addPass(new UnrealBloomPass(new THREE.Vector2(1280, 720), 0.3, 0.4, 0.9));
          composer.addPass(new OutputPass());
          return composer;
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchPostFxPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.mountViewerOptions.ssao, true);
  assert.equal(res.mountViewerOptions.taa, true);
  assert.equal(res.mountViewerOptions.environment.toneMapping, 'agx');
  assert.ok(res.mountViewerOptions.environment.bloomStrength > 0);
  assert.equal(res.workItems.length, 0);
  assert.equal(res.dagNodes[0].status, 'lifted_tier2');
});

test('5. postfx-matcher flags custom ShaderPass in EffectComposer as custom_postfx_pass work item', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/custom-post.ts': `
        import * as THREE from 'three';
        import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
        import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
        import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
        export function setup(r: THREE.WebGLRenderer, s: THREE.Scene, c: THREE.PerspectiveCamera) {
          const composer = new EffectComposer(r);
          composer.addPass(new RenderPass(s, c));
          composer.addPass(new ShaderPass({ uniforms: {}, vertexShader: '', fragmentShader: '' }));
          return composer;
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchPostFxPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.workItems.length, 1);
  assert.equal(res.workItems[0].category, 'custom_postfx_pass');
});

test('6. postfx-matcher recognizes manual PostFX.js bloom pyramid + auto-exposure + droplets + AgX', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/PostFX.js': `
        import * as THREE from 'three';
        const LEVELS = 6;
        const AGX_INSET = 1;
        const uDroplets = 0;
        export class PostFX {
          constructor(r) {
            this.renderer = r;
            this.mesh = new THREE.Mesh();
            this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
            this.levels = [];
            for (let i = 0; i < LEVELS; i++) this.levels.push(new THREE.WebGLRenderTarget(1, 1));
            this.meterRT = new THREE.WebGLRenderTarget(32, 32);
            this.adapt = [0, 1].map(() => new THREE.WebGLRenderTarget(1, 1));
            this._cur = 0;
          }
          _pass(mat, target) { this.mesh.material = mat; this.renderer.setRenderTarget(target); this.renderer.render(this.mesh, this.camera); }
          _blit(mat, src, t) { mat.uniforms.tSrc.value = src; this._pass(mat, t); }
          render(hdr) {
            this._pass(this.matMeter, this.meterRT);
            this.matAdapt.uniforms.tPrev.value = this.adapt[this._cur].texture;
            this._cur ^= 1;
            this._pass(this.matAdapt, this.adapt[this._cur]);
            for (let i = 1; i < LEVELS; i++) this._blit(this.matDown, this.levels[i - 1].texture, this.levels[i]);
            this._pass(this.matComp, null);
          }
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchPostFxPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.matches[0].hasBloom, true);
  assert.equal(res.matches[0].hasAutoExposure, true);
  assert.equal(res.matches[0].hasAgx, true);
  assert.ok(res.matches[0].customEffects.includes('lens-droplets'));
  assert.ok(res.estimatedLegacyPasses > res.estimatedNativePasses);
});

test('7. postfx-matcher recognizes tokyo-platform optics.ts resolveZ + AO + TAA + blur + volume + crossing', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/optics.ts': `
        import * as T from 'three';
        import { NodeMaterial, QuadMesh, type WebGPURenderer } from 'three/webgpu';
        import { Fn, Loop, texture, uv, vec4 } from 'three/tsl';
        function makeTarget() { return new T.RenderTarget(1, 1); }
        export function optics(renderer: WebGPURenderer) {
          const linearZ = new T.RenderTarget(1, 1);
          const aoRT = new T.RenderTarget(1, 1);
          const taaHistory = [makeTarget(), makeTarget()];
          const blur = Array.from({ length: 5 }, () => makeTarget());
          const quad = (fn: any) => { const m = new NodeMaterial(); m.fragmentNode = fn; return new QuadMesh(m); };
          const resolveZ = quad(Fn(() => vec4(1))());
          const aoPass = quad(Fn(() => vec4(1))());
          const volume = quad(Fn(() => { Loop(32, () => {}); return vec4(1); })());
          const taaPass = quad(Fn(() => texture(taaHistory[0].texture, uv()))());
          const downFrame = texture(taaHistory[0].texture);
          const blurFirst = quad(Fn(() => downFrame)());
          const crossing = quad(Fn(() => vec4(1))());
          const createTimeFrontTSL = () => {};
          let taaIndex = 0;
          return function renderWorld() {
            renderer.setRenderTarget(linearZ); resolveZ.render(renderer);
            renderer.setRenderTarget(aoRT); aoPass.render(renderer);
            const dst = taaHistory[1 - taaIndex];
            renderer.setRenderTarget(dst); taaPass.render(renderer);
            taaIndex = 1 - taaIndex;
            let src = dst;
            for (const rt of blur) { downFrame.value = src.texture; renderer.setRenderTarget(rt); blurFirst.render(renderer); src = rt; }
            renderer.setRenderTarget(null); crossing.render(renderer);
            void [volume, createTimeFrontTSL];
          };
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchPostFxPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.matches[0].hasResolveZ, true);
  assert.equal(res.matches[0].hasAo, true);
  assert.equal(res.matches[0].hasTaa, true);
  assert.equal(res.matches[0].hasBloom, true);
  assert.ok(res.matches[0].customEffects.includes('volumetric-shafts'));
  assert.ok(res.matches[0].customEffects.includes('era-crossing-wipe'));
});

test('8. wboit-mirror-matcher collapses 3-MRT WBOIT foliage-pass -> native layer: "wboit"', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'editor/foliage-pass.js': `
        import * as T from 'three';
        export function makeBuffers() {
          const target = new T.WebGLRenderTarget(1, 1, {
            count: 3,
            depthTexture: new T.DepthTexture(1, 1),
            type: T.HalfFloatType,
          });
          return { target };
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchWboitAndMirrorPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.wboitMatches.length, 1);
  assert.deepEqual(res.wboitMatches[0].nativeReplacement, { layer: 'wboit' });
  assert.equal(res.dagNodes[0].status, 'lifted_tier2');
});

test('9. wboit-mirror-matcher collapses PlanarReflection with clipPlane & mipmaps -> zero-copy renderToTexture', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/PlanarReflection.js': `
        import * as THREE from 'three';
        export class PlanarReflection {
          constructor() {
            this.rt = new THREE.WebGLRenderTarget(960, 540, { type: THREE.HalfFloatType, generateMipmaps: true });
            this.clipPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
            this.mirrorCam = new THREE.PerspectiveCamera();
          }
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchWboitAndMirrorPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.mirrorMatches.length, 1);
  assert.equal(res.mirrorMatches[0].hasMipmaps, true);
  assert.equal(res.mirrorMatches[0].hasClipPlane, true);
  assert.equal(res.mirrorMatches[0].nativeReplacement.api, 'viewer.renderToTexture');
  assert.equal(res.mirrorMatches[0].nativeReplacement.options.gpuTexture, true);
  assert.equal(res.mirrorMatches[0].nativeReplacement.options.format, 'rgba16float');
});

test('10. wboit-mirror-matcher detects dual mirror reflection targets (trackMirror / puddleMirror)', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/water.ts': `
        import * as T from 'three';
        export function reflectionView() {
          const trackMirror = new T.RenderTarget(512, 512);
          const puddleMirror = new T.RenderTarget(256, 256);
          return { trackMirror, puddleMirror };
        }
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  const res = matchWboitAndMirrorPasses(dag, ctx);

  assert.equal(res.matched, true);
  assert.equal(res.mirrorMatches[0].mirrorCount, 2);
});

test('11. all 3 recognizers return matched=false cleanly on plain Tier-1 scenes', async () => {
  const ctx = await createMigrationProgram({
    files: {
      'src/plain.js': `
        import * as THREE from 'three';
        const scene = new THREE.Scene();
        scene.add(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial({ color: 0xff0000 })));
      `,
    },
  });
  const dag = analyzePassGraph(ctx);
  assert.equal(matchOceanFftPasses(dag, ctx).matched, false);
  assert.equal(matchPostFxPasses(dag, ctx).matched, false);
  assert.equal(matchWboitAndMirrorPasses(dag, ctx).matched, false);
});

// ============================================================================
// 2. Tier-2 TSL -> defineMaterial() FieldGraph Lifter (Tests 12-17)
// ============================================================================

test('12. tier2-tsl-lifter translates MeshStandardNodeMaterial colorNode/roughnessNode + uniform + uv + mix into defineMaterial()', async () => {
  const src = `
import * as T from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { uniform, uv, vec3, mix, smoothstep } from 'three/tsl';

const uTint = uniform(new T.Color(0.2, 0.6, 0.9));
const mat = new MeshStandardNodeMaterial({ metalness: 0.1 });
mat.colorNode = mix(vec3(0.1, 0.2, 0.3), uTint, smoothstep(0.2, 0.8, uv().y));
mat.roughnessNode = uv().x.mul(0.5).add(0.25);
export { mat };
`;
  const ctx = await createMigrationProgram({ files: { 'src/mat.ts': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/mat.ts');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];

  const res = liftTslMaterials({ sourceFile: sf, relFile: 'src/mat.ts', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems });
  const out = patches.apply();

  assert.equal(res.liftedCount, 1);
  assert.equal(workItems.length, 0);
  assert.ok(imports.get('@gelatin/engine')?.has('defineMaterial'));
  assert.ok(out.includes('defineMaterial("mat", (f) => ({'), out);
  assert.ok(out.includes('f.mix(f.vec3(0.1, 0.2, 0.3), f.uniform("uTint", [0.2, 0.6, 0.9]), f.smoothstep(0.2, 0.8, f.uv.y))'), out);
  assert.ok(out.includes('roughness: f.uv.x.mul(0.5).add(0.25)'), out);
  assert.ok(!out.includes('new MeshStandardNodeMaterial'), out);
  assert.ok(!out.includes('@fragment'), 'must emit clean FieldGraph JS/TS, NOT raw WGSL blobs');
});

test('13. tier2-tsl-lifter lifts positionNode + Var + If/Else + Loop Region-SSA control flow', async () => {
  const src = `
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { Fn, If, Loop, float, vec3, sin, positionLocal, time } from 'three/tsl';

const waveMat = new MeshStandardNodeMaterial();
waveMat.positionNode = Fn(() => {
  const acc = float(0).toVar();
  Loop(4, ({ i }) => {
    acc.addAssign(sin(positionLocal.x.add(time)));
  });
  If(acc.greaterThan(0.5), () => {
    acc.mulAssign(0.5);
  }).Else(() => {
    acc.addAssign(0.1);
  });
  return vec3(0, acc, 0);
})();
export { waveMat };
`;
  const ctx = await createMigrationProgram({ files: { 'src/wave.ts': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/wave.ts');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];

  const res = liftTslMaterials({ sourceFile: sf, relFile: 'src/wave.ts', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems });
  const out = patches.apply();

  assert.equal(res.liftedCount, 1);
  assert.equal(res.liftedMaterials[0].hasVertexStage, true);
  assert.ok(out.includes('positionOffset:'), out);
  assert.ok(out.includes('f.Var(f.float(0))'), out);
  assert.ok(out.includes('f.Loop(4, ({ i }) => {'), out);
  assert.ok(out.includes('f.If(acc.gt(0.5), () => {'), out);
  assert.ok(out.includes('.Else(() => {'), out);
  assert.ok(out.includes('f.sin(f.pos.x.add(f.time))'), out);
});

test('14. tier2-tsl-lifter extracts 2D texture() and 3D texture3D() into @group(2) textures descriptor', async () => {
  const src = `
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { texture, texture3D, uv, positionLocal } from 'three/tsl';

export function buildMat(albedoTex: any, probeVol: any) {
  const m = new MeshStandardNodeMaterial();
  m.colorNode = texture(albedoTex, uv()).rgb.mul(texture3D(probeVol, positionLocal).rgb);
  return m;
}
`;
  const ctx = await createMigrationProgram({ files: { 'src/texmat.ts': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/texmat.ts');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];

  const res = liftTslMaterials({ sourceFile: sf, relFile: 'src/texmat.ts', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems });
  const out = patches.apply();

  assert.equal(res.liftedCount, 1);
  assert.equal(res.liftedMaterials[0].textures.length, 2);
  assert.ok(out.includes('f.sampleTexture(f.uv, { texture: "albedoTex" }).rgb'), out);
  assert.ok(out.includes('f.sampleTexture(f.pos, { texture: "probeVol" }).rgb'), out);
  assert.ok(out.includes('textures: { "albedoTex": { dimension: "2d" }, "probeVol": { dimension: "3d" } }'), out);
});

test('15. tier2-tsl-lifter translates chained operators (.oneMinus, .negate, .lessThan, .and, select, swizzles)', async () => {
  const src = `
import { MeshBasicNodeMaterial } from 'three/webgpu';
import { uv, vec3, select, float } from 'three/tsl';

const hudMat = new MeshBasicNodeMaterial();
hudMat.colorNode = select(uv().x.lessThan(0.5).and(uv().y.greaterThanEqual(0.2)), vec3(1, 0, 0), vec3(0, uv().y.oneMinus(), float(1).negate())).xyz;
export { hudMat };
`;
  const ctx = await createMigrationProgram({ files: { 'src/ops.ts': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/ops.ts');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];

  const res = liftTslMaterials({ sourceFile: sf, relFile: 'src/ops.ts', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems });
  const out = patches.apply();

  assert.equal(res.liftedCount, 1);
  assert.ok(out.includes('(f.and(f.uv.x.lt(0.5), f.uv.y.ge(0.2))).select('), out);
  assert.ok(out.includes('f.sub(1, f.uv.y)'), out);
  assert.ok(out.includes('f.float(1).neg()'), out);
  assert.ok(out.includes('unlit: true'), out);
});

test('16. LIVE EXECUTION PROOF: emitted defineMaterial() code runs directly on real @gelatin/engine defineMaterial()', async () => {
  const src = `
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { uniform, uv, vec3, mix, smoothstep } from 'three/tsl';

const uBoost = uniform(0.8);
const liveMat = new MeshStandardNodeMaterial({ metalness: 0.25 });
liveMat.colorNode = mix(vec3(0.2, 0.3, 0.4), vec3(0.9, 0.5, 0.1), smoothstep(0.1, 0.9, uv().y));
liveMat.roughnessNode = uv().x.mul(uBoost).clamp(0.05, 0.95);
`;
  const ctx = await createMigrationProgram({ files: { 'src/live.ts': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/live.ts');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];

  const res = liftTslMaterials({ sourceFile: sf, relFile: 'src/live.ts', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems });
  assert.equal(res.liftedCount, 1);

  // Actually execute the generated `defineMaterial(...)` expression against real @gelatin/engine!
  const matDesc = new Function('defineMaterial', `return (${res.liftedMaterials[0].code});`)(defineMaterial);
  assert.ok(matDesc && typeof matDesc === 'object');
  const fg = matDesc.fieldGraph ?? matDesc;
  assert.ok(typeof fg.wgsl === 'string' && fg.wgsl.includes('fn '), `real @gelatin/engine compiled WGSL: ${Object.keys(matDesc)}`);
  assert.ok(typeof fg.glsl === 'string' && fg.glsl.length > 0, 'real @gelatin/engine compiled GLSL');
});

test('17. tier2-tsl-lifter routes PhysicalLightingModel subclass honestly to Tier-3 workItem + TODO marker', async () => {
  const src = `
import { PhysicalLightingModel } from 'three/webgpu';
export class StationLightingModel extends PhysicalLightingModel {
  direct(input: any, builder: any) { return super.direct(input, builder); }
}
`;
  const ctx = await createMigrationProgram({ files: { 'src/lighting.ts': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/lighting.ts');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];

  const res = liftTslMaterials({ sourceFile: sf, relFile: 'src/lighting.ts', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems });
  const out = patches.apply();

  assert.equal(res.workItemCount, 1);
  assert.equal(workItems[0].category, 'custom_lighting_model');
  assert.equal(workItems[0].id, 'MIG-TSL-LM-StationLightingModel');
  assert.ok(out.includes('TODO_GELATIN_MIGRATE(MIG-TSL-LM-StationLightingModel)'), out);
});

// ============================================================================
// 3. Tier-2 AOT Naga 31.0.1 GLSL -> WGSL Lifter (Tests 18-24)
// ============================================================================

test('18. tier2-glsl-aot detects wind-sway onBeforeCompile -> native material.wind (0 custom WGSL)', async () => {
  const src = `
import * as THREE from 'three';
const leaf = new THREE.MeshStandardMaterial();
leaf.onBeforeCompile = (shader) => {
  shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', 'vec3 transformed = position + windSway * sin(uTime);');
};
`;
  const ctx = await createMigrationProgram({ files: { 'src/wind.js': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/wind.js');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];
  const emittedFiles = new Map();

  const res = await liftGlslShadersAot({ sourceFile: sf, relFile: 'src/wind.js', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems, emittedFiles });
  const out = patches.apply();

  assert.equal(res.builtinTraitCount, 1);
  assert.equal(res.liftedCount, 0);
  assert.equal(emittedFiles.size, 0);
  assert.ok(out.includes('wind: 0.15, windFreq: 1.4'), out);
  assert.ok(!out.includes('onBeforeCompile'), out);
});

test('19. tier2-glsl-aot detects WBOIT MRT onBeforeCompile -> layer: "wboit" (0 custom WGSL)', () => {
  const hit = detectBuiltinGelatinTrait('layout(location=1) out highp vec4 leafWeight;');
  assert.ok(hit);
  assert.equal(hit.trait, 'wboit');
  assert.equal(hit.replacement, "{ layer: 'wboit' }");
});

test('20. tier2-glsl-aot detects ShadowMaterial -> { shadowCatcher: true, opacity } (0 custom WGSL)', async () => {
  const src = `
import * as T from 'three';
export const ground = new T.ShadowMaterial({ opacity: 0.35 });
`;
  const ctx = await createMigrationProgram({ files: { 'src/shadow.js': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/shadow.js');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];
  const emittedFiles = new Map();

  const res = await liftGlslShadersAot({ sourceFile: sf, relFile: 'src/shadow.js', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems, emittedFiles });
  const out = patches.apply();

  assert.equal(res.builtinTraitCount, 1);
  assert.equal(emittedFiles.size, 0);
  assert.ok(out.includes('{ shadowCatcher: true, opacity: 0.35 }'), out);
});

test('21. REAL RUST NAGA 31.0.1 AOT: compiles standalone GLSL 300 es RawShaderMaterial into validated .wgsl.mjs', async () => {
  const src = `
import * as THREE from 'three';
const VERT = \`
in vec3 position;
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}\`;
const FRAG = \`
precision highp float;
in vec2 vUv;
uniform float uTime;
out vec4 fragColor;
void main() {
  fragColor = vec4(vUv, 0.5 + 0.5 * sin(uTime), 1.0);
}\`;
export const gridMat = new THREE.RawShaderMaterial({
  glslVersion: THREE.GLSL3,
  uniforms: { uTime: { value: 0 } },
  vertexShader: VERT,
  fragmentShader: FRAG,
});
`;
  const ctx = await createMigrationProgram({ files: { 'src/grid.js': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/grid.js');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];
  const emittedFiles = new Map();

  const res = await liftGlslShadersAot({ sourceFile: sf, relFile: 'src/grid.js', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems, emittedFiles });
  const out = patches.apply();

  assert.equal(res.liftedCount, 1, `expected 1 AOT lifted shader, workItems=${JSON.stringify(workItems)}`);
  assert.equal(res.liftedShaders[0].validated, true, 'Naga 31.0.1 WGSL validation must pass');
  assert.equal(emittedFiles.size, 1);

  const [wgslFile, wgslModText] = [...emittedFiles.entries()][0];
  assert.ok(wgslFile.endsWith('.wgsl.mjs'), wgslFile);
  assert.ok(wgslModText.includes('export const VERTEX_WGSL ='), wgslModText);
  assert.ok(wgslModText.includes('export const FRAGMENT_WGSL ='), wgslModText);
  assert.ok(wgslModText.includes('@vertex') && wgslModText.includes('@fragment'), wgslModText);
  assert.ok(!wgslModText.includes('#version 300 es'), 'emitted module must have 0 GLSL');
  assert.ok(!out.includes('RawShaderMaterial'), out);
});

test('22. REAL RUST NAGA 31.0.1 AOT: compiles GLSL 100 ShaderMaterial with #include <common>', async () => {
  const src = `
import * as THREE from 'three';
export const glowMat = new THREE.ShaderMaterial({
  uniforms: { uGain: { value: 1.2 } },
  vertexShader: \`
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }\`,
  fragmentShader: \`
    #include <common>
    uniform float uGain;
    varying vec2 vUv;
    void main() {
      gl_FragColor = vec4(saturate(vUv * uGain), 0.5, 1.0);
    }\`,
});
`;
  const ctx = await createMigrationProgram({ files: { 'src/glow.js': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/glow.js');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];
  const emittedFiles = new Map();

  const res = await liftGlslShadersAot({ sourceFile: sf, relFile: 'src/glow.js', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems, emittedFiles });
  assert.equal(res.liftedCount, 1, `workItems=${JSON.stringify(workItems)}`);
  assert.equal(res.liftedShaders[0].validated, true);
  assert.equal(emittedFiles.size, 1);
});

test('23. normalizeWgslForGelatin rewrites WebGL depth linearization -> Reversed-Z [1,0] & top-left UV flip', () => {
  const sampleWgsl = `
let linZ = (2.0 * near * far) / (far + near - (depth * 2.0 - 1.0) * (far - near));
let col = textureSample(tHdr, sHdr, vUv);
`;
  const res = normalizeWgslForGelatin(sampleWgsl, {
    flipFrameTargetUv: true,
    includeFrameUniformsHeader: true,
  });

  assert.ok(res.applied.includes('reversed-z-depth-linearize'));
  assert.ok(res.applied.includes('webgpu-top-left-uv-flip'));
  assert.ok(res.wgsl.includes('u_frame.camRightNear.w / max(depth, 1e-6)'), res.wgsl);
  assert.ok(res.wgsl.includes('vec2<f32>((vUv).x, 1.0 - (vUv).y)'), res.wgsl);
  assert.ok(res.wgsl.includes('Gelatin FrameUniforms'), res.wgsl);
});

test('24. tier2-glsl-aot routes >16-sampler PDE ShaderMaterial, getContext(), and readRenderTargetPixels to Tier-3 workItems', async () => {
  const src = `
import * as THREE from 'three';
export function heavy(renderer: THREE.WebGLRenderer, rt: THREE.WebGLRenderTarget) {
  const gl = renderer.getContext();
  renderer.readRenderTargetPixels(rt, 0, 0, 1, 1, new Uint8Array(4));
  const surface = new THREE.ShaderMaterial({
    uniforms: {
      t0: { value: null }, t1: { value: null }, t2: { value: null }, t3: { value: null },
      t4: { value: null }, t5: { value: null }, t6: { value: null }, t7: { value: null },
      t8: { value: null }, t9: { value: null }, t10: { value: null }, t11: { value: null },
      t12: { value: null }, t13: { value: null }, t14: { value: null }, t15: { value: null },
      t16: { value: null },
    },
    vertexShader: 'void main(){gl_Position=vec4(0.);}',
    fragmentShader: 'uniform sampler2D t0,t1,t2,t3,t4,t5,t6,t7,t8,t9,t10,t11,t12,t13,t14,t15,t16; void main(){gl_FragColor=vec4(1.);}',
  });
  return { gl, surface };
}
`;
  const ctx = await createMigrationProgram({ files: { 'src/ocean.ts': src } });
  const sym = buildSymbolTable(ctx);
  const sf = ctx.getSourceFile('src/ocean.ts');
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];
  const emittedFiles = new Map();

  const res = await liftGlslShadersAot({ sourceFile: sf, relFile: 'src/ocean.ts', ts: ctx.ts, checker: ctx.checker, symbolTable: sym, patches, imports, workItems, emittedFiles });
  const out = patches.apply();

  assert.equal(res.workItemCount, 3);
  assert.ok(workItems.some((w) => w.category === 'raw_webgl2_context'));
  assert.ok(workItems.some((w) => w.category === 'gpu_to_cpu_async_readback'));
  assert.ok(workItems.some((w) => w.category === 'multi_sampler_domain_shader'));
  assert.ok(out.includes('TODO_GELATIN_MIGRATE('), out);
});

// ============================================================================
// 4. Orchestrator (`migrateThreeRepo`), Gate 0 Purity & Unified CLI (Tests 25-32)
// ============================================================================

test('25. migrateThreeRepo end-to-end micro-repo (TSL + AOT GLSL + pkg/vite) writes pure output passing Gate 0!', async () => {
  const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-mig-e2e-'));
  try {
    const result = await migrateThreeRepo(
      {
        repoName: 'pure-micro-app',
        files: {
          'package.json': JSON.stringify({
            name: 'pure-micro-app',
            dependencies: { three: '^0.187.0', '@gelatin/three-bridge': 'file:../bridge' },
            devDependencies: { '@types/three': '^0.187.0', vite: '^6.0.0' },
          }, null, 2) + '\n',
          'vite.config.ts': `import { defineConfig } from 'vite';\nimport { gelatinThreeBridge } from '@gelatin/three-bridge/vite-plugin';\nexport default defineConfig({ plugins: [gelatinThreeBridge()] });\n`,
          'src/material.ts': `
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { uv, vec3, mix } from 'three/tsl';

export const heroMat = new MeshStandardNodeMaterial({ roughness: 0.4 });
heroMat.colorNode = mix(vec3(0.1, 0.2, 0.8), vec3(0.9, 0.8, 0.2), uv().y);
`,
          'src/overlay.js': `
import * as THREE from 'three';
export const overlayMat = new THREE.RawShaderMaterial({
  glslVersion: THREE.GLSL3,
  uniforms: { uAlpha: { value: 0.5 } },
  vertexShader: 'in vec3 position; out vec2 vUv; void main(){ vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: 'precision highp float; in vec2 vUv; uniform float uAlpha; out vec4 fragColor; void main(){ fragColor = vec4(vUv, 1.0, uAlpha); }',
});
`,
        },
      },
      { outDir: tmpOut, dryRun: false, emitIr: true, strictPure: true },
    );

    assert.equal(validateMigrateIr(result.ir).valid, true);
    assert.equal(result.ir.workItems.length, 0);
    assert.equal(result.strictPureFailed, false, `Gate 0 violations: ${JSON.stringify(result.purityReport.violations)}`);
    assert.equal(result.purityReport.pass, true);
    assert.ok(fs.existsSync(path.join(tmpOut, 'src', 'overlay-overlaymat.wgsl.mjs')));

    // Independent Gate 0 lint on disk confirms 0 three / 0 bridge / 0 mini-shims / 0 runtime GLSL!
    const diskPurity = await lintNativePurity(tmpOut, { checkIr: true });
    assert.equal(diskPurity.pass, true, JSON.stringify(diskPurity.violations, null, 2));
  } finally {
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
});

test('26. migrateThreeRepo with Tier-3 constructs emits valid IR and blocks Gate 0 under --strict-pure', async () => {
  const result = await migrateThreeRepo(
    {
      repoName: 'tier3-app',
      files: {
        'src/custom.ts': `
import { PhysicalLightingModel } from 'three/webgpu';
export class CustomModel extends PhysicalLightingModel {}
`,
      },
    },
    { dryRun: true, emitIr: true, strictPure: true },
  );

  assert.equal(validateMigrateIr(result.ir).valid, true);
  assert.equal(result.ir.workItems.length, 1);
  assert.equal(result.purityReport.pass, false);
  assert.equal(result.strictPureFailed, true);
});

test('27. parseConvertArgs supports unified --mode drop-in | alias | migrate and all migrate flags', () => {
  const a = parseConvertArgs(['./my-app', '--mode', 'migrate', '--out', './out-dir', '--emit-ir', '--strict-pure', '--dry-run', '--json']);
  assert.equal(a.targetDir, './my-app');
  assert.equal(a.mode, 'migrate');
  assert.equal(a.outDir, './out-dir');
  assert.equal(a.emitIr, true);
  assert.equal(a.strictPure, true);
  assert.equal(a.dryRun, true);
  assert.equal(a.json, true);

  const b = parseConvertArgs(['./my-app', '--mode=drop-in']);
  assert.equal(b.mode, 'drop-in');

  const c = parseConvertArgs(['./my-app', '--mode', 'alias']);
  assert.equal(c.mode, 'alias');
});

test('28. convertThreeRepo --mode drop-in (and backward-compatible alias) preserves frozen zero-edit bridge behavior', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-dropin-'));
  try {
    fs.writeFileSync(path.join(tmp, 'package.json'), JSON.stringify({ name: 'dropin-test', dependencies: { three: '^0.187.0' } }));
    fs.writeFileSync(path.join(tmp, 'vite.config.js'), `import { defineConfig } from 'vite';\nexport default defineConfig({});\n`);
    fs.writeFileSync(path.join(tmp, 'main.js'), `import * as THREE from 'three';\nexport const s = new THREE.Scene();\n`);

    const r1 = convertThreeRepo(tmp, { mode: 'drop-in', dryRun: true });
    assert.equal(r1.strategy, 'vite-alias-plugin');
    assert.equal(r1.changes.length, 1);
    assert.ok(r1.changes[0].diff.includes('gelatinThreeBridge'));

    const r2 = convertThreeRepo(tmp, { mode: 'alias', dryRun: true });
    assert.equal(r2.strategy, 'vite-alias-plugin');
    assert.equal(r2.changes.length, 1);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('29. CLI subprocess `cli/gelatin-convert.mjs --mode migrate --dry-run --emit-ir --json` works end-to-end', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-cli-mig-'));
  try {
    fs.writeFileSync(path.join(tmp, 'package.json'), JSON.stringify({ name: 'cli-smoke', dependencies: { three: '^0.187.0' } }));
    fs.writeFileSync(
      path.join(tmp, 'main.ts'),
      `import { MeshStandardNodeMaterial } from 'three/webgpu';\nimport { uv, vec3 } from 'three/tsl';\nexport const m = new MeshStandardNodeMaterial();\nm.colorNode = vec3(uv(), 1);\n`,
    );

    const out = execFileSync(process.execPath, [CLI_PATH, tmp, '--mode', 'migrate', '--dry-run', '--emit-ir', '--json'], {
      encoding: 'utf8',
    });
    const parsed = JSON.parse(out);
    assert.equal(parsed.mode, 'migrate');
    assert.equal(parsed.sourceRepo, 'cli-smoke');
    assert.equal(validateMigrateIr(parsed.ir).valid, true);
    assert.equal(parsed.purityReport.pass, true);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('30. REAL UPSTREAM REPO 1 (ProcThreeTree) --mode migrate --dry-run --emit-ir generates accurate Tier 1/2/3 IR', async (t) => {
  const dir = path.join(SCRATCH_UPSTREAM, 'ProcThreeTree');
  if (!fs.existsSync(dir)) return t.skip('ProcThreeTree scratch repo not present');

  const res = await migrateThreeRepo(dir, {
    dryRun: true,
    emitIr: true,
    programOptions: { ignoreDirs: ['docs', 'dist', 'node_modules', 'test', 'tests'] },
  });

  assert.equal(validateMigrateIr(res.ir).valid, true);
  assert.ok(res.ir.summary.totalFiles > 20, `expected >20 files, got ${res.ir.summary.totalFiles}`);
  assert.ok(res.recognizers.wboitMirror.wboitMatches.length >= 1, 'should detect foliage-pass.js WBOIT MRT');
  assert.ok(
    res.ir.workItems.some((w) => w.category === 'raw_webgl2_context' || w.category === 'gpu_to_cpu_async_readback'),
    `expected Tier-3 escape hatch work items (trace/renderer.js or atlas-inspector.js), got ${JSON.stringify(res.ir.workItems.map((w) => [w.id, w.category]))}`,
  );
});

test('31. REAL UPSTREAM REPO 2 (tokyo-platform) --mode migrate --dry-run --emit-ir generates accurate Tier 1/2/3 IR', async (t) => {
  const dir = path.join(SCRATCH_UPSTREAM, 'tokyo-platform');
  if (!fs.existsSync(dir)) return t.skip('tokyo-platform scratch repo not present');

  const res = await migrateThreeRepo(dir, { dryRun: true, emitIr: true });

  assert.equal(validateMigrateIr(res.ir).valid, true);
  assert.ok(res.ir.summary.totalFiles >= 30, `expected >=30 TS files, got ${res.ir.summary.totalFiles}`);
  assert.ok(
    res.ir.workItems.some((w) => w.category === 'custom_lighting_model'),
    `expected PhysicalLightingModel Tier-3 item, got ${JSON.stringify(res.ir.workItems.map((w) => [w.id, w.category]))}`,
  );
  assert.ok(res.recognizers.postFx.matched, 'should recognize optics.ts manual PostFX chain');
  assert.ok(res.recognizers.wboitMirror.mirrorMatches.length >= 1, 'should recognize water.ts planar mirror');
});

test('32. REAL UPSTREAM REPO 3 (Ultra-Water) --mode migrate --dry-run --emit-ir generates accurate Tier 1/2/3 IR', async (t) => {
  const dir = path.join(SCRATCH_UPSTREAM, 'Ultra-Water');
  if (!fs.existsSync(dir)) return t.skip('Ultra-Water scratch repo not present');

  const res = await migrateThreeRepo(dir, { dryRun: true, emitIr: true });

  assert.equal(validateMigrateIr(res.ir).valid, true);
  assert.ok(res.recognizers.oceanFft.matched, 'should recognize OceanSim.js 4-cascade Stockham FFT');
  assert.ok(res.recognizers.postFx.matched, 'should recognize PostFX.js bloom + auto-exposure + droplets');
  assert.ok(res.recognizers.wboitMirror.mirrorMatches.length >= 1, 'should recognize PlanarReflection.js mirror');
  assert.ok(res.ir.workItems.some((w) => w.category === 'multi_sampler_domain_shader'), 'should flag heavy multi-sampler shaders honestly');
  assert.ok(res.ir.workItems.some((w) => w.category === 'gpu_to_cpu_async_readback'), 'should flag WaterQuery.js async readback');
  assert.ok(
    res.ir.metadata.passReduction.estimatedLegacyPasses > res.ir.metadata.passReduction.estimatedNativePasses * 4,
    `expected dramatic pass collapse, got ${JSON.stringify(res.ir.metadata.passReduction)}`,
  );
});

test('33. COMBINED M3-A + M3-B E2E: Tier-1 (Scene/Camera/Box/PBR/Instancing) + Tier-2 (TSL + AOT Naga GLSL) -> 100% Gate 0 PASS', async () => {
  const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-m3-full-'));
  try {
    const result = await migrateThreeRepo(
      {
        repoName: 'combined-tier1-tier2-app',
        files: {
          'package.json': JSON.stringify({
            name: 'combined-tier1-tier2-app',
            dependencies: { three: '^0.187.0', '@gelatin/three-bridge': 'file:../bridge' },
            devDependencies: { '@types/three': '^0.187.0' },
          }, null, 2) + '\n',
          'vite.config.ts': `import { defineConfig } from 'vite';\nimport { gelatinThreeBridge } from '@gelatin/three-bridge/vite-plugin';\nexport default defineConfig({ plugins: [gelatinThreeBridge()] });\n`,
          'src/world.js': `
import * as THREE from 'three';
const cam = new THREE.PerspectiveCamera(60, 16 / 9, 0.1, 500);
const offset = new THREE.Vector3(1, 2, 3);
const tint = new THREE.Color(0x336699);
const boxGeo = new THREE.BoxGeometry(2, 2, 2);
const stdMat = new THREE.MeshStandardMaterial({ color: 0x88aa44, metalness: 0.2, roughness: 0.6, side: THREE.DoubleSide });
export { cam, offset, tint, boxGeo, stdMat };
`,
          'src/custom-mat.ts': `
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { uv, vec3, mix } from 'three/tsl';
export const gradientMat = new MeshStandardNodeMaterial({ roughness: 0.35 });
gradientMat.colorNode = mix(vec3(0.2, 0.4, 0.9), vec3(0.95, 0.6, 0.1), uv().y);
`,
          'src/fx.js': `
import * as THREE from 'three';
export const fxMat = new THREE.RawShaderMaterial({
  glslVersion: THREE.GLSL3,
  uniforms: { uTime: { value: 0 } },
  vertexShader: 'in vec3 position; out vec2 vUv; void main(){ vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: 'precision highp float; in vec2 vUv; uniform float uTime; out vec4 fragColor; void main(){ fragColor = vec4(vUv, sin(uTime) * 0.5 + 0.5, 1.0); }',
});
`,
        },
      },
      { outDir: tmpOut, dryRun: false, emitIr: true, strictPure: true },
    );

    assert.deepEqual(
      result.ir.metadata.tier1LowerersActive,
      ['lowerR3fDrei', 'lowerEcosystem', 'lowerSceneMath', 'lowerGeomMat', 'lowerInstancing'],
      'all 5 Tier-1 lowerers (R3F/Drei, Ecosystem, Scene/Math, Geom/Mat, Instancing) must be active',
    );
    assert.equal(validateMigrateIr(result.ir).valid, true);
    assert.equal(result.ir.workItems.length, 0);
    assert.equal(result.strictPureFailed, false, JSON.stringify(result.purityReport.violations, null, 2));

    const worldOut = fs.readFileSync(path.join(tmpOut, 'src', 'world.js'), 'utf8');
    assert.ok(worldOut.includes('@gelatin/engine'), worldOut);
    assert.ok(!worldOut.includes("'three'"), worldOut);

    const diskPurity = await lintNativePurity(tmpOut, { checkIr: true });
    assert.equal(diskPurity.pass, true, JSON.stringify(diskPurity.violations, null, 2));

    // Verify all emitted JS/TS files parse cleanly with TypeScript
    const checkProg = await createMigrationProgram(tmpOut);
    assert.equal(checkProg.getSyntacticDiagnostics().length, 0, JSON.stringify(checkProg.getSyntacticDiagnostics()));
  } finally {
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
});

test('34. Wave M4-Feedback-2 E2E: migrateThreeRepo lowers zero-Three duck-typed helper modules & records legacy script/HTML IR work items', async () => {
  const res = await migrateThreeRepo(
    {
      repoName: 'duck-and-hygiene-app',
      files: {
        'package.json': JSON.stringify({
          name: 'duck-and-hygiene-app',
          dependencies: { three: '^0.187.0', 'three-mesh-bvh': '^0.10.1' },
          devDependencies: { '@comfyorg/fbx-exporter-three': '1.0.2', vite: '^8.4.1' },
        }, null, 2),
        'editor/standalone.js': `import { readFileSync } from 'node:fs';\nexport const lic = readFileSync('node_modules/three/LICENSE', 'utf8');\n`,
        'index.html': `<!doctype html><html><body><script type="module">${'/*x*/'.repeat(250)} const __THREE__ = "187"; class WebGLRenderer {}</script></body></html>`,
        'src/rocks/field.js': `
          export function project(u, v, out) {
            return out.set(1, v, -u).multiplyScalar(0.5);
          }
        `,
        'src/rocks/main.js': `
          import * as T from 'three';
          import { project } from './field.js';
          export function sample(u, v) {
            return project(u, v, new T.Vector3());
          }
        `,
      },
    },
    { dryRun: true, emitIr: true },
  );

  assert.equal(validateMigrateIr(res.ir).valid, true);
  assert.equal(res.ir.metadata.duckTypedParamsPropagated, 1);

  const fieldOut = res.files.find((f) => f.file === 'src/rocks/field.js');
  assert.ok(fieldOut?.changed, 'zero-Three duck-typed helper module must be automatically lowered');
  assert.match(fieldOut.text, /import \{ vec3 \} from '@gelatin\/engine';/);
  assert.match(fieldOut.text, /return vec3\.scale\(\[1, v, -u\], 0\.5\);/);

  const mainOut = res.files.find((f) => f.file === 'src/rocks/main.js');
  assert.match(mainOut.text, /return project\(u, v, \[0, 0, 0\]\);/);

  // Both legacy build script and prebuilt HTML must be cleanly flagged in gelatin-migrate.ir.json!
  assert.ok(res.ir.workItems.some((w) => w.id === 'MIG-BUILD-SCRIPT-STANDALONE'), JSON.stringify(res.ir.workItems));
  assert.ok(res.ir.workItems.some((w) => w.id === 'MIG-PREBUILT-HTML-INDEX'), JSON.stringify(res.ir.workItems));

  // Transitive Three.js packages stripped from package.json
  const pkgOut = res.configs.find((c) => c.file === 'package.json');
  assert.equal(pkgOut.pkg.dependencies['three-mesh-bvh'], undefined);
  assert.equal(pkgOut.pkg.devDependencies['@comfyorg/fbx-exporter-three'], undefined);
});

test('35. Wave M4-Feedback-Ship: migrateThreeRepo flags CubeCamera PMREM bakes cleanly in gelatin-migrate.ir.json (and detects real tokyo-platform illumination.ts)', async () => {
  const res = await migrateThreeRepo(
    {
      repoName: 'station-pmrem-app',
      files: {
        'src/illumination.ts': `
          import * as T from 'three';
          import { CubeRenderTarget, PMREMGenerator, type WebGPURenderer } from 'three/webgpu';
          export function bakeStation(scene: T.Scene, renderer: WebGPURenderer, filter: PMREMGenerator) {
            const cube = new CubeRenderTarget(384, { type: T.HalfFloatType });
            const capture = new T.CubeCamera(0.05, 385, cube);
            capture.position.set(2, 1.57, 8.4);
            capture.update(renderer as any, scene);
            filter.fromCubemap(cube.texture);
            return cube;
          }
        `,
      },
    },
    { dryRun: true, emitIr: true },
  );

  assert.equal(validateMigrateIr(res.ir).valid, true);
  assert.equal(res.ir.metadata.recognizers.cubePmremProbes, 1);
  const cubeWork = res.ir.workItems.find((w) => w.id.startsWith('MIG-CUBE-PMREM-ILLUMINATION-'));
  assert.ok(cubeWork, `expected MIG-CUBE-PMREM work item, got ${JSON.stringify(res.ir.workItems)}`);
  assert.ok(cubeWork.legacyConstructs.some((c) => c.includes('2, 1.57, 8.4')), JSON.stringify(cubeWork.legacyConstructs));
  assert.ok(res.ir.framePassDag.some((n) => n.id.startsWith('cube_pmrem_')));
});

test('36. Wave A1 P1 + Wave 5: tier2-rt-readback auto-lowers single & 1..8 MRT RTs -> renderToTexture, readbacks -> createReadbackRing, and test harnesses -> renderSoftware while escalating >8 MRT', async () => {
  const res = await migrateThreeRepo(
    {
      repoName: 'rt-readback-app',
      files: {
        'src/capture.js': `
          import * as T from 'three';
          export async function captureFrame(renderer, scene, cam, w, h) {
            const colorRT = new T.WebGLRenderTarget(w, h, { type: T.HalfFloatType, generateMipmaps: true });
            colorRT.setSize(w * 2, h * 2);
            renderer.setRenderTarget(colorRT);
            renderer.render(scene, cam);
            renderer.setRenderTarget(null);
            const buf = new Uint8Array(w * h * 4);
            await renderer.readRenderTargetPixelsAsync(colorRT, 0, 0, w, h, buf);
            colorRT.dispose();
            const gbuf = new T.WebGLRenderTarget(w, h, { count: 3 });
            const hugeMrt = new T.WebGLRenderTarget(w, h, { count: 9 });
            return { colorRT, buf, gbuf, hugeMrt };
          }
        `,
        'test/render.test.js': `
          import * as T from 'three';
          export function smoke(renderer) {
            const gl = renderer.getContext();
            const buf = new Uint8Array(16);
            gl.readPixels(0, 0, 2, 2, gl.RGBA, gl.UNSIGNED_BYTE, buf);
            return gl.getError() === gl.NO_ERROR;
          }
        `,
      },
    },
    { dryRun: true, emitIr: true },
  );

  const capOut = res.files.find((f) => f.file === 'src/capture.js').text;
  assert.ok(capOut.includes("format: 'rgba16float', mipmaps: true, gpuTexture: true"), capOut);
  assert.ok(capOut.includes('viewer.renderToTexture(cam,'), capOut);
  assert.ok(capOut.includes('colorAttachments: Array.from({ length: 3 }'), capOut);
  assert.ok(capOut.includes("from '@gelatin/engine/compute'"), capOut);
  assert.ok(capOut.includes('createReadbackRing'), capOut);
  assert.ok(capOut.includes('Object.assign(colorRT, { width:'), capOut);
  assert.ok(capOut.includes('colorRT.texture?.destroy?.()'), capOut);

  const rtWis = res.ir.workItems.filter((w) => w.id.startsWith('MIG-RT-'));
  const rbWis = res.ir.workItems.filter((w) => w.id.startsWith('MIG-RB-'));
  const glWis = res.ir.workItems.filter((w) => w.id.startsWith('MIG-GL-'));
  assert.equal(rtWis.length, 1, `expected only >8-MRT target to escalate, got ${JSON.stringify(rtWis)}`);
  assert.equal(rbWis.length, 0, `expected readRenderTargetPixelsAsync to auto-lower, got ${JSON.stringify(rbWis)}`);
  assert.equal(glWis.length, 0, `expected test/render.test.js harness to auto-lower, got ${JSON.stringify(glWis)}`);
});

test('37. Wave A1-Ext: tier2-glsl-aot lifts up to 16 sampled textures, cross-file GLSL constants, and numeric .toFixed() templates via live Naga 31.0.1', async () => {
  assert.equal(MAX_AOT_SAMPLERS, 16);
  const res = await migrateThreeRepo(
    {
      repoName: 'aot-16-sampler-app',
      files: {
        'src/shared-glsl.js': `
          export const COMMON_FN = 'vec3 tint(vec3 c) { return c * 0.5; }';
        `,
        'src/multi-tex.js': `
          import * as THREE from 'three';
          import { COMMON_FN } from './shared-glsl.js';
          const SCALE = 12;
          const VERT = \`
            in vec3 position;
            out vec2 vUv;
            void main() {
              vUv = position.xy * 0.5 + 0.5;
              gl_Position = vec4(position.xy * \${(SCALE / 12).toFixed(1)}, 0.0, 1.0);
            }
          \`;
          const FRAG = \`
            precision highp float;
            \${COMMON_FN}
            in vec2 vUv;
            uniform sampler2D t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;
            out vec4 fragColor;
            void main() {
              vec4 acc = texture(t0, vUv) + texture(t1, vUv) + texture(t2, vUv) + texture(t3, vUv)
                       + texture(t4, vUv) + texture(t5, vUv) + texture(t6, vUv) + texture(t7, vUv)
                       + texture(t8, vUv) + texture(t9, vUv) + texture(t10, vUv) + texture(t11, vUv);
              fragColor = vec4(tint(acc.rgb), 1.0);
            }
          \`;
          export const passMat = new THREE.RawShaderMaterial({
            glslVersion: THREE.GLSL3,
            vertexShader: VERT,
            fragmentShader: FRAG,
          });
        `,
      },
    },
    { dryRun: true, emitIr: true },
  );

  assert.equal(res.ir.workItems.length, 0, `12-sampler shader must AOT lift with 0 Tier-3 items: ${JSON.stringify(res.ir.workItems)}`);
  const emittedKeys = Object.keys(res.emittedFiles);
  assert.equal(emittedKeys.length, 1);
  const wgslMod = res.emittedFiles[emittedKeys[0]];
  assert.ok(wgslMod.includes('export const PASS_DESCRIPTOR ='), wgslMod);
  assert.ok(wgslMod.includes('export const BIND_GROUP_ENTRIES ='), wgslMod);
});

test('38. Wave A1-Ext: IR scope tagging (runtime|test|build) + --solve-plan verification contract hook', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-solve-plan-'));
  try {
    fs.writeFileSync(path.join(tmpDir, 'package.json'), JSON.stringify({ name: 'solver-demo', type: 'module', dependencies: { three: '^0.187.0' } }));
    fs.mkdirSync(path.join(tmpDir, 'src'), { recursive: true });
    fs.mkdirSync(path.join(tmpDir, 'scripts'), { recursive: true });
    fs.writeFileSync(path.join(tmpDir, 'src', 'custom.ts'), `import { PhysicalLightingModel } from 'three/webgpu';\nexport class MyModel extends PhysicalLightingModel {}\n`);
    fs.writeFileSync(path.join(tmpDir, 'scripts', 'pack.js'), `import { readFileSync } from 'node:fs';\nexport const lic = readFileSync('node_modules/three/LICENSE', 'utf8');\n`);

    const parsedArgs = parseConvertArgs([tmpDir, '--mode', 'migrate', '--dry-run', '--solve-plan', '--json']);
    assert.equal(parsedArgs.solvePlan, true);

    const cliOut = JSON.parse(
      execFileSync(process.execPath, [CLI_PATH, tmpDir, '--mode', 'migrate', '--dry-run', '--solve-plan', '--json'], { encoding: 'utf8' }),
    );
    assert.equal(validateMigrateIr(cliOut.ir).valid, true);
    assert.equal(cliOut.ir.summary.runtimeWorkItems, 1);
    assert.equal(cliOut.ir.summary.buildWorkItems, 1);
    assert.equal(cliOut.ir.summary.testWorkItems, 0);

    const plan = cliOut.solverPlan;
    assert.equal(validateSolverPlan(plan).valid, true);
    assert.equal(plan.summary.totalTasks, 2);
    assert.equal(plan.summary.runtimeTasks, 1);
    assert.equal(plan.summary.buildTasks, 1);
    const runtimeTask = plan.tasks.find((t) => t.scope === 'runtime');
    assert.equal(runtimeTask.verification.gate0Purity.checkContracts, true);
    assert.equal(runtimeTask.verification.behavioralJourney.required, true);
    assert.equal(runtimeTask.verification.visualOracle.required, true);

    const failCheck = await verifySolverTaskContract(runtimeTask, tmpDir, { behavioralReport: { pass: true }, visualReport: { pass: true } });
    assert.equal(failCheck.pass, false);

    const solvedDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-solved-'));
    try {
      fs.writeFileSync(path.join(solvedDir, 'package.json'), JSON.stringify({ name: 'solver-demo', type: 'module', dependencies: { '@gelatin/engine': '^1.4.0' } }));
      fs.mkdirSync(path.join(solvedDir, 'src'), { recursive: true });
      fs.writeFileSync(path.join(solvedDir, 'src', 'custom.ts'), `export const customMat = { color: [1, 1, 1], roughness: 0.4 };\n`);
      const passCheck = await verifySolverTaskContract(runtimeTask, solvedDir, { behavioralReport: { pass: true }, visualReport: { pass: true } });
      assert.equal(passCheck.pass, true, `Expected resolved task to pass: ${JSON.stringify(passCheck.failures)}`);
    } finally {
      fs.rmSync(solvedDir, { recursive: true, force: true });
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('39. Wave A1 + A1-Ext: Real 3-repo clean dry-run slashes 83 baseline tasks & 32 MIG-RT items cleanly', async (t) => {
  const dirs = ['ProcThreeTree', 'tokyo-platform', 'Ultra-Water'].map((n) => [n, path.join(SCRATCH_UPSTREAM, n)]);
  if (!dirs.every(([, d]) => fs.existsSync(d))) return t.skip('Upstream scratch repos not present');

  let totalTasks = 0;
  let totalRuntime = 0;
  let totalMigRt = 0;
  for (const [, dir] of dirs) {
    const res = await migrateThreeRepo(dir, { dryRun: true, solvePlan: true });
    assert.equal(validateMigrateIr(res.ir).valid, true);
    assert.equal(validateSolverPlan(res.solverPlan).valid, true);
    totalTasks += res.ir.workItems.length;
    totalRuntime += res.ir.summary.runtimeWorkItems;
    totalMigRt += res.ir.workItems.filter((w) => w.id.startsWith('MIG-RT-')).length;
  }
  assert.ok(totalMigRt <= 5, `Expected MIG-RT to drop from 32 to <=5, got ${totalMigRt}`);
  assert.ok(totalTasks <= 26, `Expected total guided tasks to drop from 83 to <=26, got ${totalTasks}`);
  assert.ok(totalRuntime <= 20, `Expected app-runtime tasks <=20, got ${totalRuntime}`);
});
