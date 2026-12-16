// Wave 3 Lane 3C regression tests: live Wave 3 GPU ecosystem lowering, R3F/Drei Wave 3 tags,
// DecalGeometry, RectAreaLight, standalone .ktx2, crowd-instanced skinning (setPreSkin),
// timestampQueries / setDrsScale / R3F static shadowBounds, drop-in renderer wiring, and llms.txt sync.

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { migrateThreeRepo } from '../../src/migrate/index.mjs';
import { createMigrationProgram, loadTypeScript } from '../../src/migrate/frontend/ts-program.mjs';
import { analyzePassGraph } from '../../src/migrate/frontend/pass-graph-analyzer.mjs';
import { matchPostFxPasses } from '../../src/migrate/recognizers/postfx-matcher.mjs';
import { WebGLRenderer } from '../../src/renderer.mjs';
import { Scene, PerspectiveCamera, RectAreaLight } from '../../src/scene-graph.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_ROOT = path.resolve(__dirname, '../..');

async function assertValidSyntax(fileName, text) {
  const ts = await loadTypeScript();
  const isTsx = fileName.endsWith('.tsx');
  const isJsx = fileName.endsWith('.jsx');
  const isTs = fileName.endsWith('.ts') || isTsx;
  const kind = isTsx ? ts.ScriptKind.TSX : isJsx ? ts.ScriptKind.JSX : isTs ? ts.ScriptKind.TS : ts.ScriptKind.JS;
  const sf = ts.createSourceFile(fileName, text, ts.ScriptTarget.ES2022, true, kind);
  const parseDiags = sf.parseDiagnostics ?? [];
  assert.equal(
    parseDiags.length,
    0,
    `Syntax error(s) in migrated ${fileName}:\n${parseDiags.map((d) => ts.flattenDiagnosticMessageText(d.messageText, '\n')).join('\n')}\n---\n${text}`,
  );
}

describe('Wave 3 Lane 3C — Live GPU Ecosystem Lowering, Drop-in Sync & llms.txt Contract', () => {
  it('1. lowers pmndrs N8AO / DepthOfField / VolumetricFog / AutoExposure / Outline to live Wave 3 renderer setters + applyToViewer', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-pmndrs',
      files: {
        'src/main.js': `import * as THREE from 'three';
import {
  EffectComposer,
  RenderPass,
  EffectPass,
  DepthOfFieldEffect,
  VolumetricFogEffect,
  AutoExposureEffect,
  OutlineEffect,
} from 'postprocessing';
import { N8AOPostPass } from 'n8ao';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1.6, 0.1, 200);
const renderer = new THREE.WebGLRenderer({ antialias: true });
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
composer.addPass(new N8AOPostPass(scene, camera, 1280, 720));
composer.addPass(new EffectPass(
  camera,
  new DepthOfFieldEffect(camera, { focusDistance: 6.5, aperture: 2.8, bokehScale: 2 }),
  new VolumetricFogEffect({ density: 0.025, heightFalloff: 0.12, anisotropy: 0.6 }),
  new AutoExposureEffect({ adaptationRate: 2.5, keyValue: 0.2 }),
  new OutlineEffect({ edgeStrength: 2.5 }),
));
composer.render();
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/main.js', out);
    assert.ok(out.includes('setXeGTAO'), out);
    assert.ok(out.includes('setDoF'), out);
    assert.ok(out.includes('focusDistance: 6.5'), out);
    assert.ok(out.includes('setFroxelFog'), out);
    assert.ok(out.includes('density: 0.025'), out);
    assert.ok(out.includes('setAutoExposure'), out);
    assert.ok(out.includes('adaptSpeedUp: 2.5'), out);
    assert.ok(out.includes('setStyle'), out);
    assert.ok(out.includes(`mode: 'toon'`), out);
    assert.ok(!out.includes(`from 'postprocessing'`), out);
    assert.ok(!out.includes(`from 'n8ao'`), out);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('2. lowers ToneMappingEffect({ adaptive: true }) to agx + live setAutoExposure', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-adaptive-tm',
      files: {
        'src/tm.js': `import * as THREE from 'three';
import { EffectComposer, EffectPass, ToneMappingEffect } from 'postprocessing';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1.5, 0.1, 100);
const renderer = new THREE.WebGLRenderer();
const composer = new EffectComposer(renderer);
composer.addPass(new EffectPass(camera, new ToneMappingEffect({ adaptive: true, adaptationRate: 1.8, middleGrey: 0.18 })));
composer.render();
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/tm.js', out);
    assert.ok(out.includes(`toneMapping: 'agx'`), out);
    assert.ok(out.includes('setAutoExposure'), out);
    assert.ok(out.includes('adaptSpeedUp: 1.8'), out);
    assert.ok(out.includes('keyValue: 0.18'), out);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('3. lowers R3F <EffectComposer> (<N8AO>, <DepthOfField>, <VolumetricFog>, <AutoExposure>, <Outline>) to live Wave 3 onReady calls', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-r3f-fx',
      files: {
        'src/FxApp.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import {
  EffectComposer,
  N8AO,
  DepthOfField,
  VolumetricFog,
  AutoExposure,
  Outline,
  ToneMapping,
} from '@react-three/postprocessing';

export function FxApp() {
  return (
    <Canvas shadows>
      <mesh>
        <sphereGeometry args={[1, 24, 16]} />
        <meshStandardMaterial color="#d4a24c" roughness={0.35} />
      </mesh>
      <EffectComposer>
        <N8AO aoRadius={0.6} intensity={1.4} />
        <DepthOfField focusDistance={7} bokehScale={2} />
        <VolumetricFog density={0.02} heightFalloff={0.1} anisotropy={0.5} />
        <AutoExposure adaptationRate={2.0} middleGrey={0.18} />
        <Outline edgeStrength={2} />
        <ToneMapping />
      </EffectComposer>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/FxApp.tsx', out);
    assert.ok(out.includes('viewer.renderer?.setXeGTAO?.({ aoOnly: true, radius: 0.6, intensity: 1.4 })'), out);
    assert.ok(out.includes('viewer.renderer?.setDoF?.({ enabled: true, focusDistance: 7, maxCocPx: (2) * 4 })'), out);
    assert.ok(out.includes('viewer.renderer?.setFroxelFog?.({ density: 0.02, heightFalloff: 0.1, anisotropy: 0.5 })'), out);
    assert.ok(out.includes('viewer.renderer?.setAutoExposure?.({ enabled: true, adaptSpeedUp: 2.0, keyValue: 0.18 })'), out);
    assert.ok(out.includes(`viewer.renderer?.setStyle?.({ mode: 'toon', outlineEnabled: true, outlineWidth: 2 })`), out);
    assert.ok(!out.includes('@react-three/postprocessing'), out);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('4. lowers DecalGeometry (named + inline) and Drei <Decal> to scene.addDecal + setDecals', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-decals',
      files: {
        'src/decals.ts': `import * as THREE from 'three';
import { DecalGeometry } from 'three/addons/geometries/DecalGeometry.js';

export async function mountDecals() {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1.6, 0.1, 100);
  const wall = new THREE.Mesh(new THREE.BoxGeometry(4, 3, 0.2), new THREE.MeshStandardMaterial({ color: 0xcccccc }));
  scene.add(wall);
  const decalGeo = new DecalGeometry(wall, new THREE.Vector3(0, 1.2, 0.1), new THREE.Euler(0, 0, 0), new THREE.Vector3(1.2, 0.8, 0.4));
  const decalMat = new THREE.MeshStandardMaterial({ color: 0x222222, opacity: 0.85, roughness: 0.7 });
  const scorch = new THREE.Mesh(decalGeo, decalMat);
  scene.add(scorch);
  scene.add(new THREE.Mesh(new DecalGeometry(wall, new THREE.Vector3(1, 0.5, 0.1), new THREE.Euler(0, 0.2, 0), new THREE.Vector3(0.6, 0.6, 0.2)), new THREE.MeshStandardMaterial({ color: 0x993322 })));
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.render(scene, camera);
  return renderer;
}
`,
        'src/DecalR3f.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { Decal, useTexture } from '@react-three/drei';

export function DecalR3f() {
  const logo = useTexture('/textures/logo.ktx2');
  return (
    <Canvas>
      <mesh position={[0, 1, 0]}>
        <boxGeometry args={[2, 2, 2]} />
        <meshStandardMaterial color="#888888" />
        <Decal position={[0, 0, 1]} rotation={[0, 0, 0]} scale={[0.8, 0.8, 0.5]} map={logo} />
      </mesh>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const tsOut = res.files.find((f) => f.file === 'src/decals.ts').text;
    const tsxOut = res.files.find((f) => f.file === 'src/DecalR3f.tsx').text;
    await assertValidSyntax('src/decals.ts', tsOut);
    await assertValidSyntax('src/DecalR3f.tsx', tsxOut);

    assert.ok(tsOut.includes('scene.addDecal(scorch)'), tsOut);
    assert.ok(tsOut.includes('scene.addDecal({'), tsOut);
    assert.ok(tsOut.includes('setDecals'), tsOut);
    assert.ok(!tsOut.includes('DecalGeometry'), tsOut);

    assert.ok(tsxOut.includes('scene.addDecal('), tsxOut);
    assert.ok(tsxOut.includes('baseColorTexture: logo'), tsxOut);
    assert.ok(tsxOut.includes('viewer.renderer?.setDecals?.(['), tsxOut);
    assert.ok(tsxOut.includes(`const logo = '/textures/logo.ktx2';`), tsxOut);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('5. lowers RectAreaLight + strips RectAreaLightUniformsLib.init() + lowers R3F <rectAreaLight> to addAreaLight & setAreaLights', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-area-lights',
      files: {
        'src/area.ts': `import * as THREE from 'three';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';

export async function buildStudio() {
  RectAreaLightUniformsLib.init();
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1.6, 0.1, 100);
  const softbox = new THREE.RectAreaLight(0xfff6e8, 8, 4, 2);
  softbox.position.set(0, 4, 2);
  scene.add(softbox);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.render(scene, camera);
  return renderer;
}
`,
        'src/AreaR3f.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';

export function AreaR3f() {
  return (
    <Canvas>
      <rectAreaLight width={5} height={2.5} intensity={10} color="#ffe8cc" position={[0, 4, 3]} />
      <mesh>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial color="#808080" roughness={0.25} />
      </mesh>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const tsOut = res.files.find((f) => f.file === 'src/area.ts').text;
    const tsxOut = res.files.find((f) => f.file === 'src/AreaR3f.tsx').text;
    await assertValidSyntax('src/area.ts', tsOut);
    await assertValidSyntax('src/AreaR3f.tsx', tsxOut);

    assert.ok(!tsOut.includes('RectAreaLightUniformsLib'), tsOut);
    assert.ok(tsOut.includes('scene.addAreaLight(softbox)'), tsOut);
    assert.ok(tsOut.includes('setAreaLights'), tsOut);

    assert.ok(tsxOut.includes(`scene.addAreaLight({ type: 'rect', color: "#ffe8cc", intensity: 10, pos: [0, 4, 3], width: 5, height: 2.5 })`), tsxOut);
    assert.ok(tsxOut.includes('viewer.renderer?.setAreaLights?.(['), tsxOut);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('6. lowers KTX2Loader (chained & standalone) and useLoader(KTX2Loader, ...) directly to native compressed .ktx2 GPU URLs', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-ktx2',
      files: {
        'src/ktx.ts': `import * as THREE from 'three';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';

export async function loadCompressedMaterial(renderer: THREE.WebGLRenderer) {
  const ktx2 = new KTX2Loader().setTranscoderPath('/basis/').detectSupport(renderer);
  const albedo = await ktx2.loadAsync('/assets/brick_albedo.ktx2');
  const normal = ktx2.load('/assets/brick_normal.ktx2');
  const raw = await ktx2.transcode(new Uint8Array(128));
  ktx2.dispose();
  return { mat: new THREE.MeshStandardMaterial({ map: albedo, normalMap: normal }), raw };
}
`,
        'src/KtxR3f.tsx': `import React from 'react';
import { Canvas, useLoader } from '@react-three/fiber';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';

export function KtxPanel() {
  const tex = useLoader(KTX2Loader, '/assets/panel_bc7.ktx2');
  return (
    <Canvas>
      <mesh>
        <planeGeometry args={[2, 2]} />
        <meshStandardMaterial map={tex} />
      </mesh>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const tsOut = res.files.find((f) => f.file === 'src/ktx.ts').text;
    const tsxOut = res.files.find((f) => f.file === 'src/KtxR3f.tsx').text;
    await assertValidSyntax('src/ktx.ts', tsOut);
    await assertValidSyntax('src/KtxR3f.tsx', tsxOut);

    assert.ok(!tsOut.includes('setTranscoderPath'), tsOut);
    assert.ok(!tsOut.includes('detectSupport'), tsOut);
    assert.ok(tsOut.includes(`Promise.resolve('/assets/brick_albedo.ktx2')`), tsOut);
    assert.ok(tsOut.includes(`'/assets/brick_normal.ktx2'`), tsOut);
    assert.ok(tsOut.includes(`from '@gelatin/engine/gltf'`), tsOut);
    assert.ok(tsOut.includes('transcodeKtx2Async('), tsOut);
    assert.ok(tsOut.includes('baseColorTexture: albedo'), tsOut);

    assert.ok(tsxOut.includes(`const tex = '/assets/panel_bc7.ktx2';`), tsxOut);
    assert.ok(!tsxOut.includes('KTX2Loader'), tsxOut);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('7. lowers instanced skinned crowds (SkinnedMesh loop, SkeletonUtils.clone & R3F <skinnedMesh>) to crowd skinning + setPreSkin(true)', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-skinned-crowd',
      files: {
        'src/crowd.ts': `import * as THREE from 'three';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';

export async function spawnCrowd(baseAsset: any, skeleton: any) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1.6, 0.1, 200);
  const clones = [];
  for (let i = 0; i < 64; i++) {
    const avatar = new THREE.SkinnedMesh(new THREE.BoxGeometry(0.5, 1.8, 0.4), new THREE.MeshStandardMaterial({ color: 0x4488cc }));
    avatar.bind(skeleton);
    scene.add(avatar);
    clones.push(SkeletonUtils.clone(baseAsset));
  }
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.render(scene, camera);
  return { renderer, clones };
}
`,
        'src/CrowdR3f.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';

export function CrowdR3f({ geom, mat, skel }: any) {
  return (
    <Canvas>
      <skinnedMesh geometry={geom} material={mat} skeleton={skel} position={[0, 0, 0]} />
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const tsOut = res.files.find((f) => f.file === 'src/crowd.ts').text;
    const tsxOut = res.files.find((f) => f.file === 'src/CrowdR3f.tsx').text;
    await assertValidSyntax('src/crowd.ts', tsOut);
    await assertValidSyntax('src/CrowdR3f.tsx', tsxOut);

    assert.ok(tsOut.includes('skinIndex: scene.addSkin(skeleton)'), tsOut);
    assert.ok(tsOut.includes('setPreSkin?.(true)'), tsOut);
    assert.ok(!tsOut.includes('SkeletonUtils'), tsOut);

    assert.ok(tsxOut.includes('skinIndex: scene.addSkin(skel)'), tsxOut);
    assert.ok(tsxOut.includes('viewer.renderer?.setPreSkin?.(true)'), tsxOut);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('8. lowers trackTimestamp, dynamic setPixelRatio -> setDrsScale, and R3F static shadowBounds / AdaptiveDpr / timestampQueries', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave3-perf-shadows',
      files: {
        'src/perf.ts': `import * as THREE from 'three';

export async function mountProfiled() {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1.6, 0.1, 200);
  const renderer = new THREE.WebGLRenderer({ antialias: true, trackTimestamp: true });
  renderer.setPixelRatio(0.75);
  renderer.render(scene, camera);
  return renderer;
}
`,
        'src/ShadowPerfR3f.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { AdaptiveDpr } from '@react-three/drei';

export function ShadowPerfR3f() {
  return (
    <Canvas shadows gl={{ antialias: true, trackTimestamp: true }}>
      <AdaptiveDpr />
      <directionalLight
        position={[30, 50, 20]}
        intensity={3}
        castShadow
        shadow-autoUpdate={false}
        shadow-camera-left={-40}
        shadow-camera-right={40}
        shadow-camera-top={30}
        shadow-camera-bottom={-30}
        shadow-camera-near={5}
        shadow-camera-far={150}
      />
      <mesh>
        <boxGeometry args={[2, 2, 2]} />
        <meshStandardMaterial color="#aa8866" />
      </mesh>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const tsOut = res.files.find((f) => f.file === 'src/perf.ts').text;
    const tsxOut = res.files.find((f) => f.file === 'src/ShadowPerfR3f.tsx').text;
    await assertValidSyntax('src/perf.ts', tsOut);
    await assertValidSyntax('src/ShadowPerfR3f.tsx', tsxOut);

    assert.ok(tsOut.includes('timestampQueries: true'), tsOut);
    assert.ok(tsOut.includes('drs: true'), tsOut);
    assert.ok(tsOut.includes('renderer.renderer?.setDrsScale?.(0.75)'), tsOut);

    assert.ok(tsxOut.includes('timestampQueries={true}'), tsxOut);
    assert.ok(tsxOut.includes('drs={true}'), tsxOut);
    assert.ok(tsxOut.includes('shadowAutoUpdate: false'), tsxOut);
    assert.ok(tsxOut.includes('shadowBounds: { left: -40, right: 40, bottom: -30, top: 30, near: 5, far: 150 }'), tsxOut);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('9. postfx-matcher recognizes Wave 3 passes (VolumetricFog, AutoExposure, N8AO, DoF, Outline) and lifts autoExposure-only chains to Tier 2', async () => {
    const ctx = await createMigrationProgram({
      files: {
        'src/autoexp.js': `import * as THREE from 'three';
const LEVELS = 4;
export class AutoExpPost {
  constructor(renderer) {
    this.renderer = renderer;
    this.meterRT = new THREE.WebGLRenderTarget(32, 32);
    this.adapt = [0, 1].map(() => new THREE.WebGLRenderTarget(1, 1));
    this.levels = Array.from({ length: LEVELS }, () => new THREE.WebGLRenderTarget(64, 64));
    this.matMeter = new THREE.ShaderMaterial({ uniforms: { tSrc: { value: null } } });
    this.matAdapt = new THREE.ShaderMaterial({ uniforms: { tPrev: { value: null } } });
    this.matDown = new THREE.ShaderMaterial({ uniforms: { tSrc: { value: null } } });
    this.matComp = new THREE.ShaderMaterial({});
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.matComp);
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this._cur = 0;
  }
  _pass(mat, target) { this.mesh.material = mat; this.renderer.setRenderTarget(target); this.renderer.render(this.mesh, this.camera); }
  _blit(mat, src, t) { mat.uniforms.tSrc.value = src; this._pass(mat, t); }
  render() {
    this._pass(this.matMeter, this.meterRT);
    this.matAdapt.uniforms.tPrev.value = this.adapt[this._cur].texture;
    this._cur ^= 1;
    this._pass(this.matAdapt, this.adapt[this._cur]);
    for (let i = 1; i < LEVELS; i++) this._blit(this.matDown, this.levels[i - 1].texture, this.levels[i]);
    this._pass(this.matComp, null);
  }
}
`,
        'src/composer.js': `import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { BokehPass } from 'three/addons/postprocessing/BokehPass.js';
import { OutlinePass } from 'three/addons/postprocessing/OutlinePass.js';
export function buildComposer(renderer, scene, camera) {
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(new GTAOPass(scene, camera));
  composer.addPass(new BokehPass(scene, camera, {}));
  composer.addPass(new OutlinePass({ x: 1280, y: 720 }, scene, camera));
  return composer;
}
`,
      },
    });
    const dag = analyzePassGraph(ctx);
    const res = matchPostFxPasses(dag, ctx);
    assert.equal(res.matched, true);
    const manualMatch = res.matches.find((m) => m.kind === 'manual-postfx-chain');
    assert.ok(manualMatch);
    assert.equal(manualMatch.hasAutoExposure, true);
    assert.equal(res.workItems.length, 0, 'Wave 3 native passes + auto-exposure should lift cleanly without Tier-3 work items');
    assert.ok(res.dagNodes.every((n) => n.status === 'lifted_tier2'));
    assert.ok(manualMatch.collapsed.some((s) => s.includes('setAutoExposure')));
    const compMatch = res.matches.find((m) => m.kind === 'effect-composer');
    assert.ok(compMatch);
    assert.equal(compMatch.customPasses.length, 0);
    assert.ok(compMatch.collapsedStages.some((s) => s.option?.includes('setXeGTAO')));
    assert.ok(compMatch.collapsedStages.some((s) => s.option?.includes('setDoF')));
    assert.ok(compMatch.collapsedStages.some((s) => s.option?.includes('setSelection')));
  });

  it('10. drop-in WebGLRenderer forwards setDrsScale/getDrsScale, timestampQueries, and syncs RectAreaLight into g4Scene.areaLights', () => {
    const renderer = new WebGLRenderer({ antialias: true, trackTimestamp: true });
    assert.equal(renderer.getDrsScale(), 1.0);
    assert.equal(renderer.setDrsScale(0.72), 0.72);
    assert.equal(renderer.getDrsScale(), 0.72);
    assert.equal(renderer.setDrsScale(0.1), 0.5); // clamped to [0.5, 1.0]

    const scene = new Scene();
    const camera = new PerspectiveCamera(50, 1.5, 0.1, 100);
    const area = new RectAreaLight(0xffe0c0, 6, 3.5, 1.5);
    area.position.set(1, 3, -2);
    scene.add(area);
    renderer.render(scene, camera);

    assert.ok(Array.isArray(renderer._g4Scene?.areaLights));
    assert.equal(renderer._g4Scene.areaLights.length, 1);
    assert.equal(renderer._g4Scene.areaLights[0].type, 'rect');
    assert.equal(renderer._g4Scene.areaLights[0].width, 3.5);
    assert.equal(renderer._g4Scene.areaLights[0].height, 1.5);
    assert.deepEqual(renderer._g4Scene.areaLights[0].pos, [1, 3, -2]);
    renderer.dispose();
  });

  it('11. llms.txt playbook documents all Wave 1-3 Gelatin capabilities and strict PASS vs PARTIAL verification gate', () => {
    const llms = fs.readFileSync(path.join(BRIDGE_ROOT, 'llms.txt'), 'utf8');
    const requiredTokens = [
      'BC7',
      'BC5',
      'ETC2',
      'ASTC',
      '.ktx2',
      'setTAAU',
      'setXeGTAO',
      'setFroxelFog',
      'setAutoExposure',
      'setDoF',
      'setStyle',
      'setDecals',
      'setAreaLights',
      'setVsm',
      'setRvt',
      'setPreSkin(true)',
      'setDrsScale',
      'timestampQueries: true',
      'PhysicsSector64',
      'raycastBatch',
      'createWorkerPool',
      'transcodeKtx2Async',
      'PASS',
      'PARTIAL',
      '--allow-partial',
    ];
    for (const tok of requiredTokens) {
      assert.ok(llms.includes(tok), `Expected llms.txt to document "${tok}"`);
    }
  });
});
