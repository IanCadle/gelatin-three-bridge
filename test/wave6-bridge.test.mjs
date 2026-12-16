// Wave 6 Lane 6D — Complete @gelatin/three-bridge Runtime + Addons + Static AST Migrator Test Suite (B1–B8)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import * as THREE from '../src/index.mjs';
import { toGelatinMesh } from '../src/geometry.mjs';
import { isFastPathMaterial, toGelatinMaterial, toGelatinTexture } from '../src/materials.mjs';
import { Reflector } from '../src/addons/objects/Reflector.mjs';
import { OutlinePass } from '../src/addons/postprocessing/OutlinePass.mjs';
import { EffectComposer } from '../src/addons/postprocessing/EffectComposer.mjs';
import { RenderPass } from '../src/addons/postprocessing/RenderPass.mjs';
import { TransformControls } from '../src/addons/controls/TransformControls.mjs';
import { NURBSCurve as AddonNURBSCurve, NURBSUtils } from '../src/addons/curves/NURBSCurve.mjs';
import * as SkeletonUtils from '../src/addons/utils/SkeletonUtils.mjs';
import * as Addons from '../src/addons/Addons.mjs';

import { createMigrationProgram, loadTypeScript } from '../src/migrate/frontend/ts-program.mjs';
import { buildSymbolTable } from '../src/migrate/frontend/symbol-table.mjs';
import { analyzePassGraph } from '../src/migrate/frontend/pass-graph-analyzer.mjs';
import { matchWboitAndMirrorPasses } from '../src/migrate/recognizers/wboit-mirror-matcher.mjs';
import { matchPostFxPasses } from '../src/migrate/recognizers/postfx-matcher.mjs';
import { lowerSceneMath } from '../src/migrate/lowerers/tier1-scene-math.mjs';
import { lowerGeomMat } from '../src/migrate/lowerers/tier1-geom-mat.mjs';
import { lowerEcosystem } from '../src/migrate/lowerers/tier1-ecosystem.mjs';
import { lowerR3fDrei } from '../src/migrate/lowerers/tier1-r3f-drei.mjs';
import { PatchSet, planImportEdits } from '../src/migrate/codegen/patch-emitter.mjs';
import { lintSourceText } from '../src/migrate/ir/purity-linter.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

function quatAngleRad(a, b) {
  const dot = Math.min(1, Math.abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w));
  return 2 * Math.acos(dot);
}

/** Run the full Tier-1 AST lowering pipeline on an in-memory file, verify zero TS parse errors and Gate 0 purity. */
async function runTier1Lower(code, fileName = 'src/app.ts', { expectPure = true } = {}) {
  const ts = await loadTypeScript();
  const prog = await createMigrationProgram({ files: { [fileName]: code } });
  const sym = buildSymbolTable(prog);
  const sf = prog.sourceFiles[0];
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];
  const diagnostics = [];
  const extraRemoveModules = [];
  const ctx = {
    sourceFile: sf,
    relFile: fileName,
    ts,
    checker: prog.checker,
    symbolTable: sym,
    patches,
    imports,
    workItems,
    diagnostics,
    extraRemoveModules,
    options: {},
  };

  lowerR3fDrei(ctx);
  lowerEcosystem(ctx);
  lowerSceneMath(ctx);
  lowerGeomMat(ctx);

  const addImports = [];
  for (const [from, names] of imports.entries()) {
    const named = [];
    for (const n of names) {
      if (n.startsWith('default:')) addImports.push({ from, defaultImport: n.slice(8) });
      else named.push(n);
    }
    if (named.length) addImports.push({ from, named });
  }
  const { edits: importEdits } = planImportEdits(sf, ts, {
    removeModules: [/^three(?:\/|$)/, ...extraRemoveModules],
    addImports,
  });
  patches.addAll(importEdits);

  const out = patches.apply();
  const isTsx = fileName.endsWith('.tsx') || fileName.endsWith('.jsx');
  const scriptKind = isTsx ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
  const parsed = ts.createSourceFile(fileName, out, ts.ScriptTarget.Latest, true, scriptKind);
  const parseDiags = parsed.parseDiagnostics ?? [];
  assert.equal(
    parseDiags.length,
    0,
    `Lowered code in ${fileName} has syntax error(s): ${parseDiags.map((d) => ts.flattenDiagnosticMessageText(d.messageText, '\n')).join('; ')}\n---\n${out}`,
  );
  const purity = lintSourceText(fileName, out, ts);
  if (expectPure) {
    assert.equal(
      purity.violations.length,
      0,
      `Gate 0 purity failed for ${fileName}: ${JSON.stringify(purity.violations)}\n---\n${out}`,
    );
  }
  return { out, workItems, diagnostics, purity, sym };
}

function makeMockG4() {
  const calls = {
    setScene: 0,
    updateMaterial: 0,
    createExternalTexture: [],
    updateTexture: [],
    externalHandleUpdates: [],
    setRenderOrder: [],
    setLayerMask: [],
    setCameraLayerMask: [],
    setLights: [],
    addPlanarMirror: [],
    mirrorSetPlane: [],
    createTransformGizmo: [],
    gizmoCalls: [],
    setSelection: [],
  };
  const g4 = {
    initialized: true,
    _settings: {},
    setScene() { calls.setScene++; },
    updatePositions() {},
    updateTransform() {},
    updateMeshVertices() {},
    updateMaterial() { calls.updateMaterial++; },
    setEnvironment() {},
    setLights(l) { calls.setLights.push(l.map((x) => ({ ...x }))); },
    setAreaLights() {},
    setHDRI() {},
    setToneMapping() {},
    setClipPlanes() {},
    setRenderOrder(id, ro) { calls.setRenderOrder.push({ id, ro }); },
    setLayerMask(id, mask) { calls.setLayerMask.push({ id, mask }); },
    setCameraLayerMask(mask) { calls.setCameraLayerMask.push(mask); },
    createExternalTexture(src, opts) {
      calls.createExternalTexture.push({ src, opts });
      return {
        id: opts?.id ?? 'ext_tex',
        update(nextSrc) { calls.externalHandleUpdates.push({ id: opts?.id, nextSrc }); },
        dispose() {},
      };
    },
    updateTexture(handle, src, opts) {
      calls.updateTexture.push({ handle, src, opts });
    },
    addPlanarMirror(idOrOpts, maybeOpts) {
      const opts = typeof idOrOpts === 'string' ? { id: idOrOpts, ...(maybeOpts ?? {}) } : idOrOpts;
      calls.addPlanarMirror.push(opts);
      return {
        setPlane(plane) { calls.mirrorSetPlane.push(plane); },
        dispose() {},
      };
    },
    createTransformGizmo(opts) {
      calls.createTransformGizmo.push(opts);
      const handle = {
        _opts: opts,
        attach(id, trs) { calls.gizmoCalls.push({ fn: 'attach', id, trs }); },
        detach() { calls.gizmoCalls.push({ fn: 'detach' }); },
        setMode(m) { calls.gizmoCalls.push({ fn: 'setMode', m }); },
        setSpace(s) { calls.gizmoCalls.push({ fn: 'setSpace', s }); },
        setSize(sz) { calls.gizmoCalls.push({ fn: 'setSize', sz }); },
        setSnap(sn) { calls.gizmoCalls.push({ fn: 'setSnap', sn }); },
        setEnabled(en) { calls.gizmoCalls.push({ fn: 'setEnabled', en }); },
        dispose() { calls.gizmoCalls.push({ fn: 'dispose' }); },
      };
      return handle;
    },
    setSelection(ids, opts) {
      calls.setSelection.push({ ids: [...ids], opts });
    },
    getTelemetry() { return { drawCalls: 1 }; },
    render() {},
    dispose() {},
  };
  return { g4, calls };
}

// ============================================================================
// Suite 1 — B1: Live Video & Dynamic Canvas Textures
// ============================================================================
describe('Wave 6 B1 — Live Video & Dynamic Canvas Textures', () => {
  it('1. VideoTexture & CanvasTexture set dynamic=true, expose video/canvas dimensions, gate readyState, and map toGelatinTexture', () => {
    const mockVideo = { videoWidth: 1920, videoHeight: 1080, readyState: 0, HAVE_CURRENT_DATA: 2 };
    const vt = new THREE.VideoTexture(mockVideo);
    assert.equal(vt.dynamic, true);
    assert.equal(vt.isVideoTexture, true);
    assert.equal(vt.width, 1920);
    assert.equal(vt.height, 1080);

    const v0 = vt.version;
    vt.update(); // readyState 0 < 2 -> must not bump
    assert.equal(vt.version, v0);
    mockVideo.readyState = 4;
    vt.update(); // readyState >= 2 -> bumps version
    assert.equal(vt.version, v0 + 1);

    const vf = { displayWidth: 1280, displayHeight: 720 };
    const vtFrame = new THREE.VideoTexture(vf);
    assert.equal(vtFrame.width, 1280);
    assert.equal(vtFrame.height, 720);

    vt.repeat.set(2, 3);
    const gVid = toGelatinTexture(vt);
    assert.equal(gVid.dynamic, true);
    assert.equal(gVid.isVideoTexture, true);
    assert.equal(gVid.dimension, 'external');
    assert.equal(gVid.source, mockVideo);
    assert.deepEqual(gVid.uvScale, [2, 3]);

    const mockCanvas = { width: 512, height: 256 };
    const ct = new THREE.CanvasTexture(mockCanvas);
    assert.equal(ct.dynamic, true);
    assert.equal(ct.isCanvasTexture, true);
    assert.equal(ct.width, 512);
    assert.equal(ct.height, 256);
    const gCan = toGelatinTexture(ct);
    assert.equal(gCan.dynamic, true);
    assert.equal(gCan.isCanvasTexture, true);
    assert.equal(gCan.source, mockCanvas);
    assert.equal(ct.clone().dynamic, true);
  });

  it('2. WebGLRenderer._syncScene streams live VideoTexture & CanvasTexture via createExternalTexture/update with ZERO setScene rebuilds', () => {
    const renderer = new THREE.WebGLRenderer();
    const { g4, calls } = makeMockG4();
    renderer._g4Renderer = g4;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const canvasObj = { width: 256, height: 256, tag: 'c0' };
    const videoObj = { videoWidth: 640, videoHeight: 360, readyState: 3 };
    const cTex = new THREE.CanvasTexture(canvasObj);
    const vTex = new THREE.VideoTexture(videoObj);

    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.MeshStandardMaterial({ map: cTex, emissiveMap: vTex }),
    );
    scene.add(mesh);

    // Frame 0: initial scene upload + register both external textures
    renderer._syncScene(scene, camera);
    assert.equal(calls.setScene, 1);
    assert.equal(calls.createExternalTexture.length, 2);
    assert.equal(calls.updateMaterial, 0);

    // Frames 1..4: bump CanvasTexture.needsUpdate and stream live VideoTexture frames
    for (let f = 0; f < 4; f++) {
      cTex.needsUpdate = true;
      renderer._syncScene(scene, camera);
    }
    assert.equal(calls.setScene, 1, 'dynamic texture ticks must never trigger setScene rebuild');
    assert.equal(calls.updateMaterial, 0, 'dynamic texture ticks must never trigger full material rebuild');
    assert.equal(calls.externalHandleUpdates.length, 8, '4 canvas updates + 4 live video frame updates');
  });

  it('3. AST lowerer rewrites CanvasTexture + VideoTexture + needsUpdate to createExternalTexture/updateTexture (no setTexture/getImageData)', async () => {
    const code = `
      import * as THREE from 'three';
      export function setupMedia(canvas: HTMLCanvasElement, video: HTMLVideoElement, viewer: any) {
        const cTex = new THREE.CanvasTexture(canvas);
        const vTex = new THREE.VideoTexture(video);
        cTex.needsUpdate = true;
        vTex.needsUpdate = true;
        return { cTex, vTex };
      }
    `;
    const { out, workItems } = await runTier1Lower(code);
    assert.equal(workItems.length, 0);
    assert.ok(out.includes('viewer.createExternalTexture(canvas'), out);
    assert.ok(out.includes('viewer.createExternalTexture(video'), out);
    assert.ok(out.includes('viewer.updateTexture(cTex'), out);
    assert.ok(out.includes('viewer.updateTexture(vTex'), out);
    assert.ok(!out.includes('getImageData'), 'must not regress to slow CPU getImageData');
    assert.ok(!out.includes('viewer.setTexture'), 'must replace legacy setTexture');
  });

  it('4. AST lowerer rewrites Drei useVideoTexture into createExternalTexture with Gate 0 purity', async () => {
    const code = `
      import React from 'react';
      import { Canvas } from '@react-three/fiber';
      import { useVideoTexture } from '@react-three/drei';
      function Screen() {
        const tex = useVideoTexture('/demo.mp4');
        return (
          <mesh>
            <planeGeometry args={[4, 2]} />
            <meshBasicMaterial map={tex} />
          </mesh>
        );
      }
      export function App() {
        return <Canvas><Screen /></Canvas>;
      }
    `;
    const { out } = await runTier1Lower(code, 'src/VideoApp.tsx');
    assert.ok(out.includes('viewer.createExternalTexture('), out);
    assert.ok(out.includes("'/demo.mp4'"), out);
  });
});

// ============================================================================
// Suite 2 — B2: Render Order & 32-Bit Layers
// ============================================================================
describe('Wave 6 B2 — Render Order & 32-Bit Layers', () => {
  it('5. Layers uses unsigned 32-bit masks (bit 31 safe), copy/clone, and Object3D.copy preserves layers & renderOrder', () => {
    const l = new THREE.Layers();
    assert.equal(l.mask, 1);
    l.set(31);
    assert.equal(l.mask, 0x80000000);
    assert.equal(l.isEnabled(31), true);
    assert.equal(l.isEnabled(0), false);
    l.enableAll();
    assert.equal(l.mask, 0xffffffff);
    l.disable(31);
    assert.equal(l.mask, 0x7fffffff);
    l.toggle(5);
    assert.equal(l.isEnabled(5), false);
    l.disableAll();
    assert.equal(l.mask, 0);

    const a = new THREE.Layers(); a.set(31);
    const b = new THREE.Layers(); b.set(31);
    const c = new THREE.Layers(); c.set(0);
    assert.equal(a.test(b), true);
    assert.equal(a.test(c), false);

    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
    mesh.renderOrder = 42;
    mesh.layers.set(31);
    const cloned = mesh.clone();
    assert.equal(cloned.renderOrder, 42);
    assert.equal(cloned.layers.mask, 0x80000000);
  });

  it('6. Raycaster honors 32-bit Layers masks including high bit 31', () => {
    const scene = new THREE.Scene();
    const m0 = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2));
    m0.name = 'layer0';
    m0.position.set(0, 0, -5);
    m0.layers.set(0);

    const m31 = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2));
    m31.name = 'layer31';
    m31.position.set(0, 0, -8);
    m31.layers.set(31);
    scene.add(m0, m31);
    scene.updateMatrixWorld(true);

    const rc = new THREE.Raycaster(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1));
    rc.layers.set(0);
    assert.deepEqual(rc.intersectObjects(scene.children).map((h) => h.object.name), ['layer0']);

    rc.layers.set(31);
    assert.deepEqual(rc.intersectObjects(scene.children).map((h) => h.object.name), ['layer31']);

    rc.layers.enableAll();
    assert.deepEqual(rc.intersectObjects(scene.children).map((h) => h.object.name), ['layer0', 'layer31']);
  });

  it('7. WebGLRenderer._syncScene propagates renderOrder, 32-bit layerMask (objects, camera, lights) with 0 rebuilds on updates', () => {
    const renderer = new THREE.WebGLRenderer();
    const { g4, calls } = makeMockG4();
    renderer._g4Renderer = g4;

    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    cam.layers.enable(3);

    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
    mesh.renderOrder = 10;
    mesh.layers.set(3);
    scene.add(mesh);

    const pt = new THREE.PointLight(0xffffff, 2, 10);
    pt.layers.set(3);
    scene.add(pt);

    renderer._syncScene(scene, cam);
    assert.equal(calls.setScene, 1);
    assert.deepEqual(calls.setCameraLayerMask, [0b1001]);
    assert.equal(renderer._g4Scene.objects[0].renderOrder, 10);
    assert.equal(renderer._g4Scene.objects[0].layerMask, 1 << 3);
    assert.equal(renderer._g4Scene.lights[0].layerMask, 1 << 3);

    // Mutate renderOrder, object layers, and camera layers incrementally -> 0 setScene rebuilds!
    mesh.renderOrder = 25;
    mesh.layers.set(31);
    cam.layers.enable(31);
    renderer._syncScene(scene, cam);
    assert.equal(calls.setScene, 1, 'changing renderOrder/layers must not trigger setScene rebuild');
    assert.equal(calls.setRenderOrder.at(-1).ro, 25);
    assert.equal(calls.setLayerMask.at(-1).mask, 0x80000000);
    assert.equal(calls.setCameraLayerMask.at(-1), ((1 << 0) | (1 << 3) | (1 << 31)) >>> 0);
  });

  it('8. AST lowerer folds pre-add & post-add renderOrder, object/camera/light layers, and new Layers()', async () => {
    const code = `
      import * as THREE from 'three';
      export function setupLayers() {
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
        const mask = new THREE.Layers();
        mask.set(2);
        const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
        mesh.renderOrder = 5;
        mesh.layers.set(2);
        scene.add(mesh);
        mesh.renderOrder = 9;
        mesh.layers.enable(4);
        camera.layers.enable(2);
        const pt = new THREE.PointLight(0xffffff, 2, 10);
        pt.layers.set(2);
        scene.add(pt);
        return { scene, camera, mask };
      }
    `;
    const { out } = await runTier1Lower(code);
    assert.ok(out.includes('renderOrder: 5'), out);
    assert.ok(out.includes('layerMask: ((1 << (2)) >>> 0)'), out);
    assert.ok(out.includes("setRenderOrder?.(\"mesh\", 9)"), out);
    assert.ok(out.includes('setLayerMask?.("mesh"'), out);
    assert.ok(out.includes('setCameraLayerMask?.(camera.layerMask)'), out);
    assert.ok(out.includes('{ mask: 1 }'), out);
  });

  it('9. AST lowerer forwards R3F renderOrder & layers props on <mesh> and <spotLight>', async () => {
    const code = `
      import React from 'react';
      import { Canvas } from '@react-three/fiber';
      export function App() {
        return (
          <Canvas>
            <spotLight position={[0, 5, 0]} layers={2} />
            <mesh renderOrder={12} layers={2}>
              <boxGeometry />
              <meshStandardMaterial color="#ff0000" />
            </mesh>
          </Canvas>
        );
      }
    `;
    const { out } = await runTier1Lower(code, 'src/LayersApp.tsx');
    assert.ok(out.includes('renderOrder: 12'), out);
    assert.ok(out.includes('layerMask: ((1 << (2)) >>> 0)'), out);
  });
});

// ============================================================================
// Suite 3 — B3: Multi-Material BufferGeometry.groups & Baked UV2 Lightmaps
// ============================================================================
describe('Wave 6 B3 — Multi-Material Sub-Mesh Groups & Baked Lightmaps', () => {
  it('10. BufferGeometry.addGroup/clearGroups invalidate _g4Cache and preserve groups in toGelatinMesh', () => {
    const geom = new THREE.BoxGeometry(1, 1, 1);
    const m1 = toGelatinMesh(geom);
    assert.equal(m1.groups.length, 6);
    assert.deepEqual(m1.groups.map((g) => g.materialIndex), [0, 1, 2, 3, 4, 5]);

    geom.clearGroups();
    const m2 = toGelatinMesh(geom);
    assert.equal(m2.groups, undefined);

    geom.addGroup(0, 18, 0);
    geom.addGroup(18, 18, 1);
    const m3 = toGelatinMesh(geom);
    assert.equal(m3.groups.length, 2);
    assert.deepEqual(m3.groups[1], { start: 18, count: 18, materialIndex: 1 });
  });

  it('11. WebGLRenderer._syncScene translates multi-material Mesh with ZERO vertex duplication & Raycaster resolves face.materialIndex', () => {
    const renderer = new THREE.WebGLRenderer();
    const { g4 } = makeMockG4();
    renderer._g4Renderer = g4;

    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const box = new THREE.BoxGeometry(2, 2, 2);
    const mats = [0xff0000, 0x00ff00, 0x0000ff, 0xffff00, 0xff00ff, 0x00ffff].map(
      (c) => new THREE.MeshStandardMaterial({ color: c }),
    );
    const mesh = new THREE.Mesh(box, mats);
    scene.add(mesh);

    renderer._syncScene(scene, cam);
    assert.equal(renderer._g4Scene.objects.length, 1, 'multi-material mesh must remain 1 shared-slab object');
    const entry = renderer._g4Scene.objects[0];
    assert.equal(entry.mesh.positions, box.attributes.position.array, 'ZERO vertex duplication — exact Float32Array reference');
    assert.equal(entry.mesh.groups.length, 6);
    assert.equal(entry.materials.length, 6);
    assert.equal(entry.materialIndices.length, 6);

    // Raycast front (+Z, group 4) and back (-Z, group 5) faces
    mesh.updateMatrixWorld(true);
    const rcFront = new THREE.Raycaster(new THREE.Vector3(0, 0, 5), new THREE.Vector3(0, 0, -1));
    const hitsFront = rcFront.intersectObject(mesh);
    assert.equal(hitsFront.length, 1);
    assert.equal(hitsFront[0].face.materialIndex, 4);

    // Make group 4 BackSide so front ray misses it and hits nothing (or tests per-group side!)
    mats[4].side = THREE.BackSide;
    const hitsCulled = rcFront.intersectObject(mesh);
    assert.equal(hitsCulled.length, 0);
  });

  it('12. lightMap + lightMapIntensity map cleanly to lightmapTexture/lightmapIntensity on fast path (Standard & Basic)', () => {
    const lm = new THREE.DataTexture(new Uint8Array(16).fill(200), 2, 2);
    lm.channel = 1;

    const std = new THREE.MeshStandardMaterial({ color: 0xffffff, lightMap: lm, lightMapIntensity: 1.75 });
    std.userData.lightmapReplacesAmbient = true;
    assert.equal(isFastPathMaterial(std), true);
    const gStd = toGelatinMaterial(std);
    assert.ok(gStd.lightmapTexture);
    assert.equal(gStd.lightmapIntensity, 1.75);
    assert.equal(gStd.lightmapTexCoord, 1);
    assert.equal(gStd.lightmapReplacesAmbient, true);

    const basic = new THREE.MeshBasicMaterial({ color: 0xdddddd, lightMap: lm, lightMapIntensity: 0.8 });
    assert.equal(basic.clone().lightMap, lm);
    assert.equal(basic.clone().lightMapIntensity, 0.8);
    const gBasic = toGelatinMaterial(basic);
    assert.ok(gBasic.lightmapTexture);
    assert.equal(gBasic.lightmapIntensity, 0.8);
  });

  it('13. AST lowerer collapses BufferGeometry.addGroup + Mesh material array + lightMap/lightMapIntensity', async () => {
    const code = `
      import * as THREE from 'three';
      export function buildMulti(lmTex: any) {
        const g = new THREE.BufferGeometry();
        const pos = new Float32Array([0,0,0, 1,0,0, 0,1,0, 1,0,0, 1,1,0, 0,1,0]);
        g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        g.addGroup(0, 3, 0);
        g.addGroup(3, 3, 1);
        const m0 = new THREE.MeshStandardMaterial({ color: 0xff0000, lightMap: lmTex, lightMapIntensity: 1.4 });
        const m1 = new THREE.MeshStandardMaterial({ color: 0x00ff00, roughness: 0.2 });
        const mesh = new THREE.Mesh(g, [m0, m1]);
        return mesh;
      }
    `;
    const { out } = await runTier1Lower(code);
    assert.ok(out.includes('groups: [{ start: 0, count: 3, materialIndex: 0 }, { start: 3, count: 3, materialIndex: 1 }]'), out);
    assert.ok(out.includes('lightmapTexture: lmTex'), out);
    assert.ok(out.includes('lightmapIntensity: 1.4'), out);
    assert.ok(out.includes('material: [m0, m1]'), out);
  });

  it('14. AST lowerer maps R3F lightMap + lightMapIntensity props to lightmapTexture + lightmapIntensity', async () => {
    const code = `
      import React from 'react';
      import { Canvas } from '@react-three/fiber';
      export function App({ lm }: any) {
        return (
          <Canvas>
            <mesh>
              <boxGeometry />
              <meshStandardMaterial lightMap={lm} lightMapIntensity={1.6} />
            </mesh>
          </Canvas>
        );
      }
    `;
    const { out } = await runTier1Lower(code, 'src/LightmapApp.tsx');
    assert.ok(out.includes('lightmapTexture: lm'), out);
    assert.ok(out.includes('lightmapIntensity: 1.6'), out);
  });
});

// ============================================================================
// Suite 4 — B4: Light Cookies & IES Profiles
// ============================================================================
describe('Wave 6 B4 — Light Cookies & IES Profiles', () => {
  it('15. WebGLRenderer._syncScene propagates SpotLight.map, cookieIntensity, and PointLight.ies into g4Scene.lights', () => {
    const renderer = new THREE.WebGLRenderer();
    const { g4, calls } = makeMockG4();
    renderer._g4Renderer = g4;

    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const goboTex = new THREE.DataTexture(new Uint8Array(16).fill(255), 2, 2);
    const spot = new THREE.SpotLight(0xfff0d0, 8, 25, Math.PI / 4, 0.2);
    spot.position.set(0, 6, 0);
    spot.map = goboTex;
    spot.cookieIntensity = 1.3;

    const iesProfile = { id: 'downlight_ies', angles: new Float32Array([0, 45, 90]), intensities: new Float32Array([1, 0.6, 0]) };
    const pt = new THREE.PointLight(0xffffff, 5, 15);
    pt.position.set(2, 3, 0);
    pt.ies = iesProfile;
    pt.iesIntensityScale = 0.9;
    scene.add(spot, pt);

    renderer._syncScene(scene, cam);
    const spotDesc = renderer._g4Scene.lights.find((l) => l.type === 'spot');
    const ptDesc = renderer._g4Scene.lights.find((l) => l.type === 'point');
    assert.ok(spotDesc?.cookie?.rgba, 'SpotLight.map should map to Gelatin cookie texture');
    assert.equal(spotDesc.cookieIntensity, 1.3);
    assert.equal(ptDesc.ies, iesProfile);
    assert.equal(ptDesc.iesIntensityScale, 0.9);

    // Bumping goboTex.needsUpdate should invalidate lightsHash and call g4.setLights!
    goboTex.needsUpdate = true;
    renderer._syncScene(scene, cam);
    assert.equal(calls.setLights.length, 1);
  });

  it('16. AST lowerer folds SpotLight.map/cookieIntensity and PointLight.ies into LightDesc', async () => {
    const code = `
      import * as THREE from 'three';
      export function setupGobo(goboTex: any, iesProf: any) {
        const scene = new THREE.Scene();
        const spot = new THREE.SpotLight(0xffffff, 10, 20, 0.5);
        spot.position.set(0, 5, 0);
        spot.map = goboTex;
        spot.cookieIntensity = 1.5;
        scene.add(spot);
        const pt = new THREE.PointLight(0xffeedd, 4, 12);
        pt.ies = iesProf;
        scene.add(pt);
        return scene;
      }
    `;
    const { out } = await runTier1Lower(code);
    assert.ok(out.includes('cookie: goboTex'), out);
    assert.ok(out.includes('cookieIntensity: 1.5'), out);
    assert.ok(out.includes('ies: iesProf'), out);
  });

  it('17. AST lowerer forwards R3F <spotLight map={gobo} ies={prof} /> props to cookie & ies', async () => {
    const code = `
      import React from 'react';
      import { Canvas } from '@react-three/fiber';
      export function App({ gobo, prof }: any) {
        return <Canvas><spotLight position={[0, 4, 0]} map={gobo} ies={prof} /></Canvas>;
      }
    `;
    const { out } = await runTier1Lower(code, 'src/GoboApp.tsx');
    assert.ok(out.includes('cookie: gobo'), out);
    assert.ok(out.includes('ies: prof'), out);
  });
});

// ============================================================================
// Suite 5 — B5: Planar Mirrors (Reflector & MeshReflectorMaterial)
// ============================================================================
describe('Wave 6 B5 — Planar Mirrors', () => {
  it('18. Reflector computes exact world plane, exports via Addons, and syncs to g4.addPlanarMirror + setPlane()', () => {
    assert.equal(Addons.Reflector, Reflector);
    const renderer = new THREE.WebGLRenderer();
    const { g4, calls } = makeMockG4();
    renderer._g4Renderer = g4;

    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const mirror = new Reflector(new THREE.PlaneGeometry(8, 8), {
      color: 0x8899aa,
      textureWidth: 1024,
      textureHeight: 1024,
      roughness: 0.05,
      resolutionScale: 0.5,
    });
    // Rotate horizontal floor (+Z local normal -> +Y world normal) at y = 2
    mirror.rotation.x = -Math.PI / 2;
    mirror.position.set(0, 2, 0);
    scene.add(mirror);

    const p = mirror.getPlane();
    assert.ok(Math.abs(p[0]) < 1e-5 && Math.abs(p[1] - 1) < 1e-5 && Math.abs(p[2]) < 1e-5, `expected +Y normal, got ${p}`);
    assert.ok(Math.abs(p[3] + 2) < 1e-5, `expected d=-2 so y=2 satisfies dot(n,p)+d=0, got ${p[3]}`);
    assert.equal(mirror.getRenderTarget().width, 1024);

    renderer._syncScene(scene, cam);
    assert.equal(calls.addPlanarMirror.length, 1);
    assert.equal(calls.addPlanarMirror[0].roughness, 0.05);

    // Move mirror height -> updates via setPlane without recreating mirror
    mirror.position.y = 3.5;
    renderer._syncScene(scene, cam);
    assert.equal(calls.addPlanarMirror.length, 1);
    assert.equal(calls.mirrorSetPlane.length, 1);
    assert.ok(Math.abs(calls.mirrorSetPlane[0][3] + 3.5) < 1e-5);
    mirror.dispose();
  });

  it('19. wboit-mirror-matcher recognizes three/addons/objects/Reflector as viewer.addPlanarMirror', async () => {
    const ctx = await createMigrationProgram({
      files: {
        'src/floor.ts': `
          import * as THREE from 'three';
          import { Reflector } from 'three/addons/objects/Reflector.js';
          export function addFloor(scene: THREE.Scene) {
            const mirror = new Reflector(new THREE.PlaneGeometry(10, 10), { textureWidth: 512, textureHeight: 512 });
            scene.add(mirror);
            return mirror;
          }
        `,
      },
    });
    const dag = analyzePassGraph(ctx);
    const res = matchWboitAndMirrorPasses(dag, ctx);
    assert.equal(res.matched, true);
    assert.equal(res.mirrorMatches.length, 1);
    assert.equal(res.mirrorMatches[0].isReflector, true);
    assert.equal(res.mirrorMatches[0].nativeReplacement.api, 'viewer.addPlanarMirror');
  });

  it('20. AST lowerer rewrites Reflector + scene.add(mirror) into viewer.addPlanarMirror with Gate 0 purity', async () => {
    const code = `
      import * as THREE from 'three';
      import { Reflector } from 'three/addons/objects/Reflector.js';
      export function setupMirror(viewer: any) {
        const scene = new THREE.Scene();
        const mirror = new Reflector(new THREE.PlaneGeometry(10, 10), { color: 0x7f7f7f, textureWidth: 512, clipBias: 0.003 });
        mirror.position.set(0, 0.01, 0);
        scene.add(mirror);
        return scene;
      }
    `;
    const { out } = await runTier1Lower(code);
    assert.ok(out.includes('viewer.addPlanarMirror('), out);
    assert.ok(out.includes('clipBias: 0.003'), out);
  });

  it('21. AST lowerer rewrites Drei <MeshReflectorMaterial> into viewer.addPlanarMirror in onReady', async () => {
    const code = `
      import React from 'react';
      import { Canvas } from '@react-three/fiber';
      import { MeshReflectorMaterial } from '@react-three/drei';
      export function App() {
        return (
          <Canvas>
            <mesh name="floor" position={[0, 0, 0]} rotation={[-Math.PI / 2, 0, 0]}>
              <planeGeometry args={[20, 20]} />
              <MeshReflectorMaterial resolution={512} roughness={0.12} mirror={0.85} />
            </mesh>
          </Canvas>
        );
      }
    `;
    const { out } = await runTier1Lower(code, 'src/MirrorApp.tsx');
    assert.ok(out.includes('viewer.addPlanarMirror('), out);
    assert.ok(out.includes('textureWidth: 512'), out);
    assert.ok(out.includes('reflectivity: 0.85'), out);
  });
});

// ============================================================================
// Suite 6 — B6: 3D Curves, RMF Frames, TubeGeometry & Trails
// ============================================================================
describe('Wave 6 B6 — 3D Curves (RMF, Arc-Length LUT, NURBS, Bezier), Tubes & Trails', () => {
  it('22. Curve arc-length LUT yields <0.5% uniform spacing error on bunched CubicBezierCurve3 & exact analytic tangent', () => {
    // Heavily bunched control points near t=0 -> raw getPoints() is wildly non-uniform, getSpacedPoints() must be uniform!
    const curve = new THREE.CubicBezierCurve3(
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0.05, 0.02, 0),
      new THREE.Vector3(0.2, 4.0, 0),
      new THREE.Vector3(10, 0, 0),
    );
    const pts = curve.getSpacedPoints(40);
    const segLens = [];
    for (let i = 1; i < pts.length; i++) segLens.push(pts[i].distanceTo(pts[i - 1]));
    const mean = segLens.reduce((a, b) => a + b, 0) / segLens.length;
    const maxErr = Math.max(...segLens.map((l) => Math.abs(l - mean) / mean));
    assert.ok(maxErr < 0.005, `expected uniform arc-length spacing error <0.5%, got ${(maxErr * 100).toFixed(3)}%`);

    // Analytic tangent matches finite difference to < 1e-4
    const tAnalytic = curve.getTangent(0.37, new THREE.Vector3());
    const pLo = curve.getPoint(0.37 - 1e-5);
    const pHi = curve.getPoint(0.37 + 1e-5);
    const tFd = pHi.sub(pLo).normalize();
    assert.ok(tAnalytic.distanceTo(tFd) < 1e-4, `tangent mismatch: ${tAnalytic.distanceTo(tFd)}`);
  });

  it('23. CatmullRomCurve3 supports centripetal, chordal, and uniform tension without overshoot cusps', () => {
    // Classic Yuksel (2011) test: tiny middle segment between two long outer segments.
    // Uniform Catmull-Rom overshoots and loops wildly past x=5.05; centripetal & chordal stay cusp-free!
    const pts = [
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(5, 0, 0),
      new THREE.Vector3(5.05, 0.05, 0),
      new THREE.Vector3(10, 0, 0),
    ];
    const cent = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    const unif = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.5);
    const chord = new THREE.CatmullRomCurve3(pts, false, 'chordal');

    // Exact interpolation at control points
    assert.ok(cent.getPoint(0).distanceTo(pts[0]) < 1e-6);
    assert.ok(cent.getPoint(1).distanceTo(pts[3]) < 1e-6);

    // Measure middle segment (t in [1/3, 2/3]) overshoot beyond bounding box [5.0, 5.05]
    let overCent = 0, overUnif = 0, overChord = 0;
    for (let i = 0; i <= 60; i++) {
      const t = (1 / 3) + (i / 60) * (1 / 3);
      const xc = cent.getPoint(t).x;
      const xu = unif.getPoint(t).x;
      const xh = chord.getPoint(t).x;
      overCent = Math.max(overCent, Math.max(0, xc - 5.05, 5.0 - xc));
      overUnif = Math.max(overUnif, Math.max(0, xu - 5.05, 5.0 - xu));
      overChord = Math.max(overChord, Math.max(0, xh - 5.05, 5.0 - xh));
    }
    assert.ok(overUnif > 0.15, `uniform expected large loop overshoot (>0.15 = 3x segment width), got ${overUnif}`);
    assert.ok(overCent < overUnif * 0.1, `centripetal overshoot (${overCent}) should be <10% of uniform (${overUnif})`);
    assert.ok(overChord < overUnif * 0.1, `chordal overshoot (${overChord}) should be <10% of uniform (${overUnif})`);
  });

  it('24. NURBSCurve (Cox-de Boor rational B-spline) reproduces exact unit quarter-circle & auto-clamped knots', () => {
    assert.equal(AddonNURBSCurve, THREE.NURBSCurve);
    assert.equal(Addons.NURBSCurve, THREE.NURBSCurve);
    const w = Math.SQRT1_2;
    const quarter = new THREE.NURBSCurve(
      2,
      [0, 0, 0, 1, 1, 1],
      [
        new THREE.Vector4(1, 0, 0, 1),
        new THREE.Vector4(1, 1, 0, w),
        new THREE.Vector4(0, 1, 0, 1),
      ],
    );
    for (let i = 0; i <= 20; i++) {
      const pt = quarter.getPoint(i / 20);
      const r = Math.hypot(pt.x, pt.y, pt.z);
      assert.ok(Math.abs(r - 1) < 1e-6, `NURBS circle radius error at i=${i}: ${r}`);
    }
    assert.ok(NURBSUtils.calcBSplinePoint(2, quarter.knots, quarter.controlPoints, 0.5).distanceTo(quarter.getPoint(0.5)) < 1e-6);

    // Auto-generated clamped knots when knots=null
    const autoCurve = new THREE.NURBSCurve(3, null, [
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(1, 2, 0),
      new THREE.Vector3(3, 2, 1),
      new THREE.Vector3(4, 0, 2),
    ]);
    assert.equal(autoCurve.knots.length, 8);
    assert.ok(autoCurve.getPoint(0).distanceTo(new THREE.Vector3(0, 0, 0)) < 1e-6);
    assert.ok(autoCurve.getPoint(1).distanceTo(new THREE.Vector3(4, 0, 2)) < 1e-6);
  });

  it('25. Double-reflection RMF computeFrenetFrames has ZERO normal flips on vertical S-curve inflection & smooth closed twist', () => {
    // Vertical S-curve passing straight through inflection point with tangent parallel to (0, 1, 0)
    const sCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-2, 0, 0),
      new THREE.Vector3(0, 2, 0),
      new THREE.Vector3(0, 4, 0),
      new THREE.Vector3(2, 6, 0),
      new THREE.Vector3(0, 8, 1),
    ]);
    const frames = sCurve.computeFrenetFrames(64, false);
    for (let i = 0; i <= 64; i++) {
      const T = frames.tangents[i], N = frames.normals[i], B = frames.binormals[i];
      assert.ok(Math.abs(T.dot(N)) < 1e-5, `T·N not orthogonal at ${i}`);
      assert.ok(Math.abs(T.dot(B)) < 1e-5, `T·B not orthogonal at ${i}`);
      assert.ok(Math.abs(N.dot(B)) < 1e-5, `N·B not orthogonal at ${i}`);
      if (i > 0) {
        const dotPrev = frames.normals[i - 1].dot(N);
        assert.ok(dotPrev > 0.9, `RMF normal flip detected at segment ${i}: dot=${dotPrev}`);
      }
    }

    // Closed 3D loop twist closure
    const loopPts = [];
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * Math.PI * 2;
      loopPts.push(new THREE.Vector3(Math.cos(a) * 3, Math.sin(a * 2) * 0.8, Math.sin(a) * 3));
    }
    const loop = new THREE.CatmullRomCurve3(loopPts, true);
    const loopFrames = loop.computeFrenetFrames(64, true);
    assert.ok(loopFrames.normals[0].dot(loopFrames.normals[64]) > 0.995, 'closed loop start/end normals must align seamlessly');
  });

  it('26. TubeGeometry sweeps RMF frames with constant or tapered radius(u) and finite outward normals', () => {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 3, 1),
      new THREE.Vector3(2, 6, 0),
    ]);
    const tube = new THREE.TubeGeometry(curve, 32, (u) => 0.1 + 0.3 * u, 12, false);
    const pos = tube.attributes.position;
    const nrm = tube.attributes.normal;
    assert.equal(pos.count, 33 * 13);
    assert.equal(tube.index.count, 32 * 12 * 6);
    for (let i = 0; i < pos.count; i++) {
      assert.ok(Number.isFinite(pos.getX(i)) && Number.isFinite(nrm.getX(i)));
      const nl = Math.hypot(nrm.getX(i), nrm.getY(i), nrm.getZ(i));
      assert.ok(Math.abs(nl - 1) < 1e-4);
    }
  });

  it('27. AST lowerer lowers CatmullRomCurve3, CubicBezierCurve3, NURBSCurve, TubeGeometry & Drei <Trail> cleanly', async () => {
    const code = `
      import * as THREE from 'three';
      import { NURBSCurve } from 'three/addons/curves/NURBSCurve.js';
      export function buildSplines() {
        const cr = new THREE.CatmullRomCurve3([new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 2, 0), new THREE.Vector3(3, 0, 0)], false, 'centripetal');
        const bz = new THREE.CubicBezierCurve3(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(1, 1, 0), new THREE.Vector3(1, 0, 0));
        const nb = new NURBSCurve(2, [0, 0, 0, 1, 1, 1], [new THREE.Vector4(1, 0, 0, 1), new THREE.Vector4(1, 1, 0, 0.707), new THREE.Vector4(0, 1, 0, 1)]);
        const tube = new THREE.TubeGeometry(cr, 48, 0.15, 12, false);
        return { cr, bz, nb, tube };
      }
    `;
    const { out } = await runTier1Lower(code);
    assert.ok(out.includes("from '@gelatin/engine/geom'"), out);
    assert.ok(out.includes('catmullRomSpline('), out);
    assert.ok(out.includes('cubicBezierSpline('), out);
    assert.ok(out.includes('nurbsSpline('), out);
    assert.ok(out.includes('tubeFromCurve(cr,'), out);

    const trailCode = `
      import React from 'react';
      import { Canvas } from '@react-three/fiber';
      import { Trail } from '@react-three/drei';
      export function App() {
        return (
          <Canvas>
            <Trail width={1.5} length={16} color="#ff6600">
              <mesh><sphereGeometry args={[0.2]} /><meshStandardMaterial /></mesh>
            </Trail>
          </Canvas>
        );
      }
    `;
    const trailRes = await runTier1Lower(trailCode, 'src/TrailApp.tsx');
    assert.ok(trailRes.out.includes("from '@gelatin/engine/fx/trail'"), trailRes.out);
    assert.ok(trailRes.out.includes('createRibbonTrail(viewer,'), trailRes.out);
  });
});

// ============================================================================
// Suite 7 — B7: MSDF Text, TransformControls Gizmo & OutlinePass Selection
// ============================================================================
describe('Wave 6 B7 — MSDF Text, TransformControls Gizmo & Selection Outlines', () => {
  it('28. TransformControls delegates to g4.createTransformGizmo, syncs state & maps drag callbacks onto Object3D', () => {
    const renderer = new THREE.WebGLRenderer();
    const { g4, calls } = makeMockG4();
    renderer._g4Renderer = g4;

    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
    box.position.set(1, 2, 3);
    scene.add(box);

    const tc = new TransformControls(cam);
    tc.attach(box);
    scene.add(tc);

    const events = [];
    tc.addEventListener('dragging-changed', (e) => events.push(`drag:${e.value}`));
    tc.addEventListener('objectChange', () => events.push('objectChange'));

    renderer._syncScene(scene, cam);
    assert.equal(calls.createTransformGizmo.length, 1);
    assert.equal(tc._gizmo.visible, false, 'fallback wireframe gizmo hides when native gizmo is bound');
    assert.ok(calls.gizmoCalls.some((c) => c.fn === 'attach' && c.id === `three_obj_${box.id}`));

    tc.setMode('rotate');
    tc.setSpace('local');
    tc.setSize(1.5);
    tc.setTranslationSnap(0.25);
    assert.ok(calls.gizmoCalls.some((c) => c.fn === 'setMode' && c.m === 'rotate'));
    assert.ok(calls.gizmoCalls.some((c) => c.fn === 'setSpace' && c.s === 'local'));
    assert.ok(calls.gizmoCalls.some((c) => c.fn === 'setSize' && c.sz === 1.5));

    // Simulate native gizmo drag callback -> must update attached Three.js Object3D + fire events
    const nativeOpts = calls.createTransformGizmo[0];
    nativeOpts.onDragStart();
    nativeOpts.onChange({ position: [4, 5, 6] });
    nativeOpts.onDragEnd();
    assert.deepEqual([box.position.x, box.position.y, box.position.z], [4, 5, 6]);
    assert.deepEqual(events, ['drag:true', 'objectChange', 'drag:false']);
    tc.dispose();
  });

  it('29. OutlinePass routes selectedObjects (Mesh & Group) through EffectComposer into g4.setSelection and clears on disable', () => {
    assert.equal(Addons.OutlinePass, OutlinePass);
    const renderer = new THREE.WebGLRenderer();
    const { g4, calls } = makeMockG4();
    renderer._g4Renderer = g4;

    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const hero = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
    const grp = new THREE.Group();
    const child = new THREE.Mesh(new THREE.SphereGeometry(0.5));
    grp.add(child);
    scene.add(hero, grp);

    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, cam));
    const outline = new OutlinePass(new THREE.Vector2(800, 600), scene, cam, [hero, grp]);
    outline.visibleEdgeColor.set('#ffaa00');
    outline.edgeThickness = 2;
    composer.addPass(outline);

    composer.render(0.016);
    assert.equal(calls.setSelection.length, 1);
    assert.deepEqual(calls.setSelection[0].ids, [`three_obj_${hero.id}`, `three_obj_${child.id}`]);
    assert.equal(calls.setSelection[0].opts.width, 4);

    // Disabling pass clears native selection
    outline.enabled = false;
    composer.render(0.016);
    assert.equal(calls.setSelection.length, 2);
    assert.deepEqual(calls.setSelection[1].ids, []);
  });

  it('30. AST lowerer rewrites troika-three-text (with outlineWidth/outlineColor) into native viewer.addText with ZERO Tier-3 work items', async () => {
    const code = `
      import * as THREE from 'three';
      import { Text } from 'troika-three-text';
      export function addTitle(scene: THREE.Scene) {
        const label = new Text();
        label.text = 'Gelatin Engine 4.0';
        label.fontSize = 0.75;
        label.color = 0xffee88;
        label.outlineWidth = 0.04;
        label.outlineColor = 0x111111;
        label.position.set(0, 2, 0);
        label.sync();
        scene.add(label);
        return label;
      }
    `;
    const { out, workItems } = await runTier1Lower(code);
    assert.equal(workItems.length, 0, 'Wave 6 MSDF addText must emit 0 MIG-SDF-TEXT Tier-3 work items');
    assert.ok(out.includes('viewer.addText('), out);
    assert.ok(out.includes('outlineWidth: 0.04'), out);
    assert.ok(!out.includes('TODO_GELATIN_MIGRATE'), out);
  });

  it('31. AST lowerer rewrites TransformControls + OutlinePass, and postfx-matcher maps OutlinePass -> viewer.setSelection', async () => {
    const code = `
      import * as THREE from 'three';
      import { TransformControls } from 'three/addons/controls/TransformControls.js';
      import { OutlinePass } from 'three/addons/postprocessing/OutlinePass.js';
      export function setupEditor(viewer: any, dom: HTMLElement) {
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
        const hero = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
        scene.add(hero);
        const gizmo = new TransformControls(camera, dom);
        gizmo.setMode('rotate');
        gizmo.attach(hero);
        scene.add(gizmo.getHelper());
        const outline = new OutlinePass(new THREE.Vector2(800, 600), scene, camera, [hero]);
        outline.selectedObjects = [hero];
        return { gizmo, outline };
      }
    `;
    const { out } = await runTier1Lower(code);
    assert.ok(out.includes("viewer.createTransformGizmo({ mode: 'rotate', space: 'world' })"), out);
    assert.ok(out.includes('gizmo.attach("hero")'), out);
    assert.ok(!out.includes('getHelper()'), out);
    assert.ok(out.includes('viewer.setSelection('), out);

    // Recognizer verification
    const prog = await createMigrationProgram({
      files: {
        'src/comp.js': `
          import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
          import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
          import { OutlinePass } from 'three/addons/postprocessing/OutlinePass.js';
          export function make(r, s, c) {
            const comp = new EffectComposer(r);
            comp.addPass(new RenderPass(s, c));
            comp.addPass(new OutlinePass({ x: 800, y: 600 }, s, c));
            return comp;
          }
        `,
      },
    });
    const pRes = matchPostFxPasses(analyzePassGraph(prog), prog);
    assert.ok(pRes.matches[0].collapsedStages.some((s) => s.passName === 'OutlinePass' && s.option === 'viewer.setSelection(...)'));
  });

  it('32. AST lowerer rewrites Drei <Text>, <TransformControls>, and <Select> into native viewer APIs', async () => {
    const code = `
      import React from 'react';
      import { Canvas } from '@react-three/fiber';
      import { Text, TransformControls, Select } from '@react-three/drei';
      export function App() {
        return (
          <Canvas>
            <Text position={[0, 2, 0]} fontSize={0.6} color="#ffffff" outlineWidth={0.02}>Hello MSDF</Text>
            <TransformControls mode="scale">
              <mesh name="targetBox"><boxGeometry /><meshStandardMaterial /></mesh>
            </TransformControls>
            <Select enabled>
              <mesh name="pickedSphere"><sphereGeometry /><meshStandardMaterial /></mesh>
            </Select>
          </Canvas>
        );
      }
    `;
    const { out } = await runTier1Lower(code, 'src/EditorApp.tsx');
    assert.ok(out.includes('viewer.addText('), out);
    assert.ok(out.includes('outlineWidth: 0.02'), out);
    assert.ok(out.includes('viewer.createTransformGizmo({ mode: "scale" }).attach("targetBox")'), out);
    assert.ok(out.includes('viewer.setSelection(["pickedSphere"])'), out);
  });
});

// ============================================================================
// Suite 8 — B8: Humanoid Cross-Skeleton Retargeting, AnimationMixer, Symbol Table & llms.txt
// ============================================================================
describe('Wave 6 B8 — Humanoid Retargeting, AnimationMixer, Symbol Table & llms.txt', () => {
  function buildMixamoSourceRig() {
    const hips = new THREE.Bone(); hips.name = 'mixamorig:Hips'; hips.position.set(0, 1.0, 0);
    const spine = new THREE.Bone(); spine.name = 'mixamorig:Spine'; spine.position.set(0, 0.15, 0);
    const spine1 = new THREE.Bone(); spine1.name = 'mixamorig:Spine1'; spine1.position.set(0, 0.15, 0);
    const spine2 = new THREE.Bone(); spine2.name = 'mixamorig:Spine2'; spine2.position.set(0, 0.15, 0);
    const leftArm = new THREE.Bone(); leftArm.name = 'mixamorig:LeftArm'; leftArm.position.set(0.2, 0.1, 0);
    // T-pose source arm (horizontal, 0° Z rotation)
    const leftForeArm = new THREE.Bone(); leftForeArm.name = 'mixamorig:LeftForeArm'; leftForeArm.position.set(0.3, 0, 0);

    hips.add(spine);
    spine.add(spine1);
    spine1.add(spine2);
    spine2.add(leftArm);
    leftArm.add(leftForeArm);

    const root = new THREE.Group();
    root.add(hips);
    root.updateMatrixWorld(true);
    const bones = [hips, spine, spine1, spine2, leftArm, leftForeArm];
    const skeleton = new THREE.Skeleton(bones);
    return { root, skeleton, bones: { hips, spine, spine1, spine2, leftArm, leftForeArm } };
  }

  function buildTargetAPoseRig() {
    // Different naming convention (UE5/Rigify), 1.5x taller hips, NO intermediate Spine1, and A-pose (-45° Z arm rest + rotated local frame!)
    const pelvis = new THREE.Bone(); pelvis.name = 'pelvis'; pelvis.position.set(0, 1.5, 0);
    const spine = new THREE.Bone(); spine.name = 'spine_01'; spine.position.set(0, 0.22, 0);
    const chest = new THREE.Bone(); chest.name = 'chest'; chest.position.set(0, 0.22, 0);
    const upperArmL = new THREE.Bone(); upperArmL.name = 'upperarm_l'; upperArmL.position.set(0.3, 0.15, 0);
    // A-pose bind orientation (-45° around Z AND 30° twist around X to prove differing local axes!)
    upperArmL.quaternion.setFromEuler(new THREE.Euler(0.3, 0, -Math.PI / 4, 'XYZ'));
    const lowerArmL = new THREE.Bone(); lowerArmL.name = 'lowerarm_l'; lowerArmL.position.set(0.4, 0, 0);

    pelvis.add(spine);
    spine.add(chest);
    chest.add(upperArmL);
    upperArmL.add(lowerArmL);

    const root = new THREE.Group();
    root.add(pelvis);
    root.updateMatrixWorld(true);
    const bones = [pelvis, spine, chest, upperArmL, lowerArmL];
    const skeleton = new THREE.Skeleton(bones);
    return { root, skeleton, bones: { pelvis, spine, chest, upperArmL, lowerArmL } };
  }

  it('33. resolveHumanoidBoneName & buildRetargetMap match Mixamo, UE5, VRM & Rigify bone names into 55 canonical slots', () => {
    assert.equal(Object.keys(SkeletonUtils.HUMANOID_ALIASES).length, 55);
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('mixamorig:Hips'), 'hips');
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('pelvis'), 'hips');
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('mixamorig:LeftArm'), 'leftUpperArm');
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('upperarm_l'), 'leftUpperArm');
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('upper_arm.L'), 'leftUpperArm');
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('J_Bip_L_UpperArm'), 'leftUpperArm');
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('mixamorig:RightForeArm'), 'rightLowerArm');
    assert.equal(SkeletonUtils.resolveHumanoidBoneName('mixamorig:LeftHandIndex2'), 'leftIndexIntermediate');

    const src = buildMixamoSourceRig();
    const dst = buildTargetAPoseRig();
    const map = SkeletonUtils.buildRetargetMap(dst.skeleton, src.skeleton);
    const pairs = Object.fromEntries(map.pairs.map((p) => [p.dstName, p.srcName]));
    assert.equal(pairs.pelvis, 'mixamorig:Hips');
    assert.equal(pairs.spine_01, 'mixamorig:Spine');
    assert.equal(pairs.chest, 'mixamorig:Spine2');
    assert.equal(pairs.upperarm_l, 'mixamorig:LeftArm');
    assert.equal(pairs.lowerarm_l, 'mixamorig:LeftForeArm');
    assert.ok(Math.abs(map.hipScale - 1.5) < 1e-5);
  });

  it('34. SkeletonUtils.retarget transfers exact world deltas across T-pose->A-pose, missing Spine1, and 1.5x hip scaling', () => {
    const src = buildMixamoSourceRig();
    const dst = buildTargetAPoseRig();

    // Capture dst A-pose bind world quaternions before retargeting
    const dstBindChestQ = dst.bones.chest.getWorldQuaternion(new THREE.Quaternion());
    const dstBindArmQ = dst.bones.upperArmL.getWorldQuaternion(new THREE.Quaternion());

    // Pose Mixamo source: hop +0.2m, bend Spine (15°) + unmapped Spine1 (20°) + Spine2 (10°) = 45° X, raise LeftArm +60° Z
    src.bones.hips.position.set(0.1, 1.2, 0);
    src.bones.spine.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(15));
    src.bones.spine1.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(20));
    src.bones.spine2.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(10));
    src.bones.leftArm.quaternion.setFromAxisAngle(new THREE.Vector3(0, 0, 1), THREE.MathUtils.degToRad(60));
    src.root.updateMatrixWorld(true);

    const srcArmWorldQ = src.bones.leftArm.getWorldQuaternion(new THREE.Quaternion());
    const srcArmBindQ = new THREE.Quaternion().setFromRotationMatrix(src.skeleton.boneInverses[4].clone().invert());
    const expectedArmDelta = srcArmWorldQ.clone().multiply(srcArmBindQ.clone().invert());
    const expectedDstArmWorldQ = expectedArmDelta.clone().multiply(dstBindArmQ);

    SkeletonUtils.retarget(dst.skeleton, src.skeleton);
    dst.root.updateMatrixWorld(true);

    // 1. Missing intermediate Spine1 rotation (20°) composed faithfully into target Chest (total 45° X!)
    const actualChestWorldQ = dst.bones.chest.getWorldQuaternion(new THREE.Quaternion());
    const expectedChestWorldQ = new THREE.Quaternion()
      .setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(45))
      .multiply(dstBindChestQ);
    assert.ok(
      quatAngleRad(actualChestWorldQ, expectedChestWorldQ) < 0.01,
      `Chest world angle error ${quatAngleRad(actualChestWorldQ, expectedChestWorldQ)} rad (missing Spine1 not composed)`,
    );

    // 2. T-pose -> A-pose arm world delta matches source delta to < 0.01 rad
    const actualArmWorldQ = dst.bones.upperArmL.getWorldQuaternion(new THREE.Quaternion());
    assert.ok(
      quatAngleRad(actualArmWorldQ, expectedDstArmWorldQ) < 0.01,
      `Arm world angle error ${quatAngleRad(actualArmWorldQ, expectedDstArmWorldQ)} rad`,
    );

    // 3. Hip translation scaled by exact 1.5x hip ratio: (0.1*1.5, 1.5 + 0.2*1.5, 0) = (0.15, 1.80, 0)
    assert.ok(Math.abs(dst.bones.pelvis.position.x - 0.15) < 1e-4, `hip x=${dst.bones.pelvis.position.x}`);
    assert.ok(Math.abs(dst.bones.pelvis.position.y - 1.80) < 1e-4, `hip y=${dst.bones.pelvis.position.y}`);
  });

  it('35. SkeletonUtils.retargetClip bakes hemisphere-aligned tracks playable directly in AnimationMixer', () => {
    const src = buildMixamoSourceRig();
    const dst = buildTargetAPoseRig();

    const q0 = new THREE.Quaternion();
    const q1 = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), THREE.MathUtils.degToRad(60));
    const q2 = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), THREE.MathUtils.degToRad(120));
    const qSpine1 = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(25));

    const clip = new THREE.AnimationClip('Wave', 1.0, [
      new THREE.VectorKeyframeTrack('mixamorig:Hips.position', [0, 0.5, 1.0], [0, 1.0, 0, 0, 1.2, 0, 0, 1.0, 0]),
      new THREE.QuaternionKeyframeTrack('mixamorig:Spine1.quaternion', [0, 0.5, 1.0], [0, 0, 0, 1, qSpine1.x, qSpine1.y, qSpine1.z, qSpine1.w, 0, 0, 0, 1]),
      new THREE.QuaternionKeyframeTrack('mixamorig:LeftArm.quaternion', [0, 0.5, 1.0], [q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w]),
    ]);

    const retargeted = SkeletonUtils.retargetClip(dst.skeleton, src.skeleton, clip, { bracketedBoneNames: true });
    assert.ok(retargeted.tracks.some((t) => t.name === '.bones[upperarm_l].quaternion'));
    assert.ok(retargeted.tracks.some((t) => t.name === '.bones[pelvis].position'));

    // Hemisphere continuity check across all baked quaternion keyframes
    for (const tr of retargeted.tracks) {
      if (tr.ValueTypeName !== 'quaternion') continue;
      for (let i = 4; i < tr.values.length; i += 4) {
        const dot = tr.values[i - 4] * tr.values[i] + tr.values[i - 3] * tr.values[i + 1] + tr.values[i - 2] * tr.values[i + 2] + tr.values[i - 1] * tr.values[i + 3];
        assert.ok(dot >= -1e-6, `unaligned quaternion flip in ${tr.name} at frame ${i / 4}: dot=${dot}`);
      }
    }

    // Play retargeted clip at t=0.5 in AnimationMixer and verify exact match with live retarget()
    const mixer = new THREE.AnimationMixer(dst.root);
    mixer.clipAction(retargeted).play();
    mixer.update(0.5);
    dst.root.updateMatrixWorld(true);
    assert.ok(Math.abs(dst.bones.pelvis.position.y - 1.80) < 1e-3, `mixer played hip y=${dst.bones.pelvis.position.y}`);

    // Compare against live retarget at t=0.5
    const dstRef = buildTargetAPoseRig();
    src.bones.hips.position.set(0, 1.2, 0);
    src.bones.spine1.quaternion.copy(qSpine1);
    src.bones.leftArm.quaternion.copy(q1);
    src.root.updateMatrixWorld(true);
    SkeletonUtils.retarget(dstRef.skeleton, src.skeleton);
    dstRef.root.updateMatrixWorld(true);
    assert.ok(
      quatAngleRad(
        dst.bones.upperArmL.getWorldQuaternion(new THREE.Quaternion()),
        dstRef.bones.upperArmL.getWorldQuaternion(new THREE.Quaternion()),
      ) < 0.01,
    );
  });

  it('36. AST lowerer rewrites SkeletonUtils.retarget*, symbol-table classifies Wave 6 as Tier 1, and llms.txt documents 99%+ coverage', async () => {
    const code = `
      import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
      export function syncRig(dst: any, src: any, clip: any) {
        SkeletonUtils.retarget(dst, src, { hip: 'hips' });
        return SkeletonUtils.retargetClip(dst, src, clip);
      }
    `;
    const { out } = await runTier1Lower(code);
    assert.ok(out.includes("from '@gelatin/engine/anim/graph'"), out);
    assert.ok(out.includes('createRetargetMap(src, dst'), out);
    assert.ok(out.includes('retargetPose(src, dst,'), out);
    assert.ok(out.includes('retargetClip(clip, createRetargetMap(src, dst))'), out);

    // Verify symbol-table Wave 6 Tier-1 upgrades while keeping Tier-3 escapes intact
    const symProg = await createMigrationProgram({
      files: {
        'src/w6.ts': `
          import * as THREE from 'three';
          import { Reflector } from 'three/addons/objects/Reflector.js';
          import { TransformControls } from 'three/addons/controls/TransformControls.js';
          import { OutlinePass } from 'three/addons/postprocessing/OutlinePass.js';
          import { NURBSCurve } from 'three/addons/curves/NURBSCurve.js';
          export function check(v: any, c: any, dom: any) {
            const a = new THREE.VideoTexture(v);
            const b = new THREE.CanvasTexture(c);
            const d = new THREE.Data3DTexture(new Uint8Array(8), 2, 2, 2);
            const e = new THREE.DataArrayTexture(new Uint8Array(8), 2, 2, 2);
            const l = new THREE.Layers();
            const cr = new THREE.CatmullRomCurve3([]);
            const bz = new THREE.CubicBezierCurve3();
            const nb = new NURBSCurve(2, null, []);
            const r = new Reflector(new THREE.PlaneGeometry(1, 1));
            const tc = new TransformControls(new THREE.PerspectiveCamera(), dom);
            const op = new OutlinePass(new THREE.Vector2(1, 1), new THREE.Scene(), new THREE.PerspectiveCamera());
            return { a, b, d, e, l, cr, bz, nb, r, tc, op };
          }
        `,
      },
    });
    const st = buildSymbolTable(symProg);
    assert.equal(st.byFile['src/w6.ts'].highestTier, 'tier1', `expected tier1 for all Wave 6 types, got ${st.byFile['src/w6.ts'].highestTier}`);

    // Verify llms.txt documents all Wave 6 capabilities
    const llms = fs.readFileSync(path.join(REPO_ROOT, 'llms.txt'), 'utf8');
    for (const token of [
      'createExternalTexture',
      'updateTexture',
      'setRenderOrder',
      'setLayerMask',
      'setCameraLayerMask',
      'lightmapTexture',
      'addPlanarMirror',
      'catmullRomSpline',
      'tubeFromCurve',
      'createRibbonTrail',
      'viewer.addText',
      'createTransformGizmo',
      'viewer.setSelection',
      'createCdlodTerrain',
      'bakeOctahedralImpostor',
      'createAnimationStateMachine',
      'createRetargetMap',
    ]) {
      assert.ok(llms.includes(token), `llms.txt missing Wave 6 token: ${token}`);
    }
  });
});
