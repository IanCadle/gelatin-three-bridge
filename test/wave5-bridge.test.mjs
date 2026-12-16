// Wave 5 Lane 5C — Dual `@gelatin/three-bridge` Runtime + AST Codemod Regression Tests
// 100% CPU-ONLY (zero GPU / zero Chrome launches):
//  Part A: Drop-in runtime (DynamicDrawUsage/needsUpdate/addUpdateRange -> updateMeshVertices, Points/Sprite/Line/LineLoop/Line2/LineSegments2,
//          DataArrayTexture/Data3DTexture, render-state knobs/clippingPlanes/stencil, CubeCamera -> renderToCubemap)
//  Part B: AST migration lowerers (`tier1-geom-mat`, `tier1-scene-math`, `tier1-ecosystem`, `tier2-rt-readback`) with syntax + purity checks
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import * as THREE from '../src/index.mjs';
import { toGelatinMaterial, isFastPathMaterial, toGelatinTexture } from '../src/materials.mjs';
import { toGelatinMesh, BufferGeometry, Float32BufferAttribute } from '../src/geometry.mjs';
import { mapThreeTexFormat, DataArrayTexture, Data3DTexture } from '../src/textures.mjs';
import { WebGLRenderer, WebGLCubeRenderTarget, CubeCamera } from '../src/renderer.mjs';
import { Line2, LineSegments2, LineGeometry, LineSegmentsGeometry, LineMaterial } from '../src/addons/Addons.mjs';
import { migrateThreeRepo } from '../src/migrate/index.mjs';
import { loadTypeScript } from '../src/migrate/frontend/ts-program.mjs';

async function assertValidJsSyntax(filename, code) {
  const ts = await loadTypeScript();
  const res = ts.transpileModule(code, {
    fileName: filename,
    reportDiagnostics: true,
    compilerOptions: { target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.ESNext, allowJs: true },
  });
  const syntaxErrors = (res.diagnostics ?? []).filter((d) => d.category === ts.DiagnosticCategory.Error);
  assert.equal(syntaxErrors.length, 0, `Syntax error in ${filename}:\n${syntaxErrors.map((d) => d.messageText).join('\n')}\n---\n${code}`);
}

function createMockG4Viewer() {
  const calls = {
    updateMeshVertices: [],
    setClipPlanes: [],
    renderToCubemap: [],
    addedObjects: [],
    setScene: 0,
  };
  const g4Scene = { objects: [], lights: [], areaLights: [], decals: [], environment: {} };
  const viewer = {
    initialized: true,
    scene: g4Scene,
    setScene(sc) { calls.setScene++; this.scene = sc; },
    addObject(id, mesh, mat, xform) { calls.addedObjects.push({ id, mesh, mat, xform }); },
    updateMeshVertices(id, patch, opts) { calls.updateMeshVertices.push({ id, patch, opts }); return true; },
    setClipPlanes(planes) { calls.setClipPlanes.push(planes); },
    renderToCubemap(pos, t, opts) {
      calls.renderToCubemap.push({ pos, t, opts });
      return { texture: { kind: 'gpuCubeTex', size: opts.size }, cubeView: { kind: 'cubeView' }, size: opts.size, mipLevelCount: opts.pmrem ? 6 : 1 };
    },
    updateTransform() {},
    updatePositions() {},
    setEnvironment() {},
    setLights() {},
    setAreaLights() {},
    setToneMapping() {},
    setHDRI() {},
    getTelemetry() { return { drawCalls: 0 }; },
    setTransform() {},
    setMaterial() {},
    setVisible() {},
    removeObject() {},
    render() {},
    _calls: calls,
  };
  return viewer;
}

describe('Wave 5 Lane 5C — @gelatin/three-bridge Drop-In Runtime + AST Codemod', () => {
  // -------------------------------------------------------------------------
  // Part A: Drop-In Runtime
  // -------------------------------------------------------------------------
  it('1. Drop-in runtime streams dynamic BufferAttribute mutations + updateRanges via g4.updateMeshVertices without scene rebuilds', () => {
    const renderer = new WebGLRenderer({ antialias: true });
    const g4 = createMockG4Viewer();
    renderer._g4Renderer = g4;
    renderer._g4Ready = true;

    const scene = new THREE.Scene();
    const geom = new BufferGeometry();
    const posData = new Float32Array([
      0, 0, 0,  1, 0, 0,  0, 1, 0,
      1, 1, 0,  2, 0, 0,  2, 1, 0,
    ]);
    const posAttr = new Float32BufferAttribute(posData, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('position', posAttr);
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ color: 0x44aa88 }));
    scene.add(mesh);
    scene.updateMatrixWorld(true);

    // Frame 1: initial sync registers object in Gelatin scene
    renderer._syncScene(scene);
    assert.equal(g4._calls.updateMeshVertices.length, 0);
    const initialSetScene = g4._calls.setScene;

    // Frame 2: mutate vertices [2, 5) with updateRange(6, 9) (elements 6..15 -> vertices [2, 3))
    posAttr.setXYZ(2, 0, 2.5, 0);
    posAttr.setXYZ(3, 1, 2.5, 0);
    posAttr.setXYZ(4, 2, 2.5, 0);
    posAttr.addUpdateRange(6, 9);
    posAttr.needsUpdate = true;

    renderer._syncScene(scene);
    assert.equal(g4._calls.setScene, initialSetScene, 'dynamic vertex mutation must NOT trigger full setScene rebuild');
    assert.equal(g4._calls.updateMeshVertices.length, 1, 'must stream delta via g4.updateMeshVertices');
    const call = g4._calls.updateMeshVertices[0];
    assert.equal(call.opts.startVertex, 2);
    assert.equal(call.opts.vertexCount, 3);
    assert.equal(call.patch.positions, posData);
    assert.equal(posAttr.updateRanges.length, 0, 'updateRanges must be cleared after streaming');

    // Frame 3: untouched attribute emits 0 streaming calls
    renderer._syncScene(scene);
    assert.equal(g4._calls.updateMeshVertices.length, 1);
  });

  it('2. Drop-in runtime maps Points (with per-point size), Sprite (with center/rotation), Line/LineLoop/LineSegments, and addons/lines Line2/LineSegments2', () => {
    // A. Points with per-point size attribute
    const pGeom = new BufferGeometry();
    pGeom.setAttribute('position', new Float32BufferAttribute(new Float32Array([0, 0, 0, 1, 2, 3]), 3));
    pGeom.setAttribute('size', new Float32BufferAttribute(new Float32Array([4.0, 9.0]), 1));
    const g4Pts = toGelatinMesh(pGeom, 'point-list');
    assert.equal(g4Pts.topology, 'point-list');
    assert.deepEqual([...g4Pts.sizes], [4.0, 9.0]);

    const pMat = new THREE.PointsMaterial({ color: 0xffcc44, size: 6, sizeAttenuation: false, transparent: true, blending: THREE.AdditiveBlending });
    assert.equal(isFastPathMaterial(pMat), true);
    const g4PMat = toGelatinMaterial(pMat);
    assert.equal(g4PMat.pointSize, 6);
    assert.equal(g4PMat.sizeAttenuation, false);
    assert.equal(g4PMat.blending, 'additive');

    // B. LineLoop closes strip with first vertex; Line stays line-strip; LineSegments stays line-list
    const lGeom = new BufferGeometry();
    lGeom.setAttribute('position', new Float32BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0]), 3));
    const g4Strip = toGelatinMesh(lGeom, 'line-strip');
    assert.equal(g4Strip.topology, 'line-strip');
    assert.equal(g4Strip.positions.length, 9);
    const g4Loop = toGelatinMesh(lGeom, 'line-loop');
    assert.equal(g4Loop.topology, 'line-strip');
    assert.deepEqual([...g4Loop.indices], [0, 1, 2, 0], 'line-loop must append closing index 0 without duplicating vertex data');

    // C. New addons/lines suite (Line2, LineSegments2, LineGeometry, LineSegmentsGeometry, LineMaterial)
    const lg = new LineGeometry();
    lg.setPositions([0, 0, 0, 2, 0, 0, 2, 2, 0]);
    lg.setColors([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    const lm = new LineMaterial({ color: 0x00ffaa, linewidth: 5, worldUnits: true, dashed: true, dashSize: 0.4, gapSize: 0.2, vertexColors: true, depthTest: false });
    assert.equal(isFastPathMaterial(lm), true);
    const l2 = new Line2(lg, lm);
    l2.computeLineDistances();
    assert.equal(l2.isLine2, true);
    const g4L2Mesh = toGelatinMesh(lg, 'line-list');
    assert.equal(g4L2Mesh.positions.length, 12, '2 polyline segments -> 4 endpoints -> 12 floats');
    assert.equal(g4L2Mesh.colors.length, 16, 'per-vertex RGBA colors expanded cleanly');
    const g4LMat = toGelatinMaterial(lm);
    assert.equal(g4LMat.lineWidth, 5);
    assert.equal(g4LMat.lineWorldUnits, true);
    assert.deepEqual(g4LMat.lineDash, [0.4, 0.2]);
    assert.equal(g4LMat.depthTest, false);

    const lsg = new LineSegmentsGeometry();
    lsg.setPositions([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]);
    const ls2 = new LineSegments2(lsg, lm);
    assert.equal(ls2.isLineSegments2, true);

    // D. Sprite + SpriteMaterial synced in WebGLRenderer._syncScene
    const spriteMat = new THREE.SpriteMaterial({ color: 0xffffff, rotation: 0.5, sizeAttenuation: true });
    assert.equal(isFastPathMaterial(spriteMat), true);
    const g4SpMat = toGelatinMaterial(spriteMat);
    assert.equal(g4SpMat.billboard, true);
    assert.equal(g4SpMat.spriteRotation, 0.5);

    const renderer = new WebGLRenderer();
    const g4 = createMockG4Viewer();
    renderer._g4Renderer = g4;
    renderer._g4Ready = true;
    const sc = new THREE.Scene();
    const sp = new THREE.Sprite(spriteMat);
    sp.center.set(0.5, 0.0);
    sc.add(sp);
    sc.add(l2);
    sc.add(ls2);
    sc.updateMatrixWorld(true);
    renderer._syncScene(sc);
    const syncedSprite = g4.scene.objects.find((o) => o.mesh.topology === 'sprite');
    assert.ok(syncedSprite, 'Sprite must sync as topology=sprite');
    assert.deepEqual(syncedSprite.material.spriteCenter, [0.5, 0.0]);
  });

  it('3. Drop-in runtime maps all Wave 5 render-state knobs (blending/custom, polygonOffset, wireframe, clipPlanes, stencil) & global renderer.clippingPlanes', () => {
    const plane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 3.5);
    const mat = new THREE.MeshStandardMaterial({
      color: 0x336699,
      depthTest: false,
      depthWrite: false,
      colorWrite: false,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendEquation: THREE.AddEquation,
      polygonOffset: true,
      polygonOffsetFactor: 2,
      polygonOffsetUnits: 4,
      wireframe: true,
      wireframeLinewidth: 2.5,
      clippingPlanes: [plane],
      clipIntersection: true,
      stencilWrite: true,
      stencilWriteMask: 0x0f,
      stencilFunc: THREE.EqualStencilFunc,
      stencilRef: 1,
      stencilFuncMask: 0xff,
      stencilFail: THREE.KeepStencilOp,
      stencilZFail: THREE.ZeroStencilOp,
      stencilZPass: THREE.ReplaceStencilOp,
    });
    assert.equal(isFastPathMaterial(mat), true);
    const g4m = toGelatinMaterial(mat);
    assert.equal(g4m.depthTest, false);
    assert.equal(g4m.depthWrite, false);
    assert.equal(g4m.colorWrite, false);
    assert.equal(g4m.blending, 'custom');
    assert.equal(g4m.blend.color.srcFactor, 'one');
    assert.equal(g4m.blend.color.dstFactor, 'one-minus-src-alpha');
    assert.equal(g4m.polygonOffset, true);
    assert.equal(g4m.polygonOffsetFactor, 2);
    assert.equal(g4m.polygonOffsetUnits, 4);
    assert.equal(g4m.wireframe, true);
    assert.equal(g4m.wireframeWidth, 2.5);
    assert.deepEqual(g4m.clipPlanes, [[0, -1, 0, 3.5]]);
    assert.equal(g4m.clipIntersection, true);
    assert.equal(g4m.stencil.reference, 1);
    assert.equal(g4m.stencil.writeMask, 0x0f);
    assert.equal(g4m.stencil.compare, 'equal');
    assert.equal(g4m.stencil.failOp, 'keep');
    assert.equal(g4m.stencil.depthFailOp, 'zero');
    assert.equal(g4m.stencil.passOp, 'replace');

    // Global renderer.clippingPlanes -> g4.setClipPlanes
    const renderer = new WebGLRenderer();
    const g4 = createMockG4Viewer();
    renderer._g4Renderer = g4;
    renderer._g4Ready = true;
    renderer.clippingPlanes = [plane];
    const sc = new THREE.Scene();
    renderer._syncScene(sc);
    assert.equal(g4._calls.setClipPlanes.length, 1);
    assert.deepEqual(g4._calls.setClipPlanes[0], [[0, -1, 0, 3.5]]);
  });

  it('4. Drop-in runtime maps DataArrayTexture (2d-array) & Data3DTexture (3d) formats + CubeCamera.update -> g4.renderToCubemap', () => {
    const arrData = new Uint8Array(4 * 4 * 3);
    const arrTex = new DataArrayTexture(arrData, 4, 4, 3);
    arrTex.format = THREE.RedFormat;
    arrTex.type = THREE.UnsignedByteType;
    const descArr = arrTex.toGelatinUploadDesc();
    assert.equal(descArr.dimension, '2d-array');
    assert.equal(descArr.depthOrArrayLayers, 3);
    assert.equal(descArr.format, 'r8unorm');
    assert.equal(toGelatinTexture(arrTex).dimension, '2d-array');

    const volData = new Float32Array(2 * 2 * 2);
    const volTex = new Data3DTexture(volData, 2, 2, 2);
    volTex.format = THREE.RedFormat;
    volTex.type = THREE.FloatType;
    assert.equal(mapThreeTexFormat(volTex.format, volTex.type), 'r32float');
    assert.equal(volTex.toGelatinUploadDesc().dimension, '3d');
    assert.equal(volTex.toGelatinUploadDesc().format, 'r32float');

    // CubeCamera.update fast-path through g4.renderToCubemap
    const renderer = new WebGLRenderer();
    const g4 = createMockG4Viewer();
    renderer._g4Renderer = g4;
    renderer._g4Ready = true;
    const sc = new THREE.Scene();
    const cubeRT = new WebGLCubeRenderTarget(128, { generateMipmaps: true });
    const cubeCam = new CubeCamera(0.2, 400, cubeRT);
    cubeCam.position.set(3, 2, -5);
    cubeCam.updateMatrixWorld(true);
    cubeCam.update(renderer, sc);

    assert.equal(g4._calls.renderToCubemap.length, 1);
    const call = g4._calls.renderToCubemap[0];
    assert.deepEqual(call.pos, [3, 2, -5]);
    assert.equal(call.opts.size, 128);
    assert.equal(call.opts.near, 0.2);
    assert.equal(call.opts.far, 400);
    assert.equal(call.opts.pmrem, true);
    assert.equal(cubeRT.texture.sourceTexture.kind, 'gpuCubeTex');
    assert.equal(cubeRT.texture.userData._g4GpuTexture.kind, 'gpuCubeTex');
  });

  // -------------------------------------------------------------------------
  // Part B: AST Migration CLI Lowerers
  // -------------------------------------------------------------------------
  it('5. AST lowerers lift dynamic BufferAttribute needsUpdate + addUpdateRange + computeVertexNormals -> viewer.updateMeshVertices', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave5-dynamic-verts',
      files: {
        'src/deform.js': `import * as THREE from 'three';

export function setupWave(scene, viewer) {
  const geom = new THREE.PlaneGeometry(4, 4, 8, 8);
  const pos = geom.attributes.position;
  pos.setUsage(THREE.DynamicDrawUsage);
  const cloth = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ color: 0x3399ff }));
  scene.add(cloth);
  for (let i = 4; i < 12; i++) {
    pos.setY(i, Math.sin(i * 0.5));
  }
  pos.addUpdateRange(12, 24);
  pos.needsUpdate = true;
  geom.computeVertexNormals();
  return cloth;
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidJsSyntax('src/deform.js', out);
    assert.ok(out.includes(`viewer.updateMeshVertices('cloth', { positions: pos }, { startVertex: Math.floor((12) / 3), vertexCount: Math.floor((24) / 3), recomputeNormals: true })`), out);
    assert.ok(!out.includes('DynamicDrawUsage'), out);
    assert.ok(!out.includes('addUpdateRange'), out);
    assert.ok(!out.includes('needsUpdate'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('6. AST lowerers lift DataArrayTexture (2d-array uploadTexture), Data3DTexture (inferred format), Plane, renderer.clippingPlanes, and material render-state knobs', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave5-render-state',
      files: {
        'src/state.js': `import * as THREE from 'three';

export function buildCutaway(renderer, viewer) {
  const layers = new THREE.DataArrayTexture(new Uint8Array(64), 4, 4, 4);
  layers.format = THREE.RedFormat;
  layers.needsUpdate = true;

  const vol = new THREE.Data3DTexture(new Float32Array(64), 4, 4, 4);
  vol.format = THREE.RedFormat;
  vol.type = THREE.FloatType;
  vol.needsUpdate = true;

  const cut = new THREE.Plane(new THREE.Vector3(0, -1, 0), 2.0);
  renderer.localClippingEnabled = true;
  renderer.clippingPlanes = [cut];

  const portalMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    depthTest: true,
    depthWrite: false,
    colorWrite: false,
    blending: THREE.AdditiveBlending,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 2,
    wireframe: true,
    wireframeLinewidth: 2,
    clippingPlanes: [new THREE.Plane(new THREE.Vector3(1, 0, 0), 0.5)],
    clipIntersection: true,
    stencilWrite: true,
    stencilFunc: THREE.AlwaysStencilFunc,
    stencilRef: 1,
    stencilZPass: THREE.ReplaceStencilOp,
  });

  return { layers, vol, cut, portalMat };
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidJsSyntax('src/state.js', out);
    assert.ok(out.includes(`uploadTexture(viewer.device, { data: new Uint8Array(64), width: 4, height: 4, depthOrArrayLayers: 4, dimension: '2d-array', format: 'r8unorm' })`), out);
    assert.ok(out.includes(`depthOrArrayLayers: 4, format: 'r32float', dimension: '3d'`), out);
    assert.ok(out.includes(`const cut = [0, -1, 0, 2.0];`), out);
    assert.ok(out.includes(`.setClipPlanes([cut]);`), out);
    assert.ok(!out.includes('localClippingEnabled'), out);
    assert.ok(out.includes(`depthWrite: false`), out);
    assert.ok(out.includes(`colorWrite: false`), out);
    assert.ok(out.includes(`blending: 'additive'`), out);
    assert.ok(out.includes(`polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2`), out);
    assert.ok(out.includes(`wireframe: true, wireframeWidth: 2`), out);
    assert.ok(out.includes(`clipPlanes: [[1, 0, 0, 0.5]], clipIntersection: true`), out);
    assert.ok(out.includes(`stencil: { reference: 1, writeMask: 0xff, compare: 'always', passOp: 'replace' }`), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('7. AST lowerers lift WebGLMultipleRenderTargets + CubeCamera + Points/Sprite/Line2 cleanly with 0 MIG-RT escalations', async () => {
    const res = await migrateThreeRepo({
      repoName: 'wave5-mrt-cube-eco',
      files: {
        'src/passes.js': `import * as THREE from 'three';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

export async function renderExtra(renderer, scene, cam, iconUrl) {
  const mrt = new THREE.WebGLMultipleRenderTargets(512, 512, 4, { type: THREE.HalfFloatType });
  renderer.setRenderTarget(mrt);
  renderer.render(scene, cam);
  renderer.setRenderTarget(null);

  const cubeRT = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType });
  const cubeCam = new THREE.CubeCamera(0.1, 500, cubeRT);
  cubeCam.position.set(1, 2, 3);
  cubeCam.update(renderer, scene);

  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: iconUrl, rotation: 0.25, depthTest: false }));
  sp.position.set(0, 3, 0);
  sp.scale.set(2, 2, 1);
  sp.center.set(0.5, 0);
  scene.add(sp);

  const lg = new LineGeometry();
  lg.setPositions([0, 0, 0, 1, 1, 0]);
  lg.setColors([1, 0, 0, 0, 1, 0]);
  const lm = new LineMaterial({ color: 0xffffff, linewidth: 4, worldUnits: true, dashSize: 0.2, gapSize: 0.1, depthTest: false });
  const wire = new Line2(lg, lm);

  return { mrt, cubeRT, sp, wire };
}
`,
      },
    }, { dryRun: true, emitIr: true });

    const out = res.files[0].text;
    await assertValidJsSyntax('src/passes.js', out);
    assert.ok(out.includes('colorAttachments: Array.from({ length: 4 }'), out);
    assert.ok(out.includes('viewer.renderToTexture(cam, 0, { width: mrt.width, height: mrt.height, colorAttachments: mrt.colorAttachments'), out);
    assert.ok(out.includes('cubeCam.pos = [1, 2, 3]'), out);
    assert.ok(out.includes('viewer.renderToCubemap(cubeCam.pos, 0, { size: cubeRT.width, near: cubeCam.near, far: cubeCam.far, pmrem: true })'), out);
    assert.ok(out.includes(`viewer.addSprite('sp',`), out);
    assert.ok(out.includes(`pos: [0, 3, 0], scale: [2, 2], center: [0.5, 0]`), out);
    assert.ok(out.includes(`width: 4, worldUnits: true, dashSize: 0.2, gapSize: 0.1, depthTest: false`), out);
    assert.ok(out.includes(`colors: (lg)?.colors`), out);
    assert.equal(res.ir.workItems.filter((w) => w.id.startsWith('MIG-RT-')).length, 0, '4-MRT & CubeRT must NOT escalate to MIG-RT');
    assert.equal(res.purityReport.violations.length, 0, `expected 0 purity violations, got ${JSON.stringify(res.purityReport.violations)}`);
  });
});
