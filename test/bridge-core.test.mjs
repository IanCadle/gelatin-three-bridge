import assert from 'node:assert/strict';
import fs from 'node:fs';
import { describe, it } from 'node:test';

import { createScene, geom } from '@gelatin/engine';
import { exportGLB } from '@gelatin/engine/gltf';

import * as THREE from '../src/index.mjs';
import * as WEBGPU from '../src/webgpu.mjs';
import * as TSL from '../src/tsl.mjs';
import * as Addons from '../src/addons/Addons.mjs';
import { OrbitControls } from '../src/addons/controls/OrbitControls.mjs';
import { GLTFLoader } from '../src/addons/loaders/GLTFLoader.mjs';
import { RGBELoader } from '../src/addons/loaders/RGBELoader.mjs';
import { HDRLoader } from '../src/addons/loaders/HDRLoader.mjs';
import { DRACOLoader } from '../src/addons/loaders/DRACOLoader.mjs';
import { KTX2Loader } from '../src/addons/loaders/KTX2Loader.mjs';
import { RoomEnvironment } from '../src/addons/environments/RoomEnvironment.mjs';
import { RoundedBoxGeometry } from '../src/addons/geometries/RoundedBoxGeometry.mjs';
import {
  interleaveAttributes, mergeGeometries, mergeVertices, toCreasedNormals, toTrianglesDrawMode,
} from '../src/addons/utils/BufferGeometryUtils.mjs';
import * as SkeletonUtils from '../src/addons/utils/SkeletonUtils.mjs';
import { TransformControls } from '../src/addons/controls/TransformControls.mjs';
import { GLTFExporter } from '../src/addons/exporters/GLTFExporter.mjs';
import { OBJExporter } from '../src/addons/exporters/OBJExporter.mjs';
import { PLYExporter } from '../src/addons/exporters/PLYExporter.mjs';
import { STLExporter } from '../src/addons/exporters/STLExporter.mjs';
import { USDZExporter } from '../src/addons/exporters/USDZExporter.mjs';
import { OBJLoader } from '../src/addons/loaders/OBJLoader.mjs';
import { MTLLoader } from '../src/addons/loaders/MTLLoader.mjs';
import { STLLoader } from '../src/addons/loaders/STLLoader.mjs';
import { FBXLoader } from '../src/addons/loaders/FBXLoader.mjs';
import { FontLoader } from '../src/addons/loaders/FontLoader.mjs';
import { SimplexNoise } from '../src/addons/math/SimplexNoise.mjs';
import { TextGeometry } from '../src/addons/geometries/TextGeometry.mjs';
import { MeshletDrawingPipeline } from '../src/addons/pipelines/MeshletDrawingPipeline.mjs';
import { SMAAPass } from '../src/addons/postprocessing/SMAAPass.mjs';
import * as MathUtilsMod from '../src/math.mjs';
import { EffectComposer } from '../src/addons/postprocessing/EffectComposer.mjs';
import { RenderPass } from '../src/addons/postprocessing/RenderPass.mjs';
import { UnrealBloomPass } from '../src/addons/postprocessing/UnrealBloomPass.mjs';
import { SSAOPass } from '../src/addons/postprocessing/SSAOPass.mjs';
import { SSRPass } from '../src/addons/postprocessing/SSRPass.mjs';
import { TAARenderPass } from '../src/addons/postprocessing/TAARenderPass.mjs';
import { OutputPass } from '../src/addons/postprocessing/OutputPass.mjs';
import { ShaderPass } from '../src/addons/postprocessing/ShaderPass.mjs';
import { gelatinThreeBridgePlugin, resolveThreeSpecifier } from '../src/vite-plugin.mjs';

const approx = (a, b, eps = 1e-4) => assert.ok(Math.abs(a - b) <= eps, `expected ${a} ~= ${b} (eps=${eps})`);

describe('@gelatin/three-bridge C1 Core Suite', () => {
  it('exposes REVISION 187, constants, webgpu/tsl barrels, and R3F/three-stdlib flags', () => {
    assert.equal(THREE.REVISION, '187');
    assert.equal(THREE.SRGBColorSpace, 'srgb');
    assert.equal(THREE.LinearSRGBColorSpace, 'srgb-linear');
    assert.ok(THREE.RGBA_BPTC_Format > 0 && THREE.RGBA_ASTC_4x4_Format > 0);
    assert.equal(WEBGPU.REVISION, '187');
    assert.equal(typeof WEBGPU.WebGPURenderer, 'function');
    assert.equal(typeof WEBGPU.PhysicalLightingModel, 'function');
    assert.equal(typeof WEBGPU.EnvironmentNode, 'function');
    assert.equal(typeof TSL.Fn, 'function');
    assert.equal(typeof TSL.uniform, 'function');
    assert.equal(typeof TSL.texture, 'function');
    assert.equal(typeof Addons.OrbitControls, 'function');
    assert.equal(typeof Addons.GLTFLoader, 'function');
    assert.equal(typeof Addons.EffectComposer, 'function');

    // R3F / three-stdlib duck-type flags
    assert.equal(new THREE.Object3D().isObject3D, true);
    assert.equal(new THREE.Mesh().isMesh, true);
    assert.equal(new THREE.BufferGeometry().isBufferGeometry, true);
    assert.equal(new THREE.MeshStandardMaterial().isMaterial, true);
    assert.equal(new THREE.PerspectiveCamera().isCamera, true);
  });

  it('implements core Three.js math (Vector3, Matrix4, Euler all 6 orders <-> Quaternion, Color, Box3, Frustum, Curves, ShapeUtils)', () => {
    // Matrix4 compose / decompose / invert roundtrip
    const pos = new THREE.Vector3(3.5, -2.25, 7.125);
    const quat = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 2, -1).normalize(), 1.15);
    const scale = new THREE.Vector3(2, 0.5, 3);
    const m = new THREE.Matrix4().compose(pos, quat, scale);
    const pOut = new THREE.Vector3(), qOut = new THREE.Quaternion(), sOut = new THREE.Vector3();
    m.decompose(pOut, qOut, sOut);
    approx(pOut.x, pos.x); approx(pOut.y, pos.y); approx(pOut.z, pos.z);
    approx(sOut.x, scale.x); approx(sOut.y, scale.y); approx(sOut.z, scale.z);
    approx(Math.abs(qOut.dot(quat)), 1.0, 1e-5);

    const inv = m.clone().invert();
    const ident = m.clone().multiply(inv);
    approx(ident.elements[0], 1); approx(ident.elements[5], 1); approx(ident.elements[10], 1); approx(ident.elements[15], 1);
    approx(ident.elements[12], 0); approx(ident.elements[13], 0); approx(ident.elements[14], 0);

    // Euler all 6 orders <-> Quaternion roundtrip
    for (const order of ['XYZ', 'YXZ', 'ZXY', 'ZYX', 'YZX', 'XZY']) {
      const e = new THREE.Euler(0.31, -0.47, 0.22, order);
      const q = new THREE.Quaternion().setFromEuler(e);
      const e2 = new THREE.Euler().setFromQuaternion(q, order);
      const q2 = new THREE.Quaternion().setFromEuler(e2);
      approx(Math.abs(q.dot(q2)), 1.0, 1e-4);
    }

    // Color hex sRGB -> linear -> sRGB
    const c = new THREE.Color(0x8040ff);
    assert.ok(c.r > 0.2 && c.r < 0.23, `expected linearized 0x80 (~0.215), got ${c.r}`);
    assert.equal(c.getHex(), 0x8040ff);

    // Frustum containment
    const cam = new THREE.PerspectiveCamera(60, 1.5, 0.1, 100);
    cam.position.set(0, 0, 10);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
    const frustum = new THREE.Frustum().setFromProjectionMatrix(
      new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse),
    );
    assert.equal(frustum.containsPoint(new THREE.Vector3(0, 0, 0)), true);
    assert.equal(frustum.containsPoint(new THREE.Vector3(0, 0, 20)), false);

    // Curve + ShapeUtils triangulation
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 2, 0), new THREE.Vector3(3, 1, 0), new THREE.Vector3(4, 0, 0),
    ]);
    assert.ok(curve.getLength() > 4);
    const tris = THREE.ShapeUtils.triangulateShape([
      new THREE.Vector2(0, 0), new THREE.Vector2(2, 0), new THREE.Vector2(2, 2), new THREE.Vector2(0, 2),
    ], []);
    assert.equal(tris.length, 2);
  });

  it('maintains SoA WorldMatrixSlab dirty bits, slab growth (>600 objects), and InstancedMesh signed float instanceColor sentinel', () => {
    const scene = new THREE.Scene();
    const parent = new THREE.Group();
    parent.position.set(10, 0, 0);
    const child = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
    child.position.set(0, 5, 0);
    parent.add(child);
    scene.add(parent);
    scene.updateMatrixWorld();

    const wp = child.getWorldPosition(new THREE.Vector3());
    approx(wp.x, 10); approx(wp.y, 5); approx(wp.z, 0);

    // Grow slab past initial 512 capacity and confirm existing views stay valid & linked
    const extraNodes = [];
    for (let i = 0; i < 600; i++) {
      const n = new THREE.Object3D();
      n.position.set(i, 1, -i);
      scene.add(n);
      extraNodes.push(n);
    }
    scene.updateMatrixWorld();
    approx(child.matrixWorld.elements[12], 10);
    approx(extraNodes[599].matrixWorld.elements[12], 599);

    // Static subtree has zero dirty bits after render!
    const renderer = new THREE.WebGLRenderer();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    cam.position.set(0, 0, 10);
    renderer.render(scene, cam);
    assert.equal(THREE.WORLD_SLAB.isDirty(child._g4Slot), false);
    // Re-rendering without mutation keeps static slab clean
    renderer.render(scene, cam);
    assert.equal(THREE.WORLD_SLAB.isDirty(child._g4Slot), false);
    // Moving parent propagates dirty bit to child
    parent.position.set(20, 0, 0);
    parent.updateMatrixWorld();
    assert.equal(THREE.WORLD_SLAB.isDirty(child._g4Slot), true);
    approx(child.getWorldPosition(new THREE.Vector3()).x, 20);

    // InstancedMesh negative signed float instanceColor sentinel (-1 hides instance!)
    const instScene = new THREE.Scene();
    const im = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial(), 3);
    im.setMatrixAt(0, new THREE.Matrix4().makeTranslation(0, 0, 0));
    im.setMatrixAt(1, new THREE.Matrix4().makeTranslation(2, 0, 0));
    im.setMatrixAt(2, new THREE.Matrix4().makeTranslation(4, 0, 0));
    im.setColorAt(0, new THREE.Color(1, 0, 0));
    im.setColorAt(1, new THREE.Color(-1, -1, -1)); // Negative sentinel!
    im.setColorAt(2, new THREE.Color(0, 1, 0));
    assert.equal(im.instanceColor.array[3], -1, 'signed negative float sentinel must not be clamped to 0!');
    instScene.add(im);

    const r2 = new THREE.WebGLRenderer();
    r2.render(instScene, cam);
    // Instance #1 is hidden via negative sentinel, so only 2 instances are registered in Gelatin scene
    assert.equal(r2._g4Objects.size, 2);
  });

  it('builds procedural geometries, BufferGeometryUtils, RoundedBoxGeometry, and InstancedBufferAttribute.addUpdateRange', () => {
    const box = new THREE.BoxGeometry(2, 2, 2);
    box.computeTangents();
    assert.ok(box.attributes.tangent && box.attributes.tangent.count === box.attributes.position.count);

    const rbox = new RoundedBoxGeometry(2, 2, 2, 2, 0.2);
    assert.ok(rbox.attributes.position.count > 24);

    const merged = mergeGeometries([new THREE.BoxGeometry(1, 1, 1), new THREE.SphereGeometry(0.5, 8, 6)], true);
    assert.ok(merged && merged.groups.length === 2);

    const welded = mergeVertices(new THREE.BoxGeometry(1, 1, 1).toNonIndexed());
    assert.ok(welded.index && welded.attributes.position.count <= 24);

    const triGeom = toTrianglesDrawMode(new THREE.PlaneGeometry(1, 1), THREE.TrianglesDrawMode);
    assert.ok(triGeom.index);

    const interleaved = interleaveAttributes([box.attributes.position, box.attributes.normal]);
    assert.equal(interleaved.length, 2);
    assert.equal(interleaved[0].isInterleavedBufferAttribute, true);

    const iba = new THREE.InstancedBufferAttribute(new Float32Array(12), 3, false, 1);
    iba.addUpdateRange(3, 6);
    assert.deepEqual(iba.updateRanges, [{ start: 3, count: 6 }]);
  });

  it('supports ShaderChunk global mutation, 3-deep chained onBeforeCompile, live JS getter uniforms, MeshPhysicalMaterial, ExternalTexture & Data3DTexture', () => {
    // 1. Mutating ShaderChunk globally (ProcThreeTree pattern)
    const origChunk = THREE.ShaderChunk.lights_fragment_begin;
    THREE.ShaderChunk.lights_fragment_begin = `${origChunk}\n// BRIDGE_CUSTOM_HOOK_MARKER`;
    try {
      let tick = 42;
      const mat = new THREE.MeshStandardMaterial({ color: 0x33aa55 });
      mat.onBeforeCompile = (shader) => {
        shader.uniforms.uTick = { get value() { return tick; } };
        shader.fragmentShader = shader.fragmentShader.replace('#include <lights_fragment_begin>', '#include <lights_fragment_begin>\n// HOOK_1');
      };
      const prev1 = mat.onBeforeCompile;
      mat.onBeforeCompile = (shader, r) => {
        prev1(shader, r);
        shader.fragmentShader += '\n// HOOK_2';
      };
      const prev2 = mat.onBeforeCompile;
      mat.onBeforeCompile = (shader, r) => {
        prev2(shader, r);
        shader.fragmentShader += '\n// HOOK_3';
      };

      assert.equal(THREE.isFastPathMaterial(mat), false);
      const compiled = THREE.resolveOnBeforeCompile(mat, null);
      assert.ok(compiled.fragmentShader.includes('BRIDGE_CUSTOM_HOOK_MARKER'));
      assert.ok(compiled.fragmentShader.includes('HOOK_1'));
      assert.ok(compiled.fragmentShader.includes('HOOK_2'));
      assert.ok(compiled.fragmentShader.includes('HOOK_3'));

      // Live JS getter uniform survives resolveOnBeforeCompile & UniformsUtils.clone!
      assert.equal(compiled.uniforms.uTick.value, 42);
      tick = 99;
      assert.equal(compiled.uniforms.uTick.value, 99);
      const clonedUniforms = THREE.UniformsUtils.clone(compiled.uniforms);
      tick = 123;
      assert.equal(clonedUniforms.uTick.value, 123);
    } finally {
      THREE.ShaderChunk.lights_fragment_begin = origChunk;
    }

    // 2. MeshPhysicalMaterial -> Gelatin v1.3 mapping + ExternalTexture + Data3DTexture
    const fakeGpuTex = { width: 512, height: 512, format: 'rgba8unorm', createView() { return {}; } };
    const extTex = new THREE.ExternalTexture(fakeGpuTex);
    extTex.repeat.set(2, 3);
    extTex.offset.set(0.25, 0.5);
    const volTex = new THREE.Data3DTexture(new Uint8Array(8 * 8 * 8 * 4), 8, 8, 8);
    assert.equal(volTex.viewDimension, '3d');

    const phys = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      roughness: 0.15,
      metalness: 0.0,
      clearcoat: 0.9,
      clearcoatRoughness: 0.1,
      transmission: 0.85,
      ior: 1.52,
      thickness: 1.2,
      attenuationColor: new THREE.Color(0x2288ff),
      attenuationDistance: 4.0,
      sheen: 0.5,
      iridescence: 0.7,
      anisotropy: 0.6,
      dispersion: 0.12,
      map: extTex,
    });
    assert.equal(THREE.isFastPathMaterial(phys), true);
    const gMat = THREE.toGelatinMaterial(phys);
    approx(gMat.clearcoat, 0.9);
    approx(gMat.transmission, 0.85);
    approx(gMat.ior, 1.52);
    approx(gMat.thickness, 1.2);
    assert.ok(Array.isArray(gMat.absorption) && gMat.absorption[0] > 0, 'Beer-Lambert absorption computed');
    assert.ok(Array.isArray(gMat.sheenColor) && gMat.sheenColor.length === 3);
    approx(gMat.iridescence, 0.7);
    approx(gMat.anisotropy, 0.6);
    approx(gMat.dispersion, 0.12);
    assert.equal(gMat.baseColorTexture.texture, fakeGpuTex);
    assert.deepEqual(gMat.baseColorTexture.uvScale, [2, 3]);
    assert.deepEqual(gMat.baseColorTexture.uvOffset, [0.25, 0.5]);
    assert.deepEqual(gMat.uvScale, [2, 3]);
    assert.deepEqual(gMat.uvOffset, [0.25, 0.5]);
  });

  it('traces exact rays via @gelatin/engine/wasm CWBVH on Mesh and InstancedMesh', async () => {
    const wasmLoaded = await THREE.warmupRaycasterBvh();
    const bvhWasmPath = new URL('../../Gelatin/dist/kernels/bvh.wasm', import.meta.url);
    if (fs.existsSync(bvhWasmPath)) {
      assert.equal(wasmLoaded, true, 'expected @gelatin/engine/wasm bvh.wasm to load cleanly');
    }

    const box = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), new THREE.MeshStandardMaterial());
    box.position.set(0, 0, -5);
    box.updateMatrixWorld(true);

    const raycaster = new THREE.Raycaster(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1));
    const hits = raycaster.intersectObject(box);
    assert.equal(hits.length, 1);
    approx(hits[0].distance, 4.0, 1e-3);
    approx(hits[0].point.z, -4.0, 1e-3);
    assert.equal(hits[0].object, box);
    assert.ok(hits[0].face && hits[0].uv);

    // InstancedMesh hit returns exact instanceId
    const im = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial(), 3);
    im.setMatrixAt(0, new THREE.Matrix4().makeTranslation(-10, 0, -5));
    im.setMatrixAt(1, new THREE.Matrix4().makeTranslation(0, 0, -6));
    im.setMatrixAt(2, new THREE.Matrix4().makeTranslation(10, 0, -5));
    im.updateMatrixWorld(true);
    const ihits = raycaster.intersectObject(im);
    assert.equal(ihits.length, 1);
    assert.equal(ihits[0].instanceId, 1);
    approx(ihits[0].distance, 5.5, 1e-3);
  });

  it('parses GLB end-to-end via GLTFLoader backed by @gelatin/engine/gltf', async () => {
    const g4Scene = createScene('studio');
    g4Scene.add('hero_cube', geom.bevelBox(2, 2, 2, 0.05), { color: [0.8, 0.2, 0.1], roughness: 0.35, metallic: 0.7 }, { pos: [1, 2, 3] });
    const glbBytes = exportGLB(g4Scene);

    const loader = new GLTFLoader();
    loader.setDRACOLoader(new DRACOLoader().setDecoderPath('/draco/'));
    loader.setKTX2Loader(new KTX2Loader().setTranscoderPath('/basis/'));
    const gltf = await loader.parseAsync(glbBytes);

    assert.equal(gltf.asset.version, '2.0');
    assert.ok(gltf.scene.isGroup);
    assert.ok(gltf.scene.userData._g4Asset);
    let foundMesh = null;
    gltf.scene.traverse((o) => { if (o.isMesh) foundMesh = o; });
    assert.ok(foundMesh, 'expected reconstructed Three.js Mesh from GLB');
    assert.ok(foundMesh.geometry.attributes.position.count >= 24);
    approx(foundMesh.position.x, 1, 1e-3);
    approx(foundMesh.position.y, 2, 1e-3);
    approx(foundMesh.position.z, 3, 1e-3);
    approx(foundMesh.material.roughness, 0.35, 1e-2);
    approx(foundMesh.material.metalness, 0.7, 1e-2);
  });

  it('decodes Radiance .hdr via RGBELoader/HDRLoader (raw + RLE) and caches PMREMGenerator', () => {
    // Construct a minimal valid 8x2 Radiance HDR file with new-style RLE on row 0 and raw on row 1
    const header = '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 8\n';
    const headerBytes = Array.from(header, (c) => c.charCodeAt(0));
    // Row 0: new-style RLE (2, 2, 0, 8) + 4 channels run-length encoded (128+8 = 136): R=128, G=64, B=32, E=129
    const row0 = [2, 2, 0, 8, 136, 128, 136, 64, 136, 32, 136, 129];
    // Row 1: uncompressed 8 pixels of (200, 100, 50, 128)
    const row1 = [];
    for (let x = 0; x < 8; x++) row1.push(200, 100, 50, 128);
    const buf = Uint8Array.from([...headerBytes, ...row0, ...row1]);

    const tex = new HDRLoader().parse(buf);
    assert.equal(tex.isDataTexture, true);
    assert.equal(tex.width, 8);
    assert.equal(tex.height, 2);
    assert.equal(tex.mapping, THREE.EquirectangularReflectionMapping);
    assert.equal(tex.colorSpace, THREE.LinearSRGBColorSpace);
    // Row 0 pixel 0: (128.5) * 2^(129 - 136) = 128.5 / 128 ~= 1.0039
    approx(tex.image.data[0], 128.5 / 128, 1e-3);
    approx(tex.image.data[1], 64.5 / 128, 1e-3);
    // Row 1 pixel 0: (200.5) * 2^(128 - 136) = 200.5 / 256 ~= 0.7832
    approx(tex.image.data[8 * 4], 200.5 / 256, 1e-3);

    const renderer = new THREE.WebGPURenderer();
    const pmrem = new THREE.PMREMGenerator(renderer);
    const rt1 = pmrem.fromEquirectangular(tex);
    const rt2 = pmrem.fromEquirectangular(tex);
    assert.equal(rt1, rt2, 'PMREMGenerator must cache equirectangular conversion');
    assert.equal(rt1.texture.userData._g4HdriSource, tex.userData._g4HdriSource);

    const roomRt = pmrem.fromScene(new RoomEnvironment());
    assert.equal(roomRt.texture.userData._g4Pmrem, true);
  });

  it('animates keyframes in AnimationMixer (linear, quaternion slerp, LoopOnce finished event)', () => {
    const root = new THREE.Group();
    const bone = new THREE.Object3D();
    bone.name = 'arm';
    root.add(bone);

    const q90 = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
    const clip = new THREE.AnimationClip('wave', 1.0, [
      new THREE.VectorKeyframeTrack('arm.position', [0, 1], [0, 0, 0, 10, 0, 0]),
      new THREE.QuaternionKeyframeTrack('arm.quaternion', [0, 1], [0, 0, 0, 1, q90.x, q90.y, q90.z, q90.w]),
    ]);

    const mixer = new THREE.AnimationMixer(root);
    let finished = false;
    mixer.addEventListener('finished', () => { finished = true; });
    const action = mixer.clipAction(clip).setLoop(THREE.LoopOnce, 1);
    action.clampWhenFinished = true;
    action.play();

    mixer.update(0.5);
    approx(bone.position.x, 5.0, 1e-3);
    const q45 = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 4);
    approx(Math.abs(bone.quaternion.dot(q45)), 1.0, 1e-3);

    mixer.update(0.6);
    assert.equal(finished, true);
    approx(bone.position.x, 10.0, 1e-3);
  });

  it('wires OrbitControls, EffectComposer native Gelatin post-FX, WebGPURenderer backend, compileAsync CPU-free safety & telemetry', async () => {
    const cam = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, 100);
    cam.position.set(0, 2, 6);
    const controls = new OrbitControls(cam);
    controls.autoRotate = true;
    let changedCount = 0;
    controls.addEventListener('change', () => { changedCount++; });
    controls.update(1 / 60);
    assert.ok(changedCount >= 1);

    const renderer = new THREE.WebGPURenderer();
    assert.equal(renderer.isWebGPURenderer, true);
    assert.equal(renderer.backend.isWebGPUBackend, true);

    const scene = new THREE.Scene();
    const geomA = new THREE.BoxGeometry(1, 1, 1);
    const matA = new THREE.MeshStandardMaterial({ color: 0x4488cc });
    const m1 = new THREE.Mesh(geomA, matA);
    const m2 = new THREE.Mesh(geomA, matA);
    m2.position.set(3, 0, 0);
    scene.add(m1, m2);

    // compileAsync eagerly stages typed arrays BEFORE user code zeroes CPU memory!
    await renderer.compileAsync(scene, cam);
    const stagedBeforeZero = renderer.backend.getBufferAttribute(geomA.attributes.position);
    assert.ok(stagedBeforeZero.cpuCopy && stagedBeforeZero.cpuCopy.length === geomA.attributes.position.array.length);
    const savedX0 = stagedBeforeZero.cpuCopy[0];
    geomA.attributes.position.array.fill(0);
    assert.equal(stagedBeforeZero.cpuCopy[0], savedX0, 'staged copy survives post-upload CPU buffer zeroing');

    // ExternalTexture raw GPU handle pass-through via initTexture + backend.get()
    const rawTex = { width: 256, height: 256, label: 'gputex-raw' };
    const ext = new THREE.ExternalTexture(rawTex);
    renderer.initTexture(ext);
    assert.equal(renderer.backend.get(ext).texture, rawTex);

    // EffectComposer native Gelatin post-FX routing
    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, cam));
    composer.addPass(new UnrealBloomPass(new THREE.Vector2(800, 600), 0.75, 0.4, 0.9));
    composer.addPass(new SSAOPass(scene, cam, 800, 600));
    composer.addPass(new SSRPass({ renderer, scene, camera: cam }));
    composer.addPass(new TAARenderPass(scene, cam));
    composer.addPass(new OutputPass());
    composer.addPass(new ShaderPass({ uniforms: { tDiffuse: { value: null } }, vertexShader: '', fragmentShader: '' }));
    composer.render(1 / 60);

    assert.equal(renderer._nativePostFx.rawBloomStrength, 0.75);
    assert.ok(renderer._nativePostFx.bloomStrength >= 0.75);
    assert.equal(renderer._nativePostFx.rawBloomThreshold, 0.9);
    assert.equal(renderer._nativePostFx.ssao, true);
    assert.equal(renderer._nativePostFx.ssr, true);
    assert.equal(renderer._nativePostFx.taa, true);
    assert.equal(renderer._nativePostFx.outputToneMapped, true);

    const tel = globalThis.__GELATIN_BRIDGE_TELEMETRY__;
    assert.equal(tel.activeBackend, 'gelatin-webgpu');
    assert.equal(tel.fastPathDraws, 2);
    assert.equal(tel.coalescedGroups, 1);
    assert.ok(tel.quadPasses >= 1);
    assert.equal(typeof (await renderer.resolveTimestampsAsync()), 'number');

    controls.dispose();
    composer.dispose();
    renderer.dispose();
  });

  it('aliases all 7 Three.js specifiers in vite-plugin and hard-fails on Gate 1 stock node_modules/three leaks', () => {
    const specs = [
      'three',
      'three/webgpu',
      'three/tsl',
      'three/addons/controls/OrbitControls.js',
      'three/examples/jsm/loaders/GLTFLoader.js',
      'three/examples/jsm/Addons.js',
      'three/src/math/Vector3.js',
    ];
    for (const s of specs) {
      const resolved = resolveThreeSpecifier(s);
      assert.ok(resolved, `expected ${s} to resolve`);
      assert.ok(fs.existsSync(resolved), `resolved target does not exist on disk: ${resolved}`);
    }

    const plugin = gelatinThreeBridgePlugin();
    assert.throws(
      () => plugin.resolveId('/app/node_modules/three/build/three.module.js'),
      /Gate 1 violation/,
    );
    assert.throws(
      () => plugin.load('C:\\proj\\node_modules\\three\\build\\three.webgpu.js'),
      /Gate 1 violation/,
    );
  });

  it('supports MRT WebGLRenderTarget (count > 1), CubeCamera, SkinnedMesh/Skeleton/Bone, LOD, Sprite, and CLOD auto-promotion telemetry', () => {
    const mrt = new THREE.WebGLRenderTarget(64, 64, { count: 3, depthTexture: new THREE.DepthTexture(64, 64) });
    assert.equal(mrt.textures.length, 3);
    assert.equal(mrt.texture, mrt.textures[0]);
    assert.equal(mrt.textures[2].userData._attachmentIndex, 2);
    mrt.setSize(128, 128);
    assert.equal(mrt.textures[1].image.width, 128);
    assert.equal(mrt.depthTexture.image.width, 128);

    const cubeCam = new THREE.CubeCamera(0.1, 100, new THREE.CubeRenderTarget(64));
    assert.equal(cubeCam.children.length, 6);
    assert.equal(cubeCam.renderTarget.texture.viewDimension, 'cube');

    const rootBone = new THREE.Bone();
    const childBone = new THREE.Bone();
    childBone.position.set(0, 2, 0);
    rootBone.add(childBone);
    rootBone.updateMatrixWorld(true);
    const skel = new THREE.Skeleton([rootBone, childBone]);
    skel.update();
    assert.equal(skel.boneMatrices.length, 32);

    const sm = new THREE.SkinnedMesh(new THREE.BoxGeometry(1, 2, 1), new THREE.MeshStandardMaterial());
    sm.bind(skel);
    assert.equal(sm.isSkinnedMesh, true);
    assert.equal(sm.skeleton, skel);

    const lod = new THREE.LOD();
    lod.addLevel(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial()), 0);
    lod.addLevel(new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshStandardMaterial()), 50);
    assert.equal(lod.levels.length, 2);

    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ color: 0xffcc00 }));
    assert.equal(sprite.isSprite, true);

    // Verify CLOD auto-promotion counter when triCount >= autoPromoteClodTris
    const renderer = new THREE.WebGPURenderer({ autoPromoteClodTris: 100 });
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const denseSphere = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshStandardMaterial());
    scene.add(denseSphere);
    renderer.render(scene, cam);
    assert.equal(globalThis.__GELATIN_BRIDGE_TELEMETRY__.clodMeshes, 1);

    mrt.dispose();
    renderer.dispose();
  });

  it('Lane B: exports named MathUtils, DataUtils, Bezier curves, Timer, ImageLoader, polyhedra, CapsuleGeometry & helpers', async () => {
    // Named math utility exports (both via main barrel & direct MathUtils module)
    approx(THREE.degToRad(180), Math.PI, 1e-6);
    approx(THREE.radToDeg(Math.PI), 180, 1e-6);
    approx(MathUtilsMod.degToRad(90), Math.PI / 2, 1e-6);
    assert.equal(THREE.clamp(5, 0, 3), 3);
    approx(THREE.lerp(10, 20, 0.25), 12.5);
    approx(THREE.inverseLerp(10, 20, 12.5), 0.25);
    assert.ok(THREE.damp(0, 10, 5, 0.1) > 0 && THREE.damp(0, 10, 5, 0.1) < 10);
    approx(THREE.smoothstep(0.5, 0, 1), 0.5);
    const r1 = THREE.seededRandom(42);
    const r2 = THREE.seededRandom(42);
    assert.equal(r1, r2);
    assert.ok(r1 >= 0 && r1 < 1);
    assert.ok(THREE.generateUUID().length > 16);

    // IEEE-754 half-float DataUtils roundtrip
    for (const v of [0, 1, -1, 0.5, 3.25, 1024]) {
      approx(THREE.DataUtils.fromHalfFloat(THREE.DataUtils.toHalfFloat(v)), v, 1e-2);
    }

    // Curves (2D & Vector3 tolerance matching tsl-textures pillar.js)
    const qb = new THREE.QuadraticBezierCurve(
      new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 2, 0), new THREE.Vector3(2, 0, 0),
    );
    const qMid = qb.getPoint(0.5);
    approx(qMid.x, 1.0); approx(qMid.y, 1.0);
    const cb = new THREE.CubicBezierCurve(
      new THREE.Vector2(0, 0), new THREE.Vector2(0, 2), new THREE.Vector2(2, 2), new THREE.Vector2(2, 0),
    );
    const cMid = cb.getPoint(0.5);
    approx(cMid.x, 1.0); approx(cMid.y, 1.5);

    // Timer
    const timer = new THREE.Timer();
    timer.reset();
    timer.update(timer._startTime + 100);
    assert.ok(timer.getDelta() >= 0);
    timer.setTimescale(2);
    assert.equal(timer.getTimescale(), 2);
    timer.dispose();

    // ImageLoader
    const imgLoader = new THREE.ImageLoader().setPath('/assets/');
    const img = await imgLoader.loadAsync('brick.png');
    assert.equal(img.src, '/assets/brick.png');

    // Polyhedra & CapsuleGeometry
    const oct = new THREE.OctahedronGeometry(2, 0);
    assert.equal(oct.attributes.position.count, 24);
    const dod = new THREE.DodecahedronGeometry(1, 0);
    assert.equal(dod.attributes.position.count, 108);
    const cap = new THREE.CapsuleGeometry(0.5, 2, 4, 8);
    assert.ok(cap.attributes.position.count > 0 && cap.index.count > 0);

    // Helpers & DirectionalLightShadow
    const dl = new THREE.DirectionalLight(0xffffff, 2);
    assert.equal(dl.shadow instanceof THREE.DirectionalLightShadow, true);
    assert.equal(dl.shadow.isDirectionalLightShadow, true);
    const b3h = new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3(-1, -2, -3), new THREE.Vector3(1, 2, 3)), 0x00ff00);
    b3h.updateMatrixWorld(true);
    approx(b3h.scale.x, 1); approx(b3h.scale.y, 2); approx(b3h.scale.z, 3);
    const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), 3, 0xff0000);
    assert.equal(arrow.children.length, 2);
    const axes = new THREE.AxesHelper(2);
    axes.setColors(0xff0000, 0x00ff00, 0x0000ff);
    assert.equal(axes.geometry.attributes.position.count, 6);
    b3h.dispose(); arrow.dispose(); axes.dispose();
  });

  it('Lane B: roundtrips GLTF/OBJ/PLY/STL/USDZ exporters & OBJ/MTL/STL/FBX/Font loaders cleanly', async () => {
    const scene = new THREE.Scene();
    const box = new THREE.Mesh(
      new THREE.BoxGeometry(2, 2, 2),
      new THREE.MeshStandardMaterial({ name: 'crate', color: 0xcc6633, roughness: 0.4, metalness: 0.1 }),
    );
    box.name = 'CrateMesh';
    box.position.set(1, 2, 3);
    scene.add(box);

    // 1. GLTFExporter (binary GLB -> GLTFLoader roundtrip + JSON glTF)
    const gltfExp = new GLTFExporter();
    const glbBuf = await gltfExp.parseAsync(scene, { binary: true });
    assert.ok(glbBuf instanceof ArrayBuffer && glbBuf.byteLength > 100);
    const parsedGltf = await new GLTFLoader().parseAsync(glbBuf, '');
    assert.ok(parsedGltf.scene.children.length >= 1);
    const gltfJson = await gltfExp.parseAsync(scene, { binary: false });
    assert.equal(gltfJson.asset.version, '2.0');
    assert.ok(gltfJson.buffers[0].uri.startsWith('data:application/octet-stream;base64,'));

    // 2. OBJExporter -> OBJLoader + MTLLoader roundtrip
    const objStr = new OBJExporter().parse(scene);
    assert.ok(objStr.includes('o CrateMesh') && objStr.includes('usemtl crate'));
    const mtl = new MTLLoader().parse('newmtl crate\nKd 0.8 0.4 0.2\nNs 32\nd 0.9\n');
    mtl.preload();
    const objLoader = new OBJLoader().setMaterials(mtl);
    const parsedObj = objLoader.parse(objStr);
    assert.equal(parsedObj.children.length, 1);
    assert.equal(parsedObj.children[0].geometry.attributes.position.count, 36);
    assert.equal(parsedObj.children[0].material.name, 'crate');
    assert.equal(parsedObj.children[0].material.transparent, true);

    // 3. PLYExporter (ASCII & Binary little-endian)
    const plyExp = new PLYExporter();
    const plyAscii = plyExp.parse(scene, null, { binary: false });
    assert.ok(typeof plyAscii === 'string' && plyAscii.startsWith('ply\nformat ascii 1.0'));
    const plyBin = plyExp.parse(scene, null, { binary: true, littleEndian: true });
    assert.ok(plyBin instanceof ArrayBuffer && plyBin.byteLength > 100);

    // 4. STLExporter (ASCII & Binary DataView) -> STLLoader roundtrip
    const stlExp = new STLExporter();
    const stlBinView = stlExp.parse(scene, { binary: true });
    assert.ok(stlBinView instanceof DataView);
    const stlGeom = new STLLoader().parse(stlBinView.buffer);
    assert.equal(stlGeom.attributes.position.count, 36);
    const stlAscii = stlExp.parse(scene, { binary: false });
    assert.ok(stlAscii.includes('solid exported'));
    const stlAsciiGeom = new STLLoader().parse(stlAscii);
    assert.equal(stlAsciiGeom.attributes.position.count, 36);

    // 5. USDZExporter (64-byte-aligned uncompressed ZIP containing valid USDA)
    const usdzBytes = await new USDZExporter().parseAsync(scene);
    assert.ok(usdzBytes instanceof Uint8Array && usdzBytes.byteLength > 100);
    assert.equal(usdzBytes[0], 0x50); assert.equal(usdzBytes[1], 0x4b);
    const usdzText = new TextDecoder().decode(usdzBytes);
    assert.ok(usdzText.includes('#usda 1.0') && usdzText.includes('def Mesh "CrateMesh"'));

    // 6. FBXLoader (ASCII FBX mesh parse)
    const asciiFbx = `; FBX 7.4.0 project file\nObjects: {\nGeometry: 1, "Geometry::Tri", "Mesh" {\nVertices: *9 { a: 0,0,0, 1,0,0, 0,1,0 }\nPolygonVertexIndex: *3 { a: 0,1,-3 }\n}\n}`;
    const fbxGroup = new FBXLoader().parse(asciiFbx);
    assert.equal(fbxGroup.children.length, 1);
    assert.equal(fbxGroup.children[0].geometry.attributes.position.count, 3);

    // 7. FontLoader + TextGeometry
    const miniFontJson = {
      resolution: 1000,
      boundingBox: { yMin: 0, yMax: 1000 },
      underlineThickness: 50,
      glyphs: {
        A: { ha: 600, o: 'm 0 0 l 600 0 l 300 1000 l 0 0' },
        B: { ha: 600, o: 'm 0 0 l 500 0 l 500 800 l 0 800 l 0 0' },
      },
    };
    const font = new FontLoader().parse(miniFontJson);
    const textGeom = new TextGeometry('AB', { font, size: 1, depth: 0.2 });
    assert.ok(textGeom.attributes.position.count > 0);
    textGeom.computeBoundingBox();
    assert.ok(textGeom.boundingBox.max.x > 0.8);
  });

  it('Lane B: verifies SMAAPass, TransformControls, toCreasedNormals, SkeletonUtils, SimplexNoise, MeshletDrawingPipeline & resolver', () => {
    // SMAAPass native routing in EffectComposer
    const renderer = new THREE.WebGLRenderer();
    const composer = new EffectComposer(renderer);
    const smaa = new SMAAPass(640, 360);
    composer.addPass(smaa);
    smaa.render(renderer);
    assert.equal(renderer._nativePostFx.smaa, true);
    assert.equal(renderer._nativePostFx.taa, false);

    // TransformControls
    const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const tc = new TransformControls(cam, null);
    const target = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
    tc.attach(target);
    assert.equal(tc.visible, true);
    assert.equal(tc.getHelper(), tc);
    tc.setMode('rotate');
    assert.equal(tc.getMode(), 'rotate');
    tc.detach();
    assert.equal(tc.visible, false);
    tc.dispose();

    // toCreasedNormals keeps 90° cube corners sharp (all face normals axis-aligned)
    const creased = toCreasedNormals(new THREE.BoxGeometry(1, 1, 1), Math.PI / 3);
    const nAttr = creased.attributes.normal;
    assert.equal(nAttr.count, 36);
    for (let i = 0; i < nAttr.count; i++) {
      const m = Math.max(Math.abs(nAttr.getX(i)), Math.abs(nAttr.getY(i)), Math.abs(nAttr.getZ(i)));
      approx(m, 1.0, 1e-4);
    }

    // SkeletonUtils.clone rebinds SkinnedMesh to cloned Bones
    const root = new THREE.Group();
    const b0 = new THREE.Bone(); b0.name = 'hips';
    const b1 = new THREE.Bone(); b1.name = 'spine'; b1.position.set(0, 1, 0);
    b0.add(b1);
    const skinned = new THREE.SkinnedMesh(new THREE.BoxGeometry(1, 2, 1), new THREE.MeshStandardMaterial());
    root.add(b0);
    root.add(skinned);
    root.updateMatrixWorld(true);
    skinned.bind(new THREE.Skeleton([b0, b1]));
    const cloned = SkeletonUtils.clone(root);
    const clonedMesh = cloned.children.find((c) => c.isSkinnedMesh);
    assert.ok(clonedMesh && clonedMesh !== skinned);
    assert.notEqual(clonedMesh.skeleton.bones[0], b0);
    assert.equal(clonedMesh.skeleton.bones[0].name, 'hips');

    // SimplexNoise 2D/3D/4D
    const simplex = new SimplexNoise();
    const n2 = simplex.noise(0.5, 1.25);
    const n3 = simplex.noise3d(0.5, 1.25, -0.75);
    const n4 = simplex.noise4d(0.5, 1.25, -0.75, 0.2);
    assert.ok(Number.isFinite(n2) && Math.abs(n2) <= 1.1);
    assert.ok(Number.isFinite(n3) && Math.abs(n3) <= 1.1);
    assert.ok(Number.isFinite(n4) && Math.abs(n4) <= 1.1);

    // MeshletDrawingPipeline -> real @gelatin/engine/meshlet CLOD hierarchy build
    const meshletPipe = new MeshletDrawingPipeline({ lodThreshold: 1, shadowLodThreshold: 1 });
    const mScene = new THREE.Scene();
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshStandardMaterial());
    mScene.add(sphere);
    const prep = meshletPipe.prepareScene(mScene, cam);
    assert.equal(prep.assets.length, 1);
    assert.equal(prep.instances.length, 1);
    assert.ok(meshletPipe.info.clusters > 0 && meshletPipe.info.triangles > 0);
    meshletPipe.dispose();

    // Resolver checks for MathUtils & libs/*
    assert.ok(resolveThreeSpecifier('three/src/math/MathUtils.js').endsWith('math.mjs'));
    assert.ok(resolveThreeSpecifier('three/addons/libs/fflate.module.js').endsWith('fflate.module.mjs'));
    assert.ok(resolveThreeSpecifier('three/addons/exporters/GLTFExporter.js').endsWith('GLTFExporter.mjs'));
    assert.ok(resolveThreeSpecifier('three/addons/pipelines/MeshletDrawingPipeline.js').endsWith('MeshletDrawingPipeline.mjs'));
    assert.equal(typeof Addons.GLTFExporter, 'function');
    assert.equal(typeof Addons.MeshletDrawingPipeline, 'function');
    assert.equal(typeof Addons.SMAAPass, 'function');
    assert.equal(typeof Addons.TransformControls, 'function');
    assert.equal(typeof Addons.TextGeometry, 'function');
    assert.equal(typeof Addons.SimplexNoise, 'function');
    assert.equal(typeof Addons.toCreasedNormals, 'function');
    assert.equal(typeof Addons.SkeletonUtils.clone, 'function');

    // Track 2 / ez-tree regression checks: non-enumerable isVector3, Loader, PropertyBinding, Quaternion.rotateTowards
    assert.deepEqual(Object.values(new THREE.Vector3(1, 2, 3)), [1, 2, 3]);
    assert.equal(new THREE.Vector3(1, 2, 3).isVector3, true);
    assert.equal(typeof THREE.Loader, 'function');
    assert.equal(typeof THREE.PropertyBinding, 'function');
    const qa = new THREE.Quaternion();
    const qb = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
    qa.rotateTowards(qb, Math.PI / 4);
    approx(qa.angleTo(qb), Math.PI / 4, 1e-4);

    // Wave 15A-1: ShadowMaterial shadow_vert declares objectNormal via beginnormal_vertex before shadowmap_vertex
    // and shadowmap_vertex guards zero-length normals safely when USE_SHADOW_NORMAL_BIAS is active.
    assert.ok(THREE.ShaderChunk.shadow_vert.includes('#include <beginnormal_vertex>'));
    assert.ok(THREE.ShaderChunk.shadow_vert.includes('#include <defaultnormal_vertex>'));
    assert.ok(
      THREE.ShaderChunk.shadow_vert.indexOf('#include <beginnormal_vertex>')
        < THREE.ShaderChunk.shadow_vert.indexOf('#include <shadowmap_vertex>'),
    );
    assert.match(THREE.ShaderChunk.shadowmap_vertex, /g4ShNrmLen\s*>\s*1e-6/);

    renderer.dispose();
  });

  it('Wave 15A-2: orphan-free Scene.updateMatrixWorld, Material.copy userData/flags, InstancedMesh.clone, Box3.distanceToPoint, OrbitControls zero-warning, info.render.drawCalls & vite fs.allow', async () => {
    // 1. Material.copy() / clone() preserves userData (mutation-isolated) + polygonOffset + blend + colorWrite + alphaToCoverage + fog
    const srcMat = new THREE.MeshStandardMaterial({
      color: 0xced3cf,
      roughness: 0.29,
      metalness: 0.76,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -2,
      colorWrite: false,
      fog: false,
    });
    srcMat.alphaToCoverage = true;
    srcMat.userData = { finish: 'paint', organic: true, sway: true, atlasEmissive: true };
    const clonedMat = srcMat.clone();
    assert.deepEqual(clonedMat.userData, { finish: 'paint', organic: true, sway: true, atlasEmissive: true });
    clonedMat.userData.finish = 'mutated';
    assert.equal(srcMat.userData.finish, 'paint', 'Material.copy must not alias userData');
    assert.equal(clonedMat.polygonOffset, true);
    assert.equal(clonedMat.polygonOffsetFactor, -1);
    assert.equal(clonedMat.polygonOffsetUnits, -2);
    assert.equal(clonedMat.colorWrite, false);
    assert.equal(clonedMat.alphaToCoverage, true);
    assert.equal(clonedMat.fog, false);

    // 2. InstancedMesh.clone(false) preserves count, instanceMatrix, instanceColor, boundingBox & boundingSphere
    const studGeom = new THREE.CylinderGeometry(0.01, 0.013, 0.005, 8);
    const origInst = new THREE.InstancedMesh(studGeom, srcMat, 5);
    origInst.count = 3;
    const m = new THREE.Matrix4();
    origInst.setMatrixAt(0, m.makeTranslation(1, 0, 2));
    origInst.setMatrixAt(1, m.makeTranslation(3, 0, 4));
    origInst.setMatrixAt(2, m.makeTranslation(5, 0, 6));
    origInst.setColorAt(1, new THREE.Color(0.2, 0.4, 0.6));
    origInst.computeBoundingBox();
    origInst.computeBoundingSphere();
    const clonedInst = origInst.clone(false);
    assert.equal(clonedInst.count, 3);
    assert.equal(clonedInst.instanceMatrix.array[12], 1);
    assert.equal(clonedInst.instanceMatrix.array[16 + 12], 3);
    assert.equal(clonedInst.instanceMatrix.array[32 + 12], 5);
    assert.ok(clonedInst.instanceColor && Math.abs(clonedInst.instanceColor.array[4] - 0.4) < 1e-5);
    assert.ok(clonedInst.boundingBox && !clonedInst.boundingBox.isEmpty());
    // Box3.clampPoint & distanceToPoint (used by tokyo-platform visibility.ts tactile stud LOD!)
    const box = new THREE.Box3(new THREE.Vector3(0, 0, 0), new THREE.Vector3(2, 2, 2));
    approx(box.distanceToPoint(new THREE.Vector3(1, 1, 1)), 0);
    approx(box.distanceToPoint(new THREE.Vector3(5, 1, 1)), 3);
    const clamped = box.clampPoint(new THREE.Vector3(-4, 1, 9), new THREE.Vector3());
    approx(clamped.x, 0); approx(clamped.y, 1); approx(clamped.z, 2);

    // 3. Orphan-free Scene.updateMatrixWorld: 20,000 orphaned temporary Object3Ds must NOT slow down a 40-node live Scene!
    await THREE.loadXformWasm();
    const orphanRoot = new THREE.Group();
    for (let i = 0; i < 20000; i++) {
      const tmp = new THREE.Mesh(studGeom, srcMat);
      tmp.position.set(i * 0.01, 0, 0);
      orphanRoot.add(tmp);
    }
    const liveScene = new THREE.Scene();
    const movingGroup = new THREE.Group();
    const movingChild = new THREE.Mesh(studGeom, srcMat);
    movingChild.matrixAutoUpdate = false;
    movingGroup.add(movingChild);
    liveScene.add(movingGroup);
    for (let i = 0; i < 40; i++) {
      const s = new THREE.Mesh(studGeom, srcMat);
      s.matrixAutoUpdate = false;
      liveScene.add(s);
    }
    liveScene.updateMatrixWorld(true);
    const t0 = performance.now();
    for (let f = 0; f < 100; f++) {
      movingGroup.position.set(-5.99, 0, f * 0.25);
      liveScene.updateMatrixWorld();
    }
    const elapsedMs = performance.now() - t0;
    const maxOrphanMs = process.env.CI ? 150 : 30;
    assert.ok(elapsedMs < maxOrphanMs, `100 frames of 40-node Scene.updateMatrixWorld with 20k orphans took ${elapsedMs.toFixed(2)} ms (expected < ${maxOrphanMs} ms!)`);
    approx(movingChild.matrixWorld.elements[12], -5.99, 1e-4);
    approx(movingChild.matrixWorld.elements[14], 99 * 0.25, 1e-4);
    orphanRoot.clear();

    // 4. OrbitControls with default [0,0,0] camera & target emits zero coincident-eye warnings
    const warns = [];
    const origWarn = console.warn;
    console.warn = (...a) => { warns.push(a.join(' ')); };
    try {
      const zeroCam = new THREE.PerspectiveCamera(60, 1, 0.1, 100);
      const ctrl = new OrbitControls(zeroCam);
      ctrl.update();
      ctrl.dispose();
    } finally {
      console.warn = origWarn;
    }
    assert.equal(warns.filter((w) => /same place/i.test(w)).length, 0, `Unexpected coincident eye/target warning: ${warns.join(' | ')}`);

    // 5. WebGPURenderer info.render.drawCalls & triangles update on QuadMesh passes and reset()
    const r = new WEBGPU.WebGPURenderer({ trackTimestamp: true });
    r.info.autoReset = false;
    r.info.reset();
    const q = new WEBGPU.QuadMesh(new WEBGPU.NodeMaterial());
    q.render(r);
    q.render(r);
    assert.equal(r.info.render.drawCalls, 2);
    assert.equal(r.info.render.calls, 2);
    assert.equal(r.info.render.triangles, 2);
    r.info.reset();
    assert.equal(r.info.render.drawCalls, 0);
    r.dispose();

    // 6. vite-plugin server.fs.allow includes sibling bridge & Gelatin dirs for dev-mode WASM loading
    const vp = gelatinThreeBridgePlugin({ strictNoStockThree: true });
    const cfg = vp.config({ root: 'C:/tmp/fake-app' });
    assert.ok(Array.isArray(cfg.server?.fs?.allow) && cfg.server.fs.allow.length >= 3);
    assert.ok(cfg.server.fs.allow.some((p) => p.replaceAll('\\', '/').endsWith('gelatin-three-bridge')));
    assert.ok(cfg.server.fs.allow.some((p) => p.replaceAll('\\', '/').endsWith('Gelatin')));
  });
});
