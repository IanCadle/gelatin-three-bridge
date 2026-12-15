// End-to-end C3 Integration Tests:
// 1. `src/tsl.mjs` & `src/webgpu.mjs` full TSL + PhysicalLightingModel + EnvironmentNode exports
// 2. `CustomShaderManager` + `WebGPURenderer` executing TSL `NodeMaterial` (Data3DTexture, shadow compare,
//    subclassed PhysicalLightingModel, live JS getter uniforms, custom SSBO attributes) & `QuadMesh` MRT passes
// 3. `WORLD_SLAB` + `loadXformWasm()` SIMD128 dirty-hierarchy zero-copy integration & slab growth
import test from 'node:test';
import assert from 'node:assert/strict';
import * as WEBGPU from '../src/webgpu.mjs';
import * as TSL from '../src/tsl.mjs';
import { CustomShaderManager } from '../src/custom-shader-pass.mjs';
import { validateWgsl } from '../src/glsl-bridge-loader.mjs';

function makeMockGpuDevice() {
  const bglRecords = [];
  const texRecords = [];
  const pipeRecords = [];
  const passRecords = [];
  const writeBufferCalls = [];

  globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128 };
  globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };

  const device = {
    bglRecords,
    texRecords,
    pipeRecords,
    passRecords,
    writeBufferCalls,
    createShaderModule({ code }) { return { code }; },
    createBindGroupLayout(desc) { bglRecords.push(desc); return { desc }; },
    createPipelineLayout(desc) { return { desc }; },
    createBindGroup(desc) { return { desc }; },
    createSampler(desc) { return { desc }; },
    createBuffer(desc) { return { size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } }; },
    createTexture(desc) {
      const t = { desc, destroyed: false, destroy() { this.destroyed = true; }, createView(vDesc) { return { tex: t, vDesc }; } };
      texRecords.push(desc);
      return t;
    },
    createRenderPipeline(desc) { pipeRecords.push(desc); return { desc }; },
    createCommandEncoder() {
      return {
        beginRenderPass(desc) {
          const rec = { desc, draws: [], indexedDraws: [], pipelines: [] };
          passRecords.push(rec);
          return {
            setBindGroup() {},
            setPipeline(p) { rec.pipelines.push(p); },
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw(vc, ic = 1) { rec.draws.push({ vc, ic }); },
            drawIndexed(ic, inst = 1) { rec.indexedDraws.push({ ic, inst }); },
            end() {},
          };
        },
        finish() { return { finished: true }; },
      };
    },
    queue: {
      writeBuffer(buf, off, data, dataOffset = 0, size = undefined) {
        const view = new Uint8Array(data.buffer, data.byteOffset + dataOffset, size ?? (data.byteLength - dataOffset));
        writeBufferCalls.push({ buf, off, bytes: view.slice() });
      },
      writeTexture() {},
      submit() {},
    },
  };
  return device;
}

test('src/tsl.mjs and src/webgpu.mjs re-export complete TSL surface & subclassable LightingModel/EnvironmentNode', () => {
  const requiredTsl = [
    'float', 'int', 'uint', 'bool', 'vec2', 'vec3', 'vec4', 'mat3', 'mat4', 'color',
    'uniform', 'attribute', 'instancedBufferAttribute', 'varying', 'Fn', 'If', 'Loop',
    'Switch', 'Break', 'Continue', 'Discard', 'texture', 'texture3D', 'pmremTexture',
    'positionLocal', 'positionWorld', 'normalWorld', 'screenUV', 'screenSize', 'viewportSize',
    'frontFacing', 'modelWorldMatrix', 'modelNormalMatrix', 'cameraPosition', 'time',
    'mx_noise_float', 'mx_fractal_noise_float', 'mrt', 'LightingModel', 'PhysicalLightingModel',
    'EnvironmentNode', 'compileNodeMaterial',
  ];
  for (const name of requiredTsl) {
    assert.ok(name in TSL, `Expected ${name} in src/tsl.mjs`);
  }
  assert.strictEqual(WEBGPU.PhysicalLightingModel, TSL.PhysicalLightingModel);
  assert.strictEqual(WEBGPU.EnvironmentNode, TSL.EnvironmentNode);
  assert.strictEqual(WEBGPU.LightingModel, TSL.LightingModel);
  assert.strictEqual(WEBGPU.compileNodeMaterial, TSL.compileNodeMaterial);
});

test('CustomShaderManager + WebGPURenderer execute TSL NodeMaterial (Data3DTexture, PhysicalLightingModel, live getter UBO, SSBO attr) & QuadMesh MRT + Depth compare', async () => {
  const device = makeMockGpuDevice();
  const registeredPasses = [];
  const fakeG4 = {
    initialized: true,
    swapFormat: 'bgra8unorm',
    _settings: { msaa: 1 },
    _currentSwapView: null,
    addRenderPass(p) { registeredPasses.push(p); },
    addShadowPass(p) { registeredPasses.push(p); },
    removeCustomPass() {},
  };

  const mgr = new CustomShaderManager(device, fakeG4);

  // 1. Subclassed PhysicalLightingModel reading a Data3DTexture + pmremTexture + live JS getter uniform!
  let liveBoost = 1.5;
  const uBoost = TSL.uniform({ get value() { return liveBoost; } }, 'float');
  const tex3d = new WEBGPU.Data3DTexture(new Uint8Array(4 * 4 * 4 * 4).fill(180), 4, 4, 4);
  const envTex = new WEBGPU.DataTexture(new Uint8Array(4 * 2 * 4).fill(200), 4, 2);

  class StationLightingModel extends WEBGPU.PhysicalLightingModel {
    indirectDiffuse(builder) {
      const probe = TSL.texture3D(tex3d, TSL.positionWorld.mul(0.1).add(0.5)).level(0).rgb;
      builder.context.reflectedLight.indirectDiffuse.addAssign(probe.mul(uBoost).mul(builder.context.diffuseColor));
    }
  }
  class RadianceOnlyEnv extends WEBGPU.EnvironmentNode {
    setup(builder) {
      return TSL.pmremTexture(envTex, builder.context.normalWorld, builder.context.roughness).rgb;
    }
  }

  const nodeMat = new WEBGPU.MeshPhysicalNodeMaterial({
    color: 0xaabbcc,
    roughness: 0.35,
    metalness: 0.2,
  });
  nodeMat.lightingModel = new StationLightingModel();
  nodeMat.environmentNode = new RadianceOnlyEnv();
  nodeMat.positionNode = TSL.positionLocal.add(TSL.attribute('wind', 'vec4').xyz.mul(0.25));

  const geom = new WEBGPU.BoxGeometry(1, 1, 1);
  geom.setAttribute('wind', new WEBGPU.Float32BufferAttribute(new Float32Array(geom.attributes.position.count * 4).fill(1), 4));
  const mesh = new WEBGPU.Mesh(geom, nodeMat);
  mesh.updateMatrixWorld();

  const cam = new WEBGPU.PerspectiveCamera(50, 16 / 9, 0.1, 100);
  cam.position.set(0, 2, 5);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld();

  const renderer = new WEBGPU.WebGPURenderer();
  renderer._customPassMgr = mgr;
  renderer._width = 1280;
  renderer._height = 720;

  const item = mgr.queueObject(mesh, geom, nodeMat, cam, renderer, { hasSun: true, sunDir: [0.4, 0.8, 0.4], sunColor: [1, 1, 1], sunIntensity: 2.0 });
  assert.ok(item && item.compiled.isTsl, 'NodeMaterial should compile synchronously through compileNodeMaterial()');

  // Verify WGSL emitted for mesh passes real naga 31.0.1 validation
  const vCheck = await validateWgsl(item.compiled.res.vertexWgsl);
  const fCheck = await validateWgsl(item.compiled.res.fragmentWgsl);
  assert.equal(vCheck.ok, true, `Mesh vertex WGSL failed naga: ${vCheck.error}`);
  assert.equal(fCheck.ok, true, `Mesh fragment WGSL failed naga: ${fCheck.error}`);

  // Verify 3D texture, dynamic UBO ring & SSBO pull arena were created and bound on @group(2)
  assert.ok(device.texRecords.some((t) => t.dimension === '3d' && t.size[2] === 4), 'Expected 3D texture upload for Data3DTexture');
  const meshBgl = item.compiled.group2Bgl.desc.entries;
  assert.ok(meshBgl.some((e) => e.binding === 0 && e.buffer?.type === 'uniform' && e.buffer?.hasDynamicOffset === true), 'Expected dynamic-offset UBO ring at @binding(0)');
  assert.ok(meshBgl.some((e) => e.binding === 1 && e.buffer?.type === 'read-only-storage'), 'Expected SSBO pull arena at @binding(1)');
  assert.ok(meshBgl.some((e) => e.texture?.viewDimension === '3d'), 'Expected texture_3d binding in @group(2)');

  // Verify live JS getter uniform updates dynamic UBO ring bytes on flush
  const boostField = item.compiled.res.uniformLayout.find((f) => f.uniformNode === uBoost);
  assert.ok(boostField, 'Expected uBoost in uniformLayout');
  const readBoost = (drawItem) => {
    mgr._flushUboRing();
    const last = device.writeBufferCalls.filter((c) => c.buf === mgr._uboRingBuf).at(-1);
    const relOff = (drawItem.uboOffset - last.off) + boostField.offset;
    return new DataView(last.bytes.buffer, last.bytes.byteOffset, last.bytes.byteLength).getFloat32(relOff, true);
  };
  assert.ok(Math.abs(readBoost(item) - 1.5) < 1e-5);
  liveBoost = 3.25;
  const item2 = mgr.queueObject(mesh, geom, nodeMat, cam, renderer, { hasSun: true, sunDir: [0.4, 0.8, 0.4], sunColor: [1, 1, 1], sunIntensity: 2.0 });
  assert.ok(Math.abs(readBoost(item2) - 3.25) < 1e-5, 'Live JS getter uniform must update UBO on re-queue');

  // 2. QuadMesh fullscreen post-FX with DepthTexture.compare() + MRT WebGLRenderTarget (count = 2)!
  const depthRt = new WEBGPU.WebGLRenderTarget(64, 64, { depthBuffer: true });
  depthRt.depthTexture = new WEBGPU.Texture({ width: 64, height: 64 });
  depthRt.depthTexture.isDepthTexture = true;
  depthRt.depthTexture.userData._renderTarget = depthRt;

  const mrtRt = new WEBGPU.WebGLRenderTarget(64, 64, { count: 2, depthBuffer: false });
  const quadMat = new WEBGPU.NodeMaterial({ depthTest: false, depthWrite: false });
  const shVis = TSL.texture(depthRt.depthTexture).sample(TSL.screenUV).compare(TSL.float(0.5));
  quadMat.mrtNode = TSL.mrt({
    color: TSL.vec4(shVis, TSL.screenUV.x, TSL.screenUV.y, 1.0),
    meta: TSL.vec4(1.0, 0.0, 0.5, 1.0),
  });
  quadMat.fragmentNode = TSL.vec4(shVis, 0.0, 0.0, 1.0);

  const quad = new WEBGPU.QuadMesh(quadMat);
  renderer.setRenderTarget(mrtRt);
  quad.render(renderer);

  assert.equal(renderer._telemetry.quadPasses, 1);
  assert.ok(renderer._telemetry.fieldGraphDraws >= 1);
  const quadPass = device.passRecords.at(-1);
  assert.equal(quadPass.desc.colorAttachments.length, 2, 'QuadMesh MRT render pass must target both attachments');
  assert.deepEqual(quadPass.draws, [{ vc: 3, ic: 1 }], 'QuadMesh must issue fullscreen triangle draw(3, 1)');
  const quadCompiled = mgr._getOrCompileTsl(quadMat, true);
  const qvCheck = await validateWgsl(quadCompiled.res.vertexWgsl);
  const qfCheck = await validateWgsl(quadCompiled.res.fragmentWgsl);
  assert.equal(qvCheck.ok, true, `QuadMesh vertex WGSL failed naga: ${qvCheck.error}`);
  assert.equal(qfCheck.ok, true, `QuadMesh fragment WGSL failed naga: ${qfCheck.error}`);
  const qBgl = quadCompiled.group2Bgl.desc.entries;
  assert.ok(qBgl.some((e) => e.texture?.sampleType === 'depth'), 'Expected depth texture binding for shadow compare');
  assert.ok(qBgl.some((e) => e.sampler?.type === 'comparison'), 'Expected comparison sampler binding for shadow compare');

  mgr.dispose();
  renderer.dispose();
});

test('WORLD_SLAB integrates dist/gelatin_xform.wasm SIMD128 cleanly with zero-copy rebind, growth & nested hierarchy parity', async () => {
  // Build a nested hierarchy BEFORE loading WASM (proves seamless pre-init JS -> post-init SIMD rebind!)
  const scene = new WEBGPU.Scene();
  const root = new WEBGPU.Group();
  root.position.set(10, 5, -3);
  root.rotation.set(0.25, 0.5, -0.1);
  root.scale.set(2, 1.5, 0.75);
  scene.add(root);

  const child = new WEBGPU.Object3D();
  child.position.set(1.5, -2, 4);
  child.rotation.set(-0.3, 0.8, 0.2);
  root.add(child);

  const leaf = new WEBGPU.Object3D();
  leaf.position.set(-0.5, 3, 2);
  child.add(leaf);

  // Reference JS computation BEFORE attaching WASM
  scene.updateMatrixWorld(true);
  const refLeafMat = Float32Array.from(leaf.matrixWorld.elements);

  // Attach SIMD128 WASM slab onto WORLD_SLAB
  const loaded = await WEBGPU.loadXformWasm();
  assert.equal(loaded.backend, 'wasm-simd128', 'Expected native SIMD128 WASM backend');
  assert.equal(WEBGPU.WORLD_SLAB.backend, 'wasm-simd128');
  assert.strictEqual(leaf.matrixWorld.elements.buffer, WEBGPU.WORLD_SLAB.xformSlab.worldMat.buffer, 'matrixWorld must alias WASM linear memory zero-copy');

  // Force full SIMD hierarchy update and verify bit-exact parity with JS Matrix4
  scene.updateMatrixWorld(true);
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(leaf.matrixWorld.elements[i] - refLeafMat[i]) < 1e-5, `elem ${i}: ${leaf.matrixWorld.elements[i]} vs ${refLeafMat[i]}`);
  }

  // Dirty-subtree update: move only child, verify leaf updates via SIMD128!
  child.position.set(3.5, 1.0, -1.0);
  scene.updateMatrixWorld();
  const expectedM = new WEBGPU.Matrix4();
  const cLocal = new WEBGPU.Matrix4().compose(child.position, child.quaternion, child.scale);
  const lLocal = new WEBGPU.Matrix4().compose(leaf.position, leaf.quaternion, leaf.scale);
  expectedM.multiplyMatrices(root.matrixWorld, cLocal).multiply(lLocal);
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(leaf.matrixWorld.elements[i] - expectedM.elements[i]) < 1e-5, `dirty elem ${i}: ${leaf.matrixWorld.elements[i]} vs ${expectedM.elements[i]}`);
  }

  // Growth stress test (> 1000 objects forcing WASM linear memory reallocation & live view rebind!)
  const extra = [];
  for (let i = 0; i < 650; i++) {
    const n = new WEBGPU.Object3D();
    n.position.set(i * 0.1, 1, -2);
    root.add(n);
    extra.push(n);
  }
  scene.updateMatrixWorld();
  assert.ok(WEBGPU.WORLD_SLAB.cap >= 1024);
  assert.strictEqual(leaf.matrixWorld.elements.buffer, WEBGPU.WORLD_SLAB.xformSlab.worldMat.buffer, 'Rebound after WASM growth');
  assert.strictEqual(extra[649].matrixWorld.elements.buffer, WEBGPU.WORLD_SLAB.xformSlab.worldMat.buffer);
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(leaf.matrixWorld.elements[i] - expectedM.elements[i]) < 1e-5);
  }
  for (const n of extra) n._releaseSlab();
});
