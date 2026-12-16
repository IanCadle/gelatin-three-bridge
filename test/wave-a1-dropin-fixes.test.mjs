// Wave A1 Track A-Bridge — Permanent Drop-In Regression Tests
// 100% CPU-ONLY (zero GPU / zero Chrome launches):
//  1. Vector2/Vector3/Vector4 .round() / .floor() / .ceil() / .roundToZero() (Path Trace root fix)
//  2. Live Rust Naga 31.0.1 validation of USE_SKINNING + jointMatrix + treePose + sRGBTransferOETF
//  3. Skeleton.computeBoneTexture() & SkinnedMesh bone palette wiring
//  4. Sprite & Sheet sync readRenderTargetPixels WebGPU blit WGSL (Naga validated) + flush & MRT attachment selection
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { Vector2, Vector3, Vector4 } from '../src/math.mjs';
import { ShaderChunk, ShaderLib } from '../src/shader-chunks.mjs';
import { Bone, InstancedMesh, LineSegments, Mesh, Points, Skeleton, SkinnedMesh } from '../src/scene-graph.mjs';
import { BufferGeometry, Float32BufferAttribute } from '../src/geometry.mjs';
import {
  LineBasicMaterial, MeshBasicMaterial, MeshStandardMaterial, PointsMaterial, isFastPathMaterial,
} from '../src/materials.mjs';
import { WebGLRenderTarget } from '../src/renderer.mjs';
import { CustomShaderManager, SYNC_READBACK_BLIT_WGSL } from '../src/custom-shader-pass.mjs';
import {
  compileGlslToWgsl,
  injectMissingColorSpaceHelpers,
  specializeSamplerParamFunctions,
  validateWgsl,
} from '../src/glsl-bridge-loader.mjs';
import { SRGBColorSpace } from '../src/constants.mjs';

describe('Wave A1 — Drop-in Math, Skinning (Naga 31.0.1) & Sync RT Readback Fixes', () => {
  it('1. Vector2, Vector3, Vector4 support round(), floor(), ceil(), and roundToZero() returning this (Path Trace root fix)', () => {
    // Exact ProcThreeTree editor/trace/renderer.js:87-97 pattern:
    const canvasSize = new Vector2(1280, 720);
    const size = new Vector2()
      .copy(canvasSize)
      .multiplyScalar(0.3333)
      .round()
      .max(new Vector2(1, 1));
    assert.equal(size.x, 427);
    assert.equal(size.y, 240);

    const v2 = new Vector2(1.7, -1.7);
    assert.equal(v2.floor(), v2);
    assert.deepEqual([v2.x, v2.y], [1, -2]);
    v2.set(1.2, -1.2).ceil();
    assert.deepEqual([v2.x, v2.y], [2, -1]);
    v2.set(1.8, -1.8).roundToZero();
    assert.deepEqual([v2.x, v2.y], [1, -1]);

    const v3 = new Vector3(1.6, -1.6, 2.4);
    assert.equal(v3.round(), v3);
    assert.deepEqual([v3.x, v3.y, v3.z], [2, -2, 2]);
    v3.set(2.9, -2.9, -0.5).roundToZero();
    assert.deepEqual([v3.x, v3.y, v3.z], [2, -2, -0]);

    const v4 = new Vector4(1.4, -1.6, 2.5, -2.5);
    assert.equal(v4.round(), v4);
    assert.deepEqual([v4.x, v4.y, v4.z, v4.w], [1, -2, 3, -2]);
    v4.set(1.9, -1.9, 0.2, -0.2).floor();
    assert.deepEqual([v4.x, v4.y, v4.z, v4.w], [1, -2, 0, -1]);
    v4.set(1.1, -1.1, 0.2, -0.2).ceil();
    assert.deepEqual([v4.x, v4.y, v4.z, v4.w], [2, -1, 1, -0]);
    v4.set(1.9, -1.9, 0.9, -0.9).roundToZero();
    assert.deepEqual([v4.x, v4.y, v4.z, v4.w], [1, -1, 0, -0]);
  });

  it('2. Live Rust Naga 31.0.1 validates USE_SKINNING and ProcThreeTree jointMatrix shaders across all 5 material types', async () => {
    for (const key of ['standard', 'physical', 'lambert', 'basic', 'depth']) {
      // A. Standard Three.js SkinnedMesh (`USE_SKINNING` + `boneTexture` + `getBoneMatrix`)
      const stdRes = await compileGlslToWgsl({
        vertexGlsl: ShaderLib[key].vertexShader,
        fragmentGlsl: ShaderLib[key].fragmentShader,
        glslVersion: '100',
        defines: { USE_SKINNING: 1 },
        chunks: { ...ShaderChunk },
        customAttributes: [
          { name: 'skinIndex', glslType: 'vec4' },
          { name: 'skinWeight', glslType: 'vec4' },
        ],
        nonFilteringTextures: ['boneTexture'],
      });
      assert.equal(stdRes.ok, true, `USE_SKINNING failed for ${key}: ${stdRes.error}`);
      assert.equal((await validateWgsl(stdRes.vertexWgsl)).ok, true, `USE_SKINNING vertex WGSL invalid for ${key}`);
      assert.equal((await validateWgsl(stdRes.fragmentWgsl)).ok, true, `USE_SKINNING fragment WGSL invalid for ${key}`);

      // B. ProcThreeTree src/skin-motion.js instanced jointMatrix + treePose + gl_InstanceID
      const vs = ShaderLib[key].vertexShader
        .replace(
          '#include <skinning_pars_vertex>',
          `
          uniform highp sampler2D treePose;
          attribute vec4 skinIndex;
          attribute vec4 skinWeight;
          mat4 jointMatrix(float index) {
            int x = 4 * int(index);
            return mat4(
              texelFetch(treePose, ivec2(x, gl_InstanceID), 0),
              texelFetch(treePose, ivec2(x + 1, gl_InstanceID), 0),
              texelFetch(treePose, ivec2(x + 2, gl_InstanceID), 0),
              texelFetch(treePose, ivec2(x + 3, gl_InstanceID), 0)
            );
          }
          `,
        )
        .replace(
          '#include <skinbase_vertex>',
          `
          mat4 treeSkin = skinWeight.x * jointMatrix(skinIndex.x);
          if (skinWeight.y > 0.) treeSkin += skinWeight.y * jointMatrix(skinIndex.y);
          if (skinWeight.z > 0.) treeSkin += skinWeight.z * jointMatrix(skinIndex.z);
          if (skinWeight.w > 0.) treeSkin += skinWeight.w * jointMatrix(skinIndex.w);
          `,
        )
        .replace('#include <skinnormal_vertex>', 'objectNormal = mat3(treeSkin) * objectNormal;')
        .replace('#include <skinning_vertex>', 'transformed = (treeSkin * vec4(transformed, 1.)).xyz;');

      const jmRes = await compileGlslToWgsl({
        vertexGlsl: vs,
        fragmentGlsl: ShaderLib[key].fragmentShader,
        glslVersion: '100',
        defines: { USE_INSTANCING: 1 },
        chunks: { ...ShaderChunk },
        customAttributes: [
          { name: 'skinIndex', glslType: 'vec4' },
          { name: 'skinWeight', glslType: 'vec4' },
        ],
        instancedAttributes: [{ name: 'instanceMatrix', glslType: 'mat4', divisor: 1 }],
        nonFilteringTextures: ['treePose'],
      });
      assert.equal(jmRes.ok, true, `jointMatrix failed for ${key}: ${jmRes.error}`);
      assert.equal((await validateWgsl(jmRes.vertexWgsl)).ok, true, `jointMatrix vertex WGSL invalid for ${key}`);
      assert.equal((await validateWgsl(jmRes.fragmentWgsl)).ok, true, `jointMatrix fragment WGSL invalid for ${key}`);
    }

    // C. Sprite lighting-map MRT shader calling `sRGBTransferOETF`
    const spriteFrag = ShaderLib.standard.fragmentShader.replace(
      '#include <opaque_fragment>',
      'gl_FragColor = vec4(sRGBTransferOETF(vec4(max(diffuseColor.rgb, vec3(0.0)), 1.0)).rgb, 1.0);',
    );
    const spriteRes = await compileGlslToWgsl({
      vertexGlsl: ShaderLib.standard.vertexShader,
      fragmentGlsl: spriteFrag,
      glslVersion: '100',
      chunks: { ...ShaderChunk },
    });
    assert.equal(spriteRes.ok, true, `sRGBTransferOETF failed: ${spriteRes.error}`);
    assert.equal((await validateWgsl(spriteRes.fragmentWgsl)).ok, true, 'sRGBTransferOETF fragment WGSL invalid');
  });

  it('3. Skeleton.computeBoneTexture() creates a FloatType DataTexture and updates version on Skeleton.update()', () => {
    const b0 = new Bone();
    const b1 = new Bone();
    b1.position.set(0, 2, 0);
    b0.add(b1);
    b0.updateMatrixWorld(true);

    const skel = new Skeleton([b0, b1]);
    skel.computeBoneTexture();
    assert.ok(skel.boneTexture?.isDataTexture, 'boneTexture must be a DataTexture');
    assert.equal(skel.boneTexture.image.width, 4);
    assert.equal(skel.boneTexture.image.height, 4);
    const ver0 = skel.boneTexture.version;
    skel.update();
    assert.ok(skel.boneTexture.version > ver0, 'Skeleton.update() must bump boneTexture.version');

    const geo = new BufferGeometry();
    geo.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
    const sm = new SkinnedMesh(geo, new MeshStandardMaterial());
    sm.bind(skel);
    assert.equal(sm.isSkinnedMesh, true);
    assert.equal(sm.skeleton, skel);
    skel.dispose();
    assert.equal(skel.boneTexture, null);
  });

  it('4. SYNC_READBACK_BLIT_WGSL validates in Naga 31.0.1 and readRenderTargetPixelsSyncFallback flushes GPU encoder + blits RGB & Alpha passes cleanly', async () => {
    const val = await validateWgsl(SYNC_READBACK_BLIT_WGSL);
    assert.equal(val.ok, true, `SYNC_READBACK_BLIT_WGSL invalid: ${val.error}`);

    // Exercise CustomShaderManager.readRenderTargetPixelsSyncFallback with a minimal mock WebGPU device + OffscreenCanvas
    const uboWrites = [];
    let submitCount = 0;
    let flushedBeforeRead = false;
    let drawCalls = 0;
    let passIndex = 0;

    const mockDevice = {
      limits: { minUniformBufferOffsetAlignment: 256 },
      features: new Set(),
      createBuffer: (d) => ({ size: d.size, destroy() {} }),
      createTexture: () => ({ createView: () => ({ id: 'v' }), destroy() {} }),
      createSampler: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createBindGroup: (desc) => ({ desc }),
      createShaderModule: () => ({}),
      createRenderPipeline: () => ({}),
      createCommandEncoder: () => ({
        beginRenderPass: () => ({
          setPipeline() {},
          setBindGroup() {},
          draw() { drawCalls++; },
          end() {},
        }),
        finish: () => ({}),
      }),
      queue: {
        writeTexture() {},
        writeBuffer(_buf, _ofs, data) {
          uboWrites.push(Array.from(new Uint32Array(data.buffer, data.byteOffset, data.byteLength >>> 2)));
        },
        submit() { submitCount++; },
      },
    };

    const prevOffscreen = globalThis.OffscreenCanvas;
    const prevGpuBufUsage = globalThis.GPUBufferUsage;
    const prevGpuTexUsage = globalThis.GPUTextureUsage;
    const prevGpuShaderStage = globalThis.GPUShaderStage;

    globalThis.GPUBufferUsage = { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, VERTEX: 32, INDEX: 16, MAP_READ: 1 };
    globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16, TEXTURE_BINDING: 4, COPY_SRC: 1, COPY_DST: 2, STORAGE_BINDING: 8 };
    globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

    globalThis.OffscreenCanvas = class MockOffscreenCanvas {
      constructor(w, h) { this.width = w; this.height = h; }
      getContext(kind) {
        if (kind === 'webgpu') {
          return {
            configure() {},
            getCurrentTexture: () => ({ createView: () => ({}) }),
          };
        }
        if (kind === '2d') {
          return {
            clearRect() {},
            drawImage() {},
            getImageData(_x, _y, w, h) {
              const data = new Uint8ClampedArray(w * h * 4);
              if (passIndex === 0) {
                // Pass 0 (RGB opaque): bright green leaf (R=34, G=168, B=52, A=255)
                for (let i = 0; i < data.length; i += 4) {
                  data[i] = 34; data[i + 1] = 168; data[i + 2] = 52; data[i + 3] = 255;
                }
              } else {
                // Pass 1 (Alpha opaque): alpha=210 written across RGB
                for (let i = 0; i < data.length; i += 4) {
                  data[i] = 210; data[i + 1] = 210; data[i + 2] = 210; data[i + 3] = 255;
                }
              }
              passIndex++;
              return { data };
            },
          };
        }
        throw new Error(`Unexpected context kind ${kind} (must NOT open WebGL2!)`);
      }
    };

    try {
      const mgr = new CustomShaderManager(mockDevice, null);
      const rt = new WebGLRenderTarget(4, 4, { colorSpace: SRGBColorSpace, count: 2 });
      mgr._rtCache.set(rt.id, {
        width: 4,
        height: 4,
        isCube: false,
        isGlFlipY: true,
        colorFormats: ['rgba8unorm-srgb', 'rgba8unorm'],
        colorTextures: [{ id: 'c0' }, { id: 'c1' }],
        colorViews: [{ id: 'v0' }, { id: 'v1' }],
        colorMip0Views: [{ id: 'm0' }, { id: 'm1' }],
      });
      mgr._frameEncoder = { finish: () => ({}) };
      const origFlush = mgr._flushFrameEncoder.bind(mgr);
      mgr._flushFrameEncoder = (endFrame) => {
        flushedBeforeRead = true;
        return origFlush(endFrame);
      };

      const out = new Uint8Array(4 * 4 * 4);
      mgr.readRenderTargetPixelsSyncFallback(rt, 0, 0, 4, 4, out, null, 0, 0);

      assert.equal(flushedBeforeRead, true, 'must flush queued RT render pass before sync readback');
      assert.equal(drawCalls, 2, 'must run 2 opaque blit passes (RGB + Alpha) with zero premultiply corruption');
      assert.ok(submitCount >= 3, 'must submit flushed RT pass + 2 readback blit passes');
      // Pass 0 flags: isSrgb(2) | isGlFlipY(4) = 6; Pass 1 flags: alpha(1) | isSrgb(2) | isGlFlipY(4) = 7
      assert.equal(uboWrites[0][3], 6);
      assert.equal(uboWrites[1][3], 7);
      // Verify reconstructed RGBA pixel preserves exact RGB + Alpha!
      assert.deepEqual([out[0], out[1], out[2], out[3]], [34, 168, 52, 210]);

      mgr.dispose();
    } finally {
      globalThis.OffscreenCanvas = prevOffscreen;
      globalThis.GPUBufferUsage = prevGpuBufUsage;
      globalThis.GPUTextureUsage = prevGpuTexUsage;
      globalThis.GPUShaderStage = prevGpuShaderStage;
    }
  });

  it('5. Deferred GPU buffer retirement + pruneUnused stale-cache invalidation + depthTest:false overlay routing prevent destroyed-buffer submits', async () => {
    // A. Overlay & transparent line/point materials (e.g. ProcThreeTree rig-view bones & contactRing) route to CustomShaderManager
    assert.equal(isFastPathMaterial(new MeshBasicMaterial({ color: 0x15d5bb, transparent: true, depthTest: false, depthWrite: false })), false);
    assert.equal(isFastPathMaterial(new LineBasicMaterial({ color: 0xffdf81, transparent: true, depthTest: false, depthWrite: false })), false);
    assert.equal(isFastPathMaterial(new PointsMaterial({ color: 0xfffae5, transparent: true, depthTest: false, depthWrite: false })), false);
    assert.equal(isFastPathMaterial(new LineBasicMaterial({ color: 0xffdf81, transparent: true })), false);
    assert.equal(isFastPathMaterial(new MeshStandardMaterial({ color: 0xffffff })), true);

    // B. Deferred buffer retirement via queue.onSubmittedWorkDone() & pruneUnused() cache invalidation
    let resolveWorkDone = [];
    const destroyedBufs = new Set();
    const createdBufs = [];
    const submittedBufs = [];

    const mockDevice = {
      limits: { minUniformBufferOffsetAlignment: 256 },
      features: new Set(),
      createBuffer: (desc) => {
        const b = {
          label: desc.label ?? '',
          size: desc.size,
          destroyed: false,
          destroy() { this.destroyed = true; destroyedBufs.add(this); },
        };
        createdBufs.push(b);
        return b;
      },
      createTexture: () => ({ createView: () => ({}), destroy() {} }),
      createSampler: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createBindGroup: (desc) => ({
        entries: desc.entries,
        buffers: desc.entries.filter((e) => e.resource?.buffer).map((e) => e.resource.buffer),
      }),
      createShaderModule: () => ({}),
      createRenderPipeline: () => ({}),
      createCommandEncoder: () => ({ finish: () => ({}) }),
      queue: {
        writeTexture() {},
        writeBuffer(buf) {
          assert.equal(buf.destroyed, false, `writeBuffer called on destroyed buffer "${buf.label}"`);
        },
        submit() {},
        onSubmittedWorkDone: () => new Promise((resolve) => { resolveWorkDone.push(resolve); }),
      },
    };

    const prevGpuBufUsage = globalThis.GPUBufferUsage;
    const prevGpuTexUsage = globalThis.GPUTextureUsage;
    const prevGpuShaderStage = globalThis.GPUShaderStage;
    globalThis.GPUBufferUsage = { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, VERTEX: 32, INDEX: 16, MAP_READ: 1 };
    globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16, TEXTURE_BINDING: 4, COPY_SRC: 1, COPY_DST: 2, STORAGE_BINDING: 8 };
    globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

    try {
      const mgr = new CustomShaderManager(mockDevice, null);
      // Every buffer created by CustomShaderManager carries an explicit debug label (zero "[Buffer (unlabeled)]")
      assert.ok(createdBufs.every((b) => typeof b.label === 'string' && b.label.length > 0), 'all bridge buffers must carry non-empty labels');

      // 1. Growing _sharedWhiteVBuf must NOT destroy the previous buffer until onSubmittedWorkDone resolves
      const wb1 = mgr._ensureSharedFallbackVBuf(64, true);
      const wb2 = mgr._ensureSharedFallbackVBuf(512, true);
      assert.notEqual(wb1, wb2);
      mgr.beginFrame();
      assert.equal(wb1.destroyed, false, 'retired fallback vertex buffer must stay alive until GPU work completes');
      const waiters1 = resolveWorkDone.splice(0);
      for (const fn of waiters1) fn();
      await Promise.resolve();
      assert.equal(wb1.destroyed, true, 'retired fallback vertex buffer must be destroyed once onSubmittedWorkDone resolves');

      // 2. pruneUnused() must defer pullBuf destruction AND detach obj._g4DrawState so resurrecting obj never binds a destroyed buffer
      const geom = new BufferGeometry();
      geom.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
      const mat = new MeshBasicMaterial({ color: 0x15d5bb, transparent: true, depthTest: false, depthWrite: false });
      const obj = new InstancedMesh(geom, mat, 1);

      const compiled = mgr._buildCompiledEntry({
        ok: true,
        vertexWgsl: '@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }',
        fragmentWgsl: '@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
        uniformBufferSize: 64,
        uniformBinding: { binding: 0 },
        uniformLayout: [],
        vertexInputs: [{ name: 'position', glslType: 'vec3', location: 0 }],
        vertexPullLayout: {
          binding: 1,
          attributes: [{ name: 'instanceMatrix', glslType: 'mat4', divisor: 1, stride: 64, offset: 0 }],
        },
        textureBindings: [],
      });

      // Seed drawState via queueObject fast-cache path
      const objKey = `${obj.id}:${mat.id}:0`;
      const st1 = {
        objId: obj.id, obj, destroyed: false, vertexBufs: null, indexBuf: null, indexVer: '',
        pullBuf: null, pullVer: '', group2Bg: null, compiledRef: null, ringGen: 0,
        shTexId: -1, texIds: null, texVers: null, resolvedTex: null,
      };
      mgr._objectDraws.set(objKey, st1);
      obj._g4DrawMgr = mgr; obj._g4DrawMatId = mat.id; obj._g4DrawState = st1;
      mgr._syncVertexAndPullBuffers(st1, compiled, obj, geom);
      mgr._updateUniformsAndBindGroup(st1, compiled, {}, true);
      const oldPullBuf = st1.pullBuf;
      assert.ok(oldPullBuf && !oldPullBuf.destroyed);

      // Prune obj (e.g. contactRing toggled visible=false): must defer destroy AND detach obj._g4DrawState
      mgr.pruneUnused(new Set());
      assert.equal(st1.destroyed, true);
      assert.equal(obj._g4DrawState, null, 'pruneUnused must detach cached obj._g4DrawState');
      assert.equal(oldPullBuf.destroyed, false, 'pruned pullBuf must wait for onSubmittedWorkDone before destroy()');

      // Flush GPU completion -> oldPullBuf is now destroyed
      const waiters2 = resolveWorkDone.splice(0);
      for (const fn of waiters2) fn();
      await Promise.resolve();
      assert.equal(oldPullBuf.destroyed, true);

      // Re-appear obj (e.g. next #rigPush): must allocate a fresh drawState + fresh pullBuf and NEVER reference oldPullBuf
      mgr._specCache.set(`${mat.id}:${mat.version}:${geom.id}:1`, { key: 'k', compiledOrProm: compiled, shaderUniforms: {} });
      obj._g4MainSpec = { mgr, mat, matVer: mat.version, geomId: geom.id, flags: 1, hit: { key: 'k', compiledOrProm: compiled, shaderUniforms: {} } };
      const item = mgr.queueObject(obj, geom, mat, null, null, null, null);
      assert.ok(item && item.drawState && item.drawState !== st1);
      assert.notEqual(item.drawState.pullBuf, oldPullBuf);
      assert.equal(item.drawState.pullBuf.destroyed, false);
      for (const b of item.drawState.group2Bg.buffers) {
        submittedBufs.push(b);
        assert.equal(b.destroyed, false, `resurrected drawState bindGroup referenced destroyed buffer "${b.label}"`);
      }
      assert.ok(submittedBufs.includes(item.drawState.pullBuf));

      mgr.dispose();
    } finally {
      globalThis.GPUBufferUsage = prevGpuBufUsage;
      globalThis.GPUTextureUsage = prevGpuTexUsage;
      globalThis.GPUShaderStage = prevGpuShaderStage;
    }
  });

  it('6. Automatic sRGBTransferOETF / sRGBTransferEOTF / LinearToSRGB / SRGBToLinear prelude injection without #include <common> (live Naga 31.0.1)', async () => {
    const vert = 'void main(){ gl_Position = vec4(position.xy, 0., 1.); }';
    const frag = `
      uniform sampler2D srcTex;
      uniform vec2 canvasSize;
      out vec4 result;
      void main() {
        vec4 s = texture(srcTex, gl_FragCoord.xy / canvasSize);
        vec4 lin = SRGBToLinear(s);
        vec4 enc = LinearToSRGB(vec4(clamp(lin.rgb, 0.0, 1.0), 1.0));
        result = vec4(sRGBTransferOETF(enc).rgb, 1.0);
      }
    `;
    const pre = injectMissingColorSpaceHelpers(frag);
    assert.ok(pre.includes('vec4 sRGBTransferOETF( vec4 value )'));
    assert.ok(pre.includes('vec4 sRGBTransferEOTF( vec4 value )'));
    assert.ok(pre.includes('vec4 LinearToSRGB( vec4 value )'));
    assert.ok(pre.includes('vec4 SRGBToLinear( vec4 value )'));
    // Must not duplicate when already defined or brought in via #include <common>
    assert.equal(injectMissingColorSpaceHelpers(pre), pre);
    const withCommon = '#include <common>\nvoid main(){ gl_FragColor = sRGBTransferOETF(vec4(1.0)); }';
    assert.equal(injectMissingColorSpaceHelpers(withCommon, { common: ShaderChunk.common }), withCommon);

    const res = await compileGlslToWgsl({
      vertexGlsl: vert,
      fragmentGlsl: frag,
      glslVersion: '300 es',
      isRawShaderMaterial: false,
      chunks: { ...ShaderChunk },
    });
    assert.equal(res.ok, true, `Auto-injected color-space shader failed: ${res.error}`);
    assert.equal((await validateWgsl(res.vertexWgsl)).ok, true);
    assert.equal((await validateWgsl(res.fragmentWgsl)).ok, true);
  });

  it('7. Sampler-parameter GLSL helper specialization handles multi-call, multi-sampler, chained helpers, prototypes, and comments (live Naga 31.0.1)', async () => {
    const vert = 'void main(){ gl_Position = vec4(position.xy, 0., 1.); }';
    const frag = `
      precision highp float;
      uniform sampler2D texA, texB, texC;
      out vec4 outColor;
      // Forward declaration with sampler2D parameter (must be specialized cleanly!)
      vec4 fetchOne(sampler2D t, int idx);
      /* Comment mentioning fetchOne(texA, 0) and braces { } must be ignored */
      vec4 fetchSum(sampler2D a, sampler2D b, int idx) {
        return fetchOne(a, idx) + fetchOne(b, idx + 1);
      }
      vec4 fetchOne(sampler2D t, int idx) {
        return texelFetch(t, ivec2(idx & 255, idx >> 8), 0);
      }
      vec4 unusedHelper(sampler2D deadTex) { return texelFetch(deadTex, ivec2(0), 0); }
      void main() {
        vec4 s1 = fetchSum(texA, texB, 4);
        vec4 s2 = fetchOne(texC, int(fetchOne(texA, 0).x));
        outColor = s1 + s2;
      }
    `;
    const specialized = specializeSamplerParamFunctions(frag);
    assert.ok(!/\bvec4\s+fetchOne\s*\(\s*sampler2D\b/.test(specialized), 'original sampler2D fetchOne must be removed');
    assert.ok(!/\bvec4\s+fetchSum\s*\(\s*sampler2D\b/.test(specialized), 'original sampler2D fetchSum must be removed');
    assert.ok(!/\bunusedHelper\b/.test(specialized), 'unused sampler2D helper must be removed');
    assert.ok(specialized.includes('__g4_spec_fetchOne_texA'));
    assert.ok(specialized.includes('__g4_spec_fetchOne_texB'));
    assert.ok(specialized.includes('__g4_spec_fetchOne_texC'));
    assert.ok(specialized.includes('__g4_spec_fetchSum_texA_texB'));

    const res = await compileGlslToWgsl({
      vertexGlsl: vert,
      fragmentGlsl: frag,
      glslVersion: '300 es',
      isRawShaderMaterial: false,
      chunks: { ...ShaderChunk },
      nonFilteringTextures: ['texA', 'texB', 'texC'],
    });
    assert.equal(res.ok, true, `Sampler-param specialization failed in Naga: ${res.error}`);
    assert.equal((await validateWgsl(res.vertexWgsl)).ok, true);
    assert.equal((await validateWgsl(res.fragmentWgsl)).ok, true);
  });

  it('8. Exact ProcThreeTree Path Trace & Display shaders (readAt(sampler2D,int) + sRGBTransferOETF without #include <common>) validate 100% in live Rust Naga 31.0.1', async () => {
    const vertex = `void main(){gl_Position=vec4(position.xy,0.,1.);}`;
    // Exact ProcThreeTree editor/trace/shaders.js patterns: comma-separated sampler2D uniforms,
    // multi-call `readAt(sampler2D t, int i)` called with `attributes`, `boxes`, `faces`, bool uniform,
    // and `display` shader calling `sRGBTransferOETF(...)` without `#include <common>`.
    const traceFrag = `
      precision highp float;
      precision highp int;
      uniform sampler2D boxes,faces,attributes,barkColor,barkNormal,barkORM,leafColor,leafNormal,leafORM,panorama;
      uniform int nodeCount, bark, vertices, iteration, skyMode, floorMode, bounces;
      uniform float skyPower, sunPower, sunSize, skyRotation, groundPower, epsilon;
      uniform float transmission, indirect, leafOpacity;
      uniform bool graphUnlit;
      uniform vec3 sunDir;
      uniform vec2 resolution;
      uniform mat4 camWorld, invProj;
      out vec4 result;
      vec4 readAt(sampler2D t,int i){return texelFetch(t,ivec2(i&2047,i>>11),0);}
      vec4 attrib(int i){return readAt(attributes,i);}
      void main(){
        vec4 lo=readAt(boxes,0),hi=readAt(boxes,1);
        vec4 a=readAt(faces,0),b=readAt(faces,1),c=readAt(faces,2);
        vec2 uv=attrib(0).xy;
        vec3 col=graphUnlit?textureLod(leafColor,uv,0.).rgb:textureLod(barkColor,uv,0.).rgb;
        col+=textureLod(panorama,uv,0.).rgb*skyPower+lo.rgb+hi.rgb+a.rgb+b.rgb+c.rgb;
        result=vec4(any(isnan(col))?vec3(0):clamp(col,0.,32.),1.);
      }
    `;
    const displayFrag = `
      uniform sampler2D accumulation;
      uniform vec2 canvasSize;
      uniform float exposure;
      uniform bool denoise;
      out vec4 result;
      void main(){
        vec4 value=texture(accumulation,gl_FragCoord.xy/canvasSize);
        vec3 c=value.rgb/max(1.,value.a);
        if(denoise && value.a<16.){
          vec2 stepUV=1./vec2(textureSize(accumulation,0));
          vec3 sum=c; float weight=1.; vec3 centre=sqrt(c);
          for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){
            if(x==0&&y==0)continue;
            vec4 sv=texture(accumulation,gl_FragCoord.xy/canvasSize+vec2(x,y)*stepUV);
            vec3 col=sv.rgb/max(1.,sv.a);
            vec3 d=sqrt(col)-centre;
            float w=exp(-dot(d,d)*(15.+2.*value.a))*(1.-value.a/16.)*.38;
            sum+=col*w; weight+=w;
          }
          c=sum/weight;
        }
        c*=exposure;
        c=c*(1.+c*.09)/(1.+c);
        result=vec4(sRGBTransferOETF(vec4(clamp(c,0.,1.),1.)).rgb,1.);
      }
    `;

    const rTrace = await compileGlslToWgsl({
      vertexGlsl: vertex,
      fragmentGlsl: traceFrag,
      glslVersion: '300 es',
      isRawShaderMaterial: false,
      chunks: { ...ShaderChunk },
      nonFilteringTextures: ['boxes', 'faces', 'attributes'],
    });
    assert.equal(rTrace.ok, true, `Path trace shader failed: ${rTrace.error}`);
    assert.equal((await validateWgsl(rTrace.vertexWgsl)).ok, true);
    assert.equal((await validateWgsl(rTrace.fragmentWgsl)).ok, true);
    const traceTexNames = new Set(rTrace.textureBindings.map((t) => t.name));
    assert.ok(traceTexNames.has('boxes') && traceTexNames.has('faces') && traceTexNames.has('attributes'));

    const rDisp = await compileGlslToWgsl({
      vertexGlsl: vertex,
      fragmentGlsl: displayFrag,
      glslVersion: '300 es',
      isRawShaderMaterial: false,
      chunks: { ...ShaderChunk },
    });
    assert.equal(rDisp.ok, true, `Path trace display shader failed: ${rDisp.error}`);
    assert.equal((await validateWgsl(rDisp.vertexWgsl)).ok, true);
    assert.equal((await validateWgsl(rDisp.fragmentWgsl)).ok, true);

    // Also verify overlay materials (LineSegments / Points / MeshBasicMaterial) compile & validate cleanly
    const rBasic = await compileGlslToWgsl({
      vertexGlsl: ShaderLib.basic.vertexShader,
      fragmentGlsl: ShaderLib.basic.fragmentShader,
      glslVersion: '100',
      defines: { USE_SRGB_OUTPUT: 1 },
      chunks: { ...ShaderChunk },
    });
    assert.equal(rBasic.ok, true, `Overlay basic shader failed: ${rBasic.error}`);
    assert.equal((await validateWgsl(rBasic.vertexWgsl)).ok, true);
    assert.equal((await validateWgsl(rBasic.fragmentWgsl)).ok, true);
  });
});
