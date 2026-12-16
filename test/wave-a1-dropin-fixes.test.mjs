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
import { Bone, Skeleton, SkinnedMesh } from '../src/scene-graph.mjs';
import { BufferGeometry, Float32BufferAttribute } from '../src/geometry.mjs';
import { MeshStandardMaterial } from '../src/materials.mjs';
import { WebGLRenderTarget } from '../src/renderer.mjs';
import { CustomShaderManager, SYNC_READBACK_BLIT_WGSL } from '../src/custom-shader-pass.mjs';
import { compileGlslToWgsl, validateWgsl } from '../src/glsl-bridge-loader.mjs';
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
});
