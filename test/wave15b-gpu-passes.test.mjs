import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../src/index.mjs';
import { CustomShaderManager } from '../src/custom-shader-pass.mjs';

// Minimal WebGPU constants for headless Node mock testing
globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };

function makeMockDevice() {
  let nextId = 1;
  const log = {
    submits: 0,
    renderPasses: [],
    computePasses: [],
    copyT2T: 0,
    copyT2B: 0,
    copyExtCalls: [],
    createdBuffers: [],
    createdTextures: [],
    writeBufferCalls: [],
    bindGroups: 0,
  };
  const makeBuf = (desc) => {
    const id = nextId++;
    const data = new ArrayBuffer(desc.size);
    const buf = {
      id,
      size: desc.size,
      usage: desc.usage,
      destroyed: false,
      mapped: false,
      _data: data,
      async mapAsync() { this.mapped = true; },
      getMappedRange() { return this._data; },
      unmap() { this.mapped = false; },
      destroy() { this.destroyed = true; },
    };
    log.createdBuffers.push(buf);
    return buf;
  };
  const makeTex = (desc) => {
    const id = nextId++;
    const tex = {
      id,
      size: desc.size,
      format: desc.format,
      sampleCount: desc.sampleCount ?? 1,
      mipLevelCount: desc.mipLevelCount ?? 1,
      usage: desc.usage,
      destroyed: false,
      createView(vDesc = {}) { return { texId: id, tex, ...vDesc }; },
      destroy() { this.destroyed = true; },
    };
    log.createdTextures.push(tex);
    return tex;
  };
  const device = {
    features: new Set(),
    limits: { minUniformBufferOffsetAlignment: 256 },
    queue: {
      submit() { log.submits++; },
      writeBuffer(buf, offset, data, dataOffset = 0, size) {
        log.writeBufferCalls.push({ bufId: buf.id, offset, len: size ?? data?.byteLength ?? 0 });
      },
      writeTexture() {},
      copyExternalImageToTexture(src, dst, size) {
        log.copyExtCalls.push({ src, dst, size });
      },
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
    createBuffer: makeBuf,
    createTexture: makeTex,
    createSampler(d = {}) { return { id: nextId++, ...d }; },
    createShaderModule(d = {}) { return { id: nextId++, code: d.code }; },
    createBindGroupLayout(d = {}) { return { id: nextId++, entries: d.entries }; },
    createPipelineLayout(d = {}) { return { id: nextId++, bgls: d.bindGroupLayouts }; },
    createBindGroup(d = {}) { log.bindGroups++; return { id: nextId++, entries: d.entries }; },
    createRenderPipeline(d = {}) { return { id: nextId++, desc: d }; },
    createComputePipeline(d = {}) { return { id: nextId++, desc: d }; },
    createCommandEncoder() {
      return {
        beginRenderPass(desc) {
          const rec = {
            colorAttachments: (desc.colorAttachments || []).map((c) => ({
              view: c.view,
              resolveTarget: c.resolveTarget ?? null,
              loadOp: c.loadOp,
              storeOp: c.storeOp,
              clearValue: c.clearValue,
            })),
            depthStencilAttachment: desc.depthStencilAttachment ? {
              view: desc.depthStencilAttachment.view,
              depthLoadOp: desc.depthStencilAttachment.depthLoadOp,
              depthStoreOp: desc.depthStencilAttachment.depthStoreOp,
            } : null,
            vbufs: [],
            draws: 0,
          };
          log.renderPasses.push(rec);
          return {
            setBindGroup() {},
            setPipeline() {},
            setVertexBuffer(slot, buf) { rec.vbufs.push({ slot, buf }); },
            setIndexBuffer() {},
            draw() { rec.draws++; },
            drawIndexed() { rec.draws++; },
            end() {},
          };
        },
        beginComputePass() {
          const rec = { pipelines: [], dispatches: [] };
          log.computePasses.push(rec);
          return {
            setPipeline(p) { rec.pipelines.push(p); },
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) { rec.dispatches.push([x, y, z]); },
            end() {},
          };
        },
        copyTextureToTexture() { log.copyT2T++; },
        copyTextureToBuffer(src, dst, size) {
          log.copyT2B++;
          // Fill staging buffer with deterministic row markers so flip-Y readback can be verified
          const f32 = new Float32Array(dst.buffer._data);
          for (let row = 0; row < size[1]; row++) {
            const base = (row * dst.bytesPerRow) >> 2;
            for (let col = 0; col < size[0]; col++) {
              f32[base + col * 4] = row * 100 + col + 1;
              f32[base + col * 4 + 3] = 1;
            }
          }
        },
        finish() { return { id: nextId++ }; },
      };
    },
  };
  return { device, log };
}

describe('Wave 15B GPU Bridge Fixes & Optimizations', () => {
  it('bumps _sharedFallbackGen on fallback VBO growth and never binds destroyed fallback buffers', async () => {
    const { device } = makeMockDevice();
    const mgr = new CustomShaderManager(device, {});
    const g0 = mgr._sharedFallbackGen;
    const b1 = mgr._ensureSharedFallbackVBuf(64, false);
    assert.equal(mgr._sharedFallbackGen, g0 + 1);
    const b2 = mgr._ensureSharedFallbackVBuf(512, false);
    assert.equal(mgr._sharedFallbackGen, g0 + 2);
    assert.notEqual(b1, b2);
    assert.ok(mgr._retiredRingBufs.includes(b1), 'previous shared fallback VBO must be deferred to _retiredRingBufs');

    // Flushing with resetUbo defers destruction until queue.onSubmittedWorkDone() completes while live ref points to b2
    mgr._flushFrameEncoder(true);
    assert.equal(b1.destroyed, false, 'retired fallback VBO must wait for queue.onSubmittedWorkDone() before destroy()');
    await device.queue.onSubmittedWorkDone();
    assert.equal(b1.destroyed, true);
    assert.equal(b2.destroyed, false);
    assert.equal(mgr._sharedZeroVBuf, b2);
    mgr.dispose();
  });

  it('defers clearRenderTarget into loadOp=clear, flushes cross-RT pending clears, and cancels on dispose', () => {
    const { device, log } = makeMockDevice();
    const mgr = new CustomShaderManager(device, {});

    const rtA = new THREE.WebGLRenderTarget(128, 128, { type: THREE.HalfFloatType, samples: 4, depthBuffer: true });
    const rtB = new THREE.WebGLRenderTarget(64, 64, { type: THREE.HalfFloatType, depthBuffer: false });

    // Defer clear on rtA: ZERO render passes opened immediately!
    mgr.clearRenderTarget(rtA, new THREE.Color(0.25, 0.5, 0.75), 0.5, true, true);
    assert.equal(log.renderPasses.length, 0, 'clearRenderTarget must defer non-cube clears instead of opening an empty pass');
    assert.equal(mgr._pendingClearRecs.size, 1);

    // Rendering into rtA folds pendingClear directly into loadOp='clear' even when autoClear=false!
    mgr.renderToRenderTarget(rtA, [], new THREE.Color(0, 0, 0), 1, 0, false, { autoClear: false, autoClearColor: false, autoClearDepth: false });
    assert.equal(mgr._pendingClearRecs.size, 0);
    // 1 main MSAA pass (loadOp='clear' with deferred clearColor) + 1 depth resolve pass
    assert.equal(log.renderPasses[0].colorAttachments[0].loadOp, 'clear');
    assert.deepEqual(log.renderPasses[0].colorAttachments[0].clearValue, { r: 0.25, g: 0.5, b: 0.75, a: 0.5 });
    assert.equal(log.renderPasses[0].depthStencilAttachment.depthLoadOp, 'clear');

    // Defer clear on rtB, then render rtA -> rtB's pending clear must flush before rtA renders!
    const prevPasses = log.renderPasses.length;
    mgr.clearRenderTarget(rtB, new THREE.Color(0.1, 0.2, 0.3), 1, true, false);
    assert.equal(log.renderPasses.length, prevPasses);
    mgr.renderToRenderTarget(rtA, [], new THREE.Color(0, 0, 0), 1, 0, false, { autoClear: false });
    assert.equal(mgr._pendingClearRecs.size, 0);
    assert.equal(log.renderPasses[prevPasses].colorAttachments[0].loadOp, 'clear');
    assert.deepEqual(log.renderPasses[prevPasses].colorAttachments[0].clearValue, { r: 0.1, g: 0.2, b: 0.3, a: 1 });

    // Defer clear on rtB then disposeRenderTarget -> cancels without crashing
    mgr.clearRenderTarget(rtB, new THREE.Color(1, 0, 0), 1, true, false);
    assert.equal(mgr._pendingClearRecs.size, 1);
    mgr.disposeRenderTarget(rtB);
    assert.equal(mgr._pendingClearRecs.size, 0);
    mgr.dispose();
  });

  it('uses zero-copy A/B resolve ping-pong with viewGen swapBit for MSAA self-sampling RTs', () => {
    const { device, log } = makeMockDevice();
    const mgr = new CustomShaderManager(device, {});

    const hdrRT = new THREE.WebGLRenderTarget(256, 128, {
      type: THREE.HalfFloatType,
      samples: 4,
      generateMipmaps: false,
      depthBuffer: true,
    });
    const rec = mgr._ensureRenderTargetGpu(hdrRT);
    const initialTexA = rec.colorTextures[0];
    const up0 = mgr._uploadThreeTexture(hdrRT.texture);
    assert.equal(up0.viewGen, (rec.rtGen << 1) | 0);

    // Fake a draw item sampling hdrRT.texture while rendering into hdrRT
    const fakeDrawItem = {
      mat: new THREE.RawShaderMaterial({ depthTest: false, depthWrite: false }),
      compiled: { hasUbo: false, isFlipY: false, isQuadPass: true, res: { textureBindings: [] }, pipelines: new Map() },
      topology: 'triangle-list',
      drawCount: 3,
      drawState: {
        group2Bg: { id: 99 },
        ringGen: mgr._uboRingGen,
        texIds: [hdrRT.texture.id],
        resolvedTex: [{ tb: { textureBinding: 0 }, view: rec.colorViews[0], sampler: {} }],
        vertexBufs: [],
        vertexCount: 3,
        indexCount: 0,
        instanceCount: 1,
        cachedRtPipe: { id: 777 },
        rtPipeFmt: rec.rtFmtKey,
        rtPipeDepth: true,
        rtPipeRev: false,
        rtPipeMatVer: 0,
      },
    };
    fakeDrawItem.drawState.rtPipeComp = fakeDrawItem.compiled;

    hdrRT.resolveDepthBuffer = false;
    mgr.renderToRenderTarget(hdrRT, [fakeDrawItem], new THREE.Color(0, 0, 0), 1, 0, false, { autoClear: false });

    // ZERO copyTextureToTexture calls! Twin texture allocated, resolved directly into twin, then swapped to colorTextures[0]!
    assert.equal(log.copyT2T, 0, 'MSAA self-sampling must resolve directly into A/B twin with zero copyTextureToTexture');
    assert.ok(rec.readColorTextures[0], 'A/B twin texture must exist');
    assert.notEqual(rec.colorTextures[0], initialTexA, 'colorTextures[0] must swap to freshly resolved twin');
    assert.equal(rec.readColorTextures[0], initialTexA, 'previous texture A becomes the standby twin');
    assert.equal(rec.colorSwapBits[0], 1);

    // Downstream _uploadThreeTexture reports bumped viewGen so bindGroup cache keys distinguish A vs B
    const up1 = mgr._uploadThreeTexture(hdrRT.texture);
    assert.equal(up1.viewGen, (rec.rtGen << 1) | 1);
    assert.equal(up1.view, rec.colorViews[0]);

    // Second self-sampling pass flips back to A (swapBit=0) with still ZERO copyTextureToTexture
    mgr.renderToRenderTarget(hdrRT, [fakeDrawItem], new THREE.Color(0, 0, 0), 1, 0, false, { autoClear: false });
    assert.equal(log.copyT2T, 0);
    assert.equal(rec.colorTextures[0], initialTexA);
    assert.equal(rec.colorSwapBits[0], 0);
    mgr.dispose();
  });

  it('uses compute mipmaps for both pow2 and NPOT rgba16float RTs while keeping r16float on render passes', () => {
    const { device, log } = makeMockDevice();
    const mgr = new CustomShaderManager(device, {});

    // 1. NPOT rgba16float (e.g. PlanarReflection 960x540): 1 compute pass, 0 mip render passes!
    const reflRT = new THREE.WebGLRenderTarget(960, 540, {
      type: THREE.HalfFloatType,
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
      depthBuffer: false,
    });
    const reflRec = mgr._ensureRenderTargetGpu(reflRT);
    assert.equal(reflRec.colorComputeMip[0], 2, 'NPOT rgba16float must select NPOT bilinear compute mipmap mode (2)');
    assert.ok((reflRec.colorTextures[0].usage & GPUTextureUsage.STORAGE_BINDING) !== 0);
    mgr.renderToRenderTarget(reflRT, [], new THREE.Color(0, 0, 0), 0, 0, false, { autoClear: true });
    assert.equal(log.renderPasses.length, 1, 'NPOT rgba16float mipmaps must NOT open extra render passes');
    assert.equal(log.computePasses.length, 1, 'NPOT rgba16float mipmaps must execute inside 1 compute pass');
    assert.equal(log.computePasses[0].dispatches.length, reflRec.mipLevels - 1);

    // 2. Pow2 rgba16float (e.g. OceanSim 256x256): mode 1 (workgroup 4-mip compute shader -> 2 dispatches for 8 mips!)
    const prevRP = log.renderPasses.length;
    const prevCP = log.computePasses.length;
    const simRT = new THREE.WebGLRenderTarget(256, 256, {
      type: THREE.HalfFloatType,
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
      depthBuffer: false,
    });
    const simRec = mgr._ensureRenderTargetGpu(simRT);
    assert.equal(simRec.colorComputeMip[0], 1, 'Pow2 rgba16float must select workgroup 4-mip compute mode (1)');
    mgr.renderToRenderTarget(simRT, [], new THREE.Color(0, 0, 0), 0, 0, false, { autoClear: true });
    assert.equal(log.renderPasses.length, prevRP + 1);
    assert.equal(log.computePasses.length, prevCP + 1);
    assert.equal(log.computePasses[prevCP].dispatches.length, 2, '256x256 (8 mip levels) needs only 2 workgroup dispatches');

    // 3. r16float (e.g. Caustics 512x512): WebGPU 1.0 forbids STORAGE_BINDING on r16float -> mode 0 render-pass mips!
    const caustRT = new THREE.WebGLRenderTarget(512, 512, {
      format: THREE.RedFormat,
      type: THREE.HalfFloatType,
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
      depthBuffer: false,
    });
    const caustRec = mgr._ensureRenderTargetGpu(caustRT);
    assert.equal(caustRec.colorComputeMip[0], 0, 'r16float must NOT request STORAGE_BINDING in baseline WebGPU 1.0');
    assert.equal(caustRec.colorTextures[0].usage & GPUTextureUsage.STORAGE_BINDING, 0);
    mgr.dispose();
  });

  it('flushes readRenderTargetPixelsAsync immediately mid-frame (preserving UBO cursor) and pools staging buffers', async () => {
    const { device, log } = makeMockDevice();
    const mgr = new CustomShaderManager(device, {});

    const queryRT = new THREE.WebGLRenderTarget(16, 2, {
      type: THREE.FloatType,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      generateMipmaps: false,
    });
    mgr.renderToRenderTarget(queryRT, [], new THREE.Color(0, 0, 0), 1, 0, false, { autoClear: true });
    mgr._uboRingCursor = 1024;
    const submitsBefore = log.submits;
    const bufsBefore = log.createdBuffers.length;

    const out1 = new Float32Array(16 * 2 * 4);
    await mgr.readRenderTargetPixelsAsync(queryRT, 0, 0, 16, 2, out1);
    assert.equal(log.submits, submitsBefore + 1, 'readRenderTargetPixelsAsync must flush immediately mid-frame');
    assert.equal(mgr._uboRingCursor, 1024, 'mid-frame flush must NOT reset _uboRingCursor');
    assert.equal(log.createdBuffers.length, bufsBefore + 1, 'allocates 1 staging buffer on first readback');
    // Non-flipY texture flips rows (row 1 from GPU becomes bottom row 0 in WebGL coordinates)
    assert.equal(out1[0], 101);
    assert.equal(out1[16 * 4], 1);

    // Second readback reuses the pooled staging buffer (ZERO new GPUBuffer allocations!)
    const bufsAfter1 = log.createdBuffers.length;
    const out2 = new Float32Array(16 * 2 * 4);
    await mgr.readRenderTargetPixelsAsync(queryRT, 0, 0, 16, 2, out2);
    assert.equal(log.createdBuffers.length, bufsAfter1, 'second readback of identical size must reuse pooled staging buffer');
    assert.equal(out2[0], 101);

    // dispose() destroys all pooled staging buffers cleanly
    const pooledBuf = log.createdBuffers[bufsBefore];
    mgr.dispose();
    assert.equal(pooledBuf.destroyed, true);
  });

  it('passes honest premultipliedAlpha to copyExternalImageToTexture and routes single-quad offscreen fast path cleanly', () => {
    const { device, log } = makeMockDevice();
    const mgr = new CustomShaderManager(device, {});

    // 1. Honest premultipliedAlpha forwarding on external HTML/ImageBitmap textures
    const origBitmap = globalThis.ImageBitmap;
    class MockBitmap { constructor(w, h) { this.width = w; this.height = h; } }
    globalThis.ImageBitmap = MockBitmap;
    try {
      const img = new MockBitmap(4, 4);
      const tFalse = new THREE.Texture(img);
      tFalse.premultiplyAlpha = false;
      mgr._uploadThreeTexture(tFalse);
      const tTrue = new THREE.Texture(img);
      tTrue.premultiplyAlpha = true;
      mgr._uploadThreeTexture(tTrue);
      assert.equal(log.copyExtCalls.length, 2);
      assert.equal(log.copyExtCalls[0].dst.premultipliedAlpha, false);
      assert.equal(log.copyExtCalls[1].dst.premultipliedAlpha, true);
    } finally {
      if (origBitmap === undefined) delete globalThis.ImageBitmap;
      else globalThis.ImageBitmap = origBitmap;
    }

    // 2. WebGLRenderer._renderOffscreenTarget single-quad fast path skips scene traversal & caches camera inverse
    const r = new THREE.WebGLRenderer();
    let queued = 0, renderedRt = 0;
    r._customPassMgr = {
      queueObject() { queued++; return { mat: {}, compiled: {} }; },
      renderToRenderTarget() { renderedRt++; },
    };
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const quadMesh = new THREE.Mesh(geom, new THREE.RawShaderMaterial({ depthTest: false, depthWrite: false }));
    const quadScene = new THREE.Scene();
    quadScene.add(quadMesh);
    let traversed = false;
    quadScene.traverseVisible = () => { traversed = true; };
    const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const rt = new THREE.WebGLRenderTarget(64, 64, { depthBuffer: false });

    r._renderOffscreenTarget(quadScene, cam, rt);
    assert.equal(traversed, false, 'single-quad RawShaderMaterial offscreen pass must bypass scene.traverseVisible');
    assert.equal(queued, 1);
    assert.equal(renderedRt, 1);
    assert.equal(cam._g4InvVer, cam._worldVersion);

    r._customPassMgr = null;
    r.dispose();
    mgr.dispose();
  });
});
