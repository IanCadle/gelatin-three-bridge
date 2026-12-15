// Three.js r187-exact 5-mip Separable Gaussian UnrealBloomPass (+ optional exact Three.js AgXToneMapping + sRGB)
// executed natively on WebGPU inside Gelatin's HDR frame graph (`preLightingHook`) — zero extra submit, zero per-frame GC!
import { Vector2 } from '../../math.mjs';
import { Pass } from './Pass.mjs';

const KERNEL_SIZES = [6, 10, 14, 18, 22]; // Exact Three.js r187 UnrealBloomPass kernelSizeArray
const BLOOM_FACTORS = [1.0, 0.8, 0.6, 0.4, 0.2];
const MAX_PAIRS = 11; // ceil((22 - 1) / 2)

const BLOOM_QUAD_VS = /* wgsl */ `
struct QuadOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs_quad(@builtin(vertex_index) vi: u32) -> QuadOut {
  let x = f32((vi << 1u) & 2u);
  let y = f32(vi & 2u);
  return QuadOut(vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2f(x, y));
}
`;

const HIGH_PASS_WGSL = `${BLOOM_QUAD_VS}
struct HighPassU { threshold: f32, smoothWidth: f32, pad0: f32, pad1: f32 };
@group(0) @binding(0) var<uniform> u: HighPassU;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@fragment fn fs_highpass(i: QuadOut) -> @location(0) vec4f {
  let texel = max(textureSampleLevel(srcTex, linSamp, i.uv, 0.0).rgb, vec3f(0.0));
  let v = dot(texel, vec3f(0.2126, 0.7152, 0.0722));
  let alpha = smoothstep(u.threshold, u.threshold + u.smoothWidth, v);
  return vec4f(texel * alpha, 1.0);
}
`;

const BLUR_WGSL = `${BLOOM_QUAD_VS}
struct BlurU {
  dirInvSize: vec2f,
  centerWeight: f32,
  pairCount: f32,
  taps: array<vec4f, ${MAX_PAIRS}>,
};
@group(0) @binding(0) var<uniform> u: BlurU;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@fragment fn fs_blur(i: QuadOut) -> @location(0) vec4f {
  var sum = textureSampleLevel(srcTex, linSamp, i.uv, 0.0).rgb * u.centerWeight;
  let n = u32(u.pairCount);
  for (var k = 0u; k < n; k++) {
    let tap = u.taps[k];
    let off = u.dirInvSize * tap.x;
    let s1 = textureSampleLevel(srcTex, linSamp, i.uv + off, 0.0).rgb;
    let s2 = textureSampleLevel(srcTex, linSamp, i.uv - off, 0.0).rgb;
    sum += (s1 + s2) * tap.y;
  }
  return vec4f(sum, 1.0);
}
`;

// Additive bloom composite (linear HDR in -> linear HDR add)
const COMPOSITE_ADD_WGSL = `${BLOOM_QUAD_VS}
struct CompU { strength: f32, radius: f32, exposure: f32, pad0: f32 };
@group(0) @binding(0) var<uniform> u: CompU;
@group(0) @binding(1) var b0: texture_2d<f32>;
@group(0) @binding(2) var b1: texture_2d<f32>;
@group(0) @binding(3) var b2: texture_2d<f32>;
@group(0) @binding(4) var b3: texture_2d<f32>;
@group(0) @binding(5) var b4: texture_2d<f32>;
@group(0) @binding(6) var linSamp: sampler;
fn lerpBloomFactor(f: f32, r: f32) -> f32 { return mix(f, 1.2 - f, r); }
@fragment fn fs_composite(i: QuadOut) -> @location(0) vec4f {
  let bloom = 3.0 * u.strength * (
    lerpBloomFactor(${BLOOM_FACTORS[0]}, u.radius) * textureSampleLevel(b0, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[1]}, u.radius) * textureSampleLevel(b1, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[2]}, u.radius) * textureSampleLevel(b2, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[3]}, u.radius) * textureSampleLevel(b3, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[4]}, u.radius) * textureSampleLevel(b4, linSamp, i.uv, 0.0).rgb
  );
  return vec4f(max(bloom, vec3f(0.0)), 0.0);
}
`;

// Exact Three.js r187 UnrealBloom + AgXToneMapping + linearToSrgb fused output composite!
const COMPOSITE_AGX_WGSL = `${BLOOM_QUAD_VS}
struct CompU { strength: f32, radius: f32, exposure: f32, pad0: f32 };
@group(0) @binding(0) var<uniform> u: CompU;
@group(0) @binding(1) var b0: texture_2d<f32>;
@group(0) @binding(2) var b1: texture_2d<f32>;
@group(0) @binding(3) var b2: texture_2d<f32>;
@group(0) @binding(4) var b3: texture_2d<f32>;
@group(0) @binding(5) var b4: texture_2d<f32>;
@group(0) @binding(6) var linSamp: sampler;
@group(0) @binding(7) var sceneTex: texture_2d<f32>;
fn lerpBloomFactor(f: f32, r: f32) -> f32 { return mix(f, 1.2 - f, r); }
fn agxDefaultContrastApprox(x: vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn threeAgxToSrgb(colorIn: vec3f) -> vec3f {
  let c = max(colorIn, vec3f(0.0));
  // Exact Three.js r187 AgXInsetMatrix (column-major in GLSL -> row dots here)
  var v = vec3f(
    dot(vec3f(0.856627153315983, 0.0951212405381588, 0.0482516061458583), c),
    dot(vec3f(0.137318972929847, 0.761241990602591, 0.101439036467562), c),
    dot(vec3f(0.11189821299995, 0.0767994186031903, 0.811302368396859), c)
  );
  v = (clamp(log2(max(v, vec3f(1e-10))), vec3f(-12.47393), vec3f(4.026069)) + 12.47393) / 16.5;
  v = agxDefaultContrastApprox(v);
  // Exact Three.js r187 AgXOutsetMatrix
  let o = max(vec3f(
    dot(vec3f(1.1271005818144368, -0.11060664309660323, -0.016493938717834573), v),
    dot(vec3f(-0.1413297634984383, 1.157823702216272, -0.016493938717834257), v),
    dot(vec3f(-0.14132976349843826, -0.11060664309660294, 1.2519364065950405), v)
  ), vec3f(0.0));
  let lin = pow(o, vec3f(2.2));
  let srgb = select(1.055 * pow(max(lin, vec3f(1e-7)), vec3f(1.0 / 2.4)) - 0.055, lin * 12.92, lin <= vec3f(0.0031308));
  return clamp(srgb, vec3f(0.0), vec3f(1.0));
}
@fragment fn fs_composite_agx(i: QuadOut) -> @location(0) vec4f {
  let raw = textureSampleLevel(sceneTex, linSamp, i.uv, 0.0);
  let bloom = 3.0 * u.strength * (
    lerpBloomFactor(${BLOOM_FACTORS[0]}, u.radius) * textureSampleLevel(b0, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[1]}, u.radius) * textureSampleLevel(b1, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[2]}, u.radius) * textureSampleLevel(b2, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[3]}, u.radius) * textureSampleLevel(b3, linSamp, i.uv, 0.0).rgb +
    lerpBloomFactor(${BLOOM_FACTORS[4]}, u.radius) * textureSampleLevel(b4, linSamp, i.uv, 0.0).rgb
  );
  let hdr = max(raw.rgb, vec3f(0.0)) + max(bloom, vec3f(0.0));
  return vec4f(threeAgxToSrgb(hdr * u.exposure), raw.a);
}
`;

function computeGaussianTaps(kernelRadius) {
  const coeffs = [];
  const sigma = kernelRadius / 3;
  for (let i = 0; i < kernelRadius; i++) {
    coeffs.push((0.39894 * Math.exp((-0.5 * i * i) / (sigma * sigma))) / sigma);
  }
  const offsets = [];
  const weights = [];
  for (let i = 1; i < kernelRadius; i += 2) {
    const wa = coeffs[i];
    const wb = i + 1 < kernelRadius ? coeffs[i + 1] : 0;
    const w = wa + wb;
    offsets.push((i * wa + (i + 1) * wb) / w);
    weights.push(w);
  }
  return { centerWeight: coeffs[0], offsets, weights };
}

class WebGpuUnrealBloom {
  constructor(device) {
    this.device = device;
    this.width = 0;
    this.height = 0;
    this.lastSrcView = null;
    this.lastSceneCopyView = null;
    this.disposed = false;

    this.sampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });

    const hpMod = device.createShaderModule({ code: HIGH_PASS_WGSL });
    const blMod = device.createShaderModule({ code: BLUR_WGSL });
    const cpAddMod = device.createShaderModule({ code: COMPOSITE_ADD_WGSL });
    const cpAgxMod = device.createShaderModule({ code: COMPOSITE_AGX_WGSL });

    this.hpLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.cpAddLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.cpAgxLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    const hpPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [this.hpLayout] });
    const cpAddPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [this.cpAddLayout] });
    const cpAgxPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [this.cpAgxLayout] });

    this.hpPipe = device.createRenderPipeline({
      layout: hpPipeLayout,
      vertex: { module: hpMod, entryPoint: 'vs_quad' },
      fragment: { module: hpMod, entryPoint: 'fs_highpass', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    });
    this.blPipe = device.createRenderPipeline({
      layout: hpPipeLayout,
      vertex: { module: blMod, entryPoint: 'vs_quad' },
      fragment: { module: blMod, entryPoint: 'fs_blur', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    });
    this.cpAddPipe = device.createRenderPipeline({
      layout: cpAddPipeLayout,
      vertex: { module: cpAddMod, entryPoint: 'vs_quad' },
      fragment: {
        module: cpAddMod,
        entryPoint: 'fs_composite',
        targets: [{
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
    this.cpAgxPipe = device.createRenderPipeline({
      layout: cpAgxPipeLayout,
      vertex: { module: cpAgxMod, entryPoint: 'vs_quad' },
      fragment: { module: cpAgxMod, entryPoint: 'fs_composite_agx', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    });

    const UNI = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.hpUniBuf = device.createBuffer({ size: 16, usage: UNI });
    this.cpUniBuf = device.createBuffer({ size: 16, usage: UNI });
    // 10 separable blur slots (5 mips x H/V), 256-byte aligned for WebGPU minUniformBufferOffsetAlignment!
    this.blUniBuf = device.createBuffer({ size: 10 * 256, usage: UNI });
    this._hpTmp = new Float32Array(4);
    this._cpTmp = new Float32Array(4);
    this._lastThr = NaN;
    this._lastStr = NaN;
    this._lastRad = NaN;
    this._lastExp = NaN;

    this.brightTex = null;
    this.brightView = null;
    this.hTex = [];
    this.hView = [];
    this.vTex = [];
    this.vView = [];
    this.hpBg = null;
    this.hBg = [];
    this.vBg = [];
    this.cpAddBg = null;
    this.cpAgxBg = null;
  }

  _freeTargets() {
    this.brightTex?.destroy();
    for (const t of this.hTex) t.destroy();
    for (const t of this.vTex) t.destroy();
    this.brightTex = this.brightView = null;
    this.hTex.length = 0; this.hView.length = 0;
    this.vTex.length = 0; this.vView.length = 0;
    this.hpBg = null; this.hBg.length = 0; this.vBg.length = 0;
    this.cpAddBg = null; this.cpAgxBg = null;
    this.lastSrcView = null; this.lastSceneCopyView = null;
  }

  _ensureSize(w, h) {
    if (this.width === w && this.height === h && this.brightTex) return;
    this._freeTargets();
    this.width = w;
    this.height = h;
    const d = this.device;
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;

    let resx = Math.max(1, Math.round(w / 2));
    let resy = Math.max(1, Math.round(h / 2));
    this.brightTex = d.createTexture({ size: [resx, resy], format: 'rgba16float', usage });
    this.brightView = this.brightTex.createView();

    const blData = new Float32Array((10 * 256) / 4);
    for (let i = 0; i < 5; i++) {
      const ht = d.createTexture({ size: [resx, resy], format: 'rgba16float', usage });
      const vt = d.createTexture({ size: [resx, resy], format: 'rgba16float', usage });
      this.hTex.push(ht); this.hView.push(ht.createView());
      this.vTex.push(vt); this.vView.push(vt.createView());

      const taps = computeGaussianTaps(KERNEL_SIZES[i]);
      const pack = (slot, dx, dy) => {
        const base = slot * 64;
        blData[base + 0] = dx;
        blData[base + 1] = dy;
        blData[base + 2] = taps.centerWeight;
        blData[base + 3] = taps.offsets.length;
        for (let k = 0; k < taps.offsets.length; k++) {
          blData[base + 4 + k * 4] = taps.offsets[k];
          blData[base + 4 + k * 4 + 1] = taps.weights[k];
        }
      };
      pack(i * 2, 1 / resx, 0);
      pack(i * 2 + 1, 0, 1 / resy);

      const inView = i === 0 ? this.brightView : this.vView[i - 1];
      this.hBg.push(d.createBindGroup({
        layout: this.hpLayout,
        entries: [
          { binding: 0, resource: { buffer: this.blUniBuf, offset: i * 2 * 256, size: 192 } },
          { binding: 1, resource: inView },
          { binding: 2, resource: this.sampler },
        ],
      }));
      this.vBg.push(d.createBindGroup({
        layout: this.hpLayout,
        entries: [
          { binding: 0, resource: { buffer: this.blUniBuf, offset: (i * 2 + 1) * 256, size: 192 } },
          { binding: 1, resource: this.hView[i] },
          { binding: 2, resource: this.sampler },
        ],
      }));

      resx = Math.max(1, Math.round(resx / 2));
      resy = Math.max(1, Math.round(resy / 2));
    }
    d.queue.writeBuffer(this.blUniBuf, 0, blData);

    this.cpAddBg = d.createBindGroup({
      layout: this.cpAddLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cpUniBuf } },
        { binding: 1, resource: this.vView[0] },
        { binding: 2, resource: this.vView[1] },
        { binding: 3, resource: this.vView[2] },
        { binding: 4, resource: this.vView[3] },
        { binding: 5, resource: this.vView[4] },
        { binding: 6, resource: this.sampler },
      ],
    });
  }

  encode(encoder, targets, strength, radius, threshold, fusedThreeAgx = false, exposure = 1.0) {
    if (this.disposed || strength <= 0.0001 || !targets?.colorView || targets.isDirectSwapchain) return;
    const w = targets.width | 0, h = targets.height | 0;
    if (w < 2 || h < 2) return;
    this._ensureSize(w, h);

    if (this.lastSrcView !== targets.colorView || !this.hpBg) {
      this.lastSrcView = targets.colorView;
      this.hpBg = this.device.createBindGroup({
        layout: this.hpLayout,
        entries: [
          { binding: 0, resource: { buffer: this.hpUniBuf } },
          { binding: 1, resource: targets.colorView },
          { binding: 2, resource: this.sampler },
        ],
      });
    }

    if (threshold !== this._lastThr) {
      this._lastThr = threshold;
      this._hpTmp[0] = threshold;
      this._hpTmp[1] = 0.01;
      this.device.queue.writeBuffer(this.hpUniBuf, 0, this._hpTmp);
    }
    if (strength !== this._lastStr || radius !== this._lastRad || exposure !== this._lastExp) {
      this._lastStr = strength;
      this._lastRad = radius;
      this._lastExp = exposure;
      this._cpTmp[0] = strength;
      this._cpTmp[1] = radius;
      this._cpTmp[2] = exposure;
      this.device.queue.writeBuffer(this.cpUniBuf, 0, this._cpTmp);
    }

    const runQuad = (view, pipe, bg, loadOp = 'clear') => {
      const p = encoder.beginRenderPass({
        colorAttachments: [{ view, loadOp, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      });
      p.setPipeline(pipe);
      p.setBindGroup(0, bg);
      p.draw(3);
      p.end();
    };

    // 1. High-pass bright extraction
    runQuad(this.brightView, this.hpPipe, this.hpBg, 'clear');
    // 2. 5-mip separable Gaussian H+V blur chain
    for (let i = 0; i < 5; i++) {
      runQuad(this.hView[i], this.blPipe, this.hBg[i], 'clear');
      runQuad(this.vView[i], this.blPipe, this.vBg[i], 'clear');
    }

    // 3. Composite bloom (+ exact Three.js r187 AgXToneMapping + sRGB when fusedThreeAgx is active!)
    if (fusedThreeAgx && targets.colorTexture && targets.opaqueColorTexture && targets.opaqueColorView) {
      encoder.copyTextureToTexture({ texture: targets.colorTexture }, { texture: targets.opaqueColorTexture }, [w, h, 1]);
      if (this.lastSceneCopyView !== targets.opaqueColorView || !this.cpAgxBg) {
        this.lastSceneCopyView = targets.opaqueColorView;
        this.cpAgxBg = this.device.createBindGroup({
          layout: this.cpAgxLayout,
          entries: [
            { binding: 0, resource: { buffer: this.cpUniBuf } },
            { binding: 1, resource: this.vView[0] },
            { binding: 2, resource: this.vView[1] },
            { binding: 3, resource: this.vView[2] },
            { binding: 4, resource: this.vView[3] },
            { binding: 5, resource: this.vView[4] },
            { binding: 6, resource: this.sampler },
            { binding: 7, resource: targets.opaqueColorView },
          ],
        });
      }
      runQuad(targets.colorView, this.cpAgxPipe, this.cpAgxBg, 'clear');
    } else {
      runQuad(targets.colorView, this.cpAddPipe, this.cpAddBg, 'load');
    }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this._freeTargets();
    this.hpUniBuf?.destroy();
    this.cpUniBuf?.destroy();
    this.blUniBuf?.destroy();
  }
}

export class UnrealBloomPass extends Pass {
  constructor(resolution = new Vector2(256, 256), strength = 1, radius = 0.4, threshold = 0.85) {
    super();
    this.isUnrealBloomPass = true;
    this.resolution = resolution instanceof Vector2 ? resolution.clone() : new Vector2(256, 256);
    this.strength = strength;
    this.radius = radius;
    this.threshold = threshold;
    this.needsSwap = false;
    this._gpu = null;
    this._gpuDevice = null;
  }

  _encodeGpu(device, encoder, targets, fusedThreeAgx = false, exposure = 1.0) {
    if (!this.enabled || !device) return;
    if (!this._gpu || this._gpuDevice !== device || this._gpu.disposed) {
      this._gpu?.dispose();
      this._gpu = new WebGpuUnrealBloom(device);
      this._gpuDevice = device;
    }
    this._gpu.encode(
      encoder,
      targets,
      Math.max(0, Number(this.strength) || 0),
      Math.max(0, Math.min(1, Number(this.radius) ?? 0.4)),
      Math.max(0, Number(this.threshold) ?? 0.85),
      fusedThreeAgx,
      exposure,
    );
  }

  _applyToGelatinRenderer(renderer) {
    if (!renderer?._nativePostFx) return;
    const s = Math.max(0, Number(this.strength) || 0);
    // Run exact Three.js 5-mip Gaussian UnrealBloomPass on WebGPU preLightingHook (renderer suppresses Gelatin's 3-mip Kawase pass)
    renderer._nativePostFx.bloomStrength = s;
    renderer._nativePostFx.bloomThreshold = Number(this.threshold) ?? 0.85;
    renderer._nativePostFx.rawBloomStrength = s;
    renderer._nativePostFx.rawBloomThreshold = Number(this.threshold) ?? 0.85;
    renderer._nativePostFx.unrealBloomPass = s > 0.0001 ? this : null;
  }

  setSize(width, height) { this.resolution.set(width, height); }
  render() {}
  dispose() {
    this._gpu?.dispose();
    this._gpu = null;
    this._gpuDevice = null;
  }
}
