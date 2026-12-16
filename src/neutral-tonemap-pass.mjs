// Exact Three.js r187 NeutralToneMapping (Khronos PBR Neutral) + sRGB OETF pass for Gelatin's HDR target.
// Ensures NeutralToneMapping outputs identical sRGB luminance/chroma to Three.js WebGL/WebGPU OutputPass.

const NEUTRAL_TM_WGSL = /* wgsl */ `
struct NeutralParams {
  exposure: f32,
  _p0: f32,
  _p1: f32,
  _p2: f32,
};

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSamp: sampler;
@group(0) @binding(2) var<uniform> params: NeutralParams;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  var o: VsOut;
  o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  o.uv = vec2<f32>(x, y);
  return o;
}

fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(v * 12.92, pow(v, vec3<f32>(1.0 / 2.4)) * 1.055 - vec3<f32>(0.055), v > vec3<f32>(0.0031308));
}

fn threeNeutralToneMapping(colorIn: vec3<f32>, exposure: f32) -> vec3<f32> {
  var color = max(colorIn * exposure, vec3<f32>(0.0));
  let startCompression: f32 = 0.8 - 0.04;
  let desaturation: f32 = 0.15;
  let x = min(color.r, min(color.g, color.b));
  let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
  color -= vec3<f32>(offset);
  let peak = max(color.r, max(color.g, color.b));
  if (peak >= startCompression) {
    let d = 1.0 - startCompression;
    let newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    color = mix(color, vec3<f32>(newPeak), g);
  }
  return linearToSrgb(color);
}

@fragment
fn fs_main(inF: VsOut) -> @location(0) vec4<f32> {
  let s = textureSampleLevel(srcTex, srcSamp, inF.uv, 0.0);
  return vec4<f32>(threeNeutralToneMapping(s.rgb, params.exposure), s.a);
}
`;

export class NeutralToneMapPass {
  constructor() {
    this._device = null;
    this._pipe = null;
    this._bgl = null;
    this._samp = null;
    this._ubo = null;
    this._uboData = new Float32Array(4);
    this._scratch = null;
    this._scratchView = null;
    this._bg = null;
    this._w = 0;
    this._h = 0;
  }

  _ensureInit(device, w, h, fmt) {
    if (this._device !== device || !this._pipe) {
      this._device = device;
      const mod = device.createShaderModule({ code: NEUTRAL_TM_WGSL });
      this._bgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ],
      });
      this._pipe = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: { module: mod, entryPoint: 'vs_main' },
        fragment: { module: mod, entryPoint: 'fs_main', targets: [{ format: fmt }] },
      });
      this._samp = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });
      this._ubo = device.createBuffer({ label: 'g4-bridge-neutral-tm-ubo', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this._w = 0;
      this._h = 0;
    }
    if (this._w !== w || this._h !== h || !this._scratch) {
      const oldScratch = this._scratch;
      if (oldScratch) {
        const done = device?.queue?.onSubmittedWorkDone?.();
        if (done && typeof done.then === 'function') {
          done.then(() => { try { oldScratch.destroy(); } catch {} }, () => { try { oldScratch.destroy(); } catch {} });
        } else {
          try { oldScratch.destroy(); } catch {}
        }
      }
      this._w = w;
      this._h = h;
      this._scratch = device.createTexture({
        size: [w, h, 1],
        format: fmt,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this._scratchView = this._scratch.createView();
      this._bg = device.createBindGroup({
        layout: this._bgl,
        entries: [
          { binding: 0, resource: this._scratchView },
          { binding: 1, resource: this._samp },
          { binding: 2, resource: { buffer: this._ubo } },
        ],
      });
    }
  }

  encode(device, encoder, targets, exposure = 1.0) {
    const hdr = targets?.colorTexture;
    const hdrView = targets?.colorView;
    if (!device || !encoder || !hdr || !hdrView || targets?.isDirectSwapchain) return;
    const w = (targets.width || hdr.width) | 0;
    const h = (targets.height || hdr.height) | 0;
    if (w < 1 || h < 1) return;
    const fmt = hdr.format || 'rgba16float';
    this._ensureInit(device, w, h, fmt);

    this._uboData[0] = exposure;
    device.queue.writeBuffer(this._ubo, 0, this._uboData);
    encoder.copyTextureToTexture({ texture: hdr }, { texture: this._scratch }, [w, h, 1]);

    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: hdrView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(this._pipe);
    pass.setBindGroup(0, this._bg);
    pass.draw(3);
    pass.end();
  }

  dispose() {
    try { this._scratch?.destroy(); } catch {}
    try { this._ubo?.destroy(); } catch {}
    this._scratch = null;
    this._scratchView = null;
    this._ubo = null;
    this._bg = null;
    this._pipe = null;
    this._device = null;
  }
}
