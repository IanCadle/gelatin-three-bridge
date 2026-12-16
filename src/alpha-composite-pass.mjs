// Premultiplied-alpha swapchain blit for Three.js `WebGLRenderer({ alpha: true })` transparent canvas backdrops.
// Reads Gelatin's HDR color buffer (rgba16float, where fs_sky writes alpha = 0 and transparent passes accumulate
// premultiplied RGBA) and outputs exact WebGPU premultiplied alpha so CSS behind the canvas shows through.
import { NoToneMapping } from './constants.mjs';

const ALPHA_BLIT_WGSL = /* wgsl */ `
struct AlphaParams { flags: vec4f }; // x: isNoTone, y: hasFastOpaque, z: exposure, w: 0
@group(0) @binding(0) var hdrTex: texture_2d<f32>;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var<uniform> u_p: AlphaParams;

@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  return vec4f(p, 0.0, 1.0);
}

fn linToSrgb(c: vec3f) -> vec3f {
  let x = clamp(c, vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(max(x, vec3f(1e-6)), vec3f(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3f(0.0031308));
}

fn neutralTm(c: vec3f) -> vec3f {
  var x = max(c, vec3f(0.0));
  let mn = min(x.r, min(x.g, x.b));
  let ofs = select(0.04, mn - 6.25 * mn * mn, mn < 0.08);
  x -= vec3f(ofs);
  let pk = max(x.r, max(x.g, x.b));
  if (pk >= 0.76) {
    let d = 0.24;
    let np = 1.0 - d * d / (pk + d - 0.76);
    x *= np / pk;
    let g = 1.0 - 1.0 / (0.15 * (pk - np) + 1.0);
    x = mix(x, vec3f(np), g);
  }
  return clamp(x, vec3f(0.0), vec3f(1.0));
}

@fragment fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let coord = vec2i(pos.xy);
  let raw = textureLoad(hdrTex, coord, 0);
  let d = textureLoad(depthTex, coord, 0);
  let isNoTone = u_p.flags.x > 0.5;
  let hasFast = u_p.flags.y > 0.5;
  var outA = clamp(raw.a, 0.0, 1.0);
  if (hasFast && d > 0.0) {
    outA = 1.0;
  }
  if (outA <= 1e-4) {
    return vec4f(0.0, 0.0, 0.0, 0.0);
  }
  if (isNoTone) {
    // Custom shaders already wrote premultiplied sRGB when NoToneMapping is active.
    let rgb = clamp(raw.rgb, vec3f(0.0), vec3f(outA));
    return vec4f(rgb, outA);
  }
  // Tone-mapped path: un-premultiply -> tone map + sRGB OETF -> re-premultiply!
  let unpre = max(raw.rgb / max(outA, 1e-4), vec3f(0.0)) * u_p.flags.z;
  let srgb = linToSrgb(neutralTm(unpre));
  return vec4f(srgb * outA, outA);
}
`;

export class AlphaCompositePass {
  constructor() {
    this._device = null;
    this._bgl = null;
    this._pipe = null;
    this._fmt = null;
    this._ubo = null;
    this._uboData = new Float32Array(4);
    this._cachedBg = null;
    this._cachedHdrView = null;
    this._cachedDepthView = null;
    this._fallbackDepthTex = null;
    this._fallbackDepthView = null;
  }

  _ensure(device, swapFormat) {
    if (this._device === device && this._pipe && this._fmt === swapFormat) return;
    this._device = device;
    this._fmt = swapFormat;
    if (!this._fallbackDepthTex) {
      this._fallbackDepthTex = device.createTexture({
        size: [1, 1, 1],
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this._fallbackDepthView = this._fallbackDepthTex.createView({ dimension: '2d' });
    }
    this._bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    const mod = device.createShaderModule({ code: ALPHA_BLIT_WGSL });
    this._pipe = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
      vertex: { module: mod, entryPoint: 'vs_main' },
      fragment: { module: mod, entryPoint: 'fs_main', targets: [{ format: swapFormat }] },
      primitive: { topology: 'triangle-list' },
    });
    this._ubo = device.createBuffer({ label: 'g4-bridge-alpha-composite-ubo', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._cachedBg = null;
  }

  encode(device, g4Renderer, toneMapping, exposure, hasFastOpaque) {
    const rt = g4Renderer?._rt;
    const hdrView = rt?.hv;
    if (!hdrView || !g4Renderer?.context) return false;

    const swapFmt = g4Renderer.swapFormat || 'bgra8unorm';
    this._ensure(device, swapFmt);
    const depthView = rt?.odv ?? (g4Renderer?._settings?.msaa === 1 ? rt?.dv : null) ?? this._fallbackDepthView;

    this._uboData[0] = toneMapping === NoToneMapping ? 1.0 : 0.0;
    this._uboData[1] = (hasFastOpaque && depthView !== this._fallbackDepthView) ? 1.0 : 0.0;
    this._uboData[2] = exposure ?? 1.0;
    this._uboData[3] = 0.0;
    device.queue.writeBuffer(this._ubo, 0, this._uboData);

    if (!this._cachedBg || this._cachedHdrView !== hdrView || this._cachedDepthView !== depthView) {
      this._cachedHdrView = hdrView;
      this._cachedDepthView = depthView;
      this._cachedBg = device.createBindGroup({
        layout: this._bgl,
        entries: [
          { binding: 0, resource: hdrView },
          { binding: 1, resource: depthView },
          { binding: 2, resource: { buffer: this._ubo } },
        ],
      });
    }

    const swapView = g4Renderer.context.getCurrentTexture().createView();
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: swapView,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(this._pipe);
    pass.setBindGroup(0, this._cachedBg);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
    return true;
  }

  dispose() {
    try { this._ubo?.destroy(); } catch {}
    try { this._fallbackDepthTex?.destroy(); } catch {}
    this._ubo = null;
    this._fallbackDepthTex = null;
    this._fallbackDepthView = null;
    this._pipe = null;
    this._cachedBg = null;
  }
}
