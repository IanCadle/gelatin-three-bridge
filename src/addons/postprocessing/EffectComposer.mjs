// Three.js EffectComposer routing standard bloom/SSAO/SSR/TAA/Output passes directly into Gelatin's native GPU post-FX!
import { HalfFloatType, RGBAFormat } from '../../constants.mjs';
import { Clock } from '../../math.mjs';
import { WebGLRenderTarget } from '../../renderer.mjs';

export class EffectComposer {
  constructor(renderer, renderTarget = null) {
    this.renderer = renderer;
    const size = renderer?.getSize?.() ?? { x: 300, y: 150 };
    this._pixelRatio = renderer?.getPixelRatio?.() ?? 1;
    this._width = size.x ?? size.width ?? 300;
    this._height = size.y ?? size.height ?? 150;
    this.renderTarget1 = renderTarget ?? new WebGLRenderTarget(this._width * this._pixelRatio, this._height * this._pixelRatio, { format: RGBAFormat, type: HalfFloatType });
    this.renderTarget2 = this.renderTarget1.clone();
    this.writeBuffer = this.renderTarget1;
    this.readBuffer = this.renderTarget2;
    this.renderToScreen = true;
    this.passes = [];
    this.clock = new Clock();
  }

  swapBuffers() {
    const tmp = this.readBuffer;
    this.readBuffer = this.writeBuffer;
    this.writeBuffer = tmp;
  }

  addPass(pass) {
    this.passes.push(pass);
    pass.setSize?.(this._width * this._pixelRatio, this._height * this._pixelRatio);
  }

  insertPass(pass, index) {
    this.passes.splice(index, 0, pass);
    pass.setSize?.(this._width * this._pixelRatio, this._height * this._pixelRatio);
  }

  removePass(pass) {
    const i = this.passes.indexOf(pass);
    if (i !== -1) this.passes.splice(i, 1);
  }

  isLastEnabledPass(passIndex) {
    for (let i = passIndex + 1; i < this.passes.length; i++) {
      if (this.passes[i].enabled) return false;
    }
    return true;
  }

  setSize(width, height) {
    this._width = width;
    this._height = height;
    const ew = Math.max(1, Math.round(width * this._pixelRatio));
    const eh = Math.max(1, Math.round(height * this._pixelRatio));
    this.renderTarget1.setSize(ew, eh);
    this.renderTarget2.setSize(ew, eh);
    for (const p of this.passes) p.setSize?.(ew, eh);
  }

  setPixelRatio(r) {
    this._pixelRatio = r;
    this.setSize(this._width, this._height);
  }

  render(deltaTime) {
    const dt = deltaTime ?? this.clock.getDelta();
    const r = this.renderer;
    // Reset native post-FX flags before collecting active Gelatin-native passes
    if (r?._nativePostFx) {
      r._nativePostFx.bloomStrength = 0;
      r._nativePostFx.bloomThreshold = 1.0;
      r._nativePostFx.ssao = false;
      r._nativePostFx.ssr = false;
      r._nativePostFx.taa = false;
      r._nativePostFx.smaa = false;
      r._nativePostFx.unrealBloomPass = null;
      r._nativePostFx.selection = null;
    }

    // 1. Collect all native Gelatin post-FX passes first so the single scene render uses them natively!
    for (const pass of this.passes) {
      if (!pass.enabled) continue;
      if (pass._applyToGelatinRenderer) pass._applyToGelatinRenderer(r);
    }
    r?._flushNativePost?.();

    // 2. Execute RenderPass (main scene) + any non-native custom ShaderPasses
    for (let i = 0; i < this.passes.length; i++) {
      const pass = this.passes[i];
      if (!pass.enabled) continue;
      pass.renderToScreen = this.renderToScreen && this.isLastEnabledPass(i);
      pass.render(r, this.writeBuffer, this.readBuffer, dt, false);
      if (pass.needsSwap) this.swapBuffers();
    }
  }

  dispose() {
    this.renderTarget1.dispose();
    this.renderTarget2.dispose();
    for (const p of this.passes) p.dispose?.();
  }
}
