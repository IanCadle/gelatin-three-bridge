// Three.js SMAAPass routing directly into Gelatin's native anti-aliasing / TAA fast-path.
import { Pass } from './Pass.mjs';

export class SMAAPass extends Pass {
  constructor(width = 1, height = 1) {
    super();
    this.width = width;
    this.height = height;
    this.needsSwap = false;
  }

  setSize(width, height) {
    this.width = width;
    this.height = height;
  }

  _applyToGelatinRenderer(renderer) {
    if (!renderer?._nativePostFx) return;
    // Spatial post-AA marker: match Three.js EffectComposer 1x render target without temporal ghosting on animated foliage
    renderer._nativePostFx.smaa = true;
  }

  render(renderer) {
    this._applyToGelatinRenderer(renderer);
  }
}
