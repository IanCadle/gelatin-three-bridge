// Three.js SSRPass -> routes directly into Gelatin's native Hi-Z Screen-Space Reflections pass!
import { Pass } from './Pass.mjs';

export class SSRPass extends Pass {
  static OUTPUT = { Default: 0, SSR: 1, Beauty: 3, Depth: 4, Normal: 5, Metalness: 7 };

  constructor({ renderer = null, scene = null, camera = null, width = 512, height = 512, selects = null } = {}) {
    super();
    this.isSSRPass = true;
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;
    this.width = width;
    this.height = height;
    this.selects = selects;
    this.opacity = 0.5;
    this.maxDistance = 180;
    this.thickness = 0.018;
    this.output = SSRPass.OUTPUT.Default;
    this.needsSwap = false;
  }

  _applyToGelatinRenderer(renderer) {
    if (renderer?._nativePostFx) renderer._nativePostFx.ssr = true;
  }

  setSize(width, height) { this.width = width; this.height = height; }
  render() {}
}
