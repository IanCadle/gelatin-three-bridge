// Three.js SSAOPass -> routes directly into Gelatin's native compute GTAO/SSAO pass!
import { Pass } from './Pass.mjs';

export class SSAOPass extends Pass {
  static OUTPUT = { Default: 0, SSAO: 1, Blur: 2, Depth: 3, Normal: 4 };

  constructor(scene, camera, width = 512, height = 512) {
    super();
    this.isSSAOPass = true;
    this.scene = scene;
    this.camera = camera;
    this.width = width;
    this.height = height;
    this.kernelRadius = 8;
    this.minDistance = 0.005;
    this.maxDistance = 0.1;
    this.output = SSAOPass.OUTPUT.Default;
    this.needsSwap = false;
  }

  _applyToGelatinRenderer(renderer) {
    if (renderer?._nativePostFx) renderer._nativePostFx.ssao = true;
  }

  setSize(width, height) { this.width = width; this.height = height; }
  render() {}
}
