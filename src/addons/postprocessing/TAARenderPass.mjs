// Three.js TAARenderPass -> routes directly into Gelatin's native Halton-jittered motion-vector TAA pass!
import { RenderPass } from './RenderPass.mjs';

export class TAARenderPass extends RenderPass {
  constructor(scene, camera, clearColor = null, clearAlpha = null) {
    super(scene, camera, null, clearColor, clearAlpha);
    this.isTAARenderPass = true;
    this.sampleLevel = 4;
    this.accumulate = false;
  }

  _applyToGelatinRenderer(renderer) {
    if (renderer?._nativePostFx) renderer._nativePostFx.taa = true;
  }
}
