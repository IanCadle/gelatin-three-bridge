// Three.js RenderPass -> renders the primary scene directly on Gelatin's fast path.
import { Pass } from './Pass.mjs';

export class RenderPass extends Pass {
  constructor(scene, camera, overrideMaterial = null, clearColor = null, clearAlpha = null) {
    super();
    this.isRenderPass = true;
    this.scene = scene;
    this.camera = camera;
    this.overrideMaterial = overrideMaterial;
    this.clearColor = clearColor;
    this.clearAlpha = clearAlpha;
    this.clear = true;
    this.clearDepth = false;
    this.needsSwap = false;
  }

  render(renderer) {
    const prevOverride = this.scene?.overrideMaterial;
    if (this.overrideMaterial && this.scene) this.scene.overrideMaterial = this.overrideMaterial;
    renderer?.render?.(this.scene, this.camera);
    if (this.overrideMaterial && this.scene) this.scene.overrideMaterial = prevOverride;
  }
}
