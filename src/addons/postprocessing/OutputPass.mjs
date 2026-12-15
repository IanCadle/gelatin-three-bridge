// Three.js OutputPass -> handled natively by Gelatin's AgX / Khronos PBR Neutral tone-mapping & sRGB output!
import { Pass } from './Pass.mjs';

export class OutputPass extends Pass {
  constructor() {
    super();
    this.isOutputPass = true;
    this.needsSwap = false;
  }

  _applyToGelatinRenderer(renderer) {
    if (renderer?._nativePostFx) renderer._nativePostFx.outputToneMapped = true;
  }

  render() {}
}
