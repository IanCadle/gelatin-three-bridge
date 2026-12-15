// Three.js KTX2Loader hook adapter — Gelatin's @gelatin/engine/gltf handles native KTX2/BC7/ASTC/ETC2/Zstd directly.
import { DefaultLoadingManager } from '../../textures.mjs';

export class KTX2Loader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.transcoderPath = '';
    this.workerLimit = 4;
    this.workerConfig = { astcSupported: false, etc1Supported: false, etc2Supported: false, dxtSupported: true, bptcSupported: true, pvrtcSupported: false };
    this._customTranscoder = null;
  }
  setTranscoderPath(path) { this.transcoderPath = path ?? ''; return this; }
  setWorkerLimit(n) { this.workerLimit = Math.max(1, n | 0); return this; }
  setTranscoder(fn) { this._customTranscoder = fn; return this; }
  detectSupport(renderer) {
    if (renderer?.hasFeature) {
      this.workerConfig.bptcSupported = renderer.hasFeature('texture-compression-bc');
      this.workerConfig.dxtSupported = renderer.hasFeature('texture-compression-bc');
      this.workerConfig.etc2Supported = renderer.hasFeature('texture-compression-etc2');
      this.workerConfig.astcSupported = renderer.hasFeature('texture-compression-astc');
    }
    return this;
  }
  detectSupportAsync(renderer) { return Promise.resolve(this.detectSupport(renderer)); }
  transcode(bytes, info) {
    if (typeof this._customTranscoder === 'function') return this._customTranscoder(bytes, info);
    return null;
  }
  dispose() { return this; }
}
