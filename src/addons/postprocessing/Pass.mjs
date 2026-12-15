// Base Pass & FullScreenQuad for Three.js EffectComposer postprocessing.
import { BufferGeometry, Float32BufferAttribute } from '../../geometry.mjs';
import { Mesh, OrthographicCamera } from '../../scene-graph.mjs';

export class Pass {
  constructor() {
    this.isPass = true;
    this.enabled = true;
    this.needsSwap = true;
    this.clear = false;
    this.renderToScreen = false;
  }
  setSize(_width, _height) {}
  render(_renderer, _writeBuffer, _readBuffer, _deltaTime, _maskActive) {}
  dispose() {}
}

export class FullScreenQuad {
  constructor(material = null) {
    const geom = new BufferGeometry();
    geom.setAttribute('position', new Float32BufferAttribute([-1, 3, 0, -1, -1, 0, 3, -1, 0], 3));
    geom.setAttribute('uv', new Float32BufferAttribute([0, 2, 0, 0, 2, 0], 2));
    this._mesh = new Mesh(geom, material);
    this._camera = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  }
  get material() { return this._mesh.material; }
  set material(v) { this._mesh.material = v; }
  render(renderer) { renderer?._recordQuadPass?.(this); }
  dispose() { this._mesh.geometry.dispose(); }
}
