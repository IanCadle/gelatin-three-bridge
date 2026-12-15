// Extruded 3D TextGeometry compatible with Three.js r187 `three/addons/geometries/TextGeometry.js`.
import { ExtrudeGeometry } from '../../geometry.mjs';

export class TextGeometry extends ExtrudeGeometry {
  constructor(text, parameters = {}) {
    const font = parameters.font;
    if (!font || typeof font.generateShapes !== 'function') {
      super([]);
      this.type = 'TextGeometry';
      this.parameters = { text, parameters };
      return;
    }

    const size = parameters.size !== undefined ? parameters.size : 100;
    const shapes = font.generateShapes(text, size);

    const extrudeOpts = {
      ...parameters,
      depth: parameters.depth !== undefined ? parameters.depth : (parameters.height !== undefined ? parameters.height : 50),
      bevelThickness: parameters.bevelThickness !== undefined ? parameters.bevelThickness : 10,
      bevelSize: parameters.bevelSize !== undefined ? parameters.bevelSize : 8,
      bevelEnabled: parameters.bevelEnabled !== undefined ? parameters.bevelEnabled : false,
    };

    super(shapes, extrudeOpts);
    this.type = 'TextGeometry';
    this.parameters = { text, parameters };
  }
}
