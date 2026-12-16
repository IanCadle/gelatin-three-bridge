// Three.js r187 LineMaterial (wide screen-space / world-space fat line material) backed by Gelatin RibbonLineDrawer.
import { LineBasicMaterial } from '../../materials.mjs';
import { Vector2 } from '../../math.mjs';

export class LineMaterial extends LineBasicMaterial {
  constructor(params = {}) {
    super();
    this.isLineMaterial = true;
    this.type = 'LineMaterial';
    this.linewidth = 1;
    this.worldUnits = false;
    this.dashed = false;
    this.dashScale = 1;
    this.dashSize = 1;
    this.dashOffset = 0;
    this.gapSize = 1;
    this.resolution = new Vector2(1, 1);
    this.alphaToCoverage = false;
    if (params) this.setValues(params);
  }
}
