// Three.js r187 LineGeometry (connected polyline fat-line geometry) backed by Gelatin RibbonLineDrawer.
import { LineSegmentsGeometry } from './LineSegmentsGeometry.mjs';

export class LineGeometry extends LineSegmentsGeometry {
  constructor() {
    super();
    this.isLineGeometry = true;
    this.type = 'LineGeometry';
  }

  setPositions(array) {
    const n = Math.floor((array?.length ?? 0) / 3);
    if (n < 2) return super.setPositions(new Float32Array(0));
    const pairs = new Float32Array((n - 1) * 6);
    for (let i = 0; i < n - 1; i++) {
      const s0 = i * 3, s1 = (i + 1) * 3, d = i * 6;
      pairs[d] = array[s0]; pairs[d + 1] = array[s0 + 1]; pairs[d + 2] = array[s0 + 2];
      pairs[d + 3] = array[s1]; pairs[d + 4] = array[s1 + 1]; pairs[d + 5] = array[s1 + 2];
    }
    return super.setPositions(pairs);
  }

  setColors(array) {
    const n = Math.floor((array?.length ?? 0) / 3);
    if (n < 2) return super.setColors(new Float32Array(0));
    const pairs = new Float32Array((n - 1) * 6);
    for (let i = 0; i < n - 1; i++) {
      const s0 = i * 3, s1 = (i + 1) * 3, d = i * 6;
      pairs[d] = array[s0]; pairs[d + 1] = array[s0 + 1]; pairs[d + 2] = array[s0 + 2];
      pairs[d + 3] = array[s1]; pairs[d + 4] = array[s1 + 1]; pairs[d + 5] = array[s1 + 2];
    }
    return super.setColors(pairs);
  }

  fromLine(line) {
    const geom = line?.geometry;
    if (geom?.attributes?.position) this.setPositions(geom.attributes.position.array);
    if (geom?.attributes?.color) this.setColors(geom.attributes.color.array);
    return this;
  }
}
