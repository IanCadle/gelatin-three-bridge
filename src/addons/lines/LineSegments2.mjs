// Three.js r187 LineSegments2 backed by Gelatin RibbonLineDrawer.
import { Mesh } from '../../scene-graph.mjs';
import { LineSegmentsGeometry } from './LineSegmentsGeometry.mjs';
import { LineMaterial } from './LineMaterial.mjs';

export class LineSegments2 extends Mesh {
  constructor(geometry = new LineSegmentsGeometry(), material = new LineMaterial({ color: 0xffffff })) {
    super(geometry, material);
    this.isLineSegments2 = true;
    this.type = 'LineSegments2';
  }

  computeLineDistances() {
    const start = this.geometry?.attributes?.instanceStart;
    const end = this.geometry?.attributes?.instanceEnd;
    if (!start || !end) return this;
    const n = Math.min(start.count, end.count);
    const dStart = new Float32Array(n);
    const dEnd = new Float32Array(n);
    let dist = 0;
    for (let i = 0; i < n; i++) {
      dStart[i] = dist;
      const dx = end.getX(i) - start.getX(i);
      const dy = end.getY(i) - start.getY(i);
      const dz = end.getZ(i) - start.getZ(i);
      dist += Math.hypot(dx, dy, dz);
      dEnd[i] = dist;
    }
    this._lineDistances = { start: dStart, end: dEnd };
    return this;
  }
}
