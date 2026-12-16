// Three.js r187 LineSegmentsGeometry backed by Gelatin RibbonLineDrawer.
import { BufferGeometry, Float32BufferAttribute } from '../../geometry.mjs';
import { Box3, Sphere, Vector3 } from '../../math.mjs';

export class LineSegmentsGeometry extends BufferGeometry {
  constructor() {
    super();
    this.isLineSegmentsGeometry = true;
    this.type = 'LineSegmentsGeometry';
    this._positions = new Float32Array(0);
    this._colors = null;
  }

  setPositions(array) {
    const arr = array instanceof Float32Array ? array : new Float32Array(array);
    this._positions = arr;
    const segCount = Math.floor(arr.length / 6);
    const start = new Float32Array(segCount * 3);
    const end = new Float32Array(segCount * 3);
    for (let i = 0; i < segCount; i++) {
      const s = i * 6, d = i * 3;
      start[d] = arr[s]; start[d + 1] = arr[s + 1]; start[d + 2] = arr[s + 2];
      end[d] = arr[s + 3]; end[d + 1] = arr[s + 4]; end[d + 2] = arr[s + 5];
    }
    this.setAttribute('position', new Float32BufferAttribute(arr, 3));
    this.setAttribute('instanceStart', new Float32BufferAttribute(start, 3));
    this.setAttribute('instanceEnd', new Float32BufferAttribute(end, 3));
    this.computeBoundingBox();
    this.computeBoundingSphere();
    return this;
  }

  setColors(array) {
    const arr = array instanceof Float32Array ? array : new Float32Array(array);
    this._colors = arr;
    const segCount = Math.floor(arr.length / 6);
    const start = new Float32Array(segCount * 3);
    const end = new Float32Array(segCount * 3);
    for (let i = 0; i < segCount; i++) {
      const s = i * 6, d = i * 3;
      start[d] = arr[s]; start[d + 1] = arr[s + 1]; start[d + 2] = arr[s + 2];
      end[d] = arr[s + 3]; end[d + 1] = arr[s + 4]; end[d + 2] = arr[s + 5];
    }
    this.setAttribute('color', new Float32BufferAttribute(arr, 3));
    this.setAttribute('instanceColorStart', new Float32BufferAttribute(start, 3));
    this.setAttribute('instanceColorEnd', new Float32BufferAttribute(end, 3));
    return this;
  }

  fromWireframeGeometry(geometry) {
    if (geometry?.attributes?.position) this.setPositions(geometry.attributes.position.array);
    return this;
  }

  fromEdgesGeometry(geometry) {
    if (geometry?.attributes?.position) this.setPositions(geometry.attributes.position.array);
    return this;
  }

  fromLineSegments(lineSegments) {
    const geom = lineSegments?.geometry;
    if (geom?.attributes?.position) this.setPositions(geom.attributes.position.array);
    if (geom?.attributes?.color) this.setColors(geom.attributes.color.array);
    return this;
  }

  computeBoundingBox() {
    if (!this.boundingBox) this.boundingBox = new Box3();
    const pos = this.attributes.position;
    if (pos && pos.count > 0) this.boundingBox.setFromBufferAttribute(pos);
    else this.boundingBox.makeEmpty();
  }

  computeBoundingSphere() {
    if (!this.boundingSphere) this.boundingSphere = new Sphere();
    this.computeBoundingBox();
    if (!this.boundingBox.isEmpty()) {
      const center = this.boundingBox.getCenter(new Vector3());
      let maxR2 = 0;
      const pos = this.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const dx = pos.getX(i) - center.x, dy = pos.getY(i) - center.y, dz = pos.getZ(i) - center.z;
        const r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > maxR2) maxR2 = r2;
      }
      this.boundingSphere.set(center, Math.sqrt(maxR2));
    } else {
      this.boundingSphere.makeEmpty();
    }
  }
}
