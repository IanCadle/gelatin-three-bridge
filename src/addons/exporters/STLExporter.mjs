// STL exporter (ASCII & Binary DataView) compatible with Three.js r187 `three/addons/exporters/STLExporter.js`.
import { Vector3 } from '../../math.mjs';

export class STLExporter {
  parse(scene, options = {}) {
    const binary = Boolean(options.binary);
    const meshes = [];
    let triangleCount = 0;

    scene.updateMatrixWorld?.(true);
    scene.traverse((child) => {
      if (!child.isMesh || !child.geometry?.attributes?.position) return;
      const g = child.geometry;
      const count = g.index ? g.index.count : g.attributes.position.count;
      const tris = Math.floor(count / 3);
      if (tris > 0) {
        meshes.push(child);
        triangleCount += tris;
      }
    });

    const vA = new Vector3(), vB = new Vector3(), vC = new Vector3();
    const cb = new Vector3(), ab = new Vector3();

    if (binary) {
      const buffer = new ArrayBuffer(84 + triangleCount * 50);
      const view = new DataView(buffer);
      view.setUint32(80, triangleCount, true);
      let off = 84;

      const writeTri = (a, b, c) => {
        cb.subVectors(c, b);
        ab.subVectors(a, b);
        cb.cross(ab).normalize();
        view.setFloat32(off, cb.x, true); off += 4;
        view.setFloat32(off, cb.y, true); off += 4;
        view.setFloat32(off, cb.z, true); off += 4;
        view.setFloat32(off, a.x, true); off += 4;
        view.setFloat32(off, a.y, true); off += 4;
        view.setFloat32(off, a.z, true); off += 4;
        view.setFloat32(off, b.x, true); off += 4;
        view.setFloat32(off, b.y, true); off += 4;
        view.setFloat32(off, b.z, true); off += 4;
        view.setFloat32(off, c.x, true); off += 4;
        view.setFloat32(off, c.y, true); off += 4;
        view.setFloat32(off, c.z, true); off += 4;
        view.setUint16(off, 0, true); off += 2;
      };

      for (const mesh of meshes) {
        const g = mesh.geometry;
        const pos = g.attributes.position;
        const idx = g.index;
        const m = mesh.matrixWorld;
        if (idx) {
          for (let i = 0; i + 2 < idx.count; i += 3) {
            vA.fromBufferAttribute(pos, idx.getX(i)).applyMatrix4(m);
            vB.fromBufferAttribute(pos, idx.getX(i + 1)).applyMatrix4(m);
            vC.fromBufferAttribute(pos, idx.getX(i + 2)).applyMatrix4(m);
            writeTri(vA, vB, vC);
          }
        } else {
          for (let i = 0; i + 2 < pos.count; i += 3) {
            vA.fromBufferAttribute(pos, i).applyMatrix4(m);
            vB.fromBufferAttribute(pos, i + 1).applyMatrix4(m);
            vC.fromBufferAttribute(pos, i + 2).applyMatrix4(m);
            writeTri(vA, vB, vC);
          }
        }
      }
      return view;
    }

    const out = ['solid exported'];
    const emitTri = (a, b, c) => {
      cb.subVectors(c, b);
      ab.subVectors(a, b);
      cb.cross(ab).normalize();
      out.push(`  facet normal ${cb.x} ${cb.y} ${cb.z}`);
      out.push('    outer loop');
      out.push(`      vertex ${a.x} ${a.y} ${a.z}`);
      out.push(`      vertex ${b.x} ${b.y} ${b.z}`);
      out.push(`      vertex ${c.x} ${c.y} ${c.z}`);
      out.push('    endloop');
      out.push('  endfacet');
    };

    for (const mesh of meshes) {
      const g = mesh.geometry;
      const pos = g.attributes.position;
      const idx = g.index;
      const m = mesh.matrixWorld;
      if (idx) {
        for (let i = 0; i + 2 < idx.count; i += 3) {
          vA.fromBufferAttribute(pos, idx.getX(i)).applyMatrix4(m);
          vB.fromBufferAttribute(pos, idx.getX(i + 1)).applyMatrix4(m);
          vC.fromBufferAttribute(pos, idx.getX(i + 2)).applyMatrix4(m);
          emitTri(vA, vB, vC);
        }
      } else {
        for (let i = 0; i + 2 < pos.count; i += 3) {
          vA.fromBufferAttribute(pos, i).applyMatrix4(m);
          vB.fromBufferAttribute(pos, i + 1).applyMatrix4(m);
          vC.fromBufferAttribute(pos, i + 2).applyMatrix4(m);
          emitTri(vA, vB, vC);
        }
      }
    }
    out.push('endsolid exported\n');
    return out.join('\n');
  }
}
