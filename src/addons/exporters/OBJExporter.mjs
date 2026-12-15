// Wavefront OBJ exporter compatible with Three.js r187 `three/addons/exporters/OBJExporter.js`.
import { Matrix3, Vector2, Vector3 } from '../../math.mjs';

export class OBJExporter {
  parse(object) {
    const lines = [];
    let indexVertex = 0;
    let indexVertexUvs = 0;
    let indexNormals = 0;

    const v = new Vector3();
    const n = new Vector3();
    const uv = new Vector2();
    const normalMatrix = new Matrix3();

    const parseMesh = (mesh) => {
      const geom = mesh.geometry;
      const pos = geom?.attributes?.position;
      if (!pos || pos.count === 0) return;

      const normals = geom.attributes.normal;
      const uvs = geom.attributes.uv;
      const indices = geom.index;

      lines.push(`o ${mesh.name || 'mesh'}`);
      if (mesh.material?.name) lines.push(`usemtl ${mesh.material.name}`);

      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
        lines.push(`v ${v.x} ${v.y} ${v.z}`);
      }

      if (uvs) {
        for (let i = 0; i < uvs.count; i++) {
          uv.fromBufferAttribute(uvs, i);
          lines.push(`vt ${uv.x} ${uv.y}`);
        }
      }

      if (normals) {
        normalMatrix.getNormalMatrix(mesh.matrixWorld);
        for (let i = 0; i < normals.count; i++) {
          n.fromBufferAttribute(normals, i).applyMatrix3(normalMatrix).normalize();
          lines.push(`vn ${n.x} ${n.y} ${n.z}`);
        }
      }

      const fmt = (idx) => {
        const vi = indexVertex + idx + 1;
        const ti = uvs ? indexVertexUvs + idx + 1 : '';
        const ni = normals ? indexNormals + idx + 1 : '';
        if (uvs && normals) return `${vi}/${ti}/${ni}`;
        if (uvs) return `${vi}/${ti}`;
        if (normals) return `${vi}//${ni}`;
        return `${vi}`;
      };

      if (indices) {
        for (let i = 0; i + 2 < indices.count; i += 3) {
          lines.push(`f ${fmt(indices.getX(i))} ${fmt(indices.getX(i + 1))} ${fmt(indices.getX(i + 2))}`);
        }
      } else {
        for (let i = 0; i + 2 < pos.count; i += 3) {
          lines.push(`f ${fmt(i)} ${fmt(i + 1)} ${fmt(i + 2)}`);
        }
      }

      indexVertex += pos.count;
      if (uvs) indexVertexUvs += uvs.count;
      if (normals) indexNormals += normals.count;
    };

    const parseLine = (line) => {
      const pos = line.geometry?.attributes?.position;
      if (!pos || pos.count === 0) return;
      lines.push(`o ${line.name || 'line'}`);
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(line.matrixWorld);
        lines.push(`v ${v.x} ${v.y} ${v.z}`);
      }
      if (line.isLineSegments) {
        for (let i = 0; i + 1 < pos.count; i += 2) {
          lines.push(`l ${indexVertex + i + 1} ${indexVertex + i + 2}`);
        }
      } else {
        const seg = [];
        for (let i = 0; i < pos.count; i++) seg.push(indexVertex + i + 1);
        if (seg.length > 1) lines.push(`l ${seg.join(' ')}`);
      }
      indexVertex += pos.count;
    };

    const parsePoints = (pts) => {
      const pos = pts.geometry?.attributes?.position;
      if (!pos || pos.count === 0) return;
      lines.push(`o ${pts.name || 'points'}`);
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(pts.matrixWorld);
        lines.push(`v ${v.x} ${v.y} ${v.z}`);
        lines.push(`p ${indexVertex + i + 1}`);
      }
      indexVertex += pos.count;
    };

    object.updateMatrixWorld?.(true);
    object.traverse((child) => {
      if (child.isMesh) parseMesh(child);
      else if (child.isLine) parseLine(child);
      else if (child.isPoints) parsePoints(child);
    });

    return `${lines.join('\n')}\n`;
  }
}
