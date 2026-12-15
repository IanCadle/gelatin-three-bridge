// Wavefront OBJ loader compatible with Three.js r187 `three/addons/loaders/OBJLoader.js`.
import { BufferGeometry, Float32BufferAttribute } from '../../geometry.mjs';
import { MeshStandardMaterial } from '../../materials.mjs';
import { Group, Mesh } from '../../scene-graph.mjs';
import { DefaultLoadingManager } from '../../textures.mjs';

export class OBJLoader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.materials = null;
    this.path = '';
    this.crossOrigin = 'anonymous';
  }

  setPath(path) { this.path = path; return this; }
  setCrossOrigin(v) { this.crossOrigin = v; return this; }
  setMaterials(materials) { this.materials = materials; return this; }

  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    this.manager.itemStart(full);
    fetch(full)
      .then((res) => {
        if (!res.ok) throw new Error(`OBJLoader: HTTP ${res.status} for ${full}`);
        return res.text();
      })
      .then((text) => {
        const obj = this.parse(text);
        onLoad?.(obj);
        this.manager.itemEnd(full);
      })
      .catch((err) => {
        onError?.(err);
        this.manager.itemError(full);
        this.manager.itemEnd(full);
      });
  }

  loadAsync(url, onProgress) {
    return new Promise((res, rej) => this.load(url, res, onProgress, rej));
  }

  parse(text) {
    const srcVerts = [];
    const srcNorms = [];
    const srcUvs = [];

    const objects = [];
    let current = null;
    const ensureObj = (name = '') => {
      if (!current) {
        current = { name, materialName: '', pos: [], nrm: [], uv: [], hasNrm: false, hasUv: false };
        objects.push(current);
      }
      return current;
    };

    const resolveIdx = (raw, count) => {
      const i = parseInt(raw, 10);
      return i < 0 ? count + i : i - 1;
    };

    const lines = String(text).split(/\r?\n/);
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li].trim();
      if (!line || line.charCodeAt(0) === 35 /* # */) continue;

      const parts = line.split(/\s+/);
      const tag = parts[0];

      if (tag === 'v' && parts.length >= 4) {
        srcVerts.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
      } else if (tag === 'vn' && parts.length >= 4) {
        srcNorms.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
      } else if (tag === 'vt' && parts.length >= 3) {
        srcUvs.push(parseFloat(parts[1]), parseFloat(parts[2]));
      } else if (tag === 'o' || tag === 'g') {
        const name = line.slice(tag.length).trim();
        if (current && current.pos.length === 0) {
          current.name = name;
        } else {
          current = { name, materialName: current?.materialName ?? '', pos: [], nrm: [], uv: [], hasNrm: false, hasUv: false };
          objects.push(current);
        }
      } else if (tag === 'usemtl') {
        const matName = line.slice(6).trim();
        if (current && current.pos.length === 0) {
          current.materialName = matName;
        } else {
          current = { name: current?.name ?? matName, materialName: matName, pos: [], nrm: [], uv: [], hasNrm: false, hasUv: false };
          objects.push(current);
        }
      } else if (tag === 'f' && parts.length >= 4) {
        const obj = ensureObj();
        const vCount = srcVerts.length / 3;
        const nCount = srcNorms.length / 3;
        const tCount = srcUvs.length / 2;

        const verts = [];
        for (let k = 1; k < parts.length; k++) {
          const seg = parts[k].split('/');
          const vi = resolveIdx(seg[0], vCount);
          const ti = seg[1] ? resolveIdx(seg[1], tCount) : -1;
          const ni = seg[2] ? resolveIdx(seg[2], nCount) : -1;
          verts.push([vi, ti, ni]);
        }

        const pushCorner = ([vi, ti, ni]) => {
          const v3 = vi * 3;
          obj.pos.push(srcVerts[v3] ?? 0, srcVerts[v3 + 1] ?? 0, srcVerts[v3 + 2] ?? 0);
          if (ti >= 0) {
            obj.hasUv = true;
            obj.uv.push(srcUvs[ti * 2] ?? 0, srcUvs[ti * 2 + 1] ?? 0);
          } else {
            obj.uv.push(0, 0);
          }
          if (ni >= 0) {
            obj.hasNrm = true;
            obj.nrm.push(srcNorms[ni * 3] ?? 0, srcNorms[ni * 3 + 1] ?? 0, srcNorms[ni * 3 + 2] ?? 1);
          } else {
            obj.nrm.push(0, 0, 0);
          }
        };

        // Fan-triangulate polygon faces
        for (let k = 1; k + 1 < verts.length; k++) {
          pushCorner(verts[0]);
          pushCorner(verts[k]);
          pushCorner(verts[k + 1]);
        }
      }
    }

    const group = new Group();
    for (const obj of objects) {
      if (obj.pos.length === 0) continue;
      const geom = new BufferGeometry();
      geom.setAttribute('position', new Float32BufferAttribute(obj.pos, 3));
      if (obj.hasUv) geom.setAttribute('uv', new Float32BufferAttribute(obj.uv, 2));
      if (obj.hasNrm) geom.setAttribute('normal', new Float32BufferAttribute(obj.nrm, 3));
      else geom.computeVertexNormals();
      geom.computeBoundingBox();
      geom.computeBoundingSphere();

      let mat = null;
      if (this.materials && obj.materialName) {
        mat = this.materials.create?.(obj.materialName) ?? this.materials.materials?.[obj.materialName] ?? null;
      }
      if (!mat) {
        mat = new MeshStandardMaterial({ name: obj.materialName || '' });
      }
      const mesh = new Mesh(geom, mat);
      mesh.name = obj.name || '';
      group.add(mesh);
    }

    return group;
  }
}
