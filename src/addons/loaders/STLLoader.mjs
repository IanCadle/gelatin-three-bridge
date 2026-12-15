// Binary & ASCII STL loader compatible with Three.js r187 `three/addons/loaders/STLLoader.js`.
import { BufferGeometry, Float32BufferAttribute } from '../../geometry.mjs';
import { DefaultLoadingManager } from '../../textures.mjs';

function isBinarySTL(buffer) {
  if (buffer.byteLength < 84) return false;
  const dv = new DataView(buffer);
  const faces = dv.getUint32(80, true);
  if (84 + faces * 50 === buffer.byteLength) return true;
  const head = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(256, buffer.byteLength)));
  return !/^\s*solid\b/i.test(head);
}

export class STLLoader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.path = '';
    this.crossOrigin = 'anonymous';
  }

  setPath(path) { this.path = path; return this; }
  setCrossOrigin(v) { this.crossOrigin = v; return this; }

  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    this.manager.itemStart(full);
    fetch(full)
      .then((res) => {
        if (!res.ok) throw new Error(`STLLoader: HTTP ${res.status} for ${full}`);
        return res.arrayBuffer();
      })
      .then((buf) => {
        const geom = this.parse(buf);
        onLoad?.(geom);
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

  parse(data) {
    if (typeof data === 'string') return this._parseASCII(data);
    const buffer = data instanceof ArrayBuffer
      ? data
      : ArrayBuffer.isView(data)
        ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
        : null;
    if (!buffer) throw new Error('STLLoader: expected ArrayBuffer, TypedArray, or ASCII string');
    if (isBinarySTL(buffer)) return this._parseBinary(buffer);
    return this._parseASCII(new TextDecoder().decode(new Uint8Array(buffer)));
  }

  _parseBinary(buffer) {
    const dv = new DataView(buffer);
    const faces = dv.getUint32(80, true);
    const pos = new Float32Array(faces * 9);
    const nrm = new Float32Array(faces * 9);

    let off = 84;
    for (let f = 0; f < faces; f++) {
      const nx = dv.getFloat32(off, true); off += 4;
      const ny = dv.getFloat32(off, true); off += 4;
      const nz = dv.getFloat32(off, true); off += 4;
      const base = f * 9;
      for (let v = 0; v < 3; v++) {
        pos[base + v * 3] = dv.getFloat32(off, true); off += 4;
        pos[base + v * 3 + 1] = dv.getFloat32(off, true); off += 4;
        pos[base + v * 3 + 2] = dv.getFloat32(off, true); off += 4;
        nrm[base + v * 3] = nx;
        nrm[base + v * 3 + 1] = ny;
        nrm[base + v * 3 + 2] = nz;
      }
      off += 2; // attribute byte count
    }

    const geom = new BufferGeometry();
    geom.setAttribute('position', new Float32BufferAttribute(pos, 3));
    geom.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    geom.computeBoundingBox();
    geom.computeBoundingSphere();
    return geom;
  }

  _parseASCII(text) {
    const pos = [];
    const nrm = [];
    let nx = 0, ny = 0, nz = 1;
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (line.startsWith('facet normal')) {
        const p = line.split(/\s+/);
        nx = parseFloat(p[2]) || 0;
        ny = parseFloat(p[3]) || 0;
        nz = parseFloat(p[4]) || 0;
      } else if (line.startsWith('vertex')) {
        const p = line.split(/\s+/);
        pos.push(parseFloat(p[1]) || 0, parseFloat(p[2]) || 0, parseFloat(p[3]) || 0);
        nrm.push(nx, ny, nz);
      }
    }
    const geom = new BufferGeometry();
    geom.setAttribute('position', new Float32BufferAttribute(pos, 3));
    geom.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    geom.computeBoundingBox();
    geom.computeBoundingSphere();
    return geom;
  }
}
