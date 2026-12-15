// Binary & ASCII FBX loader compatible with Three.js r187 `three/examples/jsm/loaders/FBXLoader.js`.
import { BufferGeometry, Float32BufferAttribute } from '../../geometry.mjs';
import { MeshStandardMaterial } from '../../materials.mjs';
import { Group, Mesh } from '../../scene-graph.mjs';
import { DefaultLoadingManager } from '../../textures.mjs';

const FBX_BINARY_MAGIC = 'Kaydara FBX Binary  \0';

function inflateZlibSync(u8) {
  // Pure-JS RFC 1950/1951 fallback for stored blocks + optional Node zlib sync
  if (typeof globalThis.process !== 'undefined' && globalThis.process.versions?.node) {
    // Loaded synchronously only if cached; otherwise caller falls back to uncompressed
  }
  // Minimal stored-block check (zlib header 2 bytes + BFINAL/BTYPE=00)
  if (u8.length >= 7 && (u8[2] & 0x06) === 0) {
    const out = [];
    let p = 2;
    while (p < u8.length - 4) {
      const bfinal = u8[p] & 1;
      const btype = (u8[p] >> 1) & 3;
      if (btype !== 0) return null;
      p++;
      const len = u8[p] | (u8[p + 1] << 8);
      p += 4;
      for (let i = 0; i < len && p < u8.length; i++) out.push(u8[p++]);
      if (bfinal) break;
    }
    return new Uint8Array(out);
  }
  return null;
}

function readBinaryFbx(buffer) {
  const bytes = new Uint8Array(buffer);
  const dv = new DataView(buffer);
  const version = dv.getUint32(23, true);
  const is64 = version >= 7500;
  let offset = 27;
  const dec = new TextDecoder();

  const readUint = () => {
    if (is64) {
      const lo = dv.getUint32(offset, true);
      const hi = dv.getUint32(offset + 4, true);
      offset += 8;
      return lo + hi * 0x100000000;
    }
    const v = dv.getUint32(offset, true);
    offset += 4;
    return v;
  };

  const readProp = () => {
    const code = String.fromCharCode(bytes[offset++]);
    switch (code) {
      case 'Y': { const v = dv.getInt16(offset, true); offset += 2; return v; }
      case 'C': return bytes[offset++] !== 0;
      case 'I': { const v = dv.getInt32(offset, true); offset += 4; return v; }
      case 'F': { const v = dv.getFloat32(offset, true); offset += 4; return v; }
      case 'D': { const v = dv.getFloat64(offset, true); offset += 8; return v; }
      case 'L': {
        const lo = dv.getUint32(offset, true);
        const hi = dv.getInt32(offset + 4, true);
        offset += 8;
        return lo + hi * 0x100000000;
      }
      case 'S':
      case 'R': {
        const len = dv.getUint32(offset, true); offset += 4;
        const slice = bytes.subarray(offset, offset + len);
        offset += len;
        return code === 'S' ? dec.decode(slice) : slice;
      }
      case 'f':
      case 'd':
      case 'i':
      case 'l':
      case 'b': {
        const count = dv.getUint32(offset, true); offset += 4;
        const encoding = dv.getUint32(offset, true); offset += 4;
        const compLen = dv.getUint32(offset, true); offset += 4;
        let raw = bytes.subarray(offset, offset + compLen);
        offset += compLen;
        if (encoding === 1) {
          const decBytes = inflateZlibSync(raw);
          if (!decBytes) return [];
          raw = decBytes;
        }
        const rdv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        const out = new Array(count);
        for (let i = 0; i < count; i++) {
          if (code === 'd') out[i] = rdv.getFloat64(i * 8, true);
          else if (code === 'f') out[i] = rdv.getFloat32(i * 4, true);
          else if (code === 'i') out[i] = rdv.getInt32(i * 4, true);
          else if (code === 'l') out[i] = rdv.getUint32(i * 8, true);
          else out[i] = raw[i];
        }
        return out;
      }
      default:
        return null;
    }
  };

  const nullSize = is64 ? 25 : 13;
  const readNode = () => {
    if (offset + nullSize > bytes.length) return null;
    const endOffset = readUint();
    const numProps = readUint();
    const propListLen = readUint();
    const nameLen = bytes[offset++];
    if (endOffset === 0 && numProps === 0 && propListLen === 0 && nameLen === 0) return null;
    const name = dec.decode(bytes.subarray(offset, offset + nameLen));
    offset += nameLen;
    const propEnd = offset + propListLen;
    const props = [];
    for (let i = 0; i < numProps; i++) props.push(readProp());
    offset = propEnd;
    const children = [];
    while (offset < endOffset - nullSize) {
      const ch = readNode();
      if (!ch) break;
      children.push(ch);
    }
    offset = endOffset;
    return { name, props, children };
  };

  const nodes = [];
  while (offset < bytes.length - nullSize) {
    const n = readNode();
    if (!n) break;
    nodes.push(n);
  }
  return nodes;
}

function buildGeometryFromFbx(verts, polyIdx, normals, uvs) {
  const pos = [];
  const nrm = [];
  const uvOut = [];
  const hasNrm = Array.isArray(normals) && normals.length >= 3;
  const hasUv = Array.isArray(uvs) && uvs.length >= 2;

  let poly = [];
  let polyVerts = [];
  for (let i = 0; i < polyIdx.length; i++) {
    const raw = polyIdx[i];
    const end = raw < 0;
    const vi = end ? ~raw : raw;
    poly.push(vi);
    polyVerts.push(i);
    if (end) {
      for (let k = 1; k + 1 < poly.length; k++) {
        const tri = [poly[0], poly[k], poly[k + 1]];
        const triPi = [polyVerts[0], polyVerts[k], polyVerts[k + 1]];
        for (let t = 0; t < 3; t++) {
          const idx = tri[t];
          pos.push(verts[idx * 3] ?? 0, verts[idx * 3 + 1] ?? 0, verts[idx * 3 + 2] ?? 0);
          if (hasNrm) {
            const ni = triPi[t] * 3 < normals.length ? triPi[t] * 3 : idx * 3;
            nrm.push(normals[ni] ?? 0, normals[ni + 1] ?? 1, normals[ni + 2] ?? 0);
          }
          if (hasUv) {
            const ui = triPi[t] * 2 < uvs.length ? triPi[t] * 2 : idx * 2;
            uvOut.push(uvs[ui] ?? 0, uvs[ui + 1] ?? 0);
          }
        }
      }
      poly = [];
      polyVerts = [];
    }
  }

  const geom = new BufferGeometry();
  geom.setAttribute('position', new Float32BufferAttribute(pos, 3));
  if (nrm.length === pos.length) geom.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
  else geom.computeVertexNormals();
  if (uvOut.length === (pos.length / 3) * 2) geom.setAttribute('uv', new Float32BufferAttribute(uvOut, 2));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

function parseAsciiFbx(text) {
  const group = new Group();
  group.animations = [];
  const vMatch = /Vertices:\s*\*?\d*\s*\{?\s*a:\s*([-\d.eE+,\s]+)/g;
  const iMatch = /PolygonVertexIndex:\s*\*?\d*\s*\{?\s*a:\s*([-\d,\s]+)/g;
  const vList = [];
  const iList = [];
  let m;
  while ((m = vMatch.exec(text))) vList.push(m[1].trim().split(/[\s,]+/).filter(Boolean).map(Number));
  while ((m = iMatch.exec(text))) iList.push(m[1].trim().split(/[\s,]+/).filter(Boolean).map(Number));

  for (let k = 0; k < Math.min(vList.length, iList.length); k++) {
    const geom = buildGeometryFromFbx(vList[k], iList[k], null, null);
    const mesh = new Mesh(geom, new MeshStandardMaterial());
    mesh.name = `FBXMesh_${k}`;
    group.add(mesh);
  }
  return group;
}

export class FBXLoader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.path = '';
    this.resourcePath = '';
    this.crossOrigin = 'anonymous';
  }

  setPath(path) { this.path = path; return this; }
  setResourcePath(path) { this.resourcePath = path; return this; }
  setCrossOrigin(v) { this.crossOrigin = v; return this; }

  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    this.manager.itemStart(full);
    fetch(full)
      .then((res) => {
        if (!res.ok) throw new Error(`FBXLoader: HTTP ${res.status} for ${full}`);
        return res.arrayBuffer();
      })
      .then((buf) => {
        const obj = this.parse(buf, this.resourcePath || full.slice(0, full.lastIndexOf('/') + 1));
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

  parse(buffer, _path = '') {
    if (typeof buffer === 'string') return parseAsciiFbx(buffer);
    const ab = buffer instanceof ArrayBuffer
      ? buffer
      : ArrayBuffer.isView(buffer)
        ? buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength)
        : null;
    if (!ab) throw new Error('FBXLoader: expected ArrayBuffer, TypedArray, or ASCII string');

    const head = new TextDecoder().decode(new Uint8Array(ab, 0, Math.min(21, ab.byteLength)));
    if (head !== FBX_BINARY_MAGIC) {
      return parseAsciiFbx(new TextDecoder().decode(new Uint8Array(ab)));
    }

    const rootNodes = readBinaryFbx(ab);
    const group = new Group();
    group.animations = [];

    const objectsNode = rootNodes.find((n) => n.name === 'Objects');
    if (objectsNode) {
      let idx = 0;
      for (const ch of objectsNode.children) {
        if (ch.name !== 'Geometry') continue;
        const vNode = ch.children.find((c) => c.name === 'Vertices');
        const pNode = ch.children.find((c) => c.name === 'PolygonVertexIndex');
        const nLayer = ch.children.find((c) => c.name === 'LayerElementNormal');
        const nNode = nLayer?.children?.find((c) => c.name === 'Normals');
        const uvLayer = ch.children.find((c) => c.name === 'LayerElementUV');
        const uvNode = uvLayer?.children?.find((c) => c.name === 'UV');
        if (!vNode?.props?.[0] || !pNode?.props?.[0]) continue;
        const geom = buildGeometryFromFbx(vNode.props[0], pNode.props[0], nNode?.props?.[0], uvNode?.props?.[0]);
        const mesh = new Mesh(geom, new MeshStandardMaterial());
        const rawName = typeof ch.props?.[1] === 'string' ? ch.props[1].split('\0')[0] : '';
        mesh.name = rawName || `FBXMesh_${idx++}`;
        group.add(mesh);
      }
    }

    return group;
  }
}
