// USDZ exporter (64-byte-aligned uncompressed ZIP containing valid USDA) compatible with Three.js r187.
import { Matrix3, Vector3 } from '../../math.mjs';

const _crcTable = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = _crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function buildUsdzArchive(entries) {
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const [name, data] of Object.entries(entries)) {
    const nameBytes = enc.encode(name);
    const dataBytes = data instanceof Uint8Array ? data : enc.encode(String(data));
    const crc = crc32(dataBytes);
    // USDZ spec requires file payload to start on a 64-byte boundary via extra field padding
    const headerBase = 30 + nameBytes.length;
    const padLen = (64 - ((offset + headerBase) % 64)) % 64;
    const extraLen = padLen > 0 ? (padLen < 4 ? padLen + 64 : padLen) : 0;

    const local = new Uint8Array(headerBase + extraLen + dataBytes.length);
    const ldv = new DataView(local.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(6, 0, true);
    ldv.setUint16(8, 0, true); // stored (uncompressed)
    ldv.setUint16(10, 0, true);
    ldv.setUint16(12, 0, true);
    ldv.setUint32(14, crc, true);
    ldv.setUint32(18, dataBytes.length, true);
    ldv.setUint32(22, dataBytes.length, true);
    ldv.setUint16(26, nameBytes.length, true);
    ldv.setUint16(28, extraLen, true);
    local.set(nameBytes, 30);
    if (extraLen >= 4) {
      ldv.setUint16(headerBase, 0x1986, true);
      ldv.setUint16(headerBase + 2, extraLen - 4, true);
    }
    local.set(dataBytes, headerBase + extraLen);
    localParts.push(local);

    const central = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(central.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(8, 0, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint16(12, 0, true);
    cdv.setUint16(14, 0, true);
    cdv.setUint32(16, crc, true);
    cdv.setUint32(20, dataBytes.length, true);
    cdv.setUint32(24, dataBytes.length, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint16(30, 0, true);
    cdv.setUint16(32, 0, true);
    cdv.setUint16(34, 0, true);
    cdv.setUint16(36, 0, true);
    cdv.setUint32(38, 0, true);
    cdv.setUint32(42, offset, true);
    central.set(nameBytes, 46);
    centralParts.push(central);

    offset += local.length;
  }

  const centralOffset = offset;
  let centralSize = 0;
  for (const c of centralParts) centralSize += c.length;

  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(4, 0, true);
  edv.setUint16(6, 0, true);
  edv.setUint16(8, centralParts.length, true);
  edv.setUint16(10, centralParts.length, true);
  edv.setUint32(12, centralSize, true);
  edv.setUint32(16, centralOffset, true);
  edv.setUint16(20, 0, true);

  const out = new Uint8Array(centralOffset + centralSize + 22);
  let pos = 0;
  for (const p of localParts) { out.set(p, pos); pos += p.length; }
  for (const c of centralParts) { out.set(c, pos); pos += c.length; }
  out.set(eocd, pos);
  return out;
}

function sanitizeId(str, fallback) {
  const s = String(str || fallback).replace(/[^A-Za-z0-9_]/g, '_');
  return /^[A-Za-z_]/.test(s) ? s : `_${s}`;
}

function buildUsda(scene) {
  const lines = [
    '#usda 1.0',
    '(',
    '    defaultPrim = "Root"',
    '    metersPerUnit = 1',
    '    upAxis = "Y"',
    ')',
    '',
    'def Xform "Root"',
    '{',
  ];

  const matMap = new Map();
  const matBlocks = [];
  const v = new Vector3();
  const n = new Vector3();
  const normalMatrix = new Matrix3();
  let meshIdx = 0;

  const ensureMat = (mat) => {
    const m = Array.isArray(mat) ? mat[0] : mat;
    if (!m) return null;
    if (matMap.has(m)) return matMap.get(m);
    const id = `Material_${matMap.size}`;
    matMap.set(m, id);
    const c = m.color ?? { r: 0.8, g: 0.8, b: 0.8 };
    const e = m.emissive ?? { r: 0, g: 0, b: 0 };
    matBlocks.push(
      `    def Material "${id}"\n` +
      `    {\n` +
      `        token outputs:surface.connect = </Root/Materials/${id}/PreviewSurface.outputs:surface>\n` +
      `        def Shader "PreviewSurface"\n` +
      `        {\n` +
      `            uniform token info:id = "UsdPreviewSurface"\n` +
      `            color3f inputs:diffuseColor = (${c.r.toFixed(4)}, ${c.g.toFixed(4)}, ${c.b.toFixed(4)})\n` +
      `            color3f inputs:emissiveColor = (${e.r.toFixed(4)}, ${e.g.toFixed(4)}, ${e.b.toFixed(4)})\n` +
      `            float inputs:metallic = ${(m.metalness ?? 0).toFixed(4)}\n` +
      `            float inputs:roughness = ${(m.roughness ?? 0.5).toFixed(4)}\n` +
      `            float inputs:opacity = ${(m.opacity ?? 1).toFixed(4)}\n` +
      `            token outputs:surface\n` +
      `        }\n` +
      `    }`
    );
    return id;
  };

  scene.updateMatrixWorld?.(true);
  scene.traverse((child) => {
    if (!child.isMesh || !child.geometry?.attributes?.position) return;
    const g = child.geometry;
    const pos = g.attributes.position;
    const nrm = g.attributes.normal;
    const uv = g.attributes.uv;
    const idx = g.index;
    const name = sanitizeId(child.name, `Mesh_${meshIdx++}`);
    const matId = ensureMat(child.material);

    const pts = [];
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(child.matrixWorld);
      pts.push(`(${v.x.toFixed(5)}, ${v.y.toFixed(5)}, ${v.z.toFixed(5)})`);
    }

    const fIdx = [];
    const fCnt = [];
    if (idx) {
      for (let i = 0; i + 2 < idx.count; i += 3) {
        fIdx.push(idx.getX(i), idx.getX(i + 1), idx.getX(i + 2));
        fCnt.push(3);
      }
    } else {
      for (let i = 0; i + 2 < pos.count; i += 3) {
        fIdx.push(i, i + 1, i + 2);
        fCnt.push(3);
      }
    }

    lines.push(`    def Mesh "${name}"`);
    lines.push('    {');
    lines.push(`        int[] faceVertexCounts = [${fCnt.join(', ')}]`);
    lines.push(`        int[] faceVertexIndices = [${fIdx.join(', ')}]`);
    lines.push(`        point3f[] points = [${pts.join(', ')}]`);
    if (nrm) {
      normalMatrix.getNormalMatrix(child.matrixWorld);
      const ns = [];
      for (let i = 0; i < nrm.count; i++) {
        n.fromBufferAttribute(nrm, i).applyMatrix3(normalMatrix).normalize();
        ns.push(`(${n.x.toFixed(5)}, ${n.y.toFixed(5)}, ${n.z.toFixed(5)})`);
      }
      lines.push(`        normal3f[] normals = [${ns.join(', ')}] (interpolation = "vertex")`);
    }
    if (uv) {
      const uvs = [];
      for (let i = 0; i < uv.count; i++) {
        uvs.push(`(${uv.getX(i).toFixed(5)}, ${uv.getY(i).toFixed(5)})`);
      }
      lines.push(`        texCoord2f[] primvars:st = [${uvs.join(', ')}] (interpolation = "vertex")`);
    }
    if (matId) {
      lines.push(`        rel material:binding = </Root/Materials/${matId}>`);
    }
    lines.push('    }');
  });

  if (matBlocks.length > 0) {
    lines.push('    def Scope "Materials"');
    lines.push('    {');
    lines.push(...matBlocks);
    lines.push('    }');
  }
  lines.push('}');
  return `${lines.join('\n')}\n`;
}

export class USDZExporter {
  parse(scene, onDone, onError, _options = {}) {
    try {
      const usda = buildUsda(scene);
      const bytes = buildUsdzArchive({ 'model.usda': usda });
      onDone?.(bytes);
      return bytes;
    } catch (err) {
      if (onError) onError(err);
      else throw err;
    }
  }

  async parseAsync(scene, options = {}) {
    return this.parse(scene, undefined, undefined, options);
  }
}
