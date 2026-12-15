// Three.js GLTFExporter backed directly by @gelatin/engine/gltf `exportGLB`.
import { exportGLB } from '@gelatin/engine/gltf';
import { toGelatinMaterial } from '../../materials.mjs';
import { Matrix4 } from '../../math.mjs';

function bytesToBase64(bytes) {
  if (typeof Buffer !== 'undefined') return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function geometryToGelatinMesh(geom, object) {
  const posAttr = geom?.attributes?.position;
  if (!posAttr || posAttr.count === 0) return null;

  const positions = posAttr.array instanceof Float32Array
    ? posAttr.array
    : Float32Array.from(posAttr.array);

  const mesh = { positions };

  const normAttr = geom.attributes.normal;
  if (normAttr && normAttr.count === posAttr.count) {
    mesh.normals = normAttr.array instanceof Float32Array ? normAttr.array : Float32Array.from(normAttr.array);
  }
  const uvAttr = geom.attributes.uv;
  if (uvAttr && uvAttr.count === posAttr.count) {
    mesh.uvs = uvAttr.array instanceof Float32Array ? uvAttr.array : Float32Array.from(uvAttr.array);
  }
  const colorAttr = geom.attributes.color;
  if (colorAttr && colorAttr.count === posAttr.count && (colorAttr.itemSize === 3 || colorAttr.itemSize === 4)) {
    mesh.colors = colorAttr.array instanceof Float32Array ? colorAttr.array : Float32Array.from(colorAttr.array);
  }

  if (geom.index) {
    const src = geom.index.array;
    mesh.indices = (src instanceof Uint16Array || src instanceof Uint32Array) ? src : Uint32Array.from(src);
  } else {
    const count = posAttr.count;
    const idx = count > 65535 ? new Uint32Array(count) : new Uint16Array(count);
    for (let i = 0; i < count; i++) idx[i] = i;
    mesh.indices = idx;
  }

  if (object.isPoints) mesh.topology = 'point-list';
  else if (object.isLineSegments) mesh.topology = 'line-list';
  else if (object.isLine) mesh.topology = 'line-strip';

  return mesh;
}

function collectGelatinScene(inputs, options) {
  const roots = Array.isArray(inputs) ? inputs : [inputs];
  const objects = [];
  const scatter = [];
  const materials = [];
  const matCache = new Map();
  const onlyVisible = options.onlyVisible !== false;
  const _instMat = new Matrix4();
  const _worldMat = new Matrix4();

  const registerMaterial = (threeMat) => {
    const m = Array.isArray(threeMat) ? threeMat[0] : threeMat;
    if (!m) return 0;
    if (matCache.has(m)) return matCache.get(m);
    const gMat = toGelatinMaterial(m);
    if (m.name) gMat.name = m.name;
    const idx = materials.length;
    materials.push(gMat);
    matCache.set(m, idx);
    return idx;
  };

  for (const root of roots) {
    if (!root) continue;
    root.updateMatrixWorld?.(true);
    const visit = (node, ancestorVisible) => {
      const visible = ancestorVisible && node.visible !== false;
      if (onlyVisible && !visible) return;

      if ((node.isMesh || node.isLine || node.isPoints) && node.geometry) {
        const mesh = geometryToGelatinMesh(node.geometry, node);
        if (mesh) {
          const matIdx = registerMaterial(node.material);
          if (node.isInstancedMesh && node.count > 0 && node.instanceMatrix) {
            const translations = new Float32Array(node.count * 3);
            const rotations = new Float32Array(node.count * 4);
            const scales = new Float32Array(node.count * 3);
            const pos = { x: 0, y: 0, z: 0 };
            const quat = { x: 0, y: 0, z: 0, w: 1, setFromRotationMatrix: null };
            for (let i = 0; i < node.count; i++) {
              _instMat.fromArray(node.instanceMatrix.array, i * 16);
              _worldMat.multiplyMatrices(node.matrixWorld, _instMat);
              const e = _worldMat.elements;
              const sx = Math.hypot(e[0], e[1], e[2]) || 1;
              const sy = Math.hypot(e[4], e[5], e[6]) || 1;
              const sz = Math.hypot(e[8], e[9], e[10]) || 1;
              translations[i * 3] = e[12];
              translations[i * 3 + 1] = e[13];
              translations[i * 3 + 2] = e[14];
              scales[i * 3] = sx; scales[i * 3 + 1] = sy; scales[i * 3 + 2] = sz;
              // Extract normalized rotation quaternion from upper-left 3x3
              const m00 = e[0] / sx, m10 = e[1] / sx, m20 = e[2] / sx;
              const m01 = e[4] / sy, m11 = e[5] / sy, m21 = e[6] / sy;
              const m02 = e[8] / sz, m12 = e[9] / sz, m22 = e[10] / sz;
              const tr = m00 + m11 + m22;
              let qx, qy, qz, qw;
              if (tr > 0) {
                const s = 0.5 / Math.sqrt(tr + 1.0);
                qw = 0.25 / s; qx = (m21 - m12) * s; qy = (m02 - m20) * s; qz = (m10 - m01) * s;
              } else if (m00 > m11 && m00 > m22) {
                const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
                qw = (m21 - m12) / s; qx = 0.25 * s; qy = (m01 + m10) / s; qz = (m02 + m20) / s;
              } else if (m11 > m22) {
                const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
                qw = (m02 - m20) / s; qx = (m01 + m10) / s; qy = 0.25 * s; qz = (m12 + m21) / s;
              } else {
                const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
                qw = (m10 - m01) / s; qx = (m02 + m20) / s; qy = (m12 + m21) / s; qz = 0.25 * s;
              }
              rotations[i * 4] = qx; rotations[i * 4 + 1] = qy; rotations[i * 4 + 2] = qz; rotations[i * 4 + 3] = qw;
              void pos; void quat;
            }
            scatter.push({
              id: node.name || `instanced_${scatter.length}`,
              mesh,
              materialIndex: matIdx,
              instanceTransforms: { translations, rotations, scales },
            });
          } else {
            objects.push({
              id: node.name || `mesh_${objects.length}`,
              name: node.name || undefined,
              mesh,
              materialIndex: matIdx,
              matrix: Float32Array.from(node.matrixWorld.elements),
              visible,
            });
          }
        }
      }

      if (Array.isArray(node.children)) {
        for (const child of node.children) visit(child, visible);
      }
    };
    visit(root, true);
  }

  return {
    objects,
    ...(scatter.length > 0 ? { scatter } : {}),
    materials: materials.length > 0 ? materials : [{ name: 'default' }],
  };
}

function glbToGltfJson(glbBytes) {
  const dv = new DataView(glbBytes.buffer, glbBytes.byteOffset, glbBytes.byteLength);
  const jsonLen = dv.getUint32(12, true);
  const jsonSlice = glbBytes.subarray(20, 20 + jsonLen);
  const gltf = JSON.parse(new TextDecoder().decode(jsonSlice));
  const binOff = 20 + jsonLen;
  if (binOff + 8 <= glbBytes.byteLength) {
    const binLen = dv.getUint32(binOff, true);
    const binSlice = glbBytes.subarray(binOff + 8, binOff + 8 + binLen);
    if (Array.isArray(gltf.buffers) && gltf.buffers[0]) {
      gltf.buffers[0].uri = `data:application/octet-stream;base64,${bytesToBase64(binSlice)}`;
    }
  }
  return gltf;
}

export class GLTFExporter {
  constructor() {
    this.pluginCallbacks = [];
  }

  register(callback) {
    if (typeof callback === 'function' && !this.pluginCallbacks.includes(callback)) {
      this.pluginCallbacks.push(callback);
    }
    return this;
  }

  unregister(callback) {
    const i = this.pluginCallbacks.indexOf(callback);
    if (i !== -1) this.pluginCallbacks.splice(i, 1);
    return this;
  }

  parse(input, onDone, onError, options = {}) {
    try {
      const gScene = collectGelatinScene(input, options);
      const glbBytes = exportGLB(gScene, {
        generator: 'Gelatin 4 Three-Bridge GLTFExporter',
        includeHidden: options.onlyVisible === false,
      });
      const result = options.binary
        ? glbBytes.buffer.slice(glbBytes.byteOffset, glbBytes.byteOffset + glbBytes.byteLength)
        : glbToGltfJson(glbBytes);
      onDone?.(result);
      return result;
    } catch (err) {
      if (onError) onError(err);
      else throw err;
    }
  }

  parseAsync(input, options = {}) {
    return new Promise((resolve, reject) => {
      this.parse(input, resolve, reject, options);
    });
  }
}
