// Three.js BufferGeometryUtils: mergeGeometries, mergeAttributes, mergeVertices, toTrianglesDrawMode, interleaveAttributes.
import {
  TriangleFanDrawMode, TrianglesDrawMode, TriangleStripDrawMode,
} from '../../constants.mjs';
import {
  BufferAttribute, BufferGeometry, Float32BufferAttribute, InterleavedBuffer, InterleavedBufferAttribute, Uint32BufferAttribute,
} from '../../geometry.mjs';
import { Vector3 } from '../../math.mjs';

export function mergeAttributes(attributes) {
  if (!attributes?.length) return null;
  let itemSize = null;
  let normalized = null;
  let TypedArray = null;
  let totalLen = 0;
  for (const attr of attributes) {
    if (!attr?.array) return null;
    if (TypedArray === null) TypedArray = attr.array.constructor;
    if (itemSize === null) itemSize = attr.itemSize;
    if (normalized === null) normalized = attr.normalized;
    if (attr.itemSize !== itemSize || attr.normalized !== normalized) return null;
    totalLen += attr.array.length;
  }
  const out = new TypedArray(totalLen);
  let off = 0;
  for (const attr of attributes) {
    out.set(attr.array, off);
    off += attr.array.length;
  }
  return new BufferAttribute(out, itemSize, normalized);
}

export function mergeGeometries(geometries, useGroups = false) {
  if (!geometries?.length) return null;
  const isIndexed = geometries[0].index !== null;
  const attrNames = Object.keys(geometries[0].attributes);
  for (let i = 1; i < geometries.length; i++) {
    if ((geometries[i].index !== null) !== isIndexed) return null;
  }

  const merged = new BufferGeometry();
  const attrLists = Object.create(null);
  for (const name of attrNames) attrLists[name] = [];

  const mergedIndices = [];
  let vertexOffset = 0;
  let indexOffset = 0;

  for (let i = 0; i < geometries.length; i++) {
    const g = geometries[i];
    for (const name of attrNames) {
      if (!g.attributes[name]) return null;
      attrLists[name].push(g.attributes[name]);
    }
    const vCount = g.attributes.position.count;
    if (isIndexed) {
      const idx = g.index.array;
      for (let k = 0; k < idx.length; k++) mergedIndices.push(idx[k] + vertexOffset);
      if (useGroups) merged.addGroup(indexOffset, idx.length, i);
      indexOffset += idx.length;
    } else if (useGroups) {
      merged.addGroup(vertexOffset, vCount, i);
    }
    vertexOffset += vCount;
  }

  for (const name of attrNames) {
    const combined = mergeAttributes(attrLists[name]);
    if (!combined) return null;
    merged.setAttribute(name, combined);
  }
  if (isIndexed) merged.setIndex(new Uint32BufferAttribute(Uint32Array.from(mergedIndices), 1));
  merged.computeBoundingBox();
  merged.computeBoundingSphere();
  return merged;
}

export const mergeBufferGeometries = mergeGeometries;
export const mergeBufferAttributes = mergeAttributes;

export function mergeVertices(geometry, tolerance = 1e-4) {
  const pos = geometry.attributes.position;
  if (!pos) return geometry.clone();
  const invTol = 1 / Math.max(tolerance, 1e-12);
  const attrNames = Object.keys(geometry.attributes);
  const srcIndices = geometry.index ? geometry.index.array : null;
  const count = srcIndices ? srcIndices.length : pos.count;

  const map = new Map();
  const uniqueVerts = [];
  const newIndices = new Uint32Array(count);

  for (let i = 0; i < count; i++) {
    const vi = srcIndices ? srcIndices[i] : i;
    let key = '';
    for (let a = 0; a < attrNames.length; a++) {
      const attr = geometry.attributes[attrNames[a]];
      const s = attr.itemSize;
      for (let k = 0; k < s; k++) {
        key += `${Math.round(attr.array[vi * s + k] * invTol)},`;
      }
    }
    let idx = map.get(key);
    if (idx === undefined) {
      idx = uniqueVerts.length;
      map.set(key, idx);
      uniqueVerts.push(vi);
    }
    newIndices[i] = idx;
  }

  const out = new BufferGeometry();
  for (const name of attrNames) {
    const src = geometry.attributes[name];
    const s = src.itemSize;
    const arr = new src.array.constructor(uniqueVerts.length * s);
    for (let i = 0; i < uniqueVerts.length; i++) {
      const vi = uniqueVerts[i];
      for (let k = 0; k < s; k++) arr[i * s + k] = src.array[vi * s + k];
    }
    out.setAttribute(name, new BufferAttribute(arr, s, src.normalized));
  }
  out.setIndex(new Uint32BufferAttribute(newIndices, 1));
  out.computeBoundingBox();
  out.computeBoundingSphere();
  return out;
}

export function toTrianglesDrawMode(geometry, drawMode) {
  if (drawMode === TrianglesDrawMode) return geometry;
  const out = geometry.clone();
  const idx = out.index ? out.index.array : null;
  const count = idx ? idx.length : out.attributes.position.count;
  const at = (i) => (idx ? idx[i] : i);
  const tris = [];
  if (drawMode === TriangleStripDrawMode) {
    for (let i = 0; i < count - 2; i++) {
      if ((i & 1) === 0) tris.push(at(i), at(i + 1), at(i + 2));
      else tris.push(at(i + 1), at(i), at(i + 2));
    }
  } else if (drawMode === TriangleFanDrawMode) {
    const root = at(0);
    for (let i = 1; i < count - 1; i++) tris.push(root, at(i), at(i + 1));
  }
  out.setIndex(new Uint32BufferAttribute(Uint32Array.from(tris), 1));
  return out;
}

export function interleaveAttributes(attributes) {
  if (!attributes?.length) return null;
  const count = attributes[0].count;
  let stride = 0;
  for (const a of attributes) stride += a.itemSize;
  const data = new Float32Array(count * stride);
  const ib = new InterleavedBuffer(data, stride);
  const out = [];
  let offset = 0;
  for (const a of attributes) {
    const s = a.itemSize;
    for (let i = 0; i < count; i++) {
      for (let k = 0; k < s; k++) data[i * stride + offset + k] = a.array[i * s + k];
    }
    out.push(new InterleavedBufferAttribute(ib, s, offset, a.normalized));
    offset += s;
  }
  return out;
}

export function toCreasedNormals(geometry, creaseAngle = Math.PI / 3) {
  const creaseDot = Math.cos(creaseAngle);
  const hashMultiplier = (1 + 1e-10) * 1e2;
  const hashVertex = (v) =>
    `${~~(v.x * hashMultiplier)},${~~(v.y * hashMultiplier)},${~~(v.z * hashMultiplier)}`;

  const resultGeometry = geometry.index ? geometry.toNonIndexed() : geometry.clone();
  const posAttr = resultGeometry.attributes.position;
  if (!posAttr || posAttr.count < 3) return resultGeometry;

  const vertMap = new Map();
  const faceNormals = [];
  const v0 = new Vector3(), v1 = new Vector3(), v2 = new Vector3();
  const e1 = new Vector3(), e2 = new Vector3();

  for (let i = 0; i + 2 < posAttr.count; i += 3) {
    v0.fromBufferAttribute(posAttr, i);
    v1.fromBufferAttribute(posAttr, i + 1);
    v2.fromBufferAttribute(posAttr, i + 2);
    e1.subVectors(v1, v0);
    e2.subVectors(v2, v0);
    const fn = new Vector3().crossVectors(e1, e2).normalize();
    faceNormals.push(fn);

    for (const v of [v0, v1, v2]) {
      const key = hashVertex(v);
      let list = vertMap.get(key);
      if (!list) { list = []; vertMap.set(key, list); }
      list.push(fn);
    }
  }

  const normals = new Float32Array(posAttr.count * 3);
  const acc = new Vector3();
  const cur = new Vector3();

  for (let i = 0; i + 2 < posAttr.count; i += 3) {
    const fn = faceNormals[i / 3];
    for (let k = 0; k < 3; k++) {
      cur.fromBufferAttribute(posAttr, i + k);
      const list = vertMap.get(hashVertex(cur)) ?? [fn];
      acc.set(0, 0, 0);
      for (let j = 0; j < list.length; j++) {
        if (fn.dot(list[j]) >= creaseDot) acc.add(list[j]);
      }
      if (acc.lengthSq() > 0) acc.normalize();
      else acc.copy(fn);
      const off = (i + k) * 3;
      normals[off] = acc.x;
      normals[off + 1] = acc.y;
      normals[off + 2] = acc.z;
    }
  }

  resultGeometry.setAttribute('normal', new Float32BufferAttribute(normals, 3));
  return resultGeometry;
}
