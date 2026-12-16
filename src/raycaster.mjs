// Three.js r187 Raycaster backed by @gelatin/engine/wasm CWBVH (`buildCwbvhWasm` + `traceRayCwbvhWasm`).
import { buildCwbvhWasm, loadBvhWasm, traceRayCwbvhWasm } from '@gelatin/engine/wasm';
import { BackSide, FrontSide } from './constants.mjs';
import { Matrix4, Ray, Vector2, Vector3 } from './math.mjs';
import { Layers } from './scene-graph.mjs';

let _bvhInitPromise = null;
export function warmupRaycasterBvh() {
  if (!_bvhInitPromise) {
    _bvhInitPromise = loadBvhWasm().then(() => true, () => false);
  }
  return _bvhInitPromise;
}

function getOrBuildBvh(geometry) {
  const posAttr = geometry?.attributes?.position;
  if (!posAttr || posAttr.count < 3) return null;
  const ver = `${posAttr.version}:${geometry.index?.version ?? -1}`;
  if (geometry._bvhCache?.ver === ver) return geometry._bvhCache;

  const vc = posAttr.count;
  let positions;
  if (posAttr.array instanceof Float32Array && !posAttr.isInterleavedBufferAttribute && posAttr.itemSize === 3) {
    positions = posAttr.array;
  } else {
    positions = new Float32Array(vc * 3);
    for (let i = 0; i < vc; i++) { positions[i * 3] = posAttr.getX(i); positions[i * 3 + 1] = posAttr.getY(i); positions[i * 3 + 2] = posAttr.getZ(i); }
  }
  if (positions.length < 9 || positions.length % 3 !== 0) return null;
  let indices;
  if (geometry.index) {
    indices = geometry.index.array instanceof Uint32Array ? geometry.index.array : Uint32Array.from(geometry.index.array);
  } else {
    indices = new Uint32Array(vc);
    for (let i = 0; i < vc; i++) indices[i] = i;
  }
  if (indices.length < 3) return null;
  if (indices.length % 3 !== 0) indices = indices.subarray(0, indices.length - (indices.length % 3));
  const cwbvh = buildCwbvhWasm({ positions, indices });
  return (geometry._bvhCache = { ver, positions, indices, cwbvh });
}

export class Raycaster {
  constructor(origin = new Vector3(), direction = new Vector3(0, 0, -1), near = 0, far = Infinity) {
    this.ray = new Ray(origin, direction);
    this.near = near;
    this.far = far;
    this.camera = null;
    this.layers = new Layers();
    this.params = { Mesh: {}, Line: { threshold: 1 }, LOD: {}, Points: { threshold: 1 }, Sprite: {} };
    warmupRaycasterBvh();
  }

  set(origin, direction) { this.ray.set(origin, direction); }

  setFromCamera(coords, camera) {
    this.camera = camera;
    if (camera?.isPerspectiveCamera) {
      this.ray.origin.setFromMatrixPosition(camera.matrixWorld);
      this.ray.direction.set(coords.x, coords.y, 0.5).unproject(camera).sub(this.ray.origin).normalize();
    } else if (camera?.isOrthographicCamera) {
      this.ray.origin.set(coords.x, coords.y, (camera.near + camera.far) / (camera.near - camera.far)).unproject(camera);
      this.ray.direction.set(0, 0, -1).transformDirection(camera.matrixWorld);
    }
  }

  _traceMeshWithMatrix(object, matrixWorld, instanceId, hits) {
    const geom = object.geometry;
    const cache = getOrBuildBvh(geom);
    if (!cache) return;
    _invMat.copy(matrixWorld).invert();
    _localRay.copy(this.ray).applyMatrix4(_invMat);
    const o = [_localRay.origin.x, _localRay.origin.y, _localRay.origin.z];
    const d = [_localRay.direction.x, _localRay.direction.y, _localRay.direction.z];
    const res = traceRayCwbvhWasm(cache.cwbvh, cache, o, d, Infinity);
    if (!res?.hit) return;

    const localPt = _localRay.at(res.t, new Vector3());
    const worldPt = localPt.clone().applyMatrix4(matrixWorld);
    const dist = this.ray.origin.distanceTo(worldPt);
    if (dist < this.near || dist > this.far) return;

    const tid = res.triIndex, idx = cache.indices, p = cache.positions;
    const a = idx[tid * 3], b = idx[tid * 3 + 1], c = idx[tid * 3 + 2];
    const v0 = new Vector3(p[a * 3], p[a * 3 + 1], p[a * 3 + 2]);
    const v1 = new Vector3(p[b * 3], p[b * 3 + 1], p[b * 3 + 2]);
    const v2 = new Vector3(p[c * 3], p[c * 3 + 1], p[c * 3 + 2]);
    const normal = new Vector3().subVectors(v1, v0).cross(new Vector3().subVectors(v2, v0)).normalize();

    // Resolve multi-material BufferGeometry group for this triangle if present
    let materialIndex = 0;
    const groups = geom.groups;
    if (Array.isArray(groups) && groups.length > 0) {
      const triStart = tid * 3;
      for (let gi = 0; gi < groups.length; gi++) {
        const g = groups[gi];
        if (triStart >= g.start && triStart < g.start + g.count) {
          materialIndex = g.materialIndex ?? 0;
          break;
        }
      }
    }

    // Match Three.js material.side culling (FrontSide rejects backfaces where dot(normal, rayDir) >= 0)
    const mat = Array.isArray(object.material) ? (object.material[materialIndex] ?? object.material[0]) : object.material;
    const side = mat?.side ?? FrontSide;
    const dotND = normal.dot(_localRay.direction);
    if (side === FrontSide && dotND >= 0) return;
    if (side === BackSide && dotND <= 0) return;

    let uv;
    const uvAttr = geom.attributes.uv;
    if (uvAttr) {
      const w = 1 - res.u - res.v;
      uv = new Vector2(
        uvAttr.getX(a) * w + uvAttr.getX(b) * res.u + uvAttr.getX(c) * res.v,
        uvAttr.getY(a) * w + uvAttr.getY(b) * res.u + uvAttr.getY(c) * res.v,
      );
    }
    const hit = {
      distance: dist,
      point: worldPt,
      face: { a, b, c, normal, materialIndex },
      faceIndex: tid,
      object,
      ...(uv ? { uv } : {}),
      ...(instanceId !== undefined ? { instanceId } : {}),
      bvhBackend: cache.cwbvh.backend,
    };
    hits.push(hit);
  }

  _intersect(obj, hits, recursive) {
    if (!obj || !obj.visible) return;
    if ((!obj.layers || obj.layers.test(this.layers)) && obj.isMesh && obj.geometry) {
      obj.updateWorldMatrix(true, false);
      if (obj.isInstancedMesh) {
        const instMat = new Matrix4(), worldInst = new Matrix4();
        for (let i = 0; i < obj.count; i++) {
          obj.getMatrixAt(i, instMat);
          worldInst.multiplyMatrices(obj.matrixWorld, instMat);
          this._traceMeshWithMatrix(obj, worldInst, i, hits);
        }
      } else {
        this._traceMeshWithMatrix(obj, obj.matrixWorld, undefined, hits);
      }
    }
    if (recursive && obj.children?.length) {
      for (let i = 0; i < obj.children.length; i++) this._intersect(obj.children[i], hits, true);
    }
  }

  intersectObject(object, recursive = true, target = []) {
    this._intersect(object, target, recursive);
    target.sort((a, b) => a.distance - b.distance);
    return target;
  }

  intersectObjects(objects, recursive = true, target = []) {
    for (let i = 0; i < objects.length; i++) this._intersect(objects[i], target, recursive);
    target.sort((a, b) => a.distance - b.distance);
    return target;
  }
}

const _invMat = new Matrix4();
const _localRay = new Ray();
