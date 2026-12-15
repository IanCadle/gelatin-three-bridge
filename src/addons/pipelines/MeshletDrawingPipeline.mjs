// Three.js r187 MeshletDrawingPipeline routed directly onto Gelatin's native `@gelatin/engine/meshlet` CLOD DAG + VisBuffer runtime.
import {
  attachMeshletRuntime,
  buildMeshletHierarchy,
  evaluateMeshletCutCPU,
  loadVisBufferModule,
} from '@gelatin/engine/meshlet';

function geometryToMeshletInput(geometry) {
  const posAttr = geometry?.attributes?.position;
  if (!posAttr || posAttr.count === 0) return null;

  const positions = posAttr.array instanceof Float32Array
    ? posAttr.array
    : Float32Array.from(posAttr.array);

  let indices;
  if (geometry.index) {
    const src = geometry.index.array;
    indices = src instanceof Uint32Array ? src : Uint32Array.from(src);
  } else {
    indices = new Uint32Array(posAttr.count);
    for (let i = 0; i < posAttr.count; i++) indices[i] = i;
  }

  const out = { positions, indices };
  const normAttr = geometry.attributes.normal;
  if (normAttr && normAttr.count === posAttr.count) {
    out.normals = normAttr.array instanceof Float32Array ? normAttr.array : Float32Array.from(normAttr.array);
  }
  const uvAttr = geometry.attributes.uv;
  if (uvAttr && uvAttr.count === posAttr.count) {
    out.uvs = uvAttr.array instanceof Float32Array ? uvAttr.array : Float32Array.from(uvAttr.array);
  }
  return out;
}

export class MeshletDrawingPipeline {
  constructor(options = {}) {
    this.isMeshletDrawingPipeline = true;
    this.lodThreshold = options.lodThreshold ?? 1;
    this.shadowLodThreshold = options.shadowLodThreshold ?? 1;
    this.hiZ = options.hiZ !== false;
    this.visBuffer = options.visBuffer !== false;
    this.info = {
      clusters: 0,
      triangles: 0,
      instances: 0,
      meshlets: 0,
      culled: 0,
    };
    this._assetCache = new WeakMap();
    this._runtime = null;
    this._visBufferMod = null;
  }

  async init(renderer = null) {
    if (this.visBuffer && !this._visBufferMod) {
      this._visBufferMod = await loadVisBufferModule();
    }
    if (renderer?._g4Renderer && !this._runtime) {
      this._runtime = attachMeshletRuntime(renderer._g4Renderer, {
        errorScale: this.lodThreshold,
        hiZ: this.hiZ,
      });
    }
    return this;
  }

  buildAsset(geometry, settings = {}) {
    if (this._assetCache.has(geometry)) return this._assetCache.get(geometry);
    const input = geometryToMeshletInput(geometry);
    if (!input || input.indices.length < 3) return null;
    const asset = buildMeshletHierarchy(input, settings);
    this._assetCache.set(geometry, asset);
    return asset;
  }

  async buildAssetAsync(geometry, settings = {}) {
    return this.buildAsset(geometry, settings);
  }

  evaluateCut(asset, camera, viewportHeight = 720) {
    return evaluateMeshletCutCPU(asset, camera, viewportHeight, this.lodThreshold);
  }

  /**
   * Prepare a Three.js scene for Gelatin's CLOD meshlet VisBuffer pass and update `this.info`.
   */
  prepareScene(scene, _camera = null) {
    const assets = [];
    const assetIndexMap = new Map();
    const instances = [];
    let totalClusters = 0;
    let totalTriangles = 0;

    scene?.updateMatrixWorld?.(true);
    scene?.traverse?.((obj) => {
      if (!obj.visible || !obj.isMesh || !obj.geometry) return;
      const asset = this.buildAsset(obj.geometry);
      if (!asset) return;

      let aIdx = assetIndexMap.get(asset);
      if (aIdx === undefined) {
        aIdx = assets.length;
        assets.push(asset);
        assetIndexMap.set(asset, aIdx);
      }

      const lod0Meshlets = asset.stats?.lod0Meshlets ?? asset.stats?.totalMeshlets ?? 0;
      const lod0Tris = asset.stats?.lod0Triangles ?? Math.floor((obj.geometry.index ? obj.geometry.index.count : obj.geometry.attributes.position.count) / 3);

      if (obj.isInstancedMesh && obj.count > 0 && obj.instanceMatrix) {
        const arr = obj.instanceMatrix.array;
        for (let i = 0; i < obj.count; i++) {
          instances.push({
            assetIndex: aIdx,
            matrix: Float32Array.from(arr.subarray(i * 16, i * 16 + 16)),
            errorScale: this.lodThreshold,
          });
        }
        totalClusters += lod0Meshlets * obj.count;
        totalTriangles += lod0Tris * obj.count;
      } else {
        instances.push({
          assetIndex: aIdx,
          matrix: Float32Array.from(obj.matrixWorld.elements),
          errorScale: this.lodThreshold,
        });
        totalClusters += lod0Meshlets;
        totalTriangles += lod0Tris;
      }
    });

    this.info.clusters = totalClusters;
    this.info.meshlets = totalClusters;
    this.info.triangles = totalTriangles;
    this.info.instances = instances.length;
    this.info.culled = 0;

    return {
      assets,
      instances,
      lodThreshold: this.lodThreshold,
      shadowLodThreshold: this.shadowLodThreshold,
      hiZ: this.hiZ,
      visBuffer: this.visBuffer,
    };
  }

  dispose() {
    this._assetCache = new WeakMap();
    this.info.clusters = 0;
    this.info.triangles = 0;
    this.info.instances = 0;
    this.info.meshlets = 0;
    this.info.culled = 0;
  }
}
