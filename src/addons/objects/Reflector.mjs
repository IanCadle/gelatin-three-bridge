// Three.js r187 Reflector addon backed natively by Gelatin Wave 6 planar reflection (`addPlanarMirror` / `createPlanarReflection`).
import { PlaneGeometry, toGelatinMesh } from '../../geometry.mjs';
import { MeshStandardMaterial } from '../../materials.mjs';
import { Color, Matrix3, Vector3 } from '../../math.mjs';
import { Mesh, PerspectiveCamera } from '../../scene-graph.mjs';
import { Texture } from '../../textures.mjs';

const _normalMat = new Matrix3();
const _worldPos = new Vector3();
const _worldNormal = new Vector3();

export class Reflector extends Mesh {
  constructor(geometry = new PlaneGeometry(1, 1), options = {}) {
    const color = new Color(options.color !== undefined ? options.color : 0x7f7f7f);
    const roughness = options.roughness !== undefined ? options.roughness : 0.0;
    const material = new MeshStandardMaterial({
      color,
      roughness,
      metalness: 0.0,
      normalMap: options.normalMap ?? null,
    });
    material.name = 'ReflectorMaterial';
    super(geometry, material);

    this.isReflector = true;
    this.type = 'Reflector';
    this.color = color;
    this.textureWidth = options.textureWidth ?? 512;
    this.textureHeight = options.textureHeight ?? 512;
    this.clipBias = options.clipBias ?? 0;
    this.multisample = options.multisample !== undefined ? options.multisample : 4;
    this.resolutionScale = options.resolutionScale ?? 0.5;
    this.roughness = roughness;
    this.normalMap = options.normalMap ?? null;
    this.normalDistortion = options.normalDistortion ?? 0.02;
    this.fresnel = options.fresnel ?? 1.0;
    this.reflectivity = options.reflectivity ?? 1.0;
    this.layerMask = (options.layerMask ?? 0xffffffff) >>> 0;
    this.updateInterval = options.updateInterval ?? 1;
    this.camera = new PerspectiveCamera();

    this._renderTarget = null;
    this._g4Handle = null;
    this._g4Pending = null;
    this._g4Viewer = null;
    this._disposed = false;
    this._plane = [0, 0, 1, 0];
    this._lastPlaneKey = '';
  }

  getRenderTarget() {
    if (!this._renderTarget) {
      const tex = new Texture({ width: this.textureWidth, height: this.textureHeight });
      tex.isRenderTargetTexture = true;
      this._renderTarget = {
        isWebGLRenderTarget: true,
        width: this.textureWidth,
        height: this.textureHeight,
        texture: tex,
        dispose() { tex.dispose(); },
      };
    }
    return this._renderTarget;
  }

  /** Compute world-space plane equation `[nx, ny, nz, d]` where `dot(n, p) + d = 0`. */
  getPlane() {
    this.updateWorldMatrix(true, false);
    _worldPos.setFromMatrixPosition(this.matrixWorld);
    _normalMat.getNormalMatrix(this.matrixWorld);
    _worldNormal.set(0, 0, 1).applyMatrix3(_normalMat).normalize();
    const d = -_worldNormal.dot(_worldPos);
    this._plane = [_worldNormal.x, _worldNormal.y, _worldNormal.z, d];
    return this._plane;
  }

  _syncToGelatin(renderer, g4, _camera) {
    if (!g4) return null;
    const plane = this.getPlane();
    const pos = [_worldPos.x, _worldPos.y, _worldPos.z];
    const normal = [plane[0], plane[1], plane[2]];
    const id = this.name || `three_reflector_${this.id}`;
    const planeKey = `${plane[0].toFixed(4)},${plane[1].toFixed(4)},${plane[2].toFixed(4)},${plane[3].toFixed(4)}:${this.roughness}:${this.resolutionScale}:${this.layerMask}`;
    const opts = {
      id,
      plane,
      pos,
      normal,
      position: pos,
      matrix: Float32Array.from(this.matrixWorld.elements),
      tint: [this.color.r, this.color.g, this.color.b],
      color: [this.color.r, this.color.g, this.color.b],
      resolutionScale: this.resolutionScale,
      textureWidth: this.textureWidth,
      textureHeight: this.textureHeight,
      clipBias: this.clipBias,
      roughness: this.roughness,
      normalDistortion: this.normalDistortion,
      fresnel: this.fresnel,
      reflectivity: this.reflectivity,
      layerMask: this.layerMask >>> 0,
      updateInterval: this.updateInterval,
      mesh: toGelatinMesh(this.geometry),
      objectId: renderer?._getObjectGelatinId?.(this) ?? id,
    };

    if (this._g4Viewer !== g4 || (!this._g4Handle && !this._g4Pending)) {
      this._g4Handle?.dispose?.();
      this._g4Handle = null;
      this._g4Pending = null;
      this._g4Viewer = g4;
      let res = null;
      if (typeof g4.addPlanarMirror === 'function') {
        res = g4.addPlanarMirror.length >= 2 ? g4.addPlanarMirror(id, opts) : g4.addPlanarMirror(opts);
      } else if (typeof g4.createPlanarReflection === 'function') {
        res = g4.createPlanarReflection(opts);
      }
      if (res && typeof res.then === 'function') {
        this._g4Pending = res;
        res.then((resolved) => {
          if (this._g4Pending === res) this._g4Pending = null;
          if (this._disposed || this._g4Viewer !== g4) {
            resolved?.dispose?.();
            return;
          }
          this._g4Handle = resolved ?? null;
          if (this._g4Handle && this._plane) {
            const p = this.getPlane();
            const curPos = [_worldPos.x, _worldPos.y, _worldPos.z];
            const curNorm = [p[0], p[1], p[2]];
            if (typeof this._g4Handle.setPlane === 'function') {
              if (this._g4Handle.setPlane.length >= 2) this._g4Handle.setPlane(curPos, curNorm);
              else this._g4Handle.setPlane(p);
            }
          }
        }, () => { if (this._g4Pending === res) this._g4Pending = null; });
      } else {
        this._g4Handle = res;
      }
      this._lastPlaneKey = planeKey;
      return this._g4Handle ?? res;
    }

    if (planeKey !== this._lastPlaneKey && this._g4Handle) {
      this._lastPlaneKey = planeKey;
      if (typeof this._g4Handle.setPlane === 'function') {
        if (this._g4Handle.setPlane.length >= 2) this._g4Handle.setPlane(pos, normal);
        else this._g4Handle.setPlane(plane);
      } else if (typeof this._g4Handle.update === 'function') {
        this._g4Handle.update(opts);
      }
    }
    return this._g4Handle;
  }

  dispose() {
    this._disposed = true;
    this._g4Pending = null;
    this._g4Handle?.dispose?.();
    this._g4Handle = null;
    this._g4Viewer = null;
    this._renderTarget?.dispose?.();
    this._renderTarget = null;
    this.geometry?.dispose?.();
    this.material?.dispose?.();
  }
}
