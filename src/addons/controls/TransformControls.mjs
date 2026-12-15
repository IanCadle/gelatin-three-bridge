// Three.js r187 TransformControls (gizmo + translate/rotate/scale manipulator) compatible with both legacy & getHelper() APIs.
import { LineBasicMaterial, MeshBasicMaterial } from '../../materials.mjs';
import { BufferGeometry, Float32BufferAttribute } from '../../geometry.mjs';
import { Euler, Matrix4, Quaternion, Vector2, Vector3 } from '../../math.mjs';
import { LineSegments, Object3D } from '../../scene-graph.mjs';

export class TransformControls extends Object3D {
  constructor(camera, domElement = null) {
    super();
    this.isTransformControls = true;
    this.type = 'TransformControls';
    this.camera = camera;
    this.domElement = domElement;
    this.object = undefined;
    this.enabled = true;
    this.axis = null;
    this.mode = 'translate';
    this.translationSnap = null;
    this.rotationSnap = null;
    this.scaleSnap = null;
    this.space = 'world';
    this.size = 1;
    this.dragging = false;
    this.showX = true;
    this.showY = true;
    this.showZ = true;
    this.visible = false;

    this._gizmo = this._createGizmo();
    this.add(this._gizmo);

    this._pointerStart = new Vector2();
    this._startPos = new Vector3();
    this._startRot = new Euler();
    this._startQuat = new Quaternion();
    this._startScale = new Vector3();
    this._worldMat = new Matrix4();

    this._onPointerDown = (e) => this._handlePointerDown(e);
    this._onPointerMove = (e) => this._handlePointerMove(e);
    this._onPointerUp = (e) => this._handlePointerUp(e);

    if (this.domElement) this.connect(this.domElement);
  }

  _createGizmo() {
    const geom = new BufferGeometry();
    geom.setAttribute('position', new Float32BufferAttribute([
      0, 0, 0, 1, 0, 0,
      0, 0, 0, 0, 1, 0,
      0, 0, 0, 0, 0, 1,
    ], 3));
    geom.setAttribute('color', new Float32BufferAttribute([
      1, 0.2, 0.2, 1, 0.2, 0.2,
      0.2, 1, 0.2, 0.2, 1, 0.2,
      0.2, 0.4, 1, 0.2, 0.4, 1,
    ], 3));
    const lines = new LineSegments(geom, new LineBasicMaterial({ vertexColors: true, depthTest: false, toneMapped: false }));
    lines.name = 'TransformControlsGizmo';
    void MeshBasicMaterial;
    return lines;
  }

  getHelper() {
    return this;
  }

  connect(element) {
    this.disconnect();
    this.domElement = element ?? null;
    if (!this.domElement?.addEventListener) return this;
    this.domElement.addEventListener('pointerdown', this._onPointerDown);
    this.domElement.addEventListener('pointermove', this._onPointerMove);
    this.domElement.addEventListener('pointerup', this._onPointerUp);
    return this;
  }

  disconnect() {
    if (!this.domElement?.removeEventListener) return this;
    this.domElement.removeEventListener('pointerdown', this._onPointerDown);
    this.domElement.removeEventListener('pointermove', this._onPointerMove);
    this.domElement.removeEventListener('pointerup', this._onPointerUp);
    return this;
  }

  attach(object) {
    this.object = object;
    this.visible = Boolean(object);
    if (object) this.position.copy(object.position);
    return this;
  }

  detach() {
    this.object = undefined;
    this.axis = null;
    this.visible = false;
    return this;
  }

  reset() {
    if (!this.enabled || !this.object) return;
    if (this.dragging) {
      this.object.position.copy(this._startPos);
      this.object.quaternion.copy(this._startQuat);
      this.object.scale.copy(this._startScale);
      this.dispatchEvent({ type: 'change' });
      this.dispatchEvent({ type: 'objectChange' });
    }
  }

  getMode() { return this.mode; }
  setMode(mode) { this.mode = mode; this.dispatchEvent({ type: 'mode-changed', value: mode }); return this; }
  setSpace(space) { this.space = space; this.dispatchEvent({ type: 'space-changed', value: space }); return this; }
  setSize(size) {
    this.size = size;
    this._gizmo.scale.setScalar(size);
    this.dispatchEvent({ type: 'size-changed', value: size });
    return this;
  }
  setTranslationSnap(v) { this.translationSnap = v; return this; }
  setRotationSnap(v) { this.rotationSnap = v; return this; }
  setScaleSnap(v) { this.scaleSnap = v; return this; }
  setColors() { return this; }

  updateMatrixWorld(force) {
    if (this.object) {
      this.object.updateMatrixWorld?.(force);
      this.position.setFromMatrixPosition(this.object.matrixWorld);
      if (this.space === 'local') {
        this.quaternion.copy(this.object.quaternion);
      } else {
        this.quaternion.set(0, 0, 0, 1);
      }
    }
    super.updateMatrixWorld(force);
  }

  _handlePointerDown(e) {
    if (!this.enabled || !this.object || !this.axis) return;
    this.dragging = true;
    this._pointerStart.set(e.clientX ?? 0, e.clientY ?? 0);
    this._startPos.copy(this.object.position);
    this._startRot.copy(this.object.rotation);
    this._startQuat.copy(this.object.quaternion);
    this._startScale.copy(this.object.scale);
    this.dispatchEvent({ type: 'dragging-changed', value: true });
    this.dispatchEvent({ type: 'mouseDown', mode: this.mode });
  }

  _handlePointerMove(e) {
    if (!this.enabled || !this.object || !this.dragging) return;
    const dx = ((e.clientX ?? 0) - this._pointerStart.x) * 0.01;
    const dy = -((e.clientY ?? 0) - this._pointerStart.y) * 0.01;
    if (this.mode === 'translate') {
      const ox = this.axis?.includes('X') ? dx : 0;
      const oy = this.axis?.includes('Y') ? dy : 0;
      const oz = this.axis?.includes('Z') ? dx : 0;
      const snap = (v) => (this.translationSnap ? Math.round(v / this.translationSnap) * this.translationSnap : v);
      this.object.position.set(this._startPos.x + snap(ox), this._startPos.y + snap(oy), this._startPos.z + snap(oz));
    } else if (this.mode === 'rotate') {
      const ang = this.rotationSnap ? Math.round(dx / this.rotationSnap) * this.rotationSnap : dx;
      this.object.rotation.set(
        this._startRot.x + (this.axis?.includes('X') ? ang : 0),
        this._startRot.y + (this.axis?.includes('Y') ? ang : 0),
        this._startRot.z + (this.axis?.includes('Z') ? ang : 0),
      );
    } else if (this.mode === 'scale') {
      const s = 1 + dx;
      const snap = (v) => (this.scaleSnap ? Math.round(v / this.scaleSnap) * this.scaleSnap : v);
      this.object.scale.set(
        this._startScale.x * (this.axis?.includes('X') ? snap(s) : 1),
        this._startScale.y * (this.axis?.includes('Y') ? snap(s) : 1),
        this._startScale.z * (this.axis?.includes('Z') ? snap(s) : 1),
      );
    }
    this.dispatchEvent({ type: 'change' });
    this.dispatchEvent({ type: 'objectChange' });
  }

  _handlePointerUp() {
    if (!this.dragging) return;
    this.dragging = false;
    this.dispatchEvent({ type: 'dragging-changed', value: false });
    this.dispatchEvent({ type: 'mouseUp', mode: this.mode });
  }

  dispose() {
    this.disconnect();
    this._gizmo.geometry.dispose();
    this._gizmo.material.dispose();
  }
}
