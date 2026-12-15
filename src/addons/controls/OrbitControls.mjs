// Three.js OrbitControls backed by @gelatin/engine's OrbitCameraController.
import { OrbitCameraController } from '@gelatin/engine';
import { EventDispatcher, Spherical, Vector3 } from '../../math.mjs';

const _offset = new Vector3();
const _spherical = new Spherical();

export class OrbitControls extends EventDispatcher {
  constructor(object, domElement = null) {
    super();
    this.object = object;
    this.domElement = domElement;
    this.enabled = true;
    this.target = new Vector3();
    this.minDistance = 0;
    this.maxDistance = Infinity;
    this.minZoom = 0;
    this.maxZoom = Infinity;
    this.minPolarAngle = 0;
    this.maxPolarAngle = Math.PI;
    this.minAzimuthAngle = -Infinity;
    this.maxAzimuthAngle = Infinity;
    this.enableDamping = false;
    this.dampingFactor = 0.05;
    this.enableZoom = true;
    this.zoomSpeed = 1.0;
    this.enableRotate = true;
    this.rotateSpeed = 1.0;
    this.enablePan = true;
    this.panSpeed = 1.0;
    this.screenSpacePanning = true;
    this.autoRotate = false;
    this.autoRotateSpeed = 2.0;

    this._target0 = this.target.clone();
    this._position0 = object?.position ? object.position.clone() : new Vector3(0, 0, 5);
    this._zoom0 = object?.zoom ?? 1;

    this._sphericalDelta = new Spherical(0, 0, 0);
    this._panOffset = new Vector3();
    this._scale = 1;

    // Backed by Gelatin's OrbitCameraController for pose math & reduced-motion awareness
    const eye = this._position0.lengthSq() > 1e-10
      ? [this._position0.x, this._position0.y, this._position0.z]
      : [0, 0, 5];
    this._g4Controller = new OrbitCameraController({
      eye,
      target: [0, 0, 0],
      minDistance: 0.01,
      maxDistance: 100000,
    });

    this._dragging = false;
    this._dragMode = 0; // 1 = rotate, 2 = pan
    this._lastX = 0;
    this._lastY = 0;
    this._boundListeners = [];
    if (domElement && typeof domElement.addEventListener === 'function') this.connect(domElement);
  }

  connect(domElement) {
    this.disconnect();
    this.domElement = domElement;
    if (!domElement?.addEventListener) return;
    const onPointerDown = (e) => {
      if (!this.enabled) return;
      this._dragging = true;
      this._dragMode = e.button === 2 || e.shiftKey ? 2 : 1;
      this._lastX = e.clientX ?? 0;
      this._lastY = e.clientY ?? 0;
      this.dispatchEvent({ type: 'start' });
    };
    const onPointerMove = (e) => {
      if (!this.enabled || !this._dragging) return;
      const dx = (e.clientX ?? 0) - this._lastX;
      const dy = (e.clientY ?? 0) - this._lastY;
      this._lastX = e.clientX ?? 0;
      this._lastY = e.clientY ?? 0;
      const h = Math.max(1, domElement.clientHeight || domElement.height || 600);
      if (this._dragMode === 1 && this.enableRotate) {
        this._sphericalDelta.theta -= (2 * Math.PI * dx * this.rotateSpeed) / h;
        this._sphericalDelta.phi -= (2 * Math.PI * dy * this.rotateSpeed) / h;
      } else if (this._dragMode === 2 && this.enablePan) {
        const dist = this.object.position.distanceTo(this.target);
        const factor = (dist * 0.002) * this.panSpeed;
        const right = new Vector3().setFromMatrixColumn(this.object.matrixWorld, 0);
        const up = new Vector3().setFromMatrixColumn(this.object.matrixWorld, 1);
        this._panOffset.addScaledVector(right, -dx * factor).addScaledVector(up, dy * factor);
      }
      this.update();
    };
    const onPointerUp = () => {
      if (!this._dragging) return;
      this._dragging = false;
      this._dragMode = 0;
      this.dispatchEvent({ type: 'end' });
    };
    const onWheel = (e) => {
      if (!this.enabled || !this.enableZoom) return;
      const normalizedDelta = Math.abs((e.deltaY ?? 0) * 0.01);
      const zoomScale = Math.pow(0.95, this.zoomSpeed * normalizedDelta);
      if ((e.deltaY ?? 0) < 0) this._scale *= zoomScale;
      else if ((e.deltaY ?? 0) > 0) this._scale /= zoomScale;
      this.dispatchEvent({ type: 'start' });
      this.update();
      this.dispatchEvent({ type: 'end' });
    };
    const ownerDoc = domElement.ownerDocument;
    const bind = (target, ev, fn, opts) => { target.addEventListener(ev, fn, opts); this._boundListeners.push([target, ev, fn]); };
    bind(domElement, 'pointerdown', onPointerDown);
    bind(ownerDoc ?? domElement, 'pointermove', onPointerMove);
    bind(ownerDoc ?? domElement, 'pointerup', onPointerUp);
    bind(domElement, 'wheel', onWheel, { passive: true });
  }

  disconnect() {
    for (const [target, ev, fn] of this._boundListeners) target?.removeEventListener?.(ev, fn);
    this._boundListeners.length = 0;
  }

  getPolarAngle() {
    _offset.copy(this.object.position).sub(this.target);
    _spherical.setFromVector3(_offset);
    return _spherical.phi;
  }

  getAzimuthalAngle() {
    _offset.copy(this.object.position).sub(this.target);
    _spherical.setFromVector3(_offset);
    return _spherical.theta;
  }

  getDistance() {
    return this.object.position.distanceTo(this.target);
  }

  saveState() {
    this._target0.copy(this.target);
    this._position0.copy(this.object.position);
    this._zoom0 = this.object.zoom ?? 1;
  }

  reset() {
    this.target.copy(this._target0);
    this.object.position.copy(this._position0);
    if ('zoom' in this.object) {
      this.object.zoom = this._zoom0;
      this.object.updateProjectionMatrix?.();
    }
    this._sphericalDelta.set(0, 0, 0);
    this._panOffset.set(0, 0, 0);
    this._scale = 1;
    this.update();
  }

  update(deltaTime = 1 / 60) {
    if (!this.object) return false;
    const prevPos = this.object.position.clone();
    const prevTarget = this.target.clone();

    _offset.copy(this.object.position).sub(this.target);
    _spherical.setFromVector3(_offset);

    if (this.autoRotate && !this._dragging) {
      this._sphericalDelta.theta -= (2 * Math.PI / 60) * this.autoRotateSpeed * deltaTime;
    }

    const k = this.enableDamping ? Math.min(1, this.dampingFactor) : 1;
    _spherical.theta += this._sphericalDelta.theta * k;
    _spherical.phi += this._sphericalDelta.phi * k;
    _spherical.theta = Math.max(this.minAzimuthAngle, Math.min(this.maxAzimuthAngle, _spherical.theta));
    _spherical.phi = Math.max(this.minPolarAngle, Math.min(this.maxPolarAngle, _spherical.phi));
    _spherical.makeSafe();

    _spherical.radius = Math.max(this.minDistance, Math.min(this.maxDistance, _spherical.radius * this._scale));
    this.target.addScaledVector(this._panOffset, k);

    _offset.setFromSpherical(_spherical);
    this.object.position.copy(this.target).add(_offset);
    this.object.lookAt(this.target);
    this.object.updateMatrixWorld();

    // Keep Gelatin's OrbitCameraController synced for telemetry / camera queries
    if (this.object.position.distanceToSquared(this.target) > 1e-10) {
      this._g4Controller.setPose?.({
        eye: [this.object.position.x, this.object.position.y, this.object.position.z],
        target: [this.target.x, this.target.y, this.target.z],
      }, { immediate: true });
    }

    if (this.enableDamping) {
      this._sphericalDelta.theta *= (1 - k);
      this._sphericalDelta.phi *= (1 - k);
      this._panOffset.multiplyScalar(1 - k);
    } else {
      this._sphericalDelta.set(0, 0, 0);
      this._panOffset.set(0, 0, 0);
    }
    this._scale = 1;

    const changed = prevPos.distanceToSquared(this.object.position) > 1e-10 || prevTarget.distanceToSquared(this.target) > 1e-10;
    if (changed) this.dispatchEvent({ type: 'change' });
    return changed;
  }

  dispose() {
    this.disconnect();
  }
}
