// Three.js r187 OutlinePass routing directly into Gelatin Wave 6 JFA selection outlines (`viewer.setSelection`).
import { Color, Vector2 } from '../../math.mjs';
import { Pass } from './Pass.mjs';

export class OutlinePass extends Pass {
  constructor(resolution = new Vector2(256, 256), scene = null, camera = null, selectedObjects = []) {
    super();
    this.isOutlinePass = true;
    this.needsSwap = false;
    this.renderScene = scene;
    this.renderCamera = camera;
    this.selectedObjects = Array.isArray(selectedObjects) ? selectedObjects.slice() : [];
    this.resolution = resolution?.isVector2 ? resolution.clone() : new Vector2(resolution?.x ?? 256, resolution?.y ?? 256);

    this.visibleEdgeColor = new Color(1, 1, 1);
    this.hiddenEdgeColor = new Color(0.1, 0.04, 0.02);
    this.edgeGlow = 0.0;
    this.usePatternTexture = false;
    this.edgeThickness = 1.0;
    this.edgeStrength = 3.0;
    this.downSampleRatio = 2;
    this.pulsePeriod = 0;
    this.patternTexture = null;
  }

  setSize(width, height) {
    this.resolution.set(width, height);
  }

  _collectSelectedIds(renderer) {
    const ids = [];
    const seen = new Set();
    const pushId = (id) => {
      if (!id || seen.has(id)) return;
      seen.add(id);
      ids.push(id);
    };
    for (const item of (this.selectedObjects ?? [])) {
      if (!item) continue;
      if (typeof item === 'string') {
        pushId(item);
        continue;
      }
      if (typeof item.traverse === 'function') {
        let addedAny = false;
        item.traverse((node) => {
          if (node.isMesh || node.isPoints || node.isLine || node.isSprite) {
            const gid = renderer?._getObjectGelatinId?.(node) ?? (node.name || `three_obj_${node.id}`);
            pushId(gid);
            addedAny = true;
          }
        });
        if (!addedAny) {
          pushId(renderer?._getObjectGelatinId?.(item) ?? (item.name || `three_obj_${item.id}`));
        }
      } else {
        pushId(renderer?._getObjectGelatinId?.(item) ?? (item.name || `three_obj_${item.id}`));
      }
    }
    return ids;
  }

  _applyToGelatinRenderer(renderer) {
    if (!renderer?._nativePostFx) return;
    const ids = this._collectSelectedIds(renderer);
    renderer._nativePostFx.selection = {
      ids,
      color: [this.visibleEdgeColor.r, this.visibleEdgeColor.g, this.visibleEdgeColor.b],
      occludedColor: [this.hiddenEdgeColor.r, this.hiddenEdgeColor.g, this.hiddenEdgeColor.b],
      width: Math.max(1, Number(this.edgeThickness) * 2),
      strength: Number(this.edgeStrength) || 3.0,
      glow: Number(this.edgeGlow) || 0,
      opacity: Math.min(1, Math.max(0.1, (Number(this.edgeStrength) || 3) / 3)),
      pulsePeriod: Number(this.pulsePeriod) || 0,
    };
  }

  render() {
    // Handled natively via Gelatin JFA outline pass (`_applyToGelatinRenderer` -> `viewer.setSelection`)!
  }

  dispose() {
    this.selectedObjects.length = 0;
  }
}
