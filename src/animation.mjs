// Three.js r187 AnimationMixer / AnimationClip / KeyframeTrack hierarchy backed by @gelatin/engine/anim when bound to Gelatin assets.
import { createAnimationMixer } from '@gelatin/engine/anim';
import { InterpolateDiscrete, InterpolateLinear, LoopOnce, LoopPingPong, LoopRepeat } from './constants.mjs';
import { EventDispatcher, MathUtils, Quaternion } from './math.mjs';

export class KeyframeTrack {
  constructor(name, times, values, interpolation = InterpolateLinear) {
    this.name = name;
    this.times = times instanceof Float32Array ? times : Float32Array.from(times ?? []);
    this.values = values instanceof Float32Array ? values : Float32Array.from(values ?? []);
    this._interp = interpolation;
  }
  getValueSize() { return this.times.length ? this.values.length / this.times.length : 1; }
  getInterpolation() { return this._interp; }
  setInterpolation(i) { this._interp = i; return this; }
  clone() { return new this.constructor(this.name, this.times.slice(), this.values.slice(), this._interp); }
  evaluate(time, out) {
    const t = this.times, v = this.values, n = t.length, s = this.getValueSize();
    if (!n) return out;
    if (time <= t[0]) { for (let k = 0; k < s; k++) out[k] = v[k]; return out; }
    if (time >= t[n - 1]) { const o = (n - 1) * s; for (let k = 0; k < s; k++) out[k] = v[o + k]; return out; }
    let lo = 0, hi = n - 1;
    while (lo + 1 < hi) { const mid = (lo + hi) >> 1; if (t[mid] <= time) lo = mid; else hi = mid; }
    const o0 = lo * s, o1 = hi * s;
    if (this._interp === InterpolateDiscrete) { for (let k = 0; k < s; k++) out[k] = v[o0 + k]; return out; }
    const a = (time - t[lo]) / Math.max(t[hi] - t[lo], 1e-8);
    if (this.ValueTypeName === 'quaternion' && s === 4) {
      _qa.set(v[o0], v[o0 + 1], v[o0 + 2], v[o0 + 3]);
      _qb.set(v[o1], v[o1 + 1], v[o1 + 2], v[o1 + 3]);
      _qa.slerp(_qb, a);
      out[0] = _qa.x; out[1] = _qa.y; out[2] = _qa.z; out[3] = _qa.w;
      return out;
    }
    for (let k = 0; k < s; k++) out[k] = v[o0 + k] + (v[o1 + k] - v[o0 + k]) * a;
    return out;
  }
}

export class VectorKeyframeTrack extends KeyframeTrack { constructor(n, t, v, i) { super(n, t, v, i); this.ValueTypeName = 'vector'; } }
export class QuaternionKeyframeTrack extends KeyframeTrack { constructor(n, t, v, i) { super(n, t, v, i); this.ValueTypeName = 'quaternion'; } }
export class NumberKeyframeTrack extends KeyframeTrack { constructor(n, t, v, i) { super(n, t, v, i); this.ValueTypeName = 'number'; } }
export class BooleanKeyframeTrack extends KeyframeTrack { constructor(n, t, v) { super(n, t, v, InterpolateDiscrete); this.ValueTypeName = 'bool'; } }
export class StringKeyframeTrack extends KeyframeTrack { constructor(n, t, v) { super(n, t, v, InterpolateDiscrete); this.ValueTypeName = 'string'; } }
export class ColorKeyframeTrack extends KeyframeTrack { constructor(n, t, v, i) { super(n, t, v, i); this.ValueTypeName = 'color'; } }

export class AnimationClip {
  constructor(name = '', duration = -1, tracks = []) {
    this.name = name;
    this.tracks = tracks;
    this.duration = duration;
    this.uuid = MathUtils.generateUUID();
    if (this.duration < 0) this.resetDuration();
  }
  resetDuration() {
    let maxD = 0;
    for (const tr of this.tracks) if (tr.times.length) maxD = Math.max(maxD, tr.times[tr.times.length - 1]);
    this.duration = maxD;
    return this;
  }
  clone() { return new AnimationClip(this.name, this.duration, this.tracks.map((t) => t.clone())); }
  static findByName(clips, name) { return (clips ?? []).find((c) => c.name === name) ?? null; }
  static fromRetargeted(retargeted) {
    if (!retargeted) return new AnimationClip('', 0, []);
    if (retargeted instanceof AnimationClip) return retargeted;
    const tracks = (retargeted.tracks ?? []).map((tr) => {
      if (tr instanceof KeyframeTrack) return tr;
      const prop = tr.property ?? String(tr.name ?? '').split('.').pop();
      const name = tr.name ?? (tr.bone ? `${tr.bone}.${prop}` : prop);
      if (prop === 'quaternion' || prop === 'rotation') {
        return new QuaternionKeyframeTrack(name.replace(/\.rotation$/, '.quaternion'), tr.times, tr.values);
      }
      if (prop === 'position' || prop === 'scale' || prop === 'translation') {
        return new VectorKeyframeTrack(name.replace(/\.translation$/, '.position'), tr.times, tr.values);
      }
      return new NumberKeyframeTrack(name, tr.times, tr.values);
    });
    return new AnimationClip(retargeted.name ?? 'retargeted', retargeted.duration ?? -1, tracks);
  }
}

export class AnimationAction {
  constructor(mixer, clip, localRoot = null) {
    this._mixer = mixer;
    this._clip = clip;
    this._localRoot = localRoot;
    this.time = 0;
    this.timeScale = 1;
    this.weight = 1;
    this.loop = LoopRepeat;
    this.repetitions = Infinity;
    this.paused = false;
    this.enabled = true;
    this.clampWhenFinished = false;
    this._running = false;
  }
  getClip() { return this._clip; }
  getMixer() { return this._mixer; }
  getRoot() { return this._localRoot ?? this._mixer._root; }
  play() { this._running = true; this.paused = false; this._mixer._activate(this); return this; }
  stop() { this._running = false; this.time = 0; this._mixer._deactivate(this); return this; }
  reset() { this.paused = false; this.enabled = true; this.time = 0; return this; }
  isRunning() { return this._running && this.enabled && !this.paused; }
  setLoop(mode, reps = Infinity) { this.loop = mode; this.repetitions = reps; return this; }
  setEffectiveTimeScale(s) { this.timeScale = s; return this; }
  setEffectiveWeight(w) { this.weight = w; return this; }
  fadeIn() { this.weight = 1; return this; }
  fadeOut() { this.weight = 0; return this; }
  crossFadeTo(other) { other.play(); this.stop(); return this; }
}

function findBoneOrNode(root, name) {
  if (!root || !name) return null;
  if (root.name === name) return root;
  if (root.skeleton?.bones) {
    for (const b of root.skeleton.bones) {
      if (b && b.name === name) return b;
    }
  }
  const byName = root.getObjectByName?.(name);
  if (byName) return byName;
  if (Array.isArray(root.children)) {
    const stack = [...root.children];
    while (stack.length) {
      const cur = stack.pop();
      if (!cur) continue;
      if (cur.name === name) return cur;
      if (cur.skeleton?.bones) {
        for (const b of cur.skeleton.bones) if (b && b.name === name) return b;
      }
      if (Array.isArray(cur.children)) stack.push(...cur.children);
    }
  }
  return null;
}

function resolveBinding(root, trackName) {
  const boneMatch = /^(?:.*\.)?bones\[([^\]]+)\]\.([^.]+)$/.exec(trackName);
  if (boneMatch) {
    const target = findBoneOrNode(root, boneMatch[1]);
    return { target, prop: boneMatch[2] };
  }
  const parts = trackName.split('.');
  const prop = parts.pop();
  const nodeName = parts.join('.');
  const target = !nodeName || root.name === nodeName ? root : (findBoneOrNode(root, nodeName) ?? root);
  return { target, prop };
}

export class AnimationMixer extends EventDispatcher {
  constructor(root) {
    super();
    this._root = root;
    this.time = 0;
    this.timeScale = 1;
    this._actions = new Map();
    this._active = new Set();
    // If root carries a Gelatin imported asset with animations/skeleton, wire @gelatin/engine/anim natively!
    this._g4Mixer = root?.userData?._g4Asset?.animations?.length
      ? createAnimationMixer(root.userData._g4Asset)
      : null;
  }
  getRoot() { return this._root; }
  clipAction(clip, optionalRoot) {
    const key = clip?.uuid ?? clip?.name ?? String(clip);
    let act = this._actions.get(key);
    if (!act) {
      const resolved = typeof clip === 'string' ? AnimationClip.findByName(this._root?.animations, clip) : clip;
      act = new AnimationAction(this, resolved, optionalRoot ?? null);
      this._actions.set(key, act);
    }
    return act;
  }
  existingAction(clip) { return this._actions.get(clip?.uuid ?? clip?.name) ?? null; }
  _activate(a) { this._active.add(a); }
  _deactivate(a) { this._active.delete(a); }
  stopAllAction() { for (const a of [...this._active]) a.stop(); return this; }

  update(deltaTime) {
    const dt = deltaTime * this.timeScale;
    this.time += dt;
    if (this._g4Mixer) this._g4Mixer.update(dt);
    const tmp = new Float32Array(16);
    for (const act of this._active) {
      if (!act.isRunning() || !act._clip) continue;
      const dur = act._clip.duration;
      act.time += dt * act.timeScale;
      let t = act.time;
      if (dur > 0) {
        if (act.loop === LoopOnce) {
          if (t >= dur) { t = act.clampWhenFinished ? dur : 0; act._running = false; this.dispatchEvent({ type: 'finished', action: act }); }
        } else if (act.loop === LoopPingPong) {
          const cyc = Math.floor(t / dur), rem = t - cyc * dur;
          t = cyc % 2 === 0 ? rem : dur - rem;
        } else {
          t = ((t % dur) + dur) % dur;
        }
      }
      const root = act.getRoot();
      for (const tr of act._clip.tracks) {
        const s = tr.getValueSize();
        const out = s <= 16 ? tmp : new Float32Array(s);
        tr.evaluate(t, out);
        const { target, prop } = resolveBinding(root, tr.name);
        if (!target) continue;
        if (prop === 'position' && target.position) { target.position.set(out[0], out[1], out[2]); target._markLocalDirty?.(); }
        else if (prop === 'quaternion' && target.quaternion) { target.quaternion.set(out[0], out[1], out[2], out[3]); }
        else if (prop === 'scale' && target.scale) { target.scale.set(out[0], out[1], out[2]); target._markLocalDirty?.(); }
        else if (prop === 'morphTargetInfluences' && target.morphTargetInfluences) {
          for (let k = 0; k < Math.min(s, target.morphTargetInfluences.length); k++) target.morphTargetInfluences[k] = out[k];
        } else if (prop in target) {
          target[prop] = s === 1 ? out[0] : Array.from(out.subarray(0, s));
        }
      }
    }
    return this;
  }
}

const _RESERVED_CHARS_RE = /[\[\].:/\\]/g;
const _TRACK_RE = /^(?:([^./\\[\]:]+)(?:[./\\]))?(?:([^./\\[\]:]+)(?:\[([^\]]+)\])?\.)?([^./\\[\]:]+)(?:\[([^\]]+)\])?$/;

export class PropertyBinding {
  constructor(rootNode, path, parsedPath) {
    this.path = path;
    this.parsedPath = parsedPath ?? PropertyBinding.parseTrackName(path);
    this.node = PropertyBinding.findNode(rootNode, this.parsedPath.nodeName) ?? rootNode;
    this.rootNode = rootNode;
    this.targetObject = this.node;
    this.propertyName = this.parsedPath.propertyName;
    this.propertyIndex = this.parsedPath.propertyIndex;
    this.resolvedProperty = null;
  }

  static create(root, path, parsedPath) {
    return new PropertyBinding(root, path, parsedPath);
  }

  static sanitizeNodeName(name) {
    return String(name ?? '').replace(/\s/g, '_').replace(_RESERVED_CHARS_RE, '');
  }

  static parseTrackName(trackName) {
    const str = String(trackName ?? '');
    const parts = str.split('.');
    let propertyPart = parts.pop() ?? '';
    let propertyIndex = undefined;
    const idxMatch = /^([^[\]]+)\[([^\]]+)\]$/.exec(propertyPart);
    if (idxMatch) {
      propertyPart = idxMatch[1];
      propertyIndex = idxMatch[2];
    }
    let objectName = undefined;
    let objectIndex = undefined;
    let nodeName = '';
    if (parts.length > 0) {
      const last = parts[parts.length - 1];
      const objMatch = /^([^[\]]+)\[([^\]]+)\]$/.exec(last);
      if (objMatch && (objMatch[1] === 'bones' || objMatch[1] === 'materials' || objMatch[1] === 'morphTargetInfluences')) {
        parts.pop();
        objectName = objMatch[1];
        objectIndex = objMatch[2];
      }
      nodeName = parts.join('.');
    }
    void _TRACK_RE;
    return {
      nodeName: nodeName || undefined,
      objectName,
      objectIndex,
      propertyName: propertyPart,
      propertyIndex,
    };
  }

  static findNode(root, nodeName) {
    if (!root) return null;
    if (!nodeName || nodeName === '' || nodeName === '.' || nodeName === -1 || nodeName === root.name || nodeName === root.uuid) {
      return root;
    }
    if (root.skeleton?.bones) {
      for (const bone of root.skeleton.bones) {
        if (bone.name === nodeName) return bone;
      }
    }
    if (typeof root.getObjectByName === 'function') {
      const found = root.getObjectByName(nodeName);
      if (found) return found;
    }
    if (Array.isArray(root.children)) {
      const stack = [...root.children];
      while (stack.length) {
        const cur = stack.pop();
        if (cur.name === nodeName || cur.uuid === nodeName) return cur;
        if (Array.isArray(cur.children)) stack.push(...cur.children);
      }
    }
    return null;
  }

  bind() {
    let target = this.node;
    const p = this.parsedPath;
    if (!target) return;
    if (p.objectName) {
      target = target[p.objectName];
      if (target && p.objectIndex !== undefined) target = target[p.objectIndex];
    }
    this.targetObject = target;
    this.resolvedProperty = target ? target[p.propertyName] : null;
  }

  unbind() {
    this.node = null;
    this.targetObject = null;
    this.resolvedProperty = null;
  }

  getValue(targetArray, offset = 0) {
    if (!this.targetObject) this.bind();
    const t = this.targetObject;
    if (!t) return;
    const prop = t[this.propertyName];
    if (this.propertyIndex !== undefined && prop) {
      targetArray[offset] = prop[this.propertyIndex];
    } else if (prop && typeof prop.toArray === 'function') {
      prop.toArray(targetArray, offset);
    } else if (ArrayBuffer.isView(prop) || Array.isArray(prop)) {
      for (let i = 0; i < prop.length; i++) targetArray[offset + i] = prop[i];
    } else if (prop !== undefined) {
      targetArray[offset] = prop;
    }
  }

  setValue(sourceArray, offset = 0) {
    if (!this.targetObject) this.bind();
    const t = this.targetObject;
    if (!t) return;
    const prop = t[this.propertyName];
    if (this.propertyIndex !== undefined && prop) {
      prop[this.propertyIndex] = sourceArray[offset];
    } else if (prop && typeof prop.fromArray === 'function') {
      prop.fromArray(sourceArray, offset);
      t._markLocalDirty?.();
    } else {
      t[this.propertyName] = sourceArray[offset];
    }
  }
}

const _qa = new Quaternion(), _qb = new Quaternion();
