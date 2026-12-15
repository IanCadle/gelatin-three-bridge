// `@gelatin/three-bridge/addons/libs/tween.module.mjs`
// Drop-in replacement for `three/addons/libs/tween.module.js` (`@tweenjs/tween.js`).
// Zero-dependency ESM supporting `Tween`, `Group`, `Easing`, `Interpolation`, `now`, `update`, and default export.

export function now() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

export const Easing = {
  Linear: {
    None: (k) => k,
  },
  Quadratic: {
    In: (k) => k * k,
    Out: (k) => k * (2 - k),
    InOut: (k) => ((k *= 2) < 1 ? 0.5 * k * k : -0.5 * (--k * (k - 2) - 1)),
  },
  Cubic: {
    In: (k) => k * k * k,
    Out: (k) => --k * k * k + 1,
    InOut: (k) => ((k *= 2) < 1 ? 0.5 * k * k * k : 0.5 * ((k -= 2) * k * k + 2)),
  },
  Quartic: {
    In: (k) => k * k * k * k,
    Out: (k) => 1 - (--k * k * k * k),
    InOut: (k) => ((k *= 2) < 1 ? 0.5 * k * k * k * k : -0.5 * ((k -= 2) * k * k * k - 2)),
  },
  Quintic: {
    In: (k) => k * k * k * k * k,
    Out: (k) => --k * k * k * k * k + 1,
    InOut: (k) => ((k *= 2) < 1 ? 0.5 * k * k * k * k * k : 0.5 * ((k -= 2) * k * k * k * k + 2)),
  },
  Sinusoidal: {
    In: (k) => 1 - Math.sin(((1 - k) * Math.PI) / 2),
    Out: (k) => Math.sin((k * Math.PI) / 2),
    InOut: (k) => 0.5 * (1 - Math.sin(Math.PI * (0.5 - k))),
  },
  Exponential: {
    In: (k) => (k === 0 ? 0 : Math.pow(1024, k - 1)),
    Out: (k) => (k === 1 ? 1 : 1 - Math.pow(2, -10 * k)),
    InOut: (k) => {
      if (k === 0) return 0;
      if (k === 1) return 1;
      if ((k *= 2) < 1) return 0.5 * Math.pow(1024, k - 1);
      return 0.5 * (-Math.pow(2, -10 * (k - 1)) + 2);
    },
  },
  Circular: {
    In: (k) => 1 - Math.sqrt(1 - k * k),
    Out: (k) => Math.sqrt(1 - (--k * k)),
    InOut: (k) => ((k *= 2) < 1 ? -0.5 * (Math.sqrt(1 - k * k) - 1) : 0.5 * (Math.sqrt(1 - (k -= 2) * k) + 1)),
  },
  Elastic: {
    In: (k) => {
      if (k === 0) return 0;
      if (k === 1) return 1;
      return -Math.pow(2, 10 * (k - 1)) * Math.sin((k - 1.1) * 5 * Math.PI);
    },
    Out: (k) => {
      if (k === 0) return 0;
      if (k === 1) return 1;
      return Math.pow(2, -10 * k) * Math.sin((k - 0.1) * 5 * Math.PI) + 1;
    },
    InOut: (k) => {
      if (k === 0) return 0;
      if (k === 1) return 1;
      k *= 2;
      if (k < 1) return -0.5 * Math.pow(2, 10 * (k - 1)) * Math.sin((k - 1.1) * 5 * Math.PI);
      return 0.5 * Math.pow(2, -10 * (k - 1)) * Math.sin((k - 1.1) * 5 * Math.PI) + 1;
    },
  },
  Back: {
    In: (k) => { const s = 1.70158; return k === 1 ? 1 : k * k * ((s + 1) * k - s); },
    Out: (k) => { const s = 1.70158; return k === 0 ? 0 : --k * k * ((s + 1) * k + s) + 1; },
    InOut: (k) => {
      const s = 1.70158 * 1.525;
      if ((k *= 2) < 1) return 0.5 * (k * k * ((s + 1) * k - s));
      return 0.5 * ((k -= 2) * k * ((s + 1) * k + s) + 2);
    },
  },
  Bounce: {
    In: (k) => 1 - Easing.Bounce.Out(1 - k),
    Out: (k) => {
      if (k < 1 / 2.75) return 7.5625 * k * k;
      if (k < 2 / 2.75) return 7.5625 * (k -= 1.5 / 2.75) * k + 0.75;
      if (k < 2.5 / 2.75) return 7.5625 * (k -= 2.25 / 2.75) * k + 0.9375;
      return 7.5625 * (k -= 2.625 / 2.75) * k + 0.984375;
    },
    InOut: (k) => (k < 0.5 ? Easing.Bounce.In(k * 2) * 0.5 : Easing.Bounce.Out(k * 2 - 1) * 0.5 + 0.5),
  },
};

const _linear = (p0, p1, t) => (p1 - p0) * t + p0;
const _factorial = (n) => { let r = 1; for (let i = 2; i <= n; i++) r *= i; return r; };
const _bernstein = (n, i) => _factorial(n) / (_factorial(i) * _factorial(n - i));
const _catmullRom = (p0, p1, p2, p3, t) => {
  const v0 = (p2 - p0) * 0.5;
  const v1 = (p3 - p1) * 0.5;
  const t2 = t * t;
  const t3 = t * t2;
  return (2 * p1 - 2 * p2 + v0 + v1) * t3 + (-3 * p1 + 3 * p2 - 2 * v0 - v1) * t2 + v0 * t + p1;
};

export const Interpolation = {
  Linear(v, k) {
    const m = v.length - 1;
    const f = m * k;
    const i = Math.floor(f);
    if (k < 0) return _linear(v[0], v[1], f);
    if (k > 1) return _linear(v[m], v[m - 1], m - f);
    return _linear(v[i], v[i + 1 > m ? m : i + 1], f - i);
  },
  Bezier(v, k) {
    let b = 0;
    const n = v.length - 1;
    for (let i = 0; i <= n; i++) {
      b += Math.pow(1 - k, n - i) * Math.pow(k, i) * v[i] * _bernstein(n, i);
    }
    return b;
  },
  CatmullRom(v, k) {
    const m = v.length - 1;
    let f = m * k;
    let i = Math.floor(f);
    if (v[0] === v[m]) {
      if (k < 0) i = Math.floor((f = m * (1 + k)));
      return _catmullRom(v[(i - 1 + m) % m], v[i], v[(i + 1) % m], v[(i + 2) % m], f - i);
    }
    if (k < 0) return v[0] - (_catmullRom(v[0], v[0], v[1], v[1], -f) - v[0]);
    if (k > 1) return v[m] - (_catmullRom(v[m], v[m], v[m - 1], v[m - 1], f - m) - v[m]);
    return _catmullRom(v[i ? i - 1 : 0], v[i], v[m < i + 1 ? m : i + 1], v[m < i + 2 ? m : i + 2], f - i);
  },
};

let _nextId = 0;

export class Group {
  constructor(...tweens) {
    this._tweens = new Map();
    for (const t of tweens) this.add(t);
  }
  getAll() { return Array.from(this._tweens.values()); }
  removeAll() { this._tweens.clear(); }
  add(...tweens) {
    for (const t of tweens) {
      if (t) this._tweens.set(t.getId(), t);
    }
  }
  remove(...tweens) {
    for (const t of tweens) {
      if (t) this._tweens.delete(t.getId());
    }
  }
  update(time = now(), preserve = false) {
    if (this._tweens.size === 0) return false;
    const list = Array.from(this._tweens.values());
    for (const t of list) {
      if (t.update(time) === false && !preserve) {
        this._tweens.delete(t.getId());
      }
    }
    return true;
  }
}

const _defaultGroup = new Group();

export class Tween {
  constructor(object, group = _defaultGroup) {
    this._id = _nextId++;
    this._object = object;
    this._group = group;
    this._valuesStart = {};
    this._valuesEnd = {};
    this._valuesStartRepeat = {};
    this._duration = 1000;
    this._delayTime = 0;
    this._repeat = 0;
    this._initialRepeat = 0;
    this._repeatDelayTime = undefined;
    this._yoyo = false;
    this._reversed = false;
    this._isPlaying = false;
    this._isPaused = false;
    this._pauseStart = 0;
    this._startTime = null;
    this._onStartFired = false;
    this._onEveryStartFired = false;
    this._easingFunction = Easing.Linear.None;
    this._interpolationFunction = Interpolation.Linear;
    this._chainedTweens = [];
    this._onStartCallback = null;
    this._onEveryStartCallback = null;
    this._onUpdateCallback = null;
    this._onRepeatCallback = null;
    this._onCompleteCallback = null;
    this._onStopCallback = null;
  }

  getId() { return this._id; }
  isPlaying() { return this._isPlaying; }
  isPaused() { return this._isPaused; }

  to(properties, duration) {
    this._valuesEnd = Object.assign({}, properties);
    if (duration !== undefined) this._duration = duration;
    return this;
  }
  duration(d = 1000) { this._duration = d; return this; }
  delay(amount = 0) { this._delayTime = amount; return this; }
  repeat(times = 0) { this._initialRepeat = times; this._repeat = times; return this; }
  repeatDelay(amount) { this._repeatDelayTime = amount; return this; }
  yoyo(yoyo = false) { this._yoyo = yoyo; return this; }
  easing(fn = Easing.Linear.None) { this._easingFunction = fn; return this; }
  interpolation(fn = Interpolation.Linear) { this._interpolationFunction = fn; return this; }
  chain(...tweens) { this._chainedTweens = tweens; return this; }
  onStart(cb) { this._onStartCallback = cb; return this; }
  onEveryStart(cb) { this._onEveryStartCallback = cb; return this; }
  onUpdate(cb) { this._onUpdateCallback = cb; return this; }
  onRepeat(cb) { this._onRepeatCallback = cb; return this; }
  onComplete(cb) { this._onCompleteCallback = cb; return this; }
  onStop(cb) { this._onStopCallback = cb; return this; }

  _setupStartValues(obj, endProps, startOut, repeatOut) {
    for (const prop of Object.keys(endProps)) {
      const cur = obj[prop];
      const end = endProps[prop];
      if (cur === undefined) continue;
      if (Array.isArray(end)) {
        startOut[prop] = cur;
        repeatOut[prop] = cur;
      } else if (end !== null && typeof end === 'object' && cur !== null && typeof cur === 'object') {
        startOut[prop] = {};
        repeatOut[prop] = {};
        this._setupStartValues(cur, end, startOut[prop], repeatOut[prop]);
      } else {
        const num = Number(cur);
        startOut[prop] = num;
        repeatOut[prop] = num;
      }
    }
  }

  start(time = now()) {
    if (this._isPlaying) return this;
    this._group?.add(this);
    this._repeat = this._initialRepeat;
    this._reversed = false;
    this._isPlaying = true;
    this._isPaused = false;
    this._onStartFired = false;
    this._onEveryStartFired = false;
    this._startTime = time + this._delayTime;
    this._valuesStart = {};
    this._valuesStartRepeat = {};
    this._setupStartValues(this._object, this._valuesEnd, this._valuesStart, this._valuesStartRepeat);
    return this;
  }

  stop() {
    if (!this._isPlaying) return this;
    this._group?.remove(this);
    this._isPlaying = false;
    this._isPaused = false;
    this._onStopCallback?.(this._object);
    for (const t of this._chainedTweens) t.stop();
    return this;
  }

  end() {
    this.update(Infinity);
    return this;
  }

  pause(time = now()) {
    if (this._isPaused || !this._isPlaying) return this;
    this._isPaused = true;
    this._pauseStart = time;
    this._group?.remove(this);
    return this;
  }

  resume(time = now()) {
    if (!this._isPaused || !this._isPlaying) return this;
    this._isPaused = false;
    this._startTime += time - this._pauseStart;
    this._pauseStart = 0;
    this._group?.add(this);
    return this;
  }

  _applyProperties(obj, startVals, endVals, val) {
    for (const prop of Object.keys(endVals)) {
      if (!(prop in startVals)) continue;
      const start = startVals[prop];
      const end = endVals[prop];
      if (Array.isArray(end)) {
        const series = [start, ...end];
        obj[prop] = this._interpolationFunction(series, val);
      } else if (end !== null && typeof end === 'object' && start !== null && typeof start === 'object') {
        this._applyProperties(obj[prop], start, end, val);
      } else if (typeof end === 'string') {
        const target = (end.startsWith('+') || end.startsWith('-')) ? start + parseFloat(end) : parseFloat(end);
        obj[prop] = start + (target - start) * val;
      } else if (typeof end === 'number') {
        obj[prop] = start + (end - start) * val;
      }
    }
  }

  update(time = now()) {
    if (!this._isPlaying) return false;
    if (this._isPaused) return true;
    if (time < this._startTime) return true;

    if (!this._onStartFired) {
      this._onStartFired = true;
      this._onStartCallback?.(this._object);
    }
    if (!this._onEveryStartFired) {
      this._onEveryStartFired = true;
      this._onEveryStartCallback?.(this._object);
    }

    let elapsed = this._duration === 0 ? 1 : (time - this._startTime) / this._duration;
    elapsed = elapsed > 1 ? 1 : elapsed < 0 ? 0 : elapsed;

    const value = this._easingFunction(elapsed);
    this._applyProperties(this._object, this._valuesStart, this._valuesEnd, value);
    this._onUpdateCallback?.(this._object, elapsed);

    if (elapsed === 1) {
      if (this._repeat > 0) {
        if (Number.isFinite(this._repeat)) this._repeat--;
        for (const prop of Object.keys(this._valuesStartRepeat)) {
          if (this._yoyo) {
            const tmp = this._valuesStartRepeat[prop];
            this._valuesStartRepeat[prop] = this._valuesEnd[prop];
            this._valuesEnd[prop] = tmp;
          }
          this._valuesStart[prop] = this._valuesStartRepeat[prop];
        }
        if (this._yoyo) this._reversed = !this._reversed;
        this._startTime = time + (this._repeatDelayTime !== undefined ? this._repeatDelayTime : this._delayTime);
        this._onEveryStartFired = false;
        this._onRepeatCallback?.(this._object);
        return true;
      }
      this._isPlaying = false;
      this._onCompleteCallback?.(this._object);
      for (const t of this._chainedTweens) t.start(this._startTime + this._duration);
      return false;
    }
    return true;
  }
}

export function getAll() { return _defaultGroup.getAll(); }
export function removeAll() { _defaultGroup.removeAll(); }
export function add(...tweens) { _defaultGroup.add(...tweens); }
export function remove(...tweens) { _defaultGroup.remove(...tweens); }
export function update(time = now(), preserve = false) { return _defaultGroup.update(time, preserve); }

export default {
  now,
  Easing,
  Interpolation,
  Group,
  Tween,
  getAll,
  removeAll,
  add,
  remove,
  update,
};
