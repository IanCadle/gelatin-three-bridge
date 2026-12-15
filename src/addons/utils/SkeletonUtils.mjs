// SkeletonUtils (`clone`, `retarget`, `retargetClip`, `getBones`, `getBoneByName`) compatible with Three.js r187.
import { AnimationClip, QuaternionKeyframeTrack, VectorKeyframeTrack } from '../../animation.mjs';
import { Matrix4, Quaternion, Vector3 } from '../../math.mjs';
import { Skeleton } from '../../scene-graph.mjs';

function parallelTraverse(a, b, callback) {
  callback(a, b);
  for (let i = 0; i < a.children.length; i++) {
    if (b.children[i]) parallelTraverse(a.children[i], b.children[i], callback);
  }
}

export function clone(source) {
  const sourceLookup = new Map();
  const cloneLookup = new Map();

  const cloned = source.clone(true);

  parallelTraverse(source, cloned, (sourceNode, clonedNode) => {
    sourceLookup.set(clonedNode, sourceNode);
    cloneLookup.set(sourceNode, clonedNode);
  });

  cloned.traverse((node) => {
    if (!node.isSkinnedMesh) return;
    const sourceMesh = sourceLookup.get(node);
    const sourceSkeleton = sourceMesh?.skeleton;
    if (!sourceSkeleton) return;

    const bones = sourceSkeleton.bones.map((b) => cloneLookup.get(b) ?? b);
    const boneInverses = sourceSkeleton.boneInverses.map((m) => m.clone());
    node.bind(new Skeleton(bones, boneInverses), sourceMesh.bindMatrix.clone());
  });

  return cloned;
}

export function getBones(skeleton) {
  return Array.isArray(skeleton) ? skeleton : (skeleton?.bones ?? []);
}

export function getBoneByName(name, skeleton) {
  const bones = getBones(skeleton);
  for (let i = 0; i < bones.length; i++) {
    if (bones[i].name === name) return bones[i];
  }
  return undefined;
}

export function retarget(target, source, options = {}) {
  const names = options.names ?? {};
  const targetBones = getBones(target.isObject3D ? target.skeleton ?? [] : target);
  const sourceBones = getBones(source.isObject3D ? source.skeleton ?? [] : source);
  const sourceMap = new Map();
  for (const b of sourceBones) sourceMap.set(b.name, b);

  const hipName = options.hip ?? 'hip';
  const scale = options.scale ?? 1;

  for (const tb of targetBones) {
    const srcName = names[tb.name] ?? tb.name;
    const sb = sourceMap.get(srcName);
    if (!sb) continue;
    tb.quaternion.copy(sb.quaternion);
    if (tb.name === hipName) {
      tb.position.copy(sb.position).multiplyScalar(scale);
    }
  }
}

export function retargetClip(target, source, clip, options = {}) {
  const names = options.names ?? {};
  const scale = options.scale ?? 1;
  const tracks = [];
  const _v = new Vector3();
  const _q = new Quaternion();
  void Matrix4; void target; void source;

  for (const track of (clip?.tracks ?? [])) {
    const dot = track.name.indexOf('.');
    const boneName = dot >= 0 ? track.name.slice(0, dot) : track.name;
    const prop = dot >= 0 ? track.name.slice(dot + 1) : '';
    const mappedName = names[boneName] ?? boneName;
    const newName = prop ? `${mappedName}.${prop}` : mappedName;
    const times = Float32Array.from(track.times);
    const values = Float32Array.from(track.values);

    if (prop === 'position') {
      for (let i = 0; i < values.length; i += 3) {
        _v.set(values[i], values[i + 1], values[i + 2]).multiplyScalar(scale);
        values[i] = _v.x; values[i + 1] = _v.y; values[i + 2] = _v.z;
      }
      tracks.push(new VectorKeyframeTrack(newName, times, values));
    } else if (prop === 'quaternion') {
      for (let i = 0; i < values.length; i += 4) {
        _q.set(values[i], values[i + 1], values[i + 2], values[i + 3]).normalize();
        values[i] = _q.x; values[i + 1] = _q.y; values[i + 2] = _q.z; values[i + 3] = _q.w;
      }
      tracks.push(new QuaternionKeyframeTrack(newName, times, values));
    } else {
      tracks.push(new VectorKeyframeTrack(newName, times, values));
    }
  }

  return new AnimationClip(options.name ?? clip?.name ?? 'retargeted', clip?.duration ?? -1, tracks);
}
