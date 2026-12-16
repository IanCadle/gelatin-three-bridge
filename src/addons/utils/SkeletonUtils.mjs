// SkeletonUtils (`clone`, `retarget`, `retargetClip`, `getBones`, `getBoneByName`, `buildRetargetMap`, `resolveHumanoidBoneName`)
// Wave 6 B8: 55-slot humanoid alias table (Mixamo, VRM, ReadyPlayerMe, UE4/UE5, Unity, Rigify),
// exact bind-pose world-rotation delta transfer (T-pose <-> A-pose + differing joint axes),
// missing intermediate bone composition, and hip-height root translation scaling.
import { AnimationClip, QuaternionKeyframeTrack, VectorKeyframeTrack } from '../../animation.mjs';
import { Matrix4, Quaternion, Vector3 } from '../../math.mjs';
import { Skeleton } from '../../scene-graph.mjs';

let _gelatinRetargetMod = null;
let _gelatinRetargetAttempted = false;

/** Lazily load Gelatin Wave 6 `@gelatin/engine/anim/graph` if available (never eagerly imported at module top level). */
export async function loadGelatinRetargeter() {
  if (_gelatinRetargetAttempted) return _gelatinRetargetMod;
  _gelatinRetargetAttempted = true;
  try {
    _gelatinRetargetMod = await import('@gelatin/engine/anim/graph');
  } catch {
    _gelatinRetargetMod = null;
  }
  return _gelatinRetargetMod;
}

/** 55 canonical humanoid slots mapped to normalized alias tokens across Mixamo, VRM, RPM, UE4/UE5, Unity, and Rigify. */
export const HUMANOID_ALIASES = Object.freeze({
  hips: ['hips', 'hip', 'pelvis', 'rootmotion', 'c_root', 'root_x'],
  spine: ['spine', 'spine0', 'spine01', 'spine1', 'lowerback', 'torso', 'abdomen'],
  chest: ['chest', 'spine2', 'spine02', 'midspine', 'ribcage', 'upperabdomen'],
  upperChest: ['upperchest', 'spine3', 'spine03', 'spine04', 'uppertorso'],
  neck: ['neck', 'neck01', 'neck1', 'c_neck'],
  head: ['head', 'head01', 'c_head'],
  leftEye: ['lefteye', 'eyel', 'l_eye'],
  rightEye: ['righteye', 'eyer', 'r_eye'],
  jaw: ['jaw', 'chin'],

  leftShoulder: ['leftshoulder', 'shoulderl', 'claviclel', 'leftclavicle', 'collarl', 'leftcollar'],
  leftUpperArm: ['leftupperarm', 'leftarm', 'upperarml', 'arml', 'leftupper_arm', 'upper_arml'],
  leftLowerArm: ['leftlowerarm', 'leftforearm', 'lowerarml', 'forearml', 'leftelbow', 'elbowl'],
  leftHand: ['lefthand', 'handl', 'leftwrist', 'wristl'],

  rightShoulder: ['rightshoulder', 'shoulderr', 'clavicler', 'rightclavicle', 'collarr', 'rightcollar'],
  rightUpperArm: ['rightupperarm', 'rightarm', 'upperarmr', 'armr', 'rightupper_arm', 'upper_armr'],
  rightLowerArm: ['rightlowerarm', 'rightforearm', 'lowerarmr', 'forearmr', 'rightelbow', 'elbowr'],
  rightHand: ['righthand', 'handr', 'rightwrist', 'wristr'],

  leftUpperLeg: ['leftupperleg', 'leftupleg', 'leftthigh', 'thighl', 'uplegl', 'upperlegl', 'leftlegup'],
  leftLowerLeg: ['leftlowerleg', 'leftleg', 'leftcalf', 'leftshin', 'calfl', 'shinl', 'legl', 'lowerlegl', 'leftknee'],
  leftFoot: ['leftfoot', 'footl', 'leftankle', 'anklel'],
  leftToes: ['lefttoes', 'lefttoebase', 'lefttoe', 'toel', 'toesl', 'balll', 'leftball'],

  rightUpperLeg: ['rightupperleg', 'rightupleg', 'rightthigh', 'thighr', 'uplegr', 'upperlegr', 'rightlegup'],
  rightLowerLeg: ['rightlowerleg', 'rightleg', 'rightcalf', 'rightshin', 'calfr', 'shinr', 'legr', 'lowerlegr', 'rightknee'],
  rightFoot: ['rightfoot', 'footr', 'rightankle', 'ankler'],
  rightToes: ['righttoes', 'righttoebase', 'righttoe', 'toer', 'toesr', 'ballr', 'rightball'],

  // 15 Left hand finger bones
  leftThumbProximal: ['lefthandthumb1', 'leftthumbproximal', 'leftthumb1', 'thumb01l', 'thumb1l'],
  leftThumbIntermediate: ['lefthandthumb2', 'leftthumbintermediate', 'leftthumb2', 'thumb02l', 'thumb2l'],
  leftThumbDistal: ['lefthandthumb3', 'leftthumbdistal', 'leftthumb3', 'thumb03l', 'thumb3l'],
  leftIndexProximal: ['lefthandindex1', 'leftindexproximal', 'leftindex1', 'index01l', 'index1l'],
  leftIndexIntermediate: ['lefthandindex2', 'leftindexintermediate', 'leftindex2', 'index02l', 'index2l'],
  leftIndexDistal: ['lefthandindex3', 'leftindexdistal', 'leftindex3', 'index03l', 'index3l'],
  leftMiddleProximal: ['lefthandmiddle1', 'leftmiddleproximal', 'leftmiddle1', 'middle01l', 'middle1l'],
  leftMiddleIntermediate: ['lefthandmiddle2', 'leftmiddleintermediate', 'leftmiddle2', 'middle02l', 'middle2l'],
  leftMiddleDistal: ['lefthandmiddle3', 'leftmiddledistal', 'leftmiddle3', 'middle03l', 'middle3l'],
  leftRingProximal: ['lefthandring1', 'leftringproximal', 'leftring1', 'ring01l', 'ring1l'],
  leftRingIntermediate: ['lefthandring2', 'leftringintermediate', 'leftring2', 'ring02l', 'ring2l'],
  leftRingDistal: ['lefthandring3', 'leftringdistal', 'leftring3', 'ring03l', 'ring3l'],
  leftLittleProximal: ['lefthandpinky1', 'leftlittleproximal', 'leftpinky1', 'pinky01l', 'pinky1l', 'little01l'],
  leftLittleIntermediate: ['lefthandpinky2', 'leftlittleintermediate', 'leftpinky2', 'pinky02l', 'pinky2l', 'little02l'],
  leftLittleDistal: ['lefthandpinky3', 'leftlittledistal', 'leftpinky3', 'pinky03l', 'pinky3l', 'little03l'],

  // 15 Right hand finger bones
  rightThumbProximal: ['righthandthumb1', 'rightthumbproximal', 'rightthumb1', 'thumb01r', 'thumb1r'],
  rightThumbIntermediate: ['righthandthumb2', 'rightthumbintermediate', 'rightthumb2', 'thumb02r', 'thumb2r'],
  rightThumbDistal: ['righthandthumb3', 'rightthumbdistal', 'rightthumb3', 'thumb03r', 'thumb3r'],
  rightIndexProximal: ['righthandindex1', 'rightindexproximal', 'rightindex1', 'index01r', 'index1r'],
  rightIndexIntermediate: ['righthandindex2', 'rightindexintermediate', 'rightindex2', 'index02r', 'index2r'],
  rightIndexDistal: ['righthandindex3', 'rightindexdistal', 'rightindex3', 'index03r', 'index3r'],
  rightMiddleProximal: ['righthandmiddle1', 'rightmiddleproximal', 'rightmiddle1', 'middle01r', 'middle1r'],
  rightMiddleIntermediate: ['righthandmiddle2', 'rightmiddleintermediate', 'rightmiddle2', 'middle02r', 'middle2r'],
  rightMiddleDistal: ['righthandmiddle3', 'rightmiddledistal', 'rightmiddle3', 'middle03r', 'middle3r'],
  rightRingProximal: ['righthandring1', 'rightringproximal', 'rightring1', 'ring01r', 'ring1r'],
  rightRingIntermediate: ['righthandring2', 'rightringintermediate', 'rightring2', 'ring02r', 'ring2r'],
  rightRingDistal: ['righthandring3', 'rightringdistal', 'rightring3', 'ring03r', 'ring3r'],
  rightLittleProximal: ['righthandpinky1', 'rightlittleproximal', 'rightpinky1', 'pinky01r', 'pinky1r', 'little01r'],
  rightLittleIntermediate: ['righthandpinky2', 'rightlittleintermediate', 'rightpinky2', 'pinky02r', 'pinky2r', 'little02r'],
  rightLittleDistal: ['righthandpinky3', 'rightlittledistal', 'rightpinky3', 'pinky03r', 'pinky3r', 'little03r'],
});

const _ALIAS_TO_CANONICAL = new Map();
for (const [canonical, aliases] of Object.entries(HUMANOID_ALIASES)) {
  _ALIAS_TO_CANONICAL.set(canonical.toLowerCase(), canonical);
  for (const a of aliases) _ALIAS_TO_CANONICAL.set(a.replace(/[^a-z0-9]/g, '').toLowerCase(), canonical);
}

const _PREFIX_RE = /^(?:mixamorig\d*[:_]?|valvebiped[._]bip\d*[._]?|bip\d+[._\s-]*|cc_base_|character\d*_|armature[_:.]?|skeleton[:_]|rig[:_]|j_bip_(?:c_)?|def[-_]|org[-_]|mch[-_])/i;

/** Normalize a raw rig bone name and resolve it to one of the 55 canonical humanoid slots (or `null`). */
export function resolveHumanoidBoneName(rawName) {
  if (!rawName) return null;
  let s = String(rawName).trim();
  // Strip namespace prefixes repeatedly (e.g. "Character:mixamorig:LeftArm")
  for (let pass = 0; pass < 3; pass++) {
    const colonIdx = s.indexOf(':');
    if (colonIdx >= 0) s = s.slice(colonIdx + 1);
    const next = s.replace(_PREFIX_RE, '');
    if (next === s) break;
    s = next;
  }

  // Handle VRM / J_Bip_L_UpperArm or L_UpperArm / R_UpperArm / upper_arm.L / upper_arm_l
  let side = '';
  let core = s;
  const suffixSide = /[._\-\s](left|right|l|r)$/i.exec(core);
  if (suffixSide) {
    side = suffixSide[1].toLowerCase().startsWith('l') ? 'left' : 'right';
    core = core.slice(0, suffixSide.index);
  } else {
    const prefixSide = /^(left|right|l|r)[._\-\s]/i.exec(core);
    if (prefixSide) {
      side = prefixSide[1].toLowerCase().startsWith('l') ? 'left' : 'right';
      core = core.slice(prefixSide[0].length);
    }
  }

  const compact = s.replace(/[^a-z0-9]/gi, '').toLowerCase();
  if (_ALIAS_TO_CANONICAL.has(compact)) return _ALIAS_TO_CANONICAL.get(compact);

  if (side) {
    const coreCompact = core.replace(/[^a-z0-9]/gi, '').toLowerCase();
    const withPrefix = `${side}${coreCompact}`;
    if (_ALIAS_TO_CANONICAL.has(withPrefix)) return _ALIAS_TO_CANONICAL.get(withPrefix);
    const withSuffix = `${coreCompact}${side[0]}`;
    if (_ALIAS_TO_CANONICAL.has(withSuffix)) return _ALIAS_TO_CANONICAL.get(withSuffix);
  }

  // Strip trailing numeric zero padding (e.g. spine_01 -> spine1)
  const strippedZeros = compact.replace(/0+(\d+)$/, '$1');
  if (_ALIAS_TO_CANONICAL.has(strippedZeros)) return _ALIAS_TO_CANONICAL.get(strippedZeros);
  return null;
}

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
  if (!skeleton) return [];
  if (Array.isArray(skeleton)) return skeleton;
  if (Array.isArray(skeleton.bones)) return skeleton.bones;
  if (skeleton.skeleton?.bones) return skeleton.skeleton.bones;
  if (typeof skeleton.traverse === 'function') {
    const bones = [];
    skeleton.traverse((n) => {
      if (n.isSkinnedMesh && n.skeleton?.bones?.length && bones.length === 0) {
        bones.push(...n.skeleton.bones);
      } else if (n.isBone) {
        bones.push(n);
      }
    });
    // Deduplicate while preserving hierarchy order
    return [...new Set(bones)];
  }
  return [];
}

export function getBoneByName(name, skeleton) {
  const bones = getBones(skeleton);
  for (let i = 0; i < bones.length; i++) {
    if (bones[i].name === name) return bones[i];
  }
  return undefined;
}

function extractSkeletonInfo(input) {
  if (!input) return { skeleton: null, bones: [], boneInverses: [] };
  if (Array.isArray(input)) return { skeleton: null, bones: input, boneInverses: [] };
  if (Array.isArray(input.bones)) return { skeleton: input, bones: input.bones, boneInverses: input.boneInverses ?? [] };
  if (input.skeleton?.bones) return { skeleton: input.skeleton, bones: input.skeleton.bones, boneInverses: input.skeleton.boneInverses ?? [] };
  let skel = null;
  if (typeof input.traverse === 'function') {
    input.traverse((n) => { if (!skel && n.isSkinnedMesh && n.skeleton) skel = n.skeleton; });
  }
  if (skel) return { skeleton: skel, bones: skel.bones, boneInverses: skel.boneInverses ?? [] };
  return { skeleton: null, bones: getBones(input), boneInverses: [] };
}

function boneDepth(bone, boneSet) {
  let d = 0;
  let cur = bone?.parent;
  while (cur) {
    if (boneSet.has(cur)) d++;
    cur = cur.parent;
  }
  return d;
}

function computeBindData(info, overridePoseMap = null) {
  const { bones, boneInverses } = info;
  const boneSet = new Set(bones);
  const indexByBone = new Map();
  for (let i = 0; i < bones.length; i++) indexByBone.set(bones[i], i);

  const bindWorldMat = new Array(bones.length);
  const bindWorldPos = new Array(bones.length);
  const bindWorldQuat = new Array(bones.length);
  const bindWorldScale = new Array(bones.length);
  const bindLocalPos = new Array(bones.length);
  const bindLocalQuat = new Array(bones.length);
  const bindLocalScale = new Array(bones.length);
  const parentIndices = new Int32Array(bones.length).fill(-1);

  const hasInverses = boneInverses.length === bones.length && boneInverses.length > 0;
  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    parentIndices[i] = b?.parent && indexByBone.has(b.parent) ? indexByBone.get(b.parent) : -1;
    let wm;
    if (hasInverses && boneInverses[i]) {
      wm = boneInverses[i].clone().invert();
    } else {
      b.updateWorldMatrix?.(true, false);
      wm = b.matrixWorld.clone();
    }
    const p = new Vector3(), q = new Quaternion(), s = new Vector3(1, 1, 1);
    wm.decompose(p, q, s);
    q.normalize();
    if (overridePoseMap && overridePoseMap[b.name]) {
      const ov = overridePoseMap[b.name];
      if (ov?.isQuaternion) q.copy(ov).normalize();
      else if (Array.isArray(ov) && ov.length >= 4) q.set(ov[0], ov[1], ov[2], ov[3]).normalize();
      wm.compose(p, q, s);
    }
    bindWorldMat[i] = wm;
    bindWorldPos[i] = p;
    bindWorldQuat[i] = q;
    bindWorldScale[i] = s;
  }

  const invParent = new Matrix4();
  const localMat = new Matrix4();
  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    const pi = parentIndices[i];
    if (pi >= 0) {
      invParent.copy(bindWorldMat[pi]).invert();
      localMat.multiplyMatrices(invParent, bindWorldMat[i]);
    } else if (b?.parent) {
      b.parent.updateWorldMatrix?.(true, false);
      invParent.copy(b.parent.matrixWorld).invert();
      localMat.multiplyMatrices(invParent, bindWorldMat[i]);
    } else {
      localMat.copy(bindWorldMat[i]);
    }
    const lp = new Vector3(), lq = new Quaternion(), ls = new Vector3(1, 1, 1);
    localMat.decompose(lp, lq, ls);
    lq.normalize();
    bindLocalPos[i] = lp;
    bindLocalQuat[i] = lq;
    bindLocalScale[i] = ls;
  }

  const topoOrder = bones.map((_, i) => i).sort((a, b) => boneDepth(bones[a], boneSet) - boneDepth(bones[b], boneSet));
  return {
    bones,
    indexByBone,
    parentIndices,
    topoOrder,
    bindWorldMat,
    bindWorldPos,
    bindWorldQuat,
    bindWorldScale,
    bindLocalPos,
    bindLocalQuat,
    bindLocalScale,
  };
}

/**
 * Build a reusable cross-skeleton retargeting map matching bones via explicit `options.names` / `options.map`,
 * exact name match, and the 55-slot humanoid alias table (`HUMANOID_ALIASES`).
 */
export function buildRetargetMap(target, source, options = {}) {
  const dstInfo = extractSkeletonInfo(target);
  const srcInfo = extractSkeletonInfo(source);
  const dstData = computeBindData(dstInfo, options.dstTPose ?? null);
  const srcData = computeBindData(srcInfo, options.srcTPose ?? null);

  const srcByName = new Map();
  const srcByCanonical = new Map();
  for (let i = 0; i < srcData.bones.length; i++) {
    const b = srcData.bones[i];
    srcByName.set(b.name, i);
    const canon = resolveHumanoidBoneName(b.name);
    if (canon && !srcByCanonical.has(canon)) srcByCanonical.set(canon, i);
  }

  const dstByName = new Map();
  for (let i = 0; i < dstData.bones.length; i++) dstByName.set(dstData.bones[i].name, i);

  // Explicit mapping supports both Three.js `{ targetName: sourceName }` and Gelatin `{ sourceName: targetName }`
  const explicitDstToSrc = new Map();
  const rawNames = options.names ?? options.map ?? {};
  for (const [k, v] of Object.entries(rawNames)) {
    if (dstByName.has(k) && srcByName.has(v)) {
      explicitDstToSrc.set(k, v);
    } else if (srcByName.has(k) && dstByName.has(v)) {
      explicitDstToSrc.set(v, k);
    } else {
      explicitDstToSrc.set(k, v);
    }
  }

  const pairs = [];
  const dstToSrcIdx = new Map();
  let hipsPair = null;
  const hipOptionName = options.hip ?? null;

  for (const dstIdx of dstData.topoOrder) {
    const db = dstData.bones[dstIdx];
    let srcIdx = -1;
    const explicitSrc = explicitDstToSrc.get(db.name);
    if (explicitSrc !== undefined && srcByName.has(explicitSrc)) {
      srcIdx = srcByName.get(explicitSrc);
    } else if (srcByName.has(db.name)) {
      srcIdx = srcByName.get(db.name);
    } else {
      const canon = resolveHumanoidBoneName(db.name);
      if (canon && srcByCanonical.has(canon)) {
        srcIdx = srcByCanonical.get(canon);
      }
    }
    if (srcIdx < 0) continue;
    const canonical = resolveHumanoidBoneName(db.name) ?? resolveHumanoidBoneName(srcData.bones[srcIdx].name);
    const pair = {
      srcIdx,
      dstIdx,
      srcName: srcData.bones[srcIdx].name,
      dstName: db.name,
      canonical,
    };
    pairs.push(pair);
    dstToSrcIdx.set(dstIdx, srcIdx);
    if (
      (hipOptionName && (db.name === hipOptionName || srcData.bones[srcIdx].name === hipOptionName))
      || (!hipsPair && canonical === 'hips')
    ) {
      hipsPair = pair;
    }
  }

  let hipScale = options.hipScale ?? options.scale ?? null;
  if (hipScale == null) {
    if (hipsPair) {
      const srcY = srcData.bindWorldPos[hipsPair.srcIdx].y;
      const dstY = dstData.bindWorldPos[hipsPair.dstIdx].y;
      hipScale = Math.abs(srcY) > 1e-4 && Math.abs(dstY) > 1e-4 ? (dstY / srcY) : 1;
    } else {
      hipScale = 1;
    }
  }

  return {
    srcData,
    dstData,
    pairs,
    dstToSrcIdx,
    hipsPair,
    hipScale,
  };
}

function solveFrameInto(map, srcWorldPos, srcWorldQuat, outLocalQuats, outHipsLocalPos, prevLocalQuats = null) {
  const { srcData, dstData, dstToSrcIdx, hipsPair, hipScale } = map;
  const nDst = dstData.bones.length;
  const dstWorldQuat = new Array(nDst);
  const dstWorldPos = new Array(nDst);
  const dstWorldMat = new Array(nDst);
  const qInvBind = new Quaternion();
  const qDelta = new Quaternion();
  const qInvParent = new Quaternion();
  const invParentMat = new Matrix4();
  const localMat = new Matrix4();
  const tmpPos = new Vector3();

  for (const dstIdx of dstData.topoOrder) {
    const pi = dstData.parentIndices[dstIdx];
    const db = dstData.bones[dstIdx];
    let parentWorldQuat;
    let parentWorldMat;
    if (pi >= 0) {
      parentWorldQuat = dstWorldQuat[pi];
      parentWorldMat = dstWorldMat[pi];
    } else if (db?.parent) {
      db.parent.updateWorldMatrix?.(true, false);
      parentWorldMat = db.parent.matrixWorld;
      parentWorldQuat = new Quaternion().setFromRotationMatrix(parentWorldMat).normalize();
    } else {
      parentWorldMat = _ID_MAT;
      parentWorldQuat = _ID_QUAT;
    }

    const srcIdx = dstToSrcIdx.get(dstIdx);
    let localQuat;
    let worldQuat;
    if (srcIdx !== undefined) {
      // Exact bind-pose world-rotation delta transfer:
      // Q_delta = Q_src_world * inv(Q_src_bind)
      // Q_dst_world = Q_delta * Q_dst_bind
      // Q_dst_local = inv(Q_dst_parent_world) * Q_dst_world
      qInvBind.copy(srcData.bindWorldQuat[srcIdx]).invert();
      qDelta.multiplyQuaternions(srcWorldQuat[srcIdx], qInvBind).normalize();
      worldQuat = new Quaternion().multiplyQuaternions(qDelta, dstData.bindWorldQuat[dstIdx]).normalize();
      qInvParent.copy(parentWorldQuat).invert();
      localQuat = new Quaternion().multiplyQuaternions(qInvParent, worldQuat).normalize();
      if (prevLocalQuats?.[dstIdx] && localQuat.dot(prevLocalQuats[dstIdx]) < 0) {
        localQuat.set(-localQuat.x, -localQuat.y, -localQuat.z, -localQuat.w);
      }
    } else {
      localQuat = dstData.bindLocalQuat[dstIdx].clone();
      worldQuat = new Quaternion().multiplyQuaternions(parentWorldQuat, localQuat).normalize();
    }

    let localPos = dstData.bindLocalPos[dstIdx].clone();
    if (hipsPair && dstIdx === hipsPair.dstIdx) {
      const sBindP = srcData.bindWorldPos[hipsPair.srcIdx];
      const dBindP = dstData.bindWorldPos[dstIdx];
      const sCurP = srcWorldPos[hipsPair.srcIdx];
      tmpPos.set(
        dBindP.x + (sCurP.x - sBindP.x) * hipScale,
        dBindP.y + (sCurP.y - sBindP.y) * hipScale,
        dBindP.z + (sCurP.z - sBindP.z) * hipScale,
      );
      if (parentWorldMat !== _ID_MAT) {
        invParentMat.copy(parentWorldMat).invert();
        localPos.copy(tmpPos).applyMatrix4(invParentMat);
      } else {
        localPos.copy(tmpPos);
      }
      if (outHipsLocalPos) outHipsLocalPos.copy(localPos);
    }

    outLocalQuats[dstIdx] = localQuat;
    dstWorldQuat[dstIdx] = worldQuat;
    localMat.compose(localPos, localQuat, dstData.bindLocalScale[dstIdx]);
    dstWorldMat[dstIdx] = new Matrix4().multiplyMatrices(parentWorldMat, localMat);
    dstWorldPos[dstIdx] = new Vector3().setFromMatrixPosition(dstWorldMat[dstIdx]);
  }
}

/**
 * Live frame-by-frame pose retargeting from `source` skeleton/rig onto `target` skeleton/rig.
 * Handles differing bone names (55 humanoid aliases), T-pose <-> A-pose rest deltas,
 * differing joint local axes, missing intermediate spine bones, and hip-height translation scaling.
 */
export function retarget(target, source, options = {}) {
  const map = options.retargetMap ?? buildRetargetMap(target, source, options);
  const { srcData, dstData, hipsPair } = map;
  if (!srcData.bones.length || !dstData.bones.length) return;

  // Read live world pose from source bones (parent-first so matrixWorld is fresh)
  const srcWorldPos = new Array(srcData.bones.length);
  const srcWorldQuat = new Array(srcData.bones.length);
  const s = new Vector3();
  for (const idx of srcData.topoOrder) {
    const sb = srcData.bones[idx];
    sb.updateWorldMatrix(true, false);
    const p = new Vector3(), q = new Quaternion();
    sb.matrixWorld.decompose(p, q, s);
    srcWorldPos[idx] = p;
    srcWorldQuat[idx] = q.normalize();
  }

  const outQuats = new Array(dstData.bones.length);
  const outHipsPos = new Vector3();
  solveFrameInto(map, srcWorldPos, srcWorldQuat, outQuats, outHipsPos, null);

  for (const dstIdx of dstData.topoOrder) {
    const db = dstData.bones[dstIdx];
    if (map.dstToSrcIdx.has(dstIdx)) {
      db.quaternion.copy(outQuats[dstIdx]);
      if (hipsPair && dstIdx === hipsPair.dstIdx && options.preservePosition !== false) {
        db.position.copy(outHipsPos);
      }
      db._markLocalDirty?.();
    }
  }
  for (const dstIdx of dstData.topoOrder) {
    dstData.bones[dstIdx].updateWorldMatrix(false, false);
  }
}

function parseClipTrackName(trackName) {
  const boneMatch = /^(?:.*\.)?bones\[([^\]]+)\]\.([^.]+)$/.exec(trackName);
  if (boneMatch) return { boneName: boneMatch[1], prop: boneMatch[2] };
  const dot = trackName.lastIndexOf('.');
  if (dot >= 0) return { boneName: trackName.slice(0, dot), prop: trackName.slice(dot + 1) };
  return { boneName: trackName, prop: '' };
}

/**
 * Bake a cross-skeleton retargeted `AnimationClip` from `source` onto `target` with
 * exact bind-pose delta transfer, hemisphere-aligned quaternion tracks, and scaled hip translation.
 */
export function retargetClip(target, source, clip, options = {}) {
  const map = options.retargetMap ?? buildRetargetMap(target, source, options);
  const { srcData, dstData, pairs, hipsPair } = map;

  // Legacy fallback when caller invokes `retargetClip(null, null, clip, { names, scale })` without skeletons
  if (!srcData.bones.length || !dstData.bones.length || !pairs.length) {
    const names = options.names ?? {};
    const scale = options.hipScale ?? options.scale ?? 1;
    const tracks = [];
    const _v = new Vector3();
    const _q = new Quaternion();
    for (const track of (clip?.tracks ?? [])) {
      const { boneName, prop } = parseClipTrackName(track.name);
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

  // Bind source clip tracks to source bone indices
  const srcIndexByName = new Map();
  const srcIndexByCanonical = new Map();
  for (let i = 0; i < srcData.bones.length; i++) {
    const n = srcData.bones[i].name;
    srcIndexByName.set(n, i);
    const canon = resolveHumanoidBoneName(n);
    if (canon && !srcIndexByCanonical.has(canon)) srcIndexByCanonical.set(canon, i);
  }

  const boundTracks = [];
  const timeSet = new Set();
  let hasHipsPosTrack = false;

  for (const tr of (clip?.tracks ?? [])) {
    const { boneName, prop } = parseClipTrackName(tr.name);
    if (prop !== 'quaternion' && prop !== 'position' && prop !== 'scale') continue;
    let srcIdx = srcIndexByName.get(boneName);
    if (srcIdx === undefined) {
      const canon = resolveHumanoidBoneName(boneName);
      if (canon) srcIdx = srcIndexByCanonical.get(canon);
    }
    if (srcIdx === undefined) continue;
    boundTracks.push({ track: tr, srcIdx, prop });
    if (hipsPair && srcIdx === hipsPair.srcIdx && prop === 'position') hasHipsPosTrack = true;
    for (let k = 0; k < tr.times.length; k++) timeSet.add(tr.times[k]);
  }

  let sampleTimes;
  if (options.fps > 0 && clip?.duration > 0) {
    const steps = Math.max(1, Math.ceil(clip.duration * options.fps));
    sampleTimes = new Float32Array(steps + 1);
    for (let i = 0; i <= steps; i++) sampleTimes[i] = Math.min(clip.duration, i / options.fps);
  } else {
    const sorted = [...timeSet].sort((a, b) => a - b);
    sampleTimes = sorted.length ? Float32Array.from(sorted) : new Float32Array([0]);
  }

  const numFrames = sampleTimes.length;
  const nSrc = srcData.bones.length;
  const nDst = dstData.bones.length;

  // Allocate output track arrays per mapped target bone
  const quatBuffers = new Map();
  for (const p of pairs) quatBuffers.set(p.dstIdx, new Float32Array(numFrames * 4));
  const hipsPosBuf = (hipsPair && hasHipsPosTrack && options.preservePosition !== false)
    ? new Float32Array(numFrames * 3)
    : null;

  const prevLocalQuats = new Array(nDst).fill(null);
  const srcLocalPos = new Array(nSrc);
  const srcLocalQuat = new Array(nSrc);
  const srcLocalScale = new Array(nSrc);
  const srcWorldMat = new Array(nSrc);
  const srcWorldPos = new Array(nSrc);
  const srcWorldQuat = new Array(nSrc);
  const tmpLocalMat = new Matrix4();
  const tmpScale = new Vector3();
  const evalBuf = new Float32Array(4);

  for (let i = 0; i < nSrc; i++) {
    srcLocalPos[i] = new Vector3();
    srcLocalQuat[i] = new Quaternion();
    srcLocalScale[i] = new Vector3();
    srcWorldMat[i] = new Matrix4();
    srcWorldPos[i] = new Vector3();
    srcWorldQuat[i] = new Quaternion();
  }

  for (let f = 0; f < numFrames; f++) {
    const t = sampleTimes[f];
    // Reset virtual source skeleton to bind pose
    for (let i = 0; i < nSrc; i++) {
      srcLocalPos[i].copy(srcData.bindLocalPos[i]);
      srcLocalQuat[i].copy(srcData.bindLocalQuat[i]);
      srcLocalScale[i].copy(srcData.bindLocalScale[i]);
    }
    // Apply source tracks at time t
    for (const bt of boundTracks) {
      bt.track.evaluate(t, evalBuf);
      if (bt.prop === 'quaternion') {
        srcLocalQuat[bt.srcIdx].set(evalBuf[0], evalBuf[1], evalBuf[2], evalBuf[3]).normalize();
      } else if (bt.prop === 'position') {
        srcLocalPos[bt.srcIdx].set(evalBuf[0], evalBuf[1], evalBuf[2]);
      } else if (bt.prop === 'scale') {
        srcLocalScale[bt.srcIdx].set(evalBuf[0], evalBuf[1], evalBuf[2]);
      }
    }
    // Forward kinematics parent-first on virtual source skeleton
    for (const i of srcData.topoOrder) {
      const pi = srcData.parentIndices[i];
      tmpLocalMat.compose(srcLocalPos[i], srcLocalQuat[i], srcLocalScale[i]);
      if (pi >= 0) {
        srcWorldMat[i].multiplyMatrices(srcWorldMat[pi], tmpLocalMat);
      } else if (srcData.bones[i]?.parent) {
        srcData.bones[i].parent.updateWorldMatrix?.(true, false);
        srcWorldMat[i].multiplyMatrices(srcData.bones[i].parent.matrixWorld, tmpLocalMat);
      } else {
        srcWorldMat[i].copy(tmpLocalMat);
      }
      srcWorldMat[i].decompose(srcWorldPos[i], srcWorldQuat[i], tmpScale);
      srcWorldQuat[i].normalize();
    }

    // Solve frame onto target skeleton
    const outQuats = new Array(nDst);
    const outHipsPos = new Vector3();
    solveFrameInto(map, srcWorldPos, srcWorldQuat, outQuats, outHipsPos, prevLocalQuats);

    for (const p of pairs) {
      const q = outQuats[p.dstIdx];
      prevLocalQuats[p.dstIdx] = q.clone();
      const buf = quatBuffers.get(p.dstIdx);
      const off = f * 4;
      buf[off] = q.x; buf[off + 1] = q.y; buf[off + 2] = q.z; buf[off + 3] = q.w;
    }
    if (hipsPosBuf) {
      const off = f * 3;
      hipsPosBuf[off] = outHipsPos.x;
      hipsPosBuf[off + 1] = outHipsPos.y;
      hipsPosBuf[off + 2] = outHipsPos.z;
    }
  }

  const outTracks = [];
  const formatName = (boneName, prop) => (options.bracketedBoneNames ? `.bones[${boneName}].${prop}` : `${boneName}.${prop}`);
  if (hipsPosBuf && hipsPair) {
    outTracks.push(new VectorKeyframeTrack(formatName(hipsPair.dstName, 'position'), sampleTimes.slice(), hipsPosBuf));
  }
  for (const p of pairs) {
    outTracks.push(new QuaternionKeyframeTrack(formatName(p.dstName, 'quaternion'), sampleTimes.slice(), quatBuffers.get(p.dstIdx)));
  }

  return new AnimationClip(options.name ?? clip?.name ?? 'retargeted', clip?.duration ?? (sampleTimes[numFrames - 1] ?? 0), outTracks);
}

const _ID_MAT = new Matrix4();
const _ID_QUAT = new Quaternion();
