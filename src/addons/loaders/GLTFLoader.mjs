// Three.js GLTFLoader backed directly by @gelatin/engine/gltf (loadGLB / loadGLTF / parseGLB / parseGLTF).
import { loadGLB, loadGLTF, parseGLB, parseGLTF } from '@gelatin/engine/gltf';
import {
  AnimationClip, NumberKeyframeTrack, QuaternionKeyframeTrack, VectorKeyframeTrack,
} from '../../animation.mjs';
import {
  DoubleSide, FrontSide, InterpolateDiscrete, InterpolateLinear,
  LinearSRGBColorSpace, RGBAFormat, SRGBColorSpace, UnsignedByteType,
} from '../../constants.mjs';
import { BufferAttribute, BufferGeometry, Uint16BufferAttribute, Uint32BufferAttribute } from '../../geometry.mjs';
import { MeshPhysicalMaterial } from '../../materials.mjs';
import { Matrix4 } from '../../math.mjs';
import {
  Bone, Group, InstancedMesh, Line, LineSegments, Mesh, Object3D,
  OrthographicCamera, PerspectiveCamera, Points, Skeleton, SkinnedMesh,
} from '../../scene-graph.mjs';
import { DataTexture, DefaultLoadingManager, Texture } from '../../textures.mjs';

function buildThreeTexture(g4Tex, isSrgb = false, pendingBitmaps = null) {
  if (!g4Tex) return null;
  let tex;
  if (g4Tex.rgba && g4Tex.width && g4Tex.height) {
    tex = new DataTexture(g4Tex.rgba, g4Tex.width, g4Tex.height, RGBAFormat, UnsignedByteType);
  } else if (g4Tex.bitmap) {
    tex = new Texture(g4Tex.bitmap);
  } else {
    tex = new Texture(g4Tex.bytes ? { bytes: g4Tex.bytes, mimeType: g4Tex.mimeType, width: g4Tex.width ?? 0, height: g4Tex.height ?? 0 } : null);
    if (g4Tex.bytes && typeof createImageBitmap === 'function' && typeof Blob === 'function') {
      const p = createImageBitmap(new Blob([g4Tex.bytes], { type: g4Tex.mimeType || 'image/png' }))
        .then((bmp) => {
          tex.image = bmp;
          tex.needsUpdate = true;
        })
        .catch(() => {});
      if (pendingBitmaps) pendingBitmaps.push(p);
    }
  }
  tex.name = g4Tex.name ?? '';
  tex.colorSpace = isSrgb ? SRGBColorSpace : LinearSRGBColorSpace;
  tex.flipY = false;
  tex.userData._g4Texture = g4Tex;
  tex.needsUpdate = true;
  return tex;
}

function buildThreeMaterial(g4Mat, textures, pendingBitmaps = null) {
  const m = new MeshPhysicalMaterial();
  if (!g4Mat) return m;
  m.name = g4Mat.name ?? g4Mat.id ?? '';
  if (Array.isArray(g4Mat.color)) m.color.setRGB(g4Mat.color[0] ?? 1, g4Mat.color[1] ?? 1, g4Mat.color[2] ?? 1);
  if (g4Mat.roughness !== undefined) m.roughness = g4Mat.roughness;
  if (g4Mat.metallic !== undefined) m.metalness = g4Mat.metallic;
  else if (g4Mat.metalness !== undefined) m.metalness = g4Mat.metalness;
  if (Array.isArray(g4Mat.emissive)) m.emissive.setRGB(g4Mat.emissive[0] ?? 0, g4Mat.emissive[1] ?? 0, g4Mat.emissive[2] ?? 0);
  if (g4Mat.emissiveIntensity !== undefined) m.emissiveIntensity = g4Mat.emissiveIntensity;
  else if (g4Mat.emissiveStrength !== undefined) m.emissiveIntensity = g4Mat.emissiveStrength;
  if (g4Mat.opacity !== undefined) m.opacity = g4Mat.opacity;
  m.transparent = Boolean(g4Mat.transparent || g4Mat.alphaMode === 'BLEND');
  if (g4Mat.alphaCutoff !== undefined && g4Mat.alphaMode === 'MASK') m.alphaTest = g4Mat.alphaCutoff;
  m.side = g4Mat.doubleSided ? DoubleSide : FrontSide;
  if (g4Mat.clearcoat !== undefined) m.clearcoat = g4Mat.clearcoat;
  if (g4Mat.clearcoatRoughness !== undefined) m.clearcoatRoughness = g4Mat.clearcoatRoughness;
  if (g4Mat.transmission !== undefined) m.transmission = g4Mat.transmission;
  if (g4Mat.ior !== undefined) m.ior = g4Mat.ior;
  if (g4Mat.thickness !== undefined) m.thickness = g4Mat.thickness;
  if (g4Mat.attenuationDistance !== undefined) m.attenuationDistance = g4Mat.attenuationDistance;
  if (Array.isArray(g4Mat.attenuationColor)) m.attenuationColor.setRGB(g4Mat.attenuationColor[0], g4Mat.attenuationColor[1], g4Mat.attenuationColor[2]);
  if (g4Mat.sheen !== undefined) m.sheen = g4Mat.sheen;
  if (g4Mat.sheenRoughness !== undefined) m.sheenRoughness = g4Mat.sheenRoughness;
  if (Array.isArray(g4Mat.sheenColor)) m.sheenColor.setRGB(g4Mat.sheenColor[0], g4Mat.sheenColor[1], g4Mat.sheenColor[2]);
  if (g4Mat.iridescence !== undefined) m.iridescence = g4Mat.iridescence;
  if (g4Mat.iridescenceIOR !== undefined) m.iridescenceIOR = g4Mat.iridescenceIOR;
  else if (g4Mat.iridescenceIor !== undefined) m.iridescenceIOR = g4Mat.iridescenceIor;
  if (g4Mat.anisotropy !== undefined) m.anisotropy = g4Mat.anisotropy;
  if (g4Mat.anisotropyRotation !== undefined) m.anisotropyRotation = g4Mat.anisotropyRotation;
  else if (g4Mat.anisoAngle !== undefined) m.anisotropyRotation = g4Mat.anisoAngle;
  if (g4Mat.dispersion !== undefined) m.dispersion = g4Mat.dispersion;

  const lookupTex = (ref, srgb = false) => {
    if (ref == null) return null;
    let t = null;
    if (typeof ref === 'number') t = textures[ref] ?? null;
    else if (typeof ref.index === 'number' && textures[ref.index]) t = textures[ref.index];
    else t = buildThreeTexture(ref, srgb, pendingBitmaps);
    if (t && srgb) t.colorSpace = SRGBColorSpace;
    return t;
  };
  const mapRef = g4Mat.baseColorTexture ?? g4Mat.albedoMap ?? g4Mat.colorMap ?? g4Mat.map;
  if (mapRef) m.map = lookupTex(mapRef, true);
  if (g4Mat.normalTexture ?? g4Mat.normalMap) m.normalMap = lookupTex(g4Mat.normalTexture ?? g4Mat.normalMap, false);
  if (g4Mat.metallicRoughnessTexture || g4Mat.roughnessMap || g4Mat.metallicRoughnessMap || g4Mat.ormMap) {
    const rTex = lookupTex(g4Mat.metallicRoughnessTexture ?? g4Mat.roughnessMap ?? g4Mat.metallicRoughnessMap ?? g4Mat.ormMap, false);
    m.roughnessMap = rTex;
    m.metalnessMap = rTex;
  }
  if (g4Mat.occlusionTexture || g4Mat.aoMap || g4Mat.occlusionMap) m.aoMap = lookupTex(g4Mat.occlusionTexture ?? g4Mat.aoMap ?? g4Mat.occlusionMap, false);
  if (g4Mat.emissiveTexture || g4Mat.emissiveMap) m.emissiveMap = lookupTex(g4Mat.emissiveTexture ?? g4Mat.emissiveMap, true);
  m.userData._g4Material = g4Mat;
  return m;
}

function buildThreeGeometry(g4Mesh) {
  const g = new BufferGeometry();
  if (!g4Mesh) return g;
  if (g4Mesh.positions) g.setAttribute('position', new BufferAttribute(g4Mesh.positions instanceof Float32Array ? g4Mesh.positions : Float32Array.from(g4Mesh.positions), 3));
  if (g4Mesh.normals) g.setAttribute('normal', new BufferAttribute(g4Mesh.normals instanceof Float32Array ? g4Mesh.normals : Float32Array.from(g4Mesh.normals), 3));
  if (g4Mesh.uvs) g.setAttribute('uv', new BufferAttribute(g4Mesh.uvs instanceof Float32Array ? g4Mesh.uvs : Float32Array.from(g4Mesh.uvs), 2));
  if (g4Mesh.uvs1) g.setAttribute('uv1', new BufferAttribute(g4Mesh.uvs1 instanceof Float32Array ? g4Mesh.uvs1 : Float32Array.from(g4Mesh.uvs1), 2));
  if (g4Mesh.tangents) g.setAttribute('tangent', new BufferAttribute(g4Mesh.tangents instanceof Float32Array ? g4Mesh.tangents : Float32Array.from(g4Mesh.tangents), 4));
  if (g4Mesh.colors) {
    const stride = g4Mesh.colorComponents ?? (g4Mesh.positions ? Math.round(g4Mesh.colors.length / (g4Mesh.positions.length / 3)) : 3);
    g.setAttribute('color', new BufferAttribute(g4Mesh.colors instanceof Float32Array ? g4Mesh.colors : Float32Array.from(g4Mesh.colors), stride || 3));
  }
  if (g4Mesh.joints) g.setAttribute('skinIndex', new BufferAttribute(g4Mesh.joints instanceof Uint16Array ? g4Mesh.joints : Uint16Array.from(g4Mesh.joints), 4));
  if (g4Mesh.weights) g.setAttribute('skinWeight', new BufferAttribute(g4Mesh.weights instanceof Float32Array ? g4Mesh.weights : Float32Array.from(g4Mesh.weights), 4));
  if (g4Mesh.indices) {
    g.setIndex(g4Mesh.indices instanceof Uint16Array
      ? new Uint16BufferAttribute(g4Mesh.indices, 1)
      : new Uint32BufferAttribute(g4Mesh.indices instanceof Uint32Array ? g4Mesh.indices : Uint32Array.from(g4Mesh.indices), 1));
  }
  if (Array.isArray(g4Mesh.morphTargets) && g4Mesh.morphTargets.length) {
    g.morphAttributes.position = g4Mesh.morphTargets
      .filter((mt) => mt?.positions)
      .map((mt) => new BufferAttribute(Float32Array.from(mt.positions), 3));
  }
  g.computeBoundingBox();
  g.computeBoundingSphere();
  g.userData._g4Mesh = g4Mesh;
  return g;
}

function convertG4AssetToThree(g4Asset, pendingBitmaps = null) {
  const root = new Group();
  root.name = g4Asset.json?.scenes?.[g4Asset.json?.scene ?? 0]?.name ?? 'Scene';
  root.userData._g4Asset = g4Asset;

  const threeTextures = (g4Asset.textures ?? []).map((t) => buildThreeTexture(t, false, pendingBitmaps));
  const threeMaterials = (g4Asset.materials ?? []).map((m) => buildThreeMaterial(m, threeTextures, pendingBitmaps));

  // Build Skeleton objects for any imported skins
  const threeSkins = (g4Asset.skins ?? []).map((skin) => {
    const bones = (skin.joints ?? []).map((j) => {
      const b = new Bone();
      b.name = j.name ?? `joint_${j.index ?? 0}`;
      if (j.pos) b.position.fromArray(j.pos);
      if (j.quat) b.quaternion.fromArray(j.quat);
      if (j.scale) b.scale.fromArray(j.scale);
      return b;
    });
    for (let i = 0; i < (skin.joints?.length ?? 0); i++) {
      const parentIdx = skin.joints[i].parent;
      if (typeof parentIdx === 'number' && parentIdx >= 0 && bones[parentIdx]) bones[parentIdx].add(bones[i]);
      else root.add(bones[i]);
    }
    const ibms = (skin.joints ?? []).map((j) => {
      const m = new Matrix4();
      if (j.inverseBindMatrix?.length === 16) m.fromArray(j.inverseBindMatrix);
      return m;
    });
    return new Skeleton(bones, ibms);
  });

  // Detect multi-primitive glTF nodes emitted by Gelatin4 loadGLB as `${nodeName}_p${primIdx}`
  // so Three.js callers accessing `gltf.scene.children[0]` receive the complete node Group!
  const primCounts = new Map();
  for (const entry of g4Asset.objects ?? []) {
    const m = /^(.+)_p(\d+)$/.exec(entry.id ?? entry.name ?? '');
    if (m) primCounts.set(m[1], (primCounts.get(m[1]) ?? 0) + 1);
  }
  const nodeGroups = new Map();
  const applyTransform = (target, entry) => {
    const tr = entry.transform ?? entry;
    const matArr = tr?.length === 16 ? tr : tr?.matrix;
    if (matArr?.length === 16) {
      tmpMat.fromArray(matArr);
      tmpMat.decompose(target.position, target.quaternion, target.scale);
    } else if (tr) {
      if (tr.pos) target.position.fromArray(tr.pos);
      if (tr.quat) target.quaternion.fromArray(tr.quat);
      else if (tr.rot) target.rotation.set(tr.rot[0] ?? 0, tr.rot[1] ?? 0, tr.rot[2] ?? 0, 'YXZ');
      if (tr.scale !== undefined) {
        if (typeof tr.scale === 'number') target.scale.setScalar(tr.scale);
        else target.scale.fromArray(tr.scale);
      }
    }
  };

  const tmpMat = new Matrix4();
  for (const entry of g4Asset.objects ?? []) {
    const geom = buildThreeGeometry(entry.mesh);
    const mat = (typeof entry.materialIndex === 'number' && threeMaterials[entry.materialIndex])
      ? threeMaterials[entry.materialIndex]
      : buildThreeMaterial(entry.material, threeTextures);
    const topo = entry.mesh?.topology ?? 'triangle-list';
    let obj;
    if (topo === 'point-list') obj = new Points(geom, mat);
    else if (topo === 'line-list') obj = new LineSegments(geom, mat);
    else if (topo === 'line-strip') obj = new Line(geom, mat);
    else if (typeof entry.skinIndex === 'number' && threeSkins[entry.skinIndex]) {
      obj = new SkinnedMesh(geom, mat);
      obj.bind(threeSkins[entry.skinIndex]);
    } else {
      obj = new Mesh(geom, mat);
    }
    obj.name = entry.name ?? entry.id ?? '';
    obj.visible = entry.visible !== false;
    if (entry.morphWeights) obj.morphTargetInfluences = Array.from(entry.morphWeights);
    obj.userData._g4Object = entry;

    const pm = /^(.+)_p(\d+)$/.exec(entry.id ?? entry.name ?? '');
    const baseName = pm && (primCounts.get(pm[1]) ?? 0) > 1 ? pm[1] : null;
    if (baseName) {
      let grp = nodeGroups.get(baseName);
      if (!grp) {
        grp = new Group();
        grp.name = baseName;
        applyTransform(grp, entry);
        nodeGroups.set(baseName, grp);
        root.add(grp);
      }
      grp.add(obj);
    } else {
      applyTransform(obj, entry);
      root.add(obj);
    }
  }

  // Convert EXT_mesh_gpu_instancing scatterLayers -> Three.js InstancedMesh
  for (const sl of g4Asset.scatterLayers ?? []) {
    const geom = buildThreeGeometry(sl.mesh);
    const mat = buildThreeMaterial(sl.material, threeTextures);
    const records = Array.isArray(sl.records) ? sl.records : [];
    const im = new InstancedMesh(geom, mat, Math.max(1, records.length));
    im.name = sl.id ?? 'InstancedScatter';
    const m = new Matrix4();
    for (let i = 0; i < records.length; i++) {
      const r = records[i];
      if (r.matrix?.length === 16) m.fromArray(r.matrix);
      else m.identity().setPosition(r.pos?.[0] ?? 0, r.pos?.[1] ?? 0, r.pos?.[2] ?? 0);
      im.setMatrixAt(i, m);
    }
    im.instanceMatrix.needsUpdate = true;
    root.add(im);
  }

  // Convert cameras
  const cameras = (g4Asset.cameras ?? []).map((c) => {
    let cam;
    if (c.type === 'orthographic') {
      const x = c.xmag ?? 1, y = c.ymag ?? 1;
      cam = new OrthographicCamera(-x, x, y, -y, c.near ?? 0.1, c.far ?? 1000);
    } else {
      cam = new PerspectiveCamera(((c.yfov ?? (Math.PI / 4)) * 180) / Math.PI, c.aspectRatio ?? 1, c.near ?? 0.1, c.far ?? 1000);
    }
    cam.name = c.name ?? '';
    return cam;
  });

  // Convert animations -> Three.js AnimationClip
  const animations = (g4Asset.animations ?? []).map((anim, ai) => {
    const tracks = [];
    for (const ch of anim.tracks ?? anim.channels ?? []) {
      const targetName = ch.targetName ?? ch.nodeName ?? (typeof ch.nodeIndex === 'number' ? g4Asset.nodes?.[ch.nodeIndex]?.name : '') ?? '';
      const path = ch.path ?? ch.property ?? 'translation';
      const prop = path === 'translation' ? 'position' : path === 'rotation' ? 'quaternion' : path === 'weights' ? 'morphTargetInfluences' : path;
      const times = ch.times ?? ch.input ?? [];
      const values = ch.values ?? ch.output ?? [];
      const interp = ch.interpolation === 'STEP' ? InterpolateDiscrete : InterpolateLinear;
      const trackName = targetName ? `${targetName}.${prop}` : prop;
      if (prop === 'quaternion') tracks.push(new QuaternionKeyframeTrack(trackName, times, values, interp));
      else if (prop === 'position' || prop === 'scale') tracks.push(new VectorKeyframeTrack(trackName, times, values, interp));
      else tracks.push(new NumberKeyframeTrack(trackName, times, values, interp));
    }
    return new AnimationClip(anim.name ?? `clip_${ai}`, anim.duration ?? -1, tracks);
  });

  root.animations = animations;
  root.updateMatrixWorld(true);

  return {
    scene: root,
    scenes: [root],
    animations,
    cameras,
    asset: g4Asset.asset ?? { version: '2.0' },
    parser: {
      json: g4Asset.json ?? {},
      options: {},
      g4Asset,
    },
    userData: {
      g4Asset,
      materialVariants: g4Asset.materialVariants ?? [],
      applyMaterialVariant: g4Asset.applyMaterialVariant,
    },
  };
}

export class GLTFLoader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.path = '';
    this.resourcePath = '';
    this.crossOrigin = 'anonymous';
    this.dracoLoader = null;
    this.ktx2Loader = null;
    this.meshoptDecoder = null;
    this.pluginCallbacks = [];
  }

  setPath(p) { this.path = p ?? ''; return this; }
  setResourcePath(p) { this.resourcePath = p ?? ''; return this; }
  setCrossOrigin(c) { this.crossOrigin = c; return this; }
  setDRACOLoader(loader) { this.dracoLoader = loader; return this; }
  setKTX2Loader(loader) { this.ktx2Loader = loader; return this; }
  setMeshoptDecoder(decoder) { this.meshoptDecoder = decoder; return this; }
  register(callback) { if (typeof callback === 'function') this.pluginCallbacks.push(callback); return this; }
  unregister(callback) { this.pluginCallbacks = this.pluginCallbacks.filter((c) => c !== callback); return this; }

  _buildOpts(baseUrl) {
    const opts = { ignoreUnsupportedExtensions: true };
    if (baseUrl) opts.baseUrl = baseUrl;
    if (this.dracoLoader?.decode) opts.dracoDecoder = (...args) => this.dracoLoader.decode(...args);
    if (this.ktx2Loader?.transcode) opts.ktx2Transcoder = (...args) => this.ktx2Loader.transcode(...args);
    return opts;
  }

  load(url, onLoad, _onProgress, onError) {
    const resolved = this.manager.resolveURL(this.path + url);
    this.manager.itemStart(resolved);
    Promise.resolve(loadGLB(resolved, this._buildOpts(this.resourcePath || undefined)))
      .then(async (asset) => {
        const pendingBitmaps = [];
        const gltf = convertG4AssetToThree(asset, pendingBitmaps);
        if (pendingBitmaps.length > 0) await Promise.all(pendingBitmaps);
        onLoad?.(gltf);
        this.manager.itemEnd(resolved);
      })
      .catch((err) => {
        onError?.(err);
        this.manager.itemError(resolved);
        this.manager.itemEnd(resolved);
      });
  }

  loadAsync(url, onProgress) {
    return new Promise((resolve, reject) => this.load(url, resolve, onProgress, reject));
  }

  parse(data, path = '', onLoad, onError) {
    try {
      const opts = this._buildOpts(path || this.resourcePath || undefined);
      let res;
      if (typeof data === 'string') {
        res = loadGLTF(JSON.parse(data), [], opts);
      } else if (data instanceof ArrayBuffer || ArrayBuffer.isView(data)) {
        res = loadGLB(data, opts);
      } else if (data && typeof data === 'object') {
        res = parseGLTF(data, [], opts);
      } else {
        throw new TypeError('GLTFLoader.parse expects ArrayBuffer, TypedArray, JSON string, or glTF object');
      }
      Promise.resolve(res).then(
        (asset) => onLoad?.(convertG4AssetToThree(asset)),
        (err) => onError ? onError(err) : Promise.reject(err),
      );
    } catch (err) {
      if (onError) onError(err);
      else throw err;
    }
  }

  parseAsync(data, path = '') {
    return new Promise((resolve, reject) => this.parse(data, path, resolve, reject));
  }
}

export { parseGLB, parseGLTF, loadGLB, loadGLTF };
