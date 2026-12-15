// Wavefront MTL material loader compatible with Three.js r187 `three/addons/loaders/MTLLoader.js`.
import { DoubleSide, FrontSide } from '../../constants.mjs';
import { MeshPhongMaterial } from '../../materials.mjs';
import { Color } from '../../math.mjs';
import { DefaultLoadingManager, TextureLoader } from '../../textures.mjs';

export class MaterialCreator {
  constructor(baseUrl = '', options = {}) {
    this.baseUrl = baseUrl;
    this.options = options;
    this.materialsInfo = Object.create(null);
    this.materials = Object.create(null);
    this.materialsArray = [];
    this.nameLookup = Object.create(null);
    this.crossOrigin = 'anonymous';
    this.side = options.side ?? FrontSide;
    this.manager = DefaultLoadingManager;
  }

  setCrossOrigin(v) { this.crossOrigin = v; return this; }
  setManager(m) { this.manager = m ?? DefaultLoadingManager; return this; }
  setMaterials(materialsInfo) { this.materialsInfo = materialsInfo ?? Object.create(null); return this; }

  preload() {
    for (const name in this.materialsInfo) {
      this.create(name);
    }
    return this;
  }

  getIndex(materialName) { return this.nameLookup[materialName]; }

  getAsArray() {
    let idx = 0;
    for (const name in this.materialsInfo) {
      this.materialsArray[idx] = this.create(name);
      this.nameLookup[name] = idx++;
    }
    return this.materialsArray;
  }

  create(materialName) {
    if (this.materials[materialName] === undefined) {
      this.createMaterial_(materialName);
    }
    return this.materials[materialName];
  }

  createMaterial_(materialName) {
    const info = this.materialsInfo[materialName] ?? {};
    const params = { name: materialName, side: this.side };
    const texLoader = new TextureLoader(this.manager);
    texLoader.setPath(this.baseUrl);
    texLoader.setCrossOrigin(this.crossOrigin);

    if (info.kd) params.color = new Color().fromArray(info.kd);
    if (info.ks) params.specular = new Color().fromArray(info.ks);
    if (info.ke) params.emissive = new Color().fromArray(info.ke);
    if (info.ns !== undefined) params.shininess = info.ns;
    if (info.d !== undefined && info.d < 1) {
      params.opacity = info.d;
      params.transparent = true;
    }
    if (info.map_kd) params.map = texLoader.load(info.map_kd);
    if (info.map_bump) params.bumpMap = texLoader.load(info.map_bump);
    if (info.map_ks) params.specularMap = texLoader.load(info.map_ks);
    if (info.map_d) { params.alphaMap = texLoader.load(info.map_d); params.transparent = true; }
    if (info.doublesided) params.side = DoubleSide;

    const mat = new MeshPhongMaterial(params);
    this.materials[materialName] = mat;
    return mat;
  }
}

export class MTLLoader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.path = '';
    this.resourcePath = '';
    this.crossOrigin = 'anonymous';
    this.materialOptions = {};
  }

  setPath(path) { this.path = path; return this; }
  setResourcePath(path) { this.resourcePath = path; return this; }
  setCrossOrigin(v) { this.crossOrigin = v; return this; }
  setMaterialOptions(opts) { this.materialOptions = opts ?? {}; return this; }

  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    const baseUrl = this.resourcePath || full.slice(0, full.lastIndexOf('/') + 1);
    this.manager.itemStart(full);
    fetch(full)
      .then((res) => {
        if (!res.ok) throw new Error(`MTLLoader: HTTP ${res.status} for ${full}`);
        return res.text();
      })
      .then((text) => {
        const creator = this.parse(text, baseUrl);
        onLoad?.(creator);
        this.manager.itemEnd(full);
      })
      .catch((err) => {
        onError?.(err);
        this.manager.itemError(full);
        this.manager.itemEnd(full);
      });
  }

  loadAsync(url, onProgress) {
    return new Promise((res, rej) => this.load(url, res, onProgress, rej));
  }

  parse(text, path = '') {
    const materialsInfo = Object.create(null);
    let info = null;
    const lines = String(text).split(/\r?\n/);

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.charCodeAt(0) === 35 /* # */) continue;

      const sp = line.search(/\s+/);
      const key = (sp >= 0 ? line.slice(0, sp) : line).toLowerCase();
      const val = sp >= 0 ? line.slice(sp).trim() : '';

      if (key === 'newmtl') {
        info = { name: val };
        materialsInfo[val] = info;
      } else if (info) {
        if (key === 'kd' || key === 'ks' || key === 'ka' || key === 'ke') {
          const nums = val.split(/\s+/).map(parseFloat);
          info[key] = [nums[0] || 0, nums[1] || 0, nums[2] || 0];
        } else if (key === 'ns') {
          info.ns = parseFloat(val);
        } else if (key === 'd') {
          info.d = parseFloat(val);
        } else if (key === 'tr') {
          info.d = 1 - parseFloat(val);
        } else if (key === 'map_kd' || key === 'map_ks' || key === 'map_d') {
          info[key] = val.split(/\s+/).at(-1);
        } else if (key === 'map_bump' || key === 'bump') {
          info.map_bump = val.split(/\s+/).at(-1);
        }
      }
    }

    const creator = new MaterialCreator(this.resourcePath || path, this.materialOptions);
    creator.setCrossOrigin(this.crossOrigin);
    creator.setManager(this.manager);
    creator.setMaterials(materialsInfo);
    return creator;
  }
}
