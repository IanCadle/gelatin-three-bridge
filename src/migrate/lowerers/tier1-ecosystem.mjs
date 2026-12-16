// @gelatin/three-bridge/migrate — Tier-1 Common Three.js Ecosystem Addons Lowerer
// Lowers:
//  - `postprocessing` (pmndrs) / `n8ao` EffectComposer / BloomEffect / SSAOEffect / N8AOPostPass / N8AOEffect / GTAOEffect / DepthOfFieldEffect / VolumetricFogEffect / AutoExposureEffect / ToneMappingEffect / VignetteEffect / ChromaticAberrationEffect / OutlineEffect -> Gelatin native HDR post-FX + live Wave 3 GPU APIs (`setXeGTAO`, `setDoF`, `setFroxelFog`, `setAutoExposure`, `setStyle`)
//  - `DecalGeometry` -> Gelatin projected OBB `scene.addDecal(...)` + `setDecals(...)`
//  - `RectAreaLightUniformsLib` -> stripped (Gelatin builds Heitz 2016 LTC LUTs lazily inside `setAreaLights`)
//  - `KTX2Loader` / standalone `.ktx2` textures -> native compressed GPU KTX2 passthrough (`0` uncompressed expansion) / `@gelatin/engine/gltf#transcodeKtx2Async`
//  - `SkinnedMesh` / `InstancedSkinnedMesh` / `SkeletonUtils.clone` crowds -> crowd-instanced `scene.add(..., { skinIndex })` + `setPreSkin(true)`
//  - `CanvasTexture` / `VideoTexture` -> native `{ source, width, height }` + `@gelatin/engine/compute#uploadTexture` / `viewer.setTexture` hooks
//  - `Points` / `PointsMaterial`, `Sprite` / `SpriteMaterial`, `Line2` / `LineSegments2` / `LineGeometry` / `LineMaterial` / `Line` / `LineSegments` -> `@gelatin/engine/fx#createParticleSystem`, billboard `plane`, `viewer.drawLines`
//  - `AudioListener` / `PositionalAudio` / `Audio` / `AudioLoader` -> `@gelatin/engine/fx#createSpatialAudio` (native Web Audio `AudioContext` + `PannerNode` synced to `viewer.getCamera()`)
//  - `CSS2DRenderer` / `CSS2DObject` / `CSS3DRenderer` / `CSS3DObject` / `troika-three-text` -> native projected DOM overlay (`viewer.project()`) / procedural canvas text plane
//  - `cannon-es` -> `@gelatin/engine/sim#createPhysicsWorld`
//  - `WebXR` (`VRButton`/`ARButton`/`XRButton`/`renderer.xr`/`navigator.xr`) -> structured `gelatin-migrate.ir.json` Tier-3 work item with exact Gelatin target APIs

import {
  addImport,
  emitPatch,
  emitRemoveLine,
  getThreeBindingInfo,
  resolveThreeCtorName,
  lowerColorExpression,
  lowerVec3Expression,
  lowerMathSubExpr,
  lowerEulerToQuatExpression,
  collectLocalThreeTypes,
  getDuckTypedParamsForFile,
} from './tier1-scene-math.mjs';
import { lowerGeometryExpression, lowerMaterialExpression } from './tier1-geom-mat.mjs';
import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

const PMNDRS_EFFECT_CTORS = new Set([
  'BloomEffect',
  'UnrealBloomPass',
  'SSAOEffect',
  'SSAOPass',
  'N8AOPostPass',
  'N8AOEffect',
  'GTAOPass',
  'GTAOEffect',
  'ToneMappingEffect',
  'OutputPass',
  'VignetteEffect',
  'ChromaticAberrationEffect',
  'DepthOfFieldEffect',
  'BokehPass',
  'VolumetricFogEffect',
  'VolumetricFogPass',
  'FroxelFogPass',
  'GodRaysEffect',
  'AutoExposureEffect',
  'AutoExposurePass',
  'OutlineEffect',
  'OutlinePass',
]);

const LINE_CTORS = new Set(['Line2', 'LineSegments2', 'Line', 'LineSegments', 'LineLoop']);
const LINE_GEOM_CTORS = new Set(['LineGeometry', 'LineSegmentsGeometry']);
const CSS_RENDERER_CTORS = new Set(['CSS2DRenderer', 'CSS3DRenderer']);
const CSS_OBJECT_CTORS = new Set(['CSS2DObject', 'CSS3DObject']);
const XR_BUTTON_NAMES = new Set(['VRButton', 'ARButton', 'XRButton']);

function makeSlugId(prefix, relFile, line) {
  const slug = String(relFile || 'file')
    .replace(/^.*\//, '')
    .replace(/\.[^.]+$/, '')
    .replace(/[^A-Za-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .toUpperCase()
    .slice(0, 18) || 'FILE';
  return `${prefix}-${slug}-L${line}`;
}

function collectEcosystemImports(sourceFile, ts) {
  const postprocessing = new Map(); // localName -> importedName
  const troika = new Map();         // localName -> importedName
  const cannon = { namespaces: new Set(), named: new Map() };
  let hasPostprocessing = false;
  let hasTroika = false;
  let hasCannon = false;

  for (const stmt of sourceFile.statements) {
    if (!ts.isImportDeclaration(stmt) || !ts.isStringLiteral(stmt.moduleSpecifier)) continue;
    const spec = stmt.moduleSpecifier.text;
    const clause = stmt.importClause;
    if (!clause) continue;

    if (spec === 'postprocessing' || spec.startsWith('postprocessing/') || spec === 'n8ao' || spec.startsWith('n8ao/')) {
      hasPostprocessing = true;
      if (clause.name) postprocessing.set(clause.name.text, 'default');
      if (clause.namedBindings) {
        if (ts.isNamespaceImport(clause.namedBindings)) postprocessing.set(clause.namedBindings.name.text, '*');
        else if (ts.isNamedImports(clause.namedBindings)) {
          for (const el of clause.namedBindings.elements) {
            postprocessing.set(el.name.text, el.propertyName ? el.propertyName.text : el.name.text);
          }
        }
      }
    } else if (spec === 'troika-three-text' || spec.startsWith('troika-three-text/')) {
      hasTroika = true;
      if (clause.namedBindings && ts.isNamedImports(clause.namedBindings)) {
        for (const el of clause.namedBindings.elements) {
          troika.set(el.name.text, el.propertyName ? el.propertyName.text : el.name.text);
        }
      }
    } else if (spec === 'cannon-es' || spec.startsWith('cannon-es/')) {
      hasCannon = true;
      if (clause.name) cannon.namespaces.add(clause.name.text);
      if (clause.namedBindings) {
        if (ts.isNamespaceImport(clause.namedBindings)) cannon.namespaces.add(clause.namedBindings.name.text);
        else if (ts.isNamedImports(clause.namedBindings)) {
          for (const el of clause.namedBindings.elements) {
            cannon.named.set(el.name.text, el.propertyName ? el.propertyName.text : el.name.text);
          }
        }
      }
    }
  }

  return { postprocessing, troika, cannon, hasPostprocessing, hasTroika, hasCannon };
}

function resolvePkgCtor(expr, ts, namedMap, namespacesSet = null) {
  if (!expr) return null;
  if (ts.isIdentifier(expr) && namedMap.has(expr.text)) return namedMap.get(expr.text);
  if (ts.isPropertyAccessExpression(expr) && ts.isIdentifier(expr.expression)) {
    if (namespacesSet?.has(expr.expression.text)) return expr.name.text;
    if (namedMap.get(expr.expression.text) === '*') return expr.name.text;
  }
  return null;
}

function getObjProp(ts, objNode, key, sf) {
  if (!objNode || !ts.isObjectLiteralExpression(objNode)) return null;
  for (const p of objNode.properties) {
    if (!ts.isPropertyAssignment(p) && !ts.isShorthandPropertyAssignment(p)) continue;
    const k = ts.isIdentifier(p.name) || ts.isStringLiteral(p.name) ? p.name.text : null;
    if (k === key) return ts.isPropertyAssignment(p) ? p.initializer : p.name;
  }
  return null;
}

function extractPostFxEffectOptions(ts, ctorName, newExpr, sf, targetCfg) {
  targetCfg.wave3 ??= {};
  const arg0 = newExpr.arguments?.[0];
  const optObj = ctorName === 'SSAOEffect'
    ? (newExpr.arguments?.[2] ?? newExpr.arguments?.[1] ?? arg0)
    : ctorName === 'DepthOfFieldEffect' || ctorName === 'GodRaysEffect'
      ? (newExpr.arguments?.[1] ?? arg0)
      : ctorName === 'BokehPass'
        ? (newExpr.arguments?.[2] ?? arg0)
        : arg0;

  if (ctorName === 'BloomEffect' || ctorName === 'UnrealBloomPass') {
    const intensity = ctorName === 'UnrealBloomPass'
      ? (newExpr.arguments?.[1] ?? getObjProp(ts, optObj, 'strength', sf))
      : getObjProp(ts, optObj, 'intensity', sf);
    const threshold = ctorName === 'UnrealBloomPass'
      ? (newExpr.arguments?.[3] ?? getObjProp(ts, optObj, 'threshold', sf))
      : getObjProp(ts, optObj, 'luminanceThreshold', sf);
    targetCfg.environment.bloomStrength = intensity ? intensity.getText(sf) : '0.35';
    if (threshold) targetCfg.environment.bloomThreshold = threshold.getText(sf);
  } else if (ctorName === 'SSAOEffect' || ctorName === 'SSAOPass' || ctorName === 'N8AOPostPass' || ctorName === 'N8AOEffect' || ctorName === 'GTAOPass' || ctorName === 'GTAOEffect') {
    targetCfg.ssao = 'true';
    const intensity = getObjProp(ts, optObj, 'intensity', sf) ?? getObjProp(ts, optObj, 'distanceFalloff', sf);
    const radius = getObjProp(ts, optObj, 'radius', sf) ?? getObjProp(ts, optObj, 'aoRadius', sf);
    const halfRes = getObjProp(ts, optObj, 'halfRes', sf);
    if (intensity) targetCfg.environment.ssaoStrength = intensity.getText(sf);
    if (radius) targetCfg.environment.ssaoRadius = radius.getText(sf);
    const xParts = ['aoOnly: true'];
    if (radius) xParts.push(`radius: ${radius.getText(sf)}`);
    if (intensity) xParts.push(`intensity: ${intensity.getText(sf)}`);
    if (halfRes) xParts.push(`halfRes: ${halfRes.getText(sf)}`);
    targetCfg.wave3.xegtao = `{ ${xParts.join(', ')} }`;
  } else if (ctorName === 'ToneMappingEffect' || ctorName === 'OutputPass') {
    targetCfg.toneMapping = `'agx'`;
    const adaptive = getObjProp(ts, optObj, 'adaptive', sf);
    if (adaptive && adaptive.getText(sf) !== 'false') {
      const rate = getObjProp(ts, optObj, 'adaptationRate', sf);
      const middleGrey = getObjProp(ts, optObj, 'middleGrey', sf);
      const aeParts = ['enabled: true'];
      if (rate) aeParts.push(`adaptSpeedUp: ${rate.getText(sf)}`);
      if (middleGrey) aeParts.push(`keyValue: ${middleGrey.getText(sf)}`);
      targetCfg.wave3.autoExposure = `{ ${aeParts.join(', ')} }`;
    }
  } else if (ctorName === 'AutoExposureEffect' || ctorName === 'AutoExposurePass') {
    const rate = getObjProp(ts, optObj, 'adaptationRate', sf) ?? getObjProp(ts, optObj, 'adaptSpeedUp', sf);
    const rateDown = getObjProp(ts, optObj, 'adaptSpeedDown', sf);
    const keyValue = getObjProp(ts, optObj, 'keyValue', sf) ?? getObjProp(ts, optObj, 'middleGrey', sf);
    const minExp = getObjProp(ts, optObj, 'minExposure', sf);
    const maxExp = getObjProp(ts, optObj, 'maxExposure', sf);
    const aeParts = ['enabled: true'];
    if (rate) aeParts.push(`adaptSpeedUp: ${rate.getText(sf)}`);
    if (rateDown) aeParts.push(`adaptSpeedDown: ${rateDown.getText(sf)}`);
    if (keyValue) aeParts.push(`keyValue: ${keyValue.getText(sf)}`);
    if (minExp) aeParts.push(`minExposure: ${minExp.getText(sf)}`);
    if (maxExp) aeParts.push(`maxExposure: ${maxExp.getText(sf)}`);
    targetCfg.wave3.autoExposure = `{ ${aeParts.join(', ')} }`;
  } else if (ctorName === 'VolumetricFogEffect' || ctorName === 'VolumetricFogPass' || ctorName === 'FroxelFogPass' || ctorName === 'GodRaysEffect') {
    const density = getObjProp(ts, optObj, 'density', sf);
    const falloff = getObjProp(ts, optObj, 'heightFalloff', sf);
    const aniso = getObjProp(ts, optObj, 'anisotropy', sf) ?? getObjProp(ts, optObj, 'scattering', sf);
    const maxDist = getObjProp(ts, optObj, 'maxDistance', sf) ?? getObjProp(ts, optObj, 'far', sf);
    const fParts = [];
    fParts.push(`density: ${density ? density.getText(sf) : '0.015'}`);
    if (falloff) fParts.push(`heightFalloff: ${falloff.getText(sf)}`);
    if (aniso) fParts.push(`anisotropy: ${aniso.getText(sf)}`);
    if (maxDist) fParts.push(`maxDistance: ${maxDist.getText(sf)}`);
    targetCfg.wave3.froxelFog = `{ ${fParts.join(', ')} }`;
  } else if (ctorName === 'OutlineEffect') {
    const width = getObjProp(ts, optObj, 'edgeStrength', sf) ?? getObjProp(ts, optObj, 'outlineWidth', sf);
    const col = getObjProp(ts, optObj, 'visibleEdgeColor', sf) ?? getObjProp(ts, optObj, 'outlineColor', sf);
    const sParts = [`mode: 'toon'`, 'outlineEnabled: true'];
    if (width) sParts.push(`outlineWidth: ${width.getText(sf)}`);
    if (col) sParts.push(`outlineColor: ${col.getText(sf)}`);
    targetCfg.wave3.style = `{ ${sParts.join(', ')} }`;
  } else if (ctorName === 'OutlinePass') {
    const selArg = newExpr.arguments?.[3];
    const idsExpr = selArg ? `(${selArg.getText(sf)}).map((_o) => typeof _o === 'string' ? _o : (_o?.id ?? _o))` : '[]';
    targetCfg.wave3.selection = { ids: idsExpr, opts: `{ width: 2, color: '#ffcc33' }` };
  } else if (ctorName === 'VignetteEffect') {
    const darkness = getObjProp(ts, optObj, 'darkness', sf);
    targetCfg.environment.vignette = darkness ? darkness.getText(sf) : '0.35';
  } else if (ctorName === 'ChromaticAberrationEffect') {
    const offset = getObjProp(ts, optObj, 'offset', sf);
    targetCfg.postFx.chromaticAberration = offset ? offset.getText(sf) : '0.002';
  } else if (ctorName === 'DepthOfFieldEffect' || ctorName === 'BokehPass') {
    const focus = getObjProp(ts, optObj, 'focusDistance', sf) ?? getObjProp(ts, optObj, 'focus', sf);
    const bokeh = getObjProp(ts, optObj, 'bokehScale', sf);
    const aperture = getObjProp(ts, optObj, 'aperture', sf);
    const focalLen = getObjProp(ts, optObj, 'focalLength', sf) ?? getObjProp(ts, optObj, 'focalLengthMm', sf);
    targetCfg.postFx.depthOfField = `{ focusDistance: ${focus ? focus.getText(sf) : '10'}, bokehScale: ${bokeh ? bokeh.getText(sf) : '2'} }`;
    const dParts = ['enabled: true', `focusDistance: ${focus ? focus.getText(sf) : '10'}`];
    if (aperture) dParts.push(`aperture: ${aperture.getText(sf)}`);
    if (focalLen) dParts.push(`focalLengthMm: ${focalLen.getText(sf)}`);
    if (bokeh) dParts.push(`maxCocPx: (${bokeh.getText(sf)}) * 4`);
    targetCfg.wave3.dof = `{ ${dParts.join(', ')} }`;
  }
}

function formatPostFxConfigObj(cfg) {
  const top = [];
  if (cfg.ssao !== null) top.push(`ssao: ${cfg.ssao}`);
  if (cfg.toneMapping !== null) top.push(`toneMapping: ${cfg.toneMapping}`);
  const envEntries = Object.entries(cfg.environment).map(([k, v]) => `${k}: ${v}`);
  if (envEntries.length > 0) top.push(`environment: { ${envEntries.join(', ')} }`);
  const extraEntries = Object.entries(cfg.postFx).map(([k, v]) => `${k}: ${v}`);
  if (extraEntries.length > 0) top.push(`postFx: { ${extraEntries.join(', ')} }`);
  const w3 = cfg.wave3 ?? {};
  for (const key of ['xegtao', 'dof', 'froxelFog', 'autoExposure', 'style']) {
    if (w3[key]) top.push(`${key}: ${w3[key]}`);
  }
  return `{ ${top.join(', ')} }`;
}

function buildApplyToViewerMethod(wave3 = {}) {
  const calls = [`if (this.environment && v?.setEnvironment) v.setEnvironment(this.environment);`];
  if (wave3.xegtao) calls.push(`if (this.xegtao && v?.renderer?.setXeGTAO) v.renderer.setXeGTAO(this.xegtao);`);
  if (wave3.dof) calls.push(`if (this.dof && v?.renderer?.setDoF) v.renderer.setDoF(this.dof);`);
  if (wave3.froxelFog) calls.push(`if (this.froxelFog && v?.renderer?.setFroxelFog) v.renderer.setFroxelFog(this.froxelFog);`);
  if (wave3.autoExposure) calls.push(`if (this.autoExposure && v?.renderer?.setAutoExposure) v.renderer.setAutoExposure(this.autoExposure);`);
  if (wave3.style) calls.push(`if (this.style && v?.renderer?.setStyle) v.renderer.setStyle(this.style);`);
  if (wave3.selection) calls.push(`if (this.selection && v?.setSelection) v.setSelection(this.selection.ids, this.selection.opts);`);
  return `applyToViewer(v) { ${calls.join(' ')} }`;
}

/**
 * Tier-1 Common Three.js Ecosystem Addons Lowerer.
 * Shared contract: `lowerEcosystem(ctx)`.
 */
export function lowerEcosystem(ctx) {
  const { sourceFile, ts, checker } = ctx;
  const bindings = getThreeBindingInfo(sourceFile, ts);
  const eco = collectEcosystemImports(sourceFile, ts);
  const duckTypedParams = getDuckTypedParamsForFile(ctx);
  const localTypes = collectLocalThreeTypes(sourceFile, ts, checker, bindings, duckTypedParams);

  const stats = {
    postprocessingLowered: 0,
    mediaTexturesLowered: 0,
    primitivesLowered: 0,
    audioLowered: 0,
    overlayTextLowered: 0,
    physicsLowered: 0,
    decalsLowered: 0,
    ktx2Lowered: 0,
    skinnedCrowdsLowered: 0,
    webxrWorkItems: 0,
  };

  if (!ctx.extraRemoveModules) ctx.extraRemoveModules = [];
  if (eco.hasPostprocessing) ctx.extraRemoveModules.push(/^postprocessing(?:\/|$)/, /^n8ao(?:\/|$)/);
  if (eco.hasTroika) ctx.extraRemoveModules.push(/^troika-three-text(?:\/|$)/);
  if (eco.hasCannon) ctx.extraRemoveModules.push(/^cannon-es(?:\/|$)/);

  const ensureWave3Ctx = () => {
    if (!ctx.ecosystemPostFx) {
      ctx.ecosystemPostFx = { ssao: null, toneMapping: null, environment: {}, postFx: {}, wave3: {} };
    }
    ctx.ecosystemPostFx.wave3 ??= {};
    return ctx.ecosystemPostFx.wave3;
  };

  // Pre-scan state maps
  const pmndrsComposers = new Map(); // varName -> { newNode, cfg, removeStmts }
  const pmndrsEffects = new Map();   // varName -> { ctor, newNode, varStmt }
  const pmndrsPasses = new Map();    // varName -> { ctor, newNode, varStmt, effectArgs }
  const canvasTexVars = new Set();
  const videoTexVars = new Set();
  const ktx2LoaderVars = new Set();
  const texLoaderVars = new Set();
  const decalGeomVars = new Map();       // varName -> { newNode, descExpr }
  const decalMeshVars = new Map();       // varName -> { newNode, geomExpr, matExpr }
  const skinnedMeshVars = new Map();     // varName -> { newNode, skeletonExpr, bindStmt }
  let skinnedMeshCount = 0;
  let hasSkinnedLoopOrCrowd = false;
  let hasRectAreaLight = false;
  let hasDecalProjector = false;
  const lineGeomBuilders = new Map(); // varName -> { newNode, positionsExpr, colorsExpr, removeStmts }
  const lineVars = new Set();
  const pointsVars = new Set();
  const spriteVars = new Map(); // varName -> { posExpr, scaleExpr, centerExpr, removeStmts }
  const audioListenerVars = new Set();
  const positionalAudioVars = new Map(); // varName -> { newNode, listenerExpr, opts, bufferExpr, loopExpr, gainExpr, playStmt, removeStmts }
  const cssObjVars = new Map();          // varName -> { newNode, elExpr, posExpr, removeStmts }
  const cssRendererVars = new Set();
  const troikaVars = new Map();          // varName -> { newNode, props, removeStmts }
  const transformControlVars = new Map(); // varName -> { newNode, modeExpr, spaceExpr, sizeExpr, attachExpr, removeStmts }
  const reflectorVars = new Map();       // varName -> { newNode, posExpr, rotExpr, removeStmts }
  const outlinePassVars = new Map();     // varName -> { newNode, selectedExpr, colorExpr, widthExpr, removeStmts }
  const cannonWorldVars = new Map();     // varName -> { newNode, gravityExpr, removeStmts }
  const removeStmtSet = new Set();

  const isInsideLoop = (n) => {
    let cur = n?.parent;
    while (cur) {
      if (ts.isForStatement(cur) || ts.isForOfStatement(cur) || ts.isForInStatement(cur) || ts.isWhileStatement(cur) || ts.isDoStatement(cur)) return true;
      cur = cur.parent;
    }
    return false;
  };

  const lowerDecalGeomNode = (newExpr) => {
    const dArgs = newExpr.arguments ?? [];
    const posExpr = dArgs[1] ? lowerVec3Expression(dArgs[1], ctx, bindings, localTypes, duckTypedParams) : '[0, 0, 0]';
    let rotKey = 'rot';
    let rotExpr = '[0, 0, 0]';
    if (dArgs[2]) {
      const rNode = dArgs[2];
      if (ts.isNewExpression(rNode) && resolveThreeCtorName(rNode.expression, ts, checker, bindings) === 'Euler') {
        const ra = rNode.arguments ?? [];
        const rx = ra[0] ? lowerMathSubExpr(ra[0], ctx, bindings, localTypes, duckTypedParams) : '0';
        const ry = ra[1] ? lowerMathSubExpr(ra[1], ctx, bindings, localTypes, duckTypedParams) : '0';
        const rz = ra[2] ? lowerMathSubExpr(ra[2], ctx, bindings, localTypes, duckTypedParams) : '0';
        const ord = ra[3] && ts.isStringLiteral(ra[3]) ? ra[3].text : 'XYZ';
        const active = [rx, ry, rz].filter((v) => v.trim() !== '0');
        if (active.length > 1) {
          rotKey = 'quat';
          rotExpr = lowerEulerToQuatExpression(rx, ry, rz, ord, ctx);
        } else {
          rotExpr = `[${rx}, ${ry}, ${rz}]`;
        }
      } else {
        rotExpr = lowerVec3Expression(rNode, ctx, bindings, localTypes, duckTypedParams);
      }
    }
    let halfExtentsExpr = '[0.5, 0.5, 0.5]';
    if (dArgs[3]) {
      const szExpr = lowerVec3Expression(dArgs[3], ctx, bindings, localTypes, duckTypedParams);
      halfExtentsExpr = `((_s) => [_s[0] * 0.5, _s[1] * 0.5, _s[2] * 0.5])(${szExpr})`;
    }
    return `{ pos: ${posExpr}, ${rotKey}: ${rotExpr}, halfExtents: ${halfExtentsExpr} }`;
  };

  const KTX2_CHAIN_METHODS = new Set(['setTranscoderPath', 'detectSupport', 'detectSupportAsync', 'setWorkerLimit']);
  const isChainedKtx2Ctor = (expr) => {
    let cur = expr;
    while (cur && ts.isCallExpression(cur) && ts.isPropertyAccessExpression(cur.expression) && KTX2_CHAIN_METHODS.has(cur.expression.name.text)) {
      cur = cur.expression.expression;
    }
    return cur && ts.isNewExpression(cur) && resolveThreeCtorName(cur.expression, ts, checker, bindings) === 'KTX2Loader';
  };
  const resolvePostFxCtor = (expr) => {
    const fromPkg = eco.hasPostprocessing ? resolvePkgCtor(expr, ts, eco.postprocessing) : null;
    if (fromPkg) return fromPkg;
    const fromThree = resolveThreeCtorName(expr, ts, checker, bindings);
    if (fromThree === 'EffectComposer' || fromThree === 'RenderPass' || fromThree === 'EffectPass' || (fromThree && PMNDRS_EFFECT_CTORS.has(fromThree))) {
      return fromThree;
    }
    return null;
  };
  const chainedKtx2Exprs = new Set();

  const preScan = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer && ts.isCallExpression(node.initializer) && isChainedKtx2Ctor(node.initializer)) {
      ktx2LoaderVars.add(node.name.text);
      chainedKtx2Exprs.add(node.initializer);
    }
    if (ts.isNewExpression(node)) {
      const nc = resolveThreeCtorName(node.expression, ts, checker, bindings);
      if (nc === 'RectAreaLight') hasRectAreaLight = true;
      if (nc === 'DecalGeometry') hasDecalProjector = true;
      if (nc === 'SkinnedMesh') {
        skinnedMeshCount++;
        if (isInsideLoop(node) || skinnedMeshCount >= 2) hasSkinnedLoopOrCrowd = true;
      }
      if (nc === 'InstancedSkinnedMesh') {
        skinnedMeshCount += 2;
        hasSkinnedLoopOrCrowd = true;
      }
    }

    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
      const recv = node.expression.expression;
      const method = node.expression.name.text;
      // `SkeletonUtils.clone(...)` signals skinned character crowd instancing!
      if (method === 'clone' && ts.isIdentifier(recv) && (recv.text === 'SkeletonUtils' || bindings.named.get(recv.text)?.importedName === 'SkeletonUtils')) {
        hasSkinnedLoopOrCrowd = true;
      }
      // `RectAreaLightUniformsLib.init()` -> boilerplate stripped (Gelatin builds LTC LUTs lazily inside setAreaLights)
      if (
        method === 'init' &&
        ts.isIdentifier(recv) &&
        (recv.text === 'RectAreaLightUniformsLib' || bindings.named.get(recv.text)?.importedName === 'RectAreaLightUniformsLib') &&
        ts.isExpressionStatement(node.parent)
      ) {
        removeStmtSet.add(node.parent);
      }
    }

    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer && ts.isNewExpression(node.initializer)) {
      const vName = node.name.text;
      const newExpr = node.initializer;
      const varStmt = ts.isVariableStatement(node.parent?.parent) ? node.parent.parent : null;
      const threeCtor = resolveThreeCtorName(newExpr.expression, ts, checker, bindings);
      const pmndrsCtor = resolvePostFxCtor(newExpr.expression);
      const troikaCtor = eco.hasTroika ? resolvePkgCtor(newExpr.expression, ts, eco.troika) : null;
      const cannonCtor = eco.hasCannon ? resolvePkgCtor(newExpr.expression, ts, eco.cannon.named, eco.cannon.namespaces) : null;

      if (pmndrsCtor === 'EffectComposer') {
        pmndrsComposers.set(vName, {
          newNode: newExpr,
          cfg: { ssao: null, toneMapping: null, environment: {}, postFx: {}, wave3: {} },
          removeStmts: [],
        });
      } else if (threeCtor === 'OutlinePass') {
        outlinePassVars.set(vName, {
          newNode: newExpr,
          selectedExpr: newExpr.arguments?.[3]?.getText(sourceFile) ?? '[]',
          colorExpr: null,
          widthExpr: null,
          removeStmts: [],
        });
        pmndrsEffects.set(vName, { ctor: 'OutlinePass', newNode: newExpr, varStmt });
      } else if (pmndrsCtor && PMNDRS_EFFECT_CTORS.has(pmndrsCtor)) {
        pmndrsEffects.set(vName, { ctor: pmndrsCtor, newNode: newExpr, varStmt });
      } else if (pmndrsCtor === 'RenderPass' || pmndrsCtor === 'EffectPass') {
        pmndrsPasses.set(vName, { ctor: pmndrsCtor, newNode: newExpr, varStmt });
      } else if (threeCtor === 'CanvasTexture') {
        canvasTexVars.add(vName);
      } else if (threeCtor === 'VideoTexture') {
        videoTexVars.add(vName);
      } else if (threeCtor === 'KTX2Loader') {
        ktx2LoaderVars.add(vName);
      } else if (threeCtor === 'TextureLoader') {
        texLoaderVars.add(vName);
      } else if (threeCtor === 'DecalGeometry') {
        decalGeomVars.set(vName, { newNode: newExpr, descExpr: lowerDecalGeomNode(newExpr) });
      } else if (threeCtor === 'Mesh') {
        const mArgs = newExpr.arguments ?? [];
        const gArg = mArgs[0];
        const isDecalMesh =
          (gArg && ts.isIdentifier(gArg) && decalGeomVars.has(gArg.text)) ||
          (gArg && ts.isNewExpression(gArg) && resolveThreeCtorName(gArg.expression, ts, checker, bindings) === 'DecalGeometry');
        if (isDecalMesh) {
          hasDecalProjector = true;
          decalMeshVars.set(vName, { newNode: newExpr, geomNode: gArg, matNode: mArgs[1] ?? null });
        }
      } else if (threeCtor === 'SkinnedMesh' || threeCtor === 'InstancedSkinnedMesh') {
        skinnedMeshVars.set(vName, { ctor: threeCtor, newNode: newExpr, skeletonExpr: null, removeStmts: [] });
      } else if (threeCtor && LINE_GEOM_CTORS.has(threeCtor)) {
        lineGeomBuilders.set(vName, { newNode: newExpr, positionsExpr: null, colorsExpr: null, removeStmts: [] });
      } else if (threeCtor && LINE_CTORS.has(threeCtor)) {
        lineVars.add(vName);
      } else if (threeCtor === 'Points') {
        pointsVars.add(vName);
      } else if (threeCtor === 'Sprite') {
        spriteVars.set(vName, { posExpr: null, scaleExpr: null, centerExpr: null, removeStmts: [] });
      } else if (threeCtor === 'AudioListener') {
        audioListenerVars.add(vName);
      } else if (threeCtor === 'PositionalAudio' || threeCtor === 'Audio') {
        positionalAudioVars.set(vName, {
          ctor: threeCtor,
          newNode: newExpr,
          listenerExpr: newExpr.arguments?.[0]?.getText(sourceFile) ?? 'listener',
          opts: {},
          bufferExpr: null,
          loopExpr: null,
          gainExpr: null,
          removeStmts: [],
        });
      } else if (threeCtor && CSS_RENDERER_CTORS.has(threeCtor)) {
        cssRendererVars.add(vName);
      } else if (threeCtor && CSS_OBJECT_CTORS.has(threeCtor)) {
        cssObjVars.set(vName, {
          ctor: threeCtor,
          newNode: newExpr,
          elExpr: newExpr.arguments?.[0]?.getText(sourceFile) ?? 'null',
          posExpr: '[0, 0, 0]',
          removeStmts: [],
        });
      } else if (troikaCtor === 'Text') {
        troikaVars.set(vName, {
          newNode: newExpr,
          props: { text: `''`, fontSize: '0.5', color: `'#ffffff'`, pos: '[0, 0, 0]', outlineWidth: null, outlineColor: null, maxWidth: null, anchorX: null, anchorY: null, textAlign: null },
          removeStmts: [],
        });
      } else if (threeCtor === 'TransformControls') {
        transformControlVars.set(vName, {
          newNode: newExpr,
          modeExpr: `'translate'`,
          spaceExpr: `'world'`,
          sizeExpr: null,
          attachExpr: null,
          removeStmts: [],
        });
      } else if (threeCtor === 'Reflector') {
        reflectorVars.set(vName, {
          newNode: newExpr,
          posExpr: null,
          rotExpr: null,
          removeStmts: [],
        });
      } else if (cannonCtor === 'World') {
        let gravityExpr = null;
        const gProp = getObjProp(ts, newExpr.arguments?.[0], 'gravity', sourceFile);
        if (gProp) {
          if (ts.isNewExpression(gProp) && resolvePkgCtor(gProp.expression, ts, eco.cannon.named, eco.cannon.namespaces) === 'Vec3') {
            const a = gProp.arguments ?? [];
            gravityExpr = `[${a[0]?.getText(sourceFile) ?? '0'}, ${a[1]?.getText(sourceFile) ?? '-9.82'}, ${a[2]?.getText(sourceFile) ?? '0'}]`;
          } else {
            gravityExpr = gProp.getText(sourceFile);
          }
        }
        cannonWorldVars.set(vName, { newNode: newExpr, gravityExpr, removeStmts: [] });
      }
    }

    // Track imperative method calls for pre-scan folding
    if (ts.isExpressionStatement(node) && ts.isCallExpression(node.expression) && ts.isPropertyAccessExpression(node.expression.expression)) {
      const recv = node.expression.expression.expression;
      const method = node.expression.expression.name.text;
      const args = node.expression.arguments ?? [];

      // `composer.addPass(...)` / `composer.setSize(...)` / `composer.dispose()`
      if (ts.isIdentifier(recv) && pmndrsComposers.has(recv.text)) {
        const comp = pmndrsComposers.get(recv.text);
        if (method === 'addPass' && args[0]) {
          const passArg = args[0];
          const processEffectArg = (efArg) => {
            if (ts.isNewExpression(efArg)) {
              const ec = resolvePostFxCtor(efArg.expression);
              if (ec && PMNDRS_EFFECT_CTORS.has(ec)) extractPostFxEffectOptions(ts, ec, efArg, sourceFile, comp.cfg);
            } else if (ts.isIdentifier(efArg) && pmndrsEffects.has(efArg.text)) {
              const eInfo = pmndrsEffects.get(efArg.text);
              extractPostFxEffectOptions(ts, eInfo.ctor, eInfo.newNode, sourceFile, comp.cfg);
              if (eInfo.varStmt) removeStmtSet.add(eInfo.varStmt);
            }
          };
          const processPassNode = (pNode) => {
            if (ts.isNewExpression(pNode)) {
              const pc = resolvePostFxCtor(pNode.expression);
              if (pc === 'EffectPass') {
                for (let i = 1; i < (pNode.arguments?.length ?? 0); i++) processEffectArg(pNode.arguments[i]);
              } else if (pc && PMNDRS_EFFECT_CTORS.has(pc)) {
                extractPostFxEffectOptions(ts, pc, pNode, sourceFile, comp.cfg);
              }
            }
          };
          if (ts.isNewExpression(passArg)) {
            processPassNode(passArg);
          } else if (ts.isIdentifier(passArg) && pmndrsPasses.has(passArg.text)) {
            const pInfo = pmndrsPasses.get(passArg.text);
            processPassNode(pInfo.newNode);
            if (pInfo.varStmt) removeStmtSet.add(pInfo.varStmt);
          } else if (ts.isIdentifier(passArg) && pmndrsEffects.has(passArg.text)) {
            processEffectArg(passArg);
          }
          comp.removeStmts.push(node);
        } else if (method === 'setSize' || method === 'dispose') {
          comp.removeStmts.push(node);
        }
      }

      // `ktx2.setTranscoderPath(...)` / `ktx2.detectSupport(...)` / `ktx2.setWorkerLimit(...)` / `ktx2.dispose()` boilerplate
      if (
        ts.isIdentifier(recv) &&
        ktx2LoaderVars.has(recv.text) &&
        (method === 'setTranscoderPath' || method === 'detectSupport' || method === 'detectSupportAsync' || method === 'setWorkerLimit' || method === 'dispose')
      ) {
        removeStmtSet.add(node);
      }

      // `skinnedMesh.bind(skeleton)` -> capture skeleton expression for `scene.addSkin(skeleton)`
      if (ts.isIdentifier(recv) && skinnedMeshVars.has(recv.text) && method === 'bind' && args[0]) {
        const sm = skinnedMeshVars.get(recv.text);
        sm.skeletonExpr = args[0].getText(sourceFile);
        sm.removeStmts.push(node);
      }

      // `lineGeom.setPositions(pts)` / `lineGeom.setColors(cols)`
      if (ts.isIdentifier(recv) && lineGeomBuilders.has(recv.text)) {
        const lg = lineGeomBuilders.get(recv.text);
        if (method === 'setPositions' && args[0]) {
          lg.positionsExpr = args[0].getText(sourceFile);
          lg.removeStmts.push(node);
        } else if (method === 'setColors' && args[0]) {
          lg.colorsExpr = args[0].getText(sourceFile);
          lg.removeStmts.push(node);
        }
      }

      // `sprite.position.set(x,y,z)` / `sprite.scale.set(x,y,z)` / `sprite.center.set(u,v)`
      if (
        ts.isPropertyAccessExpression(recv) &&
        ts.isIdentifier(recv.expression) &&
        spriteVars.has(recv.expression.text) &&
        method === 'set'
      ) {
        const sp = spriteVars.get(recv.expression.text);
        if (recv.name.text === 'position' && args.length >= 3) {
          sp.posExpr = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
          sp.removeStmts.push(node);
        } else if (recv.name.text === 'scale' && args.length >= 2) {
          sp.scaleExpr = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}]`;
          sp.removeStmts.push(node);
        } else if (recv.name.text === 'center' && args.length >= 2) {
          sp.centerExpr = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}]`;
          sp.removeStmts.push(node);
        }
      }

      // `line.computeLineDistances()`
      if (ts.isIdentifier(recv) && lineVars.has(recv.text) && method === 'computeLineDistances') {
        removeStmtSet.add(node);
      }

      // `sound.setRefDistance / setMaxDistance / setRolloffFactor / setBuffer / setLoop / setVolume`
      if (ts.isIdentifier(recv) && positionalAudioVars.has(recv.text)) {
        const pa = positionalAudioVars.get(recv.text);
        if (method === 'setRefDistance' && args[0]) { pa.opts.refDistance = args[0].getText(sourceFile); pa.removeStmts.push(node); }
        else if (method === 'setMaxDistance' && args[0]) { pa.opts.maxDistance = args[0].getText(sourceFile); pa.removeStmts.push(node); }
        else if (method === 'setRolloffFactor' && args[0]) { pa.opts.rolloffFactor = args[0].getText(sourceFile); pa.removeStmts.push(node); }
        else if (method === 'setBuffer' && args[0]) { pa.bufferExpr = args[0].getText(sourceFile); pa.removeStmts.push(node); }
        else if (method === 'setLoop' && args[0]) { pa.loopExpr = args[0].getText(sourceFile); pa.removeStmts.push(node); }
        else if (method === 'setVolume' && args[0]) { pa.gainExpr = args[0].getText(sourceFile); pa.removeStmts.push(node); }
      }

      // `cssObj.position.set(x, y, z)`
      if (
        ts.isPropertyAccessExpression(recv) &&
        recv.name.text === 'position' &&
        ts.isIdentifier(recv.expression) &&
        cssObjVars.has(recv.expression.text) &&
        method === 'set' &&
        args.length >= 3
      ) {
        const co = cssObjVars.get(recv.expression.text);
        co.posExpr = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        co.removeStmts.push(node);
      }

      // `troikaLabel.position.set(x, y, z)` / `troikaLabel.sync()`
      if (
        ts.isPropertyAccessExpression(recv) &&
        recv.name.text === 'position' &&
        ts.isIdentifier(recv.expression) &&
        troikaVars.has(recv.expression.text) &&
        method === 'set' &&
        args.length >= 3
      ) {
        const tv = troikaVars.get(recv.expression.text);
        tv.props.pos = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        tv.removeStmts.push(node);
      }
      if (ts.isIdentifier(recv) && troikaVars.has(recv.text) && method === 'sync') {
        troikaVars.get(recv.text).removeStmts.push(node);
      }

      // `transformControls.setMode/setSpace/setSize/attach` & `scene.add(transformControls / transformControls.getHelper())`
      if (ts.isIdentifier(recv) && transformControlVars.has(recv.text)) {
        const tc = transformControlVars.get(recv.text);
        if (method === 'setMode' && args[0]) { tc.modeExpr = args[0].getText(sourceFile); tc.removeStmts.push(node); }
        else if (method === 'setSpace' && args[0]) { tc.spaceExpr = args[0].getText(sourceFile); tc.removeStmts.push(node); }
        else if (method === 'setSize' && args[0]) { tc.sizeExpr = args[0].getText(sourceFile); tc.removeStmts.push(node); }
      }
      if (method === 'add' && args.length === 1) {
        const a0 = args[0];
        if (ts.isIdentifier(a0) && transformControlVars.has(a0.text)) {
          removeStmtSet.add(node);
        } else if (
          ts.isCallExpression(a0) &&
          ts.isPropertyAccessExpression(a0.expression) &&
          a0.expression.name.text === 'getHelper' &&
          ts.isIdentifier(a0.expression.expression) &&
          transformControlVars.has(a0.expression.expression.text)
        ) {
          removeStmtSet.add(node);
        }
      }

      // `reflector.position.set(x,y,z)` / `reflector.rotation.set(x,y,z)`
      if (ts.isPropertyAccessExpression(recv) && ts.isIdentifier(recv.expression) && reflectorVars.has(recv.expression.text) && method === 'set' && args.length >= 3) {
        const rf = reflectorVars.get(recv.expression.text);
        const triple = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        if (recv.name.text === 'position') { rf.posExpr = triple; rf.removeStmts.push(node); }
        else if (recv.name.text === 'rotation') { rf.rotExpr = triple; rf.removeStmts.push(node); }
      }

      // `cannonWorld.gravity.set(x, y, z)`
      if (
        ts.isPropertyAccessExpression(recv) &&
        recv.name.text === 'gravity' &&
        ts.isIdentifier(recv.expression) &&
        cannonWorldVars.has(recv.expression.text) &&
        method === 'set' &&
        args.length >= 3
      ) {
        const cw = cannonWorldVars.get(recv.expression.text);
        cw.gravityExpr = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        cw.removeStmts.push(node);
      }
    }

    // Track property assignments (`troikaLabel.text = ...`, `canvasTex.needsUpdate = true`)
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left)
    ) {
      const lhs = node.expression.left;
      const rhs = node.expression.right;
      if (ts.isIdentifier(lhs.expression) && troikaVars.has(lhs.expression.text)) {
        const tv = troikaVars.get(lhs.expression.text);
        const prop = lhs.name.text;
        if (prop === 'text') { tv.props.text = rhs.getText(sourceFile); tv.removeStmts.push(node); }
        else if (prop === 'fontSize') { tv.props.fontSize = rhs.getText(sourceFile); tv.removeStmts.push(node); }
        else if (prop === 'color') { tv.props.color = lowerColorExpression(rhs, ctx, bindings, localTypes); tv.removeStmts.push(node); }
        else if (prop === 'outlineWidth' || prop === 'strokeWidth') { tv.props.outlineWidth = rhs.getText(sourceFile); tv.removeStmts.push(node); }
        else if (prop === 'outlineColor' || prop === 'strokeColor') { tv.props.outlineColor = lowerColorExpression(rhs, ctx, bindings, localTypes); tv.removeStmts.push(node); }
        else if (prop === 'maxWidth') { tv.props.maxWidth = rhs.getText(sourceFile); tv.removeStmts.push(node); }
        else if (prop === 'anchorX') { tv.props.anchorX = rhs.getText(sourceFile); tv.removeStmts.push(node); }
        else if (prop === 'anchorY') { tv.props.anchorY = rhs.getText(sourceFile); tv.removeStmts.push(node); }
        else if (prop === 'textAlign') { tv.props.textAlign = rhs.getText(sourceFile); tv.removeStmts.push(node); }
        else if (prop === 'sdfGlyphSize' || prop === 'curveRadius') { tv.removeStmts.push(node); }
      }
      if (ts.isIdentifier(lhs.expression) && outlinePassVars.has(lhs.expression.text)) {
        const op = outlinePassVars.get(lhs.expression.text);
        if (lhs.name.text === 'edgeThickness' || lhs.name.text === 'edgeStrength') {
          op.widthExpr = rhs.getText(sourceFile);
          op.removeStmts.push(node);
        }
      }
    }

    ts.forEachChild(node, preScan);
  };
  preScan(sourceFile);

  for (const c of pmndrsComposers.values()) for (const s of c.removeStmts) removeStmtSet.add(s);
  for (const sm of skinnedMeshVars.values()) for (const s of sm.removeStmts) removeStmtSet.add(s);
  for (const l of lineGeomBuilders.values()) for (const s of l.removeStmts) removeStmtSet.add(s);
  for (const sp of spriteVars.values()) for (const s of sp.removeStmts) removeStmtSet.add(s);
  for (const a of positionalAudioVars.values()) for (const s of a.removeStmts) removeStmtSet.add(s);
  for (const co of cssObjVars.values()) for (const s of co.removeStmts) removeStmtSet.add(s);
  for (const tv of troikaVars.values()) for (const s of tv.removeStmts) removeStmtSet.add(s);
  for (const tc of transformControlVars.values()) for (const s of tc.removeStmts) removeStmtSet.add(s);
  for (const rf of reflectorVars.values()) for (const s of rf.removeStmts) removeStmtSet.add(s);
  for (const op of outlinePassVars.values()) for (const s of op.removeStmts) removeStmtSet.add(s);
  for (const cw of cannonWorldVars.values()) for (const s of cw.removeStmts) removeStmtSet.add(s);

  // Propagate file-level Wave 3 hints to `tier1-scene-math.mjs` (`mountViewer` wiring)
  if (hasRectAreaLight) ensureWave3Ctx().hasAreaLights = true;
  if (hasDecalProjector) ensureWave3Ctx().hasDecals = true;
  if (hasSkinnedLoopOrCrowd) ensureWave3Ctx().preSkin = true;

  const relFile = ctx.relFile ?? sourceFile.fileName.replaceAll('\\', '/');
  const emitWebXrWorkItem = (node, constructDesc) => {
    const lc = sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile));
    const line = lc.line + 1;
    const workId = makeSlugId('MIG-WEBXR', relFile, line);
    const marker = formatBlockingMarker(workId);
    if (Array.isArray(ctx.workItems)) {
      ctx.workItems.push(createWorkItem({
        id: workId,
        category: 'unclassified_tier3',
        files: [relFile],
        legacyConstructs: [constructDesc],
        targetGelatinApi: [
          'WebGPU XRProjectionLayer (navigator.xr.requestSession)',
          '@gelatin/engine/viewer#setViews',
          '@gelatin/engine/viewer#addRenderPass',
        ],
        invariants: ['stereo_xr_projection_views', 'webgpu_xr_binding_layer'],
        blockingGate0Marker: marker,
        description: `Migrate WebXR construct "${constructDesc}" to WebGPU XRGPUBinding/XRProjectionLayer driving Gelatin stereo views.`,
      }));
    }
    stats.webxrWorkItems++;
    return marker;
  };

  let audioEmitterCounter = 0;

  const mapEcoBlending = (blNode) => {
    if (!blNode) return null;
    const t = blNode.getText(sourceFile);
    if (/AdditiveBlending/.test(t)) return `'additive'`;
    if (/MultiplyBlending/.test(t)) return `'multiply'`;
    if (/SubtractiveBlending/.test(t)) return `'subtractive'`;
    if (/NormalBlending/.test(t)) return `'normal'`;
    return null;
  };

  const lowerPointsMaterialNode = (matNode) => {
    const opt = matNode.arguments?.[0];
    const fields = [];
    const col = getObjProp(ts, opt, 'color', sourceFile);
    const sz = getObjProp(ts, opt, 'size', sourceFile);
    const szAtt = getObjProp(ts, opt, 'sizeAttenuation', sourceFile);
    const op = getObjProp(ts, opt, 'opacity', sourceFile);
    const map = getObjProp(ts, opt, 'map', sourceFile);
    const bl = getObjProp(ts, opt, 'blending', sourceFile);
    const dt = getObjProp(ts, opt, 'depthTest', sourceFile);
    const dw = getObjProp(ts, opt, 'depthWrite', sourceFile);
    if (col) fields.push(`color: ${lowerColorExpression(col, ctx, bindings, localTypes)}`);
    if (sz) fields.push(`size: ${sz.getText(sourceFile)}`);
    if (szAtt) fields.push(`sizeAttenuation: ${szAtt.getText(sourceFile)}`);
    if (op) fields.push(`opacity: ${op.getText(sourceFile)}`);
    if (map) fields.push(`texture: ${map.getText(sourceFile)}`);
    const bm = mapEcoBlending(bl);
    if (bm) fields.push(`blending: ${bm}`);
    if (dt) fields.push(`depthTest: ${dt.getText(sourceFile)}`);
    if (dw) fields.push(`depthWrite: ${dw.getText(sourceFile)}`);
    return `{ ${fields.join(', ')} }`;
  };

  const lowerSpriteMaterialNode = (matNode) => {
    const opt = matNode.arguments?.[0];
    const fields = [];
    const col = getObjProp(ts, opt, 'color', sourceFile);
    const map = getObjProp(ts, opt, 'map', sourceFile);
    const op = getObjProp(ts, opt, 'opacity', sourceFile);
    const rot = getObjProp(ts, opt, 'rotation', sourceFile);
    const szAtt = getObjProp(ts, opt, 'sizeAttenuation', sourceFile);
    const bl = getObjProp(ts, opt, 'blending', sourceFile);
    const dt = getObjProp(ts, opt, 'depthTest', sourceFile);
    const dw = getObjProp(ts, opt, 'depthWrite', sourceFile);
    if (col) fields.push(`color: ${lowerColorExpression(col, ctx, bindings, localTypes)}`);
    if (map) fields.push(`texture: ${map.getText(sourceFile)}`);
    if (op) fields.push(`opacity: ${op.getText(sourceFile)}`);
    if (rot) fields.push(`rotation: ${rot.getText(sourceFile)}`);
    if (szAtt) fields.push(`sizeAttenuation: ${szAtt.getText(sourceFile)}`);
    const bm = mapEcoBlending(bl);
    if (bm) fields.push(`blending: ${bm}`);
    if (dt) fields.push(`depthTest: ${dt.getText(sourceFile)}`);
    if (dw) fields.push(`depthWrite: ${dw.getText(sourceFile)}`);
    return `{ ${fields.join(', ')} }`;
  };

  const lowerLineMaterialNode = (matNode) => {
    const opt = matNode.arguments?.[0];
    const fields = [];
    const col = getObjProp(ts, opt, 'color', sourceFile);
    const lw = getObjProp(ts, opt, 'linewidth', sourceFile);
    const wu = getObjProp(ts, opt, 'worldUnits', sourceFile);
    const vc = getObjProp(ts, opt, 'vertexColors', sourceFile);
    const ds = getObjProp(ts, opt, 'dashSize', sourceFile);
    const gs = getObjProp(ts, opt, 'gapSize', sourceFile);
    const op = getObjProp(ts, opt, 'opacity', sourceFile);
    const bl = getObjProp(ts, opt, 'blending', sourceFile);
    const dt = getObjProp(ts, opt, 'depthTest', sourceFile);
    const dw = getObjProp(ts, opt, 'depthWrite', sourceFile);
    if (col) fields.push(`color: ${lowerColorExpression(col, ctx, bindings, localTypes)}`);
    if (lw) fields.push(`width: ${lw.getText(sourceFile)}`);
    if (wu) fields.push(`worldUnits: ${wu.getText(sourceFile)}`);
    if (vc) fields.push(`vertexColors: ${vc.getText(sourceFile)}`);
    if (ds) fields.push(`dashSize: ${ds.getText(sourceFile)}`);
    if (gs) fields.push(`gapSize: ${gs.getText(sourceFile)}`);
    if (op) fields.push(`opacity: ${op.getText(sourceFile)}`);
    const bm = mapEcoBlending(bl);
    if (bm) fields.push(`blending: ${bm}`);
    if (dt) fields.push(`depthTest: ${dt.getText(sourceFile)}`);
    if (dw) fields.push(`depthWrite: ${dw.getText(sourceFile)}`);
    return `{ ${fields.join(', ')} }`;
  };

  const lowerInlineGeomArg = (gNode, fallback = 'null') => {
    if (!gNode) return fallback;
    if (ts.isNewExpression(gNode)) {
      const gc = resolveThreeCtorName(gNode.expression, ts, checker, bindings);
      if (gc === 'BufferGeometry') {
        addImport(ctx, '@gelatin/engine', 'raw');
        return 'raw({ positions: new Float32Array(0) })';
      }
      if (gc && LINE_GEOM_CTORS.has(gc)) return '[]';
      const builtin = lowerGeometryExpression(gNode, ctx, bindings);
      if (builtin) return builtin;
    }
    return gNode.getText(sourceFile);
  };

  const visit = (node) => {
    if (removeStmtSet.has(node)) {
      emitRemoveLine(ctx, node.getStart(sourceFile), node.getEnd(), 'ecosystem:remove-collapsed-stmt');
      return;
    }

    // A. `canvasTex.needsUpdate = true` / `videoTex.needsUpdate = true`
    if (
      ts.isExpressionStatement(node) &&
      ts.isBinaryExpression(node.expression) &&
      node.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.expression.left)
    ) {
      const lhs = node.expression.left;
      const rhs = node.expression.right;
      if (lhs.name.text === 'needsUpdate' && ts.isIdentifier(lhs.expression) && (canvasTexVars.has(lhs.expression.text) || videoTexVars.has(lhs.expression.text))) {
        const tName = lhs.expression.text;
        const rep = `viewer.updateTexture(${tName}, ${tName}.source ?? ${tName});`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:dynamicTextureNeedsUpdate->updateTexture')) {
          stats.mediaTexturesLowered++;
          return;
        }
      }
      if (lhs.name.text === 'selectedObjects' && ts.isIdentifier(lhs.expression) && outlinePassVars.has(lhs.expression.text)) {
        const rhsExpr = rhs.getText(sourceFile);
        const rep = `viewer.setSelection((${rhsExpr}).map((_o) => typeof _o === 'string' ? _o : (_o?.id ?? _o)));`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:OutlinePass.selectedObjects->setSelection')) {
          stats.postprocessingLowered++;
          return;
        }
      }

      // `renderer.xr.enabled = true` -> explicit WebXR Tier-3 work item
      if (
        lhs.name.text === 'enabled' &&
        ts.isPropertyAccessExpression(lhs.expression) &&
        lhs.expression.name.text === 'xr'
      ) {
        const marker = emitWebXrWorkItem(node, `${lhs.getText(sourceFile)} = ${rhs.getText(sourceFile)}`);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `/* ${marker}: wire WebGPU XRGPUBinding + stereo views */`, 'ecosystem:webxr-enabled')) {
          return;
        }
      }
    }

    // B. Method calls (`composer.render()`, `camera.add(listener)`, `sound.play()`, `VRButton.createButton(...)`, `navigator.xr.requestSession(...)`, `renderer.xr.setAnimationLoop(...)`, `scene.add(sprite/points/line)`)
    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
      const recv = node.expression.expression;
      const method = node.expression.name.text;
      const args = node.arguments ?? [];

      // `composer.render(...)`
      if (ts.isIdentifier(recv) && pmndrsComposers.has(recv.text) && method === 'render') {
        const rep = `/* native Gelatin fused HDR compute post-FX executes inside viewer */ void ${recv.text}`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:composer.render')) {
          stats.postprocessingLowered++;
          return;
        }
      }

      // `camera.add(listener)` -> sync listener to `viewer.getCamera()`
      if (method === 'add' && args.length === 1 && ts.isIdentifier(args[0]) && audioListenerVars.has(args[0].text)) {
        const lName = args[0].text;
        const rep = `((_v) => { if (_v?.getCamera) { const _c = _v.getCamera(); ${lName}.setListener(_c.eye, _c.forward, _c.up); } })(typeof viewer !== 'undefined' ? viewer : null)`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:camera.add(AudioListener)')) {
          stats.audioLowered++;
          return;
        }
      }

      // `sound.play()` -> `sound.playBuffer(...)`
      if (ts.isIdentifier(recv) && positionalAudioVars.has(recv.text) && method === 'play') {
        const pa = positionalAudioVars.get(recv.text);
        if (pa.bufferExpr) {
          const playOpts = [];
          if (pa.loopExpr) playOpts.push(`loop: ${pa.loopExpr}`);
          if (pa.gainExpr) playOpts.push(`gain: ${pa.gainExpr}`);
          const optsArg = playOpts.length > 0 ? `, { ${playOpts.join(', ')} }` : '';
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${recv.text}.playBuffer(${pa.bufferExpr}${optsArg})`, 'ecosystem:PositionalAudio.play->playBuffer')) {
            stats.audioLowered++;
            return;
          }
        }
      }

      // Chained `new KTX2Loader().setTranscoderPath(...).detectSupport(renderer)` -> native URL passthrough!
      if (chainedKtx2Exprs.has(node)) {
        const rep = `{ loadAsync: (url) => Promise.resolve(url), load: (url, onLoad) => { onLoad?.(url); return url; } }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:KTX2LoaderChain->nativeCompressedUrl')) {
          stats.ktx2Lowered++;
          return;
        }
      }

      // Inline `scene.add(new THREE.Mesh(new DecalGeometry(...), mat))` -> `scene.addDecal(...)`
      if (method === 'add' && args.length === 1 && ts.isNewExpression(args[0]) && resolveThreeCtorName(args[0].expression, ts, checker, bindings) === 'Mesh') {
        const mArgs = args[0].arguments ?? [];
        const gArg = mArgs[0];
        const isInlineDecal =
          (gArg && ts.isIdentifier(gArg) && decalGeomVars.has(gArg.text)) ||
          (gArg && ts.isNewExpression(gArg) && resolveThreeCtorName(gArg.expression, ts, checker, bindings) === 'DecalGeometry');
        if (isInlineDecal) {
          const geomDesc = ts.isNewExpression(gArg) ? lowerDecalGeomNode(gArg) : gArg.getText(sourceFile);
          const matDesc = mArgs[1] ? (lowerMaterialExpression(mArgs[1], ctx, bindings, localTypes) ?? mArgs[1].getText(sourceFile)) : '{}';
          const recvText = recv.getText(sourceFile);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${recvText}.addDecal({ ...(${geomDesc}), ...(${matDesc}) })`, 'ecosystem:scene.add(inlineDecal)->addDecal')) {
            stats.decalsLowered++;
            return;
          }
        }
      }

      // `ktx2Loader.loadAsync(url)` / `ktx2Loader.load(url, onLoad?)` / `ktx2Loader.transcode(bytes, info)`
      // Native standalone `.ktx2` compressed GPU upload (0 uncompressed RGBA8 CPU expansion!)
      if (ts.isIdentifier(recv) && ktx2LoaderVars.has(recv.text)) {
        if (method === 'loadAsync' && args[0]) {
          const urlExpr = args[0].getText(sourceFile);
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `Promise.resolve(${urlExpr})`, 'ecosystem:KTX2Loader.loadAsync->nativeKtx2Url')) {
            stats.ktx2Lowered++;
            return;
          }
        } else if (method === 'load' && args[0]) {
          const urlExpr = args[0].getText(sourceFile);
          const rep = args[1] ? `((_u) => { (${args[1].getText(sourceFile)})(_u); return _u; })(${urlExpr})` : urlExpr;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:KTX2Loader.load->nativeKtx2Url')) {
            stats.ktx2Lowered++;
            return;
          }
        } else if (method === 'transcode' && args[0]) {
          addImport(ctx, '@gelatin/engine/gltf', 'transcodeKtx2Async');
          const rep = args[1]
            ? `transcodeKtx2Async(${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)})`
            : `transcodeKtx2Async(${args[0].getText(sourceFile)})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:KTX2Loader.transcode->transcodeKtx2Async')) {
            stats.ktx2Lowered++;
            return;
          }
        }
      }

      // `texLoader.load('...ktx2')` / `texLoader.loadAsync('...ktx2')` -> native standalone compressed `.ktx2` URL passthrough!
      if (ts.isIdentifier(recv) && texLoaderVars.has(recv.text) && (method === 'load' || method === 'loadAsync') && args[0]) {
        const urlExpr = args[0].getText(sourceFile);
        const rep = method === 'loadAsync'
          ? `Promise.resolve(${urlExpr})`
          : (args[1] ? `((_u) => { (${args[1].getText(sourceFile)})(_u); return _u; })(${urlExpr})` : urlExpr);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `ecosystem:TextureLoader.${method}->nativeUrl`)) {
          stats.ktx2Lowered++;
          return;
        }
      }

      // `SkeletonUtils.retarget(dst, src, opts?)` / `SkeletonUtils.retargetClip(dst, src, clip, opts?)` -> `@gelatin/engine/anim/graph`
      if (
        (method === 'retarget' || method === 'retargetClip') &&
        args.length >= 2 &&
        ts.isIdentifier(recv) &&
        (recv.text === 'SkeletonUtils' || bindings.named.get(recv.text)?.importedName === 'SkeletonUtils')
      ) {
        addImport(ctx, '@gelatin/engine/anim/graph', 'createRetargetMap');
        const dstExpr = args[0].getText(sourceFile);
        const srcExpr = args[1].getText(sourceFile);
        if (method === 'retarget') {
          addImport(ctx, '@gelatin/engine/anim/graph', 'retargetPose');
          const optArg = args[2] ? `, ${args[2].getText(sourceFile)}` : '';
          const rep = `retargetPose(${srcExpr}, ${dstExpr}, createRetargetMap(${srcExpr}, ${dstExpr}${optArg}))`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:SkeletonUtils.retarget->retargetPose')) {
            stats.skinnedCrowdsLowered++;
            return;
          }
        } else if (args.length >= 3) {
          addImport(ctx, '@gelatin/engine/anim/graph', 'retargetClip');
          const clipExpr = args[2].getText(sourceFile);
          const optArg = args[3] ? `, ${args[3].getText(sourceFile)}` : '';
          const rep = `retargetClip(${clipExpr}, createRetargetMap(${srcExpr}, ${dstExpr}${optArg})${optArg})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:SkeletonUtils.retargetClip->retargetClip')) {
            stats.skinnedCrowdsLowered++;
            return;
          }
        }
      }

      // `SkeletonUtils.clone(src)` -> native crowd-instanced shallow scene/mesh clone preserving shared `skinIndex`
      if (
        method === 'clone' &&
        args[0] &&
        ts.isIdentifier(recv) &&
        (recv.text === 'SkeletonUtils' || bindings.named.get(recv.text)?.importedName === 'SkeletonUtils')
      ) {
        const srcExpr = args[0].getText(sourceFile);
        const rep = `((_s) => (_s?.scene ? { ..._s, scene: { ..._s.scene, objects: _s.scene.objects.map((_o) => ({ ..._o })) } } : { ..._s }))(${srcExpr})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:SkeletonUtils.clone->crowdClone')) {
          stats.skinnedCrowdsLowered++;
          return;
        }
      }

      // `scene.add(spriteVar)` / `scene.add(decalVar)` / `scene.add(skinnedVar)` / `scene.add(troikaVar)`
      if (method === 'add' && args.length === 1 && ts.isIdentifier(args[0])) {
        const argName = args[0].text;
        const recvText = recv.getText(sourceFile);
        if (decalMeshVars.has(argName)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${recvText}.addDecal(${argName})`, 'ecosystem:scene.add(Decal)->addDecal')) {
            stats.decalsLowered++;
            return;
          }
        } else if (skinnedMeshVars.has(argName)) {
          const sm = skinnedMeshVars.get(argName);
          const skinArg = sm.skeletonExpr ? `skinIndex: ${recvText}.addSkin(${sm.skeletonExpr})` : `skinIndex: ${argName}.skinIndex ?? 0`;
          const rep = `${recvText}.add('${argName}', ${argName}.mesh, ${argName}.material, { ${skinArg} })`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:scene.add(SkinnedMesh)->skinnedAdd')) {
            stats.skinnedCrowdsLowered++;
            return;
          }
        } else if (spriteVars.has(argName)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `viewer.addSprite('${argName}', { ...(${argName}.options ?? ${argName}) })`, 'ecosystem:scene.add(Sprite)->addSprite')) {
            stats.primitivesLowered++;
            return;
          }
        } else if (pointsVars.has(argName)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `viewer.drawPoints({ id: '${argName}', positions: ${argName}.positions, colors: ${argName}.colors, sizes: ${argName}.sizes, ...(${argName}.options ?? {}) })`, 'ecosystem:scene.add(Points)->drawPoints')) {
            stats.primitivesLowered++;
            return;
          }
        } else if (troikaVars.has(argName)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `viewer.addText('${argName}', ${argName}.text, ${argName})`, 'ecosystem:scene.add(troikaText)->addText')) {
            stats.overlayTextLowered++;
            return;
          }
        } else if (reflectorVars.has(argName)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `viewer.addPlanarMirror('${argName}', ${argName})`, 'ecosystem:scene.add(Reflector)->addPlanarMirror')) {
            stats.primitivesLowered++;
            return;
          }
        }
      }

      // `controls.attach(mesh)` on TransformControls -> `controls.attach(mesh?.id ?? mesh)`
      if (ts.isIdentifier(recv) && transformControlVars.has(recv.text) && method === 'attach' && args[0]) {
        const targetArg = args[0].getText(sourceFile);
        const targetIdExpr = ts.isIdentifier(args[0]) ? JSON.stringify(args[0].text) : `(${targetArg}?.id ?? ${targetArg})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${recv.text}.attach(${targetIdExpr})`, 'ecosystem:TransformControls.attach')) {
          stats.primitivesLowered++;
          return;
        }
      }

      // `VRButton.createButton(renderer)` / `ARButton.createButton(renderer)` / `XRButton.createButton(renderer)`
      if (ts.isIdentifier(recv) && XR_BUTTON_NAMES.has(recv.text) && method === 'createButton') {
        const marker = emitWebXrWorkItem(node, `${recv.text}.createButton(...)`);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `/* ${marker} */ null`, 'ecosystem:xr-button')) {
          return;
        }
      }

      // `renderer.xr.setAnimationLoop(...)` or `navigator.xr.requestSession(...)`
      if (ts.isPropertyAccessExpression(recv) && recv.name.text === 'xr' && (method === 'setAnimationLoop' || method === 'requestSession')) {
        const marker = emitWebXrWorkItem(node, `${recv.getText(sourceFile)}.${method}(...)`);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `/* ${marker} */ null`, `ecosystem:webxr-${method}`)) {
          return;
        }
      }
    }

    // B2. Direct named calls `retarget(...)` / `retargetClip(...)` imported from `three/addons/utils/SkeletonUtils.js`
    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression)) {
      const imp = bindings.named.get(node.expression.text);
      const args = node.arguments ?? [];
      if (imp && /SkeletonUtils/i.test(imp.specifier ?? '')) {
        if (imp.importedName === 'retarget' && args.length >= 2) {
          addImport(ctx, '@gelatin/engine/anim/graph', 'createRetargetMap');
          addImport(ctx, '@gelatin/engine/anim/graph', 'retargetPose');
          const dstExpr = args[0].getText(sourceFile), srcExpr = args[1].getText(sourceFile);
          const optArg = args[2] ? `, ${args[2].getText(sourceFile)}` : '';
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `retargetPose(${srcExpr}, ${dstExpr}, createRetargetMap(${srcExpr}, ${dstExpr}${optArg}))`, 'ecosystem:retarget->retargetPose')) {
            stats.skinnedCrowdsLowered++;
            return;
          }
        } else if (imp.importedName === 'retargetClip' && args.length >= 3) {
          addImport(ctx, '@gelatin/engine/anim/graph', 'createRetargetMap');
          addImport(ctx, '@gelatin/engine/anim/graph', 'retargetClip');
          const dstExpr = args[0].getText(sourceFile), srcExpr = args[1].getText(sourceFile), clipExpr = args[2].getText(sourceFile);
          const optArg = args[3] ? `, ${args[3].getText(sourceFile)}` : '';
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `retargetClip(${clipExpr}, createRetargetMap(${srcExpr}, ${dstExpr}${optArg})${optArg})`, 'ecosystem:retargetClip->retargetClip')) {
            stats.skinnedCrowdsLowered++;
            return;
          }
        }
      }
    }

    // C. Constructors (`new ...(...)`)
    if (ts.isNewExpression(node)) {
      const threeCtor = resolveThreeCtorName(node.expression, ts, checker, bindings);
      const pmndrsCtor = resolvePostFxCtor(node.expression);
      const troikaCtor = eco.hasTroika ? resolvePkgCtor(node.expression, ts, eco.troika) : null;
      const cannonCtor = eco.hasCannon ? resolvePkgCtor(node.expression, ts, eco.cannon.named, eco.cannon.namespaces) : null;
      const args = node.arguments ?? [];

      // 1. pmndrs `EffectComposer` & standalone effects
      if (pmndrsCtor === 'EffectComposer') {
        let comp = null;
        for (const c of pmndrsComposers.values()) if (c.newNode === node) comp = c;
        if (comp) {
          const prevW3 = ctx.ecosystemPostFx?.wave3 ?? {};
          ctx.ecosystemPostFx = {
            ssao: comp.cfg.ssao,
            toneMapping: comp.cfg.toneMapping,
            environment: { ...comp.cfg.environment },
            postFx: { ...comp.cfg.postFx },
            wave3: { ...prevW3, ...(comp.cfg.wave3 ?? {}) },
          };
        }
        const cfgObj = comp ? formatPostFxConfigObj(comp.cfg) : `{ toneMapping: 'agx', environment: {} }`;
        const applyFn = buildApplyToViewerMethod(comp?.cfg?.wave3 ?? {});
        const rep = `Object.assign(${cfgObj}, { ${applyFn} })`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:pmndrs-EffectComposer->nativePostFx')) {
          stats.postprocessingLowered++;
          return;
        }
      }
      if (pmndrsCtor && PMNDRS_EFFECT_CTORS.has(pmndrsCtor) && threeCtor !== 'OutlinePass') {
        const tmp = { ssao: null, toneMapping: null, environment: {}, postFx: {}, wave3: {} };
        extractPostFxEffectOptions(ts, pmndrsCtor, node, sourceFile, tmp);
        if (Object.keys(tmp.wave3).length > 0) {
          Object.assign(ensureWave3Ctx(), tmp.wave3);
        }
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), formatPostFxConfigObj(tmp), `ecosystem:${pmndrsCtor}->nativePostFx`)) {
          stats.postprocessingLowered++;
          return;
        }
      }

      // 1b. `KTX2Loader` / `TextureLoader` -> native compressed GPU `.ktx2` / URL passthrough (`0` uncompressed CPU expansion)
      if (threeCtor === 'KTX2Loader') {
        const rep = `{ loadAsync: (url) => Promise.resolve(url), load: (url, onLoad) => { onLoad?.(url); return url; } }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:KTX2Loader->nativeCompressedUrl')) {
          stats.ktx2Lowered++;
          return;
        }
      }
      if (threeCtor === 'TextureLoader') {
        const rep = `{ loadAsync: (url) => Promise.resolve(url), load: (url, onLoad) => { onLoad?.(url); return url; } }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:TextureLoader->nativeUrl')) {
          stats.ktx2Lowered++;
          return;
        }
      }

      // 1c. `DecalGeometry` & Decal `Mesh` -> native clustered GPU OBB `DecalDesc` (`scene.addDecal` / `setDecals`)
      if (threeCtor === 'DecalGeometry') {
        let dg = null;
        for (const entry of decalGeomVars.values()) if (entry.newNode === node) dg = entry;
        const rep = dg ? dg.descExpr : lowerDecalGeomNode(node);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:DecalGeometry->DecalDesc')) {
          stats.decalsLowered++;
          return;
        }
      }
      if (threeCtor === 'Mesh') {
        let dm = null;
        let dmName = null;
        for (const [k, entry] of decalMeshVars.entries()) {
          if (entry.newNode === node) { dm = entry; dmName = k; break; }
        }
        if (dm) {
          const geomDesc = dm.geomNode && ts.isNewExpression(dm.geomNode)
            ? lowerDecalGeomNode(dm.geomNode)
            : (dm.geomNode ? dm.geomNode.getText(sourceFile) : '{ pos: [0, 0, 0], rot: [0, 0, 0], halfExtents: [0.5, 0.5, 0.5] }');
          const matDesc = dm.matNode
            ? (lowerMaterialExpression(dm.matNode, ctx, bindings, localTypes) ?? dm.matNode.getText(sourceFile))
            : '{}';
          const rep = `{ id: ${JSON.stringify(dmName ?? 'decal')}, ...(${geomDesc}), ...(${matDesc}) }`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:DecalMesh->DecalDesc')) {
            stats.decalsLowered++;
            return;
          }
        }
      }

      // 1d. `SkinnedMesh` / `InstancedSkinnedMesh` -> crowd-instanced skinning + `setPreSkin(true)`
      if (threeCtor === 'SkinnedMesh' || threeCtor === 'InstancedSkinnedMesh') {
        const gText = lowerInlineGeomArg(args[0], 'null');
        const mText = args[1]
          ? (lowerMaterialExpression(args[1], ctx, bindings, localTypes) ?? args[1].getText(sourceFile))
          : '{}';
        const countPart = threeCtor === 'InstancedSkinnedMesh' && args[2] ? `, count: ${args[2].getText(sourceFile)}` : '';
        const rep = `{ mesh: ${gText}, material: ${mText}, skinIndex: 0${countPart} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `ecosystem:${threeCtor}->skinnedEntry`)) {
          stats.skinnedCrowdsLowered++;
          return;
        }
      }

      // 2. `CanvasTexture` / `VideoTexture` -> Wave 6 zero-copy `viewer.createExternalTexture` / `viewer.updateTexture`
      if (threeCtor === 'CanvasTexture') {
        const cExpr = args[0]?.getText(sourceFile) ?? 'canvas';
        const rep = `{ source: ${cExpr}, dynamic: true, width: ${cExpr}.width, height: ${cExpr}.height, format: 'rgba8unorm-srgb', attach: (viewer) => viewer.createExternalTexture(${cExpr}, { autoUpdate: false }), update: (viewer, handle) => viewer.updateTexture(handle ?? ${cExpr}, ${cExpr}) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:CanvasTexture->createExternalTexture')) {
          stats.mediaTexturesLowered++;
          return;
        }
      }
      if (threeCtor === 'VideoTexture') {
        const vExpr = args[0]?.getText(sourceFile) ?? 'video';
        const rep = `{ source: ${vExpr}, dynamic: true, isVideoTexture: true, width: ${vExpr}.videoWidth || 1, height: ${vExpr}.videoHeight || 1, format: 'rgba8unorm-srgb', attach: (viewer) => viewer.createExternalTexture(${vExpr}, { autoUpdate: true }), update: (viewer, handle) => { if (${vExpr}.readyState >= 2) viewer.updateTexture(handle ?? ${vExpr}, ${vExpr}); } }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:VideoTexture->createExternalTexture')) {
          stats.mediaTexturesLowered++;
          return;
        }
      }

      // 2b. `TransformControls` -> Wave 6 native `viewer.createTransformGizmo(...)`
      if (threeCtor === 'TransformControls') {
        let tc = null;
        for (const v of transformControlVars.values()) if (v.newNode === node) tc = v;
        const opts = [`mode: ${tc?.modeExpr ?? `'translate'`}`, `space: ${tc?.spaceExpr ?? `'world'`}`];
        if (tc?.sizeExpr) opts.push(`size: ${tc.sizeExpr}`);
        const rep = `viewer.createTransformGizmo({ ${opts.join(', ')} })`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:TransformControls->createTransformGizmo')) {
          stats.primitivesLowered++;
          return;
        }
      }

      // 2c. `Reflector` -> Wave 6 native `viewer.addPlanarMirror(...)`
      if (threeCtor === 'Reflector') {
        let rf = null;
        for (const v of reflectorVars.values()) if (v.newNode === node) rf = v;
        const gText = lowerInlineGeomArg(args[0], 'null');
        const optNode = args[1];
        const parts = [`mesh: ${gText}`];
        if (rf?.posExpr) parts.push(`pos: ${rf.posExpr}`);
        if (rf?.rotExpr) parts.push(`rot: ${rf.rotExpr}`);
        const col = getObjProp(ts, optNode, 'color', sourceFile);
        const tw = getObjProp(ts, optNode, 'textureWidth', sourceFile);
        const th = getObjProp(ts, optNode, 'textureHeight', sourceFile);
        const cb = getObjProp(ts, optNode, 'clipBias', sourceFile);
        const rs = getObjProp(ts, optNode, 'resolutionScale', sourceFile);
        const rg = getObjProp(ts, optNode, 'roughness', sourceFile);
        if (col) parts.push(`color: ${lowerColorExpression(col, ctx, bindings, localTypes)}`);
        if (tw) parts.push(`textureWidth: ${tw.getText(sourceFile)}`);
        if (th) parts.push(`textureHeight: ${th.getText(sourceFile)}`);
        if (cb) parts.push(`clipBias: ${cb.getText(sourceFile)}`);
        parts.push(`resolutionScale: ${rs ? rs.getText(sourceFile) : '0.5'}`);
        if (rg) parts.push(`roughness: ${rg.getText(sourceFile)}`);
        const desc = `{ ${parts.join(', ')} }`;
        const rep = `{ kind: 'planarMirror', ...(${desc}), attach: (viewer, id = 'mirror') => viewer.addPlanarMirror(id, ${desc}) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:Reflector->addPlanarMirror')) {
          stats.primitivesLowered++;
          return;
        }
      }

      // 2d. Standalone `OutlinePass` -> Wave 6 native JFA `viewer.setSelection(...)`
      if (threeCtor === 'OutlinePass') {
        let op = null;
        for (const v of outlinePassVars.values()) if (v.newNode === node) op = v;
        const selExpr = op?.selectedExpr ?? args[3]?.getText(sourceFile) ?? '[]';
        const optParts = [];
        if (op?.widthExpr) optParts.push(`width: ${op.widthExpr}`);
        if (op?.colorExpr) optParts.push(`color: ${op.colorExpr}`);
        const optsStr = optParts.length ? `, { ${optParts.join(', ')} }` : '';
        const rep = `{ kind: 'selectionOutline', selectedObjects: ${selExpr}, apply: (viewer) => viewer.setSelection((${selExpr}).map((_o) => typeof _o === 'string' ? _o : (_o?.id ?? _o))${optsStr}) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:OutlinePass->setSelection')) {
          stats.postprocessingLowered++;
          return;
        }
      }

      // 3. `PointsMaterial` / `Points` -> native Wave 5 `viewer.drawPoints(...)`
      if (threeCtor === 'PointsMaterial') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowerPointsMaterialNode(node), 'ecosystem:PointsMaterial->drawPointsOpts')) {
          stats.primitivesLowered++;
          return;
        }
      }
      if (threeCtor === 'Points') {
        const gText = lowerInlineGeomArg(args[0], 'null');
        const mText = args[1] && ts.isNewExpression(args[1]) && resolveThreeCtorName(args[1].expression, ts, checker, bindings) === 'PointsMaterial'
          ? lowerPointsMaterialNode(args[1])
          : (args[1]?.getText(sourceFile) ?? '{}');
        const rep = `{ kind: 'points', positions: (${gText})?.positions ?? (${gText}), colors: (${gText})?.colors, sizes: (${gText})?.sizes, options: ${mText}, attach: (viewer, id = 'points') => viewer.drawPoints({ id, positions: (${gText})?.positions ?? (${gText}), colors: (${gText})?.colors, sizes: (${gText})?.sizes, ...(${mText}) }) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:Points->drawPoints')) {
          stats.primitivesLowered++;
          return;
        }
      }

      // 4. `SpriteMaterial` / `Sprite` -> native Wave 5 `viewer.addSprite(...)`
      if (threeCtor === 'SpriteMaterial') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowerSpriteMaterialNode(node), 'ecosystem:SpriteMaterial->addSpriteOpts')) {
          stats.primitivesLowered++;
          return;
        }
      }
      if (threeCtor === 'Sprite') {
        const mText = args[0] && ts.isNewExpression(args[0]) && resolveThreeCtorName(args[0].expression, ts, checker, bindings) === 'SpriteMaterial'
          ? lowerSpriteMaterialNode(args[0])
          : (args[0]?.getText(sourceFile) ?? `{}`);
        let spMeta = null;
        if (ts.isVariableDeclaration(node.parent) && ts.isIdentifier(node.parent.name)) {
          spMeta = spriteVars.get(node.parent.name.text) ?? null;
        }
        const extra = [];
        if (spMeta?.posExpr) extra.push(`pos: ${spMeta.posExpr}`);
        if (spMeta?.scaleExpr) extra.push(`scale: ${spMeta.scaleExpr}`);
        if (spMeta?.centerExpr) extra.push(`center: ${spMeta.centerExpr}`);
        const extraStr = extra.length ? `, ${extra.join(', ')}` : '';
        const mergedOpts = extra.length ? `{ ...(${mText})${extraStr} }` : mText;
        const rep = `{ kind: 'sprite', options: ${mergedOpts}, attach: (viewer, id = 'sprite') => viewer.addSprite(id, ${mergedOpts}) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:Sprite->addSprite')) {
          stats.primitivesLowered++;
          return;
        }
      }

      // 5. `LineGeometry` / `LineSegmentsGeometry` / `LineMaterial` / `Line2` / `LineSegments2` / `Line` / `LineSegments` / `LineLoop`
      if (threeCtor && LINE_GEOM_CTORS.has(threeCtor)) {
        let posExpr = '[]';
        let colExpr = null;
        for (const lg of lineGeomBuilders.values()) {
          if (lg.newNode === node) {
            if (lg.positionsExpr) posExpr = lg.positionsExpr;
            if (lg.colorsExpr) colExpr = lg.colorsExpr;
          }
        }
        const rep = colExpr ? `{ positions: ${posExpr}, colors: ${colExpr} }` : posExpr;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `ecosystem:${threeCtor}->points`)) {
          stats.primitivesLowered++;
          return;
        }
      }
      if (threeCtor === 'LineMaterial') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowerLineMaterialNode(node), 'ecosystem:LineMaterial->lineOpts')) {
          stats.primitivesLowered++;
          return;
        }
      }
      if (threeCtor && LINE_CTORS.has(threeCtor)) {
        const gText = lowerInlineGeomArg(args[0], '[]');
        const mText = args[1] && ts.isNewExpression(args[1]) && resolveThreeCtorName(args[1].expression, ts, checker, bindings) === 'LineMaterial'
          ? lowerLineMaterialNode(args[1])
          : (args[1]?.getText(sourceFile) ?? '{}');
        const isPairs = threeCtor === 'LineSegments' || threeCtor === 'LineSegments2';
        const isClosed = threeCtor === 'LineLoop';
        const closedField = isClosed ? `, closed: true` : '';
        const rep = `{ kind: 'lines', points: (${gText})?.positions ?? (${gText}), colors: (${gText})?.colors, material: ${mText}, pairs: ${isPairs}${closedField}, draw: (viewer, id = 'lines') => viewer.drawLines(id, (${gText})?.positions ?? (${gText}), { color: '#ffffff', ...(${mText}), colors: (${gText})?.colors, pairs: ${isPairs}${closedField} }) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `ecosystem:${threeCtor}->drawLines`)) {
          stats.primitivesLowered++;
          return;
        }
      }

      // 6. `AudioListener` / `PositionalAudio` / `Audio` / `AudioLoader`
      if (threeCtor === 'AudioListener') {
        addImport(ctx, '@gelatin/engine/fx', 'createSpatialAudio');
        const rep = `createSpatialAudio()`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:AudioListener->createSpatialAudio')) {
          stats.audioLowered++;
          return;
        }
      }
      if (threeCtor === 'PositionalAudio' || threeCtor === 'Audio') {
        audioEmitterCounter++;
        let pa = null;
        for (const p of positionalAudioVars.values()) if (p.newNode === node) pa = p;
        const listenerExpr = pa?.listenerExpr ?? args[0]?.getText(sourceFile) ?? 'listener';
        const optFields = [];
        if (pa?.opts?.refDistance) optFields.push(`refDistance: ${pa.opts.refDistance}`);
        if (pa?.opts?.maxDistance) optFields.push(`maxDistance: ${pa.opts.maxDistance}`);
        if (pa?.opts?.rolloffFactor) optFields.push(`rolloffFactor: ${pa.opts.rolloffFactor}`);
        if (pa?.gainExpr) optFields.push(`gain: ${pa.gainExpr}`);
        const optArg = optFields.length > 0 ? `, { ${optFields.join(', ')} }` : '';
        const rep = `${listenerExpr}.createEmitter('emitter_${audioEmitterCounter}'${optArg})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `ecosystem:${threeCtor}->createEmitter`)) {
          stats.audioLowered++;
          return;
        }
      }
      if (threeCtor === 'AudioLoader') {
        const rep = `{ loadAsync: async (url, ctx) => { const ab = await fetch(url).then((r) => r.arrayBuffer()); return (ctx ?? new AudioContext()).decodeAudioData(ab); } }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:AudioLoader->decodeAudioData')) {
          stats.audioLowered++;
          return;
        }
      }

      // 7. `CSS2DRenderer` / `CSS3DRenderer` / `CSS2DObject` / `CSS3DObject`
      if (threeCtor && CSS_RENDERER_CTORS.has(threeCtor)) {
        const rep = `{ overlays: [], domElement: typeof document !== 'undefined' ? document.createElement('div') : null, setSize(w, h) { if (this.domElement) { this.domElement.style.width = \`\${w}px\`; this.domElement.style.height = \`\${h}px\`; } }, render(viewer) { for (const o of this.overlays) { const p = viewer.project(o.pos); o.element.style.display = p.inFront ? 'block' : 'none'; o.element.style.transform = \`translate(\${p.cssX}px, \${p.cssY}px)\`; } } }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `ecosystem:${threeCtor}->projectOverlay`)) {
          stats.overlayTextLowered++;
          return;
        }
      }
      if (threeCtor && CSS_OBJECT_CTORS.has(threeCtor)) {
        let co = null;
        for (const c of cssObjVars.values()) if (c.newNode === node) co = c;
        const elExpr = co?.elExpr ?? args[0]?.getText(sourceFile) ?? 'null';
        const posExpr = co?.posExpr ?? '[0, 0, 0]';
        const rep = `{ element: ${elExpr}, pos: ${posExpr} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `ecosystem:${threeCtor}->overlayEntry`)) {
          stats.overlayTextLowered++;
          return;
        }
      }

      // 8. `troika-three-text` `new Text()` -> Wave 6 native MSDF/Unicode `viewer.addText(...)` (0 Tier-3 escalations!)
      if (troikaCtor === 'Text') {
        let tv = null;
        let tvName = 'text_label';
        for (const [k, t] of troikaVars.entries()) if (t.newNode === node) { tv = t; tvName = k; }
        const text = tv?.props.text ?? `''`;
        const fontSize = tv?.props.fontSize ?? '0.5';
        const color = tv?.props.color ?? `'#ffffff'`;
        const pos = tv?.props.pos ?? '[0, 0, 0]';
        const optFields = [`text: ${text}`, `fontSize: ${fontSize}`, `color: ${color}`, `pos: ${pos}`];
        if (tv?.props.outlineWidth) optFields.push(`outlineWidth: ${tv.props.outlineWidth}`);
        if (tv?.props.outlineColor) optFields.push(`outlineColor: ${tv.props.outlineColor}`);
        if (tv?.props.maxWidth) optFields.push(`maxWidth: ${tv.props.maxWidth}`);
        if (tv?.props.anchorX) optFields.push(`anchorX: ${tv.props.anchorX}`);
        if (tv?.props.anchorY) optFields.push(`anchorY: ${tv.props.anchorY}`);
        if (tv?.props.textAlign) optFields.push(`align: ${tv.props.textAlign}`);
        const optLiteral = `{ ${optFields.join(', ')} }`;
        const rep = `{ ...(${optLiteral}), attach: (viewer, id = ${JSON.stringify(tvName)}) => viewer.addText(id, ${text}, ${optLiteral}) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:troika-Text->viewer.addText')) {
          stats.overlayTextLowered++;
          return;
        }
      }

      // 9. `cannon-es` -> `@gelatin/engine/sim#createPhysicsWorld`
      if (cannonCtor) {
        if (cannonCtor === 'World') {
          addImport(ctx, '@gelatin/engine/sim', 'createPhysicsWorld');
          let cw = null;
          for (const w of cannonWorldVars.values()) if (w.newNode === node) cw = w;
          const grav = cw?.gravityExpr ?? '[0, -9.82, 0]';
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `await createPhysicsWorld({ gravity: ${grav} })`, 'ecosystem:cannon-World->createPhysicsWorld')) {
            stats.physicsLowered++;
            return;
          }
        } else if (cannonCtor === 'Vec3') {
          const x = args[0]?.getText(sourceFile) ?? '0';
          const y = args[1]?.getText(sourceFile) ?? '0';
          const z = args[2]?.getText(sourceFile) ?? '0';
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `[${x}, ${y}, ${z}]`, 'ecosystem:cannon-Vec3->tuple')) {
            stats.physicsLowered++;
            return;
          }
        } else if (cannonCtor === 'Box') {
          const he = args[0] ? lowerMathSubExpr(args[0], ctx, bindings, localTypes, duckTypedParams) : '[0.5, 0.5, 0.5]';
          // Also unwrap inline `new CANNON.Vec3(x, y, z)`
          let heText = he;
          if (args[0] && ts.isNewExpression(args[0]) && resolvePkgCtor(args[0].expression, ts, eco.cannon.named, eco.cannon.namespaces) === 'Vec3') {
            const a = args[0].arguments ?? [];
            heText = `[${a[0]?.getText(sourceFile) ?? '0.5'}, ${a[1]?.getText(sourceFile) ?? '0.5'}, ${a[2]?.getText(sourceFile) ?? '0.5'}]`;
          }
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `{ type: 'box', halfExtents: ${heText} }`, 'ecosystem:cannon-Box->shape')) {
            stats.physicsLowered++;
            return;
          }
        } else if (cannonCtor === 'Sphere') {
          const r = args[0]?.getText(sourceFile) ?? '0.5';
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `{ type: 'sphere', radius: ${r} }`, 'ecosystem:cannon-Sphere->shape')) {
            stats.physicsLowered++;
            return;
          }
        } else if (cannonCtor === 'Plane') {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `{ type: 'box', halfExtents: [500, 0.5, 500] }`, 'ecosystem:cannon-Plane->boxFloor')) {
            stats.physicsLowered++;
            return;
          }
        } else if (cannonCtor === 'Body') {
          const opt = args[0];
          const massNode = getObjProp(ts, opt, 'mass', sourceFile);
          const shapeNode = getObjProp(ts, opt, 'shape', sourceFile);
          const posNode = getObjProp(ts, opt, 'position', sourceFile);
          const massText = massNode ? massNode.getText(sourceFile) : '0';
          const isStatic = massNode && ts.isNumericLiteral(massNode) && Number(massNode.text) === 0;
          const bodyType = isStatic ? `'static'` : (massNode && ts.isNumericLiteral(massNode) && Number(massNode.text) > 0 ? `'dynamic'` : `((${massText}) > 0 ? 'dynamic' : 'static')`);
          let shapeText = `{ type: 'box', halfExtents: [0.5, 0.5, 0.5] }`;
          if (shapeNode) {
            if (ts.isNewExpression(shapeNode)) {
              const sc = resolvePkgCtor(shapeNode.expression, ts, eco.cannon.named, eco.cannon.namespaces);
              if (sc === 'Box') {
                const sArg = shapeNode.arguments?.[0];
                let heText = sArg?.getText(sourceFile) ?? '[0.5, 0.5, 0.5]';
                if (sArg && ts.isNewExpression(sArg) && resolvePkgCtor(sArg.expression, ts, eco.cannon.named, eco.cannon.namespaces) === 'Vec3') {
                  const sa = sArg.arguments ?? [];
                  heText = `[${sa[0]?.getText(sourceFile) ?? '0.5'}, ${sa[1]?.getText(sourceFile) ?? '0.5'}, ${sa[2]?.getText(sourceFile) ?? '0.5'}]`;
                }
                shapeText = `{ type: 'box', halfExtents: ${heText} }`;
              } else if (sc === 'Sphere') {
                shapeText = `{ type: 'sphere', radius: ${shapeNode.arguments?.[0]?.getText(sourceFile) ?? '0.5'} }`;
              } else if (sc === 'Plane') {
                shapeText = `{ type: 'box', halfExtents: [500, 0.5, 500] }`;
              } else {
                shapeText = shapeNode.getText(sourceFile);
              }
            } else {
              shapeText = shapeNode.getText(sourceFile);
            }
          }
          let posText = '[0, 0, 0]';
          if (posNode) {
            if (ts.isNewExpression(posNode) && resolvePkgCtor(posNode.expression, ts, eco.cannon.named, eco.cannon.namespaces) === 'Vec3') {
              const pa = posNode.arguments ?? [];
              posText = `[${pa[0]?.getText(sourceFile) ?? '0'}, ${pa[1]?.getText(sourceFile) ?? '0'}, ${pa[2]?.getText(sourceFile) ?? '0'}]`;
            } else {
              posText = lowerVec3Expression(posNode, ctx, bindings, localTypes, duckTypedParams);
            }
          }
          const rep = `{ type: ${bodyType}, mass: ${massText}, shape: ${shapeText}, pos: ${posText} }`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:cannon-Body->BodyDesc')) {
            stats.physicsLowered++;
            return;
          }
        }
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sourceFile);
  return stats;
}
