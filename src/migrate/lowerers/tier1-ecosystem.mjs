// @gelatin/three-bridge/migrate — Tier-1 Common Three.js Ecosystem Addons Lowerer
// Lowers:
//  - `postprocessing` (pmndrs) EffectComposer / BloomEffect / SSAOEffect / N8AOPostPass / ToneMappingEffect / VignetteEffect / ChromaticAberrationEffect / DepthOfFieldEffect -> Gelatin native HDR compute post-FX options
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
  collectLocalThreeTypes,
  getDuckTypedParamsForFile,
} from './tier1-scene-math.mjs';
import { lowerGeometryExpression } from './tier1-geom-mat.mjs';
import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

const PMNDRS_EFFECT_CTORS = new Set([
  'BloomEffect',
  'SSAOEffect',
  'N8AOPostPass',
  'N8AOEffect',
  'ToneMappingEffect',
  'VignetteEffect',
  'ChromaticAberrationEffect',
  'DepthOfFieldEffect',
]);

const LINE_CTORS = new Set(['Line2', 'LineSegments2', 'Line', 'LineSegments']);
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
  const arg0 = newExpr.arguments?.[0];
  const optObj = ctorName === 'SSAOEffect'
    ? (newExpr.arguments?.[2] ?? newExpr.arguments?.[1] ?? arg0)
    : ctorName === 'DepthOfFieldEffect'
      ? (newExpr.arguments?.[1] ?? arg0)
      : arg0;

  if (ctorName === 'BloomEffect') {
    const intensity = getObjProp(ts, optObj, 'intensity', sf);
    const threshold = getObjProp(ts, optObj, 'luminanceThreshold', sf);
    targetCfg.environment.bloomStrength = intensity ? intensity.getText(sf) : '0.35';
    if (threshold) targetCfg.environment.bloomThreshold = threshold.getText(sf);
  } else if (ctorName === 'SSAOEffect' || ctorName === 'N8AOPostPass' || ctorName === 'N8AOEffect') {
    targetCfg.ssao = 'true';
    const intensity = getObjProp(ts, optObj, 'intensity', sf);
    const radius = getObjProp(ts, optObj, 'radius', sf) ?? getObjProp(ts, optObj, 'aoRadius', sf);
    if (intensity) targetCfg.environment.ssaoStrength = intensity.getText(sf);
    if (radius) targetCfg.environment.ssaoRadius = radius.getText(sf);
  } else if (ctorName === 'ToneMappingEffect') {
    targetCfg.toneMapping = `'agx'`;
  } else if (ctorName === 'VignetteEffect') {
    const darkness = getObjProp(ts, optObj, 'darkness', sf);
    targetCfg.environment.vignette = darkness ? darkness.getText(sf) : '0.35';
  } else if (ctorName === 'ChromaticAberrationEffect') {
    const offset = getObjProp(ts, optObj, 'offset', sf);
    targetCfg.postFx.chromaticAberration = offset ? offset.getText(sf) : '0.002';
  } else if (ctorName === 'DepthOfFieldEffect') {
    const focus = getObjProp(ts, optObj, 'focusDistance', sf);
    const bokeh = getObjProp(ts, optObj, 'bokehScale', sf);
    targetCfg.postFx.depthOfField = `{ focusDistance: ${focus ? focus.getText(sf) : '10'}, bokehScale: ${bokeh ? bokeh.getText(sf) : '2'} }`;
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
  return `{ ${top.join(', ')} }`;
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
    webxrWorkItems: 0,
  };

  if (!ctx.extraRemoveModules) ctx.extraRemoveModules = [];
  if (eco.hasPostprocessing) ctx.extraRemoveModules.push(/^postprocessing(?:\/|$)/, /^n8ao(?:\/|$)/);
  if (eco.hasTroika) ctx.extraRemoveModules.push(/^troika-three-text(?:\/|$)/);
  if (eco.hasCannon) ctx.extraRemoveModules.push(/^cannon-es(?:\/|$)/);

  // Pre-scan state maps
  const pmndrsComposers = new Map(); // varName -> { newNode, cfg, removeStmts }
  const pmndrsEffects = new Map();   // varName -> { ctor, newNode, varStmt }
  const pmndrsPasses = new Map();    // varName -> { ctor, newNode, varStmt, effectArgs }
  const canvasTexVars = new Set();
  const videoTexVars = new Set();
  const lineGeomBuilders = new Map(); // varName -> { newNode, positionsExpr, removeStmts }
  const lineVars = new Set();
  const pointsVars = new Set();
  const spriteVars = new Set();
  const audioListenerVars = new Set();
  const positionalAudioVars = new Map(); // varName -> { newNode, listenerExpr, opts, bufferExpr, loopExpr, gainExpr, playStmt, removeStmts }
  const cssObjVars = new Map();          // varName -> { newNode, elExpr, posExpr, removeStmts }
  const cssRendererVars = new Set();
  const troikaVars = new Map();          // varName -> { newNode, props, hasAdvancedSdf, removeStmts }
  const cannonWorldVars = new Map();     // varName -> { newNode, gravityExpr, removeStmts }
  const removeStmtSet = new Set();

  const preScan = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer && ts.isNewExpression(node.initializer)) {
      const vName = node.name.text;
      const newExpr = node.initializer;
      const varStmt = ts.isVariableStatement(node.parent?.parent) ? node.parent.parent : null;
      const threeCtor = resolveThreeCtorName(newExpr.expression, ts, checker, bindings);
      const pmndrsCtor = eco.hasPostprocessing ? resolvePkgCtor(newExpr.expression, ts, eco.postprocessing) : null;
      const troikaCtor = eco.hasTroika ? resolvePkgCtor(newExpr.expression, ts, eco.troika) : null;
      const cannonCtor = eco.hasCannon ? resolvePkgCtor(newExpr.expression, ts, eco.cannon.named, eco.cannon.namespaces) : null;

      if (pmndrsCtor === 'EffectComposer') {
        pmndrsComposers.set(vName, {
          newNode: newExpr,
          cfg: { ssao: null, toneMapping: null, environment: {}, postFx: {} },
          removeStmts: [],
        });
      } else if (pmndrsCtor && PMNDRS_EFFECT_CTORS.has(pmndrsCtor)) {
        pmndrsEffects.set(vName, { ctor: pmndrsCtor, newNode: newExpr, varStmt });
      } else if (pmndrsCtor === 'RenderPass' || pmndrsCtor === 'EffectPass') {
        pmndrsPasses.set(vName, { ctor: pmndrsCtor, newNode: newExpr, varStmt });
      } else if (threeCtor === 'CanvasTexture') {
        canvasTexVars.add(vName);
      } else if (threeCtor === 'VideoTexture') {
        videoTexVars.add(vName);
      } else if (threeCtor && LINE_GEOM_CTORS.has(threeCtor)) {
        lineGeomBuilders.set(vName, { newNode: newExpr, positionsExpr: null, removeStmts: [] });
      } else if (threeCtor && LINE_CTORS.has(threeCtor)) {
        lineVars.add(vName);
      } else if (threeCtor === 'Points') {
        pointsVars.add(vName);
      } else if (threeCtor === 'Sprite') {
        spriteVars.add(vName);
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
          props: { text: `''`, fontSize: '0.5', color: `'#ffffff'`, pos: '[0, 0, 0]' },
          hasAdvancedSdf: false,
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
              const ec = resolvePkgCtor(efArg.expression, ts, eco.postprocessing);
              if (ec && PMNDRS_EFFECT_CTORS.has(ec)) extractPostFxEffectOptions(ts, ec, efArg, sourceFile, comp.cfg);
            } else if (ts.isIdentifier(efArg) && pmndrsEffects.has(efArg.text)) {
              const eInfo = pmndrsEffects.get(efArg.text);
              extractPostFxEffectOptions(ts, eInfo.ctor, eInfo.newNode, sourceFile, comp.cfg);
              if (eInfo.varStmt) removeStmtSet.add(eInfo.varStmt);
            }
          };
          const processPassNode = (pNode) => {
            if (ts.isNewExpression(pNode)) {
              const pc = resolvePkgCtor(pNode.expression, ts, eco.postprocessing);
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

      // `lineGeom.setPositions(pts)`
      if (ts.isIdentifier(recv) && lineGeomBuilders.has(recv.text) && method === 'setPositions' && args[0]) {
        const lg = lineGeomBuilders.get(recv.text);
        lg.positionsExpr = args[0].getText(sourceFile);
        lg.removeStmts.push(node);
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
        else if (prop === 'sdfGlyphSize' || prop === 'outlineWidth' || prop === 'strokeWidth' || prop === 'curveRadius') {
          tv.hasAdvancedSdf = true;
          tv.removeStmts.push(node);
        }
      }
    }

    ts.forEachChild(node, preScan);
  };
  preScan(sourceFile);

  for (const c of pmndrsComposers.values()) for (const s of c.removeStmts) removeStmtSet.add(s);
  for (const l of lineGeomBuilders.values()) for (const s of l.removeStmts) removeStmtSet.add(s);
  for (const a of positionalAudioVars.values()) for (const s of a.removeStmts) removeStmtSet.add(s);
  for (const co of cssObjVars.values()) for (const s of co.removeStmts) removeStmtSet.add(s);
  for (const tv of troikaVars.values()) for (const s of tv.removeStmts) removeStmtSet.add(s);
  for (const cw of cannonWorldVars.values()) for (const s of cw.removeStmts) removeStmtSet.add(s);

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

  const lowerPointsMaterialNode = (matNode) => {
    const opt = matNode.arguments?.[0];
    const fields = [`preset: 'dust'`];
    const col = getObjProp(ts, opt, 'color', sourceFile);
    const sz = getObjProp(ts, opt, 'size', sourceFile);
    const op = getObjProp(ts, opt, 'opacity', sourceFile);
    const bl = getObjProp(ts, opt, 'blending', sourceFile);
    if (col) fields.push(`colorStart: ${lowerColorExpression(col, ctx, bindings, localTypes)}`);
    if (sz) fields.push(`size: ${sz.getText(sourceFile)}`);
    if (op) fields.push(`opacity: ${op.getText(sourceFile)}`);
    if (bl && /AdditiveBlending/.test(bl.getText(sourceFile))) fields.push(`blend: 'additive'`);
    else fields.push(`blend: 'alpha'`);
    return `{ ${fields.join(', ')} }`;
  };

  const lowerSpriteMaterialNode = (matNode) => {
    const opt = matNode.arguments?.[0];
    const fields = [`unlit: true`, `doubleSided: true`, `alphaMode: 'BLEND'`];
    const col = getObjProp(ts, opt, 'color', sourceFile);
    const map = getObjProp(ts, opt, 'map', sourceFile);
    const op = getObjProp(ts, opt, 'opacity', sourceFile);
    if (col) fields.push(`color: ${lowerColorExpression(col, ctx, bindings, localTypes)}`);
    if (map) fields.push(`baseColorTexture: ${map.getText(sourceFile)}`);
    if (op) fields.push(`opacity: ${op.getText(sourceFile)}`);
    return `{ ${fields.join(', ')} }`;
  };

  const lowerLineMaterialNode = (matNode) => {
    const opt = matNode.arguments?.[0];
    const fields = [];
    const col = getObjProp(ts, opt, 'color', sourceFile);
    const lw = getObjProp(ts, opt, 'linewidth', sourceFile);
    const op = getObjProp(ts, opt, 'opacity', sourceFile);
    if (col) fields.push(`color: ${lowerColorExpression(col, ctx, bindings, localTypes)}`);
    if (lw) fields.push(`width: ${lw.getText(sourceFile)}`);
    if (op) fields.push(`opacity: ${op.getText(sourceFile)}`);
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
        const rep = `/* dynamic texture update: call ${tName}.syncToViewer(viewer, targetId) or ${tName}.upload(device) */ void ${tName};`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:dynamicTextureNeedsUpdate')) {
          stats.mediaTexturesLowered++;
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

      // `scene.add(spriteVar)` / `scene.add(pointsVar)` / `scene.add(lineVar)`
      if (method === 'add' && args.length === 1 && ts.isIdentifier(args[0])) {
        const argName = args[0].text;
        const recvText = recv.getText(sourceFile);
        if (spriteVars.has(argName)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${recvText}.add('${argName}', ${argName}.mesh, ${argName}.material)`, 'ecosystem:scene.add(Sprite)')) {
            stats.primitivesLowered++;
            return;
          }
        } else if (troikaVars.has(argName)) {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `${recvText}.add('${argName}', ${argName}.mesh, ${argName}.material, { pos: ${argName}.pos })`, 'ecosystem:scene.add(troikaText)')) {
            stats.overlayTextLowered++;
            return;
          }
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

    // C. Constructors (`new ...(...)`)
    if (ts.isNewExpression(node)) {
      const threeCtor = resolveThreeCtorName(node.expression, ts, checker, bindings);
      const pmndrsCtor = eco.hasPostprocessing ? resolvePkgCtor(node.expression, ts, eco.postprocessing) : null;
      const troikaCtor = eco.hasTroika ? resolvePkgCtor(node.expression, ts, eco.troika) : null;
      const cannonCtor = eco.hasCannon ? resolvePkgCtor(node.expression, ts, eco.cannon.named, eco.cannon.namespaces) : null;
      const args = node.arguments ?? [];

      // 1. pmndrs `EffectComposer` & standalone effects
      if (pmndrsCtor === 'EffectComposer') {
        let comp = null;
        for (const c of pmndrsComposers.values()) if (c.newNode === node) comp = c;
        if (comp) {
          ctx.ecosystemPostFx = {
            ssao: comp.cfg.ssao,
            toneMapping: comp.cfg.toneMapping,
            environment: { ...comp.cfg.environment },
            postFx: { ...comp.cfg.postFx },
          };
        }
        const cfgObj = comp ? formatPostFxConfigObj(comp.cfg) : `{ toneMapping: 'agx', environment: {} }`;
        const rep = `Object.assign(${cfgObj}, { applyToViewer(v) { if (this.environment && v?.setEnvironment) v.setEnvironment(this.environment); } })`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:pmndrs-EffectComposer->nativePostFx')) {
          stats.postprocessingLowered++;
          return;
        }
      }
      if (pmndrsCtor && PMNDRS_EFFECT_CTORS.has(pmndrsCtor)) {
        const tmp = { ssao: null, toneMapping: null, environment: {}, postFx: {} };
        extractPostFxEffectOptions(ts, pmndrsCtor, node, sourceFile, tmp);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), formatPostFxConfigObj(tmp), `ecosystem:${pmndrsCtor}->nativePostFx`)) {
          stats.postprocessingLowered++;
          return;
        }
      }

      // 2. `CanvasTexture` / `VideoTexture`
      if (threeCtor === 'CanvasTexture') {
        addImport(ctx, '@gelatin/engine/compute', 'uploadTexture');
        const cExpr = args[0]?.getText(sourceFile) ?? 'canvas';
        const rep = `{ source: ${cExpr}, width: ${cExpr}.width, height: ${cExpr}.height, format: 'rgba8unorm-srgb', syncToViewer: (viewer, id, slot = 'baseColorTexture') => viewer.setTexture(id, slot, ${cExpr}), upload: (device) => uploadTexture(device, { width: ${cExpr}.width, height: ${cExpr}.height, data: ${cExpr}.getContext('2d').getImageData(0, 0, ${cExpr}.width, ${cExpr}.height).data, format: 'rgba8unorm-srgb' }) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:CanvasTexture->native')) {
          stats.mediaTexturesLowered++;
          return;
        }
      }
      if (threeCtor === 'VideoTexture') {
        addImport(ctx, '@gelatin/engine/compute', 'uploadTexture');
        const vExpr = args[0]?.getText(sourceFile) ?? 'video';
        const rep = `{ source: ${vExpr}, width: ${vExpr}.videoWidth || 1, height: ${vExpr}.videoHeight || 1, format: 'rgba8unorm-srgb', syncToViewer: (viewer, id, slot = 'baseColorTexture') => { if (${vExpr}.readyState >= 2) viewer.setTexture(id, slot, ${vExpr}); }, upload: (device, rgba) => uploadTexture(device, { width: ${vExpr}.videoWidth || 1, height: ${vExpr}.videoHeight || 1, data: rgba, format: 'rgba8unorm-srgb' }) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:VideoTexture->native')) {
          stats.mediaTexturesLowered++;
          return;
        }
      }

      // 3. `PointsMaterial` / `Points`
      if (threeCtor === 'PointsMaterial') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowerPointsMaterialNode(node), 'ecosystem:PointsMaterial->particleOpts')) {
          stats.primitivesLowered++;
          return;
        }
      }
      if (threeCtor === 'Points') {
        addImport(ctx, '@gelatin/engine/fx', 'createParticleSystem');
        const gText = lowerInlineGeomArg(args[0], 'null');
        const mText = args[1] && ts.isNewExpression(args[1]) && resolveThreeCtorName(args[1].expression, ts, checker, bindings) === 'PointsMaterial'
          ? lowerPointsMaterialNode(args[1])
          : (args[1]?.getText(sourceFile) ?? '{}');
        const rep = `{ kind: 'particles', geometry: ${gText}, options: ${mText}, attach: (viewer, id = 'particles') => createParticleSystem(viewer, { id, preset: 'dust', count: Math.max(1, ((${gText})?.positions?.length ?? 300) / 3), ...(${mText}) }) }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:Points->createParticleSystem')) {
          stats.primitivesLowered++;
          return;
        }
      }

      // 4. `SpriteMaterial` / `Sprite`
      if (threeCtor === 'SpriteMaterial') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), lowerSpriteMaterialNode(node), 'ecosystem:SpriteMaterial->billboardMat')) {
          stats.primitivesLowered++;
          return;
        }
      }
      if (threeCtor === 'Sprite') {
        addImport(ctx, '@gelatin/engine', 'plane');
        const mText = args[0] && ts.isNewExpression(args[0]) && resolveThreeCtorName(args[0].expression, ts, checker, bindings) === 'SpriteMaterial'
          ? lowerSpriteMaterialNode(args[0])
          : (args[0]?.getText(sourceFile) ?? `{ unlit: true, doubleSided: true, alphaMode: 'BLEND' }`);
        const rep = `{ mesh: plane(1, 1), material: ${mText}, billboard: true }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:Sprite->billboard')) {
          stats.primitivesLowered++;
          return;
        }
      }

      // 5. `LineGeometry` / `LineSegmentsGeometry` / `LineMaterial` / `Line2` / `LineSegments2` / `Line` / `LineSegments`
      if (threeCtor && LINE_GEOM_CTORS.has(threeCtor)) {
        let posExpr = '[]';
        for (const lg of lineGeomBuilders.values()) if (lg.newNode === node && lg.positionsExpr) posExpr = lg.positionsExpr;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), posExpr, `ecosystem:${threeCtor}->points`)) {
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
        const rep = `{ kind: 'lines', points: (${gText})?.positions ?? (${gText}), material: ${mText}, pairs: ${isPairs}, draw: (viewer, id = 'lines') => viewer.drawLines(id, (${gText})?.positions ?? (${gText}), { color: (${mText})?.color ?? '#ffffff', pairs: ${isPairs} }) }`;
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

      // 8. `troika-three-text` `new Text()`
      if (troikaCtor === 'Text') {
        addImport(ctx, '@gelatin/engine', 'plane');
        addImport(ctx, '@gelatin/engine', 'transformMesh');
        addImport(ctx, '@gelatin/engine', 'mat4');
        let tv = null;
        for (const t of troikaVars.values()) if (t.newNode === node) tv = t;
        const text = tv?.props.text ?? `''`;
        const fontSize = tv?.props.fontSize ?? '0.5';
        const color = tv?.props.color ?? `'#ffffff'`;
        const pos = tv?.props.pos ?? '[0, 0, 0]';
        let sdfMarker = '';
        if (tv?.hasAdvancedSdf) {
          const lc = sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile));
          const workId = makeSlugId('MIG-SDF-TEXT', relFile, lc.line + 1);
          const marker = formatBlockingMarker(workId);
          sdfMarker = `/* ${marker} */ `;
          if (Array.isArray(ctx.workItems)) {
            ctx.workItems.push(createWorkItem({
              id: workId,
              category: 'unclassified_tier3',
              files: [relFile],
              legacyConstructs: ['troika-three-text SDF outline/stroke/curveRadius'],
              targetGelatinApi: ['@gelatin/engine/geom#text3D', '@gelatin/engine/field#defineMaterial'],
              invariants: ['crisp_sdf_glyph_rendering'],
              blockingGate0Marker: marker,
              description: 'Upgrade procedural canvas text fallback to MSDF/text3D for advanced Troika SDF outline/stroke/curveRadius options.',
            }));
          }
        }
        const rep = `${sdfMarker}((_txt, _sz, _col) => { const _c = typeof document !== 'undefined' ? document.createElement('canvas') : null; if (_c) { _c.width = 512; _c.height = 128; const _ctx = _c.getContext('2d'); if (_ctx) { _ctx.fillStyle = _col; _ctx.font = 'bold 48px sans-serif'; _ctx.textAlign = 'center'; _ctx.textBaseline = 'middle'; _ctx.fillText(String(_txt), 256, 64); } } return { mesh: transformMesh(plane((_sz) * 4, _sz), mat4.fromTRS(null, [Math.PI / 2, 0, 0])), material: { unlit: true, alphaMode: 'BLEND', doubleSided: true, color: _col, baseColorTexture: _c }, pos: ${pos} }; })(${text}, ${fontSize}, ${color})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'ecosystem:troika-Text->canvasPlane')) {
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
