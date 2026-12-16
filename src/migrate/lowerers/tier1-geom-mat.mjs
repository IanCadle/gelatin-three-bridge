// @gelatin/three-bridge/migrate — Tier-1 Deterministic AST Lowerer: Geometry, Materials, Lights, HDRI, GLTF & Raycasting
// Shared contract: `lowerGeomMat(ctx)` where `ctx = { sourceFile, ts, checker, symbolTable, patches, imports, workItems, diagnostics, options }`.

import {
  addImport,
  emitPatch,
  emitRemoveLine,
  getThreeBindingInfo,
  resolveThreeCtorName,
  resolveExprThreeType,
  collectLocalThreeTypes,
  lowerColorExpression,
  lowerVec3Expression,
  formatHexColorLiteral,
} from './tier1-scene-math.mjs';

const THREE_TEXTURE_PROP_MAP = new Map([
  ['map', 'baseColorTexture'],
  ['normalMap', 'normalTexture'],
  ['roughnessMap', 'metallicRoughnessTexture'],
  ['metalnessMap', 'metallicRoughnessTexture'],
  ['aoMap', 'occlusionTexture'],
  ['emissiveMap', 'emissiveTexture'],
  ['transmissionMap', 'transmissionTexture'],
  ['thicknessMap', 'thicknessTexture'],
  ['clearcoatNormalMap', 'clearcoatNormalTexture'],
  ['sheenColorMap', 'sheenColorTexture'],
  ['sheenRoughnessMap', 'sheenRoughnessTexture'],
  ['iridescenceMap', 'iridescenceTexture'],
  ['iridescenceThicknessMap', 'iridescenceThicknessTexture'],
  ['anisotropyMap', 'anisotropyTexture'],
]);

const PBR_MATERIAL_CTORS = new Set([
  'MeshStandardMaterial',
  'MeshPhysicalMaterial',
  'MeshBasicMaterial',
  'MeshLambertMaterial',
  'MeshPhongMaterial',
  'ShadowMaterial',
  'LineBasicMaterial',
]);

const BUILTIN_GEOM_CTORS = new Set([
  'BoxGeometry',
  'SphereGeometry',
  'CylinderGeometry',
  'ConeGeometry',
  'PlaneGeometry',
  'TorusGeometry',
  'TubeGeometry',
  'LatheGeometry',
  'ExtrudeGeometry',
]);

const BUFFER_ATTR_FIELD_MAP = new Map([
  ['position', 'positions'],
  ['normal', 'normals'],
  ['uv', 'uvs'],
  ['uv1', 'uvs1'],
  ['uv2', 'uvs1'],
  ['color', 'colors'],
  ['tangent', 'tangents'],
  ['attr', 'attributes'],
]);

function isNumericPositiveLiteral(ts, node) {
  if (!node) return false;
  if (ts.isNumericLiteral(node)) return Number(node.text) > 0;
  return false;
}

/**
 * Pure, composable lowerer for built-in Three.js geometries -> tree-shakeable `@gelatin/engine` named imports.
 */
export function lowerGeometryExpression(node, ctx, bindings) {
  const { ts, checker, sourceFile } = ctx;
  if (!node || !ts.isNewExpression(node)) return null;
  const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
  if (!ctor || !BUILTIN_GEOM_CTORS.has(ctor)) return null;
  const args = node.arguments ?? [];
  const arg = (i, def) => (args[i] ? args[i].getText(sourceFile) : def);

  if (ctor === 'BoxGeometry') {
    addImport(ctx, '@gelatin/engine', 'bevelBox');
    return `bevelBox(${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '1')}, 0)`;
  }
  if (ctor === 'SphereGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    return `sphere(${arg(0, '1')}, ${arg(1, '32')}, ${arg(2, '16')})`;
  }
  if (ctor === 'CylinderGeometry') {
    addImport(ctx, '@gelatin/engine', 'cylinder');
    return `cylinder(${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '1')}, ${arg(3, '32')}, 0)`;
  }
  if (ctor === 'ConeGeometry') {
    addImport(ctx, '@gelatin/engine', 'cylinder');
    return `cylinder(0, ${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '32')}, 0)`;
  }
  if (ctor === 'PlaneGeometry') {
    addImport(ctx, '@gelatin/engine', 'plane');
    return `plane(${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '1')}, ${arg(3, '1')})`;
  }
  if (ctor === 'TorusGeometry') {
    // Three.js: (radius, tube, radialSegments, tubularSegments)
    // Gelatin:  torus(majorR, minorR, majorSegs, minorSegs)
    addImport(ctx, '@gelatin/engine', 'torus');
    return `torus(${arg(0, '1')}, ${arg(1, '0.4')}, ${arg(3, '48')}, ${arg(2, '12')})`;
  }
  if (ctor === 'TubeGeometry') {
    addImport(ctx, '@gelatin/engine', 'tubeSpline');
    const curve = arg(0, '[]');
    const tubularSegs = arg(1, '64');
    const radius = arg(2, '0.1');
    const radialSegs = arg(3, '8');
    const closed = arg(4, 'false');
    return `tubeSpline(typeof ${curve}?.getPoints === 'function' ? ${curve}.getPoints(${tubularSegs}) : ${curve}, ${radius}, { radialSegs: ${radialSegs}, closed: ${closed} })`;
  }
  if (ctor === 'LatheGeometry') {
    addImport(ctx, '@gelatin/engine', 'lathe');
    return `lathe(${arg(0, '[]')}, ${arg(1, '16')})`;
  }
  if (ctor === 'ExtrudeGeometry') {
    addImport(ctx, '@gelatin/engine', 'extrude2D');
    const shape = arg(0, '[]');
    const opts = args[1];
    let depth = '1';
    if (opts && ts.isObjectLiteralExpression(opts)) {
      for (const p of opts.properties) {
        if (ts.isPropertyAssignment(p) && ts.isIdentifier(p.name) && p.name.text === 'depth') {
          depth = p.initializer.getText(sourceFile);
        }
      }
    }
    return `extrude2D(typeof ${shape}?.getPoints === 'function' ? ${shape}.getPoints() : ${shape}, ${depth})`;
  }
  return null;
}

/**
 * Pure, composable lowerer for standard Three.js PBR/Basic/Shadow materials -> declarative Gelatin `MaterialInput`.
 */
export function lowerMaterialExpression(node, ctx, bindings, localTypes = null) {
  const { ts, checker, sourceFile } = ctx;
  if (!node || !ts.isNewExpression(node)) return null;
  const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
  if (!ctor || !PBR_MATERIAL_CTORS.has(ctor)) return null;

  const props = [];
  const seenKeys = new Set();
  const pushProp = (k, v) => {
    if (seenKeys.has(k)) return;
    seenKeys.add(k);
    props.push(`${k}: ${v}`);
  };

  let hasAlphaTest = false;
  let hasTransmission = false;
  let isTransparent = false;

  const arg0 = node.arguments?.[0];
  if (arg0 && ts.isObjectLiteralExpression(arg0)) {
    for (const p of arg0.properties) {
      if (ts.isSpreadAssignment(p)) {
        props.push(`...${p.expression.getText(sourceFile)}`);
        continue;
      }
      if (!ts.isPropertyAssignment(p) && !ts.isShorthandPropertyAssignment(p)) continue;
      const key = ts.isIdentifier(p.name) || ts.isStringLiteral(p.name) ? p.name.text : null;
      if (!key) continue;
      const valNode = ts.isPropertyAssignment(p) ? p.initializer : p.name;
      const valText = valNode.getText(sourceFile);

      if (key === 'color' || key === 'emissive' || key === 'sheenColor' || key === 'specularColor') {
        pushProp(key, lowerColorExpression(valNode, ctx, bindings, localTypes));
      } else if (key === 'metalness') {
        pushProp('metallic', valText);
      } else if (key === 'side') {
        if (/\bDoubleSide\b/.test(valText)) pushProp('doubleSided', 'true');
      } else if (key === 'alphaTest') {
        if (isNumericPositiveLiteral(ts, valNode) || !ts.isNumericLiteral(valNode)) {
          hasAlphaTest = true;
          pushProp('layer', `'cutout'`);
          pushProp('alphaCutoff', valText);
        }
      } else if (key === 'transmission') {
        if (isNumericPositiveLiteral(ts, valNode) || !ts.isNumericLiteral(valNode)) {
          hasTransmission = true;
        }
        pushProp('transmission', valText);
      } else if (key === 'transparent') {
        if (valText === 'true') isTransparent = true;
      } else if (key === 'iridescenceIOR') {
        pushProp('iridescenceIor', valText);
      } else if (key === 'normalScale') {
        pushProp('normalStrength', valText);
      } else if (key === 'aoMapIntensity') {
        pushProp('aoStrength', valText);
      } else if (THREE_TEXTURE_PROP_MAP.has(key)) {
        pushProp(THREE_TEXTURE_PROP_MAP.get(key), valText);
      } else if (
        key === 'name' || key === 'id' || key === 'roughness' || key === 'opacity' ||
        key === 'clearcoat' || key === 'clearcoatRoughness' || key === 'ior' ||
        key === 'thickness' || key === 'dispersion' || key === 'emissiveIntensity' ||
        key === 'sheenRoughness' || key === 'iridescence' || key === 'iridescenceThicknessRange' ||
        key === 'specularFactor' || key === 'anisotropy'
      ) {
        pushProp(key, valText);
      }
    }
  }

  if (ctor === 'ShadowMaterial') {
    pushProp('shadowCatcher', 'true');
  } else if (ctor === 'MeshBasicMaterial' || ctor === 'LineBasicMaterial') {
    pushProp('unlit', 'true');
  } else if (ctor === 'MeshLambertMaterial') {
    pushProp('roughness', '0.9');
    pushProp('metallic', '0');
  }

  if (hasTransmission && !seenKeys.has('layer')) {
    pushProp('layer', `'glass'`);
  } else if (isTransparent && !hasAlphaTest && !hasTransmission && ctor !== 'ShadowMaterial' && !seenKeys.has('layer')) {
    pushProp('alphaMode', `'BLEND'`);
  }

  return `{ ${props.join(', ')} }`;
}

function unwrapBufferAttrArg(ts, sourceFile, checker, bindings, argNode) {
  if (!argNode) return null;
  if (ts.isNewExpression(argNode)) {
    const ctor = resolveThreeCtorName(argNode.expression, ts, checker, bindings);
    if (ctor && (ctor === 'BufferAttribute' || ctor === 'Float32BufferAttribute' || ctor === 'Uint32BufferAttribute' || ctor === 'Uint16BufferAttribute')) {
      return argNode.arguments?.[0]?.getText(sourceFile) ?? argNode.getText(sourceFile);
    }
  }
  return argNode.getText(sourceFile);
}

/**
 * Tier-1 Geometry, Material, Light, HDRI, GLTF/Animation & Raycaster AST Lowerer.
 */
export function lowerGeomMat(ctx) {
  const { sourceFile, ts, checker } = ctx;
  const bindings = getThreeBindingInfo(sourceFile, ts);
  const localTypes = collectLocalThreeTypes(sourceFile, ts, checker, bindings);
  const stats = {
    geometriesLowered: 0,
    bufferGeomsCollapsed: 0,
    materialsLowered: 0,
    lightsLowered: 0,
    hdriLowered: 0,
    gltfLowered: 0,
    raycastersLowered: 0,
    meshesLowered: 0,
  };

  // Pre-pass 1: Collect `const g = new THREE.BufferGeometry()` + `g.setAttribute(...)` / `g.setIndex(...)`
  // statements in the same lexical block so they collapse cleanly into `raw({ positions, normals, uvs, indices })`!
  const bufGeomBuilders = new Map(); // varName -> { newNode, fields: Map, removeStmts: [] }
  const lightVarNodes = new Map();   // varName -> { ctor, newNode, posExpr, isEnvLight, removeStmts: [] }
  const meshVarNodes = new Map();    // varName -> { newNode, posExpr, rotExpr, scaleExpr, removeStmts: [] }
  const raycasterInfo = new Map();   // varName -> { mode: 'screen'|'world', argsText, setStmt }
  const gltfLoaderVars = new Set();
  const rgbeLoaderVars = new Set();
  const pmremVars = new Set();
  const dracoBoilerplateStmts = new Set();

  const preScan = (node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer && ts.isNewExpression(node.initializer)) {
      const ctor = resolveThreeCtorName(node.initializer.expression, ts, checker, bindings);
      const vName = node.name.text;
      if (ctor === 'BufferGeometry') {
        bufGeomBuilders.set(vName, { newNode: node.initializer, fields: new Map(), removeStmts: [] });
      } else if (ctor === 'Mesh') {
        meshVarNodes.set(vName, { newNode: node.initializer, posExpr: null, rotExpr: null, scaleExpr: null, removeStmts: [] });
      } else if (ctor === 'DirectionalLight' || ctor === 'HemisphereLight' || ctor === 'AmbientLight' || ctor === 'PointLight' || ctor === 'SpotLight' || ctor === 'RectAreaLight') {
        const isEnvLight = ctor === 'DirectionalLight' || ctor === 'HemisphereLight' || ctor === 'AmbientLight';
        lightVarNodes.set(vName, { ctor, newNode: node.initializer, posExpr: null, isEnvLight, removeStmts: [] });
      } else if (ctor === 'GLTFLoader') {
        gltfLoaderVars.add(vName);
      } else if (ctor === 'RGBELoader' || ctor === 'EXRLoader') {
        rgbeLoaderVars.add(vName);
      } else if (ctor === 'PMREMGenerator') {
        pmremVars.add(vName);
        if (ts.isVariableStatement(node.parent?.parent)) dracoBoilerplateStmts.add(node.parent.parent);
      } else if (ctor === 'DRACOLoader') {
        if (ts.isVariableStatement(node.parent?.parent)) dracoBoilerplateStmts.add(node.parent.parent);
      } else if (ctor === 'Raycaster') {
        raycasterInfo.set(vName, { declStmt: ts.isVariableStatement(node.parent?.parent) ? node.parent.parent : null, mode: null, args: [], setStmt: null });
      }
    }

    if (ts.isExpressionStatement(node) && ts.isCallExpression(node.expression) && ts.isPropertyAccessExpression(node.expression.expression)) {
      const recv = node.expression.expression.expression;
      const method = node.expression.expression.name.text;
      const args = node.expression.arguments ?? [];

      // BufferGeometry.setAttribute / setIndex / computeVertexNormals
      if (ts.isIdentifier(recv) && bufGeomBuilders.has(recv.text)) {
        const b = bufGeomBuilders.get(recv.text);
        if (method === 'setAttribute' && args.length >= 2 && ts.isStringLiteral(args[0])) {
          const field = BUFFER_ATTR_FIELD_MAP.get(args[0].text);
          if (field) {
            b.fields.set(field, unwrapBufferAttrArg(ts, sourceFile, checker, bindings, args[1]));
            b.removeStmts.push(node);
          }
        } else if (method === 'setIndex' && args.length >= 1) {
          b.fields.set('indices', unwrapBufferAttrArg(ts, sourceFile, checker, bindings, args[0]));
          b.removeStmts.push(node);
        } else if (method === 'computeVertexNormals' || method === 'computeBoundingSphere' || method === 'computeBoundingBox') {
          b.removeStmts.push(node);
        }
      }

      // Light position (`light.position.set(x, y, z)`)
      if (ts.isPropertyAccessExpression(recv) && recv.name.text === 'position' && ts.isIdentifier(recv.expression) && lightVarNodes.has(recv.expression.text) && method === 'set' && args.length >= 3) {
        const info = lightVarNodes.get(recv.expression.text);
        info.posExpr = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        info.removeStmts.push(node);
      }

      // Mesh transform (`mesh.position.set`, `mesh.rotation.set`, `mesh.scale.set`)
      if (ts.isPropertyAccessExpression(recv) && ts.isIdentifier(recv.expression) && meshVarNodes.has(recv.expression.text) && method === 'set' && args.length >= 3) {
        const info = meshVarNodes.get(recv.expression.text);
        const triple = `[${args[0].getText(sourceFile)}, ${args[1].getText(sourceFile)}, ${args[2].getText(sourceFile)}]`;
        if (recv.name.text === 'position') { info.posExpr = triple; info.removeStmts.push(node); }
        else if (recv.name.text === 'rotation') { info.rotExpr = triple; info.removeStmts.push(node); }
        else if (recv.name.text === 'scale') { info.scaleExpr = triple; info.removeStmts.push(node); }
      }

      // DRACOLoader / GLTFLoader boilerplate (`draco.setDecoderPath(...)`, `loader.setDRACOLoader(...)`, `loader.setMeshoptDecoder(...)`)
      if (method === 'setDecoderPath' || method === 'setDRACOLoader' || method === 'setMeshoptDecoder' || method === 'setKTX2Loader') {
        dracoBoilerplateStmts.add(node);
      }
      if (ts.isIdentifier(recv) && pmremVars.has(recv.text) && (method === 'compileEquirectangularShader' || method === 'dispose')) {
        dracoBoilerplateStmts.add(node);
      }

      // Raycaster setup (`raycaster.setFromCamera(ndc, camera)` or `raycaster.set(origin, dir)`)
      if (ts.isIdentifier(recv) && raycasterInfo.has(recv.text)) {
        const rc = raycasterInfo.get(recv.text);
        if (method === 'setFromCamera' && args.length >= 2) {
          rc.mode = 'screen';
          rc.args = args.map((a) => a.getText(sourceFile));
          rc.setStmt = node;
        } else if (method === 'set' && args.length >= 2) {
          rc.mode = 'world';
          rc.args = [
            lowerVec3Expression(args[0], ctx, bindings, localTypes),
            lowerVec3Expression(args[1], ctx, bindings, localTypes),
          ];
          rc.setStmt = node;
        }
      }
    }

    ts.forEachChild(node, preScan);
  };
  preScan(sourceFile);

  const removeStmtSet = new Set(dracoBoilerplateStmts);
  for (const b of bufGeomBuilders.values()) {
    if (b.fields.size > 0) for (const s of b.removeStmts) removeStmtSet.add(s);
  }
  for (const l of lightVarNodes.values()) {
    for (const s of l.removeStmts) removeStmtSet.add(s);
  }
  for (const m of meshVarNodes.values()) {
    for (const s of m.removeStmts) removeStmtSet.add(s);
  }
  for (const rc of raycasterInfo.values()) {
    if (rc.mode) {
      if (rc.declStmt) removeStmtSet.add(rc.declStmt);
      if (rc.setStmt) removeStmtSet.add(rc.setStmt);
    }
  }

  const visit = (node) => {
    if (removeStmtSet.has(node)) {
      emitRemoveLine(ctx, node.getStart(sourceFile), node.getEnd(), 'remove-collapsed-setup');
      return;
    }

    // 1. Loader, Scene.add & Raycaster method calls
    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)) {
      const recv = node.expression.expression;
      const method = node.expression.name.text;
      const args = node.arguments ?? [];
      const recvName = ts.isIdentifier(recv) ? recv.text : null;
      const recvType = resolveExprThreeType(recv, ts, checker, bindings, localTypes);

      // `scene.add(meshVar)` -> `scene.add('meshVar', meshVar.mesh, meshVar.material, transform?)`
      // `scene.add(pointLightVar)` -> `scene.addLight(pointLightVar)`
      // `scene.add(sunVar)` -> `Object.assign(scene.environment, sunVar)`
      if (method === 'add' && args.length === 1 && ts.isIdentifier(args[0]) && (recvType === 'Scene' || localTypes.get(recvName) === 'Scene')) {
        const argName = args[0].text;
        const sceneExpr = recv.getText(sourceFile);
        if (meshVarNodes.has(argName)) {
          const m = meshVarNodes.get(argName);
          const xformParts = [];
          if (m.posExpr) xformParts.push(`pos: ${m.posExpr}`);
          if (m.rotExpr) xformParts.push(`rot: ${m.rotExpr}`);
          if (m.scaleExpr) xformParts.push(`scale: ${m.scaleExpr}`);
          const xformArg = xformParts.length ? `, { ${xformParts.join(', ')} }` : '';
          const rep = `${sceneExpr}.add('${argName}', ${argName}.mesh, ${argName}.material${xformArg})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `scene.add:${argName}`)) return;
        } else if (lightVarNodes.has(argName)) {
          const l = lightVarNodes.get(argName);
          const rep = l.isEnvLight
            ? `Object.assign(${sceneExpr}.environment, ${argName})`
            : `${sceneExpr}.addLight(${argName})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `scene.addLight:${argName}`)) return;
        }
      }

      // `gltfLoader.loadAsync(url)` -> `loadGLB(url)`
      if ((recvType === 'GLTFLoader' || (recvName && gltfLoaderVars.has(recvName))) && (method === 'loadAsync' || method === 'load') && args.length >= 1) {
        addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
        const rep = `loadGLB(${args[0].getText(sourceFile)})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'GLTFLoader->loadGLB')) {
          stats.gltfLowered++;
          return;
        }
      }

      // `rgbeLoader.loadAsync(url)` / `pmrem.fromEquirectangular(tex)` -> `viewer.setHDRI(url)`
      if ((recvType === 'RGBELoader' || recvType === 'EXRLoader' || (recvName && rgbeLoaderVars.has(recvName))) && (method === 'loadAsync' || method === 'load') && args.length >= 1) {
        const rep = `viewer.setHDRI(${args[0].getText(sourceFile)})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'RGBELoader->viewer.setHDRI')) {
          stats.hdriLowered++;
          return;
        }
      }
      if ((recvType === 'PMREMGenerator' || (recvName && pmremVars.has(recvName))) && method === 'fromEquirectangular' && args.length >= 1) {
        const rep = `await viewer.setHDRI(${args[0].getText(sourceFile)})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'PMREM->viewer.setHDRI')) {
          stats.hdriLowered++;
          return;
        }
      }

      // `raycaster.intersectObjects(targets)` / `raycaster.intersectObject(mesh)`
      if ((recvType === 'Raycaster' || (recvName && raycasterInfo.has(recvName))) && (method === 'intersectObjects' || method === 'intersectObject') && args.length >= 1) {
        const rc = recvName ? raycasterInfo.get(recvName) : null;
        if (rc?.mode === 'world') {
          addImport(ctx, '@gelatin/engine/sim', 'buildTrimeshBVH');
          addImport(ctx, '@gelatin/engine/sim', 'raycast');
          const target = args[0].getText(sourceFile);
          const rep = `raycast(buildTrimeshBVH(${target}), ${rc.args[0]}, ${rc.args[1]})`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Raycaster->bvh.raycast')) {
            stats.raycastersLowered++;
            return;
          }
        } else {
          const ndcExpr = rc?.args?.[0] ?? 'pointer';
          const rep = `await viewer.pickAt(${ndcExpr}.x ?? ${ndcExpr}[0], ${ndcExpr}.y ?? ${ndcExpr}[1], { space: 'css' })`;
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Raycaster->viewer.pickAt')) {
            stats.raycastersLowered++;
            return;
          }
        }
      }
    }

    // 2. Constructors
    if (ts.isNewExpression(node)) {
      const ctor = resolveThreeCtorName(node.expression, ts, checker, bindings);
      const args = node.arguments ?? [];

      // Built-in Geometries
      if (ctor && BUILTIN_GEOM_CTORS.has(ctor)) {
        const rep = lowerGeometryExpression(node, ctx, bindings);
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `geom:${ctor}`)) {
          stats.geometriesLowered++;
          return;
        }
      }

      // BufferGeometry -> raw({ positions, normals, uvs, indices })
      if (ctor === 'BufferGeometry') {
        let matched = null;
        for (const b of bufGeomBuilders.values()) {
          if (b.newNode === node) { matched = b; break; }
        }
        addImport(ctx, '@gelatin/engine', 'raw');
        if (matched && matched.fields.size > 0) {
          const entries = [...matched.fields.entries()].map(([k, v]) => `${k}: ${v}`).join(', ');
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `raw({ ${entries} })`, 'BufferGeometry->raw')) {
            stats.bufferGeomsCollapsed++;
            return;
          }
        } else {
          if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), 'raw({ positions: new Float32Array(0) })', 'BufferGeometry->rawEmpty')) {
            stats.bufferGeomsCollapsed++;
            return;
          }
        }
      }

      // Standalone BufferAttribute -> raw typed array
      if (ctor === 'BufferAttribute' || ctor === 'Float32BufferAttribute' || ctor === 'Uint32BufferAttribute' || ctor === 'Uint16BufferAttribute') {
        const arr = args[0]?.getText(sourceFile) ?? 'new Float32Array(0)';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), arr, 'BufferAttribute->TypedArray')) {
          return;
        }
      }

      // Materials -> MaterialInput
      if (ctor && PBR_MATERIAL_CTORS.has(ctor)) {
        const rep = lowerMaterialExpression(node, ctx, bindings, localTypes);
        if (rep && emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `material:${ctor}`)) {
          stats.materialsLowered++;
          return;
        }
      }

      // Mesh(geom, mat) -> declarative scene entry `{ mesh, material }`
      if (ctor === 'Mesh') {
        const gNode = args[0];
        const mNode = args[1];
        const gText = gNode ? (lowerGeometryExpression(gNode, ctx, bindings) ?? gNode.getText(sourceFile)) : 'null';
        const mText = mNode ? (lowerMaterialExpression(mNode, ctx, bindings, localTypes) ?? mNode.getText(sourceFile)) : '{}';
        const rep = `{ mesh: ${gText}, material: ${mText} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'Mesh->entry')) {
          stats.meshesLowered++;
          return;
        }
      }

      if (ctor === 'Group') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ children: [], pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] }', 'Group->node')) {
          stats.meshesLowered++;
          return;
        }
      }

      // Lights -> Environment or Clustered Forward+ LightDesc
      if (ctor === 'DirectionalLight') {
        const color = args[0] ? lowerColorExpression(args[0], ctx, bindings, localTypes) : `'#ffffff'`;
        const intensity = args[1]?.getText(sourceFile) ?? '3';
        let posExpr = null;
        for (const l of lightVarNodes.values()) if (l.newNode === node) posExpr = l.posExpr;
        const dirPart = posExpr ? `, sunDir: ${posExpr}` : '';
        const rep = `{ sunColor: ${color}, sunIntensity: ${intensity}${dirPart} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'DirectionalLight->env')) {
          stats.lightsLowered++;
          return;
        }
      }
      if (ctor === 'HemisphereLight') {
        const sky = args[0] ? lowerColorExpression(args[0], ctx, bindings, localTypes) : `'#9ec8ff'`;
        const ground = args[1] ? lowerColorExpression(args[1], ctx, bindings, localTypes) : `'#3a342c'`;
        const intensity = args[2]?.getText(sourceFile) ?? '0.5';
        const rep = `{ skyHorizon: ${sky}, groundAlbedo: ${ground}, ambientIntensity: ${intensity} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'HemisphereLight->env')) {
          stats.lightsLowered++;
          return;
        }
      }
      if (ctor === 'AmbientLight') {
        const intensity = args[1]?.getText(sourceFile) ?? '0.35';
        const rep = `{ ambientIntensity: ${intensity} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'AmbientLight->env')) {
          stats.lightsLowered++;
          return;
        }
      }
      if (ctor === 'PointLight' || ctor === 'SpotLight' || ctor === 'RectAreaLight') {
        const color = args[0] ? lowerColorExpression(args[0], ctx, bindings, localTypes) : `'#ffffff'`;
        const intensity = args[1]?.getText(sourceFile) ?? '1';
        let posExpr = '[0, 2, 0]';
        for (const l of lightVarNodes.values()) if (l.newNode === node && l.posExpr) posExpr = l.posExpr;
        const fields = [
          `type: '${ctor === 'PointLight' ? 'point' : ctor === 'SpotLight' ? 'spot' : 'rect'}'`,
          `color: ${color}`,
          `intensity: ${intensity}`,
          `pos: ${posExpr}`,
        ];
        if (ctor === 'PointLight' || ctor === 'SpotLight') {
          if (args[2]) fields.push(`range: ${args[2].getText(sourceFile)}`);
        }
        if (ctor === 'SpotLight' && args[3]) {
          fields.push(`outerCone: ${args[3].getText(sourceFile)}`);
        }
        if (ctor === 'RectAreaLight') {
          if (args[2]) fields.push(`width: ${args[2].getText(sourceFile)}`);
          if (args[3]) fields.push(`height: ${args[3].getText(sourceFile)}`);
        }
        const rep = `{ ${fields.join(', ')} }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, `${ctor}->LightDesc`)) {
          stats.lightsLowered++;
          return;
        }
      }

      // AnimationMixer -> createAnimationMixer
      if (ctor === 'AnimationMixer') {
        addImport(ctx, '@gelatin/engine/anim', 'createAnimationMixer');
        const root = args[0]?.getText(sourceFile) ?? 'asset';
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `createAnimationMixer(${root})`, 'AnimationMixer->createAnimationMixer')) {
          stats.gltfLowered++;
          return;
        }
      }

      // GLTFLoader / RGBELoader lightweight placeholder removal when assigned
      if (ctor === 'GLTFLoader') {
        addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ loadAsync: loadGLB }', 'GLTFLoader->loadGLB')) {
          stats.gltfLowered++;
          return;
        }
      }
      if (ctor === 'RGBELoader' || ctor === 'EXRLoader') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ loadAsync: (url) => viewer.setHDRI(url) }', `${ctor}->setHDRI`)) {
          stats.hdriLowered++;
          return;
        }
      }
      if (ctor === 'Raycaster') {
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), '{ pick: (x, y) => viewer.pickAt(x, y, { space: \'css\' }) }', 'Raycaster->pickAt')) {
          stats.raycastersLowered++;
          return;
        }
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sourceFile);
  return stats;
}
