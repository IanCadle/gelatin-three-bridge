// @gelatin/three-bridge/migrate — Tier-1 React Three Fiber & Drei JSX/TSX Lowerer
// Lowers `@react-three/fiber`, `@react-three/drei`, and `@react-three/postprocessing` JSX/hooks
// directly into idiomatic `@gelatin/engine/react` (`createGelatinReact(React)` -> `<GelatinCanvas>`),
// `@gelatin/engine` geometries/materials/scenes, `@gelatin/engine/gltf`, and `@gelatin/engine/fx`.
// Zero runtime dependency on `three`, `@react-three/*`, or `@gelatin/three-bridge`.

import {
  addImport,
  emitPatch,
  emitInsert,
  emitRemoveLine,
  getThreeBindingInfo,
  lowerColorExpression,
  lowerEulerToQuatExpression,
} from './tier1-scene-math.mjs';
import { PatchSet } from '../codegen/patch-emitter.mjs';
import { createWorkItem, formatBlockingMarker } from '../ir/schema.mjs';

const R3F_MODULES = new Set(['@react-three/fiber']);
const DREI_MODULES = new Set(['@react-three/drei']);
const R3F_POSTFX_MODULES = new Set(['@react-three/postprocessing']);
const R3F_RAPIER_MODULES = new Set(['@react-three/rapier']);

const R3F_GEOM_TAGS = new Set([
  'boxGeometry',
  'sphereGeometry',
  'planeGeometry',
  'cylinderGeometry',
  'coneGeometry',
  'torusGeometry',
  'octahedronGeometry',
  'dodecahedronGeometry',
  'icosahedronGeometry',
]);

const R3F_MAT_TAGS = new Set([
  'meshStandardMaterial',
  'meshPhysicalMaterial',
  'meshBasicMaterial',
  'meshLambertMaterial',
  'meshPhongMaterial',
  'shadowMaterial',
]);

const R3F_LIGHT_TAGS = new Set([
  'ambientLight',
  'directionalLight',
  'pointLight',
  'spotLight',
  'hemisphereLight',
  'rectAreaLight',
]);

const R3F_INTRINSIC_TAGS = new Set([
  'mesh',
  'skinnedMesh',
  'group',
  'instancedMesh',
  'primitive',
  'color',
  'fog',
  'fogExp2',
  ...R3F_GEOM_TAGS,
  ...R3F_MAT_TAGS,
  ...R3F_LIGHT_TAGS,
]);

const DREI_PRESET_MAP = new Map([
  ['studio', 'studio'],
  ['city', 'studio'],
  ['lobby', 'studio'],
  ['apartment', 'studio'],
  ['warehouse', 'studio'],
  ['sunset', 'sunset'],
  ['dawn', 'dawn'],
  ['night', 'night'],
  ['park', 'outdoor'],
  ['forest', 'outdoor'],
  ['overcast', 'overcast'],
  ['alpine', 'alpine'],
  ['dusk', 'dusk'],
  ['coastal', 'coastal'],
]);

const TEXTURE_PROP_MAP = new Map([
  ['map', 'baseColorTexture'],
  ['normalMap', 'normalTexture'],
  ['roughnessMap', 'metallicRoughnessTexture'],
  ['metalnessMap', 'metallicRoughnessTexture'],
  ['aoMap', 'occlusionTexture'],
  ['lightMap', 'lightmapTexture'],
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

function getTagNameText(ts, tagName, sf) {
  if (!tagName) return '';
  if (ts.isIdentifier(tagName)) return tagName.text;
  return tagName.getText(sf);
}

function getJsxOpening(ts, node) {
  if (ts.isJsxSelfClosingElement(node)) return node;
  if (ts.isJsxElement(node)) return node.openingElement;
  return null;
}

function getJsxChildren(ts, node) {
  if (ts.isJsxElement(node)) return node.children ?? [];
  return [];
}

function getJsxAttrsMap(ts, opening, sf) {
  const attrs = new Map();
  const spreads = [];
  if (!opening?.attributes?.properties) return { attrs, spreads };
  for (const prop of opening.attributes.properties) {
    if (ts.isJsxSpreadAttribute(prop)) {
      spreads.push(prop.expression.getText(sf));
      continue;
    }
    if (!ts.isJsxAttribute(prop)) continue;
    const name = ts.isIdentifier(prop.name) ? prop.name.text : prop.name.getText(sf);
    if (!prop.initializer) {
      attrs.set(name, { kind: 'bool', exprNode: null, rawText: 'true' });
    } else if (ts.isStringLiteral(prop.initializer)) {
      attrs.set(name, { kind: 'string', exprNode: prop.initializer, rawText: JSON.stringify(prop.initializer.text), stringValue: prop.initializer.text });
    } else if (ts.isJsxExpression(prop.initializer) && prop.initializer.expression) {
      const expr = prop.initializer.expression;
      const strVal = ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr) ? expr.text : undefined;
      attrs.set(name, { kind: 'expr', exprNode: expr, rawText: expr.getText(sf), stringValue: strVal });
    }
  }
  return { attrs, spreads };
}

function extractArrayElements(ts, exprNode, sf) {
  if (!exprNode) return null;
  if (ts.isParenthesizedExpression(exprNode)) return extractArrayElements(ts, exprNode.expression, sf);
  if (ts.isArrayLiteralExpression(exprNode)) {
    return exprNode.elements.map((el) => el.getText(sf));
  }
  return null;
}

function extractObjectPropText(ts, objNode, keyName, sf) {
  if (!objNode || !ts.isObjectLiteralExpression(objNode)) return null;
  for (const p of objNode.properties) {
    if (!ts.isPropertyAssignment(p) && !ts.isShorthandPropertyAssignment(p)) continue;
    const k = ts.isIdentifier(p.name) || ts.isStringLiteral(p.name) ? p.name.text : null;
    if (k === keyName) {
      return ts.isPropertyAssignment(p) ? p.initializer.getText(sf) : p.name.text;
    }
  }
  return null;
}

function extractJsxTextContent(ts, children, sf) {
  const parts = [];
  for (const ch of children) {
    if (ts.isJsxText(ch)) {
      const trimmed = ch.text.replace(/\s+/g, ' ').trim();
      if (trimmed) parts.push(JSON.stringify(trimmed));
    } else if (ts.isJsxExpression(ch) && ch.expression) {
      parts.push(`String(${ch.expression.getText(sf)})`);
    }
  }
  if (parts.length === 0) return `''`;
  if (parts.length === 1) return parts[0];
  return `[${parts.join(', ')}].join(' ')`;
}

function lowerAttrColor(attr, ctx, threeBindings) {
  if (!attr) return `'#ffffff'`;
  if (attr.kind === 'string' && attr.stringValue !== undefined) {
    return JSON.stringify(attr.stringValue);
  }
  if (attr.exprNode) {
    return lowerColorExpression(attr.exprNode, ctx, threeBindings);
  }
  return attr.rawText;
}

function lowerVec3Attr(ts, attr, sf) {
  if (!attr) return null;
  const elems = extractArrayElements(ts, attr.exprNode, sf);
  if (elems && elems.length >= 3) {
    return `[${elems[0]}, ${elems[1]}, ${elems[2]}]`;
  }
  if (attr.exprNode && ts.isNumericLiteral(attr.exprNode)) {
    const v = attr.exprNode.text;
    return `[${v}, ${v}, ${v}]`;
  }
  return attr.rawText;
}

function lowerRotationAttr(ts, attr, sf, ctx) {
  if (!attr) return null;
  const elems = extractArrayElements(ts, attr.exprNode, sf);
  if (elems && elems.length >= 3) {
    const active = elems.slice(0, 3).filter((e) => e.trim() !== '0');
    if (active.length > 1) {
      return { key: 'quat', expr: lowerEulerToQuatExpression(elems[0], elems[1], elems[2], 'XYZ', ctx) };
    }
    return { key: 'rot', expr: `[${elems[0]}, ${elems[1]}, ${elems[2]}]` };
  }
  return { key: 'rot', expr: attr.rawText };
}

function lowerR3fGeometryTag(ts, tag, attrs, sf, ctx) {
  const argsAttr = attrs.get('args');
  const args = extractArrayElements(ts, argsAttr?.exprNode, sf) ?? [];
  const arg = (i, def) => (args[i] !== undefined ? args[i] : def);

  if (tag === 'boxGeometry') {
    addImport(ctx, '@gelatin/engine', 'bevelBox');
    return `bevelBox(${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '1')}, 0)`;
  }
  if (tag === 'sphereGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    return `sphere(${arg(0, '1')}, ${arg(1, '32')}, ${arg(2, '16')})`;
  }
  if (tag === 'cylinderGeometry') {
    addImport(ctx, '@gelatin/engine', 'cylinder');
    return `cylinder(${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '1')}, ${arg(3, '32')}, 0)`;
  }
  if (tag === 'coneGeometry') {
    addImport(ctx, '@gelatin/engine', 'cylinder');
    return `cylinder(0, ${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '32')}, 0)`;
  }
  if (tag === 'planeGeometry') {
    addImport(ctx, '@gelatin/engine', 'plane');
    addImport(ctx, '@gelatin/engine', 'transformMesh');
    addImport(ctx, '@gelatin/engine', 'mat4');
    return `transformMesh(plane(${arg(0, '1')}, ${arg(1, '1')}, ${arg(2, '1')}, ${arg(3, '1')}), mat4.fromTRS(null, [Math.PI / 2, 0, 0]))`;
  }
  if (tag === 'torusGeometry') {
    addImport(ctx, '@gelatin/engine', 'torus');
    addImport(ctx, '@gelatin/engine', 'transformMesh');
    addImport(ctx, '@gelatin/engine', 'mat4');
    return `transformMesh(torus(${arg(0, '1')}, ${arg(1, '0.4')}, ${arg(3, '48')}, ${arg(2, '12')}), mat4.fromTRS(null, [Math.PI / 2, 0, 0]))`;
  }
  if (tag === 'octahedronGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    return `sphere(${arg(0, '1')}, 4, 2)`;
  }
  if (tag === 'dodecahedronGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    return `sphere(${arg(0, '1')}, 6, 4)`;
  }
  if (tag === 'icosahedronGeometry') {
    addImport(ctx, '@gelatin/engine', 'sphere');
    return `sphere(${arg(0, '1')}, 5, 3)`;
  }
  return null;
}

function lowerR3fMaterialTag(ts, tag, attrs, sf, ctx, threeBindings, canvasHints) {
  const props = [];
  const seen = new Set();
  const push = (k, v) => {
    if (seen.has(k)) return;
    seen.add(k);
    props.push(`${k}: ${v}`);
  };

  let hasTransmission = false;
  let isTransparent = false;
  let hasAlphaTest = false;

  for (const [k, attr] of attrs.entries()) {
    if (k === 'attach' || k === 'key' || k === 'ref') continue;
    if (k === 'color' || k === 'emissive' || k === 'sheenColor' || k === 'specularColor') {
      push(k, lowerAttrColor(attr, ctx, threeBindings));
    } else if (k === 'metalness') {
      push('metallic', attr.rawText);
    } else if (k === 'side') {
      if (/DoubleSide|2/.test(attr.rawText)) push('doubleSided', 'true');
    } else if (k === 'alphaTest') {
      hasAlphaTest = true;
      push('layer', `'cutout'`);
      push('alphaCutoff', attr.rawText);
    } else if (k === 'transmission') {
      hasTransmission = true;
      push('transmission', attr.rawText);
    } else if (k === 'transparent') {
      if (attr.rawText === 'true') isTransparent = true;
    } else if (k === 'iridescenceIOR') {
      push('iridescenceIor', attr.rawText);
    } else if (k === 'aoMapIntensity') {
      push('aoStrength', attr.rawText);
    } else if (k === 'lightMapIntensity') {
      push('lightmapIntensity', attr.rawText);
    } else if (TEXTURE_PROP_MAP.has(k)) {
      push(TEXTURE_PROP_MAP.get(k), attr.rawText);
    } else if (
      k === 'roughness' || k === 'opacity' || k === 'clearcoat' || k === 'clearcoatRoughness' ||
      k === 'ior' || k === 'thickness' || k === 'dispersion' || k === 'emissiveIntensity' ||
      k === 'sheenRoughness' || k === 'iridescence' || k === 'iridescenceThicknessRange' ||
      k === 'specularFactor' || k === 'anisotropy' || k === 'id' || k === 'name'
    ) {
      push(k, attr.rawText);
    }
  }

  if (tag === 'MeshReflectorMaterial') {
    if (!seen.has('roughness')) push('roughness', '0.08');
    if (!seen.has('metallic')) push('metallic', '0.25');
    if (canvasHints) canvasHints.ssr = true;
  } else if (tag === 'shadowMaterial') {
    push('shadowCatcher', 'true');
  } else if (tag === 'meshBasicMaterial') {
    push('unlit', 'true');
  } else if (tag === 'meshLambertMaterial') {
    if (!seen.has('roughness')) push('roughness', '0.9');
    if (!seen.has('metallic')) push('metallic', '0');
  }

  if (hasTransmission && !seen.has('layer')) push('layer', `'glass'`);
  else if (isTransparent && !hasAlphaTest && !hasTransmission && tag !== 'shadowMaterial' && !seen.has('layer')) {
    push('alphaMode', `'BLEND'`);
  }

  return `{ ${props.join(', ')} }`;
}

/**
 * Scan imports for `@react-three/fiber`, `@react-three/drei`, `@react-three/postprocessing`,
 * `@react-three/rapier`, and `react`.
 */
export function collectR3fImports(sourceFile, ts) {
  const r3f = new Map();       // localName -> importedName
  const drei = new Map();      // localName -> importedName
  const postfx = new Map();    // localName -> importedName
  const rapier = new Map();    // localName -> importedName
  let reactBinding = null;     // local identifier for React namespace/default if present
  let reactImportDecl = null;
  let hasAny = false;

  for (const stmt of sourceFile.statements) {
    if (!ts.isImportDeclaration(stmt) || !ts.isStringLiteral(stmt.moduleSpecifier)) continue;
    const spec = stmt.moduleSpecifier.text;
    const clause = stmt.importClause;

    if (spec === 'react') {
      reactImportDecl = stmt;
      if (clause?.name) reactBinding = clause.name.text;
      else if (clause?.namedBindings && ts.isNamespaceImport(clause.namedBindings)) {
        reactBinding = clause.namedBindings.name.text;
      }
      continue;
    }

    let bucket = null;
    if (R3F_MODULES.has(spec) || spec.startsWith('@react-three/fiber/')) bucket = r3f;
    else if (DREI_MODULES.has(spec) || spec.startsWith('@react-three/drei/')) bucket = drei;
    else if (R3F_POSTFX_MODULES.has(spec) || spec.startsWith('@react-three/postprocessing/')) bucket = postfx;
    else if (R3F_RAPIER_MODULES.has(spec) || spec.startsWith('@react-three/rapier/')) bucket = rapier;
    if (!bucket) continue;

    hasAny = true;
    if (!clause) continue;
    if (clause.name) bucket.set(clause.name.text, 'default');
    if (clause.namedBindings) {
      if (ts.isNamespaceImport(clause.namedBindings)) {
        bucket.set(clause.namedBindings.name.text, '*');
      } else if (ts.isNamedImports(clause.namedBindings)) {
        for (const el of clause.namedBindings.elements) {
          const importedName = el.propertyName ? el.propertyName.text : el.name.text;
          bucket.set(el.name.text, importedName);
        }
      }
    }
  }

  return { hasAny, r3f, drei, postfx, rapier, reactBinding, reactImportDecl };
}

function getImportedKind(tagName, info) {
  if (info.r3f.has(tagName)) return { pkg: 'r3f', name: info.r3f.get(tagName) };
  if (info.drei.has(tagName)) return { pkg: 'drei', name: info.drei.get(tagName) };
  if (info.postfx.has(tagName)) return { pkg: 'postfx', name: info.postfx.get(tagName) };
  if (info.rapier.has(tagName)) return { pkg: 'rapier', name: info.rapier.get(tagName) };
  return null;
}

function isJsxNodeOfR3fTree(ts, node, info, sf) {
  const open = getJsxOpening(ts, node);
  if (!open) return false;
  const tag = getTagNameText(ts, open.tagName, sf);
  if (R3F_INTRINSIC_TAGS.has(tag)) return true;
  const imp = getImportedKind(tag, info);
  return Boolean(imp && imp.name !== 'Canvas');
}

/**
 * Rewrite `state.clock.elapsedTime`, `state.camera`, `state.gl`, `state.scene` inside a `useFrame` callback body.
 */
function rewriteUseFrameCallback(ts, fnNode, sf) {
  const params = fnNode.parameters ?? [];
  const stateParam = params[0] && ts.isIdentifier(params[0].name) ? params[0].name.text : '_state';
  const deltaParam = params[1] && ts.isIdentifier(params[1].name) ? params[1].name.text : 'dt';
  let bodyText = fnNode.body.getText(sf);

  if (stateParam && stateParam !== '_state') {
    const esc = stateParam.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    bodyText = bodyText
      .replace(new RegExp(`\\b${esc}\\.clock\\.getElapsedTime\\s*\\(\\s*\\)`, 'g'), 'elapsedSec')
      .replace(new RegExp(`\\b${esc}\\.clock\\.elapsedTime\\b`, 'g'), 'elapsedSec')
      .replace(new RegExp(`\\b${esc}\\.camera\\b`, 'g'), 'viewer.getCamera()')
      .replace(new RegExp(`\\b${esc}\\.gl\\b`, 'g'), 'viewer.renderer')
      .replace(new RegExp(`\\b${esc}\\.viewport\\b`, 'g'), '{ width: viewer.canvas.clientWidth, height: viewer.canvas.clientHeight }');
  }

  return `(${deltaParam}, elapsedSec, viewer) => ${bodyText}`;
}

/**
 * Compile an R3F/Drei JSX subtree into imperative native Gelatin statements targeting `scene`
 * plus viewer/canvas options (`canvasHints`), `onReady` hooks, `htmlOverlays`, and `physicsBodies`.
 */
function compileR3fSubtree(nodes, state) {
  const { ts, sf, ctx, info, threeBindings, helperComponents } = state;

  const nextId = (prefix) => {
    state.counter++;
    return `${prefix}_${state.counter}`;
  };

  const emitNodes = (childNodes, parentPosExpr = null, parentGroupVars = null) => {
    for (const ch of childNodes) {
      if (ts.isJsxText(ch)) continue;
      if (ts.isJsxExpression(ch)) {
        if (!ch.expression) continue;
        // Handle `{cond && <mesh .../>}` or `{items.map(...)}` cleanly if it contains R3F JSX
        if (ts.isBinaryExpression(ch.expression) && ch.expression.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
          const rhs = ch.expression.right;
          if (ts.isJsxElement(rhs) || ts.isJsxSelfClosingElement(rhs)) {
            const cond = ch.expression.left.getText(sf);
            state.sceneStmts.push(`if (${cond}) {`);
            emitNodes([rhs], parentPosExpr, parentGroupVars);
            state.sceneStmts.push(`}`);
            continue;
          }
        }
        continue;
      }
      if (ts.isJsxFragment(ch)) {
        emitNodes(ch.children, parentPosExpr, parentGroupVars);
        continue;
      }
      const open = getJsxOpening(ts, ch);
      if (!open) continue;
      const tag = getTagNameText(ts, open.tagName, sf);
      const { attrs } = getJsxAttrsMap(ts, open, sf);
      const children = getJsxChildren(ts, ch);
      const imp = getImportedKind(tag, info);
      const kind = imp?.name ?? tag;

      // 1. Drei `<OrbitControls />`
      if (imp?.pkg === 'drei' && kind === 'OrbitControls') {
        state.canvasHints.interactive = 'true';
        const target = lowerVec3Attr(ts, attrs.get('target'), sf);
        if (target) state.canvasHints.camera.target = target;
        if (attrs.has('minDistance')) state.canvasHints.camera.minDistance = attrs.get('minDistance').rawText;
        if (attrs.has('maxDistance')) state.canvasHints.camera.maxDistance = attrs.get('maxDistance').rawText;
        if (attrs.has('enableDamping')) {
          state.canvasHints.camera.damping = attrs.get('enableDamping').rawText === 'false' ? '0' : '0.08';
        }
        if (attrs.has('dampingFactor')) state.canvasHints.camera.damping = attrs.get('dampingFactor').rawText;
        state.stats.dreiLowered++;
        continue;
      }

      // 2. Drei `<PerspectiveCamera />`
      if (imp?.pkg === 'drei' && kind === 'PerspectiveCamera') {
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf);
        if (pos) state.canvasHints.camera.eye = pos;
        if (attrs.has('fov')) state.canvasHints.camera.fovDeg = attrs.get('fov').rawText;
        if (attrs.has('near')) state.canvasHints.camera.near = attrs.get('near').rawText;
        if (attrs.has('far')) state.canvasHints.camera.far = attrs.get('far').rawText;
        state.stats.dreiLowered++;
        continue;
      }

      // 3. Drei `<Environment />`
      if (imp?.pkg === 'drei' && kind === 'Environment') {
        const presetAttr = attrs.get('preset');
        if (presetAttr?.stringValue) {
          const mapped = DREI_PRESET_MAP.get(presetAttr.stringValue.toLowerCase()) ?? 'studio';
          state.canvasHints.environment.preset = JSON.stringify(mapped);
        }
        const filesAttr = attrs.get('files');
        if (filesAttr) state.canvasHints.environment.hdri = filesAttr.rawText;
        if (attrs.has('background')) state.canvasHints.environment.hdriBackground = attrs.get('background').rawText;
        if (attrs.has('environmentIntensity')) state.canvasHints.environment.hdriIntensity = attrs.get('environmentIntensity').rawText;
        state.stats.dreiLowered++;
        continue;
      }

      // 4. Drei `<Sky />`
      if (imp?.pkg === 'drei' && kind === 'Sky') {
        if (!state.canvasHints.environment.preset) state.canvasHints.environment.preset = `'outdoor'`;
        const sunPos = lowerVec3Attr(ts, attrs.get('sunPosition'), sf);
        if (sunPos) state.canvasHints.environment.sunDir = sunPos;
        state.stats.dreiLowered++;
        continue;
      }

      // 5. Drei `<ContactShadows />`
      if (imp?.pkg === 'drei' && kind === 'ContactShadows') {
        state.canvasHints.shadows = 'true';
        addImport(ctx, '@gelatin/engine', 'plane');
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? '[0, 0, 0]';
        const scale = attrs.get('scale')?.rawText ?? '10';
        const opacity = attrs.get('opacity')?.rawText ?? '0.5';
        const id = nextId('contact_shadow');
        state.sceneStmts.push(
          `scene.add('${id}', plane(${scale}, ${scale}), { shadowCatcher: true, opacity: ${opacity} }, { pos: ${pos}, receiveShadow: true, castShadow: false });`,
        );
        state.stats.dreiLowered++;
        continue;
      }

      // 6. Drei `<Sparkles />` -> `@gelatin/engine/fx#createParticleSystem`
      if (imp?.pkg === 'drei' && kind === 'Sparkles') {
        addImport(ctx, '@gelatin/engine/fx', 'createParticleSystem');
        const id = nextId('sparkles');
        const opts = [`id: '${id}'`, `preset: 'fireflies'`];
        if (attrs.has('count')) opts.push(`count: ${attrs.get('count').rawText}`);
        if (attrs.has('size')) opts.push(`size: ${attrs.get('size').rawText}`);
        if (attrs.has('scale')) opts.push(`spread: ${attrs.get('scale').rawText}`);
        if (attrs.has('opacity')) opts.push(`opacity: ${attrs.get('opacity').rawText}`);
        if (attrs.has('color')) opts.push(`colorStart: ${lowerAttrColor(attrs.get('color'), ctx, threeBindings)}`);
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf);
        if (pos) opts.push(`origin: ${pos}`);
        state.readyStmts.push(`createParticleSystem(viewer, { ${opts.join(', ')} });`);
        state.stats.dreiLowered++;
        continue;
      }

      // 7. Drei `<Html />` -> projected DOM overlay via `viewer.project(position)`
      if (imp?.pkg === 'drei' && kind === 'Html') {
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? '[0, 0, 0]';
        const id = nextId('html_overlay');
        const innerJsx = children.map((c) => c.getText(sf)).join('').trim();
        state.htmlOverlays.push({ id, pos, innerJsx });
        state.stats.dreiLowered++;
        continue;
      }

      // 8. Drei `<Text />` -> Wave 6 native MSDF/Unicode `viewer.addText(...)`
      if (imp?.pkg === 'drei' && kind === 'Text') {
        const id = attrs.get('name')?.stringValue ?? nextId('text_label');
        const textExpr = extractJsxTextContent(ts, children, sf);
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? parentPosExpr ?? '[0, 0, 0]';
        const color = attrs.has('color') ? lowerAttrColor(attrs.get('color'), ctx, threeBindings) : `'#ffffff'`;
        const fontSize = attrs.get('fontSize')?.rawText ?? '0.5';
        const tOpts = [`pos: ${pos}`, `color: ${color}`, `fontSize: ${fontSize}`];
        if (attrs.has('outlineWidth')) tOpts.push(`outlineWidth: ${attrs.get('outlineWidth').rawText}`);
        if (attrs.has('outlineColor')) tOpts.push(`outlineColor: ${lowerAttrColor(attrs.get('outlineColor'), ctx, threeBindings)}`);
        if (attrs.has('maxWidth')) tOpts.push(`maxWidth: ${attrs.get('maxWidth').rawText}`);
        if (attrs.has('anchorX')) tOpts.push(`anchorX: ${attrs.get('anchorX').rawText}`);
        if (attrs.has('anchorY')) tOpts.push(`anchorY: ${attrs.get('anchorY').rawText}`);
        if (attrs.has('textAlign')) tOpts.push(`align: ${attrs.get('textAlign').rawText}`);
        state.readyStmts.push(`viewer.addText(${JSON.stringify(id)}, ${textExpr}, { ${tOpts.join(', ')} });`);
        state.stats.dreiLowered++;
        continue;
      }

      // 8b. Drei `<Trail>` -> Wave 6 `@gelatin/engine/fx/trail#createRibbonTrail`
      if (imp?.pkg === 'drei' && kind === 'Trail') {
        addImport(ctx, '@gelatin/engine/fx/trail', 'createRibbonTrail');
        const id = attrs.get('name')?.stringValue ?? nextId('trail');
        const tOpts = [`id: ${JSON.stringify(id)}`];
        if (attrs.has('width')) tOpts.push(`width: ${attrs.get('width').rawText}`);
        if (attrs.has('length')) tOpts.push(`maxPoints: ${attrs.get('length').rawText}`);
        if (attrs.has('decay')) tOpts.push(`decay: ${attrs.get('decay').rawText}`);
        if (attrs.has('color')) tOpts.push(`color: ${lowerAttrColor(attrs.get('color'), ctx, threeBindings)}`);
        state.readyStmts.push(`createRibbonTrail(viewer, { ${tOpts.join(', ')} });`);
        if (children.length > 0) emitNodes(children, parentPosExpr, parentGroupVars);
        state.stats.dreiLowered++;
        continue;
      }

      // 8c. Drei `<TransformControls>` -> Wave 6 native `viewer.createTransformGizmo(...)`
      if (imp?.pkg === 'drei' && kind === 'TransformControls') {
        const gOpts = [];
        if (attrs.has('mode')) gOpts.push(`mode: ${attrs.get('mode').rawText}`);
        if (attrs.has('space')) gOpts.push(`space: ${attrs.get('space').rawText}`);
        if (attrs.has('size')) gOpts.push(`size: ${attrs.get('size').rawText}`);
        if (attrs.has('object')) gOpts.push(`target: ${attrs.get('object').rawText}`);
        const prevCount = state.addedMeshIds?.length ?? 0;
        if (children.length > 0) emitNodes(children, parentPosExpr, parentGroupVars);
        const childId = state.addedMeshIds && state.addedMeshIds.length > prevCount ? state.addedMeshIds[prevCount] : null;
        const attachCall = childId ? `.attach(${JSON.stringify(childId)})` : '';
        state.readyStmts.push(`viewer.createTransformGizmo({ ${gOpts.join(', ')} })${attachCall};`);
        state.stats.dreiLowered++;
        continue;
      }

      // 8d. Drei / Postprocessing `<Select>` -> Wave 6 native JFA `viewer.setSelection(...)`
      if ((imp?.pkg === 'drei' || imp?.pkg === 'postfx') && kind === 'Select') {
        const prevCount = state.addedMeshIds?.length ?? 0;
        if (children.length > 0) emitNodes(children, parentPosExpr, parentGroupVars);
        const selectedIds = state.addedMeshIds ? state.addedMeshIds.slice(prevCount) : [];
        const enabledAttr = attrs.get('enabled');
        const enabledCond = enabledAttr && enabledAttr.rawText !== 'true' ? `if (${enabledAttr.rawText}) ` : '';
        if (selectedIds.length > 0 || !enabledAttr || enabledAttr.rawText !== 'false') {
          state.readyStmts.push(`${enabledCond}viewer.setSelection(${JSON.stringify(selectedIds)});`);
        }
        state.stats.dreiLowered++;
        continue;
      }

      // 9. Drei `<Instances>` + `<Instance>` -> `packCompactScatter` + `scene.addScatter`
      if (imp?.pkg === 'drei' && kind === 'Instances') {
        addImport(ctx, '@gelatin/engine', 'packCompactScatter');
        let geomExpr = null;
        let matExpr = '{}';
        const records = [];
        for (const sub of children) {
          const subOpen = getJsxOpening(ts, sub);
          if (!subOpen) continue;
          const subTag = getTagNameText(ts, subOpen.tagName, sf);
          const { attrs: subAttrs } = getJsxAttrsMap(ts, subOpen, sf);
          const subImp = getImportedKind(subTag, info);
          if (R3F_GEOM_TAGS.has(subTag)) {
            geomExpr = lowerR3fGeometryTag(ts, subTag, subAttrs, sf, ctx);
          } else if (R3F_MAT_TAGS.has(subTag) || (subImp?.pkg === 'drei' && subImp.name === 'MeshReflectorMaterial')) {
            matExpr = lowerR3fMaterialTag(ts, subImp?.name ?? subTag, subAttrs, sf, ctx, threeBindings, state.canvasHints);
          } else if (subImp?.pkg === 'drei' && subImp.name === 'Instance') {
            const recFields = [];
            const p = lowerVec3Attr(ts, subAttrs.get('position'), sf) ?? '[0, 0, 0]';
            recFields.push(`pos: ${p}`);
            if (subAttrs.has('scale')) recFields.push(`scale: ${subAttrs.get('scale').rawText}`);
            if (subAttrs.has('rotation')) {
              const r = lowerRotationAttr(ts, subAttrs.get('rotation'), sf, ctx);
              recFields.push(`${r.key}: ${r.expr}`);
            }
            if (subAttrs.has('color')) recFields.push(`tint: ${lowerAttrColor(subAttrs.get('color'), ctx, threeBindings)}`);
            records.push(`{ ${recFields.join(', ')} }`);
          }
        }
        if (!geomExpr) {
          addImport(ctx, '@gelatin/engine', 'bevelBox');
          geomExpr = 'bevelBox(1, 1, 1, 0)';
        }
        const id = attrs.get('name')?.stringValue ?? nextId('instances');
        state.sceneStmts.push(
          `scene.addScatter(${JSON.stringify(id)}, ${geomExpr}, ${matExpr}, packCompactScatter([${records.join(', ')}]));`,
        );
        state.stats.dreiLowered++;
        continue;
      }

      // 10. `@react-three/postprocessing` `<EffectComposer>` -> fold directly into native HDR post-FX + live Wave 3 GPU APIs!
      if (imp?.pkg === 'postfx' && kind === 'EffectComposer') {
        for (const sub of children) {
          const subOpen = getJsxOpening(ts, sub);
          if (!subOpen) continue;
          const subTag = getTagNameText(ts, subOpen.tagName, sf);
          const subImp = getImportedKind(subTag, info);
          const subKind = subImp?.name ?? subTag;
          const { attrs: subAttrs } = getJsxAttrsMap(ts, subOpen, sf);
          if (subKind === 'Bloom') {
            state.canvasHints.environment.bloomStrength = subAttrs.get('intensity')?.rawText ?? '0.35';
            if (subAttrs.has('luminanceThreshold')) {
              state.canvasHints.environment.bloomThreshold = subAttrs.get('luminanceThreshold').rawText;
            }
          } else if (subKind === 'SSAO' || subKind === 'N8AO' || subKind === 'GTAO') {
            state.canvasHints.ssao = 'true';
            const intensity = subAttrs.get('intensity')?.rawText;
            const radius = (subAttrs.get('radius') ?? subAttrs.get('aoRadius'))?.rawText;
            const halfRes = subAttrs.get('halfRes')?.rawText;
            if (intensity) state.canvasHints.environment.ssaoStrength = intensity;
            if (radius) state.canvasHints.environment.ssaoRadius = radius;
            const xParts = ['aoOnly: true'];
            if (radius) xParts.push(`radius: ${radius}`);
            if (intensity) xParts.push(`intensity: ${intensity}`);
            if (halfRes) xParts.push(`halfRes: ${halfRes}`);
            state.readyStmts.push(`viewer.renderer?.setXeGTAO?.({ ${xParts.join(', ')} });`);
          } else if (subKind === 'ToneMapping') {
            state.canvasHints.toneMapping = `'agx'`;
            if (subAttrs.has('adaptive') && subAttrs.get('adaptive').rawText !== 'false') {
              const aeParts = ['enabled: true'];
              if (subAttrs.has('adaptationRate')) aeParts.push(`adaptSpeedUp: ${subAttrs.get('adaptationRate').rawText}`);
              if (subAttrs.has('middleGrey')) aeParts.push(`keyValue: ${subAttrs.get('middleGrey').rawText}`);
              state.readyStmts.push(`viewer.renderer?.setAutoExposure?.({ ${aeParts.join(', ')} });`);
            }
          } else if (subKind === 'AutoExposure') {
            const aeParts = ['enabled: true'];
            const rate = (subAttrs.get('adaptationRate') ?? subAttrs.get('adaptSpeedUp'))?.rawText;
            const keyVal = (subAttrs.get('keyValue') ?? subAttrs.get('middleGrey'))?.rawText;
            if (rate) aeParts.push(`adaptSpeedUp: ${rate}`);
            if (keyVal) aeParts.push(`keyValue: ${keyVal}`);
            if (subAttrs.has('minExposure')) aeParts.push(`minExposure: ${subAttrs.get('minExposure').rawText}`);
            if (subAttrs.has('maxExposure')) aeParts.push(`maxExposure: ${subAttrs.get('maxExposure').rawText}`);
            state.readyStmts.push(`viewer.renderer?.setAutoExposure?.({ ${aeParts.join(', ')} });`);
          } else if (subKind === 'VolumetricFog' || subKind === 'FroxelFog' || subKind === 'GodRays') {
            const fParts = [`density: ${subAttrs.get('density')?.rawText ?? '0.015'}`];
            if (subAttrs.has('heightFalloff')) fParts.push(`heightFalloff: ${subAttrs.get('heightFalloff').rawText}`);
            const aniso = (subAttrs.get('anisotropy') ?? subAttrs.get('scattering'))?.rawText;
            if (aniso) fParts.push(`anisotropy: ${aniso}`);
            const maxDist = (subAttrs.get('maxDistance') ?? subAttrs.get('far'))?.rawText;
            if (maxDist) fParts.push(`maxDistance: ${maxDist}`);
            state.readyStmts.push(`viewer.renderer?.setFroxelFog?.({ ${fParts.join(', ')} });`);
          } else if (subKind === 'Outline') {
            const sParts = [`mode: 'toon'`, 'outlineEnabled: true'];
            const w = (subAttrs.get('edgeStrength') ?? subAttrs.get('outlineWidth'))?.rawText;
            const c = subAttrs.get('visibleEdgeColor') ?? subAttrs.get('outlineColor');
            if (w) sParts.push(`outlineWidth: ${w}`);
            if (c) sParts.push(`outlineColor: ${lowerAttrColor(c, ctx, threeBindings)}`);
            state.readyStmts.push(`viewer.renderer?.setStyle?.({ ${sParts.join(', ')} });`);
          } else if (subKind === 'Vignette') {
            state.canvasHints.environment.vignette = subAttrs.get('darkness')?.rawText ?? '0.35';
          } else if (subKind === 'ChromaticAberration') {
            state.canvasHints.postFxNotes.push('ChromaticAberration -> native HDR post-FX lens option');
            state.canvasHints.environment.vignette = state.canvasHints.environment.vignette ?? '0.15';
          } else if (subKind === 'DepthOfField') {
            const dParts = ['enabled: true', `focusDistance: ${subAttrs.get('focusDistance')?.rawText ?? '5'}`];
            if (subAttrs.has('aperture')) dParts.push(`aperture: ${subAttrs.get('aperture').rawText}`);
            const fl = (subAttrs.get('focalLength') ?? subAttrs.get('focalLengthMm'))?.rawText;
            if (fl) dParts.push(`focalLengthMm: ${fl}`);
            if (subAttrs.has('bokehScale')) dParts.push(`maxCocPx: (${subAttrs.get('bokehScale').rawText}) * 4`);
            state.readyStmts.push(`viewer.renderer?.setDoF?.({ ${dParts.join(', ')} });`);
          }
        }
        state.stats.postfxLowered++;
        continue;
      }

      // 10b. Drei `<Decal />` -> native clustered GPU OBB `scene.addDecal` + `viewer.renderer?.setDecals`
      if (imp?.pkg === 'drei' && kind === 'Decal') {
        const id = attrs.get('name')?.stringValue ?? nextId('decal');
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? parentPosExpr ?? '[0, 0, 0]';
        const decalFields = [`id: ${JSON.stringify(id)}`, `pos: ${pos}`];
        if (attrs.has('rotation')) {
          const r = lowerRotationAttr(ts, attrs.get('rotation'), sf, ctx);
          decalFields.push(`${r.key}: ${r.expr}`);
        }
        if (attrs.has('scale')) {
          const sc = lowerVec3Attr(ts, attrs.get('scale'), sf);
          decalFields.push(`halfExtents: ((_s) => [_s[0] * 0.5, _s[1] * 0.5, _s[2] * 0.5])(${sc})`);
        } else {
          decalFields.push(`halfExtents: [0.5, 0.5, 0.5]`);
        }
        if (attrs.has('map')) decalFields.push(`baseColorTexture: ${attrs.get('map').rawText}`);
        if (attrs.has('color')) decalFields.push(`color: ${lowerAttrColor(attrs.get('color'), ctx, threeBindings)}`);
        if (attrs.has('opacity')) decalFields.push(`opacity: ${attrs.get('opacity').rawText}`);
        for (const sub of children) {
          const subOpen = getJsxOpening(ts, sub);
          if (!subOpen) continue;
          const subTag = getTagNameText(ts, subOpen.tagName, sf);
          if (R3F_MAT_TAGS.has(subTag)) {
            const { attrs: subAttrs } = getJsxAttrsMap(ts, subOpen, sf);
            if (subAttrs.has('map') && !attrs.has('map')) decalFields.push(`baseColorTexture: ${subAttrs.get('map').rawText}`);
            if (subAttrs.has('color') && !attrs.has('color')) decalFields.push(`color: ${lowerAttrColor(subAttrs.get('color'), ctx, threeBindings)}`);
            if (subAttrs.has('opacity') && !attrs.has('opacity')) decalFields.push(`opacity: ${subAttrs.get('opacity').rawText}`);
            if (subAttrs.has('roughness')) decalFields.push(`roughness: ${subAttrs.get('roughness').rawText}`);
          }
        }
        const desc = `{ ${decalFields.join(', ')} }`;
        state.sceneStmts.push(`scene.addDecal(${desc});`);
        state.decalDescs.push(desc);
        state.stats.dreiLowered++;
        continue;
      }

      // 10c. Drei `<AdaptiveDpr />` / `<PerformanceMonitor />` -> native viewport sub-rect DRS (`drs={true}` + `setDrsScale`)
      if (imp?.pkg === 'drei' && (kind === 'AdaptiveDpr' || kind === 'PerformanceMonitor')) {
        state.canvasHints.drs = 'true';
        if (attrs.has('onChange')) {
          state.readyStmts.push(`viewer.renderer?.setDrsScale?.(1.0);`);
        }
        state.stats.dreiLowered++;
        continue;
      }

      // 11. `@react-three/rapier` `<Physics>` + `<RigidBody>` -> `@gelatin/engine/sim#createPhysicsWorld`
      if (imp?.pkg === 'rapier' && kind === 'Physics') {
        addImport(ctx, '@gelatin/engine/sim', 'createPhysicsWorld');
        const gravity = lowerVec3Attr(ts, attrs.get('gravity'), sf) ?? '[0, -9.81, 0]';
        state.physicsInit = `const physicsWorld = await createPhysicsWorld({ gravity: ${gravity} });`;
        state.tickStmts.push(`physicsWorld.step(dt); physicsWorld.syncToScene(viewer);`);
        emitNodes(children, parentPosExpr, parentGroupVars);
        state.stats.rapierLowered++;
        continue;
      }
      if (imp?.pkg === 'rapier' && kind === 'RigidBody') {
        const rbTypeRaw = attrs.get('type')?.stringValue ?? 'dynamic';
        const rbType = rbTypeRaw === 'fixed' ? 'static' : rbTypeRaw.startsWith('kinematic') ? 'kinematic' : 'dynamic';
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? '[0, 0, 0]';
        const collider = attrs.get('colliders')?.stringValue ?? 'cuboid';
        const shape = collider === 'ball' ? 'sphere' : collider === 'trimesh' ? 'trimesh' : 'box';
        const bodyId = attrs.get('name')?.stringValue ?? nextId('body');
        state.physicsBodyStmts.push(
          `physicsWorld.addBody({ id: ${JSON.stringify(bodyId)}, type: '${rbType}', shape: '${shape}', halfExtents: [0.5, 0.5, 0.5], pos: ${pos} });`,
        );
        emitNodes(children, pos, parentGroupVars);
        state.stats.rapierLowered++;
        continue;
      }

      // 12. R3F `<color attach="background" args={[...]} />` & `<fog>` / `<fogExp2>`
      if (tag === 'color' && attrs.get('attach')?.stringValue === 'background') {
        const args = extractArrayElements(ts, attrs.get('args')?.exprNode, sf);
        if (args && args[0]) state.canvasHints.environment.backgroundColor = args[0];
        state.stats.r3fLowered++;
        continue;
      }
      if (tag === 'fog' || tag === 'fogExp2') {
        const args = extractArrayElements(ts, attrs.get('args')?.exprNode, sf);
        if (args && args[0]) state.canvasHints.environment.skyHorizon = args[0];
        if (tag === 'fogExp2' && args && args[1]) {
          state.canvasHints.environment.fogDensity = args[1];
        } else if (tag === 'fog' && args && args[2]) {
          state.canvasHints.environment.fogDensity = `(1 / Math.max(1, ${args[2]}))`;
        }
        state.stats.r3fLowered++;
        continue;
      }

      // 13. R3F Lights (`<ambientLight>`, `<directionalLight>`, `<pointLight>`, `<spotLight>`, `<hemisphereLight>`, `<rectAreaLight>`)
      if (R3F_LIGHT_TAGS.has(tag)) {
        if (tag === 'ambientLight') {
          const intensity = attrs.get('intensity')?.rawText ?? '0.35';
          state.sceneStmts.push(`Object.assign(scene.environment, { ambientIntensity: ${intensity} });`);
        } else if (tag === 'hemisphereLight') {
          const sky = attrs.has('color') ? lowerAttrColor(attrs.get('color'), ctx, threeBindings) : `'#9ec8ff'`;
          const ground = attrs.has('groundColor') ? lowerAttrColor(attrs.get('groundColor'), ctx, threeBindings) : `'#3a342c'`;
          const intensity = attrs.get('intensity')?.rawText ?? '0.5';
          state.sceneStmts.push(`Object.assign(scene.environment, { skyHorizon: ${sky}, groundColor: ${ground}, ambientIntensity: ${intensity} });`);
        } else if (tag === 'directionalLight') {
          const fields = [];
          if (attrs.has('color')) fields.push(`sunColor: ${lowerAttrColor(attrs.get('color'), ctx, threeBindings)}`);
          fields.push(`sunIntensity: ${attrs.get('intensity')?.rawText ?? '3'}`);
          const pos = lowerVec3Attr(ts, attrs.get('position'), sf);
          if (pos) fields.push(`sunDir: ${pos}`);
          if (attrs.has('castShadow')) state.canvasHints.shadows = 'true';
          if (attrs.has('shadow-autoUpdate')) fields.push(`shadowAutoUpdate: ${attrs.get('shadow-autoUpdate').rawText}`);
          if (attrs.has('shadow-normalBias')) fields.push(`shadowNormalBias: ${attrs.get('shadow-normalBias').rawText}`);
          const sbParts = [];
          for (const k of ['left', 'right', 'bottom', 'top', 'near', 'far']) {
            const attrKey = `shadow-camera-${k}`;
            if (attrs.has(attrKey)) sbParts.push(`${k}: ${attrs.get(attrKey).rawText}`);
          }
          if (sbParts.length > 0) fields.push(`shadowBounds: { ${sbParts.join(', ')} }`);
          state.sceneStmts.push(`Object.assign(scene.environment, { ${fields.join(', ')} });`);
        } else if (tag === 'rectAreaLight') {
          const fields = [`type: 'rect'`];
          fields.push(`color: ${attrs.has('color') ? lowerAttrColor(attrs.get('color'), ctx, threeBindings) : `'#ffffff'`}`);
          fields.push(`intensity: ${attrs.get('intensity')?.rawText ?? '5'}`);
          fields.push(`pos: ${lowerVec3Attr(ts, attrs.get('position'), sf) ?? parentPosExpr ?? '[0, 2, 0]'}`);
          fields.push(`width: ${attrs.get('width')?.rawText ?? '2'}`);
          fields.push(`height: ${attrs.get('height')?.rawText ?? '2'}`);
          const desc = `{ ${fields.join(', ')} }`;
          state.sceneStmts.push(`scene.addAreaLight(${desc});`);
          state.areaLightDescs.push(desc);
        } else if (tag === 'pointLight' || tag === 'spotLight') {
          const fields = [`type: '${tag === 'pointLight' ? 'point' : 'spot'}'`];
          fields.push(`color: ${attrs.has('color') ? lowerAttrColor(attrs.get('color'), ctx, threeBindings) : `'#ffffff'`}`);
          fields.push(`intensity: ${attrs.get('intensity')?.rawText ?? '1'}`);
          fields.push(`pos: ${lowerVec3Attr(ts, attrs.get('position'), sf) ?? '[0, 2, 0]'}`);
          if (attrs.has('distance')) fields.push(`range: ${attrs.get('distance').rawText}`);
          if (tag === 'spotLight' && attrs.has('angle')) fields.push(`outerCone: ${attrs.get('angle').rawText}`);
          if (attrs.has('map') || attrs.has('cookie')) fields.push(`cookie: ${(attrs.get('map') ?? attrs.get('cookie')).rawText}`);
          if (attrs.has('ies')) fields.push(`ies: ${attrs.get('ies').rawText}`);
          if (attrs.has('layers')) fields.push(`layerMask: ((1 << (${attrs.get('layers').rawText})) >>> 0)`);
          state.sceneStmts.push(`scene.addLight({ ${fields.join(', ')} });`);
        }
        state.stats.r3fLowered++;
        continue;
      }

      // 14. R3F `<mesh>` & `<skinnedMesh>`
      if (tag === 'mesh' || tag === 'skinnedMesh') {
        let geomExpr = attrs.get('geometry')?.rawText ?? null;
        let matExpr = attrs.get('material')?.rawText ?? null;
        let reflectorAttrs = null;
        const nestedDecals = [];
        for (const sub of children) {
          const subOpen = getJsxOpening(ts, sub);
          if (!subOpen) continue;
          const subTag = getTagNameText(ts, subOpen.tagName, sf);
          const { attrs: subAttrs } = getJsxAttrsMap(ts, subOpen, sf);
          const subImp = getImportedKind(subTag, info);
          if (R3F_GEOM_TAGS.has(subTag)) {
            geomExpr = lowerR3fGeometryTag(ts, subTag, subAttrs, sf, ctx);
          } else if (R3F_MAT_TAGS.has(subTag) || (subImp?.pkg === 'drei' && subImp.name === 'MeshReflectorMaterial')) {
            matExpr = lowerR3fMaterialTag(ts, subImp?.name ?? subTag, subAttrs, sf, ctx, threeBindings, state.canvasHints);
            if (subImp?.pkg === 'drei' && subImp.name === 'MeshReflectorMaterial') {
              reflectorAttrs = subAttrs;
            }
          } else if (subImp?.pkg === 'drei' && subImp.name === 'Decal') {
            nestedDecals.push(sub);
          }
        }
        if (!geomExpr) {
          addImport(ctx, '@gelatin/engine', 'bevelBox');
          geomExpr = 'bevelBox(1, 1, 1, 0)';
        }
        if (!matExpr) matExpr = `{ color: '#cccccc', roughness: 0.5 }`;

        const id = attrs.get('name')?.stringValue ?? nextId(tag === 'skinnedMesh' ? 'skinned' : 'mesh');
        const xform = [];
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? parentPosExpr;
        if (pos) xform.push(`pos: ${pos}`);
        if (attrs.has('rotation')) {
          const r = lowerRotationAttr(ts, attrs.get('rotation'), sf, ctx);
          xform.push(`${r.key}: ${r.expr}`);
        }
        if (attrs.has('scale')) xform.push(`scale: ${attrs.get('scale').rawText}`);
        if (attrs.has('castShadow')) xform.push(`castShadow: ${attrs.get('castShadow').rawText}`);
        if (attrs.has('receiveShadow')) xform.push(`receiveShadow: ${attrs.get('receiveShadow').rawText}`);
        if (attrs.has('visible')) xform.push(`visible: ${attrs.get('visible').rawText}`);
        if (attrs.has('renderOrder')) xform.push(`renderOrder: ${attrs.get('renderOrder').rawText}`);
        if (attrs.has('layers')) xform.push(`layerMask: ((1 << (${attrs.get('layers').rawText})) >>> 0)`);
        if (tag === 'skinnedMesh') {
          const skel = attrs.get('skeleton')?.rawText;
          xform.push(skel ? `skinIndex: scene.addSkin(${skel})` : `skinIndex: 0`);
          state.hasPreSkin = true;
        }
        const xformArg = xform.length > 0 ? `, { ${xform.join(', ')} }` : '';
        state.sceneStmts.push(`scene.add(${JSON.stringify(id)}, ${geomExpr}, ${matExpr}${xformArg});`);
        if (state.addedMeshIds) state.addedMeshIds.push(id);
        if (reflectorAttrs) {
          const mOpts = [`objectId: ${JSON.stringify(id)}`];
          if (pos) mOpts.push(`pos: ${pos}`);
          if (reflectorAttrs.has('resolution')) mOpts.push(`textureWidth: ${reflectorAttrs.get('resolution').rawText}`, `textureHeight: ${reflectorAttrs.get('resolution').rawText}`);
          if (reflectorAttrs.has('roughness')) mOpts.push(`roughness: ${reflectorAttrs.get('roughness').rawText}`);
          if (reflectorAttrs.has('mirror')) mOpts.push(`reflectivity: ${reflectorAttrs.get('mirror').rawText}`);
          state.readyStmts.push(`viewer.addPlanarMirror(${JSON.stringify(id)}, { ${mOpts.join(', ')} });`);
        }
        if (attrs.has('ref')) {
          const refText = attrs.get('ref').rawText;
          state.sceneStmts.push(`if (${refText} && typeof ${refText} === 'object') ${refText}.current = { id: ${JSON.stringify(id)}, position: { x: 0, y: 0, z: 0 }, rotation: { x: 0, y: 0, z: 0 }, scale: { x: 1, y: 1, z: 1 } };`);
          state.trackedRefs.push(refText);
        }
        if (nestedDecals.length > 0) emitNodes(nestedDecals, pos, parentGroupVars);
        state.stats.r3fLowered++;
        continue;
      }

      // 15. R3F `<instancedMesh>`
      if (tag === 'instancedMesh') {
        addImport(ctx, '@gelatin/engine', 'packCompactScatter');
        let geomExpr = null;
        let matExpr = '{}';
        for (const sub of children) {
          const subOpen = getJsxOpening(ts, sub);
          if (!subOpen) continue;
          const subTag = getTagNameText(ts, subOpen.tagName, sf);
          const { attrs: subAttrs } = getJsxAttrsMap(ts, subOpen, sf);
          if (R3F_GEOM_TAGS.has(subTag)) geomExpr = lowerR3fGeometryTag(ts, subTag, subAttrs, sf, ctx);
          else if (R3F_MAT_TAGS.has(subTag)) matExpr = lowerR3fMaterialTag(ts, subTag, subAttrs, sf, ctx, threeBindings, state.canvasHints);
        }
        const args = extractArrayElements(ts, attrs.get('args')?.exprNode, sf);
        if (!geomExpr) {
          if (args && args[0] && args[0] !== 'null' && args[0] !== 'undefined') geomExpr = args[0];
          else { addImport(ctx, '@gelatin/engine', 'bevelBox'); geomExpr = 'bevelBox(1, 1, 1, 0)'; }
        }
        if (matExpr === '{}' && args && args[1] && args[1] !== 'null' && args[1] !== 'undefined') matExpr = args[1];
        const count = args?.[2] ?? attrs.get('count')?.rawText ?? '1';
        const id = attrs.get('name')?.stringValue ?? nextId('instanced');
        state.sceneStmts.push(
          `scene.addScatter(${JSON.stringify(id)}, ${geomExpr}, ${matExpr}, packCompactScatter(Array.from({ length: ${count} }, () => ({ pos: [0, 0, 0] }))));`,
        );
        state.stats.r3fLowered++;
        continue;
      }

      // 16. R3F `<group>`
      if (tag === 'group') {
        const groupPos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? parentPosExpr;
        emitNodes(children, groupPos, parentGroupVars);
        state.stats.r3fLowered++;
        continue;
      }

      // 17. R3F `<primitive object={...} />`
      if (tag === 'primitive') {
        const objExpr = attrs.get('object')?.rawText ?? 'null';
        const pos = lowerVec3Attr(ts, attrs.get('position'), sf) ?? parentPosExpr;
        const id = attrs.get('name')?.stringValue ?? nextId('primitive');
        state.sceneStmts.push(
          `if (${objExpr}?.scene?.objects) { for (const _o of ${objExpr}.scene.objects) scene.add(_o.id ?? ${JSON.stringify(id)}, _o.mesh, _o.material, ${pos ? `{ ..._o.transform, pos: ${pos} }` : '_o.transform'}); }`,
        );
        state.stats.r3fLowered++;
        continue;
      }

      // 18. Same-file lowered R3F helper component (e.g., `<BoxScene />`)
      if (helperComponents.has(tag)) {
        const comp = helperComponents.get(tag);
        const propEntries = [];
        for (const [k, a] of attrs.entries()) {
          if (k === 'key') continue;
          propEntries.push(`${k}: ${a.rawText}`);
        }
        const propsArg = propEntries.length > 0 ? `{ ${propEntries.join(', ')} }` : '{}';
        const awaitPfx = comp.isAsync ? 'await ' : '';
        if (comp.isAsync) state.hasAsyncPopulate = true;
        if (comp.hasPreSkin) state.hasPreSkin = true;
        state.sceneStmts.push(`${awaitPfx}populate_${tag}(scene, ${propsArg}, _registerTick);`);
        state.stats.r3fLowered++;
        continue;
      }
    }
  };

  emitNodes(nodes);
}

function buildObjectLiteral(entriesObj) {
  const parts = [];
  for (const [k, v] of Object.entries(entriesObj)) {
    if (v === undefined || v === null) continue;
    parts.push(`${k}: ${v}`);
  }
  return `{ ${parts.join(', ')} }`;
}

/**
 * Tier-1 React Three Fiber / Drei / R3F-Postprocessing / R3F-Rapier JSX/TSX Lowerer.
 * Shared contract: `lowerR3fDrei(ctx)`.
 */
export function lowerR3fDrei(ctx) {
  const { sourceFile, ts } = ctx;
  const info = collectR3fImports(sourceFile, ts);
  const stats = {
    canvasLowered: 0,
    r3fLowered: 0,
    dreiLowered: 0,
    postfxLowered: 0,
    rapierLowered: 0,
    hooksLowered: 0,
  };

  if (!info.hasAny) {
    // Also detect files that only use R3F intrinsic JSX tags (`<mesh>`, `<boxGeometry>`, etc.) with zero imports
    let hasIntrinsicJsx = false;
    const quickScan = (n) => {
      if (hasIntrinsicJsx) return;
      const open = getJsxOpening(ts, n);
      if (open && R3F_INTRINSIC_TAGS.has(getTagNameText(ts, open.tagName, sourceFile))) {
        hasIntrinsicJsx = true;
        return;
      }
      ts.forEachChild(n, quickScan);
    };
    quickScan(sourceFile);
    if (!hasIntrinsicJsx) return stats;
  }

  const threeBindings = getThreeBindingInfo(sourceFile, ts);
  const canvasLocalNames = new Set();
  const useFrameNames = new Set();
  const useThreeNames = new Set();
  const useLoaderNames = new Set();
  const useGltfNames = new Set();
  const useTextureNames = new Set();
  const useVideoTextureNames = new Set();

  for (const [local, imported] of info.r3f.entries()) {
    if (imported === 'Canvas') canvasLocalNames.add(local);
    else if (imported === 'useFrame') useFrameNames.add(local);
    else if (imported === 'useThree') useThreeNames.add(local);
    else if (imported === 'useLoader') useLoaderNames.add(local);
  }
  for (const [local, imported] of info.drei.entries()) {
    if (imported === 'useGLTF') useGltfNames.add(local);
    else if (imported === 'useTexture') useTextureNames.add(local);
    else if (imported === 'useVideoTexture') useVideoTextureNames.add(local);
  }

  // Register R3F/Drei/Postprocessing/Rapier modules for import stripping in index.mjs
  if (!ctx.extraRemoveModules) ctx.extraRemoveModules = [];
  ctx.extraRemoveModules.push(
    /^@react-three\/fiber(?:\/|$)/,
    /^@react-three\/drei(?:\/|$)/,
    /^@react-three\/postprocessing(?:\/|$)/,
    /^@react-three\/rapier(?:\/|$)/,
  );

  // Detect whether this file has any `<Canvas>` element
  const canvasNodes = [];
  const findCanvases = (node) => {
    const open = getJsxOpening(ts, node);
    if (open) {
      const tag = getTagNameText(ts, open.tagName, sourceFile);
      if (canvasLocalNames.has(tag)) {
        canvasNodes.push(node);
        return;
      }
    }
    ts.forEachChild(node, findCanvases);
  };
  findCanvases(sourceFile);

  // Identify same-file React scene sub-components whose JSX return is an R3F primitive tree (no `<Canvas>` inside)
  const helperComponents = new Map(); // name -> { fnNode, returnJsx, useFrameCalls }
  const collectHelpers = (node) => {
    let fnName = null;
    let fnNode = null;
    if (ts.isFunctionDeclaration(node) && node.name && node.body) {
      fnName = node.name.text;
      fnNode = node;
    } else if (
      ts.isVariableStatement(node) &&
      node.declarationList.declarations.length === 1 &&
      ts.isIdentifier(node.declarationList.declarations[0].name) &&
      node.declarationList.declarations[0].initializer &&
      (ts.isArrowFunction(node.declarationList.declarations[0].initializer) ||
        ts.isFunctionExpression(node.declarationList.declarations[0].initializer))
    ) {
      fnName = node.declarationList.declarations[0].name.text;
      fnNode = node.declarationList.declarations[0].initializer;
    }

    if (fnName && fnNode && /^[A-Z]/.test(fnName)) {
      let hasCanvasInside = false;
      let r3fReturnJsx = null;
      const frameCallbacks = [];
      const scanBody = (n) => {
        const open = getJsxOpening(ts, n);
        if (open && canvasLocalNames.has(getTagNameText(ts, open.tagName, sourceFile))) {
          hasCanvasInside = true;
        }
        if (ts.isReturnStatement(n) && n.expression) {
          let ret = n.expression;
          while (ts.isParenthesizedExpression(ret)) ret = ret.expression;
          if (ts.isJsxFragment(ret) || isJsxNodeOfR3fTree(ts, ret, info, sourceFile)) {
            r3fReturnJsx = ret;
          }
        }
        if (ts.isCallExpression(n) && ts.isIdentifier(n.expression) && useFrameNames.has(n.expression.text) && n.arguments[0]) {
          frameCallbacks.push(n.arguments[0]);
        }
        ts.forEachChild(n, scanBody);
      };
      if (fnNode.body) scanBody(fnNode.body);
      if (!hasCanvasInside && r3fReturnJsx) {
        helperComponents.set(fnName, { stmtNode: node, fnNode, returnJsx: r3fReturnJsx, frameCallbacks });
      }
    }
    ts.forEachChild(node, collectHelpers);
  };
  collectHelpers(sourceFile);

  let needsGelatinReact = false;
  const reactIdent = info.reactBinding ?? 'React';

  // Helper to lower a sub-component returning R3F primitives into `populate_<Name>(scene, props, registerTick)`
  for (const [compName, comp] of helperComponents.entries()) {
    const subState = {
      ts,
      sf: sourceFile,
      ctx,
      info,
      threeBindings,
      helperComponents,
      counter: 0,
      sceneStmts: [],
      readyStmts: [],
      tickStmts: [],
      trackedRefs: [],
      addedMeshIds: [],
      htmlOverlays: [],
      decalDescs: [],
      areaLightDescs: [],
      hasPreSkin: false,
      physicsInit: null,
      physicsBodyStmts: [],
      canvasHints: { camera: {}, environment: {}, shadows: null, interactive: null, ssr: false, ssao: null, toneMapping: null, drs: null, timestampQueries: null, postFxNotes: [] },
      stats,
    };
    const rootChildren = ts.isJsxFragment(comp.returnJsx) ? comp.returnJsx.children : [comp.returnJsx];
    compileR3fSubtree(rootChildren, subState);
    const paramText = comp.fnNode.parameters?.[0]?.getText(sourceFile) ?? '_props = {}';
    const isExported = Boolean(comp.stmtNode.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword));
    const exportKw = isExported ? 'export ' : '';

    // Preserve local non-hook / lowered hook declarations (e.g., `const meshRef = useRef(null)`, `useThree((s) => s.camera)`) via AST before `return`
    const preambleLines = [];
    let isAsyncHelper = false;
    if (comp.fnNode.body && ts.isBlock(comp.fnNode.body)) {
      for (const st of comp.fnNode.body.statements) {
        if (ts.isReturnStatement(st)) break;
        // Skip raw `useFrame(...)` calls (already lowered into `registerTick`)
        if (ts.isExpressionStatement(st) && ts.isCallExpression(st.expression) && ts.isIdentifier(st.expression.expression) && useFrameNames.has(st.expression.expression.text)) {
          continue;
        }
        const stStart = st.getStart(sourceFile);
        const stText = st.getText(sourceFile);
        const localPatch = new PatchSet(stText);
        const rewriteStNode = (n) => {
          if (ts.isCallExpression(n)) {
            const callee = n.expression;
            const cName = ts.isIdentifier(callee)
              ? callee.text
              : (ts.isPropertyAccessExpression(callee) && ts.isIdentifier(callee.expression) && callee.expression.text === reactIdent ? callee.name.text : null);
            const args = n.arguments ?? [];
            let rep = null;
            if (cName === 'useRef') {
              rep = `{ current: ${args[0] ? args[0].getText(sourceFile) : 'null'} }`;
            } else if (cName === 'useMemo' && args[0] && (ts.isArrowFunction(args[0]) || ts.isFunctionExpression(args[0]))) {
              rep = `(${args[0].getText(sourceFile)})()`;
            } else if (cName && useGltfNames.has(cName) && args[0]) {
              addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
              isAsyncHelper = true;
              rep = `await loadGLB(${args[0].getText(sourceFile)})`;
            } else if (cName && useTextureNames.has(cName) && args[0]) {
              rep = args[0].getText(sourceFile);
            } else if (cName && useVideoTextureNames.has(cName) && args[0]) {
              const vUrl = args[0].getText(sourceFile);
              rep = `((_v) => { if (_v) { _v.src = ${vUrl}; _v.loop = true; _v.muted = true; _v.crossOrigin = 'anonymous'; } return { source: _v, dynamic: true, isVideoTexture: true, attach: (viewer) => viewer.createExternalTexture(_v, { autoUpdate: true }) }; })(typeof document !== 'undefined' ? document.createElement('video') : null)`;
            } else if (cName && useLoaderNames.has(cName) && args.length >= 2) {
              const loaderText = args[0].getText(sourceFile);
              const urlText = args[1].getText(sourceFile);
              if (/GLTF/i.test(loaderText)) {
                addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
                isAsyncHelper = true;
                rep = `await loadGLB(${urlText})`;
              } else if (/KTX2/i.test(loaderText)) {
                // Native compressed GPU `.ktx2` URL passthrough (0 uncompressed CPU expansion!)
                rep = urlText;
              } else {
                rep = urlText;
              }
            } else if (cName && useThreeNames.has(cName)) {
              rep = args[0]
                ? `(${args[0].getText(sourceFile)})({ camera: null, gl: null, size: { width: 0, height: 0 }, viewer: null })`
                : `{ camera: null, gl: null, size: { width: 0, height: 0 }, viewer: null }`;
            }
            if (rep !== null) {
              localPatch.replace(n.getStart(sourceFile) - stStart, n.getEnd() - stStart, rep, 'r3f-preamble-hook');
              return;
            }
          }
          ts.forEachChild(n, rewriteStNode);
        };
        rewriteStNode(st);
        preambleLines.push(localPatch.size > 0 ? localPatch.apply() : stText);
      }
    }

    const refSyncLines = [...new Set(subState.trackedRefs)].map(
      (r) => `if (${r}.current?.id) viewer.updateTransform(${r}.current.id, { pos: [${r}.current.position.x, ${r}.current.position.y, ${r}.current.position.z], rot: [${r}.current.rotation.x, ${r}.current.rotation.y, ${r}.current.rotation.z], scale: [${r}.current.scale.x, ${r}.current.scale.y, ${r}.current.scale.z] });`,
    );

    const tickRegs = comp.frameCallbacks.map((cb) => {
      stats.hooksLowered++;
      const rewrittenCb = rewriteUseFrameCallback(ts, cb, sourceFile);
      if (refSyncLines.length === 0) {
        return `if (registerTick) registerTick(${rewrittenCb});`;
      }
      return `if (registerTick) registerTick((dt, elapsedSec, viewer) => { (${rewrittenCb})(dt, elapsedSec, viewer); ${refSyncLines.join(' ')} });`;
    });

    const bodyLines = [
      ...preambleLines,
      ...subState.sceneStmts,
      ...tickRegs,
      ...subState.tickStmts.map((t) => `if (registerTick) registerTick((dt, _t, viewer) => { ${t} });`),
    ];

    const asyncKw = isAsyncHelper ? 'async ' : '';
    if (canvasNodes.length > 0) {
      const fnDef = `${exportKw}${asyncKw}function populate_${compName}(scene, ${paramText}, registerTick) {\n  ${bodyLines.join('\n  ')}\n}`;
      emitPatch(ctx, comp.stmtNode.getStart(sourceFile), comp.stmtNode.getEnd(), fnDef, `r3f-helper-component:${compName}`);
    } else {
      // Standalone exported R3F component file (no `<Canvas>` in this file)
      addImport(ctx, '@gelatin/engine', 'createScene');
      const fnDef = `${exportKw}${asyncKw}function ${compName}(${paramText}) {\n  const scene = createScene();\n  const tickCallbacks = [];\n  const registerTick = (fn) => tickCallbacks.push(fn);\n  ${bodyLines.join('\n  ')}\n  return { scene, onTick: (dt, elapsedSec, viewer) => { for (const fn of tickCallbacks) fn(dt, elapsedSec, viewer); } };\n}`;
      emitPatch(ctx, comp.stmtNode.getStart(sourceFile), comp.stmtNode.getEnd(), fnDef, `r3f-standalone-component:${compName}`);
    }
    comp.isAsync = isAsyncHelper;
    comp.hasPreSkin = subState.hasPreSkin;
  }

  // Lower each `<Canvas ...>...</Canvas>` into idiomatic `<GelatinCanvas ... />`
  for (const canvasNode of canvasNodes) {
    needsGelatinReact = true;
    addImport(ctx, '@gelatin/engine', 'createScene');
    addImport(ctx, '@gelatin/engine/react', 'createGelatinReact');
    if (!info.reactBinding) {
      addImport(ctx, 'react', 'default:React');
    }

    const open = getJsxOpening(ts, canvasNode);
    const { attrs } = getJsxAttrsMap(ts, open, sourceFile);
    const children = getJsxChildren(ts, canvasNode);

    const state = {
      ts,
      sf: sourceFile,
      ctx,
      info,
      threeBindings,
      helperComponents,
      counter: 0,
      sceneStmts: [],
      readyStmts: [],
      tickStmts: [],
      trackedRefs: [],
      addedMeshIds: [],
      htmlOverlays: [],
      decalDescs: [],
      areaLightDescs: [],
      hasPreSkin: false,
      physicsInit: null,
      physicsBodyStmts: [],
      canvasHints: {
        camera: {},
        environment: {},
        shadows: null,
        interactive: null,
        ssr: false,
        ssao: null,
        toneMapping: null,
        drs: null,
        timestampQueries: null,
        postFxNotes: [],
      },
      stats,
    };

    // Extract `<Canvas>` top-level props
    const passthroughProps = [];
    let maxDpr = null;
    let continuous = null;
    let antialias = null;

    for (const [k, a] of attrs.entries()) {
      if (k === 'shadows') {
        state.canvasHints.shadows = a.rawText === 'false' ? 'false' : 'true';
      } else if (k === 'dpr') {
        const elems = extractArrayElements(ts, a.exprNode, sourceFile);
        maxDpr = elems && elems.length > 0 ? elems[elems.length - 1] : a.rawText;
      } else if (k === 'frameloop') {
        continuous = a.stringValue === 'demand' ? 'false' : 'true';
      } else if (k === 'camera' && a.exprNode) {
        const pos = extractObjectPropText(ts, a.exprNode, 'position', sourceFile);
        const fov = extractObjectPropText(ts, a.exprNode, 'fov', sourceFile);
        const near = extractObjectPropText(ts, a.exprNode, 'near', sourceFile);
        const far = extractObjectPropText(ts, a.exprNode, 'far', sourceFile);
        if (pos) state.canvasHints.camera.eye = pos;
        if (fov) state.canvasHints.camera.fovDeg = fov;
        if (near) state.canvasHints.camera.near = near;
        if (far) state.canvasHints.camera.far = far;
      } else if (k === 'gl' && a.exprNode) {
        const aa = extractObjectPropText(ts, a.exprNode, 'antialias', sourceFile);
        if (aa) antialias = aa;
        const tsTrack = extractObjectPropText(ts, a.exprNode, 'trackTimestamp', sourceFile) ?? extractObjectPropText(ts, a.exprNode, 'timestampQueries', sourceFile);
        if (tsTrack === 'true') state.canvasHints.timestampQueries = 'true';
      } else if (k === 'timestampQueries') {
        state.canvasHints.timestampQueries = a.rawText === 'false' ? 'false' : 'true';
      } else if (k === 'drs') {
        state.canvasHints.drs = a.rawText === 'false' ? 'false' : 'true';
      } else if (k === 'className' || k === 'style' || k === 'id' || k === 'aria-label' || k === 'role' || k === 'title') {
        passthroughProps.push(a.kind === 'string' ? `${k}=${a.rawText}` : `${k}={${a.rawText}}`);
      }
    }

    compileR3fSubtree(children, state);

    const hasTicks = state.tickStmts.length > 0 || state.sceneStmts.some((s) => s.includes('_registerTick'));
    const sceneFactoryLines = [
      `const scene = createScene(${state.canvasHints.environment.preset ? `{ preset: ${state.canvasHints.environment.preset} }` : ''});`,
    ];
    if (hasTicks) {
      sceneFactoryLines.push(`const _ticks = [];`);
      sceneFactoryLines.push(`const _registerTick = (fn) => _ticks.push(fn);`);
    }
    if (state.physicsInit) {
      sceneFactoryLines.push(state.physicsInit);
      sceneFactoryLines.push(...state.physicsBodyStmts);
    }
    sceneFactoryLines.push(...state.sceneStmts);
    if (hasTicks) {
      sceneFactoryLines.push(`scene.userData = { ...(scene.userData ?? {}), _gelatinTicks: _ticks };`);
    }
    sceneFactoryLines.push(`return scene;`);

    const isAsyncScene = Boolean(state.physicsInit || state.hasAsyncPopulate);
    const sceneProp = `scene={${isAsyncScene ? 'async ' : ''}() => {\n      ${sceneFactoryLines.join('\n      ')}\n    }}`;

    const propsOut = [sceneProp, ...passthroughProps];
    if (Object.keys(state.canvasHints.camera).length > 0) {
      propsOut.push(`camera={${buildObjectLiteral(state.canvasHints.camera)}}`);
    }
    if (Object.keys(state.canvasHints.environment).length > 0) {
      propsOut.push(`environment={${buildObjectLiteral(state.canvasHints.environment)}}`);
    }
    if (state.canvasHints.shadows !== null) propsOut.push(`shadows={${state.canvasHints.shadows}}`);
    if (state.canvasHints.interactive !== null) propsOut.push(`interactive={${state.canvasHints.interactive}}`);
    if (state.canvasHints.ssao !== null) propsOut.push(`ssao={${state.canvasHints.ssao}}`);
    if (state.canvasHints.ssr) propsOut.push(`ssr={true}`);
    if (state.canvasHints.toneMapping !== null) propsOut.push(`toneMapping={${state.canvasHints.toneMapping}}`);
    if (state.canvasHints.timestampQueries !== null) propsOut.push(`timestampQueries={${state.canvasHints.timestampQueries}}`);
    if (state.canvasHints.drs !== null) propsOut.push(`drs={${state.canvasHints.drs}}`);
    if (maxDpr !== null) propsOut.push(`maxDpr={${maxDpr}}`);
    if (continuous !== null) propsOut.push(`continuous={${continuous}}`);
    if (antialias !== null) propsOut.push(`antialias={${antialias}}`);

    if (state.decalDescs.length > 0) {
      state.readyStmts.push(`viewer.renderer?.setDecals?.([${state.decalDescs.join(', ')}]);`);
    }
    if (state.areaLightDescs.length > 0) {
      state.readyStmts.push(`viewer.renderer?.setAreaLights?.([${state.areaLightDescs.join(', ')}]);`);
    }
    if (state.hasPreSkin) {
      state.readyStmts.push(`viewer.renderer?.setPreSkin?.(true);`);
    }

    if (state.readyStmts.length > 0) {
      propsOut.push(`onReady={(viewer) => {\n      ${state.readyStmts.join('\n      ')}\n    }}`);
    }

    const combinedTickLines = [];
    if (hasTicks) {
      combinedTickLines.push(`const _ticks = viewer.renderer?.scene?.userData?._gelatinTicks; if (_ticks) { for (const _fn of _ticks) _fn(dt, elapsedSec, viewer); }`);
    }
    combinedTickLines.push(...state.tickStmts);
    if (state.htmlOverlays.length > 0) {
      for (const ov of state.htmlOverlays) {
        combinedTickLines.push(
          `{ const _el = typeof document !== 'undefined' ? document.getElementById('${ov.id}') : null; if (_el) { const _p = viewer.project(${ov.pos}); _el.style.display = _p.inFront ? 'block' : 'none'; _el.style.transform = \`translate(\${_p.cssX}px, \${_p.cssY}px)\`; } }`,
        );
      }
    }
    if (combinedTickLines.length > 0) {
      propsOut.push(`onTick={(dt, elapsedSec, viewer) => {\n      ${combinedTickLines.join('\n      ')}\n    }}`);
    }

    let replacement = `<GelatinCanvas\n      ${propsOut.join('\n      ')}\n    />`;
    if (state.htmlOverlays.length > 0) {
      const overlayDivs = state.htmlOverlays
        .map((ov) => `<div id="${ov.id}" style={{ position: 'absolute', top: 0, left: 0, pointerEvents: 'none' }}>${ov.innerJsx}</div>`)
        .join('\n      ');
      replacement = `<div style={{ position: 'relative', width: '100%', height: '100%' }}>\n      ${replacement}\n      ${overlayDivs}\n    </div>`;
    }

    if (emitPatch(ctx, canvasNode.getStart(sourceFile), canvasNode.getEnd(), replacement, 'r3f:Canvas->GelatinCanvas')) {
      stats.canvasLowered++;
    }
  }

  // Lower standalone hook calls (`useFrame`, `useThree`, `useLoader`, `useGLTF`, `useTexture`) outside already-replaced spans
  const lowerHooks = (node) => {
    // `useGLTF.preload(url)` -> `void loadGLB(url)`
    if (
      ts.isCallExpression(node) &&
      ts.isPropertyAccessExpression(node.expression) &&
      ts.isIdentifier(node.expression.expression) &&
      useGltfNames.has(node.expression.expression.text) &&
      node.expression.name.text === 'preload' &&
      node.arguments[0]
    ) {
      addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
      if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), `void loadGLB(${node.arguments[0].getText(sourceFile)})`, 'drei:useGLTF.preload->loadGLB')) {
        stats.hooksLowered++;
        return;
      }
    }

    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression)) {
      const fnName = node.expression.text;
      const args = node.arguments ?? [];

      if (useGltfNames.has(fnName) && args[0]) {
        addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
        const url = args[0].getText(sourceFile);
        const rep = `loadGLB(${url})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'drei:useGLTF->loadGLB')) {
          stats.hooksLowered++;
          return;
        }
      }

      if (useTextureNames.has(fnName) && args[0]) {
        const argText = args[0].getText(sourceFile);
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), argText, 'drei:useTexture->urlOrMap')) {
          stats.hooksLowered++;
          return;
        }
      }

      if (useVideoTextureNames.has(fnName) && args[0]) {
        const vUrl = args[0].getText(sourceFile);
        const rep = `((_v) => { if (_v) { _v.src = ${vUrl}; _v.loop = true; _v.muted = true; _v.crossOrigin = 'anonymous'; } return { source: _v, dynamic: true, isVideoTexture: true, attach: (viewer) => viewer.createExternalTexture(_v, { autoUpdate: true }) }; })(typeof document !== 'undefined' ? document.createElement('video') : null)`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'drei:useVideoTexture->createExternalTexture')) {
          stats.hooksLowered++;
          return;
        }
      }

      if (useLoaderNames.has(fnName) && args.length >= 2) {
        const loaderText = args[0].getText(sourceFile);
        const urlText = args[1].getText(sourceFile);
        let rep;
        if (/GLTF/i.test(loaderText)) {
          addImport(ctx, '@gelatin/engine/gltf', 'loadGLB');
          rep = `loadGLB(${urlText})`;
        } else if (/KTX2/i.test(loaderText)) {
          // Native compressed GPU `.ktx2` URL passthrough (0 uncompressed CPU decode!)
          rep = urlText;
        } else if (/RGBE|EXR|HDR/i.test(loaderText)) {
          rep = `{ hdriUrl: ${urlText} }`;
        } else {
          rep = urlText;
        }
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'r3f:useLoader')) {
          stats.hooksLowered++;
          return;
        }
      }

      if (useThreeNames.has(fnName)) {
        needsGelatinReact = true;
        addImport(ctx, '@gelatin/engine/react', 'createGelatinReact');
        if (!info.reactBinding) addImport(ctx, 'react', 'default:React');
        const rep = args[0]
          ? `(${args[0].getText(sourceFile)})({ camera: null, gl: null, size: { width: 0, height: 0 }, viewer: null })`
          : `{ camera: null, gl: null, size: { width: 0, height: 0 }, viewer: null }`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'r3f:useThree')) {
          stats.hooksLowered++;
          return;
        }
      }

      if (useFrameNames.has(fnName) && args[0]) {
        const cb = rewriteUseFrameCallback(ts, args[0], sourceFile);
        const rep = `/* gelatin onTick callback */ (${cb})`;
        if (emitPatch(ctx, node.getStart(sourceFile), node.getEnd(), rep, 'r3f:useFrame->onTick')) {
          stats.hooksLowered++;
          return;
        }
      }
    }

    ts.forEachChild(node, lowerHooks);
  };
  lowerHooks(sourceFile);

  // Inject `const { GelatinCanvas, useGelatinViewer } = createGelatinReact(React);` right before first non-import statement
  // (guaranteed outside every removed import line span in `planImportEdits`!)
  if (needsGelatinReact) {
    let insertPos = sourceFile.getEnd();
    for (const stmt of sourceFile.statements) {
      if (!ts.isImportDeclaration(stmt)) {
        insertPos = stmt.getStart(sourceFile);
        break;
      }
    }
    const eol = /\r\n/.test(sourceFile.getFullText()) ? '\r\n' : '\n';
    const bindingDecl = `const { GelatinCanvas, useGelatinViewer } = createGelatinReact(${reactIdent});${eol}${eol}`;
    emitInsert(ctx, insertPos, bindingDecl, 'r3f:bind-createGelatinReact');
  }

  return stats;
}
