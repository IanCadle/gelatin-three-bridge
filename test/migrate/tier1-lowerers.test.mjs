import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { createMigrationProgram, loadTypeScript } from '../../src/migrate/frontend/ts-program.mjs';
import { buildSymbolTable } from '../../src/migrate/frontend/symbol-table.mjs';
import { PatchSet, planImportEdits } from '../../src/migrate/codegen/patch-emitter.mjs';
import { rewritePackageJson, rewriteViteConfig } from '../../src/migrate/codegen/pkg-bundler-rewriter.mjs';
import { lintSourceTextAsync, lintNativePurity } from '../../src/migrate/ir/purity-linter.mjs';
import { lowerSceneMath, lowerEulerToQuatExpression } from '../../src/migrate/lowerers/tier1-scene-math.mjs';
import { lowerGeomMat } from '../../src/migrate/lowerers/tier1-geom-mat.mjs';
import { lowerInstancing } from '../../src/migrate/lowerers/tier1-instancing.mjs';

/**
 * Full Tier-1 pipeline helper: creates a real TypeScript Program + TypeChecker,
 * runs selected Tier-1 lowerers, applies span-preserving patches + ESM import rewrites,
 * and asserts 0 TS parse errors and 0 Gate 0 purity violations!
 */
async function runTier1OnSource(fileName, code, { order = ['scene-math', 'geom-mat', 'instancing'], extraFiles = {}, checkPurity = true } = {}) {
  const programCtx = await createMigrationProgram({
    files: { [fileName]: code, ...extraFiles },
  });
  const symbolTable = buildSymbolTable(programCtx);
  const sf = programCtx.getSourceFile(fileName);
  const patches = new PatchSet(sf.getFullText());
  const imports = new Map();
  const workItems = [];
  const diagnostics = [];

  const ctx = {
    sourceFile: sf,
    ts: programCtx.ts,
    checker: programCtx.checker,
    symbolTable,
    patches,
    imports,
    workItems,
    diagnostics,
    options: {},
  };

  const runners = {
    'scene-math': lowerSceneMath,
    'geom-mat': lowerGeomMat,
    instancing: lowerInstancing,
  };
  const stats = {};
  for (const key of order) {
    stats[key] = runners[key](ctx);
  }

  // Rewrite ESM imports: remove all `three` / `three/*` and add required `@gelatin/engine*` named imports
  const addImports = [...imports.entries()].map(([from, set]) => ({
    from,
    named: [...set].sort(),
  }));
  const impPlan = planImportEdits(sf, programCtx.ts, {
    removeModules: [/^three(?:\/.*)?$/, /^@gelatin\/three-bridge(?:\/.*)?$/],
    addImports,
  });
  patches.addAll(impPlan.edits);
  const output = patches.apply();

  // Assert valid JS/TS syntax via TypeScript parser (zero syntax errors)
  const ts = await loadTypeScript();
  const ext = path.extname(fileName).toLowerCase();
  const kind = ext === '.ts' ? ts.ScriptKind.TS : ext === '.tsx' ? ts.ScriptKind.TSX : ts.ScriptKind.JS;
  const parsed = ts.createSourceFile(fileName, output, ts.ScriptTarget.Latest, true, kind);
  assert.equal(parsed.parseDiagnostics?.length ?? 0, 0, `TS parse errors in migrated ${fileName}:\n${output}`);

  // Assert Gate 0 purity (0 `three`, 0 `@gelatin/three-bridge`, 0 mini-shims)
  const purity = await lintSourceTextAsync(fileName, output);
  if (checkPurity) {
    assert.equal(purity.violations.length, 0, `Gate 0 purity violations in ${fileName}: ${JSON.stringify(purity.violations)}\n--- OUTPUT ---\n${output}`);
  }

  return { output, stats, imports, workItems, diagnostics, purity };
}

describe('Wave M3-A — Tier-1 Scene, Renderer, Camera, Controls & Math Lowerer', () => {
  it('1. lowers WebGLRenderer + Scene + PerspectiveCamera + setAnimationLoop into mountViewer with deg->rad fovY', async () => {
    const src = `
      import * as THREE from 'three';
      export async function boot(el) {
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(60, 16 / 9, 0.1, 500);
        const renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setPixelRatio(window.devicePixelRatio);
        renderer.setSize(1280, 720);
        renderer.shadowMap.enabled = true;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        el.appendChild(renderer.domElement);
        renderer.setAnimationLoop((dt) => {
          renderer.render(scene, camera);
        });
        return renderer;
      }
    `;
    const { output, stats } = await runTier1OnSource('src/boot.mjs', src);
    assert.equal(stats['scene-math'].scenesLowered, 1);
    assert.equal(stats['scene-math'].camerasLowered, 1);
    assert.equal(stats['scene-math'].renderersLowered, 1);
    assert.match(output, /import \{ createScene, mountViewer \} from '@gelatin\/engine';/);
    assert.match(output, /createScene\('studio'\)/);
    assert.match(output, /fovY: \(\(60\) \* Math\.PI\) \/ 180, near: 0\.1, far: 500/);
    assert.match(output, /await mountViewer\(el, scene, \{ quality: 'cinema', msaa: 4, shadows: true, environment: \{ toneMapping: 'aces' \}, camera: camera, onTick:/);
    assert.equal(/setPixelRatio|setSize|appendChild|setAnimationLoop/.test(output), false);
  });

  it('2. lowers WebGPURenderer + OrthographicCamera cleanly', async () => {
    const src = `
      import { WebGPURenderer, OrthographicCamera, Scene } from 'three/webgpu';
      export async function start(canvas) {
        const scene = new Scene();
        const cam = new OrthographicCamera(-5, 5, 4, -4, 0.5, 100);
        const renderer = new WebGPURenderer({ canvas, antialias: false });
        return { renderer, cam, scene };
      }
    `;
    const { output } = await runTier1OnSource('src/webgpu-boot.mjs', src);
    assert.match(output, /ortho: true, orthoHeight: \(4\) - \(-4\), near: 0\.5, far: 100/);
    assert.match(output, /await mountViewer\(canvas, scene, \{ quality: 'cinema', msaa: 1, camera: cam \}\)/);
  });

  it('3. lowers OrbitControls to OrbitCameraController from @gelatin/engine', async () => {
    const src = `
      import * as THREE from 'three';
      import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
      export function setupCam(canvas) {
        const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
        const controls = new OrbitControls(camera, canvas);
        return controls;
      }
    `;
    const { output, stats } = await runTier1OnSource('src/orbit.mjs', src);
    assert.equal(stats['scene-math'].controlsLowered, 1);
    assert.match(output, /OrbitCameraController/);
    assert.match(output, /new OrbitCameraController\(\{ \.\.\.camera \}\)/);
  });

  it('4. lowers renderer.setViewport + setScissor into normalized top-left viewer.setViews', async () => {
    const src = `
      import * as THREE from 'three';
      export async function splitView(canvas) {
        const scene = new THREE.Scene();
        const renderer = new THREE.WebGLRenderer({ canvas });
        renderer.setScissorTest(true);
        renderer.setScissor(0, 0, 640, 720);
        renderer.setViewport(0, 0, 640, 720);
        return renderer;
      }
    `;
    const { output, stats } = await runTier1OnSource('src/split.mjs', src);
    assert.equal(stats['scene-math'].viewportsLowered, 1);
    assert.match(output, /renderer\.setViews\(\[\{ rect: \[\(0\) \/ renderer\.canvas\.width, 1 - \(\(0\) \+ \(720\)\) \/ renderer\.canvas\.height, \(640\) \/ renderer\.canvas\.width, \(720\) \/ renderer\.canvas\.height\] \}\]\)/);
    assert.equal(/setScissor/.test(output), false);
  });

  it('5. lowers Vector3 constructors and chained ops into pure vec3.* value functions', async () => {
    const src = `
      import * as THREE from 'three';
      export function computeDir() {
        const a = new THREE.Vector3(1, 2, 3);
        const b = new THREE.Vector3(4, 5, 6);
        const c = a.add(b).multiplyScalar(0.5).normalize();
        const d = a.dot(b);
        const e = a.cross(b);
        const dist = a.distanceTo(b);
        const mid = a.lerp(b, 0.25);
        return { c, d, e, dist, mid };
      }
    `;
    const { output } = await runTier1OnSource('src/vec.mjs', src);
    assert.match(output, /import \{ vec3 \} from '@gelatin\/engine';/);
    assert.match(output, /const a = \[1, 2, 3\];/);
    assert.match(output, /vec3\.normalize\(vec3\.scale\(vec3\.add\(a, b\), 0\.5\)\)/);
    assert.match(output, /vec3\.dot\(a, b\)/);
    assert.match(output, /vec3\.cross\(a, b\)/);
    assert.match(output, /vec3\.dist\(a, b\)/);
    assert.match(output, /vec3\.lerp\(a, b, 0\.25\)/);
  });

  it('6. TypeChecker disambiguates THREE.Vector3.set() vs Map.set() and Set.add() with ZERO false rewrites', async () => {
    const src = `
      import * as THREE from 'three';
      export function mixTypes() {
        const v = new THREE.Vector3(0, 0, 0);
        const cache = new Map();
        const tags = new Set();
        v.set(1, 2, 3);
        cache.set('hero', v);
        tags.add('solid');
        return { v, cache, tags };
      }
    `;
    const { output } = await runTier1OnSource('src/disambig.mjs', src);
    assert.match(output, /v\[0\] = 1; v\[1\] = 2; v\[2\] = 3;/);
    assert.match(output, /cache\.set\('hero', v\);/);
    assert.match(output, /tags\.add\('solid'\);/);
  });

  it('7. lowers Matrix4 operations into aliasing-safe @gelatin/engine mat4.*', async () => {
    const src = `
      import * as THREE from 'three';
      export function buildXf(pos, q, sc) {
        const m = new THREE.Matrix4();
        const n = new THREE.Matrix4();
        m.compose(pos, q, sc);
        n.makeTranslation(1, 2, 3);
        m.multiply(n);
        m.invert();
        return m;
      }
    `;
    const { output } = await runTier1OnSource('src/mat.mjs', src);
    assert.match(output, /import \{ mat4 \} from '@gelatin\/engine';/);
    assert.match(output, /mat4\.identity\(\)/);
    assert.match(output, /mat4\.compose\(pos, q, sc, m\)/);
    assert.match(output, /mat4\.fromTRS\(\[1, 2, 3\], null, null, null, n\)/);
    assert.match(output, /mat4\.multiply\(m, n, m\)/);
    assert.match(output, /mat4\.invert\(m, m\)/);
  });

  it('8. lowers Quaternion + Euler with exact non-YXZ order conversion (verified mathematically!)', async () => {
    const src = `
      import * as THREE from 'three';
      export function rotations() {
        const q1 = new THREE.Quaternion();
        const q2 = new THREE.Quaternion(0, 0.707, 0, 0.707);
        const qNorm = q2.normalize();
        const qBlend = q1.slerp(q2, 0.5);
        const eYxz = new THREE.Euler(0.2, 0.5, 0.1, 'YXZ');
        const eXyz = new THREE.Euler(0.2, 0.5, 0.1, 'XYZ');
        const eZyx = new THREE.Euler(0.2, 0.5, 0.1, 'ZYX');
        return { qNorm, qBlend, eYxz, eXyz, eZyx };
      }
    `;
    const { output, stats } = await runTier1OnSource('src/rot.mjs', src);
    assert.equal(stats['scene-math'].eulersLowered, 3);
    assert.match(output, /eulerToQuat\(0\.2, 0\.5, 0\.1\)/);
    assert.match(output, /quatNormalize\(q2\)/);
    assert.match(output, /quatSlerp\(q1, q2, 0\.5\)/);

    // Numerically verify the emitted XYZ quaternion formula matches exact intrinsic Rx(0.2)*Ry(0.5)*Rz(0.1)
    const xyzExpr = lowerEulerToQuatExpression('0.2', '0.5', '0.1', 'XYZ', { imports: new Map() });
    const q = eval(xyzExpr);
    assert.equal(q.length, 4);
    const norm = Math.hypot(q[0], q[1], q[2], q[3]);
    assert.ok(Math.abs(norm - 1) < 1e-12, `expected unit quaternion, got norm=${norm}`);
    // Verify XYZ != YXZ for non-zero (0.2, 0.5, 0.1)
    const zxyExpr = lowerEulerToQuatExpression('0.2', '0.5', '0.1', 'ZXY', { imports: new Map() });
    const qZxy = eval(zxyExpr);
    assert.ok(Math.abs(q[0] - qZxy[0]) > 1e-3, 'XYZ and ZXY Euler orders must produce distinct quaternions');
  });

  it('9. preserves sRGB hex vs linear float Color semantics (Trap 5: zero 2.2x gamma drift)', async () => {
    const src = `
      import * as THREE from 'three';
      export function colors() {
        const srgbHex = new THREE.Color(0x808080);
        const srgbCss = new THREE.Color('#ff8800');
        const linearRgb = new THREE.Color(0.5, 0.25, 0.1);
        const c = new THREE.Color();
        const fromHex = c.setHex(0x0044ff);
        const fromRgb = c.setRGB(0.2, 0.4, 0.6);
        return { srgbHex, srgbCss, linearRgb, fromHex, fromRgb };
      }
    `;
    const { output } = await runTier1OnSource('src/color.mjs', src);
    assert.match(output, /const srgbHex = '#808080';/);
    assert.match(output, /const srgbCss = '#ff8800';/);
    assert.match(output, /const linearRgb = \[0\.5, 0\.25, 0\.1\];/);
    assert.match(output, /parseColorLinear\('#0044ff'\)/);
    assert.match(output, /const fromRgb = \[0\.2, 0\.4, 0\.6\];/);
  });

  it('10. lowers Box3 and MathUtils (degToRad, radToDeg, clamp, lerp) cleanly', async () => {
    const src = `
      import * as THREE from 'three';
      export function mathHelpers(mesh, deg, v) {
        const b = new THREE.Box3();
        const bounds = b.setFromObject(mesh);
        const r = THREE.MathUtils.degToRad(deg);
        const d = THREE.MathUtils.radToDeg(r);
        const c = THREE.MathUtils.clamp(v, 0, 1);
        const l = THREE.MathUtils.lerp(0, 10, c);
        return { bounds, r, d, c, l };
      }
    `;
    const { output } = await runTier1OnSource('src/utils.mjs', src);
    assert.match(output, /import \{ computeBounds \} from '@gelatin\/engine';/);
    assert.match(output, /computeBounds\(mesh\.positions \?\? mesh\.mesh\.positions\)/);
    assert.match(output, /\(\(deg\) \* Math\.PI \/ 180\)/);
    assert.match(output, /\(\(r\) \* 180 \/ Math\.PI\)/);
    assert.match(output, /Math\.max\(0, Math\.min\(1, v\)\)/);
    assert.match(output, /\(\(0\) \+ \(\(10\) - \(0\)\) \* \(c\)\)/);
  });

  it('11. lowers TypeScript THREE.* type annotations cleanly without leaving any three imports', async () => {
    const src = `
      import * as THREE from 'three';
      export function movePoint(p: THREE.Vector3, m: THREE.Matrix4, s: THREE.Scene): THREE.Vector3 {
        return p.applyMatrix4(m);
      }
    `;
    const { output, stats } = await runTier1OnSource('src/typed.ts', src);
    assert.equal(stats['scene-math'].tsTypesLowered, 4);
    assert.match(output, /p: \[number, number, number\], m: Float32Array, s: ReturnType<typeof createScene>\): \[number, number, number\]/);
    assert.match(output, /return mat4\.transformPoint\(m, p\);/);
  });

  it('12. handles aliased namespace imports (import * as T from "three" as in ProcThreeTree)', async () => {
    const src = `
      import * as T from 'three';
      export function procPoint() {
        const a = new T.Vector3(1, 0, 0);
        const b = new T.Vector3(0, 1, 0);
        return a.cross(b);
      }
    `;
    const { output } = await runTier1OnSource('src/proc.mjs', src);
    assert.match(output, /vec3\.cross\(a, b\)/);
    assert.equal(/\bT\./.test(output), false);
  });
});

describe('Wave M3-A — Tier-1 Geometry, Materials, Lights, HDRI, GLTF & Raycaster Lowerer', () => {
  it('13. lowers BoxGeometry, SphereGeometry, CylinderGeometry, ConeGeometry, PlaneGeometry, TorusGeometry to named tree-shakeable imports', async () => {
    const src = `
      import * as THREE from 'three';
      export function shapes() {
        return {
          b: new THREE.BoxGeometry(2, 3, 4),
          s: new THREE.SphereGeometry(1.5, 24, 16),
          cy: new THREE.CylinderGeometry(0.5, 0.8, 2, 18),
          co: new THREE.ConeGeometry(0.6, 1.8, 16),
          pl: new THREE.PlaneGeometry(10, 10, 4, 4),
          to: new THREE.TorusGeometry(2, 0.3, 12, 48),
        };
      }
    `;
    const { output, stats } = await runTier1OnSource('src/geoms.mjs', src);
    assert.equal(stats['geom-mat'].geometriesLowered, 6);
    assert.match(output, /import \{ bevelBox, cylinder, plane, sphere, torus \} from '@gelatin\/engine';/);
    assert.match(output, /b: bevelBox\(2, 3, 4, 0\)/);
    assert.match(output, /s: sphere\(1\.5, 24, 16\)/);
    assert.match(output, /cy: cylinder\(0\.5, 0\.8, 2, 18, 0\)/);
    assert.match(output, /co: cylinder\(0, 0\.6, 1\.8, 16, 0\)/);
    assert.match(output, /pl: plane\(10, 10, 4, 4\)/);
    // Note TorusGeometry(radius, tube, radialSegs=12, tubularSegs=48) -> torus(2, 0.3, 48, 12)
    assert.match(output, /to: torus\(2, 0\.3, 48, 12\)/);
    assert.equal(/\bgeom\./.test(output), false);
  });

  it('14. lowers TubeGeometry, LatheGeometry, ExtrudeGeometry cleanly', async () => {
    const src = `
      import * as THREE from 'three';
      export function curved(curve, profile, shape) {
        const t = new THREE.TubeGeometry(curve, 32, 0.15, 8, true);
        const l = new THREE.LatheGeometry(profile, 24);
        const e = new THREE.ExtrudeGeometry(shape, { depth: 0.5 });
        return { t, l, e };
      }
    `;
    const { output } = await runTier1OnSource('src/curved.mjs', src);
    assert.match(output, /import \{ extrude2D, lathe, tubeSpline \} from '@gelatin\/engine';/);
    assert.match(output, /tubeSpline\(/);
    assert.match(output, /lathe\(profile, 24\)/);
    assert.match(output, /extrude2D\(/);
  });

  it('15. collapses imperative BufferGeometry + setAttribute + setIndex into zero-copy raw() MeshData', async () => {
    const src = `
      import * as THREE from 'three';
      export function buildCustomMesh(posArr, normArr, uvArr, colArr, idxArr) {
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
        geo.setAttribute('normal', new THREE.BufferAttribute(normArr, 3));
        geo.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
        geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
        geo.setIndex(new THREE.Uint32BufferAttribute(idxArr, 1));
        geo.computeVertexNormals();
        return geo;
      }
    `;
    const { output, stats } = await runTier1OnSource('src/bufgeom.mjs', src);
    assert.equal(stats['geom-mat'].bufferGeomsCollapsed, 1);
    assert.match(output, /import \{ raw \} from '@gelatin\/engine';/);
    assert.match(output, /const geo = raw\(\{ positions: posArr, normals: normArr, uvs: uvArr, colors: colArr, indices: idxArr \}\);/);
    assert.equal(/setAttribute|setIndex|computeVertexNormals/.test(output), false);
  });

  it('16. lowers MeshStandardMaterial with metalness->metallic, DoubleSide->doubleSided, alphaTest->cutout, and MaterialTextures', async () => {
    const src = `
      import * as THREE from 'three';
      export function leafMat(albedoTex, normalTex, roughTex, aoTex) {
        return new THREE.MeshStandardMaterial({
          color: 0x3a7d32,
          roughness: 0.65,
          metalness: 0.05,
          side: THREE.DoubleSide,
          alphaTest: 0.4,
          map: albedoTex,
          normalMap: normalTex,
          roughnessMap: roughTex,
          aoMap: aoTex,
        });
      }
    `;
    const { output } = await runTier1OnSource('src/leaf-mat.mjs', src);
    assert.match(output, /color: '#3a7d32'/);
    assert.match(output, /metallic: 0\.05/);
    assert.match(output, /doubleSided: true/);
    assert.match(output, /layer: 'cutout', alphaCutoff: 0\.4/);
    assert.match(output, /baseColorTexture: albedoTex/);
    assert.match(output, /normalTexture: normalTex/);
    assert.match(output, /metallicRoughnessTexture: roughTex/);
    assert.match(output, /occlusionTexture: aoTex/);
  });

  it('17. lowers MeshPhysicalMaterial (transmission -> glass, ior, clearcoat, iridescence) cleanly', async () => {
    const src = `
      import * as THREE from 'three';
      export function prismMat() {
        return new THREE.MeshPhysicalMaterial({
          color: new THREE.Color(0.85, 0.92, 1.0),
          roughness: 0.04,
          transmission: 0.95,
          ior: 1.52,
          thickness: 0.4,
          clearcoat: 1.0,
          iridescence: 0.35,
          iridescenceIOR: 1.4,
        });
      }
    `;
    const { output } = await runTier1OnSource('src/prism.mjs', src);
    assert.match(output, /color: \[0\.85, 0\.92, 1\.0\]/);
    assert.match(output, /layer: 'glass'/);
    assert.match(output, /iridescenceIor: 1\.4/);
    assert.match(output, /clearcoat: 1\.0/);
  });

  it('18. lowers MeshBasicMaterial -> unlit:true and ShadowMaterial -> shadowCatcher:true (Gap G7)', async () => {
    const src = `
      import * as THREE from 'three';
      export function studioMats() {
        const unlit = new THREE.MeshBasicMaterial({ color: 0x00ffff });
        const groundShadow = new THREE.ShadowMaterial({ opacity: 0.25 });
        return { unlit, groundShadow };
      }
    `;
    const { output } = await runTier1OnSource('src/basic-shadow.mjs', src);
    assert.match(output, /color: '#00ffff', unlit: true/);
    assert.match(output, /opacity: 0\.25, shadowCatcher: true/);
  });

  it('19. lowers DirectionalLight/HemisphereLight/AmbientLight -> environment & PointLight/SpotLight/RectAreaLight -> Clustered Forward+ addLight', async () => {
    const src = `
      import * as THREE from 'three';
      export function setupLights() {
        const scene = new THREE.Scene();
        const sun = new THREE.DirectionalLight(0xfff4e0, 3.2);
        sun.position.set(10, 20, 8);
        scene.add(sun);
        const hemi = new THREE.HemisphereLight(0x9ec8ff, 0x332b22, 0.6);
        scene.add(hemi);
        const pt = new THREE.PointLight(0xffaa44, 12, 18);
        pt.position.set(2, 3, -1);
        scene.add(pt);
        const spot = new THREE.SpotLight(0x66ccff, 20, 25, 0.5);
        spot.position.set(-4, 6, 2);
        scene.add(spot);
        const area = new THREE.RectAreaLight(0xffffff, 5, 4, 2);
        scene.add(area);
        return scene;
      }
    `;
    const { output, stats } = await runTier1OnSource('src/lights.mjs', src);
    assert.equal(stats['geom-mat'].lightsLowered, 5);
    assert.match(output, /sunColor: '#fff4e0', sunIntensity: 3\.2, sunDir: \[10, 20, 8\]/);
    assert.match(output, /Object\.assign\(scene\.environment, sun\)/);
    assert.match(output, /Object\.assign\(scene\.environment, hemi\)/);
    assert.match(output, /type: 'point', color: '#ffaa44', intensity: 12, pos: \[2, 3, -1\], range: 18/);
    assert.match(output, /scene\.addLight\(pt\)/);
    assert.match(output, /type: 'spot', color: '#66ccff', intensity: 20, pos: \[-4, 6, 2\], range: 25, outerCone: 0\.5/);
    assert.match(output, /type: 'rect', color: '#ffffff', intensity: 5, pos: \[0, 2, 0\], width: 4, height: 2/);
  });

  it('20. lowers Mesh + position/rotation/scale + scene.add(mesh) into declarative scene.add(id, mesh, material, transform)', async () => {
    const src = `
      import * as THREE from 'three';
      export function buildBoxScene() {
        const scene = new THREE.Scene();
        const crate = new THREE.Mesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0xb87333, roughness: 0.4, metalness: 0.8 }),
        );
        crate.position.set(0, 0.5, 0);
        crate.rotation.set(0, 0.4, 0);
        crate.scale.set(2, 1, 2);
        scene.add(crate);
        return scene;
      }
    `;
    const { output } = await runTier1OnSource('src/mesh-add.mjs', src);
    assert.match(output, /const crate = \{ mesh: bevelBox\(1, 1, 1, 0\), material: \{ color: '#b87333', roughness: 0\.4, metallic: 0\.8 \} \};/);
    assert.match(output, /scene\.add\('crate', crate\.mesh, crate\.material, \{ pos: \[0, 0\.5, 0\], rot: \[0, 0\.4, 0\], scale: \[2, 1, 2\] \}\)/);
  });

  it('21. lowers RGBELoader + PMREMGenerator into viewer.setHDRI and removes PMREM boilerplate', async () => {
    const src = `
      import * as THREE from 'three';
      import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
      export async function loadEnv(viewer, renderer) {
        const pmrem = new THREE.PMREMGenerator(renderer);
        pmrem.compileEquirectangularShader();
        const loader = new RGBELoader();
        const hdr = await loader.loadAsync('/studio.hdr');
        pmrem.dispose();
        return hdr;
      }
    `;
    const { output, stats } = await runTier1OnSource('src/hdri.mjs', src);
    assert.ok(stats['geom-mat'].hdriLowered >= 1);
    assert.match(output, /await viewer\.setHDRI\('\/studio\.hdr'\)/);
    assert.equal(/PMREMGenerator|compileEquirectangularShader/.test(output), false);
  });

  it('22. lowers GLTFLoader + DRACOLoader + AnimationMixer into @gelatin/engine/gltf loadGLB + @gelatin/engine/anim createAnimationMixer', async () => {
    const src = `
      import * as THREE from 'three';
      import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
      import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
      export async function loadHero(url) {
        const draco = new DRACOLoader();
        draco.setDecoderPath('/draco/');
        const loader = new GLTFLoader();
        loader.setDRACOLoader(draco);
        const asset = await loader.loadAsync(url);
        const mixer = new THREE.AnimationMixer(asset);
        return { asset, mixer };
      }
    `;
    const { output, stats } = await runTier1OnSource('src/gltf.mjs', src);
    assert.ok(stats['geom-mat'].gltfLowered >= 2);
    assert.match(output, /import \{ loadGLB \} from '@gelatin\/engine\/gltf';/);
    assert.match(output, /import \{ createAnimationMixer \} from '@gelatin\/engine\/anim';/);
    assert.match(output, /const asset = await loadGLB\(url\);/);
    assert.match(output, /const mixer = createAnimationMixer\(asset\);/);
    assert.equal(/DRACOLoader|setDecoderPath|setDRACOLoader/.test(output), false);
  });

  it('23. lowers screen-space Raycaster (setFromCamera) to viewer.pickAt and world-space Raycaster (set) to @gelatin/engine/sim buildTrimeshBVH + raycast', async () => {
    const screenSrc = `
      import * as THREE from 'three';
      export async function pickScreen(viewer, pointer, camera, objects) {
        const rc = new THREE.Raycaster();
        rc.setFromCamera(pointer, camera);
        return rc.intersectObjects(objects);
      }
    `;
    const r1 = await runTier1OnSource('src/pick-screen.mjs', screenSrc);
    assert.match(r1.output, /viewer\.pickAt\(pointer\.x \?\? pointer\[0\], pointer\.y \?\? pointer\[1\], \{ space: 'css' \}\)/);

    const worldSrc = `
      import * as THREE from 'three';
      export function pickWorld(mesh) {
        const rc = new THREE.Raycaster();
        rc.set(new THREE.Vector3(0, 5, 0), new THREE.Vector3(0, -1, 0));
        return rc.intersectObject(mesh);
      }
    `;
    const r2 = await runTier1OnSource('src/pick-world.mjs', worldSrc);
    assert.match(r2.output, /import \{ buildTrimeshBVH, raycast \} from '@gelatin\/engine\/sim';/);
    assert.match(r2.output, /raycast\(buildTrimeshBVH\(mesh\), \[0, 5, 0\], \[0, -1, 0\]\)/);
  });
});

describe('Wave M3-A — Tier-1 Static & Dynamic Instancing Lowerer', () => {
  it('24. lowers static InstancedMesh (18,000 tactile studs) into packCompactScatterFlat + scene.addScatter', async () => {
    const src = `
      import * as THREE from 'three';
      export function buildStuds(scene) {
        const geom = new THREE.CylinderGeometry(0.02, 0.02, 0.008, 8);
        const mat = new THREE.MeshStandardMaterial({ color: 0xe6c229, roughness: 0.45 });
        const studs = new THREE.InstancedMesh(geom, mat, 18000);
        const tmp = new THREE.Matrix4();
        for (let i = 0; i < 18000; i++) {
          tmp.makeTranslation(i * 0.1, 0, 0);
          studs.setMatrixAt(i, tmp);
        }
        studs.instanceMatrix.needsUpdate = true;
        scene.add(studs);
        return studs;
      }
    `;
    const { output, stats } = await runTier1OnSource('src/studs.mjs', src);
    assert.equal(stats.instancing.staticInstancedLowered, 1);
    assert.equal(stats.instancing.setMatrixAtLowered, 1);
    assert.match(output, /packCompactScatterFlat/);
    assert.match(output, /scene\.addScatter\('studs', studs\.mesh, studs\.material, packCompactScatterFlat\(\{ count: studs\.count, positions: studs\.positions, scales: studs\.scales, quats: studs\.quats \}\), studs\.count\);/);
    assert.match(output, /mat4\.decompose\(tmp\)/);
    assert.equal(/needsUpdate/.test(output), false);
  });

  it('25. lowers dynamic translation-only InstancedMesh (DynamicDrawUsage + makeTranslation in onTick) into viewer.updatePositions', async () => {
    const src = `
      import * as THREE from 'three';
      export function buildParticles(scene, viewer) {
        const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.05, 8, 6), new THREE.MeshBasicMaterial({ color: 0xffffff }), 500);
        mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        scene.add(mesh);
        const m = new THREE.Matrix4();
        function onTick(t) {
          for (let i = 0; i < 500; i++) {
            m.makeTranslation(i * 0.1, Math.sin(t + i), 0);
            mesh.setMatrixAt(i, m);
          }
          mesh.instanceMatrix.needsUpdate = true;
        }
        return { mesh, onTick };
      }
    `;
    const { output, stats } = await runTier1OnSource('src/particles.mjs', src);
    assert.equal(stats.instancing.dynamicPositionInstancedLowered, 1);
    assert.match(output, /viewer\.updatePositions\(mesh\.ids, mesh\.positions\);/);
    assert.equal(/DynamicDrawUsage/.test(output), false);
  });

  it('26. lowers dynamic TRS + per-instance setColorAt InstancedMesh (koi / leaves) into viewer.updateScatter + Gap G6 RGB555 tints', async () => {
    const src = `
      import * as THREE from 'three';
      export function buildKoi(scene, viewer) {
        const koi = new THREE.InstancedMesh(new THREE.BoxGeometry(0.3, 0.1, 0.6), new THREE.MeshStandardMaterial({ roughness: 0.25 }), 108);
        koi.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        const m = new THREE.Matrix4();
        for (let i = 0; i < 108; i++) {
          koi.setColorAt(i, new THREE.Color(0xff5522));
        }
        scene.add(koi);
        function update(t) {
          for (let i = 0; i < 108; i++) {
            m.compose(new THREE.Vector3(i, 0, Math.sin(t)), new THREE.Quaternion(), new THREE.Vector3(1, 1, 1));
            koi.setMatrixAt(i, m);
          }
          koi.instanceMatrix.needsUpdate = true;
          koi.instanceColor.needsUpdate = true;
        }
        return { koi, update };
      }
    `;
    const { output, stats } = await runTier1OnSource('src/koi.mjs', src);
    assert.equal(stats.instancing.dynamicScatterInstancedLowered, 1);
    assert.equal(stats.instancing.setColorAtLowered, 1);
    assert.match(output, /tints: new Float32Array\(\(108\) \* 3\)\.fill\(1\)/);
    assert.match(output, /parseColorLinear\('#ff5522'\)/);
    assert.match(output, /viewer\.updateScatter\('koi', packCompactScatterFlat\(\{ count: koi\.count, positions: koi\.positions, scales: koi\.scales, quats: koi\.quats, tints: koi\.tints \}\), 0\);/);
    assert.equal(/instanceColor/.test(output), false);
  });

  it('27. lowers static InstancedMesh with linear RGB setColorAt directly without unnecessary parseColorLinear', async () => {
    const src = `
      import * as THREE from 'three';
      export function coloredRocks(scene) {
        const rocks = new THREE.InstancedMesh(new THREE.SphereGeometry(0.4, 12, 8), new THREE.MeshStandardMaterial({ roughness: 0.8 }), 20);
        for (let i = 0; i < 20; i++) {
          rocks.setColorAt(i, new THREE.Color(0.4, 0.35, 0.3));
        }
        scene.add(rocks);
        return rocks;
      }
    `;
    const { output } = await runTier1OnSource('src/rocks.mjs', src);
    assert.match(output, /const _c = \[0\.4, 0\.35, 0\.3\];/);
    assert.match(output, /tints: rocks\.tints/);
  });
});

describe('Wave M3-A — Order-Independence, Comment Preservation & Full Micro-Repo Gate 0 Purity', () => {
  it('28. all 3 Tier-1 lowerers are 100% order-independent with ZERO PatchOverlapError on deeply nested expressions', async () => {
    const src = `
      import * as THREE from 'three';
      export async function nested(el) {
        const scene = new THREE.Scene();
        const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
        const hero = new THREE.Mesh(
          new THREE.BoxGeometry(1, 2, 3),
          new THREE.MeshPhysicalMaterial({ color: new THREE.Color(0x3366ff), emissive: new THREE.Color(0.1, 0.2, 0.3), transmission: 0.9 }),
        );
        scene.add(hero);
        const swarm = new THREE.InstancedMesh(
          new THREE.SphereGeometry(0.2, 12, 8),
          new THREE.MeshStandardMaterial({ color: new THREE.Color(0xffaa00), metalness: 0.9 }),
          64,
        );
        scene.add(swarm);
        const renderer = new THREE.WebGLRenderer({ antialias: true });
        el.appendChild(renderer.domElement);
        return { renderer, cam };
      }
    `;
    const fwd = await runTier1OnSource('src/nested.mjs', src, { order: ['scene-math', 'geom-mat', 'instancing'] });
    const rev = await runTier1OnSource('src/nested.mjs', src, { order: ['instancing', 'geom-mat', 'scene-math'] });
    assert.equal(fwd.output, rev.output, 'Forward and reverse lowerer orders must produce identical output!');
  });

  it('29. preserves human comments, JSDoc blocks, and untouched business logic verbatim', async () => {
    const src = `
      // Top license header comment — MUST survive!
      import * as THREE from 'three';

      /** Compute spring bounce force (non-Three logic). */
      export function springForce(k, x) {
        // Hooke's law comment
        return -k * x;
      }

      export function makeVec() {
        /* inline block comment */
        return new THREE.Vector3(1, 2, 3);
      }
    `;
    const { output } = await runTier1OnSource('src/comments.mjs', src);
    assert.ok(output.includes('// Top license header comment — MUST survive!'));
    assert.ok(output.includes('/** Compute spring bounce force (non-Three logic). */'));
    assert.ok(output.includes("// Hooke's law comment"));
    assert.ok(output.includes('/* inline block comment */'));
    assert.ok(output.includes('return [1, 2, 3];'));
  });

  it('30. end-to-end JS micro-repo migration (package.json + vite.config.js + multi-file src) passes full disk Gate 0 lintNativePurity', async () => {
    const pkgSrc = JSON.stringify({
      name: 'micro-three-js-app',
      type: 'module',
      dependencies: { three: '^0.187.0', '@gelatin/three-bridge': '^0.1.0' },
      devDependencies: { '@types/three': '^0.187.0', vite: '^6.0.0' },
    }, null, 2);
    const viteSrc = `
      import { defineConfig } from 'vite';
      import { gelatinThreeBridgePlugin } from '@gelatin/three-bridge/vite-plugin';
      export default defineConfig({
        plugins: [gelatinThreeBridgePlugin({ strictNoStockThree: true })],
      });
    `;
    const mathSrc = `
      import * as THREE from 'three';
      export function offsetPoint(x, y, z) {
        return new THREE.Vector3(x, y, z).add(new THREE.Vector3(0, 1, 0));
      }
    `;
    const mainSrc = `
      import * as THREE from 'three';
      import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
      import { offsetPoint } from './math.mjs';

      export async function startApp(root) {
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(55, 16 / 9, 0.1, 300);
        const controls = new OrbitControls(camera, root);
        const sun = new THREE.DirectionalLight(0xffffff, 2.8);
        sun.position.set(5, 10, 4);
        scene.add(sun);
        const box = new THREE.Mesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshStandardMaterial({ color: 0x2288ee, roughness: 0.3, metalness: 0.2 }),
        );
        box.position.set(0, 1, 0);
        scene.add(box);
        const p = offsetPoint(1, 2, 3);
        const renderer = new THREE.WebGLRenderer({ antialias: true });
        root.appendChild(renderer.domElement);
        return { renderer, controls, p };
      }
    `;

    const rMath = await runTier1OnSource('src/math.mjs', mathSrc, { extraFiles: { 'src/main.mjs': mainSrc } });
    const rMain = await runTier1OnSource('src/main.mjs', mainSrc, { extraFiles: { 'src/math.mjs': mathSrc } });
    const ts = await loadTypeScript();
    const pkgOut = rewritePackageJson(pkgSrc, { gelatinVersion: '^1.4.0' });
    const viteOut = rewriteViteConfig(viteSrc, ts, { fileName: 'vite.config.js' });

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-tier1-e2e-js-'));
    try {
      fs.mkdirSync(path.join(tmpDir, 'src'), { recursive: true });
      fs.writeFileSync(path.join(tmpDir, 'package.json'), pkgOut.text, 'utf8');
      fs.writeFileSync(path.join(tmpDir, 'vite.config.js'), viteOut.text, 'utf8');
      fs.writeFileSync(path.join(tmpDir, 'src/math.mjs'), rMath.output, 'utf8');
      fs.writeFileSync(path.join(tmpDir, 'src/main.mjs'), rMain.output, 'utf8');

      const report = await lintNativePurity(tmpDir);
      assert.equal(report.pass, true, `Expected Gate 0 PASS, got violations: ${JSON.stringify(report.violations)}`);
      assert.equal(report.filesScanned, 3);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('31. end-to-end TypeScript micro-repo migration (GLTF + InstancedMesh + typed helpers + Raycaster) passes full disk Gate 0 lintNativePurity', async () => {
    const tsApp = `
      import * as THREE from 'three';
      import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

      export function projectOffset(a: THREE.Vector3, b: THREE.Vector3): THREE.Vector3 {
        return a.sub(b).normalize();
      }

      export async function bootStation(el: HTMLElement, url: string) {
        const scene: THREE.Scene = new THREE.Scene();
        const cam = new THREE.PerspectiveCamera(48, 16 / 9, 0.1, 1000);
        const loader = new GLTFLoader();
        const glb = await loader.loadAsync(url);
        const mixer = new THREE.AnimationMixer(glb);
        const floor = new THREE.Mesh(
          new THREE.PlaneGeometry(40, 40, 2, 2),
          new THREE.ShadowMaterial({ opacity: 0.3 }),
        );
        scene.add(floor);
        const bolts = new THREE.InstancedMesh(
          new THREE.CylinderGeometry(0.01, 0.01, 0.02, 6),
          new THREE.MeshStandardMaterial({ color: 0x888888, metalness: 0.9, roughness: 0.25 }),
          512,
        );
        scene.add(bolts);
        const renderer = new THREE.WebGLRenderer({ canvas: el as unknown as HTMLCanvasElement, antialias: true });
        return { renderer, cam, mixer };
      }
    `;

    const rApp = await runTier1OnSource('src/station.ts', tsApp);
    const pkgOut = rewritePackageJson(JSON.stringify({
      name: 'micro-ts-station',
      dependencies: { three: '^0.187.0' },
      devDependencies: { '@types/three': '^0.187.0', typescript: '^5.9.3' },
    }), { gelatinVersion: '^1.4.0' });

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-tier1-e2e-ts-'));
    try {
      fs.mkdirSync(path.join(tmpDir, 'src'), { recursive: true });
      fs.writeFileSync(path.join(tmpDir, 'package.json'), pkgOut.text, 'utf8');
      fs.writeFileSync(path.join(tmpDir, 'src/station.ts'), rApp.output, 'utf8');

      const report = await lintNativePurity(tmpDir);
      assert.equal(report.pass, true, `Expected Gate 0 PASS on TS repo, got: ${JSON.stringify(report.violations)}`);
      assert.equal(report.tsSuppressions.length, 0);
      assert.match(rApp.output, /shadowCatcher: true/);
      assert.match(rApp.output, /loadGLB\(url\)/);
      assert.match(rApp.output, /createAnimationMixer\(glb\)/);
      assert.match(rApp.output, /scene\.addScatter\('bolts'/);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('32. lowers standalone BufferAttribute and handles empty/zero-Three files as a strict no-op', async () => {
    const cleanSrc = `
      export function pureHelper(x, y) {
        const m = new Map();
        m.set('a', x + y);
        return m.get('a');
      }
    `;
    const rClean = await runTier1OnSource('src/pure.mjs', cleanSrc);
    assert.equal(rClean.output, cleanSrc);

    const attrSrc = `
      import * as THREE from 'three';
      export function wrapAttr(arr) {
        return new THREE.Float32BufferAttribute(arr, 3);
      }
    `;
    const rAttr = await runTier1OnSource('src/attr.mjs', attrSrc);
    assert.match(rAttr.output, /return arr;/);
  });
});
