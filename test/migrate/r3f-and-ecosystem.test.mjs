import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { migrateThreeRepo } from '../../src/migrate/index.mjs';
import { loadTypeScript } from '../../src/migrate/frontend/ts-program.mjs';
import { rewritePackageJson, isForbiddenThreePackage } from '../../src/migrate/codegen/pkg-bundler-rewriter.mjs';
import {
  lintNativePurity,
  lintSourceTextAsync,
  isForbiddenModuleSpecifier,
} from '../../src/migrate/ir/purity-linter.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_ROOT = path.resolve(__dirname, '..', '..');

async function assertValidSyntax(fileName, text) {
  const ts = await loadTypeScript();
  const isTsx = fileName.endsWith('.tsx');
  const isJsx = fileName.endsWith('.jsx');
  const kind = isTsx ? ts.ScriptKind.TSX : isJsx ? ts.ScriptKind.JSX : fileName.endsWith('.ts') ? ts.ScriptKind.TS : ts.ScriptKind.JS;
  const sf = ts.createSourceFile(fileName, text, ts.ScriptTarget.ES2022, true, kind);
  assert.equal(sf.parseDiagnostics.length, 0, `Parse error(s) in ${fileName}:\n${sf.parseDiagnostics.map((d) => d.messageText).join('\n')}\n---\n${text}`);
}

describe('Wave A2-Ecosystem: R3F/Drei, Ecosystem Addons, Static Sun Shadows & llms.txt', () => {
  // =========================================================================
  // 1-14: React Three Fiber, Drei, R3F-Postprocessing, R3F-Rapier & Purity
  // =========================================================================

  it('1. lowers R3F <Canvas> + <mesh> + <boxGeometry> + <meshStandardMaterial> + lights to @gelatin/engine/react <GelatinCanvas>', async () => {
    const res = await migrateThreeRepo({
      repoName: 'r3f-basic',
      files: {
        'src/App.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';

export function App() {
  return (
    <Canvas camera={{ position: [4, 3, 6], fov: 45 }} shadows dpr={[1, 2]}>
      <ambientLight intensity={0.4} />
      <directionalLight position={[5, 8, 4]} intensity={2.5} color="#fff5e0" castShadow />
      <mesh name="hero" position={[0, 1, 0]} castShadow receiveShadow>
        <boxGeometry args={[1, 2, 1]} />
        <meshStandardMaterial color="#e06040" roughness={0.35} metalness={0.2} />
      </mesh>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/App.tsx', out);
    assert.ok(out.includes(`from '@gelatin/engine/react'`), out);
    assert.ok(out.includes('createGelatinReact(React)'), out);
    assert.ok(out.includes('<GelatinCanvas'), out);
    assert.ok(out.includes('bevelBox(1, 2, 1, 0)'), out);
    assert.ok(out.includes('metallic: 0.2'), out);
    assert.ok(out.includes('fovDeg: 45'), out);
    assert.ok(out.includes('eye: [4, 3, 6]'), out);
    assert.ok(out.includes('maxDpr={2}'), out);
    assert.ok(out.includes('shadows={true}'), out);
    assert.ok(!out.includes('@react-three/fiber'), out);
    assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations));
  });

  it('2. lowers R3F sphere/plane/cylinder/torus geometries & physical/basic materials with orientation parity', async () => {
    const res = await migrateThreeRepo({
      repoName: 'r3f-geoms-mats',
      files: {
        'src/Shapes.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';

export function Shapes() {
  return (
    <Canvas>
      <mesh position={[0, 0, 0]}>
        <sphereGeometry args={[0.8, 32, 16]} />
        <meshPhysicalMaterial color="#88ccff" transmission={0.9} ior={1.5} clearcoat={1} iridescence={0.4} />
      </mesh>
      <mesh position={[2, 0, 0]}>
        <planeGeometry args={[4, 4, 2, 2]} />
        <meshBasicMaterial color="#222222" />
      </mesh>
      <mesh position={[-2, 0, 0]}>
        <cylinderGeometry args={[0.5, 0.5, 2, 24]} />
        <meshStandardMaterial color="#aa8844" />
      </mesh>
      <mesh position={[0, 2, 0]}>
        <torusGeometry args={[1, 0.25, 16, 48]} />
        <meshStandardMaterial color="#cc44aa" />
      </mesh>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/Shapes.tsx', out);
    assert.ok(out.includes('sphere(0.8, 32, 16)'), out);
    assert.ok(out.includes(`layer: 'glass'`), out);
    assert.ok(out.includes('transformMesh(plane(4, 4, 2, 2), mat4.fromTRS(null, [Math.PI / 2, 0, 0]))'), out);
    assert.ok(out.includes('unlit: true'), out);
    assert.ok(out.includes('cylinder(0.5, 0.5, 2, 24, 0)'), out);
    assert.ok(out.includes('transformMesh(torus(1, 0.25, 48, 16), mat4.fromTRS(null, [Math.PI / 2, 0, 0]))'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('3. lowers R3F <group>, <instancedMesh>, <pointLight>, <spotLight>, background <color>, and <fogExp2>', async () => {
    const res = await migrateThreeRepo({
      repoName: 'r3f-scene-graph',
      files: {
        'src/Stage.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';

export function Stage() {
  return (
    <Canvas>
      <color attach="background" args={['#101820']} />
      <fogExp2 attach="fog" args={['#101820', 0.002]} />
      <group position={[1, 2, 3]}>
        <pointLight position={[0, 3, 0]} intensity={5} distance={15} color="#ffcc88" />
        <spotLight position={[2, 5, 2]} intensity={8} distance={20} angle={0.6} color="#88ccff" />
        <instancedMesh args={[null, null, 24]}>
          <boxGeometry args={[0.2, 0.2, 0.2]} />
          <meshStandardMaterial color="#88aa66" />
        </instancedMesh>
      </group>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/Stage.tsx', out);
    assert.ok(out.includes(`backgroundColor: '#101820'`), out);
    assert.ok(out.includes('fogDensity: 0.002'), out);
    assert.ok(out.includes(`type: 'point'`), out);
    assert.ok(out.includes(`type: 'spot'`), out);
    assert.ok(out.includes('outerCone: 0.6'), out);
    assert.ok(out.includes('scene.addScatter('), out);
    assert.ok(out.includes('packCompactScatter('), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('4. lowers same-file R3F scene sub-component with useFrame + useRef into populate helper with onTick', async () => {
    const res = await migrateThreeRepo({
      repoName: 'r3f-useframe',
      files: {
        'src/Spinner.tsx': `import React, { useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';

function SpinningBox() {
  const meshRef = useRef(null);
  useFrame((state, delta) => {
    if (meshRef.current) {
      meshRef.current.rotation.y += delta;
      meshRef.current.position.y = Math.sin(state.clock.elapsedTime);
    }
  });
  return (
    <mesh ref={meshRef} name="spinner">
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial color="#40a0e0" />
    </mesh>
  );
}

export function App() {
  return (
    <Canvas>
      <SpinningBox />
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/Spinner.tsx', out);
    assert.ok(out.includes('function populate_SpinningBox('), out);
    assert.ok(out.includes('Math.sin(elapsedSec)'), out);
    assert.ok(out.includes('viewer.updateTransform('), out);
    assert.ok(out.includes('onTick={(dt, elapsedSec, viewer) =>'), out);
    assert.ok(!out.includes('useFrame'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('5. lowers standalone exported R3F component with useThree and useLoader(GLTFLoader, url)', async () => {
    const res = await migrateThreeRepo({
      repoName: 'r3f-standalone',
      files: {
        'src/HeroModel.tsx': `import { useLoader, useThree } from '@react-three/fiber';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export function HeroModel() {
  const gltf = useLoader(GLTFLoader, '/models/hero.glb');
  const cam = useThree((s) => s.camera);
  void cam;
  return <primitive object={gltf} position={[0, 0.5, 0]} />;
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/HeroModel.tsx', out);
    assert.ok(out.includes(`from '@gelatin/engine/gltf'`), out);
    assert.ok(out.includes(`await loadGLB('/models/hero.glb')`), out);
    assert.ok(!out.includes('@react-three/fiber'), out);
    assert.ok(!out.includes('GLTFLoader'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('6. lowers Drei <OrbitControls>, <Environment>, <Sky>, and <PerspectiveCamera> onto <GelatinCanvas>', async () => {
    const res = await migrateThreeRepo({
      repoName: 'drei-env',
      files: {
        'src/World.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Environment, Sky, PerspectiveCamera } from '@react-three/drei';

export function World() {
  return (
    <Canvas>
      <PerspectiveCamera makeDefault position={[10, 6, 12]} fov={50} near={0.1} far={500} />
      <OrbitControls enableDamping target={[0, 1, 0]} minDistance={3} maxDistance={40} />
      <Environment preset="sunset" files="/hdr/sky.hdr" background environmentIntensity={1.2} />
      <Sky sunPosition={[30, 15, -20]} />
      <mesh>
        <sphereGeometry args={[1, 24, 16]} />
        <meshStandardMaterial color="#d4a24c" roughness={0.3} />
      </mesh>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/World.tsx', out);
    assert.ok(out.includes('interactive={true}'), out);
    assert.ok(out.includes('eye: [10, 6, 12]'), out);
    assert.ok(out.includes('fovDeg: 50'), out);
    assert.ok(out.includes('target: [0, 1, 0]'), out);
    assert.ok(out.includes(`preset: "sunset"`), out);
    assert.ok(out.includes(`hdri: "/hdr/sky.hdr"`), out);
    assert.ok(out.includes('sunDir: [30, 15, -20]'), out);
    assert.ok(!out.includes('@react-three/drei'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('7. lowers Drei <ContactShadows>, <MeshReflectorMaterial> (ssr=true), and <Sparkles> (createParticleSystem)', async () => {
    const res = await migrateThreeRepo({
      repoName: 'drei-fx',
      files: {
        'src/Showroom.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { ContactShadows, MeshReflectorMaterial, Sparkles } from '@react-three/drei';

export function Showroom() {
  return (
    <Canvas>
      <ContactShadows position={[0, 0, 0]} opacity={0.6} scale={12} />
      <mesh position={[0, -0.01, 0]}>
        <planeGeometry args={[20, 20]} />
        <MeshReflectorMaterial color="#2a2d34" roughness={0.12} />
      </mesh>
      <Sparkles count={120} size={3} scale={8} color="#ffeeaa" />
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/Showroom.tsx', out);
    assert.ok(out.includes('shadowCatcher: true'), out);
    assert.ok(out.includes('ssr={true}'), out);
    assert.ok(out.includes(`from '@gelatin/engine/fx'`), out);
    assert.ok(out.includes('createParticleSystem(viewer,'), out);
    assert.ok(out.includes('count: 120'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('8. lowers Drei <Html> projected overlay and <Text> canvas label cleanly', async () => {
    const res = await migrateThreeRepo({
      repoName: 'drei-ui',
      files: {
        'src/Labels.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { Html, Text } from '@react-three/drei';

export function Labels() {
  return (
    <Canvas>
      <Text position={[0, 2.5, 0]} color="#ffffff" fontSize={0.6}>Gelatin Studio</Text>
      <Html position={[0, 1, 0]}>
        <span>Hotspot</span>
      </Html>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/Labels.tsx', out);
    assert.ok(out.includes('viewer.project([0, 1, 0])'), out);
    assert.ok(out.includes('<span>Hotspot</span>'), out);
    assert.ok(out.includes('"Gelatin Studio"'), out);
    assert.ok(out.includes('viewer.addText('), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('9. lowers Drei <Instances>/<Instance>, useGLTF (+ preload), and useTexture', async () => {
    const res = await migrateThreeRepo({
      repoName: 'drei-instances-loaders',
      files: {
        'src/Forest.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { Instances, Instance, useGLTF, useTexture } from '@react-three/drei';

useGLTF.preload('/assets/tree.glb');

export async function loadAssets() {
  const gltf = useGLTF('/assets/tree.glb');
  const tex = useTexture('/assets/bark.png');
  return { gltf, tex };
}

export function Forest() {
  return (
    <Canvas>
      <Instances name="rocks" limit={10}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial color="#777777" />
        <Instance position={[0, 0, 0]} scale={1.2} color="#888888" />
        <Instance position={[3, 0, -2]} scale={0.8} />
      </Instances>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/Forest.tsx', out);
    assert.ok(out.includes(`void loadGLB('/assets/tree.glb')`), out);
    assert.ok(out.includes(`loadGLB('/assets/tree.glb')`), out);
    assert.ok(out.includes(`const tex = '/assets/bark.png';`), out);
    assert.ok(out.includes(`scene.addScatter("rocks",`), out);
    assert.ok(out.includes('packCompactScatter(['), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('10. folds @react-three/postprocessing <EffectComposer> (<Bloom>, <N8AO>, <Vignette>, <ToneMapping>, <ChromaticAberration>, <DepthOfField>) into <GelatinCanvas>', async () => {
    const res = await migrateThreeRepo({
      repoName: 'r3f-postfx',
      files: {
        'src/Cinema.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { EffectComposer, Bloom, N8AO, ToneMapping, Vignette, ChromaticAberration, DepthOfField } from '@react-three/postprocessing';

export function Cinema() {
  return (
    <Canvas>
      <mesh>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial color="#ff8844" />
      </mesh>
      <EffectComposer>
        <Bloom intensity={0.45} luminanceThreshold={0.85} />
        <N8AO aoRadius={0.5} intensity={1.4} />
        <Vignette darkness={0.3} />
        <ChromaticAberration />
        <DepthOfField />
        <ToneMapping />
      </EffectComposer>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/Cinema.tsx', out);
    assert.ok(out.includes('ssao={true}'), out);
    assert.ok(out.includes(`toneMapping={'agx'}`), out);
    assert.ok(out.includes('bloomStrength: 0.45'), out);
    assert.ok(out.includes('bloomThreshold: 0.85'), out);
    assert.ok(out.includes('ssaoRadius: 0.5'), out);
    assert.ok(out.includes('vignette: 0.3'), out);
    assert.ok(!out.includes('@react-three/postprocessing'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('11. lowers @react-three/rapier <Physics> and <RigidBody> to @gelatin/engine/sim#createPhysicsWorld', async () => {
    const res = await migrateThreeRepo({
      repoName: 'r3f-rapier',
      files: {
        'src/PhysicsScene.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { Physics, RigidBody } from '@react-three/rapier';

export function PhysicsScene() {
  return (
    <Canvas>
      <Physics gravity={[0, -9.81, 0]}>
        <RigidBody type="fixed" position={[0, -0.5, 0]} colliders="cuboid">
          <mesh>
            <boxGeometry args={[20, 1, 20]} />
            <meshStandardMaterial color="#444444" />
          </mesh>
        </RigidBody>
        <RigidBody type="dynamic" position={[0, 4, 0]} colliders="ball">
          <mesh>
            <sphereGeometry args={[0.5, 24, 16]} />
            <meshStandardMaterial color="#e04040" />
          </mesh>
        </RigidBody>
      </Physics>
    </Canvas>
  );
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/PhysicsScene.tsx', out);
    assert.ok(out.includes(`from '@gelatin/engine/sim'`), out);
    assert.ok(out.includes('await createPhysicsWorld({ gravity: [0, -9.81, 0] })'), out);
    assert.ok(out.includes(`type: 'static', shape: 'box'`), out);
    assert.ok(out.includes(`type: 'dynamic', shape: 'sphere'`), out);
    assert.ok(out.includes('physicsWorld.step(dt)'), out);
    assert.ok(!out.includes('@react-three/rapier'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('12. full disk R3F + Drei + Postprocessing migration passes Gate 0 lintNativePurity (AST + Cross-Module Contracts + package.json)', async () => {
    const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-r3f-gate0-'));
    try {
      const res = await migrateThreeRepo({
        repoName: 'r3f-full-app',
        files: {
          'package.json': JSON.stringify({
            name: 'r3f-full-app',
            dependencies: {
              react: '^19.0.0',
              three: '^0.187.0',
              '@react-three/fiber': '^9.0.0',
              '@react-three/drei': '^10.0.0',
              '@react-three/postprocessing': '^3.0.0',
            },
          }, null, 2),
          'src/App.tsx': `import React from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Environment } from '@react-three/drei';
import { EffectComposer, Bloom, ToneMapping } from '@react-three/postprocessing';

export function App() {
  return (
    <Canvas camera={{ position: [3, 2, 5], fov: 45 }} shadows>
      <Environment preset="studio" />
      <OrbitControls enableDamping />
      <mesh position={[0, 0.5, 0]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial color="#c0392b" roughness={0.3} />
      </mesh>
      <EffectComposer>
        <Bloom intensity={0.3} />
        <ToneMapping />
      </EffectComposer>
    </Canvas>
  );
}
`,
        },
      }, { outDir: tmpOut, dryRun: false });

      assert.equal(res.purityReport.pass, true, JSON.stringify(res.purityReport.violations, null, 2));
      const gate0 = await lintNativePurity(tmpOut, { checkContracts: true, checkIr: true, requireDist: false });
      assert.equal(gate0.pass, true, JSON.stringify(gate0.violations, null, 2));
      const pkg = JSON.parse(fs.readFileSync(path.join(tmpOut, 'package.json'), 'utf8'));
      assert.equal(pkg.dependencies['@react-three/fiber'], undefined);
      assert.equal(pkg.dependencies['@react-three/drei'], undefined);
      assert.equal(pkg.dependencies['@react-three/postprocessing'], undefined);
      assert.equal(pkg.dependencies.three, undefined);
      assert.ok(pkg.dependencies['@gelatin/engine']);
    } finally {
      fs.rmSync(tmpOut, { recursive: true, force: true });
    }
  });

  it('13. Gate 0 purity-linter catches @react-three/fiber, @react-three/drei, @react-three/postprocessing, postprocessing & troika-three-text', async () => {
    assert.equal(isForbiddenModuleSpecifier('@react-three/fiber'), true);
    assert.equal(isForbiddenModuleSpecifier('@react-three/drei'), true);
    assert.equal(isForbiddenModuleSpecifier('@react-three/postprocessing'), true);
    assert.equal(isForbiddenModuleSpecifier('@react-three/rapier'), true);
    assert.equal(isForbiddenModuleSpecifier('postprocessing'), true);
    assert.equal(isForbiddenModuleSpecifier('troika-three-text'), true);
    assert.equal(isForbiddenModuleSpecifier('@gelatin/engine/react'), false);

    const bad = await lintSourceTextAsync('src/Bad.tsx', `
import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { EffectComposer } from '@react-three/postprocessing';
export const x = [Canvas, OrbitControls, EffectComposer];
`);
    assert.equal(bad.violations.filter((v) => v.rule === 'forbidden-import').length, 3);
  });

  it('14. pkg-bundler-rewriter strips R3F, Drei, postprocessing, troika-three-text & lowered cannon-es', () => {
    assert.equal(isForbiddenThreePackage('@react-three/drei'), true);
    assert.equal(isForbiddenThreePackage('@react-three/postprocessing'), true);
    assert.equal(isForbiddenThreePackage('postprocessing'), true);
    assert.equal(isForbiddenThreePackage('troika-three-text'), true);

    const res = rewritePackageJson({
      name: 'eco-app',
      dependencies: {
        react: '^19.0.0',
        three: '^0.187.0',
        '@react-three/fiber': '^9.0.0',
        '@react-three/drei': '^10.0.0',
        '@react-three/postprocessing': '^3.0.0',
        postprocessing: '^6.36.0',
        'troika-three-text': '^0.52.0',
        'cannon-es': '^0.20.0',
      },
    }, { extraRemovedPackages: ['cannon-es'] });

    assert.equal(res.pkg.dependencies.react, '^19.0.0');
    assert.ok(res.pkg.dependencies['@gelatin/engine']);
    for (const gone of ['three', '@react-three/fiber', '@react-three/drei', '@react-three/postprocessing', 'postprocessing', 'troika-three-text', 'cannon-es']) {
      assert.equal(res.pkg.dependencies[gone], undefined, `Expected ${gone} removed`);
    }
  });

  // =========================================================================
  // 15-26: Common Three.js Ecosystem Addons Lowerer
  // =========================================================================

  it('15. folds pmndrs/postprocessing EffectComposer + Bloom/SSAO/ToneMapping/Vignette directly into mountViewer options', async () => {
    const res = await migrateThreeRepo({
      repoName: 'pmndrs-postfx',
      files: {
        'src/main.js': `import * as THREE from 'three';
import { EffectComposer, RenderPass, EffectPass, BloomEffect, SSAOEffect, ToneMappingEffect, VignetteEffect } from 'postprocessing';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1.6, 0.1, 100);
const renderer = new THREE.WebGLRenderer({ antialias: true });
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
composer.addPass(new EffectPass(camera,
  new BloomEffect({ intensity: 0.4, luminanceThreshold: 0.85 }),
  new SSAOEffect(camera, null, { intensity: 1.1, radius: 0.3 }),
  new VignetteEffect({ darkness: 0.35 }),
  new ToneMappingEffect()
));
composer.setSize(1280, 720);
composer.render();
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/main.js', out);
    assert.ok(out.includes('mountViewer('), out);
    assert.ok(out.includes('ssao: true'), out);
    assert.ok(out.includes('bloomStrength: 0.4'), out);
    assert.ok(out.includes('bloomThreshold: 0.85'), out);
    assert.ok(out.includes('vignette: 0.35'), out);
    assert.ok(out.includes(`toneMapping: 'agx'`), out);
    assert.ok(!out.includes(`from 'postprocessing'`), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('16. lowers pmndrs N8AOPostPass, ChromaticAberrationEffect, and DepthOfFieldEffect', async () => {
    const res = await migrateThreeRepo({
      repoName: 'pmndrs-n8ao',
      files: {
        'src/fx.js': `import { EffectComposer, EffectPass, ChromaticAberrationEffect, DepthOfFieldEffect } from 'postprocessing';
import { N8AOPostPass } from 'n8ao';

export function setupFx(renderer, scene, camera) {
  const composer = new EffectComposer(renderer);
  const ao = new N8AOPostPass(scene, camera, 1280, 720);
  const ca = new ChromaticAberrationEffect({ offset: 0.003 });
  const dof = new DepthOfFieldEffect(camera, { focusDistance: 8, bokehScale: 2.5 });
  composer.addPass(ao);
  composer.addPass(new EffectPass(camera, ca, dof));
  return composer;
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/fx.js', out);
    assert.ok(out.includes('ssao: true'), out);
    assert.ok(out.includes('chromaticAberration: 0.003'), out);
    assert.ok(out.includes('focusDistance: 8'), out);
    assert.ok(!out.includes(`from 'postprocessing'`), out);
    assert.ok(!out.includes(`from 'n8ao'`), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('17. lowers CanvasTexture + needsUpdate to Wave 6 zero-copy viewer.createExternalTexture / viewer.updateTexture', async () => {
    const res = await migrateThreeRepo({
      repoName: 'canvas-tex',
      files: {
        'src/tex.js': `import * as THREE from 'three';

export function makeDynamicLabel(canvas) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return new THREE.MeshStandardMaterial({ map: tex, roughness: 0.4 });
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/tex.js', out);
    assert.ok(out.includes('viewer.createExternalTexture(canvas'), out);
    assert.ok(out.includes('viewer.updateTexture(tex'), out);
    assert.ok(out.includes('source: canvas'), out);
    assert.ok(out.includes('baseColorTexture: tex'), out);
    assert.ok(!out.includes('getImageData'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('18. lowers VideoTexture + needsUpdate to Wave 6 zero-copy viewer.createExternalTexture / viewer.updateTexture', async () => {
    const res = await migrateThreeRepo({
      repoName: 'video-tex',
      files: {
        'src/vid.js': `import * as THREE from 'three';

export function makeScreen(video) {
  const vtex = new THREE.VideoTexture(video);
  vtex.needsUpdate = true;
  return { mat: new THREE.MeshBasicMaterial({ map: vtex }), vtex };
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/vid.js', out);
    assert.ok(out.includes('source: video'), out);
    assert.ok(out.includes('video.readyState >= 2'), out);
    assert.ok(out.includes('viewer.createExternalTexture(video'), out);
    assert.ok(out.includes('viewer.updateTexture('), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('19. lowers Points + PointsMaterial (inline & additive blending) to native Wave 5 viewer.drawPoints', async () => {
    const res = await migrateThreeRepo({
      repoName: 'points-fx',
      files: {
        'src/stars.js': `import * as THREE from 'three';

export function makeStars() {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array([0, 1, 2, 3, 4, 5]), 3));
  const pts = new THREE.Points(geom, new THREE.PointsMaterial({ color: 0xffddaa, size: 0.25, opacity: 0.85, blending: THREE.AdditiveBlending }));
  return pts;
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/stars.js', out);
    assert.ok(out.includes('viewer.drawPoints('), out);
    assert.ok(out.includes(`blending: 'additive'`), out);
    assert.ok(out.includes('size: 0.25'), out);
    assert.ok(!out.includes('createParticleSystem('), 'Wave 5 must use native viewer.drawPoints instead of dust particles');
    assert.equal(res.purityReport.pass, true);
  });

  it('20. lowers Sprite + SpriteMaterial to native Wave 5 viewer.addSprite billboard', async () => {
    const res = await migrateThreeRepo({
      repoName: 'sprites',
      files: {
        'src/marker.js': `import * as THREE from 'three';

export function addMarker(scene, iconUrl) {
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: iconUrl, color: 0xffffff, opacity: 0.9 }));
  scene.add(sprite);
  return sprite;
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/marker.js', out);
    assert.ok(out.includes(`viewer.addSprite('sprite',`), out);
    assert.ok(out.includes('texture: iconUrl'), out);
    assert.ok(out.includes('opacity: 0.9'), out);
    assert.ok(!out.includes('plane(1, 1)'), 'Wave 5 must use native viewer.addSprite instead of static plane hack');
    assert.equal(res.purityReport.pass, true);
  });

  it('21. lowers Line2 / LineSegments2 + LineGeometry.setPositions + LineMaterial to viewer.drawLines', async () => {
    const res = await migrateThreeRepo({
      repoName: 'fat-lines',
      files: {
        'src/wire.js': `import { Line2 } from 'three/addons/lines/Line2.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

export function buildWires(coords) {
  const lg = new LineGeometry();
  lg.setPositions(coords);
  const mat = new LineMaterial({ color: 0x00ffaa, linewidth: 3 });
  const ribbon = new Line2(lg, mat);
  ribbon.computeLineDistances();
  const segs = new LineSegments2(lg, mat);
  return { ribbon, segs };
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/wire.js', out);
    assert.ok(out.includes('viewer.drawLines('), out);
    assert.ok(out.includes('pairs: false'), out);
    assert.ok(out.includes('pairs: true'), out);
    assert.ok(!out.includes('computeLineDistances'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('22. lowers AudioListener + PositionalAudio + AudioLoader to @gelatin/engine/fx#createSpatialAudio synced to viewer.getCamera()', async () => {
    const res = await migrateThreeRepo({
      repoName: 'spatial-audio',
      files: {
        'src/audio.js': `import * as THREE from 'three';

export async function initAudio(camera, url) {
  const listener = new THREE.AudioListener();
  camera.add(listener);
  const sound = new THREE.PositionalAudio(listener);
  sound.setRefDistance(2);
  sound.setMaxDistance(80);
  sound.setRolloffFactor(1.5);
  sound.setLoop(true);
  sound.setVolume(0.75);
  const loader = new THREE.AudioLoader();
  const buf = await loader.loadAsync(url);
  sound.setBuffer(buf);
  sound.play();
  return { listener, sound };
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/audio.js', out);
    assert.ok(out.includes(`from '@gelatin/engine/fx'`), out);
    assert.ok(out.includes('createSpatialAudio()'), out);
    assert.ok(out.includes('getCamera()'), out);
    assert.ok(out.includes('listener.setListener('), out);
    assert.ok(out.includes(`listener.createEmitter('emitter_1', { refDistance: 2, maxDistance: 80, rolloffFactor: 1.5, gain: 0.75 })`), out);
    assert.ok(out.includes('sound.playBuffer(buf, { loop: true, gain: 0.75 })'), out);
    assert.ok(out.includes('decodeAudioData'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('23. lowers CSS2DRenderer / CSS2DObject to native projected DOM overlay using viewer.project()', async () => {
    const res = await migrateThreeRepo({
      repoName: 'css2d',
      files: {
        'src/hud.js': `import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

export function setupHud(el) {
  const hud = new CSS2DRenderer();
  hud.setSize(1280, 720);
  const pin = new CSS2DObject(el);
  pin.position.set(1, 2.5, -3);
  return { hud, pin };
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/hud.js', out);
    assert.ok(out.includes('viewer.project(o.pos)'), out);
    assert.ok(out.includes('pos: [1, 2.5, -3]'), out);
    assert.ok(!out.includes('CSS2DRenderer'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('24. lowers troika-three-text (including SDF outlines) natively to Wave 6 viewer.addText with 0 Tier-3 work items', async () => {
    const simpleRes = await migrateThreeRepo({
      repoName: 'troika-simple',
      files: {
        'src/sign.js': `import { Text } from 'troika-three-text';

export function makeSign(scene) {
  const label = new Text();
  label.text = 'Koenji Station';
  label.fontSize = 0.4;
  label.color = 0xffee88;
  label.position.set(0, 3, 0);
  label.sync();
  scene.add(label);
  return label;
}
`,
      },
    }, { dryRun: true });

    const simpleOut = simpleRes.files[0].text;
    await assertValidSyntax('src/sign.js', simpleOut);
    assert.ok(simpleOut.includes(`'Koenji Station'`), simpleOut);
    assert.ok(simpleOut.includes('pos: [0, 3, 0]'), simpleOut);
    assert.ok(simpleOut.includes('viewer.addText('), simpleOut);
    assert.ok(!simpleOut.includes('troika-three-text'), simpleOut);
    assert.equal(simpleRes.purityReport.pass, true);

    const sdfRes = await migrateThreeRepo({
      repoName: 'troika-sdf',
      files: {
        'src/sdfSign.js': `import { Text } from 'troika-three-text';
export function makeSdfSign() {
  const t = new Text();
  t.text = 'Curved';
  t.outlineWidth = 0.02;
  t.sync();
  return t;
}
`,
      },
    }, { dryRun: true });
    const sdfOut = sdfRes.files[0].text;
    await assertValidSyntax('src/sdfSign.js', sdfOut);
    assert.ok(sdfOut.includes('viewer.addText('), sdfOut);
    assert.ok(sdfOut.includes('outlineWidth: 0.02'), sdfOut);
    assert.equal(sdfRes.ir.workItems.length, 0, JSON.stringify(sdfRes.ir.workItems));
    assert.equal(sdfRes.purityReport.pass, true);
  });

  it('25. lowers cannon-es World/Body/Box/Sphere/Plane/Vec3 to @gelatin/engine/sim#createPhysicsWorld passing Gate 0', async () => {
    const res = await migrateThreeRepo({
      repoName: 'cannon-demo',
      files: {
        'src/physics.js': `import * as CANNON from 'cannon-es';

export async function createWorld() {
  const world = new CANNON.World();
  world.gravity.set(0, -9.82, 0);
  const ground = new CANNON.Body({ mass: 0, shape: new CANNON.Plane() });
  const crate = new CANNON.Body({ mass: 5, shape: new CANNON.Box(new CANNON.Vec3(0.5, 0.5, 0.5)), position: new CANNON.Vec3(0, 4, 0) });
  const ball = new CANNON.Body({ mass: 1, shape: new CANNON.Sphere(0.3), position: new CANNON.Vec3(1, 6, 0) });
  world.addBody(ground);
  world.addBody(crate);
  world.addBody(ball);
  world.step(1 / 60);
  return world;
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/physics.js', out);
    assert.ok(out.includes(`from '@gelatin/engine/sim'`), out);
    assert.ok(out.includes('await createPhysicsWorld({ gravity: [0, -9.82, 0] })'), out);
    assert.ok(out.includes(`type: 'static', mass: 0`), out);
    assert.ok(out.includes(`type: 'dynamic', mass: 5, shape: { type: 'box', halfExtents: [0.5, 0.5, 0.5] }, pos: [0, 4, 0]`), out);
    assert.ok(out.includes(`type: 'dynamic', mass: 1, shape: { type: 'sphere', radius: 0.3 }, pos: [1, 6, 0]`), out);
    assert.ok(!out.includes('cannon-es'), out);
    assert.equal(res.purityReport.pass, true);
  });

  it('26. emits honest structured WebXR Tier-3 IR work items for VRButton / renderer.xr / navigator.xr', async () => {
    const res = await migrateThreeRepo({
      repoName: 'webxr-app',
      files: {
        'src/xr.js': `import * as THREE from 'three';
import { VRButton } from 'three/addons/webxr/VRButton.js';

export function enableXr(renderer) {
  renderer.xr.enabled = true;
  document.body.appendChild(VRButton.createButton(renderer));
  return navigator.xr.requestSession('immersive-vr');
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    assert.ok(res.ir.workItems.length >= 3, JSON.stringify(res.ir.workItems));
    assert.ok(res.ir.workItems.every((w) => w.id.startsWith('MIG-WEBXR-')));
    assert.ok(out.includes('TODO_GELATIN_MIGRATE(MIG-WEBXR-'), out);
    assert.equal(res.purityReport.pass, false);
  });

  // =========================================================================
  // 27: Static Sun Shadow Auto-Lowering (tokyo-platform illumination pattern)
  // =========================================================================

  it('27. auto-lowers light.shadow.autoUpdate=false + ortho shadow.camera bounds -> environment shadowAutoUpdate/shadowBounds + viewer.invalidateSunShadow()', async () => {
    const res = await migrateThreeRepo({
      repoName: 'koenji-shadows',
      files: {
        'src/illumination.ts': `import * as THREE from 'three';

export function setupSun(scene: THREE.Scene, renderer: THREE.WebGLRenderer) {
  const sun = new THREE.DirectionalLight(0xfff4e0, 3.0);
  sun.position.set(42, 68, 36);
  sun.castShadow = true;
  sun.shadow.autoUpdate = false;
  sun.shadow.normalBias = 0.04;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -46;
  sun.shadow.camera.right = 46;
  sun.shadow.camera.top = 24;
  sun.shadow.camera.bottom = -22;
  sun.shadow.camera.near = 12;
  sun.shadow.camera.far = 185;
  sun.shadow.camera.updateProjectionMatrix();
  scene.add(sun);

  // Trigger initial bake & era-switch re-bake
  sun.shadow.needsUpdate = true;
  renderer.shadowMap.needsUpdate = true;
  return sun;
}
`,
      },
    }, { dryRun: true });

    const out = res.files[0].text;
    await assertValidSyntax('src/illumination.ts', out);
    assert.ok(out.includes('shadowAutoUpdate: false'), out);
    assert.ok(out.includes('shadowNormalBias: 0.04'), out);
    assert.ok(out.includes('shadowBounds: { left: -46, right: 46, bottom: -22, top: 24, near: 12, far: 185 }'), out);
    assert.ok(out.includes('viewer.invalidateSunShadow();'), out);
    assert.ok(!out.includes('shadow.camera'), out);
    assert.ok(!out.includes('updateProjectionMatrix'), out);
    assert.equal(res.purityReport.pass, true);
  });

  // =========================================================================
  // 28: llms.txt Playbook, package.json export & README link
  // =========================================================================

  it('28. ships llms.txt playbook, exports "./llms.txt" in package.json, and links from README.md', () => {
    const llmsPath = path.join(BRIDGE_ROOT, 'llms.txt');
    const pkgPath = path.join(BRIDGE_ROOT, 'package.json');
    const readmePath = path.join(BRIDGE_ROOT, 'README.md');

    assert.equal(fs.existsSync(llmsPath), true, 'llms.txt must exist at repo root');
    const llms = fs.readFileSync(llmsPath, 'utf8');
    const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
    const readme = fs.readFileSync(readmePath, 'utf8');

    assert.equal(pkg.exports['./llms.txt'], './llms.txt');
    assert.ok(readme.includes('llms.txt'), 'README.md must link to llms.txt');

    // Verify all required agent playbook sections & pitfalls
    assert.ok(llms.includes('gelatin-convert') && llms.includes('--emit-ir'));
    assert.ok(!llms.includes('--mode drop-in'), 'drop-in mode must not appear in llms.txt');
    assert.ok(llms.includes('95–99%') || llms.includes('95-99%') || llms.includes('99%+'));
    assert.ok(llms.includes('TODO_GELATIN_MIGRATE'));
    assert.ok(llms.includes('gelatin-migrate.ir.json'));
    assert.ok(llms.includes('gelatin-solve-plan.json'));
    assert.ok(llms.includes('Step 1') && llms.includes('Step 2') && llms.includes('Step 3') && llms.includes('Step 4'));
    assert.ok(llms.includes('defineMaterial'));
    assert.ok(llms.includes('createReadbackRing'));
    assert.ok(llms.includes('uploadTexture'));
    assert.ok(llms.includes('shadowAutoUpdate'));
    assert.ok(llms.includes('invalidateSunShadow'));
    assert.ok(llms.includes('lintNativePurity'));
    assert.ok(llms.includes('evaluateBehavioralJourneys'));
    assert.ok(llms.includes('Reversed-Z'));
    assert.ok(llms.includes('createBindGroup'));
    assert.ok(llms.includes('YXZ'));
  });
});
