// Pure untouched Three.js r187 app #2: 64 dynamic colored PointLights + 2,000 meshes
// (Fast-Path auto-instancing + 16x9x32 GPU clustered lights) + EffectComposer (UnrealBloomPass + OutputPass).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

export async function startApp() {
  const renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setPixelRatio(1);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.0;
  document.body.style.margin = '0';
  document.body.style.overflow = 'hidden';
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x090b12);

  const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 200);
  camera.position.set(0, 14, 24);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0, 0);
  controls.enableDamping = false;
  controls.update();

  // Gentle ambient base so silhouettes remain crisp everywhere
  scene.add(new THREE.AmbientLight(0x283044, 0.35));
  const dirLight = new THREE.DirectionalLight(0xdce8ff, 0.65);
  dirLight.position.set(8, 16, 10);
  scene.add(dirLight);

  // 2,000 individual meshes sharing 1 geometry & 4 materials (Gelatin auto-instances into 4 batches!)
  const sharedGeom = new THREE.BoxGeometry(0.42, 0.42, 0.42);
  const materials = [
    new THREE.MeshStandardMaterial({ color: 0xb8c4d8, roughness: 0.32, metalness: 0.65 }),
    new THREE.MeshStandardMaterial({ color: 0x8ea0ba, roughness: 0.45, metalness: 0.40 }),
    new THREE.MeshStandardMaterial({ color: 0xd0d8e4, roughness: 0.25, metalness: 0.80 }),
    new THREE.MeshStandardMaterial({ color: 0x6f7f98, roughness: 0.55, metalness: 0.20 }),
  ];

  const cols = 50, rows = 40; // 2,000 meshes!
  const meshes = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const m = new THREE.Mesh(sharedGeom, materials[idx & 3]);
      m.name = `tile_${idx}`;
      const x = (c - (cols - 1) * 0.5) * 0.62;
      const z = (r - (rows - 1) * 0.5) * 0.62;
      m.position.set(x, 0, z);
      scene.add(m);
      meshes.push({ mesh: m, x, z });
    }
  }

  // 64 dynamic colored PointLights orbiting over the 2,000-mesh grid!
  const pointLights = [];
  const palette = [0xff4466, 0x44ccff, 0xffaa33, 0x66ff88, 0xcc66ff, 0xffee55];
  for (let i = 0; i < 64; i++) {
    const col = palette[i % palette.length];
    const pl = new THREE.PointLight(col, 6.0, 9.0, 2);
    const angle = (i / 64) * Math.PI * 2;
    const rad = 3.5 + (i % 4) * 3.0;
    pl.position.set(Math.cos(angle) * rad, 1.4 + (i % 3) * 0.35, Math.sin(angle) * rad);
    scene.add(pl);
    pointLights.push({ light: pl, baseAngle: angle, rad, speed: 0.45 + (i % 5) * 0.12 });
  }

  // EffectComposer with RenderPass + UnrealBloomPass + OutputPass
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloomPass = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.35, 0.4, 0.85);
  composer.addPass(bloomPass);
  composer.addPass(new OutputPass());

  let tempMesh = null;
  const rebuild = (cycle) => {
    if (tempMesh) {
      scene.remove(tempMesh);
      tempMesh.geometry.dispose();
      tempMesh.material.dispose();
    }
    tempMesh = new THREE.Mesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3, metalness: 0.5 }),
    );
    tempMesh.name = `marker_${cycle}`;
    tempMesh.position.set(0, 2.5, 0);
    scene.add(tempMesh);
  };

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
  });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'KeyW') { camera.position.z -= 1.0; controls.update(); }
    if (e.code === 'KeyD') { camera.position.x += 1.0; controls.update(); }
  });

  function animate(ts) {
    requestAnimationFrame(animate);
    const simSec = ts * 0.001;
    for (let i = 0; i < pointLights.length; i++) {
      const p = pointLights[i];
      const a = p.baseAngle + simSec * p.speed;
      p.light.position.x = Math.cos(a) * p.rad;
      p.light.position.z = Math.sin(a) * p.rad;
    }
    // Gentle ripple on center strip so motion liveness is unambiguous without high CPU noise
    for (let i = 0; i < meshes.length; i += 8) {
      const e = meshes[i];
      e.mesh.position.y = Math.sin(e.x * 0.45 + simSec * 2.2) * 0.35;
    }
    composer.render();
  }

  window.__APP_STATE__ = { THREE, scene, camera, renderer, controls, composer, rebuild };
  composer.render();
  requestAnimationFrame(animate);
  window.__APP_READY__ = true;
}
