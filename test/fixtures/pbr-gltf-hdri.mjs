// Pure untouched Three.js r187 app #1: PBR + MeshPhysicalMaterial (clearcoat/sheen/iridescence)
// + GLTFLoader + RGBELoader/PMREMGenerator + Shadows + OrbitControls + Raycaster.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';

export async function startApp() {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(1);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  document.body.style.margin = '0';
  document.body.style.overflow = 'hidden';
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x161b26);

  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(0, 3.2, 8.5);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.8, 0);
  controls.enableDamping = false;
  controls.update();

  // Load studio HDRI via RGBELoader + PMREMGenerator
  const pmrem = new THREE.PMREMGenerator(renderer);
  const hdrTex = await new RGBELoader().loadAsync('/assets/studio.hdr');
  const envRt = pmrem.fromEquirectangular(hdrTex);
  scene.environment = envRt.texture;
  scene.environmentIntensity = 0.85;

  // Lighting
  const sun = new THREE.DirectionalLight(0xfff4e6, 2.4);
  sun.position.set(5, 8, 6);
  sun.castShadow = true;
  scene.add(sun);

  const amb = new THREE.AmbientLight(0x6680a8, 0.35);
  scene.add(amb);

  // Ground plane
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(20, 20),
    new THREE.MeshStandardMaterial({ color: 0x3b4252, roughness: 0.82, metalness: 0.05 }),
  );
  ground.name = 'ground';
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  // Hero 1: Brushed gold torus knot (MeshStandardMaterial)
  const knot = new THREE.Mesh(
    new THREE.TorusKnotGeometry(0.75, 0.24, 64, 16),
    new THREE.MeshStandardMaterial({ color: 0xe6b84c, roughness: 0.28, metalness: 0.88 }),
  );
  knot.name = 'gold_knot';
  knot.position.set(-2.3, 1.35, 0);
  knot.castShadow = true;
  scene.add(knot);

  // Hero 2: Clearcoat crimson car-paint sphere (MeshPhysicalMaterial)
  const coatSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.95, 32, 24),
    new THREE.MeshPhysicalMaterial({
      color: 0xcc1e2e, roughness: 0.32, metalness: 0.15, clearcoat: 1.0, clearcoatRoughness: 0.08,
    }),
  );
  coatSphere.name = 'clearcoat_sphere';
  coatSphere.position.set(0, 1.05, 0);
  coatSphere.castShadow = true;
  scene.add(coatSphere);

  // Hero 3: Iridescent sapphire cylinder (MeshPhysicalMaterial)
  const iridCyl = new THREE.Mesh(
    new THREE.CylinderGeometry(0.65, 0.65, 1.8, 32),
    new THREE.MeshPhysicalMaterial({
      color: 0x2c64cc, roughness: 0.22, metalness: 0.75, iridescence: 0.85, iridescenceIOR: 1.4,
    }),
  );
  iridCyl.name = 'iridescent_cylinder';
  iridCyl.position.set(2.3, 0.95, 0);
  iridCyl.castShadow = true;
  scene.add(iridCyl);

  // Hero 4: Velvet sheen box (MeshPhysicalMaterial)
  const sheenBox = new THREE.Mesh(
    new THREE.BoxGeometry(1.1, 1.1, 1.1),
    new THREE.MeshPhysicalMaterial({
      color: 0x2e7d5b, roughness: 0.78, metalness: 0.0, sheen: 0.9, sheenRoughness: 0.4, sheenColor: new THREE.Color(0x98f5c8),
    }),
  );
  sheenBox.name = 'velvet_box';
  sheenBox.position.set(0, 0.6, -2.5);
  sheenBox.castShadow = true;
  scene.add(sheenBox);

  // Hero 5: Loaded GLB asset via GLTFLoader
  const gltf = await new GLTFLoader().loadAsync('/assets/hero.glb');
  gltf.scene.name = 'glb_root';
  gltf.scene.position.set(0, 0.85, 2.2);
  gltf.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  scene.add(gltf.scene);

  // Dynamic rebuild group for Gate 4 leak verification
  let tempGroup = new THREE.Group();
  tempGroup.name = 'rebuild_group';
  scene.add(tempGroup);

  const rebuild = (cycle) => {
    for (const ch of [...tempGroup.children]) {
      ch.geometry?.dispose?.();
      ch.material?.dispose?.();
      tempGroup.remove(ch);
    }
    const g = new THREE.BoxGeometry(0.45, 0.45, 0.45);
    const m = new THREE.MeshStandardMaterial({ color: 0x88ccff, roughness: 0.4, metalness: 0.2 });
    const mesh = new THREE.Mesh(g, m);
    mesh.name = `temp_box_${cycle}`;
    mesh.position.set(-2.3, 0.3, 2.2);
    tempGroup.add(mesh);
  };

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'KeyW') { camera.position.z -= 0.4; controls.update(); }
    if (e.code === 'KeyD') { camera.position.x += 0.4; controls.update(); }
  });

  function animate(ts) {
    requestAnimationFrame(animate);
    const simSec = ts * 0.001;
    knot.rotation.y = simSec * 1.1;
    knot.rotation.x = simSec * 0.6;
    coatSphere.position.y = 1.05 + Math.sin(simSec * 2.0) * 0.25;
    iridCyl.rotation.y = -simSec * 0.9;
    gltf.scene.rotation.y = simSec * 0.8;
    renderer.render(scene, camera);
  }

  window.__APP_STATE__ = { THREE, scene, camera, renderer, controls, rebuild };
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
  window.__APP_READY__ = true;
}
