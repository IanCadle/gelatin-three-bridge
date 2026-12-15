// Pure untouched Three.js r187 app #3: Custom GLSL 100 ShaderMaterial + chained onBeforeCompile wind sway
// + live JS getter uniform + custom vertex/instanced attributes + negative instanceColor (-1) hiding sentinel!
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export async function startApp() {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(1);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.NoToneMapping;
  document.body.style.margin = '0';
  document.body.style.overflow = 'hidden';
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101824);

  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(0, 3.8, 9.5);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1.0, 0);
  controls.enableDamping = false;
  controls.update();

  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(4, 7, 5);
  scene.add(sun);
  scene.add(new THREE.AmbientLight(0x8899bb, 0.6));

  // Procedural 32x32 checker DataTexture for custom ShaderMaterial
  const texData = new Uint8Array(32 * 32 * 4);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      const o = (y * 32 + x) * 4;
      const chk = ((x >> 2) + (y >> 2)) & 1;
      texData[o] = chk ? 240 : 60;
      texData[o + 1] = chk ? 180 : 120;
      texData[o + 2] = chk ? 90 : 210;
      texData[o + 3] = 255;
    }
  }
  const checkerTex = new THREE.DataTexture(texData, 32, 32, THREE.RGBAFormat);
  checkerTex.wrapS = THREE.RepeatWrapping;
  checkerTex.wrapT = THREE.RepeatWrapping;
  checkerTex.needsUpdate = true;

  let simSec = 0;

  // 1. Custom GLSL 100 ShaderMaterial with live JS getter uniform + custom `wind` vec4 vertex attribute + DataTexture!
  const bannerGeom = new THREE.PlaneGeometry(3.2, 2.4, 24, 16);
  const vCount = bannerGeom.attributes.position.count;
  const windArr = new Float32Array(vCount * 4);
  for (let i = 0; i < vCount; i++) {
    const px = bannerGeom.attributes.position.getX(i);
    const py = bannerGeom.attributes.position.getY(i);
    windArr[i * 4 + 0] = (px + 1.6) / 3.2; // sway amplitude increases from left edge
    windArr[i * 4 + 1] = py * 0.5;
    windArr[i * 4 + 2] = 0.25;
    windArr[i * 4 + 3] = 1.0;
  }
  bannerGeom.setAttribute('wind', new THREE.BufferAttribute(windArr, 4));

  const bannerMat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { get value() { return simSec; } },
      uTint: { value: new THREE.Color(0xffe0b2) },
      uTex: { value: checkerTex },
    },
    vertexShader: `
      uniform float uTime;
      attribute vec4 wind;
      varying vec2 vUv;
      varying float vWave;
      void main() {
        vUv = uv;
        vec3 p = position;
        float w = sin(p.x * 2.5 + uTime * 2.8 + wind.y) * wind.x * wind.z;
        p.z += w;
        vWave = w;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uTint;
      uniform sampler2D uTex;
      varying vec2 vUv;
      varying float vWave;
      void main() {
        vec4 texel = texture2D(uTex, vUv * 2.0);
        float shade = 0.78 + vWave * 0.65;
        gl_FragColor = vec4(texel.rgb * uTint * shade, 1.0);
      }
    `,
  });
  const banner = new THREE.Mesh(bannerGeom, bannerMat);
  banner.name = 'custom_wind_banner';
  banner.position.set(-2.2, 1.5, 0);
  scene.add(banner);

  // 2. Chained onBeforeCompile on InstancedMesh with custom `wind` + instanced `seed` + negative instanceColor (-1) hiding sentinel!
  const stalkGeom = new THREE.BoxGeometry(0.28, 1.8, 0.28, 1, 8, 1);
  const sCount = stalkGeom.attributes.position.count;
  const sWind = new Float32Array(sCount * 4);
  for (let i = 0; i < sCount; i++) {
    const py = stalkGeom.attributes.position.getY(i) + 0.9; // 0 at base -> 1.8 at tip
    sWind[i * 4] = Math.max(0, py / 1.8);
    sWind[i * 4 + 1] = 0.22;
    sWind[i * 4 + 2] = 1.0;
    sWind[i * 4 + 3] = 1.0;
  }
  stalkGeom.setAttribute('wind', new THREE.BufferAttribute(sWind, 4));

  const instCount = 36;
  const seedArr = new Float32Array(instCount * 4);
  for (let i = 0; i < instCount; i++) {
    seedArr[i * 4 + 0] = i * 0.73;
    seedArr[i * 4 + 1] = 1.0 + (i % 3) * 0.2;
    seedArr[i * 4 + 2] = 0;
    seedArr[i * 4 + 3] = 1;
  }
  stalkGeom.setAttribute('seed', new THREE.InstancedBufferAttribute(seedArr, 4));

  const stalkMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55, metalness: 0.05 });
  // Chained hook #1: wind displacement via live JS getter uniform
  const hook1 = (shader) => {
    shader.uniforms.uWindTime = { get value() { return simSec; } };
    shader.vertexShader = `uniform float uWindTime;\nattribute vec4 wind;\nattribute vec4 seed;\n` +
      shader.vertexShader.replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>\nfloat sway = sin(uWindTime * 2.4 + seed.x) * wind.x * wind.x * wind.y;\ntransformed.x += sway;`,
      );
  };
  // Chained hook #2: negative signed float instanceColor sentinel hides instance in fragment!
  stalkMat.onBeforeCompile = (shader, r) => {
    hook1(shader, r);
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `#if defined( USE_COLOR ) || defined( USE_INSTANCING_COLOR )\nif ( vColor.r < 0.0 ) discard;\n#endif\n#include <color_fragment>`,
    );
  };

  const stalks = new THREE.InstancedMesh(stalkGeom, stalkMat, instCount);
  stalks.name = 'wind_stalks_instanced';
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  for (let i = 0; i < instCount; i++) {
    const gx = (i % 6) - 2.5;
    const gz = Math.floor(i / 6) - 2.5;
    dummy.position.set(1.8 + gx * 0.62, 0.9, gz * 0.62);
    dummy.updateMatrix();
    stalks.setMatrixAt(i, dummy.matrix);
    if (i % 4 === 0) {
      // Negative sentinel hides every 4th instance!
      color.setRGB(-1, -1, -1);
    } else {
      color.setRGB(0.25 + (i % 5) * 0.12, 0.62 + (i % 3) * 0.1, 0.30);
    }
    stalks.setColorAt(i, color);
  }
  stalks.instanceMatrix.needsUpdate = true;
  if (stalks.instanceColor) stalks.instanceColor.needsUpdate = true;
  scene.add(stalks);

  // Solid reference Fast-Path plinth sitting cleanly alongside custom shaders (tests Reversed-Z depth intersection!)
  const plinth = new THREE.Mesh(
    new THREE.BoxGeometry(8.5, 0.25, 5.5),
    new THREE.MeshStandardMaterial({ color: 0x364152, roughness: 0.85, metalness: 0.05 }),
  );
  plinth.name = 'plinth';
  plinth.position.set(0.2, -0.125, 0);
  scene.add(plinth);

  let tempMesh = null;
  const rebuild = (cycle) => {
    if (tempMesh) {
      scene.remove(tempMesh);
      tempMesh.geometry.dispose();
      tempMesh.material.dispose();
    }
    tempMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.35, 16, 12),
      new THREE.ShaderMaterial({
        uniforms: { uCycle: { value: cycle * 0.2 } },
        vertexShader: `void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: `uniform float uCycle; void main() { gl_FragColor = vec4(0.3 + uCycle * 0.1, 0.7, 0.95, 1.0); }`,
      }),
    );
    tempMesh.name = `temp_shader_${cycle}`;
    tempMesh.position.set(-2.2, 0.35, 1.6);
    scene.add(tempMesh);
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
    simSec = ts * 0.001;
    renderer.render(scene, camera);
  }

  window.__APP_STATE__ = { THREE, scene, camera, renderer, controls, rebuild };
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
  window.__APP_READY__ = true;
}
