import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  loadGlslBridge,
  compileGlslToWgsl,
  compileGlslToWgslSync,
  tryCompileGlslToWgslSync,
  getGlslBridgeCacheStats,
  clearGlslBridgeCache,
  GLSL_BRIDGE_CACHE_VERSION,
  packUniformsToUbo,
  packVertexPullBuffer,
} from '../src/glsl-bridge-loader.mjs';
import { ShaderChunk, ShaderLib } from '../src/shader-chunks.mjs';

test('WASM loads cleanly via static bundler-safe URL and compiles GLSL 100 ShaderMaterial + live JS getter UBO packing', async () => {
  const loaderSrc = fs.readFileSync(new URL('../src/glsl-bridge-loader.mjs', import.meta.url), 'utf8');
  assert.match(loaderSrc, /new URL\('\.\.\/dist\/gelatin_glsl_bridge\.wasm', import\.meta\.url\)/);

  const bridge = await loadGlslBridge();
  assert.ok(bridge.exports.compile_glsl_bridge, 'WASM export compile_glsl_bridge missing');

  const res = await compileGlslToWgsl({
    vertexGlsl: `
      precision highp float;
      uniform float uTime;
      uniform bool uEnabled;
      uniform float uWeights[4];
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec3 p = position;
        if (uEnabled) p.y += sin(p.x + uTime) * uWeights[1];
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentGlsl: `
      precision highp float;
      uniform float uTime;
      uniform vec3 uColor;
      uniform sampler2D uMap;
      varying vec2 vUv;
      void main() {
        vec4 t = texture2D(uMap, vUv + vec2(uTime * 0.05, 0.0));
        gl_FragColor = vec4(t.rgb * uColor, t.a);
      }
    `,
  });

  assert.equal(res.ok, true, res.error);
  assert.equal(res.legalizerReport.wgslRoundTripValidated, true);
  assert.equal(res.uniformBinding.group, 2);
  assert.equal(res.uniformBinding.binding, 0);
  assert.equal(res.textureBindings.length, 1);
  assert.equal(res.textureBindings[0].name, 'uMap');
  assert.equal(res.textureBindings[0].textureBinding, 2);
  assert.equal(res.textureBindings[0].samplerBinding, 3);
  assert.equal(res.textureBindings[0].nonFiltering, false);

  // Verify O(1) UBO packing including live JS getters `{ get value() }`
  let liveTime = 1.5;
  let liveEnabled = true;
  const uniforms = {
    uTime: { get value() { return liveTime; } },
    uEnabled: { get value() { return liveEnabled; } },
    uWeights: { value: [0.25, 0.5, 0.75, 1.0] },
    uColor: { value: { r: 0.9, g: 0.4, b: 0.2 } },
  };
  const ubo = new Uint8Array(res.uniformBufferSize);
  packUniformsToUbo(res.uniformLayout, uniforms, ubo);

  const f32 = new Float32Array(ubo.buffer);
  const u32 = new Uint32Array(ubo.buffer);
  const fTime = res.uniformLayout.find((u) => u.name === 'uTime');
  const fEn = res.uniformLayout.find((u) => u.name === 'uEnabled');
  const fW = res.uniformLayout.find((u) => u.name === 'uWeights');
  const fCol = res.uniformLayout.find((u) => u.name === 'uColor');

  assert.ok(Math.abs(f32[fTime.offset >> 2] - 1.5) < 1e-6);
  assert.equal(u32[fEn.offset >> 2], 1);
  assert.ok(Math.abs(f32[(fW.offset + 16) >> 2] - 0.5) < 1e-6);
  assert.ok(Math.abs(f32[(fW.offset + 48) >> 2] - 1.0) < 1e-6);
  assert.ok(Math.abs(f32[fCol.offset >> 2] - 0.9) < 1e-6);
  assert.ok(Math.abs(f32[(fCol.offset >> 2) + 2] - 0.2) < 1e-6);

  // Mutate getter backing variables and re-pack in place
  liveTime = 4.25;
  liveEnabled = false;
  packUniformsToUbo(res.uniformLayout, uniforms, ubo);
  assert.ok(Math.abs(f32[fTime.offset >> 2] - 4.25) < 1e-6);
  assert.equal(u32[fEn.offset >> 2], 0);
});

test('WASM compiles GLSL 300 es texelFetch RGBA32Float bone palette + MRT + Reversed-Z gl_FragDepth', () => {
  const res = compileGlslToWgslSync({
    glslVersion: '300 es',
    isRawShaderMaterial: true,
    nonFilteringTextures: ['treePose'],
    reversedZ: true,
    vertexGlsl: `#version 300 es
      precision highp float;
      in vec3 position;
      in vec2 uv;
      uniform mat4 modelViewMatrix;
      uniform mat4 projectionMatrix;
      uniform sampler2D treePose;
      out vec2 vUv;
      flat out int vInst;
      void main() {
        vec4 bone = texelFetch(treePose, ivec2(0, gl_InstanceID), 0);
        vUv = uv;
        vInst = gl_InstanceID;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position + bone.xyz, 1.0);
      }
    `,
    fragmentGlsl: `#version 300 es
      precision highp float;
      in vec2 vUv;
      flat in int vInst;
      layout(location = 0) out vec4 gAlbedo;
      layout(location = 1) out vec4 gNormal;
      void main() {
        gAlbedo = vec4(vUv, float(vInst) * 0.01, 1.0);
        gNormal = vec4(0.0, 1.0, 0.0, 1.0);
        gl_FragDepth = clamp(gl_FragCoord.z, 0.0, 1.0);
      }
    `,
  });

  assert.equal(res.ok, true, res.error);
  assert.equal(res.legalizerReport.wgslRoundTripValidated, true);
  assert.equal(res.legalizerReport.reversedZFragDepthRemapped, true);
  assert.equal(res.textureBindings.length, 1);
  assert.equal(res.textureBindings[0].name, 'treePose');
  assert.equal(res.textureBindings[0].nonFiltering, true);
  assert.equal(res.textureBindings[0].needsSampler, false);
  assert.equal(res.textureBindings[0].samplerBinding, undefined);
  assert.match(res.vertexWgsl, /textureLoad/);
  assert.doesNotMatch(res.vertexWgsl, /g4_samp_treePose/);
  assert.match(res.fragmentWgsl, /@builtin\(frag_depth\)/);
  assert.equal(res.fragmentOutputs.length, 2);
});

test('WASM compiles ProcThreeTree-style #include + #pragma unroll + parallax raymarch + SSBO vertex pulling with negative instanceColor', () => {
  const res = compileGlslToWgslSync({
    defines: { USE_WIND: true, NUM_DIR_LIGHTS: 2 },
    chunks: {
      wind_fns: `
        vec3 computeWind(vec3 p) {
          return p + vec3(sin(uTime + seed.x) * wind.x * (1.0 - rootPin), 0.0, 0.0);
        }
      `,
      parallax_loop: `
        vec2 curUv = vUv;
        float depth = 0.0;
        for (int s = 0; s < 12; s++) {
          float h = texture2D(uBarkHeight, curUv).r;
          if (h > depth) break;
          curUv -= vec2(0.01, 0.01);
          depth += 0.08333;
        }
      `,
    },
    customAttributes: [
      { name: 'wind', glslType: 'vec4' },
      { name: 'rootPin', glslType: 'float' },
      { name: 'joint', glslType: 'vec3' },
      { name: 'youngSkin', glslType: 'float' },
    ],
    instancedAttributes: [
      { name: 'anchor', glslType: 'vec3', divisor: 1 },
      { name: 'seed', glslType: 'vec4', divisor: 1 },
      { name: 'instanceColor', glslType: 'vec4', divisor: 1 },
    ],
    vertexGlsl: `
      uniform float uTime;
      attribute vec4 wind;
      attribute float rootPin;
      attribute vec3 joint;
      attribute float youngSkin;
      attribute vec3 anchor;
      attribute vec4 seed;
      attribute vec4 instanceColor;
      varying vec2 vUv;
      varying float vYoung;
      varying vec3 vTint;
      #include <wind_fns>
      void main() {
        if (instanceColor.r < 0.0) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          vUv = vec2(0.0);
          vYoung = 0.0;
          vTint = vec3(0.0);
          return;
        }
        vec3 pos = computeWind(position) + anchor + joint * 0.02;
        vUv = uv;
        vYoung = youngSkin;
        vTint = instanceColor.rgb;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
      }
    `,
    fragmentGlsl: `
      struct DirLight { vec3 direction; vec3 color; };
      uniform DirLight dirLights[NUM_DIR_LIGHTS];
      uniform sampler2D uBarkHeight;
      uniform sampler2D uBarkAlbedo;
      uniform sampler2D uMossMap;
      varying vec2 vUv;
      varying float vYoung;
      varying vec3 vTint;
      void main() {
        #include <parallax_loop>
        vec3 col = texture2D(uBarkAlbedo, curUv).rgb * vTint;
        if (vYoung > 0.3) {
          col = mix(col, texture2D(uMossMap, vUv * 2.0).rgb, vYoung);
        }
        vec3 lit = vec3(0.0);
        #pragma unroll_loop_start
        for (int i = 0; i < NUM_DIR_LIGHTS; i++) {
          lit += col * dirLights[ i ].color * float(UNROLLED_LOOP_INDEX + 1) * 0.5;
        }
        #pragma unroll_loop_end
        gl_FragColor = vec4(lit, 1.0);
      }
    `,
  });

  assert.equal(res.ok, true, res.error);
  assert.equal(res.legalizerReport.wgslRoundTripValidated, true);
  assert.equal(res.legalizerReport.unrolledLoops, 1);
  assert.ok(res.legalizerReport.legalizedNonUniformSamples >= 2);
  assert.ok(res.legalizerReport.gradientHoistedSamples >= 2);
  assert.match(res.fragmentWgsl, /textureSampleGrad/);
  assert.match(res.vertexWgsl, /@group\(2\) @binding\(1\)/);
  assert.equal(res.vertexPullLayout.attributes.length, 7);

  // Pack SSBO vertex-pulling buffer & verify negative instanceColor sentinel (-1.0) is preserved bit-exact!
  const pullBuf = packVertexPullBuffer(
    res.vertexPullLayout,
    {
      wind: { array: new Float32Array([0.5, 0.2, 0.1, 1.0, 0.8, 0.1, 0.0, 2.0]), itemSize: 4 },
      rootPin: { array: new Float32Array([1.0, 0.0]), itemSize: 1 },
      joint: { array: new Float32Array([0, 1, 0, 0, 2, 0]), itemSize: 3 },
      youngSkin: { array: new Float32Array([0.1, 0.9]), itemSize: 1 },
      anchor: { array: new Float32Array([10, 0, -5, 20, 0, 5]), itemSize: 3 },
      seed: { array: new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]), itemSize: 4 },
      instanceColor: { array: new Float32Array([-1.0, 0.0, 0.0, 1.0, 0.4, 0.8, 0.2, 1.0]), itemSize: 4 },
    },
    2,
    2,
  );
  const headerU32 = new Uint32Array(pullBuf.buffer, 0, res.vertexPullLayout.headerBytes >> 2);
  const dataF32 = new Float32Array(pullBuf.buffer, res.vertexPullLayout.headerBytes);
  const icAttr = res.vertexPullLayout.attributes.find((a) => a.name === 'instanceColor');
  const baseOff = headerU32[icAttr.slot * 4 + 0];
  const stride = headerU32[icAttr.slot * 4 + 1];
  assert.equal(stride, 4);
  assert.equal(headerU32[icAttr.slot * 4 + 2], 1); // instanced
  assert.equal(headerU32[icAttr.slot * 4 + 3], 1); // divisor = 1
  // Instance 0 carries exact -1.0 cull sentinel!
  assert.equal(dataF32[baseOff], -1.0);
  // Instance 1 carries exact green-tinted RGB!
  assert.ok(Math.abs(dataF32[baseOff + 4] - 0.4) < 1e-6);
  assert.ok(Math.abs(dataF32[baseOff + 5] - 0.8) < 1e-6);
});

test('WASM legalizes post-discard texture2D and recovers cleanly after syntax errors', () => {
  const bad = compileGlslToWgslSync({
    vertexGlsl: 'void main() { gl_Position = vec4(0.0); }',
    fragmentGlsl: 'void main() { INVALID SYNTAX !!! }',
  });
  assert.equal(bad.ok, false);
  assert.match(bad.error, /Naga GLSL parse error/);

  // Next compile must succeed cleanly without corrupted WASM state
  const good = compileGlslToWgslSync({
    vertexGlsl: `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = vec4(position, 1.0); }
    `,
    fragmentGlsl: `
      uniform sampler2D uAlpha;
      uniform sampler2D uDetail;
      varying vec2 vUv;
      void main() {
        if (texture2D(uAlpha, vUv).a < 0.5) discard;
        gl_FragColor = texture2D(uDetail, vUv);
      }
    `,
  });
  assert.equal(good.ok, true, good.error);
  assert.equal(good.legalizerReport.wgslRoundTripValidated, true);
  assert.ok(good.legalizerReport.legalizedNonUniformSamples >= 1);
  assert.ok(good.legalizerReport.gradientHoistedSamples >= 1);
  assert.match(good.fragmentWgsl, /textureSampleGrad/);
});

test('ShadowMaterial compiles cleanly in Naga 31.0.1 with normalBias = 0, normalBias > 0 (USE_SHADOW_NORMAL_BIAS), and instancing', async () => {
  await loadGlslBridge();
  clearGlslBridgeCache();

  // Control: normalBias = 0 (USE_SHADOWMAP without USE_SHADOW_NORMAL_BIAS)
  const noBias = compileGlslToWgslSync({
    vertexGlsl: ShaderLib.shadow.vertexShader,
    fragmentGlsl: ShaderLib.shadow.fragmentShader,
    defines: { USE_SHADOWMAP: 1, NUM_DIR_LIGHT_SHADOWS: 1 },
    chunks: { ...ShaderChunk },
  });
  assert.equal(noBias.ok, true, noBias.error);
  assert.equal(noBias.legalizerReport.wgslRoundTripValidated, true);

  // ProcThreeTree Studio regression: normalBias > 0 (USE_SHADOW_NORMAL_BIAS enabled!)
  const withBias = compileGlslToWgslSync({
    vertexGlsl: ShaderLib.shadow.vertexShader,
    fragmentGlsl: ShaderLib.shadow.fragmentShader,
    defines: { USE_SHADOWMAP: 1, NUM_DIR_LIGHT_SHADOWS: 1, USE_SHADOW_NORMAL_BIAS: 1, USE_FOG: 1, FOG_EXP2: 1 },
    chunks: { ...ShaderChunk },
  });
  assert.equal(withBias.ok, true, withBias.error);
  assert.equal(withBias.legalizerReport.wgslRoundTripValidated, true);
  assert.ok(withBias.vertexInputs.some((vi) => vi.name === 'normal'), 'ShadowMaterial vertex must declare normal input');
  assert.match(withBias.vertexWgsl, /g4ShNrmLen/);

  // Instanced ShadowMaterial with USE_SHADOW_NORMAL_BIAS
  const withInstBias = compileGlslToWgslSync({
    vertexGlsl: ShaderLib.shadow.vertexShader,
    fragmentGlsl: ShaderLib.shadow.fragmentShader,
    defines: { USE_SHADOWMAP: 1, NUM_DIR_LIGHT_SHADOWS: 1, USE_SHADOW_NORMAL_BIAS: 1, USE_INSTANCING: 1 },
    chunks: { ...ShaderChunk },
    instancedAttributes: [{ name: 'instanceMatrix', glslType: 'mat4', divisor: 1 }],
  });
  assert.equal(withInstBias.ok, true, withInstBias.error);
  assert.equal(withInstBias.legalizerReport.wgslRoundTripValidated, true);
});

test('ALL 11 built-in ShaderLib materials compile cleanly in Naga 31.0.1 with USE_SHADOW_NORMAL_BIAS & instancing', async () => {
  await loadGlslBridge();
  for (const [name, lib] of Object.entries(ShaderLib)) {
    for (const instanced of [false, true]) {
      const defines = {
        USE_SHADOWMAP: 1,
        NUM_DIR_LIGHT_SHADOWS: 1,
        NUM_DIR_LIGHTS: 1,
        USE_SHADOW_NORMAL_BIAS: 1,
        ...(instanced ? { USE_INSTANCING: 1 } : {}),
      };
      const res = compileGlslToWgslSync({
        vertexGlsl: lib.vertexShader,
        fragmentGlsl: lib.fragmentShader,
        defines,
        chunks: { ...ShaderChunk },
        instancedAttributes: instanced ? [{ name: 'instanceMatrix', glslType: 'mat4', divisor: 1 }] : [],
      });
      assert.equal(res.ok, true, `ShaderLib.${name} (instanced=${instanced}) failed Naga compile: ${res.error}`);
      assert.equal(res.legalizerReport.wgslRoundTripValidated, true);
    }
  }
});

test('GLSL->WGSL 2-tier content-hashed cache (in-memory + browser localStorage), chunk pruning & streaming WASM', async () => {
  const loaderSrc = fs.readFileSync(new URL('../src/glsl-bridge-loader.mjs', import.meta.url), 'utf8');
  assert.match(loaderSrc, /WebAssembly\.instantiateStreaming/);
  assert.equal(typeof GLSL_BRIDGE_CACHE_VERSION, 'string');

  await loadGlslBridge();

  // Install mock browser localStorage to verify Tier-2 persistent storage hits & quota safety
  const storeMap = new Map();
  let failQuota = false;
  const mockStorage = {
    getItem: (k) => (storeMap.has(k) ? storeMap.get(k) : null),
    setItem: (k, v) => {
      if (failQuota) throw new DOMException('QuotaExceededError');
      storeMap.set(k, String(v));
    },
    removeItem: (k) => { storeMap.delete(k); },
  };
  const origLocalStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  Object.defineProperty(globalThis, 'localStorage', { value: mockStorage, configurable: true, writable: true });

  try {
    clearGlslBridgeCache({ storage: true });
    const req = {
      vertexGlsl: ShaderLib.shadow.vertexShader,
      fragmentGlsl: ShaderLib.shadow.fragmentShader,
      defines: { USE_SHADOWMAP: 1, NUM_DIR_LIGHT_SHADOWS: 1, USE_SHADOW_NORMAL_BIAS: 1 },
      chunks: { ...ShaderChunk },
    };

    // 1. Cold miss -> compiles via WASM & populates both memory and localStorage
    const cold = compileGlslToWgslSync(req);
    assert.equal(cold.ok, true, cold.error);
    let st = getGlslBridgeCacheStats();
    assert.equal(st.misses, 1);
    assert.equal(st.memHits, 0);
    assert.equal(st.storageHits, 0);
    assert.equal(st.storageEntries, 1);

    // 2. Identical request (even with different define key order & mutated UNREFERENCED chunk) -> Tier-1 memory hit!
    const mutatedUnusedChunks = { ...ShaderChunk, meshbasic_frag: '/* unreferenced mutation */' };
    const hit1 = tryCompileGlslToWgslSync({
      vertexGlsl: req.vertexGlsl,
      fragmentGlsl: req.fragmentGlsl,
      defines: { USE_SHADOW_NORMAL_BIAS: 1, NUM_DIR_LIGHT_SHADOWS: 1, USE_SHADOWMAP: 1 },
      chunks: mutatedUnusedChunks,
    });
    assert.equal(hit1.vertexWgsl, cold.vertexWgsl);
    st = getGlslBridgeCacheStats();
    assert.equal(st.memHits, 1);
    assert.equal(st.misses, 1);

    // 3. Simulated browser reload (clear memory only, keep localStorage) -> Tier-2 persistent storage hit!
    clearGlslBridgeCache({ storage: false });
    const hitStorage = tryCompileGlslToWgslSync(req);
    assert.ok(hitStorage && hitStorage.ok === true);
    assert.equal(hitStorage.vertexWgsl, cold.vertexWgsl);
    assert.equal(hitStorage.fragmentWgsl, cold.fragmentWgsl);
    st = getGlslBridgeCacheStats();
    assert.equal(st.storageHits, 1);
    assert.equal(st.misses, 0);

    // 4. Mutating a REFERENCED chunk invalidates the cache key cleanly -> triggers fresh WASM compile!
    const mutatedUsedChunks = {
      ...ShaderChunk,
      beginnormal_vertex: 'vec3 objectNormal = normalize( vec3( normal ) + vec3( 0.0, 1e-6, 0.0 ) );',
    };
    const recompiled = await compileGlslToWgsl({ ...req, chunks: mutatedUsedChunks });
    assert.equal(recompiled.ok, true, recompiled.error);
    st = getGlslBridgeCacheStats();
    assert.equal(st.misses, 1);

    // 5. Persistent storage QuotaExceededError degrades gracefully without breaking compilation
    failQuota = true;
    const quotaSafe = await compileGlslToWgsl({
      vertexGlsl: 'void main() { gl_Position = vec4(position, 1.0); }',
      fragmentGlsl: 'void main() { gl_FragColor = vec4(0.2, 0.4, 0.6, 1.0); }',
    });
    assert.equal(quotaSafe.ok, true, quotaSafe.error);
  } finally {
    failQuota = false;
    clearGlslBridgeCache({ storage: true });
    if (origLocalStorage) Object.defineProperty(globalThis, 'localStorage', origLocalStorage);
    else delete globalThis.localStorage;
  }
});
