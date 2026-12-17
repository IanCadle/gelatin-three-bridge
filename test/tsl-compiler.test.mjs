import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import zlib from 'node:zlib';
import {
  loadGlslBridge,
  validateWgslSync,
  packUniformsToUbo,
} from '../src/glsl-bridge-loader.mjs';
import {
  LineBasicNodeMaterial,
  MeshLambertNodeMaterial,
  MeshStandardNodeMaterial,
  NodeMaterial,
} from '../src/webgpu.mjs';
import { ZSTDDecoder } from '../src/addons/libs/zstddec.module.mjs';
import {
  zipSync,
  unzipSync,
  deflateSync,
  inflateSync,
  zlibSync,
  unzlibSync,
  gzipSync,
  gunzipSync,
  decompressSync,
  strToU8,
  strFromU8,
} from '../src/addons/libs/fflate.module.mjs';
import * as TWEEN from '../src/addons/libs/tween.module.mjs';
import {
  compileNodeMaterial,
  LightingModel,
  PhysicalLightingModel,
  EnvironmentNode,
  Fn,
  If,
  Loop,
  Switch,
  Break,
  Continue,
  Discard,
  Var,
  float,
  int,
  uint,
  bool,
  vec2,
  vec3,
  vec4,
  ivec2,
  mat2,
  mat3,
  color,
  uniform,
  uniformArray,
  renderGroup,
  attribute,
  instancedBufferAttribute,
  varying,
  varyingProperty,
  texture,
  texture3D,
  cubeTexture,
  textureLoad,
  pmremTexture,
  shadow,
  positionLocal,
  positionGeometry,
  positionWorld,
  positionViewDirection,
  normalLocal,
  normalWorld,
  normalWorldGeometry,
  tangentLocal,
  uv,
  screenUV,
  screenCoordinate,
  screenSize,
  frontFacing,
  modelWorldMatrix,
  cameraPosition,
  cameraViewMatrix,
  cameraProjectionMatrix,
  cameraWorldMatrix,
  time,
  matcapUV,
  diffuseColor,
  roughness,
  materialRoughness,
  materialMetalness,
  materialEmissive,
  materialEnvIntensity,
  materialReference,
  vertexColor,
  equirectUV,
  transformNormalToView,
  sRGBTransferOETF,
  transpose,
  rotate,
  sin,
  cos,
  dot,
  length,
  normalize,
  mix,
  clamp,
  saturate,
  oneMinus,
  smoothstep,
  pow,
  inverseSqrt,
  radians,
  reciprocal,
  or,
  and,
  not,
  remapClamp,
  mx_noise_float,
  mx_fractal_noise_float,
  mx_fractal_noise_vec3,
  mx_worley_noise_float,
  mx_worley_noise_vec2,
  mx_worley_noise_vec3,
  mrt,
} from '../src/tsl.mjs';

function assertNagaValid(compiled, label) {
  assert.equal(compiled.ok, true, `${label}: compileNodeMaterial failed`);
  const vRes = validateWgslSync(compiled.vertexWgsl);
  assert.equal(
    vRes.ok,
    true,
    `${label} VERTEX WGSL failed naga 31.0.1 validation:\n${vRes.error}\n--- VERTEX WGSL ---\n${compiled.vertexWgsl}`,
  );
  const fRes = validateWgslSync(compiled.fragmentWgsl);
  assert.equal(
    fRes.ok,
    true,
    `${label} FRAGMENT WGSL failed naga 31.0.1 validation:\n${fRes.error}\n--- FRAGMENT WGSL ---\n${compiled.fragmentWgsl}`,
  );
}

test('TSL Tier 1: pure fragment PBR NodeMaterial classifies as field-graph, validates in naga 31.0.1, and packs live JS getter uniforms', async () => {
  await loadGlslBridge();

  let liveTint = [0.2, 0.7, 0.9];
  const uTint = uniform({ name: 'uTint', get value() { return liveTint; } }, 'vec3');
  const uRough = uniform({ name: 'uRough', value: 0.35 }, 'float');

  const compiled = compileNodeMaterial({
    colorNode: uTint.mul(mix(vec3(0.4, 0.4, 0.4), vec3(1.0, 1.0, 1.0), uv().y)),
    roughnessNode: uRough.clamp(0.05, 0.95),
    metalnessNode: float(0.2),
  });

  assert.equal(compiled.tier, 'field-graph');
  assertNagaValid(compiled, 'Tier 1 PBR');

  // Verify live JS getter packing into std140 UBO
  const ubo = new Uint8Array(compiled.uniformBufferSize);
  const uMap = Object.fromEntries(
    compiled.uniformLayout.filter((f) => f.uniformNode).map((f) => [f.name, f.uniformNode]),
  );
  packUniformsToUbo(compiled.uniformLayout, uMap, ubo);
  const f32 = new Float32Array(ubo.buffer);
  const tintField = compiled.uniformLayout.find((f) => f.name === 'uTint');
  assert.ok(Math.abs(f32[(tintField.offset >> 2) + 0] - 0.2) < 1e-6);
  assert.ok(Math.abs(f32[(tintField.offset >> 2) + 2] - 0.9) < 1e-6);

  liveTint = [0.95, 0.15, 0.35];
  packUniformsToUbo(compiled.uniformLayout, uMap, ubo);
  assert.ok(Math.abs(f32[(tintField.offset >> 2) + 0] - 0.95) < 1e-6);
});

test('TSL Tier 2 (ProcThreeTree/src/webgpu.js): positionNode + Fn + If + SSBO attribute/instancedAttribute + modelWorldMatrix.element + frontFacing.select + Discard', () => {
  const leafTex = { name: 'leafAlbedo' };
  const uWindAmp = uniform({ name: 'uWindAmp', value: 0.35 }, 'float');

  const applyWind = Fn(([posIn]) => {
    const w = attribute('wind', 'vec4');
    const anchor = instancedBufferAttribute('anchor', 'vec3');
    const worldCol0 = modelWorldMatrix.element(0);
    const phase = time.mul(1.8).add(dot(anchor, worldCol0.xyz)).toVar('phase');
    const disp = posIn.toVar('disp');
    If(w.x.greaterThan(0.01), () => {
      disp.addAssign(vec3(sin(phase).mul(uWindAmp).mul(w.x), cos(phase).mul(0.05), float(0.0)));
    });
    return disp;
  });

  const leafShading = Fn(() => {
    const tex = texture(leafTex, uv());
    const n = frontFacing.select(normalWorld, normalWorld.negate());
    const wrapLit = dot(n, normalize(vec3(0.4, 0.9, 0.2))).mul(0.5).add(0.5).saturate();
    return vec4(tex.rgb.mul(wrapLit), tex.a);
  });

  const compiled = compileNodeMaterial({
    positionNode: applyWind(positionLocal),
    colorNode: leafShading(),
    alphaTestNode: float(0.45),
    roughnessNode: float(0.65),
  });

  assert.equal(compiled.tier, 'wgsl-node-builder');
  assert.ok(compiled.vertexPullLayout, 'expected SSBO vertexPullLayout for wind & anchor');
  assert.equal(compiled.vertexPullLayout.attributes.length, 2);
  assert.match(compiled.vertexWgsl, /g4_pull_vec4/);
  assert.match(compiled.vertexWgsl, /g4_pull_vec3/);
  assert.match(compiled.fragmentWgsl, /inF\.frontFacing/);
  assert.match(compiled.fragmentWgsl, /discard;/);
  assertNagaValid(compiled, 'ProcThreeTree WebGPU/TSL');
});

test('TSL Tier 2 (boytchev/tsl-textures): imperative Loop + If/ElseIf/Else + Switch + Break/Continue/Discard + MaterialX noise + swizzles', () => {
  const uMode = uniform({ name: 'uMode', value: 1 }, 'int');

  const proceduralMarble = Fn(([pIn]) => {
    const acc = float(0.0).toVar('acc');
    const freq = float(1.0).toVar('freq');
    const warped = pIn.xzy.add(tangentLocal.mul(0.1)).toVar('warped');

    Loop({ start: int(0), end: int(5), type: 'int', condition: '<' }, ({ i }) => {
      If(i.equal(int(2)), () => {
        Continue();
      });
      const n = mx_noise_float(warped.mul(freq), float(0.5), float(0.0));
      acc.addAssign(n.abs().pow2());
      freq.mulAssign(2.03);
      If(acc.greaterThan(1.8), () => {
        Break();
      });
    });

    const outCol = vec3(0.0, 0.0, 0.0).toVar('outCol');
    Switch(uMode, ({ Case, Default }) => {
      Case(0, () => {
        outCol.assign(mx_fractal_noise_vec3(pIn, int(3), float(2.0), float(0.5), float(1.0)));
      });
      Case(1, () => {
        const w = mx_worley_noise_float(pIn.mul(3.0), float(0.9));
        const eq = equirectUV(normalize(pIn));
        outCol.assign(vec3(acc.remap(0, 1.5, 0.1, 0.9), w.oneMinus(), eq.x));
      });
      Default(() => {
        outCol.assign(color('#ff8844'));
      });
    });

    If(acc.lessThan(0.001), () => {
      Discard();
    }).ElseIf(acc.greaterThan(1.5), () => {
      outCol.mulAssign(1.2);
    }).Else(() => {
      outCol.addAssign(vec3(0.02, 0.03, 0.04));
    });

    return outCol;
  });

  const compiled = compileNodeMaterial({
    colorNode: proceduralMarble(positionGeometry),
    roughnessNode: mx_fractal_noise_float(positionGeometry, int(4), float(2.0), float(0.5), float(0.5)).saturate(),
  });

  assert.equal(compiled.tier, 'wgsl-node-builder');
  assert.match(compiled.fragmentWgsl, /for \(var i_/);
  assert.match(compiled.fragmentWgsl, /switch \(/);
  assert.match(compiled.fragmentWgsl, /tsl_mx_noise_f32/);
  assert.match(compiled.fragmentWgsl, /tsl_mx_worley_f32/);
  assert.match(compiled.fragmentWgsl, /tsl_equirect_uv/);
  assertNagaValid(compiled, 'tsl-textures imperative procedural');
});

test('TSL Tier 2 (norio/tokyo-platform): PhysicalLightingModel + EnvironmentNode subclasses with Data3DTexture probes & pmremTexture', () => {
  const probeVolTex = { name: 'daylightProbe3D' };
  const envCubeTex = { name: 'stationPMREM' };
  const uEclipse = uniform({ name: 'uEclipse', value: 0.25 }, 'float');

  class StationLightingModel extends PhysicalLightingModel {
    direct(lightData, builder) {
      super.direct(lightData, builder);
      // Analytical moving train shadow modulation
      const trainMask = smoothstep(-2.0, 2.0, positionWorld.x);
      builder.context.reflectedLight.directDiffuse.mulAssign(mix(0.35, 1.0, trainMask));
    }
    indirectDiffuse(builder) {
      const uvw = positionWorld.mul(0.05).add(vec3(0.5, 0.5, 0.5)).saturate();
      builder.context.iblIrradiance = texture3D(probeVolTex, uvw).level(float(0.0)).rgb;
      super.indirectDiffuse(builder);
    }
    finish(builder) {
      super.finish(builder);
      // Emergency tube surge during eclipse
      builder.context.outgoingLight.addAssign(vec3(0.1, 0.35, 0.5).mul(uEclipse));
    }
  }

  class RadianceOnlyEnvironmentNode extends EnvironmentNode {
    setup(builder) {
      const R = normalize(positionWorld.sub(cameraPosition));
      return pmremTexture(envCubeTex, R, builder.context.roughness).rgb;
    }
  }

  const compiled = compileNodeMaterial({
    colorNode: color(0x8899aa),
    roughnessNode: float(0.28),
    metalnessNode: float(0.75),
    lightingModel: new StationLightingModel(),
    environmentNode: new RadianceOnlyEnvironmentNode(envCubeTex),
  });

  assert.equal(compiled.tier, 'wgsl-node-builder');
  assert.equal(compiled.textureBindings.length, 2);
  assert.ok(compiled.textureBindings.some((t) => t.dimension === '3d'));
  assert.ok(compiled.textureBindings.some((t) => t.dimension === 'cube'));
  assert.match(compiled.fragmentWgsl, /texture_3d<f32>/);
  assert.match(compiled.fragmentWgsl, /texture_cube<f32>/);
  assertNagaValid(compiled, 'tokyo-platform StationLightingModel + EnvironmentNode');
});

test('TSL Tier 2 (norio/tokyo-platform): QuadMesh post-FX 32-step volumetric shadow loop (texture.sample().compare())', () => {
  const sceneTex = { name: 'sceneColor' };
  const shadowDepthTex = { name: 'sunShadowDepth' };

  const volumetricShafts = Fn(() => {
    const base = texture(sceneTex, screenUV).rgb;
    const acc = float(0.0).toVar('shafts');
    const pxRatio = screenCoordinate.div(screenSize);
    Loop(32, ({ i }) => {
      const t = i.toFloat().div(32.0);
      const sampleUv = mix(screenUV, vec2(0.5, 0.2), t.mul(0.4));
      const lit = texture(shadowDepthTex).sample(sampleUv).compare(t.mul(0.8).add(0.1));
      acc.addAssign(lit.mul(0.03125));
    });
    return vec4(base.add(vec3(1.0, 0.85, 0.6).mul(acc).mul(pxRatio.y.clamp(0.2, 1.0))), float(1.0));
  });

  const compiled = compileNodeMaterial(
    { fragmentNode: volumetricShafts() },
    { isQuadPass: true },
  );

  assert.equal(compiled.tier, 'wgsl-node-builder');
  assert.equal(compiled.vertexInputs.length, 0);
  assert.ok(compiled.textureBindings.some((t) => t.isComparison));
  assert.match(compiled.fragmentWgsl, /texture_depth_2d/);
  assert.match(compiled.fragmentWgsl, /sampler_comparison/);
  assert.match(compiled.fragmentWgsl, /textureSampleCompareLevel/);
  assertNagaValid(compiled, 'tokyo-platform QuadMesh 32-step shadow shafts');
});

test('TSL Tier 2: MRT multi-attachment outputs + custom cross-stage varying()', () => {
  const vHeight = varying(positionLocal.y.mul(0.5).add(0.5), 'vHeight');
  const compiled = compileNodeMaterial({
    mrtNode: mrt({
      albedo: vec4(vec3(vHeight, oneMinus(vHeight), float(0.4)), float(1.0)),
      normal: vec4(normalWorld.mul(0.5).add(vec3(0.5, 0.5, 0.5)), float(1.0)),
      meta: vec4(float(0.3), float(0.7), time.sin().mul(0.5).add(0.5), float(1.0)),
    }),
  });

  assert.equal(compiled.tier, 'wgsl-node-builder');
  assert.equal(compiled.fragmentOutputs.length, 3);
  assert.match(compiled.vertexWgsl, /@location\(8\) vHeight: f32/);
  assert.match(compiled.fragmentWgsl, /@location\(8\) vHeight: f32/);
  assert.match(compiled.fragmentWgsl, /@location\(2\) out_meta: vec4<f32>/);
  assertNagaValid(compiled, 'MRT + custom varying');
});

test('TSL Gap-to-Green (norio/tokyo-platform): all camera/material/textureLoad/cubeTexture/uniformArray/varyingProperty/mat2/transpose/sRGBTransferOETF/shadow nodes validate in naga 31.0.1', () => {
  const linearZTex = { name: 'linearZ' };
  const probeCubeTex = { name: 'stationProbe' };
  const shadowTexPlaceholder = { name: 'shadowInit' };
  const shadowTexLive = { name: 'shadowRealDepth' };

  const uNose = uniform(-180).setGroup(renderGroup);
  assert.equal(uNose.group, renderGroup);

  const steps = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [1.0, 0.9, 0.8]];
  const stepArr = uniformArray(steps, 'vec3');
  const texNode = texture(shadowTexPlaceholder);
  const sampledNode = texNode.sample(uv());
  texNode.value = shadowTexLive;
  assert.equal(texNode.value, shadowTexLive);
  assert.equal(sampledNode.value, shadowTexLive);

  const vTicketUV = varyingProperty('vec2', 'vTicketUV');
  const vDustLight = varyingProperty('float', 'vDustLight');
  const sunShadow = shadow({ isDirectionalLight: true, shadow: { mapSize: { width: 2048, height: 2048 } } });
  const rtOut = sunShadow.setupRenderTarget({ mapSize: { width: 1024, height: 1024 } });
  assert.equal(rtOut.shadowMap.width, 1024);

  const vertFn = Fn(() => {
    const c = cos(time);
    const s = sin(time);
    const rot2 = mat2(c, s, s.negate(), c);
    vTicketUV.assign(rot2.mul(uv()));
    const skyDir = mat3(cameraViewMatrix).mul(positionGeometry);
    const camRot = mat3(cameraWorldMatrix);
    const camRotInv = transpose(camRot);
    const worldDir = camRotInv.mul(skyDir);
    vDustLight.assign(dot(worldDir, normalWorldGeometry).clamp(0, 1));
    return positionLocal.add(vec3(0, uNose.mul(0.0001), 0));
  });

  const fragFn = Fn(() => {
    const zVal = textureLoad(linearZTex, ivec2(screenCoordinate)).r;
    const invLen = inverseSqrt(zVal.mul(zVal).add(1e-4));
    const probeCol = cubeTexture(probeCubeTex, positionViewDirection, float(0.95)).rgb;
    const stepCol = stepArr.element(int(2));
    const customScale = materialReference('patinaScale', 'float');
    const matSum = diffuseColor.rgb
      .mul(oneMinus(roughness))
      .add(materialEmissive)
      .add(probeCol.mul(materialEnvIntensity))
      .add(stepCol.mul(materialMetalness).mul(materialRoughness))
      .mul(customScale.add(1.0))
      .mul(sunShadow)
      .mul(vDustLight.add(0.1))
      .mul(invLen.clamp(0.1, 2.0));
    const projW = cameraProjectionMatrix.element(3).w;
    const sampled = sampledNode.rgb.mul(vTicketUV.x.add(projW).clamp(0, 1));
    return vec4(sRGBTransferOETF(matSum.add(sampled)), float(1.0));
  });

  const compiled = compileNodeMaterial({
    positionNode: vertFn(),
    colorNode: fragFn(),
  });

  assert.equal(compiled.tier, 'wgsl-node-builder');
  assert.match(compiled.vertexWgsl, /var<private> tsl_vp_vTicketUV: vec2<f32>/);
  assert.match(compiled.vertexWgsl, /transpose\(/);
  assert.match(compiled.vertexWgsl, /mat2x2<f32>/);
  assert.match(compiled.fragmentWgsl, /textureLoad\(/);
  assert.match(compiled.fragmentWgsl, /texture_cube<f32>/);
  assert.match(compiled.fragmentWgsl, /tsl_srgb_oetf\(/);
  assert.match(compiled.fragmentWgsl, /array<vec4<f32>, 4>/);
  // Ensure textureLoad-only texture emitted NO sampler binding
  const linZBinding = compiled.textureBindings.find((b) => b.texRef === linearZTex);
  assert.ok(linZBinding, 'expected linearZ texture binding');
  assert.equal(linZBinding.needsSampler, false);
  assert.equal(linZBinding.samplerBinding, -1);
  // Ensure live .value swap propagated to sampledNode's binding
  assert.ok(compiled.textureBindings.some((b) => b.texRef === shadowTexLive));
  assertNagaValid(compiled, 'tokyo-platform full 32-node surface');
});

test('TSL Gap-to-Green (boytchev/tsl-textures): rotate (2D/3D), remapClamp, transformNormalToView, matcapUV, mx_worley_vec2/vec3, radians, or/and/not, reciprocal, vertexColor validate in naga 31.0.1', () => {
  const matcapTex = { name: 'matcap' };

  const tslTexFn = Fn(([p]) => {
    const ang = radians(float(45.0));
    const p2 = rotate(uv(), ang);
    const p3 = rotate(p, vec3(ang, ang.mul(0.5), float(0.25)));
    const w2 = mx_worley_noise_vec2(p3.mul(2.5), float(0.9));
    const w3 = mx_worley_noise_vec3(p3.mul(1.8), float(0.8));
    const nView = transformNormalToView(normalLocal);
    const mc = texture(matcapTex, matcapUV).rgb;
    const cond = or(w2.x.greaterThan(0.2), and(w3.y.lessThan(0.8), not(p2.x.lessThan(0.0))));
    const mask = cond.select(float(1.0), float(0.4));
    const inv = reciprocal(w3.z.add(1.0));
    const remapped = remapClamp(w2.y.sub(w2.x), 0.0, 0.5, 0.1, 1.0);
    const vCol = vertexColor().rgb;
    return vec4(mc.mul(mask).add(vCol.mul(inv)).add(nView.abs().mul(remapped)), float(1.0));
  });

  const compiled = compileNodeMaterial({
    colorNode: tslTexFn(positionGeometry),
    roughnessNode: float(0.35),
  });

  assert.match(compiled.fragmentWgsl, /tsl_rotate2d\(/);
  assert.match(compiled.fragmentWgsl, /tsl_rotate3d\(/);
  assert.match(compiled.fragmentWgsl, /tsl_mx_worley_vec2\(/);
  assert.match(compiled.fragmentWgsl, /tsl_mx_worley_vec3\(/);
  assert.match(compiled.fragmentWgsl, /tsl_matcap_uv\(/);
  assert.match(compiled.fragmentWgsl, /inF\.vCol/);
  assertNagaValid(compiled, 'tsl-textures full missing-node suite');

  // Verify Fn.setLayout(), mutable Fn parameter assignment, multi-arg mul/add/mulAssign, and 3D Loop(3, 3, 3, ...)
  const tslLayoutFn = Fn(([p, scale]) => {
    p.addAssign(vec3(0.1, 0.2, 0.3));
    p.x.assign(p.x.abs());
    const acc = float(1.0).toVar('acc');
    Loop(3, 3, 3, ({ i, j, k }) => {
      const cell = vec3(i, j, k).sub(1);
      acc.addAssign(p.mul(scale, 0.5).add(cell, 1).length().mul(0.01));
    });
    acc.mulAssign(acc, 0.5);
    return vec3(acc, acc.inverseSqrt(), acc.clamp(0, 1));
  }).setLayout({
    name: 'tslLayoutFn',
    type: 'vec3',
    inputs: [
      { name: 'p', type: 'vec3' },
      { name: 'scale', type: 'float' },
    ],
  });

  const compiledLayout = compileNodeMaterial({
    colorNode: tslLayoutFn(positionGeometry, 2.0),
  });
  assertNagaValid(compiledLayout, 'tsl-textures Fn.setLayout + mutable params + 3D Loop');
});

test('three/webgpu: LineBasicNodeMaterial and MeshLambertNodeMaterial compile cleanly and validate in naga 31.0.1', () => {
  const lineMat = new LineBasicNodeMaterial({ color: 0x33ccff, linewidth: 2 });
  assert.equal(lineMat.isLineBasicNodeMaterial, true);
  assert.equal(lineMat.isNodeMaterial, true);
  lineMat.colorNode = vec3(0.2, 0.8, 1.0).mul(uv().x.add(0.2));
  const lineCompiled = compileNodeMaterial(lineMat);
  assertNagaValid(lineCompiled, 'LineBasicNodeMaterial');

  const lambertMat = new MeshLambertNodeMaterial({ color: 0xccaa88 });
  assert.equal(lambertMat.isMeshLambertNodeMaterial, true);
  assert.equal(lambertMat.isNodeMaterial, true);
  lambertMat.colorNode = mix(vec3(0.4, 0.3, 0.2), vec3(0.8, 0.7, 0.6), normalWorld.y.saturate());
  const lambertCompiled = compileNodeMaterial(lambertMat);
  assertNagaValid(lambertCompiled, 'MeshLambertNodeMaterial');
});

test('addons/libs/zstddec.module.mjs: ZSTDDecoder decodes every mip level of real tokyo-platform Zstd KTX2 texture', async () => {
  const decoder = new ZSTDDecoder();
  await decoder.init();

  const ktxPath = new URL('../bench-repos/tokyo-platform/public/textures/ballast.ktx2', import.meta.url);
  if (!fs.existsSync(ktxPath)) {
    // Fresh-clone CI (no local gitignored bench-repos/): verify real RFC 8878 Zstd raw/RLE frame decoding
    const payload = Buffer.from('Gelatin ZSTDDecoder CI frame check!', 'utf8');
    // Minimal valid RFC 8878 Zstd frame: magic (4B) + FHD (1B single-segment) + FCS (1B) + raw last-block header (3B) + payload
    const header = Buffer.alloc(9);
    header.writeUInt32LE(0xFD2FB528, 0); // Zstd magic
    header[4] = 0x20; // Single_Segment_Flag=1, FCS=1 byte
    header[5] = payload.length;
    const blockHdr = (payload.length << 3) | 1; // Last_Block=1, Block_Type=0 (Raw)
    header[6] = blockHdr & 0xff;
    header[7] = (blockHdr >> 8) & 0xff;
    header[8] = (blockHdr >> 16) & 0xff;
    const frame = new Uint8Array(Buffer.concat([header, payload]));
    const decoded = decoder.decode(frame, payload.length);
    assert.equal(Buffer.from(decoded).toString('utf8'), payload.toString('utf8'));
    return;
  }
  const bytes = new Uint8Array(fs.readFileSync(ktxPath));
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  // KTX2 header: magic(12) + vkFormat(4) + typeSize(4) + pixelWidth(4) + pixelHeight(4) + ... + levelCount(4 @ 40) + supercompressionScheme(4 @ 44)
  const pixelWidth = dv.getUint32(20, true);
  const pixelHeight = dv.getUint32(24, true);
  const levelCount = Math.max(1, dv.getUint32(40, true));
  const supercompressionScheme = dv.getUint32(44, true);
  assert.equal(supercompressionScheme, 2, 'ballast.ktx2 must use Zstd supercompression (scheme 2)');
  assert.ok(levelCount >= 1 && pixelWidth > 0 && pixelHeight > 0);

  // Level index starts at byte 80; each level entry is 24 bytes (uint64 byteOffset, uint64 byteLength, uint64 uncompressedByteLength)
  for (let i = 0; i < levelCount; i++) {
    const off = 80 + i * 24;
    const byteOffset = Number(dv.getBigUint64(off, true));
    const byteLength = Number(dv.getBigUint64(off + 8, true));
    const uncompressedByteLength = Number(dv.getBigUint64(off + 16, true));
    const levelData = bytes.subarray(byteOffset, byteOffset + byteLength);
    const decoded = decoder.decode(levelData, uncompressedByteLength);
    assert.equal(decoded.byteLength, uncompressedByteLength, `mip ${i} decoded length mismatch`);
    assert.equal(decoded.buffer.byteLength, uncompressedByteLength, `mip ${i} backing ArrayBuffer must be tightly sized`);

    // Cross-check exact byte parity against Node's native zstdDecompressSync when available (Node 22.15+)
    if (typeof zlib.zstdDecompressSync === 'function') {
      const ref = zlib.zstdDecompressSync(levelData);
      assert.equal(Buffer.compare(Buffer.from(decoded), ref), 0, `mip ${i} byte mismatch vs node:zlib zstd`);
    }
  }
});

test('addons/libs/fflate.module.mjs: zipSync/unzipSync, deflate/inflate, zlib/unzlib, gzip/gunzip cross-validated against node:zlib', () => {
  // UTF-8 round-trip (ASCII + CJK + emoji)
  const sampleText = 'Gelatin @gelatin/three-bridge 東京ホーム 🌳 '.repeat(64);
  const sampleBytes = strToU8(sampleText);
  assert.equal(strFromU8(sampleBytes), sampleText);

  // Deflate <-> Node zlib.inflateRawSync & Node zlib.deflateRawSync (dynamic Huffman!) <-> inflateSync
  const def = deflateSync(sampleBytes);
  assert.ok(def.length < sampleBytes.length, 'LZ77 fixed-Huffman deflate should compress repetitive text');
  assert.equal(Buffer.compare(Buffer.from(zlib.inflateRawSync(def)), Buffer.from(sampleBytes)), 0);
  assert.equal(Buffer.compare(Buffer.from(inflateSync(def)), Buffer.from(sampleBytes)), 0);

  const nodeDynDef = new Uint8Array(zlib.deflateRawSync(sampleBytes, { level: 9 }));
  assert.equal(Buffer.compare(Buffer.from(inflateSync(nodeDynDef)), Buffer.from(sampleBytes)), 0);

  // Stored deflate (level 0)
  const stored = deflateSync(sampleBytes, { level: 0 });
  assert.equal(Buffer.compare(Buffer.from(inflateSync(stored)), Buffer.from(sampleBytes)), 0);

  // Gzip & Zlib cross-validation
  const gz = gzipSync(sampleBytes, { filename: 'hello.txt' });
  assert.equal(Buffer.compare(Buffer.from(zlib.gunzipSync(gz)), Buffer.from(sampleBytes)), 0);
  assert.equal(Buffer.compare(Buffer.from(gunzipSync(gz)), Buffer.from(sampleBytes)), 0);
  assert.equal(Buffer.compare(Buffer.from(decompressSync(gz)), Buffer.from(sampleBytes)), 0);

  const zl = zlibSync(sampleBytes);
  assert.equal(Buffer.compare(Buffer.from(zlib.inflateSync(zl)), Buffer.from(sampleBytes)), 0);
  assert.equal(Buffer.compare(Buffer.from(unzlibSync(zl)), Buffer.from(sampleBytes)), 0);
  assert.equal(Buffer.compare(Buffer.from(decompressSync(zl)), Buffer.from(sampleBytes)), 0);

  // PKZIP multi-file archive (matching ez-tree `zipSync(files)` pattern with binary GLB + nested paths)
  const fakeGlb = new Uint8Array(4096);
  for (let i = 0; i < fakeGlb.length; i++) fakeGlb[i] = (i * 37 + (i >>> 3)) & 0xff;
  const archive = zipSync({
    'tree_LOD0.glb': fakeGlb,
    'meta/manifest.txt': sampleBytes,
    'tiny.bin': [new Uint8Array([1, 2, 3, 4]), { level: 0 }],
  });
  // Verify PKZIP local header magic & EOCD magic
  assert.equal(archive[0], 0x50);
  assert.equal(archive[1], 0x4b);
  assert.equal(archive[2], 0x03);
  assert.equal(archive[3], 0x04);

  const unpacked = unzipSync(archive);
  assert.deepEqual(Object.keys(unpacked).sort(), ['meta/manifest.txt', 'tiny.bin', 'tree_LOD0.glb']);
  assert.equal(Buffer.compare(Buffer.from(unpacked['tree_LOD0.glb']), Buffer.from(fakeGlb)), 0);
  assert.equal(Buffer.compare(Buffer.from(unpacked['meta/manifest.txt']), Buffer.from(sampleBytes)), 0);
  assert.deepEqual(Array.from(unpacked['tiny.bin']), [1, 2, 3, 4]);
});

test('addons/libs/tween.module.mjs: Tween, Group, Easing, chaining, yoyo, and top-level TWEEN.update()', () => {
  TWEEN.removeAll();
  const state = { x: 0, nested: { y: 10 } };
  let started = 0;
  let completed = 0;
  let chainedDone = 0;

  const second = new TWEEN.Tween(state)
    .to({ x: 50 }, 200)
    .easing(TWEEN.Easing.Quintic.InOut)
    .onComplete(() => { chainedDone++; });

  new TWEEN.Tween(state)
    .to({ x: 100, nested: { y: 20 } }, 400)
    .easing(TWEEN.Easing.Cubic.InOut)
    .onStart(() => { started++; })
    .onComplete(() => { completed++; })
    .chain(second)
    .start(1000);

  TWEEN.update(1200);
  assert.equal(started, 1);
  assert.ok(Math.abs(state.x - 50) < 1e-6);
  assert.ok(Math.abs(state.nested.y - 15) < 1e-6);

  TWEEN.update(1400);
  assert.equal(completed, 1);
  assert.equal(state.x, 100);
  assert.equal(state.nested.y, 20);

  TWEEN.update(1600);
  assert.equal(chainedDone, 1);
  assert.equal(state.x, 50);

  // Explicit Group + Elastic.Out + yoyo repeat
  const grp = new TWEEN.Group();
  const obj = { v: 0 };
  new TWEEN.Tween(obj, grp).to({ v: 1 }, 100).easing(TWEEN.Easing.Elastic.Out).repeat(1).yoyo(true).start(0);
  grp.update(100);
  assert.ok(Math.abs(obj.v - 1) < 1e-6);
  grp.update(200);
  assert.ok(Math.abs(obj.v - 0) < 1e-6);
});

test('Wave 15A-2: TSL InstancedMesh compiles SSBO instanceMatrix + instanceColor (color & depth pass) and validates in naga 31.0.1', () => {
  const mat = new MeshStandardNodeMaterial({ color: 0xf7be36, roughness: 0.41, metalness: 0.12 });
  mat.colorNode = vec3(0.95, 0.75, 0.21);
  mat.positionNode = positionLocal.add(vec3(0.0, 0.002, 0.0));

  const instCompiled = compileNodeMaterial(mat, { isInstanced: true, hasInstanceColor: false });
  assert.equal(instCompiled.ok, true);
  assert.match(instCompiled.vertexWgsl, /g4_pull_mat4\(/);
  assert.match(instCompiled.vertexWgsl, /g4_inst_normal\(/);
  assert.match(instCompiled.vertexWgsl, /tsl_instMat/);
  assert.ok(instCompiled.vertexPullLayout?.attributes?.some((a) => a.name === 'instanceMatrix' && a.components === 16 && a.stepMode === 'instance'));
  assertNagaValid(instCompiled, 'TSL InstancedMesh color pass');

  const instColorCompiled = compileNodeMaterial(mat, { isInstanced: true, hasInstanceColor: true });
  assert.equal(instColorCompiled.ok, true);
  assert.match(instColorCompiled.vertexWgsl, /tsl_instCol/);
  assert.match(instColorCompiled.fragmentWgsl, /inF\.vCol/);
  assert.ok(instColorCompiled.vertexPullLayout?.attributes?.some((a) => a.name === 'instanceColor' && a.components === 3 && a.stepMode === 'instance'));
  assertNagaValid(instColorCompiled, 'TSL InstancedMesh + instanceColor color pass');

  const instDepthCompiled = compileNodeMaterial(mat, { isInstanced: true, isDepthPass: true });
  assert.equal(instDepthCompiled.ok, true);
  assert.match(instDepthCompiled.vertexWgsl, /g4_pull_mat4\(/);
  assertNagaValid(instDepthCompiled, 'TSL InstancedMesh depth/shadow pass');
});

test('Wave 15A-2: TSL exprCache preserves pre-assignment let bindings across var.assign() in binary-search SSR loops and validates in naga 31.0.1', () => {
  const mat = new NodeMaterial();
  mat.fragmentNode = Fn(() => {
    const lo = float(0.0).toVar('lo');
    const hi = float(1.0).toVar('hi');
    const bestUv = vec2(0.0).toVar('bestUv');
    const bestDz = float(1.0).toVar('bestDz');
    Loop(5, () => {
      const mid = lo.add(hi).mul(0.5);
      const sampleUv = vec2(mid, mid.mul(0.5));
      const dz = sampleUv.x.sub(0.35);
      If(dz.greaterThanEqual(0.0), () => {
        hi.assign(mid);
        bestUv.assign(sampleUv);
        bestDz.assign(dz);
      }).Else(() => {
        lo.assign(mid);
      });
    });
    return vec4(bestUv.x, bestUv.y, bestDz, 1.0);
  })();
  const compiled = compileNodeMaterial(mat, { isQuadPass: true });
  assert.equal(compiled.ok, true);
  // Ensure `bestUv = ...` and `bestDz = ...` inside `if (...)` reuse pre-assignment `let` temporaries (not re-evaluating `lo + hi` after `hi = mid`!).
  const ifBlock = compiled.fragmentWgsl.match(/if \([^)]+\) \{([\s\S]*?)\} else \{/)?.[1] ?? '';
  assert.ok(ifBlock.length > 0, 'expected if/else block in WGSL');
  assert.doesNotMatch(ifBlock, /0\.5/, 'must not recompute mid/sampleUv/dz after hi.assign(mid)');
  assert.doesNotMatch(ifBlock, /0\.35/, 'must not recompute dz after hi.assign(mid)');
  assertNagaValid(compiled, 'TSL binary-search exprCache preservation');
});
