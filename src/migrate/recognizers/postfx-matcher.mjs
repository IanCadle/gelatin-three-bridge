// @gelatin/three-bridge/migrate — PostFX / EffectComposer / Multi-RT Bloom & TAA Pass-DAG Recognizer
// Detects EffectComposer chains AND manual multi-RT bloom/luminance/AO/TAA/tonemap chains
// (e.g. Ultra-Water PostFX.js, tokyo-platform optics.ts) and collapses standard stages into
// native Gelatin `mountViewer` fused HDR compute post-FX options.

import { createPassDagNode, createWorkItem } from '../ir/schema.mjs';

const STANDARD_COMPOSER_PASS_MAP = new Map([
  ['RenderPass', { stage: 'main', option: null }],
  ['EffectPass', { stage: 'postfx', option: 'mountViewer native HDR post-FX' }],
  ['UnrealBloomPass', { stage: 'bloom', option: 'environment.bloomStrength' }],
  ['BloomEffect', { stage: 'bloom', option: 'environment.bloomStrength' }],
  ['SSAOPass', { stage: 'ssao', option: 'viewer.renderer.setXeGTAO(...)' }],
  ['SSAOEffect', { stage: 'ssao', option: 'viewer.renderer.setXeGTAO(...)' }],
  ['GTAOPass', { stage: 'ssao', option: 'viewer.renderer.setXeGTAO(...)' }],
  ['GTAOEffect', { stage: 'ssao', option: 'viewer.renderer.setXeGTAO(...)' }],
  ['N8AOPostPass', { stage: 'ssao', option: 'viewer.renderer.setXeGTAO(...)' }],
  ['N8AOEffect', { stage: 'ssao', option: 'viewer.renderer.setXeGTAO(...)' }],
  ['SSRPass', { stage: 'ssr', option: 'ssr: true' }],
  ['TAARenderPass', { stage: 'taa', option: 'taa: true' }],
  ['OutputPass', { stage: 'tonemap', option: "environment.toneMapping: 'agx'" }],
  ['ToneMappingEffect', { stage: 'tonemap', option: "environment.toneMapping: 'agx'" }],
  ['VignetteEffect', { stage: 'vignette', option: 'environment.vignette' }],
  ['ChromaticAberrationEffect', { stage: 'lens', option: 'postFx.chromaticAberration' }],
  ['DepthOfFieldEffect', { stage: 'dof', option: 'viewer.renderer.setDoF(...)' }],
  ['BokehPass', { stage: 'dof', option: 'viewer.renderer.setDoF(...)' }],
  ['VolumetricFogEffect', { stage: 'froxelFog', option: 'viewer.renderer.setFroxelFog(...)' }],
  ['VolumetricFogPass', { stage: 'froxelFog', option: 'viewer.renderer.setFroxelFog(...)' }],
  ['FroxelFogPass', { stage: 'froxelFog', option: 'viewer.renderer.setFroxelFog(...)' }],
  ['GodRaysEffect', { stage: 'froxelFog', option: 'viewer.renderer.setFroxelFog(...)' }],
  ['AutoExposureEffect', { stage: 'autoExposure', option: 'viewer.renderer.setAutoExposure(...)' }],
  ['AutoExposurePass', { stage: 'autoExposure', option: 'viewer.renderer.setAutoExposure(...)' }],
  ['OutlineEffect', { stage: 'style', option: 'viewer.renderer.setStyle(...)' }],
  ['OutlinePass', { stage: 'style', option: 'viewer.renderer.setStyle(...)' }],
  ['SMAAPass', { stage: 'aa', option: 'taa: true' }],
]);

/**
 * Recognizes EffectComposer and manual multi-RT PostFX pipelines from `passDag` and `programCtx`.
 */
export function matchPostFxPasses(passDag, programCtx) {
  const matches = [];
  const dagNodes = [];
  const workItems = [];
  const mountViewerOptions = { environment: {} };
  let estimatedLegacyPasses = 0;
  let estimatedNativePasses = 0;

  const getFileText = (relFile) => {
    const sf = programCtx?.getSourceFile?.(relFile);
    return sf ? sf.getFullText() : '';
  };

  // ------------------------------------------------------------------
  // 1. EffectComposer chains
  // ------------------------------------------------------------------
  let compIdx = 0;
  for (const comp of passDag?.composers ?? []) {
    compIdx++;
    const collapsedStages = [];
    const customPasses = [];
    for (const passName of comp.passes) {
      const mapped = STANDARD_COMPOSER_PASS_MAP.get(passName);
      if (mapped) {
        collapsedStages.push({ passName, ...mapped });
        if (mapped.stage === 'bloom') mountViewerOptions.environment.bloomStrength = 0.25;
        if (mapped.stage === 'ssao') mountViewerOptions.ssao = true;
        if (mapped.stage === 'ssr') mountViewerOptions.ssr = true;
        if (mapped.stage === 'taa' || mapped.stage === 'aa') mountViewerOptions.taa = true;
        if (mapped.stage === 'tonemap') mountViewerOptions.environment.toneMapping = 'agx';
      } else {
        customPasses.push(passName);
      }
    }

    const legacyCount = Math.max(1, comp.passes.length);
    const nativeCount = 1 + (customPasses.length > 0 ? 1 : 0);
    estimatedLegacyPasses += legacyCount;
    estimatedNativePasses += nativeCount;

    const id = `postfx_composer_${compIdx}`;
    matches.push({
      id,
      kind: 'effect-composer',
      file: comp.file,
      composerName: comp.name,
      collapsedStages,
      customPasses,
      legacyPasses: legacyCount,
      nativePasses: nativeCount,
    });

    dagNodes.push(
      createPassDagNode({
        id,
        legacyPasses: legacyCount,
        producers: [],
        consumers: ['screen'],
        matchedSubsystem: 'mountViewer.cinemaPostFx',
        recommendedPrimitive: customPasses.length > 0
          ? 'mountViewer({ ssao, ssr, taa, environment }) + viewer.addComputePass({ stage: "postProcess" })'
          : 'mountViewer({ ssao, ssr, taa, environment: { bloomStrength, toneMapping: "agx" } })',
        status: customPasses.length > 0 ? 'tier3_work_item' : 'lifted_tier2',
      }),
    );

    if (customPasses.length > 0) {
      workItems.push(
        createWorkItem({
          id: `MIG-POSTFX-COMP-${compIdx}`,
          category: 'custom_postfx_pass',
          files: [comp.file],
          legacyConstructs: customPasses.map((p) => `EffectComposer.addPass(${p})`),
          extractedUniforms: [],
          targetGelatinApi: [
            '@gelatin/engine#viewer.addComputePass',
            '@gelatin/engine#viewer.addRenderPass',
          ],
          invariants: ['preserve_hdr_linear_pipeline', 'stage_postProcess'],
          description: `Lift custom EffectComposer pass(es) [${customPasses.join(', ')}] in ${comp.file} into viewer.addComputePass/addRenderPass({ stage: 'postProcess' }).`,
        }),
      );
    }
  }

  // ------------------------------------------------------------------
  // 2. Manual Multi-RT PostFX chains (PostFX.js, optics.ts)
  // ------------------------------------------------------------------
  const manualFiles = new Set();
  for (const loop of passDag?.pingPongLoops ?? []) {
    if (loop.kind === 'mip-pyramid' || loop.kind === 'temporal-ping-pong') {
      manualFiles.add(loop.file);
    }
  }

  let manIdx = 0;
  for (const file of [...manualFiles].sort()) {
    const text = getFileText(file);
    // Exclude ocean FFT files whose temporal loop is displacement/foam parity rather than screen PostFX
    if (/\bFFT_FRAG\b|\bASSEMBLE_FRAG\b|\bStockham\b/i.test(text)) continue;

    const fileTargets = (passDag?.targets ?? []).filter((t) => t.file === file);
    const fileLoops = (passDag?.pingPongLoops ?? []).filter((l) => l.file === file);
    const hasBloom = fileLoops.some((l) => l.kind === 'mip-pyramid') || /\bbloom|matPre|matDown|matUp|blurFirst\b/i.test(text);
    const hasAutoExposure = /\bmeterRT|autoExposure|METER_FRAG|ADAPT_FRAG\b/i.test(text);
    const hasTaa = /\btaaHistory|taaPass|HALTON\b/i.test(text);
    const hasAo = /\baoRT|aoPass|ambientOcclusion\b/i.test(text);
    const hasResolveZ = /\blinearZ|resolveZ\b/i.test(text);
    const hasAgx = /\bagx|AgX|AGX_INSET|shoulder|sRGBTransferOETF\b/.test(text);
    const hasCustomEffects = [];
    if (/\bdroplets|lensDrop|uDroplets\b/.test(text)) hasCustomEffects.push('lens-droplets');
    if (/\bvolume\b.*\bLoop\b|\bsampleBilateralVolume\b|\bshafts\b/i.test(text)) hasCustomEffects.push('volumetric-shafts');
    if (/\bcrossing\b|\bcreateTimeFrontTSL\b/.test(text)) hasCustomEffects.push('era-crossing-wipe');

    if (!hasBloom && !hasAutoExposure && !hasTaa && !hasAo && !hasAgx) continue;

    manIdx++;
    const bloomLevels = fileTargets.find((t) => t.isArray && (t.arrayLength ?? 0) >= 3)?.arrayLength ?? (hasBloom ? 5 : 0);
    const legacyPasses =
      (hasResolveZ ? 1 : 0) +
      (hasAo ? 1 : 0) +
      (hasTaa ? 1 : 0) +
      (hasAutoExposure ? 2 : 0) +
      (hasBloom ? bloomLevels * 2 : 0) +
      (hasAgx ? 1 : 0) +
      hasCustomEffects.length;
    const nativePasses = (hasBloom ? 2 : 0) + 1 + (hasCustomEffects.length > 0 ? 1 : 0);

    if (hasBloom) mountViewerOptions.environment.bloomStrength = 0.08;
    if (hasAo) mountViewerOptions.ssao = true;
    if (hasTaa) mountViewerOptions.taa = true;
    if (hasAgx) mountViewerOptions.environment.toneMapping = 'agx';

    estimatedLegacyPasses += Math.max(1, legacyPasses);
    estimatedNativePasses += nativePasses;

    const collapsed = [];
    if (hasResolveZ) collapsed.push('resolveZ -> native DEPTH_RESOLVE_WGSL (PassContext.resolvedDepthView)');
    if (hasAo) collapsed.push('aoPass -> native XeGTAO (ssao: true / viewer.renderer.setXeGTAO)');
    if (hasTaa) collapsed.push('taaPass -> native fused fs_taa_composite (taa: true / viewer.renderer.setTAAU)');
    if (hasBloom) collapsed.push(`${bloomLevels}-level bloom pyramid -> native 2-dispatch cs_bloom_down/up`);
    if (hasAutoExposure) collapsed.push('meterRT + adapt -> native 64-bin compute viewer.renderer.setAutoExposure({ enabled: true })');
    if (hasAgx) collapsed.push('AgX/film tonemap -> native COMPOSITE_AGX_WGSL');

    const id = `postfx_manual_${manIdx}`;
    matches.push({
      id,
      kind: 'manual-postfx-chain',
      file,
      hasBloom,
      bloomLevels,
      hasAutoExposure,
      hasTaa,
      hasAo,
      hasResolveZ,
      hasAgx,
      customEffects: hasCustomEffects,
      collapsed,
      legacyPasses: Math.max(1, legacyPasses),
      nativePasses,
    });

    // Auto-exposure is now natively lowered to `viewer.renderer.setAutoExposure({ enabled: true })` (Wave 3)
    const needsTier3 = hasCustomEffects.length > 0;
    dagNodes.push(
      createPassDagNode({
        id,
        legacyPasses: Math.max(1, legacyPasses),
        producers: [],
        consumers: ['screen'],
        matchedSubsystem: 'mountViewer.cinemaPostFx',
        recommendedPrimitive: needsTier3
          ? 'mountViewer({ ssao, taa, environment: { bloomStrength, toneMapping: "agx" } }) + setXeGTAO/setAutoExposure/setFroxelFog + 1 fused postProcess compute pass'
          : 'mountViewer({ ssao, taa, environment: { bloomStrength, toneMapping: "agx" } }) + setXeGTAO/setAutoExposure',
        status: needsTier3 ? 'tier3_work_item' : 'lifted_tier2',
      }),
    );

    if (needsTier3) {
      const constructs = [
        ...hasCustomEffects.map((e) => `custom post-FX stage (${e})`),
      ];
      workItems.push(
        createWorkItem({
          id: `MIG-POSTFX-${manIdx}`,
          category: 'custom_postfx_pass',
          files: [file],
          legacyConstructs: constructs,
          extractedUniforms: [],
          targetGelatinApi: [
            '@gelatin/engine#mountViewer',
            '@gelatin/engine#viewer.addComputePass',
          ],
          invariants: ['collapse_bloom_to_native_compute', 'fuse_custom_fx_into_single_postProcess_pass'],
          description: `Collapse ${Math.max(1, legacyPasses)} manual PostFX passes in ${file} onto Gelatin native HDR post-FX + 1 fused postProcess pass for [${constructs.join(', ')}].`,
        }),
      );
    }
  }

  return {
    matched: matches.length > 0,
    matches,
    mountViewerOptions,
    dagNodes,
    workItems,
    estimatedLegacyPasses,
    estimatedNativePasses,
  };
}
