// @gelatin/three-bridge/migrate — MRT WBOIT & Planar Mirror Reflection Pass-DAG Recognizer
// Collapses 3-target MRT Weighted Blended OIT (`foliage-pass.js`) -> native `layer: 'wboit'`,
// and planar reflection / mirrored camera passes (`PlanarReflection.js`, `water.ts`) ->
// zero-copy `viewer.renderToTexture({ format: 'rgba16float', mipmaps: true, clipPlane, gpuTexture: true })`.

import { createPassDagNode } from '../ir/schema.mjs';

const WBOIT_SIG_RE = /\b(?:leafWeight|wboit|weighted\s+blended|revealage|CustomBlending)\b/i;
const MIRROR_SIG_RE = /\b(?:PlanarReflection|reflectionView|trackMirror|puddleMirror|mirrorCam|oblique|clipPlane|virtualCam|reflectCamera|Reflector)\b/i;
const REFLECTOR_SIG_RE = /\bnew\s+(?:\w+\.)?Reflector\b|three\/(?:addons|examples\/jsm)\/objects\/Reflector/;

/**
 * Recognizes MRT WBOIT foliage/transparency subgraphs and planar mirror reflection passes.
 */
export function matchWboitAndMirrorPasses(passDag, programCtx) {
  const wboitMatches = [];
  const mirrorMatches = [];
  const dagNodes = [];
  const workItems = [];
  let estimatedLegacyPasses = 0;
  let estimatedNativePasses = 0;

  const getFileText = (relFile) => {
    const sf = programCtx?.getSourceFile?.(relFile);
    return sf ? sf.getFullText() : '';
  };

  // ------------------------------------------------------------------
  // 1. MRT WBOIT recognition (e.g. ProcThreeTree/editor/foliage-pass.js)
  // ------------------------------------------------------------------
  const seenWboitFiles = new Set();
  for (const t of passDag?.targets ?? []) {
    if (seenWboitFiles.has(t.file)) continue;
    const text = getFileText(t.file);
    const isMrtWboit =
      (t.mrtCount >= 3 && t.hasDepthTexture) ||
      (t.mrtCount >= 2 && WBOIT_SIG_RE.test(text));
    if (!isMrtWboit) continue;

    seenWboitFiles.add(t.file);
    const id = `wboit_${wboitMatches.length + 1}`;
    const match = {
      id,
      file: t.file,
      targetId: t.id,
      mrtCount: t.mrtCount,
      hasDepthTexture: t.hasDepthTexture,
      legacyPasses: 2,
      nativePasses: 0, // handled directly by Gelatin built-in WBOIT_ACCUM/RESOLVE!
      nativeReplacement: { layer: 'wboit' },
    };
    wboitMatches.push(match);
    estimatedLegacyPasses += 2;

    dagNodes.push(
      createPassDagNode({
        id,
        legacyPasses: 2,
        producers: [],
        consumers: ['screen'],
        matchedSubsystem: "material.layer = 'wboit'",
        recommendedPrimitive: "@gelatin/engine material { layer: 'wboit' } (native WBOIT_ACCUM_WGSL + WBOIT_RESOLVE_WGSL)",
        status: 'lifted_tier2',
      }),
    );
  }

  // ------------------------------------------------------------------
  // 2. Planar Reflection / Mirror Camera recognition
  // ------------------------------------------------------------------
  const seenMirrorFiles = new Set();
  const mirrorCandidates = new Set();

  for (const t of passDag?.targets ?? []) {
    const text = getFileText(t.file);
    if (MIRROR_SIG_RE.test(t.file) || MIRROR_SIG_RE.test(text)) {
      mirrorCandidates.add(t.file);
    }
  }
  for (const sf of programCtx?.sourceFiles ?? []) {
    const rel = programCtx.getRelativePath(sf.fileName);
    const text = sf.getFullText();
    if (
      REFLECTOR_SIG_RE.test(text) ||
      ((MIRROR_SIG_RE.test(rel) || /\b(?:trackMirror|puddleMirror|PlanarReflection|reflectionView)\b/.test(text)) &&
        /\b(?:WebGLRenderTarget|RenderTarget|makeTarget)\b/.test(text))
    ) {
      mirrorCandidates.add(rel);
    }
  }

  for (const file of [...mirrorCandidates].sort()) {
    if (seenMirrorFiles.has(file)) continue;
    seenMirrorFiles.add(file);

    const text = getFileText(file);
    const isReflector = REFLECTOR_SIG_RE.test(text);
    const fileTargets = (passDag?.targets ?? []).filter((t) => t.file === file);
    const hasMipmaps = fileTargets.some((t) => t.generateMipmaps === true) || /generateMipmaps\s*:\s*true/.test(text);
    const hasClipPlane = isReflector || /clipPlane|oblique|clippingPlanes/i.test(text);
    const mirrorCount = Math.max(1, fileTargets.filter((t) => /refl|mirror|track|puddle/i.test(t.name)).length || 1);
    const legacyPasses = mirrorCount * (hasMipmaps ? 9 : 1);
    const nativePasses = mirrorCount * (isReflector ? 1 : (hasMipmaps ? 2 : 1));

    estimatedLegacyPasses += legacyPasses;
    estimatedNativePasses += nativePasses;

    const id = `planar_mirror_${mirrorMatches.length + 1}`;
    const nativeReplacement = isReflector
      ? {
          api: 'viewer.addPlanarMirror',
          options: {
            resolutionScale: 0.5,
            clipPlane: true,
            roughness: 0.0,
          },
        }
      : {
          api: 'viewer.renderToTexture',
          options: {
            format: 'rgba16float',
            mipmaps: hasMipmaps,
            clipPlane: hasClipPlane,
            gpuTexture: true,
          },
          preferredWave6Api: 'viewer.addPlanarMirror',
        };
    const match = {
      id,
      file,
      isReflector,
      mirrorCount,
      hasMipmaps,
      hasClipPlane,
      targets: fileTargets.map((t) => t.id),
      legacyPasses,
      nativePasses,
      nativeReplacement,
    };
    mirrorMatches.push(match);

    dagNodes.push(
      createPassDagNode({
        id,
        legacyPasses,
        producers: [],
        consumers: fileTargets.map((t) => t.id),
        matchedSubsystem: isReflector ? 'viewer.addPlanarMirror' : 'viewer.renderToTexture(gpuTexture:true)',
        recommendedPrimitive: isReflector
          ? 'viewer.addPlanarMirror({ plane, resolutionScale: 0.5, roughness: 0 })'
          : "viewer.addPlanarMirror({ plane, resolutionScale: 0.5 }) / viewer.renderToTexture(mirrorPose, { format: 'rgba16float', mipmaps: true, clipPlane, gpuTexture: true })",
        status: 'lifted_tier2',
      }),
    );
  }

  return {
    matched: wboitMatches.length > 0 || mirrorMatches.length > 0,
    wboitMatches,
    mirrorMatches,
    dagNodes,
    workItems,
    estimatedLegacyPasses,
    estimatedNativePasses,
  };
}
