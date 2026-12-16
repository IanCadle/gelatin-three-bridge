// @gelatin/three-bridge/migrate — Ocean FFT / Caustics / Buoyancy Pass-DAG Recognizer
// Detects Stockham/Cooley-Tukey ping-pong fragment FFT chains + Jacobian/slope assembly + caustics + mipchains,
// emitting a collapse plan targeting `@gelatin/engine/compute` workgroup-shared SRAM compute passes
// (preserving custom multi-cascade spectrum math) or native `viewer.setOceanIfft()`.

import { createPassDagNode, createWorkItem } from '../ir/schema.mjs';

const FFT_SIG_RE = /\b(?:stockham|cooley|butterfly|jonswap|tessendorf|uVertical|uSub|h0RT|EVOLVE_FRAG|FFT_FRAG|ASSEMBLE_FRAG|jacobian)\b/i;
const CAUSTIC_SIG_RE = /\b(?:caustic|caustics|refracted|photon)\b/i;
const WATER_QUERY_SIG_RE = /\b(?:waterQuery|waterAt|buoyancy|floater|heightAt|readRenderTargetPixels)\b/i;

function extractNumericArray(text, nameRe) {
  const m = nameRe.exec(text);
  if (!m) return null;
  const nums = m[1].split(',').map((s) => Number(s.trim())).filter((n) => Number.isFinite(n));
  return nums.length > 0 ? nums : null;
}

function extractConstInt(text, re) {
  const m = re.exec(text);
  return m ? Number(m[1]) : null;
}

/**
 * Recognizes ping-pong fragment Ocean FFT + caustics + mipchain + buoyancy readback subgraphs
 * from `passDag` and `programCtx`.
 */
export function matchOceanFftPasses(passDag, programCtx) {
  const matches = [];
  const dagNodes = [];
  const workItems = [];
  const imports = new Map();
  let estimatedLegacyPasses = 0;
  let estimatedNativePasses = 0;

  const fftLoops = (passDag?.pingPongLoops ?? []).filter((l) => l.kind === 'fft-ping-pong');
  const fileTextCache = new Map();
  const getFileText = (relFile) => {
    if (!fileTextCache.has(relFile)) {
      const sf = programCtx?.getSourceFile?.(relFile);
      fileTextCache.set(relFile, sf ? sf.getFullText() : '');
    }
    return fileTextCache.get(relFile);
  };

  // Also scan files with ping-pong loops or ocean FFT shader signatures even if loop wasn't tagged fft-ping-pong
  const candidateFiles = new Set(fftLoops.map((l) => l.file));
  for (const loop of passDag?.pingPongLoops ?? []) {
    if (FFT_SIG_RE.test(getFileText(loop.file))) candidateFiles.add(loop.file);
  }
  for (const sf of programCtx?.sourceFiles ?? []) {
    const rel = programCtx.getRelativePath(sf.fileName);
    const txt = sf.getFullText();
    if (/\bFFT_FRAG\b|\bStockham\b/i.test(txt) && /\bWebGLRenderTarget\b|\bRenderTarget\b/.test(txt)) {
      candidateFiles.add(rel);
    }
  }

  let matchIdx = 0;
  for (const file of [...candidateFiles].sort()) {
    const text = getFileText(file);
    const fileTargets = (passDag?.targets ?? []).filter((t) => t.file === file);
    const filePasses = (passDag?.passes ?? []).filter((p) => p.file === file);
    const fileLoops = (passDag?.pingPongLoops ?? []).filter((l) => l.file === file);

    const resolution = extractConstInt(text, /\bconst\s+N\s*=\s*(\d+)/) ?? 256;
    const logN = extractConstInt(text, /\bconst\s+LOG_N\s*=\s*(\d+)/) ?? Math.round(Math.log2(resolution));
    const cascadeLengths = extractNumericArray(text, /\bCASCADE_LENGTHS\s*=\s*\[([^\]]+)\]/);
    const cascades = cascadeLengths ? cascadeLengths.length : 2;
    const mipmappedOutTargets = fileTargets.filter((t) => t.generateMipmaps === true).length;
    const hasCustomMultiCascade = cascades > 2 || /capillary|swell|SIGMA_RHO/i.test(text);

    // Estimate legacy WebGL2/drop-in fragment render passes:
    // 1 evolve + (2 * logN) ping-pong FFT + cascades assemble + (mipmappedOut * cascades * logN) mip blits
    const legacyFftPasses = 1 + 2 * logN + cascades + (mipmappedOutTargets > 0 ? cascades * logN : 0);
    const nativeComputePasses = hasCustomMultiCascade ? 2 : 1; // workgroup-shared SRAM IFFT + compute mipgen
    estimatedLegacyPasses += legacyFftPasses;
    estimatedNativePasses += nativeComputePasses;

    const targetApi = hasCustomMultiCascade
      ? '@gelatin/engine/compute#defineComputeGraph'
      : '@gelatin/engine#viewer.setOceanIfft';

    const id = `ocean_fft_${++matchIdx}`;
    const match = {
      id,
      file,
      resolution,
      logN,
      cascades,
      cascadeLengths,
      hasCustomMultiCascade,
      legacyPasses: legacyFftPasses,
      nativePasses: nativeComputePasses,
      recommendedApi: targetApi,
      targets: fileTargets.map((t) => t.id),
      loops: fileLoops.map((l) => l.id),
    };
    matches.push(match);

    dagNodes.push(
      createPassDagNode({
        id,
        legacyPasses: legacyFftPasses,
        producers: [],
        consumers: fileTargets.filter((t) => t.generateMipmaps || /out|disp|slope/i.test(t.name)).map((t) => t.id),
        matchedSubsystem: hasCustomMultiCascade ? 'ComputeGraph.workgroupSharedFft' : 'viewer.setOceanIfft',
        recommendedPrimitive: hasCustomMultiCascade
          ? '@gelatin/engine/compute#defineComputeGraph (workgroup-shared 256-pt SRAM radix-2 Stockham IFFT + compute mipgen)'
          : 'viewer.setOceanIfft({ resolution, windSpeed, choppiness })',
        status: hasCustomMultiCascade ? 'tier3_work_item' : 'lifted_tier2',
      }),
    );

    if (hasCustomMultiCascade) {
      if (!imports.has('@gelatin/engine/compute')) imports.set('@gelatin/engine/compute', new Set());
      imports.get('@gelatin/engine/compute').add('defineComputeGraph');
      workItems.push(
        createWorkItem({
          id: `MIG-OCEAN-FFT-${matchIdx}`,
          category: 'multi_sampler_domain_shader',
          files: [file],
          legacyConstructs: [
            `${2 * logN}-pass Stockham fragment ping-pong FFT (${resolution}x${resolution} x ${cascades} cascades)`,
            ...(mipmappedOutTargets > 0 ? [`${cascades * logN} render-pass mipmap chain blits`] : []),
          ],
          extractedUniforms: [
            { name: 'uLength', type: `vec${Math.min(4, cascades)}f`, defaultValue: cascadeLengths },
            { name: 'uTime', type: 'f32', defaultValue: 0 },
          ],
          targetGelatinApi: [
            '@gelatin/engine/compute#defineComputeGraph',
            '@gelatin/engine/compute#ComputeGraphRunner.encode',
            '@gelatin/engine#viewer.addComputePass',
          ],
          invariants: [
            `preserve_${cascades}_cascade_spectrum_math`,
            'workgroup_shared_sram_radix2_fft',
            `resolution_${resolution}`,
            'zero_fragment_pingpong_passes',
          ],
          description: `Collapse ${legacyFftPasses} fragment FFT/mip passes in ${file} into 1-2 workgroup-shared SRAM ComputeGraph dispatches preserving exact ${cascades}-cascade JONSWAP+capillary spectrum.`,
        }),
      );
    } else {
      if (!imports.has('@gelatin/engine')) imports.set('@gelatin/engine', new Set());
      imports.get('@gelatin/engine').add('mountViewer');
    }

    // Check companion caustics files in the same project
    for (const sf of programCtx?.sourceFiles ?? []) {
      const rel = programCtx.getRelativePath(sf.fileName);
      if (rel === file) continue;
      const cText = sf.getFullText();
      if (CAUSTIC_SIG_RE.test(rel) || (CAUSTIC_SIG_RE.test(cText) && /\bWebGLRenderTarget\b|\bRenderTarget\b/.test(cText))) {
        const cTargets = (passDag?.targets ?? []).filter((t) => t.file === rel);
        const hasRtInText = /\b(?:WebGLRenderTarget|RenderTarget)\b/.test(cText);
        if ((cTargets.length > 0 || hasRtInText) && !dagNodes.some((n) => n.id === `ocean_caustics_${rel.replace(/[^A-Za-z0-9_]/g, '_')}`)) {
          const hasMips = cTargets.some((t) => t.generateMipmaps === true) || /generateMipmaps\s*:\s*true/.test(cText);
          const legacyC = Math.max(1, cTargets.length) + (hasMips ? 8 : 0);
          estimatedLegacyPasses += legacyC;
          estimatedNativePasses += 1;
          dagNodes.push(
            createPassDagNode({
              id: `ocean_caustics_${rel.replace(/[^A-Za-z0-9_]/g, '_')}`,
              legacyPasses: legacyC,
              producers: [id],
              consumers: cTargets.map((t) => t.id),
              matchedSubsystem: 'ComputeGraph.caustics',
              recommendedPrimitive: '@gelatin/engine/compute#defineComputeGraph + compute mipgen',
              status: 'lifted_tier2',
            }),
          );
        }
      }
    }
  }

  // Check associated water height GPU->CPU readbacks (e.g., WaterQuery.js -> floaters.js)
  let rbIdx = 0;
  for (const rb of passDag?.readbacks ?? []) {
    const rbText = getFileText(rb.file);
    if (matches.length > 0 && WATER_QUERY_SIG_RE.test(rbText)) {
      rbIdx++;
      const nodeId = `ocean_readback_${rbIdx}`;
      estimatedLegacyPasses += 1;
      estimatedNativePasses += 0; // single workgroup compute + 0-stall ReadbackRing copy
      dagNodes.push(
        createPassDagNode({
          id: nodeId,
          legacyPasses: 1,
          producers: matches.map((m) => m.id),
          consumers: [`${rb.file}:${rb.functionName}`],
          matchedSubsystem: null,
          recommendedPrimitive: '@gelatin/engine/compute#createReadbackRing',
          status: 'tier3_work_item',
        }),
      );
      if (!imports.has('@gelatin/engine/compute')) imports.set('@gelatin/engine/compute', new Set());
      imports.get('@gelatin/engine/compute').add('createReadbackRing');
      workItems.push(
        createWorkItem({
          id: `MIG-OCEAN-READBACK-${rbIdx}`,
          category: 'gpu_to_cpu_async_readback',
          files: [rb.file],
          legacyConstructs: [
            `${rb.method}(${rb.targetId ?? 'rt'})`,
          ],
          extractedUniforms: [],
          targetGelatinApi: [
            '@gelatin/engine/compute#defineComputeGraph',
            '@gelatin/engine/compute#createReadbackRing',
          ],
          invariants: ['zero_frame_stall', 'triple_buffered_map_read_ring', 'y_up_world_metres'],
          description: `Replace ${rb.method} in ${rb.file} with a single-workgroup compute height sampler writing into a 3-slot zero-stall ReadbackRing.`,
        }),
      );
    }
  }

  return {
    matched: matches.length > 0,
    matches,
    dagNodes,
    workItems,
    imports,
    estimatedLegacyPasses,
    estimatedNativePasses,
  };
}
