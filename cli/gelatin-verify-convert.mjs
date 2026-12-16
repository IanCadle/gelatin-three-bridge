#!/usr/bin/env node
// gelatin-verify-convert: Bulletproof 5-Gate Three.js -> Gelatin Conversion Verifier
// Pure Node 22 ESM, zero external npm dependencies.
// Orchestrates Reference (Three.js) vs Candidate (@gelatin/three-bridge) behind Gelatin's GPU mutex.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  decodePNG,
  DEFAULT_GATE3_THRESHOLDS,
  DEFAULT_NATIVE_CINEMA_THRESHOLDS,
  evaluateVisualParity,
  evaluateNativeCinemaOracle,
  computeMotionDelta,
  renderComparisonPng,
  summarizeTimingSamples,
  countIntervalsOver,
  classifyAuditErrors,
  evaluateAuditGate,
  evaluateHonestPerformance,
} from './verify-metrics.mjs';
import { lintNativePurity, measureDirBrotliBytes } from '../src/migrate/ir/purity-linter.mjs';
import { validateMigrateIr } from '../src/migrate/ir/schema.mjs';

export {
  DEFAULT_GATE3_THRESHOLDS,
  DEFAULT_NATIVE_CINEMA_THRESHOLDS,
  evaluateVisualParity,
  evaluateNativeCinemaOracle,
  summarizeTimingSamples,
  countIntervalsOver,
  classifyAuditErrors,
  evaluateAuditGate,
  evaluateHonestPerformance,
  lintNativePurity,
  measureDirBrotliBytes,
  validateMigrateIr,
};

const CLI_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_GELATIN_CHROME_HELPER = path.resolve(CLI_DIR, '../../Gelatin/scripts/chrome.mjs');

async function loadChromeHelper() {
  const helperPath = process.env.GELATIN_CHROME_HELPER
    ? path.resolve(process.env.GELATIN_CHROME_HELPER)
    : DEFAULT_GELATIN_CHROME_HELPER;
  if (!fs.existsSync(helperPath)) {
    throw new Error(`Gelatin chrome helper not found at ${helperPath}. Set GELATIN_CHROME_HELPER.`);
  }
  return import(pathToFileURL(helperPath).href);
}

const BROWSERS = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
];

function findChromeBinary() {
  const candidates = [process.env.GELATIN_CHROME, process.env.CHROME_PATH, process.env.CHROME_BIN, ...BROWSERS];
  const found = candidates.find((p) => p && fs.existsSync(p));
  if (!found) throw new Error('Chrome binary not found. Set GELATIN_CHROME.');
  return found;
}

// ============================================================================
// 1. Gate 1 — Anti-Fallback & Provenance Lock (Init Script + Evaluator)
// ============================================================================

/**
 * Build the `Page.addScriptToEvaluateOnNewDocument` payload for Gate 1:
 *  - Intercepts HTMLCanvasElement & OffscreenCanvas `.getContext()`
 *  - Tracks GPUDevice buffer/texture allocations & destroy calls (VRAM + Gate 4 leak check)
 *  - Captures uncaught errors, unhandled rejections, and WebGPU uncaptured errors
 *  - Detects stock `node_modules/three` or CDN Three.js script leaks
 */
export function buildGate1ProvenanceScript({ role = 'candidate', allowedThreePattern = '(?:@gelatin[\\\\/]three-bridge[\\\\/]src|@gelatin[\\\\/]engine[\\\\/]src[\\\\/]gpu|gelatin-three-bridge[\\\\/]src|Gelatin[\\\\/]src[\\\\/]gpu)' } = {}) {
  const cfg = JSON.stringify({ role, allowedThreePattern });
  return `(() => {
    const CFG = ${cfg};
    const allowedRe = new RegExp(CFG.allowedThreePattern, 'i');
    const stockThreeRe = /(?:node_modules[\\\\/]three[\\\\/]|(?:unpkg\\.com|cdn\\.jsdelivr\\.net|esm\\.sh)\\/[^"'\\s]*three(?:@[^/]+)?\\/build\\/three)/i;

    const prov = {
      role: CFG.role,
      contexts: [],
      errors: [],
      consoleErrors: [],
      shaderErrors: [],
      webgpuUncapturedErrors: [],
      gpuDevices: [],
      glContexts: [],
      gpuResources: {
        buffersCreated: 0,
        buffersDestroyed: 0,
        liveBufferBytes: 0,
        peakBufferBytes: 0,
        texturesCreated: 0,
        texturesDestroyed: 0,
        liveTextureBytes: 0,
        peakTextureBytes: 0,
      },
      detectStockThreeLeaks() {
        const leaks = new Set();
        try {
          if (typeof performance !== 'undefined' && performance.getEntriesByType) {
            for (const ent of performance.getEntriesByType('resource')) {
              const name = String(ent.name || '');
              if (stockThreeRe.test(name) && !allowedRe.test(name)) leaks.add(name);
            }
          }
        } catch {}
        try {
          if (typeof document !== 'undefined' && document.scripts) {
            for (const s of document.scripts) {
              const src = String(s.src || '');
              if (src && stockThreeRe.test(src) && !allowedRe.test(src)) leaks.add(src);
            }
          }
        } catch {}
        return [...leaks];
      },
      detectNativeRuntimePurity() {
        const bridgeRe = /(?:@gelatin[\\\\/]three-bridge|gelatin-three-bridge)/i;
        const bridgeUrls = new Set();
        try {
          if (typeof performance !== 'undefined' && performance.getEntriesByType) {
            for (const ent of performance.getEntriesByType('resource')) {
              const name = String(ent.name || '');
              if (bridgeRe.test(name)) bridgeUrls.add(name);
            }
          }
        } catch {}
        try {
          if (typeof document !== 'undefined' && document.scripts) {
            for (const s of document.scripts) {
              const src = String(s.src || '');
              if (src && bridgeRe.test(src)) bridgeUrls.add(src);
            }
          }
        } catch {}
        return {
          hasWindowThree: typeof globalThis.THREE !== 'undefined',
          hasWindowBridge: typeof globalThis.__GELATIN_BRIDGE__ !== 'undefined' || typeof globalThis.__GELATIN_BRIDGE_TELEMETRY__ !== 'undefined',
          bridgeUrls: [...bridgeUrls],
          stockThreeUrls: prov.detectStockThreeLeaks(),
        };
      },
    };
    globalThis.__GELATIN_VERIFY_PROVENANCE__ = prov;

    const shaderErrRe = /(?:GLSL\\s*->\\s*WGSL|UnknownVariable|shader\\s*(?:compile|compilation|validation)\\s*(?:error|failed)|WGSL\\s*(?:error|validation)|program\\s*link\\s*failed)/i;
    function recordProvError(type, text) {
      const msg = String(text || '');
      prov.errors.push({ type, text: msg });
      if (type === 'console.error') prov.consoleErrors.push(msg);
      if (shaderErrRe.test(msg)) prov.shaderErrors.push(msg);
    }

    // Intercept console.error in-page so shader compile errors are ALWAYS caught even on visual passes
    if (typeof console !== 'undefined' && typeof console.error === 'function') {
      const origConsoleError = console.error.bind(console);
      console.error = (...args) => {
        const text = args.map((a) => (a instanceof Error ? (a.stack || a.message) : String(a))).join(' ');
        recordProvError('console.error', text.slice(0, 800));
        return origConsoleError(...args);
      };
    }

    // Explicit GPU completion fence: WebGPU onSubmittedWorkDone + flushed WebGL2 fenceSync (gl.finish fallback)
    async function waitWebGL2Fence(gl) {
      if (!gl || (typeof gl.isContextLost === 'function' && gl.isContextLost())) return;
      if (typeof gl.fenceSync === 'function' && typeof gl.clientWaitSync === 'function') {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (sync) {
          gl.flush();
          const deadline = (globalThis.__gelatinOrigPerfNow ? globalThis.__gelatinOrigPerfNow() : performance.now()) + 15000;
          try {
            let status = gl.clientWaitSync(sync, 0, 0);
            while (status === gl.TIMEOUT_EXPIRED) {
              if ((globalThis.__gelatinOrigPerfNow ? globalThis.__gelatinOrigPerfNow() : performance.now()) > deadline) {
                if (typeof gl.finish === 'function') gl.finish();
                break;
              }
              await new Promise((r) => setTimeout(r, 0));
              status = gl.clientWaitSync(sync, 0, 0);
            }
          } finally {
            try { gl.deleteSync(sync); } catch {}
          }
          return;
        }
      }
      if (typeof gl.finish === 'function') gl.finish();
    }

    globalThis.__gelatinWaitGpuFence = async () => {
      for (const dev of prov.gpuDevices) {
        try { if (dev?.queue?.onSubmittedWorkDone) await dev.queue.onSubmittedWorkDone(); } catch {}
      }
      for (const gl of prov.glContexts) {
        try { await waitWebGL2Fence(gl); } catch {}
      }
    };

    function estimateTextureBytes(desc) {
      if (!desc || !desc.size) return 0;
      const w = Array.isArray(desc.size) ? (desc.size[0] || 1) : (desc.size.width || 1);
      const h = Array.isArray(desc.size) ? (desc.size[1] || 1) : (desc.size.height || 1);
      const d = Array.isArray(desc.size) ? (desc.size[2] || 1) : (desc.size.depthOrArrayLayers || 1);
      const fmt = String(desc.format || 'rgba8unorm');
      const bpp = /rgba32/.test(fmt) ? 16 : /rgba16|rg32/.test(fmt) ? 8 : /bc[14]/.test(fmt) ? 0.5 : /bc[23567]/.test(fmt) ? 1 : /r8|stencil8/.test(fmt) ? 1 : /r16|rg8/.test(fmt) ? 2 : 4;
      const mips = desc.mipLevelCount && desc.mipLevelCount > 1 ? 1.333 : 1;
      const samples = desc.sampleCount || 1;
      return Math.round(w * h * d * bpp * mips * samples);
    }

    function wrapGetContext(Proto, hostKind) {
      if (!Proto || typeof Proto.getContext !== 'function') return;
      const orig = Proto.getContext;
      Proto.getContext = function wrappedGetContext(type, ...rest) {
        const stack = String(new Error().stack || '');
        const ownedByGelatin = Boolean(
          globalThis.__GELATIN_BRIDGE_TELEMETRY__?.owningContext ||
          allowedRe.test(stack)
        );
        const ctx = orig.call(this, type, ...rest);
        if (ctx) {
          if (/^webgl/i.test(String(type)) && typeof ctx.finish === 'function') {
            prov.glContexts.push(ctx);
          }
          prov.contexts.push({
            hostKind,
            type: String(type),
            width: this.width || 0,
            height: this.height || 0,
            ownedByGelatin,
            stackTop: stack.split('\\n').slice(1, 5).join(' | '),
          });
        }
        return ctx;
      };
    }

    if (typeof HTMLCanvasElement !== 'undefined') wrapGetContext(HTMLCanvasElement.prototype, 'HTMLCanvasElement');
    if (typeof OffscreenCanvas !== 'undefined') wrapGetContext(OffscreenCanvas.prototype, 'OffscreenCanvas');

    // Hook GPUAdapter.requestDevice for VRAM & uncaptured WebGPU error tracking
    if (typeof GPUAdapter !== 'undefined' && GPUAdapter.prototype && typeof GPUAdapter.prototype.requestDevice === 'function') {
      const origReq = GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice = async function wrappedRequestDevice(...args) {
        const dev = await origReq.apply(this, args);
        if (dev) {
          prov.gpuDevices.push(dev);
          try {
            dev.addEventListener('uncapturederror', (ev) => {
              const msg = ev?.error?.message || String(ev?.error || 'WebGPU uncaptured error');
              prov.webgpuUncapturedErrors.push(msg);
              recordProvError('webgpu-uncaptured', msg);
            });
          } catch {}
          if (typeof dev.createBuffer === 'function') {
            const origCB = dev.createBuffer.bind(dev);
            dev.createBuffer = (desc) => {
              const buf = origCB(desc);
              const bytes = Number(desc?.size || 0);
              prov.gpuResources.buffersCreated++;
              prov.gpuResources.liveBufferBytes += bytes;
              if (prov.gpuResources.liveBufferBytes > prov.gpuResources.peakBufferBytes) {
                prov.gpuResources.peakBufferBytes = prov.gpuResources.liveBufferBytes;
              }
              if (buf && typeof buf.destroy === 'function') {
                let destroyed = false;
                const origD = buf.destroy.bind(buf);
                buf.destroy = () => {
                  if (!destroyed) {
                    destroyed = true;
                    prov.gpuResources.buffersDestroyed++;
                    prov.gpuResources.liveBufferBytes = Math.max(0, prov.gpuResources.liveBufferBytes - bytes);
                  }
                  return origD();
                };
              }
              return buf;
            };
          }
          if (typeof dev.createTexture === 'function') {
            const origCT = dev.createTexture.bind(dev);
            dev.createTexture = (desc) => {
              const tex = origCT(desc);
              const bytes = estimateTextureBytes(desc);
              prov.gpuResources.texturesCreated++;
              prov.gpuResources.liveTextureBytes += bytes;
              if (prov.gpuResources.liveTextureBytes > prov.gpuResources.peakTextureBytes) {
                prov.gpuResources.peakTextureBytes = prov.gpuResources.liveTextureBytes;
              }
              if (tex && typeof tex.destroy === 'function') {
                let destroyed = false;
                const origD = tex.destroy.bind(tex);
                tex.destroy = () => {
                  if (!destroyed) {
                    destroyed = true;
                    prov.gpuResources.texturesDestroyed++;
                    prov.gpuResources.liveTextureBytes = Math.max(0, prov.gpuResources.liveTextureBytes - bytes);
                  }
                  return origD();
                };
              }
              return tex;
            };
          }
        }
        return dev;
      };
    }

    if (typeof globalThis.addEventListener === 'function') {
      globalThis.addEventListener('error', (ev) => {
        recordProvError('window-error', ev?.message || String(ev?.error || 'error'));
      });
      globalThis.addEventListener('unhandledrejection', (ev) => {
        recordProvError('unhandledrejection', ev?.reason?.message || String(ev?.reason || 'rejection'));
      });
    }
  })();`;
}

/**
 * Evaluate Gate 1 Anti-Fallback & Provenance attestation from collected browser telemetry.
 */
export function evaluateGate1Provenance(provenance, telemetry) {
  const activeBackend = telemetry?.activeBackend ?? null;
  const backendOk = activeBackend === 'gelatin-webgpu';
  const leakedStockThree = provenance?.leakedStockThreeUrls ?? [];
  const noStockThreeLeak = leakedStockThree.length === 0;

  // On Candidate, every primary WebGL/WebGPU rendering context must be owned by Gelatin
  // (allow 2d canvas contexts used for CanvasTexture / UI labels, and allow explicit Sync-Bake companion if declared).
  const contexts = provenance?.contexts ?? [];
  const unownedGpuContexts = contexts.filter((c) => {
    const isGpu = /^(webgl|webgl2|webgpu|experimental-webgl)$/i.test(c.type);
    if (!isGpu) return false;
    if (c.ownedByGelatin) return false;
    // Allow declared sync-bake companion WebGL2 context strictly if telemetry confirms activeBackend === 'gelatin-webgpu'
    if (c.type === 'webgl2' && telemetry?.syncBakeCompanionActive && c.hostKind === 'OffscreenCanvas') return false;
    return true;
  });
  const noUnownedGpuContext = unownedGpuContexts.length === 0;

  const dc = telemetry?.drawCalls ?? {};
  const fastPath = Number(dc.fastPath ?? 0);
  const tsl = Number(dc.tsl ?? 0);
  const glslBridge = Number(dc.glslBridge ?? 0);
  const syncBake = Number(dc.syncBake ?? 0);
  const total = Math.max(1, fastPath + tsl + glslBridge + syncBake);
  const breakdown = {
    fastPath,
    tsl,
    glslBridge,
    syncBake,
    fastPathPct: +((fastPath / total) * 100).toFixed(1),
    tslPct: +((tsl / total) * 100).toFixed(1),
    glslBridgePct: +((glslBridge / total) * 100).toFixed(1),
    syncBakePct: +((syncBake / total) * 100).toFixed(1),
  };

  const checks = {
    activeBackendIsGelatinWebGPU: backendOk,
    noStockThreeLeak,
    noUnownedGpuContext,
  };
  return {
    pass: Object.values(checks).every(Boolean),
    checks,
    activeBackend,
    leakedStockThree,
    unownedGpuContexts,
    contextCount: contexts.length,
    drawCallBreakdown: breakdown,
  };
}

// ============================================================================
// 1B. Gate 0 (Native Purity), Gate B (Native Pipeline Telemetry) & Gate 5 Bundle Hygiene
// ============================================================================

/**
 * Evaluate Gate 0 — Native Purity & Anti-Mini-Shim Attestation (`--mode migrate`).
 * Combines static AST/dependency/dist `lintNativePurity` results with optional runtime browser purity checks.
 */
export function evaluateGate0NativePurity({ staticPurity = null, runtimePurity = null } = {}) {
  const staticViolations = staticPurity?.violations ?? [];
  const hasStatic = Boolean(staticPurity);
  const hasRuntime = Boolean(runtimePurity);

  const checks = {
    staticPurityPass: hasStatic ? Boolean(staticPurity.pass && staticViolations.length === 0) : true,
    windowThreeUndefined: hasRuntime ? !runtimePurity.hasWindowThree : true,
    windowBridgeUndefined: hasRuntime ? !runtimePurity.hasWindowBridge : true,
    zeroBridgeNetworkLoads: hasRuntime ? (runtimePurity.bridgeUrls?.length ?? 0) === 0 : true,
    zeroStockThreeNetworkLoads: hasRuntime ? (runtimePurity.stockThreeUrls?.length ?? 0) === 0 : true,
  };
  const missedChecks = Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k);
  return {
    pass: missedChecks.length === 0 && (hasStatic || hasRuntime),
    checks,
    missedChecks,
    staticViolationCount: staticViolations.length,
    staticByRule: staticPurity?.byRule ?? {},
    violations: staticViolations,
    runtimePurity: runtimePurity ?? null,
    distStats: staticPurity?.distStats ?? null,
    tsSuppressions: staticPurity?.tsSuppressions ?? [],
  };
}

/**
 * Evaluate Gate B — Native Gelatin Pipeline Telemetry Attestation (`--mode migrate`).
 * Hard-fails on non-WebGPU backend, deviceLost, ANY bridge shim draws (`glslBridge`, `tslShim`, `syncBake`),
 * viewer `loadErrors`, or exceeding per-repo render/compute pass or draw-call batch budgets.
 */
export function evaluateGateBNativeTelemetry(telemetry, budgets = {}) {
  const {
    maxPasses = Infinity,
    maxDrawCalls = Infinity,
    requireWebGpu = true,
    maxShimDraws = 0,
  } = budgets;

  const backend = telemetry?.backend ?? telemetry?.activeBackend ?? null;
  const deviceLost = Boolean(telemetry?.deviceLost);
  const dc = (telemetry?.drawCalls && typeof telemetry.drawCalls === 'object') ? telemetry.drawCalls : {};
  const glslBridge = Number(telemetry?.glslBridge ?? dc.glslBridge ?? 0);
  const tslShim = Number(telemetry?.tslShim ?? telemetry?.tsl ?? dc.tsl ?? 0);
  const syncBake = Number(telemetry?.syncBake ?? dc.syncBake ?? 0);

  const passCount = Number.isFinite(telemetry?.passCount)
    ? telemetry.passCount
    : (Number.isFinite(telemetry?.renderPasses) || Number.isFinite(telemetry?.computePasses)
        ? Number(telemetry?.renderPasses ?? 0) + Number(telemetry?.computePasses ?? 0)
        : null);

  const totalDrawCalls = Number.isFinite(telemetry?.totalDrawCalls)
    ? telemetry.totalDrawCalls
    : (Number.isFinite(telemetry?.drawCalls)
        ? telemetry.drawCalls
        : (Number.isFinite(dc.total) ? dc.total : null));

  const loadErrors = Array.isArray(telemetry?.loadErrors) ? telemetry.loadErrors : [];

  const checks = {
    backendIsWebGpu: !requireWebGpu || backend === 'webgpu' || backend === 'gelatin-webgpu',
    deviceNotLost: !deviceLost,
    zeroGlslBridgeDraws: glslBridge <= maxShimDraws,
    zeroTslShimDraws: tslShim <= maxShimDraws,
    zeroSyncBakeDraws: syncBake <= maxShimDraws,
    zeroLoadErrors: loadErrors.length === 0,
    passBudgetMet: !Number.isFinite(maxPasses) || (passCount !== null && passCount <= maxPasses),
    drawCallBudgetMet: !Number.isFinite(maxDrawCalls) || (totalDrawCalls !== null && totalDrawCalls <= maxDrawCalls),
  };
  const missedChecks = Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k);

  return {
    pass: Boolean(telemetry) && missedChecks.length === 0,
    checks,
    missedChecks,
    summary: {
      backend,
      deviceLost,
      glslBridge,
      tslShim,
      syncBake,
      passCount,
      renderPasses: telemetry?.renderPasses ?? null,
      computePasses: telemetry?.computePasses ?? null,
      totalDrawCalls,
      loadErrorCount: loadErrors.length,
    },
    budgets: {
      maxPasses: Number.isFinite(maxPasses) ? maxPasses : null,
      maxDrawCalls: Number.isFinite(maxDrawCalls) ? maxDrawCalls : null,
      requireWebGpu,
      maxShimDraws,
    },
  };
}

/**
 * Evaluate Gate 5 — Code Maintainability & Bundle Hygiene (`--mode migrate`).
 * Enforces zero migrator-injected `@ts-ignore` / `@ts-expect-error` directives and compares
 * candidate `dist/` Brotli-11 footprint against upstream reference `dist/` when available.
 */
export function evaluateGate5BundleMaintainability({
  purityReport = null,
  tsSuppressions = purityReport?.tsSuppressions ?? [],
  maxTsSuppressions = 0,
  refDistStats = null,
  refDistBrotliBytes = refDistStats?.exists ? refDistStats.brotliBytes : null,
  refEntryBrotliBytes = refDistStats?.exists ? refDistStats.entryBrotliBytes : null,
  refActiveWebGpuBrotliBytes = refDistStats?.exists ? refDistStats.activeWebGpuBrotliBytes : null,
  candDistBrotliBytes = purityReport?.distStats?.exists ? purityReport.distStats.brotliBytes : null,
  candEntryBrotliBytes = purityReport?.distStats?.exists ? purityReport.distStats.entryBrotliBytes : null,
  candActiveWebGpuBrotliBytes = purityReport?.distStats?.exists ? purityReport.distStats.activeWebGpuBrotliBytes : null,
  maxBundleRatio = 1.0,
} = {}) {
  const supCount = Array.isArray(tsSuppressions) ? tsSuppressions.length : 0;
  const hasSizeComparison = Number.isFinite(refDistBrotliBytes) && refDistBrotliBytes > 0 && Number.isFinite(candDistBrotliBytes) && candDistBrotliBytes >= 0;
  const bundleSizeRatio = hasSizeComparison ? +(candDistBrotliBytes / refDistBrotliBytes).toFixed(3) : null;
  const deltaBytes = hasSizeComparison ? (candDistBrotliBytes - refDistBrotliBytes) : null;

  const refEntryBase = Number.isFinite(refEntryBrotliBytes) && refEntryBrotliBytes > 0 ? refEntryBrotliBytes : refDistBrotliBytes;
  const entryBundleRatio = (Number.isFinite(refEntryBase) && refEntryBase > 0 && Number.isFinite(candEntryBrotliBytes) && candEntryBrotliBytes >= 0)
    ? +(candEntryBrotliBytes / refEntryBase).toFixed(3)
    : null;

  const refActiveBase = Number.isFinite(refActiveWebGpuBrotliBytes) && refActiveWebGpuBrotliBytes > 0 ? refActiveWebGpuBrotliBytes : refDistBrotliBytes;
  const hasActiveComparison = Number.isFinite(refActiveBase) && refActiveBase > 0 && Number.isFinite(candActiveWebGpuBrotliBytes) && candActiveWebGpuBrotliBytes >= 0;
  const activeWebGpuBundleRatio = hasActiveComparison ? +(candActiveWebGpuBrotliBytes / refActiveBase).toFixed(3) : null;

  // When a multi-chunk Vite Gelatin build splits dormant lazy fallbacks (webgl2/software/ir/pathtrace),
  // judge runtime bundle parity on the active WebGPU runtime closure while still reporting full dist/ totals.
  const effectiveRatio = (hasActiveComparison && hasSizeComparison && candActiveWebGpuBrotliBytes < candDistBrotliBytes)
    ? activeWebGpuBundleRatio
    : bundleSizeRatio;

  const checks = {
    zeroMigratorTsSuppressions: supCount <= maxTsSuppressions,
    bundleSizeWithinReference: !hasSizeComparison || effectiveRatio <= maxBundleRatio,
  };
  const missedChecks = Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k);
  return {
    pass: missedChecks.length === 0,
    checks,
    missedChecks,
    tsSuppressionsCount: supCount,
    tsSuppressions: Array.isArray(tsSuppressions) ? tsSuppressions : [],
    refDistBrotliBytes: hasSizeComparison ? refDistBrotliBytes : null,
    refEntryBrotliBytes: Number.isFinite(refEntryBrotliBytes) ? refEntryBrotliBytes : null,
    refActiveWebGpuBrotliBytes: Number.isFinite(refActiveWebGpuBrotliBytes) ? refActiveWebGpuBrotliBytes : null,
    candDistBrotliBytes: Number.isFinite(candDistBrotliBytes) ? candDistBrotliBytes : null,
    candEntryBrotliBytes: Number.isFinite(candEntryBrotliBytes) ? candEntryBrotliBytes : null,
    candActiveWebGpuBrotliBytes: Number.isFinite(candActiveWebGpuBrotliBytes) ? candActiveWebGpuBrotliBytes : null,
    deltaBytes,
    bundleSizeRatio,
    entryBundleRatio,
    activeWebGpuBundleRatio,
    effectiveBundleRatio: effectiveRatio,
  };
}

// ============================================================================
// 2. Gate 2 — Lockstep Determinism (PRNG, Virtual Clock, Stepped RAF, Stall Watchdog)
// ============================================================================

/**
 * Build the `Page.addScriptToEvaluateOnNewDocument` payload for Gate 2:
 *  - Deterministic seeded `Math.random` (`mulberry32`)
 *  - Startup main-thread stall tracker (`maxStartupGapMs` & `coldBootMs`)
 *  - Freezable virtual clock + `__gelatinStepFrames(n, dtMs)` + 8-frame Halton TAA convergence
 *  - Non-canvas UI overlay hiding helper for clean canvas pixel readback
 */
export function buildGate2LockstepScript({ seed = 0x5EED4040, defaultDtMs = 1000 / 60, freezeFromStart = false } = {}) {
  const cfg = JSON.stringify({ seed: seed >>> 0, defaultDtMs, freezeFromStart: Boolean(freezeFromStart) });
  return `(() => {
    const CFG = ${cfg};

    // 1. Seeded mulberry32 PRNG replacing Math.random identically on Ref & Cand
    let rngState = CFG.seed >>> 0;
    function mulberry32() {
      rngState = (rngState + 0x6D2B79F5) >>> 0;
      let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    Math.random = mulberry32;
    globalThis.__gelatinResetSeed = (nextSeed = CFG.seed) => { rngState = nextSeed >>> 0; };

    // 2. Main-thread startup gap watchdog (tracks longest synchronous stall during boot)
    const origPerfNow = performance.now.bind(performance);
    const origDateNow = Date.now.bind(Date);
    const origRAF = typeof globalThis.requestAnimationFrame === 'function' ? globalThis.requestAnimationFrame.bind(globalThis) : null;
    const origCancelRAF = typeof globalThis.cancelAnimationFrame === 'function' ? globalThis.cancelAnimationFrame.bind(globalThis) : null;
    const origSetTimeout = globalThis.setTimeout.bind(globalThis);
    const origClearTimeout = globalThis.clearTimeout.bind(globalThis);

    const bootStartRealMs = origPerfNow();
    let lastTickRealMs = bootStartRealMs;
    let maxStartupGapMs = 0;
    let bootSettled = false;
    let coldBootMs = 0;
    let watchdogId = null;

    function tickWatchdog() {
      if (bootSettled) return;
      const now = origPerfNow();
      const gap = now - lastTickRealMs;
      if (gap > maxStartupGapMs) maxStartupGapMs = gap;
      lastTickRealMs = now;
      watchdogId = origSetTimeout(tickWatchdog, 16);
    }
    watchdogId = origSetTimeout(tickWatchdog, 16);

    // 3. Stepped RAF & Virtual Clock State Machine
    // When freezeFromStart is true (Gates 2-4), hold virtual simulation time monotonically at 0
    // from document start (preventing negative dt jumps on __gelatinFreezeClock(0) and boot-duration
    // simulation drift between Ref & Cand). In ABBA perf runs (freezeFromStart=false), keep real clock!
    let steppedMode = false;
    let unfrozen = !CFG.freezeFromStart;
    let unfreezeBasePerfMs = 0;
    let unfreezeRealMs = bootStartRealMs;
    let virtualPerfMs = 0;
    const baseEpochMs = 1735689600000; // Fixed deterministic epoch: 2025-01-01T00:00:00.000Z
    let nextRafId = 1;
    let steppedFrameCount = 0;
    const queuedRafs = new Map();
    const realRafHandles = new Map();

    globalThis.__gelatinOrigPerfNow = origPerfNow;
    const curVirtualMs = () => (steppedMode ? virtualPerfMs : (unfrozen ? (unfreezeBasePerfMs + (origPerfNow() - unfreezeRealMs)) : virtualPerfMs));
    performance.now = () => (CFG.freezeFromStart || steppedMode ? curVirtualMs() : origPerfNow());
    Date.now = () => (CFG.freezeFromStart || steppedMode ? Math.floor(baseEpochMs + curVirtualMs()) : origDateNow());

    globalThis.requestAnimationFrame = (cb) => {
      const id = nextRafId++;
      if (steppedMode) {
        queuedRafs.set(id, cb);
        return id;
      }
      if (origRAF) {
        const realId = origRAF((ts) => {
          realRafHandles.delete(id);
          if (steppedMode) {
            queuedRafs.set(id, cb);
          } else {
            cb(CFG.freezeFromStart ? curVirtualMs() : ts);
          }
        });
        realRafHandles.set(id, { realId, cb });
      } else {
        queuedRafs.set(id, cb);
      }
      return id;
    };

    globalThis.cancelAnimationFrame = (id) => {
      queuedRafs.delete(id);
      const entry = realRafHandles.get(id);
      if (entry !== undefined) {
        realRafHandles.delete(id);
        if (origCancelRAF) origCancelRAF(entry.realId);
      }
    };

    globalThis.__gelatinFreezeClock = (startVirtualMs = 0) => {
      if (!bootSettled) {
        bootSettled = true;
        if (watchdogId !== null) origClearTimeout(watchdogId);
        const now = origPerfNow();
        const finalGap = now - lastTickRealMs;
        if (finalGap > maxStartupGapMs) maxStartupGapMs = finalGap;
        coldBootMs = now - bootStartRealMs;
      }
      steppedMode = true;
      unfrozen = false;
      virtualPerfMs = Number(startVirtualMs) || 0;
      for (const [id, entry] of realRafHandles.entries()) {
        if (origCancelRAF) origCancelRAF(entry.realId);
        queuedRafs.set(id, entry.cb);
      }
      realRafHandles.clear();
      return {
        steppedMode,
        virtualPerfMs,
        coldBootMs: +coldBootMs.toFixed(2),
        maxStartupGapMs: +maxStartupGapMs.toFixed(2),
      };
    };

    globalThis.__gelatinUnfreezeClock = () => {
      steppedMode = false;
      unfrozen = true;
      unfreezeBasePerfMs = virtualPerfMs;
      unfreezeRealMs = origPerfNow();
      const pending = [...queuedRafs.entries()];
      queuedRafs.clear();
      for (const [, cb] of pending) globalThis.requestAnimationFrame(cb);
    };

    globalThis.__gelatinStepFrames = async (count = 1, dtMs = CFG.defaultDtMs, syncGpu = true) => {
      if (!steppedMode) globalThis.__gelatinFreezeClock(0);
      const steps = Math.max(0, Math.floor(count));
      for (let i = 0; i < steps; i++) {
        virtualPerfMs += dtMs;
        steppedFrameCount++;
        const batch = [...queuedRafs.entries()];
        queuedRafs.clear();
        for (const [, cb] of batch) {
          try { cb(virtualPerfMs); } catch (err) {
            globalThis.__GELATIN_VERIFY_PROVENANCE__?.errors.push({ type: 'raf-step-error', text: err?.message || String(err) });
            throw err;
          }
        }
        // Let microtasks settle
        await Promise.resolve();
      }
      // Wait for GPU completion via explicit WebGPU queue / WebGL2 fenceSync
      if (syncGpu) {
        if (typeof globalThis.__gelatinWaitGpuFence === 'function') {
          await globalThis.__gelatinWaitGpuFence();
        } else {
          const devs = globalThis.__GELATIN_VERIFY_PROVENANCE__?.gpuDevices ?? [];
          for (const dev of devs) {
            try { if (dev?.queue?.onSubmittedWorkDone) await dev.queue.onSubmittedWorkDone(); } catch {}
          }
        }
      }
      return {
        frame: steppedFrameCount,
        virtualPerfMs: +virtualPerfMs.toFixed(3),
        queuedCallbacks: queuedRafs.size,
      };
    };

    // Honest GPU-fenced timing driver (120 paced rAF + 48-frame batch + 48 single-frame synced + CPU submit).
    // Never reports rAF wait intervals as GPU time!
    globalThis.__gelatinMeasureHonestTiming = async ({
      warmupFrames = 24,
      pacedFrames = 120,
      batchFrames = 48,
      singleFrames = 48,
      dtMs = CFG.defaultDtMs,
      onBeforeDraw = null,
    } = {}) => {
      const waitFence = async () => {
        if (typeof globalThis.__gelatinWaitGpuFence === 'function') {
          await globalThis.__gelatinWaitGpuFence();
        }
      };
      const stepOnceSync = () => {
        virtualPerfMs += dtMs;
        steppedFrameCount++;
        if (typeof onBeforeDraw === 'function') onBeforeDraw(steppedFrameCount);
        const batch = [...queuedRafs.entries()];
        queuedRafs.clear();
        for (const [, cb] of batch) {
          try { cb(virtualPerfMs); } catch (err) {
            globalThis.__GELATIN_VERIFY_PROVENANCE__?.errors.push({ type: 'raf-step-error', text: err?.message || String(err) });
            throw err;
          }
        }
      };

      // Freeze into deterministic stepped mode for warmup + batch + single-frame
      globalThis.__gelatinFreezeClock(virtualPerfMs);
      await waitFence();
      for (let i = 0; i < warmupFrames; i++) {
        stepOnceSync();
        await Promise.resolve();
      }
      await waitFence();

      // 1. Paced browser rAF cadence (120 draws, real rAF waits + final GPU fence included in FPS)
      const pacedTimestamps = [];
      let pacedFps = null;
      let pacedIntervalsOver25ms = 0;
      if (pacedFrames > 0 && origRAF) {
        const pacedStart = origPerfNow();
        await new Promise((resolve) => {
          let drawn = 0;
          const onRaf = () => {
            const ts = origPerfNow();
            pacedTimestamps.push(ts);
            stepOnceSync();
            drawn++;
            if (drawn >= pacedFrames) resolve();
            else origRAF(onRaf);
          };
          origRAF(onRaf);
        });
        await waitFence();
        const pacedElapsedMs = origPerfNow() - pacedStart;
        pacedFps = pacedElapsedMs > 0 ? +((pacedFrames * 1000) / pacedElapsedMs).toFixed(2) : null;
        for (let i = 1; i < pacedTimestamps.length; i++) {
          if (pacedTimestamps[i] - pacedTimestamps[i - 1] > 25) pacedIntervalsOver25ms++;
        }
      }

      // 2. 48-frame back-to-back GPU batch (submit N frames back-to-back, wait ONCE for explicit GPU fence)
      await waitFence();
      const batchT0 = origPerfNow();
      for (let i = 0; i < batchFrames; i++) {
        stepOnceSync();
      }
      const batchSubmitEnd = origPerfNow();
      await waitFence();
      const batchEnd = origPerfNow();
      const batchMsPerFrame = batchFrames > 0 ? +((batchEnd - batchT0) / batchFrames).toFixed(3) : null;
      const batchCpuMsPerFrame = batchFrames > 0 ? +((batchSubmitEnd - batchT0) / batchFrames).toFixed(3) : null;

      // 3. 48 individually fenced frames (CPU submit inside render() + single-frame wall-clock completion)
      const cpuSubmitMsSamples = [];
      const singleFrameMsSamples = [];
      for (let i = 0; i < singleFrames; i++) {
        const t0 = origPerfNow();
        stepOnceSync();
        const t1 = origPerfNow();
        await waitFence();
        const t2 = origPerfNow();
        cpuSubmitMsSamples.push(+(t1 - t0).toFixed(3));
        singleFrameMsSamples.push(+(t2 - t0).toFixed(3));
      }

      return {
        warmupFrames,
        batchFrames,
        singleFrames,
        batchMsPerFrame,
        batchCpuMsPerFrame,
        cpuSubmitMsSamples,
        singleFrameMsSamples,
        pacedRaf: {
          draws: pacedTimestamps.length,
          fps: pacedFps,
          intervalsOver25ms: pacedIntervalsOver25ms,
        },
      };
    };

    globalThis.__gelatinGetBootMetrics = () => ({
      bootSettled,
      coldBootMs: +(bootSettled ? coldBootMs : (origPerfNow() - bootStartRealMs)).toFixed(2),
      maxStartupGapMs: +maxStartupGapMs.toFixed(2),
      steppedMode,
      steppedFrameCount,
      virtualPerfMs: +virtualPerfMs.toFixed(3),
    });

    // 4. Hide non-canvas UI overlays cleanly during pixel capture
    const savedVis = new Map();
    globalThis.__gelatinHideOverlays = (hide = true) => {
      if (typeof document === 'undefined' || !document.body) return 0;
      let primaryCanvas = null;
      let maxArea = -1;
      for (const c of document.querySelectorAll('canvas')) {
        const rect = c.getBoundingClientRect ? c.getBoundingClientRect() : null;
        const area = rect ? (rect.width * rect.height) : ((c.width || 0) * (c.height || 0));
        if (area > maxArea) { maxArea = area; primaryCanvas = c; }
      }
      let touched = 0;
      for (const el of document.body.children) {
        if (el === primaryCanvas || el.tagName === 'CANVAS') continue;
        if (primaryCanvas && el.contains && el.contains(primaryCanvas)) continue;
        if (hide) {
          if (!savedVis.has(el)) savedVis.set(el, el.style.visibility);
          el.style.visibility = 'hidden';
        } else if (savedVis.has(el)) {
          el.style.visibility = savedVis.get(el);
        }
        touched++;
      }
      if (!hide) savedVis.clear();
      return touched;
    };
  })();`;
}

// ============================================================================
// 3. Gate 3, 4 & 5 Pure Evaluators (Structural, Raycaster, Leak, ABBA Stats)
// ============================================================================

export const DEFAULT_STRUCTURAL_THRESHOLDS = Object.freeze({
  triDeltaRelMax: 0.001, // < 0.1% drawn triangle delta
  viewProjDeltaMax: 1e-5,
  aabbDeltaMax: 1e-3,
  poseDeltaMax: 1e-4,
  rayDistanceDeltaMax: 1e-3,
  leakGrowthPctMax: 5.0,
});

/**
 * Evaluate Gate 3 non-pixel structural invariants between Reference and Candidate snapshots.
 * Gracefully skips individual sub-checks only when the Reference app did not expose that field,
 * while strictly checking every field present on both sides.
 */
export function evaluateStructuralParity(refStruct, candStruct, thresholds = DEFAULT_STRUCTURAL_THRESHOLDS) {
  const t = { ...DEFAULT_STRUCTURAL_THRESHOLDS, ...thresholds };
  const checks = {};
  const details = {};

  if (refStruct?.drawnTriangles != null && candStruct?.drawnTriangles != null) {
    const rel = Math.abs(candStruct.drawnTriangles - refStruct.drawnTriangles) / Math.max(1, refStruct.drawnTriangles);
    checks.drawnTriangles = rel <= t.triDeltaRelMax;
    details.drawnTriangles = { ref: refStruct.drawnTriangles, cand: candStruct.drawnTriangles, relDelta: +rel.toFixed(6) };
  }

  if (refStruct?.visibleMeshes != null && candStruct?.visibleMeshes != null) {
    checks.visibleMeshes = candStruct.visibleMeshes === refStruct.visibleMeshes;
    details.visibleMeshes = { ref: refStruct.visibleMeshes, cand: candStruct.visibleMeshes };
  }

  if (Array.isArray(refStruct?.cameraViewProj) && Array.isArray(candStruct?.cameraViewProj) &&
      refStruct.cameraViewProj.length === 16 && candStruct.cameraViewProj.length === 16) {
    let maxDiff = 0;
    for (let i = 0; i < 16; i++) {
      const d = Math.abs(candStruct.cameraViewProj[i] - refStruct.cameraViewProj[i]);
      if (d > maxDiff) maxDiff = d;
    }
    checks.cameraViewProj = maxDiff <= t.viewProjDeltaMax;
    details.cameraViewProj = { maxAbsDelta: +maxDiff.toExponential(3) };
  }

  if (refStruct?.worldAABB && candStruct?.worldAABB) {
    const rMin = refStruct.worldAABB.min, rMax = refStruct.worldAABB.max;
    const cMin = candStruct.worldAABB.min, cMax = candStruct.worldAABB.max;
    let maxDiff = 0;
    for (let i = 0; i < 3; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(cMin[i] - rMin[i]), Math.abs(cMax[i] - rMax[i]));
    }
    checks.worldAABB = maxDiff <= t.aabbDeltaMax;
    details.worldAABB = { maxAbsDelta: +maxDiff.toFixed(6) };
  }

  if (refStruct?.passClasses && candStruct?.passClasses) {
    const keys = new Set([...Object.keys(refStruct.passClasses), ...Object.keys(candStruct.passClasses)]);
    let ok = true;
    for (const k of keys) {
      if ((refStruct.passClasses[k] ?? 0) !== (candStruct.passClasses[k] ?? 0)) ok = false;
    }
    checks.passClasses = ok;
    details.passClasses = { ref: refStruct.passClasses, cand: candStruct.passClasses };
  }

  const evaluatedCount = Object.keys(checks).length;
  return {
    pass: evaluatedCount === 0 ? true : Object.values(checks).every(Boolean),
    evaluatedCount,
    checks,
    details,
  };
}

/**
 * Evaluate Gate 4 camera pose delta (`cameraPosition` + `cameraQuaternion`) after mouse-drag orbit.
 */
export function evaluateCameraPoseParity(refStruct, candStruct, maxDelta = DEFAULT_STRUCTURAL_THRESHOLDS.poseDeltaMax) {
  const hasPos = Array.isArray(refStruct?.cameraPosition) && Array.isArray(candStruct?.cameraPosition) && refStruct.cameraPosition.length === 3 && candStruct.cameraPosition.length === 3;
  const hasQuat = Array.isArray(refStruct?.cameraQuaternion) && Array.isArray(candStruct?.cameraQuaternion) && refStruct.cameraQuaternion.length === 4 && candStruct.cameraQuaternion.length === 4;
  if (!hasPos && !hasQuat) return { pass: true, skipped: true, posMaxDelta: null, quatMaxDelta: null };

  let posMaxDelta = null;
  if (hasPos) {
    posMaxDelta = Math.max(
      Math.abs(candStruct.cameraPosition[0] - refStruct.cameraPosition[0]),
      Math.abs(candStruct.cameraPosition[1] - refStruct.cameraPosition[1]),
      Math.abs(candStruct.cameraPosition[2] - refStruct.cameraPosition[2]),
    );
  }
  let quatMaxDelta = null;
  if (hasQuat) {
    // Handle antipodal quaternion sign equivalence (q === -q)
    const dot = refStruct.cameraQuaternion.reduce((s, v, i) => s + v * candStruct.cameraQuaternion[i], 0);
    const sign = dot < 0 ? -1 : 1;
    quatMaxDelta = Math.max(
      Math.abs(sign * candStruct.cameraQuaternion[0] - refStruct.cameraQuaternion[0]),
      Math.abs(sign * candStruct.cameraQuaternion[1] - refStruct.cameraQuaternion[1]),
      Math.abs(sign * candStruct.cameraQuaternion[2] - refStruct.cameraQuaternion[2]),
      Math.abs(sign * candStruct.cameraQuaternion[3] - refStruct.cameraQuaternion[3]),
    );
  }
  const pass = (posMaxDelta === null || posMaxDelta <= maxDelta) && (quatMaxDelta === null || quatMaxDelta <= maxDelta);
  return {
    pass,
    skipped: false,
    posMaxDelta: posMaxDelta !== null ? +posMaxDelta.toExponential(3) : null,
    quatMaxDelta: quatMaxDelta !== null ? +quatMaxDelta.toExponential(3) : null,
  };
}

/**
 * Evaluate Gate 4 `5x5` screen-grid `Raycaster` parity between Reference & Candidate.
 */
export function evaluateRaycasterParity(refHits, candHits, maxDistDelta = DEFAULT_STRUCTURAL_THRESHOLDS.rayDistanceDeltaMax) {
  if (!Array.isArray(refHits) || !Array.isArray(candHits) || refHits.length === 0) {
    return { pass: true, skipped: true, totalRays: 0, matchedRays: 0, mismatches: [] };
  }
  const n = Math.min(refHits.length, candHits.length);
  const mismatches = [];
  let maxDelta = 0;
  for (let i = 0; i < n; i++) {
    const r = refHits[i], c = candHits[i];
    if (Boolean(r?.hit) !== Boolean(c?.hit)) {
      mismatches.push({ rayIndex: i, reason: 'hit-miss-mismatch', ref: r, cand: c });
      continue;
    }
    if (!r?.hit) continue;
    const dDelta = Math.abs((c.distance ?? 0) - (r.distance ?? 0));
    if (dDelta > maxDelta) maxDelta = dDelta;
    const sameObj = (r.objectName ?? r.objectId ?? '') === (c.objectName ?? c.objectId ?? '');
    const sameInst = (r.instanceId ?? null) === (c.instanceId ?? null);
    if (!sameObj || !sameInst || dDelta > maxDistDelta) {
      mismatches.push({ rayIndex: i, reason: !sameObj ? 'object-mismatch' : !sameInst ? 'instance-mismatch' : 'distance-delta', dDelta, ref: r, cand: c });
    }
  }
  return {
    pass: mismatches.length === 0 && refHits.length === candHits.length,
    skipped: false,
    totalRays: n,
    matchedRays: n - mismatches.length,
    maxDistanceDelta: +maxDelta.toFixed(6),
    mismatches: mismatches.slice(0, 10),
  };
}

export const DEFAULT_BEHAVIORAL_THRESHOLDS = Object.freeze({
  minVisibleAlphaFraction: 0.005, // >= 0.5% non-transparent pixels on opened panel/preview
  minRgbStdDev: 2.0,              // non-flat visual content (rejects solid white/black/grey blank panels)
  minUniqueColors: 4,             // distinct quantized RGB buckets
  pixelChangeDeltaMin: 4,         // per-channel delta to count a pixel as changed after interaction
  minChangedFraction: 0.002,      // >= 0.2% pixels changed after Push / shader edit / camera move / toggle
  minMeanAbsDelta: 0.05,          // non-zero average pixel mutation
  minPayloadBytes: 16,
});

const SWALLOWED_UI_ERROR_RE = /\b(?:is not a function|cannot read propert|gpu preview unavailable|webgpu unavailable|shader (?:compile|compilation) (?:error|failed)|failed to (?:render|export|load|capture)|uncaught|typeerror|referenceerror)\b/i;

function analyzePixelRegion(rgba, width, height) {
  if (!rgba || !width || !height || rgba.length < width * height * 4) {
    return { valid: false, visibleAlphaFraction: 0, rgbStdDev: 0, uniqueColorBuckets: 0 };
  }
  const total = width * height;
  let visible = 0;
  let sumR = 0, sumG = 0, sumB = 0;
  let sumR2 = 0, sumG2 = 0, sumB2 = 0;
  const buckets = new Set();
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const a = rgba[o + 3];
    if (a < 8) continue;
    visible++;
    const r = rgba[o], g = rgba[o + 1], b = rgba[o + 2];
    sumR += r; sumG += g; sumB += b;
    sumR2 += r * r; sumG2 += g * g; sumB2 += b * b;
    if (buckets.size < 64) {
      buckets.add(((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3));
    }
  }
  const visibleAlphaFraction = visible / Math.max(1, total);
  if (visible === 0) {
    return { valid: true, visibleAlphaFraction: 0, rgbStdDev: 0, uniqueColorBuckets: 0 };
  }
  const mr = sumR / visible, mg = sumG / visible, mb = sumB / visible;
  const vr = Math.max(0, sumR2 / visible - mr * mr);
  const vg = Math.max(0, sumG2 / visible - mg * mg);
  const vb = Math.max(0, sumB2 / visible - mb * mb);
  const rgbStdDev = Math.sqrt((vr + vg + vb) / 3);
  return {
    valid: true,
    visibleAlphaFraction: +visibleAlphaFraction.toFixed(5),
    rgbStdDev: +rgbStdDev.toFixed(3),
    uniqueColorBuckets: buckets.size,
  };
}

function comparePixelChange(beforeRgba, afterRgba, width, height, deltaMin) {
  if (!beforeRgba || !afterRgba || !width || !height) {
    return { valid: false, changedFraction: 0, meanAbsDelta: 0 };
  }
  const total = Math.min(width * height, Math.floor(beforeRgba.length / 4), Math.floor(afterRgba.length / 4));
  if (total <= 0) return { valid: false, changedFraction: 0, meanAbsDelta: 0 };
  let changed = 0;
  let absSum = 0;
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const dr = Math.abs(afterRgba[o] - beforeRgba[o]);
    const dg = Math.abs(afterRgba[o + 1] - beforeRgba[o + 1]);
    const db = Math.abs(afterRgba[o + 2] - beforeRgba[o + 2]);
    const da = Math.abs(afterRgba[o + 3] - beforeRgba[o + 3]);
    absSum += (dr + dg + db + da) * 0.25;
    if (Math.max(dr, dg, db, da) >= deltaMin) changed++;
  }
  return {
    valid: true,
    changedFraction: +(changed / total).toFixed(5),
    meanAbsDelta: +(absSum / total).toFixed(4),
  };
}

function validateExportPayload(item, t) {
  const name = String(item?.name ?? 'export');
  const raw = item?.bytes ?? item?.data ?? null;
  const bytes = raw instanceof Uint8Array
    ? raw
    : (typeof raw === 'string' ? new TextEncoder().encode(raw) : (ArrayBuffer.isView(raw) ? new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength) : null));
  const minBytes = item?.minBytes ?? t.minPayloadBytes;
  if (!bytes || bytes.byteLength < minBytes) {
    return { name, ok: false, byteLength: bytes?.byteLength ?? 0, reason: `Payload too small (${bytes?.byteLength ?? 0} < ${minBytes} bytes)` };
  }
  const kind = String(item?.kind ?? path.extname(name).replace(/^\./, '')).toLowerCase();
  if (kind === 'png') {
    if (bytes.byteLength < 8 || bytes[0] !== 0x89 || bytes[1] !== 0x50 || bytes[2] !== 0x4e || bytes[3] !== 0x47) {
      return { name, ok: false, byteLength: bytes.byteLength, reason: 'Invalid PNG magic header' };
    }
    try {
      const dec = decodePNG(bytes);
      const stats = analyzePixelRegion(dec.rgba, dec.width, dec.height);
      const nonBlank = stats.visibleAlphaFraction >= t.minVisibleAlphaFraction
        && (stats.rgbStdDev >= t.minRgbStdDev || stats.uniqueColorBuckets >= t.minUniqueColors);
      if (!nonBlank) {
        return { name, ok: false, byteLength: bytes.byteLength, reason: `Exported PNG is blank (alphaFrac=${stats.visibleAlphaFraction}, stdDev=${stats.rgbStdDev})` };
      }
      return { name, ok: true, byteLength: bytes.byteLength, width: dec.width, height: dec.height, stats };
    } catch (err) {
      return { name, ok: false, byteLength: bytes.byteLength, reason: `PNG decode failed: ${err?.message || String(err)}` };
    }
  }
  if (kind === 'glb') {
    if (bytes.byteLength < 12) return { name, ok: false, byteLength: bytes.byteLength, reason: 'GLB truncated (< 12 bytes)' };
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = dv.getUint32(0, true);
    const ver = dv.getUint32(4, true);
    const len = dv.getUint32(8, true);
    if (magic !== 0x46546c67 || ver !== 2 || len > bytes.byteLength) {
      return { name, ok: false, byteLength: bytes.byteLength, reason: `Invalid GLB header (magic=0x${magic.toString(16)}, ver=${ver}, len=${len})` };
    }
    return { name, ok: true, byteLength: bytes.byteLength };
  }
  if (kind === 'zip') {
    if (bytes.byteLength < 22 || bytes[0] !== 0x50 || bytes[1] !== 0x4b || bytes[2] !== 0x03 || bytes[3] !== 0x04) {
      return { name, ok: false, byteLength: bytes.byteLength, reason: 'Invalid or empty ZIP archive (missing PK\\x03\\x04 local file header)' };
    }
    return { name, ok: true, byteLength: bytes.byteLength };
  }
  if (kind === 'json') {
    try {
      const parsed = JSON.parse(new TextDecoder().decode(bytes));
      if (parsed === null || (typeof parsed === 'object' && Object.keys(parsed).length === 0)) {
        return { name, ok: false, byteLength: bytes.byteLength, reason: 'Exported JSON payload is empty' };
      }
      return { name, ok: true, byteLength: bytes.byteLength };
    } catch (err) {
      return { name, ok: false, byteLength: bytes.byteLength, reason: `Invalid JSON export: ${err?.message || String(err)}` };
    }
  }
  if (kind === 'obj') {
    const text = new TextDecoder().decode(bytes);
    if (!/^v\s+-?\d/m.test(text)) {
      return { name, ok: false, byteLength: bytes.byteLength, reason: 'Exported OBJ contains no vertex records' };
    }
    return { name, ok: true, byteLength: bytes.byteLength };
  }
  return { name, ok: true, byteLength: bytes.byteLength };
}

/**
 * Evaluate Behavioral UI Journeys Gate — catches blank dialogs/previews, no-op interactive buttons,
 * swallowed UI error banners, and empty/corrupted exports that static checks & landing-page screenshots miss.
 *
 * Each journey entry supports:
 *  - `name`: human-readable journey label (e.g. 'rig-push', 'sprite-export-dialog', 'shader-editor-preview')
 *  - `panelRgba`, `width`, `height`: opened panel/preview capture (verified non-blank)
 *  - `beforeRgba`, `afterRgba`, `width`, `height`: pre/post interactive action captures (verified pixels actually changed)
 *  - `consoleErrors`, `pageErrors`, `uiErrors`, `webgpuErrors`, `uiStatusText`: uncaught & swallowed error detection
 *  - `exportedPayloads`: array of `{ name, kind, bytes, minBytes? }` verified non-empty, structurally valid, and non-blank
 *  - `requireDistinctPayloads`: when true, verifies >= 2 exported payloads are not byte-identical copies
 */
export function evaluateBehavioralJourneys(journeys, thresholds = DEFAULT_BEHAVIORAL_THRESHOLDS) {
  const t = { ...DEFAULT_BEHAVIORAL_THRESHOLDS, ...thresholds };
  const list = Array.isArray(journeys) ? journeys : [];
  if (list.length === 0) {
    return {
      pass: false,
      summary: { total: 0, passed: 0, failed: 0, errorCount: 0 },
      results: [],
      failures: [{ journey: '<none>', check: 'nonEmptyJourneys', reason: 'No behavioral UI journeys supplied' }],
    };
  }

  const results = [];
  const failures = [];
  let totalErrors = 0;

  for (const j of list) {
    const name = String(j?.name ?? `journey_${results.length + 1}`);
    const w = Number(j?.width ?? 0);
    const h = Number(j?.height ?? 0);
    const checks = {};
    const details = {};

    // 1. Non-blank panel / preview verification
    const panelRgba = j?.panelRgba ?? (j?.afterRgba && !j?.beforeRgba ? j.afterRgba : null);
    if (panelRgba !== null) {
      const minAlpha = j?.expectedMinNonBlankFraction ?? t.minVisibleAlphaFraction;
      const stats = analyzePixelRegion(panelRgba, w, h);
      const ok = stats.valid
        && stats.visibleAlphaFraction >= minAlpha
        && (stats.rgbStdDev >= t.minRgbStdDev || stats.uniqueColorBuckets >= t.minUniqueColors);
      checks.panelNonBlank = ok;
      details.panel = stats;
      if (!ok) {
        failures.push({
          journey: name,
          check: 'panelNonBlank',
          reason: `Panel/preview appears blank (visibleAlpha=${stats.visibleAlphaFraction}, rgbStdDev=${stats.rgbStdDev}, uniqueColors=${stats.uniqueColorBuckets})`,
        });
      }
    }

    // 2. Interactive action pixel-change verification (catches fake no-op buttons / dead controls!)
    if (j?.beforeRgba != null || j?.afterRgba != null) {
      if (j?.beforeRgba != null && j?.afterRgba != null) {
        const minChanged = j?.expectedMinChangedFraction ?? t.minChangedFraction;
        const delta = comparePixelChange(j.beforeRgba, j.afterRgba, w, h, t.pixelChangeDeltaMin);
        const afterStats = analyzePixelRegion(j.afterRgba, w, h);
        const afterNonBlank = afterStats.valid
          && afterStats.visibleAlphaFraction >= (j?.expectedMinNonBlankFraction ?? t.minVisibleAlphaFraction)
          && (afterStats.rgbStdDev >= t.minRgbStdDev || afterStats.uniqueColorBuckets >= t.minUniqueColors);
        const changedOk = delta.valid && delta.changedFraction >= minChanged && delta.meanAbsDelta >= t.minMeanAbsDelta;
        checks.afterNonBlank = afterNonBlank;
        checks.actionChangedPixels = changedOk;
        details.interaction = { ...delta, afterStats };
        if (!afterNonBlank) {
          failures.push({
            journey: name,
            check: 'afterNonBlank',
            reason: `Post-action frame is blank (visibleAlpha=${afterStats.visibleAlphaFraction}, rgbStdDev=${afterStats.rgbStdDev})`,
          });
        }
        if (!changedOk) {
          failures.push({
            journey: name,
            check: 'actionChangedPixels',
            reason: `Interactive action produced no measurable pixel change (changedFraction=${delta.changedFraction} < ${minChanged}, meanAbsDelta=${delta.meanAbsDelta})`,
          });
        }
      }
    }

    // 3. Zero uncaught & swallowed console / page / WebGPU / UI errors
    const errs = [];
    for (const e of j?.consoleErrors ?? []) if (e) errs.push({ source: 'console', text: String(e) });
    for (const e of j?.pageErrors ?? []) if (e) errs.push({ source: 'page', text: String(e) });
    for (const e of j?.webgpuErrors ?? []) if (e) errs.push({ source: 'webgpu', text: String(e) });
    for (const e of j?.uiErrors ?? []) if (e) errs.push({ source: 'ui-swallowed', text: String(e) });
    if (j?.uiStatusText && SWALLOWED_UI_ERROR_RE.test(String(j.uiStatusText))) {
      errs.push({ source: 'ui-banner', text: String(j.uiStatusText).slice(0, 200) });
    }
    totalErrors += errs.length;
    checks.zeroErrors = errs.length === 0;
    details.errors = errs;
    if (errs.length > 0) {
      failures.push({
        journey: name,
        check: 'zeroErrors',
        reason: `${errs.length} error(s): ${errs.slice(0, 3).map((e) => `[${e.source}] ${e.text}`).join(' | ')}`,
      });
    }

    // 4. Exported payload integrity (non-empty, valid magic header, non-blank PNGs, optional distinctness)
    if (Array.isArray(j?.exportedPayloads) && j.exportedPayloads.length > 0) {
      const payloadReports = j.exportedPayloads.map((p) => validateExportPayload(p, t));
      let allPayloadsOk = payloadReports.every((r) => r.ok);
      if (allPayloadsOk && j.requireDistinctPayloads && j.exportedPayloads.length >= 2) {
        const first = j.exportedPayloads[0]?.bytes ?? j.exportedPayloads[0]?.data;
        const allIdentical = j.exportedPayloads.slice(1).every((p) => {
          const b = p?.bytes ?? p?.data;
          if (!first || !b || first.length !== b.length) return false;
          for (let k = 0; k < first.length; k++) if (first[k] !== b[k]) return false;
          return true;
        });
        if (allIdentical) {
          allPayloadsOk = false;
          failures.push({
            journey: name,
            check: 'distinctPayloads',
            reason: `All ${j.exportedPayloads.length} exported payloads are byte-identical (expected distinct frames/outputs)`,
          });
        }
      }
      checks.exportsValid = allPayloadsOk;
      details.exports = payloadReports;
      for (const r of payloadReports) {
        if (!r.ok) {
          failures.push({ journey: name, check: 'exportsValid', reason: `${r.name}: ${r.reason}` });
        }
      }
    }

    const journeyPass = Object.keys(checks).length > 0 && Object.values(checks).every(Boolean);
    results.push({ name, pass: journeyPass, checks, details });
  }

  const passed = results.filter((r) => r.pass).length;
  return {
    pass: failures.length === 0 && passed === results.length,
    summary: {
      total: results.length,
      passed,
      failed: results.length - passed,
      errorCount: totalErrors,
    },
    results,
    failures,
  };
}

/**
 * Evaluate Gate 4 GPU resource leak check across resize + 5x rebuild/dispose cycles.
 */
export function evaluateLeakCheck(beforeRes, afterRes, maxGrowthPct = DEFAULT_STRUCTURAL_THRESHOLDS.leakGrowthPctMax) {
  const beforeBytes = (beforeRes?.liveBufferBytes ?? 0) + (beforeRes?.liveTextureBytes ?? 0);
  const afterBytes = (afterRes?.liveBufferBytes ?? 0) + (afterRes?.liveTextureBytes ?? 0);
  const deltaBytes = afterBytes - beforeBytes;
  const growthPct = beforeBytes > 0 ? (deltaBytes / beforeBytes) * 100 : (deltaBytes > 0 ? 100 : 0);
  return {
    pass: deltaBytes <= 0 || growthPct <= maxGrowthPct,
    beforeMiB: +(beforeBytes / 1048576).toFixed(3),
    afterMiB: +(afterBytes / 1048576).toFixed(3),
    deltaBytes,
    growthPct: +growthPct.toFixed(2),
  };
}

/** Compute median / p95 / p99 / mean summary statistics for Gate 5 ABBA timings. */
export function computePerfStats(samples) {
  const clean = (samples ?? []).filter((v) => Number.isFinite(v) && v >= 0).sort((a, b) => a - b);
  if (clean.length === 0) return { count: 0, median: null, p95: null, p99: null, mean: null };
  const pct = (p) => clean[Math.min(clean.length - 1, Math.floor((clean.length - 1) * p))];
  const mean = clean.reduce((s, v) => s + v, 0) / clean.length;
  return {
    count: clean.length,
    median: +pct(0.50).toFixed(3),
    p95: +pct(0.95).toFixed(3),
    p99: +pct(0.99).toFixed(3),
    mean: +mean.toFixed(3),
  };
}

/** Aggregate ABBA `[Ref_A1, Cand_B1, Cand_B2, Ref_A2]` runs into an honest Gate 5 receipt. */
export function aggregateAbbaReceipt(runs) {
  const refRuns = [];
  const candRuns = [];
  const refGpu = [], candGpu = [], refCpu = [], candCpu = [];
  const refBoot = [], candBoot = [], refGap = [], candGap = [];
  const refErrors = [], candErrors = [];
  let refLast = null, candLast = null;

  for (const r of runs) {
    const singleSamples = r.singleFrameMsSamples ?? r.gpuMs ?? [];
    const cpuSamples = r.cpuSubmitMsSamples ?? r.cpuMs ?? [];
    if (r.role === 'reference') {
      refRuns.push(r);
      refGpu.push(...singleSamples);
      refCpu.push(...cpuSamples);
      if (Number.isFinite(r.coldBootMs)) refBoot.push(r.coldBootMs);
      if (Number.isFinite(r.maxStartupGapMs)) refGap.push(r.maxStartupGapMs);
      if (Array.isArray(r.errors)) refErrors.push(...r.errors);
      refLast = r;
    } else {
      candRuns.push(r);
      candGpu.push(...singleSamples);
      candCpu.push(...cpuSamples);
      if (Number.isFinite(r.coldBootMs)) candBoot.push(r.coldBootMs);
      if (Number.isFinite(r.maxStartupGapMs)) candGap.push(r.maxStartupGapMs);
      if (Array.isArray(r.errors)) candErrors.push(...r.errors);
      candLast = r;
    }
  }

  const refGpuStats = computePerfStats(refGpu);
  const candGpuStats = computePerfStats(candGpu);
  const refCpuStats = computePerfStats(refCpu);
  const candCpuStats = computePerfStats(candCpu);
  const honest = evaluateHonestPerformance(refRuns, candRuns);
  const refErrSummary = classifyAuditErrors(refErrors);
  const candErrSummary = classifyAuditErrors(candErrors);

  // Never compute speedup from rAF intervals; prefer symmetric 48-frame GPU batch when present.
  const batchRatioGT = honest.comparison.gtBatchRatio;
  const batchSpeedup = honest.comparison.batchSpeedup;

  return {
    pass: candErrSummary.zeroErrors,
    methodology: 'honest-gpu-fenced-v2',
    schedule: runs.map((r) => r.label),
    zeroErrors: candErrSummary.zeroErrors,
    candidateErrorSummary: candErrSummary,
    referenceErrorSummary: refErrSummary,
    honest,
    reference: {
      batchMsPerFrame: honest.reference.batchMsPerFrame,
      batchMsPerPass: honest.reference.batchMsPerPass,
      singleFrameMs: honest.reference.singleFrameMs,
      cpuSubmitMs: honest.reference.cpuSubmitMs,
      pacedRaf: honest.reference.pacedRaf,
      gpuMs: refGpuStats,
      cpuMs: refCpuStats,
      coldBootMs: computePerfStats(refBoot).median,
      maxStartupGapMs: computePerfStats(refGap).median,
      drawCalls: refLast?.drawCalls ?? null,
      triangles: refLast?.triangles ?? null,
      jsHeapMiB: refLast?.jsHeapMiB ?? null,
      vramMiB: refLast?.vramMiB ?? null,
    },
    candidate: {
      batchMsPerFrame: honest.candidate.batchMsPerFrame,
      batchMsPerPass: honest.candidate.batchMsPerPass,
      singleFrameMs: honest.candidate.singleFrameMs,
      cpuSubmitMs: honest.candidate.cpuSubmitMs,
      pacedRaf: honest.candidate.pacedRaf,
      gpuMs: candGpuStats,
      cpuMs: candCpuStats,
      coldBootMs: computePerfStats(candBoot).median,
      maxStartupGapMs: computePerfStats(candGap).median,
      drawCalls: candLast?.drawCalls ?? null,
      triangles: candLast?.triangles ?? null,
      jsHeapMiB: candLast?.jsHeapMiB ?? null,
      vramMiB: candLast?.vramMiB ?? null,
    },
    speedup: {
      batchRatioGT,
      batchSpeedup,
      gpuMedianRatio: (refGpuStats.median && candGpuStats.median) ? +(refGpuStats.median / candGpuStats.median).toFixed(2) : null,
      cpuMedianRatio: (refCpuStats.median && candCpuStats.median) ? +(refCpuStats.median / candCpuStats.median).toFixed(2) : null,
    },
  };
}

// ============================================================================
// 4. CDP Browser Controller (Scoped Strictly Behind Gelatin GPU Mutex)
// ============================================================================

async function openVerifySession({
  width = 1280,
  height = 720,
  dpr = 1,
  cpu = false,
  uncapped = false,
  developerFeatures = true,
  initScripts = [],
  lockLabel = 'gelatin-verify-convert',
} = {}) {
  const { acquireGpuLock, sleep } = await loadChromeHelper();
  const lock = !cpu ? await acquireGpuLock({ label: lockLabel }) : null;
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-verify-'));
  let proc = null;
  let ws = null;
  let closed = false;

  const cpuArgs = [
    '--use-webgpu-adapter=swiftshader', '--use-gl=angle', '--enable-unsafe-swiftshader',
    `--use-angle=${process.platform === 'win32' ? 'd3d11-warp' : 'swiftshader'}`,
    ...(process.platform === 'linux' ? ['--enable-features=Vulkan', '--use-vulkan=swiftshader'] : []),
  ];

  const args = [
    '--headless=new', '--enable-unsafe-webgpu',
    ...(cpu ? cpuArgs : []),
    ...(uncapped ? ['--disable-gpu-vsync', '--disable-frame-rate-limit'] : []),
    ...(developerFeatures ? ['--enable-webgpu-developer-features'] : []),
    ...(process.platform === 'linux' ? ['--no-sandbox'] : []),
    `--window-size=${width},${height}`, '--remote-debugging-port=0', `--user-data-dir=${userDir}`,
    '--no-first-run', '--no-default-browser-check',
    'about:blank',
  ];

  let id = 0, sessionId = null;
  const pending = new Map();
  const consoleLogs = [];
  const pageErrors = [];

  const send = (method, params = {}, session = sessionId) => new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params, ...(session ? { sessionId: session } : {}) }));
  });
  const failAll = (why) => { for (const p of pending.values()) p.reject(new Error(why)); pending.clear(); };

  const close = async () => {
    if (closed) return;
    closed = true;
    try {
      if (ws?.readyState === WebSocket.OPEN) {
        await Promise.race([send('Browser.close', {}, null).catch(() => {}), sleep(2000)]);
      }
      ws?.close();
      try { proc?.kill(); } catch {}
      await sleep(250);
      try { fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); } catch {}
    } finally {
      lock?.release();
    }
  };

  try {
    proc = spawn(findChromeBinary(), args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr = (stderr + c).slice(-1200); });

    let wsUrl = null;
    for (const deadline = Date.now() + 30000; !wsUrl;) {
      let raw = '';
      try { raw = fs.readFileSync(path.join(userDir, 'DevToolsActivePort'), 'utf8'); } catch {}
      const m = /^(\d+)\r?\n(\/devtools\/browser\/[\w-]+)\s*$/.exec(raw);
      if (m) wsUrl = `ws://127.0.0.1:${m[1]}${m[2]}`;
      else if (Date.now() > deadline || proc.exitCode !== null) throw new Error(`Chrome failed to start: ${stderr}`);
      else await sleep(50);
    }

    ws = new WebSocket(wsUrl);
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = () => reject(new Error('CDP WebSocket connection refused')); });
    ws.onclose = () => failAll('Chrome closed');
    ws.onmessage = ({ data }) => {
      const m = JSON.parse(data);
      if (m.id) {
        const p = pending.get(m.id);
        pending.delete(m.id);
        if (m.error) p?.reject(new Error(m.error.message));
        else p?.resolve(m.result);
        return;
      }
      const p = m.params;
      if (m.method === 'Runtime.consoleAPICalled') {
        const text = (p.args ?? []).map((a) => a.value ?? a.description ?? '').join(' ');
        if (['error', 'warning', 'assert'].includes(p.type)) consoleLogs.push({ type: p.type, text });
        if (p.type === 'error' || p.type === 'assert') pageErrors.push({ type: `console.${p.type}`, text });
      } else if (m.method === 'Runtime.exceptionThrown') {
        const text = p.exceptionDetails?.exception?.description ?? p.exceptionDetails?.text ?? 'exception';
        pageErrors.push({ type: 'exception', text });
      } else if (m.method === 'Log.entryAdded' && p.entry?.level === 'error' && !/GL Driver Message \(OpenGL, Performance/.test(p.entry.text)) {
        pageErrors.push({ type: 'browser-log', text: `${p.entry.text} ${p.entry.url ?? ''}`.trim() });
      } else if (m.method === 'Inspector.targetCrashed') {
        failAll('Target crashed');
      }
    };

    const { targetId } = await send('Target.createTarget', { url: 'about:blank' }, null);
    ({ sessionId } = await send('Target.attachToTarget', { targetId, flatten: true }, null));
    for (const domain of ['Runtime', 'Log', 'Page', 'Inspector']) await send(`${domain}.enable`);
    await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: dpr, mobile: false });
    for (const source of initScripts) {
      await send('Page.addScriptToEvaluateOnNewDocument', { source });
    }
  } catch (err) {
    await close();
    throw err;
  }

  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) {
      throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text ?? 'Runtime.evaluate error');
    }
    return r.result?.value;
  };

  return {
    send,
    evaluate,
    close,
    consoleLogs,
    pageErrors,
    async goto(url, readyExpr = 'document.readyState === "complete" && !!document.querySelector("canvas")', timeoutMs = 60000) {
      const { errorText } = await send('Page.navigate', { url });
      if (errorText) throw new Error(`Navigation failed (${url}): ${errorText}`);
      for (const deadline = Date.now() + timeoutMs; !(await evaluate(`location.href !== 'about:blank' && Boolean(${readyExpr})`).catch(() => false));) {
        if (Date.now() > deadline) {
          throw new Error(`Timed out waiting for readyExpr on ${url}. Errors: ${pageErrors.map((e) => e.text).join(' | ').slice(0, 1200)}`);
        }
        await sleep(50);
      }
    },
    async screenshotBuffer() {
      const { data } = await send('Page.captureScreenshot', { format: 'png' });
      return Buffer.from(data, 'base64');
    },
    async setViewport(w, h, scale = dpr) {
      await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: scale, mobile: false });
    },
    async dispatchOrbitDrag(cx, cy, steps = 12, dxPerStep = 18, dyPerStep = -6, stepFrameFn = null) {
      await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: cx, y: cy, button: 'none', buttons: 0 });
      await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: 'left', buttons: 1, clickCount: 1 });
      let x = cx, y = cy;
      for (let i = 0; i < steps; i++) {
        x += dxPerStep; y += dyPerStep;
        await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'left', buttons: 1 });
        if (stepFrameFn) await stepFrameFn();
      }
      await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', buttons: 0, clickCount: 1 });
    },
    async dispatchWheel(cx, cy, deltaY = -240) {
      await send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: cx, y: cy, deltaX: 0, deltaY });
    },
    async dispatchKeyTap(code, key = null) {
      const k = key ?? (code.startsWith('Key') ? code.slice(3).toLowerCase() : code);
      await send('Input.dispatchKeyEvent', { type: 'keyDown', code, key: k });
      await send('Input.dispatchKeyEvent', { type: 'keyUp', code, key: k });
    },
  };
}

// ============================================================================
// 5. Full 5-Gate Orchestrator (`verifyConvertedRepo`)
// ============================================================================

const INSPECT_EXPR = `(() => {
  const tel = globalThis.__GELATIN_BRIDGE_TELEMETRY__ || globalThis.__THREE_VERIFY_HOOK__ || null;
  const nativeViewer = globalThis.__GELATIN_VIEWER__ || null;
  const nativeTel = globalThis.__GELATIN_NATIVE_TELEMETRY__ || (typeof nativeViewer?.getTelemetry === 'function' ? nativeViewer.getTelemetry() : null) || null;
  const nativeInspect = typeof nativeViewer?.inspect === 'function' ? nativeViewer.inspect() : null;
  const prov = globalThis.__GELATIN_VERIFY_PROVENANCE__ || null;
  const canvases = [...document.querySelectorAll('canvas')];
  const canvas = canvases.reduce((best, c) => {
    const r = c.getBoundingClientRect ? c.getBoundingClientRect() : null;
    const a = r ? (r.width * r.height) : ((c.width || 0) * (c.height || 0));
    const br = best?.getBoundingClientRect ? best.getBoundingClientRect() : null;
    const ba = best ? (br ? (br.width * br.height) : ((best.width || 0) * (best.height || 0))) : -1;
    return a > ba ? c : best;
  }, null);
  const boot = globalThis.__gelatinGetBootMetrics ? globalThis.__gelatinGetBootMetrics() : null;
  const struct = typeof tel?.getStructuralSnapshot === 'function'
    ? tel.getStructuralSnapshot()
    : (tel?.structural || null);
  const raycast5x5 = typeof tel?.raycastGrid5x5 === 'function' ? tel.raycastGrid5x5() : null;
  return {
    telemetry: tel ? {
      activeBackend: tel.activeBackend ?? null,
      syncBakeCompanionActive: Boolean(tel.syncBakeCompanionActive),
      drawCalls: tel.drawCalls ?? null,
      triangles: tel.triangles ?? struct?.drawnTriangles ?? null,
      totalDrawCalls: tel.totalDrawCalls ?? null,
    } : null,
    nativeTelemetry: nativeTel ? {
      ...nativeTel,
      backend: nativeTel.backend ?? nativeViewer?.backend ?? null,
      loadErrors: nativeTel.loadErrors ?? nativeInspect?.loadErrors ?? [],
    } : (nativeViewer ? {
      backend: nativeViewer.backend ?? null,
      deviceLost: Boolean(nativeViewer.deviceLost),
      loadErrors: nativeInspect?.loadErrors ?? [],
    } : null),
    structural: struct,
    raycast5x5,
    boot,
    canvas: canvas ? { width: canvas.width, height: canvas.height, clientWidth: canvas.clientWidth, clientHeight: canvas.clientHeight } : null,
    jsHeapMiB: performance?.memory ? +(performance.memory.usedJSHeapSize / 1048576).toFixed(2) : null,
    provenance: prov ? {
      role: prov.role,
      contexts: prov.contexts,
      errors: prov.errors,
      webgpuUncapturedErrors: prov.webgpuUncapturedErrors,
      gpuResources: prov.gpuResources,
      leakedStockThreeUrls: prov.detectStockThreeLeaks(),
      nativeRuntimePurity: typeof prov.detectNativeRuntimePurity === 'function' ? prov.detectNativeRuntimePurity() : null,
    } : null,
  };
})()`;

async function captureCheckpointSession(url, role, opts) {
  const {
    width, height, cpu, readyExpr, timeoutMs, seed, dtMs,
    checkpointFrames, taaFrames, hotkeys, skipGate4,
  } = opts;
  const session = await openVerifySession({
    width, height, cpu, uncapped: false, developerFeatures: true,
    lockLabel: `verify-${role}`,
    initScripts: [
      buildGate1ProvenanceScript({ role }),
      buildGate2LockstepScript({ seed, defaultDtMs: dtMs, freezeFromStart: true }),
    ],
  });

  try {
    await session.goto(url, readyExpr, timeoutMs);
    // Let fonts / pending async textures settle for 200ms then freeze clock cleanly
    await session.evaluate(`(async () => {
      if (document.fonts && document.fonts.ready) await document.fonts.ready;
      if (globalThis.__GELATIN_BRIDGE_READY__) { try { await globalThis.__GELATIN_BRIDGE_READY__; } catch {} }
      const devs = globalThis.__GELATIN_VERIFY_PROVENANCE__?.gpuDevices ?? [];
      for (const d of devs) { try { await d.queue?.onSubmittedWorkDone?.(); } catch {} }
    })()`);
    await session.evaluate(`window.__gelatinFreezeClock(0)`);

    const checkpoints = [];
    let currentFrame = 0;
    for (const cp of checkpointFrames) {
      const deltaFrames = Math.max(0, cp.frame - currentFrame);
      if (deltaFrames > 0) {
        await session.evaluate(`window.__gelatinStepFrames(${deltaFrames}, ${dtMs})`);
        currentFrame = cp.frame;
      }
      if (cp.hotkey) {
        await session.dispatchKeyTap(cp.hotkey);
      }
      // 8-frame Halton TAA convergence burst
      if (taaFrames > 0) {
        await session.evaluate(`window.__gelatinStepFrames(${taaFrames}, ${dtMs})`);
      }
      await session.evaluate(`window.__gelatinHideOverlays(true)`);
      const png = await session.screenshotBuffer();
      await session.evaluate(`window.__gelatinHideOverlays(false)`);
      const snap = await session.evaluate(INSPECT_EXPR);
      checkpoints.push({ label: cp.label, frame: cp.frame, png, snap });
    }

    let gate4 = null;
    if (!skipGate4) {
      const cx = Math.round(width * 0.5), cy = Math.round(height * 0.5);
      // 4a. 12-step orbit drag
      await session.dispatchOrbitDrag(cx, cy, 12, 18, -6, async () => {
        await session.evaluate(`window.__gelatinStepFrames(1, ${dtMs})`);
      });
      await session.evaluate(`window.__gelatinStepFrames(${taaFrames}, ${dtMs})`);
      await session.evaluate(`window.__gelatinHideOverlays(true)`);
      const postOrbitPng = await session.screenshotBuffer();
      await session.evaluate(`window.__gelatinHideOverlays(false)`);
      const postOrbitSnap = await session.evaluate(INSPECT_EXPR);

      // 4b. Wheel zoom + keyboard hotkeys
      await session.dispatchWheel(cx, cy, -240);
      await session.evaluate(`window.__gelatinStepFrames(4, ${dtMs})`);
      for (const hk of hotkeys) {
        await session.dispatchKeyTap(hk);
        await session.evaluate(`window.__gelatinStepFrames(4, ${dtMs})`);
      }
      await session.evaluate(`window.__gelatinHideOverlays(true)`);
      const postInputPng = await session.screenshotBuffer();
      await session.evaluate(`window.__gelatinHideOverlays(false)`);
      const postInputSnap = await session.evaluate(INSPECT_EXPR);

      // 4c. 5x5 Raycaster snapshot
      const raycast5x5 = postInputSnap.raycast5x5;

      // 4d. Resize (1280x720 -> 1600x1000 -> 1280x720) + 5x rebuild/dispose leak check
      const resBefore = postInputSnap.provenance?.gpuResources ?? null;
      await session.setViewport(1600, 1000);
      await session.evaluate(`window.__gelatinStepFrames(4, ${dtMs})`);
      const midCanvas = await session.evaluate(`(() => {
        const c = [...document.querySelectorAll('canvas')].reduce((best, x) => {
          const a = (x.width || 0) * (x.height || 0);
          const ba = best ? (best.width || 0) * (best.height || 0) : -1;
          return a > ba ? x : best;
        }, null);
        return c ? { w: c.width, h: c.height } : null;
      })()`);
      await session.setViewport(width, height);
      await session.evaluate(`window.__gelatinStepFrames(4, ${dtMs})`);
      await session.evaluate(`(async () => {
        if (typeof window.__gelatinRebuildCycle === 'function') {
          for (let i = 0; i < 5; i++) {
            await window.__gelatinRebuildCycle(i);
            await window.__gelatinStepFrames(2, ${dtMs});
          }
        }
      })()`);
      const resAfterSnap = await session.evaluate(INSPECT_EXPR);

      gate4 = {
        postOrbitPng,
        postOrbitSnap,
        postInputPng,
        postInputSnap,
        raycast5x5,
        resizeCheck: { midCanvas, finalCanvas: resAfterSnap.canvas },
        gpuResourcesBefore: resBefore,
        gpuResourcesAfter: resAfterSnap.provenance?.gpuResources ?? null,
      };
    }

    const finalSnap = await session.evaluate(INSPECT_EXPR);
    return {
      role,
      checkpoints,
      gate4,
      finalSnap,
      pageErrors: [...session.pageErrors, ...(finalSnap.provenance?.errors ?? [])],
    };
  } finally {
    await session.close();
  }
}

async function runAbbaSinglePass(url, role, label, {
  width, height, cpu, readyExpr, timeoutMs, seed,
  warmupFrames = 24, batchFrames = 48, singleFrames = 48, pacedFrames = 120,
}) {
  const session = await openVerifySession({
    width, height, cpu, uncapped: false, developerFeatures: true,
    lockLabel: `verify-abba-${label}`,
    initScripts: [
      buildGate1ProvenanceScript({ role }),
      buildGate2LockstepScript({ seed }),
    ],
  });
  try {
    await session.goto(url, readyExpr, timeoutMs);
    const result = await session.evaluate(`(async () => {
      if (globalThis.__GELATIN_BRIDGE_READY__) { try { await globalThis.__GELATIN_BRIDGE_READY__; } catch {} }
      const boot = globalThis.__gelatinGetBootMetrics();
      const tel = globalThis.__GELATIN_BRIDGE_TELEMETRY__ || globalThis.__THREE_VERIFY_HOOK__ || null;
      if (tel && Array.isArray(tel.gpuFrameTimesMs)) tel.gpuFrameTimesMs.length = 0;

      const timing = await globalThis.__gelatinMeasureHonestTiming({
        warmupFrames: ${warmupFrames},
        pacedFrames: ${pacedFrames},
        batchFrames: ${batchFrames},
        singleFrames: ${singleFrames},
        dtMs: 1000 / 60,
      });

      const hwGpu = (tel && Array.isArray(tel.gpuFrameTimesMs) && tel.gpuFrameTimesMs.length > 0)
        ? tel.gpuFrameTimesMs.slice(-${singleFrames})
        : null;
      const prov = globalThis.__GELATIN_VERIFY_PROVENANCE__;
      const vramBytes = (prov?.gpuResources?.liveBufferBytes ?? 0) + (prov?.gpuResources?.liveTextureBytes ?? 0);
      return {
        coldBootMs: boot.coldBootMs,
        startupMs: boot.coldBootMs,
        maxStartupGapMs: boot.maxStartupGapMs,
        batchMsPerFrame: timing.batchMsPerFrame,
        batchCpuMsPerFrame: timing.batchCpuMsPerFrame,
        singleFrameMsSamples: timing.singleFrameMsSamples,
        cpuSubmitMsSamples: timing.cpuSubmitMsSamples,
        pacedRaf: timing.pacedRaf,
        // Keep legacy fields strictly symmetric (wall-clock GPU-fenced singleFrame & CPU submit — never mixed with rAF waits or one-sided HW timestamps!)
        cpuMs: timing.cpuSubmitMsSamples,
        gpuMs: timing.singleFrameMsSamples,
        hardwareTimestampsMs: hwGpu,
        hardwareTimestampsUsed: Boolean(hwGpu?.length),
        drawCalls: tel?.totalDrawCalls ?? null,
        triangles: tel?.triangles ?? null,
        jsHeapMiB: performance?.memory ? +(performance.memory.usedJSHeapSize / 1048576).toFixed(2) : null,
        vramMiB: +(vramBytes / 1048576).toFixed(2),
        provErrors: prov?.errors ?? [],
      };
    })()`);
    const mergedErrors = [...session.pageErrors, ...(result.provErrors ?? [])];
    const { provErrors: _ignored, ...rest } = result;
    return { role, label, ...rest, errors: mergedErrors };
  } finally {
    await session.close();
  }
}

/**
 * Execute the Conversion Verification Suite against Reference (Three.js) vs Candidate (Gelatin).
 *  - `verifyMode: 'drop-in'` (default): 5-Gate runtime-bridge verification (100% backward-compatible).
 *  - `verifyMode: 'migrate'`: 7-Gate native verification adding Gate 0 (Native Purity & Anti-Mini-Shim),
 *    Gate B (Native Pipeline Telemetry & Pass Budgets), Dual-Oracle Gate 3 (`native-cinema` | `parity-1to1`),
 *    and Gate 5 Bundle/Maintainability checks.
 */
export async function verifyConvertedRepo({
  refUrl,
  candUrl,
  outDir = path.resolve(process.cwd(), 'verify-convert-out'),
  verifyMode = 'drop-in', // 'drop-in' | 'migrate'
  mode = 'parity-1to1',   // 'parity-1to1' | 'cinema' | 'native-cinema'
  oracle = null,          // 'parity-1to1' | 'native-cinema' (defaults cleanly from mode/verifyMode)
  candRepoDir = null,
  refDistDir = null,
  gateBBudgets = {},
  width = 1280,
  height = 720,
  cpu = false,
  seed = 0x5EED4040,
  dtMs = 1000 / 60,
  taaFrames = 8,
  readyExpr = 'document.readyState === "complete" && !!document.querySelector("canvas")',
  timeoutMs = 60000,
  checkpoints = [
    { label: 't0s', frame: 0 },
    { label: 't1s', frame: 60 },
    { label: 't3s', frame: 180 },
  ],
  hotkeys = ['KeyW', 'KeyD'],
  abbaWarmupFrames = 24,
  abbaMeasureFrames = 48,
  abbaBatchFrames = 48,
  abbaPacedFrames = 120,
  skipGate4 = false,
  skipGate5 = false,
  allowPartial = false,
  thresholds = null,
} = {}) {
  if (!refUrl || !candUrl) throw new Error('Both refUrl and candUrl are required.');
  fs.mkdirSync(outDir, { recursive: true });

  const resolvedOracle = oracle ?? (mode === 'native-cinema' ? 'native-cinema' : 'parity-1to1');
  const effectiveThresholds = resolvedOracle === 'native-cinema'
    ? { oracle: 'native-cinema', ...DEFAULT_NATIVE_CINEMA_THRESHOLDS, ...(thresholds ?? {}) }
    : (mode === 'cinema'
        ? { ...DEFAULT_GATE3_THRESHOLDS, ...(thresholds ?? {}), msSsimMin: 0.70, medianDeltaEMax: 99, tileP5SsimMin: 0.60, tileMinSsimMin: 0.30, edgeIoUMin: 0.90 }
        : { ...DEFAULT_GATE3_THRESHOLDS, ...(thresholds ?? {}) });

  const staticPurity = (verifyMode === 'migrate' && candRepoDir)
    ? await lintNativePurity(candRepoDir)
    : null;

  const captureOpts = {
    width, height, cpu, readyExpr, timeoutMs, seed, dtMs,
    checkpointFrames: checkpoints, taaFrames, hotkeys, skipGate4,
  };

  // Run sequentially behind the GPU mutex (never two Chrome instances at once!)
  const refRun = await captureCheckpointSession(refUrl, 'reference', captureOpts);
  const candRun = await captureCheckpointSession(candUrl, 'candidate', captureOpts);

  // Gate 0 (migrate mode): Native Purity & Anti-Mini-Shim
  const gate0 = verifyMode === 'migrate'
    ? evaluateGate0NativePurity({
        staticPurity,
        runtimePurity: candRun.finalSnap.provenance?.nativeRuntimePurity ?? null,
      })
    : null;

  // Gate 1: Provenance & Anti-Fallback
  const gate1 = verifyMode === 'migrate'
    ? evaluateGate1Provenance(
        candRun.finalSnap.provenance,
        candRun.finalSnap.nativeTelemetry
          ? { activeBackend: candRun.finalSnap.nativeTelemetry.backend === 'webgpu' ? 'gelatin-webgpu' : candRun.finalSnap.nativeTelemetry.backend }
          : candRun.finalSnap.telemetry,
      )
    : evaluateGate1Provenance(candRun.finalSnap.provenance, candRun.finalSnap.telemetry);

  // Gate B (migrate mode): Native Pipeline Telemetry & Pass/Draw Budgets
  const gateB = verifyMode === 'migrate'
    ? evaluateGateBNativeTelemetry(
        candRun.finalSnap.nativeTelemetry ?? candRun.finalSnap.telemetry,
        gateBBudgets,
      )
    : null;

  // Gate 2: Lockstep Determinism & Startup Stalls
  const gate2 = {
    pass: Boolean(refRun.finalSnap.boot?.steppedMode && candRun.finalSnap.boot?.steppedMode),
    seed,
    dtMs: +dtMs.toFixed(4),
    taaFrames,
    reference: refRun.finalSnap.boot,
    candidate: candRun.finalSnap.boot,
  };

  // Gate 3: Multi-Frame Multi-Scale Visual + Structural + Motion Liveness + Zero Errors
  const gate3Frames = [];
  const decodedRefs = [];
  const decodedCands = [];

  for (let i = 0; i < checkpoints.length; i++) {
    const rCp = refRun.checkpoints[i];
    const cCp = candRun.checkpoints[i];
    const rImg = decodePNG(rCp.png);
    const cImg = decodePNG(cCp.png);
    decodedRefs.push(rImg);
    decodedCands.push(cImg);

    const visual = evaluateVisualParity(rImg.rgba, cImg.rgba, rImg.width, rImg.height, effectiveThresholds);
    const structural = evaluateStructuralParity(rCp.snap.structural, cCp.snap.structural);
    const diffPng = renderComparisonPng(rImg.rgba, cImg.rgba, rImg.width, rImg.height, visual);
    const diffFile = path.join(outDir, `diff_${rCp.label}.png`);
    fs.writeFileSync(diffFile, diffPng);

    // Strip large internal _deltaEMap before storing in JSON report
    const { _deltaEMap, ...visualSummary } = visual;
    gate3Frames.push({
      label: rCp.label,
      frame: rCp.frame,
      pass: visual.pass && structural.pass,
      visual: visualSummary,
      structural,
      diffPngPath: diffFile,
    });
  }

  let motionLiveness = { pass: true, skipped: true };
  if (decodedRefs.length >= 2) {
    const last = decodedRefs.length - 1;
    const refMotion = computeMotionDelta(decodedRefs[0].rgba, decodedRefs[last].rgba, decodedRefs[0].width, decodedRefs[0].height);
    const candMotion = computeMotionDelta(decodedCands[0].rgba, decodedCands[last].rgba, decodedCands[0].width, decodedCands[0].height);
    motionLiveness = {
      pass: !refMotion.alive || candMotion.alive,
      skipped: false,
      reference: refMotion,
      candidate: candMotion,
    };
  }

  const candErrSummary = classifyAuditErrors([
    ...candRun.pageErrors,
    ...(candRun.finalSnap.provenance?.webgpuUncapturedErrors ?? []).map((t) => ({ type: 'webgpu-uncaptured', text: t })),
  ]);
  const zeroErrors = candErrSummary.zeroErrors;
  const gate3 = {
    pass: gate3Frames.every((f) => f.pass) && motionLiveness.pass && zeroErrors,
    mode,
    frames: gate3Frames,
    motionLiveness,
    zeroErrors,
    errorSummary: candErrSummary,
    candidateErrors: candErrSummary.errors,
    referenceErrors: refRun.pageErrors,
  };

  // Gate 4: Interactive Behavioral Replay
  let gate4 = { pass: null, skipped: true, reason: skipGate4 ? 'skipped by --skip-gate4' : 'interaction trace absent' };
  if (!skipGate4 && refRun.gate4 && candRun.gate4) {
    const rOrb = decodePNG(refRun.gate4.postOrbitPng);
    const cOrb = decodePNG(candRun.gate4.postOrbitPng);
    const orbitVis = evaluateVisualParity(rOrb.rgba, cOrb.rgba, rOrb.width, rOrb.height, effectiveThresholds);
    const orbitDiffFile = path.join(outDir, 'diff_gate4_orbit.png');
    fs.writeFileSync(orbitDiffFile, renderComparisonPng(rOrb.rgba, cOrb.rgba, rOrb.width, rOrb.height, orbitVis));
    const { _deltaEMap: _d1, ...orbitVisSummary } = orbitVis;

    const rInp = decodePNG(refRun.gate4.postInputPng);
    const cInp = decodePNG(candRun.gate4.postInputPng);
    const inputVis = evaluateVisualParity(rInp.rgba, cInp.rgba, rInp.width, rInp.height, effectiveThresholds);
    const inputDiffFile = path.join(outDir, 'diff_gate4_input.png');
    fs.writeFileSync(inputDiffFile, renderComparisonPng(rInp.rgba, cInp.rgba, rInp.width, rInp.height, inputVis));
    const { _deltaEMap: _d2, ...inputVisSummary } = inputVis;

    const orbitPose = evaluateCameraPoseParity(refRun.gate4.postOrbitSnap?.structural, candRun.gate4.postOrbitSnap?.structural);
    const raycast = evaluateRaycasterParity(refRun.gate4.raycast5x5, candRun.gate4.raycast5x5);
    const leak = evaluateLeakCheck(candRun.gate4.gpuResourcesBefore, candRun.gate4.gpuResourcesAfter);
    const resizeOk = Boolean(
      candRun.gate4.resizeCheck.midCanvas &&
      candRun.gate4.resizeCheck.finalCanvas &&
      candRun.pageErrors.length === 0,
    );

    gate4 = {
      pass: orbitVis.pass && orbitPose.pass && inputVis.pass && raycast.pass && leak.pass && resizeOk,
      skipped: false,
      orbit: { pass: orbitVis.pass && orbitPose.pass, pose: orbitPose, visual: orbitVisSummary, diffPngPath: orbitDiffFile },
      input: { pass: inputVis.pass, visual: inputVisSummary, diffPngPath: inputDiffFile },
      raycast,
      resize: { pass: resizeOk, ...candRun.gate4.resizeCheck },
      leakCheck: leak,
    };
  }

  // Gate 5: ABBA Interleaved Honest GPU-Fenced Timing (48-frame batch + 48 single-frame + 120 paced rAF + CPU submit)
  let gate5 = { pass: null, skipped: true, reason: 'skipped by --skip-gate5' };
  if (!skipGate5) {
    const abbaOpts = {
      width, height, cpu, readyExpr, timeoutMs, seed,
      warmupFrames: abbaWarmupFrames,
      batchFrames: abbaBatchFrames,
      singleFrames: abbaMeasureFrames,
      pacedFrames: abbaPacedFrames,
    };
    const runs = [
      await runAbbaSinglePass(refUrl, 'reference', 'Ref_A1', abbaOpts),
      await runAbbaSinglePass(candUrl, 'candidate', 'Cand_B1', abbaOpts),
      await runAbbaSinglePass(candUrl, 'candidate', 'Cand_B2', abbaOpts),
      await runAbbaSinglePass(refUrl, 'reference', 'Ref_A2', abbaOpts),
    ];
    gate5 = { skipped: false, ...aggregateAbbaReceipt(runs) };
  }

  const refDistStats = refDistDir ? measureDirBrotliBytes(refDistDir) : null;
  const bundleMaintainability = verifyMode === 'migrate'
    ? evaluateGate5BundleMaintainability({
        purityReport: staticPurity,
        refDistStats,
      })
    : null;

  if (bundleMaintainability) {
    gate5 = {
      ...gate5,
      bundleMaintainability,
      pass: gate5.skipped
        ? (bundleMaintainability.pass ? null : false)
        : Boolean(gate5.pass && bundleMaintainability.pass),
    };
  }

  const gatesObj = verifyMode === 'migrate'
    ? { gate0, gate1, gateB, gate2, gate3, gate4, gate5 }
    : { gate1, gate2, gate3, gate4, gate5 };
  const release = evaluateReleaseVerdict(gatesObj, { verifyMode, allowPartial });

  const report = {
    verdict: release.verdict,
    strict: release.strict,
    allowPartial: release.allowPartial,
    skippedGates: release.skippedGates,
    failedGates: release.failedGates,
    exitCode: release.exitCode,
    timestamp: new Date().toISOString(),
    refUrl,
    candUrl,
    verifyMode,
    mode,
    oracle: resolvedOracle,
    gates: gatesObj,
  };
  const reportPath = path.join(outDir, 'verify-convert-report.json');
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), 'utf8');
  return { report, reportPath };
}

/**
 * Evaluate the strict release verdict across verification gates.
 * Release verdict NEVER reports `"PASS"` when required gates (`interaction` / Gate 4 or
 * `timing` / Gate 5) are skipped or absent — it reports `"PARTIAL"` and fails with exit code 1
 * under strict mode (`allowPartial: false`) unless `--allow-partial` is explicitly requested.
 */
export function evaluateReleaseVerdict(gates, { verifyMode = 'drop-in', allowPartial = false } = {}) {
  const strict = !allowPartial;
  const g = gates ?? {};
  const requiredKeys = verifyMode === 'migrate'
    ? ['gate0', 'gate1', 'gateB', 'gate2', 'gate3', 'gate4', 'gate5']
    : ['gate1', 'gate2', 'gate3', 'gate4', 'gate5'];

  const skippedGates = [];
  const failedGates = [];

  const interactionGate = g.gate4 ?? g.interaction;
  const timingGate = g.gate5 ?? g.timing;

  for (const key of requiredKeys) {
    const entry = key === 'gate4' ? interactionGate : key === 'gate5' ? timingGate : g[key];
    const label = key === 'gate4' ? 'interaction' : key === 'gate5' ? 'timing' : key;

    if (!entry) {
      if (key === 'gate4' || key === 'gate5') skippedGates.push(label);
      else failedGates.push(label);
      continue;
    }

    if (entry.skipped === true) {
      skippedGates.push(label);
      // A skipped gate whose executed sub-check explicitly failed (e.g. bundle hygiene) is still a hard FAIL.
      if (entry.pass === false) failedGates.push(label);
    } else if (entry.pass !== true) {
      failedGates.push(label);
    }
  }

  let verdict;
  if (failedGates.length > 0) verdict = 'FAIL';
  else if (skippedGates.length > 0) verdict = 'PARTIAL';
  else verdict = 'PASS';

  const exitCode = verdict === 'PASS' || (verdict === 'PARTIAL' && Boolean(allowPartial)) ? 0 : 1;
  return {
    verdict,
    pass: verdict === 'PASS',
    strict,
    allowPartial: Boolean(allowPartial),
    skippedGates,
    failedGates,
    exitCode,
  };
}

// ============================================================================
// 6. CLI Entrypoint
// ============================================================================

export function parseCliArgs(argv) {
  const opts = {
    refUrl: null, candUrl: null, outDir: path.resolve(process.cwd(), 'verify-convert-out'),
    verifyMode: 'drop-in', mode: 'parity-1to1', oracle: null,
    candRepoDir: null, refDistDir: null, maxPasses: null, maxDrawCalls: null,
    width: 1280, height: 720, cpu: false,
    skipGate4: false, skipGate5: false, allowPartial: false, abbaFrames: 120, hotkeys: ['KeyW', 'KeyD'], help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') opts.help = true;
    else if (a === '--ref-url' && argv[i + 1]) opts.refUrl = argv[++i];
    else if (a === '--cand-url' && argv[i + 1]) opts.candUrl = argv[++i];
    else if (a === '--out' && argv[i + 1]) opts.outDir = path.resolve(argv[++i]);
    else if (a === '--verify-mode' && argv[i + 1]) opts.verifyMode = argv[++i];
    else if (a === '--mode' && argv[i + 1]) opts.mode = argv[++i];
    else if (a === '--oracle' && argv[i + 1]) opts.oracle = argv[++i];
    else if (a === '--cand-repo' && argv[i + 1]) opts.candRepoDir = path.resolve(argv[++i]);
    else if (a === '--ref-dist' && argv[i + 1]) opts.refDistDir = path.resolve(argv[++i]);
    else if (a === '--max-passes' && argv[i + 1]) opts.maxPasses = Number(argv[++i]);
    else if (a === '--max-draw-calls' && argv[i + 1]) opts.maxDrawCalls = Number(argv[++i]);
    else if (a === '--width' && argv[i + 1]) opts.width = Number(argv[++i]);
    else if (a === '--height' && argv[i + 1]) opts.height = Number(argv[++i]);
    else if (a === '--abba-frames' && argv[i + 1]) opts.abbaFrames = Number(argv[++i]);
    else if (a === '--hotkeys' && argv[i + 1]) opts.hotkeys = argv[++i].split(',').filter(Boolean);
    else if (a === '--cpu') opts.cpu = true;
    else if (a === '--skip-gate4') opts.skipGate4 = true;
    else if (a === '--skip-gate5') opts.skipGate5 = true;
    else if (a === '--allow-partial') opts.allowPartial = true;
  }
  return opts;
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help || !opts.refUrl || !opts.candUrl) {
    console.log([
      `Usage: gelatin-verify-convert --ref-url <three-url> --cand-url <gelatin-url> [options]`,
      ``,
      `Options:`,
      `  --out <dir>              Output directory for diff PNGs & JSON report (default: ./verify-convert-out)`,
      `  --verify-mode <mode>     drop-in (default, 5-Gate) | migrate (7-Gate native purity + telemetry)`,
      `  --mode <mode>            parity-1to1 (default) | cinema | native-cinema`,
      `  --oracle <oracle>        parity-1to1 | native-cinema`,
      `  --cand-repo <dir>        Migrated candidate repository directory (for Gate 0 static purity)`,
      `  --ref-dist <dir>         Reference Three.js dist/ directory (for Gate 5 Brotli bundle comparison)`,
      `  --max-passes <n>         Gate B render+compute pass budget (migrate mode)`,
      `  --max-draw-calls <n>     Gate B draw-call batch budget (migrate mode)`,
      `  --width <px>             Viewport width (default: 1280)`,
      `  --height <px>            Viewport height (default: 720)`,
      `  --hotkeys <csv>          Comma-separated KeyboardEvent.code list for Gate 4 (default: KeyW,KeyD)`,
      `  --abba-frames <n>        Measurement frames per ABBA pass (default: 120)`,
      `  --cpu                    Software WebGPU/WebGL mode`,
      `  --skip-gate4             Skip interactive behavioral replay (marks verdict PARTIAL)`,
      `  --skip-gate5             Skip ABBA hardware GPU timing pass (marks verdict PARTIAL)`,
      `  --allow-partial          Exit 0 on PARTIAL verdict when dev runs skip optional gates`,
    ].join('\n'));
    process.exit(opts.help ? 0 : 1);
  }

  const gateBBudgets = {};
  if (Number.isFinite(opts.maxPasses)) gateBBudgets.maxPasses = opts.maxPasses;
  if (Number.isFinite(opts.maxDrawCalls)) gateBBudgets.maxDrawCalls = opts.maxDrawCalls;

  const { report, reportPath } = await verifyConvertedRepo({
    refUrl: opts.refUrl,
    candUrl: opts.candUrl,
    outDir: opts.outDir,
    verifyMode: opts.verifyMode,
    mode: opts.mode,
    oracle: opts.oracle,
    candRepoDir: opts.candRepoDir,
    refDistDir: opts.refDistDir,
    gateBBudgets,
    width: opts.width,
    height: opts.height,
    cpu: opts.cpu,
    hotkeys: opts.hotkeys,
    abbaMeasureFrames: opts.abbaFrames,
    skipGate4: opts.skipGate4,
    skipGate5: opts.skipGate5,
    allowPartial: opts.allowPartial,
  });

  const g = report.gates;
  const gateCountLabel = report.verifyMode === 'migrate' ? '7-Gate Native' : '5-Gate Conversion';
  console.log(`\n=== Gelatin ${gateCountLabel} Verification: ${report.verdict} (strict=${report.strict}${report.skippedGates.length ? `, skipped=${report.skippedGates.join(',')}` : ''}) ===`);
  if (g.gate0) console.log(`  Gate 0 (Native Purity): ${g.gate0.pass ? 'PASS' : 'FAIL'} (staticViolations=${g.gate0.staticViolationCount}, window.THREE=${g.gate0.runtimePurity?.hasWindowThree ?? '?'})`);
  console.log(`  Gate 1 (Provenance):    ${g.gate1.pass ? 'PASS' : 'FAIL'} (backend=${g.gate1.activeBackend}, stockThreeLeaks=${g.gate1.leakedStockThree.length})`);
  if (g.gateB) console.log(`  Gate B (Native Telem):  ${g.gateB.pass ? 'PASS' : 'FAIL'} (backend=${g.gateB.summary.backend}, passes=${g.gateB.summary.passCount ?? '?'}, draws=${g.gateB.summary.totalDrawCalls ?? '?'}, shims=${g.gateB.summary.glslBridge + g.gateB.summary.tslShim})`);
  console.log(`  Gate 2 (Lockstep):      ${g.gate2.pass ? 'PASS' : 'FAIL'} (coldBoot=${g.gate2.candidate?.coldBootMs ?? '?'}ms, maxGap=${g.gate2.candidate?.maxStartupGapMs ?? '?'}ms)`);
  console.log(`  Gate 3 (Visual+Struct): ${g.gate3.pass ? 'PASS' : 'FAIL'} (${g.gate3.frames.map((f) => `${f.label}:SSIM=${f.visual.msSsim},dE=${f.visual.deltaE.median},tileP5=${f.visual.tileGrid.p5},edge=${f.visual.edge.edgeIoU}`).join(' | ')})`);
  console.log(`  Gate 4 (Interactive):   ${g.gate4.skipped ? 'SKIPPED' : (g.gate4.pass ? 'PASS' : 'FAIL')}`);
  console.log(`  Gate 5 (ABBA Perf):     ${g.gate5.skipped ? 'SKIPPED' : `${g.gate5.pass ? 'PASS' : 'FAIL'} | batch T=${g.gate5.reference.batchMsPerFrame ?? '?'}ms G=${g.gate5.candidate.batchMsPerFrame ?? '?'}ms (G/T=${g.gate5.speedup.batchRatioGT ?? '?'}x) | CPU T=${g.gate5.reference.cpuSubmitMs ?? '?'}ms G=${g.gate5.candidate.cpuSubmitMs ?? '?'}ms | single T=${g.gate5.reference.singleFrameMs ?? '?'}ms G=${g.gate5.candidate.singleFrameMs ?? '?'}ms | paced FPS T=${g.gate5.reference.pacedRaf?.fps ?? '?'} G=${g.gate5.candidate.pacedRaf?.fps ?? '?'} (>25ms: ${g.gate5.reference.pacedRaf?.intervalsOver25ms ?? '?'}/${g.gate5.candidate.pacedRaf?.intervalsOver25ms ?? '?'})`}`);
  console.log(`  Report saved:           ${reportPath}`);
  process.exit(report.exitCode);
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch((err) => { console.error(err); process.exit(1); });
}
