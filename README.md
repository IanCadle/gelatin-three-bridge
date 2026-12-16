# `@gelatin/three-bridge`

Zero-overhead **Three.js r187 → Gelatin WebGPU** dual-mode conversion toolkit: a zero-edit **drop-in runtime bridge (`--mode drop-in`)**, a type-directed **source-to-source native `@gelatin/engine` compiler (`--mode migrate`)**, and a **5/7-Gate automated verification harness**. Run unmodified real-world Three.js WebGL2 / WebGPU / TSL apps natively on **Gelatin WebGPU**, or migrate them outright into 100% pure `@gelatin/engine` repositories with **zero `three` or `@gelatin/three-bridge` runtime dependencies**.

> **AI Coding Agents (Claude, Codex, Gemini, Cursor):** Read [`llms.txt`](./llms.txt) (also exported as `@gelatin/three-bridge/llms.txt`) for the concise 4-step migration & gap-filling playbook, decision matrix, and Top 10 WebGPU/Gelatin pitfalls.

## 3-Layer + SIMD Architecture

1. **Layer 1 — Fast-Path Gelatin WebGPU Runtime (`src/{renderer,scene-graph,materials,geometry,textures,math,animation,raycaster}.mjs`):**
   - Structure-of-Arrays (SoA) dirty-slab scene graph and direct mapping onto `@gelatin/engine` WebGPU pipelines (PBR, instancing, shadows, clustered lights, MRT, ACES/AgX/Neutral tone mapping, alpha compositing, post-FX render targets, and WebGL2 compatibility shims).
   - Drop-in Vite plugin (`src/vite-plugin.mjs`, `gelatinThreeBridgePlugin({ strictNoStockThree: true })`) that rewrites all `three` / `three/webgpu` / `three/tsl` / `three/addons/*` / `three/examples/jsm/*` imports and enforces zero stock Three.js leaks at bundle time.
2. **Layer 2 — Rust/WASM `naga 31.0.1` GLSL 100/300 → WGSL Bridge (`crates/gelatin-glsl-bridge/`, `dist/gelatin_glsl_bridge.wasm`, `src/custom-shader-pass.mjs`):**
   - Compiles custom `ShaderMaterial`, `RawShaderMaterial`, `onBeforeCompile`, and MIT `ShaderChunk` (`src/shader-chunks.mjs`) GLSL 100/300 es shaders live into baseline WebGPU 1.0 WGSL via Rust `naga 31.0.1` compiled to WASM (shipped pre-built in `dist/gelatin_glsl_bridge.wasm`).
   - Handles MRT / `WebGLRenderTarget` (4× MSAA depth resolve, self-sampling snapshots, compute mipmap downsampling, `FloatType` → `rgba16float` WebGPU 1.0 legalization), `THREE.Points` instanced-quad conversion, uniform-control-flow derivative hoisting, and `sampler2DShadow` `SampleLevel::Zero` legalization.
3. **Layer 3 — Two-Tier `three/tsl` Compiler (`src/tsl-compiler.mjs`, `src/tsl.mjs`, `src/webgpu.mjs`):**
   - Translates `three/tsl` node graphs and `MeshStandardNodeMaterial` / `MeshPhysicalNodeMaterial` / `WebGPURenderer` apps directly to baseline WebGPU 1.0 WGSL with zero Three.js runtime dependency.
4. **SIMD128 Transform Kernel (`crates/gelatin-xform/`, `dist/gelatin_xform.wasm`, `src/xform-wasm.mjs`):**
   - `#![no_std]` WebAssembly SIMD128 scene-graph matrix hierarchy & world-transform batch evaluator (shipped pre-built in `dist/gelatin_xform.wasm`, zero Rust toolchain required for JS consumers).
5. **Dual-Mode Conversion & 7-Gate Verification CLIs (`cli/gelatin-convert.mjs`, `cli/gelatin-verify-convert.mjs`, `src/migrate/`):**
   - **`gelatin-convert --mode drop-in`** *(default; alias `--mode alias`)*: Scaffolds non-invasive Gelatin bridge configs without modifying upstream `src/*`.
   - **`gelatin-convert --mode migrate`** *(CLI-only TypeScript `TypeChecker`, `0 KB` runtime)*: True 3-tier source-to-source compiler rewriting Three.js, React Three Fiber, Drei, and ecosystem repos into 100% pure, idiomatic `@gelatin/engine` code (`0` `three`, `0` `@types/three`, `0` `@gelatin/three-bridge`, `0` `@react-three/*`, `0` disguised mini-shims):
     - **Tier 1:** Deterministic AST lowering for scene/viewer, cameras (`fov` deg → `fovY` rad), `vec3`/`mat4`/`quat`/Euler, exact sRGB-vs-linear `Color`, named geometries / zero-copy `MeshData`, PBR `MaterialInput` (`shadowCatcher: true`), Clustered Forward+ lights & static sun shadows (`shadowAutoUpdate: false` + `shadowBounds` + `viewer.invalidateSunShadow()`), static/dynamic `CompactScatter` (`updateScatter` + `RGB555` tint), glTF/animations, picking/BVH raycasting, **React Three Fiber / Drei JSX** (`@gelatin/engine/react` `createGelatinReact` / `<GelatinCanvas>`), and **ecosystem addons** (`postprocessing`, `CanvasTexture`/`VideoTexture`, `Points`/`Sprite`/`Line2`, `AudioListener`/`PositionalAudio`, `CSS2DRenderer`/`troika-three-text`, `cannon-es`/`@react-three/rapier`, `WebXR` IR).
     - **Tier 2:** Automated `three/tsl` → `defineMaterial()` FieldGraph JS/TS lifting, ahead-of-time Rust `naga 31.0.1` GLSL → `.wgsl.mjs` emission (`0` runtime Naga, Reversed-Z + top-left UV normalization), and whole-program Pass-DAG recognizers collapsing FFT/PostFX/WBOIT/planar-mirror chains.
     - **Tier 3:** Honest boundary emitting machine-verifiable `gelatin-migrate.ir.json` + `TODO_GELATIN_MIGRATE(<ID>)` markers that hard-fail Gate 0 until resolved natively.
   - **`gelatin-verify-convert`**: Automated side-by-side live GPU verifier supporting **5-Gate `--verify-mode drop-in`** and **7-Gate `--verify-mode migrate`**:
     - **Gate 0 (Native Purity — `migrate`):** AST + `package.json` + `dist/` + runtime check (`0` `three`/`@gelatin/three-bridge`, `0` disguised mini-shim classes, `0` unresolved `TODO_GELATIN_MIGRATE` markers, `window.THREE === undefined`).
     - **Gate 1 (Provenance):** Active WebGPU backend, `0` stock Three.js leaks, `0` unowned GPU contexts.
     - **Gate B (Native Telemetry — `migrate`):** Confirms `backend === 'webgpu'`, `0` bridge shim draws (`glslBridge === 0`, `tslShim === 0`), and enforces `--max-passes` & `--max-draw-calls` budgets.
     - **Gate 2 (Lockstep Boot & Determinism):** Deterministic stepped-clock boot settling, cold boot time, max frame startup gap.
     - **Gate 3 (Visual + Structural Parity):** Dual-oracle (`--oracle parity-1to1` or `--oracle native-cinema`) multi-frame MS-SSIM, CIEDE2000 median ΔE, tile P5/min SSIM, edge/silhouette IoU, quadrant radiometry, and `0` console/WebGPU errors.
     - **Gate 4 (Interactive Parity):** Orbit drag, keyboard/UI input, raycasting, viewport resize, and VRAM leak verification.
     - **Gate 5 (ABBA Performance, Hygiene & Bundle):** Steady-state bind-group/texture allocation hygiene (`0`/frame), submit count, CPU/GPU frame timing, VRAM, and (in `migrate`) Brotli bundle & `@ts-ignore` checks.

## Verified 4-Repo Real-World GitHub Scorecard (RTX 3060)

All 4 real-world upstream repositories were converted with **0 upstream `src/*` modifications**, **0 runtime console/WebGPU errors**, and **0 stock Three.js leaks**:

| Upstream Repository | Active Path | 5-Gate Verdict | MS-SSIM (`t0s`) | Median ΔE | Edge IoU | Cold Boot (Gelatin vs Stock) | Errors / Stock Leaks |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :---: |
| **`SamG-Coder/ProcThreeTree`** | `100%` Naga GLSL-Bridge | **5/5 PASS** | `0.99824` | `0.000` | `0.99441` | `3.06 s` vs `2.36 s` | `0 / 0` |
| **`norio/tokyo-platform`** | `100%` Two-Tier `three/tsl` | **5/5 PASS** | `0.97645` (`0.97739` @ `t3s`) | `1.432` | `0.92713` | `11.56 s` vs `6.63 s` | `0 / 0` |
| **`IanCadle/Ultra-Water`** | `100%` Naga GLSL-Bridge (28 GLSL3 shaders) | **5/5 PASS + 8/8 Presets** | `0.99811` (`0.99858` Underwater) | `0.790` (`0.516` Underwater) | `0.95971` | **`3.40 s` vs `4.84 s` (`1.36×` faster, `7.3×` less jank)** | `0 / 0` |
| **`dgreenheck/ez-tree`** | `31.1%` Fast-Path + `68.9%` GLSL-Bridge | Provenance / Lockstep / Perf PASS | `0.81340` *(wind-animated foliage variance)* | `1.099` | `0.78062` | **`4.65 s` vs `5.88 s` (`1.26×` faster, `6.1×` less jank)** | `0 / 0` |

## Quick Start

Wire any Vite + Three.js project to `@gelatin/three-bridge` without editing application source code:

```json
{
  "dependencies": {
    "@gelatin/three-bridge": "file:../gelatin-three-bridge"
  },
  "overrides": {
    "three": "$@gelatin/three-bridge"
  }
}
```

```js
// vite.config.js
import { defineConfig } from 'vite';
import gelatinThreeBridge from '@gelatin/three-bridge/vite-plugin';

export default defineConfig({
  plugins: [gelatinThreeBridge({ strictNoStockThree: true })],
});
```

```bash
# Dual-mode conversion CLI
node cli/gelatin-convert.mjs --mode drop-in <three-repo>
node cli/gelatin-convert.mjs --mode migrate --emit-ir --out <native-out-dir> <three-repo>

# 7-Gate native verification (Gate 0 Purity + Gate B Telemetry + Gates 1-5)
node cli/gelatin-verify-convert.mjs --verify-mode migrate --cand-repo <native-out-dir> --ref-url <three-url> --cand-url <gelatin-url> --out ./verify-out
```

## Running Tests

```bash
# Full Node unit, metric & migration compiler suite (235+ tests, CPU-only)
node --test test/*.test.mjs cli/verify-metrics.test.mjs test/migrate/*.test.mjs

# Rust WASM GLSL bridge unit tests
cargo test --manifest-path crates/gelatin-glsl-bridge/Cargo.toml
```

## License

MIT
