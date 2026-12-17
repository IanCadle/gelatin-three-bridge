<p align="center">
  <a href="https://gelatin.dev">
    <img src="./docs/banner.jpg" alt="Gelatin Three Bridge — Drop-In Runtime & Source Migration Toolkit" width="100%" />
  </a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/tests-301%20passing-2563eb?style=flat-square" alt="301 Tests Passing" />
  <a href="https://github.com/IanCadle/gelatin-three-bridge/actions"><img src="https://img.shields.io/github/actions/workflow/status/IanCadle/gelatin-three-bridge/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status" /></a>
  <a href="https://gelatin.dev"><img src="https://img.shields.io/badge/website-gelatin.dev-0891b2?style=flat-square" alt="gelatin.dev" /></a>
</p>

# Gelatin Three Bridge (`@gelatin/three-bridge`)

A dual-mode interoperability and migration toolkit for bringing **Three.js r187**, **React Three Fiber (R3F)**, and **Drei** projects onto [**Gelatin**](https://github.com/IanCadle/Gelatin) WebGPU and [**Gelatin Native**](https://github.com/IanCadle/gelatin-native). Use **`--mode drop-in`** to run an existing Three.js app on Gelatin without editing application code, or **`--mode migrate`** to compile source files into standalone, idiomatic `@gelatin/engine` TypeScript/JavaScript with an automated multi-gate parity verifier.

- **Website:** [gelatin.dev](https://gelatin.dev)
- **Core engine:** [`IanCadle/Gelatin`](https://github.com/IanCadle/Gelatin)
- **Native desktop & mobile runtime:** [`IanCadle/gelatin-native`](https://github.com/IanCadle/gelatin-native)
- **AI coding agents (Claude, Codex, Gemini, Cursor):** read [`llms.txt`](./llms.txt) (also exported as `@gelatin/three-bridge/llms.txt`) for the 4-step migration & gap-filling playbook, decision matrix, and WebGPU/Gelatin conversion guide.

## Architecture

1. **Layer 1 — Fast-Path Gelatin WebGPU Adapter (`src/{renderer,scene-graph,materials,geometry,textures,math,animation,raycaster}.mjs`):**
   - Structure-of-Arrays (SoA) dirty-slab scene graph mapping Three.js scene objects, PBR materials, instancing, shadows, clustered lights, MRT, ACES/AgX/Neutral tone mapping, alpha compositing, and post-FX render targets onto `@gelatin/engine` WebGPU pipelines.
   - Drop-in Vite plugin (`src/vite-plugin.mjs`, `gelatinThreeBridgePlugin({ strictNoStockThree: true })`) that aliases `three`, `three/webgpu`, `three/tsl`, `three/addons/*`, and `three/examples/jsm/*` imports cleanly at bundle time.
2. **Layer 2 — Rust/WASM `naga 31.0.1` GLSL 100/300 → WGSL Bridge (`crates/gelatin-glsl-bridge/`, `dist/gelatin_glsl_bridge.wasm`, `src/custom-shader-pass.mjs`):**
   - Compiles custom `ShaderMaterial`, `RawShaderMaterial`, `onBeforeCompile`, and MIT `ShaderChunk` (`src/shader-chunks.mjs`) GLSL 100/300 es shaders live into baseline WebGPU 1.0 WGSL via Rust `naga 31.0.1` compiled to WASM (shipped pre-built in `dist/gelatin_glsl_bridge.wasm`).
   - Handles MRT / `WebGLRenderTarget` (4× MSAA depth resolve, self-sampling snapshots, compute mipmap downsampling, `FloatType` → `rgba16float` legalization), `THREE.Points` instanced quads, uniform-control-flow derivative hoisting, and `sampler2DShadow` legalization.
3. **Layer 3 — Two-Tier `three/tsl` Compiler (`src/tsl-compiler.mjs`, `src/tsl.mjs`, `src/webgpu.mjs`):**
   - Translates `three/tsl` node graphs and `MeshStandardNodeMaterial` / `MeshPhysicalNodeMaterial` / `WebGPURenderer` scenes directly to baseline WebGPU 1.0 WGSL.
4. **SIMD128 Transform Kernel (`crates/gelatin-xform/`, `dist/gelatin_xform.wasm`, `src/xform-wasm.mjs`):**
   - `#![no_std]` WebAssembly SIMD128 scene-graph matrix hierarchy and world-transform batch evaluator (shipped pre-built; no Rust toolchain required for JS consumers).
5. **Dual-Mode Conversion & Verification CLIs (`cli/gelatin-convert.mjs`, `cli/gelatin-verify-convert.mjs`, `src/migrate/`):**
   - **`gelatin-convert --mode drop-in`** *(default; alias `--mode alias`)*: Scaffolds non-invasive bridge configuration without modifying upstream `src/*`.
   - **`gelatin-convert --mode migrate`** *(CLI-only TypeScript `TypeChecker`, `0 KB` runtime)*: 3-tier source-to-source compiler converting Three.js, React Three Fiber, Drei, and common ecosystem addons into standalone `@gelatin/engine` code:
     - **Tier 1:** Deterministic AST lowering for scenes/viewers, cameras (`fov` deg → `fovY` rad), `vec3`/`mat4`/`quat`/Euler, sRGB-vs-linear `Color`, named geometries / zero-copy `MeshData` (including multi-material `groups`), dynamic `BufferAttribute` updates (`updateMeshVertices`), PBR/Basic/Shadow materials & render states, Clustered Forward+ lights, static sun shadows, `CompactScatter`, glTF/animations/retargeting, BVH raycasting, **React Three Fiber / Drei JSX** (`@gelatin/engine/react`), and common addons (`postprocessing`, `CanvasTexture`/`VideoTexture`, `Points`/`Sprite`/`Line2`, `Reflector`, `TransformControls`, `AudioListener`/`PositionalAudio`, `CSS2DRenderer`/`troika-three-text`, `cannon-es`/`@react-three/rapier`).
     - **Tier 2:** Automated `three/tsl` → `defineMaterial()` FieldGraph lifting, ahead-of-time Rust `naga 31.0.1` GLSL → `.wgsl.mjs` emission (Reversed-Z + top-left UV normalization), MRT & `CubeCamera` lowering, and Pass-DAG recognizers.
     - **Tier 3:** Explicit boundary emitting machine-verifiable `gelatin-migrate.ir.json` + `gelatin-solve-plan.json` + `TODO_GELATIN_MIGRATE(<ID>)` markers for constructs that require manual porting (such as raw WebGL host-context escapes or WebXR sessions).
   - **`gelatin-verify-convert`**: Automated side-by-side live GPU parity harness supporting **5-Gate `--verify-mode drop-in`** and **7-Gate `--verify-mode migrate`**:
     - **Gate 0 (Native Purity — `migrate`):** Static AST + `package.json` + `dist/` + runtime check confirming standalone `@gelatin/engine` output with `0` unresolved `TODO_GELATIN_MIGRATE` markers.
     - **Gate 1 (Provenance) & Gate B (Native Telemetry):** Verifies active WebGPU backend, pass/draw-call budgets, and `0` unexpected GPU contexts.
     - **Gate 2 (Lockstep Boot & Determinism):** Stepped-clock startup settling and cold-boot telemetry.
     - **Gate 3 (Visual & Structural Parity):** Multi-frame MS-SSIM, CIEDE2000 median ΔE, tile P5/min SSIM, edge/silhouette IoU, quadrant radiometry, and `0` console/WebGPU errors.
     - **Gate 4 (Interactive Parity):** Orbit drag, keyboard/UI input, raycasting, viewport resize, and VRAM stability checks.
     - **Gate 5 (Performance, Allocation Hygiene & Bundle):** Steady-state per-frame GPU allocation hygiene (`0`/frame), submit count, CPU/GPU frame timing, VRAM, and bundle budgets.

## Verified Public Open-Source Parity Results (RTX 3060)

Tested in `--mode drop-in` against unmodified public open-source Three.js repositories (**0 upstream `src/*` edits**, **0 console or WebGPU errors**):

| Upstream Repository | Active Path | Parity Verdict | MS-SSIM (`t0s`) | Median ΔE | Edge IoU | Console / GPU Errors |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| **`SamG-Coder/ProcThreeTree`** | `100%` Naga GLSL-Bridge | **5/5 PASS** | `0.99824` | `0.000` | `0.99441` | `0` |
| **`norio/tokyo-platform`** | `100%` Two-Tier `three/tsl` | **5/5 PASS** | `0.97645` (`0.97739` @ `t3s`) | `1.432` | `0.92713` | `0` |
| **`dgreenheck/ez-tree`** | `31.1%` Fast-Path + `68.9%` GLSL-Bridge | Provenance / Lockstep / Perf PASS | `0.81340` *(animated wind sway)* | `1.099` | `0.78062` | `0` |

## Quick Start

Wire a Vite + Three.js project to `@gelatin/three-bridge` without modifying application source files:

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
node cli/gelatin-convert.mjs --mode migrate --emit-ir --solve-plan --out <native-out-dir> <three-repo>

# 7-Gate parity verification (Gate 0 Purity + Gate B Telemetry + Gates 1-5)
node cli/gelatin-verify-convert.mjs --verify-mode migrate --cand-repo <native-out-dir> --ref-url <three-url> --cand-url <gelatin-url> --out ./verify-out
```

## Running Tests

```bash
# Full Node unit, visual-metric & migration compiler suite (301 tests, CPU-only)
node --test test/*.test.mjs cli/verify-metrics.test.mjs test/migrate/*.test.mjs

# Rust WASM GLSL bridge unit tests
cargo test --manifest-path crates/gelatin-glsl-bridge/Cargo.toml
```

## License

Released under the [MIT License](./LICENSE). Third-party notices (including Three.js MIT ShaderChunk and `naga` attributions) are listed in [`NOTICE`](./NOTICE).
