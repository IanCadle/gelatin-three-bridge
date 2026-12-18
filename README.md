<p align="center">
  <a href="https://gelatin.dev">
    <img src="./docs/banner.jpg" alt="Gelatin Three Bridge — Three.js to Native Gelatin Migration Toolkit" width="100%" />
  </a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="MIT License" /></a>
  <a href="https://github.com/IanCadle/gelatin-three-bridge/actions"><img src="https://img.shields.io/github/actions/workflow/status/IanCadle/gelatin-three-bridge/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status" /></a>
  <a href="https://gelatin.dev"><img src="https://img.shields.io/badge/website-gelatin.dev-0891b2?style=flat-square" alt="gelatin.dev" /></a>
</p>

# Gelatin Three Bridge (`@gelatin/three-bridge`)

A source-to-source migration compiler and 7-gate parity verifier for converting **Three.js**, **React Three Fiber (R3F)**, and **Drei** projects into standalone, idiomatic [**`@gelatin/engine`**](https://github.com/IanCadle/Gelatin) WebGPU code — with **zero runtime bridge or wrapper** in the converted output.

- **Website:** [gelatin.dev](https://gelatin.dev)
- **Core engine:** [`IanCadle/Gelatin`](https://github.com/IanCadle/Gelatin) (`npm install @gelatin/engine`)
- **Native desktop & mobile runtime:** [`IanCadle/gelatin-native`](https://github.com/IanCadle/gelatin-native)
- **AI coding agents (Claude, Codex, Gemini, Cursor):** read [`llms.txt`](./llms.txt) (also exported as `@gelatin/three-bridge/llms.txt`) for the 4-step migration & gap-filling playbook.

## How It Works

`@gelatin/three-bridge` runs offline as a compiler and leaves your original Three.js repo untouched. The converted output depends **only on `@gelatin/engine`** — so you get full tree-shaking, native WebGPU pipelines, procedural field graphs, GPU CLOD meshlets, and Gelatin Native compatibility with zero compatibility-layer overhead.

1. **TypeScript TypeChecker Frontend (`src/migrate/frontend/`):**
   - Parses JavaScript, TypeScript, JSX, and TSX with full type resolution (`symbol-table.mjs`) and builds a multi-pass frame/render-target DAG (`pass-graph-analyzer.mjs`) to recognize post-FX, ocean FFT, WBOIT, and planar-mirror patterns.
2. **3-Tier Deterministic Lowering (`src/migrate/lowerers/`, `src/migrate/recognizers/`):**
   - **Tier 1 (AST Lowering):** Rewrites scenes, viewers, cameras (`fov` deg → `fovY` rad), math (`vec3`/`mat4`/`quat`/Euler), sRGB↔linear colors, geometries & zero-copy `raw()` buffers (including multi-material `groups` and dynamic `updateMeshVertices`), PBR/Basic/Shadow materials & render-state flags, clustered lights, static sun shadows, `CompactScatter` instancing, glTF/animation/retargeting, BVH raycasting, **React Three Fiber / Drei JSX** (`@gelatin/engine/react`), and common addons (`postprocessing`, `Points`/`Sprite`/`Line2`, `Reflector`, `TransformControls`, `CanvasTexture`/`VideoTexture`, `AudioListener`/`PositionalAudio`, `CSS2DRenderer`, `troika-three-text`, `cannon-es`/`@react-three/rapier`).
   - **Tier 2 (Ahead-of-Time Shaders & Render Targets):** Lifts `three/tsl` graphs into native `defineMaterial()` field graphs (`tier2-tsl-lifter.mjs`), compiles GLSL 100/300 es (`ShaderMaterial`, `RawShaderMaterial`, `onBeforeCompile`, `ShaderChunk`) ahead-of-time into standalone `.wgsl.mjs` modules using Rust `naga 31.0.1` compiled to WASM (`crates/gelatin-glsl-bridge/`, `dist/gelatin_glsl_bridge.wasm`), and lowers MRT `WebGLRenderTarget` / `CubeCamera` / async readbacks (`tier2-rt-readback.mjs`).
   - **Tier 3 (Explicit Contract for Manual / LLM Completion):** Any construct that cannot be lowered deterministically (such as raw WebGL host-context escapes or WebXR sessions) is never silently dropped — the compiler emits explicit `TODO_GELATIN_MIGRATE(<ID>)` markers plus machine-verifiable `gelatin-migrate.ir.json` and `gelatin-solve-plan.json` task contracts for a developer or AI agent to finish natively.
3. **7-Gate Native Parity Verifier (`cli/gelatin-verify-convert.mjs`, `src/migrate/ir/purity-linter.mjs`):**
   - **Gate 0 (Native Purity):** Static AST + TypeChecker contract + `package.json` + `dist/` + runtime check confirming standalone `@gelatin/engine` output with `0` `three`/bridge leaks and `0` unresolved markers.
   - **Gate B (Native Telemetry):** Verifies active WebGPU backend, pass/draw-call budgets, and zero runtime shims.
   - **Gates 1–5 (Provenance, Lockstep Boot, Visual & Structural Parity, Interactive Replay, ABBA GPU Performance & Bundle Hygiene):** Side-by-side live verification against the original Three.js build using MS-SSIM, CIEDE2000 median ΔE, 16×16 worst-tile SSIM, Sobel edge IoU, interactive input checks, GPU-fenced timing, and Brotli bundle measurement.

## Quick Start

```bash
# Convert a Three.js / R3F project into standalone native @gelatin/engine code
node cli/gelatin-convert.mjs --emit-ir --solve-plan --out <native-out-dir> <three-repo>

# Audit a Three.js repository without emitting files
node cli/gelatin-convert.mjs --audit-only <three-repo>

# Verify 7-Gate native purity, telemetry, visual & ABBA performance parity
node cli/gelatin-verify-convert.mjs \
  --cand-repo <native-out-dir> \
  --ref-url <three-url> \
  --cand-url <gelatin-url> \
  --out ./verify-out
```

## Running Tests

```bash
# Full Node migrator, AOT GLSL->WGSL, and verifier test suite (CPU-only)
npm test

# Rust WASM GLSL->WGSL compiler unit tests
cargo test --manifest-path crates/gelatin-glsl-bridge/Cargo.toml
```

## License

MIT — see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE).
