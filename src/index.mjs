// @gelatin/three-bridge — Three.js / R3F / Drei -> Pure Native @gelatin/engine Source Migrator & AOT GLSL->WGSL Compiler
export {
  migrateThreeRepo,
  formatMigrationReport,
  formatSolverPlan,
} from './migrate/index.mjs';

export {
  lintNativePurity,
  measureDirBrotliBytes,
} from './migrate/ir/purity-linter.mjs';

export {
  validateMigrateIr,
} from './migrate/ir/schema.mjs';

export {
  compileGlslToWgsl,
  validateWgsl,
} from './glsl-bridge-loader.mjs';

export {
  ShaderChunk,
  ShaderLib,
} from './shader-chunks.mjs';
