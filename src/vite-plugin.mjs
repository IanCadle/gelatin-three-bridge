// Vite / Rollup plugin aliasing ALL 7 Three.js specifiers to @gelatin/three-bridge
// AND enforcing Gate 1 anti-fallback provenance (hard-fails if stock node_modules/three leaks in!).
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const BRIDGE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC_DIR = path.join(BRIDGE_DIR, 'src');

export function resolveThreeSpecifier(id) {
  if (id === 'three') return path.join(SRC_DIR, 'index.mjs');
  if (id === 'three/webgpu') return path.join(SRC_DIR, 'webgpu.mjs');
  if (id === 'three/tsl') return path.join(SRC_DIR, 'tsl.mjs');
  if (id === 'three/examples/jsm/Addons.js' || id === 'three/examples/jsm/Addons' || id === 'three/addons/Addons.js' || id === 'three/addons/Addons') {
    return path.join(SRC_DIR, 'addons', 'Addons.mjs');
  }
  if (id.startsWith('three/addons/')) {
    const rel = id.slice('three/addons/'.length).replace(/\.m?js$/, '');
    return path.join(SRC_DIR, 'addons', `${rel}.mjs`);
  }
  if (id.startsWith('three/examples/jsm/')) {
    const rel = id.slice('three/examples/jsm/'.length).replace(/\.m?js$/, '');
    return path.join(SRC_DIR, 'addons', `${rel}.mjs`);
  }
  if (id === 'three/src/math/MathUtils.js' || id === 'three/src/math/MathUtils') {
    return path.join(SRC_DIR, 'math.mjs');
  }
  if (id.startsWith('three/src/')) return path.join(SRC_DIR, 'index.mjs');
  return null;
}

export function gelatinThreeBridgePlugin(options = {}) {
  const { strictNoStockThree = true } = options;
  return {
    name: 'gelatin-three-bridge',
    enforce: 'pre',
    config(userConfig) {
      const existingAllow = Array.isArray(userConfig?.server?.fs?.allow) ? userConfig.server.fs.allow : [];
      const fsAllow = Array.from(new Set([
        ...existingAllow,
        userConfig?.root ? path.resolve(userConfig.root) : process.cwd(),
        process.cwd(),
        BRIDGE_DIR,
        path.resolve(BRIDGE_DIR, '..', 'Gelatin4'),
      ].filter(Boolean)));
      return {
        server: {
          fs: {
            allow: fsAllow,
          },
        },
        resolve: {
          alias: [
            { find: /^three\/webgpu$/, replacement: path.join(SRC_DIR, 'webgpu.mjs') },
            { find: /^three\/tsl$/, replacement: path.join(SRC_DIR, 'tsl.mjs') },
            { find: /^three\/(?:examples\/jsm|addons)\/Addons(?:\.m?js)?$/, replacement: path.join(SRC_DIR, 'addons', 'Addons.mjs') },
            { find: /^three\/addons\/(.*?)(?:\.m?js)?$/, replacement: path.join(SRC_DIR, 'addons', '$1.mjs') },
            { find: /^three\/examples\/jsm\/(.*?)(?:\.m?js)?$/, replacement: path.join(SRC_DIR, 'addons', '$1.mjs') },
            { find: /^three\/src\/math\/MathUtils(?:\.m?js)?$/, replacement: path.join(SRC_DIR, 'math.mjs') },
            { find: /^three\/src\/.*$/, replacement: path.join(SRC_DIR, 'index.mjs') },
            { find: /^three$/, replacement: path.join(SRC_DIR, 'index.mjs') },
          ],
        },
        optimizeDeps: { exclude: ['three', '@gelatin/three-bridge', '@gelatin/engine'] },
      };
    },
    resolveId(source) {
      const mapped = resolveThreeSpecifier(source);
      if (mapped) return mapped;
      if (strictNoStockThree && /[\\/]node_modules[\\/]three[\\/]/.test(source)) {
        throw new Error(`[gelatin-three-bridge] Gate 1 violation: stock node_modules/three leaked via "${source}"`);
      }
      return null;
    },
    load(id) {
      if (strictNoStockThree && /[\\/]node_modules[\\/]three[\\/]/.test(id)) {
        throw new Error(`[gelatin-three-bridge] Gate 1 violation: stock node_modules/three loaded from "${id}"`);
      }
      return null;
    },
    renderChunk: {
      order: 'post',
      handler(code) {
        // Work around Vite 5.0-5.3 `es-module-lexer` 1.4.x treating minified `of/` division as a regex literal
        if (!code.includes('of/')) return null;
        const patched = code.replace(/([=,(;?:+\-*&|!])of\/(?![/*])/g, '$1(of)/');
        return patched !== code ? { code: patched, map: null } : null;
      },
    },
  };
}

export default gelatinThreeBridgePlugin;
