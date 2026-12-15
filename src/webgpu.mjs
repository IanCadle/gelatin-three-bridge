// `@gelatin/three-bridge/webgpu` — Three.js r187 `three/webgpu` drop-in entry point.
import { NodeMaterial } from './materials.mjs';
export * from './index.mjs';
export { WebGPURenderer, QuadMesh, PostProcessing, RenderTarget, CubeRenderTarget } from './renderer.mjs';
export { StorageBufferAttribute, StorageInstancedBufferAttribute } from './geometry.mjs';
export { NodeMaterial, MeshBasicNodeMaterial, MeshStandardNodeMaterial, MeshPhysicalNodeMaterial, SpriteNodeMaterial } from './materials.mjs';
export { ExternalTexture, Data3DTexture } from './textures.mjs';
export { LightingModel, PhysicalLightingModel, EnvironmentNode, compileNodeMaterial } from './tsl-compiler.mjs';

export class LineBasicNodeMaterial extends NodeMaterial {
  constructor(params) {
    super(params);
    this.isLineBasicNodeMaterial = true;
    this.isLineBasicMaterial = true;
    this.type = 'LineBasicNodeMaterial';
    this.linewidth = params?.linewidth ?? 1;
    this.unlit = true;
  }
}

export class MeshLambertNodeMaterial extends NodeMaterial {
  constructor(params) {
    super({ roughness: 0.9, metalness: 0.0, ...params });
    this.isMeshLambertNodeMaterial = true;
    this.isMeshLambertMaterial = true;
    this.type = 'MeshLambertNodeMaterial';
  }
}
