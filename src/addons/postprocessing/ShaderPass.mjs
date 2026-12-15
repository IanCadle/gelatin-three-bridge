// Three.js ShaderPass -> custom fullscreen quad pass with UniformsUtils live-getter preservation.
import { ShaderMaterial } from '../../materials.mjs';
import { UniformsUtils } from '../../shader-chunks.mjs';
import { FullScreenQuad, Pass } from './Pass.mjs';

export class ShaderPass extends Pass {
  constructor(shader, textureID = 'tDiffuse') {
    super();
    this.isShaderPass = true;
    this.textureID = textureID;
    if (shader instanceof ShaderMaterial) {
      this.uniforms = shader.uniforms;
      this.material = shader;
    } else if (shader) {
      this.uniforms = UniformsUtils.clone(shader.uniforms ?? {});
      this.material = new ShaderMaterial({
        name: shader.name ?? 'ShaderPass',
        defines: { ...(shader.defines ?? {}) },
        uniforms: this.uniforms,
        vertexShader: shader.vertexShader ?? '',
        fragmentShader: shader.fragmentShader ?? '',
      });
    } else {
      this.uniforms = {};
      this.material = new ShaderMaterial();
    }
    this.fsQuad = new FullScreenQuad(this.material);
  }

  render(renderer, _writeBuffer, readBuffer) {
    if (this.uniforms[this.textureID] && readBuffer?.texture) {
      this.uniforms[this.textureID].value = readBuffer.texture;
    }
    this.fsQuad.render(renderer);
  }

  dispose() {
    this.material.dispose();
    this.fsQuad.dispose();
  }
}
