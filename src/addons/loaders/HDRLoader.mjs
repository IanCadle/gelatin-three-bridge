// Three.js r180+ HDRLoader alias backed by RGBELoader.
import { RGBELoader, parseRGBE } from './RGBELoader.mjs';

export class HDRLoader extends RGBELoader {}
export { RGBELoader, parseRGBE };
