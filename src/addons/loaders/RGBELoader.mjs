// Three.js RGBELoader: pure-JS Radiance (.hdr) RGBE decoder (raw & RLE) -> DataTexture,
// retaining raw HDRI source on userData._g4HdriSource for zero-recompile Gelatin PMREM / setHDRI().
import {
  ClampToEdgeWrapping, EquirectangularReflectionMapping, FloatType,
  LinearFilter, LinearSRGBColorSpace, RGBAFormat,
} from '../../constants.mjs';
import { DataTexture, DefaultLoadingManager } from '../../textures.mjs';

/** Decode Radiance RGBE (.hdr) bytes into { width, height, data: Float32Array (RGBA) }. */
export function parseRGBE(buffer) {
  const bytes = buffer instanceof Uint8Array
    ? buffer
    : buffer instanceof ArrayBuffer
      ? new Uint8Array(buffer)
      : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);

  // Read ASCII header lines until blank line + resolution line (`-Y <h> +X <w>`)
  let pos = 0;
  const readLine = () => {
    const start = pos;
    while (pos < bytes.length && bytes[pos] !== 10) pos++;
    let end = pos;
    if (end > start && bytes[end - 1] === 13) end--;
    if (pos < bytes.length) pos++;
    let s = '';
    for (let i = start; i < end; i++) s += String.fromCharCode(bytes[i]);
    return s;
  };

  let line = readLine();
  if (!line.startsWith('#?')) throw new Error('RGBELoader: invalid Radiance HDR magic header');
  while (pos < bytes.length) {
    line = readLine();
    if (line === '') break;
  }
  const resLine = readLine();
  const m = /-Y\s+(\d+)\s+\+X\s+(\d+)/.exec(resLine) ?? /\+Y\s+(\d+)\s+\+X\s+(\d+)/.exec(resLine);
  if (!m) throw new Error(`RGBELoader: unsupported HDR resolution header "${resLine}"`);
  const height = parseInt(m[1], 10);
  const width = parseInt(m[2], 10);

  const rgba = new Float32Array(width * height * 4);
  const scan = new Uint8Array(width * 4);

  const writeRgbePixel = (dstOff, r, g, b, e) => {
    if (e === 0) {
      rgba[dstOff] = 0; rgba[dstOff + 1] = 0; rgba[dstOff + 2] = 0; rgba[dstOff + 3] = 1;
    } else {
      const f = Math.pow(2, e - 128 - 8);
      rgba[dstOff] = (r + 0.5) * f;
      rgba[dstOff + 1] = (g + 0.5) * f;
      rgba[dstOff + 2] = (b + 0.5) * f;
      rgba[dstOff + 3] = 1;
    }
  };

  for (let y = 0; y < height; y++) {
    const rowBase = y * width * 4;
    // Detect new-style adaptive RLE scanline (`2, 2, w_hi, w_lo`)
    const isNewRle = width >= 8 && width <= 0x7fff
      && pos + 4 <= bytes.length
      && bytes[pos] === 2 && bytes[pos + 1] === 2
      && ((bytes[pos + 2] << 8) | bytes[pos + 3]) === width;

    if (isNewRle) {
      pos += 4;
      for (let ch = 0; ch < 4; ch++) {
        let x = 0;
        while (x < width && pos < bytes.length) {
          const code = bytes[pos++];
          if (code > 128) {
            const count = code - 128;
            const val = bytes[pos++];
            for (let k = 0; k < count && x < width; k++) scan[ch * width + x++] = val;
          } else {
            for (let k = 0; k < code && x < width; k++) scan[ch * width + x++] = bytes[pos++];
          }
        }
      }
      for (let x = 0; x < width; x++) {
        writeRgbePixel(rowBase + x * 4, scan[x], scan[width + x], scan[2 * width + x], scan[3 * width + x]);
      }
    } else {
      for (let x = 0; x < width; x++) {
        const r = bytes[pos++] ?? 0, g = bytes[pos++] ?? 0, b = bytes[pos++] ?? 0, e = bytes[pos++] ?? 0;
        writeRgbePixel(rowBase + x * 4, r, g, b, e);
      }
    }
  }

  return { width, height, data: rgba };
}

export class RGBELoader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.path = '';
    this.type = FloatType;
    this.crossOrigin = 'anonymous';
  }

  setPath(p) { this.path = p ?? ''; return this; }
  setDataType(t) { this.type = t; return this; }
  setCrossOrigin(c) { this.crossOrigin = c; return this; }

  parse(buffer) {
    const { width, height, data } = parseRGBE(buffer);
    const tex = new DataTexture(data, width, height, RGBAFormat, FloatType);
    tex.mapping = EquirectangularReflectionMapping;
    tex.colorSpace = LinearSRGBColorSpace;
    tex.wrapS = ClampToEdgeWrapping;
    tex.wrapT = ClampToEdgeWrapping;
    tex.minFilter = LinearFilter;
    tex.magFilter = LinearFilter;
    tex.generateMipmaps = false;
    tex.flipY = true;
    tex.userData._g4HdriSource = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer instanceof ArrayBuffer ? buffer : buffer.buffer);
    tex.needsUpdate = true;
    return tex;
  }

  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    const tex = new DataTexture(null, 1, 1, RGBAFormat, FloatType);
    tex.mapping = EquirectangularReflectionMapping;
    tex.colorSpace = LinearSRGBColorSpace;
    tex.userData._g4HdriSource = full;
    this.manager.itemStart(full);
    if (typeof fetch === 'function') {
      fetch(full)
        .then((r) => { if (!r.ok) throw new Error(`RGBELoader HTTP ${r.status} for ${full}`); return r.arrayBuffer(); })
        .then((buf) => {
          const parsed = this.parse(buf);
          tex.image = parsed.image;
          tex.userData._g4HdriSource = parsed.userData._g4HdriSource;
          tex.needsUpdate = true;
          onLoad?.(tex);
          this.manager.itemEnd(full);
        })
        .catch((err) => { onError?.(err); this.manager.itemError(full); this.manager.itemEnd(full); });
    } else {
      queueMicrotask(() => { onLoad?.(tex); this.manager.itemEnd(full); });
    }
    return tex;
  }

  loadAsync(url, onProgress) {
    return new Promise((resolve, reject) => this.load(url, resolve, onProgress, reject));
  }
}
