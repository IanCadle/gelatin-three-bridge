// Pure-Node PNG codec + Carbon-audited Gate 3 visual parity oracles for `@gelatin/three-bridge`.
// Zero external dependencies (Node 22 built-ins only: `node:zlib`).
// Implements:
//   - PNG decode (8-bit RGB/RGBA/Grayscale/Grayscale+Alpha/Indexed, all 5 PNG scanline filters) & encode
//   - Global 5-scale MS-SSIM (Wang et al. 2003) on BT.709 luminance
//   - Exact CIEDE2000 (Sharma-Wu-Dalal 2005) median & p95 delta-E
//   - 16x16 spatial tile-grid (256 tiles) 5th-percentile worst-tile SSIM (catches 1% local breaks!)
//   - Sobel Edge-IoU silhouette check (with 1 px morphological tolerance against AA/PCF jitter)
//   - Radiometric & motion liveness checks (pureBlack, nonBlank, L1 motion delta)
//   - 4-panel visual diff PNG generator: Reference | Candidate | Amplified dE2000 Heatmap | Worst-Tile Overlay

import zlib from 'node:zlib';

const PNG_SIG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

// ============================================================================
// 1. Pure-Node PNG Decoder & Encoder (CRC32 + zlib + all 5 scanline filters)
// ============================================================================

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes, start = 0, end = bytes.length) {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Decode an 8-bit non-interlaced PNG buffer into tightly packed RGBA8 `{ width, height, rgba }`. */
export function decodePNG(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 33) throw new Error('decodePNG: input too short');
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIG[i]) throw new Error('decodePNG: invalid PNG signature');
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 8;
  let width = 0, height = 0, bitDepth = 0, colorType = 0, interlace = 0;
  let palette = null, trns = null;
  const idatChunks = [];

  while (off + 8 <= bytes.length) {
    const len = dv.getUint32(off, false);
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
    const dataStart = off + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > bytes.length) throw new Error(`decodePNG: truncated chunk ${type}`);

    if (type === 'IHDR') {
      width = dv.getUint32(dataStart, false);
      height = dv.getUint32(dataStart + 4, false);
      bitDepth = bytes[dataStart + 8];
      colorType = bytes[dataStart + 9];
      interlace = bytes[dataStart + 12];
    } else if (type === 'PLTE') {
      palette = bytes.subarray(dataStart, dataEnd);
    } else if (type === 'tRNS') {
      trns = bytes.subarray(dataStart, dataEnd);
    } else if (type === 'IDAT') {
      idatChunks.push(bytes.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }
    off = dataEnd + 4;
  }

  if (width <= 0 || height <= 0) throw new Error('decodePNG: missing IHDR');
  if (bitDepth !== 8) throw new Error(`decodePNG: unsupported bitDepth ${bitDepth} (expected 8)`);
  if (interlace !== 0) throw new Error(`decodePNG: interlaced PNG not supported`);

  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 4 ? 2 : (colorType === 0 || colorType === 3) ? 1 : 0;
  if (!channels) throw new Error(`decodePNG: unsupported colorType ${colorType}`);

  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * channels;
  const expectedLen = height * (stride + 1);
  if (raw.length < expectedLen) throw new Error(`decodePNG: inflated length ${raw.length} < ${expectedLen}`);

  const scan = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const srcRow = y * (stride + 1);
    const filter = raw[srcRow];
    const dstRow = y * stride;
    const prevRow = (y - 1) * stride;
    for (let x = 0; x < stride; x++) {
      const f = raw[srcRow + 1 + x];
      const a = x >= channels ? scan[dstRow + x - channels] : 0;
      const b = y > 0 ? scan[prevRow + x] : 0;
      const c = (x >= channels && y > 0) ? scan[prevRow + x - channels] : 0;
      let val = f;
      if (filter === 1) val = (f + a) & 0xff;
      else if (filter === 2) val = (f + b) & 0xff;
      else if (filter === 3) val = (f + ((a + b) >>> 1)) & 0xff;
      else if (filter === 4) val = (f + paethPredictor(a, b, c)) & 0xff;
      else if (filter !== 0) throw new Error(`decodePNG: unknown scanline filter ${filter} at row ${y}`);
      scan[dstRow + x] = val;
    }
  }

  const rgba = new Uint8Array(width * height * 4);
  if (colorType === 6) {
    rgba.set(scan);
  } else if (colorType === 2) {
    for (let i = 0, j = 0; i < scan.length; i += 3, j += 4) {
      rgba[j] = scan[i]; rgba[j + 1] = scan[i + 1]; rgba[j + 2] = scan[i + 2]; rgba[j + 3] = 255;
    }
  } else if (colorType === 0) {
    for (let i = 0, j = 0; i < scan.length; i++, j += 4) {
      rgba[j] = rgba[j + 1] = rgba[j + 2] = scan[i]; rgba[j + 3] = 255;
    }
  } else if (colorType === 4) {
    for (let i = 0, j = 0; i < scan.length; i += 2, j += 4) {
      rgba[j] = rgba[j + 1] = rgba[j + 2] = scan[i]; rgba[j + 3] = scan[i + 1];
    }
  } else if (colorType === 3) {
    if (!palette) throw new Error('decodePNG: indexed PNG missing PLTE');
    for (let i = 0, j = 0; i < scan.length; i++, j += 4) {
      const idx = scan[i];
      rgba[j] = palette[idx * 3] ?? 0;
      rgba[j + 1] = palette[idx * 3 + 1] ?? 0;
      rgba[j + 2] = palette[idx * 3 + 2] ?? 0;
      rgba[j + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }
  return { width, height, rgba };
}

function pngChunk(typeStr, data) {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = typeStr.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out, 4, 8 + data.length), false);
  return out;
}

/** Encode tightly packed RGBA8 pixels into a compressed PNG `Uint8Array` (Paeth scanline filtering). */
export function encodePNG(rgba, width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError(`encodePNG: invalid dimensions ${width}x${height}`);
  }
  const src = rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
  if (src.length < width * height * 4) throw new RangeError('encodePNG: RGBA buffer too short');

  const stride = width * 4;
  const filtered = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const rowOff = y * stride;
    const prevOff = (y - 1) * stride;
    const dstOff = y * (stride + 1);
    filtered[dstOff] = 4; // Paeth filter
    for (let x = 0; x < stride; x++) {
      const v = src[rowOff + x];
      const a = x >= 4 ? src[rowOff + x - 4] : 0;
      const b = y > 0 ? src[prevOff + x] : 0;
      const c = (x >= 4 && y > 0) ? src[prevOff + x - 4] : 0;
      filtered[dstOff + 1 + x] = (v - paethPredictor(a, b, c)) & 0xff;
    }
  }

  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, width, false);
  idv.setUint32(4, height, false);
  ihdr[8] = 8; // 8-bit
  ihdr[9] = 6; // RGBA

  const idat = zlib.deflateSync(filtered, { level: 6 });
  const cIHDR = pngChunk('IHDR', ihdr);
  const cIDAT = pngChunk('IDAT', idat);
  const cIEND = pngChunk('IEND', new Uint8Array(0));

  const out = new Uint8Array(PNG_SIG.length + cIHDR.length + cIDAT.length + cIEND.length);
  let p = 0;
  out.set(PNG_SIG, p); p += PNG_SIG.length;
  out.set(cIHDR, p); p += cIHDR.length;
  out.set(cIDAT, p); p += cIDAT.length;
  out.set(cIEND, p);
  return out;
}

// ============================================================================
// 2. Colorimetry & CIEDE2000 (Sharma-Wu-Dalal 2005 exact reference formula)
// ============================================================================

const SRGB_TO_LIN = (() => {
  const lut = new Float64Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    lut[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

function labF(t) {
  return t > 0.008856451679035631 ? Math.cbrt(t) : (7.787037037037037 * t + 16 / 116);
}

/** Convert sRGB byte triplet (0..255) to CIE L*a*b* (D65). */
export function srgb8ToLab(r8, g8, b8) {
  const r = SRGB_TO_LIN[r8 & 255];
  const g = SRGB_TO_LIN[g8 & 255];
  const b = SRGB_TO_LIN[b8 & 255];
  // sRGB -> XYZ D65 normalized by D65 reference white (0.95047, 1.0, 1.08883)
  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
  const z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
  const fx = labF(x), fy = labF(y), fz = labF(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const POW25_7 = Math.pow(25, 7);

/** Exact CIEDE2000 color difference between two CIE L*a*b* triplets. */
export function deltaE2000(L1, a1, b1, L2, a2, b2) {
  const C1 = Math.hypot(a1, b1);
  const C2 = Math.hypot(a2, b2);
  const Cbar = 0.5 * (C1 + C2);
  const Cbar7 = Math.pow(Cbar, 7);
  const G = 0.5 * (1 - Math.sqrt(Cbar7 / (Cbar7 + POW25_7)));

  const a1p = (1 + G) * a1;
  const a2p = (1 + G) * a2;
  const C1p = Math.hypot(a1p, b1);
  const C2p = Math.hypot(a2p, b2);

  let h1p = (C1p === 0) ? 0 : Math.atan2(b1, a1p) * RAD2DEG;
  if (h1p < 0) h1p += 360;
  let h2p = (C2p === 0) ? 0 : Math.atan2(b2, a2p) * RAD2DEG;
  if (h2p < 0) h2p += 360;

  const dLp = L2 - L1;
  const dCp = C2p - C1p;

  let dhp = 0;
  if (C1p * C2p !== 0) {
    const diff = h2p - h1p;
    if (Math.abs(diff) <= 180) dhp = diff;
    else if (diff > 180) dhp = diff - 360;
    else dhp = diff + 360;
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin(0.5 * dhp * DEG2RAD);

  const Lbarp = 0.5 * (L1 + L2);
  const Cbarp = 0.5 * (C1p + C2p);
  let Hbarp = h1p + h2p;
  if (C1p * C2p !== 0) {
    if (Math.abs(h1p - h2p) <= 180) Hbarp = 0.5 * (h1p + h2p);
    else if (h1p + h2p < 360) Hbarp = 0.5 * (h1p + h2p + 360);
    else Hbarp = 0.5 * (h1p + h2p - 360);
  }

  const T = 1
    - 0.17 * Math.cos((Hbarp - 30) * DEG2RAD)
    + 0.24 * Math.cos((2 * Hbarp) * DEG2RAD)
    + 0.32 * Math.cos((3 * Hbarp + 6) * DEG2RAD)
    - 0.20 * Math.cos((4 * Hbarp - 63) * DEG2RAD);

  const dTheta = 30 * Math.exp(-Math.pow((Hbarp - 275) / 25, 2));
  const Cbarp7 = Math.pow(Cbarp, 7);
  const RC = 2 * Math.sqrt(Cbarp7 / (Cbarp7 + POW25_7));
  const L50sq = (Lbarp - 50) * (Lbarp - 50);
  const SL = 1 + (0.015 * L50sq) / Math.sqrt(20 + L50sq);
  const SC = 1 + 0.045 * Cbarp;
  const SH = 1 + 0.015 * Cbarp * T;
  const RT = -Math.sin(2 * dTheta * DEG2RAD) * RC;

  const tL = dLp / SL;
  const tC = dCp / SC;
  const tH = dHp / SH;
  return Math.sqrt(tL * tL + tC * tC + tH * tH + RT * tC * tH);
}

/** Compute per-pixel CIEDE2000 map + median, mean, and p95 summary. */
export function computeDeltaE2000(rgbaA, rgbaB, width, height) {
  const n = width * height;
  const map = new Float32Array(n);
  let sum = 0, max = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const r1 = rgbaA[o], g1 = rgbaA[o + 1], b1 = rgbaA[o + 2];
    const r2 = rgbaB[o], g2 = rgbaB[o + 1], b2 = rgbaB[o + 2];
    let de = 0;
    if (r1 !== r2 || g1 !== g2 || b1 !== b2) {
      const [L1, a1, bb1] = srgb8ToLab(r1, g1, b1);
      const [L2, a2, bb2] = srgb8ToLab(r2, g2, b2);
      de = deltaE2000(L1, a1, bb1, L2, a2, bb2);
    }
    map[i] = de;
    sum += de;
    if (de > max) max = de;
  }
  const sorted = Float32Array.from(map).sort();
  return {
    map,
    mean: +(sum / n).toFixed(4),
    median: +sorted[Math.floor(n * 0.5)].toFixed(4),
    p95: +sorted[Math.min(n - 1, Math.floor(n * 0.95))].toFixed(4),
    max: +max.toFixed(4),
  };
}

// ============================================================================
// 3. Luminance, SSIM, 5-Scale MS-SSIM, 16x16 Worst-Tile SSIM, Sobel Edge-IoU
// ============================================================================

export function rgbaToLuma(rgba, width, height) {
  const n = width * height;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    out[i] = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
  }
  return out;
}

function downsample2x(src, w, h) {
  const nw = Math.max(1, w >> 1);
  const nh = Math.max(1, h >> 1);
  const dst = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const y0 = y * 2, y1 = Math.min(h - 1, y0 + 1);
    for (let x = 0; x < nw; x++) {
      const x0 = x * 2, x1 = Math.min(w - 1, x0 + 1);
      dst[y * nw + x] = 0.25 * (src[y0 * w + x0] + src[y0 * w + x1] + src[y1 * w + x0] + src[y1 * w + x1]);
    }
  }
  return { data: dst, width: nw, height: nh };
}

const SSIM_C1 = (0.01 * 255) ** 2; // 6.5025
const SSIM_C2 = (0.03 * 255) ** 2; // 58.5225

/** Compute box-windowed mean SSIM and CS (contrast*structure) over a luma plane. */
function ssimComponentsPlane(a, b, w, h, win = 8) {
  const step = Math.max(1, Math.min(win, Math.floor(Math.min(w, h) / 2)));
  if (w < 2 || h < 2) {
    let sa = 0, sb = 0, n = w * h;
    for (let i = 0; i < n; i++) { sa += a[i]; sb += b[i]; }
    const ma = sa / n, mb = sb / n;
    const lum = (2 * ma * mb + SSIM_C1) / (ma * ma + mb * mb + SSIM_C1);
    return { ssim: lum, cs: 1 };
  }
  const ww = Math.min(win, w), wh = Math.min(win, h);
  const invN = 1 / (ww * wh);
  let ssimSum = 0, csSum = 0, count = 0;
  for (let y0 = 0; y0 <= h - wh; y0 += Math.max(1, step >> 1)) {
    for (let x0 = 0; x0 <= w - ww; x0 += Math.max(1, step >> 1)) {
      let ma = 0, mb = 0;
      for (let dy = 0; dy < wh; dy++) {
        const row = (y0 + dy) * w + x0;
        for (let dx = 0; dx < ww; dx++) {
          ma += a[row + dx];
          mb += b[row + dx];
        }
      }
      ma *= invN; mb *= invN;
      let va = 0, vb = 0, cov = 0;
      for (let dy = 0; dy < wh; dy++) {
        const row = (y0 + dy) * w + x0;
        for (let dx = 0; dx < ww; dx++) {
          const da = a[row + dx] - ma;
          const db = b[row + dx] - mb;
          va += da * da;
          vb += db * db;
          cov += da * db;
        }
      }
      va *= invN; vb *= invN; cov *= invN;
      const lum = (2 * ma * mb + SSIM_C1) / (ma * ma + mb * mb + SSIM_C1);
      const cs = Math.max(0, (2 * cov + SSIM_C2) / (va + vb + SSIM_C2));
      ssimSum += lum * cs;
      csSum += cs;
      count++;
    }
  }
  return count > 0 ? { ssim: ssimSum / count, cs: csSum / count } : { ssim: 1, cs: 1 };
}

/** 5-scale MS-SSIM (Wang et al. 2003 weights). Returns `[0, 1]`. */
export function computeMsSsim(rgbaA, rgbaB, width, height) {
  const weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];
  let curA = { data: rgbaToLuma(rgbaA, width, height), width, height };
  let curB = { data: rgbaToLuma(rgbaB, width, height), width, height };

  let prod = 1;
  let weightSum = 0;
  for (let s = 0; s < weights.length; s++) {
    const isLast = s === weights.length - 1 || curA.width < 16 || curA.height < 16;
    const { ssim, cs } = ssimComponentsPlane(curA.data, curB.data, curA.width, curA.height, 8);
    const w = weights[s];
    const term = Math.max(1e-6, isLast ? ssim : cs);
    prod *= Math.pow(term, w);
    weightSum += w;
    if (isLast) break;
    curA = downsample2x(curA.data, curA.width, curA.height);
    curB = downsample2x(curB.data, curB.width, curB.height);
  }
  // Renormalize exponent if image was too small for all 5 scales.
  const score = weightSum < 0.999 ? Math.pow(prod, 1 / weightSum) : prod;
  return +Math.max(0, Math.min(1, score)).toFixed(5);
}

/**
 * 16x16 Spatial Tile-Grid SSIM (256 tiles) computed per-channel (min of R/G/B/Luma SSIM per tile)
 * so both chroma-only breaks (e.g. bright red error tile matching background luma) and structural
 * breaks covering even 1% of the viewport drop p5 / worst-tile SSIM immediately.
 */
export function computeTileGridSsim(rgbaA, rgbaB, width, height, gridCols = 16, gridRows = 16) {
  const tiles = [];
  for (let gy = 0; gy < gridRows; gy++) {
    const y0 = Math.floor((gy * height) / gridRows);
    const y1 = Math.floor(((gy + 1) * height) / gridRows);
    for (let gx = 0; gx < gridCols; gx++) {
      const x0 = Math.floor((gx * width) / gridCols);
      const x1 = Math.floor(((gx + 1) * width) / gridCols);
      const tw = Math.max(1, x1 - x0), th = Math.max(1, y1 - y0);
      const n = tw * th;

      let minChanSsim = 1;
      for (let c = 0; c < 3; c++) {
        let ma = 0, mb = 0;
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const o = (y * width + x) * 4 + c;
            ma += rgbaA[o];
            mb += rgbaB[o];
          }
        }
        ma /= n; mb /= n;
        let va = 0, vb = 0, cov = 0;
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const o = (y * width + x) * 4 + c;
            const da = rgbaA[o] - ma;
            const db = rgbaB[o] - mb;
            va += da * da; vb += db * db; cov += da * db;
          }
        }
        va /= n; vb /= n; cov /= n;
        const s = ((2 * ma * mb + SSIM_C1) * (2 * cov + SSIM_C2)) / ((ma * ma + mb * mb + SSIM_C1) * (va + vb + SSIM_C2));
        if (s < minChanSsim) minChanSsim = s;
      }
      tiles.push({ gx, gy, x: x0, y: y0, w: tw, h: th, ssim: +Math.max(0, Math.min(1, minChanSsim)).toFixed(5) });
    }
  }
  const sorted = [...tiles].sort((a, b) => a.ssim - b.ssim);
  const p1Idx = Math.max(0, Math.floor(sorted.length * 0.01));
  const p5Idx = Math.max(0, Math.floor(sorted.length * 0.05));
  return {
    grid: [gridCols, gridRows],
    min: sorted[0].ssim,
    p1: sorted[p1Idx].ssim,
    p5: sorted[p5Idx].ssim,
    median: sorted[Math.floor(sorted.length * 0.5)].ssim,
    worstTile: sorted[0],
    worstTiles: sorted.slice(0, 8),
    tiles,
  };
}

/** Sobel gradient magnitude binary edge mask with optional 1-pixel 3x3 dilation for AA/PCF tolerance. */
function sobelEdgeMask(luma, w, h, threshold = 24) {
  const mask = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w, r1 = y * w, r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const gx = -luma[r0 + x - 1] + luma[r0 + x + 1] - 2 * luma[r1 + x - 1] + 2 * luma[r1 + x + 1] - luma[r2 + x - 1] + luma[r2 + x + 1];
      const gy = -luma[r0 + x - 1] - 2 * luma[r0 + x] - luma[r0 + x + 1] + luma[r2 + x - 1] + 2 * luma[r2 + x] + luma[r2 + x + 1];
      if (Math.hypot(gx, gy) * 0.25 >= threshold) mask[r1 + x] = 1;
    }
  }
  return mask;
}

function dilate3x3(mask, w, h) {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      if (
        mask[(y - 1) * w + x - 1] || mask[(y - 1) * w + x] || mask[(y - 1) * w + x + 1] ||
        mask[y * w + x - 1] || mask[y * w + x] || mask[y * w + x + 1] ||
        mask[(y + 1) * w + x - 1] || mask[(y + 1) * w + x] || mask[(y + 1) * w + x + 1]
      ) {
        out[y * w + x] = 1;
      }
    }
  }
  return out;
}

/**
 * Sobel Edge-IoU silhouette overlap with 1px tolerance:
 *   precision = |edgesB ∩ dilate(edgesA)| / |edgesB|
 *   recall    = |edgesA ∩ dilate(edgesB)| / |edgesA|
 *   edgeIoU   = (precision * recall) / (precision + recall - precision * recall)
 * Returns `1.0` when both images have zero edges (solid clean backdrop), or `0` if only one has edges.
 */
export function computeSobelEdgeIoU(rgbaA, rgbaB, width, height, threshold = 24) {
  const lA = rgbaToLuma(rgbaA, width, height);
  const lB = rgbaToLuma(rgbaB, width, height);
  const eA = sobelEdgeMask(lA, width, height, threshold);
  const eB = sobelEdgeMask(lB, width, height, threshold);
  const dA = dilate3x3(eA, width, height);
  const dB = dilate3x3(eB, width, height);

  let countA = 0, countB = 0, hitA = 0, hitB = 0;
  const n = width * height;
  for (let i = 0; i < n; i++) {
    if (eA[i]) { countA++; if (dB[i]) hitA++; }
    if (eB[i]) { countB++; if (dA[i]) hitB++; }
  }
  if (countA === 0 && countB === 0) return { edgeIoU: 1, edgeCountRef: 0, edgeCountCand: 0 };
  if (countA === 0 || countB === 0) return { edgeIoU: 0, edgeCountRef: countA, edgeCountCand: countB };
  const recall = hitA / countA;
  const precision = hitB / countB;
  const denom = precision + recall - precision * recall;
  const iou = denom > 0 ? (precision * recall) / denom : 0;
  return {
    edgeIoU: +iou.toFixed(5),
    precision: +precision.toFixed(5),
    recall: +recall.toFixed(5),
    edgeCountRef: countA,
    edgeCountCand: countB,
  };
}

/** Sobel gradient magnitude plane normalized to `[0, 255]`. */
export function computeSobelGradientMagnitude(luma, w, h) {
  const grad = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w, r1 = y * w, r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const gx = -luma[r0 + x - 1] + luma[r0 + x + 1] - 2 * luma[r1 + x - 1] + 2 * luma[r1 + x + 1] - luma[r2 + x - 1] + luma[r2 + x + 1];
      const gy = -luma[r0 + x - 1] - 2 * luma[r0 + x] - luma[r0 + x + 1] + luma[r2 + x - 1] + 2 * luma[r2 + x] + luma[r2 + x + 1];
      grad[r1 + x] = Math.min(255, Math.hypot(gx, gy) * 0.25);
    }
  }
  return grad;
}

/**
 * Structural Edge-Gradient SSIM for Dual-Oracle Gate 3 (`oracle: 'native-cinema'`).
 * Normalizes each image's Sobel gradient magnitude plane by its own RMS energy so global
 * exposure / AgX tone-curve upgrades remain invariant while geometric shifts, wrong FOV,
 * flipped Y, or missing objects drop the score immediately.
 */
export function computeEdgeGradientSsim(rgbaA, rgbaB, width, height) {
  const lA = rgbaToLuma(rgbaA, width, height);
  const lB = rgbaToLuma(rgbaB, width, height);
  const gA = computeSobelGradientMagnitude(lA, width, height);
  const gB = computeSobelGradientMagnitude(lB, width, height);

  const n = width * height;
  let sqA = 0, sqB = 0;
  for (let i = 0; i < n; i++) {
    sqA += gA[i] * gA[i];
    sqB += gB[i] * gB[i];
  }
  const rmsA = Math.sqrt(sqA / Math.max(1, n));
  const rmsB = Math.sqrt(sqB / Math.max(1, n));
  if (rmsA < 0.25 && rmsB < 0.25) return 1;
  if (rmsA < 0.25 || rmsB < 0.25) return 0;

  // Normalize gradient energy so pure contrast/tonemapping shifts stay aligned, while
  // preserving true structural edge geometry across scales.
  const normA = new Float32Array(n);
  const normB = new Float32Array(n);
  const scaleA = 32 / rmsA;
  const scaleB = 32 / rmsB;
  for (let i = 0; i < n; i++) {
    normA[i] = Math.min(255, gA[i] * scaleA);
    normB[i] = Math.min(255, gB[i] * scaleB);
  }
  const { ssim } = ssimComponentsPlane(normA, normB, width, height, 8);
  return +Math.max(0, Math.min(1, ssim)).toFixed(5);
}

/**
 * Geometric Silhouette IoU with 1px morphological tolerance for Dual-Oracle Gate 3 (`native-cinema`).
 * Uses alpha mask when transparent, solid backdrop foreground mask when a uniform studio backdrop
 * is detected around the image border, and Sobel structural edge-contour IoU on full-bleed worlds.
 */
export function computeSilhouetteIoU(rgbaA, rgbaB, width, height, { edgeThreshold = 24, backdropStdMax = 6, backdropDiffMin = 14 } = {}) {
  const n = width * height;
  const edgeRes = computeSobelEdgeIoU(rgbaA, rgbaB, width, height, edgeThreshold);

  const maskIoUWith1pxTol = (mA, mB) => {
    const dA = dilate3x3(mA, width, height);
    const dB = dilate3x3(mB, width, height);
    let cA = 0, cB = 0, hA = 0, hB = 0;
    for (let i = 0; i < n; i++) {
      if (mA[i]) { cA++; if (dB[i]) hA++; }
      if (mB[i]) { cB++; if (dA[i]) hB++; }
    }
    if (cA === 0 && cB === 0) return 1;
    if (cA === 0 || cB === 0) return 0;
    const rec = hA / cA;
    const prec = hB / cB;
    const denom = prec + rec - prec * rec;
    return denom > 0 ? +((prec * rec) / denom).toFixed(5) : 0;
  };

  // 1. Alpha transparency silhouette (e.g. Studio transparent canvas)
  let hasAlphaA = false, hasAlphaB = false;
  for (let i = 0; i < n; i++) {
    if (rgbaA[i * 4 + 3] < 250) hasAlphaA = true;
    if (rgbaB[i * 4 + 3] < 250) hasAlphaB = true;
  }
  if (hasAlphaA || hasAlphaB) {
    const mA = new Uint8Array(n);
    const mB = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (rgbaA[i * 4 + 3] >= 16) mA[i] = 1;
      if (rgbaB[i * 4 + 3] >= 16) mB[i] = 1;
    }
    const fgMaskIoU = maskIoUWith1pxTol(mA, mB);
    return { silhouetteIoU: fgMaskIoU, mode: 'alpha', fgMaskIoU, edgeIoU: edgeRes.edgeIoU };
  }

  // 2. Uniform border backdrop detection (studio/product viewport with solid clear color)
  const borderStats = (rgba) => {
    let rSum = 0, gSum = 0, bSum = 0, cnt = 0;
    for (let x = 0; x < width; x++) {
      for (const y of [0, height - 1]) {
        const o = (y * width + x) * 4;
        rSum += rgba[o]; gSum += rgba[o + 1]; bSum += rgba[o + 2]; cnt++;
      }
    }
    for (let y = 1; y < height - 1; y++) {
      for (const x of [0, width - 1]) {
        const o = (y * width + x) * 4;
        rSum += rgba[o]; gSum += rgba[o + 1]; bSum += rgba[o + 2]; cnt++;
      }
    }
    const mr = rSum / cnt, mg = gSum / cnt, mb = bSum / cnt;
    let varSum = 0;
    for (let x = 0; x < width; x++) {
      for (const y of [0, height - 1]) {
        const o = (y * width + x) * 4;
        varSum += (rgba[o] - mr) ** 2 + (rgba[o + 1] - mg) ** 2 + (rgba[o + 2] - mb) ** 2;
      }
    }
    for (let y = 1; y < height - 1; y++) {
      for (const x of [0, width - 1]) {
        const o = (y * width + x) * 4;
        varSum += (rgba[o] - mr) ** 2 + (rgba[o + 1] - mg) ** 2 + (rgba[o + 2] - mb) ** 2;
      }
    }
    return { mr, mg, mb, std: Math.sqrt(varSum / (cnt * 3)) };
  };
  const bsA = borderStats(rgbaA);
  const bsB = borderStats(rgbaB);
  if (bsA.std <= backdropStdMax && bsB.std <= backdropStdMax) {
    const mA = new Uint8Array(n);
    const mB = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      const dA = Math.abs(rgbaA[o] - bsA.mr) + Math.abs(rgbaA[o + 1] - bsA.mg) + Math.abs(rgbaA[o + 2] - bsA.mb);
      const dB = Math.abs(rgbaB[o] - bsB.mr) + Math.abs(rgbaB[o + 1] - bsB.mg) + Math.abs(rgbaB[o + 2] - bsB.mb);
      if (dA >= backdropDiffMin * 3) mA[i] = 1;
      if (dB >= backdropDiffMin * 3) mB[i] = 1;
    }
    const fgMaskIoU = maskIoUWith1pxTol(mA, mB);
    return { silhouetteIoU: fgMaskIoU, mode: 'backdrop', fgMaskIoU, edgeIoU: edgeRes.edgeIoU };
  }

  // 3. Full-bleed world scene: structural contour overlap
  return { silhouetteIoU: edgeRes.edgeIoU, mode: 'edge-contour', fgMaskIoU: null, edgeIoU: edgeRes.edgeIoU };
}

/**
 * Per-quadrant radiometric & chromaticity sanity check + 16x16 black/clipped/NaN anomaly block detector.
 */
export function computeQuadrantRadiometry(rgbaA, rgbaB, width, height) {
  const halfW = Math.max(1, width >> 1);
  const halfH = Math.max(1, height >> 1);
  const defs = [
    { name: 'TL', x0: 0, y0: 0, x1: halfW, y1: halfH },
    { name: 'TR', x0: halfW, y0: 0, x1: width, y1: halfH },
    { name: 'BL', x0: 0, y0: halfH, x1: halfW, y1: height },
    { name: 'BR', x0: halfW, y0: halfH, x1: width, y1: height },
  ];

  let maxLumaRelDelta = 0;
  let maxChromaDelta = 0;
  let nonFinitePixels = 0;
  const quadrants = [];

  for (const q of defs) {
    let rA = 0, gA = 0, bA = 0, lA = 0;
    let rB = 0, gB = 0, bB = 0, lB = 0;
    let cnt = 0;
    for (let y = q.y0; y < q.y1; y++) {
      for (let x = q.x0; x < q.x1; x++) {
        const o = (y * width + x) * 4;
        const ar = rgbaA[o], ag = rgbaA[o + 1], ab = rgbaA[o + 2];
        const br = rgbaB[o], bg = rgbaB[o + 1], bb = rgbaB[o + 2];
        if (!Number.isFinite(br) || !Number.isFinite(bg) || !Number.isFinite(bb)) {
          nonFinitePixels++;
          continue;
        }
        rA += ar; gA += ag; bA += ab;
        lA += 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
        rB += br; gB += bg; bB += bb;
        lB += 0.2126 * br + 0.7152 * bg + 0.0722 * bb;
        cnt++;
      }
    }
    const inv = 1 / Math.max(1, cnt);
    const meanLumaRef = lA * inv;
    const meanLumaCand = lB * inv;
    const lumaRelDelta = Math.abs(meanLumaCand - meanLumaRef) / Math.max(meanLumaRef, 24);
    const sumA = Math.max(1e-3, (rA + gA + bA) * inv);
    const sumB = Math.max(1e-3, (rB + gB + bB) * inv);
    const cRef = [(rA * inv) / sumA, (gA * inv) / sumA, (bA * inv) / sumA];
    const cCand = [(rB * inv) / sumB, (gB * inv) / sumB, (bB * inv) / sumB];
    const chromaDelta = Math.max(
      Math.abs(cCand[0] - cRef[0]),
      Math.abs(cCand[1] - cRef[1]),
      Math.abs(cCand[2] - cRef[2]),
    );
    if (lumaRelDelta > maxLumaRelDelta) maxLumaRelDelta = lumaRelDelta;
    if (chromaDelta > maxChromaDelta) maxChromaDelta = chromaDelta;
    quadrants.push({
      name: q.name,
      meanLumaRef: +meanLumaRef.toFixed(2),
      meanLumaCand: +meanLumaCand.toFixed(2),
      lumaRelDelta: +lumaRelDelta.toFixed(4),
      chromaDelta: +chromaDelta.toFixed(4),
    });
  }

  // 16x16 block anomaly scan: catches missing/pure-black tile blocks or blown-out firefly blocks
  const grid = 16;
  let blackAnomalyBlocks = 0;
  let clippedAnomalyBlocks = 0;
  for (let gy = 0; gy < grid; gy++) {
    const y0 = Math.floor((gy * height) / grid);
    const y1 = Math.floor(((gy + 1) * height) / grid);
    for (let gx = 0; gx < grid; gx++) {
      const x0 = Math.floor((gx * width) / grid);
      const x1 = Math.floor(((gx + 1) * width) / grid);
      let refSum = 0, candSum = 0, candMax = 0, cnt = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const o = (y * width + x) * 4;
          const lr = 0.2126 * rgbaA[o] + 0.7152 * rgbaA[o + 1] + 0.0722 * rgbaA[o + 2];
          const lc = 0.2126 * rgbaB[o] + 0.7152 * rgbaB[o + 1] + 0.0722 * rgbaB[o + 2];
          refSum += lr; candSum += lc;
          if (lc > candMax) candMax = lc;
          cnt++;
        }
      }
      if (cnt === 0) continue;
      const refMean = refSum / cnt;
      const candMean = candSum / cnt;
      if (candMax < 3 && refMean > 20) blackAnomalyBlocks++;
      if (candMean > 250 && refMean < 200) clippedAnomalyBlocks++;
    }
  }

  return {
    quadrants,
    maxLumaRelDelta: +maxLumaRelDelta.toFixed(4),
    maxChromaDelta: +maxChromaDelta.toFixed(4),
    blackAnomalyBlocks,
    clippedAnomalyBlocks,
    nonFinitePixels,
  };
}

/** Radiometric health check for a single RGBA8 frame (catches pure-black, flat-blank, NaN/Inf floats). */
export function analyzeRadiometry(rgba, width, height) {
  const n = width * height;
  let sum = 0, sumSq = 0, minL = 255, maxL = 0, nonFinite = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const r = rgba[o], g = rgba[o + 1], b = rgba[o + 2];
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) { nonFinite++; continue; }
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sum += l; sumSq += l * l;
    if (l < minL) minL = l;
    if (l > maxL) maxL = l;
  }
  const mean = sum / Math.max(1, n - nonFinite);
  const variance = Math.max(0, sumSq / Math.max(1, n - nonFinite) - mean * mean);
  const std = Math.sqrt(variance);
  return {
    meanLuma: +mean.toFixed(2),
    lumaStd: +std.toFixed(2),
    minLuma: +minL.toFixed(1),
    maxLuma: +maxL.toFixed(1),
    pureBlack: maxL < 3,
    flatBlank: std < 0.5,
    nonFinitePixels: nonFinite,
  };
}

/** Motion liveness delta between two frames (`t0` vs `t1`). */
export function computeMotionDelta(rgba0, rgba1, width, height, pixelThreshold = 4) {
  const n = width * height;
  let l1Sum = 0, changed = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const d = (Math.abs(rgba0[o] - rgba1[o]) + Math.abs(rgba0[o + 1] - rgba1[o + 1]) + Math.abs(rgba0[o + 2] - rgba1[o + 2])) / 3;
    l1Sum += d;
    if (d >= pixelThreshold) changed++;
  }
  const meanL1 = l1Sum / n;
  return {
    meanL1: +meanL1.toFixed(4),
    changedPixels: changed,
    changedPct: +((changed / n) * 100).toFixed(3),
    alive: meanL1 > 0.05 && changed >= 16,
  };
}

// ============================================================================
// 4. Unified Gate 3 Comparison & 4-Panel Visual Diff PNG Generator
// ============================================================================

export const DEFAULT_GATE3_THRESHOLDS = Object.freeze({
  msSsimMin: 0.92,
  medianDeltaEMax: 3.0,
  tileP5SsimMin: 0.80,
  tileMinSsimMin: 0.50,
  edgeIoUMin: 0.90,
});

export const DEFAULT_NATIVE_CINEMA_THRESHOLDS = Object.freeze({
  edgeGradientSsimMin: 0.970,
  silhouetteIoUMin: 0.985,
  quadrantLumaRelDeltaMax: 0.12,
  quadrantChromaDeltaMax: 0.12,
  msSsimMin: 0.90,
  maxBlackAnomalyBlocks: 0,
  maxClippedAnomalyBlocks: 0,
});

/**
 * Dual-Oracle Gate 3 (`oracle: 'native-cinema'`) evaluator for true native `--mode migrate` ports:
 * Locks geometric/camera/silhouette fidelity via Edge-Gradient SSIM (`>= 0.970`) + Silhouette IoU (`>= 0.985`),
 * per-quadrant radiometric/chromaticity bounds (`<= 12%`), zero black/clipped/NaN anomaly blocks, and
 * perceptual MS-SSIM (`>= 0.90` default, configurable to `>= 0.96` on static architectural views).
 */
export function evaluateNativeCinemaOracle(refRgba, candRgba, width, height, thresholds = DEFAULT_NATIVE_CINEMA_THRESHOLDS) {
  const t = { ...DEFAULT_NATIVE_CINEMA_THRESHOLDS, ...thresholds };
  const msSsim = computeMsSsim(refRgba, candRgba, width, height);
  const edgeGradientSsim = computeEdgeGradientSsim(refRgba, candRgba, width, height);
  const silhouette = computeSilhouetteIoU(refRgba, candRgba, width, height);
  const quadrants = computeQuadrantRadiometry(refRgba, candRgba, width, height);
  const deltaE = computeDeltaE2000(refRgba, candRgba, width, height);
  const tileGrid = computeTileGridSsim(refRgba, candRgba, width, height, 16, 16);
  const refRad = analyzeRadiometry(refRgba, width, height);
  const candRad = analyzeRadiometry(candRgba, width, height);

  const checks = {
    edgeGradientSsim: edgeGradientSsim >= t.edgeGradientSsimMin,
    silhouetteIoU: silhouette.silhouetteIoU >= t.silhouetteIoUMin,
    quadrantLuma: quadrants.maxLumaRelDelta <= t.quadrantLumaRelDeltaMax,
    quadrantChroma: quadrants.maxChromaDelta <= t.quadrantChromaDeltaMax,
    msSsim: msSsim >= t.msSsimMin,
    zeroBlackBlocks: quadrants.blackAnomalyBlocks <= t.maxBlackAnomalyBlocks,
    zeroClippedBlocks: quadrants.clippedAnomalyBlocks <= t.maxClippedAnomalyBlocks,
    radiometry: !candRad.pureBlack && !candRad.flatBlank && candRad.nonFinitePixels === 0 && quadrants.nonFinitePixels === 0,
  };
  const missedChecks = Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k);

  return {
    pass: missedChecks.length === 0,
    oracle: 'native-cinema',
    thresholds: t,
    checks,
    missedChecks,
    msSsim,
    edgeGradientSsim,
    silhouette,
    quadrants,
    deltaE: { mean: deltaE.mean, median: deltaE.median, p95: deltaE.p95, max: deltaE.max },
    tileGrid: { grid: tileGrid.grid, min: tileGrid.min, p1: tileGrid.p1, p5: tileGrid.p5, median: tileGrid.median, worstTile: tileGrid.worstTile, worstTiles: tileGrid.worstTiles },
    edge: { edgeIoU: silhouette.edgeIoU, silhouetteIoU: silhouette.silhouetteIoU, edgeGradientSsim },
    radiometry: { ref: refRad, cand: candRad },
    _deltaEMap: deltaE.map,
  };
}

/** Run Carbon-audited Gate 3 visual oracles (`parity-1to1` default, or `native-cinema` via `thresholds.oracle`). */
export function evaluateVisualParity(refRgba, candRgba, width, height, thresholds = DEFAULT_GATE3_THRESHOLDS) {
  if (thresholds && thresholds.oracle === 'native-cinema') {
    const { oracle: _o, ...rest } = thresholds;
    return evaluateNativeCinemaOracle(refRgba, candRgba, width, height, rest);
  }
  const t = { ...DEFAULT_GATE3_THRESHOLDS, ...thresholds };
  const msSsim = computeMsSsim(refRgba, candRgba, width, height);
  const deltaE = computeDeltaE2000(refRgba, candRgba, width, height);
  const tileGrid = computeTileGridSsim(refRgba, candRgba, width, height, 16, 16);
  const edge = computeSobelEdgeIoU(refRgba, candRgba, width, height);
  const refRad = analyzeRadiometry(refRgba, width, height);
  const candRad = analyzeRadiometry(candRgba, width, height);

  const checks = {
    msSsim: msSsim >= t.msSsimMin,
    medianDeltaE: deltaE.median <= t.medianDeltaEMax,
    tileP5Ssim: tileGrid.p5 >= t.tileP5SsimMin,
    tileMinSsim: tileGrid.min >= t.tileMinSsimMin,
    edgeIoU: edge.edgeIoU >= t.edgeIoUMin,
    radiometry: !candRad.pureBlack && !candRad.flatBlank && candRad.nonFinitePixels === 0,
  };
  const pass = Object.values(checks).every(Boolean);

  return {
    pass,
    oracle: 'parity-1to1',
    thresholds: t,
    checks,
    msSsim,
    deltaE: { mean: deltaE.mean, median: deltaE.median, p95: deltaE.p95, max: deltaE.max },
    tileGrid: { grid: tileGrid.grid, min: tileGrid.min, p1: tileGrid.p1, p5: tileGrid.p5, median: tileGrid.median, worstTile: tileGrid.worstTile, worstTiles: tileGrid.worstTiles },
    edge,
    radiometry: { ref: refRad, cand: candRad },
    _deltaEMap: deltaE.map,
  };
}

function infernoColor(t) {
  const x = Math.max(0, Math.min(1, t));
  // Compact 5-stop Inferno perceptual ramp (black -> indigo -> crimson -> orange -> bright yellow)
  const stops = [
    [0.00, 10, 8, 22],
    [0.25, 87, 16, 110],
    [0.50, 188, 55, 84],
    [0.75, 249, 142, 9],
    [1.00, 252, 255, 164],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    if (x <= stops[i + 1][0]) {
      const f = (x - stops[i][0]) / (stops[i + 1][0] - stops[i][0]);
      return [
        Math.round(stops[i][1] + (stops[i + 1][1] - stops[i][1]) * f),
        Math.round(stops[i][2] + (stops[i + 1][2] - stops[i][2]) * f),
        Math.round(stops[i][3] + (stops[i + 1][3] - stops[i][3]) * f),
      ];
    }
  }
  return [252, 255, 164];
}

function drawRectOutline(rgba, W, H, x0, y0, rw, rh, r, g, b, thickness = 2) {
  for (let t = 0; t < thickness; t++) {
    for (let x = x0 + t; x < x0 + rw - t; x++) {
      for (const y of [y0 + t, y0 + rh - 1 - t]) {
        if (x >= 0 && x < W && y >= 0 && y < H) {
          const o = (y * W + x) * 4;
          rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255;
        }
      }
    }
    for (let y = y0 + t; y < y0 + rh - t; y++) {
      for (const x of [x0 + t, x0 + rw - 1 - t]) {
        if (x >= 0 && x < W && y >= 0 && y < H) {
          const o = (y * W + x) * 4;
          rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255;
        }
      }
    }
  }
}

/**
 * Generate a 4-panel horizontal side-by-side comparison PNG:
 *   [0] Reference Three.js | [1] Candidate Gelatin | [2] Amplified dE2000 Heatmap (max=15) | [3] Worst-Tile Box Overlay
 */
export function renderComparisonPng(refRgba, candRgba, width, height, parityReport) {
  const outW = width * 4;
  const outH = height;
  const out = new Uint8Array(outW * outH * 4);
  const deMap = parityReport._deltaEMap ?? computeDeltaE2000(refRgba, candRgba, width, height).map;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const si = (y * width + x) * 4;
      // Panel 0: Reference
      const d0 = (y * outW + x) * 4;
      out[d0] = refRgba[si]; out[d0 + 1] = refRgba[si + 1]; out[d0 + 2] = refRgba[si + 2]; out[d0 + 3] = 255;
      // Panel 1: Candidate
      const d1 = (y * outW + width + x) * 4;
      out[d1] = candRgba[si]; out[d1 + 1] = candRgba[si + 1]; out[d1 + 2] = candRgba[si + 2]; out[d1 + 3] = 255;
      // Panel 2: Amplified dE2000 heatmap (0..15 mapped to Inferno)
      const [hr, hg, hb] = infernoColor(deMap[y * width + x] / 15.0);
      const d2 = (y * outW + width * 2 + x) * 4;
      out[d2] = hr; out[d2 + 1] = hg; out[d2 + 2] = hb; out[d2 + 3] = 255;
      // Panel 3: Candidate copy for worst-tile overlay
      const d3 = (y * outW + width * 3 + x) * 4;
      out[d3] = candRgba[si]; out[d3 + 1] = candRgba[si + 1]; out[d3 + 2] = candRgba[si + 2]; out[d3 + 3] = 255;
    }
  }

  // Highlight any failing tiles (< threshold) in red, and the single worst tile in bright yellow/red
  const worstList = parityReport.tileGrid?.worstTiles ?? [];
  const lim = parityReport.thresholds?.tileP5SsimMin ?? 0.8;
  for (let i = worstList.length - 1; i >= 0; i--) {
    const tile = worstList[i];
    if (i === 0 || tile.ssim < lim) {
      const isWorst = i === 0;
      drawRectOutline(out, outW, outH, width * 3 + tile.x, tile.y, tile.w, tile.h, 255, isWorst ? 40 : 180, isWorst ? 40 : 0, isWorst ? 2 : 1);
    }
  }

  // Subtle 1px dark vertical separators between panels
  for (let p = 1; p < 4; p++) {
    const sx = p * width;
    for (let y = 0; y < outH; y++) {
      const o = (y * outW + sx) * 4;
      out[o] = 30; out[o + 1] = 41; out[o + 2] = 59; out[o + 3] = 255;
    }
  }

  return encodePNG(out, outW, outH);
}

// ============================================================================
// 5. Honest GPU/CPU Timing Summaries & Hard Error + Visual Audit Gate
// ============================================================================

const SHADER_ERROR_RE = /(?:GLSL\s*->\s*WGSL|UnknownVariable|shader\s*(?:compile|compilation|validation)\s*(?:error|failed)|WGSL\s*(?:error|validation)|Tint|Naga|INVALID_OPERATION|INVALID_VALUE|program\s*link\s*failed)/i;

/** Summarize an array of finite non-negative timing samples (ms). */
export function summarizeTimingSamples(samples) {
  const clean = (samples ?? []).filter((v) => Number.isFinite(v) && v >= 0).sort((a, b) => a - b);
  if (clean.length === 0) {
    return { count: 0, median: null, p95: null, p99: null, mean: null, min: null, max: null };
  }
  const pct = (p) => {
    const idx = (clean.length - 1) * p;
    const lo = Math.floor(idx);
    const hi = Math.min(clean.length - 1, Math.ceil(idx));
    const frac = idx - lo;
    return clean[lo] + (clean[hi] - clean[lo]) * frac;
  };
  const mean = clean.reduce((s, v) => s + v, 0) / clean.length;
  return {
    count: clean.length,
    median: +pct(0.50).toFixed(3),
    p95: +pct(0.95).toFixed(3),
    p99: +pct(0.99).toFixed(3),
    mean: +mean.toFixed(3),
    min: +clean[0].toFixed(3),
    max: +clean[clean.length - 1].toFixed(3),
  };
}

/** Count consecutive frame-to-frame intervals strictly exceeding `thresholdMs` (default 25 ms). */
export function countIntervalsOver(timestampsMs, thresholdMs = 25) {
  if (!Array.isArray(timestampsMs) || timestampsMs.length < 2) return 0;
  let over = 0;
  for (let i = 1; i < timestampsMs.length; i++) {
    const dt = timestampsMs[i] - timestampsMs[i - 1];
    if (Number.isFinite(dt) && dt > thresholdMs) over++;
  }
  return over;
}

/** Classify collected console/page/WebGPU error records and detect shader compile failures. */
export function classifyAuditErrors(errors = []) {
  const list = Array.isArray(errors) ? errors : [];
  const normalized = list.map((e) => (typeof e === 'string'
    ? { type: 'error', text: e }
    : { type: String(e?.type || 'error'), text: String(e?.text || e?.message || '') }));
  const shaderErrors = normalized.filter((e) => e.type === 'shader-error' || SHADER_ERROR_RE.test(e.text));
  const webgpuErrors = normalized.filter((e) => e.type === 'webgpu-uncaptured');
  const consoleErrors = normalized.filter((e) => e.type === 'console.error' || e.type === 'console.assert');
  const pageErrors = normalized.filter((e) => e.type === 'exception' || e.type === 'window-error' || e.type === 'unhandledrejection' || e.type === 'browser-log' || e.type === 'raf-step-error');
  return {
    total: normalized.length,
    zeroErrors: normalized.length === 0,
    shaderErrorCount: shaderErrors.length,
    webgpuErrorCount: webgpuErrors.length,
    consoleErrorCount: consoleErrors.length,
    pageErrorCount: pageErrors.length,
    errors: normalized,
    shaderErrors,
  };
}

/**
 * Hard Gate 2/3 visual + zero-error audit verdict.
 * Never passes a view when ANY console, page, shader, or WebGPU error was logged — even if pixels match!
 */
export function evaluateAuditGate({
  visual,
  errors = [],
  webgpuUncapturedErrors = [],
  oracle = visual?.oracle ?? 'parity-1to1',
  thresholds = oracle === 'native-cinema' ? DEFAULT_NATIVE_CINEMA_THRESHOLDS : DEFAULT_GATE3_THRESHOLDS,
} = {}) {
  const mergedErrors = [
    ...(Array.isArray(errors) ? errors : []),
    ...(Array.isArray(webgpuUncapturedErrors) ? webgpuUncapturedErrors.map((e) => (
      typeof e === 'string' ? { type: 'webgpu-uncaptured', text: e } : e
    )) : []),
  ];
  const errSummary = classifyAuditErrors(mergedErrors);

  if (oracle === 'native-cinema') {
    const t = { ...DEFAULT_NATIVE_CINEMA_THRESHOLDS, ...thresholds };
    const candRad = visual?.radiometry?.cand ?? null;
    const radiometryOk = visual?.checks?.radiometry ?? Boolean(candRad && !candRad.pureBlack && !candRad.flatBlank && candRad.nonFinitePixels === 0);
    const checks = {
      edgeGradientSsim: (visual?.edgeGradientSsim ?? visual?.edge?.edgeGradientSsim ?? 0) >= t.edgeGradientSsimMin,
      silhouetteIoU: (visual?.silhouette?.silhouetteIoU ?? visual?.edge?.silhouetteIoU ?? 0) >= t.silhouetteIoUMin,
      quadrantLuma: (visual?.quadrants?.maxLumaRelDelta ?? Infinity) <= t.quadrantLumaRelDeltaMax,
      quadrantChroma: (visual?.quadrants?.maxChromaDelta ?? Infinity) <= t.quadrantChromaDeltaMax,
      msSsim: (visual?.msSsim ?? 0) >= t.msSsimMin,
      zeroBlackBlocks: (visual?.quadrants?.blackAnomalyBlocks ?? 0) <= t.maxBlackAnomalyBlocks,
      zeroClippedBlocks: (visual?.quadrants?.clippedAnomalyBlocks ?? 0) <= t.maxClippedAnomalyBlocks,
      radiometry: radiometryOk,
      zeroErrors: errSummary.zeroErrors,
      zeroShaderErrors: errSummary.shaderErrorCount === 0,
      zeroWebgpuErrors: errSummary.webgpuErrorCount === 0,
    };
    const missedChecks = Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k);
    return {
      pass: missedChecks.length === 0,
      oracle: 'native-cinema',
      checks,
      missedChecks,
      thresholds: t,
      errorSummary: errSummary,
    };
  }

  const t = { ...DEFAULT_GATE3_THRESHOLDS, ...thresholds };
  const msSsim = visual?.msSsim ?? 0;
  const medianDeltaE = visual?.deltaE?.median ?? Infinity;
  const tileP5 = visual?.tileGrid?.p5 ?? 0;
  const tileMin = visual?.tileGrid?.min ?? 0;
  const edgeIoU = visual?.edge?.edgeIoU ?? 0;
  const candRad = visual?.radiometry?.cand ?? null;
  const radiometryOk = visual?.checks?.radiometry ?? Boolean(candRad && !candRad.pureBlack && !candRad.flatBlank && candRad.nonFinitePixels === 0);

  const checks = {
    msSsim: msSsim >= t.msSsimMin,
    medianDeltaE: medianDeltaE <= t.medianDeltaEMax,
    tileP5Ssim: tileP5 >= t.tileP5SsimMin,
    tileMinSsim: tileMin >= t.tileMinSsimMin,
    edgeIoU: edgeIoU >= t.edgeIoUMin,
    radiometry: radiometryOk,
    zeroErrors: errSummary.zeroErrors,
    zeroShaderErrors: errSummary.shaderErrorCount === 0,
    zeroWebgpuErrors: errSummary.webgpuErrorCount === 0,
  };

  const missedChecks = Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k);
  return {
    pass: missedChecks.length === 0,
    oracle: 'parity-1to1',
    checks,
    missedChecks,
    thresholds: t,
    errorSummary: errSummary,
  };
}

/**
 * Aggregate honest per-view performance passes (`Three.js` vs `Gelatin`, e.g. ABBA `[T1, G1, G2, T2]`).
 * Strictly separates:
 *  - `batchMsPerFrame`: 48-frame back-to-back GPU batch with ONE explicit GPU fence wait (`G/T < 1` => Gelatin faster)
 *  - `singleFrameMs`: median over all individually GPU-fenced frames (48/pass = 96 across 2 passes)
 *  - `cpuSubmitMs`: median CPU elapsed time inside `render()` BEFORE explicit GPU fence wait
 *  - `pacedRaf`: browser-paced rAF throughput (`fps` incl. final GPU wait) + `intervalsOver25ms`
 * Never reports rAF wait intervals as a GPU speedup.
 */
export function evaluateHonestPerformance(refPasses = [], candPasses = []) {
  const aggregateSide = (passes) => {
    const batchPerPass = [];
    const batchCpuPerPass = [];
    const singleSamples = [];
    const cpuSamples = [];
    const fpsPerPass = [];
    const startupPerPass = [];
    let intervalsOver25ms = 0;
    let totalPacedDraws = 0;

    for (const p of passes) {
      if (Number.isFinite(p?.batchMsPerFrame)) batchPerPass.push(p.batchMsPerFrame);
      if (Number.isFinite(p?.batchCpuMsPerFrame)) batchCpuPerPass.push(p.batchCpuMsPerFrame);
      if (Array.isArray(p?.singleFrameMsSamples)) singleSamples.push(...p.singleFrameMsSamples);
      else if (Number.isFinite(p?.singleFrameMs)) singleSamples.push(p.singleFrameMs);
      if (Array.isArray(p?.cpuSubmitMsSamples)) cpuSamples.push(...p.cpuSubmitMsSamples);
      else if (Number.isFinite(p?.cpuSubmitMs)) cpuSamples.push(p.cpuSubmitMs);
      const fps = p?.pacedRaf?.fps ?? p?.fps;
      if (Number.isFinite(fps)) fpsPerPass.push(fps);
      const over = p?.pacedRaf?.intervalsOver25ms ?? p?.intervalsOver25ms;
      if (Number.isFinite(over)) intervalsOver25ms += over;
      const draws = p?.pacedRaf?.draws ?? p?.pacedDraws;
      if (Number.isFinite(draws)) totalPacedDraws += draws;
      if (Number.isFinite(p?.startupMs)) startupPerPass.push(p.startupMs);
    }

    const meanOf = (arr) => (arr.length ? +(arr.reduce((s, v) => s + v, 0) / arr.length).toFixed(3) : null);
    const singleStats = summarizeTimingSamples(singleSamples);
    const cpuStats = summarizeTimingSamples(cpuSamples);

    return {
      passCount: passes.length,
      batchMsPerFrame: meanOf(batchPerPass),
      batchMsPerPass: batchPerPass.map((v) => +v.toFixed(3)),
      batchCpuMsPerFrame: meanOf(batchCpuPerPass),
      singleFrameMs: singleStats.median,
      singleFrameStats: singleStats,
      cpuSubmitMs: cpuStats.median,
      cpuSubmitStats: cpuStats,
      pacedRaf: {
        fps: fpsPerPass.length ? +(fpsPerPass.reduce((s, v) => s + v, 0) / fpsPerPass.length).toFixed(2) : null,
        fpsPerPass: fpsPerPass.map((v) => +v.toFixed(2)),
        intervalsOver25ms,
        totalPacedDraws,
      },
      startupMs: meanOf(startupPerPass),
      startupMsPerPass: startupPerPass.map((v) => +v.toFixed(1)),
    };
  };

  const reference = aggregateSide(refPasses);
  const candidate = aggregateSide(candPasses);
  const gtBatchRatio = (reference.batchMsPerFrame > 0 && candidate.batchMsPerFrame > 0)
    ? +(candidate.batchMsPerFrame / reference.batchMsPerFrame).toFixed(3)
    : null;
  const batchSpeedup = (reference.batchMsPerFrame > 0 && candidate.batchMsPerFrame > 0)
    ? +(reference.batchMsPerFrame / candidate.batchMsPerFrame).toFixed(3)
    : null;
  const cpuSubmitRatio = (reference.cpuSubmitMs > 0 && candidate.cpuSubmitMs > 0)
    ? +(candidate.cpuSubmitMs / reference.cpuSubmitMs).toFixed(3)
    : null;
  const singleFrameRatio = (reference.singleFrameMs > 0 && candidate.singleFrameMs > 0)
    ? +(candidate.singleFrameMs / reference.singleFrameMs).toFixed(3)
    : null;

  return {
    methodology: 'honest-gpu-fenced-v2',
    reference,
    candidate,
    comparison: {
      // G/T < 1.0 means Gelatin finished the 48-frame GPU batch faster than Three.js.
      gtBatchRatio,
      batchSpeedup,
      cpuSubmitRatio,
      singleFrameRatio,
    },
  };
}
