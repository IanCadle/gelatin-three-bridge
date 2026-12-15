// `@gelatin/three-bridge/addons/libs/fflate.module.mjs`
// Drop-in pure-JS replacement for `three/addons/libs/fflate.module.js` (browser & Node safe, zero dependencies).
// Implements RFC 1951 Deflate/Inflate (stored + fixed Huffman + dynamic Huffman), RFC 1950 Zlib,
// RFC 1952 Gzip, and PKZIP (`zipSync` / `unzipSync`) with IEEE 802.3 CRC-32 and UTF-8 filename flags.

// ============================================================================
// String <-> Uint8Array Utilities
// ============================================================================

const _enc = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
const _dec = typeof TextDecoder !== 'undefined' ? new TextDecoder() : null;

export function strToU8(str, latin1 = false) {
  if (latin1 || !_enc) {
    const out = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) & 0xff;
    return out;
  }
  return _enc.encode(str);
}

export function strFromU8(dat, latin1 = false) {
  if (latin1 || !_dec) {
    let s = '';
    const chunk = 0x8000;
    for (let i = 0; i < dat.length; i += chunk) {
      s += String.fromCharCode.apply(null, dat.subarray(i, Math.min(i + chunk, dat.length)));
    }
    return s;
  }
  return _dec.decode(dat);
}

// ============================================================================
// CRC-32 (IEEE 802.3) & Adler-32
// ============================================================================

const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC32_TABLE[i] = c >>> 0;
}

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes) {
  let a = 1;
  let b = 0;
  const n = bytes.length;
  for (let i = 0; i < n; ) {
    const end = Math.min(i + 5552, n);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function toU8(input) {
  if (input instanceof Uint8Array) return input;
  if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  throw new TypeError('fflate: expected Uint8Array or ArrayBuffer');
}

// ============================================================================
// RFC 1951 Tables
// ============================================================================

const LEN_BASE = new Uint16Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]);
const LEN_EXTRA = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
]);
const DIST_BASE = new Uint16Array([
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
]);
const DIST_EXTRA = new Uint8Array([
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]);
const CL_ORDER = new Uint8Array([16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]);

const REV16 = new Uint16Array(512);
for (let i = 0; i < 512; i++) {
  let r = 0;
  let v = i;
  for (let b = 0; b < 9; b++) {
    r = (r << 1) | (v & 1);
    v >>>= 1;
  }
  REV16[i] = r;
}

function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | (code & 1);
    code >>>= 1;
  }
  return r;
}

// ============================================================================
// RFC 1951 Inflate (Stored + Fixed Huffman + Dynamic Huffman)
// ============================================================================

function buildInflateTree(lengths, count) {
  let maxBits = 0;
  const blCount = new Uint16Array(16);
  for (let i = 0; i < count; i++) {
    const l = lengths[i];
    if (l > 0) {
      blCount[l]++;
      if (l > maxBits) maxBits = l;
    }
  }
  if (maxBits === 0) {
    return { maxBits: 1, table: new Uint32Array(2) };
  }
  const nextCode = new Uint16Array(16);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const size = 1 << maxBits;
  const table = new Uint32Array(size);
  for (let sym = 0; sym < count; sym++) {
    const len = lengths[sym];
    if (len === 0) continue;
    const rev = reverseBits(nextCode[len]++, len);
    const entry = (sym << 4) | len;
    const step = 1 << len;
    for (let idx = rev; idx < size; idx += step) {
      table[idx] = entry;
    }
  }
  return { maxBits, table };
}

let _fixedLitTree = null;
let _fixedDistTree = null;
function getFixedInflateTrees() {
  if (!_fixedLitTree) {
    const litLen = new Uint8Array(288);
    litLen.fill(8, 0, 144);
    litLen.fill(9, 144, 256);
    litLen.fill(7, 256, 280);
    litLen.fill(8, 280, 288);
    _fixedLitTree = buildInflateTree(litLen, 288);
    const distLen = new Uint8Array(32).fill(5);
    _fixedDistTree = buildInflateTree(distLen, 32);
  }
  return { litTree: _fixedLitTree, distTree: _fixedDistTree };
}

export function inflateSync(data, opts = {}) {
  const src = toU8(data);
  const srcLen = src.length;
  let bytePos = 0;
  let bitBuf = 0;
  let bitCount = 0;

  const fillBits = (need) => {
    while (bitCount < need && bytePos < srcLen) {
      bitBuf |= src[bytePos++] << bitCount;
      bitCount += 8;
    }
  };
  const readBits = (n) => {
    if (n === 0) return 0;
    fillBits(n);
    const v = bitBuf & ((1 << n) - 1);
    bitBuf >>>= n;
    bitCount -= n;
    return v;
  };
  const decodeSym = (tree) => {
    fillBits(tree.maxBits);
    const entry = tree.table[bitBuf & ((1 << tree.maxBits) - 1)];
    const len = entry & 0xf;
    if (len === 0) throw new Error('fflate: invalid Huffman code');
    bitBuf >>>= len;
    bitCount -= len;
    return entry >>> 4;
  };

  let out = opts.out ? toU8(opts.out) : new Uint8Array(Math.max(256, srcLen * 3));
  let outPos = 0;
  const ensureOut = (extra) => {
    if (outPos + extra <= out.length) return;
    let nextLen = out.length;
    while (nextLen < outPos + extra) nextLen *= 2;
    const grown = new Uint8Array(nextLen);
    grown.set(out.subarray(0, outPos));
    out = grown;
  };

  let bfinal = 0;
  while (!bfinal) {
    bfinal = readBits(1);
    const btype = readBits(2);
    if (btype === 0) {
      // Align to next byte boundary
      const discard = bitCount & 7;
      if (discard) {
        bitBuf >>>= discard;
        bitCount -= discard;
      }
      // Put back any whole buffered bytes
      const backBytes = bitCount >>> 3;
      bytePos -= backBytes;
      bitBuf = 0;
      bitCount = 0;
      if (bytePos + 4 > srcLen) throw new Error('fflate: truncated stored block');
      const len = src[bytePos] | (src[bytePos + 1] << 8);
      const nlen = src[bytePos + 2] | (src[bytePos + 3] << 8);
      bytePos += 4;
      if ((len ^ 0xffff) !== nlen) throw new Error('fflate: invalid stored block length');
      if (bytePos + len > srcLen) throw new Error('fflate: stored block exceeds input');
      ensureOut(len);
      out.set(src.subarray(bytePos, bytePos + len), outPos);
      bytePos += len;
      outPos += len;
    } else if (btype === 1 || btype === 2) {
      let litTree;
      let distTree;
      if (btype === 1) {
        ({ litTree, distTree } = getFixedInflateTrees());
      } else {
        const hlit = readBits(5) + 257;
        const hdist = readBits(5) + 1;
        const hclen = readBits(4) + 4;
        const clLens = new Uint8Array(19);
        for (let i = 0; i < hclen; i++) clLens[CL_ORDER[i]] = readBits(3);
        const clTree = buildInflateTree(clLens, 19);
        const total = hlit + hdist;
        const lens = new Uint8Array(total);
        for (let i = 0; i < total; ) {
          const sym = decodeSym(clTree);
          if (sym < 16) {
            lens[i++] = sym;
          } else if (sym === 16) {
            if (i === 0) throw new Error('fflate: invalid repeat code');
            const rep = readBits(2) + 3;
            const prev = lens[i - 1];
            for (let k = 0; k < rep && i < total; k++) lens[i++] = prev;
          } else if (sym === 17) {
            const rep = readBits(3) + 3;
            for (let k = 0; k < rep && i < total; k++) lens[i++] = 0;
          } else if (sym === 18) {
            const rep = readBits(7) + 11;
            for (let k = 0; k < rep && i < total; k++) lens[i++] = 0;
          } else {
            throw new Error('fflate: invalid code length symbol');
          }
        }
        litTree = buildInflateTree(lens.subarray(0, hlit), hlit);
        distTree = buildInflateTree(lens.subarray(hlit, total), hdist);
      }

      for (;;) {
        const sym = decodeSym(litTree);
        if (sym < 256) {
          ensureOut(1);
          out[outPos++] = sym;
        } else if (sym === 256) {
          break;
        } else {
          const li = sym - 257;
          if (li >= 29) throw new Error('fflate: invalid length symbol');
          const matchLen = LEN_BASE[li] + readBits(LEN_EXTRA[li]);
          const di = decodeSym(distTree);
          if (di >= 30) throw new Error('fflate: invalid distance symbol');
          const dist = DIST_BASE[di] + readBits(DIST_EXTRA[di]);
          if (dist > outPos) throw new Error('fflate: distance exceeds output');
          ensureOut(matchLen);
          let mSrc = outPos - dist;
          for (let m = 0; m < matchLen; m++) out[outPos++] = out[mSrc++];
        }
      }
    } else {
      throw new Error('fflate: reserved deflate block type 3');
    }
  }

  return opts.out ? out.subarray(0, outPos) : out.slice(0, outPos);
}

// ============================================================================
// RFC 1951 Deflate (Stored & LZ77 + Fixed Huffman)
// ============================================================================

const FIXED_LIT_CODES = new Uint16Array(288);
const FIXED_LIT_BITS = new Uint8Array(288);
for (let i = 0; i <= 143; i++) { FIXED_LIT_CODES[i] = reverseBits(0x30 + i, 8); FIXED_LIT_BITS[i] = 8; }
for (let i = 144; i <= 255; i++) { FIXED_LIT_CODES[i] = reverseBits(0x190 + (i - 144), 9); FIXED_LIT_BITS[i] = 9; }
for (let i = 256; i <= 279; i++) { FIXED_LIT_CODES[i] = reverseBits(i - 256, 7); FIXED_LIT_BITS[i] = 7; }
for (let i = 280; i <= 287; i++) { FIXED_LIT_CODES[i] = reverseBits(0xc0 + (i - 280), 8); FIXED_LIT_BITS[i] = 8; }

const FIXED_DIST_CODES = new Uint16Array(30);
for (let i = 0; i < 30; i++) FIXED_DIST_CODES[i] = reverseBits(i, 5);

function deflateStored(src) {
  const n = src.length;
  const numBlocks = Math.max(1, Math.ceil(n / 65535));
  const out = new Uint8Array(n + numBlocks * 5);
  let sp = 0;
  let dp = 0;
  for (let b = 0; b < numBlocks; b++) {
    const chunkLen = Math.min(65535, n - sp);
    const isFinal = b === numBlocks - 1 ? 1 : 0;
    out[dp++] = isFinal; // BFINAL=isFinal, BTYPE=00
    out[dp++] = chunkLen & 0xff;
    out[dp++] = (chunkLen >>> 8) & 0xff;
    const nlen = (~chunkLen) & 0xffff;
    out[dp++] = nlen & 0xff;
    out[dp++] = (nlen >>> 8) & 0xff;
    if (chunkLen > 0) {
      out.set(src.subarray(sp, sp + chunkLen), dp);
      sp += chunkLen;
      dp += chunkLen;
    }
  }
  return out;
}

function findLenCode(len) {
  for (let i = 28; i >= 0; i--) {
    if (len >= LEN_BASE[i]) return i;
  }
  return 0;
}

function findDistCode(dist) {
  for (let i = 29; i >= 0; i--) {
    if (dist >= DIST_BASE[i]) return i;
  }
  return 0;
}

export function deflateSync(data, opts = {}) {
  const src = toU8(data);
  const level = opts.level ?? 6;
  const n = src.length;
  if (level === 0 || n < 16) return deflateStored(src);

  // LZ77 hash-chain + RFC 1951 Fixed Huffman block
  const HASH_BITS = 15;
  const HASH_SIZE = 1 << HASH_BITS;
  const HASH_MASK = HASH_SIZE - 1;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(32768).fill(-1);
  const maxChain = level >= 7 ? 64 : level >= 4 ? 16 : 6;

  let out = new Uint8Array(Math.max(64, n + 32));
  let outPos = 0;
  let bitBuf = 0;
  let bitCount = 0;

  const ensureOut = (extra) => {
    if (outPos + extra <= out.length) return;
    const next = new Uint8Array(out.length * 2);
    next.set(out.subarray(0, outPos));
    out = next;
  };
  const writeBits = (val, nbits) => {
    bitBuf |= val << bitCount;
    bitCount += nbits;
    if (bitCount >= 16) {
      ensureOut(4);
      while (bitCount >= 8) {
        out[outPos++] = bitBuf & 0xff;
        bitBuf >>>= 8;
        bitCount -= 8;
      }
    }
  };

  // BFINAL=1, BTYPE=01 (Fixed Huffman)
  writeBits(1, 1);
  writeBits(1, 2);

  const hash3 = (p) => (((src[p] << 10) ^ (src[p + 1] << 5) ^ src[p + 2]) & HASH_MASK);

  let pos = 0;
  while (pos < n) {
    let bestLen = 0;
    let bestDist = 0;

    if (pos + 2 < n) {
      const h = hash3(pos);
      let cand = head[h];
      prev[pos & 32767] = cand;
      head[h] = pos;

      let chain = maxChain;
      const limit = Math.max(0, pos - 32768);
      while (cand >= limit && chain-- > 0) {
        if (src[cand + bestLen] === src[pos + bestLen] && src[cand] === src[pos] && src[cand + 1] === src[pos + 1] && src[cand + 2] === src[pos + 2]) {
          let mLen = 3;
          const maxLen = Math.min(258, n - pos);
          while (mLen < maxLen && src[cand + mLen] === src[pos + mLen]) mLen++;
          if (mLen > bestLen) {
            bestLen = mLen;
            bestDist = pos - cand;
            if (bestLen >= 128) break;
          }
        }
        const nextCand = prev[cand & 32767];
        if (nextCand >= cand) break;
        cand = nextCand;
      }
    }

    if (bestLen >= 3) {
      const li = findLenCode(bestLen);
      const sym = 257 + li;
      writeBits(FIXED_LIT_CODES[sym], FIXED_LIT_BITS[sym]);
      if (LEN_EXTRA[li]) writeBits(bestLen - LEN_BASE[li], LEN_EXTRA[li]);

      const di = findDistCode(bestDist);
      writeBits(FIXED_DIST_CODES[di], 5);
      if (DIST_EXTRA[di]) writeBits(bestDist - DIST_BASE[di], DIST_EXTRA[di]);

      const endMatch = pos + bestLen;
      for (let k = pos + 1; k < endMatch && k + 2 < n; k++) {
        const hk = hash3(k);
        prev[k & 32767] = head[hk];
        head[hk] = k;
      }
      pos = endMatch;
    } else {
      const lit = src[pos++];
      writeBits(FIXED_LIT_CODES[lit], FIXED_LIT_BITS[lit]);
    }
  }

  // End-of-block symbol 256
  writeBits(FIXED_LIT_CODES[256], FIXED_LIT_BITS[256]);
  ensureOut(4);
  while (bitCount > 0) {
    out[outPos++] = bitBuf & 0xff;
    bitBuf >>>= 8;
    bitCount -= 8;
  }

  const deflated = out.slice(0, outPos);
  // Fall back to stored block if data is incompressible
  const storedLen = n + Math.max(1, Math.ceil(n / 65535)) * 5;
  return deflated.length <= storedLen ? deflated : deflateStored(src);
}

// ============================================================================
// Zlib (RFC 1950) & Gzip (RFC 1952) Wrappers
// ============================================================================

export function zlibSync(data, opts = {}) {
  const src = toU8(data);
  const body = deflateSync(src, opts);
  const out = new Uint8Array(body.length + 6);
  out[0] = 0x78;
  out[1] = (opts.level ?? 6) === 0 ? 0x01 : 0x9c;
  out.set(body, 2);
  const a = adler32(src);
  const o = body.length + 2;
  out[o] = (a >>> 24) & 0xff;
  out[o + 1] = (a >>> 16) & 0xff;
  out[o + 2] = (a >>> 8) & 0xff;
  out[o + 3] = a & 0xff;
  return out;
}

export function unzlibSync(data, opts = {}) {
  const src = toU8(data);
  if (src.length < 6) throw new Error('fflate: truncated zlib stream');
  const cmf = src[0];
  const flg = src[1];
  if ((cmf & 0x0f) !== 8 || ((cmf << 8) | flg) % 31 !== 0) {
    throw new Error('fflate: invalid zlib header');
  }
  const start = (flg & 0x20) ? 6 : 2;
  return inflateSync(src.subarray(start, src.length - 4), opts);
}

export function gzipSync(data, opts = {}) {
  const src = toU8(data);
  const body = deflateSync(src, opts);
  const fname = opts.filename ? strToU8(opts.filename) : null;
  const hdrLen = 10 + (fname ? fname.length + 1 : 0);
  const out = new Uint8Array(hdrLen + body.length + 8);
  out[0] = 0x1f;
  out[1] = 0x8b;
  out[2] = 0x08;
  out[3] = fname ? 0x08 : 0x00;
  const mtime = opts.mtime ? Math.floor(Number(opts.mtime) / 1000) : 0;
  const dv = new DataView(out.buffer);
  dv.setUint32(4, mtime >>> 0, true);
  out[8] = 0;
  out[9] = 0xff;
  if (fname) {
    out.set(fname, 10);
    out[10 + fname.length] = 0;
  }
  out.set(body, hdrLen);
  const tail = hdrLen + body.length;
  dv.setUint32(tail, crc32(src), true);
  dv.setUint32(tail + 4, src.length >>> 0, true);
  return out;
}

export function gunzipSync(data, opts = {}) {
  const src = toU8(data);
  if (src.length < 18 || src[0] !== 0x1f || src[1] !== 0x8b || src[2] !== 8) {
    throw new Error('fflate: invalid gzip header');
  }
  const flg = src[3];
  let pos = 10;
  if (flg & 0x04) { // FEXTRA
    const xlen = src[pos] | (src[pos + 1] << 8);
    pos += 2 + xlen;
  }
  if (flg & 0x08) { while (pos < src.length && src[pos++] !== 0) {} } // FNAME
  if (flg & 0x10) { while (pos < src.length && src[pos++] !== 0) {} } // FCOMMENT
  if (flg & 0x02) pos += 2; // FHCRC
  return inflateSync(src.subarray(pos, src.length - 8), opts);
}

export function decompressSync(data, opts = {}) {
  const src = toU8(data);
  if (src.length >= 2 && src[0] === 0x1f && src[1] === 0x8b) return gunzipSync(src, opts);
  if (src.length >= 2 && (src[0] & 0x0f) === 8 && (((src[0] << 8) | src[1]) % 31 === 0)) return unzlibSync(src, opts);
  return inflateSync(src, opts);
}

// ============================================================================
// PKZIP Archive Writer (`zipSync`) & Reader (`unzipSync`)
// ============================================================================

function dosDateTime(dateInput) {
  const d = dateInput ? new Date(dateInput) : new Date();
  const yr = Math.max(1980, d.getFullYear()) - 1980;
  const dosDate = (yr << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  const dosTime = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >>> 1);
  return { dosDate, dosTime };
}

function flattenZipInput(obj, prefix, outEntries) {
  for (const [key, val] of Object.entries(obj)) {
    const fullName = prefix ? `${prefix}/${key}` : key;
    if (val instanceof Uint8Array || ArrayBuffer.isView(val) || val instanceof ArrayBuffer) {
      outEntries.push({ name: fullName, data: toU8(val), opts: {} });
    } else if (Array.isArray(val) && val.length >= 1) {
      outEntries.push({ name: fullName, data: toU8(val[0]), opts: val[1] || {} });
    } else if (val && typeof val === 'object') {
      flattenZipInput(val, fullName, outEntries);
    }
  }
}

export function zipSync(files, opts = {}) {
  const rawEntries = [];
  flattenZipInput(files, '', rawEntries);

  const defaultLevel = opts.level ?? 6;
  const prepared = [];
  let localTotal = 0;
  let cdTotal = 0;

  for (const item of rawEntries) {
    const nameBytes = strToU8(item.name);
    const level = item.opts.level ?? defaultLevel;
    const raw = item.data;
    const sum = crc32(raw);
    let comp = raw;
    let method = 0;
    if (level > 0 && raw.length >= 16) {
      const candidate = deflateSync(raw, { level });
      if (candidate.length < raw.length) {
        comp = candidate;
        method = 8;
      }
    }
    const { dosDate, dosTime } = dosDateTime(item.opts.mtime ?? opts.mtime);
    const localOffset = localTotal;
    localTotal += 30 + nameBytes.length + comp.length;
    cdTotal += 46 + nameBytes.length;
    prepared.push({ nameBytes, rawLen: raw.length, comp, method, sum, dosDate, dosTime, localOffset });
  }

  const totalSize = localTotal + cdTotal + 22;
  const out = new Uint8Array(totalSize);
  const dv = new DataView(out.buffer);
  let pos = 0;

  // Local file headers + payload
  for (const e of prepared) {
    dv.setUint32(pos, 0x04034b50, true);
    dv.setUint16(pos + 4, 20, true);       // version needed (2.0)
    dv.setUint16(pos + 6, 0x0800, true);   // UTF-8 filename flag
    dv.setUint16(pos + 8, e.method, true);
    dv.setUint16(pos + 10, e.dosTime, true);
    dv.setUint16(pos + 12, e.dosDate, true);
    dv.setUint32(pos + 14, e.sum, true);
    dv.setUint32(pos + 18, e.comp.length, true);
    dv.setUint32(pos + 22, e.rawLen, true);
    dv.setUint16(pos + 26, e.nameBytes.length, true);
    dv.setUint16(pos + 28, 0, true);       // extra length
    pos += 30;
    out.set(e.nameBytes, pos);
    pos += e.nameBytes.length;
    out.set(e.comp, pos);
    pos += e.comp.length;
  }

  // Central directory
  const cdStart = pos;
  for (const e of prepared) {
    dv.setUint32(pos, 0x02014b50, true);
    dv.setUint16(pos + 4, 20, true);       // version made by
    dv.setUint16(pos + 6, 20, true);       // version needed
    dv.setUint16(pos + 8, 0x0800, true);   // UTF-8 flag
    dv.setUint16(pos + 10, e.method, true);
    dv.setUint16(pos + 12, e.dosTime, true);
    dv.setUint16(pos + 14, e.dosDate, true);
    dv.setUint32(pos + 16, e.sum, true);
    dv.setUint32(pos + 20, e.comp.length, true);
    dv.setUint32(pos + 24, e.rawLen, true);
    dv.setUint16(pos + 28, e.nameBytes.length, true);
    dv.setUint16(pos + 30, 0, true);       // extra length
    dv.setUint16(pos + 32, 0, true);       // comment length
    dv.setUint16(pos + 34, 0, true);       // disk number
    dv.setUint16(pos + 36, 0, true);       // internal attrs
    dv.setUint32(pos + 38, 0, true);       // external attrs
    dv.setUint32(pos + 42, e.localOffset, true);
    pos += 46;
    out.set(e.nameBytes, pos);
    pos += e.nameBytes.length;
  }

  // End of Central Directory Record (EOCD)
  dv.setUint32(pos, 0x06054b50, true);
  dv.setUint16(pos + 4, 0, true);
  dv.setUint16(pos + 6, 0, true);
  dv.setUint16(pos + 8, prepared.length, true);
  dv.setUint16(pos + 10, prepared.length, true);
  dv.setUint32(pos + 12, cdTotal, true);
  dv.setUint32(pos + 16, cdStart, true);
  dv.setUint16(pos + 20, 0, true);

  return out;
}

export function unzipSync(data, opts = {}) {
  const src = toU8(data);
  const dv = new DataView(src.buffer, src.byteOffset, src.byteLength);

  // Locate EOCD record (scan backwards up to 65557 bytes)
  let eocd = -1;
  const minPos = Math.max(0, src.length - 65557);
  for (let i = src.length - 22; i >= minPos; i--) {
    if (dv.getUint32(i, true) === 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error('fflate: invalid ZIP (EOCD not found)');

  const count = dv.getUint16(eocd + 10, true);
  let cdPos = dv.getUint32(eocd + 16, true);
  const result = {};

  for (let i = 0; i < count; i++) {
    if (cdPos + 46 > src.length || dv.getUint32(cdPos, true) !== 0x02014b50) {
      throw new Error('fflate: corrupted ZIP central directory');
    }
    const method = dv.getUint16(cdPos + 10, true);
    const expectedCrc = dv.getUint32(cdPos + 16, true);
    const compSize = dv.getUint32(cdPos + 20, true);
    const rawSize = dv.getUint32(cdPos + 24, true);
    const nameLen = dv.getUint16(cdPos + 28, true);
    const extraLen = dv.getUint16(cdPos + 30, true);
    const commentLen = dv.getUint16(cdPos + 32, true);
    const localOff = dv.getUint32(cdPos + 42, true);
    const name = strFromU8(src.subarray(cdPos + 46, cdPos + 46 + nameLen));
    cdPos += 46 + nameLen + extraLen + commentLen;

    if (opts.filter && !opts.filter({ name, size: compSize, originalSize: rawSize, compression: method })) {
      continue;
    }
    if (localOff + 30 > src.length || dv.getUint32(localOff, true) !== 0x04034b50) {
      throw new Error('fflate: corrupted ZIP local header');
    }
    const locNameLen = dv.getUint16(localOff + 26, true);
    const locExtraLen = dv.getUint16(localOff + 28, true);
    const dataStart = localOff + 30 + locNameLen + locExtraLen;
    const compSlice = src.subarray(dataStart, dataStart + compSize);

    let unpacked;
    if (method === 0) {
      unpacked = compSlice.slice();
    } else if (method === 8) {
      unpacked = inflateSync(compSlice);
    } else {
      throw new Error(`fflate: unsupported ZIP compression method ${method}`);
    }
    if (crc32(unpacked) !== expectedCrc) {
      throw new Error(`fflate: CRC-32 mismatch for ${name}`);
    }
    result[name] = unpacked;
  }
  return result;
}

export default {
  strToU8,
  strFromU8,
  deflateSync,
  inflateSync,
  zlibSync,
  unzlibSync,
  gzipSync,
  gunzipSync,
  decompressSync,
  zipSync,
  unzipSync,
};
