// `@gelatin/three-bridge/addons/libs/zstddec.module.mjs`
// Drop-in replacement for `three/addons/libs/zstddec.module.js` (`ZSTDDecoder`).
// Pure-JS synchronous RFC 8878 Zstandard frame decoder (ported from Gelatin 4 `src/gltf/basisu.mjs`)
// with zero external dependencies and zero WASM fetch overhead.

const ZSTD_MAGIC = 0xfd2fb528;
const ZSTD_SKIP_MASK = 0xfffffff0;
const ZSTD_SKIP_MAGIC = 0x184d2a50;

const ZSTD_LL_DEFAULT = new Int8Array([
  4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
]);
const ZSTD_ML_DEFAULT = new Int8Array([
  1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
]);
const ZSTD_OF_DEFAULT = new Int8Array([
  1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
]);

const ZSTD_LL_BASE = new Int32Array([
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
  16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
]);
const ZSTD_LL_BITS = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
]);

const ZSTD_ML_BASE = new Int32Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
  19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
  35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539,
]);
const ZSTD_ML_BITS = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
]);

let zstdPredefCache = null;

function buildFseTable(norm, count, log) {
  const size = 1 << log;
  const mask = size - 1;
  const step = (size >>> 1) + (size >>> 3) + 3;
  const sym = new Uint8Array(size);
  const bits = new Uint8Array(size);
  const base = new Uint16Array(size);
  const next = new Uint16Array(count);

  let high = size;
  for (let s = 0; s < count; s++) {
    const n = norm[s];
    if (n === -1) {
      sym[--high] = s;
      next[s] = 1;
    } else if (n > 0) {
      next[s] = n;
    }
  }
  let pos = 0;
  for (let s = 0; s < count; s++) {
    const n = norm[s];
    for (let i = 0; i < n; i++) {
      sym[pos] = s;
      do { pos = (pos + step) & mask; } while (pos >= high);
    }
  }
  for (let i = 0; i < size; i++) {
    const s = sym[i];
    const ns = next[s]++;
    const nb = log - (31 - Math.clz32(ns));
    bits[i] = nb;
    base[i] = (ns << nb) - size;
  }
  return { log, sym, bits, base };
}

function makeRleFseTable(symbol) {
  return {
    log: 0,
    sym: new Uint8Array([symbol]),
    bits: new Uint8Array([0]),
    base: new Uint16Array([0]),
  };
}

function getPredefFseTables() {
  if (!zstdPredefCache) {
    zstdPredefCache = {
      ll: buildFseTable(ZSTD_LL_DEFAULT, 36, 6),
      of: buildFseTable(ZSTD_OF_DEFAULT, 29, 5),
      ml: buildFseTable(ZSTD_ML_DEFAULT, 53, 6),
    };
  }
  return zstdPredefCache;
}

function readFseDistribution(src, startPos, endPos, maxSymbol, maxLog) {
  let bitPos = 0;
  const maxBits = (endPos - startPos) * 8;
  const peek = (n) => {
    const byteOff = startPos + (bitPos >>> 3);
    const shift = bitPos & 7;
    let v = (src[byteOff] ?? 0) | ((src[byteOff + 1] ?? 0) << 8) | ((src[byteOff + 2] ?? 0) << 16) | ((src[byteOff + 3] ?? 0) << 24);
    v >>>= shift;
    return n === 32 ? (v >>> 0) : (v & ((1 << n) - 1));
  };
  const log = peek(4) + 5;
  bitPos += 4;
  if (log > maxLog) throw new Error(`zstd: FSE accuracy log ${log} exceeds ${maxLog}`);
  const norm = new Int16Array(maxSymbol + 1);
  let remaining = (1 << log) + 1;
  let threshold = 1 << log;
  let nbBits = log + 1;
  let sym = 0;
  let prevZero = false;

  while (remaining > 1 && sym <= maxSymbol) {
    if (prevZero) {
      let rep;
      do {
        rep = peek(2);
        bitPos += 2;
        sym += rep;
      } while (rep === 3);
      prevZero = false;
      if (sym > maxSymbol) break;
    }
    const maxVal = 2 * threshold - 1 - remaining;
    let val = peek(nbBits - 1);
    if (val < maxVal) {
      bitPos += nbBits - 1;
    } else {
      val = peek(nbBits);
      bitPos += nbBits;
      if (val >= threshold) val -= maxVal;
    }
    const count = val - 1;
    norm[sym++] = count;
    remaining -= count < 0 ? 1 : count;
    prevZero = count === 0;
    while (remaining < threshold) {
      nbBits--;
      threshold >>>= 1;
    }
    if (bitPos > maxBits + 8) throw new Error('zstd: truncated FSE table');
  }
  if (remaining !== 1) throw new Error('zstd: corrupted FSE distribution');
  const bytesRead = (bitPos + 7) >>> 3;
  return { table: buildFseTable(norm, sym, log), bytesRead };
}

function createBackwardBitReader(src, start, end) {
  if (end <= start) throw new Error('zstd: empty bitstream');
  const lastByte = src[end - 1];
  if (lastByte === 0) throw new Error('zstd: missing bitstream sentinel');
  const padBits = 31 - Math.clz32(lastByte);
  let remBits = (end - start - 1) * 8 + padBits;
  const readAt = (bitIndex, n) => {
    const byteOff = start + (bitIndex >>> 3);
    const shift = bitIndex & 7;
    let v = (src[byteOff] ?? 0) | ((src[byteOff + 1] ?? 0) << 8) | ((src[byteOff + 2] ?? 0) << 16) | ((src[byteOff + 3] ?? 0) << 24);
    v >>>= shift;
    if (shift + n > 32) {
      const hi = src[byteOff + 4] ?? 0;
      v = (v | (hi << (32 - shift))) >>> 0;
    }
    return n === 32 ? (v >>> 0) : (v & ((1 << n) - 1));
  };
  const read = (n) => {
    if (n === 0) return 0;
    remBits -= n;
    if (remBits < 0) {
      const avail = n + remBits;
      if (avail <= 0) return 0;
      const v = readAt(0, avail);
      return (v << (-remBits)) >>> 0;
    }
    return readAt(remBits, n);
  };
  return { read, remaining: () => remBits };
}

function buildZstdHuffman(weights, numWeights) {
  let weightSum = 0;
  for (let i = 0; i < numWeights; i++) {
    if (weights[i] > 0) weightSum += 1 << (weights[i] - 1);
  }
  const maxBits = 32 - Math.clz32(weightSum);
  if (maxBits > 11) throw new Error(`zstd: Huffman maxBits ${maxBits} > 11`);
  const left = (1 << maxBits) - weightSum;
  if (left <= 0 || (left & (left - 1)) !== 0) throw new Error('zstd: invalid Huffman weight sum');
  const lastWeight = 32 - Math.clz32(left);
  const totalSyms = numWeights + 1;
  const wArr = new Uint8Array(totalSyms);
  wArr.set(weights.subarray(0, numWeights), 0);
  wArr[numWeights] = lastWeight;

  const rankCount = new Uint16Array(maxBits + 2);
  for (let s = 0; s < totalSyms; s++) rankCount[wArr[s]]++;

  const tableSize = 1 << maxBits;
  const sym = new Uint8Array(tableSize);
  const bits = new Uint8Array(tableSize);
  const rankStart = new Uint16Array(maxBits + 2);
  let cur = 0;
  for (let w = 1; w <= maxBits; w++) {
    rankStart[w] = cur;
    cur += rankCount[w] * (1 << (w - 1));
  }
  for (let s = 0; s < totalSyms; s++) {
    const w = wArr[s];
    if (w === 0) continue;
    const len = maxBits + 1 - w;
    const span = 1 << (w - 1);
    const start = rankStart[w];
    for (let k = 0; k < span; k++) {
      sym[start + k] = s;
      bits[start + k] = len;
    }
    rankStart[w] = start + span;
  }
  return { maxBits, sym, bits };
}

function readZstdHuffmanTree(src, pos, end) {
  const hdr = src[pos++];
  const weights = new Uint8Array(256);
  let numWeights = 0;
  if (hdr >= 128) {
    numWeights = hdr - 127;
    const byteCount = (numWeights + 1) >>> 1;
    if (pos + byteCount > end) throw new Error('zstd: truncated direct Huffman weights');
    for (let i = 0; i < numWeights; i++) {
      const b = src[pos + (i >>> 1)];
      weights[i] = (i & 1) === 0 ? (b >>> 4) : (b & 0x0f);
    }
    pos += byteCount;
  } else {
    const compSize = hdr;
    const compEnd = pos + compSize;
    if (compEnd > end) throw new Error('zstd: truncated FSE Huffman weights');
    const { table, bytesRead } = readFseDistribution(src, pos, compEnd, 12, 6);
    const br = createBackwardBitReader(src, pos + bytesRead, compEnd);
    let s1 = br.read(table.log);
    let s2 = br.read(table.log);
    while (numWeights < 255) {
      weights[numWeights++] = table.sym[s1];
      const b1 = table.bits[s1];
      if (br.remaining() < b1) {
        weights[numWeights++] = table.sym[s2];
        break;
      }
      s1 = table.base[s1] + br.read(b1);
      weights[numWeights++] = table.sym[s2];
      const b2 = table.bits[s2];
      if (br.remaining() < b2) {
        weights[numWeights++] = table.sym[s1];
        break;
      }
      s2 = table.base[s2] + br.read(b2);
    }
    pos = compEnd;
  }
  return { huff: buildZstdHuffman(weights, numWeights), nextPos: pos };
}

function decodeHuffStream(src, start, end, huff, out, outOff, outLen) {
  const br = createBackwardBitReader(src, start, end);
  const { maxBits, sym, bits } = huff;
  const mask = (1 << maxBits) - 1;
  let state = br.read(maxBits);
  for (let i = 0; i < outLen; i++) {
    const idx = state & mask;
    out[outOff + i] = sym[idx];
    const nb = bits[idx];
    state = ((state << nb) | br.read(nb)) & mask;
  }
}

export function decompressZstdSync(src, maxBytes = 0) {
  const bytes = src instanceof Uint8Array
    ? src
    : ArrayBuffer.isView(src)
      ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength)
      : new Uint8Array(src);
  const len = bytes.byteLength;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, len);
  const limit = maxBytes > 0 ? maxBytes : 256 * 1024 * 1024;
  const chunks = [];
  let totalOut = 0;
  let pos = 0;

  while (pos < len) {
    if (pos + 4 > len) throw new Error('zstd: truncated frame magic');
    const magic = dv.getUint32(pos, true);
    pos += 4;
    if ((magic & ZSTD_SKIP_MASK) === ZSTD_SKIP_MAGIC) {
      if (pos + 4 > len) throw new Error('zstd: truncated skippable frame');
      const skipLen = dv.getUint32(pos, true);
      pos += 4 + skipLen;
      continue;
    }
    if (magic !== ZSTD_MAGIC) {
      throw new Error(`zstd: invalid frame magic 0x${magic.toString(16)}`);
    }

    const fhd = bytes[pos++];
    const fcsFlag = (fhd >>> 6) & 3;
    const singleSegment = (fhd >>> 5) & 1;
    const checksumFlag = (fhd >>> 2) & 1;
    const dictIdFlag = fhd & 3;
    if (!singleSegment) pos++; // window descriptor
    const dictIdSize = dictIdFlag === 3 ? 4 : dictIdFlag;
    if (dictIdSize > 0) {
      pos += dictIdSize;
      throw new Error('zstd: external dictionaries are not supported');
    }

    let fcs = -1;
    if (fcsFlag === 0) {
      if (singleSegment) fcs = bytes[pos++];
    } else if (fcsFlag === 1) {
      fcs = dv.getUint16(pos, true) + 256;
      pos += 2;
    } else if (fcsFlag === 2) {
      fcs = dv.getUint32(pos, true);
      pos += 4;
    } else {
      fcs = dv.getUint32(pos, true) + dv.getUint32(pos + 4, true) * 0x100000000;
      pos += 8;
    }
    if (fcs > 0 && totalOut + fcs > limit) {
      throw new Error(`zstd: frame size ${fcs} exceeds limit ${limit}`);
    }

    let outCap = fcs > 0 ? fcs : Math.min(limit - totalOut, Math.max(4096, len * 4));
    let frameOut = new Uint8Array(outCap);
    let outPos = 0;

    const ensureCap = (add) => {
      const need = outPos + add;
      if (totalOut + need > limit) throw new Error(`zstd: output exceeds limit ${limit}`);
      if (need <= outCap) return;
      while (outCap < need) outCap = Math.min(limit - totalOut, Math.max(need, outCap * 2));
      const nextBuf = new Uint8Array(outCap);
      nextBuf.set(frameOut.subarray(0, outPos));
      frameOut = nextBuf;
    };

    let prevHuff = null;
    let prevLL = null;
    let prevOF = null;
    let prevML = null;
    const rep = [1, 4, 8];

    for (;;) {
      if (pos + 3 > len) throw new Error('zstd: truncated block header');
      const bh = bytes[pos] | (bytes[pos + 1] << 8) | (bytes[pos + 2] << 16);
      pos += 3;
      const lastBlock = bh & 1;
      const blockType = (bh >>> 1) & 3;
      const blockSize = bh >>> 3;

      if (blockType === 0) {
        if (pos + blockSize > len) throw new Error('zstd: truncated raw block');
        ensureCap(blockSize);
        frameOut.set(bytes.subarray(pos, pos + blockSize), outPos);
        outPos += blockSize;
        pos += blockSize;
      } else if (blockType === 1) {
        if (pos >= len) throw new Error('zstd: truncated RLE block');
        const v = bytes[pos++];
        ensureCap(blockSize);
        frameOut.fill(v, outPos, outPos + blockSize);
        outPos += blockSize;
      } else if (blockType === 2) {
        const blockEnd = pos + blockSize;
        if (blockEnd > len) throw new Error('zstd: truncated compressed block');
        let p = pos;

        const lhb = bytes[p];
        const litType = lhb & 3;
        const sizeFmt = (lhb >>> 2) & 3;
        let literals;
        if (litType === 0 || litType === 1) {
          let regenSize;
          if (sizeFmt === 0 || sizeFmt === 2) {
            regenSize = lhb >>> 3;
            p += 1;
          } else if (sizeFmt === 1) {
            regenSize = (lhb >>> 4) | (bytes[p + 1] << 4);
            p += 2;
          } else {
            regenSize = (lhb >>> 4) | (bytes[p + 1] << 4) | (bytes[p + 2] << 12);
            p += 3;
          }
          if (litType === 0) {
            literals = bytes.subarray(p, p + regenSize);
            p += regenSize;
          } else {
            literals = new Uint8Array(regenSize).fill(bytes[p++]);
          }
        } else {
          let regenSize, compSize, streams;
          if (sizeFmt === 0 || sizeFmt === 1) {
            streams = sizeFmt === 0 ? 1 : 4;
            const h24 = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
            regenSize = (h24 >>> 4) & 0x3ff;
            compSize = (h24 >>> 14) & 0x3ff;
            p += 3;
          } else if (sizeFmt === 2) {
            streams = 4;
            const h32 = (bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16) | (bytes[p + 3] << 24)) >>> 0;
            regenSize = (h32 >>> 4) & 0x3fff;
            compSize = (h32 >>> 18) & 0x3fff;
            p += 4;
          } else {
            streams = 4;
            const lo = (bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16) | (bytes[p + 3] << 24)) >>> 0;
            const hi = bytes[p + 4];
            regenSize = (lo >>> 4) & 0x3ffff;
            compSize = ((lo >>> 22) | (hi << 10)) & 0x3ffff;
            p += 5;
          }
          const litEnd = p + compSize;
          if (litEnd > blockEnd) throw new Error('zstd: truncated Huffman literals');
          let huff = prevHuff;
          if (litType === 2) {
            const parsedTree = readZstdHuffmanTree(bytes, p, litEnd);
            huff = parsedTree.huff;
            prevHuff = huff;
            p = parsedTree.nextPos;
          } else if (!huff) {
            throw new Error('zstd: treeless literals without prior Huffman tree');
          }
          literals = new Uint8Array(regenSize);
          if (streams === 1) {
            decodeHuffStream(bytes, p, litEnd, huff, literals, 0, regenSize);
          } else {
            const s1 = bytes[p] | (bytes[p + 1] << 8);
            const s2 = bytes[p + 2] | (bytes[p + 3] << 8);
            const s3 = bytes[p + 4] | (bytes[p + 5] << 8);
            const sBase = p + 6;
            const s4Start = sBase + s1 + s2 + s3;
            if (s4Start > litEnd) throw new Error('zstd: invalid 4-stream Huffman jump table');
            const seg = (regenSize + 3) >>> 2;
            decodeHuffStream(bytes, sBase, sBase + s1, huff, literals, 0, seg);
            decodeHuffStream(bytes, sBase + s1, sBase + s1 + s2, huff, literals, seg, seg);
            decodeHuffStream(bytes, sBase + s1 + s2, s4Start, huff, literals, seg * 2, seg);
            decodeHuffStream(bytes, s4Start, litEnd, huff, literals, seg * 3, regenSize - seg * 3);
          }
          p = litEnd;
        }

        let numSeq = bytes[p++];
        if (numSeq >= 128) {
          if (numSeq < 255) numSeq = ((numSeq - 128) << 8) + bytes[p++];
          else { numSeq = (bytes[p] | (bytes[p + 1] << 8)) + 0x7f00; p += 2; }
        }

        let litPos = 0;
        if (numSeq > 0) {
          const modes = bytes[p++];
          const predef = getPredefFseTables();
          const loadTable = (mode, pre, prev, maxSym, maxLog) => {
            if (mode === 0) return pre;
            if (mode === 1) return makeRleFseTable(bytes[p++]);
            if (mode === 2) {
              const r = readFseDistribution(bytes, p, blockEnd, maxSym, maxLog);
              p += r.bytesRead;
              return r.table;
            }
            if (!prev) throw new Error('zstd: repeat FSE table without prior table');
            return prev;
          };
          const llTab = prevLL = loadTable((modes >>> 6) & 3, predef.ll, prevLL, 35, 9);
          const ofTab = prevOF = loadTable((modes >>> 4) & 3, predef.of, prevOF, 31, 8);
          const mlTab = prevML = loadTable((modes >>> 2) & 3, predef.ml, prevML, 52, 9);

          const br = createBackwardBitReader(bytes, p, blockEnd);
          let llState = br.read(llTab.log);
          let ofState = br.read(ofTab.log);
          let mlState = br.read(mlTab.log);

          for (let i = 0; i < numSeq; i++) {
            const ofCode = ofTab.sym[ofState];
            const mlCode = mlTab.sym[mlState];
            const llCode = llTab.sym[llState];

            const rawOf = ((1 << ofCode) >>> 0) + br.read(ofCode);
            const mlVal = ZSTD_ML_BASE[mlCode] + br.read(ZSTD_ML_BITS[mlCode]);
            const llVal = ZSTD_LL_BASE[llCode] + br.read(ZSTD_LL_BITS[llCode]);

            if (i < numSeq - 1) {
              llState = llTab.base[llState] + br.read(llTab.bits[llState]);
              mlState = mlTab.base[mlState] + br.read(mlTab.bits[mlState]);
              ofState = ofTab.base[ofState] + br.read(ofTab.bits[ofState]);
            }

            let offset;
            if (ofCode > 1) {
              offset = rawOf - 3;
              rep[2] = rep[1];
              rep[1] = rep[0];
              rep[0] = offset;
            } else {
              const idx = rawOf - 1 + (llVal === 0 ? 1 : 0);
              if (idx === 0) {
                offset = rep[0];
              } else if (idx === 1) {
                offset = rep[1];
                rep[1] = rep[0];
                rep[0] = offset;
              } else if (idx === 2) {
                offset = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = offset;
              } else {
                offset = rep[0] - 1;
                if (offset <= 0) throw new Error('zstd: invalid repeat offset 0');
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = offset;
              }
            }

            ensureCap(llVal + mlVal);
            if (llVal > 0) {
              frameOut.set(literals.subarray(litPos, litPos + llVal), outPos);
              litPos += llVal;
              outPos += llVal;
            }
            if (mlVal > 0) {
              if (offset > outPos) throw new Error(`zstd: match offset ${offset} exceeds output ${outPos}`);
              let mSrc = outPos - offset;
              for (let m = 0; m < mlVal; m++) frameOut[outPos++] = frameOut[mSrc++];
            }
          }
        }

        const remLit = literals.byteLength - litPos;
        if (remLit > 0) {
          ensureCap(remLit);
          frameOut.set(literals.subarray(litPos), outPos);
          outPos += remLit;
        }
        pos = blockEnd;
      } else {
        throw new Error('zstd: reserved block type 3');
      }

      if (lastBlock) break;
    }

    if (checksumFlag) pos += 4;
    chunks.push(frameOut.subarray(0, outPos));
    totalOut += outPos;
  }

  if (chunks.length === 1) {
    const c = chunks[0];
    return c.byteOffset === 0 && c.byteLength === c.buffer.byteLength ? c : c.slice();
  }
  const merged = new Uint8Array(totalOut);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.byteLength; }
  return merged;
}

export class ZSTDDecoder {
  constructor() {
    this._ready = true;
  }

  async init() {
    this._ready = true;
    return Promise.resolve();
  }

  decode(array, uncompressedSize = 0) {
    return decompressZstdSync(array, uncompressedSize > 0 ? uncompressedSize : 0);
  }
}

export default { ZSTDDecoder, decompressZstdSync };
