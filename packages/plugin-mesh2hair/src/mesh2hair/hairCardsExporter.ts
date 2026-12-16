import * as THREE from 'three';
import type { UnifiedGroomExportPayload } from './groomExportContract';
import type { SourceMeshFrame, TracedStrandCloud } from './types';

export type HairCardsAtlasResolution = 512 | 1024 | 2048;

export interface HairCardsExportConfig {
  /** Target number of hair card strips before lateral safety splits (default `180`, clamped `[16, 1200]`) */
  targetCardCount: number;
  /** Square PNG texture atlas resolution in pixels (`512`, `1024`, or `2048`, default `1024`) */
  atlasSize: HairCardsAtlasResolution;
  /** Subdivisions along card length from root to tip (default `10`, clamped `[4, 24]`) */
  lengthSegments: number;
  /** Subdivisions across card width (`1` = flat ribbon, `2` = V-cambered lock crown; default `2`) */
  crossSegments: 1 | 2;
  /** glTF `alphaMode: "MASK"` cutoff threshold (default `0.38`, clamped `[0.05, 0.9]`) */
  alphaCutoff: number;
  /** Strip width multiplier over measured cluster envelope (default `1.0`, clamped `[0.35, 2.5]`) */
  widthScale: number;
}

export const DEFAULT_HAIR_CARDS_EXPORT_CONFIG: HairCardsExportConfig = {
  targetCardCount: 180,
  atlasSize: 1024,
  lengthSegments: 14,
  crossSegments: 2,
  alphaCutoff: 0.38,
  widthScale: 1.0,
};

export function sanitizeHairCardsExportConfig(
  raw?: Partial<HairCardsExportConfig> | null
): HairCardsExportConfig {
  if (!raw) {
    return { ...DEFAULT_HAIR_CARDS_EXPORT_CONFIG };
  }
  const targetCardCount = Number.isFinite(raw.targetCardCount)
    ? Math.max(16, Math.min(1200, Math.round(raw.targetCardCount as number)))
    : DEFAULT_HAIR_CARDS_EXPORT_CONFIG.targetCardCount;
  const atlasSize: HairCardsAtlasResolution =
    raw.atlasSize === 512 || raw.atlasSize === 1024 || raw.atlasSize === 2048
      ? raw.atlasSize
      : DEFAULT_HAIR_CARDS_EXPORT_CONFIG.atlasSize;
  const lengthSegments = Number.isFinite(raw.lengthSegments)
    ? Math.max(4, Math.min(24, Math.round(raw.lengthSegments as number)))
    : DEFAULT_HAIR_CARDS_EXPORT_CONFIG.lengthSegments;
  const crossSegments: 1 | 2 =
    raw.crossSegments === 1 || raw.crossSegments === 2
      ? raw.crossSegments
      : DEFAULT_HAIR_CARDS_EXPORT_CONFIG.crossSegments;
  const alphaCutoff = Number.isFinite(raw.alphaCutoff)
    ? Math.max(0.05, Math.min(0.9, Number(raw.alphaCutoff)))
    : DEFAULT_HAIR_CARDS_EXPORT_CONFIG.alphaCutoff;
  const widthScale = Number.isFinite(raw.widthScale)
    ? Math.max(0.35, Math.min(2.5, Number(raw.widthScale)))
    : DEFAULT_HAIR_CARDS_EXPORT_CONFIG.widthScale;

  return {
    targetCardCount,
    atlasSize,
    lengthSegments,
    crossSegments,
    alphaCutoff,
    widthScale,
  };
}

export interface HairCardsPreviewTransform {
  /** Uniform scale mapping `.GLB` native vertex positions into the Three.js `exportPreviewGroup` frame (`1` when fitted to Target `.GLB`) */
  scale: number;
  /** Translation `[x, y, z]` added after `scale` in `exportPreviewGroup` (`[0, 0, 0]` when fitted to Target `.GLB`) */
  position: [number, number, number];
}

export interface HairCardStripSummary {
  cardIndex: number;
  groupId: number;
  clumpKey: number;
  strandIndices: number[];
  tileIndex: number;
  uvRect: [number, number, number, number];
  arcLengthGltf: number;
  maxWidthGltf: number;
}

export interface HairCardsAtlasSet {
  width: number;
  height: number;
  tileCols: number;
  tileRows: number;
  usedTiles: number;
  /** sRGB RGB + Linear Alpha (`RGBA8`, `width * height * 4`) */
  colorAlphaRgba: Uint8Array;
  /** Linear Grayscale Alpha `[A, A, A, 255]` (`RGBA8`) */
  alphaRgba: Uint8Array;
  /** Linear 2D UV Tangent Flow `[R=tx, G=ty, B=128, A=255]` (`RGBA8`) */
  flowRgba: Uint8Array;
  /** Linear Local Height / Depth Relief `[D, D, D, 255]` (`RGBA8`) */
  depthRgba: Uint8Array;
  /** Lossless RFC 1950/1951 PNG binaries embedded in the `.GLB` */
  colorAlphaPng: Uint8Array;
  alphaPng: Uint8Array;
  flowPng: Uint8Array;
  depthPng: Uint8Array;
}

export interface HairCardsExportMetrics {
  cardCount: number;
  sourceStrandCount: number;
  vertexCount: number;
  triangleCount: number;
  atlasSize: HairCardsAtlasResolution;
  usedAtlasTiles: number;
  alphaCutoff: number;
  glbByteLength: number;
  placementMode: 'fittedTarget' | 'sourceMesh' | 'metaHumanApprox';
  gltfUnitsPerCm: number;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
}

export interface HairCardsExportResult {
  glbBytes: Uint8Array;
  filename: string;
  config: HairCardsExportConfig;
  metrics: HairCardsExportMetrics;
  previewTransform: HairCardsPreviewTransform;
  cards: HairCardStripSummary[];
  atlases: HairCardsAtlasSet;
}

export interface ParsedHairCardsGlbInspection {
  version: number;
  totalByteLength: number;
  gltfJson: Record<string, unknown>;
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  alphaMode: string;
  alphaCutoff: number;
  doubleSided: boolean;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  previewTransform: HairCardsPreviewTransform;
  images: {
    name: string;
    mimeType: string;
    pngBytes: Uint8Array;
    width: number;
    height: number;
    rgba: Uint8Array;
  }[];
}

// ============================================================================
// Pure-TypeScript Lossless PNG Encoder & Decoder (RFC 1950 / RFC 1951 / PNG)
// Zero Node-only dependencies — runs identically in Web Browsers & Bun tests.
// ============================================================================

const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32Bytes(parts: readonly Uint8Array[]): number {
  let c = 0xffffffff;
  for (let p = 0; p < parts.length; p++) {
    const buf = parts[p];
    for (let i = 0; i < buf.length; i++) {
      c = CRC32_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32Bytes(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  const MOD = 65521;
  let i = 0;
  const len = data.length;
  while (i < len) {
    const end = Math.min(len, i + 5550);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= MOD;
    b %= MOD;
  }
  return ((b << 16) | a) >>> 0;
}

const DEFLATE_LEN_BASE = new Uint16Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67,
  83, 99, 115, 131, 163, 195, 227, 258,
]);
const DEFLATE_LEN_EXTRA = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5,
  5, 5, 0,
]);
const DEFLATE_DIST_BASE = new Uint16Array([
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
  1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
]);
const DEFLATE_DIST_EXTRA = new Uint8Array([
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11,
  11, 12, 12, 13, 13,
]);

function reverseBits(val: number, bits: number): number {
  let r = 0;
  for (let i = 0; i < bits; i++) {
    r = (r << 1) | ((val >>> i) & 1);
  }
  return r;
}

const FIXED_LIT_CODES = (() => {
  const codes = new Uint16Array(288);
  const lens = new Uint8Array(288);
  for (let s = 0; s <= 143; s++) {
    lens[s] = 8;
    codes[s] = reverseBits(0x30 + s, 8);
  }
  for (let s = 144; s <= 255; s++) {
    lens[s] = 9;
    codes[s] = reverseBits(0x190 + (s - 144), 9);
  }
  for (let s = 256; s <= 279; s++) {
    lens[s] = 7;
    codes[s] = reverseBits(s - 256, 7);
  }
  for (let s = 280; s <= 287; s++) {
    lens[s] = 8;
    codes[s] = reverseBits(0xc0 + (s - 280), 8);
  }
  return { codes, lens };
})();

const FIXED_DIST_CODES = (() => {
  const codes = new Uint16Array(30);
  for (let d = 0; d < 30; d++) {
    codes[d] = reverseBits(d, 5);
  }
  return codes;
})();

function findLengthCode(length: number): number {
  for (let i = DEFLATE_LEN_BASE.length - 1; i >= 0; i--) {
    if (length >= DEFLATE_LEN_BASE[i]) return i;
  }
  return 0;
}

function findDistanceCode(dist: number): number {
  for (let i = DEFLATE_DIST_BASE.length - 1; i >= 0; i--) {
    if (dist >= DEFLATE_DIST_BASE[i]) return i;
  }
  return 0;
}

/**
 * Compresses raw bytes into a valid RFC 1950 zlib stream using RFC 1951 Fixed-Huffman + LZ77 hash chains.
 */
function zlibCompressFixedHuffman(input: Uint8Array): Uint8Array {
  const n = input.length;
  let cap = Math.max(256, (n >> 1) + 128);
  let out = new Uint8Array(cap);
  // RFC 1950 zlib header: CMF = 0x78 (Deflate, 32K window), FLG = 0x01 (check bits valid: 0x7801 % 31 === 0)
  out[0] = 0x78;
  out[1] = 0x01;
  let bytePos = 2;
  let bitBuf = 0;
  let bitCount = 0;

  const ensure = (extraBytes: number) => {
    if (bytePos + extraBytes + 8 <= cap) return;
    while (bytePos + extraBytes + 8 > cap) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(out.subarray(0, bytePos));
    out = next;
  };

  const writeBits = (val: number, bits: number) => {
    bitBuf |= val << bitCount;
    bitCount += bits;
    while (bitCount >= 8) {
      if (bytePos + 4 > cap) ensure(64);
      out[bytePos++] = bitBuf & 0xff;
      bitBuf >>>= 8;
      bitCount -= 8;
    }
  };

  // Final block (`BFINAL = 1`), Fixed Huffman (`BTYPE = 01`) -> 3 bits `0b011` = 3
  writeBits(0b011, 3);

  const HASH_SIZE = 1 << 14;
  const HASH_MASK = HASH_SIZE - 1;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(32768).fill(-1);

  const hash3 = (p: number): number =>
    (((input[p] << 10) ^ (input[p + 1] << 5) ^ input[p + 2]) * 2654435761 >>>
      18) &
    HASH_MASK;

  let pos = 0;
  while (pos < n) {
    let bestLen = 0;
    let bestDist = 0;

    if (pos + 2 < n) {
      const h = hash3(pos);
      let cand = head[h];
      prev[pos & 32767] = cand;
      head[h] = pos;

      let chainSteps = 0;
      const maxMatch = Math.min(258, n - pos);
      while (cand >= 0 && pos - cand <= 32768 && chainSteps < 20) {
        chainSteps++;
        if (
          input[cand + bestLen] === input[pos + bestLen] &&
          input[cand] === input[pos]
        ) {
          let l = 1;
          while (l < maxMatch && input[cand + l] === input[pos + l]) {
            l++;
          }
          if (l > bestLen) {
            bestLen = l;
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
      const lIdx = findLengthCode(bestLen);
      const lSym = 257 + lIdx;
      writeBits(FIXED_LIT_CODES.codes[lSym], FIXED_LIT_CODES.lens[lSym]);
      const lExtra = DEFLATE_LEN_EXTRA[lIdx];
      if (lExtra > 0) {
        writeBits(bestLen - DEFLATE_LEN_BASE[lIdx], lExtra);
      }

      const dIdx = findDistanceCode(bestDist);
      writeBits(FIXED_DIST_CODES[dIdx], 5);
      const dExtra = DEFLATE_DIST_EXTRA[dIdx];
      if (dExtra > 0) {
        writeBits(bestDist - DEFLATE_DIST_BASE[dIdx], dExtra);
      }

      const stepEnd = Math.min(n - 2, pos + bestLen);
      for (let s = pos + 1; s < stepEnd; s++) {
        const hs = hash3(s);
        prev[s & 32767] = head[hs];
        head[hs] = s;
      }
      pos += bestLen;
    } else {
      const lit = input[pos];
      writeBits(FIXED_LIT_CODES.codes[lit], FIXED_LIT_CODES.lens[lit]);
      pos++;
    }
  }

  // End-of-block symbol `256`
  writeBits(FIXED_LIT_CODES.codes[256], FIXED_LIT_CODES.lens[256]);
  if (bitCount > 0) {
    ensure(2);
    out[bytePos++] = bitBuf & 0xff;
    bitBuf = 0;
    bitCount = 0;
  }

  // Big-endian Adler-32 checksum trailer
  ensure(4);
  const adler = adler32Bytes(input);
  out[bytePos++] = (adler >>> 24) & 0xff;
  out[bytePos++] = (adler >>> 16) & 0xff;
  out[bytePos++] = (adler >>> 8) & 0xff;
  out[bytePos++] = adler & 0xff;

  return out.slice(0, bytePos);
}

interface HuffmanDecodeTable {
  maxBits: number;
  /** Packed `(codeLen << 16) | symbol`, or `0` if invalid */
  table: Uint32Array;
}

function buildHuffmanDecodeTable(codeLengths: Uint8Array): HuffmanDecodeTable {
  let maxBits = 1;
  for (let i = 0; i < codeLengths.length; i++) {
    if (codeLengths[i] > maxBits) maxBits = codeLengths[i];
  }
  const blCount = new Uint16Array(maxBits + 1);
  for (let i = 0; i < codeLengths.length; i++) {
    const l = codeLengths[i];
    if (l > 0) blCount[l]++;
  }
  const nextCode = new Uint16Array(maxBits + 1);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const size = 1 << maxBits;
  const table = new Uint32Array(size);
  for (let sym = 0; sym < codeLengths.length; sym++) {
    const len = codeLengths[sym];
    if (len === 0) continue;
    const hCode = nextCode[len]++;
    const rev = reverseBits(hCode, len);
    const entry = (len << 16) | sym;
    const step = 1 << len;
    for (let idx = rev; idx < size; idx += step) {
      table[idx] = entry;
    }
  }
  return { maxBits, table };
}

const FIXED_LIT_DECODE_TABLE = buildHuffmanDecodeTable(FIXED_LIT_CODES.lens);
const FIXED_DIST_DECODE_TABLE = (() => {
  const lens = new Uint8Array(32).fill(5);
  return buildHuffmanDecodeTable(lens);
})();

/**
 * Decompresses an RFC 1950 zlib stream (supporting Stored `00`, Fixed-Huffman `01`, and Dynamic-Huffman `10` blocks).
 */
function zlibDecompress(zlibBytes: Uint8Array, expectedSize: number): Uint8Array {
  if (zlibBytes.length < 6) {
    throw new Error('Invalid zlib stream: too short.');
  }
  const cmf = zlibBytes[0];
  const flg = zlibBytes[1];
  if ((cmf & 0x0f) !== 8 || ((cmf << 8) + flg) % 31 !== 0) {
    throw new Error('Invalid zlib header in PNG IDAT stream.');
  }
  let bytePos = 2;
  if ((flg & 0x20) !== 0) {
    bytePos += 4;
  }

  let bitBuf = 0;
  let bitCount = 0;
  const srcLen = zlibBytes.length - 4;

  const fillBits = (need: number) => {
    while (bitCount < need && bytePos < srcLen) {
      bitBuf |= zlibBytes[bytePos++] << bitCount;
      bitCount += 8;
    }
  };

  const readBits = (nBits: number): number => {
    if (nBits === 0) return 0;
    fillBits(nBits);
    const val = bitBuf & ((1 << nBits) - 1);
    bitBuf >>>= nBits;
    bitCount -= nBits;
    return val;
  };

  const decodeSymbol = (ht: HuffmanDecodeTable): number => {
    fillBits(ht.maxBits);
    const mask = (1 << ht.maxBits) - 1;
    const entry = ht.table[bitBuf & mask];
    const len = entry >>> 16;
    if (len === 0) {
      throw new Error('Invalid Huffman code in PNG Deflate stream.');
    }
    bitBuf >>>= len;
    bitCount -= len;
    return entry & 0xffff;
  };

  let outCap = Math.max(256, expectedSize);
  let out = new Uint8Array(outCap);
  let outPos = 0;
  const ensureOut = (need: number) => {
    if (outPos + need <= outCap) return;
    while (outPos + need > outCap) outCap *= 2;
    const next = new Uint8Array(outCap);
    next.set(out.subarray(0, outPos));
    out = next;
  };

  const CL_ORDER = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
  ];

  let isFinal = 0;
  while (!isFinal) {
    isFinal = readBits(1);
    const bType = readBits(2);

    if (bType === 0) {
      // Stored uncompressed block
      bitBuf = 0;
      bitCount = 0;
      if (bytePos + 4 > srcLen) {
        throw new Error('Truncated stored Deflate block.');
      }
      const len = zlibBytes[bytePos] | (zlibBytes[bytePos + 1] << 8);
      const nlen = zlibBytes[bytePos + 2] | (zlibBytes[bytePos + 3] << 8);
      bytePos += 4;
      if ((len ^ 0xffff) !== nlen) {
        throw new Error('Corrupt stored Deflate block length.');
      }
      ensureOut(len);
      out.set(zlibBytes.subarray(bytePos, bytePos + len), outPos);
      bytePos += len;
      outPos += len;
      continue;
    }

    let litTable = FIXED_LIT_DECODE_TABLE;
    let distTable = FIXED_DIST_DECODE_TABLE;

    if (bType === 2) {
      // Dynamic Huffman tables
      const hlit = readBits(5) + 257;
      const hdist = readBits(5) + 1;
      const hclen = readBits(4) + 4;
      const clLens = new Uint8Array(19);
      for (let i = 0; i < hclen; i++) {
        clLens[CL_ORDER[i]] = readBits(3);
      }
      const clTable = buildHuffmanDecodeTable(clLens);
      const allLens = new Uint8Array(hlit + hdist);
      let idx = 0;
      while (idx < allLens.length) {
        const sym = decodeSymbol(clTable);
        if (sym < 16) {
          allLens[idx++] = sym;
        } else if (sym === 16) {
          const rep = readBits(2) + 3;
          const prevVal = idx > 0 ? allLens[idx - 1] : 0;
          for (let r = 0; r < rep; r++) allLens[idx++] = prevVal;
        } else if (sym === 17) {
          const rep = readBits(3) + 3;
          for (let r = 0; r < rep; r++) allLens[idx++] = 0;
        } else {
          const rep = readBits(7) + 11;
          for (let r = 0; r < rep; r++) allLens[idx++] = 0;
        }
      }
      litTable = buildHuffmanDecodeTable(allLens.subarray(0, hlit));
      distTable = buildHuffmanDecodeTable(allLens.subarray(hlit));
    } else if (bType !== 1) {
      throw new Error(`Invalid Deflate block type ${bType}.`);
    }

    while (true) {
      const sym = decodeSymbol(litTable);
      if (sym === 256) break;
      if (sym < 256) {
        ensureOut(1);
        out[outPos++] = sym;
      } else {
        const lIdx = sym - 257;
        const length =
          DEFLATE_LEN_BASE[lIdx] + readBits(DEFLATE_LEN_EXTRA[lIdx]);
        const dSym = decodeSymbol(distTable);
        const dist =
          DEFLATE_DIST_BASE[dSym] + readBits(DEFLATE_DIST_EXTRA[dSym]);
        if (dist > outPos) {
          throw new Error('Invalid LZ77 back-reference distance in PNG.');
        }
        ensureOut(length);
        let src = outPos - dist;
        for (let k = 0; k < length; k++) {
          out[outPos++] = out[src++];
        }
      }
    }
  }

  const result = out.subarray(0, outPos);
  const expectedAdler =
    ((zlibBytes[zlibBytes.length - 4] << 24) |
      (zlibBytes[zlibBytes.length - 3] << 16) |
      (zlibBytes[zlibBytes.length - 2] << 8) |
      zlibBytes[zlibBytes.length - 1]) >>>
    0;
  const actualAdler = adler32Bytes(result);
  if (actualAdler !== expectedAdler) {
    throw new Error(
      `PNG Adler32 mismatch: expected 0x${expectedAdler.toString(16)}, got 0x${actualAdler.toString(16)}.`
    );
  }
  return result;
}

function makePngChunk(typeAscii: string, data: Uint8Array): Uint8Array {
  const chunk = new Uint8Array(12 + data.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) {
    chunk[4 + i] = typeAscii.charCodeAt(i);
  }
  chunk.set(data, 8);
  const crc = crc32Bytes([chunk.subarray(4, 8 + data.length)]);
  view.setUint32(8 + data.length, crc, false);
  return chunk;
}

/**
 * Encodes a top-to-bottom `RGBA8` (`width * height * 4`) pixel buffer into a valid lossless 8-bit RGBA PNG.
 */
export function encodeRgbaToPng(
  rgba: Uint8Array,
  width: number,
  height: number
): Uint8Array {
  if (rgba.length !== width * height * 4) {
    throw new Error(
      `encodeRgbaToPng expected ${width * height * 4} bytes, got ${rgba.length}.`
    );
  }

  const rowBytes = width * 4;
  const rawScanlines = new Uint8Array((rowBytes + 1) * height);
  // Use PNG Sub filter (`1`) per scanline for high compression on smooth/dilated atlas tiles
  for (let y = 0; y < height; y++) {
    const srcOff = y * rowBytes;
    const dstOff = y * (rowBytes + 1);
    rawScanlines[dstOff] = 1; // Filter type 1: Sub
    for (let i = 0; i < rowBytes; i++) {
      const left = i >= 4 ? rgba[srcOff + i - 4] : 0;
      rawScanlines[dstOff + 1 + i] = (rgba[srcOff + i] - left) & 0xff;
    }
  }

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // 8 bits per channel
  ihdr[9] = 6; // Color type 6: Truecolor with Alpha (RGBA)
  ihdr[10] = 0; // Deflate compression
  ihdr[11] = 0; // Adaptive filtering
  ihdr[12] = 0; // No interlace

  const compressedIdat = zlibCompressFixedHuffman(rawScanlines);
  const ihdrChunk = makePngChunk('IHDR', ihdr);
  const idatChunk = makePngChunk('IDAT', compressedIdat);
  const iendChunk = makePngChunk('IEND', new Uint8Array(0));

  const png = new Uint8Array(
    PNG_SIGNATURE.length +
      ihdrChunk.length +
      idatChunk.length +
      iendChunk.length
  );
  let offset = 0;
  png.set(PNG_SIGNATURE, offset);
  offset += PNG_SIGNATURE.length;
  png.set(ihdrChunk, offset);
  offset += ihdrChunk.length;
  png.set(idatChunk, offset);
  offset += idatChunk.length;
  png.set(iendChunk, offset);
  return png;
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/**
 * Decodes an 8-bit RGBA PNG binary back into `{ width, height, rgba }` (`RGBA8` top-to-bottom),
 * validating the PNG signature, chunk CRCs, IHDR format, and Adler-32 checksum.
 */
export function decodePngToRgba(pngBytes: Uint8Array): {
  width: number;
  height: number;
  rgba: Uint8Array;
} {
  if (pngBytes.length < 33) {
    throw new Error('Invalid PNG: buffer shorter than 33 bytes.');
  }
  for (let i = 0; i < 8; i++) {
    if (pngBytes[i] !== PNG_SIGNATURE[i]) {
      throw new Error('Invalid PNG signature.');
    }
  }

  const view = new DataView(
    pngBytes.buffer,
    pngBytes.byteOffset,
    pngBytes.byteLength
  );
  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatParts: Uint8Array[] = [];
  let sawIend = false;

  while (offset + 8 <= pngBytes.length) {
    const length = view.getUint32(offset, false);
    const type = String.fromCharCode(
      pngBytes[offset + 4],
      pngBytes[offset + 5],
      pngBytes[offset + 6],
      pngBytes[offset + 7]
    );
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd + 4 > pngBytes.length) {
      throw new Error(`Truncated PNG chunk "${type}".`);
    }
    const expectedCrc = view.getUint32(dataEnd, false);
    const actualCrc = crc32Bytes([pngBytes.subarray(offset + 4, dataEnd)]);
    if (actualCrc !== expectedCrc) {
      throw new Error(`PNG chunk "${type}" CRC mismatch.`);
    }

    const chunkData = pngBytes.subarray(dataStart, dataEnd);
    if (type === 'IHDR') {
      width = view.getUint32(dataStart, false);
      height = view.getUint32(dataStart + 4, false);
      bitDepth = chunkData[8];
      colorType = chunkData[9];
    } else if (type === 'IDAT') {
      idatParts.push(chunkData);
    } else if (type === 'IEND') {
      sawIend = true;
      break;
    }
    offset = dataEnd + 4;
  }

  if (!sawIend || width <= 0 || height <= 0) {
    throw new Error('Invalid PNG: missing IHDR or IEND chunk.');
  }
  if (bitDepth !== 8 || colorType !== 6) {
    throw new Error(
      `Unsupported PNG bitDepth=${bitDepth} colorType=${colorType} (expected 8-bit RGBA).`
    );
  }

  let totalIdat = 0;
  for (const part of idatParts) totalIdat += part.length;
  const idatCombined = new Uint8Array(totalIdat);
  let pos = 0;
  for (const part of idatParts) {
    idatCombined.set(part, pos);
    pos += part.length;
  }

  const rowBytes = width * 4;
  const scanlines = zlibDecompress(idatCombined, (rowBytes + 1) * height);
  if (scanlines.length !== (rowBytes + 1) * height) {
    throw new Error(
      `Decoded PNG scanline size mismatch: expected ${(rowBytes + 1) * height}, got ${scanlines.length}.`
    );
  }

  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const srcOff = y * (rowBytes + 1);
    const dstOff = y * rowBytes;
    const prevOff = (y - 1) * rowBytes;
    const filter = scanlines[srcOff];

    for (let i = 0; i < rowBytes; i++) {
      const raw = scanlines[srcOff + 1 + i];
      const a = i >= 4 ? rgba[dstOff + i - 4] : 0;
      const b = y > 0 ? rgba[prevOff + i] : 0;
      const c = y > 0 && i >= 4 ? rgba[prevOff + i - 4] : 0;
      let recon = raw;
      if (filter === 1) recon = (raw + a) & 0xff;
      else if (filter === 2) recon = (raw + b) & 0xff;
      else if (filter === 3) recon = (raw + ((a + b) >>> 1)) & 0xff;
      else if (filter === 4) recon = (raw + paethPredictor(a, b, c)) & 0xff;
      else if (filter !== 0) {
        throw new Error(`Unsupported PNG scanline filter ${filter}.`);
      }
      rgba[dstOff + i] = recon;
    }
  }

  return { width, height, rgba };
}

// ============================================================================
// Lock & Flow Strand Clustering + Tapered Strip Construction + Atlas Baking
// ============================================================================

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / Math.max(1e-6, e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function linearToSrgbByte(linearVal: number): number {
  const c = clamp(linearVal, 0, 1);
  const srgb =
    c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  return Math.round(clamp(srgb, 0, 1) * 255);
}

interface ExportSpaceStrandRecord {
  exportCurveIndex: number;
  sourceStrandIndex: number;
  groupId: number;
  clumpKey: number;
  isShortTier: boolean;
  arcLength: number;
  arcLengthCm: number;
  rootRadiusGltf: number;
  /** `P * 3` control points in glTF 2.0 Y-up export space */
  pts: Float32Array;
  /** `P * 3` linear RGB colors */
  rgb: Float32Array;
  /** `P` physical fiber radii in glTF export units */
  radii: Float32Array;
  /** `P` 3D sculpted crevice/cavity occlusion values `[0..1]` */
  cavity: Float32Array;
  rootPos: [number, number, number];
  midPos: [number, number, number];
  tipPos: [number, number, number];
  rootTan: [number, number, number];
  midTan: [number, number, number];
  outNormal: [number, number, number];
  meanColor: [number, number, number];
}

interface ResolvedGltfPlacement {
  placementMode: 'fittedTarget' | 'sourceMesh' | 'metaHumanApprox';
  gltfUnitsPerCm: number;
  previewTransform: HairCardsPreviewTransform;
  headCenterGltf: [number, number, number];
  strands: ExportSpaceStrandRecord[];
}

function resolveGltfExportStrands(
  cloud: TracedStrandCloud,
  payload: UnifiedGroomExportPayload,
  sourceMeshFrame?: SourceMeshFrame | null
): ResolvedGltfPlacement {
  const set = payload.renderStrands;
  const nCurves = set.curveCount;
  const P = set.pointsPerStrand;

  let placementMode: 'fittedTarget' | 'sourceMesh' | 'metaHumanApprox';
  let gltfUnitsPerCm: number;
  let previewScale = 1;
  let previewOffset: [number, number, number] = [0, 0, 0];

  if (payload.fittedTarget) {
    placementMode = 'fittedTarget';
    gltfUnitsPerCm = payload.fittedTarget.cmToNative;
    previewScale = 1;
    previewOffset = [0, 0, 0];
  } else if (payload.unfittedFrame === 'sourceMesh' && sourceMeshFrame) {
    placementMode = 'sourceMesh';
    gltfUnitsPerCm = 0.01;
    previewScale = sourceMeshFrame.normalizationScale;
    const [ox, oy, oz] = sourceMeshFrame.normalizationOffset;
    previewOffset = [ox * previewScale, oy * previewScale, oz * previewScale];
  } else {
    placementMode = 'metaHumanApprox';
    gltfUnitsPerCm = 0.01;
  }

  // First compute glTF export coordinates for every render curve vertex
  const allExportPos = new Float32Array(nCurves * P * 3);
  let sumRx = 0;
  let sumRy = 0;
  let sumRz = 0;

  if (placementMode === 'fittedTarget') {
    allExportPos.set(set.previewPositions);
  } else if (placementMode === 'sourceMesh' && sourceMeshFrame) {
    const invNorm = 1 / Math.max(1e-6, sourceMeshFrame.normalizationScale);
    const [ox, oy, oz] = sourceMeshFrame.normalizationOffset;
    for (let i = 0; i < nCurves * P; i++) {
      const i3 = i * 3;
      allExportPos[i3] = set.previewPositions[i3] * invNorm - ox;
      allExportPos[i3 + 1] = set.previewPositions[i3 + 1] * invNorm - oy;
      allExportPos[i3 + 2] = set.previewPositions[i3 + 2] * invNorm - oz;
    }
  } else {
    // Standard glTF 2.0 Y-up meters (+X Char-Left = -ueY*0.01, +Y Up = ueZ*0.01, +Z Char-Forward = ueX*0.01)
    for (let i = 0; i < nCurves * P; i++) {
      const i3 = i * 3;
      const ueX = set.ue5PositionsCm[i3];
      const ueY = set.ue5PositionsCm[i3 + 1];
      const ueZ = set.ue5PositionsCm[i3 + 2];
      allExportPos[i3] = -ueY * 0.01;
      allExportPos[i3 + 1] = ueZ * 0.01;
      allExportPos[i3 + 2] = ueX * 0.01;
    }

    // Fit exact uniform scale + translation mapping glTF meters -> `previewPositions` for 1:1 viewport overlay
    const totalPts = nCurves * P;
    let meanGx = 0;
    let meanGy = 0;
    let meanGz = 0;
    let meanPx = 0;
    let meanPy = 0;
    let meanPz = 0;
    for (let i = 0; i < totalPts; i++) {
      const i3 = i * 3;
      meanGx += allExportPos[i3];
      meanGy += allExportPos[i3 + 1];
      meanGz += allExportPos[i3 + 2];
      meanPx += set.previewPositions[i3];
      meanPy += set.previewPositions[i3 + 1];
      meanPz += set.previewPositions[i3 + 2];
    }
    const invN = 1 / Math.max(1, totalPts);
    meanGx *= invN;
    meanGy *= invN;
    meanGz *= invN;
    meanPx *= invN;
    meanPy *= invN;
    meanPz *= invN;

    let num = 0;
    let den = 0;
    for (let i = 0; i < totalPts; i++) {
      const i3 = i * 3;
      const dgx = allExportPos[i3] - meanGx;
      const dgy = allExportPos[i3 + 1] - meanGy;
      const dgz = allExportPos[i3 + 2] - meanGz;
      const dpx = set.previewPositions[i3] - meanPx;
      const dpy = set.previewPositions[i3 + 1] - meanPy;
      const dpz = set.previewPositions[i3 + 2] - meanPz;
      num += dgx * dpx + dgy * dpy + dgz * dpz;
      den += dgx * dgx + dgy * dgy + dgz * dgz;
    }
    previewScale = den > 1e-10 ? num / den : 1;
    previewOffset = [
      meanPx - meanGx * previewScale,
      meanPy - meanGy * previewScale,
      meanPz - meanGz * previewScale,
    ];
  }

  for (let c = 0; c < nCurves; c++) {
    const r3 = c * P * 3;
    sumRx += allExportPos[r3];
    sumRy += allExportPos[r3 + 1];
    sumRz += allExportPos[r3 + 2];
  }
  const invCurves = 1 / Math.max(1, nCurves);
  // Shift head center slightly inward/downward from mean scalp root so radial outward normals always point away from the skull
  const headCenterGltf: [number, number, number] = [
    sumRx * invCurves,
    sumRy * invCurves - 4.5 * gltfUnitsPerCm,
    sumRz * invCurves,
  ];

  const midP = Math.min(P - 1, Math.max(1, Math.floor(P * 0.45)));
  const strands: ExportSpaceStrandRecord[] = new Array(nCurves);

  for (let c = 0; c < nCurves; c++) {
    const srcIdx = set.sourceStrandIndices[c];
    const gid = set.groups[c];
    const cVertBase = c * P;
    const cBase3 = cVertBase * 3;

    const pts = allExportPos.slice(cBase3, cBase3 + P * 3);
    const rgb = set.rgb.slice(cBase3, cBase3 + P * 3);
    const radii = new Float32Array(P);
    const cavity = new Float32Array(P);
    const metaOff = srcIdx * P * 3;

    let arcLen = 0;
    let sumCr = 0;
    let sumCg = 0;
    let sumCb = 0;
    for (let p = 0; p < P; p++) {
      radii[p] = 0.5 * set.widthCm[cVertBase + p] * gltfUnitsPerCm;
      const mIdx = metaOff + p * 3 + 2;
      cavity[p] =
        mIdx >= 0 && mIdx < cloud.pointMeta.length
          ? clamp(cloud.pointMeta[mIdx], 0, 1)
          : 0;
      const p3 = p * 3;
      // Suppress residual green-screen bounce (`G > max(B, 0.56*R + 0.46*B)`) while preserving luma & neutral blondes/greys
      const crRaw = rgb[p3];
      let cgRaw = rgb[p3 + 1];
      const cbRaw = rgb[p3 + 2];
      const maxNatG = Math.max(cbRaw * 0.96, crRaw * 0.56 + cbRaw * 0.46);
      if (cgRaw > maxNatG) {
        const preL = 0.34 * crRaw + 0.48 * cgRaw + 0.18 * cbRaw;
        cgRaw = maxNatG * 0.84 + cgRaw * 0.16;
        const postL = Math.max(
          1e-5,
          0.34 * crRaw + 0.48 * cgRaw + 0.18 * cbRaw
        );
        const lGain = clamp(preL / postL, 0.86, 1.12);
        rgb[p3] = crRaw * lGain;
        rgb[p3 + 1] = cgRaw * lGain;
        rgb[p3 + 2] = cbRaw * lGain;
      }
      sumCr += rgb[p3];
      sumCg += rgb[p3 + 1];
      sumCb += rgb[p3 + 2];
      if (p > 0) {
        arcLen += Math.hypot(
          pts[p3] - pts[p3 - 3],
          pts[p3 + 1] - pts[p3 - 2],
          pts[p3 + 2] - pts[p3 - 1]
        );
      }
    }
    const arcLengthCm = arcLen / Math.max(1e-6, gltfUnitsPerCm);
    const isShortTier = gid !== 0 || arcLengthCm < 2.2;

    // Authored lock/sub-clump signature stored in `pointMeta[..., +1]`
    const clumpMeta =
      metaOff + 1 < cloud.pointMeta.length ? cloud.pointMeta[metaOff + 1] : 0;
    const clumpKey = Math.round(clamp(clumpMeta, 0, 1) * 2048);

    const p1 = Math.min(P - 1, 2);
    let rtx = pts[p1 * 3] - pts[0];
    let rty = pts[p1 * 3 + 1] - pts[1];
    let rtz = pts[p1 * 3 + 2] - pts[2];
    const rtl = Math.hypot(rtx, rty, rtz) || 1;
    rtx /= rtl;
    rty /= rtl;
    rtz /= rtl;

    const mPrev = Math.max(0, midP - 1);
    const mNext = Math.min(P - 1, midP + 1);
    let mtx = pts[mNext * 3] - pts[mPrev * 3];
    let mty = pts[mNext * 3 + 1] - pts[mPrev * 3 + 1];
    let mtz = pts[mNext * 3 + 2] - pts[mPrev * 3 + 2];
    const mtl = Math.hypot(mtx, mty, mtz) || 1;
    mtx /= mtl;
    mty /= mtl;
    mtz /= mtl;

    // Outward lock normal: blend authored proxy normal with cranial radial outward direction, orthogonalized to `midTan`
    let pnx = metaOff + 2 < cloud.proxyNormals.length ? cloud.proxyNormals[metaOff] : 0;
    let pny =
      metaOff + 2 < cloud.proxyNormals.length ? cloud.proxyNormals[metaOff + 1] : 1;
    let pnz =
      metaOff + 2 < cloud.proxyNormals.length ? cloud.proxyNormals[metaOff + 2] : 0;
    const radX = pts[0] - headCenterGltf[0];
    const radY = pts[1] - headCenterGltf[1];
    const radZ = pts[2] - headCenterGltf[2];
    const radL = Math.hypot(radX, radY, radZ) || 1;
    const rxN = radX / radL;
    const ryN = radY / radL;
    const rzN = radZ / radL;

    if (pnx * rxN + pny * ryN + pnz * rzN < -0.15) {
      pnx = rxN;
      pny = ryN;
      pnz = rzN;
    } else {
      pnx = pnx * 0.65 + rxN * 0.35;
      pny = pny * 0.65 + ryN * 0.35;
      pnz = pnz * 0.65 + rzN * 0.35;
    }
    const nDotT = pnx * mtx + pny * mty + pnz * mtz;
    pnx -= mtx * nDotT;
    pny -= mty * nDotT;
    pnz -= mtz * nDotT;
    let nl = Math.hypot(pnx, pny, pnz);
    if (nl < 1e-5) {
      pnx = rxN;
      pny = ryN;
      pnz = rzN;
      nl = Math.hypot(pnx, pny, pnz) || 1;
    }
    pnx /= nl;
    pny /= nl;
    pnz /= nl;

    const invP = 1 / Math.max(1, P);
    strands[c] = {
      exportCurveIndex: c,
      sourceStrandIndex: srcIdx,
      groupId: gid,
      clumpKey,
      isShortTier,
      arcLength: arcLen,
      arcLengthCm,
      rootRadiusGltf: radii[0],
      pts,
      rgb,
      radii,
      cavity,
      rootPos: [pts[0], pts[1], pts[2]],
      midPos: [pts[midP * 3], pts[midP * 3 + 1], pts[midP * 3 + 2]],
      tipPos: [pts[(P - 1) * 3], pts[(P - 1) * 3 + 1], pts[(P - 1) * 3 + 2]],
      rootTan: [rtx, rty, rtz],
      midTan: [mtx, mty, mtz],
      outNormal: [pnx, pny, pnz],
      meanColor: [sumCr * invP, sumCg * invP, sumCb * invP],
    };
  }

  return {
    placementMode,
    gltfUnitsPerCm,
    previewTransform: {
      scale: previewScale,
      position: previewOffset,
    },
    headCenterGltf,
    strands,
  };
}

interface RawCardCluster {
  groupId: number;
  isShortTier: boolean;
  clumpKey: number;
  members: ExportSpaceStrandRecord[];
}

function strandLockFlowDistance(
  a: ExportSpaceStrandRecord,
  b: ExportSpaceStrandRecord,
  invRootScale: number,
  invMidScale: number,
  invTipScale: number
): number {
  const dr = Math.hypot(
    a.rootPos[0] - b.rootPos[0],
    a.rootPos[1] - b.rootPos[1],
    a.rootPos[2] - b.rootPos[2]
  );
  const dm = Math.hypot(
    a.midPos[0] - b.midPos[0],
    a.midPos[1] - b.midPos[1],
    a.midPos[2] - b.midPos[2]
  );
  const dt = Math.hypot(
    a.tipPos[0] - b.tipPos[0],
    a.tipPos[1] - b.tipPos[1],
    a.tipPos[2] - b.tipPos[2]
  );

  const dotRootT =
    a.rootTan[0] * b.rootTan[0] +
    a.rootTan[1] * b.rootTan[1] +
    a.rootTan[2] * b.rootTan[2];
  const dotMidT =
    a.midTan[0] * b.midTan[0] +
    a.midTan[1] * b.midTan[1] +
    a.midTan[2] * b.midTan[2];
  const dotN =
    a.outNormal[0] * b.outNormal[0] +
    a.outNormal[1] * b.outNormal[1] +
    a.outNormal[2] * b.outNormal[2];

  const lenDiff =
    Math.abs(a.arcLength - b.arcLength) /
    Math.max(1e-5, Math.max(a.arcLength, b.arcLength));
  const clumpPenalty = a.clumpKey === b.clumpKey ? 0 : 2.35;

  return (
    1.15 * dr * invRootScale +
    1.45 * dm * invMidScale +
    0.95 * dt * invTipScale +
    1.75 * (1 - dotRootT) +
    2.15 * (1 - dotMidT) +
    1.95 * Math.max(0, 0.8 - dotN) +
    0.95 * lenDiff +
    clumpPenalty
  );
}

/**
 * Clusters final exported strands by lock (`clumpKey`, `groupId`, length tier) and flow
 * (`rootPos`, `midPos`, `tipPos`, `rootTan`, `midTan`, `outNormal`), reserving headroom so
 * lateral/opposing-side splits keep final strip count near `targetCardCount` while preventing
 * wide rigid sheets across separate locks.
 */
function clusterExportStrandsByLockAndFlow(
  strands: ExportSpaceStrandRecord[],
  targetCardCount: number,
  gltfUnitsPerCm: number
): RawCardCluster[] {
  if (strands.length === 0) return [];

  // Partition into `(groupId, isShortTier)` buckets
  const bucketMap = new Map<string, ExportSpaceStrandRecord[]>();
  for (let i = 0; i < strands.length; i++) {
    const st = strands[i];
    const key = `${st.groupId}:${st.isShortTier ? 1 : 0}`;
    let arr = bucketMap.get(key);
    if (!arr) {
      arr = [];
      bucketMap.set(key, arr);
    }
    arr.push(st);
  }

  const buckets = Array.from(bucketMap.entries()).map(([, list]) => {
    let totalLenCm = 0;
    for (let i = 0; i < list.length; i++) totalLenCm += list[i].arcLengthCm;
    const weight = Math.sqrt(list.length * Math.max(0.5, totalLenCm));
    return { list, weight, quota: 1 };
  });

  let weightSum = 0;
  for (const b of buckets) weightSum += b.weight;
  // Reserve headroom for lateral sub-lock splits so final `cardCount` lands tightly near `targetCardCount` (never 2x-3x!)
  const preSplitTarget = Math.min(
    strands.length,
    Math.max(buckets.length, Math.round(targetCardCount * 0.72))
  );
  let assigned = 0;
  for (const b of buckets) {
    const q = Math.min(
      b.list.length,
      Math.max(
        1,
        Math.round((b.weight / Math.max(1e-6, weightSum)) * preSplitTarget)
      )
    );
    b.quota = q;
    assigned += q;
  }
  while (assigned > preSplitTarget) {
    let bestIdx = -1;
    let bestQ = 1;
    for (let i = 0; i < buckets.length; i++) {
      if (buckets[i].quota > bestQ) {
        bestQ = buckets[i].quota;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) break;
    buckets[bestIdx].quota--;
    assigned--;
  }

  const rawClusters: RawCardCluster[] = [];
  const invRootScale = 1 / Math.max(1e-5, 1.65 * gltfUnitsPerCm);
  const invMidScale = 1 / Math.max(1e-5, 2.05 * gltfUnitsPerCm);
  const invTipScale = 1 / Math.max(1e-5, 3.1 * gltfUnitsPerCm);

  for (const bucket of buckets) {
    const list = bucket.list;
    const K = Math.min(list.length, Math.max(1, bucket.quota));
    if (K >= list.length) {
      for (const s of list) {
        rawClusters.push({
          groupId: s.groupId,
          isShortTier: s.isShortTier,
          clumpKey: s.clumpKey,
          members: [s],
        });
      }
      continue;
    }

    // Deterministic farthest-point medoid seeding in Lock+Flow metric space
    let firstSeed = 0;
    let bestLen = -1;
    for (let i = 0; i < list.length; i++) {
      if (list[i].arcLength > bestLen) {
        bestLen = list[i].arcLength;
        firstSeed = i;
      }
    }

    const medoidIndices = new Int32Array(K);
    medoidIndices[0] = firstSeed;
    const minDist = new Float32Array(list.length).fill(Infinity);
    const assign = new Int32Array(list.length);

    for (let k = 1; k < K; k++) {
      const prevMedoid = list[medoidIndices[k - 1]];
      let farthestIdx = 0;
      let farthestD = -1;
      for (let i = 0; i < list.length; i++) {
        const d = strandLockFlowDistance(
          list[i],
          prevMedoid,
          invRootScale,
          invMidScale,
          invTipScale
        );
        if (d < minDist[i]) {
          minDist[i] = d;
          assign[i] = k - 1;
        }
        if (minDist[i] > farthestD) {
          farthestD = minDist[i];
          farthestIdx = i;
        }
      }
      medoidIndices[k] = farthestIdx;
    }

    // Nearest-medoid assignment + 1 pass medoid recentering
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < list.length; i++) {
        let bestK = 0;
        let bestD = Infinity;
        for (let k = 0; k < K; k++) {
          const d = strandLockFlowDistance(
            list[i],
            list[medoidIndices[k]],
            invRootScale,
            invMidScale,
            invTipScale
          );
          if (d < bestD) {
            bestD = d;
            bestK = k;
          }
        }
        assign[i] = bestK;
      }

      if (pass === 0) {
        const groupLists: number[][] = Array.from({ length: K }, () => []);
        for (let i = 0; i < list.length; i++) {
          groupLists[assign[i]].push(i);
        }
        for (let k = 0; k < K; k++) {
          const g = groupLists[k];
          if (g.length <= 2) continue;
          let cx = 0;
          let cy = 0;
          let cz = 0;
          let tx = 0;
          let ty = 0;
          let tz = 0;
          for (let j = 0; j < g.length; j++) {
            const st = list[g[j]];
            cx += st.midPos[0];
            cy += st.midPos[1];
            cz += st.midPos[2];
            tx += st.midTan[0];
            ty += st.midTan[1];
            tz += st.midTan[2];
          }
          const invG = 1 / g.length;
          cx *= invG;
          cy *= invG;
          cz *= invG;
          const tl = Math.hypot(tx, ty, tz) || 1;
          tx /= tl;
          ty /= tl;
          tz /= tl;

          let bestMed = g[0];
          let bestScore = Infinity;
          for (let j = 0; j < g.length; j++) {
            const st = list[g[j]];
            const distMid = Math.hypot(
              st.midPos[0] - cx,
              st.midPos[1] - cy,
              st.midPos[2] - cz
            );
            const tDot =
              st.midTan[0] * tx + st.midTan[1] * ty + st.midTan[2] * tz;
            const sc = distMid * invMidScale + 1.5 * (1 - tDot);
            if (sc < bestScore) {
              bestScore = sc;
              bestMed = g[j];
            }
          }
          medoidIndices[k] = bestMed;
        }
      }
    }

    const grouped: ExportSpaceStrandRecord[][] = Array.from(
      { length: K },
      () => []
    );
    for (let i = 0; i < list.length; i++) {
      grouped[assign[i]].push(list[i]);
    }
    for (let k = 0; k < K; k++) {
      if (grouped[k].length === 0) continue;
      rawClusters.push({
        groupId: grouped[k][0].groupId,
        isShortTier: grouped[k][0].isShortTier,
        clumpKey: grouped[k][0].clumpKey,
        members: grouped[k],
      });
    }
  }

  // Percentile-guided safety split pass:
  // Always split genuine cross-head empty gaps (an interior gap `> gapThresh` in `sortedLat`) right at the gap,
  // and refine opposing-normal / wide-core sub-locks strictly within `maxWidthSplitBudget` (`targetCardCount * 1.18`)!
  const finalClusters: RawCardCluster[] = [];
  const queue = rawClusters.slice();
  const maxWidthSplitBudget = Math.max(
    buckets.length + 6,
    Math.round(targetCardCount * 1.18)
  );
  // Process largest clusters first so the split budget goes to the widest locks
  queue.sort((a, b) => a.members.length - b.members.length);

  while (queue.length > 0) {
    const cl = queue.pop()!;
    const m = cl.members;
    if (m.length <= 1) {
      finalClusters.push(cl);
      continue;
    }

    let mx = 0;
    let my = 0;
    let mz = 0;
    let tx = 0;
    let ty = 0;
    let tz = 0;
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (let i = 0; i < m.length; i++) {
      mx += m[i].midPos[0];
      my += m[i].midPos[1];
      mz += m[i].midPos[2];
      tx += m[i].midTan[0];
      ty += m[i].midTan[1];
      tz += m[i].midTan[2];
      nx += m[i].outNormal[0];
      ny += m[i].outNormal[1];
      nz += m[i].outNormal[2];
    }
    const invM = 1 / m.length;
    mx *= invM;
    my *= invM;
    mz *= invM;
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl;
    ty /= tl;
    tz /= tl;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl;
    ny /= nl;
    nz /= nl;

    let bx = ty * nz - tz * ny;
    let by = tz * nx - tx * nz;
    let bz = tx * ny - ty * nx;
    const bl = Math.hypot(bx, by, bz);
    if (bl < 1e-5) {
      bx = 1;
      by = 0;
      bz = 0;
    } else {
      bx /= bl;
      by /= bl;
      bz /= bl;
    }

    let minTanDot = 1;
    let minNormDot = 1;
    const latVals = new Float32Array(m.length);
    for (let i = 0; i < m.length; i++) {
      const dx = m[i].midPos[0] - mx;
      const dy = m[i].midPos[1] - my;
      const dz = m[i].midPos[2] - mz;
      latVals[i] = dx * bx + dy * by + dz * bz;
      const tDot =
        m[i].midTan[0] * tx + m[i].midTan[1] * ty + m[i].midTan[2] * tz;
      const nDot =
        m[i].outNormal[0] * nx +
        m[i].outNormal[1] * ny +
        m[i].outNormal[2] * nz;
      if (tDot < minTanDot) minTanDot = tDot;
      if (nDot < minNormDot) minNormDot = nDot;
    }

    const sortedLat = Float32Array.from(latVals).sort();
    const loIdx = Math.floor((m.length - 1) * 0.08);
    const hiIdx = Math.ceil((m.length - 1) * 0.92);
    const coreSpan = sortedLat[hiIdx] - sortedLat[loIdx];

    let maxLatGap = 0;
    let maxGapSplitVal = sortedLat[m.length >>> 1];
    for (let i = 0; i < m.length - 1; i++) {
      const gap = sortedLat[i + 1] - sortedLat[i];
      if (gap > maxLatGap) {
        maxLatGap = gap;
        maxGapSplitVal = 0.5 * (sortedLat[i] + sortedLat[i + 1]);
      }
    }

    const maxCoreWidth = (cl.isShortTier ? 0.95 : 1.55) * gltfUnitsPerCm;
    const hardEmptyGapThresh = (cl.isShortTier ? 2.2 : 3.2) * gltfUnitsPerCm;
    const currentTotal = finalClusters.length + queue.length + 1;
    const mustSplitCrossHeadGap = maxLatGap > hardEmptyGapThresh;
    const shouldSplitSubLock =
      currentTotal < maxWidthSplitBudget &&
      (coreSpan > maxCoreWidth || minTanDot < 0.1 || minNormDot < -0.35);

    if (!mustSplitCrossHeadGap && !shouldSplitSubLock) {
      finalClusters.push(cl);
      continue;
    }

    const left: ExportSpaceStrandRecord[] = [];
    const right: ExportSpaceStrandRecord[] = [];
    if (mustSplitCrossHeadGap) {
      for (let i = 0; i < m.length; i++) {
        if (latVals[i] <= maxGapSplitVal && left.length < m.length - 1) {
          left.push(m[i]);
        } else {
          right.push(m[i]);
        }
      }
    } else if (minNormDot < -0.25) {
      for (let i = 0; i < m.length; i++) {
        const nDot =
          m[i].outNormal[0] * nx +
          m[i].outNormal[1] * ny +
          m[i].outNormal[2] * nz;
        if (nDot >= 0) left.push(m[i]);
        else right.push(m[i]);
      }
    } else {
      const medianLat = sortedLat[m.length >>> 1];
      for (let i = 0; i < m.length; i++) {
        if (latVals[i] <= medianLat && left.length < m.length - 1) {
          left.push(m[i]);
        } else {
          right.push(m[i]);
        }
      }
    }

    if (left.length === 0 || right.length === 0) {
      const half = m.length >>> 1;
      finalClusters.push(
        { ...cl, members: m.slice(0, half) },
        { ...cl, members: m.slice(half) }
      );
    } else {
      queue.push(
        { ...cl, clumpKey: left[0].clumpKey, members: left },
        { ...cl, clumpKey: right[0].clumpKey, members: right }
      );
    }
  }

  // Sort deterministically by `(groupId, isShortTier, -meanRootY, clumpKey)`
  finalClusters.sort((a, b) => {
    if (a.groupId !== b.groupId) return a.groupId - b.groupId;
    if (a.isShortTier !== b.isShortTier) return a.isShortTier ? 1 : -1;
    return b.members[0].rootPos[1] - a.members[0].rootPos[1];
  });

  return finalClusters;
}

interface BuiltCardStripData {
  cardIndex: number;
  groupId: number;
  clumpKey: number;
  isShortTier: boolean;
  members: ExportSpaceStrandRecord[];
  /** `(lengthSegments + 1) * 3` spine centers */
  spine: Float32Array;
  /** `(lengthSegments + 1) * 3` unit tangents `T[s]` */
  tangents: Float32Array;
  /** `(lengthSegments + 1) * 3` unit lateral axes `B[s]` */
  binormals: Float32Array;
  /** `(lengthSegments + 1) * 3` unit outward normals `N[s]` */
  normals: Float32Array;
  /** `lengthSegments + 1` half-widths in glTF units */
  halfWidths: Float32Array;
  /** `lengthSegments + 1` max depth relief in glTF units */
  camberDepths: Float32Array;
  arcLengthGltf: number;
  maxWidthGltf: number;
  meanColor: [number, number, number];
  tileIndex: number;
  uvRect: [number, number, number, number];
}

function resampleCatmullRomAtParam(
  pts: Float32Array,
  P: number,
  vNorm: number,
  outPt: Float32Array,
  outOffset: number
): void {
  if (P <= 2) {
    const t = clamp(vNorm, 0, 1);
    const inv = 1 - t;
    outPt[outOffset] = pts[0] * inv + pts[(P - 1) * 3] * t;
    outPt[outOffset + 1] = pts[1] * inv + pts[(P - 1) * 3 + 1] * t;
    outPt[outOffset + 2] = pts[2] * inv + pts[(P - 1) * 3 + 2] * t;
    return;
  }
  const f = clamp(vNorm, 0, 1) * (P - 1);
  const i1 = Math.min(P - 1, Math.floor(f));
  const i2 = Math.min(P - 1, i1 + 1);
  const i0 = Math.max(0, i1 - 1);
  const i3 = Math.min(P - 1, i2 + 1);
  const t = f - i1;
  const t2 = t * t;
  const t3 = t2 * t;

  const w0 = -0.5 * t3 + t2 - 0.5 * t;
  const w1 = 1.5 * t3 - 2.5 * t2 + 1.0;
  const w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
  const w3 = 0.5 * t3 - 0.5 * t2;

  const a0 = i0 * 3;
  const a1 = i1 * 3;
  const a2 = i2 * 3;
  const a3 = i3 * 3;

  outPt[outOffset] =
    pts[a0] * w0 + pts[a1] * w1 + pts[a2] * w2 + pts[a3] * w3;
  outPt[outOffset + 1] =
    pts[a0 + 1] * w0 + pts[a1 + 1] * w1 + pts[a2 + 1] * w2 + pts[a3 + 1] * w3;
  outPt[outOffset + 2] =
    pts[a0 + 2] * w0 + pts[a1 + 2] * w1 + pts[a2 + 2] * w2 + pts[a3 + 2] * w3;
}

function buildTaperedStripsAndAtlasLayout(
  clusters: RawCardCluster[],
  P: number,
  config: HairCardsExportConfig,
  gltfUnitsPerCm: number
): {
  strips: BuiltCardStripData[];
  tileCols: number;
  tileRows: number;
  usedTiles: number;
} {
  const L = config.lengthSegments;
  const rows = L + 1;

  // Elongated vertical UV tile grid (`1:4` tile aspect ratio matching slender hair strips):
  // Up to 64 distinct tiles (`16 x 4`) at 512px, or up to 128 distinct tiles (`16 x 8`) at 1024/2048px!
  const maxTiles = config.atlasSize >= 1024 ? 128 : 64;
  let tileCols = 4;
  let tileRows = 1;
  if (clusters.length <= 8) {
    tileCols = 4;
    tileRows = 2;
  } else if (clusters.length <= 16) {
    tileCols = 8;
    tileRows = 2;
  } else if (clusters.length <= 32) {
    tileCols = 8;
    tileRows = 4;
  } else if (clusters.length <= 64 || maxTiles === 64) {
    tileCols = 16;
    tileRows = 4;
  } else {
    tileCols = 16;
    tileRows = 8;
  }
  const totalSlots = tileCols * tileRows;
  const usedTiles = Math.min(totalSlots, Math.max(1, clusters.length));

  // Leave a 3.5-texel gutter inside every UV tile so mipmaps never bleed across adjacent card tiles
  const padU = 3.5 / config.atlasSize;
  const padV = 3.5 / config.atlasSize;

  const strips: BuiltCardStripData[] = new Array(clusters.length);
  const memberResampled = new Float32Array(rows * 3);
  const medoidResampled = new Float32Array(rows * 3);

  for (let ci = 0; ci < clusters.length; ci++) {
    const cl = clusters[ci];
    const members = cl.members;
    const mCount = members.length;

    const spine = new Float32Array(rows * 3);
    const tangents = new Float32Array(rows * 3);
    const binormals = new Float32Array(rows * 3);
    const normals = new Float32Array(rows * 3);

    // Compute length-weighted cluster centroid curve + select the central medoid strand
    // so curved locks, braid S-lobes, and waves retain their authentic 3D curve (never flattening into rigid planks!)
    let wSum = 0;
    let avgNx = 0;
    let avgNy = 0;
    let avgNz = 0;
    let avgCr = 0;
    let avgCg = 0;
    let avgCb = 0;
    let meanMidX = 0;
    let meanMidY = 0;
    let meanMidZ = 0;

    for (let m = 0; m < mCount; m++) {
      const st = members[m];
      const w = Math.max(1e-4, st.arcLength);
      wSum += w;
      avgNx += st.outNormal[0] * w;
      avgNy += st.outNormal[1] * w;
      avgNz += st.outNormal[2] * w;
      avgCr += st.meanColor[0] * w;
      avgCg += st.meanColor[1] * w;
      avgCb += st.meanColor[2] * w;
      meanMidX += st.midPos[0] * w;
      meanMidY += st.midPos[1] * w;
      meanMidZ += st.midPos[2] * w;

      for (let s = 0; s < rows; s++) {
        resampleCatmullRomAtParam(
          st.pts,
          P,
          s / L,
          memberResampled,
          s * 3
        );
        const s3 = s * 3;
        spine[s3] += memberResampled[s3] * w;
        spine[s3 + 1] += memberResampled[s3 + 1] * w;
        spine[s3 + 2] += memberResampled[s3 + 2] * w;
      }
    }

    const invW = 1 / Math.max(1e-8, wSum);
    for (let i = 0; i < rows * 3; i++) spine[i] *= invW;
    avgCr *= invW;
    avgCg *= invW;
    avgCb *= invW;
    meanMidX *= invW;
    meanMidY *= invW;
    meanMidZ *= invW;

    // Find central full-length medoid strand closest to cluster midPos (biasing slightly toward longer core strands)
    let maxMemberLen = 0;
    for (let m = 0; m < mCount; m++) {
      if (members[m].arcLength > maxMemberLen) {
        maxMemberLen = members[m].arcLength;
      }
    }
    let medoidStrand = members[0];
    let bestMedScore = Infinity;
    for (let m = 0; m < mCount; m++) {
      const st = members[m];
      const dMid = Math.hypot(
        st.midPos[0] - meanMidX,
        st.midPos[1] - meanMidY,
        st.midPos[2] - meanMidZ
      );
      const shortPen =
        maxMemberLen > 1e-5
          ? Math.max(0, 0.88 - st.arcLength / maxMemberLen) * maxMemberLen * 0.45
          : 0;
      const sc = dMid + shortPen;
      if (sc < bestMedScore) {
        bestMedScore = sc;
        medoidStrand = st;
      }
    }

    // Blend 62% central medoid curve + 38% smooth centroid curve so braid weaves & curls stay lively and curved!
    for (let s = 0; s < rows; s++) {
      resampleCatmullRomAtParam(
        medoidStrand.pts,
        P,
        s / L,
        medoidResampled,
        s * 3
      );
      const s3 = s * 3;
      spine[s3] = medoidResampled[s3] * 0.62 + spine[s3] * 0.38;
      spine[s3 + 1] = medoidResampled[s3 + 1] * 0.62 + spine[s3 + 1] * 0.38;
      spine[s3 + 2] = medoidResampled[s3 + 2] * 0.62 + spine[s3 + 2] * 0.38;
    }

    let refNl = Math.hypot(avgNx, avgNy, avgNz);
    if (refNl < 1e-5) {
      avgNx = 0;
      avgNy = 0;
      avgNz = 1;
      refNl = 1;
    }
    avgNx /= refNl;
    avgNy /= refNl;
    avgNz /= refNl;

    // Parallel-transport smooth non-twisting frame `(T[s], B[s], N[s])` along `spine`
    let prevNx = avgNx;
    let prevNy = avgNy;
    let prevNz = avgNz;
    let arcLengthGltf = 0;

    for (let s = 0; s < rows; s++) {
      const sPrev = Math.max(0, s - 1);
      const sNext = Math.min(rows - 1, s + 1);
      let tx = spine[sNext * 3] - spine[sPrev * 3];
      let ty = spine[sNext * 3 + 1] - spine[sPrev * 3 + 1];
      let tz = spine[sNext * 3 + 2] - spine[sPrev * 3 + 2];
      const tl = Math.hypot(tx, ty, tz);
      if (tl > 1e-7) {
        tx /= tl;
        ty /= tl;
        tz /= tl;
      } else {
        tx = medoidStrand.rootTan[0];
        ty = medoidStrand.rootTan[1];
        tz = medoidStrand.rootTan[2];
      }

      if (s > 0) {
        arcLengthGltf += Math.hypot(
          spine[s * 3] - spine[(s - 1) * 3],
          spine[s * 3 + 1] - spine[(s - 1) * 3 + 1],
          spine[s * 3 + 2] - spine[(s - 1) * 3 + 2]
        );
      }

      let nx = prevNx * 0.82 + avgNx * 0.18;
      let ny = prevNy * 0.82 + avgNy * 0.18;
      let nz = prevNz * 0.82 + avgNz * 0.18;
      const nDotT = nx * tx + ny * ty + nz * tz;
      nx -= tx * nDotT;
      ny -= ty * nDotT;
      nz -= tz * nDotT;
      let nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-5) {
        if (Math.abs(ty) < 0.9) {
          nx = -tz;
          ny = 0;
          nz = tx;
        } else {
          nx = 1;
          ny = 0;
          nz = 0;
        }
        nl = Math.hypot(nx, ny, nz) || 1;
      }
      nx /= nl;
      ny /= nl;
      nz /= nl;

      let bx = ty * nz - tz * ny;
      let by = tz * nx - tx * nz;
      let bz = tx * ny - ty * nx;
      const bl = Math.hypot(bx, by, bz) || 1;
      bx /= bl;
      by /= bl;
      bz /= bl;

      prevNx = nx;
      prevNy = ny;
      prevNz = nz;

      const s3 = s * 3;
      tangents[s3] = tx;
      tangents[s3 + 1] = ty;
      tangents[s3 + 2] = tz;
      binormals[s3] = bx;
      binormals[s3 + 1] = by;
      binormals[s3 + 2] = bz;
      normals[s3] = nx;
      normals[s3 + 1] = ny;
      normals[s3 + 2] = nz;
    }

    // Measure 78th-percentile lateral (`B[s]`) and depth (`N[s]`) spread of member fibers at each station `s`
    // so stray outliers never inflate slender lock ribbons (`~0.55–1.35 cm`) into wide `3 cm` sheets!
    const rawHalfW = new Float32Array(rows);
    const rawDepth = new Float32Array(rows);
    const minMidHalfW = (cl.isShortTier ? 0.12 : 0.22) * gltfUnitsPerCm;
    const maxAllowedHalfW = (cl.isShortTier ? 0.45 : 0.74) * gltfUnitsPerCm;
    const absUScratch = new Float32Array(mCount);
    const absDScratch = new Float32Array(mCount);

    for (let s = 0; s < rows; s++) {
      const vNorm = s / L;
      const s3 = s * 3;
      const cx = spine[s3];
      const cy = spine[s3 + 1];
      const cz = spine[s3 + 2];
      const bx = binormals[s3];
      const by = binormals[s3 + 1];
      const bz = binormals[s3 + 2];
      const nx = normals[s3];
      const ny = normals[s3 + 1];
      const nz = normals[s3 + 2];

      for (let m = 0; m < mCount; m++) {
        const st = members[m];
        resampleCatmullRomAtParam(st.pts, P, vNorm, memberResampled, 0);
        const dx = memberResampled[0] - cx;
        const dy = memberResampled[1] - cy;
        const dz = memberResampled[2] - cz;
        const fRad = st.radii[Math.min(P - 1, Math.round(vNorm * (P - 1)))];
        absUScratch[m] = Math.abs(dx * bx + dy * by + dz * bz) + fRad * 2.0;
        absDScratch[m] = Math.abs(dx * nx + dy * ny + dz * nz) + fRad * 1.4;
      }
      absUScratch.sort();
      absDScratch.sort();
      const qIdx = Math.min(mCount - 1, Math.floor((mCount - 1) * 0.78));
      const repAbsU = absUScratch[qIdx];
      const repAbsD = absDScratch[qIdx];

      const minEnv = minMidHalfW * (0.4 + 0.6 * Math.pow(1 - vNorm, 0.52));
      rawHalfW[s] = clamp(
        Math.max(minEnv, repAbsU * 1.04),
        0.035 * gltfUnitsPerCm,
        maxAllowedHalfW
      );
      rawDepth[s] = Math.min(
        rawHalfW[s] * 0.38,
        Math.max(0.016 * gltfUnitsPerCm, repAbsD)
      );
    }

    // Smooth width envelope + root seating pinch & tapered tip silhouette!
    const halfWidths = new Float32Array(rows);
    const camberDepths = new Float32Array(rows);
    let maxWidthGltf = 0;
    const peakMidHalfW =
      rawHalfW[Math.min(rows - 1, Math.max(1, Math.floor(rows * 0.35)))];

    for (let s = 0; s < rows; s++) {
      const sM = Math.max(0, s - 1);
      const sP = Math.min(rows - 1, s + 1);
      let hw = 0.25 * rawHalfW[sM] + 0.5 * rawHalfW[s] + 0.25 * rawHalfW[sP];
      const vNorm = s / L;

      const rootPinch = 0.76 + 0.24 * smoothstep(0, 0.18, vNorm);
      const tipTaperFactor = 1 - 0.78 * smoothstep(0.54, 1.0, vNorm);
      const targetTipHw = peakMidHalfW * tipTaperFactor;
      if (vNorm > 0.54) {
        const blend = smoothstep(0.54, 1.0, vNorm) * 0.76;
        hw = hw * (1 - blend) + Math.min(hw, targetTipHw) * blend;
      }
      hw = Math.max(
        0.03 * gltfUnitsPerCm,
        hw * rootPinch * config.widthScale
      );
      halfWidths[s] = hw;
      camberDepths[s] = Math.min(
        hw * 0.34,
        0.25 * rawDepth[sM] + 0.5 * rawDepth[s] + 0.25 * rawDepth[sP]
      );
      if (hw * 2 > maxWidthGltf) maxWidthGltf = hw * 2;
    }

    // Assign atlas tile: 1:1 dedicated tile for the first `usedTiles` cards; overflow cards share the closest visual tile
    let tileIndex = ci;
    if (ci >= usedTiles) {
      let bestTile = 0;
      let bestDist = Infinity;
      for (let t = 0; t < usedTiles; t++) {
        const ref = strips[t];
        if (ref.isShortTier !== cl.isShortTier) continue;
        const dc = Math.hypot(
          ref.meanColor[0] - avgCr,
          ref.meanColor[1] - avgCg,
          ref.meanColor[2] - avgCb
        );
        const dm =
          Math.abs(ref.members.length - mCount) /
          Math.max(1, ref.members.length + mCount);
        const dl =
          Math.abs(ref.arcLengthGltf - arcLengthGltf) /
          Math.max(1e-5, ref.arcLengthGltf + arcLengthGltf);
        const d = dc * 2.2 + dm + dl;
        if (d < bestDist) {
          bestDist = d;
          bestTile = t;
        }
      }
      tileIndex = bestTile;
    }

    const col = tileIndex % tileCols;
    const row = Math.floor(tileIndex / tileCols);
    const u0 = col / tileCols + padU;
    const u1 = (col + 1) / tileCols - padU;
    const v0 = row / tileRows + padV;
    const v1 = (row + 1) / tileRows - padV;

    strips[ci] = {
      cardIndex: ci,
      groupId: cl.groupId,
      clumpKey: cl.clumpKey,
      isShortTier: cl.isShortTier,
      members,
      spine,
      tangents,
      binormals,
      normals,
      halfWidths,
      camberDepths,
      arcLengthGltf,
      maxWidthGltf,
      meanColor: [avgCr, avgCg, avgCb],
      tileIndex,
      uvRect: [u0, v0, u1, v1],
    };
  }

  return { strips, tileCols, tileRows, usedTiles };
}

function dilateColorAndFlowBorders(
  colorAlpha: Uint8Array,
  flowRgba: Uint8Array,
  width: number,
  height: number,
  passes = 4
): void {
  const total = width * height;
  const filled = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (colorAlpha[i * 4 + 3] > 6) filled[i] = 1;
  }

  const nextFilled = new Uint8Array(total);
  const dirs = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, 1],
  ];

  for (let pass = 0; pass < passes; pass++) {
    nextFilled.set(filled);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (filled[idx]) continue;

        let sr = 0;
        let sg = 0;
        let sb = 0;
        let fx = 0;
        let fy = 0;
        let count = 0;
        for (let d = 0; d < 8; d++) {
          const nx = x + dirs[d][0];
          const ny = y + dirs[d][1];
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
          const nIdx = ny * width + nx;
          if (!filled[nIdx]) continue;
          const n4 = nIdx * 4;
          sr += colorAlpha[n4];
          sg += colorAlpha[n4 + 1];
          sb += colorAlpha[n4 + 2];
          fx += flowRgba[n4];
          fy += flowRgba[n4 + 1];
          count++;
        }

        if (count > 0) {
          const i4 = idx * 4;
          colorAlpha[i4] = Math.round(sr / count);
          colorAlpha[i4 + 1] = Math.round(sg / count);
          colorAlpha[i4 + 2] = Math.round(sb / count);
          flowRgba[i4] = Math.round(fx / count);
          flowRgba[i4 + 1] = Math.round(fy / count);
          flowRgba[i4 + 2] = 128;
          flowRgba[i4 + 3] = 255;
          nextFilled[idx] = 1;
        }
      }
    }
    filled.set(nextFilled);
  }
}

interface RenderCardFiberSpec {
  strand: ExportSpaceStrandRecord;
  /** Additional lateral UV offset in `[-0.36, +0.36]` for sub-fiber synthesis */
  uJitter: number;
  /** Wave phase for subtle natural fiber separation */
  wavePhase: number;
  /** Normalized `V` station where this individual hair fiber terminates (`0.54 .. 0.995`) */
  tipEndV: number;
  /** Deterministic `[0..1)` variation seed */
  seed01: number;
}

/**
 * Bakes 4 aligned RGBA8 texture atlases (`Color+Alpha`, `Alpha`, `Flow`, `Depth`)
 * with crisp individual hair fibers, staggered multi-strand alpha-cutout tips & margins,
 * back-to-front layer self-shadowing, and cylindrical inter-fiber groove contrast.
 */
function bakeHairCardAtlases(
  strips: BuiltCardStripData[],
  P: number,
  config: HairCardsExportConfig,
  tileCols: number,
  tileRows: number,
  usedTiles: number
): HairCardsAtlasSet {
  const W = config.atlasSize;
  const H = config.atlasSize;
  const totalPixels = W * H;

  const colorAccumR = new Float32Array(totalPixels);
  const colorAccumG = new Float32Array(totalPixels);
  const colorAccumB = new Float32Array(totalPixels);
  const alphaAccum = new Float32Array(totalPixels);
  const flowAccumX = new Float32Array(totalPixels);
  const flowAccumY = new Float32Array(totalPixels);
  const flowWeight = new Float32Array(totalPixels);
  const depthMax = new Float32Array(totalPixels);

  const L = config.lengthSegments;
  const ptScratch = new Float32Array(3);
  const midStation = Math.floor(L / 2) * 3;

  for (let tileIdx = 0; tileIdx < usedTiles; tileIdx++) {
    const strip = strips[tileIdx];
    if (!strip) continue;

    const [u0, v0, u1, v1] = strip.uvRect;
    const tileMinX = Math.max(0, Math.floor(u0 * W - 2));
    const tileMaxX = Math.min(W - 1, Math.ceil(u1 * W + 2));
    const tileMinY = Math.max(0, Math.floor(v0 * H - 2));
    const tileMaxY = Math.min(H - 1, Math.ceil(v1 * H + 2));
    const tilePxW = Math.max(6, (u1 - u0) * W);
    const tilePxH = Math.max(12, (v1 - v0) * H);

    // Order member strands back-to-front along the strip's outward normal
    const ordered = strip.members.slice().sort((a, b) => {
      const da =
        (a.midPos[0] - strip.spine[midStation]) * strip.normals[midStation] +
        (a.midPos[1] - strip.spine[midStation + 1]) *
          strip.normals[midStation + 1] +
        (a.midPos[2] - strip.spine[midStation + 2]) *
          strip.normals[midStation + 2];
      const db =
        (b.midPos[0] - strip.spine[midStation]) * strip.normals[midStation] +
        (b.midPos[1] - strip.spine[midStation + 1]) *
          strip.normals[midStation + 1] +
        (b.midPos[2] - strip.spine[midStation + 2]) *
          strip.normals[midStation + 2];
      return da - db;
    });

    let maxArcLen = 1e-5;
    for (let i = 0; i < ordered.length; i++) {
      if (ordered[i].arcLength > maxArcLen) maxArcLen = ordered[i].arcLength;
    }

    // Build 20–32 distinct crisp hair fibers per tile (spawning companion sub-fibers when a lock has < 20 strands)
    const minFibersPerTile = 20;
    const maxFibersPerTile = 32;
    const renderFibers: RenderCardFiberSpec[] = [];
    const stride =
      ordered.length > maxFibersPerTile
        ? ordered.length / maxFibersPerTile
        : 1;
    const baseCount = Math.min(ordered.length, maxFibersPerTile);

    for (let i = 0; i < baseCount; i++) {
      const st = ordered[Math.min(ordered.length - 1, Math.floor(i * stride))];
      const seed01 = ((tileIdx * 131 + i * 73 + 19) % 251) / 251;
      const lenRatio = clamp(st.arcLength / maxArcLen, 0.55, 1.0);
      const midHw = Math.max(1e-6, strip.halfWidths[Math.floor(L / 2)]);
      const midLat =
        (st.midPos[0] - strip.spine[midStation]) * strip.binormals[midStation] +
        (st.midPos[1] - strip.spine[midStation + 1]) *
          strip.binormals[midStation + 1] +
        (st.midPos[2] - strip.spine[midStation + 2]) *
          strip.binormals[midStation + 2];
      const edgeFrac = clamp(Math.abs(midLat) / midHw, 0, 1);
      const tipEndV = clamp(
        0.64 + 0.355 * lenRatio - 0.14 * edgeFrac - 0.08 * seed01,
        0.54,
        0.995
      );
      renderFibers.push({
        strand: st,
        uJitter: (seed01 - 0.5) * 0.08,
        wavePhase: seed01 * Math.PI * 2,
        tipEndV,
        seed01,
      });
    }

    while (renderFibers.length < minFibersPerTile && ordered.length > 0) {
      const idx = renderFibers.length;
      const st = ordered[idx % ordered.length];
      const seed01 = ((tileIdx * 197 + idx * 89 + 43) % 257) / 257;
      // Spread synthesized sub-fibers evenly across `[-0.36, +0.36]` so narrow clusters still show crisp separated hair strands
      const slotT =
        (idx - baseCount + 0.5) /
        Math.max(1, minFibersPerTile - baseCount);
      const uJitter = (slotT * 2 - 1) * 0.35 + (seed01 - 0.5) * 0.06;
      const edgeFrac = Math.min(1, Math.abs(uJitter) / 0.36);
      const lenRatio = clamp(st.arcLength / maxArcLen, 0.58, 1.0);
      const tipEndV = clamp(
        0.62 + 0.37 * lenRatio - 0.16 * edgeFrac - 0.09 * seed01,
        0.52,
        0.992
      );
      // Insert companion sub-fibers behind the primary foreground crown strands (`unshift` for deeper layers)
      renderFibers.unshift({
        strand: st,
        uJitter,
        wavePhase: seed01 * Math.PI * 2,
        tipEndV,
        seed01,
      });
    }

    // Crisp individual fiber stroke radius (`~0.85..1.55 px`, never fat 8–19 px tape blobs!)
    const baseFiberRadiusPx = clamp(tilePxW / 21, 0.85, 1.58);
    const sampleSteps = Math.max(P * 3, Math.ceil(tilePxH * 0.95));
    const uCoords = new Float32Array(sampleSteps + 1);
    const vCoords = new Float32Array(sampleSteps + 1);
    const dCoords = new Float32Array(sampleSteps + 1);
    const crArr = new Float32Array(sampleSteps + 1);
    const cgArr = new Float32Array(sampleSteps + 1);
    const cbArr = new Float32Array(sampleSteps + 1);

    for (let fi = 0; fi < renderFibers.length; fi++) {
      const fb = renderFibers[fi];
      const st = fb.strand;
      const layerT =
        renderFibers.length > 1 ? fi / (renderFibers.length - 1) : 1;
      // Back-to-front layer self-shadowing (`0.54x` deep under-strands -> `1.0x` sunlit foreground fibers)
      const layerAo = 0.54 + 0.46 * Math.pow(layerT, 0.72);
      const strandVar = 0.86 + 0.22 * fb.seed01;
      const activeSteps = Math.max(
        4,
        Math.min(sampleSteps, Math.round(fb.tipEndV * sampleSteps))
      );

      for (let k = 0; k <= activeSteps; k++) {
        const fiberProgress = k / activeSteps; // 0 .. 1 along this strand
        const vLocal = (k / sampleSteps); // 0 .. tipEndV in card UV space
        resampleCatmullRomAtParam(st.pts, P, fiberProgress, ptScratch, 0);

        const sf = vLocal * L;
        const s0 = Math.min(L, Math.floor(sf));
        const s1 = Math.min(L, s0 + 1);
        const stF = sf - s0;
        const stI = 1 - stF;
        const a3 = s0 * 3;
        const b3 = s1 * 3;

        const cx = strip.spine[a3] * stI + strip.spine[b3] * stF;
        const cy = strip.spine[a3 + 1] * stI + strip.spine[b3 + 1] * stF;
        const cz = strip.spine[a3 + 2] * stI + strip.spine[b3 + 2] * stF;

        const bx = strip.binormals[a3] * stI + strip.binormals[b3] * stF;
        const by =
          strip.binormals[a3 + 1] * stI + strip.binormals[b3 + 1] * stF;
        const bz =
          strip.binormals[a3 + 2] * stI + strip.binormals[b3 + 2] * stF;

        const nx = strip.normals[a3] * stI + strip.normals[b3] * stF;
        const ny = strip.normals[a3 + 1] * stI + strip.normals[b3 + 1] * stF;
        const nz = strip.normals[a3 + 2] * stI + strip.normals[b3 + 2] * stF;

        const hw = Math.max(
          1e-6,
          strip.halfWidths[s0] * stI + strip.halfWidths[s1] * stF
        );
        const cd = Math.max(
          1e-6,
          strip.camberDepths[s0] * stI + strip.camberDepths[s1] * stF
        );

        const dx = ptScratch[0] - cx;
        const dy = ptScratch[1] - cy;
        const dz = ptScratch[2] - cz;

        // Compress lateral projection softly with `tanh`-like curve + sub-fiber `uJitter` & micro-wave
        const rawLat = (dx * bx + dy * by + dz * bz) / hw;
        const softLat = rawLat / (1 + 0.35 * Math.abs(rawLat));
        const microWaveU =
          0.024 * Math.sin(vLocal * Math.PI * 3.5 + fb.wavePhase);
        // Taper sub-fiber spread slightly inward toward the lock tip while keeping distinct serrated tip strands!
        const tipGather = 1 - 0.28 * smoothstep(0.55, 1.0, vLocal);
        const uLocal = clamp(
          0.5 + (softLat * 0.38 + fb.uJitter) * tipGather + microWaveU,
          0.05,
          0.95
        );
        const depthNorm = clamp(
          0.22 +
            0.52 * layerT +
            ((dx * nx + dy * ny + dz * nz) / (cd * 2.4)) * 0.24,
          0.06,
          0.98
        );

        uCoords[k] = (u0 + (u1 - u0) * uLocal) * (W - 1);
        vCoords[k] = (v0 + (v1 - v0) * vLocal) * (H - 1);
        dCoords[k] = depthNorm;

        const cf = fiberProgress * (P - 1);
        const c0 = Math.min(P - 1, Math.floor(cf));
        const c1 = Math.min(P - 1, c0 + 1);
        const ct = cf - c0;
        const ci0 = 1 - ct;
        const cav = st.cavity[c0] * ci0 + st.cavity[c1] * ct;
        const rootAo = 0.64 + 0.36 * smoothstep(0, 0.22, vLocal);
        const cavAo = 1 - cav * 0.28;
        const gain = strandVar * layerAo * rootAo * cavAo;

        crArr[k] = (st.rgb[c0 * 3] * ci0 + st.rgb[c1 * 3] * ct) * gain;
        cgArr[k] = (st.rgb[c0 * 3 + 1] * ci0 + st.rgb[c1 * 3 + 1] * ct) * gain;
        cbArr[k] = (st.rgb[c0 * 3 + 2] * ci0 + st.rgb[c1 * 3 + 2] * ct) * gain;
      }

      for (let k = 0; k <= activeSteps; k++) {
        const fiberProgress = k / activeSteps;
        const taperR =
          baseFiberRadiusPx *
          (0.42 + 0.58 * Math.pow(1 - fiberProgress, 0.55));
        const radPx = Math.max(0.62, taperR);
        const px = uCoords[k];
        const py = vCoords[k];

        const kPrev = Math.max(0, k - 1);
        const kNext = Math.min(activeSteps, k + 1);
        let fux = uCoords[kNext] - uCoords[kPrev];
        let fvy = vCoords[kNext] - vCoords[kPrev];
        const fl = Math.hypot(fux, fvy);
        if (fl > 1e-5) {
          fux /= fl;
          fvy /= fl;
        } else {
          fux = 0;
          fvy = 1;
        }

        const xStart = Math.max(tileMinX, Math.floor(px - radPx - 0.5));
        const xEnd = Math.min(tileMaxX, Math.ceil(px + radPx + 0.5));
        const yStart = Math.max(tileMinY, Math.floor(py - radPx - 0.5));
        const yEnd = Math.min(tileMaxY, Math.ceil(py + radPx + 0.5));

        const tipAlphaFade = 1 - 0.72 * smoothstep(0.84, 1.0, fiberProgress);

        for (let iy = yStart; iy <= yEnd; iy++) {
          const dy = iy - py;
          for (let ix = xStart; ix <= xEnd; ix++) {
            const dx = ix - px;
            const dist = Math.hypot(dx, dy);
            if (dist > radPx) continue;

            const rNorm = dist / radPx;
            const cylCrown = Math.sqrt(Math.max(0, 1 - rNorm * rNorm));
            const cov = clamp(cylCrown * 1.18 * tipAlphaFade, 0, 1);
            if (cov <= 1e-3) continue;

            const pIdx = iy * W + ix;
            // Rich cylindrical strand shading: dark `0.56x` inter-fiber crevices + `1.02x` melanin fiber crown!
            const fiberCylShade = 0.56 + 0.46 * Math.pow(cylCrown, 0.62);
            const sr = clamp(crArr[k] * fiberCylShade, 0, 1);
            const sg = clamp(cgArr[k] * fiberCylShade, 0, 1);
            const sb = clamp(cbArr[k] * fiberCylShade, 0, 1);

            const prevA = alphaAccum[pIdx];
            const outA = prevA + cov * (1 - prevA);
            const blend = outA > 1e-5 ? cov / outA : 1;
            colorAccumR[pIdx] = colorAccumR[pIdx] * (1 - blend) + sr * blend;
            colorAccumG[pIdx] = colorAccumG[pIdx] * (1 - blend) + sg * blend;
            colorAccumB[pIdx] = colorAccumB[pIdx] * (1 - blend) + sb * blend;
            alphaAccum[pIdx] = outA;

            flowAccumX[pIdx] += fux * cov;
            flowAccumY[pIdx] += fvy * cov;
            flowWeight[pIdx] += cov;

            const localHeight = clamp(
              dCoords[k] * 0.74 + cylCrown * 0.26,
              0,
              1
            );
            if (localHeight > depthMax[pIdx]) {
              depthMax[pIdx] = localHeight;
            }
          }
        }
      }
    }
  }

  const colorAlphaRgba = new Uint8Array(totalPixels * 4);
  const alphaRgba = new Uint8Array(totalPixels * 4);
  const flowRgba = new Uint8Array(totalPixels * 4);
  const depthRgba = new Uint8Array(totalPixels * 4);

  for (let i = 0; i < totalPixels; i++) {
    const i4 = i * 4;
    const aByte = Math.round(clamp(alphaAccum[i], 0, 1) * 255);

    if (aByte > 0) {
      colorAlphaRgba[i4] = linearToSrgbByte(colorAccumR[i]);
      colorAlphaRgba[i4 + 1] = linearToSrgbByte(colorAccumG[i]);
      colorAlphaRgba[i4 + 2] = linearToSrgbByte(colorAccumB[i]);
      colorAlphaRgba[i4 + 3] = aByte;
    }

    alphaRgba[i4] = aByte;
    alphaRgba[i4 + 1] = aByte;
    alphaRgba[i4 + 2] = aByte;
    alphaRgba[i4 + 3] = 255;

    if (flowWeight[i] > 1e-5) {
      let fx = flowAccumX[i];
      let fy = flowAccumY[i];
      const fl = Math.hypot(fx, fy) || 1;
      fx /= fl;
      fy /= fl;
      flowRgba[i4] = Math.round(clamp(fx * 0.5 + 0.5, 0, 1) * 255);
      flowRgba[i4 + 1] = Math.round(clamp(fy * 0.5 + 0.5, 0, 1) * 255);
      flowRgba[i4 + 2] = 128;
      flowRgba[i4 + 3] = 255;
    } else {
      flowRgba[i4] = 128;
      flowRgba[i4 + 1] = 255;
      flowRgba[i4 + 2] = 128;
      flowRgba[i4 + 3] = 255;
    }

    const dByte = Math.round(clamp(depthMax[i], 0, 1) * 255);
    depthRgba[i4] = dByte;
    depthRgba[i4 + 1] = dByte;
    depthRgba[i4 + 2] = dByte;
    depthRgba[i4 + 3] = 255;
  }

  // Dilate RGB & Flow colors 4px into transparent background so `alphaMode: "MASK"` cutouts have zero dark fringe
  dilateColorAndFlowBorders(colorAlphaRgba, flowRgba, W, H, 4);

  return {
    width: W,
    height: H,
    tileCols,
    tileRows,
    usedTiles,
    colorAlphaRgba,
    alphaRgba,
    flowRgba,
    depthRgba,
    colorAlphaPng: encodeRgbaToPng(colorAlphaRgba, W, H),
    alphaPng: encodeRgbaToPng(alphaRgba, W, H),
    flowPng: encodeRgbaToPng(flowRgba, W, H),
    depthPng: encodeRgbaToPng(depthRgba, W, H),
  };
}

function buildCombinedStripsMeshBuffers(
  strips: BuiltCardStripData[],
  config: HairCardsExportConfig
): {
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
} {
  const L = config.lengthSegments;
  const C = config.crossSegments;
  const rows = L + 1;
  const cols = C + 1;
  const vertsPerCard = rows * cols;
  const trisPerCard = L * C * 2;
  const nCards = strips.length;

  const totalVerts = nCards * vertsPerCard;
  const totalIndices = nCards * trisPerCard * 3;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const tangents = new Float32Array(totalVerts * 4);
  const uvs = new Float32Array(totalVerts * 2);
  const indices = new Uint32Array(totalIndices);

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  let vCursor = 0;
  let iCursor = 0;

  for (let ci = 0; ci < nCards; ci++) {
    const strip = strips[ci];
    const [u0, v0, u1, v1] = strip.uvRect;
    const baseVert = vCursor;

    for (let r = 0; r < rows; r++) {
      const vLocal = r / L;
      const r3 = r * 3;
      const cx = strip.spine[r3];
      const cy = strip.spine[r3 + 1];
      const cz = strip.spine[r3 + 2];
      const bx = strip.binormals[r3];
      const by = strip.binormals[r3 + 1];
      const bz = strip.binormals[r3 + 2];
      const nx = strip.normals[r3];
      const ny = strip.normals[r3 + 1];
      const nz = strip.normals[r3 + 2];
      const hw = strip.halfWidths[r];
      const camber = C === 2 ? strip.camberDepths[r] : 0;

      for (let c = 0; c < cols; c++) {
        const uLocal = c / C;
        const side = uLocal * 2 - 1; // -1 .. +1
        // Parabolic / V-camber crown: ridge proud along `+N`, edges tucked gently inward along `-N`
        const nOff = C === 2 ? camber * (0.45 - 0.95 * side * side) : 0;

        const px = cx + bx * (side * hw) + nx * nOff;
        const py = cy + by * (side * hw) + ny * nOff;
        const pz = cz + bz * (side * hw) + nz * nOff;

        if (px < minX) minX = px;
        if (py < minY) minY = py;
        if (pz < minZ) minZ = pz;
        if (px > maxX) maxX = px;
        if (py > maxY) maxY = py;
        if (pz > maxZ) maxZ = pz;

        // Smoothly fan normals outward toward card edges for lush 3D cylindrical specular shading
        let vnx = nx + bx * (side * 0.34);
        let vny = ny + by * (side * 0.34);
        let vnz = nz + bz * (side * 0.34);
        const vnl = Math.hypot(vnx, vny, vnz) || 1;
        vnx /= vnl;
        vny /= vnl;
        vnz /= vnl;

        // Orthonormalize `U`-axis tangent (`+B`) against vertex normal `vn` for glTF 2.0 `TANGENT` (`VEC4`)
        const bDotN = bx * vnx + by * vny + bz * vnz;
        let vtx = bx - vnx * bDotN;
        let vty = by - vny * bDotN;
        let vtz = bz - vnz * bDotN;
        const vtl = Math.hypot(vtx, vty, vtz) || 1;
        vtx /= vtl;
        vty /= vtl;
        vtz /= vtl;

        const p3 = vCursor * 3;
        const p4 = vCursor * 4;
        const p2 = vCursor * 2;

        positions[p3] = px;
        positions[p3 + 1] = py;
        positions[p3 + 2] = pz;

        normals[p3] = vnx;
        normals[p3 + 1] = vny;
        normals[p3 + 2] = vnz;

        tangents[p4] = vtx;
        tangents[p4 + 1] = vty;
        tangents[p4 + 2] = vtz;
        tangents[p4 + 3] = 1.0;

        uvs[p2] = u0 + (u1 - u0) * uLocal;
        uvs[p2 + 1] = v0 + (v1 - v0) * vLocal;

        vCursor++;
      }
    }

    for (let r = 0; r < L; r++) {
      for (let c = 0; c < C; c++) {
        const i00 = baseVert + r * cols + c;
        const i10 = i00 + 1;
        const i01 = baseVert + (r + 1) * cols + c;
        const i11 = i01 + 1;

        indices[iCursor++] = i00;
        indices[iCursor++] = i01;
        indices[iCursor++] = i10;

        indices[iCursor++] = i10;
        indices[iCursor++] = i01;
        indices[iCursor++] = i11;
      }
    }
  }

  if (!Number.isFinite(minX)) {
    minX = minY = minZ = maxX = maxY = maxZ = 0;
  }

  return {
    positions,
    normals,
    tangents,
    uvs,
    indices,
    boundsMin: [minX, minY, minZ],
    boundsMax: [maxX, maxY, maxZ],
  };
}

// ============================================================================
// Binary glTF 2.0 (.GLB) Writer & Roundtrip Parser
// ============================================================================

const GLB_MAGIC = 0x46546c67; // "glTF"
const GLB_CHUNK_JSON = 0x4e4f534a; // "JSON"
const GLB_CHUNK_BIN = 0x004e4942; // "BIN\0"

function align4(n: number): number {
  return (n + 3) & ~3;
}

function buildHairCardsGlbBinary(params: {
  sourceName: string;
  config: HairCardsExportConfig;
  placementMode: 'fittedTarget' | 'sourceMesh' | 'metaHumanApprox';
  gltfUnitsPerCm: number;
  previewTransform: HairCardsPreviewTransform;
  cardCount: number;
  sourceStrandCount: number;
  meshBuffers: ReturnType<typeof buildCombinedStripsMeshBuffers>;
  atlases: HairCardsAtlasSet;
}): Uint8Array {
  const { meshBuffers, atlases, config } = params;
  const posBytes = new Uint8Array(
    meshBuffers.positions.buffer,
    meshBuffers.positions.byteOffset,
    meshBuffers.positions.byteLength
  );
  const normBytes = new Uint8Array(
    meshBuffers.normals.buffer,
    meshBuffers.normals.byteOffset,
    meshBuffers.normals.byteLength
  );
  const tanBytes = new Uint8Array(
    meshBuffers.tangents.buffer,
    meshBuffers.tangents.byteOffset,
    meshBuffers.tangents.byteLength
  );
  const uvBytes = new Uint8Array(
    meshBuffers.uvs.buffer,
    meshBuffers.uvs.byteOffset,
    meshBuffers.uvs.byteLength
  );
  const idxBytes = new Uint8Array(
    meshBuffers.indices.buffer,
    meshBuffers.indices.byteOffset,
    meshBuffers.indices.byteLength
  );

  const chunks: {
    bytes: Uint8Array;
    target?: number;
    offset: number;
    length: number;
  }[] = [
    { bytes: posBytes, target: 34962, offset: 0, length: posBytes.byteLength },
    {
      bytes: normBytes,
      target: 34962,
      offset: 0,
      length: normBytes.byteLength,
    },
    { bytes: tanBytes, target: 34962, offset: 0, length: tanBytes.byteLength },
    { bytes: uvBytes, target: 34962, offset: 0, length: uvBytes.byteLength },
    { bytes: idxBytes, target: 34963, offset: 0, length: idxBytes.byteLength },
    {
      bytes: atlases.colorAlphaPng,
      offset: 0,
      length: atlases.colorAlphaPng.byteLength,
    },
    { bytes: atlases.alphaPng, offset: 0, length: atlases.alphaPng.byteLength },
    { bytes: atlases.flowPng, offset: 0, length: atlases.flowPng.byteLength },
    { bytes: atlases.depthPng, offset: 0, length: atlases.depthPng.byteLength },
  ];

  let binTotal = 0;
  for (const ch of chunks) {
    ch.offset = binTotal;
    binTotal = align4(binTotal + ch.length);
  }

  const binBuffer = new Uint8Array(binTotal);
  for (const ch of chunks) {
    binBuffer.set(ch.bytes, ch.offset);
  }

  const vertCount = meshBuffers.positions.length / 3;
  const idxCount = meshBuffers.indices.length;

  const gltfJson = {
    asset: {
      version: '2.0',
      generator: 'Mesh2Hair HairCards Exporter',
      extras: {
        format: 'mesh2hair.haircards.v1',
        sourceName: params.sourceName,
        cardCount: params.cardCount,
        sourceStrandCount: params.sourceStrandCount,
        triangleCount: idxCount / 3,
        atlasSize: config.atlasSize,
        placementMode: params.placementMode,
        gltfUnitsPerCm: params.gltfUnitsPerCm,
        previewTransform: params.previewTransform,
      },
    },
    extensionsUsed: ['KHR_materials_specular'],
    scene: 0,
    scenes: [{ name: 'HairCardsScene', nodes: [0] }],
    nodes: [{ name: 'HairCards', mesh: 0 }],
    meshes: [
      {
        name: 'HairCardsMesh',
        primitives: [
          {
            attributes: {
              POSITION: 0,
              NORMAL: 1,
              TANGENT: 2,
              TEXCOORD_0: 3,
            },
            indices: 4,
            material: 0,
            mode: 4,
          },
        ],
      },
    ],
    materials: [
      {
        name: 'HairCardsMaskedMaterial',
        pbrMetallicRoughness: {
          baseColorTexture: { index: 0 },
          metallicFactor: 0.0,
          roughnessFactor: 0.86,
        },
        extensions: {
          KHR_materials_specular: {
            specularFactor: 0.22,
          },
        },
        alphaMode: 'MASK',
        alphaCutoff: Number(config.alphaCutoff.toFixed(4)),
        doubleSided: true,
        extras: {
          hairCardAtlases: {
            colorAlphaTexture: 0,
            alphaTexture: 1,
            flowTexture: 2,
            depthTexture: 3,
          },
        },
      },
    ],
    samplers: [
      {
        magFilter: 9729, // LINEAR
        minFilter: 9987, // LINEAR_MIPMAP_LINEAR
        wrapS: 33071, // CLAMP_TO_EDGE
        wrapT: 33071, // CLAMP_TO_EDGE
      },
    ],
    textures: [
      { name: 'hair_cards_color_alpha', sampler: 0, source: 0 },
      { name: 'hair_cards_alpha', sampler: 0, source: 1 },
      { name: 'hair_cards_flow', sampler: 0, source: 2 },
      { name: 'hair_cards_depth', sampler: 0, source: 3 },
    ],
    images: [
      {
        name: 'hair_cards_color_alpha',
        bufferView: 5,
        mimeType: 'image/png',
      },
      {
        name: 'hair_cards_alpha',
        bufferView: 6,
        mimeType: 'image/png',
      },
      {
        name: 'hair_cards_flow',
        bufferView: 7,
        mimeType: 'image/png',
      },
      {
        name: 'hair_cards_depth',
        bufferView: 8,
        mimeType: 'image/png',
      },
    ],
    accessors: [
      {
        bufferView: 0,
        byteOffset: 0,
        componentType: 5126, // FLOAT
        count: vertCount,
        type: 'VEC3',
        min: [
          meshBuffers.boundsMin[0],
          meshBuffers.boundsMin[1],
          meshBuffers.boundsMin[2],
        ],
        max: [
          meshBuffers.boundsMax[0],
          meshBuffers.boundsMax[1],
          meshBuffers.boundsMax[2],
        ],
      },
      {
        bufferView: 1,
        byteOffset: 0,
        componentType: 5126,
        count: vertCount,
        type: 'VEC3',
      },
      {
        bufferView: 2,
        byteOffset: 0,
        componentType: 5126,
        count: vertCount,
        type: 'VEC4',
      },
      {
        bufferView: 3,
        byteOffset: 0,
        componentType: 5126,
        count: vertCount,
        type: 'VEC2',
      },
      {
        bufferView: 4,
        byteOffset: 0,
        componentType: 5125, // UNSIGNED_INT
        count: idxCount,
        type: 'SCALAR',
      },
    ],
    bufferViews: chunks.map((ch) => ({
      buffer: 0,
      byteOffset: ch.offset,
      byteLength: ch.length,
      ...(ch.target ? { target: ch.target } : {}),
    })),
    buffers: [{ byteLength: binTotal }],
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltfJson));
  const jsonPaddedLen = align4(jsonRaw.byteLength);
  const jsonChunk = new Uint8Array(jsonPaddedLen).fill(0x20); // pad JSON with ASCII space
  jsonChunk.set(jsonRaw, 0);

  const totalLength = 12 + 8 + jsonPaddedLen + 8 + binTotal;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);

  // 12-byte GLB header
  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);

  // Chunk 0: JSON
  view.setUint32(12, jsonPaddedLen, true);
  view.setUint32(16, GLB_CHUNK_JSON, true);
  glb.set(jsonChunk, 20);

  // Chunk 1: BIN
  const binHeaderOff = 20 + jsonPaddedLen;
  view.setUint32(binHeaderOff, binTotal, true);
  view.setUint32(binHeaderOff + 4, GLB_CHUNK_BIN, true);
  glb.set(binBuffer, binHeaderOff + 8);

  return glb;
}

export function resolveHairCardsFilename(
  rawModelName = 'model',
  isUnfitted = false
): string {
  const clean =
    rawModelName
      .replace(/\.(glb|gltf|obj|fbx|abc)$/i, '')
      .replace(/[^a-zA-Z0-9_-]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .toLowerCase() || 'model';
  return isUnfitted
    ? `${clean}-hair-cards-unfitted.glb`
    : `${clean}-hair-cards.glb`;
}

/**
 * Full end-to-end Hair Cards exporter:
 * 1. Clusters final exported strands (`UnifiedGroomExportPayload.renderStrands`) by lock and flow.
 * 2. Builds smooth root-pinched, tip-tapered, V-cambered strips in native fitted Target `.GLB` scale
 *    (or source `.GLB` / MetaHuman meters when unfitted).
 * 3. Bakes aligned `Color+Alpha`, `Alpha`, `Flow`, and `Depth` PNG atlases with 4px RGB edge dilation.
 * 4. Emits a self-contained binary glTF 2.0 `.GLB` with `alphaMode: "MASK"` and `doubleSided: true`.
 */
export function exportHairCardsGlb(
  cloud: TracedStrandCloud,
  payload: UnifiedGroomExportPayload,
  options: {
    sourceName?: string;
    config?: Partial<HairCardsExportConfig> | null;
    sourceMeshFrame?: SourceMeshFrame | null;
  } = {}
): HairCardsExportResult {
  const config = sanitizeHairCardsExportConfig(options.config);
  const placement = resolveGltfExportStrands(
    cloud,
    payload,
    options.sourceMeshFrame
  );
  const clusters = clusterExportStrandsByLockAndFlow(
    placement.strands,
    config.targetCardCount,
    placement.gltfUnitsPerCm
  );
  const P = payload.renderStrands.pointsPerStrand;
  const { strips, tileCols, tileRows, usedTiles } =
    buildTaperedStripsAndAtlasLayout(
      clusters,
      P,
      config,
      placement.gltfUnitsPerCm
    );
  const atlases = bakeHairCardAtlases(
    strips,
    P,
    config,
    tileCols,
    tileRows,
    usedTiles
  );
  const meshBuffers = buildCombinedStripsMeshBuffers(strips, config);
  const sourceName = options.sourceName ?? 'model';

  const glbBytes = buildHairCardsGlbBinary({
    sourceName,
    config,
    placementMode: placement.placementMode,
    gltfUnitsPerCm: placement.gltfUnitsPerCm,
    previewTransform: placement.previewTransform,
    cardCount: strips.length,
    sourceStrandCount: placement.strands.length,
    meshBuffers,
    atlases,
  });

  const filename = resolveHairCardsFilename(
    sourceName,
    payload.fittedTarget === null
  );

  const cards: HairCardStripSummary[] = strips.map((st) => ({
    cardIndex: st.cardIndex,
    groupId: st.groupId,
    clumpKey: st.clumpKey,
    strandIndices: st.members.map((m) => m.sourceStrandIndex),
    tileIndex: st.tileIndex,
    uvRect: st.uvRect,
    arcLengthGltf: st.arcLengthGltf,
    maxWidthGltf: st.maxWidthGltf,
  }));

  return {
    glbBytes,
    filename,
    config,
    metrics: {
      cardCount: strips.length,
      sourceStrandCount: placement.strands.length,
      vertexCount: meshBuffers.positions.length / 3,
      triangleCount: meshBuffers.indices.length / 3,
      atlasSize: config.atlasSize,
      usedAtlasTiles: usedTiles,
      alphaCutoff: config.alphaCutoff,
      glbByteLength: glbBytes.byteLength,
      placementMode: placement.placementMode,
      gltfUnitsPerCm: placement.gltfUnitsPerCm,
      boundsMin: meshBuffers.boundsMin,
      boundsMax: meshBuffers.boundsMax,
    },
    previewTransform: placement.previewTransform,
    cards,
    atlases,
  };
}

/**
 * Parses and validates an emitted Hair Cards `.GLB` binary (including lossless decoding of all
 * embedded PNG atlases and float32/uint32 vertex & index buffers) for roundtrip tests & live preview.
 */
export function inspectHairCardsGlbBytes(
  glbBytes: Uint8Array
): ParsedHairCardsGlbInspection {
  if (glbBytes.byteLength < 28) {
    throw new Error('Invalid GLB binary: shorter than 28 bytes.');
  }
  const view = new DataView(
    glbBytes.buffer,
    glbBytes.byteOffset,
    glbBytes.byteLength
  );
  const magic = view.getUint32(0, true);
  const version = view.getUint32(4, true);
  const totalByteLength = view.getUint32(8, true);
  if (magic !== GLB_MAGIC || version !== 2) {
    throw new Error(
      `Invalid GLB header (magic=0x${magic.toString(16)}, version=${version}).`
    );
  }
  if (totalByteLength !== glbBytes.byteLength) {
    throw new Error(
      `GLB length mismatch: header=${totalByteLength}, actual=${glbBytes.byteLength}.`
    );
  }

  const jsonLen = view.getUint32(12, true);
  const jsonType = view.getUint32(16, true);
  if (jsonType !== GLB_CHUNK_JSON) {
    throw new Error('GLB first chunk is not JSON.');
  }
  const jsonText = new TextDecoder().decode(
    glbBytes.subarray(20, 20 + jsonLen)
  );
  const gltfJson = JSON.parse(jsonText) as Record<string, any>;

  const binHeaderOff = 20 + jsonLen;
  const binLen = view.getUint32(binHeaderOff, true);
  const binType = view.getUint32(binHeaderOff + 4, true);
  if (binType !== GLB_CHUNK_BIN) {
    throw new Error('GLB second chunk is not BIN.');
  }
  const binStart = binHeaderOff + 8;
  const binBytes = glbBytes.subarray(binStart, binStart + binLen);

  const accessors = gltfJson.accessors as any[];
  const bufferViews = gltfJson.bufferViews as any[];
  const prim = gltfJson.meshes[0].primitives[0];

  const readFloatAccessor = (accIdx: number, comps: number): Float32Array => {
    const acc = accessors[accIdx];
    const bv = bufferViews[acc.bufferView];
    const start = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const count = acc.count * comps;
    const copy = binBytes.slice(start, start + count * 4);
    return new Float32Array(copy.buffer, copy.byteOffset, count);
  };

  const readIndexAccessor = (accIdx: number): Uint32Array => {
    const acc = accessors[accIdx];
    const bv = bufferViews[acc.bufferView];
    const start = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const count = acc.count;
    if (acc.componentType === 5125) {
      const copy = binBytes.slice(start, start + count * 4);
      return new Uint32Array(copy.buffer, copy.byteOffset, count);
    }
    const copy = binBytes.slice(start, start + count * 2);
    const u16 = new Uint16Array(copy.buffer, copy.byteOffset, count);
    return Uint32Array.from(u16);
  };

  const positions = readFloatAccessor(prim.attributes.POSITION, 3);
  const normals = readFloatAccessor(prim.attributes.NORMAL, 3);
  const tangents = readFloatAccessor(prim.attributes.TANGENT, 4);
  const uvs = readFloatAccessor(prim.attributes.TEXCOORD_0, 2);
  const indices = readIndexAccessor(prim.indices);

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  if (!Number.isFinite(minX)) {
    minX = minY = minZ = maxX = maxY = maxZ = 0;
  }

  const mat = gltfJson.materials?.[0] ?? {};
  const rawPrev = gltfJson.asset?.extras?.previewTransform;
  const previewTransform: HairCardsPreviewTransform = {
    scale:
      typeof rawPrev?.scale === 'number' && Number.isFinite(rawPrev.scale)
        ? rawPrev.scale
        : 1,
    position: Array.isArray(rawPrev?.position)
      ? [
          Number(rawPrev.position[0]) || 0,
          Number(rawPrev.position[1]) || 0,
          Number(rawPrev.position[2]) || 0,
        ]
      : [0, 0, 0],
  };

  const gltfImages = (gltfJson.images as any[]) ?? [];
  const images = gltfImages.map((img) => {
    const bv = bufferViews[img.bufferView];
    const pngBytes = binBytes.slice(
      bv.byteOffset,
      bv.byteOffset + bv.byteLength
    );
    const decoded = decodePngToRgba(pngBytes);
    return {
      name: String(img.name ?? ''),
      mimeType: String(img.mimeType ?? ''),
      pngBytes,
      width: decoded.width,
      height: decoded.height,
      rgba: decoded.rgba,
    };
  });

  return {
    version,
    totalByteLength,
    gltfJson,
    positions,
    normals,
    tangents,
    uvs,
    indices,
    alphaMode: String(mat.alphaMode ?? 'OPAQUE'),
    alphaCutoff: typeof mat.alphaCutoff === 'number' ? mat.alphaCutoff : 0.5,
    doubleSided: Boolean(mat.doubleSided),
    boundsMin: [minX, minY, minZ],
    boundsMax: [maxX, maxY, maxZ],
    previewTransform,
    images,
  };
}

export interface ParsedHairCardsThreePreview {
  group: THREE.Group;
  mesh: THREE.Mesh;
  colorAlphaTexture: THREE.DataTexture;
  alphaTexture: THREE.DataTexture;
  flowTexture: THREE.DataTexture;
  depthTexture: THREE.DataTexture;
  inspection: ParsedHairCardsGlbInspection;
  dispose: () => void;
}

/**
 * Reconstructs a live Three.js masked preview `THREE.Group` directly from the actual emitted `.GLB` bytes
 * (decoding the embedded PNG atlases & binary mesh accessors from the `.GLB` stream itself so the 3D viewport
 * previews the exact masked `.GLB` artifact the user downloads!).
 */
export function parseHairCardsGlbToThreeGroup(
  glbBytes: Uint8Array,
  options: {
    applyPreviewTransform?: boolean;
    castShadow?: boolean;
    createMaterial?: (params: {
      colorAlphaTexture: THREE.DataTexture;
      alphaTexture: THREE.DataTexture;
      flowTexture: THREE.DataTexture;
      depthTexture: THREE.DataTexture;
      alphaCutoff: number;
      doubleSided: boolean;
      roughness: number;
      metalness: number;
    }) => THREE.Material;
  } = {}
): ParsedHairCardsThreePreview {
  const inspection = inspectHairCardsGlbBytes(glbBytes);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute(
    'position',
    new THREE.BufferAttribute(inspection.positions, 3)
  );
  geo.setAttribute('normal', new THREE.BufferAttribute(inspection.normals, 3));
  geo.setAttribute(
    'tangent',
    new THREE.BufferAttribute(inspection.tangents, 4)
  );
  geo.setAttribute('uv', new THREE.BufferAttribute(inspection.uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(inspection.indices, 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();

  const makeTex = (
    imgIdx: number,
    srgb: boolean
  ): THREE.DataTexture => {
    const img = inspection.images[imgIdx] ?? inspection.images[0];
    const tex = new THREE.DataTexture(
      img.rgba,
      img.width,
      img.height,
      THREE.RGBAFormat
    );
    tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.flipY = false; // glTF 2.0 UV convention (V=0 at top row of PNG)
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.generateMipmaps = true;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.anisotropy = 8;
    tex.needsUpdate = true;
    return tex;
  };

  const colorAlphaTexture = makeTex(0, true);
  const alphaTexture = makeTex(1, false);
  const flowTexture = makeTex(2, false);
  const depthTexture = makeTex(3, false);

  const matPbr =
    (inspection.gltfJson.materials as any[])?.[0]?.pbrMetallicRoughness ?? {};
  const parsedRoughness =
    typeof matPbr.roughnessFactor === 'number' ? matPbr.roughnessFactor : 0.86;

  const matParams = {
    colorAlphaTexture,
    alphaTexture,
    flowTexture,
    depthTexture,
    alphaCutoff: inspection.alphaCutoff,
    doubleSided: inspection.doubleSided,
    roughness: parsedRoughness,
    metalness: 0.0,
  };

  const material = options.createMaterial
    ? options.createMaterial(matParams)
    : new THREE.MeshStandardMaterial({
        map: colorAlphaTexture,
        alphaTest: matParams.alphaCutoff,
        transparent: false,
        side: matParams.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
        roughness: matParams.roughness,
        metalness: matParams.metalness,
        envMapIntensity: 0.2,
      });

  const mesh = new THREE.Mesh(geo, material);
  mesh.name = 'HairCardsMaskedGlbMesh';
  mesh.frustumCulled = false;
  mesh.castShadow = options.castShadow ?? true;
  mesh.receiveShadow = true;

  const group = new THREE.Group();
  group.name = 'HairCardsMaskedGlbGroup';
  group.add(mesh);

  if (options.applyPreviewTransform ?? true) {
    group.scale.setScalar(inspection.previewTransform.scale);
    group.position.set(
      inspection.previewTransform.position[0],
      inspection.previewTransform.position[1],
      inspection.previewTransform.position[2]
    );
    group.updateMatrixWorld(true);
  }

  const dispose = () => {
    geo.dispose();
    (
      material.userData?._fallbackGuideTex as THREE.DataTexture | undefined
    )?.dispose();
    material.dispose();
    colorAlphaTexture.dispose();
    alphaTexture.dispose();
    flowTexture.dispose();
    depthTexture.dispose();
  };

  return {
    group,
    mesh,
    colorAlphaTexture,
    alphaTexture,
    flowTexture,
    depthTexture,
    inspection,
    dispose,
  };
}
