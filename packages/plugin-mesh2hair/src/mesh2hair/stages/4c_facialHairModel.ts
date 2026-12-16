import type { ProgressSteps } from '../incremental';
import { runStepsToCompletion, scaleStepProgress } from '../incremental';
import {
  computeCurvePointTangent,
  stepNormalBishopFrame,
} from '../strandFrameMath';
import type {
  AnalyzedSurface,
  NearestSurfaceQuery,
  SegmentedHairVolume,
  StrandTraceConfig,
} from '../types';

const _facialTanScratch = new Float64Array(3);
const _facialFrameScratch = new Float64Array(6);

export interface FacialCloudBuffers {
  positions: Float32Array;
  tangents: Float32Array;
  sideVectors: Float32Array;
  fiberNormals: Float32Array;
  proxyNormals: Float32Array;
  colors: Float32Array;
  pointMeta: Float32Array;
  strandGroupIds: Uint8Array;
  strandGuideFlags: Uint8Array;
  strandWidthScales: Float32Array;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Independent deterministic PRNG per facial groom_group_id so editing one zone never shifts another zone's fibers */
function createZoneRng(baseSeed: number, zoneSalt: number): () => number {
  let a = ((baseSeed ^ zoneSalt) >>> 0) || 0x9e3779b9;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Van der Corput / Halton radical inverse for low-discrepancy 2D triangle follicle sampling
 * (prevents Monte Carlo clumping and bald micro-gaps on small perioral / supra-orbital zones).
 */
function radicalInverse(index: number, base: number): number {
  let result = 0;
  let f = 1 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

function binarySearchCumulative(arr: Float64Array, target: number): number {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/**
 * Writes parallel-transport Bishop frames (`tangents`, `sideVectors`, `fiberNormals`)
 * oriented flush against `skinNormal` at the root so elliptical/ribbon facial bristles
 * shingle flat like roof tiles rather than twisting edge-on.
 */
function writeFacialStrandAttributes(
  outIdx: number,
  pointsPerStrand: number,
  groupId: number,
  isGuide: boolean,
  widthScale: number,
  strandRandId: number,
  microBundleId: number,
  baseCavity: number,
  rootSkinNx: number,
  rootSkinNy: number,
  rootSkinNz: number,
  baseCr: number,
  baseCg: number,
  baseCb: number,
  proxyNx: number,
  proxyNy: number,
  proxyNz: number,
  ptsScratch: Float32Array,
  volume: SegmentedHairVolume,
  sampleAlongSurface: boolean,
  hitScratch: NearestSurfaceQuery,
  out: FacialCloudBuffers
): void {
  const segments = pointsPerStrand - 1;
  const sBase = outIdx * pointsPerStrand * 3;

  out.strandGroupIds[outIdx] = groupId;
  out.strandGuideFlags[outIdx] = isGuide ? 1 : 0;
  out.strandWidthScales[outIdx] = widthScale;

  let prevNx = rootSkinNx;
  let prevNy = rootSkinNy;
  let prevNz = rootSkinNz;
  const rnl = Math.hypot(prevNx, prevNy, prevNz) || 1;
  prevNx /= rnl;
  prevNy /= rnl;
  prevNz /= rnl;

  const initNx = prevNx;
  const initNy = prevNy;
  const initNz = prevNz;
  let prevTx = 0;
  let prevTy = -1;
  let prevTz = 0;

  // Natural follicular root-to-tip melanin depth & individual follicle luma variance (±9%)
  const follTone = 0.91 + strandRandId * 0.18;

  for (let p = 0; p < pointsPerStrand; p++) {
    const idx = sBase + p * 3;
    const px = ptsScratch[p * 3];
    const py = ptsScratch[p * 3 + 1];
    const pz = ptsScratch[p * 3 + 2];

    out.positions[idx] = px;
    out.positions[idx + 1] = py;
    out.positions[idx + 2] = pz;

    computeCurvePointTangent(
      ptsScratch,
      0,
      pointsPerStrand,
      p,
      _facialTanScratch,
      prevTx,
      prevTy,
      prevTz
    );
    const tx = _facialTanScratch[0];
    const ty = _facialTanScratch[1];
    const tz = _facialTanScratch[2];
    prevTx = tx;
    prevTy = ty;
    prevTz = tz;

    stepNormalBishopFrame(
      tx,
      ty,
      tz,
      prevNx,
      prevNy,
      prevNz,
      initNx,
      initNy,
      initNz,
      _facialFrameScratch
    );
    const sx = _facialFrameScratch[0];
    const sy = _facialFrameScratch[1];
    const sz = _facialFrameScratch[2];
    const fnx = _facialFrameScratch[3];
    const fny = _facialFrameScratch[4];
    const fnz = _facialFrameScratch[5];
    prevNx = fnx;
    prevNy = fny;
    prevNz = fnz;

    out.tangents[idx] = tx;
    out.tangents[idx + 1] = ty;
    out.tangents[idx + 2] = tz;
    out.sideVectors[idx] = sx;
    out.sideVectors[idx + 1] = sy;
    out.sideVectors[idx + 2] = sz;
    out.fiberNormals[idx] = fnx;
    out.fiberNormals[idx + 1] = fny;
    out.fiberNormals[idx + 2] = fnz;

    const tNorm = p / segments;
    const rootDepthShade = 0.78 + 0.22 * smoothstep(0.0, 0.32, tNorm);
    const tipWarmth = (0.96 + 0.08 * tNorm) * rootDepthShade;
    let cr = baseCr * follTone * tipWarmth;
    let cg = baseCg * follTone * tipWarmth;
    let cb = baseCb * follTone * tipWarmth;
    let pnx = proxyNx;
    let pny = proxyNy;
    let pnz = proxyNz;
    let cav = baseCavity * (1 - 0.5 * tNorm);

    if (
      sampleAlongSurface &&
      p > 0 &&
      volume.queryNearestSurface(px, py, pz, hitScratch, groupId)
    ) {
      // Blend toward outer sculpted highlight while rejecting dark underside shadow (`hit.pny < -0.45`)
      const validShade = hitScratch.pny > -0.45 ? 0.55 : 0.18;
      cr = cr * (1 - validShade) + hitScratch.cr * follTone * validShade;
      cg = cg * (1 - validShade) + hitScratch.cg * follTone * validShade;
      cb = cb * (1 - validShade) + hitScratch.cb * follTone * validShade;
      pnx = hitScratch.pnx;
      pny = Math.max(-0.35, hitScratch.pny);
      pnz = hitScratch.pnz;
      const pnl = Math.hypot(pnx, pny, pnz) || 1;
      pnx /= pnl;
      pny /= pnl;
      pnz /= pnl;
      cav = Math.min(cav, hitScratch.cavity * 0.65);
    }

    out.proxyNormals[idx] = pnx;
    out.proxyNormals[idx + 1] = pny;
    out.proxyNormals[idx + 2] = pnz;
    out.colors[idx] = cr;
    out.colors[idx + 1] = cg;
    out.colors[idx + 2] = cb;
    out.pointMeta[idx] = strandRandId;
    out.pointMeta[idx + 1] = microBundleId;
    out.pointMeta[idx + 2] = cav;
  }
}

// ============================================================================
// SUB-MODEL 1 (`groupId === 1`): PHYSIOLOGICAL & 3D SCULPT-FAITHFUL MUSTACHE MODEL
// Grounded in clinical human upper-lip (*mystax*) trichology & real photography:
// 1. Single-hair follicular units (1-hair FUs) across the full 2D cutaneous upper-lip dermis
//    from sub-nasal hairline (`vRow = 0.98`) down to supravermilion margin (`vRow = 0.06`).
// 2. True Physiological Anagen Length Gradient (`Upper Shorter -> Middle Medium -> Lower Longer`):
//    - Superior sub-nasal follicles (`vRow > 0.68`): shorter (`~35%..52%` height) & slightly finer,
//      terminating in the upper-middle mustache to form soft feathered shingling.
//    - Mid-cutaneous follicles (`vRow ∈ [0.34..0.68]`): medium length (`~52%..72%`), building the
//      imbricated convex cushion of the mustache body.
//    - Inferior supravermilion terminal follicles (`vRow < 0.34`): longest terminal bristles,
//      sweeping outward + laterally along the Cupid's-bow / chevron wing arch and curling gently
//      inward along the lower sculpted bevel with natural feathered tips (ZERO flat horizontal chop!).
// 3. Robust Percentile 3D Sculpted Contour & Coherent Melanin Pigment (eliminates oral-cleft droop
//    and baked 1D vertical color barcode stripes).
// ============================================================================
function* generateMustacheZoneStrandsSteps(
  mustActiveList: number[],
  quota: number,
  startOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  rng: () => number,
  hitScratch: NearestSurfaceQuery,
  ptsScratch: Float32Array,
  out: FacialCloudBuffers
): ProgressSteps<number> {
  if (quota <= 0 || mustActiveList.length === 0) return 0;

  const { samples } = surface;
  const {
    activeSampleIndices,
    inferredRootPositions,
    inferredRootNormals,
    sampleFlowDirections,
    sampleCleanColors,
    semantics,
  } = volume;

  const [noseX, noseY] = semantics.noseTip;
  const { mouthCleftY, mustacheMinY, mustacheMaxY, faceUnit } = semantics;
  // Scale-invariant anatomical millimeter (`faceUnit ≈ 76 mm` in human anthropometry)
  const mm = Math.max(0.001, faceUnit / 76);
  const evalDermis = volume.evaluateFacialDermisAt;
  const dermHit = new Float32Array(6);
  const stepDermHit = new Float32Array(6);

  // 1. Filter Exterior-Facing Mustache Surface Triangles & Measure Clean 32-Bin Chevron Contour
  //    Excludes steep underside cut shelves (`s.ny < -0.58`) and inward-facing seam triangles (`s.pnz < 0.14`)
  const exteriorMustList: number[] = [];
  for (let i = 0; i < mustActiveList.length; i++) {
    const aPos = mustActiveList[i];
    const s = samples[activeSampleIndices[aPos]];
    if (s.pnz < 0.14 || s.ny < -0.58) continue;
    exteriorMustList.push(aPos);
  }
  const profileSourceList =
    exteriorMustList.length >= 6 ? exteriorMustList : mustActiveList;

  let rawMinX = Infinity;
  let rawMaxX = -Infinity;
  for (let i = 0; i < profileSourceList.length; i++) {
    const s = samples[activeSampleIndices[profileSourceList[i]]];
    const eMinX = Math.min(
      s.px,
      0.5 * (s.ax + s.px),
      0.5 * (s.bx + s.px),
      0.5 * (s.cx + s.px)
    );
    const eMaxX = Math.max(
      s.px,
      0.5 * (s.ax + s.px),
      0.5 * (s.bx + s.px),
      0.5 * (s.cx + s.px)
    );
    if (eMinX < rawMinX) rawMinX = eMinX;
    if (eMaxX > rawMaxX) rawMaxX = eMaxX;
  }
  if (!(rawMinX < rawMaxX)) {
    rawMinX = noseX - faceUnit * 0.22;
    rawMaxX = noseX + faceUnit * 0.22;
  }
  // Symmetrize lateral half-spans slightly so single asymmetric mesh vertices never pull one wing onto the cheek
  const leftHalfSpan = Math.abs(rawMinX - noseX);
  const rightHalfSpan = Math.abs(rawMaxX - noseX);
  const halfSpanSym = Math.max(
    0.008,
    Math.min(leftHalfSpan, rightHalfSpan) * 0.72 +
      Math.max(leftHalfSpan, rightHalfSpan) * 0.28
  );
  const minX = Math.max(rawMinX, noseX - halfSpanSym * 1.02);
  const maxX = Math.min(rawMaxX, noseX + halfSpanSym * 1.02);
  const spanX = Math.max(0.016, maxX - minX);
  const invSpanX = 1 / spanX;

  const NBINS = 32;
  const binYs: number[][] = Array.from({ length: NBINS }, () => []);
  const binThicks: number[][] = Array.from({ length: NBINS }, () => []);

  // Collect clean interquartile mustache melanin samples (eliminates baked specular vertical stripes!)
  const pigmentCandidates: {
    luma: number;
    r: number;
    g: number;
    b: number;
    w: number;
  }[] = [];

  for (let i = 0; i < profileSourceList.length; i++) {
    const aPos = profileSourceList[i];
    const s = samples[activeSampleIndices[aPos]];
    const fallbackRootZ = inferredRootPositions[aPos * 3 + 2];

    const subX = [
      s.px,
      0.35 * s.px + 0.65 * s.ax,
      0.35 * s.px + 0.65 * s.bx,
      0.35 * s.px + 0.65 * s.cx,
      0.5 * (s.ax + s.bx),
      0.5 * (s.bx + s.cx),
      0.5 * (s.cx + s.ax),
    ];
    const subY = [
      s.py,
      0.35 * s.py + 0.65 * s.ay,
      0.35 * s.py + 0.65 * s.by,
      0.35 * s.py + 0.65 * s.cy,
      0.5 * (s.ay + s.by),
      0.5 * (s.by + s.cy),
      0.5 * (s.cy + s.ay),
    ];
    const subZ = [
      s.pz,
      0.35 * s.pz + 0.65 * s.az,
      0.35 * s.pz + 0.65 * s.bz,
      0.35 * s.pz + 0.65 * s.cz,
      0.5 * (s.az + s.bz),
      0.5 * (s.bz + s.cz),
      0.5 * (s.cz + s.az),
    ];

    for (let q = 0; q < 7; q++) {
      const sx = subX[q];
      const sy = subY[q];
      const sz = subZ[q];
      if (sx < minX - 1.5 * mm || sx > maxX + 1.5 * mm) continue;
      const b = clamp(Math.floor((sx - minX) * invSpanX * NBINS), 0, NBINS - 1);
      binYs[b].push(sy);

      let localThick = sz - fallbackRootZ;
      if (evalDermis && evalDermis(sx, sy, dermHit)) {
        localThick =
          (sx - dermHit[4]) * dermHit[1] +
          (sy - dermHit[5]) * dermHit[2] +
          (sz - dermHit[0]) * dermHit[3];
      }
      if (Number.isFinite(localThick) && localThick > 0.2 * mm) {
        binThicks[b].push(localThick);
      }
    }

    if (s.pnz > 0.14 && s.ny > -0.35 && s.greenScore < 0.07) {
      const cr = sampleCleanColors[aPos * 3];
      const cg = sampleCleanColors[aPos * 3 + 1];
      const cb = sampleCleanColors[aPos * 3 + 2];
      const luma = 0.34 * cr + 0.48 * cg + 0.18 * cb;
      const cleanWeight =
        s.area * (1 / (0.04 + (s.greenSpill ?? 0) * 3.5 + s.greenScore * 4.0));
      pigmentCandidates.push({ luma, r: cr, g: cg, b: cb, w: cleanWeight });
    }
  }

  // Compute coherent despilled Mustache Melanin Base Pigment
  const refPig = semantics.referenceHairPigment;
  const refNatBaseG = Math.max(1e-4, 0.52 * refPig[0] + 0.48 * refPig[2]);
  const refMustGRatio = clamp((refPig[1] / refNatBaseG) * 1.06, 0.58, 1.02);

  let mustBaseR = refPig[0];
  let mustBaseG = refPig[1];
  let mustBaseB = refPig[2];
  if (pigmentCandidates.length >= 4) {
    pigmentCandidates.sort((a, b) => a.luma - b.luma);
    const i0 = Math.floor(pigmentCandidates.length * 0.18);
    const i1 = Math.max(i0 + 1, Math.ceil(pigmentCandidates.length * 0.72));
    let sr = 0,
      sg = 0,
      sb = 0,
      sw = 0;
    for (let idx = i0; idx < i1; idx++) {
      const c = pigmentCandidates[idx];
      sr += c.r * c.w;
      sg += c.g * c.w;
      sb += c.b * c.w;
      sw += c.w;
    }
    if (sw > 1e-10) {
      const iqrR = sr / sw;
      const iqrB = sb / sw;
      const maxLinearMelaninG = (0.52 * iqrR + 0.48 * iqrB) * refMustGRatio;
      const iqrG = Math.min(sg / sw, maxLinearMelaninG);
      mustBaseR = iqrR * 0.66 + refPig[0] * 0.34;
      mustBaseG = iqrG * 0.66 + refPig[1] * 0.34;
      mustBaseB = iqrB * 0.66 + refPig[2] * 0.34;
    }
  }
  const mustBaseLuma = Math.max(
    0.025,
    0.34 * mustBaseR + 0.48 * mustBaseG + 0.18 * mustBaseB
  );

  const binTopY = new Float32Array(NBINS).fill(NaN);
  const binBotY = new Float32Array(NBINS).fill(NaN);
  const binSculptThick = new Float32Array(NBINS).fill(NaN);

  const pickPercentile = (sorted: number[], p: number): number => {
    if (sorted.length === 0) return NaN;
    const f = clamp(p * (sorted.length - 1), 0, sorted.length - 1);
    const lo = Math.floor(f);
    const hi = Math.min(sorted.length - 1, lo + 1);
    const t = f - lo;
    return sorted[lo] * (1 - t) + sorted[hi] * t;
  };

  for (let b = 0; b < NBINS; b++) {
    const ys = binYs[b];
    const ts = binThicks[b];
    if (ys.length > 0) {
      ys.sort((a, c) => a - c);
      binBotY[b] = pickPercentile(ys, 0.08);
      binTopY[b] = pickPercentile(ys, 0.94);
    }
    if (ts.length > 0) {
      ts.sort((a, c) => a - c);
      binSculptThick[b] = pickPercentile(ts, 0.92);
    }
  }

  // Fill any unpopulated bins from nearest measured neighbor
  for (let b = 0; b < NBINS; b++) {
    if (Number.isFinite(binTopY[b]) && Number.isFinite(binBotY[b])) continue;
    let bestD = NBINS + 1;
    let src = -1;
    for (let k = 0; k < NBINS; k++) {
      if (
        Number.isFinite(binTopY[k]) &&
        Number.isFinite(binBotY[k]) &&
        Math.abs(k - b) < bestD
      ) {
        bestD = Math.abs(k - b);
        src = k;
      }
    }
    if (src !== -1) {
      binTopY[b] = binTopY[src];
      binBotY[b] = binBotY[src];
      binSculptThick[b] = Number.isFinite(binSculptThick[src])
        ? binSculptThick[src]
        : 3.2 * mm;
    } else {
      binTopY[b] = Math.min(noseY - faceUnit * 0.06, mustacheMaxY);
      binBotY[b] = Math.max(mouthCleftY + faceUnit * 0.015, mustacheMinY);
      binSculptThick[b] = 3.2 * mm;
    }
  }
  for (let b = 0; b < NBINS; b++) {
    if (!Number.isFinite(binSculptThick[b])) {
      binSculptThick[b] = 3.2 * mm;
    }
  }

  // Smooth C1 profile across lateral bins
  const tmpArr = new Float32Array(NBINS);
  const smoothProfile = (arr: Float32Array, passes: number) => {
    for (let pass = 0; pass < passes; pass++) {
      tmpArr[0] = arr[0] * 0.72 + arr[1] * 0.28;
      tmpArr[NBINS - 1] = arr[NBINS - 1] * 0.72 + arr[NBINS - 2] * 0.28;
      for (let b = 1; b < NBINS - 1; b++) {
        tmpArr[b] = 0.24 * arr[b - 1] + 0.52 * arr[b] + 0.24 * arr[b + 1];
      }
      arr.set(tmpArr);
    }
  };
  smoothProfile(binTopY, 2);
  smoothProfile(binBotY, 2);
  smoothProfile(binSculptThick, 3);

  // Enforce anatomical supravermilion safety margin across central upper lip (`|u| < 0.78`)
  // and sleek tapered chevron wing corners (`|u| > 0.68`) so lateral ends never form a tall wall on the cheek
  const supravermilionFloorY = mouthCleftY + 2.4 * mm;
  for (let b = 0; b < NBINS; b++) {
    const bx = minX + ((b + 0.5) / NBINS) * spanX;
    const uNorm = Math.abs((bx - noseX) / (0.5 * spanX));
    if (uNorm < 0.78) {
      const centralBlend = 1 - smoothstep(0.52, 0.78, uNorm);
      const cupidsBowLift = 0.55 * mm * (1 - smoothstep(0.0, 0.22, uNorm));
      const minCentralY = supravermilionFloorY + cupidsBowLift;
      binBotY[b] =
        binBotY[b] * (1 - centralBlend) +
        Math.max(binBotY[b], minCentralY) * centralBlend;
    }
    if (uNorm > 0.68) {
      const wingT = smoothstep(0.68, 1.0, uNorm);
      const targetWingTop =
        binBotY[b] +
        Math.max(2.6 * mm, (binTopY[b] - binBotY[b]) * (1 - 0.52 * wingT));
      binTopY[b] = Math.min(binTopY[b], targetWingTop);
    }
    const minLocalH = 2.6 * mm * (1 - 0.35 * smoothstep(0.72, 1.0, uNorm));
    if (binTopY[b] < binBotY[b] + minLocalH) {
      binTopY[b] = binBotY[b] + minLocalH;
    }
    // Preserve full sculpted 3D mustache cushion depth (`3.4..7.0 mm` medially, tapering smoothly into chevron wing corners)
    const wingThickTaper = 1 - 0.6 * smoothstep(0.6, 1.0, uNorm);
    binSculptThick[b] =
      clamp(binSculptThick[b] * 1.12, 3.4 * mm, 7.0 * mm) * wingThickTaper;
  }

  const sampleProfileLinear = (arr: Float32Array, x: number): number => {
    const bf = clamp((x - minX) * invSpanX * NBINS - 0.5, 0, NBINS - 1.0001);
    const b0 = Math.floor(bf);
    const b1 = Math.min(NBINS - 1, b0 + 1);
    const t = bf - b0;
    return arr[b0] * (1 - t) + arr[b1] * t;
  };

  // 2. Build Continuous Band-Free Lateral Density CDF Across `[minX .. maxX]`
  const NLAT = 64;
  const latCumWeights = new Float64Array(NLAT);
  let totalLatWeight = 0;
  for (let i = 0; i < NLAT; i++) {
    const lx = minX + ((i + 0.5) / NLAT) * spanX;
    const uNorm = (lx - noseX) / (0.5 * spanX);
    const absUNorm = Math.abs(uNorm);
    const locH = Math.max(
      2.0 * mm,
      sampleProfileLinear(binTopY, lx) - sampleProfileLinear(binBotY, lx)
    );
    const philtrumMod = 1 - 0.12 * Math.exp(-(uNorm * uNorm) / 0.0065);
    const wingTipMod = 1 - 0.58 * smoothstep(0.74, 1.0, absUNorm);
    totalLatWeight += locH * philtrumMod * wingTipMod;
    latCumWeights[i] = totalLatWeight;
  }

  const sortedMustSamples = profileSourceList
    .map((aPos) => ({ aPos, px: samples[activeSampleIndices[aPos]].px }))
    .sort((a, b) => a.px - b.px);
  const findNearestMustSample = (targetX: number): number => {
    let lo = 0;
    let hi = sortedMustSamples.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (sortedMustSamples[mid].px < targetX) lo = mid + 1;
      else hi = mid;
    }
    if (
      lo > 0 &&
      Math.abs(sortedMustSamples[lo - 1].px - targetX) <
        Math.abs(sortedMustSamples[lo].px - targetX)
    ) {
      return sortedMustSamples[lo - 1].aPos;
    }
    return sortedMustSamples[lo].aPos;
  };

  const mustLenScale = clamp(config.mustacheLengthScale ?? 1.0, 0.4, 2.2);
  const mustWidthScale = clamp(config.mustacheWidthScale ?? 1.0, 0.35, 2.4);
  const exitAngleDeg = clamp(config.mustacheExitAngleDeg ?? 14.5, 7.0, 28.0);
  const exitAngleRadBase = (exitAngleDeg * Math.PI) / 180;
  const wingSweep = clamp(config.mustacheWingSweep ?? 0.52, 0.0, 1.0);
  const layerFillRatio = clamp(config.mustacheLayerFill ?? 0.82, 0.0, 1.0);

  const mustCenterHeight = Math.max(
    8.5 * mm,
    Math.max(
      sampleProfileLinear(binTopY, noseX - spanX * 0.12) -
        sampleProfileLinear(binBotY, noseX - spanX * 0.12),
      sampleProfileLinear(binTopY, noseX + spanX * 0.12) -
        sampleProfileLinear(binBotY, noseX + spanX * 0.12)
    )
  );
  const segments = pointsPerStrand - 1;
  const guideStride = Math.max(6, Math.round(quota / 96));
  const rootMinX = minX + spanX * 0.032;
  const rootMaxX = maxX - spanX * 0.032;
  const smoothBuf = new Float32Array(pointsPerStrand * 3);

  let written = 0;
  for (let k = 0; k < quota; k++) {
    // Checkpoint between strands for time-sliced callers (see incremental.ts)
    yield k / quota;
    const stratT = (k + 0.14 + 0.72 * rng()) / quota;
    const latBin = binarySearchCumulative(
      latCumWeights,
      stratT * totalLatWeight
    );
    const binJitter = (radicalInverse(k + 19, 2) * 0.65 + rng() * 0.35) % 1;
    let dermX = clamp(
      minX + ((latBin + binJitter) / NLAT) * spanX,
      rootMinX,
      rootMaxX
    );

    const aPos = findNearestMustSample(dermX);
    const tri = samples[activeSampleIndices[aPos]];

    const uPrelim = clamp((dermX - noseX) / (0.5 * spanX), -1, 1);
    const absUPrelim = Math.abs(uPrelim);

    const locBotAtRoot = sampleProfileLinear(binBotY, dermX);
    const locTopAtRoot = sampleProfileLinear(binTopY, dermX);
    const locSpanY = Math.max(2.6 * mm, locTopAtRoot - locBotAtRoot);

    // Continuous 2D cutaneous upper-lip follicle vertical coordinate (`vRow ∈ [0, 1]`, zero row steps!):
    // Spans full lower-to-upper cutaneous lip (`0.04..0.90`) medially, converging smoothly into a tapered chevron corner at `|u| -> 1`
    const vRow = clamp(
      (radicalInverse(k + 41, 3) + (rng() - 0.5) * 0.22 + 1) % 1,
      0,
      1
    );
    const wingCornerFocus = smoothstep(0.64, 1.0, absUPrelim);
    const vDermLow = 0.04 + 0.18 * wingCornerFocus;
    const vDermHigh = 0.9 - 0.34 * wingCornerFocus;
    const stratDermV = vDermLow + (vDermHigh - vDermLow) * vRow;
    let dermY = locBotAtRoot + stratDermV * locSpanY;

    let dermZ: number;
    let rawLipNx: number;
    let rawLipNy: number;
    let rawLipNz: number;
    if (evalDermis && evalDermis(dermX, dermY, dermHit)) {
      dermZ = dermHit[0];
      rawLipNx = dermHit[1];
      rawLipNy = dermHit[2];
      rawLipNz = dermHit[3];
      if (
        Math.hypot(dermHit[4] - dermX, dermHit[5] - dermY) <=
        1.5 * mm
      ) {
        dermX = dermHit[4];
        dermY = dermHit[5];
      }
    } else {
      dermZ = inferredRootPositions[aPos * 3 + 2];
      rawLipNx = inferredRootNormals[aPos * 3];
      rawLipNy = inferredRootNormals[aPos * 3 + 1];
      rawLipNz = inferredRootNormals[aPos * 3 + 2];
    }

    const uLip = clamp((dermX - noseX) / (0.5 * spanX), -1, 1);
    const absU = Math.abs(uLip);
    const signU = uLip >= 0 ? 1 : -1;

    // Regularize local polygon normal with smooth anatomical maxillary cylinder normal
    // so sub-nasal / nostril-sill triangle facets never launch upper bristles horizontally forward!
    const archPhi = uLip * 0.62;
    let archNx = Math.sin(archPhi);
    let archNy = -0.34 - 0.08 * (1 - vRow);
    let archNz = Math.cos(archPhi);
    const anl = Math.hypot(archNx, archNy, archNz) || 1;
    archNx /= anl;
    archNy /= anl;
    archNz /= anl;

    const rnl = Math.hypot(rawLipNx, rawLipNy, rawLipNz) || 1;
    rawLipNx /= rnl;
    rawLipNy /= rnl;
    rawLipNz /= rnl;

    const archBlend = 0.34 + 0.24 * smoothstep(0.72, 1.0, vRow);
    let lipNx = rawLipNx * (1 - archBlend) + archNx * archBlend;
    let lipNy = clamp(
      rawLipNy * (1 - archBlend) + archNy * archBlend,
      -0.46,
      0.04
    );
    let lipNz = Math.max(
      0.38,
      rawLipNz * (1 - archBlend) + archNz * archBlend
    );
    const lnl = Math.hypot(lipNx, lipNy, lipNz) || 1;
    lipNx /= lnl;
    lipNy /= lnl;
    lipNz /= lnl;

    const hRoot = 0.08 * mm;
    const p0x = dermX - lipNx * hRoot;
    const p0y = dermY - lipNy * hRoot;
    const p0z = dermZ - lipNz * hRoot;

    const tuftCellX = Math.floor((uLip + 1) * 0.5 * 38);
    const tuftCellY = Math.floor(vRow * 5);
    const tuftHash =
      Math.sin(
        tuftCellX * 12.9898 + tuftCellY * 78.233 + (config.seed & 1023)
      ) * 43758.5453;
    const tuftRand = tuftHash - Math.floor(tuftHash);

    // 3. Exact Orthogonal 3D Maxillary Darboux Surface Frame (`E_down · N_lip === 0`, `E_lat = N_lip × E_down`)
    //    `E_down = normalize((0, -1, 0) - ((0, -1, 0) · N_lip) * N_lip) = normalize((+ny*nx, -1 + ny^2, +ny*nz))`
    let eDownX = lipNy * lipNx;
    let eDownY = -1 + lipNy * lipNy;
    let eDownZ = lipNy * lipNz;
    const edl = Math.hypot(eDownX, eDownY, eDownZ) || 1;
    eDownX /= edl;
    eDownY /= edl;
    eDownZ /= edl;

    let eLatX = lipNy * eDownZ - lipNz * eDownY;
    let eLatY = lipNz * eDownX - lipNx * eDownZ;
    let eLatZ = lipNx * eDownY - lipNy * eDownX;
    const ell = Math.hypot(eLatX, eLatY, eLatZ) || 1;
    eLatX = (eLatX / ell) * signU;
    eLatY = (eLatY / ell) * signU;
    eLatZ = (eLatZ / ell) * signU;
    if (eLatX * signU < 0) {
      eLatX = -eLatX;
      eLatY = -eLatY;
      eLatZ = -eLatZ;
    }

    const philtrumBase = 0.05 + 0.055 * wingSweep;
    const wingBodySweep =
      (0.16 + 0.32 * wingSweep) *
      smoothstep(0.06, 0.72, absU) *
      (1 - 0.28 * smoothstep(0.74, 1.0, absU));
    const lowerLipLineSweep =
      (1 - smoothstep(0.04, 0.44, vRow)) *
      (0.14 + 0.16 * wingSweep) *
      smoothstep(0.05, 0.55, absU);

    let lateralAngleRad =
      philtrumBase * smoothstep(0.0, 0.14, absU) +
      wingBodySweep +
      lowerLipLineSweep +
      (tuftRand - 0.5) * 0.05 +
      (rng() - 0.5) * 0.075;
    lateralAngleRad = clamp(lateralAngleRad, -0.04, 0.64);

    // 4. TRUE HUMAN MUSTACHE PHYSIOLOGY LENGTH LAW (`Upper Shorter ~4.7 mm -> Middle Medium ~6.4 mm -> Lower Longer ~8.1 mm`)
    const lateralWingTaper = 1 - 0.4 * smoothstep(0.56, 1.0, absU);
    const philtrumNotchTaper = 1 - 0.08 * Math.exp(-(uLip * uLip) / 0.012);
    const refHeight =
      (locSpanY * 0.48 + mustCenterHeight * 0.64 * lateralWingTaper) *
      philtrumNotchTaper;

    const upperShortBase = 0.28 + 0.05 * (1 - layerFillRatio);
    const lowerTerminalGain = 0.82 + 0.08 * layerFillRatio;
    const physioRowRatio =
      upperShortBase + lowerTerminalGain * Math.pow(1 - vRow, 0.95);

    const isMidAnagenRegen = radicalInverse(k + 89, 7) < 0.14;
    const anagenJitter =
      (0.88 + 0.16 * radicalInverse(k + 53, 3) + 0.11 * rng()) *
      (isMidAnagenRegen ? 0.72 + 0.14 * rng() : 1.0);

    let totalArcLen = clamp(
      refHeight * physioRowRatio * anagenJitter * mustLenScale,
      2.8 * mm,
      mustCenterHeight * 2.4
    );

    const prelimSin = Math.sin(lateralAngleRad);
    const prelimEstTipX = clamp(
      p0x + eLatX * prelimSin * totalArcLen * 0.8,
      minX,
      maxX
    );
    const sculptBotAtTipY = sampleProfileLinear(binBotY, prelimEstTipX);

    if (mustLenScale <= 1.08) {
      const featherJitter =
        (radicalInverse(k + 71, 11) - 0.52 + (rng() - 0.5) * 0.36) *
        (locSpanY * 0.15);
      const overhangAllowance =
        Math.max(0, mustLenScale - 1.0) * mustCenterHeight * 0.9;
      // Triangle centroids (`sculptBotAtTipY`) sit ~2.2 mm above actual lower sculpt vertices;
      // allow lower terminal bristles (`vRow -> 0`) to reach the true sculpted vermilion border cleanly above `mouthCleftY + 1.25 * mm`
      const lowerRowMarginOffset = (0.7 + 1.95 * (1 - vRow)) * mm;
      const targetMinTipY = Math.max(
        mouthCleftY + 1.25 * mm,
        sculptBotAtTipY - lowerRowMarginOffset + featherJitter - overhangAllowance
      );
      const minPhysioDrop = (3.1 + 2.3 * (1 - vRow)) * mm;
      const availVerticalDrop = Math.max(minPhysioDrop, dermY - targetMinTipY);
      const projDrop =
        Math.abs(eDownY) * Math.cos(lateralAngleRad) * totalArcLen * 0.84;

      if (projDrop > availVerticalDrop) {
        // Lower terminal bristles sweep gracefully along the upper vermilion lip line so they retain their full terminal length
        // without hanging down over the lower lip!
        const maxNaturalSweep = Math.min(
          0.92 - 0.26 * smoothstep(0.72, 1.0, absU),
          lateralAngleRad + 0.24 + 0.38 * (1 - vRow)
        );
        const neededCos = clamp(
          availVerticalDrop /
            Math.max(1e-4, Math.abs(eDownY) * totalArcLen * 0.84),
          Math.cos(maxNaturalSweep),
          0.99
        );
        lateralAngleRad = Math.min(
          maxNaturalSweep,
          Math.max(lateralAngleRad, Math.acos(neededCos))
        );
        const newProjDrop =
          Math.abs(eDownY) * Math.cos(lateralAngleRad) * totalArcLen * 0.84;
        if (newProjDrop > availVerticalDrop * 1.06) {
          totalArcLen *= (availVerticalDrop * 1.06) / newProjDrop;
        }
      }
    }

    // 5. TRUE 3D MULTI-LAYER VOLUMETRIC BARREL ELASTICA + MICRO-TUFTING
    //    Stratifies bristles across 3 physical depth tiers (Deep Dermal Undercoat -> Plump Structural Core -> Full Sculpted Outer Canopy)
    //    using a C∞ convex barrel arch `P_base(s) + h(s) * N_lip` so the mustache has rich, tactile 3D fullness (~2.4–5.8 mm)
    //    instead of collapsing into a single flat sheet — while maintaining `0` root `<` hooks!
    const measuredSculptThick = sampleProfileLinear(binSculptThick, p0x);
    const loftScale = clamp(0.45 + 0.55 * (exitAngleDeg / 14.5), 0.5, 1.65);

    // 3-tier volumetric depth distribution controlled by `layerFillRatio` (`0` = outer shell, `1` = full 3D interior + outer canopy)
    const layerRoll = radicalInverse(k + 7, 5);
    const deepTierCut = 0.22 * layerFillRatio;
    const midTierCut = 0.64 * layerFillRatio;
    let depthTierT: number; // 0 = deep dermal undercoat, 1 = outer sculpted canopy crest
    if (layerRoll < deepTierCut) {
      depthTierT = 0.22 + 0.24 * rng();
    } else if (layerRoll < midTierCut) {
      depthTierT = 0.48 + 0.34 * rng();
    } else {
      depthTierT = 0.84 + 0.28 * rng();
    }

    // 3D Micro-tuft cell coherence (~38 staggered chevron micro-locks across the mustache for natural fibrous 3D bundling)
    const tuftCols = 38;
    const tuftCoordX = (uLip + 1) * 0.5 * tuftCols + (tuftCellY & 1 ? 0.5 : 0);
    const tuftIdxX = Math.floor(tuftCoordX);
    const tuftLocalOffsetU = ((tuftCoordX - (tuftIdxX + 0.5)) * 2) / tuftCols;
    const tuftLoftHash =
      Math.sin(tuftIdxX * 31.4159 + tuftCellY * 53.71 + (config.seed & 511)) *
      15731.743;
    const tuftLoftMod =
      0.88 + 0.24 * (tuftLoftHash - Math.floor(tuftLoftHash));

    // Plump 3D vertical envelope: sleek sub-nasal entry right under the nose (`vRow -> 1`), full rounded belly across `0.05..0.75`
    const rowBellyEnvelope =
      0.46 +
      0.54 * Math.pow(clamp(1.06 - vRow * 0.86, 0.08, 1.0), 0.55);

    // Cap `hArch <= 0.48 * totalArcLen` so initial emergence slope off the receding upper-lip dermis stays C∞ smooth (zero `<` shelf!)
    const rawTargetArchH =
      measuredSculptThick *
      loftScale *
      rowBellyEnvelope *
      depthTierT *
      tuftLoftMod;
    const maxHookFreeArchH = totalArcLen * (0.38 + 0.11 * depthTierT);
    const hArch = clamp(
      Math.min(rawTargetArchH, maxHookFreeArchH),
      0.75 * mm,
      6.4 * mm
    );

    const inPlaneDownCurl = (0.08 + 0.1 * rng()) * (0.65 + 0.4 * (1 - vRow));
    // Micro-tuft lateral & depth convergence toward the tuft spine from mid-shaft to tip
    const tuftPullLat =
      -tuftLocalOffsetU * (0.5 * spanX) * (0.16 + 0.14 * depthTierT);

    // Outer canopy bristles arch slightly longer over the 3D barrel crest; scale base step slightly so total arc length stays calibrated
    const baseChordScale =
      totalArcLen / Math.hypot(totalArcLen, 1.45 * hArch);
    const dsBase = (totalArcLen * baseChordScale) / segments;

    let baseX = p0x;
    let baseY = p0y;
    let baseZ = p0z;

    ptsScratch[0] = p0x;
    ptsScratch[1] = p0y;
    ptsScratch[2] = p0z;

    for (let p = 1; p < pointsPerStrand; p++) {
      const sMid = (p - 0.5) / segments;
      const s = p / segments;

      const curLat = lateralAngleRad * (1 - inPlaneDownCurl * sMid);
      const cLat = Math.cos(curLat);
      const sLat = Math.sin(curLat);
      const surfTanX = eDownX * cLat + eLatX * sLat;
      const surfTanY = eDownY * cLat + eLatY * sLat;
      const surfTanZ = eDownZ * cLat + eLatZ * sLat;

      baseX += surfTanX * dsBase;
      baseY += surfTanY * dsBase;
      baseZ += surfTanZ * dsBase;

      // C∞ convex 3D barrel arch:
      // - Smooth acute emergence at `s = 0`
      // - Full, rounded 3D mustache crest around `s ~ 0.56`
      // - Graceful downward-and-inward terminal curl at `s -> 1.0` over the upper lip margin
      const archPhase = Math.PI * (0.53 * s + 0.32 * s * s);
      const hBarrel = hArch * Math.sin(archPhase);
      const clumpAlpha = smoothstep(0.14, 0.88, s) * (1 - 0.18 * s * s);
      const latClumpShift = tuftPullLat * clumpAlpha;

      let cx = baseX + lipNx * hBarrel + eLatX * latClumpShift;
      let cy = baseY + lipNy * hBarrel + eLatY * latClumpShift;
      let cz = baseZ + lipNz * hBarrel + eLatZ * latClumpShift;

      // Continuous dermal exterior clearance guard against local lower-lip vermilion convexity
      if (evalDermis && evalDermis(cx, cy, stepDermHit)) {
        const xyDist = Math.hypot(stepDermHit[4] - cx, stepDermHit[5] - cy);
        if (xyDist <= 0.65 * mm) {
          const signedDermH =
            (cx - stepDermHit[4]) * lipNx +
            (cy - stepDermHit[5]) * lipNy +
            (cz - stepDermHit[0]) * lipNz;
          const minClearH =
            -hRoot * Math.pow(1 - s, 4) +
            (0.24 + 0.35 * depthTierT) * mm * smoothstep(0.04, 0.3, s);
          if (signedDermH < minClearH) {
            const lift = (minClearH - signedDermH) * 0.72;
            cx += lipNx * lift;
            cy += lipNy * lift;
            cz += lipNz * lift;
          }
        }
      }

      ptsScratch[p * 3] = cx;
      ptsScratch[p * 3 + 1] = cy;
      ptsScratch[p * 3 + 2] = cz;
    }

    // Gentle 2-pass root-pinned C2 smoothing to preserve full 3D barrel arch loft with C2 smoothness
    for (let pass = 0; pass < 2; pass++) {
      smoothBuf.set(ptsScratch);
      for (let p = 1; p < segments; p++) {
        const wSide = p === 1 ? 0.14 : 0.18;
        const wMid = 1 - 2 * wSide;
        ptsScratch[p * 3] =
          wSide * smoothBuf[(p - 1) * 3] +
          wMid * smoothBuf[p * 3] +
          wSide * smoothBuf[(p + 1) * 3];
        ptsScratch[p * 3 + 1] =
          wSide * smoothBuf[(p - 1) * 3 + 1] +
          wMid * smoothBuf[p * 3 + 1] +
          wSide * smoothBuf[(p + 1) * 3 + 1];
        ptsScratch[p * 3 + 2] =
          wSide * smoothBuf[(p - 1) * 3 + 2] +
          wMid * smoothBuf[p * 3 + 2] +
          wSide * smoothBuf[(p + 1) * 3 + 2];
      }
    }

    // 6. Coherent Melanin Bristle Pigment + Volumetric Depth Shading (undercoat subtly darker for 3D depth)
    const rawR = sampleCleanColors[aPos * 3];
    const rawG = sampleCleanColors[aPos * 3 + 1];
    const rawB = sampleCleanColors[aPos * 3 + 2];
    const rawLuma = Math.max(1e-4, 0.34 * rawR + 0.48 * rawG + 0.18 * rawB);
    const clampedLumaRatio = clamp(rawLuma / mustBaseLuma, 0.78, 1.2);
    const localModR = mustBaseR * clampedLumaRatio;
    const localModG = mustBaseG * clampedLumaRatio;
    const localModB = mustBaseB * clampedLumaRatio;

    const depthShade = 0.78 + 0.26 * clamp(depthTierT, 0, 1);
    const warmJitter = (rng() - 0.5) * 0.08;
    const baseCr =
      (mustBaseR * 0.76 + localModR * 0.24) * (1 + warmJitter) * depthShade;
    const baseCg =
      (mustBaseG * 0.76 + localModG * 0.24) *
      (1 + warmJitter * 0.7) *
      depthShade;
    const baseCb =
      (mustBaseB * 0.76 + localModB * 0.24) *
      (1 + warmJitter * 0.35) *
      depthShade;

    // 3D Barrel-Arch Proxy Normal: upper canopy catches top key light (`+Y`), lower & deep tiers shade naturally downward (`-Y`)
    const barrelNormalY = (vRow - 0.44) * 0.42 + (depthTierT - 0.55) * 0.24;
    let pnx = lipNx * 0.8 + tri.pnx * 0.2;
    let pny = clamp(
      lipNy * 0.55 + tri.pny * 0.15 + barrelNormalY,
      -0.36,
      0.34
    );
    let pnz = Math.max(0.38, lipNz * 0.8 + tri.pnz * 0.2);
    const pnl = Math.hypot(pnx, pny, pnz) || 1;
    pnx /= pnl;
    pny /= pnl;
    pnz /= pnl;

    // Physiological caliber gradation: upper sub-nasal & outer lateral tip hairs are finer; lower & core terminal hairs are fuller
    const rowCaliber = 0.74 + 0.34 * (1 - vRow);
    const lateralCaliber = 1 - 0.28 * smoothstep(0.65, 1.0, absU);
    const tierCaliber = 0.9 + 0.16 * (1 - Math.abs(depthTierT - 0.65));
    const widthScale =
      mustWidthScale *
      rowCaliber *
      lateralCaliber *
      tierCaliber *
      (0.88 + rng() * 0.25);

    // Depth-layered self-occlusion AO (`deep undercoat` ~0.42 -> `outer canopy` ~0.08) for crisp 3D volumetric depth
    const depthCavityAO = clamp(
      (1 - clamp(depthTierT, 0, 1.05)) * 0.38 + tri.cavity * 0.16,
      0.04,
      0.48
    );

    const outIdx = startOffset + written;
    const isGuide = k % guideStride === 0;
    const microBundleId = clamp((tuftIdxX + 0.5) / tuftCols, 0, 1);

    writeFacialStrandAttributes(
      outIdx,
      pointsPerStrand,
      1,
      isGuide,
      widthScale,
      rng(),
      microBundleId,
      depthCavityAO,
      lipNx,
      lipNy,
      lipNz,
      baseCr,
      baseCg,
      baseCb,
      pnx,
      pny,
      pnz,
      ptsScratch,
      volume,
      false,
      hitScratch,
      out
    );
    written++;
  }

  return written;
}

// ============================================================================
// SUB-MODEL 2 (`groupId === 3`): MANDIBULAR & CHEEK STUBBLE GENERATOR (`Щетина`)
// Evenly stratified single-follicle short bristles (3.0–6.0 mm, default 4.5 mm),
// 18°–24° acute downward-anterior mandibular emergence, stiff straight/slight-arc shaft.
// ============================================================================
function* generateStubbleZoneStrandsSteps(
  stubbleActiveList: number[],
  quota: number,
  startOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  rng: () => number,
  hitScratch: NearestSurfaceQuery,
  ptsScratch: Float32Array,
  out: FacialCloudBuffers
): ProgressSteps<number> {
  if (quota <= 0 || stubbleActiveList.length === 0) return 0;

  const { samples } = surface;
  const {
    activeSampleIndices,
    inferredRootPositions,
    sampleFlowDirections,
    sampleCleanColors,
    semantics,
  } = volume;
  const [noseX] = semantics.noseTip;
  const { chinY, faceUnit } = semantics;

  // Sort along mandibular horseshoe arc `atan2(x - noseX, z)` for uniform stratified stubble coverage
  const cand = stubbleActiveList.map((aPos) => {
    const s = samples[activeSampleIndices[aPos]];
    // Chin & jawline carry ~1.4x higher androgenic terminal follicle density than upper lateral cheeks
    const chinBoost =
      1.0 + 0.42 * (1 - smoothstep(chinY, chinY + faceUnit * 0.45, s.py));
    return {
      aPos,
      sortKey: s.px - noseX + s.py * 0.35,
      weight: Math.max(1e-10, s.area * chinBoost),
    };
  });
  cand.sort((a, b) => a.sortKey - b.sortKey);

  const cum = new Float64Array(cand.length);
  let totalW = 0;
  for (let i = 0; i < cand.length; i++) {
    totalW += cand[i].weight;
    cum[i] = totalW;
  }

  const mm = Math.max(0.001, faceUnit / 76);
  const userScale = clamp(config.stubbleLengthScale ?? 1.0, 0.3, 2.4);
  const stubbleWidthScale = clamp(config.stubbleWidthScale ?? 1.0, 0.35, 2.4);
  const baseStubbleLen = 3.8 * mm * userScale; // ~3.8 mm anatomical facial stubble length
  const segments = pointsPerStrand - 1;
  const guideStride = Math.max(12, Math.round(quota / 64));

  let written = 0;
  for (let k = 0; k < quota; k++) {
    // Checkpoint between strands for time-sliced callers (see incremental.ts)
    yield k / quota;
    const stratT = (k + 0.15 + 0.7 * rng()) / quota;
    const pick = binarySearchCumulative(cum, stratT * totalW);
    const aPos = cand[pick].aPos;
    const tri = samples[activeSampleIndices[aPos]];

    let u = (radicalInverse(k + 11, 2) + rng() * 0.2) % 1;
    let v = (radicalInverse(k + 11, 3) + rng() * 0.2) % 1;
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const w = 1 - u - v;

    const sx = tri.ax * w + tri.bx * u + tri.cx * v;
    const sy = tri.ay * w + tri.by * u + tri.cy * v;
    const sz = tri.az * w + tri.bz * u + tri.cz * v;

    const p0x = sx + (inferredRootPositions[aPos * 3] - tri.px) * 0.85;
    const p0y = sy + (inferredRootPositions[aPos * 3 + 1] - tri.py) * 0.85;
    const p0z = sz + (inferredRootPositions[aPos * 3 + 2] - tri.pz) * 0.85;

    let nx = tri.pnx;
    let ny = tri.pny;
    let nz = tri.pnz;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl;
    ny /= nl;
    nz /= nl;

    let fx = sampleFlowDirections[aPos * 3] + (rng() - 0.5) * 0.12;
    let fy = sampleFlowDirections[aPos * 3 + 1] + (rng() - 0.5) * 0.08;
    let fz = sampleFlowDirections[aPos * 3 + 2] + (rng() - 0.5) * 0.12;
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl;
    fy /= fl;
    fz /= fl;

    // 22° acute follicular emergence off jaw/cheek skin
    let dirX = fx * 0.88 + nx * 0.38;
    let dirY = fy * 0.88 + ny * 0.38;
    let dirZ = fz * 0.88 + nz * 0.38;
    const dl = Math.hypot(dirX, dirY, dirZ) || 1;
    dirX /= dl;
    dirY /= dl;
    dirZ /= dl;

    const bristleLen = baseStubbleLen * (0.78 + 0.44 * rng());

    ptsScratch[0] = p0x;
    ptsScratch[1] = p0y;
    ptsScratch[2] = p0z;

    for (let p = 1; p < pointsPerStrand; p++) {
      const s = p / segments;
      const d = s * bristleLen;
      const bend = 0.08 * s * s * bristleLen;
      ptsScratch[p * 3] = p0x + dirX * d;
      ptsScratch[p * 3 + 1] = p0y + dirY * d - bend;
      ptsScratch[p * 3 + 2] = p0z + dirZ * d;
    }

    writeFacialStrandAttributes(
      startOffset + written,
      pointsPerStrand,
      3,
      k % guideStride === 0,
      stubbleWidthScale * (0.9 + rng() * 0.3),
      rng(),
      rng(),
      tri.cavity * 0.4,
      nx,
      ny,
      nz,
      sampleCleanColors[aPos * 3],
      sampleCleanColors[aPos * 3 + 1],
      sampleCleanColors[aPos * 3 + 2],
      nx,
      ny,
      nz,
      ptsScratch,
      volume,
      false,
      hitScratch,
      out
    );
    written++;
  }
  return written;
}

// ============================================================================
// SUB-MODEL 3 (`groupId === 4`): SUPRA-ORBITAL HERRINGBONE EYEBROW GENERATOR (`Брови`)
// Clinical trichology 3-zone herringbone brow convergence:
// - Medial head: upward-lateral fan (28°..54°)
// - Central arch: upper rows sweep slightly downward-laterally, lower rows sweep upward-laterally
//   converging onto the supra-orbital ridge spine at an ultra-flat 10°–12° dermal exit angle
// - Lateral tail: sleek tapered lateral-downward sweep
// ============================================================================
function* generateEyebrowZoneStrandsSteps(
  browActiveList: number[],
  quota: number,
  startOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  rng: () => number,
  hitScratch: NearestSurfaceQuery,
  ptsScratch: Float32Array,
  out: FacialCloudBuffers
): ProgressSteps<number> {
  if (quota <= 0 || browActiveList.length === 0) return 0;

  const { samples } = surface;
  const {
    activeSampleIndices,
    inferredRootPositions,
    sampleCleanColors,
    semantics,
  } = volume;
  const [noseX] = semantics.noseTip;
  const { browY, faceUnit } = semantics;

  // Measure left & right brow vertical ridge centerlines for herringbone upper/lower convergence
  let leftSumY = 0,
    leftW = 0,
    rightSumY = 0,
    rightW = 0;
  for (let i = 0; i < browActiveList.length; i++) {
    const s = samples[activeSampleIndices[browActiveList[i]]];
    if (s.px >= noseX) {
      rightSumY += s.py * s.area;
      rightW += s.area;
    } else {
      leftSumY += s.py * s.area;
      leftW += s.area;
    }
  }
  const rightMidY = rightW > 1e-10 ? rightSumY / rightW : browY;
  const leftMidY = leftW > 1e-10 ? leftSumY / leftW : browY;

  const cand = browActiveList.map((aPos) => {
    const s = samples[activeSampleIndices[aPos]];
    return {
      aPos,
      sortX: s.px,
      weight: Math.max(1e-10, s.area),
    };
  });
  cand.sort((a, b) => a.sortX - b.sortX);

  const cum = new Float64Array(cand.length);
  let totalW = 0;
  for (let i = 0; i < cand.length; i++) {
    totalW += cand[i].weight;
    cum[i] = totalW;
  }

  const mm = Math.max(0.001, faceUnit / 76);
  const userScale = clamp(config.eyebrowLengthScale ?? 1.0, 0.35, 2.2);
  const browWidthScale = clamp(config.eyebrowWidthScale ?? 1.0, 0.35, 2.4);
  const baseBrowLen = 8.2 * mm * userScale; // ~8.2 mm anatomical eyebrow fiber length
  const segments = pointsPerStrand - 1;
  const guideStride = Math.max(8, Math.round(quota / 48));

  let written = 0;
  for (let k = 0; k < quota; k++) {
    // Checkpoint between strands for time-sliced callers (see incremental.ts)
    yield k / quota;
    const stratT = (k + 0.15 + 0.7 * rng()) / quota;
    const pick = binarySearchCumulative(cum, stratT * totalW);
    const aPos = cand[pick].aPos;
    const tri = samples[activeSampleIndices[aPos]];

    let u = (radicalInverse(k + 23, 2) + rng() * 0.18) % 1;
    let v = (radicalInverse(k + 23, 3) + rng() * 0.18) % 1;
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const w = 1 - u - v;

    const sx = tri.ax * w + tri.bx * u + tri.cx * v;
    const sy = tri.ay * w + tri.by * u + tri.cy * v;
    const sz = tri.az * w + tri.bz * u + tri.cz * v;

    const p0x = sx + (inferredRootPositions[aPos * 3] - tri.px) * 0.85;
    const p0y = sy + (inferredRootPositions[aPos * 3 + 1] - tri.py) * 0.85;
    const p0z = sz + (inferredRootPositions[aPos * 3 + 2] - tri.pz) * 0.85;

    let nx = tri.pnx;
    let ny = tri.pny;
    let nz = tri.pnz;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl;
    ny /= nl;
    nz /= nl;

    const sideSign = p0x >= noseX ? 1 : -1;
    const midY = sideSign > 0 ? rightMidY : leftMidY;
    const uBrow = clamp(
      (Math.abs(p0x - noseX) - faceUnit * 0.09) / (faceUnit * 0.34),
      0,
      1
    );
    const vRel = clamp((p0y - midY) / (faceUnit * 0.055), -1, 1);

    // Herringbone convergence pitch:
    // Medial head (uBrow < 0.25): upward-lateral fan (+0.58 rad)
    // Mid-body (0.25..0.72): lower fibers angle up (+0.26), upper fibers angle down (-0.22) toward ridge spine
    // Lateral tail (> 0.72): sleek downward-lateral tail (-0.32 rad)
    const medialUp = 0.62 * (1 - smoothstep(0.0, 0.34, uBrow));
    const herringboneBody =
      -vRel * 0.26 * smoothstep(0.14, 0.4, uBrow) * (1 - smoothstep(0.75, 1.0, uBrow));
    const tailDrop = -0.34 * smoothstep(0.58, 1.0, uBrow);
    const pitchAngle = medialUp + herringboneBody + tailDrop + (rng() - 0.5) * 0.07;

    const rawTx = sideSign * Math.cos(pitchAngle);
    const rawTy = Math.sin(pitchAngle);
    const rawTz = -0.18 * smoothstep(0.25, 1.0, uBrow);

    const tDotN = rawTx * nx + rawTy * ny + rawTz * nz;
    let tx = rawTx - tDotN * nx;
    let ty = rawTy - tDotN * ny;
    let tz = rawTz - tDotN * nz;
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl;
    ty /= tl;
    tz /= tl;

    const tailLenMod = 1 - 0.28 * smoothstep(0.72, 1.0, uBrow);
    const browLen = baseBrowLen * tailLenMod * (0.84 + 0.3 * rng());

    ptsScratch[0] = p0x;
    ptsScratch[1] = p0y;
    ptsScratch[2] = p0z;

    for (let p = 1; p < pointsPerStrand; p++) {
      const s = p / segments;
      const d = s * browLen;
      // 11° ultra-acute skin-hugging arch (`sin(11°) ≈ 0.19`) settling back flush onto supra-orbital skin at tip
      const skinArch = Math.sin(s * Math.PI) * browLen * 0.14 + 0.0005 * s;
      const archCurveY = -0.12 * s * s * browLen;
      ptsScratch[p * 3] = p0x + tx * d + nx * skinArch;
      ptsScratch[p * 3 + 1] = p0y + ty * d + ny * skinArch + archCurveY;
      ptsScratch[p * 3 + 2] = p0z + tz * d + nz * skinArch;
    }

    writeFacialStrandAttributes(
      startOffset + written,
      pointsPerStrand,
      4,
      k % guideStride === 0,
      browWidthScale * (0.85 + rng() * 0.3),
      rng(),
      uBrow,
      tri.cavity * 0.35,
      nx,
      ny,
      nz,
      sampleCleanColors[aPos * 3],
      sampleCleanColors[aPos * 3 + 1],
      sampleCleanColors[aPos * 3 + 2],
      nx,
      ny,
      nz,
      ptsScratch,
      volume,
      false,
      hitScratch,
      out
    );
    written++;
  }
  return written;
}

// ============================================================================
// SUB-MODEL 4 (`groupId === 2`): SCULPTED MANDIBULAR BEARD GENERATOR (`Борода`)
// Layered mandibular dermal undercoat + sculpted outer volume guard fibers
// with coarse androgenic wave (decoupled from scalp strandLength & scalp ringlets).
// ============================================================================
function* generateBeardZoneStrandsSteps(
  beardActiveList: number[],
  quota: number,
  startOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  rng: () => number,
  hitScratch: NearestSurfaceQuery,
  ptsScratch: Float32Array,
  out: FacialCloudBuffers
): ProgressSteps<number> {
  if (quota <= 0 || beardActiveList.length === 0) return 0;

  const { samples } = surface;
  const {
    activeSampleIndices,
    inferredRootPositions,
    inferredRootNormals,
    inferredRootDepths,
    sampleFlowDirections,
    sampleCleanColors,
    semantics,
  } = volume;

  let minBeardY = Infinity;
  let maxBeardY = -Infinity;
  for (let i = 0; i < beardActiveList.length; i++) {
    const s = samples[activeSampleIndices[beardActiveList[i]]];
    if (s.py < minBeardY) minBeardY = s.py;
    if (s.py > maxBeardY) maxBeardY = s.py;
  }
  const beardSpanY = Math.max(0.025, maxBeardY - minBeardY);

  const cand = beardActiveList.map((aPos) => {
    const s = samples[activeSampleIndices[aPos]];
    return {
      aPos,
      sortKey: s.px - semantics.noseTip[0],
      weight: Math.max(1e-10, s.area * (s.ny < -0.55 ? 0.35 : 1.15)),
    };
  });
  cand.sort((a, b) => a.sortKey - b.sortKey);

  const cum = new Float64Array(cand.length);
  let totalW = 0;
  for (let i = 0; i < cand.length; i++) {
    totalW += cand[i].weight;
    cum[i] = totalW;
  }

  const rootDepthRatio = 0.88;
  const volumeFillRatio = 0.78;
  const beardLenScale = clamp(config.beardLengthScale ?? 1.0, 0.4, 2.2);
  const beardWidthScale = clamp(config.beardWidthScale ?? 1.0, 0.35, 2.4);
  const beardWave = clamp(config.beardWaveAmount ?? 0.22, 0.0, 1.0);
  const silLock = clamp(config.beardSilhouetteLock ?? 0.8, 0.0, 1.0);
  const segments = pointsPerStrand - 1;
  const guideStride = Math.max(10, Math.round(quota / 84));

  let written = 0;
  for (let k = 0; k < quota; k++) {
    // Checkpoint between strands for time-sliced callers (see incremental.ts)
    yield k / quota;
    const stratT = (k + 0.15 + 0.7 * rng()) / quota;
    const pick = binarySearchCumulative(cum, stratT * totalW);
    const aPos = cand[pick].aPos;
    const tri = samples[activeSampleIndices[aPos]];

    let u = (radicalInverse(k + 29, 2) + rng() * 0.2) % 1;
    let v = (radicalInverse(k + 29, 3) + rng() * 0.2) % 1;
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const w = 1 - u - v;

    const surfX = tri.ax * w + tri.bx * u + tri.cx * v;
    const surfY = tri.ay * w + tri.by * u + tri.cy * v;
    const surfZ = tri.az * w + tri.bz * u + tri.cz * v;

    const p0x =
      surfX + (inferredRootPositions[aPos * 3] - tri.px) * rootDepthRatio;
    const p0y =
      surfY + (inferredRootPositions[aPos * 3 + 1] - tri.py) * rootDepthRatio;
    const p0z =
      surfZ + (inferredRootPositions[aPos * 3 + 2] - tri.pz) * rootDepthRatio;

    let enx = inferredRootNormals[aPos * 3];
    let eny = inferredRootNormals[aPos * 3 + 1];
    let enz = inferredRootNormals[aPos * 3 + 2];
    const enl = Math.hypot(enx, eny, enz) || 1;
    enx /= enl;
    eny /= enl;
    enz /= enl;

    const recess = Math.max(0.0025, inferredRootDepths[aPos] * rootDepthRatio);
    const layerRoll = radicalInverse(k + 5, 3);
    const targetShellDepth =
      layerRoll < 0.35 * volumeFillRatio
        ? recess * (0.3 + 0.35 * rng())
        : recess * (0.68 + 0.34 * rng());

    const remainingBeardDrop = clamp(
      (p0y - minBeardY) * 0.92 + 0.012,
      0.016,
      beardSpanY * 1.12
    );
    const arcLen = remainingBeardDrop * beardLenScale * (0.78 + 0.34 * rng());
    const stepLen = arcLen / segments;

    let dx = sampleFlowDirections[aPos * 3] + (rng() - 0.5) * 0.11;
    let dy = sampleFlowDirections[aPos * 3 + 1];
    let dz = sampleFlowDirections[aPos * 3 + 2] + (rng() - 0.5) * 0.11;
    const dl = Math.hypot(dx, dy, dz) || 1;
    dx /= dl;
    dy /= dl;
    dz /= dl;

    const wavePhase = rng() * Math.PI * 2;
    const waveAmp = 0.002 * (0.25 + beardWave * 1.15);

    ptsScratch[0] = p0x;
    ptsScratch[1] = p0y;
    ptsScratch[2] = p0z;

    let cx = p0x;
    let cy = p0y;
    let cz = p0z;

    for (let p = 1; p < pointsPerStrand; p++) {
      const s = p / segments;
      const emergence = 1 - Math.exp(-s * 5.0);
      if (
        p > 1 &&
        volume.queryNearestSurface(cx, cy, cz, hitScratch, 2) &&
        hitScratch.distSq < 0.045 * 0.045
      ) {
        let hfx = hitScratch.fgx;
        let hfy = hitScratch.fgy;
        let hfz = hitScratch.fgz;
        if (hfx * dx + hfy * dy + hfz * dz < 0) {
          hfx = -hfx;
          hfy = -hfy;
          hfz = -hfz;
        }
        dx = dx * 0.65 + hfx * 0.35;
        dy = dy * 0.65 + hfy * 0.35 - 0.04 * s;
        dz = dz * 0.65 + hfz * 0.35;
        const ndl = Math.hypot(dx, dy, dz) || 1;
        dx /= ndl;
        dy /= ndl;
        dz /= ndl;
      }

      const lift =
        s < 0.28 ? (targetShellDepth / (0.28 * segments)) * (1 - s * 2.2) : 0;
      const wave = Math.sin(s * 7.5 + wavePhase) * waveAmp * emergence;
      cx += dx * stepLen + enx * Math.max(0, lift) + wave * enz;
      cy += dy * stepLen + eny * Math.max(0, lift);
      cz += dz * stepLen + enz * Math.max(0, lift) - wave * enx;

      if (
        s > 0.25 &&
        silLock > 0.2 &&
        volume.queryNearestSurface(cx, cy, cz, hitScratch, 2) &&
        hitScratch.distSq < 0.04 * 0.04
      ) {
        const signed =
          (cx - hitScratch.px) * hitScratch.pnx +
          (cy - hitScratch.py) * hitScratch.pny +
          (cz - hitScratch.pz) * hitScratch.pnz;
        if (signed > 0.0025) {
          const pull = (signed - 0.0025) * silLock * 0.65;
          cx -= hitScratch.pnx * pull;
          cy -= hitScratch.pny * pull;
          cz -= hitScratch.pnz * pull;
        }
      }

      ptsScratch[p * 3] = cx;
      ptsScratch[p * 3 + 1] = cy;
      ptsScratch[p * 3 + 2] = cz;
    }

    writeFacialStrandAttributes(
      startOffset + written,
      pointsPerStrand,
      2,
      k % guideStride === 0,
      beardWidthScale * (0.95 + rng() * 0.3),
      rng(),
      rng(),
      tri.cavity * 0.55,
      enx,
      eny,
      enz,
      sampleCleanColors[aPos * 3],
      sampleCleanColors[aPos * 3 + 1],
      sampleCleanColors[aPos * 3 + 2],
      tri.pnx,
      tri.pny,
      tri.pnz,
      ptsScratch,
      volume,
      config.textureMode === 'alongStrand',
      hitScratch,
      out
    );
    written++;
  }
  return written;
}

export interface FacialZoneQuotas {
  mustache: number;
  beard: number;
  stubble: number;
  eyebrows: number;
  total: number;
}

/**
 * Computes completely independent, additive curve budgets for each active facial hair zone
 * (`1 = mustache`, `2 = beard`, `3 = stubble`, `4 = eyebrows`) without touching or reading
 * cranial scalp hair's `config.strandCount`.
 */
export function computeFacialHairBudget(
  facialActivePositions: ArrayLike<number>,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig
): FacialZoneQuotas {
  const { sampleGroupIds } = volume;
  let hasMust = false;
  let hasBeard = false;
  let hasStubble = false;
  let hasBrow = false;

  for (let i = 0; i < facialActivePositions.length; i++) {
    const gid = sampleGroupIds[facialActivePositions[i]];
    if (gid === 1) hasMust = true;
    else if (gid === 2) hasBeard = true;
    else if (gid === 3) hasStubble = true;
    else if (gid === 4) hasBrow = true;
  }

  const legacyMustScale = clamp(config.mustacheDensityScale ?? 1.0, 0.35, 2.5);
  const mustache = hasMust
    ? clamp(
        Math.round(
          config.mustacheStrandCount !== undefined
            ? config.mustacheStrandCount
            : 3800 * legacyMustScale
        ),
        120,
        12000
      )
    : 0;
  const beard = hasBeard
    ? clamp(Math.round(config.beardStrandCount ?? 2600), 150, 14000)
    : 0;
  const stubble = hasStubble
    ? clamp(Math.round(config.stubbleStrandCount ?? 3200), 150, 16000)
    : 0;
  const eyebrows = hasBrow
    ? clamp(Math.round(config.eyebrowStrandCount ?? 950), 80, 6000)
    : 0;

  return {
    mustache,
    beard,
    stubble,
    eyebrows,
    total: mustache + beard + stubble + eyebrows,
  };
}

/**
 * Stage 4c: Dedicated Biometric Facial Hair & Mustache Generation Model.
 *
 * Completely decouples all 4 facial groom volumes (`1 = mustache`, `2 = beard`, `3 = stubble`, `4 = eyebrows`)
 * from cranial scalp hair (`groupId = 0`) and from each other via per-zone quotas and per-zone deterministic PRNGs.
 */
export function generateFacialHairStrands(
  facialActivePositions: Uint32Array,
  quotas: FacialZoneQuotas,
  startStrandOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  hitScratch: NearestSurfaceQuery,
  out: FacialCloudBuffers
): number {
  return runStepsToCompletion(
    generateFacialHairStrandsSteps(
      facialActivePositions,
      quotas,
      startStrandOffset,
      pointsPerStrand,
      surface,
      volume,
      config,
      hitScratch,
      out
    )
  );
}

/**
 * Time-sliceable form of {@link generateFacialHairStrands}: yields its progress (`0..1`)
 * between strands and returns the same strand count.
 */
export function* generateFacialHairStrandsSteps(
  facialActivePositions: Uint32Array,
  quotas: FacialZoneQuotas,
  startStrandOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  hitScratch: NearestSurfaceQuery,
  out: FacialCloudBuffers
): ProgressSteps<number> {
  if (quotas.total <= 0 || facialActivePositions.length === 0) return 0;

  const { sampleGroupIds } = volume;
  const mustList: number[] = [];
  const beardList: number[] = [];
  const stubbleList: number[] = [];
  const browList: number[] = [];

  for (let i = 0; i < facialActivePositions.length; i++) {
    const aPos = facialActivePositions[i];
    const gid = sampleGroupIds[aPos];
    if (gid === 1) mustList.push(aPos);
    else if (gid === 2) beardList.push(aPos);
    else if (gid === 3) stubbleList.push(aPos);
    else if (gid === 4) browList.push(aPos);
  }

  const ptsScratch = new Float32Array(pointsPerStrand * 3);
  const baseSeed = config.seed >>> 0;
  let written = 0;
  // Maps one zone pass (`quota` strands starting at `written`) into this stage's progress
  const zonePass = (steps: ProgressSteps<number>, quota: number) =>
    scaleStepProgress(steps, written / quotas.total, quota / quotas.total);

  if (quotas.mustache > 0 && mustList.length > 0) {
    written += yield* zonePass(
      generateMustacheZoneStrandsSteps(
        mustList,
        quotas.mustache,
        startStrandOffset + written,
        pointsPerStrand,
        surface,
        volume,
        config,
        createZoneRng(baseSeed, 0x51a7c3e1),
        hitScratch,
        ptsScratch,
        out
      ),
      quotas.mustache
    );
  }
  if (quotas.beard > 0 && beardList.length > 0) {
    written += yield* zonePass(
      generateBeardZoneStrandsSteps(
        beardList,
        quotas.beard,
        startStrandOffset + written,
        pointsPerStrand,
        surface,
        volume,
        config,
        createZoneRng(baseSeed, 0x2b94d8f3),
        hitScratch,
        ptsScratch,
        out
      ),
      quotas.beard
    );
  }
  if (quotas.stubble > 0 && stubbleList.length > 0) {
    written += yield* zonePass(
      generateStubbleZoneStrandsSteps(
        stubbleList,
        quotas.stubble,
        startStrandOffset + written,
        pointsPerStrand,
        surface,
        volume,
        config,
        createZoneRng(baseSeed, 0x73e19a4b),
        hitScratch,
        ptsScratch,
        out
      ),
      quotas.stubble
    );
  }
  if (quotas.eyebrows > 0 && browList.length > 0) {
    written += yield* zonePass(
      generateEyebrowZoneStrandsSteps(
        browList,
        quotas.eyebrows,
        startStrandOffset + written,
        pointsPerStrand,
        surface,
        volume,
        config,
        createZoneRng(baseSeed, 0x94c26f1d),
        hitScratch,
        ptsScratch,
        out
      ),
      quotas.eyebrows
    );
  }

  return written;
}
