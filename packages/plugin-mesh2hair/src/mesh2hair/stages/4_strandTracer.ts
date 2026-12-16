import type { ProgressSteps } from '../incremental';
import { runStepsToCompletion, scaleStepProgress } from '../incremental';
import {
  computeCurvePointTangent,
  stepNormalBishopFrame,
} from '../strandFrameMath';
import type {
  AnalyzedSurface,
  ExtractedMacroLock,
  NearestSurfaceQuery,
  ResolvedGenerationMethod,
  SegmentedHairVolume,
  StrandTraceConfig,
  SurfaceSample,
  TracedStrandCloud,
} from '../types';
import { cleanInteriorMeshStrandsSteps } from './4b_interiorCleanup';
import {
  computeFacialHairBudget,
  generateFacialHairStrandsSteps,
} from './4c_facialHairModel';

/** Fast deterministic PRNG (Mulberry32) */
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Binary search over cumulative triangle areas for weighted root spawning */
function pickByCumulativeWeight(
  cumWeights: Float64Array,
  target: number
): number {
  let lo = 0;
  let hi = cumWeights.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (cumWeights[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function hashClumpCell(ix: number, iy: number, iz: number): number {
  return (
    ((ix + 256) & 511) |
    (((iy + 256) & 511) << 9) |
    (((iz + 256) & 511) << 18)
  );
}

interface MasterClumpGuide {
  id: number;
  groupId: number;
  surfRootX: number;
  surfRootY: number;
  surfRootZ: number;
  rootPnx: number;
  rootPny: number;
  rootPnz: number;
  initFlowX: number;
  initFlowY: number;
  initFlowZ: number;
  isDetached: boolean;
  /** Length: pointsPerStrand * 3 */
  pts: Float32Array;
  phase: number;
  hasAssignedGuideStrand: boolean;
}

interface LockSubClump {
  id: number;
  cu: number;
  cv: number;
  phase: number;
}

const _skinProjScratch = new Float32Array(3);
let _finalPosScratch = new Float32Array(128 * 3);
const _tracerTanScratch = new Float64Array(3);
const _tracerFrameScratch = new Float64Array(6);

/**
 * Resolves the effective generation paradigm (`flowField` Classic vs `macroLocks` Locks -> Length -> Detail).
 */
export function resolveGenerationMethod(
  volume: SegmentedHairVolume,
  config: StrandTraceConfig
): ResolvedGenerationMethod {
  const requested = config.generationMethod ?? 'macroLocks';
  const hasLocks = volume.macroLocks.locks.length > 0;
  if (requested === 'macroLocks') {
    return hasLocks ? 'macroLocks' : 'flowField';
  }
  if (requested === 'flowField') {
    return 'flowField';
  }
  // 'auto': Macro-Locks whenever extracted locks are available
  if (hasLocks) {
    return 'macroLocks';
  }
  return 'flowField';
}

/**
 * Computes Bishop parallel-transport frames, helical curl/wave,
 * and writes a completed strand into the SoA `TracedStrandCloud` buffers.
 * Strictly preserves true 3D strand coordinates and enforces bare-skin/ear clearance after curl offsets.
 */
function finalizeStrandGeometryAndAttributes(
  strandIndex: number,
  groupId: number,
  isGuide: boolean,
  strandIdRand: number,
  clumpId: number,
  curlPhase: number,
  curlAmount: number,
  curlFrequency: number,
  isInnerFillLayer: boolean,
  isAboveEarRoot: boolean,
  pointsPerStrand: number,
  rawPts: Float32Array,
  initNormalX: number,
  initNormalY: number,
  initNormalZ: number,
  pointColors: Float32Array | null,
  pointProxyNormals: Float32Array | null,
  pointCavities: Float32Array | null,
  rootCr: number,
  rootCg: number,
  rootCb: number,
  rootCavity: number,
  textureMode: StrandTraceConfig['textureMode'],
  volume: SegmentedHairVolume,
  hitScratch: NearestSurfaceQuery,
  cloudOut: {
    positions: Float32Array;
    tangents: Float32Array;
    sideVectors: Float32Array;
    fiberNormals: Float32Array;
    proxyNormals: Float32Array;
    colors: Float32Array;
    pointMeta: Float32Array;
    strandGroupIds: Uint8Array;
    strandGuideFlags: Uint8Array;
  }
): void {
  const segments = pointsPerStrand - 1;
  const requiredFloats = pointsPerStrand * 3;
  if (_finalPosScratch.length < requiredFloats) {
    _finalPosScratch = new Float32Array(requiredFloats);
  }
  const baseOut = strandIndex * requiredFloats;

  cloudOut.strandGroupIds[strandIndex] = groupId;
  cloudOut.strandGuideFlags[strandIndex] = isGuide ? 1 : 0;

  const initNl =
    Math.hypot(initNormalX, initNormalY, initNormalZ) || 1;
  const unitInitNx = initNormalX / initNl;
  const unitInitNy = initNormalY / initNl;
  const unitInitNz = initNormalZ / initNl;

  let prevNx = unitInitNx;
  let prevNy = unitInitNy;
  let prevNz = unitInitNz;
  let prevTx = 0;
  let prevTy = -1;
  let prevTz = 0;

  // Curl amplitude is anatomically smaller on short mustache, stubble & eyebrow fibers
  const zoneCurlScale =
    groupId === 3
      ? 0.03
      : groupId === 4
        ? 0.05
        : groupId === 1
          ? 0.18
          : groupId === 2
            ? 0.55
            : 1.0;

  const projectSkin =
    groupId === 0 ? volume.projectOutsideMannequinSkin : undefined;

  // Pass 1: Compute curved 3D vertex positions (including helical curl & per-vertex bare-skin/ear projection)
  for (let p = 0; p < pointsPerStrand; p++) {
    const t = p / segments;

    computeCurvePointTangent(
      rawPts,
      0,
      pointsPerStrand,
      p,
      _tracerTanScratch,
      prevTx,
      prevTy,
      prevTz
    );
    const tx = _tracerTanScratch[0];
    const ty = _tracerTanScratch[1];
    const tz = _tracerTanScratch[2];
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
      unitInitNx,
      unitInitNy,
      unitInitNz,
      _tracerFrameScratch
    );
    const sx = _tracerFrameScratch[0];
    const sy = _tracerFrameScratch[1];
    const sz = _tracerFrameScratch[2];
    const fnx = _tracerFrameScratch[3];
    const fny = _tracerFrameScratch[4];
    const fnz = _tracerFrameScratch[5];
    prevNx = fnx;
    prevNy = fny;
    prevNz = fnz;

    let px = rawPts[p * 3];
    let py = rawPts[p * 3 + 1];
    let pz = rawPts[p * 3 + 2];

    if (curlAmount > 0.005 && p > 0) {
      const angle = curlPhase + t * Math.PI * 2 * curlFrequency;
      const env =
        smoothstep(0.12, 0.45, t) *
        Math.sin(Math.min(1, t * 1.1) * Math.PI * 0.72);
      const radius =
        curlAmount *
        0.0165 *
        zoneCurlScale *
        (isInnerFillLayer ? 0.55 : 1.0) *
        env;
      const cCos = Math.cos(angle) * radius;
      const cSin = Math.sin(angle) * radius * 0.52;
      px += sx * cCos + fnx * cSin;
      py += sy * cCos + fny * cSin;
      pz += sz * cCos + fnz * cSin;

      if (projectSkin) {
        const clear = 0.0008 + 0.002 * smoothstep(0, 0.16, t);
        if (projectSkin(px, py, pz, clear, _skinProjScratch, isAboveEarRoot)) {
          px = _skinProjScratch[0];
          py = _skinProjScratch[1];
          pz = _skinProjScratch[2];
        }
      }
    }

    _finalPosScratch[p * 3] = px;
    _finalPosScratch[p * 3 + 1] = py;
    _finalPosScratch[p * 3 + 2] = pz;
  }

  // Pass 1b: Midpoint Chord Sagitta Protection over Convex Cranial Dome & Rounded Ear Pinna Contour
  // Prevents straight ribbon segments from slicing chords across the upper ear helix or dipping into the crown cap!
  if (groupId === 0) {
    const { chinY, earCenter, craniumRadii } = volume.semantics;
    const earCy = earCenter[1];
    const cranR = Math.max(0.075, (craniumRadii[0] + craniumRadii[1] + craniumRadii[2]) / 3);

    for (let p = 0; p < segments; p++) {
      const i0 = p * 3;
      const i1 = (p + 1) * 3;
      const p0x = _finalPosScratch[i0];
      const p0y = _finalPosScratch[i0 + 1];
      const p0z = _finalPosScratch[i0 + 2];
      const p1x = _finalPosScratch[i1];
      const p1y = _finalPosScratch[i1 + 1];
      const p1z = _finalPosScratch[i1 + 2];

      const mx = 0.5 * (p0x + p1x);
      const my = 0.5 * (p0y + p1y);
      const mz = 0.5 * (p0z + p1z);
      if (my < chinY) continue;

      // 1) Convex Cranial Dome Sagitta Lift when a cranial segment exceeds 2.6 cm
      if (pointProxyNormals && my >= earCy) {
        const cdx = p1x - p0x;
        const cdy = p1y - p0y;
        const cdz = p1z - p0z;
        const chordLenSq = cdx * cdx + cdy * cdy + cdz * cdz;
        if (chordLenSq > 0.026 * 0.026) {
          const sagitta = Math.min(
            0.008,
            (chordLenSq - 0.026 * 0.026) / (6.8 * cranR)
          );
          let onx = pointProxyNormals[i0] + pointProxyNormals[i1];
          let ony = pointProxyNormals[i0 + 1] + pointProxyNormals[i1 + 1];
          let onz = pointProxyNormals[i0 + 2] + pointProxyNormals[i1 + 2];
          const onl = Math.hypot(onx, ony, onz) || 1;
          onx /= onl;
          ony /= onl;
          onz /= onl;
          if (p > 0) {
            _finalPosScratch[i0] += onx * sagitta * 0.55;
            _finalPosScratch[i0 + 1] += ony * sagitta * 0.55;
            _finalPosScratch[i0 + 2] += onz * sagitta * 0.55;
          }
          _finalPosScratch[i1] += onx * sagitta * (p === 0 ? 0.95 : 0.55);
          _finalPosScratch[i1 + 1] += ony * sagitta * (p === 0 ? 0.95 : 0.55);
          _finalPosScratch[i1 + 2] += onz * sagitta * (p === 0 ? 0.95 : 0.55);
        }
      }

      // 2) Exact 24-Bin Ear Pinna & Bare Skin Subpoint Chord Guard (0.5, 0.25, 0.75)
      if (projectSkin) {
        for (const alpha of [0.5, 0.25, 0.75]) {
          const umx =
            _finalPosScratch[i0] +
            (_finalPosScratch[i1] - _finalPosScratch[i0]) * alpha;
          const umy =
            _finalPosScratch[i0 + 1] +
            (_finalPosScratch[i1 + 1] - _finalPosScratch[i0 + 1]) * alpha;
          const umz =
            _finalPosScratch[i0 + 2] +
            (_finalPosScratch[i1 + 2] - _finalPosScratch[i0 + 2]) * alpha;
          const clearMid =
            0.0016 + 0.0014 * smoothstep(0, 0.2, (p + alpha) / segments);
          if (
            projectSkin(
              umx,
              umy,
              umz,
              clearMid,
              _skinProjScratch,
              isAboveEarRoot
            )
          ) {
            let dMx = _skinProjScratch[0] - umx;
            let dMy = _skinProjScratch[1] - umy;
            let dMz = _skinProjScratch[2] - umz;
            const dMLen = Math.hypot(dMx, dMy, dMz);
            if (dMLen > 0.032) {
              const sCap = 0.032 / dMLen;
              dMx *= sCap;
              dMy *= sCap;
              dMz *= sCap;
            }
            if (p === 0) {
              const invA = Math.min(1.65, 1 / Math.max(0.35, alpha));
              _finalPosScratch[i1] += dMx * invA;
              _finalPosScratch[i1 + 1] += dMy * invA;
              _finalPosScratch[i1 + 2] += dMz * invA;
            } else {
              _finalPosScratch[i0] += dMx * 1.05;
              _finalPosScratch[i0 + 1] += dMy * 1.05;
              _finalPosScratch[i0 + 2] += dMz * 1.05;
              _finalPosScratch[i1] += dMx * 1.05;
              _finalPosScratch[i1 + 1] += dMy * 1.05;
              _finalPosScratch[i1 + 2] += dMz * 1.05;
              if (
                projectSkin(
                  _finalPosScratch[i0],
                  _finalPosScratch[i0 + 1],
                  _finalPosScratch[i0 + 2],
                  clearMid,
                  _skinProjScratch,
                  isAboveEarRoot
                )
              ) {
                _finalPosScratch[i0] = _skinProjScratch[0];
                _finalPosScratch[i0 + 1] = _skinProjScratch[1];
                _finalPosScratch[i0 + 2] = _skinProjScratch[2];
              }
            }
            if (
              projectSkin(
                _finalPosScratch[i1],
                _finalPosScratch[i1 + 1],
                _finalPosScratch[i1 + 2],
                clearMid,
                _skinProjScratch,
                isAboveEarRoot
              )
            ) {
              _finalPosScratch[i1] = _skinProjScratch[0];
              _finalPosScratch[i1 + 1] = _skinProjScratch[1];
              _finalPosScratch[i1 + 2] = _skinProjScratch[2];
            }
          }
        }
      }
    }
  }

  // Pass 2: Compute exact Bishop parallel-transport frames & shading attributes on finalized positions
  prevNx = unitInitNx;
  prevNy = unitInitNy;
  prevNz = unitInitNz;
  prevTx = 0;
  prevTy = -1;
  prevTz = 0;

  for (let p = 0; p < pointsPerStrand; p++) {
    const t = p / segments;
    const outIdx = baseOut + p * 3;

    const px = _finalPosScratch[p * 3];
    const py = _finalPosScratch[p * 3 + 1];
    const pz = _finalPosScratch[p * 3 + 2];

    computeCurvePointTangent(
      _finalPosScratch,
      0,
      pointsPerStrand,
      p,
      _tracerTanScratch,
      prevTx,
      prevTy,
      prevTz
    );
    const tx = _tracerTanScratch[0];
    const ty = _tracerTanScratch[1];
    const tz = _tracerTanScratch[2];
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
      unitInitNx,
      unitInitNy,
      unitInitNz,
      _tracerFrameScratch
    );
    const sx = _tracerFrameScratch[0];
    const sy = _tracerFrameScratch[1];
    const sz = _tracerFrameScratch[2];
    const fnx = _tracerFrameScratch[3];
    const fny = _tracerFrameScratch[4];
    const fnz = _tracerFrameScratch[5];
    prevNx = fnx;
    prevNy = fny;
    prevNz = fnz;

    let cr = rootCr;
    let cg = rootCg;
    let cb = rootCb;
    let pnx = initNormalX;
    let pny = initNormalY;
    let pnz = initNormalZ;
    const deepRootOcclusion = isInnerFillLayer ? 0.44 : 0.26 * (1 - t);
    let cavity = Math.min(1, rootCavity + deepRootOcclusion);

    if (pointColors && pointProxyNormals && pointCavities) {
      pnx = pointProxyNormals[p * 3];
      pny = pointProxyNormals[p * 3 + 1];
      pnz = pointProxyNormals[p * 3 + 2];
      cavity = Math.min(
        1,
        pointCavities[p] * (1 - t * 0.45) + deepRootOcclusion * (1 - t)
      );
      if (textureMode === 'alongStrand') {
        cr = pointColors[p * 3];
        cg = pointColors[p * 3 + 1];
        cb = pointColors[p * 3 + 2];
      }
    } else if (
      p > 1 &&
      volume.queryNearestSurface(px, py, pz, hitScratch, groupId)
    ) {
      pnx = hitScratch.pnx;
      pny = hitScratch.pny;
      pnz = hitScratch.pnz;
      cavity = Math.min(
        1,
        hitScratch.cavity * (1 - t * 0.55) + deepRootOcclusion * (1 - t)
      );
      if (textureMode === 'alongStrand') {
        cr = hitScratch.cr;
        cg = hitScratch.cg;
        cb = hitScratch.cb;
      }
    }

    cloudOut.positions[outIdx] = px;
    cloudOut.positions[outIdx + 1] = py;
    cloudOut.positions[outIdx + 2] = pz;

    cloudOut.tangents[outIdx] = tx;
    cloudOut.tangents[outIdx + 1] = ty;
    cloudOut.tangents[outIdx + 2] = tz;

    cloudOut.sideVectors[outIdx] = sx;
    cloudOut.sideVectors[outIdx + 1] = sy;
    cloudOut.sideVectors[outIdx + 2] = sz;

    cloudOut.fiberNormals[outIdx] = fnx;
    cloudOut.fiberNormals[outIdx + 1] = fny;
    cloudOut.fiberNormals[outIdx + 2] = fnz;

    cloudOut.proxyNormals[outIdx] = pnx;
    cloudOut.proxyNormals[outIdx + 1] = pny;
    cloudOut.proxyNormals[outIdx + 2] = pnz;

    cloudOut.colors[outIdx] = cr;
    cloudOut.colors[outIdx + 1] = cg;
    cloudOut.colors[outIdx + 2] = cb;

    cloudOut.pointMeta[outIdx] = strandIdRand;
    cloudOut.pointMeta[outIdx + 1] = clumpId;
    cloudOut.pointMeta[outIdx + 2] = cavity;
  }
}

/**
 * Generates Root-to-Tip Macro-Lock fibers (`Пряди -> Длина -> Детали`) with **True 2D Full-Scalp Anatomical Follicle Distribution**:
 *   1) Samples follicles uniformly across 100% of the hair-bearing cranial scalp surface (frontal, temporal, parietal,
 *      vertex/crown, occipital) and transports each follicle intrinsically inside its parent Macro-Lock's curved
 *      `(T(s), W(s), N(s))` frame—eliminating 1D hairline comb-walls, crown gaps, and inter-tuft holes (`дырки`)!
 *   2) Preserves a dedicated Lock-Core & Free-Ribbon quota (~20–26%) so every Macro-Lock has an exact physics guide
 *      and narrow free-hanging S-locks (e.g. anterior cheek tendrils) keep rich stylized fiber density.
 *   3) Applies smooth C∞ cranial-dense curve parameterization (`~1.6–2.4 cm` segments over the skull dome & ear arch)
 *      plus strict 24-bin ear-pinna contour & bare mannequin skin non-penetration.
 */
function* expandMacroLockStrandsSteps(
  locks: ExtractedMacroLock[],
  macroStrandBudget: number,
  startStrandOffset: number,
  pointsPerStrand: number,
  config: StrandTraceConfig,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  rng: () => number,
  hitScratch: NearestSurfaceQuery,
  strandWidthScales: Float32Array,
  cloudOut: {
    positions: Float32Array;
    tangents: Float32Array;
    sideVectors: Float32Array;
    fiberNormals: Float32Array;
    proxyNormals: Float32Array;
    colors: Float32Array;
    pointMeta: Float32Array;
    strandGroupIds: Uint8Array;
    strandGuideFlags: Uint8Array;
  }
): ProgressSteps<number> {
  if (locks.length === 0 || macroStrandBudget <= 0) return 0;

  const lockCount = locks.length;
  const segments = pointsPerStrand - 1;
  const rootDepthRatio = config.rootDepth ?? 0.88;
  const volumeFillRatio = config.volumeFill ?? 0.78;
  const silLock = config.silhouetteLock;
  const lockRoundness = clamp(config.lockRoundness ?? 0.64, 0, 1);
  const lockDisarray = clamp(config.lockInternalDisarray ?? 0.52, 0, 1);
  const lockRootLift = clamp(config.lockRootLift ?? 0.45, 0, 1);
  const rootShingling = clamp(config.rootShingling ?? 0.82, 0, 1);
  // Keep primary macro-lock basal cushion constant at its 0.3 baseline so adjusting `scalpUnderlayerRatio`
  // strictly controls the additive `< 2 cm` short scalp coverage layer without altering long lock silhouettes.
  const basalRatioConfig = 0.3;
  const userLengthMod = clamp(config.strandLength / 0.215, 0.45, 1.32);

  const {
    resolvedHairstyle,
    noseTip,
    foreheadHairlineY,
    chinY,
    faceUnit,
    craniumCenter,
    craniumRadii,
    earCenter,
    earRadii,
    isCustomRootPoints,
  } = volume.semantics;
  const [noseX, , noseZ] = noseTip;
  const [cranCx, cranCy, cranCz] = craniumCenter;
  const [cranRx, cranRy, cranRz] = craniumRadii;
  const [, earCy, earCz] = earCenter;
  const [, earRy, earRz] = earRadii;
  const isShortHaircut = resolvedHairstyle === 'shortMedium';
  const projectSkin = volume.projectOutsideMannequinSkin;

  // 1. Precompute per-lock C1 scalp support, sub-clump cross-sections, and free-ribbon flags
  const maxStCount = locks[0].stationCount;
  const allScalpSupport = new Float32Array(lockCount * maxStCount);
  const supportScratch = new Float32Array(maxStCount);
  const lockSupportedCount = new Int32Array(lockCount);
  const lockSubClumps: LockSubClump[][] = new Array(lockCount);
  const lockTwistDirs = new Int8Array(lockCount);

  for (let l = 0; l < lockCount; l++) {
    const lk = locks[l];
    const M = lk.stationCount;
    const maxSt = M - 1;
    const baseOff = l * maxStCount;

    let supported = 0;
    for (let s = 0; s < M; s++) {
      const sw = Math.max(0, lk.stationScalpWeights[s]);
      if (s > 0 && sw > 0) supported++;
      allScalpSupport[baseOff + s] = sw > 0 ? 1.0 : 0.0;
    }
    for (let pass = 0; pass < 3; pass++) {
      for (let s = 0; s < M; s++) {
        const sp = Math.max(0, s - 1);
        const sn = Math.min(maxSt, s + 1);
        supportScratch[s] =
          allScalpSupport[baseOff + sp] * 0.25 +
          allScalpSupport[baseOff + s] * 0.5 +
          allScalpSupport[baseOff + sn] * 0.25;
      }
      for (let s = 0; s < M; s++) {
        allScalpSupport[baseOff + s] = supportScratch[s];
      }
    }
    lockSupportedCount[l] = supported;

    const subClumpCount = 5;
    const subClumps: LockSubClump[] = [];
    const baseLockPhase = rng() * Math.PI * 2;
    lockTwistDirs[l] = rng() < 0.5 ? -1 : 1;

    for (let sc = 0; sc < subClumpCount; sc++) {
      if (sc === 0) {
        subClumps.push({
          id: ((l * 7 + 1) % 997) / 997,
          cu: 0,
          cv: 0.12 * lockRoundness,
          phase: baseLockPhase,
        });
      } else {
        const goldenAngle = sc * 2.399963 + baseLockPhase;
        const radial =
          (0.32 + 0.58 * Math.sqrt(sc / subClumpCount)) *
          (0.85 + rng() * 0.25);
        subClumps.push({
          id: ((l * 7 + sc + 1) % 997) / 997,
          cu: clamp(Math.cos(goldenAngle) * radial, -0.94, 0.94),
          cv: clamp(
            Math.sin(goldenAngle) * radial * (0.28 + 0.72 * lockRoundness) +
              0.08 * lockRoundness,
            -0.78,
            0.96
          ),
          phase: baseLockPhase + (rng() - 0.5) * 0.75,
        });
      }
    }
    lockSubClumps[l] = subClumps;
  }

  // 2. Build Stratified 2D Spherical Cranial Scalp Follicle Bed across 100% of the hair-bearing head surface
  // Normalizes away outer sculpted spike-wall triangle stacking so flat crown/parting & inter-tuft scalp receive uniform dermal follicle density!
  const { samples } = surface;
  const {
    activeSampleIndices,
    sampleGroupIds,
    inferredRootPositions,
    inferredRootNormals,
    sampleFlowDirections,
  } = volume;
  const triangleLockIds = volume.macroLocks.triangleLockIds;

  const lowerHairlineFloorY = chinY + faceUnit * 0.035;
  const domeTopY = cranCy + cranRy * 1.18;
  const domeSpanY = Math.max(0.08, domeTopY - lowerHairlineFloorY);
  const AZ_BINS = 36;
  const EL_BINS = 18;
  const SCALP_CELLS = AZ_BINS * EL_BINS;

  const scalpBedPos: number[] = [];
  const scalpBedRawW: number[] = [];
  const scalpBedCell: number[] = [];
  const scalpBedBoost: number[] = [];
  const cellSumRawW = new Float64Array(SCALP_CELLS);

  let totalGroup0Area = 0;
  let detachedGroup0Area = 0;
  for (let i = 0; i < activeSampleIndices.length; i++) {
    if (sampleGroupIds[i] !== 0) continue;
    const tIdx = activeSampleIndices[i];
    const a = samples[tIdx].area;
    totalGroup0Area += a;
    if (volume.detachedHairMask && volume.detachedHairMask[tIdx] === 1) {
      detachedGroup0Area += a;
    }
  }
  const detachedScalpAreaShare =
    totalGroup0Area > 1e-9 ? detachedGroup0Area / totalGroup0Area : 0;

  if (!isCustomRootPoints) {
    for (let i = 0; i < activeSampleIndices.length; i++) {
      if (sampleGroupIds[i] !== 0) continue;
      const tIdx = activeSampleIndices[i];
      if (volume.detachedHairMask && volume.detachedHairMask[tIdx] === 1) {
        continue;
      }
      const tri = samples[tIdx];
      if (tri.area < 1e-9 || tri.py < lowerHairlineFloorY) continue;

      const irx = inferredRootPositions[i * 3];
      const iry = inferredRootPositions[i * 3 + 1];
      const irz = inferredRootPositions[i * 3 + 2];
      if (iry < chinY + faceUnit * 0.02) continue;

      // Reject inward-facing lower cavity / underside lock walls from spawning scalp-bed follicles
      if (tri.py < earCy) {
        const cdx = tri.px - cranCx;
        const cdy = tri.py - cranCy;
        const cdz = tri.pz - cranCz;
        if (tri.pnx * cdx + tri.pny * cdy + tri.pnz * cdz < -0.01) {
          continue;
        }
      }

      // Exclude ONLY free-hanging medial anterior face/cheek tendrils below the forehead hairline (keep lateral temple & supra-auricular scalp!)
      if (
        !isShortHaircut &&
        Math.abs(irx - noseX) < cranRx * 0.64 &&
        tri.pz > noseZ - faceUnit * 0.28 &&
        iry < foreheadHairlineY - faceUnit * 0.08
      ) {
        continue;
      }

      const qCran = Math.hypot(
        (irx - cranCx) / cranRx,
        (iry - cranCy) / cranRy,
        (irz - cranCz) / cranRz
      );
      if (qCran > 1.48) continue;

      const rnx = inferredRootNormals[i * 3];
      const rny = inferredRootNormals[i * 3 + 1];
      const rnz = inferredRootNormals[i * 3 + 2];
      // Project outer sculpted mesh triangle area onto the 2D dermal tangent sheet so vertical spike walls don't hog follicles
      const cosTilt = Math.max(
        0.14,
        Math.abs(tri.nx * rnx + tri.ny * rny + tri.nz * rnz)
      );
      const rOuter = Math.max(
        0.04,
        Math.hypot(tri.px - cranCx, tri.py - cranCy, tri.pz - cranCz)
      );
      const rInner = Math.max(
        0.035,
        Math.hypot(irx - cranCx, iry - cranCy, irz - cranCz)
      );
      const sphereShrink = clamp((rInner / rOuter) * (rInner / rOuter), 0.3, 1.15);
      const rawProjArea = tri.area * cosTilt * sphereShrink;

      // Boost upper crown/parting & supra-auricular temple dome so convex crown, temples & ear arches stay lush
      let regBoost = 1.0;
      if (iry >= foreheadHairlineY - faceUnit * 0.06) {
        regBoost = 1.32;
      } else if (
        Math.abs(irx - noseX) >= cranRx * 0.46 &&
        iry >= earCy - earRy * 0.45 &&
        irz >= earCz - earRz * 1.65
      ) {
        regBoost = isShortHaircut ? 1.58 : 1.28;
      }

      const az = Math.atan2(irx - cranCx, irz - cranCz);
      const azNorm = clamp((az + Math.PI) / (Math.PI * 2), 0, 0.999999);
      const elNorm = clamp(
        (iry - lowerHairlineFloorY) / domeSpanY,
        0,
        0.999999
      );
      const azIdx = Math.floor(azNorm * AZ_BINS);
      const elIdx = Math.floor(elNorm * EL_BINS);
      const cellIdx = elIdx * AZ_BINS + azIdx;

      scalpBedPos.push(i);
      scalpBedRawW.push(rawProjArea);
      scalpBedCell.push(cellIdx);
      scalpBedBoost.push(regBoost);
      cellSumRawW[cellIdx] += rawProjArea;
    }
  }

  let occupiedCells = 0;
  let totalRawProjArea = 0;
  for (let c = 0; c < SCALP_CELLS; c++) {
    if (cellSumRawW[c] > 1e-10) {
      occupiedCells++;
      totalRawProjArea += cellSumRawW[c];
    }
  }
  const avgCellRawArea =
    occupiedCells > 0 ? totalRawProjArea / occupiedCells : 1e-4;

  const scalpBedCumArr = new Float64Array(scalpBedPos.length);
  let scalpBedTotalW = 0;
  for (let idx = 0; idx < scalpBedPos.length; idx++) {
    const c = scalpBedCell[idx];
    const elIdx = (c / AZ_BINS) | 0;
    const lat = ((elIdx + 0.5) / EL_BINS) * 1.35 - 0.35;
    const sphereBandArea = Math.max(0.28, Math.cos(clamp(lat, -1.2, 1.35)));
    const targetCellArea = avgCellRawArea * sphereBandArea;
    // 78% uniformized 2D spherical dermal cell density + 22% natural projected triangle area
    const cellNormShare =
      (scalpBedRawW[idx] / Math.max(1e-10, cellSumRawW[c])) * targetCellArea;
    const uniBlend = isShortHaircut ? 0.52 : 0.78;
    const w =
      (uniBlend * cellNormShare + (1 - uniBlend) * scalpBedRawW[idx]) *
      scalpBedBoost[idx];
    scalpBedTotalW += w;
    scalpBedCumArr[idx] = scalpBedTotalW;
  }
  const hasFullScalpBed = scalpBedPos.length > 0 && scalpBedTotalW > 1e-8;

  // 3. Split `macroStrandBudget` into Hero Lock-Core Quota (sculpted 3D tufts, guides, detached braids/brush + free ribbons) & 2D Full-Scalp Follicle Bed Quota
  const baseLongHeroShare = clamp(
    0.25 + detachedScalpAreaShare * 0.74,
    0.25,
    0.68
  );
  const heroShare = hasFullScalpBed
    ? isShortHaircut
      ? 0.52
      : baseLongHeroShare
    : 1.0;
  const heroBudget = hasFullScalpBed
    ? clamp(
        Math.round(macroStrandBudget * heroShare),
        Math.min(macroStrandBudget, lockCount),
        macroStrandBudget
      )
    : macroStrandBudget;
  const scalpBedBudget = macroStrandBudget - heroBudget;

  const heroWeights = new Float64Array(lockCount);
  let heroWeightSum = 0;
  for (let i = 0; i < lockCount; i++) {
    const lk = locks[i];
    const lenBoost = 0.78 + 0.22 * Math.min(1.45, lk.arcLength / 0.42);
    // Boost free-hanging stylized S-locks and detached tubular braid/brush locks so lower plaits & 3D brushes receive rich fiber density
    const isDetachedLock =
      detachedScalpAreaShare > 0.02 &&
      lk.stationScalpWeights[0] <= 0 &&
      lockSupportedCount[i] === 0;
    const freeRibbonBoost = isDetachedLock
      ? 3.35
      : hasFullScalpBed && lockSupportedCount[i] <= 4
        ? 2.8
        : 1.0;
    let protrusionBoost = 1.0;
    if (isShortHaircut) {
      let sumProt = 0;
      const stN = lk.stationCount;
      for (let s = 0; s < stN; s++) {
        const s3 = s * 3;
        sumProt += Math.hypot(
          lk.spinePositions[s3] - lk.stationRootPositions[s3],
          lk.spinePositions[s3 + 1] - lk.stationRootPositions[s3 + 1],
          lk.spinePositions[s3 + 2] - lk.stationRootPositions[s3 + 2]
        );
      }
      const meanProt = stN > 0 ? sumProt / stN : 0;
      protrusionBoost = 0.85 + Math.min(1.65, meanProt * 13.5);
    }
    const w =
      Math.pow(Math.max(1e-5, lk.surfaceArea), 0.7) *
      lenBoost *
      freeRibbonBoost *
      protrusionBoost;
    heroWeights[i] = w;
    heroWeightSum += w;
  }

  const heroCounts = new Int32Array(lockCount);
  const remainders = new Float64Array(lockCount);
  let assignedHero = 0;
  if (heroBudget >= lockCount) {
    // Guarantee every Macro-Lock receives at least 1 Master Guide strand for GPU physics
    heroCounts.fill(1);
    assignedHero = lockCount;
    const extraHero = heroBudget - lockCount;
    for (let i = 0; i < lockCount; i++) {
      const exact =
        (heroWeights[i] / Math.max(1e-9, heroWeightSum)) * extraHero;
      const base = Math.floor(exact);
      heroCounts[i] += base;
      remainders[i] = exact - base;
      assignedHero += base;
    }
  } else {
    for (let i = 0; i < lockCount; i++) {
      remainders[i] = heroWeights[i];
    }
  }
  while (assignedHero < heroBudget) {
    let bestIdx = 0;
    let bestRem = -1;
    for (let i = 0; i < lockCount; i++) {
      if (remainders[i] > bestRem) {
        bestRem = remainders[i];
        bestIdx = i;
      }
    }
    heroCounts[bestIdx]++;
    remainders[bestIdx] = -1;
    assignedHero++;
  }

  // 4. Build O(1) 3D Spatial Grid over Macro-Lock Dermal Root Stations to bind 2D scalp follicles accurately
  const ST_BUCKETS = 4096;
  const ST_MASK = ST_BUCKETS - 1;
  const stCellSize = 0.065;
  const hashStGrid = (ix: number, iy: number, iz: number): number =>
    (Math.imul(ix, 73856093) ^
      Math.imul(iy, 19349663) ^
      Math.imul(iz, 83492791)) &
    ST_MASK;
  const totalStations = lockCount * maxStCount;
  const stCellHead = new Int32Array(ST_BUCKETS).fill(-1);
  const stCellNext = new Int32Array(totalStations).fill(-1);

  if (scalpBedBudget > 0) {
    for (let lid = 0; lid < lockCount; lid++) {
      const lk = locks[lid];
      const rPos = lk.stationRootPositions;
      for (let s = 0; s < lk.stationCount; s++) {
        // Never index detached braid/brush or free-hanging lower stations as cranial scalp follicle targets!
        if (lk.stationScalpWeights[s] <= 0) {
          continue;
        }
        const gIdx = lid * maxStCount + s;
        const h = hashStGrid(
          Math.floor(rPos[s * 3] / stCellSize),
          Math.floor(rPos[s * 3 + 1] / stCellSize),
          Math.floor(rPos[s * 3 + 2] / stCellSize)
        );
        stCellNext[gIdx] = stCellHead[h];
        stCellHead[h] = gIdx;
      }
    }
  }

  const rawPts = new Float32Array(pointsPerStrand * 3);
  const ptColors = new Float32Array(pointsPerStrand * 3);
  const ptProxyNormals = new Float32Array(pointsPerStrand * 3);
  const ptCavities = new Float32Array(pointsPerStrand);

  let outIdx = startStrandOffset;

  // Shared curved Macro-Lock fiber emitter (supports both Lock-Core fibers & 2D Scalp-Bed Follicle-Anchored fibers)
  const emitMacroLockFiber = (
    l: number,
    sc: LockSubClump,
    isMasterGuide: boolean,
    isBasalCushion: boolean,
    sStart: number,
    sEnd: number,
    hasExactDermalRoot: boolean,
    exactRootX: number,
    exactRootY: number,
    exactRootZ: number
  ) => {
    const lk = locks[l];
    const M = lk.stationCount;
    const maxStation = M - 1;
    const supportBase = l * maxStCount;
    const lockTwistDir = lockTwistDirs[l];

    const strandIdRand = rng();
    const layerRoll = rng();

    let uBase: number;
    let vBase: number;
    let isInnerFill = false;

    const isDetachedTubularLock =
      detachedScalpAreaShare > 0.02 && lockSupportedCount[l] <= 2;
    let isCoreVolumeFiber = false;

    const diskTheta = rng() * Math.PI * 2;
    const diskRad = Math.sqrt(rng()) * (0.56 + 0.66 * lockDisarray);
    const clumpPull = 1 - 0.48 * lockDisarray;

    if (isMasterGuide) {
      uBase = 0;
      vBase = 0.14 * lockRoundness;
    } else if (isBasalCushion) {
      isInnerFill = true;
      const lateralSpread = isShortHaircut ? 1.38 : 1.15;
      uBase = (rng() - 0.5) * 2 * lateralSpread;
      vBase = -0.3 + rng() * 0.58;
      strandWidthScales[outIdx] = 0.9 + rng() * 0.14;
    } else if (
      isDetachedTubularLock &&
      volumeFillRatio > 0.04 &&
      layerRoll < 0.42 * volumeFillRatio
    ) {
      // Solid 360-deg 3D interior core fill for tubular plaits & closed lower brush tails (prevents hollow brush shells!)
      isInnerFill = true;
      isCoreVolumeFiber = true;
      const coreR = Math.sqrt(rng()) * 0.92;
      uBase = Math.cos(diskTheta) * coreR;
      vBase = Math.sin(diskTheta) * coreR;
    } else if (
      volumeFillRatio > 0.02 &&
      layerRoll < 0.28 * volumeFillRatio
    ) {
      isInnerFill = true;
      uBase = (rng() - 0.5) * 1.72;
      vBase = -(0.14 + rng() * 0.58) * volumeFillRatio;
    } else {
      uBase = clamp(
        sc.cu * clumpPull + Math.cos(diskTheta) * diskRad,
        -1.22,
        1.22
      );
      vBase = clamp(
        sc.cv * clumpPull +
          Math.sin(diskTheta) *
            diskRad *
            ((isShortHaircut ? 0.54 : 0.35) +
              (isShortHaircut ? 0.46 : 0.65) * lockRoundness),
        -0.78,
        1.16
      );
    }

    const stStartF = clamp(sStart, 0, 1) * maxStation;
    const st0 = Math.min(maxStation, Math.floor(stStartF));
    const st1 = Math.min(maxStation, st0 + 1);
    const stFrac = stStartF - st0;
    const stInv = 1 - stFrac;
    const r03 = st0 * 3;
    const r13 = st1 * 3;

    let stTx =
      lk.spineTangents[r03] * stInv + lk.spineTangents[r13] * stFrac;
    let stTy =
      lk.spineTangents[r03 + 1] * stInv + lk.spineTangents[r13 + 1] * stFrac;
    let stTz =
      lk.spineTangents[r03 + 2] * stInv + lk.spineTangents[r13 + 2] * stFrac;
    const stTl = Math.hypot(stTx, stTy, stTz) || 1;
    stTx /= stTl;
    stTy /= stTl;
    stTz /= stTl;

    let stWx = lk.widthAxes[r03] * stInv + lk.widthAxes[r13] * stFrac;
    let stWy =
      lk.widthAxes[r03 + 1] * stInv + lk.widthAxes[r13 + 1] * stFrac;
    let stWz =
      lk.widthAxes[r03 + 2] * stInv + lk.widthAxes[r13 + 2] * stFrac;
    const stWl = Math.hypot(stWx, stWy, stWz) || 1;
    stWx /= stWl;
    stWy /= stWl;
    stWz /= stWl;

    let stNx = lk.normalAxes[r03] * stInv + lk.normalAxes[r13] * stFrac;
    let stNy =
      lk.normalAxes[r03 + 1] * stInv + lk.normalAxes[r13 + 1] * stFrac;
    let stNz =
      lk.normalAxes[r03 + 2] * stInv + lk.normalAxes[r13 + 2] * stFrac;
    const stNl = Math.hypot(stNx, stNy, stNz) || 1;
    stNx /= stNl;
    stNy /= stNl;
    stNz /= stNl;

    // Gram-Schmidt orthonormalize `(stT, stW, stN)` so `exactRoot - baseC0` decomposes identically with zero p0->p1 jump!
    const wDotT = stWx * stTx + stWy * stTy + stWz * stTz;
    stWx -= wDotT * stTx;
    stWy -= wDotT * stTy;
    stWz -= wDotT * stTz;
    const stWl2 = Math.hypot(stWx, stWy, stWz) || 1;
    stWx /= stWl2;
    stWy /= stWl2;
    stWz /= stWl2;

    let orthoNx = stTy * stWz - stTz * stWy;
    let orthoNy = stTz * stWx - stTx * stWz;
    let orthoNz = stTx * stWy - stTy * stWx;
    if (orthoNx * stNx + orthoNy * stNy + orthoNz * stNz < 0) {
      orthoNx = -orthoNx;
      orthoNy = -orthoNy;
      orthoNz = -orthoNz;
    }
    stNx = orthoNx;
    stNy = orthoNy;
    stNz = orthoNz;

    const heroEmergeEnd = 0.2 + 0.18 * rootShingling;
    const cushionEmergeEnd =
      (isShortHaircut ? 0.68 : 0.52) + 0.18 * rootShingling;

    // Decompose exact 2D scalp follicle offset `(exactRoot - baseC(sStart))` in orthonormal lock frame `(T0, W0, N0)`
    let anchorT0 = 0;
    let anchorW0 = 0;
    let anchorN0 = 0;
    let effRootX = exactRootX;
    let effRootY = exactRootY;
    let effRootZ = exactRootZ;
    if (hasExactDermalRoot) {
      const oC0x =
        lk.spinePositions[r03] * stInv + lk.spinePositions[r13] * stFrac;
      const oC0y =
        lk.spinePositions[r03 + 1] * stInv +
        lk.spinePositions[r13 + 1] * stFrac;
      const oC0z =
        lk.spinePositions[r03 + 2] * stInv +
        lk.spinePositions[r13 + 2] * stFrac;

      const dR0x =
        lk.stationRootPositions[r03] * stInv +
        lk.stationRootPositions[r13] * stFrac;
      const dR0y =
        lk.stationRootPositions[r03 + 1] * stInv +
        lk.stationRootPositions[r13 + 1] * stFrac;
      const dR0z =
        lk.stationRootPositions[r03 + 2] * stInv +
        lk.stationRootPositions[r13 + 2] * stFrac;

      // Matches `uParam === 0` in the curve loop (`supportGate(uParam=0) === 1.0`) identically!
      const dBlend0 = rootDepthRatio;

      const baseC0x = oC0x * (1 - dBlend0) + dR0x * dBlend0;
      const baseC0y = oC0y * (1 - dBlend0) + dR0y * dBlend0;
      const baseC0z = oC0z * (1 - dBlend0) + dR0z * dBlend0;

      const rx = effRootX - baseC0x;
      const ry = effRootY - baseC0y;
      const rz = effRootZ - baseC0z;
      // Keep `effRoot` (`p = 0`) strictly anchored on the dermal scalp surface (never drag `p = 0` into the hollow jaw/throat cavity!);
      // clamp only the transported transverse frame offset `(anchorW0, anchorN0)` so distant follicles converge cleanly into the lock.
      anchorT0 = clamp(rx * stTx + ry * stTy + rz * stTz, -0.028, 0.028);
      anchorW0 = rx * stWx + ry * stWy + rz * stWz;
      anchorN0 = rx * stNx + ry * stNy + rz * stNz;
      const transDist = Math.hypot(anchorW0, anchorN0);
      const maxTransDist = isShortHaircut ? 0.022 : 0.038;
      if (transDist > maxTransDist) {
        const sClamp = maxTransDist / transDist;
        anchorW0 *= sClamp;
        anchorN0 *= sClamp;
      }
    }

    const rootXAtStart = hasExactDermalRoot
      ? effRootX
      : lk.stationRootPositions[r03] * stInv +
        lk.stationRootPositions[r13] * stFrac;
    const rootYAtStart = hasExactDermalRoot
      ? effRootY
      : lk.stationRootPositions[r03 + 1] * stInv +
        lk.stationRootPositions[r13 + 1] * stFrac;
    const rootZAtStart = hasExactDermalRoot
      ? effRootZ
      : lk.stationRootPositions[r03 + 2] * stInv +
        lk.stationRootPositions[r13 + 2] * stFrac;
    const isAboveEarRoot = rootYAtStart >= earCy - earRy * 0.16;
    const isLateralTempleFiber =
      detachedScalpAreaShare > 0.02 &&
      Math.abs(rootXAtStart - noseX) >= cranRx * 0.52 &&
      rootYAtStart <= foreheadHairlineY + faceUnit * 0.04 &&
      rootZAtStart >= earCz - earRz * 0.35;

    const spanArc = Math.max(0.04, (sEnd - sStart) * lk.arcLength);
    // Smooth C∞ cranial-dense curve parameterization: concentrates ~2x finer segments over convex skull dome & ear arch!
    const warpStrength = clamp((spanArc - 0.28) / 0.85, 0, 0.48);

    const arcLiftScale = clamp(spanArc / 0.34, 0.36, 1.15);
    const wanderCycles = clamp(spanArc / 0.42, 0.7, 2.35) * Math.PI * 2;
    const wFreq = wanderCycles * (0.75 + rng() * 0.85);
    const wPhaseU = rng() * Math.PI * 2;
    const wPhaseV = rng() * Math.PI * 2;
    const strandTwistTotal =
      lockTwistDir *
      (isBasalCushion ? 0.16 : 0.28 + 0.54 * lockRoundness) *
      (0.65 + rng() * 0.65) *
      clamp(spanArc / 0.55, 0.35, 1.35);

    const flyU = (rng() - 0.5) * 2;
    const flyV = (rng() - 0.2) * 1.8;
    const effectiveClumping = config.clumping * (1 - 0.52 * lockDisarray);

    for (let p = 0; p < pointsPerStrand; p++) {
      const t = p / segments;
      const uParam = t * (1 - warpStrength + warpStrength * t);
      const sRaw = sStart + (sEnd - sStart) * uParam;
      const sClamped = clamp(sRaw, 0, 1);
      const sFloat = sClamped * maxStation;
      const idx0 = Math.min(maxStation, Math.floor(sFloat));
      const idx1 = Math.min(maxStation, idx0 + 1);
      const frac = sFloat - idx0;
      const inv = 1 - frac;

      const i03 = idx0 * 3;
      const i13 = idx1 * 3;

      let outerCx =
        lk.spinePositions[i03] * inv + lk.spinePositions[i13] * frac;
      let outerCy =
        lk.spinePositions[i03 + 1] * inv + lk.spinePositions[i13 + 1] * frac;
      let outerCz =
        lk.spinePositions[i03 + 2] * inv + lk.spinePositions[i13 + 2] * frac;

      let dermRx =
        lk.stationRootPositions[i03] * inv +
        lk.stationRootPositions[i13] * frac;
      let dermRy =
        lk.stationRootPositions[i03 + 1] * inv +
        lk.stationRootPositions[i13 + 1] * frac;
      let dermRz =
        lk.stationRootPositions[i03 + 2] * inv +
        lk.stationRootPositions[i13 + 2] * frac;

      if (sRaw > 1) {
        const extraLen = (sRaw - 1) * lk.arcLength;
        const tEndIdx = maxStation * 3;
        outerCx += lk.spineTangents[tEndIdx] * extraLen;
        outerCy += lk.spineTangents[tEndIdx + 1] * extraLen;
        outerCz += lk.spineTangents[tEndIdx + 2] * extraLen;
        dermRx += lk.spineTangents[tEndIdx] * extraLen;
        dermRy += lk.spineTangents[tEndIdx + 1] * extraLen;
        dermRz += lk.spineTangents[tEndIdx + 2] * extraLen;
      }

      const localSupport =
        allScalpSupport[supportBase + idx0] * inv +
        allScalpSupport[supportBase + idx1] * frac;

      let dermBlend: number;
      if (isBasalCushion) {
        const cushionFloor =
          (isShortHaircut ? 0.34 : 0.16) *
          localSupport *
          (1 - smoothstep(0.55, 0.95, uParam));
        const cushionCurve = Math.max(
          cushionFloor,
          1 - smoothstep(0.04, cushionEmergeEnd, uParam)
        );
        const supportGate = Math.max(
          localSupport,
          1 - smoothstep(0.0, 0.18, uParam)
        );
        dermBlend = cushionCurve * rootDepthRatio * supportGate;
      } else {
        const heroCurve = 1 - smoothstep(0.0, heroEmergeEnd, uParam);
        const supportGate = Math.max(
          localSupport,
          hasExactDermalRoot
            ? 1 - smoothstep(0.0, 0.18, uParam)
            : 1 - smoothstep(0.0, 0.2, sClamped)
        );
        dermBlend = heroCurve * rootDepthRatio * supportGate;
      }

      const isTubularDetachedStation =
        detachedScalpAreaShare > 0.02 && localSupport < 0.25;
      if (isTubularDetachedStation && (isCoreVolumeFiber || (volumeFillRatio > 0.05 && layerRoll < 0.36 * volumeFillRatio))) {
        // Pull core fibers toward the 3D medial centerline `(dermR)` of the braid & closed brush tail so the interior is solid 3D!
        const coreCenterPull =
          (0.38 + 0.5 * (1 - Math.min(1, Math.hypot(uBase, vBase)))) *
          volumeFillRatio;
        dermBlend = Math.max(dermBlend, coreCenterPull);
      }

      const cx = outerCx * (1 - dermBlend) + dermRx * dermBlend;
      const cy = outerCy * (1 - dermBlend) + dermRy * dermBlend;
      const cz = outerCz * (1 - dermBlend) + dermRz * dermBlend;

      const txS = lk.spineTangents[i03] * inv + lk.spineTangents[i13] * frac;
      const tyS =
        lk.spineTangents[i03 + 1] * inv + lk.spineTangents[i13 + 1] * frac;
      const tzS =
        lk.spineTangents[i03 + 2] * inv + lk.spineTangents[i13 + 2] * frac;

      const wx = lk.widthAxes[i03] * inv + lk.widthAxes[i13] * frac;
      const wy = lk.widthAxes[i03 + 1] * inv + lk.widthAxes[i13 + 1] * frac;
      const wz = lk.widthAxes[i03 + 2] * inv + lk.widthAxes[i13 + 2] * frac;

      const nx = lk.normalAxes[i03] * inv + lk.normalAxes[i13] * frac;
      const ny = lk.normalAxes[i03 + 1] * inv + lk.normalAxes[i13 + 1] * frac;
      const nz = lk.normalAxes[i03 + 2] * inv + lk.normalAxes[i13 + 2] * frac;

      const hw = Math.max(
        isShortHaircut && isBasalCushion ? 0.011 : 0.0085,
        lk.halfWidths[idx0] * inv + lk.halfWidths[idx1] * frac
      );
      const rawHt =
        lk.halfThicknesses[idx0] * inv + lk.halfThicknesses[idx1] * frac;
      // Distribute physical fibers across and inside the full 3D lock cross-section (`effHtOut` + `effHtIn`)
      // so thin physical fibers (0.08-0.10 mm) and tubular braids/brush tails preserve the full 3D volume!
      let effHtOut: number;
      let effHtIn: number;
      const localMedialDepth = Math.hypot(
        outerCx - dermRx,
        outerCy - dermRy,
        outerCz - dermRz
      );
      if (isShortHaircut) {
        effHtOut = Math.max(
          0.0032,
          rawHt *
            (0.72 + 0.28 * (1 - silLock)) *
            (0.55 + 0.45 * lockRoundness),
          hw * (0.2 + 0.26 * lockRoundness)
        );
        effHtIn = Math.max(
          rawHt * 0.96,
          Math.min(0.024, localMedialDepth * 0.64)
        );
      } else {
        effHtOut = Math.max(rawHt, hw * (0.15 + 0.65 * lockRoundness));
        effHtIn = isTubularDetachedStation
          ? Math.max(effHtOut * 0.86, Math.min(0.046, localMedialDepth * 1.02))
          : effHtOut * (localSupport > 0.2 ? 0.68 : 0.34);
      }

      const rawClumpAlpha = isBasalCushion
        ? smoothstep(0.32, 0.96, uParam) * (0.45 + 0.45 * effectiveClumping)
        : smoothstep(0.16, 0.88, uParam) *
          effectiveClumping *
          (isInnerFill ? 0.42 : 0.76);
      const clumpAlpha = isTubularDetachedStation
        ? rawClumpAlpha * 0.46
        : rawClumpAlpha;
      const uClump = uBase * (1 - clumpAlpha) + sc.cu * clumpAlpha;
      const vClump = vBase * (1 - clumpAlpha) + sc.cv * clumpAlpha;

      const twAngle = uParam * strandTwistTotal;
      const cosTw = Math.cos(twAngle);
      const sinTw = Math.sin(twAngle);
      const uTw = uClump * cosTw - vClump * sinTw;
      const vTw = uClump * sinTw + vClump * cosTw;

      const wanderScale = isBasalCushion ? 0.45 : 1.0;
      const wanderEnv =
        smoothstep(0.05, 0.45, uParam) * (0.65 + 0.35 * uParam) * wanderScale;
      const uWander =
        Math.sin(uParam * wFreq + wPhaseU) * 0.38 * lockDisarray * wanderEnv;
      const vWander =
        Math.cos(uParam * wFreq * 0.86 + wPhaseV) *
        0.42 *
        lockDisarray *
        wanderEnv;

      const uCur = uTw + uWander;
      const vCur = vTw + vWander;

      const crownOverlapBoost = isShortHaircut
        ? 1 + 0.08 * (1 - silLock) * (1 - smoothstep(0.0, 0.42, sClamped))
        : 1 +
          (isBasalCushion ? 0.28 : 0.2) *
            (1 - smoothstep(0.0, 0.42, sClamped));
      const pinchStrength =
        (0.32 + 0.56 * silLock) * (1 - 0.38 * lockDisarray);
      const tipPinch = isTubularDetachedStation
        ? 1 -
          (0.22 * Math.pow(sClamped, 2.6) +
            0.22 * smoothstep(0.9, 1.0, sClamped)) *
            pinchStrength
        : 1 - 0.54 * Math.pow(sClamped, 2.4) * pinchStrength;
      const envelopeScale =
        (isShortHaircut ? 1.08 - 0.1 * silLock : 1.16 - 0.2 * silLock) *
        crownOverlapBoost *
        tipPinch;

      const activeHt = vCur >= 0 ? effHtOut : effHtIn;

      const liftProfile =
        Math.sin(Math.pow(uParam, 0.58) * Math.PI * 0.94) * 0.0145 +
        smoothstep(0.02, 0.26, uParam) * (1 - uParam * 0.55) * 0.0075;
      const layerLiftWeight = isBasalCushion
        ? 0.14
        : isInnerFill
          ? 0.24
          : clamp(0.58 + 0.42 * vCur, 0.18, 1.32);
      const shortLiftDamp = isShortHaircut
        ? 0.46 * (1.15 - 0.72 * silLock)
        : 1.12 - 0.32 * silLock;
      const outwardLift =
        lockRootLift *
        arcLiftScale *
        liftProfile *
        layerLiftWeight *
        shortLiftDamp *
        (isTubularDetachedStation ? 0.35 : 1.0);

      const normalEmergeScale = isCoreVolumeFiber
        ? 1 - 0.25 * dermBlend
        : 1 - 0.72 * dermBlend;
      const lateralOffset =
        uCur * hw * envelopeScale * (1 - 0.16 * dermBlend);
      const dermalSeatLift =
        p > 0 && !isTubularDetachedStation
          ? 0.0022 * dermBlend * smoothstep(0, 0.1, uParam)
          : 0;
      const normalOffset =
        (vCur * activeHt * envelopeScale + outwardLift) * normalEmergeScale +
        dermalSeatLift;

      let px: number;
      let py: number;
      let pz: number;

      if (hasExactDermalRoot) {
        if (p === 0) {
          px = effRootX;
          py = effRootY;
          pz = effRootZ;
        } else {
          // Parallel-transport exact 2D scalp follicle offset smoothly over the curved skull/ear into the Macro-Lock!
          const anchorTDecay = 1 - smoothstep(0.0, 0.22, uParam);
          const anchorTransDecay =
            1 - smoothstep(0.03, isShortHaircut ? 0.28 : 0.44, uParam);
          const clumpGather = smoothstep(
            0.0,
            isShortHaircut ? 0.24 : 0.26,
            uParam
          );
          const totT = anchorT0 * anchorTDecay;
          const totW =
            anchorW0 * anchorTransDecay + lateralOffset * clumpGather;
          const totN =
            anchorN0 * anchorTransDecay + normalOffset * clumpGather;
          px = cx + txS * totT + wx * totW + nx * totN;
          py = cy + tyS * totT + wy * totW + ny * totN;
          pz = cz + tzS * totT + wz * totW + nz * totN;
        }
      } else {
        px = cx + wx * lateralOffset + nx * normalOffset;
        py = cy + wy * lateralOffset + ny * normalOffset;
        pz = cz + wz * lateralOffset + nz * normalOffset;
      }

      // Keep cranial fibers above the recessed mannequin hair under-cap (`dermR - pn * 0.006`) so zero strands dip inside the grey skull cap
      if (p > 0 && localSupport > 0.3 && py >= chinY + faceUnit * 0.08) {
        const relDermN =
          (px - dermRx) * nx + (py - dermRy) * ny + (pz - dermRz) * nz;
        const minCapClear = -0.0014 + 0.0034 * smoothstep(0, 0.14, uParam);
        if (relDermN < minCapClear) {
          const lift = minCapClear - relDermN;
          px += nx * lift;
          py += ny * lift;
          pz += nz * lift;
        }
      }

      let inRigidCuff = false;
      if (volume.cuffAnchors && volume.cuffAnchors.length > 0) {
        for (let ci = 0; ci < volume.cuffAnchors.length; ci++) {
          const cuff = volume.cuffAnchors[ci];
          if (py < cuff.minY - 0.002 || py > cuff.maxY + 0.002) continue;
          const rcx = px - cuff.center[0];
          const rcy = py - cuff.center[1];
          const rcz = pz - cuff.center[2];
          const axProj =
            rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
          let radX = rcx - axProj * cuff.axis[0];
          let radY = rcy - axProj * cuff.axis[1];
          let radZ = rcz - axProj * cuff.axis[2];
          const radDist = Math.hypot(radX, radY, radZ);
          if (radDist <= cuff.outerRadius * 1.35 + 0.008) {
            inRigidCuff = true;
            const maxCuffFiberR = Math.max(0.0028, cuff.innerRadius * 0.84);
            if (radDist > maxCuffFiberR) {
              const sClamp = maxCuffFiberR / radDist;
              radX *= sClamp;
              radY *= sClamp;
              radZ *= sClamp;
              px = cuff.center[0] + axProj * cuff.axis[0] + radX;
              py = cuff.center[1] + axProj * cuff.axis[1] + radY;
              pz = cuff.center[2] + axProj * cuff.axis[2] + radZ;
            }
            break;
          }
        }
      }

      if (
        !inRigidCuff &&
        !isInnerFill &&
        config.tipFlyaways > 0.005 &&
        uParam > 0.52
      ) {
        const flyEnv = smoothstep(0.52, 1.0, uParam);
        const templeFlyDamp = isLateralTempleFiber ? 0.25 : 1.0;
        const flyAmp =
          config.tipFlyaways *
          0.021 *
          templeFlyDamp *
          flyEnv *
          flyEnv *
          (strandIdRand > 0.8 ? 1.7 : 0.45);
        px += (wx * flyU + nx * flyV) * flyAmp;
        py += (wy * flyU + ny * flyV - 0.16) * flyAmp;
        pz += (wz * flyU + nz * flyV) * flyAmp;
      }

      // Strict 3D Bare Mannequin Skin & 24-Bin Exposed Ear Pinna Contour Non-Penetration
      if (projectSkin) {
        const skinClear = 0.0006 + 0.0022 * smoothstep(0, 0.14, uParam);
        if (
          projectSkin(
            px,
            py,
            pz,
            skinClear,
            _skinProjScratch,
            isAboveEarRoot
          )
        ) {
          px = _skinProjScratch[0];
          py = _skinProjScratch[1];
          pz = _skinProjScratch[2];
        }
      }

      rawPts[p * 3] = px;
      rawPts[p * 3 + 1] = py;
      rawPts[p * 3 + 2] = pz;

      const cushionShade = isBasalCushion ? 0.9 + 0.1 * uParam : 1.0;
      ptColors[p * 3] =
        (lk.spineColors[i03] * inv + lk.spineColors[i13] * frac) *
        cushionShade;
      ptColors[p * 3 + 1] =
        (lk.spineColors[i03 + 1] * inv + lk.spineColors[i13 + 1] * frac) *
        cushionShade;
      ptColors[p * 3 + 2] =
        (lk.spineColors[i03 + 2] * inv + lk.spineColors[i13 + 2] * frac) *
        cushionShade;

      const radialTiltU = clamp(uCur, -1.1, 1.1) * 0.36 * lockRoundness;
      const radialTiltV = clamp(vCur, -0.5, 1.0) * 0.22 * lockRoundness;
      let pnx =
        lk.spineProxyNormals[i03] * inv +
        lk.spineProxyNormals[i13] * frac +
        wx * radialTiltU +
        nx * radialTiltV;
      let pny =
        lk.spineProxyNormals[i03 + 1] * inv +
        lk.spineProxyNormals[i13 + 1] * frac +
        wy * radialTiltU +
        ny * radialTiltV;
      let pnz =
        lk.spineProxyNormals[i03 + 2] * inv +
        lk.spineProxyNormals[i13 + 2] * frac +
        wz * radialTiltU +
        nz * radialTiltV;
      const pnLen = Math.hypot(pnx, pny, pnz) || 1;
      pnx /= pnLen;
      pny /= pnLen;
      pnz /= pnLen;

      ptProxyNormals[p * 3] = pnx;
      ptProxyNormals[p * 3 + 1] = pny;
      ptProxyNormals[p * 3 + 2] = pnz;

      const depthSelfAO =
        clamp(-vCur * 0.22 * lockRoundness, 0, 0.24) +
        (isBasalCushion ? 0.14 * (1 - uParam) : 0);
      ptCavities[p] = Math.min(
        1,
        lk.spineCavities[idx0] * inv +
          lk.spineCavities[idx1] * frac +
          depthSelfAO
      );
    }

    const radialFanAngle = isBasalCushion
      ? Math.atan2(uBase * 0.25, 1.0) * 0.35
      : Math.atan2(uBase, Math.max(0.28, vBase + 0.72)) *
        0.68 *
        lockRoundness;
    const rollJitter =
      (rng() - 0.5) *
      (isBasalCushion ? 0.45 : 1.45) *
      (0.2 + 0.8 * lockDisarray);
    const initRoll = radialFanAngle + rollJitter;
    const cosR = Math.cos(initRoll);
    const sinR = Math.sin(initRoll);
    let initNx = stNx * cosR + stWx * sinR;
    let initNy = stNy * cosR + stWy * sinR;
    let initNz = stNz * cosR + stWz * sinR;
    const initNl = Math.hypot(initNx, initNy, initNz) || 1;
    initNx /= initNl;
    initNy /= initNl;
    initNz /= initNl;

    const effectiveCurl =
      config.curlAmount *
      (1 - silLock * 0.42) *
      (isBasalCushion ? 0.52 : 1.0) *
      (isLateralTempleFiber ? 0.38 : 1.0);

    finalizeStrandGeometryAndAttributes(
      outIdx,
      0,
      isMasterGuide,
      strandIdRand,
      sc.id,
      sc.phase + (rng() - 0.5) * (0.45 + 0.75 * lockDisarray),
      effectiveCurl,
      config.curlFrequency * Math.max(0.8, spanArc / 0.35),
      isInnerFill,
      isAboveEarRoot,
      pointsPerStrand,
      rawPts,
      initNx,
      initNy,
      initNz,
      ptColors,
      ptProxyNormals,
      ptCavities,
      ptColors[0],
      ptColors[1],
      ptColors[2],
      ptCavities[0],
      config.textureMode,
      volume,
      hitScratch,
      cloudOut
    );

    outIdx++;
  };

  // Pass A: Emit Lock-Core Master Guides & Free-Ribbon Hero Quota (`heroBudget`)
  for (let l = 0; l < lockCount; l++) {
    const budget = heroCounts[l];
    if (budget <= 0) continue;

    const lk = locks[l];
    const subClumps = lockSubClumps[l];
    const subClumpCount = subClumps.length;
    const supported = lockSupportedCount[l];
    const lockBasalRatio =
      !hasFullScalpBed &&
      supported >= 2 &&
      lk.spinePositions[1] >= chinY + faceUnit * 0.08
        ? basalRatioConfig
        : 0;

    for (let f = 0; f < budget; f++) {
      // Checkpoint between fibers for time-sliced callers (see incremental.ts)
      yield (outIdx - startStrandOffset) / macroStrandBudget;
      const isMasterGuide = f === 0;
      const sc = subClumps[f % subClumpCount];
      const isBasalCushion =
        !isMasterGuide && lockBasalRatio > 0.01 && rng() < lockBasalRatio;

      let sStart = 0;
      if (
        !isMasterGuide &&
        supported >= 2 &&
        rng() < (isShortHaircut ? 0.52 : 0.35)
      ) {
        sStart = rng() * (isShortHaircut ? 0.42 : 0.24);
      }

      let sEnd: number;
      if (isMasterGuide) {
        sEnd = 1.0 * userLengthMod;
      } else if (rng() < 0.3) {
        sEnd =
          (1.0 - (0.06 + rng() * (0.16 + 0.26 * lockDisarray))) *
          userLengthMod;
      } else {
        sEnd =
          (1.03 - Math.pow(rng(), 1.5) * (0.06 + 0.2 * lockDisarray)) *
          userLengthMod;
      }
      const isTempleOriginLock =
        detachedScalpAreaShare > 0.02 &&
        Math.abs(lk.stationRootPositions[0] - noseX) >= cranRx * 0.52 &&
        lk.stationRootPositions[1] <= foreheadHairlineY + faceUnit * 0.04 &&
        lk.stationRootPositions[2] >= earCz - earRz * 0.35;
      const maxSEnd = isTempleOriginLock
        ? Math.min(1.0, userLengthMod)
        : 1.05 * userLengthMod;
      sEnd = clamp(sEnd, Math.min(0.95, sStart + 0.28), maxSEnd);

      emitMacroLockFiber(
        l,
        sc,
        isMasterGuide,
        isBasalCushion,
        sStart,
        sEnd,
        false,
        0,
        0,
        0
      );
    }
  }

  // Pass B: Emit True 2D Stratified Full-Scalp Follicle Bed (`scalpBedBudget`)
  // Every square centimeter of the cranial scalp grows real dermal follicles transported inside local Macro-Locks!
  if (scalpBedBudget > 0 && hasFullScalpBed) {
    const maxStartStationRatio = isShortHaircut ? 0.64 : 0.48;
    // Seat dermal follicles directly in the scalp dermis when rootDepth is enabled, while respecting explicit low rootDepth
    const dermalSeatRatio =
      rootDepthRatio >= 0.45
        ? clamp(0.955 + 0.045 * rootDepthRatio, 0, 1)
        : rootDepthRatio * 2.1;

    for (let k = 0; k < scalpBedBudget; k++) {
      yield (outIdx - startStrandOffset) / macroStrandBudget;
      const targetW = ((k + rng()) / scalpBedBudget) * scalpBedTotalW;
      const bedIdx = pickByCumulativeWeight(scalpBedCumArr, targetW);
      const activePos = scalpBedPos[bedIdx];
      const triIdx = activeSampleIndices[activePos];
      const tri = samples[triIdx];

      let u = rng();
      let v = rng();
      if (u + v > 1) {
        u = 1 - u;
        v = 1 - v;
      }
      const w = 1 - u - v;

      const surfX = tri.ax * w + tri.bx * u + tri.cx * v;
      const surfY = tri.ay * w + tri.by * u + tri.cy * v;
      const surfZ = tri.az * w + tri.bz * u + tri.cz * v;

      const irx = inferredRootPositions[activePos * 3];
      const iry = inferredRootPositions[activePos * 3 + 1];
      const irz = inferredRootPositions[activePos * 3 + 2];
      const rnx = inferredRootNormals[activePos * 3];
      const rny = inferredRootNormals[activePos * 3 + 1];
      const rnz = inferredRootNormals[activePos * 3 + 2];

      // Project barycentric offset onto the 2D dermal scalp tangent sheet so vertical spike walls don't lift follicles off the skull!
      const dsx = surfX - tri.px;
      const dsy = surfY - tri.py;
      const dsz = surfZ - tri.pz;
      const dsDotN = dsx * rnx + dsy * rny + dsz * rnz;
      const rOuter = Math.max(
        0.04,
        Math.hypot(tri.px - cranCx, tri.py - cranCy, tri.pz - cranCz)
      );
      const rInner = Math.max(
        0.035,
        Math.hypot(irx - cranCx, iry - cranCy, irz - cranCz)
      );
      const tangScale = clamp(rInner / rOuter, 0.55, 1.0) * 0.96;

      const fullRx = irx + (dsx - dsDotN * rnx) * tangScale;
      const fullRy = iry + (dsy - dsDotN * rny) * tangScale;
      const fullRz = irz + (dsz - dsDotN * rnz) * tangScale;

      let rootX = surfX + (fullRx - surfX) * dermalSeatRatio;
      let rootY = surfY + (fullRy - surfY) * dermalSeatRatio;
      let rootZ = surfZ + (fullRz - surfZ) * dermalSeatRatio;

      const isAboveEar = rootY >= earCy - earRy * 0.16;
      if (
        projectSkin &&
        projectSkin(rootX, rootY, rootZ, 0.0005, _skinProjScratch, isAboveEar)
      ) {
        rootX = _skinProjScratch[0];
        rootY = _skinProjScratch[1];
        rootZ = _skinProjScratch[2];
      }

      const fx = sampleFlowDirections[activePos * 3];
      const fy = sampleFlowDirections[activePos * 3 + 1];
      const fz = sampleFlowDirections[activePos * 3 + 2];

      // Bind dermal follicle to best co-directional Macro-Lock dermal root station
      const gx = Math.floor(rootX / stCellSize);
      const gy = Math.floor(rootY / stCellSize);
      const gz = Math.floor(rootZ / stCellSize);

      let bestLid = -1;
      let bestSt = 0;
      let bestCost = Infinity;

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            let gIdx = stCellHead[hashStGrid(gx + dx, gy + dy, gz + dz)];
            while (gIdx !== -1) {
              const lid = (gIdx / maxStCount) | 0;
              const st = gIdx - lid * maxStCount;
              const lk = locks[lid];
              const maxSt = lk.stationCount - 1;
              const sNorm = st / maxSt;

              if (sNorm <= maxStartStationRatio + 0.12) {
                const st3 = st * 3;
                const dxR = rootX - lk.stationRootPositions[st3];
                const dyR = rootY - lk.stationRootPositions[st3 + 1];
                const dzR = rootZ - lk.stationRootPositions[st3 + 2];
                const dRoot2 = dxR * dxR + dyR * dyR + dzR * dzR;

                if (dRoot2 <= 0.072 * 0.072) {
                  const fDot =
                    fx * lk.spineTangents[st3] +
                    fy * lk.spineTangents[st3 + 1] +
                    fz * lk.spineTangents[st3 + 2];
                  if (
                    fDot > 0.05 &&
                    !(
                      detachedScalpAreaShare > 0 &&
                      volume.isEmptyExteriorAirBetween &&
                      volume.isEmptyExteriorAirBetween(
                        rootX,
                        rootY,
                        rootZ,
                        lk.spinePositions[st3],
                        lk.spinePositions[st3 + 1],
                        lk.spinePositions[st3 + 2]
                      )
                    )
                  ) {
                    const dxS = surfX - lk.spinePositions[st3];
                    const dyS = surfY - lk.spinePositions[st3 + 1];
                    const dzS = surfZ - lk.spinePositions[st3 + 2];
                    const dSurf2 = dxS * dxS + dyS * dyS + dzS * dzS;
                    const dMix2 = dRoot2 * 0.75 + dSurf2 * 0.25;
                    const flowFactor = 1.65 - 0.65 * fDot;
                    const stationPenalty =
                      1.0 + (isShortHaircut ? 0.85 : 0.45) * sNorm * sNorm;
                    const cost =
                      (dMix2 + 0.00005) * flowFactor * stationPenalty;
                    if (cost < bestCost) {
                      bestCost = cost;
                      bestLid = lid;
                      bestSt = st;
                    }
                  }
                }
              }
              gIdx = stCellNext[gIdx];
            }
          }
        }
      }

      // Global all-locks cranial station fallback (only scalp-supported cranial stations with NO open-air gap!)
      if (bestLid < 0) {
        const hintLid = triangleLockIds[triIdx];
        for (let lid = 0; lid < lockCount; lid++) {
          const lk = locks[lid];
          const maxSt = lk.stationCount - 1;
          const capSt = Math.max(
            1,
            Math.round(maxSt * (maxStartStationRatio + 0.14))
          );
          const hintBonus = lid === hintLid ? 0.72 : 1.0;
          for (let st = 0; st <= capSt; st += 2) {
            const st3 = st * 3;
            if (lk.stationScalpWeights[st] <= 0) {
              continue;
            }
            if (
              detachedScalpAreaShare > 0 &&
              volume.isEmptyExteriorAirBetween &&
              volume.isEmptyExteriorAirBetween(
                rootX,
                rootY,
                rootZ,
                lk.spinePositions[st3],
                lk.spinePositions[st3 + 1],
                lk.spinePositions[st3 + 2]
              )
            ) {
              continue;
            }
            const dxR = rootX - lk.stationRootPositions[st3];
            const dyR = rootY - lk.stationRootPositions[st3 + 1];
            const dzR = rootZ - lk.stationRootPositions[st3 + 2];
            const dRoot2 = dxR * dxR + dyR * dyR + dzR * dzR;
            const fDot =
              fx * lk.spineTangents[st3] +
              fy * lk.spineTangents[st3 + 1] +
              fz * lk.spineTangents[st3 + 2];
            const flowPen = fDot > 0 ? 1.5 - 0.5 * fDot : 2.6 - fDot;
            const cost = (dRoot2 + 0.0001) * flowPen * hintBonus;
            if (cost < bestCost) {
              bestCost = cost;
              bestLid = lid;
              bestSt = st;
            }
          }
        }
        if (bestLid < 0) {
          let nearD2 = Infinity;
          for (let lid = 0; lid < lockCount; lid++) {
            const lk = locks[lid];
            if (lk.stationScalpWeights[0] <= 0) continue;
            if (
              detachedScalpAreaShare > 0 &&
              volume.isEmptyExteriorAirBetween &&
              volume.isEmptyExteriorAirBetween(
                rootX,
                rootY,
                rootZ,
                lk.spinePositions[0],
                lk.spinePositions[1],
                lk.spinePositions[2]
              )
            ) {
              continue;
            }
            const dx0 = rootX - lk.stationRootPositions[0];
            const dy0 = rootY - lk.stationRootPositions[1];
            const dz0 = rootZ - lk.stationRootPositions[2];
            const d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
            if (d2 < nearD2) {
              nearD2 = d2;
              bestLid = lid;
              bestSt = 0;
            }
          }
          if (bestLid < 0) continue;
        }
      }

      const lk = locks[bestLid];
      const maxSt = lk.stationCount - 1;
      const st3 = bestSt * 3;
      const tangProj =
        (rootX - lk.stationRootPositions[st3]) * lk.spineTangents[st3] +
        (rootY - lk.stationRootPositions[st3 + 1]) *
          lk.spineTangents[st3 + 1] +
        (rootZ - lk.stationRootPositions[st3 + 2]) *
          lk.spineTangents[st3 + 2];
      const sStart = clamp(
        bestSt / maxSt + tangProj / Math.max(0.04, lk.arcLength),
        0,
        maxStartStationRatio
      );

      const isBasalCushion =
        basalRatioConfig > 0.01 && rng() < basalRatioConfig * 1.15;
      let sEnd: number;
      if (isBasalCushion) {
        sEnd =
          (isShortHaircut
            ? 0.98 - rng() * 0.18
            : 0.94 - rng() * 0.22) * userLengthMod;
      } else {
        sEnd =
          (1.03 - Math.pow(rng(), 1.55) * (0.06 + 0.2 * lockDisarray)) *
          userLengthMod;
      }
      const isTempleFollicle =
        detachedScalpAreaShare > 0.02 &&
        Math.abs(rootX - noseX) >= cranRx * 0.52 &&
        rootY <= foreheadHairlineY + faceUnit * 0.04 &&
        rootZ >= earCz - earRz * 0.35;
      const maxFollicleSEnd = isTempleFollicle
        ? Math.min(1.0, userLengthMod)
        : 1.05 * userLengthMod;
      sEnd = clamp(sEnd, Math.min(0.96, sStart + 0.3), maxFollicleSEnd);

      const subClumps = lockSubClumps[bestLid];
      const sc = subClumps[k % subClumps.length];

      emitMacroLockFiber(
        bestLid,
        sc,
        false,
        isBasalCushion,
        sStart,
        sEnd,
        true,
        rootX,
        rootY,
        rootZ
      );
    }
  }

  return outIdx - startStrandOffset;
}

/**
 * Traces a single zone-isolated volumetric streamline for Classic `flowField` mode
 * and for anatomical Mustache (`groupId = 1`), Beard (`groupId = 2`), Stubble (`3`), & Eyebrows (`4`).
 * Zero 2D Z-projection onto face — strands stay strictly inside their true 3D sculpted volume!
 */
function traceVolumetricGuidePath(
  groupId: number,
  surfStartX: number,
  surfStartY: number,
  surfStartZ: number,
  startX: number,
  startY: number,
  startZ: number,
  emergeNx: number,
  emergeNy: number,
  emergeNz: number,
  initFlowX: number,
  initFlowY: number,
  initFlowZ: number,
  rootRecessDepth: number,
  targetLayerOffset: number,
  pointsPerStrand: number,
  outerArcLength: number,
  silhouetteLock: number,
  texFlowWeight: number,
  minBoundY: number,
  volume: SegmentedHairVolume,
  hitScratch: NearestSurfaceQuery,
  outPts: Float32Array,
  isDetachedStart = false,
  hasAnyDetachedHair = false
): void {
  const {
    noseTip,
    faceUnit,
    mustacheMinY,
    chinY,
    earCenter,
    earRadii,
    craniumCenter,
    resolvedHairstyle,
  } = volume.semantics;
  const noseX = noseTip[0];
  const cranCz = craniumCenter[2];
  const isShortHaircut = resolvedHairstyle === 'shortMedium';
  const projectSkin =
    groupId === 0 ? volume.projectOutsideMannequinSkin : undefined;
  const hasDetachedDomain =
    hasAnyDetachedHair ||
    Boolean(volume.cuffAnchors && volume.cuffAnchors.length > 0) ||
    isDetachedStart;

  const segments = pointsPerStrand - 1;

  // Short skin-flush follicles (stubble = 3, eyebrows = 4): trace clean anatomical bristle arc directly!
  if (groupId === 3 || groupId === 4) {
    let px = startX;
    let py = startY;
    let pz = startZ;
    outPts[0] = px;
    outPts[1] = py;
    outPts[2] = pz;

    const stepLen = (outerArcLength + rootRecessDepth * 0.65) / segments;
    let bx = emergeNx * 0.58 + initFlowX * 0.42;
    let by = emergeNy * 0.58 + initFlowY * 0.42;
    let bz = emergeNz * 0.58 + initFlowZ * 0.42;
    const bl = Math.hypot(bx, by, bz) || 1;
    bx /= bl;
    by /= bl;
    bz /= bl;

    for (let s = 1; s <= segments; s++) {
      const t = s / segments;
      const stepDx = bx * (1 - t * 0.48) + initFlowX * (t * 0.48);
      const stepDy = by * (1 - t * 0.48) + initFlowY * (t * 0.48);
      const stepDz = bz * (1 - t * 0.48) + initFlowZ * (t * 0.48);
      const sl = Math.hypot(stepDx, stepDy, stepDz) || 1;
      px += (stepDx / sl) * stepLen;
      py += (stepDy / sl) * stepLen;
      pz += (stepDz / sl) * stepLen;
      outPts[s * 3] = px;
      outPts[s * 3 + 1] = py;
      outPts[s * 3 + 2] = pz;
    }
    return;
  }

  const effectiveTexWeight =
    groupId === 1
      ? texFlowWeight * 0.16
      : groupId === 2
        ? texFlowWeight * 0.34
        : texFlowWeight;

  // Dual Outer-Surface Carrier Tracking (`sx, sy, sz` on the outer sculpted shell + dermal root emergence `effStart`):
  // Prevents `queryNearestSurface` from snapping deep inner-skull starts onto low 2 cm valleys instead of 12 cm outer wave crests!
  let sx = groupId === 1 ? startX : surfStartX;
  let sy = groupId === 1 ? startY : surfStartY;
  let sz = groupId === 1 ? startZ : surfStartZ;

  let effStartX = startX;
  let effStartY = startY;
  let effStartZ = startZ;

  let dx = initFlowX;
  let dy = initFlowY;
  let dz = initFlowZ;

  // On high protruding sculpted waves (`groupId === 0` attached cranial scalp above chin with deep skull recess),
  // walk the outer carrier slightly upstream (`-initFlow`) so the strand emerges from an upstream scalp follicle
  // and passes directly through its spawned outer wave crest `(surfStartX, surfStartY, surfStartZ)`!
  if (
    groupId === 0 &&
    !isDetachedStart &&
    surfStartY >= chinY &&
    rootRecessDepth > 0.016
  ) {
    const upArc = Math.min(
      outerArcLength * 0.38,
      Math.max(0, rootRecessDepth - 0.012) * 1.15
    );
    const upSteps = 3;
    const upStep = upArc / upSteps;
    let ux = sx;
    let uy = sy;
    let uz = sz;
    let udx = -initFlowX;
    let udy = -initFlowY;
    let udz = -initFlowZ;
    for (let u = 0; u < upSteps; u++) {
      const nux = ux + udx * upStep;
      const nuy = uy + udy * upStep;
      const nuz = uz + udz * upStep;
      if (
        nuy >= chinY &&
        volume.queryNearestSurface(nux, nuy, nuz, hitScratch, 0) &&
        hitScratch.distSq <= 0.022 * 0.022 &&
        !(
          hasDetachedDomain &&
          volume.isEmptyExteriorAirBetween &&
          volume.isEmptyExteriorAirBetween(
            ux,
            uy,
            uz,
            hitScratch.px,
            hitScratch.py,
            hitScratch.pz
          )
        )
      ) {
        ux = nux * 0.35 + hitScratch.px * 0.65;
        uy = nuy * 0.35 + hitScratch.py * 0.65;
        uz = nuz * 0.35 + hitScratch.pz * 0.65;
        let hfx =
          hitScratch.fgx * (1 - effectiveTexWeight) +
          hitScratch.ftx * effectiveTexWeight;
        let hfy =
          hitScratch.fgy * (1 - effectiveTexWeight) +
          hitScratch.fty * effectiveTexWeight;
        let hfz =
          hitScratch.fgz * (1 - effectiveTexWeight) +
          hitScratch.ftz * effectiveTexWeight;
        const hfl = Math.hypot(hfx, hfy, hfz) || 1;
        hfx /= hfl;
        hfy /= hfl;
        hfz /= hfl;
        if (-hfx * udx - hfy * udy - hfz * udz > 0.15) {
          udx = udx * 0.4 - hfx * 0.6;
          udy = udy * 0.4 - hfy * 0.6;
          udz = udz * 0.4 - hfz * 0.6;
          const udl = Math.hypot(udx, udy, udz) || 1;
          udx /= udl;
          udy /= udl;
          udz /= udl;
        }
      } else {
        break;
      }
    }
    sx = ux;
    sy = uy;
    sz = uz;
    dx = -udx;
    dy = -udy;
    dz = -udz;

    // Shift dermal root tangentially along the skull sheet to match the upstream outer carrier
    const fDotN =
      initFlowX * emergeNx + initFlowY * emergeNy + initFlowZ * emergeNz;
    let tfx = initFlowX - fDotN * emergeNx;
    let tfy = initFlowY - fDotN * emergeNy;
    let tfz = initFlowZ - fDotN * emergeNz;
    const tfl = Math.hypot(tfx, tfy, tfz);
    if (tfl > 1e-5) {
      tfx /= tfl;
      tfy /= tfl;
      tfz /= tfl;
      const rootShift = upArc * 0.68;
      effStartX -= tfx * rootShift;
      effStartY -= tfy * rootShift;
      effStartZ -= tfz * rootShift;
    }
  }

  const isAboveEarRoot = effStartY >= earCenter[1] - earRadii[1] * 0.16;
  if (
    projectSkin &&
    projectSkin(effStartX, effStartY, effStartZ, 0.0005, _skinProjScratch, isAboveEarRoot)
  ) {
    effStartX = _skinProjScratch[0];
    effStartY = _skinProjScratch[1];
    effStartZ = _skinProjScratch[2];
  }

  outPts[0] = effStartX;
  outPts[1] = effStartY;
  outPts[2] = effStartZ;

  if (groupId === 1) {
    const initOutWeight = 0.28;
    dx = emergeNx * initOutWeight + initFlowX * (1 - initOutWeight);
    dy = Math.min(
      emergeNy * initOutWeight + initFlowY * (1 - initOutWeight),
      -0.2
    );
    dz = Math.max(
      emergeNz * initOutWeight + initFlowZ * (1 - initOutWeight),
      -0.04
    );
  }
  const initLen = Math.hypot(dx, dy, dz) || 1;
  dx /= initLen;
  dy /= initLen;
  dz /= initLen;

  const baseStepLen =
    (groupId === 1
      ? outerArcLength + rootRecessDepth * 0.65
      : outerArcLength) / segments;
  let prevPx = effStartX;
  let prevPy = effStartY;
  let prevPz = effStartZ;

  for (let s = 1; s <= segments; s++) {
    const t = s / segments;
    const emergeAlpha =
      groupId === 1 ? smoothstep(0.0, 0.34, t) : smoothstep(0.0, 0.28, t);

    let stepScale = 1.0;
    let candSx = sx + dx * baseStepLen;
    let candSy = sy + dy * baseStepLen;
    let candSz = sz + dz * baseStepLen;

    if (groupId === 1) {
      const wingAlpha = smoothstep(
        faceUnit * 0.18,
        faceUnit * 0.42,
        Math.abs(candSx - noseX)
      );
      const mustacheFloorY =
        mustacheMinY - faceUnit * (0.02 + 0.08 * wingAlpha);
      if (candSy < mustacheFloorY) {
        candSy = mustacheFloorY + (candSy - mustacheFloorY) * 0.18;
      }
    } else if (candSy < minBoundY - 0.025) {
      candSy = minBoundY - 0.025 + (candSy - (minBoundY - 0.025)) * 0.25;
    }

    let surfNx = emergeNx;
    let surfNy = emergeNy;
    let surfNz = emergeNz;

    // Route By-Volume carrier smoothly through any separated RigidCuffAnchor waist channel into the plait/brush below
    let insideCuffTunnel = false;
    if (groupId === 0 && volume.cuffAnchors && volume.cuffAnchors.length > 0) {
      for (let ci = 0; ci < volume.cuffAnchors.length; ci++) {
        const cuff = volume.cuffAnchors[ci];
        if (candSy < cuff.minY - 0.008 || candSy > cuff.maxY + 0.008) continue;
        let axX = cuff.axis[0];
        let axY = cuff.axis[1];
        let axZ = cuff.axis[2];
        if (axY > 0) {
          axX = -axX;
          axY = -axY;
          axZ = -axZ;
        }
        const rcx = candSx - cuff.center[0];
        const rcy = candSy - cuff.center[1];
        const rcz = candSz - cuff.center[2];
        const axProj = rcx * axX + rcy * axY + rcz * axZ;
        let radX = rcx - axProj * axX;
        let radY = rcy - axProj * axY;
        let radZ = rcz - axProj * axZ;
        const radDist = Math.hypot(radX, radY, radZ);
        if (radDist <= cuff.outerRadius * 1.38 + 0.008) {
          insideCuffTunnel = true;
          const maxWaistR = Math.max(0.0028, cuff.innerRadius * 0.65);
          if (radDist > maxWaistR) {
            const sClamp = maxWaistR / radDist;
            radX *= sClamp;
            radY *= sClamp;
            radZ *= sClamp;
          }
          candSx = cuff.center[0] + axProj * axX + radX;
          candSy = cuff.center[1] + axProj * axY + radY;
          candSz = cuff.center[2] + axProj * axZ + radZ;
          dx = dx * 0.45 + axX * 0.55;
          dy = dy * 0.45 + axY * 0.55;
          dz = dz * 0.45 + axZ * 0.55;
          const dl = Math.hypot(dx, dy, dz) || 1;
          dx /= dl;
          dy /= dl;
          dz /= dl;
          break;
        }
      }
    }

    if (
      !insideCuffTunnel &&
      volume.queryNearestSurface(candSx, candSy, candSz, hitScratch, groupId)
    ) {
      const dist = Math.sqrt(hitScratch.distSq);
      const airBlocked =
        hasDetachedDomain &&
        groupId === 0 &&
        dist > 0.013 &&
        volume.isEmptyExteriorAirBetween
          ? volume.isEmptyExteriorAirBetween(
              sx,
              sy,
              sz,
              hitScratch.px,
              hitScratch.py,
              hitScratch.pz
            )
          : false;

      if (airBlocked) {
        // Never jump across empty exterior neck air onto a detached braid or shoot nape fuzz into the gap!
        stepScale = 0.04;
      } else {
        surfNx = hitScratch.pnx;
        surfNy = hitScratch.pny;
        surfNz = hitScratch.pnz;
        if (groupId === 1 && surfNz < 0.25) {
          surfNz = Math.max(0.48, surfNz);
          surfNy = Math.max(-0.3, surfNy);
          const snL = Math.hypot(surfNx, surfNy, surfNz) || 1;
          surfNx /= snL;
          surfNy /= snL;
          surfNz /= snL;
        }

        if (groupId === 1) {
          const lockArch = 0.002 * Math.sin(t * Math.PI * 0.85);
          const desiredSignedOffset =
            -rootRecessDepth * (1 - emergeAlpha) +
            (targetLayerOffset + lockArch) * emergeAlpha;
          const currentSignedOffset =
            (candSx - hitScratch.px) * surfNx +
            (candSy - hitScratch.py) * surfNy +
            (candSz - hitScratch.pz) * surfNz;
          const lockStrength =
            silhouetteLock * (0.55 + 0.45 * emergeAlpha) * (1 - t * 0.22);
          const minAllowedOffset = -rootRecessDepth * (1 - emergeAlpha) - 0.0015;
          const blendedOffset = Math.max(
            minAllowedOffset,
            currentSignedOffset * (1 - lockStrength) +
              desiredSignedOffset * lockStrength
          );
          const offsetDelta = blendedOffset - currentSignedOffset;
          candSx += surfNx * offsetDelta;
          candSy += surfNy * offsetDelta;
          candSz += surfNz * offsetDelta;
        } else {
          // Keep the outer carrier `(candSx, candSy, candSz)` riding right on the outer sculpted wave/braid shell!
          const napeBorderTol = Math.max(0.011, faceUnit * 0.065);
          const detachedBorderTol = Math.max(0.016, faceUnit * 0.095);
          const isAttachedOccipitalNape =
            groupId === 0 &&
            !isDetachedStart &&
            !isShortHaircut &&
            hasDetachedDomain &&
            sy < earCenter[1] + earRadii[1] * 0.28 &&
            sz < cranCz;
          if (isAttachedOccipitalNape && dist > napeBorderTol) {
            // Stop attached occipital nape streamlines cleanly at the nape hairline border (eliminates open-air nape fuzz!)
            stepScale = clamp(
              1 - ((dist - napeBorderTol) / Math.max(0.01, faceUnit * 0.12)),
              0.04,
              1.0
            );
          } else if (
            groupId === 0 &&
            isDetachedStart &&
            dist > detachedBorderTol
          ) {
            stepScale = clamp(
              1 -
                ((dist - detachedBorderTol) / Math.max(0.015, faceUnit * 0.16)),
              0.14,
              1.0
            );
          } else if (isShortHaircut && groupId === 0 && dist > 0.017) {
            // Past a short sculpted tuft tip: taper step length cleanly so wave tips don't shoot straight spikes into thin air
            stepScale = clamp(1 - (dist - 0.017) * 26, 0.36, 1.0);
          }
          const nearGate = 1 - smoothstep(0.016, 0.048, dist);
          const lockStrength =
            silhouetteLock * nearGate * (0.72 + 0.28 * (1 - t * 0.35));
          const currentNormalOff =
            (candSx - hitScratch.px) * surfNx +
            (candSy - hitScratch.py) * surfNy +
            (candSz - hitScratch.pz) * surfNz;
          candSx -= surfNx * currentNormalOff * lockStrength;
          candSy -= surfNy * currentNormalOff * lockStrength;
          candSz -= surfNz * currentNormalOff * lockStrength;

          if (dist > 0.004 && lockStrength > 0.1) {
            const tangPull = lockStrength * 0.38;
            candSx += (hitScratch.px - candSx) * tangPull;
            candSy += (hitScratch.py - candSy) * tangPull;
            candSz += (hitScratch.pz - candSz) * tangPull;
          }
        }

        let nfx =
          hitScratch.fgx * (1 - effectiveTexWeight) +
          hitScratch.ftx * effectiveTexWeight;
        let nfy =
          hitScratch.fgy * (1 - effectiveTexWeight) +
          hitScratch.fty * effectiveTexWeight;
        let nfz =
          hitScratch.fgz * (1 - effectiveTexWeight) +
          hitScratch.ftz * effectiveTexWeight;
        const nfLen = Math.hypot(nfx, nfy, nfz) || 1;
        nfx /= nfLen;
        nfy /= nfLen;
        nfz /= nfLen;

        if (groupId === 0 && nfx * dx + nfy * dy + nfz * dz < -0.2) {
          nfx = -nfx;
          nfy = -nfy;
          nfz = -nfz;
        }
        if (groupId === 1 && nfy > -0.1) {
          nfy = -0.26;
          const mLen = Math.hypot(nfx, nfy, nfz) || 1;
          nfx /= mLen;
          nfy /= mLen;
          nfz /= mLen;
        }

        const outBoost =
          groupId === 1 && rootRecessDepth > 0.01 ? (1 - emergeAlpha) * 0.34 : 0;
        const gravityDroop =
          (groupId === 1
            ? 0.12
            : (1 - silhouetteLock) * (isShortHaircut ? 0.14 : 0.26)) * t;

        dx = dx * 0.34 + nfx * 0.66 + surfNx * outBoost;
        dy = dy * 0.34 + nfy * 0.66 + surfNy * outBoost - gravityDroop;
        dz = dz * 0.34 + nfz * 0.66 + surfNz * outBoost;

        if (groupId === 1) {
          dy = Math.min(dy, -0.12);
        }

        const dLen = Math.hypot(dx, dy, dz) || 1;
        dx /= dLen;
        dy /= dLen;
        dz /= dLen;
      }
    }

    const effStep = baseStepLen * stepScale;
    const stepDx = candSx - sx;
    const stepDy = candSy - sy;
    const stepDz = candSz - sz;
    const actualLen = Math.hypot(stepDx, stepDy, stepDz);
    if (actualLen > 1e-6) {
      const sFactor = effStep / actualLen;
      sx += stepDx * sFactor;
      sy += stepDy * sFactor;
      sz += stepDz * sFactor;
    } else {
      sx += dx * effStep;
      sy += dy * effStep;
      sz += dz * effStep;
    }

    let px: number;
    let py: number;
    let pz: number;
    if (groupId === 1) {
      px = sx;
      py = sy;
      pz = sz;
    } else {
      const lockArch =
        (isShortHaircut ? 0.0018 : 0.0035) * Math.sin(t * Math.PI * 0.85);
      const layerOff = insideCuffTunnel ? 0 : targetLayerOffset + lockArch;
      const targetX = sx + surfNx * layerOff;
      const targetY = sy + surfNy * layerOff;
      const targetZ = sz + surfNz * layerOff;
      // Smoothly emerge from dermal skull root (`effStart`) at `t = 0` onto the stratified outer wave shell `(targetX, targetY, targetZ)`
      const rootTrailX = effStartX + (sx - surfStartX) * 0.25;
      const rootTrailY = effStartY + (sy - surfStartY) * 0.25;
      const rootTrailZ = effStartZ + (sz - surfStartZ) * 0.25;
      px = rootTrailX * (1 - emergeAlpha) + targetX * emergeAlpha;
      py = rootTrailY * (1 - emergeAlpha) + targetY * emergeAlpha;
      pz = rootTrailZ * (1 - emergeAlpha) + targetZ * emergeAlpha;
    }

    if (projectSkin) {
      const clear = 0.0006 + 0.0022 * smoothstep(0, 0.16, t);
      if (projectSkin(px, py, pz, clear, _skinProjScratch, isAboveEarRoot)) {
        px = _skinProjScratch[0];
        py = _skinProjScratch[1];
        pz = _skinProjScratch[2];
      }
    }

    // Prevent zero-length or folded step kinks during rapid root-to-wave emergence
    const segDx = px - prevPx;
    const segDy = py - prevPy;
    const segDz = pz - prevPz;
    const segLen = Math.hypot(segDx, segDy, segDz);
    const maxSeg = baseStepLen * 2.35;
    if (segLen > maxSeg) {
      const cap = maxSeg / segLen;
      px = prevPx + segDx * cap;
      py = prevPy + segDy * cap;
      pz = prevPz + segDz * cap;
    }

    prevPx = px;
    prevPy = py;
    prevPz = pz;

    outPts[s * 3] = px;
    outPts[s * 3 + 1] = py;
    outPts[s * 3 + 2] = pz;
  }
}

/**
 * Traces strands over a subset of active triangle positions (`subsetActivePositions`)
 * using Classic zone-isolated volumetric flow-field streamlines & Master Clump Guides.
 */
function* traceFlowFieldSubsetSteps(
  subsetActivePositions: Uint32Array,
  subsetCumWeights: Float64Array,
  subsetTotalWeight: number,
  strandBudget: number,
  startStrandOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  rng: () => number,
  hitScratch: NearestSurfaceQuery,
  cloudOut: {
    positions: Float32Array;
    tangents: Float32Array;
    sideVectors: Float32Array;
    fiberNormals: Float32Array;
    proxyNormals: Float32Array;
    colors: Float32Array;
    pointMeta: Float32Array;
    strandGroupIds: Uint8Array;
    strandGuideFlags: Uint8Array;
  }
): ProgressSteps<number> {
  if (
    subsetActivePositions.length === 0 ||
    subsetTotalWeight <= 0 ||
    strandBudget <= 0
  ) {
    return 0;
  }

  const { samples } = surface;
  const {
    activeSampleIndices,
    inferredRootPositions,
    inferredRootNormals,
    inferredRootDepths,
    sampleGroupIds,
    sampleLengthScales,
    sampleFlowDirections,
    sampleCleanColors,
    semantics,
  } = volume;

  const segments = pointsPerStrand - 1;
  const rootDepthRatio = config.rootDepth ?? 0.88;
  const volumeFillRatio = config.volumeFill ?? 0.78;
  const minBoundY = surface.boundsMin.y;
  const earCy = semantics.earCenter[1];
  const earRy = semantics.earRadii[1];
  const projectSkin = volume.projectOutsideMannequinSkin;
  let hasAnyDetachedHair = Boolean(
    volume.cuffAnchors && volume.cuffAnchors.length > 0
  );
  if (!hasAnyDetachedHair && volume.detachedHairMask) {
    for (let t = 0; t < volume.detachedHairMask.length; t++) {
      if (volume.detachedHairMask[t] === 1) {
        hasAnyDetachedHair = true;
        break;
      }
    }
  }

  // 1. Spawn zone-isolated, lobe-coherent Master Clump Guides
  const clumpCount = clamp(Math.round(strandBudget / 12), 52, 760);
  const clumpCellSize = 0.046;
  const clumpGrid = new Map<number, MasterClumpGuide[]>();

  for (let c = 0; c < clumpCount; c++) {
    const targetW = ((c + rng()) / clumpCount) * subsetTotalWeight;
    const subIdx = pickByCumulativeWeight(subsetCumWeights, targetW);
    const activePos = subsetActivePositions[subIdx];
    const tIdx = activeSampleIndices[activePos];
    const tri = samples[tIdx];
    const groupId = sampleGroupIds[activePos];
    const isDetached =
      groupId === 0 && volume.detachedHairMask
        ? volume.detachedHairMask[tIdx] === 1
        : false;

    let u = rng();
    let v = rng();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const w = 1 - u - v;
    const surfX = tri.ax * w + tri.bx * u + tri.cx * v;
    const surfY = tri.ay * w + tri.by * u + tri.cy * v;
    const surfZ = tri.az * w + tri.bz * u + tri.cz * v;

    const jx = (surfX - tri.px) * 0.68;
    const jy = (surfY - tri.py) * 0.68;
    const jz = (surfZ - tri.pz) * 0.68;

    const fullRx = inferredRootPositions[activePos * 3] + jx;
    const fullRy = inferredRootPositions[activePos * 3 + 1] + jy;
    const fullRz = inferredRootPositions[activePos * 3 + 2] + jz;

    const startX = surfX + (fullRx - surfX) * rootDepthRatio;
    const startY = surfY + (fullRy - surfY) * rootDepthRatio;
    const startZ = surfZ + (fullRz - surfZ) * rootDepthRatio;
    const recessDepth = inferredRootDepths[activePos] * rootDepthRatio;

    const enx = inferredRootNormals[activePos * 3];
    const eny = inferredRootNormals[activePos * 3 + 1];
    const enz = inferredRootNormals[activePos * 3 + 2];

    const solvedFx = sampleFlowDirections[activePos * 3];
    const solvedFy = sampleFlowDirections[activePos * 3 + 1];
    const solvedFz = sampleFlowDirections[activePos * 3 + 2];

    const effTexW =
      groupId === 1
        ? config.textureFlowWeight * 0.16
        : groupId === 2
          ? config.textureFlowWeight * 0.34
          : config.textureFlowWeight;

    let uvTx = tri.ftx;
    let uvTy = tri.fty;
    let uvTz = tri.ftz;
    if (uvTx * solvedFx + uvTy * solvedFy + uvTz * solvedFz < 0) {
      uvTx = -uvTx;
      uvTy = -uvTy;
      uvTz = -uvTz;
    }

    let initDx = solvedFx * (1 - effTexW) + uvTx * effTexW;
    let initDy = solvedFy * (1 - effTexW) + uvTy * effTexW;
    let initDz = solvedFz * (1 - effTexW) + uvTz * effTexW;
    const dLen = Math.hypot(initDx, initDy, initDz) || 1;
    initDx /= dLen;
    initDy /= dLen;
    initDz /= dLen;

    const zoneUserLenMult =
      groupId === 3
        ? config.stubbleLengthScale ?? 1.0
        : groupId === 4
          ? config.eyebrowLengthScale ?? 1.0
          : 1.0;
    const guideArcLen =
      config.strandLength * sampleLengthScales[activePos] * zoneUserLenMult;
    const pts = new Float32Array(pointsPerStrand * 3);

    traceVolumetricGuidePath(
      groupId,
      surfX,
      surfY,
      surfZ,
      startX,
      startY,
      startZ,
      enx,
      eny,
      enz,
      initDx,
      initDy,
      initDz,
      recessDepth,
      0.0008,
      pointsPerStrand,
      guideArcLen,
      config.silhouetteLock,
      config.textureFlowWeight,
      minBoundY,
      volume,
      hitScratch,
      pts,
      isDetached,
      hasAnyDetachedHair
    );

    const guide: MasterClumpGuide = {
      id: (c + 1) / clumpCount,
      groupId,
      surfRootX: surfX,
      surfRootY: surfY,
      surfRootZ: surfZ,
      rootPnx: tri.pnx,
      rootPny: tri.pny,
      rootPnz: tri.pnz,
      initFlowX: initDx,
      initFlowY: initDy,
      initFlowZ: initDz,
      isDetached,
      pts,
      phase: rng() * Math.PI * 2,
      hasAssignedGuideStrand: false,
    };

    const key = hashClumpCell(
      Math.floor(surfX / clumpCellSize),
      Math.floor(surfY / clumpCellSize),
      Math.floor(surfZ / clumpCellSize)
    );
    let bucket = clumpGrid.get(key);
    if (!bucket) {
      bucket = [];
      clumpGrid.set(key, bucket);
    }
    bucket.push(guide);
  }

  const findNearestClumpGuide = (
    sx: number,
    sy: number,
    sz: number,
    groupId: number,
    pnx: number,
    pny: number,
    pnz: number,
    fx: number,
    fy: number,
    fz: number,
    isDetached: boolean
  ): MasterClumpGuide | null => {
    const cx = Math.floor(sx / clumpCellSize);
    const cy = Math.floor(sy / clumpCellSize);
    const cz = Math.floor(sz / clumpCellSize);
    const maxDetClumpR = Math.max(0.036, volume.semantics.faceUnit * 0.15);
    let best: MasterClumpGuide | null = null;
    let bestD2 =
      groupId === 1 ? 0.0025 : isDetached ? maxDetClumpR * maxDetClumpR : Infinity;

    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const bucket = clumpGrid.get(
            hashClumpCell(cx + dx, cy + dy, cz + dz)
          );
          if (!bucket) continue;
          for (let i = 0; i < bucket.length; i++) {
            const g = bucket[i];
            if (g.groupId !== groupId) continue;
            if (groupId === 0) {
              if (g.isDetached !== isDetached) continue;
              const nDot =
                pnx * g.rootPnx + pny * g.rootPny + pnz * g.rootPnz;
              if (nDot < (isDetached ? 0.36 : 0.12)) continue;
              const fDot =
                fx * g.initFlowX + fy * g.initFlowY + fz * g.initFlowZ;
              if (fDot < (isDetached ? 0.32 : 0.04)) continue;
            }
            const ddx = sx - g.surfRootX;
            const ddy = sy - g.surfRootY;
            const ddz = sz - g.surfRootZ;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 < bestD2) {
              if (
                hasAnyDetachedHair &&
                groupId === 0 &&
                d2 > 0.014 * 0.014 &&
                volume.isEmptyExteriorAirBetween &&
                volume.isEmptyExteriorAirBetween(
                  sx,
                  sy,
                  sz,
                  g.surfRootX,
                  g.surfRootY,
                  g.surfRootZ
                )
              ) {
                continue;
              }
              bestD2 = d2;
              best = g;
            }
          }
        }
      }
    }
    return best;
  };

  // 2. Trace multi-layer volumetric fibers
  const rawPts = new Float32Array(pointsPerStrand * 3);

  for (let i = 0; i < strandBudget; i++) {
    // Checkpoint between strands for time-sliced callers (see incremental.ts)
    yield i / strandBudget;
    const outStrandIdx = startStrandOffset + i;
    const strandIdRand = rng();
    const layerRoll = rng();
    const targetW = ((i + rng()) / strandBudget) * subsetTotalWeight;
    const subIdx = pickByCumulativeWeight(subsetCumWeights, targetW);
    const activePos = subsetActivePositions[subIdx];
    const tIdx = activeSampleIndices[activePos];
    const tri: SurfaceSample = samples[tIdx];
    const groupId = sampleGroupIds[activePos];
    const isDetached =
      groupId === 0 && volume.detachedHairMask
        ? volume.detachedHairMask[tIdx] === 1
        : false;

    let u = rng();
    let v = rng();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const w = 1 - u - v;

    const surfX = tri.ax * w + tri.bx * u + tri.cx * v;
    const surfY = tri.ay * w + tri.by * u + tri.cy * v;
    const surfZ = tri.az * w + tri.bz * u + tri.cz * v;

    const jx = (surfX - tri.px) * 0.68;
    const jy = (surfY - tri.py) * 0.68;
    const jz = (surfZ - tri.pz) * 0.68;

    const fullRx = inferredRootPositions[activePos * 3] + jx;
    const fullRy = inferredRootPositions[activePos * 3 + 1] + jy;
    const fullRz = inferredRootPositions[activePos * 3 + 2] + jz;

    const startX = surfX + (fullRx - surfX) * rootDepthRatio;
    const startY = surfY + (fullRy - surfY) * rootDepthRatio;
    const startZ = surfZ + (fullRz - surfZ) * rootDepthRatio;
    const recessDepth = inferredRootDepths[activePos] * rootDepthRatio;
    const isAboveEarRoot = startY >= earCy - earRy * 0.16;

    const enx = inferredRootNormals[activePos * 3];
    const eny = inferredRootNormals[activePos * 3 + 1];
    const enz = inferredRootNormals[activePos * 3 + 2];

    let targetLayerOffset: number;
    let isInnerFillLayer = false;
    if (groupId === 1) {
      if (volumeFillRatio > 0.02 && layerRoll < 0.3 * volumeFillRatio) {
        isInnerFillLayer = true;
        targetLayerOffset = -0.0012 * volumeFillRatio;
      } else {
        targetLayerOffset = 0.0005 + rng() * 0.0038;
      }
    } else if (
      isDetached &&
      volumeFillRatio > 0.02 &&
      layerRoll < 0.42 * volumeFillRatio
    ) {
      // Solid 3D medial core fill inside tubular braid lobes & lower brush tail in By Volume mode
      isInnerFillLayer = true;
      targetLayerOffset =
        -Math.min(0.044, Math.max(0.005, recessDepth * (0.28 + rng() * 0.68))) *
        volumeFillRatio;
    } else if (volumeFillRatio > 0.02 && layerRoll < 0.34 * volumeFillRatio) {
      isInnerFillLayer = true;
      targetLayerOffset =
        -Math.min(0.032, Math.max(0.005, recessDepth * (0.22 + rng() * 0.44))) *
        volumeFillRatio;
    } else if (layerRoll < 0.85) {
      targetLayerOffset = -0.0028 * volumeFillRatio + rng() * 0.0046;
    } else {
      targetLayerOffset = 0.0008 + rng() * 0.0032;
    }

    const zoneUserLenMult =
      groupId === 3
        ? config.stubbleLengthScale ?? 1.0
        : groupId === 4
          ? config.eyebrowLengthScale ?? 1.0
          : 1.0;
    const lengthJitter =
      groupId === 3 || groupId === 4
        ? 0.82 + rng() * 0.36
        : groupId === 1
          ? 0.9 + rng() * 0.18
          : 0.84 + rng() * 0.32;
    const outerArcLen =
      config.strandLength *
      sampleLengthScales[activePos] *
      zoneUserLenMult *
      lengthJitter;

    const solvedFx = sampleFlowDirections[activePos * 3];
    const solvedFy = sampleFlowDirections[activePos * 3 + 1];
    const solvedFz = sampleFlowDirections[activePos * 3 + 2];

    const effTexW =
      groupId === 1
        ? config.textureFlowWeight * 0.16
        : groupId === 2
          ? config.textureFlowWeight * 0.34
          : config.textureFlowWeight;

    let uvTx = tri.ftx;
    let uvTy = tri.fty;
    let uvTz = tri.ftz;
    if (uvTx * solvedFx + uvTy * solvedFy + uvTz * solvedFz < 0) {
      uvTx = -uvTx;
      uvTy = -uvTy;
      uvTz = -uvTz;
    }

    let initDx = solvedFx * (1 - effTexW) + uvTx * effTexW;
    let initDy = solvedFy * (1 - effTexW) + uvTy * effTexW;
    let initDz = solvedFz * (1 - effTexW) + uvTz * effTexW;
    const dLen = Math.hypot(initDx, initDy, initDz) || 1;
    initDx /= dLen;
    initDy /= dLen;
    initDz /= dLen;

    traceVolumetricGuidePath(
      groupId,
      surfX,
      surfY,
      surfZ,
      startX,
      startY,
      startZ,
      enx,
      eny,
      enz,
      initDx,
      initDy,
      initDz,
      recessDepth,
      targetLayerOffset,
      pointsPerStrand,
      outerArcLen,
      config.silhouetteLock,
      config.textureFlowWeight,
      minBoundY,
      volume,
      hitScratch,
      rawPts,
      isDetached,
      hasAnyDetachedHair
    );

    const clumpGuide =
      config.clumping > 0.01
        ? findNearestClumpGuide(
            surfX,
            surfY,
            surfZ,
            groupId,
            tri.pnx,
            tri.pny,
            tri.pnz,
            initDx,
            initDy,
            initDz,
            isDetached
          )
        : null;
    let isGuide = false;
    if (clumpGuide && !clumpGuide.hasAssignedGuideStrand) {
      clumpGuide.hasAssignedGuideStrand = true;
      isGuide = true;
    }

    const clumpId = clumpGuide ? clumpGuide.id : strandIdRand;
    const curlPhase = clumpGuide
      ? clumpGuide.phase + (rng() - 0.5) * 0.65
      : rng() * Math.PI * 2;

    const flyX = (rng() - 0.5) * 2;
    const flyY = groupId === 1 ? -Math.abs(rng() * 0.7) : (rng() - 0.35) * 2;
    const flyZ = groupId === 1 ? Math.abs(rng() * 0.6) : (rng() - 0.5) * 2;

    const zoneClumpScale =
      groupId === 3
        ? 0.06
        : groupId === 4
          ? 0.28
          : groupId === 1
            ? isInnerFillLayer
              ? 0.35
              : 0.55
            : isDetached
              ? isInnerFillLayer
                ? 0.28
                : 0.54
              : isInnerFillLayer
                ? 0.52
                : 0.82;
    const maxClumpDist =
      groupId === 3 || groupId === 4
        ? 0.018
        : groupId === 1
          ? 0.05
          : isDetached
            ? 0.036
            : 0.145;
    const flyZoneScale =
      groupId === 3
        ? 0.04
        : groupId === 4
          ? 0.08
          : groupId === 1
            ? 0.22
            : groupId === 2
              ? 0.6
              : 1.0;

    for (let p = 1; p < pointsPerStrand; p++) {
      const t = p / segments;
      let x = rawPts[p * 3];
      let y = rawPts[p * 3 + 1];
      let z = rawPts[p * 3 + 2];

      if (clumpGuide) {
        const gx = clumpGuide.pts[p * 3];
        const gy = clumpGuide.pts[p * 3 + 1];
        const gz = clumpGuide.pts[p * 3 + 2];
        const distToClump = Math.hypot(gx - x, gy - y, gz - z);
        if (distToClump < maxClumpDist) {
          const clumpProfile =
            Math.pow(t, 0.78) * config.clumping * zoneClumpScale;
          x += (gx - x) * clumpProfile;
          y += (gy - y) * clumpProfile;
          z += (gz - z) * clumpProfile;
        }
      }

      if (!isInnerFillLayer && config.tipFlyaways > 0.005 && p > 1) {
        const flyAmp =
          config.tipFlyaways *
          0.024 *
          flyZoneScale *
          t *
          t *
          (strandIdRand > 0.82 ? 1.85 : 0.45);
        x += flyX * flyAmp;
        y += flyY * flyAmp;
        z += flyZ * flyAmp;
      }

      if (groupId === 0 && projectSkin) {
        const clear = 0.0006 + 0.0022 * smoothstep(0, 0.16, t);
        if (projectSkin(x, y, z, clear, _skinProjScratch, isAboveEarRoot)) {
          x = _skinProjScratch[0];
          y = _skinProjScratch[1];
          z = _skinProjScratch[2];
        }
      }

      rawPts[p * 3] = x;
      rawPts[p * 3 + 1] = y;
      rawPts[p * 3 + 2] = z;
    }

    const rootCr = sampleCleanColors[activePos * 3];
    const rootCg = sampleCleanColors[activePos * 3 + 1];
    const rootCb = sampleCleanColors[activePos * 3 + 2];

    const initNx = groupId === 1 && tri.pnz < 0.25 ? enx : tri.pnx;
    const initNy = groupId === 1 && tri.pnz < 0.25 ? eny : tri.pny;
    const initNz = groupId === 1 && tri.pnz < 0.25 ? enz : tri.pnz;

    finalizeStrandGeometryAndAttributes(
      outStrandIdx,
      groupId,
      isGuide,
      strandIdRand,
      clumpId,
      curlPhase,
      config.curlAmount,
      config.curlFrequency,
      isInnerFillLayer,
      isAboveEarRoot,
      pointsPerStrand,
      rawPts,
      initNx,
      initNy,
      initNz,
      null,
      null,
      null,
      rootCr,
      rootCg,
      rootCb,
      tri.cavity,
      config.textureMode,
      volume,
      hitScratch,
      cloudOut
    );
  }

  return strandBudget;
}

/**
 * Generates an additive short scalp coverage under-layer (`groupId = 0`, `< 2 cm`, `~6.5 mm` median length,
 * `~0.58x` physical root caliber `~0.06 mm`) directly from the active scalp hair mask and styled hair flow directions:
 * - Preserves 100% of the primary long locks' silhouette, strand count, and PRNG sequence.
 * - Strictly excludes forehead, ears, and facial zones (`1..4`).
 * - Applies smooth density and length fade borders above the ears (supra-auricular arch) and on the occipital nape (`на затылке`).
 * - Visible in both **Result** (`TracedStrandCloud` -> `buildHairBufferGeometry`) and **both exports** (`.ABC` & Blender Bundle),
 *   contributing its own stratified simulation guide curves (`strandGuideFlags = 1`).
 */
function* traceScalpShortCoverageLayerSteps(
  shortBudget: number,
  startStrandOffset: number,
  pointsPerStrand: number,
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig,
  hitScratch: NearestSurfaceQuery,
  strandWidthScales: Float32Array,
  cloudOut: {
    positions: Float32Array;
    tangents: Float32Array;
    sideVectors: Float32Array;
    fiberNormals: Float32Array;
    proxyNormals: Float32Array;
    colors: Float32Array;
    pointMeta: Float32Array;
    strandGroupIds: Uint8Array;
    strandGuideFlags: Uint8Array;
  }
): ProgressSteps<number> {
  if (shortBudget <= 0) return 0;

  const {
    activeSampleIndices,
    sampleGroupIds,
    inferredRootPositions,
    inferredRootNormals,
    sampleFlowDirections,
    sampleCleanColors,
    semantics,
    macroLocks,
    projectOutsideMannequinSkin,
  } = volume;
  const { samples } = surface;
  const triangleLockIds = macroLocks.triangleLockIds;
  const locks = macroLocks.locks;

  const [noseX] = semantics.noseTip;
  const [cranCx, cranCy, cranCz] = semantics.craniumCenter;
  const [rawCranRx, rawCranRy, rawCranRz] = semantics.craniumRadii;
  const cranRx = Math.max(0.06, rawCranRx);
  const cranRy = Math.max(0.06, rawCranRy);
  const cranRz = Math.max(0.06, rawCranRz);
  const cranMeanR = (cranRx + cranRy + cranRz) / 3;

  const [earCx, earCy, earCz] = semantics.earCenter;
  const [rawEarRx, rawEarRy, rawEarRz] = semantics.earRadii;
  const earRx = Math.max(0.018, rawEarRx);
  const earRy = Math.max(0.026, rawEarRy);
  const earRz = Math.max(0.02, rawEarRz);

  const faceUnit = Math.max(0.14, semantics.faceUnit);
  const foreheadHairlineY = semantics.foreheadHairlineY;
  const browY = semantics.browY;
  const chinY = semantics.chinY;
  // Physical 1 mm in normalized portrait coordinates (`faceUnit` corresponds to ~74 mm forehead-hairline-to-nose-tip)
  const oneMmNorm = faceUnit / 74;

  const AZ_BINS = 36;
  const EL_BINS = 18;
  const SCALP_CELLS = AZ_BINS * EL_BINS;
  const lowerDomeFloorY = chinY + faceUnit * 0.055;
  const domeTopY = cranCy + cranRy * 1.22;
  const domeSpanY = Math.max(0.08, domeTopY - lowerDomeFloorY);

  const evaluateFrontalHairlineFloorY = (x: number): number => {
    const uLat = Math.abs(x - noseX) / cranRx;
    return (
      foreheadHairlineY +
      faceUnit *
        (0.028 * Math.max(0, 1 - uLat * uLat) -
          0.045 * smoothstep(0.62, 0.92, uLat))
    );
  };

  const evaluateEarNormalizedDist = (
    x: number,
    y: number,
    z: number,
    padScale: number
  ): number => {
    const sideEarX = x >= noseX ? noseX + earCx : noseX - earCx;
    return Math.hypot(
      (x - sideEarX) / (earRx * padScale),
      (y - earCy) / (earRy * padScale),
      (z - earCz) / (earRz * padScale)
    );
  };

  const isExcludedForeheadEarOrFace = (
    rx: number,
    ry: number,
    rz: number,
    triX: number,
    triY: number,
    triZ: number
  ): boolean => {
    // 1. Hard lower neck / sub-mandibular cut
    if (ry < lowerDomeFloorY || triY < chinY + faceUnit * 0.035) {
      return true;
    }

    const uLat = Math.abs(rx - noseX) / cranRx;
    const isLateralTempleDermis =
      uLat >= 0.74 &&
      rz <= cranCz + cranRz * 0.54 &&
      rz >= earCz + earRz * 0.22;

    // 2. Hard forehead & facial-zone exclusion (even if bangs overhang the forehead!),
    //    while allowing true lateral temple / pre-auricular sideburn dermis (`uLat >= 0.74`)
    if (isLateralTempleDermis) {
      const templeFwdT = smoothstep(
        earCz + earRz * 0.22,
        cranCz + cranRz * 0.54,
        rz
      );
      const minTempleY =
        Math.max(earCy - earRy * 0.12, browY - faceUnit * 0.04) *
          (1 - templeFwdT) +
        (foreheadHairlineY - faceUnit * 0.035) * templeFwdT;
      if (ry < minTempleY) return true;
    } else {
      if (rz > cranCz + cranRz * 0.06 && uLat < 0.92) {
        const frontalFloorY = evaluateFrontalHairlineFloorY(rx);
        if (ry < frontalFloorY) return true;
        if (uLat < 0.74 && triY < foreheadHairlineY - faceUnit * 0.012) {
          return true;
        }
      }
      if (
        rz > cranCz - cranRz * 0.04 &&
        ry < browY + faceUnit * 0.09 &&
        uLat < 0.76
      ) {
        return true;
      }
      if (rz > cranCz && ry < foreheadHairlineY && uLat < 0.78) {
        const barrierZ = semantics.getFaceSkinBarrierZ(rx, ry);
        if (Number.isFinite(barrierZ) && rz >= barrierZ - faceUnit * 0.065) {
          return true;
        }
      }
    }

    // 3. Hard ear pinna & infra-auricular exclusion
    const dEarRoot = evaluateEarNormalizedDist(rx, ry, rz, 1.18);
    const dEarTri = evaluateEarNormalizedDist(triX, triY, triZ, 1.12);
    if (Math.min(dEarRoot, dEarTri) < 1.04) {
      return true;
    }
    if (
      uLat > 0.76 &&
      Math.abs(rz - earCz) < earRz * 1.18 &&
      ry < earCy + earRy * 0.72
    ) {
      return true;
    }

    return false;
  };

  // Pass 1: Collect strictly valid dermal scalp candidates (`groupId === 0`) and measure per-azimuth lower hairline contour
  const candActivePos: number[] = [];
  const candAzBin: number[] = [];
  const candCellIdx: number[] = [];
  const candProjArea: number[] = [];
  const candEarDist: number[] = [];
  const azMinY = new Float32Array(AZ_BINS).fill(Number.POSITIVE_INFINITY);

  for (let i = 0; i < activeSampleIndices.length; i++) {
    if (sampleGroupIds[i] !== 0) continue;
    const tIdx = activeSampleIndices[i];
    if (volume.triangleZoneIds[tIdx] !== 0) continue;
    if (volume.detachedHairMask && volume.detachedHairMask[tIdx] === 1) {
      continue;
    }

    const tri = samples[tIdx];
    if (tri.area < 1e-9 || tri.cavity > 0.78) continue;

    const irx = inferredRootPositions[i * 3];
    const iry = inferredRootPositions[i * 3 + 1];
    const irz = inferredRootPositions[i * 3 + 2];

    if (
      isExcludedForeheadEarOrFace(irx, iry, irz, tri.px, tri.py, tri.pz)
    ) {
      continue;
    }

    // Reject free-hanging outer lock tips far from the cranial dermis & inward-facing underside cavities
    const qCran = Math.hypot(
      (irx - cranCx) / cranRx,
      (iry - cranCy) / cranRy,
      (irz - cranCz) / cranRz
    );
    if (qCran > 1.34 || qCran < 0.56) continue;

    const rnx = inferredRootNormals[i * 3];
    const rny = inferredRootNormals[i * 3 + 1];
    const rnz = inferredRootNormals[i * 3 + 2];
    const rInner = Math.max(
      0.035,
      Math.hypot(irx - cranCx, iry - cranCy, irz - cranCz)
    );
    const radDot =
      ((irx - cranCx) * rnx + (iry - cranCy) * rny + (irz - cranCz) * rnz) /
      rInner;
    if (radDot < 0.16) continue;

    const outerDot =
      (tri.px - cranCx) * tri.pnx +
      (tri.py - cranCy) * tri.pny +
      (tri.pz - cranCz) * tri.pnz;
    if (tri.py < earCy + earRy * 0.5 && outerDot < -0.015) continue;

    const cosTilt = Math.max(
      0.16,
      Math.abs(tri.nx * rnx + tri.ny * rny + tri.nz * rnz)
    );
    const rOuter = Math.max(
      0.04,
      Math.hypot(tri.px - cranCx, tri.py - cranCy, tri.pz - cranCz)
    );
    const sphereShrink = clamp(
      (rInner / rOuter) * (rInner / rOuter),
      0.28,
      1.15
    );
    const projArea = tri.area * cosTilt * sphereShrink;
    if (projArea <= 1e-11) continue;

    const az = Math.atan2(irx - cranCx, irz - cranCz);
    const azNorm = clamp((az + Math.PI) / (Math.PI * 2), 0, 0.999999);
    const elNorm = clamp((iry - lowerDomeFloorY) / domeSpanY, 0, 0.999999);
    const azIdx = Math.floor(azNorm * AZ_BINS);
    const elIdx = Math.floor(elNorm * EL_BINS);
    const cellIdx = elIdx * AZ_BINS + azIdx;

    const dEar = Math.min(
      evaluateEarNormalizedDist(irx, iry, irz, 1.18),
      evaluateEarNormalizedDist(tri.px, tri.py, tri.pz, 1.12)
    );

    if (iry < azMinY[azIdx]) {
      azMinY[azIdx] = iry;
    }

    candActivePos.push(i);
    candAzBin.push(azIdx);
    candCellIdx.push(cellIdx);
    candProjArea.push(projArea);
    candEarDist.push(dEar);
  }

  if (candActivePos.length === 0) return 0;

  // Fill any empty azimuth bins in `azMinY` and circular-smooth 3 passes for a continuous occipital nape contour
  let fallbackNapeY = chinY + faceUnit * 0.14;
  let sumMinY = 0;
  let cntMinY = 0;
  for (let a = 0; a < AZ_BINS; a++) {
    if (Number.isFinite(azMinY[a])) {
      sumMinY += azMinY[a];
      cntMinY++;
    }
  }
  if (cntMinY > 0) fallbackNapeY = sumMinY / cntMinY;

  const smoothNapeFloorY = new Float32Array(AZ_BINS);
  const smoothScratch = new Float32Array(AZ_BINS);
  for (let a = 0; a < AZ_BINS; a++) {
    smoothNapeFloorY[a] = Number.isFinite(azMinY[a])
      ? azMinY[a]
      : fallbackNapeY;
  }
  for (let pass = 0; pass < 3; pass++) {
    for (let a = 0; a < AZ_BINS; a++) {
      const prev = smoothNapeFloorY[(a - 1 + AZ_BINS) % AZ_BINS];
      const curr = smoothNapeFloorY[a];
      const next = smoothNapeFloorY[(a + 1) % AZ_BINS];
      smoothScratch[a] = prev * 0.25 + curr * 0.5 + next * 0.25;
    }
    smoothNapeFloorY.set(smoothScratch);
  }

  // Pass 2: Compute smooth supra-auricular & occipital nape border fade + 2D spherical-stratified sampling weights
  const candCount = candActivePos.length;
  const candFade = new Float32Array(candCount);
  const cellAreaSum = new Float64Array(SCALP_CELLS);

  for (let k = 0; k < candCount; k++) {
    const i = candActivePos[k];
    const irx = inferredRootPositions[i * 3];
    const iry = inferredRootPositions[i * 3 + 1];
    const irz = inferredRootPositions[i * 3 + 2];
    const azIdx = candAzBin[k];
    const dEar = candEarDist[k];
    const uLat = Math.abs(irx - noseX) / cranRx;

    // 1) Smooth Supra-Auricular Fade (above & around the ear arch)
    let earFade = smoothstep(1.04, 1.72, dEar);
    if (uLat > 0.72 && Math.abs(irz - earCz) < earRz * 1.42) {
      const aboveEarNorm = (iry - (earCy + earRy * 0.76)) / faceUnit;
      earFade = Math.min(earFade, smoothstep(0.0, 0.25, aboveEarNorm));
    }

    // 2) Smooth Occipital Nape Fade (`на затылке`)
    let napeFade = 1.0;
    if (irz < earCz + earRz * 0.6) {
      const postWeight = smoothstep(
        earCz + earRz * 0.6,
        cranCz - cranRz * 0.14,
        irz
      );
      const localNapeFloor = Math.max(lowerDomeFloorY, smoothNapeFloorY[azIdx]);
      const rawNape = smoothstep(
        localNapeFloor,
        localNapeFloor + faceUnit * 0.3,
        iry
      );
      napeFade = 1 - postWeight * (1 - rawNape);
    }

    // 3) Smooth Anterior Hairline Edge (above forehead exclusion line, arching into lateral temple dermis)
    let antFade = 1.0;
    const isLatTempleCand =
      uLat >= 0.74 &&
      irz <= cranCz + cranRz * 0.54 &&
      irz >= earCz + earRz * 0.22;
    if (!isLatTempleCand && irz > cranCz + cranRz * 0.06 && uLat < 0.92) {
      const frontalFloor = evaluateFrontalHairlineFloorY(irx);
      antFade = smoothstep(frontalFloor, frontalFloor + faceUnit * 0.13, iry);
    }

    const fade = clamp(Math.min(earFade, napeFade, antFade), 0, 1);
    candFade[k] = fade;
    if (fade > 0.015) {
      cellAreaSum[candCellIdx[k]] += candProjArea[k];
    }
  }

  let occupiedCells = 0;
  let sumOccupiedArea = 0;
  for (let c = 0; c < SCALP_CELLS; c++) {
    if (cellAreaSum[c] > 1e-11) {
      occupiedCells++;
      sumOccupiedArea += cellAreaSum[c];
    }
  }
  if (occupiedCells === 0 || sumOccupiedArea <= 1e-11) return 0;
  const meanCellArea = sumOccupiedArea / occupiedCells;

  const cumWeights = new Float64Array(candCount);
  let weightTotal = 0;
  for (let k = 0; k < candCount; k++) {
    const fade = candFade[k];
    if (fade <= 0.015) {
      cumWeights[k] = weightTotal;
      continue;
    }
    const iPos = candActivePos[k];
    const irx = inferredRootPositions[iPos * 3];
    const irz = inferredRootPositions[iPos * 3 + 2];
    const uLat = Math.abs(irx - noseX) / cranRx;
    const templeDensityBoost =
      uLat >= 0.7 && irz >= earCz - earRz * 0.35 ? 1.42 : 1.0;

    const cellIdx = candCellIdx[k];
    const elIdx = (cellIdx / AZ_BINS) | 0;
    const lat = ((elIdx + 0.5) / EL_BINS) * 1.35 - 0.35;
    const bandCos = Math.max(0.28, Math.cos(clamp(lat, -1.2, 1.35)));
    const targetCellArea = meanCellArea * bandCos;
    const cellShare =
      (candProjArea[k] / Math.max(1e-11, cellAreaSum[cellIdx])) * targetCellArea;
    // 80% uniformized 2D spherical cranial coverage + 20% local projected area, modulated by smooth border fade & temple boost
    const densityFade = 0.16 + 0.84 * fade;
    const w =
      (0.8 * cellShare + 0.2 * candProjArea[k]) *
      densityFade *
      templeDensityBoost;
    weightTotal += w;
    cumWeights[k] = weightTotal;
  }

  if (weightTotal <= 1e-11) return 0;

  // Independent deterministic PRNG so primary long locks are 100% invariant
  const shortRng = createRng((config.seed ^ 0x5ca19bed) >>> 0);
  const segments = pointsPerStrand - 1;
  const rawPts = new Float32Array(pointsPerStrand * 3);
  const texW = clamp(config.textureFlowWeight ?? 0.35, 0, 1) * 0.55;
  const targetShortGuides = Math.min(
    180,
    Math.max(24, Math.round(shortBudget * 0.008))
  );
  const guideStride = Math.max(1, Math.floor(shortBudget / targetShortGuides));

  let emitted = 0;
  const maxAttempts = shortBudget * 3;
  let attempts = 0;

  while (emitted < shortBudget && attempts < maxAttempts) {
    // Checkpoint between attempts for time-sliced callers (see incremental.ts)
    yield emitted / shortBudget;
    attempts++;
    const pick = pickByCumulativeWeight(cumWeights, shortRng() * weightTotal);
    const fade = candFade[pick];
    if (fade <= 0.015) continue;

    const activePos = candActivePos[pick];
    const tIdx = activeSampleIndices[activePos];
    const tri = samples[tIdx];

    const irx = inferredRootPositions[activePos * 3];
    const iry = inferredRootPositions[activePos * 3 + 1];
    const irz = inferredRootPositions[activePos * 3 + 2];

    let rnx = inferredRootNormals[activePos * 3];
    let rny = inferredRootNormals[activePos * 3 + 1];
    let rnz = inferredRootNormals[activePos * 3 + 2];
    const rnl = Math.hypot(rnx, rny, rnz) || 1;
    rnx /= rnl;
    rny /= rnl;
    rnz /= rnl;

    // Build orthonormal tangent basis `(e1, e2)` around `rn` for uniform 2D dermal disk jitter
    let refX = 0;
    let refY = 1;
    let refZ = 0;
    if (Math.abs(rny) > 0.9) {
      refX = 1;
      refY = 0;
    }
    let e1x = refY * rnz - refZ * rny;
    let e1y = refZ * rnx - refX * rnz;
    let e1z = refX * rny - refY * rnx;
    const e1l = Math.hypot(e1x, e1y, e1z) || 1;
    e1x /= e1l;
    e1y /= e1l;
    e1z /= e1l;
    const e2x = rny * e1z - rnz * e1y;
    const e2y = rnz * e1x - rnx * e1z;
    const e2z = rnx * e1y - rny * e1x;

    const jitterMaxR = Math.min(
      faceUnit * 0.052,
      Math.max(oneMmNorm * 1.6, Math.sqrt(tri.area) * 0.68)
    );
    const jr = Math.sqrt(shortRng()) * jitterMaxR;
    const jTheta = shortRng() * Math.PI * 2;
    const du = Math.cos(jTheta) * jr;
    const dv = Math.sin(jTheta) * jr;
    const domePull = (jr * jr) / (2 * Math.max(0.06, cranMeanR));

    let rx0 = irx + e1x * du + e2x * dv - rnx * domePull + rnx * (0.2 * oneMmNorm);
    let ry0 = iry + e1y * du + e2y * dv - rny * domePull + rny * (0.2 * oneMmNorm);
    let rz0 = irz + e1z * du + e2z * dv - rnz * domePull + rnz * (0.2 * oneMmNorm);

    const isAboveEarRoot = ry0 >= earCy + earRy * 0.72;
    if (
      projectOutsideMannequinSkin &&
      projectOutsideMannequinSkin(
        rx0,
        ry0,
        rz0,
        0.0011,
        _skinProjScratch,
        isAboveEarRoot
      )
    ) {
      rx0 = _skinProjScratch[0];
      ry0 = _skinProjScratch[1];
      rz0 = _skinProjScratch[2];
    }

    // Re-verify jittered dermal root never crossed into forehead, ear, or face
    if (isExcludedForeheadEarOrFace(rx0, ry0, rz0, tri.px, tri.py, tri.pz)) {
      continue;
    }

    // Recompute local outward normal smoothly around cranial dome at jittered root
    let lnx = rnx * 0.72 + ((rx0 - cranCx) / cranRx) * 0.28;
    let lny = rny * 0.72 + ((ry0 - cranCy) / cranRy) * 0.28;
    let lnz = rnz * 0.72 + ((rz0 - cranCz) / cranRz) * 0.28;
    const lnl = Math.hypot(lnx, lny, lnz) || 1;
    lnx /= lnl;
    lny /= lnl;
    lnz /= lnl;

    // Styled hair flow direction: blend solved 3D hair flow + texture flow + owning Macro-Lock root tangent
    const sfx = sampleFlowDirections[activePos * 3];
    const sfy = sampleFlowDirections[activePos * 3 + 1];
    const sfz = sampleFlowDirections[activePos * 3 + 2];

    let fx = sfx * (1 - texW) + tri.ftx * texW;
    let fy = sfy * (1 - texW) + tri.fty * texW;
    let fz = sfz * (1 - texW) + tri.ftz * texW;

    const lockId = triangleLockIds.length > tIdx ? triangleLockIds[tIdx] : -1;
    if (lockId >= 0 && lockId < locks.length) {
      const lk = locks[lockId];
      let ltx = lk.spineTangents[0];
      let lty = lk.spineTangents[1];
      let ltz = lk.spineTangents[2];
      if (fx * ltx + fy * lty + fz * ltz < 0) {
        ltx = -ltx;
        lty = -lty;
        ltz = -ltz;
      }
      fx = fx * 0.56 + ltx * 0.44;
      fy = fy * 0.56 + lty * 0.44;
      fz = fz * 0.56 + ltz * 0.44;
    }

    // Project flow onto local scalp tangent plane
    const fDotN = fx * lnx + fy * lny + fz * lnz;
    fx -= fDotN * lnx;
    fy -= fDotN * lny;
    fz -= fDotN * lnz;
    let fl = Math.hypot(fx, fy, fz);
    if (fl < 1e-5) {
      fx = e1x;
      fy = e1y;
      fz = e1z;
      fl = 1;
    } else {
      fx /= fl;
      fy /= fl;
      fz /= fl;
    }

    // Subtle natural follicular azimuth micro-variance (±7.5 deg) so short coverage doesn't look machine-combed
    const bx = lny * fz - lnz * fy;
    const by = lnz * fx - lnx * fz;
    const bz = lnx * fy - lny * fx;
    const yawJitter = (shortRng() - 0.5) * 0.26;
    const cosY = Math.cos(yawJitter);
    const sinY = Math.sin(yawJitter);
    let tx = fx * cosY + bx * sinY;
    let ty = fy * cosY + by * sinY;
    let tz = fz * cosY + bz * sinY;
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl;
    ty /= tl;
    tz /= tl;

    // Physical length: ~4.3..8.8 mm (median ~6.5 mm, strictly < 1.4 cm), smoothly tapered at supra-auricular & nape borders
    const lengthMm = (4.3 + 4.5 * shortRng()) * (0.54 + 0.46 * fade);
    const totalArcLen = lengthMm * oneMmNorm;
    const segStep = totalArcLen / segments;

    // Acute follicular emergence (16°..22° at root -> 4° shingled lay-down along styled flow)
    const elevRoot = 0.28 + 0.1 * shortRng();
    const elevTip = 0.065;

    rawPts[0] = rx0;
    rawPts[1] = ry0;
    rawPts[2] = rz0;

    let curX = rx0;
    let curY = ry0;
    let curZ = rz0;
    let curNx = lnx;
    let curNy = lny;
    let curNz = lnz;
    let curTx = tx;
    let curTy = ty;
    let curTz = tz;

    for (let p = 1; p < pointsPerStrand; p++) {
      const t = p / segments;
      const elev = elevRoot * (1 - smoothstep(0.0, 0.85, t)) + elevTip;
      const cosE = Math.cos(elev);
      const sinE = Math.sin(elev);

      let stepDx = curTx * cosE + curNx * sinE;
      let stepDy = curTy * cosE + curNy * sinE - 0.045 * t;
      let stepDz = curTz * cosE + curNz * sinE;
      const sdl = Math.hypot(stepDx, stepDy, stepDz) || 1;
      stepDx /= sdl;
      stepDy /= sdl;
      stepDz /= sdl;

      curX += stepDx * segStep;
      curY += stepDy * segStep;
      curZ += stepDz * segStep;

      if (
        projectOutsideMannequinSkin &&
        projectOutsideMannequinSkin(
          curX,
          curY,
          curZ,
          0.0013 + 0.0005 * t,
          _skinProjScratch,
          isAboveEarRoot
        )
      ) {
        curX = _skinProjScratch[0];
        curY = _skinProjScratch[1];
        curZ = _skinProjScratch[2];
      }

      rawPts[p * 3] = curX;
      rawPts[p * 3 + 1] = curY;
      rawPts[p * 3 + 2] = curZ;

      // Update local dome normal & transport flow tangent around convex skull curvature
      let nnx = lnx * 0.55 + ((curX - cranCx) / cranRx) * 0.45;
      let nny = lny * 0.55 + ((curY - cranCy) / cranRy) * 0.45;
      let nnz = lnz * 0.55 + ((curZ - cranCz) / cranRz) * 0.45;
      const nnl = Math.hypot(nnx, nny, nnz) || 1;
      curNx = nnx / nnl;
      curNy = nny / nnl;
      curNz = nnz / nnl;

      const td = curTx * curNx + curTy * curNy + curTz * curNz;
      let ntx = curTx - td * curNx;
      let nty = curTy - td * curNy;
      let ntz = curTz - td * curNz;
      const ntl = Math.hypot(ntx, nty, ntz);
      if (ntl > 1e-5) {
        curTx = ntx / ntl;
        curTy = nty / ntl;
        curTz = ntz / ntl;
      }
    }

    const outStrandIdx = startStrandOffset + emitted;
    // Finer underlayer caliber (~0.66x..0.78x of terminal long hair -> ~0.066..0.078 mm at 0.10 mm base caliber, never hitting 0.04 mm floor)
    strandWidthScales[outStrandIdx] = 0.66 + 0.12 * fade;

    const shadeJitter = 0.95 + 0.09 * shortRng();
    const rootCr = clamp(sampleCleanColors[activePos * 3] * shadeJitter, 0, 1);
    const rootCg = clamp(
      sampleCleanColors[activePos * 3 + 1] * shadeJitter,
      0,
      1
    );
    const rootCb = clamp(
      sampleCleanColors[activePos * 3 + 2] * shadeJitter,
      0,
      1
    );

    const isGuide = emitted % guideStride === 0;
    const strandIdRand = shortRng();
    const clumpId =
      lockId >= 0
        ? ((lockId * 7 + 1) % 997) / 997
        : ((candCellIdx[pick] * 13 + 3) % 997) / 997;

    finalizeStrandGeometryAndAttributes(
      outStrandIdx,
      0,
      isGuide,
      strandIdRand,
      clumpId,
      0,
      0,
      config.curlFrequency,
      false,
      isAboveEarRoot,
      pointsPerStrand,
      rawPts,
      lnx,
      lny,
      lnz,
      null,
      null,
      null,
      rootCr,
      rootCg,
      rootCb,
      Math.min(0.28, tri.cavity * 0.6),
      'rootOnly',
      volume,
      hitScratch,
      cloudOut
    );

    emitted++;
  }

  return emitted;
}

/**
 * Stage 4: Volumetric 3D Stylized Macro-Lock & Flow-Field Strand Generator.
 *
 * Dedicates 100% of `scalpBudget` to Stylized Macro-Locks (with an integrated Curved Intra-Lock
 * Basal Cushion Sub-Layer for seamless scalp coverage) or Volumetric Flow streamlines, plus an
 * additive short scalp coverage under-layer (`< 2 cm`, `~6.5 mm` median) from the hair mask and styling flow.
 */
export function traceStrandCloud(
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig
): TracedStrandCloud {
  return runStepsToCompletion(traceStrandCloudSteps(surface, volume, config));
}

/** Share of the trace progress given to strand emission; interior cleanup takes the rest. */
const TRACE_EMISSION_PROGRESS_SHARE = 0.8;

/**
 * Time-sliceable form of {@link traceStrandCloud}: yields its progress (`0..1`) between strands
 * and returns the same cloud. Draining it in one call is exactly `traceStrandCloud`.
 */
export function* traceStrandCloudSteps(
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  config: StrandTraceConfig
): ProgressSteps<TracedStrandCloud> {
  const rng = createRng(config.seed);
  const resolvedMethod = resolveGenerationMethod(volume, config);
  const safeRawCount = Number.isFinite(config.strandCount)
    ? config.strandCount
    : 6000;
  const requestedScalpCount = clamp(Math.round(safeRawCount), 10, 200000);

  const safeRawSegments = Number.isFinite(config.segments)
    ? config.segments
    : 18;
  const baseSegments = clamp(Math.round(safeRawSegments), 8, 256);
  const minMacroSegments =
    volume.semantics.resolvedHairstyle === 'shortMedium' ? 20 : 26;
  const segments =
    resolvedMethod === 'macroLocks'
      ? Math.max(baseSegments, minMacroSegments)
      : baseSegments;
  const pointsPerStrand = segments + 1;

  const {
    activeSampleIndices,
    cumulativeArea,
    totalActiveArea,
    sampleGroupIds,
  } = volume;

  if (activeSampleIndices.length === 0 || totalActiveArea <= 0) {
    return {
      strandCount: 0,
      pointsPerStrand,
      resolvedGenerationMethod: resolvedMethod,
      positions: new Float32Array(0),
      tangents: new Float32Array(0),
      sideVectors: new Float32Array(0),
      fiberNormals: new Float32Array(0),
      proxyNormals: new Float32Array(0),
      colors: new Float32Array(0),
      pointMeta: new Float32Array(0),
      strandGroupIds: new Uint8Array(0),
      strandGuideFlags: new Uint8Array(0),
      strandWidthScales: new Float32Array(0),
    };
  }

  // Partition active triangles into Scalp (`groupId = 0`) vs Facial (`1` mustache, `2` beard, `3` stubble, `4` eyebrows)
  // BEFORE buffer allocation so Scalp Hair gets 100% of `config.strandCount` and Facial Hair gets its own additive quotas!
  const scalpPosList: number[] = [];
  const scalpWeights: number[] = [];
  let scalpWeightSum = 0;
  const facialPosList: number[] = [];

  for (let i = 0; i < activeSampleIndices.length; i++) {
    const w =
      i === 0 ? cumulativeArea[0] : cumulativeArea[i] - cumulativeArea[i - 1];
    if (w <= 0) continue;
    const gid = sampleGroupIds[i];
    if (gid === 0) {
      scalpPosList.push(i);
      scalpWeightSum += w;
      scalpWeights.push(scalpWeightSum);
    } else {
      facialPosList.push(i);
    }
  }

  const scalpBudget = scalpWeightSum > 0 ? requestedScalpCount : 0;
  const shortUnderlayerRatio = clamp(
    config.scalpUnderlayerRatio ?? 0.3,
    0,
    0.55
  );
  const shortScalpBudget =
    scalpBudget > 0 &&
    shortUnderlayerRatio > 0.005 &&
    !volume.semantics.isCustomRootPoints &&
    volume.zoneTriangleCounts.excludedSkin > 0
      ? Math.round(scalpBudget * clamp(shortUnderlayerRatio * 3.4, 0, 1.35))
      : 0;
  const facialQuotas = computeFacialHairBudget(facialPosList, volume, config);
  const strandCount = scalpBudget + shortScalpBudget + facialQuotas.total;

  if (strandCount <= 0) {
    return {
      strandCount: 0,
      pointsPerStrand,
      resolvedGenerationMethod: resolvedMethod,
      positions: new Float32Array(0),
      tangents: new Float32Array(0),
      sideVectors: new Float32Array(0),
      fiberNormals: new Float32Array(0),
      proxyNormals: new Float32Array(0),
      colors: new Float32Array(0),
      pointMeta: new Float32Array(0),
      strandGroupIds: new Uint8Array(0),
      strandGuideFlags: new Uint8Array(0),
      strandWidthScales: new Float32Array(0),
    };
  }

  const totalPoints = strandCount * pointsPerStrand;
  const positions = new Float32Array(totalPoints * 3);
  const tangents = new Float32Array(totalPoints * 3);
  const sideVectors = new Float32Array(totalPoints * 3);
  const fiberNormals = new Float32Array(totalPoints * 3);
  const proxyNormals = new Float32Array(totalPoints * 3);
  const colors = new Float32Array(totalPoints * 3);
  const pointMeta = new Float32Array(totalPoints * 3);
  const strandGroupIds = new Uint8Array(strandCount);
  const strandGuideFlags = new Uint8Array(strandCount);
  const strandWidthScales = new Float32Array(strandCount).fill(1.0);

  const cloudOut = {
    positions,
    tangents,
    sideVectors,
    fiberNormals,
    proxyNormals,
    colors,
    pointMeta,
    strandGroupIds,
    strandGuideFlags,
    strandWidthScales,
  };

  const hitScratch: NearestSurfaceQuery = {
    px: 0,
    py: 0,
    pz: 0,
    pnx: 0,
    pny: 1,
    pnz: 0,
    fgx: 0,
    fgy: -1,
    fgz: 0,
    ftx: 0,
    fty: -1,
    ftz: 0,
    cr: 0.3,
    cg: 0.2,
    cb: 0.15,
    cavity: 0,
    distSq: 0,
    groupId: 0,
  };

  let written = 0;
  // Maps one emission pass (`budget` strands starting at `written`) into the overall progress
  const emissionPass = (steps: ProgressSteps<number>, budget: number) =>
    scaleStepProgress(
      steps,
      (written / strandCount) * TRACE_EMISSION_PROGRESS_SHARE,
      (budget / strandCount) * TRACE_EMISSION_PROGRESS_SHARE
    );

  // 1. Scalp Hair Generation (100% dedicated to Stylized Macro-Locks + Curved Intra-Lock Basal Cushion, or Flow Field)
  if (scalpBudget > 0) {
    const underfillRatio = clamp(config.underfillRefinement ?? 0, 0, 1);
    const refillTarget =
      underfillRatio > 0.005 && scalpBudget > 32 && scalpPosList.length > 0
        ? Math.min(Math.round(scalpBudget * 0.24 * underfillRatio), 3200)
        : 0;
    const primaryScalpBudget =
      refillTarget > 0 ? Math.max(16, scalpBudget - refillTarget) : scalpBudget;

    if (
      resolvedMethod === 'macroLocks' &&
      volume.macroLocks.locks.length > 0
    ) {
      written += yield* emissionPass(
        expandMacroLockStrandsSteps(
          volume.macroLocks.locks,
          primaryScalpBudget,
          written,
          pointsPerStrand,
          config,
          surface,
          volume,
          rng,
          hitScratch,
          strandWidthScales,
          cloudOut
        ),
        primaryScalpBudget
      );
    } else {
      written += yield* emissionPass(
        traceFlowFieldSubsetSteps(
          new Uint32Array(scalpPosList),
          new Float64Array(scalpWeights),
          scalpWeightSum,
          primaryScalpBudget,
          written,
          pointsPerStrand,
          surface,
          volume,
          config,
          rng,
          hitScratch,
          cloudOut
        ),
        primaryScalpBudget
      );
    }

    // 1b. Opt-in Residual Surface Underfill Refiner + Inner Cavity Culling (inspired by any-hair residual_refiner):
    //     Detects exterior head_hair triangles with sparse strand coverage while rejecting inward-facing occluded cavities.
    const refillBudget = scalpBudget - written;
    if (refillTarget > 0 && refillBudget > 0 && scalpPosList.length > 0) {
      const cellSize = Math.max(0.018, volume.semantics.faceUnit * 0.062);
      const invCell = 1 / cellSize;
      const voxelDensity = new Map<number, number>();
      for (let s = 0; s < written; s++) {
        const sBase = s * pointsPerStrand * 3;
        for (let p = 1; p < pointsPerStrand; p++) {
          const idx = sBase + p * 3;
          const hk = hashClumpCell(
            Math.floor(positions[idx] * invCell),
            Math.floor(positions[idx + 1] * invCell),
            Math.floor(positions[idx + 2] * invCell)
          );
          voxelDensity.set(hk, (voxelDensity.get(hk) ?? 0) + 1);
        }
      }

      const [cranCx, cranCy, cranCz] = volume.semantics.craniumCenter;
      const [noseX] = volume.semantics.noseTip;
      const [earCx] = volume.semantics.earCenter;
      const chinY = volume.semantics.chinY;
      const samples = surface.samples;

      const refillPosList: number[] = [];
      const refillCumWeights: number[] = [];
      let refillWeightSum = 0;

      for (let k = 0; k < scalpPosList.length; k++) {
        const activePos = scalpPosList[k];
        const tri = samples[activeSampleIndices[activePos]];

        // Inner Cavity Culling: reject deep occluded crevices and inward-facing underside lock walls
        if (tri.cavity > 0.66) continue;
        if (tri.py > chinY) {
          const rx = tri.px - cranCx;
          const ry = tri.py - cranCy;
          const rz = tri.pz - cranCz;
          const rLen = Math.hypot(rx, ry, rz) || 1;
          const radialDot =
            (tri.pnx * rx + tri.pny * ry + tri.pnz * rz) / rLen;
          if (radialDot < -0.22) continue;
        }

        const cx = Math.floor(tri.px * invCell);
        const cy = Math.floor(tri.py * invCell);
        const cz = Math.floor(tri.pz * invCell);
        let localCount = 0;
        for (let dz = -1; dz <= 1; dz++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const cnt = voxelDensity.get(
                hashClumpCell(cx + dx, cy + dy, cz + dz)
              );
              if (cnt !== undefined) {
                localCount +=
                  dx === 0 && dy === 0 && dz === 0 ? cnt : cnt * 0.35;
              }
            }
          }
        }

        if (localCount >= 18) continue;

        const underfillFactor = Math.pow(1 / (1 + localCount * 0.48), 2.1);
        const isLateralSilhouette =
          Math.abs(tri.px - noseX) > earCx * 0.62 && tri.py > chinY;
        const w =
          tri.area *
          (1 - tri.cavity * 0.72) *
          underfillFactor *
          (isLateralSilhouette ? 1.45 : 1.0);
        if (w <= 1e-10) continue;

        refillPosList.push(activePos);
        refillWeightSum += w;
        refillCumWeights.push(refillWeightSum);
      }

      const refillConfig: StrandTraceConfig = {
        ...config,
        silhouetteLock: Math.min(0.96, config.silhouetteLock + 0.14),
      };

      if (refillWeightSum > 1e-9 && refillPosList.length > 0) {
        written += yield* emissionPass(
          traceFlowFieldSubsetSteps(
            new Uint32Array(refillPosList),
            new Float64Array(refillCumWeights),
            refillWeightSum,
            refillBudget,
            written,
            pointsPerStrand,
            surface,
            volume,
            refillConfig,
            rng,
            hitScratch,
            cloudOut
          ),
          refillBudget
        );
      } else {
        written += yield* emissionPass(
          traceFlowFieldSubsetSteps(
            new Uint32Array(scalpPosList),
            new Float64Array(scalpWeights),
            scalpWeightSum,
            refillBudget,
            written,
            pointsPerStrand,
            surface,
            volume,
            config,
            rng,
            hitScratch,
            cloudOut
          ),
          refillBudget
        );
      }
    }

    // 1c. Additive Short Scalp Coverage Under-Layer (`groupId = 0`, `< 2 cm`, `~6.5 mm` median, `~0.06 mm` caliber):
    //     Fills dermal scalp coverage from the active hair mask & styled flow with smooth supra-auricular & occipital nape fades,
    //     strictly excluding forehead, ears, and facial zones while keeping 100% of long-lock silhouette & PRNG invariance.
    if (shortScalpBudget > 0) {
      written += yield* emissionPass(
        traceScalpShortCoverageLayerSteps(
          shortScalpBudget,
          written,
          pointsPerStrand,
          surface,
          volume,
          config,
          hitScratch,
          strandWidthScales,
          cloudOut
        ),
        shortScalpBudget
      );
    }
  }

  // 2. Dedicated Biometric Facial Hair Generation (Mustache `groupId = 1`, Beard `groupId = 2`, Stubble `3`, Eyebrows `4`)
  //    Uses independent additive quotas & per-zone PRNGs so facial vegetation never steals curves from or mutates Scalp Hair!
  if (facialQuotas.total > 0 && facialPosList.length > 0) {
    written += yield* emissionPass(
      generateFacialHairStrandsSteps(
        new Uint32Array(facialPosList),
        facialQuotas,
        written,
        pointsPerStrand,
        surface,
        volume,
        config,
        hitScratch,
        cloudOut
      ),
      facialQuotas.total
    );
  }

  const rawCloud: TracedStrandCloud = {
    strandCount: written,
    pointsPerStrand,
    resolvedGenerationMethod: resolvedMethod,
    positions:
      written === strandCount
        ? positions
        : positions.subarray(0, written * pointsPerStrand * 3),
    tangents:
      written === strandCount
        ? tangents
        : tangents.subarray(0, written * pointsPerStrand * 3),
    sideVectors:
      written === strandCount
        ? sideVectors
        : sideVectors.subarray(0, written * pointsPerStrand * 3),
    fiberNormals:
      written === strandCount
        ? fiberNormals
        : fiberNormals.subarray(0, written * pointsPerStrand * 3),
    proxyNormals:
      written === strandCount
        ? proxyNormals
        : proxyNormals.subarray(0, written * pointsPerStrand * 3),
    colors:
      written === strandCount
        ? colors
        : colors.subarray(0, written * pointsPerStrand * 3),
    pointMeta:
      written === strandCount
        ? pointMeta
        : pointMeta.subarray(0, written * pointsPerStrand * 3),
    strandGroupIds:
      written === strandCount
        ? strandGroupIds
        : strandGroupIds.subarray(0, written),
    strandGuideFlags:
      written === strandCount
        ? strandGuideFlags
        : strandGuideFlags.subarray(0, written),
    strandWidthScales:
      written === strandCount
        ? strandWidthScales
        : strandWidthScales.subarray(0, written),
  };

  if (config.autoCleanInterior ?? true) {
    return yield* scaleStepProgress(
      cleanInteriorMeshStrandsSteps(surface, volume, rawCloud),
      TRACE_EMISSION_PROGRESS_SHARE,
      1 - TRACE_EMISSION_PROGRESS_SHARE
    );
  }
  return rawCloud;
}
