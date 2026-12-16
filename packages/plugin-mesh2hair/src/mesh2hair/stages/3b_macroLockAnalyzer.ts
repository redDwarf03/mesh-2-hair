import * as THREE from 'three';
import { runStepsToCompletion, type ProgressSteps } from '../incremental';
import type {
  AnalyzedSurface,
  ExtractedMacroLock,
  FacialSemanticAnalysis,
  MacroLockDecomposition,
  RigidCuffAnchor,
  SurfaceSample,
} from '../types';

// Harmonious muted studio palette inspired by @uni15g procedural macro-lock visualization
const LOCK_PREVIEW_PALETTE: [number, number, number][] = [
  [0.84, 0.48, 0.58], // dusty rose
  [0.48, 0.72, 0.54], // sage olive
  [0.54, 0.56, 0.82], // periwinkle lavender
  [0.88, 0.62, 0.42], // warm apricot
  [0.42, 0.74, 0.76], // muted teal
  [0.78, 0.52, 0.76], // orchid plum
  [0.74, 0.76, 0.44], // chartreuse moss
  [0.86, 0.46, 0.44], // coral terracotta
  [0.48, 0.66, 0.86], // cerulean slate
  [0.84, 0.72, 0.48], // ochre sand
];

const GRID_BUCKETS = 16384;
const GRID_MASK = GRID_BUCKETS - 1;

function hashGrid3D(ix: number, iy: number, iz: number): number {
  return (
    (Math.imul(ix, 73856093) ^
      Math.imul(iy, 19349663) ^
      Math.imul(iz, 83492791)) &
    GRID_MASK
  );
}

function smoothstepMacro(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0 || 1e-6)));
  return t * t * (3 - 2 * t);
}

/**
 * Exact closest point on 3D triangle (A, B, C) to query point P (zero heap allocations).
 */
function closestPointOnTriangle(
  px: number,
  py: number,
  pz: number,
  s: SurfaceSample,
  out: Float64Array
): number {
  const ax = s.ax,
    ay = s.ay,
    az = s.az;
  const bx = s.bx,
    by = s.by,
    bz = s.bz;
  const cx = s.cx,
    cy = s.cy,
    cz = s.cz;

  const abx = bx - ax,
    aby = by - ay,
    abz = bz - az;
  const acx = cx - ax,
    acy = cy - ay,
    acz = cz - az;
  const apx = px - ax,
    apy = py - ay,
    apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    out[0] = ax;
    out[1] = ay;
    out[2] = az;
    return apx * apx + apy * apy + apz * apz;
  }

  const bpx = px - bx,
    bpy = py - by,
    bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    out[0] = bx;
    out[1] = by;
    out[2] = bz;
    return bpx * bpx + bpy * bpy + bpz * bpz;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3 || 1);
    const qx = ax + v * abx;
    const qy = ay + v * aby;
    const qz = az + v * abz;
    out[0] = qx;
    out[1] = qy;
    out[2] = qz;
    const dx = px - qx,
      dy = py - qy,
      dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const cpx = px - cx,
    cpy = py - cy,
    cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    out[0] = cx;
    out[1] = cy;
    out[2] = cz;
    return cpx * cpx + cpy * cpy + cpz * cpz;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6 || 1);
    const qx = ax + w * acx;
    const qy = ay + w * acy;
    const qz = az + w * acz;
    out[0] = qx;
    out[1] = qy;
    out[2] = qz;
    const dx = px - qx,
      dy = py - qy,
      dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6) || 1);
    const qx = bx + w * (cx - bx);
    const qy = by + w * (cy - by);
    const qz = bz + w * (cz - bz);
    out[0] = qx;
    out[1] = qy;
    out[2] = qz;
    const dx = px - qx,
      dy = py - qy,
      dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const denom = 1 / (va + vb + vc || 1);
  const v = vb * denom;
  const w = vc * denom;
  const qx = ax + abx * v + acx * w;
  const qy = ay + aby * v + acy * w;
  const qz = az + abz * v + acz * w;
  out[0] = qx;
  out[1] = qy;
  out[2] = qz;
  const dx = px - qx,
    dy = py - qy,
    dz = pz - qz;
  return dx * dx + dy * dy + dz * dz;
}

interface RawTracedLock {
  /** 3D points from root to tip: length nPts * 3 */
  pts: Float32Array;
  /** Owning scalp triangle index (0..M-1) per point: length nPts */
  triIndices: Int32Array;
  nPts: number;
  arcLength: number;
}

/**
 * Stage 3b: Flow-Directed Surface-Constrained Macro-Lock Engine (`Пряди -> Длина -> Детали`).
 *
 * Works identically on both long S-curved hairstyles (`gitl hair.glb`) and
 * multi-tuft swept-back short/medium hairstyles (`Tripo-raw-head-hair-beard.glb`):
 * 1. Refines per-triangle lock tangent flow using:
 *    - Open free-hanging ribbon boundary edges (so narrow face-framing S-locks track 100% of their curve), AND
 *    - Length-adaptive Behind-the-Ear Tuck boundary & multi-ring temple diffusion (`закладывание за ухо`):
 *      hair NEVER crashes dead-end into or lays over an exposed ear cutout; on long below-neck hair it curves
 *      diagonally around and behind the ear into the posterior hair column, while on short nape-length haircuts
 *      temple locks sweep backward behind the upper-rear ear margin and terminate naturally there.
 * 2. Traces bidirectional surface-projected streamlines (`-flow` upstream to exact hairline/parting root,
 *    `+flow` downstream to sculpted lock tip) supporting swept-back pompadours (`от лба назад`).
 * 3. Partitions 100% of active scalp triangles onto `locks[0..K-1]` and smooths per-station dermal root spines.
 */
export function extractMacroLocks(
  surface: AnalyzedSurface,
  semantics: FacialSemanticAnalysis,
  activeSampleIndices: Uint32Array,
  sampleGroupIds: Uint8Array,
  inferredRootPositions: Float32Array,
  sampleCleanColors: Float32Array,
  sampleFlowDirections?: Float32Array,
  activeTriangleMask?: Uint8Array,
  cranialPolarityDirections?: Float32Array,
  dermalUnderlayerMask?: Uint8Array,
  templeUnderlayerFill = 0.85,
  cuffAnchors?: RigidCuffAnchor[],
  detachedHairMask?: Uint8Array,
  isEmptyExteriorAirBetween?: (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number
  ) => boolean
): MacroLockDecomposition {
  return runStepsToCompletion(
    extractMacroLocksSteps(
      surface,
      semantics,
      activeSampleIndices,
      sampleGroupIds,
      inferredRootPositions,
      sampleCleanColors,
      sampleFlowDirections,
      activeTriangleMask,
      cranialPolarityDirections,
      dermalUnderlayerMask,
      templeUnderlayerFill,
      cuffAnchors,
      detachedHairMask,
      isEmptyExteriorAirBetween,
    )
  );
}

/**
 * Time-sliceable form of {@link extractMacroLocks}: yields between vertices, passes and locks
 * (progress `0`, no estimate) and returns the same decomposition.
 */
export function* extractMacroLocksSteps(
  surface: AnalyzedSurface,
  semantics: FacialSemanticAnalysis,
  activeSampleIndices: Uint32Array,
  sampleGroupIds: Uint8Array,
  inferredRootPositions: Float32Array,
  sampleCleanColors: Float32Array,
  sampleFlowDirections?: Float32Array,
  activeTriangleMask?: Uint8Array,
  cranialPolarityDirections?: Float32Array,
  dermalUnderlayerMask?: Uint8Array,
  templeUnderlayerFill = 0.85,
  cuffAnchors?: RigidCuffAnchor[],
  detachedHairMask?: Uint8Array,
  isEmptyExteriorAirBetween?: (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number
  ) => boolean
): ProgressSteps<MacroLockDecomposition> {
  const { samples, totalTriangles, triWeldedIndices, weldedPositions } =
    surface;
  const WN = weldedPositions.length / 3;
  const triangleLockIds = new Int32Array(totalTriangles).fill(-1);

  if (WN === 0 || activeSampleIndices.length === 0) {
    return { locks: [], triangleLockIds };
  }

  // Collect active outer sculpted scalp triangles (groupId === 0, excluding bare dermal underlayer skin)
  const scalpActivePosList: number[] = [];
  for (let i = 0; i < activeSampleIndices.length; i++) {
    if ((i & 4095) === 0) yield 0;
    if (sampleGroupIds[i] !== 0) continue;
    const tIdx = activeSampleIndices[i];
    if (dermalUnderlayerMask && dermalUnderlayerMask[tIdx] === 1) continue;
    scalpActivePosList.push(i);
  }

  const M = scalpActivePosList.length;
  if (M === 0) {
    return { locks: [], triangleLockIds };
  }

  const scalpActivePos = new Uint32Array(scalpActivePosList);
  const scalpTriIdx = new Uint32Array(M);
  for (let m = 0; m < M; m++) {
    if ((m & 2047) === 0) yield 0;
    scalpTriIdx[m] = activeSampleIndices[scalpActivePos[m]];
  }

  const [noseX, , noseZ] = semantics.noseTip;
  const {
    chinY,
    browY,
    foreheadHairlineY,
    faceUnit,
    craniumCenter,
    craniumRadii,
    earCenter,
    earRadii,
  } = semantics;
  const [cranCx, cranCy, cranCz] = craniumCenter;
  const [cranRx, cranRy, cranRz] = craniumRadii;
  const [earCx, earCy, earCz] = earCenter;
  const [earRx, earRy, earRz] = earRadii;
  const templeFill = THREE.MathUtils.clamp(templeUnderlayerFill, 0, 1);

  // Gender-neutral hairstyle length heuristic (based on actual posterior hair vertical span relative to chin/neck):
  // - Long below-neck hair (`ниже шеи`, male or female, e.g. `gitl hair.glb`) -> `earTuckLengthFactor ≈ 1.0`
  // - Short nape-length cut (`по затылок`, e.g. `Tripo`) -> `earTuckLengthFactor ≈ 0.08..0.25`
  const isDetachedM = new Uint8Array(M);
  let detachedCount = 0;
  let scalpMinY = Infinity;
  let scalpMaxY = -Infinity;
  let posteriorScalpMinY = Infinity;
  let lateralAttachedMinY = Infinity;
  for (let m = 0; m < M; m++) {
    if ((m & 2047) === 0) yield 0;
    const t = scalpTriIdx[m];
    const s = samples[t];
    if (detachedHairMask && detachedHairMask[t] === 1) {
      isDetachedM[m] = 1;
      detachedCount++;
    }
    if (s.py < scalpMinY) scalpMinY = s.py;
    if (s.py > scalpMaxY) scalpMaxY = s.py;
    if (s.pz <= noseZ - faceUnit * 0.28 && s.py < posteriorScalpMinY) {
      posteriorScalpMinY = s.py;
    }
    if (
      !isDetachedM[m] &&
      Math.abs(s.px - noseX) >= cranRx * 0.42 &&
      s.pz >= earCz - earRz * 1.6 &&
      s.py < lateralAttachedMinY
    ) {
      lateralAttachedMinY = s.py;
    }
  }
  const hasDetachedBraidOrTail = detachedCount > Math.max(8, M * 0.035);
  const templeIsShortSwept =
    hasDetachedBraidOrTail &&
    (!Number.isFinite(lateralAttachedMinY) ||
      lateralAttachedMinY > chinY + faceUnit * 0.04);
  const refPosteriorMinY = Number.isFinite(posteriorScalpMinY)
    ? posteriorScalpMinY
    : scalpMinY;
  const drapeBelowChinUnits =
    (chinY - refPosteriorMinY) / Math.max(0.05, faceUnit);
  const earTuckLengthFactor = smoothstepMacro(-0.08, 0.52, drapeBelowChinUnits);

  // Mark welded vertices touching keyed bare-skin triangles so chroma hairlines are distinguished from free ribbons
  const vertTouchesKeyed = new Uint8Array(WN);
  if (activeTriangleMask) {
    for (let t = 0; t < totalTriangles; t++) {
      if (activeTriangleMask[t] === 0) {
        vertTouchesKeyed[triWeldedIndices[t * 3]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 1]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 2]] = 1;
      }
    }
  } else {
    const isScalpTri = new Uint8Array(totalTriangles);
    for (let m = 0; m < M; m++) isScalpTri[scalpTriIdx[m]] = 1;
    for (let t = 0; t < totalTriangles; t++) {
      if (!isScalpTri[t] && samples[t].greenScore > 0.12) {
        vertTouchesKeyed[triWeldedIndices[t * 3]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 1]] = 1;
        vertTouchesKeyed[triWeldedIndices[t * 3 + 2]] = 1;
      }
    }
  }

  // Build welded-vertex -> incident scalp triangles CSR table
  const vertCounts = new Uint32Array(WN);
  for (let m = 0; m < M; m++) {
    if ((m & 2047) === 0) yield 0;
    const t = scalpTriIdx[m];
    vertCounts[triWeldedIndices[t * 3]]++;
    vertCounts[triWeldedIndices[t * 3 + 1]]++;
    vertCounts[triWeldedIndices[t * 3 + 2]]++;
  }
  const vertOffsets = new Uint32Array(WN + 1);
  for (let w = 0; w < WN; w++) {
    if ((w & 4095) === 0) yield 0;
    vertOffsets[w + 1] = vertOffsets[w] + vertCounts[w];
  }
  const vertScalpTris = new Uint32Array(vertOffsets[WN]);
  vertCounts.fill(0);
  for (let m = 0; m < M; m++) {
    if ((m & 2047) === 0) yield 0;
    const t = scalpTriIdx[m];
    for (let k = 0; k < 3; k++) {
      const w = triWeldedIndices[t * 3 + k];
      vertScalpTris[vertOffsets[w] + vertCounts[w]++] = m;
    }
  }

  // Detect boundary edges of the active scalp mesh (`count === 1` among scalp triangles)
  const edgeMap = new Map<number, number>(); // key -> first scalp tri m (or -2 if shared by >= 2 tris)
  for (let m = 0; m < M; m++) {
    if ((m & 2047) === 0) yield 0;
    const t = scalpTriIdx[m];
    const w0 = triWeldedIndices[t * 3];
    const w1 = triWeldedIndices[t * 3 + 1];
    const w2 = triWeldedIndices[t * 3 + 2];
    const pairs: [number, number][] = [
      [w0, w1],
      [w1, w2],
      [w2, w0],
    ];
    for (let p = 0; p < 3; p++) {
      let a = pairs[p][0];
      let b = pairs[p][1];
      if (a === b) continue;
      if (a > b) {
        const tmp = a;
        a = b;
        b = tmp;
      }
      const key = a * WN + b;
      const prev = edgeMap.get(key);
      if (prev === undefined) {
        edgeMap.set(key, m);
      } else if (prev >= 0 && prev !== m) {
        edgeMap.set(key, -2);
      }
    }
  }

  // Compute initial per-scalp-triangle directed lock flow (root -> tip)
  let lockFlow = new Float32Array(M * 3);
  const ribbonBoundaryDir = new Float32Array(M * 3);
  const hasRibbonBoundary = new Uint8Array(M);

  for (let m = 0; m < M; m++) {
    if ((m & 511) === 0) yield 0;
    const aPos = scalpActivePos[m];
    const s = samples[scalpTriIdx[m]];
    const bfx = sampleFlowDirections ? sampleFlowDirections[aPos * 3] : s.fgx;
    const bfy = sampleFlowDirections
      ? sampleFlowDirections[aPos * 3 + 1]
      : s.fgy;
    const bfz = sampleFlowDirections
      ? sampleFlowDirections[aPos * 3 + 2]
      : s.fgz;

    let uvx = s.ftx;
    let uvy = s.fty;
    let uvz = s.ftz;
    if (uvx * bfx + uvy * bfy + uvz * bfz < 0) {
      uvx = -uvx;
      uvy = -uvy;
      uvz = -uvz;
    }

    const flowBaseW = semantics.isCustomRootPoints ? 0.86 : 0.68;
    const flowUvW = 1 - flowBaseW;
    let fx = bfx * flowBaseW + uvx * flowUvW;
    let fy = bfy * flowBaseW + uvy * flowUvW;
    let fz = bfz * flowBaseW + uvz * flowUvW;

    // Project onto smooth proxy tangent plane
    const fDotN = fx * s.pnx + fy * s.pny + fz * s.pnz;
    fx -= fDotN * s.pnx;
    fy -= fDotN * s.pny;
    fz -= fDotN * s.pnz;
    const fl = Math.hypot(fx, fy, fz);
    if (fl > 1e-5) {
      lockFlow[m * 3] = fx / fl;
      lockFlow[m * 3 + 1] = fy / fl;
      lockFlow[m * 3 + 2] = fz / fl;
    } else {
      lockFlow[m * 3] = bfx;
      lockFlow[m * 3 + 1] = bfy;
      lockFlow[m * 3 + 2] = bfz;
    }
    // On detached hanging braid lobes & brush tails, orient root-to-tip flow consistently downward while preserving diagonal weave azimuth
    if (
      isDetachedM[m] === 1 &&
      s.py < earCy + earRy * 0.55 &&
      lockFlow[m * 3 + 1] > 0.12
    ) {
      lockFlow[m * 3] = -lockFlow[m * 3];
      lockFlow[m * 3 + 1] = -lockFlow[m * 3 + 1];
      lockFlow[m * 3 + 2] = -lockFlow[m * 3 + 2];
    }
  }

  // 1. Accumulate exact free-hanging open ribbon boundary tangents (locks S-curved cards like cheek tendrils 100% onto their ribbon)
  // 2. Simultaneously collect chroma-keyed Temple & Ear-Cutout boundary tangents + inward hair-domain cushion
  //    so temple/supra-auricular locks NEVER crash dead-end into or step across an exposed ear cutout!
  const earCutoutDir = new Float32Array(M * 3);
  const earCutoutWeight = new Float32Array(M);
  const hasEarCutoutBoundary = new Uint8Array(M);

  edgeMap.forEach((ownerM, key) => {
    if (ownerM < 0) return;
    const b = key % WN;
    const a = (key - b) / WN;
    const ax = weldedPositions[a * 3];
    const ay = weldedPositions[a * 3 + 1];
    const az = weldedPositions[a * 3 + 2];
    const bx = weldedPositions[b * 3];
    const by = weldedPositions[b * 3 + 1];
    const bz = weldedPositions[b * 3 + 2];

    let ex = bx - ax;
    let ey = by - ay;
    let ez = bz - az;
    const el = Math.hypot(ex, ey, ez);
    if (el < 1e-5) return;
    ex /= el;
    ey /= el;
    ez /= el;

    if (!vertTouchesKeyed[a] && !vertTouchesKeyed[b]) {
      const fx = lockFlow[ownerM * 3];
      const fy = lockFlow[ownerM * 3 + 1];
      const fz = lockFlow[ownerM * 3 + 2];
      const dot = ex * fx + ey * fy + ez * fz;
      if (dot < -0.08 || (Math.abs(dot) <= 0.08 && ey > 0)) {
        ex = -ex;
        ey = -ey;
        ez = -ez;
      }

      ribbonBoundaryDir[ownerM * 3] += ex * el;
      ribbonBoundaryDir[ownerM * 3 + 1] += ey * el;
      ribbonBoundaryDir[ownerM * 3 + 2] += ez * el;
      hasRibbonBoundary[ownerM] = 1;
      return;
    }

    // Keyed skin boundary edge: check if it lies along the lateral temple / supra-auricular / retro-auricular ear cutout!
    if (semantics.isCustomRootPoints) return;
    const mx = 0.5 * (ax + bx);
    const my = 0.5 * (ay + by);
    const mz = 0.5 * (az + bz);
    const sideSign = mx >= noseX ? 1 : -1;
    const hasSideEar =
      sideSign >= 0
        ? (semantics.hasExposedRightEar ?? true)
        : (semantics.hasExposedLeftEar ?? true);
    if (!hasSideEar) return;

    const absDx = Math.abs(mx - noseX);
    if (
      absDx < cranRx * 0.42 ||
      my < earCy - earRy * 1.25 ||
      my > foreheadHairlineY + faceUnit * 0.03 ||
      mz > noseZ - faceUnit * 0.34 ||
      mz < earCz - earRz * 1.85
    ) {
      return;
    }

    // Monotonic behind-the-ear boundary tangent orientation along temple -> ear arch -> retro-auricular sulcus:
    // - In front of / over the ear arch (`mz >= earCz - earRz * 0.72`): always progress BACKWARD (`ez < 0`), even where the arch rises upward over the helix!
    // - Behind the ear (`mz < earCz - earRz * 0.72`): always progress DOWNWARD (`ey < 0`) into the back hair column!
    const isBehindEarArch = mz < earCz - earRz * 0.72;
    if (isBehindEarArch ? ey > 0 : ez > 0) {
      ex = -ex;
      ey = -ey;
      ez = -ez;
    }

    // Add ~24% inward hair-domain normal cushion (pointing from the cutout edge into `ownerM`'s interior, away from the ear)
    // so discrete surface steps glide smoothly inside the hair sheet around the convex ear arch without stepping into the hole!
    const sTri = samples[scalpTriIdx[ownerM]];
    let inX = sTri.px - mx;
    let inY = sTri.py - my;
    let inZ = sTri.pz - mz;
    // Also bias away from the 3D ear center
    const earWorldX = noseX + sideSign * earCx;
    inX = inX * 0.65 + (mx - earWorldX) * 0.35;
    inY = inY * 0.65 + (my - earCy) * 0.35;
    inZ = inZ * 0.65 + (mz - earCz) * 0.35;
    const inDotE = inX * ex + inY * ey + inZ * ez;
    inX -= inDotE * ex;
    inY -= inDotE * ey;
    inZ -= inDotE * ez;
    const inDotN = inX * sTri.pnx + inY * sTri.pny + inZ * sTri.pnz;
    inX -= inDotN * sTri.pnx;
    inY -= inDotN * sTri.pny;
    inZ -= inDotN * sTri.pnz;
    const inL = Math.hypot(inX, inY, inZ);
    if (inL > 1e-5) {
      inX /= inL;
      inY /= inL;
      inZ /= inL;
      // Only add inward cushion if it doesn't push forward (+Z) toward the face
      const cushion = inZ > 0.25 ? 0.08 : 0.24;
      ex = ex * (1 - cushion) + inX * cushion;
      ey = ey * (1 - cushion) + inY * cushion;
      ez = ez * (1 - cushion) + inZ * cushion;
    }

    const eDotN = ex * sTri.pnx + ey * sTri.pny + ez * sTri.pnz;
    ex -= eDotN * sTri.pnx;
    ey -= eDotN * sTri.pny;
    ez -= eDotN * sTri.pnz;
    const eNorm = Math.hypot(ex, ey, ez);
    if (eNorm < 1e-5) return;
    ex /= eNorm;
    ey /= eNorm;
    ez /= eNorm;

    earCutoutDir[ownerM * 3] += ex * el;
    earCutoutDir[ownerM * 3 + 1] += ey * el;
    earCutoutDir[ownerM * 3 + 2] += ez * el;
    hasEarCutoutBoundary[ownerM] = 1;
  });

  // Blend open ribbon boundary alignment across boundary & 1-ring interior strip triangles
  for (let m = 0; m < M; m++) {
    if ((m & 511) === 0) yield 0;
    let rx = ribbonBoundaryDir[m * 3];
    let ry = ribbonBoundaryDir[m * 3 + 1];
    let rz = ribbonBoundaryDir[m * 3 + 2];
    let blendWeight = hasRibbonBoundary[m] ? 0.76 : 0;

    if (!hasRibbonBoundary[m]) {
      const t = scalpTriIdx[m];
      const s = samples[t];
      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
          const nb = vertScalpTris[ptr];
          if (!hasRibbonBoundary[nb]) continue;
          const snb = samples[scalpTriIdx[nb]];
          if (s.pnx * snb.pnx + s.pny * snb.pny + s.pnz * snb.pnz < 0.4) {
            continue;
          }
          rx += ribbonBoundaryDir[nb * 3];
          ry += ribbonBoundaryDir[nb * 3 + 1];
          rz += ribbonBoundaryDir[nb * 3 + 2];
        }
      }
      if (rx * rx + ry * ry + rz * rz > 1e-9) {
        blendWeight = 0.52;
        hasRibbonBoundary[m] = 2; // 1-ring adjacent to open ribbon edge
      }
    }

    if (blendWeight > 0) {
      const rl = Math.hypot(rx, ry, rz);
      if (rl > 1e-5) {
        rx /= rl;
        ry /= rl;
        rz /= rl;
        const fx = lockFlow[m * 3];
        const fy = lockFlow[m * 3 + 1];
        const fz = lockFlow[m * 3 + 2];
        if (rx * fx + ry * fy + rz * fz < 0) {
          rx = -rx;
          ry = -ry;
          rz = -rz;
        }
        const s = samples[scalpTriIdx[m]];
        let mx = fx * (1 - blendWeight) + rx * blendWeight;
        let my = fy * (1 - blendWeight) + ry * blendWeight;
        let mz = fz * (1 - blendWeight) + rz * blendWeight;
        const mdn = mx * s.pnx + my * s.pny + mz * s.pnz;
        mx -= mdn * s.pnx;
        my -= mdn * s.pny;
        mz -= mdn * s.pnz;
        const ml = Math.hypot(mx, my, mz);
        if (ml > 1e-5) {
          lockFlow[m * 3] = mx / ml;
          lockFlow[m * 3 + 1] = my / ml;
          lockFlow[m * 3 + 2] = mz / ml;
        }
      }
    }
  }

  // Normalize Ring-0 Ear-Cutout boundary vectors and diffuse 10 topological rings inward across the temple/parietal dome
  // so parallel diagonal temple locks sweep harmoniously behind the ear (never crashing dead-end into the ear rim!)
  const interiorTuckStrength =
    (0.32 + 0.68 * templeFill) * (0.48 + 0.52 * earTuckLengthFactor);
  for (let m = 0; m < M; m++) {
    if ((m & 511) === 0) yield 0;
    if (!hasEarCutoutBoundary[m] || hasRibbonBoundary[m] > 0) {
      hasEarCutoutBoundary[m] = 0;
      continue;
    }
    const dl = Math.hypot(
      earCutoutDir[m * 3],
      earCutoutDir[m * 3 + 1],
      earCutoutDir[m * 3 + 2]
    );
    if (dl > 1e-5) {
      earCutoutDir[m * 3] /= dl;
      earCutoutDir[m * 3 + 1] /= dl;
      earCutoutDir[m * 3 + 2] /= dl;
      // Boundary non-penetration is ALWAYS enforced so hair never lays over an exposed ear
      earCutoutWeight[m] = 0.97;
    } else {
      hasEarCutoutBoundary[m] = 0;
    }
  }

  if (!semantics.isCustomRootPoints) {
    const nextDir = new Float32Array(M * 3);
    const nextWeight = new Float32Array(M);
    for (let ring = 1; ring <= 12; ring++) {
      yield 0;
      nextDir.set(earCutoutDir);
      nextWeight.set(earCutoutWeight);
      const decay = Math.pow(0.88, ring) * interiorTuckStrength;

      for (let m = 0; m < M; m++) {
        if (hasRibbonBoundary[m] > 0 || hasEarCutoutBoundary[m] === 1) continue;
        const t = scalpTriIdx[m];
        const s = samples[t];
        const sideSign = s.px >= noseX ? 1 : -1;
        const hasSideEar =
          sideSign >= 0
            ? (semantics.hasExposedRightEar ?? true)
            : (semantics.hasExposedLeftEar ?? true);
        if (!hasSideEar) continue;

        const absDx = Math.abs(s.px - noseX);
        if (
          absDx < cranRx * 0.38 ||
          s.py < earCy - earRy * 1.15 ||
          s.py > foreheadHairlineY + faceUnit * 0.08 ||
          s.pz > noseZ - faceUnit * 0.35 ||
          s.pz < earCz - earRz * 2.05
        ) {
          continue;
        }

        let accX = earCutoutDir[m * 3] * earCutoutWeight[m] * 1.5;
        let accY = earCutoutDir[m * 3 + 1] * earCutoutWeight[m] * 1.5;
        let accZ = earCutoutDir[m * 3 + 2] * earCutoutWeight[m] * 1.5;
        let maxNbW = earCutoutWeight[m];

        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[t * 3 + k];
          for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
            const nb = vertScalpTris[ptr];
            const nbW = earCutoutWeight[nb];
            if (nbW <= 1e-4) continue;
            const snb = samples[scalpTriIdx[nb]];
            const nDot = s.pnx * snb.pnx + s.pny * snb.pny + s.pnz * snb.pnz;
            if (nDot < 0.36) continue;
            accX += earCutoutDir[nb * 3] * nbW * nDot;
            accY += earCutoutDir[nb * 3 + 1] * nbW * nDot;
            accZ += earCutoutDir[nb * 3 + 2] * nbW * nDot;
            if (nbW > maxNbW) maxNbW = nbW;
          }
        }

        const adn = accX * s.pnx + accY * s.pny + accZ * s.pnz;
        accX -= adn * s.pnx;
        accY -= adn * s.pny;
        accZ -= adn * s.pnz;
        const al = Math.hypot(accX, accY, accZ);
        if (al > 1e-5 && maxNbW > 1e-4) {
          nextDir[m * 3] = accX / al;
          nextDir[m * 3 + 1] = accY / al;
          nextDir[m * 3 + 2] = accZ / al;
          const heightFade =
            1 -
            smoothstepMacro(
              foreheadHairlineY - faceUnit * 0.04,
              foreheadHairlineY + faceUnit * 0.08,
              s.py
            );
          nextWeight[m] = Math.max(
            earCutoutWeight[m],
            Math.min(0.86, decay * heightFade)
          );
        }
      }
      earCutoutDir.set(nextDir);
      earCutoutWeight.set(nextWeight);
    }
  }

  const applyEarCutoutTuckField = () => {
    for (let m = 0; m < M; m++) {
      const w = earCutoutWeight[m];
      if (w <= 1e-4) continue;
      const s = samples[scalpTriIdx[m]];
      const ex = earCutoutDir[m * 3];
      const ey = earCutoutDir[m * 3 + 1];
      const ez = earCutoutDir[m * 3 + 2];
      let fx = lockFlow[m * 3];
      let fy = lockFlow[m * 3 + 1];
      let fz = lockFlow[m * 3 + 2];
      if (fx * ex + fy * ey + fz * ez < -0.15) {
        fx = -fx;
        fy = -fy;
        fz = -fz;
      }
      let mx = fx * (1 - w) + ex * w;
      let my = fy * (1 - w) + ey * w;
      let mz = fz * (1 - w) + ez * w;
      const mdn = mx * s.pnx + my * s.pny + mz * s.pnz;
      mx -= mdn * s.pnx;
      my -= mdn * s.pny;
      mz -= mdn * s.pnz;
      const ml = Math.hypot(mx, my, mz);
      if (ml > 1e-5) {
        lockFlow[m * 3] = mx / ml;
        lockFlow[m * 3 + 1] = my / ml;
        lockFlow[m * 3 + 2] = mz / ml;
      }
    }
  };

  applyEarCutoutTuckField();

  // 2 directed tangent-smoothing passes (never mixes opposite-flowing locks across partings)
  let smoothScratch = new Float32Array(M * 3);
  for (let pass = 0; pass < 2; pass++) {
    yield 0;
    for (let m = 0; m < M; m++) {
      if ((m & 1023) === 0) yield 0;
      const t = scalpTriIdx[m];
      const s = samples[t];
      const fx = lockFlow[m * 3];
      const fy = lockFlow[m * 3 + 1];
      const fz = lockFlow[m * 3 + 2];
      let sx = fx * 2.2;
      let sy = fy * 2.2;
      let sz = fz * 2.2;

      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
          const nb = vertScalpTris[ptr];
          if (nb === m) continue;
          const snb = samples[scalpTriIdx[nb]];
          if (s.pnx * snb.pnx + s.pny * snb.pny + s.pnz * snb.pnz < 0.35) {
            continue;
          }
          const nfx = lockFlow[nb * 3];
          const nfy = lockFlow[nb * 3 + 1];
          const nfz = lockFlow[nb * 3 + 2];
          const fDot = fx * nfx + fy * nfy + fz * nfz;
          if (fDot > 0.2) {
            sx += nfx * fDot;
            sy += nfy * fDot;
            sz += nfz * fDot;
          }
        }
      }

      const sdn = sx * s.pnx + sy * s.pny + sz * s.pnz;
      sx -= sdn * s.pnx;
      sy -= sdn * s.pny;
      sz -= sdn * s.pnz;
      const sl = Math.hypot(sx, sy, sz);
      if (sl > 1e-5) {
        smoothScratch[m * 3] = sx / sl;
        smoothScratch[m * 3 + 1] = sy / sl;
        smoothScratch[m * 3 + 2] = sz / sl;
      } else {
        smoothScratch[m * 3] = fx;
        smoothScratch[m * 3 + 1] = fy;
        smoothScratch[m * 3 + 2] = fz;
      }
    }
    const tmp = lockFlow;
    lockFlow = smoothScratch;
    smoothScratch = tmp;
  }

  // Guarantee every attached cranial lockFlow vector stays inside a coherent anatomical sweep cone around Cranial Polarity
  if (cranialPolarityDirections) {
    const isShortMale = semantics.resolvedHairstyle === 'shortMedium';
    for (let m = 0; m < M; m++) {
      if ((m & 1023) === 0) yield 0;
      const aPos = scalpActivePos[m];
      const s = samples[scalpTriIdx[m]];
      if (isDetachedM[m] === 1) {
        if (s.py < earCy + earRy * 0.55 && lockFlow[m * 3 + 1] > 0.12) {
          lockFlow[m * 3] = -lockFlow[m * 3];
          lockFlow[m * 3 + 1] = -lockFlow[m * 3 + 1];
          lockFlow[m * 3 + 2] = -lockFlow[m * 3 + 2];
        }
        continue;
      }
      if (s.py < chinY) continue;
      let pcx = cranialPolarityDirections[aPos * 3];
      let pcy = cranialPolarityDirections[aPos * 3 + 1];
      let pcz = cranialPolarityDirections[aPos * 3 + 2];
      // Project polarity onto local proxy tangent plane
      const pDotN = pcx * s.pnx + pcy * s.pny + pcz * s.pnz;
      pcx -= pDotN * s.pnx;
      pcy -= pDotN * s.pny;
      pcz -= pDotN * s.pnz;
      const pcl = Math.hypot(pcx, pcy, pcz);
      if (pcl > 1e-5) {
        pcx /= pcl;
        pcy /= pcl;
        pcz /= pcl;
      }

      let fx = lockFlow[m * 3];
      let fy = lockFlow[m * 3 + 1];
      let fz = lockFlow[m * 3 + 2];
      let pDot = fx * pcx + fy * pcy + fz * pcz;
      if (pDot < 0 && hasRibbonBoundary[m] === 0) {
        fx = -fx;
        fy = -fy;
        fz = -fz;
        pDot = -pDot;
      }
      if (isShortMale) {
        // Gentle hemisphere guard (~±80°) so dramatic lateral 50°–75° sculpted wave swoops are preserved intact
        const minConeCos = 0.18;
        if (pDot < minConeCos) {
          const pull = THREE.MathUtils.clamp(
            0.32 + 0.38 * (minConeCos - pDot),
            0.32,
            0.72
          );
          fx = fx * (1 - pull) + pcx * pull;
          fy = fy * (1 - pull) + pcy * pull;
          fz = fz * (1 - pull) + pcz * pull;
          const fdn = fx * s.pnx + fy * s.pny + fz * s.pnz;
          fx -= fdn * s.pnx;
          fy -= fdn * s.pny;
          fz -= fdn * s.pnz;
          const fl = Math.hypot(fx, fy, fz) || 1;
          fx /= fl;
          fy /= fl;
          fz /= fl;
        }
      }
      lockFlow[m * 3] = fx;
      lockFlow[m * 3 + 1] = fy;
      lockFlow[m * 3 + 2] = fz;
    }
  }

  // Re-enforce ear-cutout non-penetration & behind-the-ear tuck tangency after global smoothing
  applyEarCutoutTuckField();

  // Flat-array 3D spatial hash over all M active scalp triangles (zero GC, 100% recall)
  const triCellSize = 0.034;
  const triCellHead = new Int32Array(GRID_BUCKETS).fill(-1);
  const triCellNext = new Int32Array(M).fill(-1);
  for (let m = 0; m < M; m++) {
    if ((m & 127) === 0) yield 0;
    const s = samples[scalpTriIdx[m]];
    const h = hashGrid3D(
      Math.floor(s.px / triCellSize),
      Math.floor(s.py / triCellSize),
      Math.floor(s.pz / triCellSize)
    );
    triCellNext[m] = triCellHead[h];
    triCellHead[h] = m;
  }

  const visitStamp = new Uint32Array(M);
  let curStamp = 1;
  const ring1Buf = new Uint32Array(256);
  const projScratch = new Float64Array(3);
  const probeScratch = new Float64Array(3);

  const isInsideExposedEarVolume = (
    qx: number,
    qy: number,
    qz: number
  ): boolean => {
    const sideSign = qx >= noseX ? 1 : -1;
    const hasSideEar =
      sideSign >= 0
        ? (semantics.hasExposedRightEar ?? true)
        : (semantics.hasExposedLeftEar ?? true);
    if (!hasSideEar) return false;
    const absDx = Math.abs(qx - noseX);
    // Allow hair tucked medially inside the retro-auricular groove behind the ear attachment
    if (qz < earCz + earRz * 0.42 && absDx < earCx - earRx * 0.42) {
      return false;
    }
    if (absDx < earCx - earRx * 0.45 || absDx > earCx + earRx * 1.58) {
      return false;
    }
    const eqx =
      absDx > earCx
        ? (absDx - earCx) / Math.max(1e-4, earRx * 1.52)
        : (absDx - earCx) / Math.max(1e-4, earRx * 0.85);
    const eqy = (qy - earCy) / Math.max(1e-4, earRy * 1.08);
    const eqz = (qz - earCz) / Math.max(1e-4, earRz * 1.02);
    return eqx * eqx + eqy * eqy + eqz * eqz < 1.0;
  };

  /**
   * Projects a tangent step `P + dir * stepSize` onto the active hair mesh:
   * - Priority 1: Topological 2-ring walk (stays strictly on the connected sculpted ribbon/sheet).
   * - Priority 2: Tight co-directional overlapping tuft bridge (`<= 14.5mm` upstream, `<= 14mm` across
   *   retro-auricular tuck waist / `<= 8.5mm` in front of face) so multi-tuft hair and behind-the-ear
   *   locks cross narrow cutout notches cleanly without ever entering the ear or jumping across air gaps.
   */
  const stepAlongSurface = (
    px: number,
    py: number,
    pz: number,
    mCur: number,
    dirX: number,
    dirY: number,
    dirZ: number,
    dirSign: number,
    stepSize: number,
    outState: Float64Array // [qx, qy, qz, mNext]
  ): boolean => {
    const candX = px + dirX * stepSize;
    const candY = py + dirY * stepSize;
    const candZ = pz + dirZ * stepSize;

    const sCur = samples[scalpTriIdx[mCur]];
    curStamp = (curStamp + 1) >>> 0 || 1;
    const stamp = curStamp;

    let bestM = -1;
    let bestD2 = Infinity;
    let bestQx = 0,
      bestQy = 0,
      bestQz = 0;

    const evalCandidate = (
      mCand: number,
      minNormalDot: number,
      minFlowDot: number
    ) => {
      const sCand = samples[scalpTriIdx[mCand]];
      if (
        sCur.pnx * sCand.pnx + sCur.pny * sCand.pny + sCur.pnz * sCand.pnz <
        minNormalDot
      ) {
        return;
      }
      const cfx = lockFlow[mCand * 3] * dirSign;
      const cfy = lockFlow[mCand * 3 + 1] * dirSign;
      const cfz = lockFlow[mCand * 3 + 2] * dirSign;
      if (cfx * dirX + cfy * dirY + cfz * dirZ < minFlowDot) {
        return;
      }
      const d2 = closestPointOnTriangle(candX, candY, candZ, sCand, projScratch);
      if (d2 < bestD2) {
        if (isInsideExposedEarVolume(projScratch[0], projScratch[1], projScratch[2])) {
          return;
        }
        bestD2 = d2;
        bestM = mCand;
        bestQx = projScratch[0];
        bestQy = projScratch[1];
        bestQz = projScratch[2];
      }
    };

    // Pass 1: 1-ring and 2-ring topological neighborhood
    visitStamp[mCur] = stamp;
    evalCandidate(mCur, -0.25, -0.05);

    let r1Count = 0;
    const tCur = scalpTriIdx[mCur];
    for (let k = 0; k < 3; k++) {
      const w = triWeldedIndices[tCur * 3 + k];
      for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
        const nb = vertScalpTris[ptr];
        if (visitStamp[nb] === stamp) continue;
        visitStamp[nb] = stamp;
        evalCandidate(nb, -0.15, 0.02);
        if (r1Count < ring1Buf.length) {
          ring1Buf[r1Count++] = nb;
        }
      }
    }

    if (bestD2 > 0.0025 * 0.0025) {
      for (let i = 0; i < r1Count; i++) {
        const t1 = scalpTriIdx[ring1Buf[i]];
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[t1 * 3 + k];
          for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
            const nb2 = vertScalpTris[ptr];
            if (visitStamp[nb2] === stamp) continue;
            visitStamp[nb2] = stamp;
            evalCandidate(nb2, -0.1, 0.05);
          }
        }
      }
    }

    const topoAdvance =
      bestM >= 0
        ? (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ
        : -1;

    // Pass 2: Tight co-directional overlapping tuft bridge (strictly blocked from crossing exterior open air!)
    const isCurDetached = isDetachedM[mCur] === 1;
    let tunneledThroughCuff = false;
    const isNearEarTuckPassage =
      pz < noseZ - faceUnit * 0.36 &&
      pz > earCz - earRz * 1.9 &&
      py >= earCy - earRy * 1.25 &&
      py <= foreheadHairlineY;
    if (bestD2 > 0.0045 * 0.0045 || topoAdvance < stepSize * 0.45) {
      const maxBridge =
        dirSign < 0 ? 0.015 : isNearEarTuckPassage ? 0.0145 : 0.0088;
      const maxBridgeSq = maxBridge * maxBridge;
      const gx = Math.floor(candX / triCellSize);
      const gy = Math.floor(candY / triCellSize);
      const gz = Math.floor(candZ / triCellSize);

      let bridgeM = -1;
      let bridgeD2 = maxBridgeSq;
      let bQx = 0,
        bQy = 0,
        bQz = 0;

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            let mCand = triCellHead[hashGrid3D(gx + dx, gy + dy, gz + dz)];
            while (mCand !== -1) {
              if (visitStamp[mCand] !== stamp) {
                const isCandDetached = isDetachedM[mCand] === 1;
                // Never jump downstream from attached cranial hair across onto a detached braid
                if (!(!isCurDetached && isCandDetached && dirSign > 0)) {
                  const sCand = samples[scalpTriIdx[mCand]];
                  if (
                    sCur.pnx * sCand.pnx +
                      sCur.pny * sCand.pny +
                      sCur.pnz * sCand.pnz >
                    0.36
                  ) {
                    const cfx = lockFlow[mCand * 3] * dirSign;
                    const cfy = lockFlow[mCand * 3 + 1] * dirSign;
                    const cfz = lockFlow[mCand * 3 + 2] * dirSign;
                    if (cfx * dirX + cfy * dirY + cfz * dirZ > 0.42) {
                      const d2 = closestPointOnTriangle(
                        candX,
                        candY,
                        candZ,
                        sCand,
                        projScratch
                      );
                      if (
                        d2 < bridgeD2 &&
                        !isInsideExposedEarVolume(
                          projScratch[0],
                          projScratch[1],
                          projScratch[2]
                        ) &&
                        !(
                          detachedCount > 0 &&
                          isEmptyExteriorAirBetween &&
                          isEmptyExteriorAirBetween(
                            px,
                            py,
                            pz,
                            projScratch[0],
                            projScratch[1],
                            projScratch[2]
                          )
                        )
                      ) {
                        const adv =
                          (projScratch[0] - px) * dirX +
                          (projScratch[1] - py) * dirY +
                          (projScratch[2] - pz) * dirZ;
                        if (adv >= stepSize * 0.34) {
                          bridgeD2 = d2;
                          bridgeM = mCand;
                          bQx = projScratch[0];
                          bQy = projScratch[1];
                          bQz = projScratch[2];
                        }
                      }
                    }
                  }
                }
              }
              mCand = triCellNext[mCand];
            }
          }
        }
      }

      if (
        bridgeM >= 0 &&
        (topoAdvance < stepSize * 0.38 || bridgeD2 < bestD2 * 0.65)
      ) {
        bestM = bridgeM;
        bestD2 = bridgeD2;
        bestQx = bQx;
        bestQy = bQy;
        bestQz = bQz;
      }
    }

    // Pass 2a: Alternating Braid Lobe Overlap Continuation (tracks each lock smoothly across V-grooves into the next weave lobe without crossing open air)
    const curAdvanceAfterP2 =
      bestM >= 0
        ? (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ
        : -1;
    if (
      isCurDetached &&
      (bestM < 0 ||
        bestD2 > 0.0055 * 0.0055 ||
        curAdvanceAfterP2 < stepSize * 0.34)
    ) {
      const vertDirY = dirSign > 0 ? -0.82 : 0.82;
      let oDx = dirX * 0.42;
      let oDy = dirY * 0.35 + vertDirY * 0.65;
      let oDz = dirZ * 0.42;
      const oDl = Math.hypot(oDx, oDy, oDz) || 1;
      oDx /= oDl;
      oDy /= oDl;
      oDz /= oDl;

      const oCandX = px + oDx * stepSize;
      const oCandY = py + oDy * stepSize;
      const oCandZ = pz + oDz * stepSize;
      const maxOverlapR = Math.max(0.022, faceUnit * 0.11);
      const maxOverlapSq = maxOverlapR * maxOverlapR;
      const ovSearchR = Math.max(1, Math.ceil(maxOverlapR / triCellSize));
      const gx = Math.floor(oCandX / triCellSize);
      const gy = Math.floor(oCandY / triCellSize);
      const gz = Math.floor(oCandZ / triCellSize);

      let overM = -1;
      let overD2 = maxOverlapSq;
      let oQx = 0,
        oQy = 0,
        oQz = 0;

      for (let dz = -ovSearchR; dz <= ovSearchR; dz++) {
        for (let dy = -ovSearchR; dy <= ovSearchR; dy++) {
          for (let dx = -ovSearchR; dx <= ovSearchR; dx++) {
            let mCand = triCellHead[hashGrid3D(gx + dx, gy + dy, gz + dz)];
            while (mCand !== -1) {
              if (mCand !== mCur) {
                const isCandDetached = isDetachedM[mCand] === 1;
                if (isCandDetached || dirSign < 0) {
                  const sCand = samples[scalpTriIdx[mCand]];
                  const pnDot =
                    sCur.pnx * sCand.pnx +
                    sCur.pny * sCand.pny +
                    sCur.pnz * sCand.pnz;
                  if (pnDot > -0.22) {
                    const cfy = lockFlow[mCand * 3 + 1] * dirSign;
                    if (dirSign > 0 ? cfy < -0.1 : cfy > 0.1) {
                      const d2 = closestPointOnTriangle(
                        oCandX,
                        oCandY,
                        oCandZ,
                        sCand,
                        projScratch
                      );
                      if (
                        d2 < overD2 &&
                        !isInsideExposedEarVolume(
                          projScratch[0],
                          projScratch[1],
                          projScratch[2]
                        ) &&
                        !(
                          isEmptyExteriorAirBetween &&
                          isEmptyExteriorAirBetween(
                            px,
                            py,
                            pz,
                            projScratch[0],
                            projScratch[1],
                            projScratch[2]
                          )
                        )
                      ) {
                        const vertProg =
                          (projScratch[1] - py) * (dirSign > 0 ? -1 : 1);
                        const oAdv =
                          (projScratch[0] - px) * oDx +
                          (projScratch[1] - py) * oDy +
                          (projScratch[2] - pz) * oDz;
                        if (
                          vertProg >= stepSize * 0.22 &&
                          oAdv >= stepSize * 0.26
                        ) {
                          overD2 = d2;
                          overM = mCand;
                          oQx = projScratch[0];
                          oQy = projScratch[1];
                          oQz = projScratch[2];
                        }
                      }
                    }
                  }
                }
              }
              mCand = triCellNext[mCand];
            }
          }
        }
      }

      if (overM >= 0) {
        bestM = overM;
        bestD2 = overD2;
        bestQx = oQx;
        bestQy = oQy;
        bestQz = oQz;
        tunneledThroughCuff = true;
      }
    }

    // Pass 2b: Rigid Cuff Anchor Waist Tunneling — routes locks through separated rigid cuffs (e.g. upper occipital cuff & lower brush cuff)
    const curAdvanceAfterP2a =
      bestM >= 0
        ? (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ
        : -1;
    if (
      cuffAnchors &&
      cuffAnchors.length > 0 &&
      (bestM < 0 ||
        bestD2 > 0.006 * 0.006 ||
        curAdvanceAfterP2a < stepSize * 0.28)
    ) {
      for (let ci = 0; ci < cuffAnchors.length; ci++) {
        const cuff = cuffAnchors[ci];
        const cuffH = Math.max(0.008, cuff.maxY - cuff.minY);
        const cuffReachPad = Math.max(0.02, faceUnit * 0.09);
        if (
          candY < cuff.minY - cuffReachPad ||
          candY > cuff.maxY + cuffReachPad
        ) {
          continue;
        }
        let axX = cuff.axis[0];
        let axY = cuff.axis[1];
        let axZ = cuff.axis[2];
        if (dirSign > 0 ? axY > 0 : axY < 0) {
          axX = -axX;
          axY = -axY;
          axZ = -axZ;
        }
        if (dirX * axX + dirY * axY + dirZ * axZ < -0.2) continue;

        const rcx = candX - cuff.center[0];
        const rcy = candY - cuff.center[1];
        const rcz = candZ - cuff.center[2];
        const axProj = rcx * axX + rcy * axY + rcz * axZ;
        const radX = rcx - axProj * axX;
        const radY = rcy - axProj * axY;
        const radZ = rcz - axProj * axZ;
        const radDist = Math.hypot(radX, radY, radZ);
        if (
          radDist > cuff.outerRadius * 1.5 + cuffReachPad * 0.65 ||
          Math.abs(axProj) > cuffH * 0.85 + cuffReachPad
        ) {
          continue;
        }

        // Locate target hair triangle on the exit side of this rigid cuff anchor
        const exitPad = Math.max(0.012, faceUnit * 0.035);
        const portalX = cuff.center[0] + axX * (cuffH * 0.5 + exitPad);
        const portalY = cuff.center[1] + axY * (cuffH * 0.5 + exitPad);
        const portalZ = cuff.center[2] + axZ * (cuffH * 0.5 + exitPad);
        const maxPortalR = Math.max(0.042, faceUnit * 0.2, cuff.outerRadius * 1.6 + exitPad);
        const maxPortalRSq = maxPortalR * maxPortalR;
        const minGx = Math.floor((portalX - maxPortalR) / triCellSize);
        const maxGx = Math.floor((portalX + maxPortalR) / triCellSize);
        const minGy = Math.floor((portalY - maxPortalR) / triCellSize);
        const maxGy = Math.floor((portalY + maxPortalR) / triCellSize);
        const minGz = Math.floor((portalZ - maxPortalR) / triCellSize);
        const maxGz = Math.floor((portalZ + maxPortalR) / triCellSize);

        let exitM = -1;
        let exitD2 = maxPortalRSq;
        let eQx = 0,
          eQy = 0,
          eQz = 0;

        for (let gz = minGz; gz <= maxGz; gz++) {
          for (let gy = minGy; gy <= maxGy; gy++) {
            for (let gx = minGx; gx <= maxGx; gx++) {
              let mCand = triCellHead[hashGrid3D(gx, gy, gz)];
              while (mCand !== -1) {
                const sCand = samples[scalpTriIdx[mCand]];
                const exitAx =
                  (sCand.px - cuff.center[0]) * axX +
                  (sCand.py - cuff.center[1]) * axY +
                  (sCand.pz - cuff.center[2]) * axZ;
                if (exitAx >= cuffH * 0.16) {
                  const d2 = closestPointOnTriangle(
                    portalX,
                    portalY,
                    portalZ,
                    sCand,
                    projScratch
                  );
                  if (
                    d2 < exitD2 &&
                    !(
                      isEmptyExteriorAirBetween &&
                      isEmptyExteriorAirBetween(
                        portalX,
                        portalY,
                        portalZ,
                        projScratch[0],
                        projScratch[1],
                        projScratch[2]
                      )
                    )
                  ) {
                    const stepFwd =
                      (projScratch[0] - px) * axX +
                      (projScratch[1] - py) * axY +
                      (projScratch[2] - pz) * axZ;
                    if (stepFwd >= stepSize * 0.35) {
                      exitD2 = d2;
                      exitM = mCand;
                      eQx = projScratch[0];
                      eQy = projScratch[1];
                      eQz = projScratch[2];
                    }
                  }
                }
                mCand = triCellNext[mCand];
              }
            }
          }
        }

        if (exitM >= 0) {
          let tDx = dirX * 0.35 + axX * 0.65;
          let tDy = dirY * 0.35 + axY * 0.65;
          let tDz = dirZ * 0.35 + axZ * 0.65;
          const tDl = Math.hypot(tDx, tDy, tDz) || 1;
          tDx /= tDl;
          tDy /= tDl;
          tDz /= tDl;

          let wX = px + tDx * stepSize;
          let wY = py + tDy * stepSize;
          let wZ = pz + tDz * stepSize;
          const wRelX = wX - cuff.center[0];
          const wRelY = wY - cuff.center[1];
          const wRelZ = wZ - cuff.center[2];
          const wAx = wRelX * axX + wRelY * axY + wRelZ * axZ;
          let wRadX = wRelX - wAx * axX;
          let wRadY = wRelY - wAx * axY;
          let wRadZ = wRelZ - wAx * axZ;
          const wRadL = Math.hypot(wRadX, wRadY, wRadZ);
          const maxWaistR = Math.max(0.0028, cuff.innerRadius * 0.58);
          if (wRadL > maxWaistR) {
            const sClamp = maxWaistR / wRadL;
            wRadX *= sClamp;
            wRadY *= sClamp;
            wRadZ *= sClamp;
            wX = cuff.center[0] + wAx * axX + wRadX;
            wY = cuff.center[1] + wAx * axY + wRadY;
            wZ = cuff.center[2] + wAx * axZ + wRadZ;
          }

          const dToExit = Math.hypot(eQx - wX, eQy - wY, eQz - wZ);
          if (dToExit <= stepSize * 1.15 || wAx >= cuffH * 0.5 + 0.002) {
            bestQx = eQx;
            bestQy = eQy;
            bestQz = eQz;
          } else {
            bestQx = wX;
            bestQy = wY;
            bestQz = wZ;
          }
          bestM = exitM;
          bestD2 = 0;
          tunneledThroughCuff = true;
          break;
        }
      }
    }

    // Pass 3: Curved Ear-Cutout Rim Glide Fallback — if right on an ear-cutout boundary triangle and `cand` stepped
    // slightly past a tight convex corner of the cutout rim, slide along `earCutoutDir` inside the 1-ring hair sheet!
    if (
      (bestM < 0 ||
        bestD2 > 0.0155 * 0.0155 ||
        (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ <
          stepSize * 0.24) &&
      !tunneledThroughCuff &&
      dirSign > 0 &&
      earCutoutWeight[mCur] > 0.5
    ) {
      const rdx = earCutoutDir[mCur * 3];
      const rdy = earCutoutDir[mCur * 3 + 1];
      const rdz = earCutoutDir[mCur * 3 + 2];
      const halfStep = stepSize * 0.72;
      const hx = px + rdx * halfStep;
      const hy = py + rdy * halfStep;
      const hz = pz + rdz * halfStep;
      for (let i = 0; i < r1Count; i++) {
        const nb = ring1Buf[i];
        const snb = samples[scalpTriIdx[nb]];
        const d2 = closestPointOnTriangle(hx, hy, hz, snb, projScratch);
        if (
          d2 < 0.012 * 0.012 &&
          !isInsideExposedEarVolume(
            projScratch[0],
            projScratch[1],
            projScratch[2]
          )
        ) {
          const adv =
            (projScratch[0] - px) * rdx +
            (projScratch[1] - py) * rdy +
            (projScratch[2] - pz) * rdz;
          if (adv >= stepSize * 0.22) {
            bestM = nb;
            bestD2 = d2;
            bestQx = projScratch[0];
            bestQy = projScratch[1];
            bestQz = projScratch[2];
            break;
          }
        }
      }
    }

    if (bestM < 0 || bestD2 > 0.016 * 0.016) {
      return false;
    }

    const advance =
      (bestQx - px) * dirX + (bestQy - py) * dirY + (bestQz - pz) * dirZ;
    if (
      advance < stepSize * 0.22 &&
      earCutoutWeight[bestM] <= 0.5 &&
      !tunneledThroughCuff
    ) {
      return false;
    }
    if (Math.hypot(bestQx - px, bestQy - py, bestQz - pz) < stepSize * 0.18) {
      return false;
    }

    // Gentle medial-axis centering on narrow free-hanging ribbons so S-curved cards never drift off their side edge
    // AND inward ear-rim cushion on ear-cutout boundary triangles so streamlines stay safely inside the hair sheet
    if (
      !tunneledThroughCuff &&
      (hasRibbonBoundary[bestM] > 0 || hasEarCutoutBoundary[bestM] > 0)
    ) {
      const sNext = samples[scalpTriIdx[bestM]];
      let wx = dirY * sNext.pnz - dirZ * sNext.pny;
      let wy = dirZ * sNext.pnx - dirX * sNext.pnz;
      let wz = dirX * sNext.pny - dirY * sNext.pnx;
      const wl = Math.hypot(wx, wy, wz);
      if (wl > 1e-5) {
        wx /= wl;
        wy /= wl;
        wz /= wl;
        const probeDist = 0.0085;
        let minPlusD2 = Infinity;
        let minMinusD2 = Infinity;
        const tNext = scalpTriIdx[bestM];
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[tNext * 3 + k];
          for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
            const nb = vertScalpTris[ptr];
            const snb = samples[scalpTriIdx[nb]];
            const dp = closestPointOnTriangle(
              bestQx + wx * probeDist,
              bestQy + wy * probeDist,
              bestQz + wz * probeDist,
              snb,
              probeScratch
            );
            if (dp < minPlusD2) minPlusD2 = dp;
            const dm = closestPointOnTriangle(
              bestQx - wx * probeDist,
              bestQy - wy * probeDist,
              bestQz - wz * probeDist,
              snb,
              probeScratch
            );
            if (dm < minMinusD2) minMinusD2 = dm;
          }
        }
        // Push away from whichever lateral side left the active hair surface (free ribbon edge or ear cutout hole!)
        const errPlus = Math.sqrt(minPlusD2);
        const errMinus = Math.sqrt(minMinusD2);
        if (Math.abs(errPlus - errMinus) > 0.0012) {
          const shift = THREE.MathUtils.clamp(
            (errMinus - errPlus) * 0.42,
            -0.0032,
            0.0032
          );
          closestPointOnTriangle(
            bestQx + wx * shift,
            bestQy + wy * shift,
            bestQz + wz * shift,
            sNext,
            probeScratch
          );
          if (
            !isInsideExposedEarVolume(
              probeScratch[0],
              probeScratch[1],
              probeScratch[2]
            )
          ) {
            bestQx = probeScratch[0];
            bestQy = probeScratch[1];
            bestQz = probeScratch[2];
          }
        }
      }
    }

    outState[0] = bestQx;
    outState[1] = bestQy;
    outState[2] = bestQz;
    outState[3] = bestM;
    return true;
  };

  const stepState = new Float64Array(4);
  const upPtsBuf = new Float32Array(240 * 3);
  const upTriBuf = new Int32Array(240);
  const dnPtsBuf = new Float32Array(240 * 3);
  const dnTriBuf = new Int32Array(240);

  // Physical lock arc-length ceiling derived from actual active hair vertical span relative to cranium
  // (includes S-curve detour budget for behind-the-ear tucked locks on long hairstyles)
  const cranBottomY = cranCy - cranRy;
  const drapeBelowSkull = Math.max(0, cranBottomY - scalpMinY);
  const maxPhysicalLockArc =
    cranRy * (1.08 + 0.16 * earTuckLengthFactor) + drapeBelowSkull * 1.44;
  const isShortHaircut = semantics.resolvedHairstyle === 'shortMedium';

  /**
   * Traces a Macro-Lock passing through active scalp triangle `mSeed`:
   * upstream (`-lockFlow`) to its regional scalp root, and downstream (`+lockFlow`) to its sculpted tip.
   */
  const traceBidirectionalLock = (mSeed: number): RawTracedLock => {
    const s0 = samples[scalpTriIdx[mSeed]];
    const stepSize = 0.008;

    // Regional anatomical tuft length calibration on short/medium haircuts (`Tripo`):
    // Prevents concatenating 45-54cm forehead-to-nape ropes; produces authentic 10-17.5cm layered shingled tufts!
    let localMaxLockArc = maxPhysicalLockArc;
    if (
      isShortHaircut &&
      earTuckLengthFactor < 0.35 &&
      !semantics.isCustomRootPoints
    ) {
      const absSeedDx = Math.abs(s0.px - noseX);
      const crownHeightAlpha = smoothstepMacro(
        earCy - faceUnit * 0.05,
        foreheadHairlineY + faceUnit * 0.08,
        s0.py
      );
      const frontPompadourAlpha = smoothstepMacro(
        cranCz - cranRz * 0.15,
        cranCz + cranRz * 0.65,
        s0.pz
      );
      const lateralTempleAlpha = smoothstepMacro(
        cranRx * 0.52,
        cranRx * 0.86,
        absSeedDx
      );
      const dSkull = Math.max(
        0,
        Math.hypot(
          (s0.px - cranCx) / cranRx,
          (s0.py - cranCy) / cranRy,
          (s0.pz - cranCz) / cranRz
        ) - 1.0
      );
      const regionalUnit =
        0.33 +
        0.14 * crownHeightAlpha +
        0.09 * frontPompadourAlpha * crownHeightAlpha +
        Math.min(0.22, dSkull * 0.65) -
        0.05 * lateralTempleAlpha * (1 - 0.5 * crownHeightAlpha);
      localMaxLockArc = Math.min(
        maxPhysicalLockArc,
        Math.max(0.095, faceUnit * regionalUnit)
      );
    }

    const maxUpArc =
      isShortHaircut && earTuckLengthFactor < 0.35
        ? localMaxLockArc * 0.58
        : localMaxLockArc * 0.85;
    const maxUpSteps = Math.min(
      195,
      Math.max(16, Math.ceil(maxUpArc / stepSize))
    );
    const maxDnSteps = Math.min(
      235,
      Math.max(20, Math.ceil((localMaxLockArc * 0.96) / stepSize))
    );

    // 1. Upstream trace (-lockFlow -> root / frontal hairline / crown parting)
    let upCount = 0;
    let upLen = 0;
    {
      let px = s0.px,
        py = s0.py,
        pz = s0.pz;
      let mCur = mSeed;
      let dx = -lockFlow[mSeed * 3];
      let dy = -lockFlow[mSeed * 3 + 1];
      let dz = -lockFlow[mSeed * 3 + 2];

      for (let step = 0; step < maxUpSteps; step++) {
        if (
          !stepAlongSurface(px, py, pz, mCur, dx, dy, dz, -1, stepSize, stepState)
        ) {
          break;
        }
        const qx = stepState[0],
          qy = stepState[1],
          qz = stepState[2];
        const mNext = stepState[3] | 0;

        if (semantics.isCustomRootPoints && semantics.hairRootPoints.length > 0) {
          let curMinD = Infinity;
          let nextMinD = Infinity;
          const roots = semantics.hairRootPoints;
          for (let k = 0; k < roots.length; k++) {
            const rp = roots[k];
            const dc = Math.hypot(px - rp[0], py - rp[1], pz - rp[2]);
            const dn = Math.hypot(qx - rp[0], qy - rp[1], qz - rp[2]);
            if (dc < curMinD) curMinD = dc;
            if (dn < nextMinD) nextMinD = dn;
          }
          if (
            nextMinD < 0.032 ||
            (curMinD < 0.24 && nextMinD > curMinD + 0.0025)
          ) {
            break;
          }
        } else if (isShortHaircut) {
          // On swept-back short/medium haircuts (`Tripo`), allow upstream tracing over the crown and down
          // the front pompadour slope all the way to the frontal hairline (`от лба назад`), stopping only below brow level
          if (qy < browY - faceUnit * 0.08) {
            break;
          }
          // On the lower back of the head (`qz < cranCz - cranRz * 0.35`), upstream (-lockFlow) should climb upward, never down the neck
          if (
            qz < cranCz - cranRz * 0.35 &&
            py < earCy + faceUnit * 0.25 &&
            qy < py - 0.003
          ) {
            break;
          }
        } else {
          // On parted long hairstyles (`gitl hair.glb`), stop upstream ONLY at the upper sagittal crown parting
          // so lateral temple/ear-tucked locks trace cleanly up to the parting without crossing to the opposite side!
          const crossedSagittalMidline =
            py > foreheadHairlineY - faceUnit * 0.06 &&
            (px - noseX) * (qx - noseX) <= 0;
          const descendingPastCrownParting =
            py > foreheadHairlineY - faceUnit * 0.03 &&
            Math.abs(qx - noseX) < cranRx * 0.28 &&
            qy < py - 0.0024;
          if (crossedSagittalMidline || descendingPastCrownParting) {
            break;
          }
        }

        // Swirl / closed-loop guard: ensure net progress over a 14-step (11.2cm) window
        if (upCount >= 14) {
          const prev14Idx = (upCount - 14) * 3;
          const netDisp = Math.hypot(
            qx - upPtsBuf[prev14Idx],
            qy - upPtsBuf[prev14Idx + 1],
            qz - upPtsBuf[prev14Idx + 2]
          );
          if (netDisp < stepSize * 5.6) break;
        }

        const segD = Math.hypot(qx - px, qy - py, qz - pz);
        if (upLen + segD > maxUpArc) break;
        upLen += segD;

        upPtsBuf[upCount * 3] = qx;
        upPtsBuf[upCount * 3 + 1] = qy;
        upPtsBuf[upCount * 3 + 2] = qz;
        upTriBuf[upCount] = mNext;
        upCount++;

        const nfx = -lockFlow[mNext * 3];
        const nfy = -lockFlow[mNext * 3 + 1];
        const nfz = -lockFlow[mNext * 3 + 2];
        const upDot = nfx * dx + nfy * dy + nfz * dz;
        const allowBraidWeaveTurnUp =
          isDetachedM[mNext] === 1 && nfy > 0.14 && upDot > -0.26;
        if (upDot < 0.2 && !allowBraidWeaveTurnUp) {
          // Reached crown parting line or whorl origin
          break;
        }

        dx = dx * 0.28 + nfx * 0.72;
        dy = dy * 0.28 + nfy * 0.72;
        dz = dz * 0.28 + nfz * 0.72;
        const dl = Math.hypot(dx, dy, dz) || 1;
        dx /= dl;
        dy /= dl;
        dz /= dl;
        px = qx;
        py = qy;
        pz = qz;
        mCur = mNext;
      }
    }

    // Determine the traced root position so short-hair temple locks know whether they started on the temple
    const rootX = upCount > 0 ? upPtsBuf[(upCount - 1) * 3] : s0.px;
    const rootY = upCount > 0 ? upPtsBuf[(upCount - 1) * 3 + 1] : s0.py;
    const rootZ = upCount > 0 ? upPtsBuf[(upCount - 1) * 3 + 2] : s0.pz;
    const isLateralTempleOrigin =
      Math.abs(rootX - noseX) >= cranRx * 0.54 &&
      rootY <= foreheadHairlineY + faceUnit * 0.04 &&
      rootZ >= earCz - earRz * 0.35;

    // 2. Downstream trace (+lockFlow -> sculpted lock tip)
    let dnCount = 0;
    let dnLen = 0;
    {
      let px = s0.px,
        py = s0.py,
        pz = s0.pz;
      let mCur = mSeed;
      let dx = lockFlow[mSeed * 3];
      let dy = lockFlow[mSeed * 3 + 1];
      let dz = lockFlow[mSeed * 3 + 2];

      for (let step = 0; step < maxDnSteps; step++) {
        if (
          !stepAlongSurface(px, py, pz, mCur, dx, dy, dz, 1, stepSize, stepState)
        ) {
          break;
        }
        const qx = stepState[0],
          qy = stepState[1],
          qz = stepState[2];
        const mNext = stepState[3] | 0;

        // Allow front-to-back swept pompadours (`Tripo`) and supra-auricular S-arches (`gitl hair.glb`)
        // to arch upward whenever sweeping BACKWARD (`qz < pz - 0.0012`) above `earCy - faceUnit * 0.15`;
        // block upward climb on lower hanging hair (`py < chinY`) or forward-moving face locks!
        if (py < chinY && qy > py + 0.0042) {
          break;
        }
        if (isShortHaircut) {
          if (py < earCy - faceUnit * 0.06 && qy > py + 0.0042) {
            break;
          }
        } else if (
          py < foreheadHairlineY &&
          qy > py + 0.0042 &&
          (qz >= pz - 0.0012 || py < earCy - faceUnit * 0.15)
        ) {
          break;
        }

        // Gender-neutral Short-Hair & Swept-Temple Behind-the-Ear Termination Heuristic:
        // On short/nape-length haircuts (`earTuckLengthFactor < 0.38`) OR braided busts with neat swept-back temples (`templeIsShortSwept`),
        // lateral temple locks sweep backward behind the ear to the occipital gather without shooting out as stray long strands!
        if ((earTuckLengthFactor < 0.38 || templeIsShortSwept) && isLateralTempleOrigin) {
          if (isDetachedM[mCur] === 0 && isDetachedM[mNext] === 1) {
            break;
          }
          const maxTempleArc = templeIsShortSwept
            ? faceUnit * 0.56
            : faceUnit * 0.34;
          const passedBehindEar =
            qz < earCz - earRz * (0.95 + 0.45 * templeFill);
          const droppedBelowEarRear =
            qz < earCz - earRz * 0.35 &&
            qy < earCy - earRy * (templeIsShortSwept ? 1.05 : 0.78);
          if (
            (passedBehindEar && upLen + dnLen > maxTempleArc) ||
            droppedBelowEarRear
          ) {
            break;
          }
        }

        // Stop cleanly at sharp sculpted tuft step-offs on short multi-tuft hair,
        // while allowing long behind-the-ear tucked locks and alternating detached braid lobes / cuff transitions to continue smoothly!
        const sPrevTri = samples[scalpTriIdx[mCur]];
        const sNextTri = samples[scalpTriIdx[mNext]];
        const rawNormDot =
          sPrevTri.nx * sNextTri.nx +
          sPrevTri.ny * sNextTri.ny +
          sPrevTri.nz * sNextTri.nz;
        const proxyNormDot =
          sPrevTri.pnx * sNextTri.pnx +
          sPrevTri.pny * sNextTri.pny +
          sPrevTri.pnz * sNextTri.pnz;
        const isDetachedStep =
          isDetachedM[mCur] === 1 || isDetachedM[mNext] === 1;
        if (isDetachedStep) {
          if (proxyNormDot < -0.25) {
            break;
          }
        } else if (earTuckLengthFactor > 0.45) {
          if (
            rawNormDot < 0.05 &&
            proxyNormDot < 0.18 &&
            sNextTri.cavity > 0.52
          ) {
            break;
          }
        } else if (rawNormDot < 0.08 && sNextTri.cavity > 0.48) {
          break;
        }

        if (dnCount >= 14) {
          const prev14Idx = (dnCount - 14) * 3;
          const netDisp = Math.hypot(
            qx - dnPtsBuf[prev14Idx],
            qy - dnPtsBuf[prev14Idx + 1],
            qz - dnPtsBuf[prev14Idx + 2]
          );
          if (netDisp < stepSize * 5.6) break;
        }

        const segD = Math.hypot(qx - px, qy - py, qz - pz);
        if (upLen + dnLen + segD > localMaxLockArc) break;
        dnLen += segD;

        dnPtsBuf[dnCount * 3] = qx;
        dnPtsBuf[dnCount * 3 + 1] = qy;
        dnPtsBuf[dnCount * 3 + 2] = qz;
        dnTriBuf[dnCount] = mNext;
        dnCount++;

        const nfx = lockFlow[mNext * 3];
        const nfy = lockFlow[mNext * 3 + 1];
        const nfz = lockFlow[mNext * 3 + 2];
        const dnDot = nfx * dx + nfy * dy + nfz * dz;
        const allowBraidWeaveTurnDn =
          isDetachedM[mNext] === 1 && nfy < -0.14 && dnDot > -0.26;
        if (dnDot < 0.18 && !allowBraidWeaveTurnDn) {
          break;
        }

        dx = dx * 0.28 + nfx * 0.72;
        dy = dy * 0.28 + nfy * 0.72;
        dz = dz * 0.28 + nfz * 0.72;
        const dl = Math.hypot(dx, dy, dz) || 1;
        dx /= dl;
        dy /= dl;
        dz /= dl;
        px = qx;
        py = qy;
        pz = qz;
        mCur = mNext;
      }
    }

    const nPts = upCount + 1 + dnCount;
    if (nPts < 2) {
      // Micro-tuft fallback: short local lock segment aligned with `mSeed`'s tangent flow
      const halfSpan = Math.max(
        0.009,
        Math.sqrt(Math.max(1e-6, s0.area)) * 1.15
      );
      const fx = lockFlow[mSeed * 3];
      const fy = lockFlow[mSeed * 3 + 1];
      const fz = lockFlow[mSeed * 3 + 2];
      const pts = new Float32Array([
        s0.px - fx * halfSpan,
        s0.py - fy * halfSpan,
        s0.pz - fz * halfSpan,
        s0.px + fx * halfSpan,
        s0.py + fy * halfSpan,
        s0.pz + fz * halfSpan,
      ]);
      const triIndices = new Int32Array([mSeed, mSeed]);
      return { pts, triIndices, nPts: 2, arcLength: halfSpan * 2 };
    }

    const pts = new Float32Array(nPts * 3);
    const triIndices = new Int32Array(nPts);
    let writePtr = 0;

    for (let i = upCount - 1; i >= 0; i--) {
      pts[writePtr * 3] = upPtsBuf[i * 3];
      pts[writePtr * 3 + 1] = upPtsBuf[i * 3 + 1];
      pts[writePtr * 3 + 2] = upPtsBuf[i * 3 + 2];
      triIndices[writePtr] = upTriBuf[i];
      writePtr++;
    }

    pts[writePtr * 3] = s0.px;
    pts[writePtr * 3 + 1] = s0.py;
    pts[writePtr * 3 + 2] = s0.pz;
    triIndices[writePtr] = mSeed;
    writePtr++;

    for (let i = 0; i < dnCount; i++) {
      pts[writePtr * 3] = dnPtsBuf[i * 3];
      pts[writePtr * 3 + 1] = dnPtsBuf[i * 3 + 1];
      pts[writePtr * 3 + 2] = dnPtsBuf[i * 3 + 2];
      triIndices[writePtr] = dnTriBuf[i];
      writePtr++;
    }

    let arcLength = 0;
    let flowAlignSum = 0;
    for (let i = 1; i < nPts; i++) {
      const sdx = pts[i * 3] - pts[(i - 1) * 3];
      const sdy = pts[i * 3 + 1] - pts[(i - 1) * 3 + 1];
      const sdz = pts[i * 3 + 2] - pts[(i - 1) * 3 + 2];
      arcLength += Math.hypot(sdx, sdy, sdz);
      const mSeg = triIndices[i - 1];
      flowAlignSum +=
        sdx * lockFlow[mSeg * 3] +
        sdy * lockFlow[mSeg * 3 + 1] +
        sdz * lockFlow[mSeg * 3 + 2];
      if (
        cranialPolarityDirections &&
        !isDetachedM[mSeg] &&
        samples[scalpTriIdx[mSeg]].py >= chinY
      ) {
        const aSeg = scalpActivePos[mSeg];
        flowAlignSum +=
          (sdx * cranialPolarityDirections[aSeg * 3] +
            sdy * cranialPolarityDirections[aSeg * 3 + 1] +
            sdz * cranialPolarityDirections[aSeg * 3 + 2]) *
          1.25;
      }
    }

    // Enforce strict unidirectional root-to-tip lock orientation (eliminates 180-deg anti-parallel locks)
    if (flowAlignSum < 0) {
      const half = nPts >>> 1;
      for (let i = 0; i < half; i++) {
        const j = nPts - 1 - i;
        for (let c = 0; c < 3; c++) {
          const tmpP = pts[i * 3 + c];
          pts[i * 3 + c] = pts[j * 3 + c];
          pts[j * 3 + c] = tmpP;
        }
        const tmpT = triIndices[i];
        triIndices[i] = triIndices[j];
        triIndices[j] = tmpT;
      }
    }

    return { pts, triIndices, nPts, arcLength };
  };

  // Discover natural downstream sculpted lock tips (no topological neighbor further along +lockFlow)
  // Exclude ear-cutout rim triangles on long hairstyles because those triangles funnel BEHIND the ear rather than terminating at the ear!
  const tipSeeds: number[] = [];
  for (let m = 0; m < M; m++) {
    if ((m & 511) === 0) yield 0;
    if (earTuckLengthFactor > 0.42 && hasEarCutoutBoundary[m] === 1) continue;
    const t = scalpTriIdx[m];
    const s = samples[t];
    const fx = lockFlow[m * 3];
    const fy = lockFlow[m * 3 + 1];
    const fz = lockFlow[m * 3 + 2];

    let maxForward = 0;
    for (let k = 0; k < 3; k++) {
      const w = triWeldedIndices[t * 3 + k];
      for (let ptr = vertOffsets[w]; ptr < vertOffsets[w + 1]; ptr++) {
        const nb = vertScalpTris[ptr];
        if (nb === m) continue;
        const snb = samples[scalpTriIdx[nb]];
        const fwd =
          (snb.px - s.px) * fx + (snb.py - s.py) * fy + (snb.pz - s.pz) * fz;
        if (fwd > maxForward) maxForward = fwd;
      }
    }

    if (maxForward < 0.0055) {
      tipSeeds.push(m);
    }
  }

  // Sort tip seeds so lowest / most prominent sculpted hero locks (e.g. cheek S-lock & chest locks) seed first
  tipSeeds.sort((a, b) => {
    const sa = samples[scalpTriIdx[a]];
    const sb = samples[scalpTriIdx[b]];
    const scoreA = -sa.py + (hasRibbonBoundary[a] ? 0.25 : 0);
    const scoreB = -sb.py + (hasRibbonBoundary[b] ? 0.25 : 0);
    return scoreB - scoreA;
  });

  // Track surface coverage distance `triMinDistSq[m]` across all M active scalp triangles
  const triMinDistSq = new Float64Array(M).fill(Infinity);
  const rawLocks: RawTracedLock[] = [];
  const maxMacroLocks = isShortHaircut ? 460 : M > 15000 ? 480 : 360;
  const coverRadius = isShortHaircut ? 0.028 : 0.036;

  const markCoverage = (traced: RawTracedLock) => {
    const { pts, nPts } = traced;
    for (let p = 0; p < nPts; p++) {
      const x = pts[p * 3];
      const y = pts[p * 3 + 1];
      const z = pts[p * 3 + 2];

      let tx: number, ty: number, tz: number;
      if (p === 0) {
        tx = pts[3] - x;
        ty = pts[4] - y;
        tz = pts[5] - z;
      } else {
        tx = x - pts[(p - 1) * 3];
        ty = y - pts[(p - 1) * 3 + 1];
        tz = z - pts[(p - 1) * 3 + 2];
      }
      const tl = Math.hypot(tx, ty, tz) || 1;
      tx /= tl;
      ty /= tl;
      tz /= tl;

      const minGx = Math.floor((x - coverRadius) / triCellSize);
      const maxGx = Math.floor((x + coverRadius) / triCellSize);
      const minGy = Math.floor((y - coverRadius) / triCellSize);
      const maxGy = Math.floor((y + coverRadius) / triCellSize);
      const minGz = Math.floor((z - coverRadius) / triCellSize);
      const maxGz = Math.floor((z + coverRadius) / triCellSize);

      for (let gz = minGz; gz <= maxGz; gz++) {
        for (let gy = minGy; gy <= maxGy; gy++) {
          for (let gx = minGx; gx <= maxGx; gx++) {
            let m = triCellHead[hashGrid3D(gx, gy, gz)];
            while (m !== -1) {
              const s = samples[scalpTriIdx[m]];
              const dx = s.px - x;
              const dy = s.py - y;
              const dz = s.pz - z;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 < triMinDistSq[m]) {
                const fDot =
                  lockFlow[m * 3] * tx +
                  lockFlow[m * 3 + 1] * ty +
                  lockFlow[m * 3 + 2] * tz;
                if (fDot > 0.15) {
                  triMinDistSq[m] = d2;
                }
              }
              m = triCellNext[m];
            }
          }
        }
      }
    }
  };

  // Phase 1: Seed primary Macro-Locks from prominent sculpted lock tips
  const tipMinUncoveredSq = isShortHaircut ? 0.017 * 0.017 : 0.021 * 0.021;
  const minPrimaryLockLen =
    earTuckLengthFactor > 0.5 ? Math.max(0.18, faceUnit * 0.44) : 0.028;
  for (let i = 0; i < tipSeeds.length && rawLocks.length < 220; i++) {
    if ((i & 7) === 0) yield 0;
    const mTip = tipSeeds[i];
    if (triMinDistSq[mTip] <= tipMinUncoveredSq) continue;
    const traced = traceBidirectionalLock(mTip);
    const reqPrimaryLen =
      isDetachedM[mTip] === 1
        ? 0.036
        : templeIsShortSwept
          ? Math.max(0.055, faceUnit * 0.18)
          : minPrimaryLockLen;
    if (traced.arcLength < reqPrimaryLen) continue;
    rawLocks.push(traced);
    markCoverage(traced);
  }

  // Phase 2: Farthest-point complete surface coverage fill (covers all layered short-hair tufts, braid weave lobes, brush tail & crown locks)
  const targetCoverDistSq =
    hasDetachedBraidOrTail ? 0.016 * 0.016 : isShortHaircut ? 0.017 * 0.017 : 0.021 * 0.021;
  const minPhase2LongLockLen = Math.max(0.22, faceUnit * 0.52);
  while (rawLocks.length < maxMacroLocks) {
    yield 0;
    let worstM = -1;
    let worstScore = targetCoverDistSq;

    for (let m = 0; m < M; m++) {
      if ((m & 2047) === 0) yield 0;
      const d2 = triMinDistSq[m];
      if (d2 <= targetCoverDistSq) continue;
      const cappedD2 = Math.min(0.16, d2);
      const crownPriority =
        1 +
        0.22 * samples[scalpTriIdx[m]].yNorm +
        0.18 * earCutoutWeight[m] +
        (isDetachedM[m] === 1 ? 0.24 : 0);
      const score = cappedD2 * crownPriority;
      if (score > worstScore) {
        worstScore = score;
        worstM = m;
      }
    }

    if (worstM === -1) break;

    const traced = traceBidirectionalLock(worstM);
    // Preserve genuine braid weave lobes, lower brush tufts, and swept-back temple locks while rejecting micro-stubs on loose hair
    const minReqPhase2 =
      isDetachedM[worstM] === 1
        ? 0.034
        : isShortHaircut
          ? 0.032
          : templeIsShortSwept
            ? Math.max(0.055, faceUnit * 0.18)
            : earTuckLengthFactor > 0.5
              ? minPhase2LongLockLen
              : 0.032;
    if (traced.arcLength < minReqPhase2) {
      triMinDistSq[worstM] = 0;
      continue;
    }
    rawLocks.push(traced);
    markCoverage(traced);
    // Guarantee strict termination even on degenerate triangles
    if (triMinDistSq[worstM] > targetCoverDistSq * 0.5) {
      triMinDistSq[worstM] = 0;
    }
  }

  if (rawLocks.length === 0) {
    return { locks: [], triangleLockIds };
  }

  // Resample every traced Macro-Lock to 40 high-resolution stations FIRST so lock IDs 0..K-1 capture fine ear & dome curvature!
  const stationCount = 40;
  const K = rawLocks.length;
  const locks: ExtractedMacroLock[] = new Array(K);

  for (let lid = 0; lid < K; lid++) {
    if ((lid & 3) === 0) yield 0;
    const raw = rawLocks[lid];
    const nRaw = raw.nPts;
    let pts = raw.pts;

    // 2 gentle interior smoothing passes (preserving exact root & tip endpoints)
    if (nRaw >= 4) {
      let scratch = new Float32Array(nRaw * 3);
      for (let pass = 0; pass < 2; pass++) {
        scratch.set(pts);
        for (let k = 1; k < nRaw - 1; k++) {
          scratch[k * 3] =
            pts[(k - 1) * 3] * 0.22 +
            pts[k * 3] * 0.56 +
            pts[(k + 1) * 3] * 0.22;
          scratch[k * 3 + 1] =
            pts[(k - 1) * 3 + 1] * 0.22 +
            pts[k * 3 + 1] * 0.56 +
            pts[(k + 1) * 3 + 1] * 0.22;
          scratch[k * 3 + 2] =
            pts[(k - 1) * 3 + 2] * 0.22 +
            pts[k * 3 + 2] * 0.56 +
            pts[(k + 1) * 3 + 2] * 0.22;
        }
        pts = scratch;
        scratch = new Float32Array(nRaw * 3);
      }
    }

    const cumLen = new Float32Array(nRaw);
    let totalLen = 0;
    for (let k = 1; k < nRaw; k++) {
      totalLen += Math.hypot(
        pts[k * 3] - pts[(k - 1) * 3],
        pts[k * 3 + 1] - pts[(k - 1) * 3 + 1],
        pts[k * 3 + 2] - pts[(k - 1) * 3 + 2]
      );
      cumLen[k] = totalLen;
    }
    totalLen = Math.max(0.012, totalLen);

    const spinePositions = new Float32Array(stationCount * 3);
    const spineTangents = new Float32Array(stationCount * 3);
    const widthAxes = new Float32Array(stationCount * 3);
    const normalAxes = new Float32Array(stationCount * 3);
    const spineColors = new Float32Array(stationCount * 3);
    const spineProxyNormals = new Float32Array(stationCount * 3);
    const spineCavities = new Float32Array(stationCount);
    const stationRootPositions = new Float32Array(stationCount * 3);
    const stationScalpWeights = new Float32Array(stationCount);

    let segPtr = 0;
    for (let s = 0; s < stationCount; s++) {
      const targetD = (s / (stationCount - 1)) * cumLen[nRaw - 1];
      while (segPtr < nRaw - 2 && cumLen[segPtr + 1] < targetD) {
        segPtr++;
      }
      const d0 = cumLen[segPtr];
      const d1 = cumLen[segPtr + 1];
      const alpha = d1 > d0 + 1e-7 ? (targetD - d0) / (d1 - d0) : 0;
      const inv = 1 - alpha;

      spinePositions[s * 3] =
        pts[segPtr * 3] * inv + pts[(segPtr + 1) * 3] * alpha;
      spinePositions[s * 3 + 1] =
        pts[segPtr * 3 + 1] * inv + pts[(segPtr + 1) * 3 + 1] * alpha;
      spinePositions[s * 3 + 2] =
        pts[segPtr * 3 + 2] * inv + pts[(segPtr + 1) * 3 + 2] * alpha;

      const m0 = raw.triIndices[segPtr];
      const m1 = raw.triIndices[Math.min(nRaw - 1, segPtr + 1)];
      const a0 = scalpActivePos[m0];
      const a1 = scalpActivePos[m1];
      const tri0 = samples[scalpTriIdx[m0]];
      const tri1 = samples[scalpTriIdx[m1]];

      spineColors[s * 3] =
        sampleCleanColors[a0 * 3] * inv + sampleCleanColors[a1 * 3] * alpha;
      spineColors[s * 3 + 1] =
        sampleCleanColors[a0 * 3 + 1] * inv +
        sampleCleanColors[a1 * 3 + 1] * alpha;
      spineColors[s * 3 + 2] =
        sampleCleanColors[a0 * 3 + 2] * inv +
        sampleCleanColors[a1 * 3 + 2] * alpha;

      const pnx = tri0.pnx * inv + tri1.pnx * alpha;
      const pny = tri0.pny * inv + tri1.pny * alpha;
      const pnz = tri0.pnz * inv + tri1.pnz * alpha;
      const pnl = Math.hypot(pnx, pny, pnz) || 1;
      spineProxyNormals[s * 3] = pnx / pnl;
      spineProxyNormals[s * 3 + 1] = pny / pnl;
      spineProxyNormals[s * 3 + 2] = pnz / pnl;

      spineCavities[s] = tri0.cavity * inv + tri1.cavity * alpha;

      stationRootPositions[s * 3] =
        inferredRootPositions[a0 * 3] * inv +
        inferredRootPositions[a1 * 3] * alpha;
      stationRootPositions[s * 3 + 1] =
        inferredRootPositions[a0 * 3 + 1] * inv +
        inferredRootPositions[a1 * 3 + 1] * alpha;
      stationRootPositions[s * 3 + 2] =
        inferredRootPositions[a0 * 3 + 2] * inv +
        inferredRootPositions[a1 * 3 + 2] * alpha;
    }

    for (let s = 0; s < stationCount; s++) {
      let tx: number, ty: number, tz: number;
      if (s === 0) {
        tx = spinePositions[3] - spinePositions[0];
        ty = spinePositions[4] - spinePositions[1];
        tz = spinePositions[5] - spinePositions[2];
      } else if (s === stationCount - 1) {
        tx = spinePositions[s * 3] - spinePositions[(s - 1) * 3];
        ty = spinePositions[s * 3 + 1] - spinePositions[(s - 1) * 3 + 1];
        tz = spinePositions[s * 3 + 2] - spinePositions[(s - 1) * 3 + 2];
      } else {
        tx = spinePositions[(s + 1) * 3] - spinePositions[(s - 1) * 3];
        ty = spinePositions[(s + 1) * 3 + 1] - spinePositions[(s - 1) * 3 + 1];
        tz = spinePositions[(s + 1) * 3 + 2] - spinePositions[(s - 1) * 3 + 2];
      }
      const tl = Math.hypot(tx, ty, tz) || 1;
      tx /= tl;
      ty /= tl;
      tz /= tl;

      spineTangents[s * 3] = tx;
      spineTangents[s * 3 + 1] = ty;
      spineTangents[s * 3 + 2] = tz;

      let nx = spineProxyNormals[s * 3];
      let ny = spineProxyNormals[s * 3 + 1];
      let nz = spineProxyNormals[s * 3 + 2];
      const nDotT = nx * tx + ny * ty + nz * tz;
      nx -= nDotT * tx;
      ny -= nDotT * ty;
      nz -= nDotT * tz;
      let nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-4) {
        nx = 0;
        ny = 0;
        nz = 1;
        nl = 1;
      }
      nx /= nl;
      ny /= nl;
      nz /= nl;

      if (s === 0) {
        const outDx = spinePositions[0] - cranCx;
        const outDy = spinePositions[1] - cranCy;
        const outDz = spinePositions[2] - cranCz;
        if (nx * outDx + ny * outDy + nz * outDz < 0) {
          nx = -nx;
          ny = -ny;
          nz = -nz;
        }
      } else if (
        nx * normalAxes[(s - 1) * 3] +
          ny * normalAxes[(s - 1) * 3 + 1] +
          nz * normalAxes[(s - 1) * 3 + 2] <
        0
      ) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
      }

      normalAxes[s * 3] = nx;
      normalAxes[s * 3 + 1] = ny;
      normalAxes[s * 3 + 2] = nz;

      const wx = ty * nz - tz * ny;
      const wy = tz * nx - tx * nz;
      const wz = tx * ny - ty * nx;
      const wl = Math.hypot(wx, wy, wz) || 1;
      widthAxes[s * 3] = wx / wl;
      widthAxes[s * 3 + 1] = wy / wl;
      widthAxes[s * 3 + 2] = wz / wl;
    }

    const inferredRootOrigin: [number, number, number] = [
      stationRootPositions[0],
      stationRootPositions[1],
      stationRootPositions[2],
    ];

    locks[lid] = {
      id: lid,
      arcLength: totalLen,
      surfaceArea: 0,
      stationCount,
      inferredRootOrigin,
      spinePositions,
      spineTangents,
      widthAxes,
      normalAxes,
      halfWidths: new Float32Array(stationCount).fill(0.015),
      halfThicknesses: new Float32Array(stationCount).fill(0.006),
      spineColors,
      spineProxyNormals,
      spineCavities,
      stationRootPositions,
      stationScalpWeights,
    };
  }

  // Index all K * 40 stations in a 3D spatial hash to partition 100% of active scalp triangles cleanly
  const stCellSize = 0.048;
  const totalStations = K * stationCount;
  const stCellHead = new Int32Array(GRID_BUCKETS).fill(-1);
  const stCellNext = new Int32Array(totalStations).fill(-1);
  const stationHintDetached = new Uint8Array(totalStations);

  for (let lid = 0; lid < K; lid++) {
    if ((lid & 3) === 0) yield 0;
    const pos = locks[lid].spinePositions;
    const raw = rawLocks[lid];
    const nRaw = raw.nPts;
    for (let s = 0; s < stationCount; s++) {
      const gIdx = lid * stationCount + s;
      const rawIdx = Math.min(
        nRaw - 1,
        Math.round((s / (stationCount - 1)) * (nRaw - 1))
      );
      if (isDetachedM[raw.triIndices[rawIdx]] === 1) {
        stationHintDetached[gIdx] = 1;
      }
      const h = hashGrid3D(
        Math.floor(pos[s * 3] / stCellSize),
        Math.floor(pos[s * 3 + 1] / stCellSize),
        Math.floor(pos[s * 3 + 2] / stCellSize)
      );
      stCellNext[gIdx] = stCellHead[h];
      stCellHead[h] = gIdx;
    }
  }

  const widthBuckets: number[][][] = Array.from({ length: K }, () =>
    Array.from({ length: stationCount }, () => [])
  );
  const thickBuckets: number[][][] = Array.from({ length: K }, () =>
    Array.from({ length: stationCount }, () => [])
  );
  const stationAreaAcc = new Float64Array(totalStations);
  const stationDetachedArea = new Float64Array(totalStations);
  const stationRootSum = new Float64Array(totalStations * 3);

  for (let m = 0; m < M; m++) {
    if ((m & 127) === 0) yield 0;
    const t = scalpTriIdx[m];
    const tri = samples[t];
    const triDetached = isDetachedM[m];
    const fx = lockFlow[m * 3];
    const fy = lockFlow[m * 3 + 1];
    const fz = lockFlow[m * 3 + 2];

    const gx = Math.floor(tri.px / stCellSize);
    const gy = Math.floor(tri.py / stCellSize);
    const gz = Math.floor(tri.pz / stCellSize);

    let bestLock = -1;
    let bestStation = 0;
    let bestCost = Infinity;

    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          let gIdx = stCellHead[hashGrid3D(gx + dx, gy + dy, gz + dz)];
          while (gIdx !== -1) {
            const lid = (gIdx / stationCount) | 0;
            const st = gIdx - lid * stationCount;
            const lk = locks[lid];

            const sx = lk.spinePositions[st * 3];
            const sy = lk.spinePositions[st * 3 + 1];
            const sz = lk.spinePositions[st * 3 + 2];
            const rx = tri.px - sx;
            const ry = tri.py - sy;
            const rz = tri.pz - sz;
            const d2 = rx * rx + ry * ry + rz * rz;
            if (d2 > 0.095 * 0.095) {
              gIdx = stCellNext[gIdx];
              continue;
            }

            const fDot =
              fx * lk.spineTangents[st * 3] +
              fy * lk.spineTangents[st * 3 + 1] +
              fz * lk.spineTangents[st * 3 + 2];
            const flowPenalty =
              fDot >= 0.45 ? 1.0 : fDot >= 0.0 ? 1.55 : 3.6;
            const detachPenalty =
              triDetached !== stationHintDetached[gIdx] ? 6.5 : 1.0;
            const airPenalty =
              detachedCount > 0 &&
              isEmptyExteriorAirBetween &&
              d2 > 0.015 * 0.015 &&
              isEmptyExteriorAirBetween(tri.px, tri.py, tri.pz, sx, sy, sz)
                ? 42.0
                : 1.0;

            const cost = d2 * flowPenalty * detachPenalty * airPenalty;
            if (cost < bestCost) {
              bestCost = cost;
              bestLock = lid;
              bestStation = st;
            }
            gIdx = stCellNext[gIdx];
          }
        }
      }
    }

    // Guaranteed fallback scan so 0 triangles are ever left unassigned (still penalizing open-air bridges!)
    if (bestLock === -1) {
      for (let lid = 0; lid < K; lid++) {
        const lk = locks[lid];
        for (let st = 0; st < stationCount; st++) {
          const gIdx = lid * stationCount + st;
          const sx = lk.spinePositions[st * 3];
          const sy = lk.spinePositions[st * 3 + 1];
          const sz = lk.spinePositions[st * 3 + 2];
          const rx = tri.px - sx;
          const ry = tri.py - sy;
          const rz = tri.pz - sz;
          const d2 = rx * rx + ry * ry + rz * rz;
          const fDot =
            fx * lk.spineTangents[st * 3] +
            fy * lk.spineTangents[st * 3 + 1] +
            fz * lk.spineTangents[st * 3 + 2];
          const detachPenalty =
            triDetached !== stationHintDetached[gIdx] ? 6.5 : 1.0;
          const airPenalty =
            detachedCount > 0 &&
            isEmptyExteriorAirBetween &&
            d2 > 0.016 * 0.016 &&
            isEmptyExteriorAirBetween(tri.px, tri.py, tri.pz, sx, sy, sz)
              ? 42.0
              : 1.0;
          const cost =
            d2 * (fDot >= 0.2 ? 1.0 : 2.4) * detachPenalty * airPenalty;
          if (cost < bestCost) {
            bestCost = cost;
            bestLock = lid;
            bestStation = st;
          }
        }
      }
    }

    triangleLockIds[t] = bestLock;
    const lk = locks[bestLock];
    lk.surfaceArea += tri.area;

    const gChosen = bestLock * stationCount + bestStation;
    stationAreaAcc[gChosen] += tri.area;
    if (triDetached === 1) {
      stationDetachedArea[gChosen] += tri.area;
    }

    const aPos = scalpActivePos[m];
    stationRootSum[gChosen * 3] += inferredRootPositions[aPos * 3] * tri.area;
    stationRootSum[gChosen * 3 + 1] +=
      inferredRootPositions[aPos * 3 + 1] * tri.area;
    stationRootSum[gChosen * 3 + 2] +=
      inferredRootPositions[aPos * 3 + 2] * tri.area;

    const rx = tri.px - lk.spinePositions[bestStation * 3];
    const ry = tri.py - lk.spinePositions[bestStation * 3 + 1];
    const rz = tri.pz - lk.spinePositions[bestStation * 3 + 2];

    const wProj = Math.abs(
      rx * lk.widthAxes[bestStation * 3] +
        ry * lk.widthAxes[bestStation * 3 + 1] +
        rz * lk.widthAxes[bestStation * 3 + 2]
    );
    const nProj = Math.abs(
      rx * lk.normalAxes[bestStation * 3] +
        ry * lk.normalAxes[bestStation * 3 + 1] +
        rz * lk.normalAxes[bestStation * 3 + 2]
    );
    widthBuckets[bestLock][bestStation].push(wProj);
    thickBuckets[bestLock][bestStation].push(nProj);
  }

  // Finalize per-station cross-section envelopes (halfWidths, halfThicknesses), smooth curved dermal root spines & follicle weights
  const rawHW = new Float32Array(stationCount);
  const rawHT = new Float32Array(stationCount);
  const rootSmoothScratch = new Float32Array(stationCount * 3);

  for (let lid = 0; lid < K; lid++) {
    if ((lid & 3) === 0) yield 0;
    const lk = locks[lid];
    const fallbackHW = THREE.MathUtils.clamp(
      Math.sqrt(Math.max(1e-6, lk.surfaceArea) / Math.max(0.03, lk.arcLength)) *
        0.62,
      0.009,
      0.036
    );
    const maxScalpStation = Math.round(
      (stationCount - 1) * (isShortHaircut ? 0.78 : 0.62)
    );

    for (let s = 0; s < stationCount; s++) {
      const gIdx = lid * stationCount + s;
      const stArea = stationAreaAcc[gIdx];
      if (stArea > 1e-8) {
        lk.stationRootPositions[s * 3] = stationRootSum[gIdx * 3] / stArea;
        lk.stationRootPositions[s * 3 + 1] =
          stationRootSum[gIdx * 3 + 1] / stArea;
        lk.stationRootPositions[s * 3 + 2] =
          stationRootSum[gIdx * 3 + 2] / stArea;
      }

      // Determine whether station `s` sits on the attached cranial scalp growth dome vs detached braid / brush / free-hanging lock
      const sx = lk.spinePositions[s * 3];
      const sy = lk.spinePositions[s * 3 + 1];
      const sz = lk.spinePositions[s * 3 + 2];
      const stIsDetached =
        stationHintDetached[gIdx] === 1 ||
        (stArea > 1e-8 && stationDetachedArea[gIdx] > stArea * 0.45);

      const qCran = Math.hypot(
        (sx - cranCx) / cranRx,
        (sy - cranCy) / cranRy,
        (sz - cranCz) / cranRz
      );
      const inFrontOfFace =
        sz > noseZ - faceUnit * 0.38 &&
        sy < foreheadHairlineY - faceUnit * 0.08;

      if (stIsDetached) {
        lk.stationScalpWeights[s] = 0;
      } else if (s === 0) {
        lk.stationScalpWeights[s] = Math.max(
          1e-5,
          stArea || lk.surfaceArea * 0.15
        );
      } else if (
        !inFrontOfFace &&
        sy >= chinY + faceUnit * 0.12 &&
        qCran <= 1.38 &&
        s <= maxScalpStation
      ) {
        lk.stationScalpWeights[s] = Math.max(
          stArea,
          isShortHaircut ? lk.surfaceArea * 0.02 : 0
        );
      } else {
        lk.stationScalpWeights[s] = 0;
      }

      const wb = widthBuckets[lid][s];
      const tb = thickBuckets[lid][s];
      if (wb.length >= 2) {
        wb.sort((a, b) => a - b);
        rawHW[s] = THREE.MathUtils.clamp(
          wb[Math.min(wb.length - 1, Math.floor(wb.length * 0.9))] * 1.14,
          0.0085,
          0.044
        );
      } else {
        rawHW[s] = fallbackHW * (1 - (s / (stationCount - 1)) * 0.38);
      }

      if (tb.length >= 2) {
        tb.sort((a, b) => a - b);
        rawHT[s] = THREE.MathUtils.clamp(
          tb[Math.min(tb.length - 1, Math.floor(tb.length * 0.88))] * 1.08,
          0.0035,
          0.024
        );
      } else {
        rawHT[s] = THREE.MathUtils.clamp(rawHW[s] * 0.4, 0.0035, 0.014);
      }

      // Cinch spine, medial root, width, and thickness cleanly inside any RigidCuffAnchor waist channel
      if (cuffAnchors && cuffAnchors.length > 0) {
        for (let ci = 0; ci < cuffAnchors.length; ci++) {
          const cuff = cuffAnchors[ci];
          if (sy < cuff.minY - 0.005 || sy > cuff.maxY + 0.005) continue;
          const rcx = sx - cuff.center[0];
          const rcy = sy - cuff.center[1];
          const rcz = sz - cuff.center[2];
          const axProj =
            rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
          let radX = rcx - axProj * cuff.axis[0];
          let radY = rcy - axProj * cuff.axis[1];
          let radZ = rcz - axProj * cuff.axis[2];
          const radDist = Math.hypot(radX, radY, radZ);
          if (radDist <= cuff.outerRadius * 1.38 + 0.008) {
            const maxSpineR = Math.max(0.0025, cuff.innerRadius * 0.52);
            if (radDist > maxSpineR) {
              const sClamp = maxSpineR / radDist;
              radX *= sClamp;
              radY *= sClamp;
              radZ *= sClamp;
              lk.spinePositions[s * 3] =
                cuff.center[0] + axProj * cuff.axis[0] + radX;
              lk.spinePositions[s * 3 + 1] =
                cuff.center[1] + axProj * cuff.axis[1] + radY;
              lk.spinePositions[s * 3 + 2] =
                cuff.center[2] + axProj * cuff.axis[2] + radZ;
            }
            lk.stationRootPositions[s * 3] =
              cuff.center[0] + axProj * cuff.axis[0];
            lk.stationRootPositions[s * 3 + 1] =
              cuff.center[1] + axProj * cuff.axis[1];
            lk.stationRootPositions[s * 3 + 2] =
              cuff.center[2] + axProj * cuff.axis[2];
            rawHW[s] = Math.min(
              rawHW[s],
              Math.max(0.0032, cuff.innerRadius * 0.68)
            );
            rawHT[s] = Math.min(
              rawHT[s],
              Math.max(0.0028, cuff.innerRadius * 0.64)
            );
          }
        }
      }
    }

    // 3 gentle smoothing passes on `stationRootPositions` so each 40-station lock's dermal root spine is a silky-smooth curve
    for (let pass = 0; pass < 3; pass++) {
      rootSmoothScratch.set(lk.stationRootPositions);
      for (let s = 1; s < stationCount - 1; s++) {
        rootSmoothScratch[s * 3] =
          lk.stationRootPositions[(s - 1) * 3] * 0.25 +
          lk.stationRootPositions[s * 3] * 0.5 +
          lk.stationRootPositions[(s + 1) * 3] * 0.25;
        rootSmoothScratch[s * 3 + 1] =
          lk.stationRootPositions[(s - 1) * 3 + 1] * 0.25 +
          lk.stationRootPositions[s * 3 + 1] * 0.5 +
          lk.stationRootPositions[(s + 1) * 3 + 1] * 0.25;
        rootSmoothScratch[s * 3 + 2] =
          lk.stationRootPositions[(s - 1) * 3 + 2] * 0.25 +
          lk.stationRootPositions[s * 3 + 2] * 0.5 +
          lk.stationRootPositions[(s + 1) * 3 + 2] * 0.25;
      }
      lk.stationRootPositions.set(rootSmoothScratch);
    }

    lk.inferredRootOrigin = [
      lk.stationRootPositions[0],
      lk.stationRootPositions[1],
      lk.stationRootPositions[2],
    ];

    for (let s = 0; s < stationCount; s++) {
      const sPrev = Math.max(0, s - 1);
      const sNext = Math.min(stationCount - 1, s + 1);
      const tipDecay = hasDetachedBraidOrTail ? 0.34 : 0.62;
      const tipTaper = 1 - Math.pow(s / (stationCount - 1), 3.4) * tipDecay;
      lk.halfWidths[s] =
        (rawHW[sPrev] + rawHW[s] * 2 + rawHW[sNext]) * 0.25 * tipTaper;
      lk.halfThicknesses[s] =
        (rawHT[sPrev] + rawHT[s] * 2 + rawHT[sNext]) * 0.25 * tipTaper;
    }
  }

  return {
    locks,
    triangleLockIds,
  };
}

/**
 * Builds @uni15g-style colored Macro-Lock mesh + bright Root-to-Tip centerline spines
 * for visual inspection of Stage 3b's lock decomposition.
 */
export function buildMacroLockDiagnosticGeometries(
  surface: AnalyzedSurface,
  decomposition: MacroLockDecomposition
): {
  coloredLocksMeshGeometry: THREE.BufferGeometry;
  lockSpinesLineGeometry: THREE.BufferGeometry;
} {
  const { triangleLockIds, locks } = decomposition;
  let countTris = 0;
  for (let t = 0; t < surface.totalTriangles; t++) {
    if (triangleLockIds[t] >= 0) countTris++;
  }

  const posOut = new Float32Array(countTris * 9);
  const normOut = new Float32Array(countTris * 9);
  const colOut = new Float32Array(countTris * 9);

  let ptr = 0;
  for (let t = 0; t < surface.totalTriangles; t++) {
    const lid = triangleLockIds[t];
    if (lid < 0) continue;
    const pal = LOCK_PREVIEW_PALETTE[lid % LOCK_PREVIEW_PALETTE.length];
    const cavShade = 1 - surface.samples[t].cavity * 0.35;

    for (let k = 0; k < 3; k++) {
      const rIdx = surface.triRawIndices[t * 3 + k];
      posOut[ptr] = surface.rawPositions[rIdx * 3];
      posOut[ptr + 1] = surface.rawPositions[rIdx * 3 + 1];
      posOut[ptr + 2] = surface.rawPositions[rIdx * 3 + 2];

      normOut[ptr] = surface.rawNormals[rIdx * 3];
      normOut[ptr + 1] = surface.rawNormals[rIdx * 3 + 1];
      normOut[ptr + 2] = surface.rawNormals[rIdx * 3 + 2];

      colOut[ptr] = pal[0] * cavShade;
      colOut[ptr + 1] = pal[1] * cavShade;
      colOut[ptr + 2] = pal[2] * cavShade;
      ptr += 3;
    }
  }

  const coloredLocksMeshGeometry = new THREE.BufferGeometry();
  coloredLocksMeshGeometry.setAttribute(
    'position',
    new THREE.BufferAttribute(posOut, 3)
  );
  coloredLocksMeshGeometry.setAttribute(
    'normal',
    new THREE.BufferAttribute(normOut, 3)
  );
  coloredLocksMeshGeometry.setAttribute(
    'color',
    new THREE.BufferAttribute(colOut, 3)
  );

  // Build centerline spine segments (bright gold at scalp root -> crisp white-cyan at lock tip)
  const linePos: number[] = [];
  const lineCol: number[] = [];
  for (let i = 0; i < locks.length; i++) {
    const lk = locks[i];
    const M = lk.stationCount;
    for (let s = 0; s < M - 1; s++) {
      const t0 = s / (M - 1);
      const t1 = (s + 1) / (M - 1);
      const n0x = lk.normalAxes[s * 3] * 0.003;
      const n0y = lk.normalAxes[s * 3 + 1] * 0.003;
      const n0z = lk.normalAxes[s * 3 + 2] * 0.003;
      const n1x = lk.normalAxes[(s + 1) * 3] * 0.003;
      const n1y = lk.normalAxes[(s + 1) * 3 + 1] * 0.003;
      const n1z = lk.normalAxes[(s + 1) * 3 + 2] * 0.003;

      linePos.push(
        lk.spinePositions[s * 3] + n0x,
        lk.spinePositions[s * 3 + 1] + n0y,
        lk.spinePositions[s * 3 + 2] + n0z,
        lk.spinePositions[(s + 1) * 3] + n1x,
        lk.spinePositions[(s + 1) * 3 + 1] + n1y,
        lk.spinePositions[(s + 1) * 3 + 2] + n1z
      );
      lineCol.push(
        0.98 * (1 - t0) + 0.35 * t0,
        0.78 * (1 - t0) + 0.96 * t0,
        0.25 * (1 - t0) + 0.92 * t0,
        0.98 * (1 - t1) + 0.35 * t1,
        0.78 * (1 - t1) + 0.96 * t1,
        0.25 * (1 - t1) + 0.92 * t1
      );
    }
  }

  const lockSpinesLineGeometry = new THREE.BufferGeometry();
  lockSpinesLineGeometry.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(linePos, 3)
  );
  lockSpinesLineGeometry.setAttribute(
    'color',
    new THREE.Float32BufferAttribute(lineCol, 3)
  );

  return {
    coloredLocksMeshGeometry,
    lockSpinesLineGeometry,
  };
}
