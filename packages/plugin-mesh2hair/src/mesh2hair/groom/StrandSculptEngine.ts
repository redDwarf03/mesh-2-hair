import * as THREE from 'three';
import { runStepsToCompletion, type ProgressSteps } from '../incremental';
import {
  computeCurvePointTangent,
  stepSideBishopFrame,
} from '../strandFrameMath';
import type {
  GroomSculptConfig,
  SegmentedHairVolume,
  StrandSculptSnapshot,
  TracedStrandCloud,
} from '../types';

const _sculptTanScratch = new Float64Array(3);
const _sculptFrameScratch = new Float64Array(6);

export interface SculptViewportContext {
  /** projectionMatrix * viewMatrix * modelRoot.matrixWorld */
  mvpMatrix: THREE.Matrix4;
  /** modelRoot.matrixWorld inverse (used to map camera basis into model-local space) */
  invModelMatrix: THREE.Matrix4;
  /** Camera world position */
  cameraWorldPos: THREE.Vector3;
  /** Camera world forward direction (unit) */
  cameraWorldForward: THREE.Vector3;
  /** Camera world right direction (unit) */
  cameraWorldRight: THREE.Vector3;
  /** Camera world up direction (unit) */
  cameraWorldUp: THREE.Vector3;
  /** True for PerspectiveCamera, false for OrthographicCamera */
  isPerspective: boolean;
  /** Vertical field of view in radians (for perspective) */
  fovRad: number;
  /** Visible vertical height in world units (for orthographic) */
  orthoHeight: number;
  /** Canvas CSS pixel width */
  width: number;
  /** Canvas CSS pixel height */
  height: number;
}

export interface SculptOperationResult {
  modifiedCount: number;
  deletedCount: number;
  /** Bitmask (length = strandCount) marking which strands need vertex buffer refresh */
  dirtyMask: Uint8Array;
}

const _localCamPos = new THREE.Vector3();
const _localCamFwd = new THREE.Vector3();
const _localCamRight = new THREE.Vector3();
const _localCamUp = new THREE.Vector3();
const _rotMat = new THREE.Matrix3();

export function createDefaultGroomSculptConfig(): GroomSculptConfig {
  return {
    enabled: false,
    tool: 'comb',
    radiusPx: 68,
    strength: 0.65,
    mirrorX: false,
    preserveLength: true,
    avoidCollision: true,
    affectThrough: false,
    invert: false,
  };
}

/**
 * Ensures `cloud.strandActive` is initialized (all 1s).
 */
export function ensureStrandActiveMask(cloud: TracedStrandCloud): Uint8Array {
  if (!cloud.strandActive || cloud.strandActive.length !== cloud.strandCount) {
    cloud.strandActive = new Uint8Array(cloud.strandCount);
    cloud.strandActive.fill(1);
  }
  return cloud.strandActive;
}

/**
 * Counts active and deleted strands in a cloud.
 */
export function countActiveStrands(cloud: TracedStrandCloud): {
  active: number;
  deleted: number;
} {
  const mask = cloud.strandActive;
  if (!mask || mask.length !== cloud.strandCount) {
    return { active: cloud.strandCount, deleted: 0 };
  }
  let active = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] !== 0) active++;
  }
  return { active, deleted: cloud.strandCount - active };
}

/**
 * Captures a deep, immutable snapshot of mutable strand buffers for Undo/Redo & Reset Sculpt.
 */
export function captureStrandSculptSnapshot(
  cloud: TracedStrandCloud
): StrandSculptSnapshot {
  const active = ensureStrandActiveMask(cloud);
  return {
    strandCount: cloud.strandCount,
    pointsPerStrand: cloud.pointsPerStrand,
    positions: new Float32Array(cloud.positions),
    colors: new Float32Array(cloud.colors),
    proxyNormals: new Float32Array(cloud.proxyNormals),
    pointMeta: new Float32Array(cloud.pointMeta),
    strandActive: new Uint8Array(active),
  };
}

/**
 * Restores a previously captured sculpt snapshot onto `cloud` and recomputes all strand frames.
 */
export function restoreStrandSculptSnapshot(
  cloud: TracedStrandCloud,
  snapshot: StrandSculptSnapshot
): boolean {
  return runStepsToCompletion(restoreStrandSculptSnapshotSteps(cloud, snapshot));
}

/**
 * Time-sliceable form of {@link restoreStrandSculptSnapshot}: yields the share of strand frames
 * recomputed. `cloud` is only partly restored until it finishes.
 */
export function* restoreStrandSculptSnapshotSteps(
  cloud: TracedStrandCloud,
  snapshot: StrandSculptSnapshot
): ProgressSteps<boolean> {
  if (
    cloud.strandCount !== snapshot.strandCount ||
    cloud.pointsPerStrand !== snapshot.pointsPerStrand
  ) {
    return false;
  }
  cloud.positions.set(snapshot.positions);
  cloud.colors.set(snapshot.colors);
  cloud.proxyNormals.set(snapshot.proxyNormals);
  cloud.pointMeta.set(snapshot.pointMeta);
  const active = ensureStrandActiveMask(cloud);
  active.set(snapshot.strandActive);

  for (let s = 0; s < cloud.strandCount; s++) {
    if ((s & 1023) === 0) yield s / cloud.strandCount;
    recomputeSingleStrandFrames(cloud, s);
  }
  return true;
}

/**
 * Recomputes tangent, parallel-transport side vector, and fiber normal for a single strand `s`.
 */
export function recomputeSingleStrandFrames(
  cloud: TracedStrandCloud,
  s: number
): void {
  const P = cloud.pointsPerStrand;
  if (P <= 0) return;
  const base = s * P * 3;
  const pos = cloud.positions;
  const tan = cloud.tangents;
  const side = cloud.sideVectors;
  const fNorm = cloud.fiberNormals;

  // Keep existing root side orientation so ribbon roll doesn't jump during sculpting
  let prevSx = side[base];
  let prevSy = side[base + 1];
  let prevSz = side[base + 2];
  if (Math.hypot(prevSx, prevSy, prevSz) < 1e-4) {
    prevSx = 1;
    prevSy = 0;
    prevSz = 0;
  }

  let prevTx = tan[base];
  let prevTy = tan[base + 1];
  let prevTz = tan[base + 2];
  if (Math.hypot(prevTx, prevTy, prevTz) < 1e-4) {
    prevTx = 0;
    prevTy = -1;
    prevTz = 0;
  }

  for (let p = 0; p < P; p++) {
    const idx = base + p * 3;
    computeCurvePointTangent(
      pos,
      base,
      P,
      p,
      _sculptTanScratch,
      prevTx,
      prevTy,
      prevTz
    );
    const tx = _sculptTanScratch[0];
    const ty = _sculptTanScratch[1];
    const tz = _sculptTanScratch[2];
    prevTx = tx;
    prevTy = ty;
    prevTz = tz;

    tan[idx] = tx;
    tan[idx + 1] = ty;
    tan[idx + 2] = tz;

    stepSideBishopFrame(
      tx,
      ty,
      tz,
      prevSx,
      prevSy,
      prevSz,
      _sculptFrameScratch
    );
    const sx = _sculptFrameScratch[0];
    const sy = _sculptFrameScratch[1];
    const sz = _sculptFrameScratch[2];

    side[idx] = sx;
    side[idx + 1] = sy;
    side[idx + 2] = sz;
    prevSx = sx;
    prevSy = sy;
    prevSz = sz;

    fNorm[idx] = _sculptFrameScratch[3];
    fNorm[idx + 1] = _sculptFrameScratch[4];
    fNorm[idx + 2] = _sculptFrameScratch[5];
  }
}

/**
 * Extracts camera position & orthonormal basis in model-local space.
 */
function extractLocalCameraBasis(ctx: SculptViewportContext): {
  pos: THREE.Vector3;
  fwd: THREE.Vector3;
  right: THREE.Vector3;
  up: THREE.Vector3;
  modelScale: number;
} {
  _localCamPos.copy(ctx.cameraWorldPos).applyMatrix4(ctx.invModelMatrix);

  _rotMat.setFromMatrix4(ctx.invModelMatrix);
  _localCamFwd.copy(ctx.cameraWorldForward).applyMatrix3(_rotMat);
  const invScale = _localCamFwd.length() || 1;
  _localCamFwd.divideScalar(invScale);
  _localCamRight.copy(ctx.cameraWorldRight).applyMatrix3(_rotMat).normalize();
  _localCamUp.copy(ctx.cameraWorldUp).applyMatrix3(_rotMat).normalize();

  return {
    pos: _localCamPos,
    fwd: _localCamFwd,
    right: _localCamRight,
    up: _localCamUp,
    modelScale: 1 / invScale,
  };
}

/**
 * Projects model-local point (x, y, z) to screen CSS pixels (sx, sy) and NDC z (-1..1).
 * Returns false if behind near clip plane.
 */
function projectLocalPointToScreen(
  x: number,
  y: number,
  z: number,
  mvp: Float32Array | number[],
  halfW: number,
  halfH: number,
  out: [number, number, number]
): boolean {
  const clipX = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
  const clipY = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
  const clipZ = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
  const clipW = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  if (clipW <= 1e-4) return false;
  const invW = 1 / clipW;
  out[0] = (clipX * invW + 1) * halfW;
  out[1] = (1 - clipY * invW) * halfH;
  out[2] = clipZ * invW;
  return true;
}

/**
 * Checks if a local 3D point is occluded behind the anatomical cranium ellipsoid from `camPos`.
 */
function isOccludedByCranium(
  px: number,
  py: number,
  pz: number,
  camX: number,
  camY: number,
  camZ: number,
  volume: SegmentedHairVolume | null
): boolean {
  if (!volume) return false;
  const [cx, cy, cz] = volume.semantics.craniumCenter;
  const [crx, cry, crz] = volume.semantics.craniumRadii;
  // Slightly inset ellipsoid so strands resting tightly on scalp are never falsely occluded
  const rx = Math.max(0.12, crx * 0.88);
  const ry = Math.max(0.14, cry * 0.88);
  const rz = Math.max(0.12, crz * 0.88);

  const ox = (camX - cx) / rx;
  const oy = (camY - cy) / ry;
  const oz = (camZ - cz) / rz;

  const dx = (px - camX) / rx;
  const dy = (py - camY) / ry;
  const dz = (pz - camZ) / rz;

  const a = dx * dx + dy * dy + dz * dz;
  if (a < 1e-8) return false;
  const b = 2 * (ox * dx + oy * dy + oz * dz);
  const c = ox * ox + oy * oy + oz * oz - 1;
  const disc = b * b - 4 * a * c;
  if (disc <= 0) return false;

  const sqrtDisc = Math.sqrt(disc);
  const t0 = (-b - sqrtDisc) / (2 * a);
  const t1 = (-b + sqrtDisc) / (2 * a);
  // Point lies strictly behind the cranium if segment [0, 1] enters and exits before reaching t=0.96
  return t0 > 0.02 && t1 < 0.96;
}

/**
 * Enforces root-to-tip segment arc-length preservation (Blender `curves_sculpt_comb.cc` style)
 * while keeping the scalp root (p = 0) firmly pinned.
 */
function enforceStrandLengthConstraint(
  positions: Float32Array,
  base: number,
  P: number,
  restLengths: Float32Array,
  iterations = 3
): void {
  for (let iter = 0; iter < iterations; iter++) {
    for (let p = 1; p < P; p++) {
      const iA = base + (p - 1) * 3;
      const iB = base + p * 3;
      const targetL = restLengths[p - 1];
      const dx = positions[iB] - positions[iA];
      const dy = positions[iB + 1] - positions[iA + 1];
      const dz = positions[iB + 2] - positions[iA + 2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist > 1e-6) {
        const scale = targetL / dist;
        positions[iB] = positions[iA] + dx * scale;
        positions[iB + 1] = positions[iA + 1] + dy * scale;
        positions[iB + 2] = positions[iA + 2] + dz * scale;
      }
    }
  }
}

/**
 * Pushes sculpted strand points outside the anatomical cranium ellipsoid & face skin barrier.
 */
function enforceHeadCollision(
  positions: Float32Array,
  base: number,
  P: number,
  volume: SegmentedHairVolume | null
): void {
  if (!volume) return;
  const sem = volume.semantics;
  const [cx, cy, cz] = sem.craniumCenter;
  const [crx, cry, crz] = sem.craniumRadii;
  const rx = Math.max(0.14, crx * 0.96);
  const ry = Math.max(0.16, cry * 0.96);
  const rz = Math.max(0.14, crz * 0.96);

  for (let p = 1; p < P; p++) {
    const idx = base + p * 3;
    let px = positions[idx];
    let py = positions[idx + 1];
    let pz = positions[idx + 2];

    const nx = (px - cx) / rx;
    const ny = (py - cy) / ry;
    const nz = (pz - cz) / rz;
    const rho = Math.hypot(nx, ny, nz);
    if (rho < 1.0 && rho > 1e-5) {
      const s = 1.005 / rho;
      px = cx + (px - cx) * s;
      py = cy + (py - cy) * s;
      pz = cz + (pz - cz) * s;
    }

    // Face skin barrier (front face region below hairline & above chin)
    if (
      py < sem.foreheadHairlineY &&
      py > sem.chinY - sem.faceUnit * 0.1 &&
      Math.abs(px - sem.noseTip[0]) < sem.faceUnit * 0.65 &&
      pz > cz
    ) {
      const barrierZ = sem.getFaceSkinBarrierZ(px, py);
      if (Number.isFinite(barrierZ) && pz < barrierZ + 0.008) {
        pz = barrierZ + 0.008;
      }
    }

    positions[idx] = px;
    positions[idx + 1] = py;
    positions[idx + 2] = pz;
  }
}

/**
 * 2D segment-segment intersection test between A(ax,ay)->B(bx,by) and C(cx,cy)->D(dx,dy).
 * Returns parameter `u in [0, 1]` along A->B if they intersect, or -1 otherwise.
 */
function intersectSegment2D(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const cdx = dx - cx;
  const cdy = dy - cy;
  const denom = abx * cdy - aby * cdx;
  if (Math.abs(denom) < 1e-8) return -1;

  const acx = cx - ax;
  const acy = cy - ay;
  const u = (acx * cdy - acy * cdx) / denom;
  const v = (acx * aby - acy * abx) / denom;
  if (u >= 0 && u <= 1 && v >= 0 && v <= 1) {
    return u;
  }
  return -1;
}

/**
 * Uniformly resamples a strand polyline of `srcCount` 3D points (and associated colors/proxyNormals/meta)
 * back onto `P` points along arc length so trimmed/grown strands keep razor-clean tapering & smooth shading.
 */
function resampleStrandInPlace(
  cloud: TracedStrandCloud,
  s: number,
  srcPos: Float32Array,
  srcCol: Float32Array,
  srcPnorm: Float32Array,
  srcMeta: Float32Array,
  srcCount: number
): void {
  const P = cloud.pointsPerStrand;
  const base = s * P * 3;

  const cumLen = new Float32Array(srcCount);
  let totalLen = 0;
  cumLen[0] = 0;
  for (let i = 1; i < srcCount; i++) {
    const dx = srcPos[i * 3] - srcPos[(i - 1) * 3];
    const dy = srcPos[i * 3 + 1] - srcPos[(i - 1) * 3 + 1];
    const dz = srcPos[i * 3 + 2] - srcPos[(i - 1) * 3 + 2];
    totalLen += Math.hypot(dx, dy, dz);
    cumLen[i] = totalLen;
  }

  if (totalLen < 1e-6) return;

  let seg = 0;
  for (let p = 0; p < P; p++) {
    const targetDist = (p / (P - 1)) * totalLen;
    while (seg < srcCount - 2 && cumLen[seg + 1] < targetDist) {
      seg++;
    }
    const d0 = cumLen[seg];
    const d1 = cumLen[seg + 1];
    const span = d1 - d0;
    const f = span > 1e-7 ? Math.min(1, Math.max(0, (targetDist - d0) / span)) : 0;

    const i0 = seg * 3;
    const i1 = (seg + 1) * 3;
    const dst = base + p * 3;

    cloud.positions[dst] = srcPos[i0] + (srcPos[i1] - srcPos[i0]) * f;
    cloud.positions[dst + 1] = srcPos[i0 + 1] + (srcPos[i1 + 1] - srcPos[i0 + 1]) * f;
    cloud.positions[dst + 2] = srcPos[i0 + 2] + (srcPos[i1 + 2] - srcPos[i0 + 2]) * f;

    cloud.colors[dst] = srcCol[i0] + (srcCol[i1] - srcCol[i0]) * f;
    cloud.colors[dst + 1] = srcCol[i0 + 1] + (srcCol[i1 + 1] - srcCol[i0 + 1]) * f;
    cloud.colors[dst + 2] = srcCol[i0 + 2] + (srcCol[i1 + 2] - srcCol[i0 + 2]) * f;

    let pnx = srcPnorm[i0] + (srcPnorm[i1] - srcPnorm[i0]) * f;
    let pny = srcPnorm[i0 + 1] + (srcPnorm[i1 + 1] - srcPnorm[i0 + 1]) * f;
    let pnz = srcPnorm[i0 + 2] + (srcPnorm[i1 + 2] - srcPnorm[i0 + 2]) * f;
    const pnl = Math.hypot(pnx, pny, pnz) || 1;
    cloud.proxyNormals[dst] = pnx / pnl;
    cloud.proxyNormals[dst + 1] = pny / pnl;
    cloud.proxyNormals[dst + 2] = pnz / pnl;

    cloud.pointMeta[dst] = srcMeta[i0] + (srcMeta[i1] - srcMeta[i0]) * f;
    cloud.pointMeta[dst + 1] = srcMeta[i0 + 1] + (srcMeta[i1 + 1] - srcMeta[i0 + 1]) * f;
    cloud.pointMeta[dst + 2] = srcMeta[i0 + 2] + (srcMeta[i1 + 2] - srcMeta[i0 + 2]) * f;
  }

  recomputeSingleStrandFrames(cloud, s);
}

/**
 * Trims a strand cleanly at segment `cutSeg` and interpolation parameter `u in [0, 1]`.
 * Deletes tiny stubs (`< 12%` of original arc length or `< 0.015` units), otherwise resamples smoothly.
 * Returns `'deleted'` | `'trimmed'`.
 */
function trimStrandAtSegment(
  cloud: TracedStrandCloud,
  s: number,
  cutSeg: number,
  u: number,
  activeMask: Uint8Array
): 'deleted' | 'trimmed' {
  const P = cloud.pointsPerStrand;
  const base = s * P * 3;

  // Measure original length & remaining length
  let origLen = 0;
  let remLen = 0;
  for (let p = 0; p < P - 1; p++) {
    const i0 = base + p * 3;
    const i1 = i0 + 3;
    const segLen = Math.hypot(
      cloud.positions[i1] - cloud.positions[i0],
      cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
      cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
    );
    origLen += segLen;
    if (p < cutSeg) {
      remLen += segLen;
    } else if (p === cutSeg) {
      remLen += segLen * u;
    }
  }

  if (
    (cutSeg === 0 && u < 0.35) ||
    remLen < Math.max(0.014, origLen * 0.13)
  ) {
    activeMask[s] = 0;
    return 'deleted';
  }

  // Build truncated polyline from 0..cutSeg + exact interpolated cut tip
  const srcCount = cutSeg + 2;
  const srcPos = new Float32Array(srcCount * 3);
  const srcCol = new Float32Array(srcCount * 3);
  const srcPnorm = new Float32Array(srcCount * 3);
  const srcMeta = new Float32Array(srcCount * 3);

  for (let p = 0; p <= cutSeg; p++) {
    const i = base + p * 3;
    const d = p * 3;
    srcPos[d] = cloud.positions[i];
    srcPos[d + 1] = cloud.positions[i + 1];
    srcPos[d + 2] = cloud.positions[i + 2];
    srcCol[d] = cloud.colors[i];
    srcCol[d + 1] = cloud.colors[i + 1];
    srcCol[d + 2] = cloud.colors[i + 2];
    srcPnorm[d] = cloud.proxyNormals[i];
    srcPnorm[d + 1] = cloud.proxyNormals[i + 1];
    srcPnorm[d + 2] = cloud.proxyNormals[i + 2];
    srcMeta[d] = cloud.pointMeta[i];
    srcMeta[d + 1] = cloud.pointMeta[i + 1];
    srcMeta[d + 2] = cloud.pointMeta[i + 2];
  }

  const iA = base + cutSeg * 3;
  const iB = base + (cutSeg + 1) * 3;
  const dTip = (cutSeg + 1) * 3;
  srcPos[dTip] = cloud.positions[iA] + (cloud.positions[iB] - cloud.positions[iA]) * u;
  srcPos[dTip + 1] = cloud.positions[iA + 1] + (cloud.positions[iB + 1] - cloud.positions[iA + 1]) * u;
  srcPos[dTip + 2] = cloud.positions[iA + 2] + (cloud.positions[iB + 2] - cloud.positions[iA + 2]) * u;
  srcCol[dTip] = cloud.colors[iA] + (cloud.colors[iB] - cloud.colors[iA]) * u;
  srcCol[dTip + 1] = cloud.colors[iA + 1] + (cloud.colors[iB + 1] - cloud.colors[iA + 1]) * u;
  srcCol[dTip + 2] = cloud.colors[iA + 2] + (cloud.colors[iB + 2] - cloud.colors[iA + 2]) * u;
  srcPnorm[dTip] = cloud.proxyNormals[iA] + (cloud.proxyNormals[iB] - cloud.proxyNormals[iA]) * u;
  srcPnorm[dTip + 1] = cloud.proxyNormals[iA + 1] + (cloud.proxyNormals[iB + 1] - cloud.proxyNormals[iA + 1]) * u;
  srcPnorm[dTip + 2] = cloud.proxyNormals[iA + 2] + (cloud.proxyNormals[iB + 2] - cloud.proxyNormals[iA + 2]) * u;
  srcMeta[dTip] = cloud.pointMeta[iA] + (cloud.pointMeta[iB] - cloud.pointMeta[iA]) * u;
  srcMeta[dTip + 1] = cloud.pointMeta[iA + 1] + (cloud.pointMeta[iB + 1] - cloud.pointMeta[iA + 1]) * u;
  srcMeta[dTip + 2] = cloud.pointMeta[iA + 2] + (cloud.pointMeta[iB + 2] - cloud.pointMeta[iA + 2]) * u;

  resampleStrandInPlace(cloud, s, srcPos, srcCol, srcPnorm, srcMeta, srcCount);
  return 'trimmed';
}

/**
 * Blender-style Scissors Cut Line (`cut`):
 * Slices any strand crossed by screen-space line `(x0, y0) -> (x1, y1)`.
 * When `config.affectThrough` is false, automatically respects cranium occlusion and front-layer depth
 * so trimming a visible second/inner layer won't chop hair on the opposite side of the head.
 */
export function applyScissorsCutStroke(
  cloud: TracedStrandCloud,
  volume: SegmentedHairVolume | null,
  config: GroomSculptConfig,
  ctx: SculptViewportContext,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): SculptOperationResult {
  const S = cloud.strandCount;
  const P = cloud.pointsPerStrand;
  const activeMask = ensureStrandActiveMask(cloud);
  const dirtyMask = new Uint8Array(S);

  const lineLen = Math.hypot(x1 - x0, y1 - y0);
  if (lineLen < 4 || S === 0 || P < 2) {
    return { modifiedCount: 0, deletedCount: 0, dirtyMask };
  }

  const mvp = ctx.mvpMatrix.elements;
  const halfW = ctx.width * 0.5;
  const halfH = ctx.height * 0.5;
  const cam = extractLocalCameraBasis(ctx);

  const minX = Math.min(x0, x1) - 4;
  const maxX = Math.max(x0, x1) + 4;
  const minY = Math.min(y0, y1) - 4;
  const maxY = Math.max(y0, y1) + 4;

  const projA: [number, number, number] = [0, 0, 0];
  const projB: [number, number, number] = [0, 0, 0];

  interface CutCandidate {
    strand: number;
    seg: number;
    u: number;
    viewDepth: number;
    cutX: number;
    cutY: number;
    cutZ: number;
  }

  const candidates: CutCandidate[] = [];
  let minDepth = Infinity;

  const evaluateCutLine = (
    lx0: number,
    ly0: number,
    lx1: number,
    ly1: number,
    bMinX: number,
    bMaxX: number,
    bMinY: number,
    bMaxY: number,
    reflectAcrossX: number | null = null
  ): number => {
    let localMinDepth = Infinity;
    for (let s = 0; s < S; s++) {
      if (activeMask[s] === 0 || dirtyMask[s] !== 0) continue;
      const base = s * P * 3;
      const rootX =
        reflectAcrossX !== null
          ? 2 * reflectAcrossX - cloud.positions[base]
          : cloud.positions[base];
      let prevOk = projectLocalPointToScreen(
        rootX,
        cloud.positions[base + 1],
        cloud.positions[base + 2],
        mvp,
        halfW,
        halfH,
        projA
      );

      for (let p = 0; p < P - 1; p++) {
        const iB = base + (p + 1) * 3;
        const bx =
          reflectAcrossX !== null
            ? 2 * reflectAcrossX - cloud.positions[iB]
            : cloud.positions[iB];
        const nextOk = projectLocalPointToScreen(
          bx,
          cloud.positions[iB + 1],
          cloud.positions[iB + 2],
          mvp,
          halfW,
          halfH,
          projB
        );

        if (prevOk && nextOk) {
          // Fast AABB reject in screen space
          const segMinX = projA[0] < projB[0] ? projA[0] : projB[0];
          const segMaxX = projA[0] > projB[0] ? projA[0] : projB[0];
          const segMinY = projA[1] < projB[1] ? projA[1] : projB[1];
          const segMaxY = projA[1] > projB[1] ? projA[1] : projB[1];

          if (
            segMaxX >= bMinX &&
            segMinX <= bMaxX &&
            segMaxY >= bMinY &&
            segMinY <= bMaxY
          ) {
            const u = intersectSegment2D(
              projA[0],
              projA[1],
              projB[0],
              projB[1],
              lx0,
              ly0,
              lx1,
              ly1
            );
            if (u >= 0) {
              const iA = base + p * 3;
              const ax =
                reflectAcrossX !== null
                  ? 2 * reflectAcrossX - cloud.positions[iA]
                  : cloud.positions[iA];
              const cx = ax + (bx - ax) * u;
              const cy =
                cloud.positions[iA + 1] +
                (cloud.positions[iB + 1] - cloud.positions[iA + 1]) * u;
              const cz =
                cloud.positions[iA + 2] +
                (cloud.positions[iB + 2] - cloud.positions[iA + 2]) * u;

              if (
                !config.affectThrough &&
                isOccludedByCranium(cx, cy, cz, cam.pos.x, cam.pos.y, cam.pos.z, volume)
              ) {
                // Skip hair behind the head
              } else {
                const viewDepth =
                  (cx - cam.pos.x) * cam.fwd.x +
                  (cy - cam.pos.y) * cam.fwd.y +
                  (cz - cam.pos.z) * cam.fwd.z;
                if (viewDepth < localMinDepth) localMinDepth = viewDepth;
                if (viewDepth < minDepth) minDepth = viewDepth;
                candidates.push({
                  strand: s,
                  seg: p,
                  u,
                  viewDepth,
                  cutX: cx,
                  cutY: cy,
                  cutZ: cz,
                });
                break; // First root-ward intersection severs the strand
              }
            }
          }
        }

        projA[0] = projB[0];
        projA[1] = projB[1];
        projA[2] = projB[2];
        prevOk = nextOk;
      }
    }
    return localMinDepth;
  };

  evaluateCutLine(x0, y0, x1, y1, minX, maxX, minY, maxY, null);

  if (candidates.length === 0) {
    return { modifiedCount: 0, deletedCount: 0, dirtyMask };
  }

  // Depth slice for front-only cutting (prevents slicing hair far behind the targeted lock)
  const depthThickness = volume
    ? Math.max(0.14, volume.semantics.faceUnit * 0.62)
    : 0.22;

  let modifiedCount = 0;
  let deletedCount = 0;

  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (!config.affectThrough && c.viewDepth > minDepth + depthThickness) {
      continue;
    }
    const res = trimStrandAtSegment(cloud, c.strand, c.seg, c.u, activeMask);
    dirtyMask[c.strand] = 1;
    modifiedCount++;
    if (res === 'deleted') deletedCount++;
  }

  // Exact 3D X-Mirror cut across nose symmetry plane via reflected virtual camera projection
  if (config.mirrorX && volume && modifiedCount > 0) {
    const noseX = volume.semantics.noseTip[0];
    const prevLen = candidates.length;
    const mirrorMinDepth = evaluateCutLine(
      x0,
      y0,
      x1,
      y1,
      minX,
      maxX,
      minY,
      maxY,
      noseX
    );
    const refCutDepth = Number.isFinite(mirrorMinDepth)
      ? Math.min(minDepth, mirrorMinDepth)
      : minDepth;
    for (let i = prevLen; i < candidates.length; i++) {
      const c = candidates[i];
      if (!config.affectThrough && c.viewDepth > refCutDepth + depthThickness) {
        continue;
      }
      const res = trimStrandAtSegment(cloud, c.strand, c.seg, c.u, activeMask);
      dirtyMask[c.strand] = 1;
      modifiedCount++;
      if (res === 'deleted') deletedCount++;
    }
  }

  return { modifiedCount, deletedCount, dirtyMask };
}

/**
 * Applies a single interactive brush dab for Blender Curves Sculpt tools:
 * - `comb`: directional drag along cursor motion with root-pinning & length preservation
 * - `delete`: cleanly removes unwanted strands under the brush (front-layer aware or X-Ray)
 * - `smooth`: Laplacian curve relaxation along strands
 * - `pinch`: gathers strand points toward 3D brush center (`invert` / Alt = repel / fan out)
 * - `growShrink`: shortens (or with `invert` / Alt, extends) strands smoothly along tip tangent
 * - `puff`: lifts strands outward from cranium center (`invert` / Alt = flatten inward)
 */
export function applyBrushSculptDab(
  cloud: TracedStrandCloud,
  volume: SegmentedHairVolume | null,
  config: GroomSculptConfig,
  ctx: SculptViewportContext,
  cursorX: number,
  cursorY: number,
  deltaX: number,
  deltaY: number,
  effectiveInvert: boolean
): SculptOperationResult {
  const S = cloud.strandCount;
  const P = cloud.pointsPerStrand;
  const activeMask = ensureStrandActiveMask(cloud);
  const dirtyMask = new Uint8Array(S);

  if (S === 0 || P < 2 || config.tool === 'cut') {
    return { modifiedCount: 0, deletedCount: 0, dirtyMask };
  }

  if (config.tool === 'comb' && Math.hypot(deltaX, deltaY) < 0.35) {
    return { modifiedCount: 0, deletedCount: 0, dirtyMask };
  }

  const mvp = ctx.mvpMatrix.elements;
  const halfW = ctx.width * 0.5;
  const halfH = ctx.height * 0.5;
  const cam = extractLocalCameraBasis(ctx);
  const rPx = Math.max(12, config.radiusPx);
  const rPxSq = rPx * rPx;

  let modifiedCount = 0;
  let deletedCount = 0;

  const restSegLens = new Float32Array(Math.max(1, P - 1));
  const smoothBuf = new Float32Array(P * 3);
  const proj: [number, number, number] = [0, 0, 0];

  const safeModelScale = Math.max(1e-4, cam.modelScale);

  const runSinglePass = (
    cxPx: number,
    cyPx: number,
    dxPx: number,
    dyPx: number,
    overrideLocalMove?: [number, number, number],
    skipAlreadyDirty = false,
    allowCraniumOccluded = false
  ): {
    hit: boolean;
    frontDepth: number;
    depthSlice: number;
    brushWorldRadius: number;
    brushCenterX: number;
    brushCenterY: number;
    brushCenterZ: number;
    moveX: number;
    moveY: number;
    moveZ: number;
  } => {
    // Pass 1: Find frontmost visible depth (in model-local units) inside the 2D brush circle
    let frontDepth = Infinity;
    let avgDepthSum = 0;
    let avgDepthCount = 0;

    for (let s = 0; s < S; s++) {
      if (activeMask[s] === 0 || (skipAlreadyDirty && dirtyMask[s] !== 0)) {
        continue;
      }
      const base = s * P * 3;
      for (let p = 1; p < P; p++) {
        const idx = base + p * 3;
        const x = cloud.positions[idx];
        const y = cloud.positions[idx + 1];
        const z = cloud.positions[idx + 2];
        if (!projectLocalPointToScreen(x, y, z, mvp, halfW, halfH, proj)) {
          continue;
        }
        const sx = proj[0] - cxPx;
        const sy = proj[1] - cyPx;
        if (sx * sx + sy * sy <= rPxSq) {
          if (
            !config.affectThrough &&
            !allowCraniumOccluded &&
            isOccludedByCranium(x, y, z, cam.pos.x, cam.pos.y, cam.pos.z, volume)
          ) {
            continue;
          }
          const d =
            (x - cam.pos.x) * cam.fwd.x +
            (y - cam.pos.y) * cam.fwd.y +
            (z - cam.pos.z) * cam.fwd.z;
          if (d < frontDepth) frontDepth = d;
          avgDepthSum += d;
          avgDepthCount++;
        }
      }
    }

    if (avgDepthCount === 0 || !Number.isFinite(frontDepth)) {
      return {
        hit: false,
        frontDepth: Infinity,
        depthSlice: 0,
        brushWorldRadius: 0,
        brushCenterX: 0,
        brushCenterY: 0,
        brushCenterZ: 0,
        moveX: 0,
        moveY: 0,
        moveZ: 0,
      };
    }

    // `frontDepth` is already in model-local units (`cam.pos` is in local space and `cam.fwd` is unit local);
    // in orthographic mode `ctx.orthoHeight` is in world units so divide only `orthoHeight` by `safeModelScale`.
    const refDepth = Math.max(0.1, frontDepth);
    const localVisibleH = ctx.isPerspective
      ? 2 * refDepth * Math.tan(ctx.fovRad * 0.5)
      : ctx.orthoHeight / safeModelScale;
    const localPerPx = localVisibleH / Math.max(1, ctx.height);
    const brushWorldRadius = rPx * localPerPx;
    const depthSlice = Math.max(0.08, brushWorldRadius * 1.45);

    // 3D brush center in model-local space at `frontDepth + min(depthSlice * 0.28, 0.06)`
    const ndcX = (cxPx / Math.max(1, ctx.width)) * 2 - 1;
    const ndcY = 1 - (cyPx / Math.max(1, ctx.height)) * 2;
    const brushDepth = frontDepth + Math.min(depthSlice * 0.28, 0.06);
    const planeLocalH = ctx.isPerspective
      ? 2 * Math.max(0.1, brushDepth) * Math.tan(ctx.fovRad * 0.5)
      : ctx.orthoHeight / safeModelScale;
    const planeLocalW = planeLocalH * (ctx.width / Math.max(1, ctx.height));
    const brushCenterX =
      cam.pos.x +
      cam.fwd.x * brushDepth +
      cam.right.x * (ndcX * planeLocalW * 0.5) +
      cam.up.x * (ndcY * planeLocalH * 0.5);
    const brushCenterY =
      cam.pos.y +
      cam.fwd.y * brushDepth +
      cam.right.y * (ndcX * planeLocalW * 0.5) +
      cam.up.y * (ndcY * planeLocalH * 0.5);
    const brushCenterZ =
      cam.pos.z +
      cam.fwd.z * brushDepth +
      cam.right.z * (ndcX * planeLocalW * 0.5) +
      cam.up.z * (ndcY * planeLocalH * 0.5);

    // 3D comb displacement vector in model-local space (or 3D X-mirrored displacement on symmetry pass)
    const moveX = overrideLocalMove
      ? overrideLocalMove[0]
      : (cam.right.x * dxPx - cam.up.x * dyPx) * localPerPx;
    const moveY = overrideLocalMove
      ? overrideLocalMove[1]
      : (cam.right.y * dxPx - cam.up.y * dyPx) * localPerPx;
    const moveZ = overrideLocalMove
      ? overrideLocalMove[2]
      : (cam.right.z * dxPx - cam.up.z * dyPx) * localPerPx;

    const strength = THREE.MathUtils.clamp(config.strength, 0.05, 1.0);
    const cranX = volume ? volume.semantics.craniumCenter[0] : 0;
    const cranY = volume ? volume.semantics.craniumCenter[1] : 1.0;
    const cranZ = volume ? volume.semantics.craniumCenter[2] : 0;

    // Pass 2: Mutate affected strands
    for (let s = 0; s < S; s++) {
      if (activeMask[s] === 0 || (skipAlreadyDirty && dirtyMask[s] !== 0)) {
        continue;
      }
      const base = s * P * 3;

      // Measure per-point weights inside the 2D brush circle
      let maxWeight = 0;
      let hitAny = false;
      const pointWeights = new Float32Array(P);

      for (let p = 1; p < P; p++) {
        const idx = base + p * 3;
        const x = cloud.positions[idx];
        const y = cloud.positions[idx + 1];
        const z = cloud.positions[idx + 2];
        if (!projectLocalPointToScreen(x, y, z, mvp, halfW, halfH, proj)) {
          continue;
        }
        const sx = proj[0] - cxPx;
        const sy = proj[1] - cyPx;
        const dSq = sx * sx + sy * sy;
        if (dSq > rPxSq) continue;

        if (!config.affectThrough && !allowCraniumOccluded) {
          const depth =
            (x - cam.pos.x) * cam.fwd.x +
            (y - cam.pos.y) * cam.fwd.y +
            (z - cam.pos.z) * cam.fwd.z;
          if (depth > frontDepth + depthSlice) continue;
          if (isOccludedByCranium(x, y, z, cam.pos.x, cam.pos.y, cam.pos.z, volume)) {
            continue;
          }
        }

        const rNorm = Math.sqrt(dSq) / rPx;
        // Blender smooth spherical/quartic falloff: (1 - r^2)^2
        const falloff = (1 - rNorm * rNorm) * (1 - rNorm * rNorm);
        // Root pin ramp: p = 0 always 0, p = 1 soft emergence, p >= 2 full freedom
        const rootRamp = p === 1 ? 0.38 : 1.0;
        const w = falloff * rootRamp;
        if (w > 1e-4) {
          pointWeights[p] = w;
          if (w > maxWeight) maxWeight = w;
          hitAny = true;
        }
      }

      if (!hitAny) continue;

      // --- Tool: DELETE ---
      if (config.tool === 'delete') {
        if (maxWeight > 0.08) {
          activeMask[s] = 0;
          dirtyMask[s] = 1;
          modifiedCount++;
          deletedCount++;
        }
        continue;
      }

      // --- Tool: GROW / SHRINK ---
      if (config.tool === 'growShrink') {
        // Default = Shrink (cleanly trim tips), Alt/invert = Grow
        const dir = effectiveInvert ? 1 : -1;
        const scaleFactor = 1 + dir * strength * maxWeight * 0.095;

        let origLen = 0;
        for (let p = 0; p < P - 1; p++) {
          const i0 = base + p * 3;
          const i1 = i0 + 3;
          origLen += Math.hypot(
            cloud.positions[i1] - cloud.positions[i0],
            cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
            cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
          );
        }

        const targetLen = origLen * scaleFactor;
        if (dir < 0 && targetLen < 0.018) {
          // Completely shrunk away -> remove cleanly
          activeMask[s] = 0;
          dirtyMask[s] = 1;
          modifiedCount++;
          deletedCount++;
          continue;
        }

        if (dir < 0) {
          // Shrink: find exact cut position at `targetLen` and resample smoothly
          let acc = 0;
          let cutSeg = P - 2;
          let cutU = 1;
          for (let p = 0; p < P - 1; p++) {
            const i0 = base + p * 3;
            const i1 = i0 + 3;
            const segL = Math.hypot(
              cloud.positions[i1] - cloud.positions[i0],
              cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
              cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
            );
            if (acc + segL >= targetLen) {
              cutSeg = p;
              cutU = segL > 1e-6 ? Math.min(1, Math.max(0, (targetLen - acc) / segL)) : 0;
              break;
            }
            acc += segL;
          }
          const res = trimStrandAtSegment(cloud, s, cutSeg, cutU, activeMask);
          dirtyMask[s] = 1;
          modifiedCount++;
          if (res === 'deleted') deletedCount++;
        } else {
          // Grow: extend tip along smoothed end tangent (+ tiny gravity droop) and resample
          const maxAllowedLen = volume ? volume.semantics.faceUnit * 4.5 : 1.8;
          if (origLen >= maxAllowedLen) continue;
          const addLen = Math.min(maxAllowedLen - origLen, targetLen - origLen);
          if (addLen < 1e-4) continue;

          const srcCount = P + 1;
          const srcPos = new Float32Array(srcCount * 3);
          const srcCol = new Float32Array(srcCount * 3);
          const srcPnorm = new Float32Array(srcCount * 3);
          const srcMeta = new Float32Array(srcCount * 3);

          for (let p = 0; p < P; p++) {
            const i = base + p * 3;
            const d = p * 3;
            srcPos[d] = cloud.positions[i];
            srcPos[d + 1] = cloud.positions[i + 1];
            srcPos[d + 2] = cloud.positions[i + 2];
            srcCol[d] = cloud.colors[i];
            srcCol[d + 1] = cloud.colors[i + 1];
            srcCol[d + 2] = cloud.colors[i + 2];
            srcPnorm[d] = cloud.proxyNormals[i];
            srcPnorm[d + 1] = cloud.proxyNormals[i + 1];
            srcPnorm[d + 2] = cloud.proxyNormals[i + 2];
            srcMeta[d] = cloud.pointMeta[i];
            srcMeta[d + 1] = cloud.pointMeta[i + 1];
            srcMeta[d + 2] = cloud.pointMeta[i + 2];
          }

          const tipBase = base + (P - 1) * 3;
          const prevBase = base + Math.max(0, P - 2) * 3;
          let tx = cloud.positions[tipBase] - cloud.positions[prevBase];
          let ty = cloud.positions[tipBase + 1] - cloud.positions[prevBase + 1] - 0.08 * addLen;
          let tz = cloud.positions[tipBase + 2] - cloud.positions[prevBase + 2];
          const tl = Math.hypot(tx, ty, tz) || 1;
          tx /= tl;
          ty /= tl;
          tz /= tl;

          const extD = P * 3;
          srcPos[extD] = cloud.positions[tipBase] + tx * addLen;
          srcPos[extD + 1] = cloud.positions[tipBase + 1] + ty * addLen;
          srcPos[extD + 2] = cloud.positions[tipBase + 2] + tz * addLen;
          srcCol[extD] = cloud.colors[tipBase];
          srcCol[extD + 1] = cloud.colors[tipBase + 1];
          srcCol[extD + 2] = cloud.colors[tipBase + 2];
          srcPnorm[extD] = cloud.proxyNormals[tipBase];
          srcPnorm[extD + 1] = cloud.proxyNormals[tipBase + 1];
          srcPnorm[extD + 2] = cloud.proxyNormals[tipBase + 2];
          srcMeta[extD] = cloud.pointMeta[tipBase];
          srcMeta[extD + 1] = cloud.pointMeta[tipBase + 1];
          srcMeta[extD + 2] = cloud.pointMeta[tipBase + 2];

          resampleStrandInPlace(cloud, s, srcPos, srcCol, srcPnorm, srcMeta, srcCount);
          if (config.avoidCollision) {
            enforceHeadCollision(cloud.positions, base, P, volume);
            recomputeSingleStrandFrames(cloud, s);
          }
          dirtyMask[s] = 1;
          modifiedCount++;
        }
        continue;
      }

      // Record rest segment lengths prior to displacement if preserveLength is active
      if (config.preserveLength) {
        for (let p = 0; p < P - 1; p++) {
          const i0 = base + p * 3;
          const i1 = i0 + 3;
          restSegLens[p] = Math.max(
            1e-5,
            Math.hypot(
              cloud.positions[i1] - cloud.positions[i0],
              cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
              cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
            )
          );
        }
      }

      // --- Tool: COMB ---
      if (config.tool === 'comb') {
        const combGain = 0.35 + strength * 0.95;
        for (let p = 1; p < P; p++) {
          const w = pointWeights[p] * combGain;
          if (w <= 0) continue;
          const idx = base + p * 3;
          cloud.positions[idx] += moveX * w;
          cloud.positions[idx + 1] += moveY * w;
          cloud.positions[idx + 2] += moveZ * w;
        }
      }
      // --- Tool: SMOOTH ---
      else if (config.tool === 'smooth') {
        for (let p = 0; p < P; p++) {
          const idx = base + p * 3;
          smoothBuf[p * 3] = cloud.positions[idx];
          smoothBuf[p * 3 + 1] = cloud.positions[idx + 1];
          smoothBuf[p * 3 + 2] = cloud.positions[idx + 2];
        }
        for (let p = 1; p < P - 1; p++) {
          const w = pointWeights[p] * strength * 0.55;
          if (w <= 0) continue;
          const idx = base + p * 3;
          const avgX = 0.5 * (smoothBuf[(p - 1) * 3] + smoothBuf[(p + 1) * 3]);
          const avgY = 0.5 * (smoothBuf[(p - 1) * 3 + 1] + smoothBuf[(p + 1) * 3 + 1]);
          const avgZ = 0.5 * (smoothBuf[(p - 1) * 3 + 2] + smoothBuf[(p + 1) * 3 + 2]);
          cloud.positions[idx] += (avgX - smoothBuf[p * 3]) * w;
          cloud.positions[idx + 1] += (avgY - smoothBuf[p * 3 + 1]) * w;
          cloud.positions[idx + 2] += (avgZ - smoothBuf[p * 3 + 2]) * w;
        }
        // Smooth tip extrapolation
        if (P >= 3 && pointWeights[P - 1] > 0) {
          const wTip = pointWeights[P - 1] * strength * 0.38;
          const iTip = base + (P - 1) * 3;
          const extX = 2 * smoothBuf[(P - 2) * 3] - smoothBuf[(P - 3) * 3];
          const extY = 2 * smoothBuf[(P - 2) * 3 + 1] - smoothBuf[(P - 3) * 3 + 1];
          const extZ = 2 * smoothBuf[(P - 2) * 3 + 2] - smoothBuf[(P - 3) * 3 + 2];
          cloud.positions[iTip] += (extX - smoothBuf[(P - 1) * 3]) * wTip;
          cloud.positions[iTip + 1] += (extY - smoothBuf[(P - 1) * 3 + 1]) * wTip;
          cloud.positions[iTip + 2] += (extZ - smoothBuf[(P - 1) * 3 + 2]) * wTip;
        }
      }
      // --- Tool: PINCH / CLUMP ---
      else if (config.tool === 'pinch') {
        const sign = effectiveInvert ? -1 : 1;
        for (let p = 1; p < P; p++) {
          const w = pointWeights[p] * strength * 0.14 * sign;
          if (Math.abs(w) <= 1e-6) continue;
          const idx = base + p * 3;
          // Project pull onto plane perpendicular to camera view direction so depth doesn't collapse
          const vx = brushCenterX - cloud.positions[idx];
          const vy = brushCenterY - cloud.positions[idx + 1];
          const vz = brushCenterZ - cloud.positions[idx + 2];
          const dFwd = vx * cam.fwd.x + vy * cam.fwd.y + vz * cam.fwd.z;
          const px = vx - cam.fwd.x * dFwd;
          const py = vy - cam.fwd.y * dFwd;
          const pz = vz - cam.fwd.z * dFwd;
          cloud.positions[idx] += px * w;
          cloud.positions[idx + 1] += py * w;
          cloud.positions[idx + 2] += pz * w;
        }
      }
      // --- Tool: PUFF / VOLUME ---
      else if (config.tool === 'puff') {
        const sign = effectiveInvert ? -1 : 1;
        const puffAmp = Math.max(0.012, brushWorldRadius * 0.24) * strength * sign;
        for (let p = 1; p < P; p++) {
          const w = pointWeights[p];
          if (w <= 0) continue;
          const idx = base + p * 3;
          let rx = cloud.positions[idx] - cranX;
          let ry = cloud.positions[idx + 1] - cranY;
          let rz = cloud.positions[idx + 2] - cranZ;
          const rl = Math.hypot(rx, ry, rz) || 1;
          rx /= rl;
          ry /= rl;
          rz /= rl;
          // Slightly blend with root emergence outward vector near scalp
          cloud.positions[idx] += rx * puffAmp * w;
          cloud.positions[idx + 1] += ry * puffAmp * w;
          cloud.positions[idx + 2] += rz * puffAmp * w;
        }
      }

      if (config.preserveLength) {
        enforceStrandLengthConstraint(cloud.positions, base, P, restSegLens, 3);
      }
      if (config.avoidCollision) {
        enforceHeadCollision(cloud.positions, base, P, volume);
        if (config.preserveLength) {
          enforceStrandLengthConstraint(cloud.positions, base, P, restSegLens, 2);
        }
      }

      recomputeSingleStrandFrames(cloud, s);
      dirtyMask[s] = 1;
      modifiedCount++;
    }

    return {
      hit: true,
      frontDepth,
      depthSlice,
      brushWorldRadius,
      brushCenterX,
      brushCenterY,
      brushCenterZ,
      moveX,
      moveY,
      moveZ,
    };
  };

  const primary = runSinglePass(cursorX, cursorY, deltaX, deltaY);

  // True 3D X-Mirror Symmetry pass across anatomical nose plane (`X = noseTip[0]`):
  // Projects X-reflected points `(2*noseX - x, y, z)` through the primary camera frustum so both
  // front/three-quarter and ±90° side/profile views get exact symmetric weights, depth isolation,
  // cranium occlusion, and 3D X-reflected displacement `(-moveX, moveY, moveZ)`!
  if (config.mirrorX && volume && primary.hit) {
    const noseX = volume.semantics.noseTip[0];
    const mirrorCenterX = 2 * noseX - primary.brushCenterX;
    const mirrorCenterY = primary.brushCenterY;
    const mirrorCenterZ = primary.brushCenterZ;
    const brushWorldRadius = primary.brushWorldRadius;
    const depthSlice = primary.depthSlice;

    // Measure mirrored frontDepth in reflected camera space so slight L/R asymmetry still isolates front layer
    let mirrorFrontDepth = primary.frontDepth;
    for (let s = 0; s < S; s++) {
      if (activeMask[s] === 0 || dirtyMask[s] !== 0) continue;
      const base = s * P * 3;
      for (let p = 1; p < P; p++) {
        const idx = base + p * 3;
        const rx = 2 * noseX - cloud.positions[idx];
        const ry = cloud.positions[idx + 1];
        const rz = cloud.positions[idx + 2];
        if (!projectLocalPointToScreen(rx, ry, rz, mvp, halfW, halfH, proj)) {
          continue;
        }
        const sx = proj[0] - cursorX;
        const sy = proj[1] - cursorY;
        if (sx * sx + sy * sy <= rPxSq) {
          if (
            !config.affectThrough &&
            isOccludedByCranium(rx, ry, rz, cam.pos.x, cam.pos.y, cam.pos.z, volume)
          ) {
            continue;
          }
          const d =
            (rx - cam.pos.x) * cam.fwd.x +
            (ry - cam.pos.y) * cam.fwd.y +
            (rz - cam.pos.z) * cam.fwd.z;
          if (d < mirrorFrontDepth) mirrorFrontDepth = d;
        }
      }
    }

    const mMoveX = -primary.moveX;
    const mMoveY = primary.moveY;
    const mMoveZ = primary.moveZ;
    const strength = THREE.MathUtils.clamp(config.strength, 0.05, 1.0);
    const cranX = volume.semantics.craniumCenter[0];
    const cranY = volume.semantics.craniumCenter[1];
    const cranZ = volume.semantics.craniumCenter[2];

    for (let s = 0; s < S; s++) {
      // Skip strands already touched in primary pass so midline-straddling strokes never double-apply
      if (activeMask[s] === 0 || dirtyMask[s] !== 0) continue;
      const base = s * P * 3;
      let maxWeight = 0;
      let hitAny = false;
      const pointWeights = new Float32Array(P);

      for (let p = 1; p < P; p++) {
        const idx = base + p * 3;
        const rx = 2 * noseX - cloud.positions[idx];
        const ry = cloud.positions[idx + 1];
        const rz = cloud.positions[idx + 2];
        if (!projectLocalPointToScreen(rx, ry, rz, mvp, halfW, halfH, proj)) {
          continue;
        }
        const sx = proj[0] - cursorX;
        const sy = proj[1] - cursorY;
        const dSq = sx * sx + sy * sy;
        if (dSq > rPxSq) continue;

        if (!config.affectThrough) {
          const depth =
            (rx - cam.pos.x) * cam.fwd.x +
            (ry - cam.pos.y) * cam.fwd.y +
            (rz - cam.pos.z) * cam.fwd.z;
          if (depth > mirrorFrontDepth + depthSlice) continue;
          if (isOccludedByCranium(rx, ry, rz, cam.pos.x, cam.pos.y, cam.pos.z, volume)) {
            continue;
          }
        }

        const rNorm = Math.sqrt(dSq) / rPx;
        const falloff = (1 - rNorm * rNorm) * (1 - rNorm * rNorm);
        const rootRamp = p === 1 ? 0.38 : 1.0;
        const w = falloff * rootRamp;
        if (w > 1e-4) {
          pointWeights[p] = w;
          if (w > maxWeight) maxWeight = w;
          hitAny = true;
        }
      }

      if (!hitAny) continue;

      if (config.tool === 'delete') {
        if (maxWeight > 0.08) {
          activeMask[s] = 0;
          dirtyMask[s] = 1;
          modifiedCount++;
          deletedCount++;
        }
        continue;
      }

      if (config.tool === 'growShrink') {
        const dir = effectiveInvert ? 1 : -1;
        const scaleFactor = 1 + dir * strength * maxWeight * 0.095;
        let origLen = 0;
        for (let p = 0; p < P - 1; p++) {
          const i0 = base + p * 3;
          const i1 = i0 + 3;
          origLen += Math.hypot(
            cloud.positions[i1] - cloud.positions[i0],
            cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
            cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
          );
        }
        const targetLen = origLen * scaleFactor;
        if (dir < 0 && targetLen < 0.018) {
          activeMask[s] = 0;
          dirtyMask[s] = 1;
          modifiedCount++;
          deletedCount++;
          continue;
        }
        if (dir < 0) {
          let acc = 0;
          let cutSeg = P - 2;
          let cutU = 1;
          for (let p = 0; p < P - 1; p++) {
            const i0 = base + p * 3;
            const i1 = i0 + 3;
            const segL = Math.hypot(
              cloud.positions[i1] - cloud.positions[i0],
              cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
              cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
            );
            if (acc + segL >= targetLen) {
              cutSeg = p;
              cutU =
                segL > 1e-6
                  ? Math.min(1, Math.max(0, (targetLen - acc) / segL))
                  : 0;
              break;
            }
            acc += segL;
          }
          const res = trimStrandAtSegment(cloud, s, cutSeg, cutU, activeMask);
          dirtyMask[s] = 1;
          modifiedCount++;
          if (res === 'deleted') deletedCount++;
        } else {
          const maxAllowedLen = volume.semantics.faceUnit * 4.5;
          if (origLen >= maxAllowedLen) continue;
          const addLen = Math.min(
            maxAllowedLen - origLen,
            targetLen - origLen
          );
          if (addLen < 1e-4) continue;
          const srcCount = P + 1;
          const srcPos = new Float32Array(srcCount * 3);
          const srcCol = new Float32Array(srcCount * 3);
          const srcPnorm = new Float32Array(srcCount * 3);
          const srcMeta = new Float32Array(srcCount * 3);
          for (let p = 0; p < P; p++) {
            const i = base + p * 3;
            const d = p * 3;
            srcPos[d] = cloud.positions[i];
            srcPos[d + 1] = cloud.positions[i + 1];
            srcPos[d + 2] = cloud.positions[i + 2];
            srcCol[d] = cloud.colors[i];
            srcCol[d + 1] = cloud.colors[i + 1];
            srcCol[d + 2] = cloud.colors[i + 2];
            srcPnorm[d] = cloud.proxyNormals[i];
            srcPnorm[d + 1] = cloud.proxyNormals[i + 1];
            srcPnorm[d + 2] = cloud.proxyNormals[i + 2];
            srcMeta[d] = cloud.pointMeta[i];
            srcMeta[d + 1] = cloud.pointMeta[i + 1];
            srcMeta[d + 2] = cloud.pointMeta[i + 2];
          }
          const tipBase = base + (P - 1) * 3;
          const prevBase = base + Math.max(0, P - 2) * 3;
          let tx = cloud.positions[tipBase] - cloud.positions[prevBase];
          let ty =
            cloud.positions[tipBase + 1] -
            cloud.positions[prevBase + 1] -
            0.08 * addLen;
          let tz = cloud.positions[tipBase + 2] - cloud.positions[prevBase + 2];
          const tl = Math.hypot(tx, ty, tz) || 1;
          tx /= tl;
          ty /= tl;
          tz /= tl;
          const extD = P * 3;
          srcPos[extD] = cloud.positions[tipBase] + tx * addLen;
          srcPos[extD + 1] = cloud.positions[tipBase + 1] + ty * addLen;
          srcPos[extD + 2] = cloud.positions[tipBase + 2] + tz * addLen;
          srcCol[extD] = cloud.colors[tipBase];
          srcCol[extD + 1] = cloud.colors[tipBase + 1];
          srcCol[extD + 2] = cloud.colors[tipBase + 2];
          srcPnorm[extD] = cloud.proxyNormals[tipBase];
          srcPnorm[extD + 1] = cloud.proxyNormals[tipBase + 1];
          srcPnorm[extD + 2] = cloud.proxyNormals[tipBase + 2];
          srcMeta[extD] = cloud.pointMeta[tipBase];
          srcMeta[extD + 1] = cloud.pointMeta[tipBase + 1];
          srcMeta[extD + 2] = cloud.pointMeta[tipBase + 2];
          resampleStrandInPlace(
            cloud,
            s,
            srcPos,
            srcCol,
            srcPnorm,
            srcMeta,
            srcCount
          );
          if (config.avoidCollision) {
            enforceHeadCollision(cloud.positions, base, P, volume);
            recomputeSingleStrandFrames(cloud, s);
          }
          dirtyMask[s] = 1;
          modifiedCount++;
        }
        continue;
      }

      if (config.preserveLength) {
        for (let p = 0; p < P - 1; p++) {
          const i0 = base + p * 3;
          const i1 = i0 + 3;
          restSegLens[p] = Math.max(
            1e-5,
            Math.hypot(
              cloud.positions[i1] - cloud.positions[i0],
              cloud.positions[i1 + 1] - cloud.positions[i0 + 1],
              cloud.positions[i1 + 2] - cloud.positions[i0 + 2]
            )
          );
        }
      }

      if (config.tool === 'comb') {
        const combGain = 0.35 + strength * 0.95;
        for (let p = 1; p < P; p++) {
          const w = pointWeights[p] * combGain;
          if (w <= 0) continue;
          const idx = base + p * 3;
          cloud.positions[idx] += mMoveX * w;
          cloud.positions[idx + 1] += mMoveY * w;
          cloud.positions[idx + 2] += mMoveZ * w;
        }
      } else if (config.tool === 'smooth') {
        for (let p = 0; p < P; p++) {
          const idx = base + p * 3;
          smoothBuf[p * 3] = cloud.positions[idx];
          smoothBuf[p * 3 + 1] = cloud.positions[idx + 1];
          smoothBuf[p * 3 + 2] = cloud.positions[idx + 2];
        }
        for (let p = 1; p < P - 1; p++) {
          const w = pointWeights[p] * strength * 0.55;
          if (w <= 0) continue;
          const idx = base + p * 3;
          const avgX = 0.5 * (smoothBuf[(p - 1) * 3] + smoothBuf[(p + 1) * 3]);
          const avgY =
            0.5 * (smoothBuf[(p - 1) * 3 + 1] + smoothBuf[(p + 1) * 3 + 1]);
          const avgZ =
            0.5 * (smoothBuf[(p - 1) * 3 + 2] + smoothBuf[(p + 1) * 3 + 2]);
          cloud.positions[idx] += (avgX - smoothBuf[p * 3]) * w;
          cloud.positions[idx + 1] += (avgY - smoothBuf[p * 3 + 1]) * w;
          cloud.positions[idx + 2] += (avgZ - smoothBuf[p * 3 + 2]) * w;
        }
        if (P >= 3 && pointWeights[P - 1] > 0) {
          const wTip = pointWeights[P - 1] * strength * 0.38;
          const iTip = base + (P - 1) * 3;
          const extX = 2 * smoothBuf[(P - 2) * 3] - smoothBuf[(P - 3) * 3];
          const extY =
            2 * smoothBuf[(P - 2) * 3 + 1] - smoothBuf[(P - 3) * 3 + 1];
          const extZ =
            2 * smoothBuf[(P - 2) * 3 + 2] - smoothBuf[(P - 3) * 3 + 2];
          cloud.positions[iTip] += (extX - smoothBuf[(P - 1) * 3]) * wTip;
          cloud.positions[iTip + 1] +=
            (extY - smoothBuf[(P - 1) * 3 + 1]) * wTip;
          cloud.positions[iTip + 2] +=
            (extZ - smoothBuf[(P - 1) * 3 + 2]) * wTip;
        }
      } else if (config.tool === 'pinch') {
        const sign = effectiveInvert ? -1 : 1;
        // Reflect camera view axis across X = noseX so mirrored pinch pulls in the mirrored tangent plane
        const mFwdX = -cam.fwd.x;
        const mFwdY = cam.fwd.y;
        const mFwdZ = cam.fwd.z;
        for (let p = 1; p < P; p++) {
          const w = pointWeights[p] * strength * 0.14 * sign;
          if (Math.abs(w) <= 1e-6) continue;
          const idx = base + p * 3;
          const vx = mirrorCenterX - cloud.positions[idx];
          const vy = mirrorCenterY - cloud.positions[idx + 1];
          const vz = mirrorCenterZ - cloud.positions[idx + 2];
          const dFwd = vx * mFwdX + vy * mFwdY + vz * mFwdZ;
          cloud.positions[idx] += (vx - mFwdX * dFwd) * w;
          cloud.positions[idx + 1] += (vy - mFwdY * dFwd) * w;
          cloud.positions[idx + 2] += (vz - mFwdZ * dFwd) * w;
        }
      } else if (config.tool === 'puff') {
        const sign = effectiveInvert ? -1 : 1;
        const puffAmp =
          Math.max(0.012, brushWorldRadius * 0.24) * strength * sign;
        for (let p = 1; p < P; p++) {
          const w = pointWeights[p];
          if (w <= 0) continue;
          const idx = base + p * 3;
          let rx = cloud.positions[idx] - cranX;
          let ry = cloud.positions[idx + 1] - cranY;
          let rz = cloud.positions[idx + 2] - cranZ;
          const rl = Math.hypot(rx, ry, rz) || 1;
          rx /= rl;
          ry /= rl;
          rz /= rl;
          cloud.positions[idx] += rx * puffAmp * w;
          cloud.positions[idx + 1] += ry * puffAmp * w;
          cloud.positions[idx + 2] += rz * puffAmp * w;
        }
      }

      if (config.preserveLength) {
        enforceStrandLengthConstraint(cloud.positions, base, P, restSegLens, 3);
      }
      if (config.avoidCollision) {
        enforceHeadCollision(cloud.positions, base, P, volume);
        if (config.preserveLength) {
          enforceStrandLengthConstraint(
            cloud.positions,
            base,
            P,
            restSegLens,
            2
          );
        }
      }

      recomputeSingleStrandFrames(cloud, s);
      dirtyMask[s] = 1;
      modifiedCount++;
    }
  }

  return { modifiedCount, deletedCount, dirtyMask };
}
