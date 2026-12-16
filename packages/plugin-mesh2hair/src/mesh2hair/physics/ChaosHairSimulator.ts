import * as THREE from 'three';
import { updateHairBufferGeometryDeformation } from '../stages/5_geometryBuilder';
import { runStepsToCompletion, type ProgressSteps } from '../incremental';
import {
  updateHairPhysicsUniforms,
  type StylizedHairMaterial,
} from '../stages/6_hairShaderMaterial';
import {
  computeCurvePointTangent,
  stepSideBishopFrame,
} from '../strandFrameMath';
import type {
  ChaosPhysicsConfig,
  GeometryBuildConfig,
  SegmentedHairVolume,
  TracedStrandCloud,
} from '../types';

const _physTanScratch = new Float64Array(3);
const _physFrameScratch = new Float64Array(6);

interface EllipsoidCollider {
  name: string;
  /** Center in head-local coordinates (before head pivot transform) */
  lx: number;
  ly: number;
  lz: number;
  /** Radii along X, Y, Z */
  rx: number;
  ry: number;
  rz: number;
  /** Cached reciprocals & bounding sphere radius */
  invRx: number;
  invRy: number;
  invRz: number;
  maxR: number;
  /** 1.0 = moves 100% with head bone, 0.5 = neck blend, 0.0 = stationary shoulders */
  headFollowWeight: number;
  /** World-space transformed center & 3x3 rotation matrix updated per substep */
  wx: number;
  wy: number;
  wz: number;
  m00: number; m01: number; m02: number;
  m10: number; m11: number; m12: number;
  m20: number; m21: number; m22: number;
}

const _pivotVec = new THREE.Vector3();
const _headTransVec = new THREE.Vector3();
const _headQuat = new THREE.Quaternion();
const _subHeadTrans = new THREE.Vector3();
const _subHeadQuat = new THREE.Quaternion();
const _partialQuat = new THREE.Quaternion();
const _identityQuat = new THREE.Quaternion();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _tmpVec = new THREE.Vector3();
const _mat4 = new THREE.Matrix4();

/**
 * Real-time Unreal Engine 5 Groom / Chaos-inspired FTL-XPBD Hair Physics Simulator
 * with 1-to-1 GPU Vertex-Shader 2-Guide Skinning.
 *
 * Architecture:
 * - Stratified spatial + length-aware guide selection (up to 512 guides) so short bangs,
 *   side locks, and long back curtains never bind to mismatched-length guides.
 * - Explicit-velocity FTL (Müller et al. 2012, *Fast Simulation of Inextensible Hair and Fur*)
 *   with TressFX/UE5 Local Shape Constraints, sub-stepped head interpolation (240 Hz),
 *   exact 0.0% stretch unilateral distance projection, and multi-ellipsoid collision.
 * - Packs interpolated guide displacements + exact rest tangent span into a ~114 KB RGBA32F
 *   `DataTexture` so the GPU vertex shader matches CPU skinning 1-to-1 at 60–120+ FPS.
 */
export class ChaosHairSimulator {
  private cloud: TracedStrandCloud | null = null;
  private colliders: EllipsoidCollider[] = [];
  private pivot: [number, number, number] = [0, 0.65, 0];
  private faceUnit = 0.4;

  // Guide simulation buffers
  private guideCount = 0;
  private pointsPerStrand = 0;
  private guideStrandIndices = new Uint32Array(0);
  private guideGroupIds = new Uint8Array(0);
  /** Head-local rest positions for guides: guideCount * P * 3 */
  private guideRestLocal = new Float32Array(0);
  /** Rest tangent span |rest[pNext] - rest[pPrev]| per guide point: guideCount * P */
  private guideRestSpan = new Float32Array(0);
  /** Previous substep rigid world-space targets for guides: guideCount * P * 3 */
  private guidePrevRigidWorld = new Float32Array(0);
  /** Current substep rigid world-space targets for guides: guideCount * P * 3 */
  private guideRigidWorld = new Float32Array(0);
  /** Current simulated world positions for guides: guideCount * P * 3 */
  private guidePos = new Float32Array(0);
  /** Explicit world-space velocities for guides: guideCount * P * 3 */
  private guideVel = new Float32Array(0);
  /** Segment rest lengths: guideCount * (P - 1) */
  private guideSegLengths = new Float32Array(0);
  /** 2-hop rest chord lengths |rest[p+2] - rest[p]| for intrinsic curl retention: guideCount * max(1, P - 2) */
  private guideRestChord2 = new Float32Array(0);
  /** Intrinsic curvature weight (1 - chord2 / arc2) per 2-hop span: guideCount * max(1, P - 2) */
  private guideChord2Bend = new Float32Array(0);
  /** Total arc length per guide: guideCount */
  private guideArcLengths = new Float32Array(0);
  /** Per-(guide, point, collider) rest normalized radius threshold to prevent frame-0 popping */
  private guideColliderThresholds = new Float32Array(0);
  /** Cached per-point weight LUTs (length = P) */
  private pointT = new Float32Array(0);
  private pointGravWeight = new Float32Array(0);
  private pointLocalShapeDecay = new Float32Array(0);
  private pointGlobalShapeWeight = new Float32Array(0);
  /** Cached per-frame wind acceleration per guide point (G * P * 3) */
  private guideWindAcc = new Float32Array(0);

  // Per-guide scratch buffers for zero-GC XPBD substeps (length = P * 3 / P)
  private scratchOldPos = new Float32Array(0);
  private scratchHitCol = new Uint8Array(0);

  // GPU Vertex-Shader Skinning DataTexture (~114 KB vs ~30 MB/frame CPU vertex upload)
  private guideDispData = new Float32Array(4);
  private guideDispTexture: THREE.DataTexture | null = null;
  /** Fixed-timestep (60 Hz) previous & current guide displacements for 30/60/120+ FPS parity */
  private prevGuideDisp = new Float32Array(0);
  private currGuideDisp = new Float32Array(0);
  private accumulator = 0;

  // Render strand 2-guide skinning buffers
  private strandGuide0 = new Int32Array(0);
  private strandGuide1 = new Int32Array(0);
  private strandWeight0 = new Float32Array(0);
  private strandLenScale = new Float32Array(0);
  private strandRestLocalPos = new Float32Array(0);
  private strandRestLocalSide = new Float32Array(0);

  // Legacy CPU fallback buffers (only used if CPU `step()` is called directly)
  private deformedPositions = new Float32Array(0);
  private deformedTangents = new Float32Array(0);
  private deformedSides = new Float32Array(0);
  private deformedNormals = new Float32Array(0);

  // Kinematic head state (simulation step state + interpolated render state)
  private simTime = 0;
  private prevHeadTranslation = new THREE.Vector3();
  private prevHeadQuat = new THREE.Quaternion();
  private currentHeadTranslation = new THREE.Vector3();
  private currentHeadQuat = new THREE.Quaternion();
  private renderHeadTranslation = new THREE.Vector3();
  private renderHeadQuat = new THREE.Quaternion();
  private manualTargetYaw = 0;
  private manualTargetPitch = 0;
  private impulseYawVel = 0;
  private impulsePitchVel = 0;
  private impulseOffsetYaw = 0;
  private impulseOffsetPitch = 0;

  /**
   * Binds a TracedStrandCloud and SegmentedHairVolume, constructing UE5-style Physics Asset
   * colliders (Cranium, FaceMask, JawChin, Neck, Shoulders) and stratified 2-guide strand skinning.
   */
  public bind(cloud: TracedStrandCloud, volume: SegmentedHairVolume): void {
    runStepsToCompletion(this.bindSteps(cloud, volume));
  }

  /**
   * Time-sliceable form of {@link bind}: yields a rough progress (`0..1`) between strands and
   * guides. The simulator is only partly bound until it finishes, so step a simulator that
   * nothing else uses (#4).
   */
  public *bindSteps(
    cloud: TracedStrandCloud,
    volume: SegmentedHairVolume
  ): ProgressSteps<void> {
    this.cloud = cloud;
    const { strandCount, pointsPerStrand } = cloud;
    this.pointsPerStrand = pointsPerStrand;

    const sem = volume.semantics;
    const fu = Math.max(0.18, sem.faceUnit);
    this.faceUnit = fu;
    const [nx, , nz] = sem.noseTip;
    const [cx, cy, cz] = sem.craniumCenter;
    const [crx, cry, crz] = sem.craniumRadii;

    this.pivot = [nx, sem.chinY - fu * 0.18, cz - fu * 0.04];

    const makeCollider = (
      name: string,
      lx: number,
      ly: number,
      lz: number,
      rx: number,
      ry: number,
      rz: number,
      headFollowWeight: number
    ): EllipsoidCollider => ({
      name,
      lx,
      ly,
      lz,
      rx,
      ry,
      rz,
      invRx: 1 / rx,
      invRy: 1 / ry,
      invRz: 1 / rz,
      maxR: Math.max(rx, ry, rz),
      headFollowWeight,
      wx: lx,
      wy: ly,
      wz: lz,
      m00: 1, m01: 0, m02: 0,
      m10: 0, m11: 1, m12: 0,
      m20: 0, m21: 0, m22: 1,
    });

    // Build 5-part anatomical Physics Asset colliders
    this.colliders = [
      makeCollider(
        'Cranium',
        cx,
        cy,
        cz,
        Math.max(0.16, crx * 0.96),
        Math.max(0.18, cry * 0.96),
        Math.max(0.16, crz * 0.96),
        1.0
      ),
      makeCollider(
        'FaceMask',
        nx,
        sem.mouthCleftY + fu * 0.25,
        nz - fu * 0.36,
        Math.max(0.12, crx * 0.78),
        Math.max(0.14, fu * 0.56),
        Math.max(0.12, fu * 0.4),
        1.0
      ),
      makeCollider(
        'JawChin',
        nx,
        sem.chinY + fu * 0.14,
        nz - fu * 0.24,
        Math.max(0.08, fu * 0.29),
        Math.max(0.07, fu * 0.23),
        Math.max(0.08, fu * 0.27),
        1.0
      ),
      makeCollider(
        'Neck',
        nx,
        sem.chinY - fu * 0.34,
        cz - fu * 0.08,
        Math.max(0.1, crx * 0.54),
        Math.max(0.12, fu * 0.46),
        Math.max(0.1, crz * 0.52),
        0.5
      ),
      makeCollider(
        'Shoulders',
        nx,
        Math.max(0.08, sem.chinY - fu * 0.92),
        cz - fu * 0.05,
        Math.max(0.28, fu * 1.18),
        Math.max(0.12, fu * 0.38),
        Math.max(0.16, fu * 0.52),
        0.0
      ),
    ];

    // Precompute per-point LUTs
    this.pointT = new Float32Array(pointsPerStrand);
    this.pointGravWeight = new Float32Array(pointsPerStrand);
    this.pointLocalShapeDecay = new Float32Array(pointsPerStrand);
    this.pointGlobalShapeWeight = new Float32Array(pointsPerStrand);
    for (let p = 0; p < pointsPerStrand; p++) {
      const t = pointsPerStrand > 1 ? p / (pointsPerStrand - 1) : 0;
      this.pointT[p] = t;
      this.pointGravWeight[p] = Math.pow(t, 0.65);
      // Local curl/wave memory is strongest near scalp root and relaxes smoothly toward tips
      this.pointLocalShapeDecay[p] = 1.0 - t * 0.52;
      // Global rest-pose silhouette anchor fades gently down the strand so mid-length & tips swing freely
      this.pointGlobalShapeWeight[p] = Math.pow(1 - t * 0.88, 1.7);
    }

    if (strandCount === 0 || pointsPerStrand < 2) {
      this.guideCount = 0;
      return;
    }

    const P = pointsPerStrand;
    const midP = Math.min(P - 1, Math.floor(P * 0.5));
    const tipP = P - 1;
    const activeMask = cloud.strandActive;

    // Precompute arc length, full-strand sweep direction, and intrinsic curl ratio for every strand once
    // (SAFE-Hair joint feature space: prevents adjacent roots across partings/whorls from cross-binding)
    const exitP = Math.min(P - 1, 1);
    const strandArcLengths = new Float32Array(strandCount);
    const strandSweepDirs = new Float32Array(strandCount * 3);
    const strandCurlRatios = new Float32Array(strandCount);
    for (let s = 0; s < strandCount; s++) {
      if ((s & 1023) === 0) yield 0;
      const sBase = s * P * 3;
      let arc = 0;
      for (let p = 1; p < P; p++) {
        const a = sBase + (p - 1) * 3;
        const b = sBase + p * 3;
        arc += Math.hypot(
          cloud.positions[b] - cloud.positions[a],
          cloud.positions[b + 1] - cloud.positions[a + 1],
          cloud.positions[b + 2] - cloud.positions[a + 2]
        );
      }
      const safeArc = Math.max(0.01, arc);
      strandArcLengths[s] = safeArc;

      const exX = cloud.positions[sBase + exitP * 3];
      const exY = cloud.positions[sBase + exitP * 3 + 1];
      const exZ = cloud.positions[sBase + exitP * 3 + 2];
      const mdX = cloud.positions[sBase + midP * 3] - exX;
      const mdY = cloud.positions[sBase + midP * 3 + 1] - exY;
      const mdZ = cloud.positions[sBase + midP * 3 + 2] - exZ;
      const tpX = cloud.positions[sBase + tipP * 3] - exX;
      const tpY = cloud.positions[sBase + tipP * 3 + 1] - exY;
      const tpZ = cloud.positions[sBase + tipP * 3 + 2] - exZ;

      const swX = mdX * 0.45 + tpX * 0.55;
      const swY = mdY * 0.45 + tpY * 0.55;
      const swZ = mdZ * 0.45 + tpZ * 0.55;
      const swLen = Math.hypot(swX, swY, swZ) || 1;
      strandSweepDirs[s * 3] = swX / swLen;
      strandSweepDirs[s * 3 + 1] = swY / swLen;
      strandSweepDirs[s * 3 + 2] = swZ / swLen;

      const exitToTipChord = Math.hypot(tpX, tpY, tpZ);
      const postExitArc = Math.max(
        1e-4,
        safeArc -
          Math.hypot(
            exX - cloud.positions[sBase],
            exY - cloud.positions[sBase + 1],
            exZ - cloud.positions[sBase + 2]
          )
      );
      strandCurlRatios[s] = THREE.MathUtils.clamp(
        1 - exitToTipChord / postExitArc,
        0,
        0.75
      );
    }

    // Spatial + length + sweep-octant stratified guide selection (ensures short bangs, side locks, AND opposing parting sides each get coherent guides)
    const maxGuides = 360;
    const selectedGuides: number[] = [];
    const isSelected = new Uint8Array(strandCount);

    // 1. Seed with spatially & directionally diverse bucket representatives across (groupId, angle sector, height band, length tier, sweep octant)
    const bucketBest = new Map<number, number>();
    for (let s = 0; s < strandCount; s++) {
      if ((s & 1023) === 0) yield 0;
      if (activeMask && activeMask[s] === 0) continue;
      const gid = cloud.strandGroupIds[s] ?? 0;
      if (gid > 2) continue;

      const sBase = s * P * 3;
      const rx = cloud.positions[sBase];
      const ry = cloud.positions[sBase + 1];
      const rz = cloud.positions[sBase + 2];

      const angBin = Math.min(
        11,
        Math.max(0, Math.floor(((Math.atan2(rx - cx, rz - cz) + Math.PI) / (Math.PI * 2)) * 12))
      );
      const yBin = Math.min(
        5,
        Math.max(0, Math.floor(((ry - (cy - cry * 1.4)) / Math.max(0.2, cry * 2.8)) * 6))
      );
      const lenBin = Math.min(
        4,
        Math.max(0, Math.floor(Math.min(1.5, strandArcLengths[s]) / 0.3))
      );
      const swSideBin = strandSweepDirs[s * 3] >= 0 ? 1 : 0;
      const swYBin = strandSweepDirs[s * 3 + 1] >= 0 ? 1 : 0;
      const swZBin = strandSweepDirs[s * 3 + 2] >= 0 ? 1 : 0;

      const key =
        ((((gid * 12 + angBin) * 6 + yBin) * 5 + lenBin) * 8) +
        (swSideBin * 4 + swYBin * 2 + swZBin);

      if (!bucketBest.has(key)) {
        bucketBest.set(key, s);
      } else if (cloud.strandGuideFlags[s] === 1) {
        const cur = bucketBest.get(key)!;
        if (cloud.strandGuideFlags[cur] !== 1) {
          bucketBest.set(key, s);
        }
      }
    }

    const bucketReps = Array.from(bucketBest.values());
    if (bucketReps.length <= maxGuides) {
      for (const s of bucketReps) {
        selectedGuides.push(s);
        isSelected[s] = 1;
      }
    } else {
      const stride = bucketReps.length / maxGuides;
      for (let i = 0; i < maxGuides; i++) {
        const s = bucketReps[Math.min(bucketReps.length - 1, Math.floor(i * stride))];
        if (!isSelected[s]) {
          selectedGuides.push(s);
          isSelected[s] = 1;
        }
      }
    }

    // 2. Top up remaining slots up to maxGuides with explicit macro-lock guides first, then evenly strided strands
    if (selectedGuides.length < maxGuides) {
      const extraMacro: number[] = [];
      for (let s = 0; s < strandCount; s++) {
        if (activeMask && activeMask[s] === 0) continue;
        const gid = cloud.strandGroupIds[s] ?? 0;
        if (gid <= 2 && !isSelected[s] && cloud.strandGuideFlags[s] === 1) {
          extraMacro.push(s);
        }
      }
      const slots = maxGuides - selectedGuides.length;
      if (extraMacro.length <= slots) {
        for (const s of extraMacro) {
          selectedGuides.push(s);
          isSelected[s] = 1;
        }
      } else if (slots > 0) {
        const stride = extraMacro.length / slots;
        for (let i = 0; i < slots; i++) {
          const s = extraMacro[Math.min(extraMacro.length - 1, Math.floor(i * stride))];
          if (!isSelected[s]) {
            selectedGuides.push(s);
            isSelected[s] = 1;
          }
        }
      }
    }

    if (selectedGuides.length < Math.min(360, strandCount)) {
      const needed = Math.min(360, strandCount) - selectedGuides.length;
      const step = Math.max(1, Math.floor(strandCount / (needed + 1)));
      for (let s = 0; s < strandCount && selectedGuides.length < maxGuides; s += step) {
        if (activeMask && activeMask[s] === 0) continue;
        const gid = cloud.strandGroupIds[s] ?? 0;
        if (gid <= 2 && !isSelected[s]) {
          selectedGuides.push(s);
          isSelected[s] = 1;
        }
      }
    }

    const G = selectedGuides.length;
    const C = this.colliders.length;
    this.guideCount = G;
    this.guideStrandIndices = new Uint32Array(selectedGuides);
    this.guideGroupIds = new Uint8Array(G);
    this.guideRestLocal = new Float32Array(G * P * 3);
    this.guideRestSpan = new Float32Array(G * P);
    this.guidePrevRigidWorld = new Float32Array(G * P * 3);
    this.guideRigidWorld = new Float32Array(G * P * 3);
    this.guidePos = new Float32Array(G * P * 3);
    this.guideVel = new Float32Array(G * P * 3);
    this.prevGuideDisp = new Float32Array(G * P * 3);
    this.currGuideDisp = new Float32Array(G * P * 3);
    this.guideWindAcc = new Float32Array(G * P * 3);
    const chord2Span = Math.max(1, P - 2);
    this.guideSegLengths = new Float32Array(G * Math.max(1, P - 1));
    this.guideRestChord2 = new Float32Array(G * chord2Span);
    this.guideChord2Bend = new Float32Array(G * chord2Span);
    this.guideArcLengths = new Float32Array(G);
    this.guideColliderThresholds = new Float32Array(G * P * C);
    this.scratchOldPos = new Float32Array(P * 3);
    this.scratchHitCol = new Uint8Array(P);

    const guideSweepDirs = new Float32Array(G * 3);
    const guideCurlRatios = new Float32Array(G);

    for (let g = 0; g < G; g++) {
      if ((g & 15) === 0) yield 0;
      const s = selectedGuides[g];
      this.guideGroupIds[g] = cloud.strandGroupIds[s] ?? 0;
      const srcBase = s * P * 3;
      const dstBase = g * P * 3;

      let arc = 0;
      for (let p = 0; p < P; p++) {
        const x = cloud.positions[srcBase + p * 3];
        const y = cloud.positions[srcBase + p * 3 + 1];
        const z = cloud.positions[srcBase + p * 3 + 2];

        this.guideRestLocal[dstBase + p * 3] = x;
        this.guideRestLocal[dstBase + p * 3 + 1] = y;
        this.guideRestLocal[dstBase + p * 3 + 2] = z;

        this.guidePrevRigidWorld[dstBase + p * 3] = x;
        this.guidePrevRigidWorld[dstBase + p * 3 + 1] = y;
        this.guidePrevRigidWorld[dstBase + p * 3 + 2] = z;

        this.guideRigidWorld[dstBase + p * 3] = x;
        this.guideRigidWorld[dstBase + p * 3 + 1] = y;
        this.guideRigidWorld[dstBase + p * 3 + 2] = z;

        this.guidePos[dstBase + p * 3] = x;
        this.guidePos[dstBase + p * 3 + 1] = y;
        this.guidePos[dstBase + p * 3 + 2] = z;

        if (p > 0) {
          const px = this.guideRestLocal[dstBase + (p - 1) * 3];
          const py = this.guideRestLocal[dstBase + (p - 1) * 3 + 1];
          const pz = this.guideRestLocal[dstBase + (p - 1) * 3 + 2];
          const segLen = Math.max(1e-5, Math.hypot(x - px, y - py, z - pz));
          this.guideSegLengths[g * (P - 1) + (p - 1)] = segLen;
          arc += segLen;
        }

        // Record rest collider clearance so rest-pose strands inside estimated ellipsoids never pop
        for (let c = 0; c < C; c++) {
          const col = this.colliders[c];
          const dx = (x - col.lx) / col.rx;
          const dy = (y - col.ly) / col.ry;
          const dz = (z - col.lz) / col.rz;
          const rho = Math.hypot(dx, dy, dz);
          const thresh =
            p <= 1
              ? Math.min(1.0, rho - 0.015)
              : rho < 1.0
                ? Math.max(0.2, rho - 0.012)
                : Math.min(1.015, rho - 0.005);
          this.guideColliderThresholds[(g * P + p) * C + c] = Math.max(0.2, thresh);
        }
      }

      // Precompute 2-hop rest chord lengths & intrinsic curvature weights (any-hair restChord curl retention)
      if (P >= 3) {
        const segBase = g * (P - 1);
        const c2Base = g * chord2Span;
        for (let p = 0; p < P - 2; p++) {
          const i0 = dstBase + p * 3;
          const i2 = dstBase + (p + 2) * 3;
          const chord2 = Math.max(
            1e-5,
            Math.hypot(
              this.guideRestLocal[i2] - this.guideRestLocal[i0],
              this.guideRestLocal[i2 + 1] - this.guideRestLocal[i0 + 1],
              this.guideRestLocal[i2 + 2] - this.guideRestLocal[i0 + 2]
            )
          );
          const arc2 = Math.max(
            1e-5,
            this.guideSegLengths[segBase + p] +
              this.guideSegLengths[segBase + p + 1]
          );
          this.guideRestChord2[c2Base + p] = chord2;
          this.guideChord2Bend[c2Base + p] = THREE.MathUtils.clamp(
            1 - chord2 / arc2,
            0,
            0.65
          );
        }
      }

      // Precompute exact rest tangent chord span |rest[pNext] - rest[pPrev]| for exact GPU tangent reconstruction
      for (let p = 0; p < P; p++) {
        const pPrev = Math.max(0, p - 1);
        const pNext = Math.min(P - 1, p + 1);
        const iPrev = dstBase + pPrev * 3;
        const iNext = dstBase + pNext * 3;
        this.guideRestSpan[g * P + p] = Math.max(
          1e-4,
          Math.hypot(
            this.guideRestLocal[iNext] - this.guideRestLocal[iPrev],
            this.guideRestLocal[iNext + 1] - this.guideRestLocal[iPrev + 1],
            this.guideRestLocal[iNext + 2] - this.guideRestLocal[iPrev + 2]
          )
        );
      }

      this.guideArcLengths[g] = Math.max(0.01, arc);
      guideSweepDirs[g * 3] = strandSweepDirs[s * 3];
      guideSweepDirs[g * 3 + 1] = strandSweepDirs[s * 3 + 1];
      guideSweepDirs[g * 3 + 2] = strandSweepDirs[s * 3 + 2];
      guideCurlRatios[g] = strandCurlRatios[s];
    }

    // Bind every render strand to its 2 closest same-group guides using root + mid + tip + arc-length similarity
    this.strandGuide0 = new Int32Array(strandCount);
    this.strandGuide1 = new Int32Array(strandCount);
    this.strandWeight0 = new Float32Array(strandCount);
    this.strandLenScale = new Float32Array(strandCount);
    this.strandRestLocalPos = new Float32Array(cloud.positions);
    this.strandRestLocalSide = new Float32Array(cloud.sideVectors);

    this.deformedPositions = new Float32Array(cloud.positions);
    this.deformedTangents = new Float32Array(cloud.tangents);
    this.deformedSides = new Float32Array(cloud.sideVectors);
    this.deformedNormals = new Float32Array(cloud.fiberNormals);

    const maxTipBlendDistSq = (this.faceUnit * 0.42) * (this.faceUnit * 0.42);
    const fuSq = this.faceUnit * this.faceUnit;

    for (let s = 0; s < strandCount; s++) {
      if ((s & 127) === 0) yield s / strandCount;
      const gid = cloud.strandGroupIds[s] ?? 0;
      if (gid > 2 || G === 0) {
        this.strandGuide0[s] = -1;
        this.strandGuide1[s] = -1;
        this.strandWeight0[s] = 1;
        this.strandLenScale[s] = 1;
        continue;
      }

      const sBase = s * P * 3;
      const rx = cloud.positions[sBase];
      const ry = cloud.positions[sBase + 1];
      const rz = cloud.positions[sBase + 2];
      const mx = cloud.positions[sBase + midP * 3];
      const my = cloud.positions[sBase + midP * 3 + 1];
      const mz = cloud.positions[sBase + midP * 3 + 2];
      const tx = cloud.positions[sBase + tipP * 3];
      const ty = cloud.positions[sBase + tipP * 3 + 1];
      const tz = cloud.positions[sBase + tipP * 3 + 2];
      const sArc = strandArcLengths[s];
      const sSwX = strandSweepDirs[s * 3];
      const sSwY = strandSweepDirs[s * 3 + 1];
      const sSwZ = strandSweepDirs[s * 3 + 2];
      const sCurl = strandCurlRatios[s];

      const dirP = Math.min(P - 1, 3);
      let sdx = cloud.positions[sBase + dirP * 3] - rx;
      let sdy = cloud.positions[sBase + dirP * 3 + 1] - ry;
      let sdz = cloud.positions[sBase + dirP * 3 + 2] - rz;
      const sdl = Math.hypot(sdx, sdy, sdz) || 1;
      sdx /= sdl;
      sdy /= sdl;
      sdz /= sdl;

      let best0 = -1;
      let best1 = -1;
      let d0 = Infinity;
      let d1 = Infinity;

      for (let g = 0; g < G; g++) {
        if (this.guideGroupIds[g] !== gid) continue;
        const gBase = g * P * 3;
        const drx = rx - this.guideRestLocal[gBase];
        const dry = ry - this.guideRestLocal[gBase + 1];
        const drz = rz - this.guideRestLocal[gBase + 2];
        const dmx = mx - this.guideRestLocal[gBase + midP * 3];
        const dmy = my - this.guideRestLocal[gBase + midP * 3 + 1];
        const dmz = mz - this.guideRestLocal[gBase + midP * 3 + 2];
        const dtx = tx - this.guideRestLocal[gBase + tipP * 3];
        const dty = ty - this.guideRestLocal[gBase + tipP * 3 + 1];
        const dtz = tz - this.guideRestLocal[gBase + tipP * 3 + 2];
        const dArc = sArc - this.guideArcLengths[g];
        const dCurl = sCurl - guideCurlRatios[g];

        const gdx =
          this.guideRestLocal[gBase + dirP * 3] - this.guideRestLocal[gBase];
        const gdy =
          this.guideRestLocal[gBase + dirP * 3 + 1] -
          this.guideRestLocal[gBase + 1];
        const gdz =
          this.guideRestLocal[gBase + dirP * 3 + 2] -
          this.guideRestLocal[gBase + 2];
        const gdl = Math.hypot(gdx, gdy, gdz) || 1;
        const dirCos = (sdx * gdx + sdy * gdy + sdz * gdz) / gdl;

        // SAFE-Hair joint feature penalty: strongly separate strands sweeping in opposing directions
        // across crown partings, whorls, or temple splits so adjacent follicles never move bidirectionally
        const sweepCos =
          sSwX * guideSweepDirs[g * 3] +
          sSwY * guideSweepDirs[g * 3 + 1] +
          sSwZ * guideSweepDirs[g * 3 + 2];
        const dirPenalty =
          Math.max(0, 1 - dirCos) * (0.045 * fuSq) +
          Math.max(0, 1 - sweepCos) * (0.24 * fuSq) +
          (sweepCos < 0.1 ? 0.32 * fuSq : 0);

        const distSq =
          (drx * drx + dry * dry + drz * drz) * 0.42 +
          (dmx * dmx + dmy * dmy + dmz * dmz) * 0.28 +
          (dtx * dtx + dty * dty + dtz * dtz) * 0.30 +
          dArc * dArc * 0.85 +
          dCurl * dCurl * (0.08 * fuSq) +
          dirPenalty;

        if (distSq < d0) {
          d1 = d0;
          best1 = best0;
          d0 = distSq;
          best0 = g;
        } else if (distSq < d1) {
          d1 = distSq;
          best1 = g;
        }
      }

      // Only blend with a second guide if it is coherent in full sweep direction, root emergence, tip region, and arc length
      let useSecond = best0 >= 0 && best1 >= 0 && d0 >= 1e-8;
      if (useSecond) {
        const g0Base = best0 * P * 3;
        const g1Base = best1 * P * 3;
        const g0Tip = g0Base + tipP * 3;
        const g1Tip = g1Base + tipP * 3;
        const tdX = this.guideRestLocal[g0Tip] - this.guideRestLocal[g1Tip];
        const tdY = this.guideRestLocal[g0Tip + 1] - this.guideRestLocal[g1Tip + 1];
        const tdZ = this.guideRestLocal[g0Tip + 2] - this.guideRestLocal[g1Tip + 2];
        const tipSepSq = tdX * tdX + tdY * tdY + tdZ * tdZ;
        const lenRatio =
          Math.max(this.guideArcLengths[best0], this.guideArcLengths[best1]) /
          Math.max(0.01, Math.min(this.guideArcLengths[best0], this.guideArcLengths[best1]));

        const d0x = this.guideRestLocal[g0Base + dirP * 3] - this.guideRestLocal[g0Base];
        const d0y = this.guideRestLocal[g0Base + dirP * 3 + 1] - this.guideRestLocal[g0Base + 1];
        const d0z = this.guideRestLocal[g0Base + dirP * 3 + 2] - this.guideRestLocal[g0Base + 2];
        const d1x = this.guideRestLocal[g1Base + dirP * 3] - this.guideRestLocal[g1Base];
        const d1y = this.guideRestLocal[g1Base + dirP * 3 + 1] - this.guideRestLocal[g1Base + 1];
        const d1z = this.guideRestLocal[g1Base + dirP * 3 + 2] - this.guideRestLocal[g1Base + 2];
        const gDirDot =
          (d0x * d1x + d0y * d1y + d0z * d1z) /
          Math.max(1e-6, Math.hypot(d0x, d0y, d0z) * Math.hypot(d1x, d1y, d1z));
        const gSweepDot =
          guideSweepDirs[best0 * 3] * guideSweepDirs[best1 * 3] +
          guideSweepDirs[best0 * 3 + 1] * guideSweepDirs[best1 * 3 + 1] +
          guideSweepDirs[best0 * 3 + 2] * guideSweepDirs[best1 * 3 + 2];

        if (
          tipSepSq > maxTipBlendDistSq ||
          lenRatio > 1.45 ||
          gDirDot < 0.35 ||
          gSweepDot < 0.52
        ) {
          useSecond = false;
        }
      }

      this.strandGuide0[s] = best0;
      this.strandGuide1[s] = useSecond ? best1 : best0;
      if (!useSecond) {
        this.strandWeight0[s] = 1.0;
      } else {
        const inv0 = 1 / (Math.sqrt(d0) + 0.008);
        const inv1 = 1 / (Math.sqrt(d1) + 0.008);
        this.strandWeight0[s] = inv0 / (inv0 + inv1);
      }

      // Length-ratio displacement scaling so shorter strands match their guide's bend angle without stretching into spikes
      if (best0 >= 0) {
        const w0 = this.strandWeight0[s];
        const gArc =
          this.guideArcLengths[best0] * w0 +
          this.guideArcLengths[this.strandGuide1[s]] * (1 - w0);
        this.strandLenScale[s] = THREE.MathUtils.clamp(
          sArc / Math.max(0.01, gArc),
          0.45,
          1.35
        );
      } else {
        this.strandLenScale[s] = 1.0;
      }
    }

    // Allocate compact GPU Guide Displacement + RestSpan DataTexture (P × max(1, G) × RGBA32F ≈ ~114 KB)
    const texH = Math.max(1, G);
    this.guideDispData = new Float32Array(P * texH * 4);
    if (this.guideDispTexture) {
      this.guideDispTexture.dispose();
    }
    this.guideDispTexture = new THREE.DataTexture(
      this.guideDispData,
      P,
      texH,
      THREE.RGBAFormat,
      THREE.FloatType
    );
    this.guideDispTexture.minFilter = THREE.NearestFilter;
    this.guideDispTexture.magFilter = THREE.NearestFilter;
    this.guideDispTexture.generateMipmaps = false;
    this.guideDispTexture.needsUpdate = true;

    this.resetState();
  }

  /**
   * Writes static 2-guide skinning indices & weights into `hairGeometry`'s `aGuideBind` attribute once.
   */
  public attachGpuSkinning(
    hairGeometry: THREE.BufferGeometry,
    geoConfig: GeometryBuildConfig
  ): void {
    if (!this.cloud) return;
    const bindAttr = hairGeometry.getAttribute('aGuideBind') as
      | THREE.BufferAttribute
      | undefined;
    if (!bindAttr) return;

    const { strandCount, pointsPerStrand } = this.cloud;
    const type = geoConfig.geometryType;
    const colsPerRing =
      type === 'ribbons' ? 2 : type === 'vLocks' ? 3 : type === 'strands' ? 3 : 4;
    const expectedVerts = strandCount * pointsPerStrand * colsPerRing;
    if (bindAttr.count !== expectedVerts) return;

    const arr = bindAttr.array as Float32Array;
    let ptr = 0;
    for (let s = 0; s < strandCount; s++) {
      const g0 = this.strandGuide0[s];
      const g1 = this.strandGuide1[s];
      const w0 = this.strandWeight0[s];
      // Pack lenScale (0.45..1.35) cleanly into fractional part [0.225..0.675] of aGuideBind.w alongside integer pIdx
      const packedScale = THREE.MathUtils.clamp(this.strandLenScale[s] * 0.5, 0.2, 0.75);
      for (let p = 0; p < pointsPerStrand; p++) {
        const packedPW = p + packedScale;
        for (let c = 0; c < colsPerRing; c++) {
          arr[ptr] = g0;
          arr[ptr + 1] = g1;
          arr[ptr + 2] = w0;
          arr[ptr + 3] = packedPW;
          ptr += 4;
        }
      }
    }
    bindAttr.needsUpdate = true;
  }

  public dispose(): void {
    if (this.guideDispTexture) {
      this.guideDispTexture.dispose();
      this.guideDispTexture = null;
    }
  }

  public isBound(): boolean {
    return this.cloud !== null && this.cloud.strandCount > 0;
  }

  /**
   * Resets head kinematics and restores all simulation guides & render strands to sculpted rest pose.
   */
  public resetState(): void {
    this.simTime = 0;
    this.accumulator = 0;
    this.prevHeadTranslation.set(0, 0, 0);
    this.prevHeadQuat.identity();
    this.currentHeadTranslation.set(0, 0, 0);
    this.currentHeadQuat.identity();
    this.renderHeadTranslation.set(0, 0, 0);
    this.renderHeadQuat.identity();
    this.manualTargetYaw = 0;
    this.manualTargetPitch = 0;
    this.impulseYawVel = 0;
    this.impulsePitchVel = 0;
    this.impulseOffsetYaw = 0;
    this.impulseOffsetPitch = 0;

    if (!this.cloud) return;
    this.guidePos.set(this.guideRestLocal);
    this.guideVel.fill(0);
    this.guidePrevRigidWorld.set(this.guideRestLocal);
    this.guideRigidWorld.set(this.guideRestLocal);
    this.prevGuideDisp.fill(0);
    this.currGuideDisp.fill(0);
    this.guideDispData.fill(0);

    // Populate restSpan into the .w channel right away
    const G = this.guideCount;
    const P = this.pointsPerStrand;
    for (let g = 0; g < G; g++) {
      const texRowBase = g * P * 4;
      for (let p = 0; p < P; p++) {
        this.guideDispData[texRowBase + p * 4 + 3] = this.guideRestSpan[g * P + p];
      }
    }
    if (this.guideDispTexture) {
      this.guideDispTexture.needsUpdate = true;
    }
    this.deformedPositions.set(this.cloud.positions);
    this.deformedTangents.set(this.cloud.tangents);
    this.deformedSides.set(this.cloud.sideVectors);
    this.deformedNormals.set(this.cloud.fiberNormals);
  }

  /**
   * Restores sculpted rest pose on GPU shader uniforms & resets `mannequinObject` transform.
   */
  public restoreRestGpu(
    hairMaterial: StylizedHairMaterial,
    mannequinObject?: THREE.Object3D
  ): void {
    this.resetState();
    if (mannequinObject) {
      mannequinObject.position.set(0, 0, 0);
      mannequinObject.quaternion.identity();
    }
    updateHairPhysicsUniforms(
      hairMaterial,
      false,
      this.pivot,
      this.renderHeadTranslation,
      this.renderHeadQuat,
      this.guideDispTexture,
      Math.max(1, this.pointsPerStrand),
      Math.max(1, this.guideCount)
    );
  }

  /**
   * Applies an instant rotational head jolt (for testing hair inertia, whip & bounce).
   */
  public triggerImpulse(yawImpulse = 2.6, pitchImpulse = -1.1): void {
    if (Number.isFinite(yawImpulse)) {
      this.impulseYawVel += yawImpulse;
    }
    if (Number.isFinite(pitchImpulse)) {
      this.impulsePitchVel += pitchImpulse;
    }
  }

  /**
   * Sets target head yaw/pitch angles (in radians) for interactive pointer dragging in `manualDrag` mode.
   */
  public setManualHeadAngles(yawRad: number, pitchRad: number): void {
    if (Number.isFinite(yawRad)) {
      this.manualTargetYaw = THREE.MathUtils.clamp(yawRad, -1.05, 1.05);
    }
    if (Number.isFinite(pitchRad)) {
      this.manualTargetPitch = THREE.MathUtils.clamp(pitchRad, -0.65, 0.65);
    }
  }

  public addManualHeadDelta(dYawRad: number, dPitchRad: number): void {
    this.setManualHeadAngles(
      this.manualTargetYaw + dYawRad,
      this.manualTargetPitch + dPitchRad
    );
  }

  /**
   * Writes the current world-space transform of the head mannequin (rotating around the anatomical neck pivot)
   * into `targetObject` (`position` & `quaternion`) so the mannequin moves in lockstep with hair roots.
   */
  public applyHeadTransformToObject(targetObject: THREE.Object3D): void {
    _pivotVec.set(this.pivot[0], this.pivot[1], this.pivot[2]);
    _tmpVec
      .copy(_pivotVec)
      .applyQuaternion(this.renderHeadQuat)
      .negate()
      .add(_pivotVec)
      .add(this.renderHeadTranslation);

    targetObject.position.copy(_tmpVec);
    targetObject.quaternion.copy(this.renderHeadQuat);
  }

  /**
   * Restores sculpted rest pose onto the Three.js hair mesh & resets `mannequinObject` transform (CPU fallback).
   */
  public restoreRestGeometry(
    hairGeometry: THREE.BufferGeometry,
    geoConfig: GeometryBuildConfig,
    mannequinObject?: THREE.Object3D
  ): void {
    this.resetState();
    if (mannequinObject) {
      mannequinObject.position.set(0, 0, 0);
      mannequinObject.quaternion.identity();
    }
    if (!this.cloud) return;
    updateHairBufferGeometryDeformation(
      hairGeometry,
      this.cloud.strandCount,
      this.cloud.pointsPerStrand,
      this.cloud.strandGroupIds,
      this.cloud.positions,
      this.cloud.tangents,
      this.cloud.sideVectors,
      this.cloud.fiberNormals,
      geoConfig,
      this.cloud.strandActive
    );
  }

  /**
   * Builds a clean UE5 Physics Asset wireframe `BufferGeometry` (`LineSegments`)
   * visualizing the 5 anatomical collision ellipsoids in world space.
   */
  public buildColliderWireframeGeometry(): THREE.BufferGeometry {
    const positions: number[] = [];
    const colors: number[] = [];
    const segs = 28;

    for (let c = 0; c < this.colliders.length; c++) {
      const col = this.colliders[c];
      _partialQuat.slerpQuaternions(
        _identityQuat,
        this.renderHeadQuat,
        col.headFollowWeight
      );

      const cr = col.headFollowWeight > 0.7 ? 0.22 : 0.96;
      const cg = col.headFollowWeight > 0.7 ? 0.84 : 0.62;
      const cb = col.headFollowWeight > 0.7 ? 0.76 : 0.2;

      for (let plane = 0; plane < 3; plane++) {
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * Math.PI * 2;
          const a1 = ((i + 1) / segs) * Math.PI * 2;

          for (let endpoint = 0; endpoint < 2; endpoint++) {
            const a = endpoint === 0 ? a0 : a1;
            let ox = 0;
            let oy = 0;
            let oz = 0;
            if (plane === 0) {
              ox = Math.cos(a) * col.rx;
              oy = Math.sin(a) * col.ry;
            } else if (plane === 1) {
              oy = Math.cos(a) * col.ry;
              oz = Math.sin(a) * col.rz;
            } else {
              ox = Math.cos(a) * col.rx;
              oz = Math.sin(a) * col.rz;
            }
            _tmpVec.set(ox, oy, oz).applyQuaternion(_partialQuat);
            positions.push(
              col.wx + _tmpVec.x,
              col.wy + _tmpVec.y,
              col.wz + _tmpVec.z
            );
            colors.push(cr, cg, cb);
          }
        }
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    return geo;
  }

  /**
   * Zero-allocation in-place updater for the collider wireframe geometry during live simulation.
   */
  public updateColliderWireframeGeometry(geo: THREE.BufferGeometry): boolean {
    const posAttr = geo.getAttribute('position') as
      | THREE.BufferAttribute
      | undefined;
    const segs = 28;
    const expectedVerts = this.colliders.length * 3 * segs * 2;
    if (!posAttr || posAttr.count !== expectedVerts) return false;

    const arr = posAttr.array as Float32Array;
    let ptr = 0;
    for (let c = 0; c < this.colliders.length; c++) {
      const col = this.colliders[c];
      _partialQuat.slerpQuaternions(
        _identityQuat,
        this.renderHeadQuat,
        col.headFollowWeight
      );

      for (let plane = 0; plane < 3; plane++) {
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * Math.PI * 2;
          const a1 = ((i + 1) / segs) * Math.PI * 2;

          for (let endpoint = 0; endpoint < 2; endpoint++) {
            const a = endpoint === 0 ? a0 : a1;
            let ox = 0;
            let oy = 0;
            let oz = 0;
            if (plane === 0) {
              ox = Math.cos(a) * col.rx;
              oy = Math.sin(a) * col.ry;
            } else if (plane === 1) {
              oy = Math.cos(a) * col.ry;
              oz = Math.sin(a) * col.rz;
            } else {
              ox = Math.cos(a) * col.rx;
              oz = Math.sin(a) * col.rz;
            }
            _tmpVec.set(ox, oy, oz).applyQuaternion(_partialQuat);
            arr[ptr++] = col.wx + _tmpVec.x;
            arr[ptr++] = col.wy + _tmpVec.y;
            arr[ptr++] = col.wz + _tmpVec.z;
          }
        }
      }
    }
    posAttr.needsUpdate = true;
    return true;
  }

  /**
   * GPU-accelerated Chaos FTL-XPBD step with deterministic 60 Hz fixed-timestep accumulation
   * and frame interpolation so hair physics feels 100% identical at 30 Hz, 60 Hz, 120 Hz, and 240 Hz.
   */
  public stepGpu(
    dt: number,
    config: ChaosPhysicsConfig,
    hairMaterial: StylizedHairMaterial
  ): void {
    if (!this.cloud || this.cloud.strandCount === 0) return;
    if (!Number.isFinite(dt) || dt <= 0) return;

    const FIXED_DT = 1 / 60;
    const frameDt = Math.min(0.05, Math.max(0.0005, dt));
    this.accumulator += frameDt;

    const G = this.guideCount;
    const P = this.pointsPerStrand;
    const totalFloats = G * P * 3;
    const maxSteps = 3;
    let steps = 0;

    while (this.accumulator >= FIXED_DT && steps < maxSteps) {
      this.prevGuideDisp.set(this.currGuideDisp);
      this.prevHeadTranslation.copy(this.currentHeadTranslation);
      this.prevHeadQuat.copy(this.currentHeadQuat);

      this.solveGuidesStep(FIXED_DT, config);

      for (let i = 0; i < totalFloats; i++) {
        this.currGuideDisp[i] = this.guidePos[i] - this.guideRigidWorld[i];
      }

      this.accumulator -= FIXED_DT;
      steps++;
    }

    if (this.accumulator > FIXED_DT) {
      this.accumulator = FIXED_DT;
    }

    const alpha = this.accumulator / FIXED_DT;
    const oneMinusAlpha = 1 - alpha;

    this.renderHeadTranslation.lerpVectors(
      this.prevHeadTranslation,
      this.currentHeadTranslation,
      alpha
    );
    this.renderHeadQuat.slerpQuaternions(
      this.prevHeadQuat,
      this.currentHeadQuat,
      alpha
    );

    // Pack interpolated guide displacements (.xyz) + exact rest tangent chord span (.w) into RGBA32F DataTexture
    const dispData = this.guideDispData;
    const prevD = this.prevGuideDisp;
    const currD = this.currGuideDisp;
    const restSpan = this.guideRestSpan;
    for (let g = 0; g < G; g++) {
      const gBase = g * P * 3;
      const spanBase = g * P;
      const texRowBase = g * P * 4;
      for (let p = 0; p < P; p++) {
        const sIdx = gBase + p * 3;
        const dIdx = texRowBase + p * 4;
        dispData[dIdx] = prevD[sIdx] * oneMinusAlpha + currD[sIdx] * alpha;
        dispData[dIdx + 1] =
          prevD[sIdx + 1] * oneMinusAlpha + currD[sIdx + 1] * alpha;
        dispData[dIdx + 2] =
          prevD[sIdx + 2] * oneMinusAlpha + currD[sIdx + 2] * alpha;
        dispData[dIdx + 3] = restSpan[spanBase + p];
      }
    }

    if (this.guideDispTexture) {
      this.guideDispTexture.needsUpdate = true;
    }

    updateHairPhysicsUniforms(
      hairMaterial,
      true,
      this.pivot,
      this.renderHeadTranslation,
      this.renderHeadQuat,
      this.guideDispTexture,
      Math.max(1, P),
      Math.max(1, G)
    );
  }

  /**
   * Legacy CPU step (kept for headless/programmatic tests): solves guides + skins render strands on CPU.
   */
  public step(
    dt: number,
    config: ChaosPhysicsConfig,
    hairGeometry: THREE.BufferGeometry,
    geoConfig: GeometryBuildConfig
  ): void {
    if (!this.cloud || this.cloud.strandCount === 0) return;
    if (!Number.isFinite(dt) || dt <= 0) return;

    const FIXED_DT = 1 / 60;
    const frameDt = Math.min(0.05, Math.max(0.0005, dt));
    this.accumulator += frameDt;
    let steps = 0;
    while (this.accumulator >= FIXED_DT && steps < 3) {
      this.prevHeadTranslation.copy(this.currentHeadTranslation);
      this.prevHeadQuat.copy(this.currentHeadQuat);
      this.solveGuidesStep(FIXED_DT, config);
      this.accumulator -= FIXED_DT;
      steps++;
    }
    this.renderHeadTranslation.copy(this.currentHeadTranslation);
    this.renderHeadQuat.copy(this.currentHeadQuat);

    this.skinRenderStrands(config);

    updateHairBufferGeometryDeformation(
      hairGeometry,
      this.cloud.strandCount,
      this.pointsPerStrand,
      this.cloud.strandGroupIds,
      this.deformedPositions,
      this.deformedTangents,
      this.deformedSides,
      this.deformedNormals,
      geoConfig,
      this.cloud.strandActive
    );
  }

  private updateCollidersForHeadPose(
    headTrans: THREE.Vector3,
    headQuat: THREE.Quaternion
  ): void {
    const pivX = this.pivot[0];
    const pivY = this.pivot[1];
    const pivZ = this.pivot[2];
    const htx = headTrans.x;
    const hty = headTrans.y;
    const htz = headTrans.z;

    for (let c = 0; c < this.colliders.length; c++) {
      const col = this.colliders[c];
      if (col.headFollowWeight <= 0.001) {
        col.wx = col.lx;
        col.wy = col.ly;
        col.wz = col.lz;
        col.m00 = 1; col.m01 = 0; col.m02 = 0;
        col.m10 = 0; col.m11 = 1; col.m12 = 0;
        col.m20 = 0; col.m21 = 0; col.m22 = 1;
      } else {
        _partialQuat.slerpQuaternions(
          _identityQuat,
          headQuat,
          col.headFollowWeight
        );
        _mat4.makeRotationFromQuaternion(_partialQuat);
        const e = _mat4.elements;
        col.m00 = e[0]; col.m01 = e[4]; col.m02 = e[8];
        col.m10 = e[1]; col.m11 = e[5]; col.m12 = e[9];
        col.m20 = e[2]; col.m21 = e[6]; col.m22 = e[10];

        const dlx = col.lx - pivX;
        const dly = col.ly - pivY;
        const dlz = col.lz - pivZ;
        col.wx =
          pivX +
          col.m00 * dlx +
          col.m01 * dly +
          col.m02 * dlz +
          htx * col.headFollowWeight;
        col.wy =
          pivY +
          col.m10 * dlx +
          col.m11 * dly +
          col.m12 * dlz +
          hty * col.headFollowWeight;
        col.wz =
          pivZ +
          col.m20 * dlx +
          col.m21 * dly +
          col.m22 * dlz +
          htz * col.headFollowWeight;
      }
    }
  }

  private updateRigidTargetsForHeadPose(
    headTrans: THREE.Vector3,
    headQuat: THREE.Quaternion
  ): void {
    const pivX = this.pivot[0];
    const pivY = this.pivot[1];
    const pivZ = this.pivot[2];
    const offX = pivX + headTrans.x;
    const offY = pivY + headTrans.y;
    const offZ = pivZ + headTrans.z;

    _mat4.makeRotationFromQuaternion(headQuat);
    const he = _mat4.elements;
    const h00 = he[0], h01 = he[4], h02 = he[8];
    const h10 = he[1], h11 = he[5], h12 = he[9];
    const h20 = he[2], h21 = he[6], h22 = he[10];

    const restLocal = this.guideRestLocal;
    const prevRigid = this.guidePrevRigidWorld;
    const rigidWorld = this.guideRigidWorld;
    const totalFloats = this.guideCount * this.pointsPerStrand * 3;

    prevRigid.set(rigidWorld);
    for (let idx = 0; idx < totalFloats; idx += 3) {
      const dx = restLocal[idx] - pivX;
      const dy = restLocal[idx + 1] - pivY;
      const dz = restLocal[idx + 2] - pivZ;
      rigidWorld[idx] = offX + h00 * dx + h01 * dy + h02 * dz;
      rigidWorld[idx + 1] = offY + h10 * dx + h11 * dy + h12 * dz;
      rigidWorld[idx + 2] = offZ + h20 * dx + h21 * dy + h22 * dz;
    }
  }

  private solveGuidesStep(dt: number, config: ChaosPhysicsConfig): void {
    const fixedDt = dt;
    this.simTime += fixedDt;

    // 1. Advance target head kinematics for this 60 Hz step
    this.updateHeadKinematics(fixedDt, config);

    const G = this.guideCount;
    const P = this.pointsPerStrand;
    const C = this.colliders.length;
    if (G === 0 || P < 2) return;

    const gPos = this.guidePos;
    const gVel = this.guideVel;
    const rigidWorld = this.guideRigidWorld;
    const prevRigid = this.guidePrevRigidWorld;
    const segLens = this.guideSegLengths;
    const restChord2 = this.guideRestChord2;
    const chord2Bend = this.guideChord2Bend;
    const chord2Span = Math.max(1, P - 2);
    const colThresh = this.guideColliderThresholds;
    const ptGrav = this.pointGravWeight;
    const ptT = this.pointT;
    const ptLocalDecay = this.pointLocalShapeDecay;
    const ptGlobalShape = this.pointGlobalShapeWeight;
    const oldPos = this.scratchOldPos;
    const hitCol = this.scratchHitCol;

    // 2. Evaluate smooth, spatially coherent aerodynamic wind waves once per 60 Hz tick
    const windRad = THREE.MathUtils.degToRad(config.windAngleDeg);
    const windDirX = Math.sin(windRad);
    const windDirZ = Math.cos(windRad);
    const hasWind = config.windStrength > 0.001;
    const windBase = config.windStrength * 6.8 * this.faceUnit;
    const turb = config.windTurbulence;
    const windAcc = this.guideWindAcc;

    if (hasWind) {
      const simT = this.simTime;
      const t22 = simT * 2.2;
      const t31 = simT * 3.1;
      const t26 = simT * 2.6;
      const t34 = simT * 3.4;
      for (let g = 0; g < G; g++) {
        const base = g * P * 3;
        for (let p = 1; p < P; p++) {
          const idx = base + p * 3;
          const x = gPos[idx];
          const y = gPos[idx + 1];
          const z = gPos[idx + 2];
          const tipAero = 0.22 + 0.78 * ptGrav[p];
          const gust = 0.74 + 0.26 * Math.sin(t22 + x * 2.5 + y * 1.8 + z * 2.0);
          const curlX = turb * 0.36 * Math.sin(t31 + y * 3.6 + z * 2.7 + x * 1.3);
          const curlY = turb * 0.20 * Math.cos(t26 + x * 3.0 + z * 2.9 + y * 1.1);
          const curlZ = turb * 0.36 * Math.cos(t34 + y * 3.3 + x * 2.5 - z * 1.5);
          const windForce = windBase * tipAero;
          windAcc[idx] = (windDirX * gust + curlX) * windForce;
          windAcc[idx + 1] = (0.1 * gust + curlY) * windForce;
          windAcc[idx + 2] = (windDirZ * gust + curlZ) * windForce;
        }
      }
    }

    // 3. Solve 3 unconditionally-stable XPBD substeps (180 Hz) with smooth substep head interpolation
    const substeps = 3;
    const subDt = fixedDt / substeps;
    const invSubDt = 1 / subDt;

    // Frame-rate independent air drag (world space) + internal fiber structural damping (head-relative space)
    const dragRate = 2.4 + THREE.MathUtils.clamp(config.damping, 0.01, 0.75) * 20.0;
    const velDrag = Math.exp(-dragRate * subDt);
    const relDrag = Math.exp(-(3.2 + THREE.MathUtils.clamp(config.damping, 0.01, 0.75) * 14.0) * subDt);

    // Calibrated gravity around sculpted 1.0 G rest pose
    const netGravityAcc = -(config.gravity - 0.62) * 4.5 * this.faceUnit;

    const baseStiff = THREE.MathUtils.clamp(config.bendStiffness, 0.04, 1.0);
    const canalAniso = THREE.MathUtils.clamp(
      config.rootCanalStiffness ?? 0.74,
      0,
      1
    );
    // Symmetric TressFX Local Shape Constraint (translation-invariant curl & wave memory, unconditionally stable)
    const localShapeBase = Math.pow(baseStiff, 1.65) * 0.135;
    // Gentle global silhouette memory so hair returns to sculpted contour cleanly when head stops
    const globalShapeBase = Math.pow(baseStiff, 1.85) * 0.022;
    // Soft root emergence stiffness at p = 1 so hair flows naturally out of the scalp without hard kinks
    const rootPull = 0.18 + baseStiff * 0.28 + canalAniso * 0.08;
    // Soft UE5 Chaos Hair angular tether factor (prevents 180-deg strand inversion & wrong-side skull traps on violent drags)
    const maxTetherRatio = 0.92 - baseStiff * 0.34;
    const frictionKeep = 1 - THREE.MathUtils.clamp(config.collisionFriction, 0, 1) * 0.55;
    // Physical relative speed ceiling (prevents supersonic launch on extreme mouse flicks while preserving crisp whip)
    const maxRelSpeed = 3.8 * this.faceUnit;
    const maxRelSpeedSq = maxRelSpeed * maxRelSpeed;
    const faceUnit075 = this.faceUnit * 0.75;

    for (let sub = 0; sub < substeps; sub++) {
      // Smoothly interpolate head pose across substeps so violent manualDrag sweeps never teleport roots/colliders
      const subFrac = (sub + 1) / substeps;
      _subHeadTrans.lerpVectors(
        this.prevHeadTranslation,
        this.currentHeadTranslation,
        subFrac
      );
      _subHeadQuat.slerpQuaternions(
        this.prevHeadQuat,
        this.currentHeadQuat,
        subFrac
      );
      this.updateCollidersForHeadPose(_subHeadTrans, _subHeadQuat);
      this.updateRigidTargetsForHeadPose(_subHeadTrans, _subHeadQuat);

      for (let g = 0; g < G; g++) {
        const gid = this.guideGroupIds[g];
        const simEnabled =
          (gid === 0 && config.simulateHeadHair) ||
          (gid === 1 && config.simulateMustache) ||
          (gid === 2 && config.simulateBeard);

        const base = g * P * 3;
        if (!simEnabled) {
          for (let k = 0; k < P * 3; k++) {
            gPos[base + k] = rigidWorld[base + k];
            gVel[base + k] = 0;
          }
          continue;
        }

        const arcLen = this.guideArcLengths[g];
        let shortStrandBoost = faceUnit075 / (arcLen > 0.06 ? arcLen : 0.06);
        if (shortStrandBoost < 0.75) shortStrandBoost = 0.75;
        else if (shortStrandBoost > 2.2) shortStrandBoost = 2.2;

        // A. Record old positions & integrate explicit velocity + external forces
        oldPos[0] = gPos[base];
        oldPos[1] = gPos[base + 1];
        oldPos[2] = gPos[base + 2];

        // Pin root p = 0 directly to scalp follicle
        gPos[base] = rigidWorld[base];
        gPos[base + 1] = rigidWorld[base + 1];
        gPos[base + 2] = rigidWorld[base + 2];
        gVel[base] = (rigidWorld[base] - oldPos[0]) * invSubDt;
        gVel[base + 1] = (rigidWorld[base + 1] - oldPos[1]) * invSubDt;
        gVel[base + 2] = (rigidWorld[base + 2] - oldPos[2]) * invSubDt;
        hitCol[0] = 0;

        if (hasWind) {
          for (let p = 1; p < P; p++) {
            const p3 = p * 3;
            const idx = base + p3;
            const x = gPos[idx];
            const y = gPos[idx + 1];
            const z = gPos[idx + 2];
            oldPos[p3] = x;
            oldPos[p3 + 1] = y;
            oldPos[p3 + 2] = z;

            const vx = gVel[idx] * velDrag + windAcc[idx] * subDt;
            const vy =
              gVel[idx + 1] * velDrag +
              (netGravityAcc * ptGrav[p] + windAcc[idx + 1]) * subDt;
            const vz = gVel[idx + 2] * velDrag + windAcc[idx + 2] * subDt;

            gPos[idx] = x + vx * subDt;
            gPos[idx + 1] = y + vy * subDt;
            gPos[idx + 2] = z + vz * subDt;
            hitCol[p] = 0;
          }
        } else {
          for (let p = 1; p < P; p++) {
            const p3 = p * 3;
            const idx = base + p3;
            const x = gPos[idx];
            const y = gPos[idx + 1];
            const z = gPos[idx + 2];
            oldPos[p3] = x;
            oldPos[p3 + 1] = y;
            oldPos[p3 + 2] = z;

            const vx = gVel[idx] * velDrag;
            const vy =
              gVel[idx + 1] * velDrag + netGravityAcc * ptGrav[p] * subDt;
            const vz = gVel[idx + 2] * velDrag;

            gPos[idx] = x + vx * subDt;
            gPos[idx + 1] = y + vy * subDt;
            gPos[idx + 2] = z + vz * subDt;
            hitCol[p] = 0;
          }
        }

        const segBase = g * (P - 1);
        const localScale = localShapeBase * shortStrandBoost;
        const globalScale = globalShapeBase * shortStrandBoost;

        // B. Symmetric TressFX Local Shape Constraint + Anisotropic Follicular Root-Canal Resistance
        //    (Resists backward 180-deg buckling against the acute dermal exit canal while staying 100% conservative!)
        if (P > 1) {
          const idx1 = base + 3;
          gPos[idx1] += (rigidWorld[idx1] - gPos[idx1]) * rootPull;
          gPos[idx1 + 1] += (rigidWorld[idx1 + 1] - gPos[idx1 + 1]) * rootPull;
          gPos[idx1 + 2] += (rigidWorld[idx1 + 2] - gPos[idx1 + 2]) * rootPull;
        }

        for (let p = 1; p < P; p++) {
          const idxPrev = base + (p - 1) * 3;
          const idx = base + p * 3;

          const rSegX = rigidWorld[idx] - rigidWorld[idxPrev];
          const rSegY = rigidWorld[idx + 1] - rigidWorld[idxPrev + 1];
          const rSegZ = rigidWorld[idx + 2] - rigidWorld[idxPrev + 2];

          const curSegX = gPos[idx] - gPos[idxPrev];
          const curSegY = gPos[idx + 1] - gPos[idxPrev + 1];
          const curSegZ = gPos[idx + 2] - gPos[idxPrev + 2];

          // Conservative local segment orientation restoring force
          const errX = rSegX - curSegX;
          const errY = rSegY - curSegY;
          const errZ = rSegZ - curSegZ;

          let kLocal = localScale * ptLocalDecay[p];
          if (p <= 3 && canalAniso > 0.01) {
            const restLen = segLens[segBase + (p - 1)];
            const cosAlign =
              (curSegX * rSegX + curSegY * rSegY + curSegZ * rSegZ) /
              Math.max(1e-8, restLen * restLen);
            if (cosAlign < 0.72) {
              const backFactor = Math.min(1, (0.72 - cosAlign) / 1.1);
              const canalTier = p === 1 ? 1.45 : p === 2 ? 1.05 : 0.65;
              kLocal *= 1 + canalAniso * canalTier * backFactor;
            }
          }
          if (kLocal > 0.45) kLocal = 0.45;
          if (p === 1) {
            gPos[idx] += errX * kLocal;
            gPos[idx + 1] += errY * kLocal;
            gPos[idx + 2] += errZ * kLocal;
          } else {
            const halfK = kLocal * 0.5;
            gPos[idxPrev] -= errX * halfK;
            gPos[idxPrev + 1] -= errY * halfK;
            gPos[idxPrev + 2] -= errZ * halfK;
            gPos[idx] += errX * halfK;
            gPos[idx + 1] += errY * halfK;
            gPos[idx + 2] += errZ * halfK;
          }

          if (p >= 2) {
            let kGlobal = globalScale * ptGlobalShape[p];
            if (kGlobal > 0.09) kGlobal = 0.09;
            gPos[idx] += (rigidWorld[idx] - gPos[idx]) * kGlobal;
            gPos[idx + 1] += (rigidWorld[idx + 1] - gPos[idx + 1]) * kGlobal;
            gPos[idx + 2] += (rigidWorld[idx + 2] - gPos[idx + 2]) * kGlobal;

            // Soft Chaos Hair excursion tether (keeps strands inside natural deflection cone on violent drags)
            const maxExcursion = Math.max(0.03, arcLen * ptT[p] * maxTetherRatio);
            const ex = gPos[idx] - rigidWorld[idx];
            const ey = gPos[idx + 1] - rigidWorld[idx + 1];
            const ez = gPos[idx + 2] - rigidWorld[idx + 2];
            const exSq = ex * ex + ey * ey + ez * ez;
            if (exSq > maxExcursion * maxExcursion) {
              const pullBack = 1 - maxExcursion / Math.sqrt(exSq);
              gPos[idx] -= ex * pullBack * 0.45;
              gPos[idx + 1] -= ey * pullBack * 0.45;
              gPos[idx + 2] -= ez * pullBack * 0.45;
            }
          }
        }

        // C1. Two Symmetric Bilateral Distance Passes + Intrinsic-Curvature 2-Hop restChord Retention
        //     (preserves sculpted S-waves & curls under gravity without sign-flip buzzing, while keeping straight hair free)
        const c2Base = g * chord2Span;
        for (let iter = 0; iter < 2; iter++) {
          for (let p = 1; p < P; p++) {
            const idxPrev = base + (p - 1) * 3;
            const idx = base + p * 3;
            const dx = gPos[idx] - gPos[idxPrev];
            const dy = gPos[idx + 1] - gPos[idxPrev + 1];
            const dz = gPos[idx + 2] - gPos[idxPrev + 2];
            const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-6;
            const err = (dist - segLens[segBase + (p - 1)]) / dist;
            if (p === 1) {
              gPos[idx] -= dx * err;
              gPos[idx + 1] -= dy * err;
              gPos[idx + 2] -= dz * err;
            } else {
              gPos[idxPrev] += dx * err * 0.5;
              gPos[idxPrev + 1] += dy * err * 0.5;
              gPos[idxPrev + 2] += dz * err * 0.5;
              gPos[idx] -= dx * err * 0.5;
              gPos[idx + 1] -= dy * err * 0.5;
              gPos[idx + 2] -= dz * err * 0.5;
            }
          }

          if (iter === 0 && P >= 3) {
            for (let p = 0; p < P - 2; p++) {
              const bendW = chord2Bend[c2Base + p];
              if (bendW <= 0.005) continue;
              const idx0 = base + p * 3;
              const idx2 = base + (p + 2) * 3;
              const dx = gPos[idx2] - gPos[idx0];
              const dy = gPos[idx2 + 1] - gPos[idx0 + 1];
              const dz = gPos[idx2 + 2] - gPos[idx0 + 2];
              const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-6;
              let k2 = baseStiff * (0.04 + bendW * 0.72) * ptLocalDecay[p + 1];
              if (k2 > 0.24) k2 = 0.24;
              const err = ((dist - restChord2[c2Base + p]) / dist) * k2;
              if (p === 0) {
                gPos[idx2] -= dx * err;
                gPos[idx2 + 1] -= dy * err;
                gPos[idx2 + 2] -= dz * err;
              } else {
                const halfErr = err * 0.5;
                gPos[idx0] += dx * halfErr;
                gPos[idx0 + 1] += dy * halfErr;
                gPos[idx0 + 2] += dz * halfErr;
                gPos[idx2] -= dx * halfErr;
                gPos[idx2 + 1] -= dy * halfErr;
                gPos[idx2 + 2] -= dz * halfErr;
              }
            }
          }
        }

        // C2 + D. Multi-Ellipsoid Collision + Final Unilateral Root-to-Tip Distance Lock (guarantees exact 0.0% stretch!)
        for (let p = 1; p < P; p++) {
          const idxPrev = base + (p - 1) * 3;
          const idx = base + p * 3;

          const dx = gPos[idx] - gPos[idxPrev];
          const dy = gPos[idx + 1] - gPos[idxPrev + 1];
          const dz = gPos[idx + 2] - gPos[idxPrev + 2];
          const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-6;
          const scaleL = segLens[segBase + (p - 1)] / dist;
          let px = gPos[idxPrev] + dx * scaleL;
          let py = gPos[idxPrev + 1] + dy * scaleL;
          let pz = gPos[idxPrev + 2] + dz * scaleL;

          if (p >= 2 && C > 0) {
            const threshBase = (g * P + p) * C;
            let collided = false;
            for (let c = 0; c < C; c++) {
              const col = this.colliders[c];
              const minRho = colThresh[threshBase + c];

              const dpx = px - col.wx;
              const dpy = py - col.wy;
              const dpz = pz - col.wz;
              const maxReach = col.maxR * minRho;
              if (dpx * dpx + dpy * dpy + dpz * dpz >= maxReach * maxReach) {
                continue;
              }

              const lx = col.m00 * dpx + col.m10 * dpy + col.m20 * dpz;
              const ly = col.m01 * dpx + col.m11 * dpy + col.m21 * dpz;
              const lz = col.m02 * dpx + col.m12 * dpy + col.m22 * dpz;

              const nx = lx * col.invRx;
              const ny = ly * col.invRy;
              const nz = lz * col.invRz;
              const rhoSq = nx * nx + ny * ny + nz * nz;

              if (rhoSq < minRho * minRho) {
                let nlx: number;
                let nly: number;
                let nlz: number;
                if (rhoSq > 1e-10) {
                  const sCol = minRho / Math.sqrt(rhoSq);
                  nlx = lx * sCol;
                  nly = ly * sCol;
                  nlz = lz * sCol;
                } else {
                  nlx = 0;
                  nly = col.ry * minRho;
                  nlz = 0;
                }
                px = col.wx + col.m00 * nlx + col.m01 * nly + col.m02 * nlz;
                py = col.wy + col.m10 * nlx + col.m11 * nly + col.m12 * nlz;
                pz = col.wz + col.m20 * nlx + col.m21 * nly + col.m22 * nlz;
                collided = true;
              }
            }

            if (collided) {
              hitCol[p] = 1;
              // Re-project segment length cleanly after collision slide so stretch stays 0.0%
              const cdx = px - gPos[idxPrev];
              const cdy = py - gPos[idxPrev + 1];
              const cdz = pz - gPos[idxPrev + 2];
              const cdist = Math.sqrt(cdx * cdx + cdy * cdy + cdz * cdz) || 1e-6;
              const cScale = segLens[segBase + (p - 1)] / cdist;
              px = gPos[idxPrev] + cdx * cScale;
              py = gPos[idxPrev + 1] + cdy * cScale;
              pz = gPos[idxPrev + 2] + cdz * cScale;
            }
          }

          gPos[idx] = px;
          gPos[idx + 1] = py;
          gPos[idx + 2] = pz;
        }

        // E. Unconditionally Stable XPBD Velocity Derivation + Surface Friction + Physical Speed Cap
        for (let p = 1; p < P; p++) {
          const p3 = p * 3;
          const idx = base + p3;

          let vx = (gPos[idx] - oldPos[p3]) * invSubDt;
          let vy = (gPos[idx + 1] - oldPos[p3 + 1]) * invSubDt;
          let vz = (gPos[idx + 2] - oldPos[p3 + 2]) * invSubDt;

          if (hitCol[p]) {
            vx *= frictionKeep;
            vy *= frictionKeep;
            vz *= frictionKeep;
          }

          // Apply internal head-frame structural damping + physical relative speed ceiling
          const hvx = (rigidWorld[idx] - prevRigid[idx]) * invSubDt;
          const hvy = (rigidWorld[idx + 1] - prevRigid[idx + 1]) * invSubDt;
          const hvz = (rigidWorld[idx + 2] - prevRigid[idx + 2]) * invSubDt;
          let rvx = (vx - hvx) * relDrag;
          let rvy = (vy - hvy) * relDrag;
          let rvz = (vz - hvz) * relDrag;
          const rvSq = rvx * rvx + rvy * rvy + rvz * rvz;
          if (rvSq > maxRelSpeedSq) {
            const clampScale = maxRelSpeed / Math.sqrt(rvSq);
            rvx *= clampScale;
            rvy *= clampScale;
            rvz *= clampScale;
          }
          gVel[idx] = hvx + rvx;
          gVel[idx + 1] = hvy + rvy;
          gVel[idx + 2] = hvz + rvz;
        }
      }
    }
  }

  private updateHeadKinematics(dt: number, config: ChaosPhysicsConfig): void {
    const t = this.simTime;
    const amp = THREE.MathUtils.clamp(config.motionIntensity, 0.1, 2.2);

    let targetYaw = 0;
    let targetPitch = 0;
    let targetRoll = 0;
    let tx = 0;
    let ty = 0;
    let tz = 0;

    switch (config.headMotion) {
      case 'idle': {
        targetYaw = Math.sin(t * 0.9) * 0.035 * amp;
        targetPitch = Math.sin(t * 1.35) * 0.024 * amp;
        ty = Math.sin(t * 1.35) * 0.004 * this.faceUnit * amp;
        break;
      }
      case 'nodYesNo': {
        const phase = t * 1.45;
        const blend = 0.5 + 0.5 * Math.sin(t * 0.48);
        targetYaw = Math.sin(phase * 1.55) * 0.44 * amp * blend;
        targetPitch = Math.sin(phase * 1.85) * 0.28 * amp * (1 - blend * 0.7);
        targetRoll = Math.sin(phase * 0.9) * 0.08 * amp;
        break;
      }
      case 'walkCycle': {
        const w = t * 5.6;
        ty = Math.abs(Math.sin(w)) * 0.075 * this.faceUnit * amp;
        tx = Math.cos(w * 0.5) * 0.048 * this.faceUnit * amp;
        tz = Math.sin(w) * 0.022 * this.faceUnit * amp;
        targetRoll = Math.cos(w * 0.5) * 0.065 * amp;
        targetPitch = Math.sin(w) * 0.075 * amp;
        targetYaw = Math.sin(w * 0.5) * 0.11 * amp;
        break;
      }
      case 'whipTurn': {
        const cycle = (t * 0.65) % 2.0;
        const raw =
          cycle < 1.0
            ? Math.tanh((cycle - 0.35) * 7.5)
            : -Math.tanh((cycle - 1.35) * 7.5);
        targetYaw = raw * 0.62 * amp;
        targetRoll = -raw * 0.07 * amp;
        targetPitch = Math.abs(raw) * 0.05 * amp;
        break;
      }
      case 'manualDrag': {
        targetYaw = this.manualTargetYaw;
        targetPitch = this.manualTargetPitch;
        break;
      }
    }

    // Underdamped spring for manual "Impulse" button
    const springK = 34.0;
    const springDamp = 6.2;
    this.impulseYawVel +=
      (-springK * this.impulseOffsetYaw - springDamp * this.impulseYawVel) * dt;
    this.impulsePitchVel +=
      (-springK * this.impulseOffsetPitch - springDamp * this.impulsePitchVel) *
      dt;
    this.impulseOffsetYaw += this.impulseYawVel * dt;
    this.impulseOffsetPitch += this.impulsePitchVel * dt;

    const finalYaw = targetYaw + this.impulseOffsetYaw;
    const finalPitch = targetPitch + this.impulseOffsetPitch;

    // Smooth anatomical neck response with physical angular-speed cap (snappy drags without skull-through-hair teleports)
    const smoothRate = config.headMotion === 'manualDrag' ? 11 : 14;
    const smooth = 1 - Math.exp(-smoothRate * dt);
    _headTransVec.set(tx, ty, tz);
    this.currentHeadTranslation.lerp(_headTransVec, smooth);

    _euler.set(finalPitch, finalYaw, targetRoll, 'YXZ');
    _headQuat.setFromEuler(_euler);
    const angleToTarget = this.currentHeadQuat.angleTo(_headQuat);
    const maxAngleStep = 6.5 * dt;
    if (angleToTarget > 1e-5) {
      const desiredStep = Math.min(angleToTarget * smooth, maxAngleStep);
      this.currentHeadQuat.rotateTowards(_headQuat, desiredStep);
    }
  }

  private skinRenderStrands(config: ChaosPhysicsConfig): void {
    const cloud = this.cloud!;
    const S = cloud.strandCount;
    const P = this.pointsPerStrand;

    const pivX = this.pivot[0];
    const pivY = this.pivot[1];
    const pivZ = this.pivot[2];
    const htx = this.currentHeadTranslation.x;
    const hty = this.currentHeadTranslation.y;
    const htz = this.currentHeadTranslation.z;

    const qx = this.currentHeadQuat.x;
    const qy = this.currentHeadQuat.y;
    const qz = this.currentHeadQuat.z;
    const qw = this.currentHeadQuat.w;

    const x2 = qx + qx;
    const y2 = qy + qy;
    const z2 = qz + qz;
    const xx = qx * x2;
    const xy = qx * y2;
    const xz = qx * z2;
    const yy = qy * y2;
    const yz = qy * z2;
    const zz = qz * z2;
    const wx = qw * x2;
    const wy = qw * y2;
    const wz = qw * z2;

    const m00 = 1 - (yy + zz);
    const m01 = xy - wz;
    const m02 = xz + wy;
    const m10 = xy + wz;
    const m11 = 1 - (xx + zz);
    const m12 = yz - wx;
    const m20 = xz - wy;
    const m21 = yz + wx;
    const m22 = 1 - (xx + yy);

    for (let s = 0; s < S; s++) {
      const gid = cloud.strandGroupIds[s] ?? 0;
      const g0 = this.strandGuide0[s];
      const g1 = this.strandGuide1[s] >= 0 ? this.strandGuide1[s] : g0;
      const w0 = this.strandWeight0[s];
      const w1 = 1 - w0;

      const simEnabled =
        g0 >= 0 &&
        ((gid === 0 && config.simulateHeadHair) ||
          (gid === 1 && config.simulateMustache) ||
          (gid === 2 && config.simulateBeard));

      const sBase = s * P * 3;
      const g0Base = g0 * P * 3;
      const g1Base = g1 * P * 3;

      const lenScale = this.strandLenScale[s];

      for (let p = 0; p < P; p++) {
        const idx = sBase + p * 3;
        const lx = this.strandRestLocalPos[idx] - pivX;
        const ly = this.strandRestLocalPos[idx + 1] - pivY;
        const lz = this.strandRestLocalPos[idx + 2] - pivZ;

        let wxPos = pivX + (m00 * lx + m01 * ly + m02 * lz) + htx;
        let wyPos = pivY + (m10 * lx + m11 * ly + m12 * lz) + hty;
        let wzPos = pivZ + (m20 * lx + m21 * ly + m22 * lz) + htz;

        if (simEnabled) {
          const gp0 = g0Base + p * 3;
          const gp1 = g1Base + p * 3;
          const dx0 = this.guidePos[gp0] - this.guideRigidWorld[gp0];
          const dy0 = this.guidePos[gp0 + 1] - this.guideRigidWorld[gp0 + 1];
          const dz0 = this.guidePos[gp0 + 2] - this.guideRigidWorld[gp0 + 2];

          const dx1 = this.guidePos[gp1] - this.guideRigidWorld[gp1];
          const dy1 = this.guidePos[gp1 + 1] - this.guideRigidWorld[gp1 + 1];
          const dz1 = this.guidePos[gp1 + 2] - this.guideRigidWorld[gp1 + 2];

          wxPos += (dx0 * w0 + dx1 * w1) * lenScale;
          wyPos += (dy0 * w0 + dy1 * w1) * lenScale;
          wzPos += (dz0 * w0 + dz1 * w1) * lenScale;
        }

        this.deformedPositions[idx] = wxPos;
        this.deformedPositions[idx + 1] = wyPos;
        this.deformedPositions[idx + 2] = wzPos;
      }

      const restTx0 = cloud.tangents[sBase];
      const restTy0 = cloud.tangents[sBase + 1];
      const restTz0 = cloud.tangents[sBase + 2];
      let prevTx = m00 * restTx0 + m01 * restTy0 + m02 * restTz0;
      let prevTy = m10 * restTx0 + m11 * restTy0 + m12 * restTz0;
      let prevTz = m20 * restTx0 + m21 * restTy0 + m22 * restTz0;

      for (let p = 0; p < P; p++) {
        const idx = sBase + p * 3;
        computeCurvePointTangent(
          this.deformedPositions,
          sBase,
          P,
          p,
          _physTanScratch,
          prevTx,
          prevTy,
          prevTz
        );
        const tx = _physTanScratch[0];
        const ty = _physTanScratch[1];
        const tz = _physTanScratch[2];
        prevTx = tx;
        prevTy = ty;
        prevTz = tz;

        this.deformedTangents[idx] = tx;
        this.deformedTangents[idx + 1] = ty;
        this.deformedTangents[idx + 2] = tz;

        const rSx = this.strandRestLocalSide[idx];
        const rSy = this.strandRestLocalSide[idx + 1];
        const rSz = this.strandRestLocalSide[idx + 2];

        const rotSx = m00 * rSx + m01 * rSy + m02 * rSz;
        const rotSy = m10 * rSx + m11 * rSy + m12 * rSz;
        const rotSz = m20 * rSx + m21 * rSy + m22 * rSz;

        stepSideBishopFrame(
          tx,
          ty,
          tz,
          rotSx,
          rotSy,
          rotSz,
          _physFrameScratch
        );

        this.deformedSides[idx] = _physFrameScratch[0];
        this.deformedSides[idx + 1] = _physFrameScratch[1];
        this.deformedSides[idx + 2] = _physFrameScratch[2];

        this.deformedNormals[idx] = _physFrameScratch[3];
        this.deformedNormals[idx + 1] = _physFrameScratch[4];
        this.deformedNormals[idx + 2] = _physFrameScratch[5];
      }
    }
  }
}
