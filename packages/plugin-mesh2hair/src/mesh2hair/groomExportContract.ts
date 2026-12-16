import * as THREE from 'three';
import {
  DEFAULT_GROOM_NECK_ELEVATION_CM,
  createCoordinateTransformer,
  resolveExportAllowedGroupIds,
  resolveExportGroupIdList,
  sanitizeGroomExportTransform,
} from './serializers';
import { getGroomGroupWidthScale } from './stages/5_geometryBuilder';
import {
  type FittedTargetGroom,
  type TargetFitResidualReport,
  type TargetHeadSurface,
  evaluateFullHeadRootResiduals,
  fitStrandCloudToTargetHead,
  transferAnchoredStrandsToTargetHead,
} from './targetFitting';
import type {
  GroomCoordinateSpace,
  GroomExportBoundsCm,
  GroomExportFilter,
  GroomExportTransform,
  ReferenceRootAnchorSet,
  SegmentedHairVolume,
  SourceMeshFrame,
  TargetImportFrame,
  TracedStrandCloud,
  UnfittedExportFrame,
} from './types';

/** Default Target `.GLB` import frame matching UE 5.8 Interchange GLB importer `(x, y, z) -> (x, z, y)` */
export const DEFAULT_TARGET_IMPORT_FRAME: TargetImportFrame =
  'ue5InterchangeXZY';

/** Minimum physical fiber diameter safety floor in centimeters (`0.004 cm = 0.04 mm = 40 µm`) */
export const MIN_PHYSICAL_GROOM_WIDTH_CM = 0.004;

/** Default explicit terminal scalp hair root diameter in millimeters (`0.10 mm = 100 µm = 0.010 cm`) */
export const DEFAULT_PHYSICAL_FIBER_DIAMETER_MM = 0.1;

export interface UnifiedGroomCurveSet {
  curveCount: number;
  pointsPerStrand: number;
  sourceStrandIndices: Int32Array;
  cv: Int32Array;
  groups: Int32Array;
  ids: Int32Array;
  guideFlags: Int32Array;
  /** `FLOAT2` `[u, v]` per curve (`curveCount * 2`) */
  uv: Float32Array;
  /** Canonical UE5 Z-up centimeters `(+X Forward, +Y Right, +Z Up)` (`curveCount * P * 3`) */
  ue5PositionsCm: Float32Array;
  /** Upright Blender 4.x Z-up meters `(+X Right/Char-Left, -Y Forward, +Z Up)` (`curveCount * P * 3`) */
  blenderPositionsM: Float32Array;
  /** Viewport preview Y-up coordinates (Target `.GLB` native space if `targetHead` loaded, else normalized Three.js preview space) */
  previewPositions: Float32Array;
  /** Root physical fiber diameter in UE5 centimeters (`curveCount`) */
  rootWidthCm: Float32Array;
  /** Per-vertex tapered physical fiber diameter in UE5 centimeters (`curveCount * P`) */
  widthCm: Float32Array;
  /** Per-vertex tapered physical fiber diameter in `previewPositions` units (`curveCount * P`) */
  previewWidth: Float32Array;
  /** Authored linear RGB per vertex (`curveCount * P * 3`), clamped `[0..1]` */
  rgb: Float32Array;
}

export interface GroomPhysicalExportMetrics {
  visibleRenderCount: number;
  separateGuideCount: number;
  totalExportedCurves: number;
  pointsPerStrand: number;
  totalExportedPoints: number;
  /** Active visible render curves shorter than `2.0 cm` (short scalp coverage / stubble / brow underlayer) */
  shortCoverageCount: number;
  /** Active visible render curves `>= 2.0 cm` (primary styled locks) */
  longStrandCount: number;
  /** Median length of short render curves (`< 2.0 cm`) in millimeters */
  shortMedianLengthMm: number;
  /** Median length of long render curves (`>= 2.0 cm`) in centimeters */
  longMedianLengthCm: number;
  /** Configured explicit base physical fiber diameter in millimeters (`mm`) */
  physicalFiberDiameterMm: number;
  /** Physical root fiber diameter range & median across exported visible curves in millimeters (`mm`) */
  minRootDiameterMm: number;
  medianRootDiameterMm: number;
  maxRootDiameterMm: number;
  hasTargetHeadFit: boolean;
  /** Transfer mechanism used when fitting to Target `.GLB` (`lod0Barycentric` when reference anchors are active) */
  transferMode?: 'lod0Barycentric' | 'heuristic' | 'unfitted';
  referenceHeadName?: string;
  fittedTargetRoots: number;
  totalTargetScalpRoots: number;
  /** Independent Full-Head BVH signed & unsigned root-to-skin distance residuals (in mm) across exported visible curves */
  targetResiduals: TargetFitResidualReport | null;
}

export interface UnifiedGroomExportPayload {
  exportedGroupIds: number[];
  exportTransform: GroomExportTransform;
  targetImportFrame: TargetImportFrame;
  /** Placement applied when no Target `.GLB` is fitted (`null` when fitted) */
  unfittedFrame: UnfittedExportFrame | null;
  pivotZCm: number;
  tipTaperPower: number;
  guides: UnifiedGroomCurveSet;
  renderStrands: UnifiedGroomCurveSet;
  boundsUE5Cm: GroomExportBoundsCm;
  metrics: GroomPhysicalExportMetrics;
  fittedTarget: FittedTargetGroom | null;
}

export interface UnifiedGroomExportOptions {
  volume?: SegmentedHairVolume | null;
  targetHead?: TargetHeadSurface | null;
  /** Baked Reference `LOD0` triangle + barycentric root anchors (`metahuman-head.glb` -> compatible MetaHuman transfer) */
  referenceAnchors?: ReferenceRootAnchorSet | null;
  targetImportFrame?: TargetImportFrame;
  /**
   * Unfitted exports only (ignored when `targetHead` is set): source `.GLB` normalization to invert, so curves
   * keep the uploaded mesh's units, axes (`targetImportFrame`) and origin instead of the MetaHuman heuristic.
   */
  sourceMeshFrame?: SourceMeshFrame | null;
  allowedGroups?: GroomExportFilter | readonly number[] | null;
  exportTransform?: Partial<GroomExportTransform> | null;
  baseStrandWidth?: number;
  facialStrandWidth?: number;
  /** Explicit physical root fiber diameter in millimeters (`mm`, default `0.10 mm`), shared across Physical Preview, Direct `.ABC`, and Blender Bundle */
  physicalFiberDiameterMm?: number;
  tipTaperPower?: number;
  maxTargetSnapDistanceCm?: number;
}

/**
 * Selects active visible render strands (`groom_guide = 0`) and ensures every non-empty `groom_group_id` (`0..4`)
 * has stratified **separate guide copies** (`groom_guide = 1`) across both long locks and the short scalp coverage layer.
 */
export function selectUnifiedRenderAndGuideIndices(
  cloud: TracedStrandCloud,
  allowedSet: Set<number> | null = null
): {
  renderIndices: number[];
  guideIndices: number[];
} {
  const activeMask = cloud.strandActive;
  const byGroup: number[][] = [[], [], [], [], []];
  const flaggedGuidesByGroup: number[][] = [[], [], [], [], []];
  const renderIndices: number[] = [];

  for (let s = 0; s < cloud.strandCount; s++) {
    if (activeMask && activeMask[s] === 0) continue;
    const gid = Math.min(4, Math.max(0, cloud.strandGroupIds[s] ?? 0));
    if (allowedSet && !allowedSet.has(gid)) continue;
    renderIndices.push(s);
    byGroup[gid].push(s);
    if (cloud.strandGuideFlags[s]) {
      flaggedGuidesByGroup[gid].push(s);
    }
  }

  const guideIndices: number[] = [];
  for (let gid = 0; gid < 5; gid++) {
    const groupAll = byGroup[gid];
    if (groupAll.length === 0) continue;

    const flagged = flaggedGuidesByGroup[gid];
    const minGuidesNeeded = Math.min(
      groupAll.length,
      Math.max(4, Math.round(groupAll.length * 0.025))
    );
    const maxGuidesForGroup = gid === 0 ? 640 : 160;

    if (flagged.length >= minGuidesNeeded) {
      if (flagged.length <= maxGuidesForGroup) {
        for (let i = 0; i < flagged.length; i++) {
          guideIndices.push(flagged[i]);
        }
      } else {
        const stride = flagged.length / maxGuidesForGroup;
        for (let i = 0; i < maxGuidesForGroup; i++) {
          guideIndices.push(
            flagged[Math.min(flagged.length - 1, Math.floor(i * stride))]
          );
        }
      }
    } else {
      const targetCount = Math.min(
        maxGuidesForGroup,
        Math.max(minGuidesNeeded, Math.round(groupAll.length * 0.05))
      );
      const picked = new Set<number>(flagged);
      const stride = groupAll.length / Math.max(1, targetCount);
      for (let i = 0; i < targetCount && picked.size < targetCount; i++) {
        picked.add(
          groupAll[Math.min(groupAll.length - 1, Math.floor(i * stride))]
        );
      }
      for (const idx of picked) {
        guideIndices.push(idx);
      }
    }
  }

  return { renderIndices, guideIndices };
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >>> 1;
  return sorted.length % 2 === 1
    ? sorted[mid]
    : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * Single shared export contract consumed identically by:
 * 1. Direct Unreal Engine 5 Groom (`.ABC` Ogawa v1.5)
 * 2. Blender 4.x -> UE5 MetaHuman Bundle (`.JSON` + `.PY` -> `.ABC`)
 * 3. Live 3D Physical Export & Target `.GLB` Preview
 *
 * Guarantees:
 * - Zero lost visible render strands (`renderStrands` emits 100% of active filtered curves with `groom_guide = 0`,
 *   while `guides` emits separate simulation guide copies with `groom_guide = 1`).
 * - Bit-identical float32 UE5 Z-up centimeter coordinates (`+X Forward, +Y Right, +Z Up`), `FLOAT2` `groom_root_uv`,
 *   physical `groom_width` (`cm`, no `12.5x` ribbon inflation), and authored per-vertex linear RGB `groom_color`
 *   across both Direct `.ABC` and Blender Bundle `.ABC`, while keeping the Blender Hair Curves object upright (`+Z` Up, meters).
 */
export function buildUnifiedGroomExportPayload(
  cloud: TracedStrandCloud,
  options: UnifiedGroomExportOptions = {}
): UnifiedGroomExportPayload {
  const allowedSet = resolveExportAllowedGroupIds(options.allowedGroups);
  const exportedGroupIds = resolveExportGroupIdList(options.allowedGroups);
  const cleanTransform = sanitizeGroomExportTransform(options.exportTransform);
  const facialStrandWidth = options.facialStrandWidth ?? 0.0042;
  const physicalFiberDiameterMm = Number.isFinite(
    options.physicalFiberDiameterMm
  )
    ? Math.max(
        MIN_PHYSICAL_GROOM_WIDTH_CM * 10,
        Math.min(0.6, options.physicalFiberDiameterMm as number)
      )
    : DEFAULT_PHYSICAL_FIBER_DIAMETER_MM;
  const basePhysicalDiameterCm = physicalFiberDiameterMm * 0.1;
  const facialCaliberScale = Math.max(
    0.35,
    Math.min(3.0, facialStrandWidth / 0.0042)
  );
  const tipTaperPower = options.tipTaperPower ?? 0.68;

  const { renderIndices, guideIndices } = selectUnifiedRenderAndGuideIndices(
    cloud,
    allowedSet
  );
  if (renderIndices.length === 0) {
    throw new Error(
      'No active hair strands match the selected export group filter.'
    );
  }

  const targetHead = options.targetHead ?? null;
  const referenceAnchors = options.referenceAnchors ?? null;
  const targetImportFrame: TargetImportFrame =
    options.targetImportFrame ?? DEFAULT_TARGET_IMPORT_FRAME;
  const fittedTarget = targetHead
    ? referenceAnchors
      ? transferAnchoredStrandsToTargetHead(cloud, referenceAnchors, targetHead, {
          exportTransform: cleanTransform,
          targetImportFrame,
        })
      : fitStrandCloudToTargetHead(cloud, options.volume, targetHead, {
          exportTransform: cleanTransform,
          maxSnapDistanceCm: options.maxTargetSnapDistanceCm,
          targetImportFrame,
        })
    : null;

  const xf = createCoordinateTransformer(
    'ue5MetaHumanCentimeters',
    options.volume,
    cleanTransform,
    {
      sourceMeshFrame: fittedTarget ? null : options.sourceMeshFrame,
      importFrame: targetImportFrame,
    }
  );

  // Intrinsic biological fiber caliber in cm (explicitly controlled by physicalFiberDiameterMm & user exportTransform.scale, decoupled from stylized V-Lock card width)
  const cmToPreview = fittedTarget
    ? fittedTarget.cmToNative
    : 1 / Math.max(1e-4, xf.baseCmPerNormalizedUnit);

  const P = cloud.pointsPerStrand;
  const taperLut = new Float32Array(P);
  for (let p = 0; p < P; p++) {
    const t = P > 1 ? p / (P - 1) : 0;
    taperLut[p] = Math.max(0.1, Math.pow(1 - t, tipTaperPower));
  }

  const buildCurveSet = (
    indices: number[],
    isGuideSet: boolean,
    startCurveId: number
  ): UnifiedGroomCurveSet => {
    const nCurves = indices.length;
    const nVerts = nCurves * P;

    const sourceStrandIndices = new Int32Array(nCurves);
    const cv = new Int32Array(nCurves);
    const groups = new Int32Array(nCurves);
    const ids = new Int32Array(nCurves);
    const guideFlags = new Int32Array(nCurves);
    const uv = new Float32Array(nCurves * 2);
    const rootWidthCm = new Float32Array(nCurves);

    const ue5PositionsCm = new Float32Array(nVerts * 3);
    const blenderPositionsM = new Float32Array(nVerts * 3);
    const previewPositions = new Float32Array(nVerts * 3);
    const widthCm = new Float32Array(nVerts);
    const previewWidth = new Float32Array(nVerts);
    const rgb = new Float32Array(nVerts * 3);

    const guideFlagVal = isGuideSet ? 1 : 0;

    for (let c = 0; c < nCurves; c++) {
      const s = indices[c];
      const gid = Math.min(4, Math.max(0, cloud.strandGroupIds[s] ?? 0));
      const strandWidthMult = cloud.strandWidthScales?.[s] ?? 1.0;

      sourceStrandIndices[c] = s;
      cv[c] = P;
      groups[c] = gid;
      ids[c] = startCurveId + c;
      guideFlags[c] = guideFlagVal;

      const sBase = s * P * 3;
      if (fittedTarget) {
        uv[c * 2] = fittedTarget.rootUVs[s * 2];
        uv[c * 2 + 1] = fittedTarget.rootUVs[s * 2 + 1];
      } else {
        const [ru, rv] = xf.computeSphericalRootUV(
          cloud.positions[sBase],
          cloud.positions[sBase + 1],
          cloud.positions[sBase + 2]
        );
        uv[c * 2] = ru;
        uv[c * 2 + 1] = rv;
      }

      const domainCaliberScale = gid === 0 ? 1.0 : facialCaliberScale;
      const rWidthCm = Math.max(
        MIN_PHYSICAL_GROOM_WIDTH_CM,
        basePhysicalDiameterCm *
          domainCaliberScale *
          strandWidthMult *
          getGroomGroupWidthScale(gid) *
          cleanTransform.scale
      );
      rootWidthCm[c] = rWidthCm;

      const vtxBase = c * P;
      for (let p = 0; p < P; p++) {
        const srcIdx = sBase + p * 3;
        const dstVtx = vtxBase + p;
        const dst3 = dstVtx * 3;

        let ueX: number;
        let ueY: number;
        let ueZ: number;
        let prevX: number;
        let prevY: number;
        let prevZ: number;

        if (fittedTarget) {
          // Native glTF / Three.js Y-up coordinates (+X char-left, +Y up, +Z char-forward)
          // Viewport preview ALWAYS stays in untouched native Three.js GLB coordinates.
          const gx = fittedTarget.nativePositions[srcIdx];
          const gy = fittedTarget.nativePositions[srcIdx + 1];
          const gz = fittedTarget.nativePositions[srcIdx + 2];
          prevX = gx;
          prevY = gy;
          prevZ = gz;

          const toCm = fittedTarget.nativeToCm;
          if (targetImportFrame === 'ue5XForwardZNegXY') {
            // X-Forward / MetaHuman skeletal rig: glTF (x, y, z) -> UE5 (z, -x, y) * toCm
            ueX = gz * toCm;
            ueY = -gx * toCm;
            ueZ = gy * toCm;
          } else {
            // UE 5.8 Interchange GLB importer (default): glTF (x, y, z) -> UE5 (x, z, y) * toCm
            ueX = gx * toCm;
            ueY = gz * toCm;
            ueZ = gy * toCm;
          }
        } else {
          const rx = cloud.positions[srcIdx];
          const ry = cloud.positions[srcIdx + 1];
          const rz = cloud.positions[srcIdx + 2];
          [ueX, ueY, ueZ] = xf.transformPointToUE5Cm(rx, ry, rz);
          [prevX, prevY, prevZ] = xf.transformPointToThreePreview(rx, ry, rz);
        }

        // Store float32 canonical UE5 Z-up cm first, then derive upright Blender Z-up meters directly from float32
        // so Direct .ABC and Blender Bundle .ABC match to full float32 precision across every point.
        ue5PositionsCm[dst3] = ueX;
        ue5PositionsCm[dst3 + 1] = ueY;
        ue5PositionsCm[dst3 + 2] = ueZ;

        const f32UeX = ue5PositionsCm[dst3];
        const f32UeY = ue5PositionsCm[dst3 + 1];
        const f32UeZ = ue5PositionsCm[dst3 + 2];

        // Upright Blender 4.x Z-up meters (+X Right/Char-Left = -ueY*0.01, -Y Forward = -ueX*0.01, +Z Up = +ueZ*0.01)
        blenderPositionsM[dst3] = -f32UeY * 0.01;
        blenderPositionsM[dst3 + 1] = -f32UeX * 0.01;
        blenderPositionsM[dst3 + 2] = f32UeZ * 0.01;

        previewPositions[dst3] = prevX;
        previewPositions[dst3 + 1] = prevY;
        previewPositions[dst3 + 2] = prevZ;

        const pwCm = rWidthCm * taperLut[p];
        widthCm[dstVtx] = pwCm;
        previewWidth[dstVtx] = pwCm * cmToPreview;

        rgb[dst3] = Math.max(0, Math.min(1, cloud.colors[srcIdx]));
        rgb[dst3 + 1] = Math.max(0, Math.min(1, cloud.colors[srcIdx + 1]));
        rgb[dst3 + 2] = Math.max(0, Math.min(1, cloud.colors[srcIdx + 2]));
      }
    }

    return {
      curveCount: nCurves,
      pointsPerStrand: P,
      sourceStrandIndices,
      cv,
      groups,
      ids,
      guideFlags,
      uv,
      ue5PositionsCm,
      blenderPositionsM,
      previewPositions,
      rootWidthCm,
      widthCm,
      previewWidth,
      rgb,
    };
  };

  const guides = buildCurveSet(guideIndices, true, 0);
  const renderStrands = buildCurveSet(renderIndices, false, guideIndices.length);

  // Measure bounds and physical length/diameter metrics over all visible render strands in UE5 cm
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  let minRootDiamMm = Infinity;
  let maxRootDiamMm = -Infinity;
  const rootDiametersMm: number[] = [];
  const shortLengthsMm: number[] = [];
  const longLengthsCm: number[] = [];

  for (let c = 0; c < renderStrands.curveCount; c++) {
    const dMm = renderStrands.rootWidthCm[c] * 10;
    rootDiametersMm.push(dMm);
    if (dMm < minRootDiamMm) minRootDiamMm = dMm;
    if (dMm > maxRootDiamMm) maxRootDiamMm = dMm;

    const cBase = c * P * 3;
    let arcLenCm = 0;
    for (let p = 0; p < P; p++) {
      const idx = cBase + p * 3;
      const ux = renderStrands.ue5PositionsCm[idx];
      const uy = renderStrands.ue5PositionsCm[idx + 1];
      const uz = renderStrands.ue5PositionsCm[idx + 2];
      if (ux < minX) minX = ux;
      if (ux > maxX) maxX = ux;
      if (uy < minY) minY = uy;
      if (uy > maxY) maxY = uy;
      if (uz < minZ) minZ = uz;
      if (uz > maxZ) maxZ = uz;

      if (p > 0) {
        const prevIdx = idx - 3;
        arcLenCm += Math.hypot(
          ux - renderStrands.ue5PositionsCm[prevIdx],
          uy - renderStrands.ue5PositionsCm[prevIdx + 1],
          uz - renderStrands.ue5PositionsCm[prevIdx + 2]
        );
      }
    }

    if (arcLenCm < 2.0) {
      shortLengthsMm.push(arcLenCm * 10);
    } else {
      longLengthsCm.push(arcLenCm);
    }
  }

  if (!Number.isFinite(minX)) {
    minX = maxX = minY = maxY = minZ = maxZ = 0;
  }
  if (!Number.isFinite(minRootDiamMm)) {
    minRootDiamMm = maxRootDiamMm = 0;
  }
  const medianRootDiamMm = computeMedian(rootDiametersMm);

  const pivotZCm = fittedTarget
    ? Math.round(targetHead!.neckPivot[1] * fittedTarget.nativeToCm * 100) / 100
    : xf.unfittedFrame === 'sourceMesh'
      ? Math.round(xf.transformPointToUE5Cm(...xf.pivotThree)[2] * 100) / 100
      : Math.round(
          (DEFAULT_GROOM_NECK_ELEVATION_CM + cleanTransform.offsetZCm) * 100
        ) / 100;

  const boundsUE5Cm: GroomExportBoundsCm = {
    minX: Math.round(minX * 100) / 100,
    maxX: Math.round(maxX * 100) / 100,
    minY: Math.round(minY * 100) / 100,
    maxY: Math.round(maxY * 100) / 100,
    minZ: Math.round(minZ * 100) / 100,
    maxZ: Math.round(maxZ * 100) / 100,
    pivotZCm,
    curveCount: renderStrands.curveCount,
    guideCount: guides.curveCount,
  };

  const targetResiduals =
    fittedTarget && targetHead
      ? evaluateFullHeadRootResiduals(
          targetHead,
          renderStrands.previewPositions,
          P
        )
      : null;

  const totalExportedCurves = renderStrands.curveCount + guides.curveCount;
  const metrics: GroomPhysicalExportMetrics = {
    visibleRenderCount: renderStrands.curveCount,
    separateGuideCount: guides.curveCount,
    totalExportedCurves,
    pointsPerStrand: P,
    totalExportedPoints: totalExportedCurves * P,
    shortCoverageCount: shortLengthsMm.length,
    longStrandCount: longLengthsCm.length,
    shortMedianLengthMm: Math.round(computeMedian(shortLengthsMm) * 100) / 100,
    longMedianLengthCm: Math.round(computeMedian(longLengthsCm) * 100) / 100,
    physicalFiberDiameterMm: Math.round(physicalFiberDiameterMm * 1000) / 1000,
    minRootDiameterMm: Math.round(minRootDiamMm * 1000) / 1000,
    medianRootDiameterMm: Math.round(medianRootDiamMm * 1000) / 1000,
    maxRootDiameterMm: Math.round(maxRootDiamMm * 1000) / 1000,
    hasTargetHeadFit: Boolean(fittedTarget),
    transferMode: fittedTarget
      ? referenceAnchors
        ? 'lod0Barycentric'
        : 'heuristic'
      : 'unfitted',
    ...(referenceAnchors
      ? { referenceHeadName: referenceAnchors.referenceName }
      : {}),
    fittedTargetRoots: fittedTarget?.fittedScalpRootCount ?? 0,
    totalTargetScalpRoots: fittedTarget?.totalScalpRootCount ?? 0,
    targetResiduals: targetResiduals,
  };

  return {
    exportedGroupIds,
    exportTransform: cleanTransform,
    targetImportFrame,
    unfittedFrame: fittedTarget ? null : xf.unfittedFrame,
    pivotZCm,
    tipTaperPower,
    guides,
    renderStrands,
    boundsUE5Cm,
    metrics,
    fittedTarget,
  };
}

/**
 * Maps a point from `UnifiedGroomCurveSet` into the requested `GroomCoordinateSpace`
 * (`ue5MetaHumanCentimeters`, `blenderZUpMeters`, or `threeYUpNormalized`).
 */
export function readCurveSetPointForSpace(
  set: UnifiedGroomCurveSet,
  vertexIndex: number,
  coordinateSpace: GroomCoordinateSpace,
  forAlembicStream = false
): [number, number, number] {
  const i3 = vertexIndex * 3;
  if (coordinateSpace === 'ue5MetaHumanCentimeters') {
    return [
      set.ue5PositionsCm[i3],
      set.ue5PositionsCm[i3 + 1],
      set.ue5PositionsCm[i3 + 2],
    ];
  }
  if (coordinateSpace === 'blenderZUpMeters') {
    const bx = set.blenderPositionsM[i3];
    const by = set.blenderPositionsM[i3 + 1];
    const bz = set.blenderPositionsM[i3 + 2];
    // Blender's built-in C++ Alembic importer maps Y-up Alembic -> Z-up Blender via (x, -z, y)
    return forAlembicStream ? [bx, bz, -by] : [bx, by, bz];
  }
  return [
    set.previewPositions[i3],
    set.previewPositions[i3 + 1],
    set.previewPositions[i3 + 2],
  ];
}

/**
 * Builds true physical-caliber 3D triangular-prism hair geometry (`THREE.BufferGeometry`)
 * directly from `UnifiedGroomExportPayload.renderStrands` so **Physical Export Preview**
 * renders the exact exported fiber diameters (`~0.06–0.13 mm`, NOT `12.5x` stylized ribbons),
 * exact exported placement (including native Target `.GLB` fitting), and authored `groom_color`.
 */
export function buildPhysicalExportPreviewHairGeometry(
  payload: UnifiedGroomExportPayload
): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const set = payload.renderStrands;
  const nCurves = set.curveCount;
  const P = set.pointsPerStrand;
  if (nCurves === 0 || P < 2) return geo;

  const vertsPerCurve = P * 3;
  const trisPerCurve = (P - 1) * 6;
  const totalVerts = nCurves * vertsPerCurve;
  const totalIndices = nCurves * trisPerCurve * 3;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);
  const hairMeta = new Float32Array(totalVerts * 3);
  const hairTangent = new Float32Array(totalVerts * 3);
  const hairProxyNormal = new Float32Array(totalVerts * 3);
  const indices = new Uint32Array(totalIndices);

  const COS_120 = -0.5;
  const SIN_120 = 0.8660254;
  let iCursor = 0;

  for (let c = 0; c < nCurves; c++) {
    const strandRand = ((c * 73 + 19) % 997) / 997;
    const clumpRand = ((c * 31 + 7) % 509) / 509;
    let prevBx = 1;
    let prevBy = 0;
    let prevBz = 0;

    for (let p = 0; p < P; p++) {
      const srcVtx = c * P + p;
      const src3 = srcVtx * 3;
      const px = set.previewPositions[src3];
      const py = set.previewPositions[src3 + 1];
      const pz = set.previewPositions[src3 + 2];

      // Central-difference unit tangent along exported curve
      const pPrev = Math.max(0, p - 1);
      const pNext = Math.min(P - 1, p + 1);
      const iPrev = (c * P + pPrev) * 3;
      const iNext = (c * P + pNext) * 3;
      let tx = set.previewPositions[iNext] - set.previewPositions[iPrev];
      let ty = set.previewPositions[iNext + 1] - set.previewPositions[iPrev + 1];
      let tz = set.previewPositions[iNext + 2] - set.previewPositions[iPrev + 2];
      const tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;

      if (p === 0) {
        if (Math.abs(ty) < 0.92) {
          prevBx = tz;
          prevBy = 0;
          prevBz = -tx;
        } else {
          prevBx = 1;
          prevBy = 0;
          prevBz = 0;
        }
      } else {
        const dotBT = prevBx * tx + prevBy * ty + prevBz * tz;
        prevBx -= tx * dotBT;
        prevBy -= ty * dotBT;
        prevBz -= tz * dotBT;
      }
      const bLen = Math.hypot(prevBx, prevBy, prevBz) || 1;
      prevBx /= bLen;
      prevBy /= bLen;
      prevBz /= bLen;

      // Orthogonal normal axis N = T x B
      const nxAxis = ty * prevBz - tz * prevBy;
      const nyAxis = tz * prevBx - tx * prevBz;
      const nzAxis = tx * prevBy - ty * prevBx;

      // Exact physical fiber radius = 0.5 * exported physical diameter
      const radius = 0.5 * set.previewWidth[srcVtx];
      const vCoord = P > 1 ? p / (P - 1) : 0;
      const cr = set.rgb[src3];
      const cg = set.rgb[src3 + 1];
      const cb = set.rgb[src3 + 2];

      for (let k = 0; k < 3; k++) {
        const ca = k === 0 ? 1 : COS_120;
        const sa = k === 0 ? 0 : k === 1 ? SIN_120 : -SIN_120;
        const ox = prevBx * ca + nxAxis * sa;
        const oy = prevBy * ca + nyAxis * sa;
        const oz = prevBz * ca + nzAxis * sa;

        const dstV = c * vertsPerCurve + p * 3 + k;
        const dst3 = dstV * 3;
        const dst2 = dstV * 2;

        positions[dst3] = px + ox * radius;
        positions[dst3 + 1] = py + oy * radius;
        positions[dst3 + 2] = pz + oz * radius;

        normals[dst3] = ox;
        normals[dst3 + 1] = oy;
        normals[dst3 + 2] = oz;

        uvs[dst2] = k / 3;
        uvs[dst2 + 1] = vCoord;

        colors[dst3] = cr;
        colors[dst3 + 1] = cg;
        colors[dst3 + 2] = cb;

        hairMeta[dst3] = strandRand;
        hairMeta[dst3 + 1] = clumpRand;
        hairMeta[dst3 + 2] = 0.12 * (1 - vCoord);

        hairTangent[dst3] = tx;
        hairTangent[dst3 + 1] = ty;
        hairTangent[dst3 + 2] = tz;

        hairProxyNormal[dst3] = ox;
        hairProxyNormal[dst3 + 1] = oy;
        hairProxyNormal[dst3 + 2] = oz;
      }

      if (p < P - 1) {
        const r0 = c * vertsPerCurve + p * 3;
        const r1 = r0 + 3;
        for (let k = 0; k < 3; k++) {
          const kn = (k + 1) % 3;
          indices[iCursor++] = r0 + k;
          indices[iCursor++] = r1 + k;
          indices[iCursor++] = r0 + kn;

          indices[iCursor++] = r0 + kn;
          indices[iCursor++] = r1 + k;
          indices[iCursor++] = r1 + kn;
        }
      }
    }
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('hairMeta', new THREE.BufferAttribute(hairMeta, 3));
  geo.setAttribute('hairTangent', new THREE.BufferAttribute(hairTangent, 3));
  geo.setAttribute(
    'hairProxyNormal',
    new THREE.BufferAttribute(hairProxyNormal, 3)
  );
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Builds `THREE.LineSegments` geometry for the separate simulation guide copies (`groom_guide = 1`)
 * directly from `UnifiedGroomExportPayload.guides` in the exact active preview frame.
 */
export function buildPhysicalExportPreviewGuidesGeometry(
  payload: UnifiedGroomExportPayload
): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const set = payload.guides;
  const nGuides = set.curveCount;
  const P = set.pointsPerStrand;
  if (nGuides === 0 || P < 2) return geo;

  const segsPerGuide = P - 1;
  const totalVerts = nGuides * segsPerGuide * 2;
  const positions = new Float32Array(totalVerts * 3);
  const colors = new Float32Array(totalVerts * 3);

  let dst = 0;
  for (let g = 0; g < nGuides; g++) {
    const gBase = g * P * 3;
    for (let p = 0; p < segsPerGuide; p++) {
      const t0 = p / segsPerGuide;
      const t1 = (p + 1) / segsPerGuide;
      const i0 = gBase + p * 3;
      const i1 = gBase + (p + 1) * 3;

      positions[dst] = set.previewPositions[i0];
      positions[dst + 1] = set.previewPositions[i0 + 1];
      positions[dst + 2] = set.previewPositions[i0 + 2];
      colors[dst] = 0.16 + t0 * 0.82;
      colors[dst + 1] = 0.86 - t0 * 0.18;
      colors[dst + 2] = 0.96 - t0 * 0.74;
      dst += 3;

      positions[dst] = set.previewPositions[i1];
      positions[dst + 1] = set.previewPositions[i1 + 1];
      positions[dst + 2] = set.previewPositions[i1 + 2];
      colors[dst] = 0.16 + t1 * 0.82;
      colors[dst + 1] = 0.86 - t1 * 0.18;
      colors[dst + 2] = 0.96 - t1 * 0.74;
      dst += 3;
    }
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}
