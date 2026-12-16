import {
  type UnifiedGroomCurveSet,
  DEFAULT_TARGET_IMPORT_FRAME,
  buildUnifiedGroomExportPayload,
} from './groomExportContract';
import { getGroomGroupWidthScale } from './stages/5_geometryBuilder';
import type {
  TargetFitResidualReport,
  TargetHeadSurface,
} from './targetFitting';
import type {
  AnalyzedSurface,
  GroomCoordinateSpace,
  GroomExportFilter,
  GroomExportPresetId,
  GroomExportTransform,
  GroomGroupStrandCounts,
  ReferenceRootAnchorSet,
  ResolvedGenerationMethod,
  SegmentedHairVolume,
  SourceMeshFrame,
  TargetImportFrame,
  TracedStrandCloud,
  UnfittedExportFrame,
} from './types';

export const GROOM_GROUP_NAMES: Record<number, string> = {
  0: 'head_hair',
  1: 'mustache',
  2: 'beard',
  3: 'stubble',
  4: 'eyebrows',
};

export const ALL_GROOM_GROUP_IDS: readonly number[] = [0, 1, 2, 3, 4];

/** Baseline standing MetaHuman / UE5 head-neck pivot elevation above Z = 0 floor in centimeters (1.50 m = 150 cm) */
export const DEFAULT_GROOM_NECK_ELEVATION_CM = 150;

export function createDefaultGroomExportTransform(): GroomExportTransform {
  return {
    scale: 1,
    offsetXCm: 0,
    offsetYCm: 0,
    offsetZCm: 0,
  };
}

export function sanitizeGroomExportTransform(
  transform?: Partial<GroomExportTransform> | null
): GroomExportTransform {
  if (!transform) {
    return createDefaultGroomExportTransform();
  }
  const rawScale = Number(transform.scale);
  const scale = Number.isFinite(rawScale)
    ? Math.min(10, Math.max(0.05, rawScale))
    : 1;
  const clampOffset = (v: unknown): number => {
    const n = Number(v);
    return Number.isFinite(n) ? Math.min(1000, Math.max(-1000, n)) : 0;
  };
  return {
    scale,
    offsetXCm: clampOffset(transform.offsetXCm),
    offsetYCm: clampOffset(transform.offsetYCm),
    offsetZCm: clampOffset(transform.offsetZCm),
  };
}

export function isIdentityGroomExportTransform(
  transform?: Partial<GroomExportTransform> | null
): boolean {
  if (!transform) return true;
  const clean = sanitizeGroomExportTransform(transform);
  return (
    Math.abs(clean.scale - 1) < 1e-6 &&
    Math.abs(clean.offsetXCm) < 1e-6 &&
    Math.abs(clean.offsetYCm) < 1e-6 &&
    Math.abs(clean.offsetZCm) < 1e-6
  );
}

export function deriveGroomExportPreset(
  flags: Omit<GroomExportFilter, 'preset'>
): GroomExportPresetId {
  if (
    flags.headHair &&
    !flags.mustache &&
    !flags.beard &&
    !flags.stubble &&
    !flags.eyebrows &&
    !flags.includeMannequin
  ) {
    return 'scalpOnly';
  }
  if (
    flags.headHair &&
    flags.mustache &&
    flags.beard &&
    flags.stubble &&
    flags.eyebrows &&
    !flags.includeMannequin
  ) {
    return 'allHair';
  }
  if (
    !flags.headHair &&
    flags.mustache &&
    flags.beard &&
    flags.stubble &&
    flags.eyebrows &&
    !flags.includeMannequin
  ) {
    return 'facialOnly';
  }
  return 'custom';
}

export function createGroomExportFilter(
  preset: 'allHair' | 'scalpOnly' | 'facialOnly' = 'allHair'
): GroomExportFilter {
  if (preset === 'scalpOnly') {
    return {
      preset: 'scalpOnly',
      headHair: true,
      mustache: false,
      beard: false,
      stubble: false,
      eyebrows: false,
      includeMannequin: false,
    };
  }
  if (preset === 'facialOnly') {
    return {
      preset: 'facialOnly',
      headHair: false,
      mustache: true,
      beard: true,
      stubble: true,
      eyebrows: true,
      includeMannequin: false,
    };
  }
  return {
    preset: 'allHair',
    headHair: true,
    mustache: true,
    beard: true,
    stubble: true,
    eyebrows: true,
    includeMannequin: false,
  };
}

/**
 * Resolves an optional `GroomExportFilter` or explicit `groom_group_id` array into a `Set<number>`
 * (`null` means no group restriction, allowing all `0..4`).
 */
export function resolveExportAllowedGroupIds(
  filter?: GroomExportFilter | readonly number[] | null
): Set<number> | null {
  if (!filter) return null;
  if (Array.isArray(filter)) {
    const clean = new Set<number>();
    for (let i = 0; i < filter.length; i++) {
      const id = filter[i];
      if (Number.isInteger(id) && id >= 0 && id <= 4) {
        clean.add(id);
      }
    }
    return clean;
  }
  const f = filter as GroomExportFilter;
  if (f.preset === 'scalpOnly') {
    return new Set<number>([0]);
  }
  const allowed = new Set<number>();
  if (f.headHair) allowed.add(0);
  if (f.mustache) allowed.add(1);
  if (f.beard) allowed.add(2);
  if (f.stubble) allowed.add(3);
  if (f.eyebrows) allowed.add(4);
  return allowed;
}

export function resolveExportGroupIdList(
  filter?: GroomExportFilter | readonly number[] | null
): number[] {
  const set = resolveExportAllowedGroupIds(filter);
  if (!set) return [...ALL_GROOM_GROUP_IDS];
  return Array.from(set).sort((a, b) => a - b);
}

export function countFilteredExportStrands(
  counts: GroomGroupStrandCounts,
  filter: GroomExportFilter
): number {
  if (filter.preset === 'scalpOnly') {
    return counts.headHair;
  }
  let sum = 0;
  if (filter.headHair) sum += counts.headHair;
  if (filter.mustache) sum += counts.mustache;
  if (filter.beard) sum += counts.beard;
  if (filter.stubble) sum += counts.stubble;
  if (filter.eyebrows) sum += counts.eyebrows;
  return sum;
}

export interface SerializedStrandEntry {
  /** Unreal Engine / MetaHuman groom_group_id: 0=head_hair, 1=mustache, 2=beard, 3=stubble, 4=eyebrows */
  groom_group_id: number;
  /** Unreal Engine / MetaHuman groom_guide: 1 = separate simulation guide copy, 0 = visible render strand */
  groom_guide: number;
  /** Physical root fiber width in `coordinateSpace` units */
  groom_width: number;
  /** Physical root fiber diameter in canonical UE5 centimeters (`cm`) */
  groom_width_cm?: number;
  /** Taper exponent along strand (`0..1`) matching Direct `.ABC` */
  tipTaperPower?: number;
  clumpId: number;
  /** 2D `FLOAT2` `[u, v]` root UV (interpolated from Target `.GLB` scalp triangles when fitted, else spherical head UV) */
  groom_root_uv: [number, number];
  /** Inferred inner growth origin [rx, ry, rz] */
  rootOrigin: [number, number, number];
  rootColorLinear: [number, number, number];
  /** Authored per-point linear RGB `[r0, g0, b0, r1, g1, b1, ...]` along the curve */
  colorsLinear?: number[];
  /** Root sculpted proxy normal [nx, ny, nz] for stylized lighting transfer */
  rootProxyNormal: [number, number, number];
  /** Flat `[x0, y0, z0, x1, y1, z1, ...]` control points in `coordinateSpace` */
  points: number[];
}

export interface SerializedHairCurveDocument {
  format: 'mesh2hair.curves.v3';
  generator: 'mesh2hair';
  createdAt: string;
  sourceName: string;
  coordinateSpace: GroomCoordinateSpace;
  unitScaleToMeters: number;
  generationMethod: ResolvedGenerationMethod;
  /** Explicit list of exported groom_group_id groups (e.g. [0] for Scalp Only, [0,1,2,3,4] for All Hair) */
  exportedGroupIds: number[];
  /** Shared UE5 Z-Up export transform baked into exported curve & guide positions */
  exportTransform: {
    scale: number;
    offsetCm: [number, number, number];
    pivotZCm: number;
    axes: 'UE5_Z_UP_CM (+X Forward, +Y Right, +Z Up)';
    targetHeadName?: string;
    referenceHeadName?: string;
    referenceTopologyHash?: string;
    transferMode?: 'lod0Barycentric' | 'heuristic' | 'unfitted';
    targetImportFrame?: TargetImportFrame;
    targetResiduals?: TargetFitResidualReport;
    /**
     * Unfitted exports only: placement applied to the curves. `'sourceMesh'` keeps the uploaded `.GLB` units
     * (glTF meters), axes (`sourceImportFrame`) and origin; `'metaHumanApprox'` uses the heuristic calibration below.
     */
    unfittedFrame?: UnfittedExportFrame;
    /** Unfitted exports only: axis convention used to map the source glTF Y-up frame (`unfittedFrame = 'sourceMesh'`) */
    sourceImportFrame?: TargetImportFrame;
    /**
     * Unfitted exports only: centimeters per normalized Three.js unit (before `scale`). With `pivotNormalized`
     * and `normalization`, this inverts the placement exactly back to source `.GLB` coordinates.
     */
    baseCmPerNormalizedUnit?: number;
    /** Unfitted exports only: pivot of `scale` in normalized Three.js space */
    pivotNormalized?: [number, number, number];
    /**
     * Unfitted exports only: where `pivotNormalized` lands in UE5 cm after the export transform (full precision).
     * `metaHumanApprox` inverse: `n = pivotNormalized + R((p - pivotUE5Cm) / (baseCmPerNormalizedUnit * scale))` with
     * `R(x, y, z) = (-y, z, x)`, then `source = n / normalization.scale - normalization.offset`.
     */
    pivotUE5Cm?: [number, number, number];
  };
  semantics?: {
    resolvedArchetype: string;
    resolvedHairstyle: string;
    resolvedFacialHair: string;
    macroLockCount: number;
  };
  groomGroups: { id: number; name: string; count: number; guideCount: number }[];
  /** Active visible render strand count (`groom_guide = 0`) matching `allowedGroups` */
  strandCount: number;
  /** Visible render strand count (`groom_guide = 0`) */
  renderStrandCount: number;
  /** Separate simulation guide copy count (`groom_guide = 1`) */
  guideStrandCount: number;
  /** Total serialized curves (`renderStrandCount + guideStrandCount`) */
  exportedStrandCount: number;
  pointsPerStrand: number;
  tipTaperPower: number;
  normalization?: {
    scale: number;
    offset: [number, number, number];
  };
  strands: SerializedStrandEntry[];
}

function round5(n: number): number {
  return Math.round(n * 100000) / 100000;
}

function round6(n: number): number {
  return Math.round(n * 1000000) / 1000000;
}

function exactF32Number(n: number): number {
  const f = Math.fround(n);
  return Number.isFinite(f) ? Number(f.toPrecision(9)) : 0;
}

/**
 * Computes strand counts per 5 UE5/MetaHuman semantic groom groups + simulation guides.
 */
export function countStrandsByGroomGroup(
  cloud: TracedStrandCloud
): GroomGroupStrandCounts {
  const counts: GroomGroupStrandCounts = {
    headHair: 0,
    mustache: 0,
    beard: 0,
    stubble: 0,
    eyebrows: 0,
    guides: 0,
  };
  const activeMask = cloud.strandActive;
  for (let s = 0; s < cloud.strandCount; s++) {
    if (activeMask && activeMask[s] === 0) continue;
    const gid = cloud.strandGroupIds[s] ?? 0;
    if (gid === 1) counts.mustache++;
    else if (gid === 2) counts.beard++;
    else if (gid === 3) counts.stubble++;
    else if (gid === 4) counts.eyebrows++;
    else counts.headHair++;

    if (cloud.strandGuideFlags[s]) counts.guides++;
  }
  return counts;
}

export interface GroomCoordinateTransformer {
  transformPoint: (x: number, y: number, z: number) => [number, number, number];
  /** Transforms normalized Three.js bust coordinates directly into canonical UE5 Z-Up centimeters (+X Fwd, +Y Right, +Z Up) */
  transformPointToUE5Cm: (
    x: number,
    y: number,
    z: number
  ) => [number, number, number];
  /** Transforms normalized Three.js bust coordinates into transformed Three.js Y-Up preview space matching `exportTransform` */
  transformPointToThreePreview: (
    x: number,
    y: number,
    z: number
  ) => [number, number, number];
  transformVector: (
    vx: number,
    vy: number,
    vz: number
  ) => [number, number, number];
  lengthScale: number;
  unitScaleToMeters: number;
  /** Baseline centimeters per 1.0 normalized Three.js portrait unit (before `exportTransform.scale`) */
  baseCmPerNormalizedUnit: number;
  /** Anatomical head/neck pivot in normalized Three.js space (export `scale` pivot; UE5 `(0, 0, 150 cm)` in `metaHumanApprox`) */
  pivotThree: [number, number, number];
  exportTransform: GroomExportTransform;
  /** Placement actually applied: heuristic MetaHuman calibration, or exact inverse of the source `.GLB` normalization */
  unfittedFrame: UnfittedExportFrame;
  /** Import axis convention applied when `unfittedFrame === 'sourceMesh'` */
  sourceImportFrame?: TargetImportFrame;
  computeSphericalRootUV: (x: number, y: number, z: number) => [number, number];
}

/** Any value other than `'sourceMesh'` (including missing values from older projects) maps to `'metaHumanApprox'`. */
export function sanitizeUnfittedExportFrame(frame: unknown): UnfittedExportFrame {
  return frame === 'sourceMesh' ? 'sourceMesh' : 'metaHumanApprox';
}

/** Returns a clean copy of `frame`, or `null` if its scale or offset is not usable for an exact inverse. */
export function sanitizeSourceMeshFrame(
  frame?: SourceMeshFrame | null
): SourceMeshFrame | null {
  if (!frame) return null;
  const s = Number(frame.normalizationScale);
  const o = frame.normalizationOffset;
  if (!Number.isFinite(s) || s <= 0 || !Array.isArray(o) || o.length !== 3) {
    return null;
  }
  const ox = Number(o[0]);
  const oy = Number(o[1]);
  const oz = Number(o[2]);
  if (!Number.isFinite(ox) || !Number.isFinite(oy) || !Number.isFinite(oz)) {
    return null;
  }
  return { normalizationScale: s, normalizationOffset: [ox, oy, oz] };
}

export interface CoordinateTransformerOptions {
  /** When set, unfitted placement inverts the source `.GLB` normalization instead of the MetaHuman heuristic */
  sourceMeshFrame?: SourceMeshFrame | null;
  /** Axis convention mapping source glTF Y-up `(x, y, z)` into UE5 Z-up (`sourceMeshFrame` only) */
  importFrame?: TargetImportFrame;
}

/**
 * Calibrates normalized bust coordinates into real-world human head dimensions
 * (~7.4 cm forehead-hairline-to-nose-tip `faceUnit`, ~23.5 cm full head height, neck pivot at `Z = 150 cm`),
 * applies the shared **UE5 Export Transform** (`scale` around the neck pivot + `offsetXCm / offsetYCm / offsetZCm`
 * in canonical UE5 Z-Up `+X Forward, +Y Right, +Z Up` centimeters), and converts to the requested target
 * coordinate space (`blenderZUpMeters`, `ue5MetaHumanCentimeters`, or `threeYUpNormalized`).
 *
 * With `options.sourceMeshFrame`, the heuristic calibration is replaced by the exact inverse of the source
 * `.GLB` normalization (`source = normalized / scale - offset`, glTF meters), mapped into UE5 centimeters with
 * `options.importFrame` (the same convention used for fitted Target `.GLB` exports).
 */
export function createCoordinateTransformer(
  coordinateSpace: GroomCoordinateSpace,
  volume?: SegmentedHairVolume | null,
  rawExportTransform?: Partial<GroomExportTransform> | null,
  options: CoordinateTransformerOptions = {}
): GroomCoordinateTransformer {
  const sourceFrame = sanitizeSourceMeshFrame(options.sourceMeshFrame);
  if (sourceFrame) {
    return createSourceMeshCoordinateTransformer(
      coordinateSpace,
      volume,
      rawExportTransform,
      sourceFrame,
      options.importFrame ?? DEFAULT_TARGET_IMPORT_FRAME
    );
  }

  const exportTransform = sanitizeGroomExportTransform(rawExportTransform);
  const { scale, offsetXCm, offsetYCm, offsetZCm } = exportTransform;
  const isIdentity = isIdentityGroomExportTransform(exportTransform);

  const faceUnit = volume ? Math.max(0.16, volume.semantics.faceUnit) : 0.42;
  const metersPerNormalizedUnit = 0.074 / faceUnit;
  const baseCmPerNormalizedUnit = metersPerNormalizedUnit * 100;

  const [pivotX, pivotY, pivotZ] = resolveAnatomicalNeckPivot(volume);
  const computeSphericalRootUV = createSphericalRootUVSampler(volume);

  // Canonical UE5 Z-Up centimeters (+X Forward/Nose, +Y Character Right, +Z Up from Z = 150 cm neck pivot)
  const transformPointToUE5Cm = (
    x: number,
    y: number,
    z: number
  ): [number, number, number] => {
    const localFwdCm = (z - pivotZ) * baseCmPerNormalizedUnit;
    const localRightCm = -(x - pivotX) * baseCmPerNormalizedUnit;
    const localUpCm = (y - pivotY) * baseCmPerNormalizedUnit;
    return [
      localFwdCm * scale + offsetXCm,
      localRightCm * scale + offsetYCm,
      DEFAULT_GROOM_NECK_ELEVATION_CM + localUpCm * scale + offsetZCm,
    ];
  };

  const transformPointToThreePreview = (
    x: number,
    y: number,
    z: number
  ): [number, number, number] => {
    if (isIdentity) {
      return [x, y, z];
    }
    const invCm = 1 / baseCmPerNormalizedUnit;
    return [
      pivotX + (x - pivotX) * scale - offsetYCm * invCm,
      pivotY + (y - pivotY) * scale + offsetZCm * invCm,
      pivotZ + (z - pivotZ) * scale + offsetXCm * invCm,
    ];
  };

  if (coordinateSpace === 'threeYUpNormalized') {
    return {
      transformPoint: (x, y, z) => {
        if (isIdentity) {
          return [round5(x), round5(y), round5(z)];
        }
        const [tx, ty, tz] = transformPointToThreePreview(x, y, z);
        return [round5(tx), round5(ty), round5(tz)];
      },
      transformPointToUE5Cm,
      transformPointToThreePreview,
      transformVector: (vx, vy, vz) => [round5(vx), round5(vy), round5(vz)],
      lengthScale: scale,
      unitScaleToMeters: metersPerNormalizedUnit,
      baseCmPerNormalizedUnit,
      pivotThree: [pivotX, pivotY, pivotZ],
      exportTransform,
      unfittedFrame: 'metaHumanApprox',
      computeSphericalRootUV,
    };
  }

  const isUeCm = coordinateSpace === 'ue5MetaHumanCentimeters';
  const baseMult = isUeCm ? baseCmPerNormalizedUnit : metersPerNormalizedUnit;
  const mult = baseMult * scale;
  const unitFromCm = isUeCm ? 1 : 0.01;

  if (isUeCm) {
    // Canonical UE5 Z-Up centimeters (+X Forward, +Y Right, +Z Up)
    return {
      transformPoint: (x, y, z) => {
        const [ux, uy, uz] = transformPointToUE5Cm(x, y, z);
        return [round5(ux), round5(uy), round5(uz)];
      },
      transformPointToUE5Cm,
      transformPointToThreePreview,
      transformVector: (vx, vy, vz) => [
        round5(vz),
        round5(-vx),
        round5(vy),
      ],
      lengthScale: mult,
      unitScaleToMeters: 0.01,
      baseCmPerNormalizedUnit,
      pivotThree: [pivotX, pivotY, pivotZ],
      exportTransform,
      unfittedFrame: 'metaHumanApprox',
      computeSphericalRootUV,
    };
  }

  const baseZOffset = DEFAULT_GROOM_NECK_ELEVATION_CM * unitFromCm;
  // Upright Blender 4.x Z-Up meters (+X viewer-right/char-left = -ueY*0.01, -Y forward/nose = -ueX*0.01, +Z up = +ueZ*0.01)
  const dxOffset = -offsetYCm * unitFromCm;
  const dyOffset = -offsetXCm * unitFromCm;
  const dzOffset = baseZOffset + offsetZCm * unitFromCm;

  return {
    transformPoint: (x, y, z) => [
      round5((x - pivotX) * mult + dxOffset),
      round5(-(z - pivotZ) * mult + dyOffset),
      round5((y - pivotY) * mult + dzOffset),
    ],
    transformPointToUE5Cm,
    transformPointToThreePreview,
    transformVector: (vx, vy, vz) => [
      round5(vx),
      round5(-vz),
      round5(vy),
    ],
    lengthScale: mult,
    unitScaleToMeters: 1.0,
    baseCmPerNormalizedUnit,
    pivotThree: [pivotX, pivotY, pivotZ],
    exportTransform,
    unfittedFrame: 'metaHumanApprox',
    computeSphericalRootUV,
  };
}

/** Anatomical head/neck pivot in normalized Three.js space (pivot of the shared export `scale`). */
function resolveAnatomicalNeckPivot(
  volume?: SegmentedHairVolume | null
): [number, number, number] {
  if (!volume) return [0, 0.25, 0];
  const sem = volume.semantics;
  return [sem.noseTip[0], sem.chinY - sem.faceUnit * 0.28, sem.craniumCenter[2]];
}

function createSphericalRootUVSampler(
  volume?: SegmentedHairVolume | null
): (x: number, y: number, z: number) => [number, number] {
  const cranCx = volume ? volume.semantics.craniumCenter[0] : 0;
  const cranCy = volume ? volume.semantics.craniumCenter[1] : 1.05;
  const cranCz = volume ? volume.semantics.craniumCenter[2] : 0;
  return (x, y, z) => {
    const dx = x - cranCx;
    const dy = y - cranCy;
    const dz = z - cranCz;
    const r = Math.hypot(dx, dy, dz) || 1;
    const u = 0.5 + Math.atan2(dx, dz) / (Math.PI * 2);
    const v = 0.5 + Math.asin(Math.max(-1, Math.min(1, dy / r))) / Math.PI;
    return [round5(u), round5(v)];
  };
}

/** glTF native units are meters (glTF 2.0 spec), so 1 source unit = 100 UE5 cm. */
const SOURCE_GLTF_UNIT_TO_CM = 100;

/**
 * Unfitted placement in the source `.GLB` frame: inverts the import normalization exactly
 * (`source = normalized / normalizationScale - normalizationOffset`, glTF meters, original origin), then maps
 * glTF Y-up into UE5 Z-up cm with `importFrame`, exactly like fitted Target `.GLB` native coordinates:
 * - `ue5InterchangeXZY`: `(x, y, z) -> (x, z, y) * 100`
 * - `ue5XForwardZNegXY`: `(x, y, z) -> (z, -x, y) * 100`
 * The shared export `scale` acts around the anatomical neck pivot and the `offset*Cm` are added in UE5 cm,
 * so the identity transform reproduces the source mesh coordinates. Preview points stay in normalized
 * Three.js space (the viewport frame) and are the exact normalization of the exported points.
 */
function createSourceMeshCoordinateTransformer(
  coordinateSpace: GroomCoordinateSpace,
  volume: SegmentedHairVolume | null | undefined,
  rawExportTransform: Partial<GroomExportTransform> | null | undefined,
  sourceFrame: SourceMeshFrame,
  importFrame: TargetImportFrame
): GroomCoordinateTransformer {
  const exportTransform = sanitizeGroomExportTransform(rawExportTransform);
  const { scale, offsetXCm, offsetYCm, offsetZCm } = exportTransform;
  const isIdentity = isIdentityGroomExportTransform(exportTransform);

  const normScale = sourceFrame.normalizationScale;
  const [normOffX, normOffY, normOffZ] = sourceFrame.normalizationOffset;
  const baseCmPerNormalizedUnit = SOURCE_GLTF_UNIT_TO_CM / normScale;
  const [pivotX, pivotY, pivotZ] = resolveAnatomicalNeckPivot(volume);
  const computeSphericalRootUV = createSphericalRootUVSampler(volume);
  const isXForward = importFrame === 'ue5XForwardZNegXY';

  // glTF Y-up vector -> UE5 Z-up vector (same units)
  const gltfToUE5 = (
    gx: number,
    gy: number,
    gz: number
  ): [number, number, number] =>
    isXForward ? [gz, -gx, gy] : [gx, gz, gy];

  // UE5 offset (cm) expressed as a normalized Three.js delta (inverse of `gltfToUE5`, then normalized)
  const cmToNormalized = normScale / SOURCE_GLTF_UNIT_TO_CM;
  const offsetNormX =
    (isXForward ? -offsetYCm : offsetXCm) * cmToNormalized;
  const offsetNormY = offsetZCm * cmToNormalized;
  const offsetNormZ =
    (isXForward ? offsetXCm : offsetYCm) * cmToNormalized;

  const transformPointToUE5Cm = (
    x: number,
    y: number,
    z: number
  ): [number, number, number] => {
    // Export scale around the neck pivot (normalized space), then exact inverse normalization
    const sx = (pivotX + (x - pivotX) * scale) / normScale - normOffX;
    const sy = (pivotY + (y - pivotY) * scale) / normScale - normOffY;
    const sz = (pivotZ + (z - pivotZ) * scale) / normScale - normOffZ;
    const [ux, uy, uz] = gltfToUE5(sx, sy, sz);
    return [
      ux * SOURCE_GLTF_UNIT_TO_CM + offsetXCm,
      uy * SOURCE_GLTF_UNIT_TO_CM + offsetYCm,
      uz * SOURCE_GLTF_UNIT_TO_CM + offsetZCm,
    ];
  };

  const transformPointToThreePreview = (
    x: number,
    y: number,
    z: number
  ): [number, number, number] => {
    if (isIdentity) {
      return [x, y, z];
    }
    return [
      pivotX + (x - pivotX) * scale + offsetNormX,
      pivotY + (y - pivotY) * scale + offsetNormY,
      pivotZ + (z - pivotZ) * scale + offsetNormZ,
    ];
  };

  const shared = {
    transformPointToUE5Cm,
    transformPointToThreePreview,
    baseCmPerNormalizedUnit,
    pivotThree: [pivotX, pivotY, pivotZ] as [number, number, number],
    exportTransform,
    unfittedFrame: 'sourceMesh' as const,
    sourceImportFrame: importFrame,
    computeSphericalRootUV,
  };

  if (coordinateSpace === 'threeYUpNormalized') {
    return {
      ...shared,
      transformPoint: (x, y, z) => {
        const [tx, ty, tz] = transformPointToThreePreview(x, y, z);
        return [round5(tx), round5(ty), round5(tz)];
      },
      transformVector: (vx, vy, vz) => [round5(vx), round5(vy), round5(vz)],
      lengthScale: scale,
      unitScaleToMeters: 1 / normScale,
    };
  }

  if (coordinateSpace === 'ue5MetaHumanCentimeters') {
    return {
      ...shared,
      transformPoint: (x, y, z) => {
        const [ux, uy, uz] = transformPointToUE5Cm(x, y, z);
        return [round5(ux), round5(uy), round5(uz)];
      },
      transformVector: (vx, vy, vz) => {
        const [ux, uy, uz] = gltfToUE5(vx, vy, vz);
        return [round5(ux), round5(uy), round5(uz)];
      },
      lengthScale: baseCmPerNormalizedUnit * scale,
      unitScaleToMeters: 0.01,
    };
  }

  // Upright Blender Z-up meters derived from UE5 cm exactly as the unified export contract does:
  // (-ueY * 0.01, -ueX * 0.01, ueZ * 0.01)
  return {
    ...shared,
    transformPoint: (x, y, z) => {
      const [ux, uy, uz] = transformPointToUE5Cm(x, y, z);
      return [round5(-uy * 0.01), round5(-ux * 0.01), round5(uz * 0.01)];
    },
    transformVector: (vx, vy, vz) => {
      const [ux, uy, uz] = gltfToUE5(vx, vy, vz);
      return [round5(-uy), round5(-ux), round5(uz)];
    },
    lengthScale: baseCmPerNormalizedUnit * 0.01 * scale,
    unitScaleToMeters: 1.0,
  };
}

/**
 * Serializes a headless `TracedStrandCloud` into `mesh2hair.curves.v3` JSON
 * using the exact same `buildUnifiedGroomExportPayload` contract as Direct `.ABC`:
 * - Emits **all** visible active render curves (`groom_guide = 0`) PLUS **separate guide copies** (`groom_guide = 1`)
 *   so UE5 Groom Importer never hides visible strands.
 * - Preserves full float32 precision coordinates, physical `groom_width_cm`, `FLOAT2` `groom_root_uv`
 *   (including MetaHuman Target `.GLB` scalp UV fitting when `targetHead` is provided), and authored per-point `colorsLinear`.
 */
export function serializeStrandCloudToJSON(
  cloud: TracedStrandCloud,
  surface?: AnalyzedSurface | null,
  maxStrands = 100000,
  volume?: SegmentedHairVolume | null,
  coordinateSpace: GroomCoordinateSpace = 'blenderZUpMeters',
  baseStrandWidth = 0.0165,
  allowedGroups?: GroomExportFilter | readonly number[] | null,
  exportTransform?: Partial<GroomExportTransform> | null,
  options: {
    targetHead?: TargetHeadSurface | null;
    referenceAnchors?: ReferenceRootAnchorSet | null;
    targetImportFrame?: TargetImportFrame;
    /** Unfitted only (ignored with `targetHead`): export in the source `.GLB` frame (inverse normalization) */
    sourceMeshFrame?: SourceMeshFrame | null;
    facialStrandWidth?: number;
    physicalFiberDiameterMm?: number;
    tipTaperPower?: number;
  } = {}
): SerializedHairCurveDocument {
  const cleanTransform = sanitizeGroomExportTransform(exportTransform);
  const tipTaperPower = options.tipTaperPower ?? 0.68;
  const facialStrandWidth = options.facialStrandWidth ?? 0.0042;
  const sourceMeshFrame = options.targetHead
    ? null
    : (options.sourceMeshFrame ?? null);

  const unified = buildUnifiedGroomExportPayload(cloud, {
    volume,
    targetHead: options.targetHead,
    referenceAnchors: options.referenceAnchors,
    targetImportFrame: options.targetImportFrame,
    sourceMeshFrame,
    allowedGroups,
    exportTransform: cleanTransform,
    baseStrandWidth,
    facialStrandWidth,
    physicalFiberDiameterMm: options.physicalFiberDiameterMm,
    tipTaperPower,
  });

  const xf = createCoordinateTransformer(
    coordinateSpace,
    volume,
    cleanTransform,
    { sourceMeshFrame, importFrame: unified.targetImportFrame }
  );
  const ptsCount = cloud.pointsPerStrand;
  const strands: SerializedStrandEntry[] = [];
  const groupCounts = [0, 0, 0, 0, 0];
  const guideCounts = [0, 0, 0, 0, 0];

  const cmToOutWidth =
    coordinateSpace === 'ue5MetaHumanCentimeters'
      ? 1.0
      : coordinateSpace === 'blenderZUpMeters'
        ? 0.01
        : options.targetHead
          ? 1 / options.targetHead.unitToCm
          : 1 / Math.max(1e-4, xf.baseCmPerNormalizedUnit);

  const appendCurveSet = (set: UnifiedGroomCurveSet, maxCount: number) => {
    const stride =
      set.curveCount > maxCount ? Math.ceil(set.curveCount / maxCount) : 1;

    for (let c = 0; c < set.curveCount; c += stride) {
      const s = set.sourceStrandIndices[c];
      const srcBase = s * ptsCount * 3;
      const vtxBase = c * ptsCount;
      const groupId = set.groups[c];
      const isGuide = set.guideFlags[c];

      if (isGuide === 1) {
        guideCounts[groupId]++;
      } else {
        groupCounts[groupId]++;
      }

      const points = new Array<number>(ptsCount * 3);
      const colorsLinear = new Array<number>(ptsCount * 3);

      for (let p = 0; p < ptsCount; p++) {
        const p3 = (vtxBase + p) * 3;
        if (coordinateSpace === 'ue5MetaHumanCentimeters') {
          points[p * 3] = exactF32Number(set.ue5PositionsCm[p3]);
          points[p * 3 + 1] = exactF32Number(set.ue5PositionsCm[p3 + 1]);
          points[p * 3 + 2] = exactF32Number(set.ue5PositionsCm[p3 + 2]);
        } else if (coordinateSpace === 'blenderZUpMeters') {
          points[p * 3] = exactF32Number(set.blenderPositionsM[p3]);
          points[p * 3 + 1] = exactF32Number(set.blenderPositionsM[p3 + 1]);
          points[p * 3 + 2] = exactF32Number(set.blenderPositionsM[p3 + 2]);
        } else {
          points[p * 3] = exactF32Number(set.previewPositions[p3]);
          points[p * 3 + 1] = exactF32Number(set.previewPositions[p3 + 1]);
          points[p * 3 + 2] = exactF32Number(set.previewPositions[p3 + 2]);
        }

        colorsLinear[p * 3] = exactF32Number(set.rgb[p3]);
        colorsLinear[p * 3 + 1] = exactF32Number(set.rgb[p3 + 1]);
        colorsLinear[p * 3 + 2] = exactF32Number(set.rgb[p3 + 2]);
      }

      const rootU = exactF32Number(set.uv[c * 2]);
      const rootV = exactF32Number(set.uv[c * 2 + 1]);
      const [pnx, pny, pnz] = xf.transformVector(
        cloud.proxyNormals[srcBase],
        cloud.proxyNormals[srcBase + 1],
        cloud.proxyNormals[srcBase + 2]
      );

      const widthCm = exactF32Number(set.rootWidthCm[c]);
      const widthOut = exactF32Number(set.rootWidthCm[c] * cmToOutWidth);

      strands.push({
        groom_group_id: groupId,
        groom_guide: isGuide,
        groom_width: widthOut,
        groom_width_cm: widthCm,
        tipTaperPower,
        clumpId: round5(cloud.pointMeta[srcBase + 1]),
        groom_root_uv: [rootU, rootV],
        rootOrigin: [points[0], points[1], points[2]],
        rootColorLinear: [
          colorsLinear[0],
          colorsLinear[1],
          colorsLinear[2],
        ],
        colorsLinear,
        rootProxyNormal: [pnx, pny, pnz],
        points,
      });
    }
  };

  // Emit separate guide copies (`groom_guide = 1`) first, followed by 100% of visible render strands (`groom_guide = 0`)
  appendCurveSet(unified.guides, maxStrands);
  appendCurveSet(unified.renderStrands, maxStrands);

  const renderOutCount = groupCounts.reduce((a, b) => a + b, 0);
  const guideOutCount = guideCounts.reduce((a, b) => a + b, 0);

  return {
    format: 'mesh2hair.curves.v3',
    generator: 'mesh2hair',
    createdAt: new Date().toISOString(),
    sourceName: surface?.name ?? 'unknown',
    coordinateSpace,
    unitScaleToMeters:
      coordinateSpace === 'ue5MetaHumanCentimeters'
        ? 0.01
        : coordinateSpace === 'blenderZUpMeters'
          ? 1.0
          : options.targetHead
            ? options.targetHead.unitToMeters
            : xf.unitScaleToMeters,
    generationMethod: cloud.resolvedGenerationMethod,
    exportedGroupIds: unified.exportedGroupIds,
    exportTransform: {
      // Full precision: these are the values baked into the points, needed to invert the placement exactly
      scale: cleanTransform.scale,
      offsetCm: [
        cleanTransform.offsetXCm,
        cleanTransform.offsetYCm,
        cleanTransform.offsetZCm,
      ],
      pivotZCm: unified.pivotZCm,
      axes: 'UE5_Z_UP_CM (+X Forward, +Y Right, +Z Up)',
      ...(options.targetHead
        ? {
            targetHeadName: options.targetHead.name,
            ...(options.referenceAnchors
              ? {
                  referenceHeadName: options.referenceAnchors.referenceName,
                  referenceTopologyHash:
                    options.referenceAnchors.referenceTopologyHash,
                }
              : {}),
            ...(unified.metrics.transferMode
              ? { transferMode: unified.metrics.transferMode }
              : {}),
            targetImportFrame: unified.targetImportFrame,
            ...(unified.metrics.targetResiduals
              ? { targetResiduals: unified.metrics.targetResiduals }
              : {}),
          }
        : {
            unfittedFrame: xf.unfittedFrame,
            ...(xf.sourceImportFrame
              ? { sourceImportFrame: xf.sourceImportFrame }
              : {}),
            baseCmPerNormalizedUnit: xf.baseCmPerNormalizedUnit,
            pivotNormalized: [
              xf.pivotThree[0],
              xf.pivotThree[1],
              xf.pivotThree[2],
            ],
            pivotUE5Cm: xf.transformPointToUE5Cm(...xf.pivotThree),
          }),
    },
    semantics: volume
      ? {
          resolvedArchetype: volume.semantics.resolvedArchetype ?? 'auto',
          resolvedHairstyle: volume.semantics.resolvedHairstyle ?? 'shortMedium',
          resolvedFacialHair: volume.semantics.resolvedFacialHair ?? 'none',
          macroLockCount: volume.macroLocks?.locks?.length ?? 0,
        }
      : undefined,
    groomGroups: [0, 1, 2, 3, 4].map((id) => ({
      id,
      name: GROOM_GROUP_NAMES[id],
      count: groupCounts[id],
      guideCount: guideCounts[id],
    })),
    strandCount: renderOutCount,
    renderStrandCount: renderOutCount,
    guideStrandCount: guideOutCount,
    exportedStrandCount: strands.length,
    pointsPerStrand: ptsCount,
    tipTaperPower,
    normalization: surface
      ? {
          scale: surface.normalizationScale,
          offset: [
            surface.normalizationOffset[0],
            surface.normalizationOffset[1],
            surface.normalizationOffset[2],
          ],
        }
      : undefined,
    strands,
  };
}

/**
 * Serializes the 3D strand cloud into standard Wavefront `.OBJ` polyline curves (`v` + `l`),
 * separated into named objects (`o groom_head_hair_strands`, `o groom_head_hair_guides`, etc.),
 * using the unified render + separate-guides export contract.
 */
export function serializeStrandCloudToBlenderOBJ(
  cloud: TracedStrandCloud,
  volume?: SegmentedHairVolume | null,
  coordinateSpace: GroomCoordinateSpace = 'blenderZUpMeters',
  sourceName = 'model',
  allowedGroups?: GroomExportFilter | readonly number[] | null,
  exportTransform?: Partial<GroomExportTransform> | null,
  targetHead?: TargetHeadSurface | null,
  targetImportFrame?: TargetImportFrame,
  referenceAnchors?: ReferenceRootAnchorSet | null,
  sourceMeshFrame?: SourceMeshFrame | null
): string {
  const { pointsPerStrand } = cloud;
  const cleanTransform = sanitizeGroomExportTransform(exportTransform);
  const unified = buildUnifiedGroomExportPayload(cloud, {
    volume,
    targetHead,
    referenceAnchors,
    targetImportFrame,
    sourceMeshFrame: targetHead ? null : sourceMeshFrame,
    allowedGroups,
    exportTransform: cleanTransform,
  });

  const buckets = new Map<
    string,
    { set: UnifiedGroomCurveSet; curveIndices: number[] }
  >();

  const collectSet = (set: UnifiedGroomCurveSet, role: 'strands' | 'guides') => {
    for (let c = 0; c < set.curveCount; c++) {
      const gid = set.groups[c];
      const gName = GROOM_GROUP_NAMES[gid] ?? 'head_hair';
      const objName = `groom_${gName}_${role}`;
      let bucket = buckets.get(objName);
      if (!bucket) {
        bucket = { set, curveIndices: [] };
        buckets.set(objName, bucket);
      }
      bucket.curveIndices.push(c);
    }
  };

  collectSet(unified.renderStrands, 'strands');
  collectSet(unified.guides, 'guides');

  const lines: string[] = [
    '# Mesh2Hair — Standard Blender / DCC Polyline Hair Curves (.OBJ)',
    `# Source: ${sourceName} | Visible Strands: ${unified.renderStrands.curveCount} | Separate Guides: ${unified.guides.curveCount} | Points/Strand: ${pointsPerStrand}`,
    `# Coordinate Space: ${coordinateSpace} (Blender: File -> Import -> Wavefront .obj, Forward: -Y, Up: Z, then Object -> Convert -> Curve)`,
    `# UE5 Export Transform (Z-Up cm): scale=${round5(cleanTransform.scale)}, offsetCm=[${round5(cleanTransform.offsetXCm)}, ${round5(cleanTransform.offsetYCm)}, ${round5(cleanTransform.offsetZCm)}] (+X Fwd, +Y Right, +Z Up)`,
    `# Placement: ${
      targetHead
        ? `fitted to Target GLB ${targetHead.name} (frame=${unified.targetImportFrame})`
        : unified.unfittedFrame === 'sourceMesh'
          ? `source mesh coordinates (glTF meters, frame=${unified.targetImportFrame})`
          : 'approximate MetaHuman scale (unfitted heuristic)'
    }`,
    '',
  ];

  let globalVertOffset = 1;
  for (const [objName, { set, curveIndices }] of buckets) {
    if (curveIndices.length === 0) continue;
    lines.push(`o ${objName}`);
    lines.push(`g ${objName}`);

    const polyLines: string[] = [];
    for (let i = 0; i < curveIndices.length; i++) {
      const c = curveIndices[i];
      const vtxBase = c * pointsPerStrand;
      const vIndices = new Array<number>(pointsPerStrand);

      for (let p = 0; p < pointsPerStrand; p++) {
        const p3 = (vtxBase + p) * 3;
        let tx: number;
        let ty: number;
        let tz: number;
        if (coordinateSpace === 'ue5MetaHumanCentimeters') {
          tx = round5(set.ue5PositionsCm[p3]);
          ty = round5(set.ue5PositionsCm[p3 + 1]);
          tz = round5(set.ue5PositionsCm[p3 + 2]);
        } else if (coordinateSpace === 'blenderZUpMeters') {
          tx = round5(set.blenderPositionsM[p3]);
          ty = round5(set.blenderPositionsM[p3 + 1]);
          tz = round5(set.blenderPositionsM[p3 + 2]);
        } else {
          tx = round5(set.previewPositions[p3]);
          ty = round5(set.previewPositions[p3 + 1]);
          tz = round5(set.previewPositions[p3 + 2]);
        }
        lines.push(`v ${tx} ${ty} ${tz}`);
        vIndices[p] = globalVertOffset++;
      }
      polyLines.push(`l ${vIndices.join(' ')}`);
    }

    for (let i = 0; i < polyLines.length; i++) {
      lines.push(polyLines[i]);
    }
    lines.push('');
  }

  return lines.join('\n');
}

/**
 * Generates a self-documented Blender 3.6 / 4.x+ Python script (`import_<model>_to_metahuman.py`)
 * that loads `<baseName>-groom-curves.json` into native **Blender Hair Curves (`bpy.data.hair_curves`)**:
 * - Keeps the imported Blender Hair Curves object **upright (`+Z` Up, meters, identity transform)** in the Blender scene.
 * - Preserves 100% of visible render curves (`groom_guide = 0`) PLUS separate simulation guide copies (`groom_guide = 1`).
 * - Writes UE5 Groom schema attributes (`groom_group_id` INT, `groom_guide` INT, `groom_width` POINT FLOAT in UE5 cm,
 *   per-point authored `groom_color` POINT **FLOAT_VECTOR** (`float3` RGB for UE 5.8), and `groom_root_uv` CURVE **FLOAT2**).
 * - Pre-compensates Blender's built-in `copy_yup_from_zup` AND temporarily scales `points.radius` to centimeters (`pw_cm * 0.5`
 *   so standard Alembic `.geom/width` matches Direct `.ABC` in cm) during `bpy.ops.wm.alembic_export(global_scale=1.0)`
 *   inside a `try ... finally` block, then immediately restores upright Blender Z-up meter `position` and meter `radius`.
 */
export function buildBlenderMetaHumanPythonScript(
  jsonFilename: string,
  abcFilename: string,
  locale: 'en' | 'ru' = 'en',
  allowedGroups?: GroomExportFilter | readonly number[] | null,
  exportTransform?: Partial<GroomExportTransform> | null,
  unfittedFrame?: UnfittedExportFrame | null
): string {
  const isRu = locale === 'ru';
  const allowedGroupIds = resolveExportGroupIdList(allowedGroups);
  const allowedGroupNames = allowedGroupIds
    .map((id) => `${id}:${GROOM_GROUP_NAMES[id] ?? id}`)
    .join(', ');
  const cleanTransform = sanitizeGroomExportTransform(exportTransform);
  const isSourceFrame = unfittedFrame === 'sourceMesh';
  const xfPlacement = isSourceFrame
    ? 'source mesh coordinates (glTF meters, original origin), pivot = anatomical neck'
    : `pivot Z=${DEFAULT_GROOM_NECK_ELEVATION_CM} cm`;
  const xfAxes = isSourceFrame
    ? 'UE5 Z-up cm axes of the selected import frame'
    : 'UE5 +X Forward, +Y Right, +Z Up';
  const xfSummary = `Scale=${round5(cleanTransform.scale)}x (${xfPlacement}), Offset=[X=${round5(cleanTransform.offsetXCm)}, Y=${round5(cleanTransform.offsetYCm)}, Z=${round5(cleanTransform.offsetZCm)}] cm (${xfAxes})`;

  const headerDoc = isRu
    ? `Инструкция по запуску в Blender 3.6 / 4.x+:
1. Распакуйте оба файла из архива .zip (этот скрипт и "${jsonFilename}") в одну папку (или в Downloads).
   В JSON записаны ВСЕ видимые кривые (\`groom_guide = 0\`) И отдельные копии направляющих (\`groom_guide = 1\`),
   с общим контрактом осей, физических диаметров и трансформом UE5: ${xfSummary}.
2. ВАЖНО О ПРИВЯЗКЕ К МЕШУ:
   - Если перед запуском в сцене активен MESH-объект, скрипт выставляет ТОЛЬКО ссылки метаданных
     \`curve_data.surface\` и имя активного UV-слоя \`curve_data.surface_uv_map\`.
   - Скрипт НЕ пересчитывает и НЕ притягивает (no snap) 3D-позиции корней к мешу в Blender и НЕ перезаписывает
     \`groom_root_uv\` (\`FLOAT2\`): если в Mesh2Hair был загружен MetaHuman Target .GLB, корни и UV уже посажены на его скальп.
3. Откройте вкладку Scripting в Blender -> Open -> выберите этот .py файл -> Run Script (Alt+P).
4. Скрипт оставляет объект Blender Hair Curves вертикальным (+Z Up, метры), записывает атрибуты UE5 Groom
   (\`groom_group_id\` INT, \`groom_guide\` INT, \`groom_width\` POINT FLOAT в см, \`groom_color\` POINT FLOAT_VECTOR float3 RGB,
   \`groom_root_uv\` CURVE FLOAT2), на время записи .abc переводит \`radius\` в см и затем восстанавливает метры в сцене.`
    : `How to run in Blender 3.6 / 4.x+:
1. Extract both files from the .zip archive (this script and "${jsonFilename}") into the same folder (or Downloads).
   The JSON contains 100% of visible render curves (\`groom_guide = 0\`) PLUS separate guide copies (\`groom_guide = 1\`)
   under the unified UE5 Groom coordinate & physical width contract: ${xfSummary}.
2. IMPORTANT — SURFACE REFERENCE vs. ACTUAL ROOT BINDING:
   - If a MESH object is active before running, the script ONLY sets metadata references
     \`curve_data.surface\` and \`curve_data.surface_uv_map\` (the mesh's active UV layer name).
   - It does NOT snap or reproject 3D curve root positions onto that mesh in Blender or overwrite \`groom_root_uv\` (\`FLOAT2\`).
     When a MetaHuman Target .GLB was loaded in Mesh2Hair, roots and \`groom_root_uv\` are already fitted to its native scalp.
   - In Unreal Engine 5, skeletal deformation binding is created via \`GroomBindingAsset\` targeting your character \`SkeletalMesh\`.
3. Open Blender's Scripting workspace -> Open -> select this .py file -> press Run Script (Alt+P).
4. The script filters the selected export groups (${allowedGroupNames}), keeps the Blender Hair Curves object upright (+Z Up, meters),
   writes UE5 Groom attributes (\`groom_group_id\` INT, \`groom_guide\` INT, \`groom_width\` POINT FLOAT in cm,
   \`groom_color\` POINT FLOAT_VECTOR float3 RGB for UE 5.8, \`groom_root_uv\` CURVE FLOAT2), scales \`radius\` to cm only during
   Alembic write (restoring meter radius afterward), deselects scene meshes, and exports "${abcFilename}" aligned with Direct .ABC.`;

  const notFoundMsg = isRu
    ? `Не найден файл {JSON_FILENAME}. Распакуйте оба файла из .zip в одну папку или положите рядом с .blend / в Загрузки (Downloads).`
    : `File {JSON_FILENAME} not found. Extract both files from the .zip archive into the same folder, or place it next to the .blend file / in Downloads.`;
  const emptyMsg = isRu
    ? 'Mesh2Hair: нет прядей для выбранного фильтра групп экспорта.'
    : 'Mesh2Hair: no strands matched ALLOWED_GROOM_GROUPS.';
  const importedMsg = isRu
    ? 'Mesh2Hair: импортировано {render_count} render + {guide_count} отдельных guides (всего {len(strands)} кривых, группы {sorted(allowed_groups)}, {xf_info}) в вертикальный объект Blender Hair Curves.'
    : 'Mesh2Hair: imported {render_count} render + {guide_count} separate guides ({len(strands)} total curves, groups {sorted(allowed_groups)}, {xf_info}) as upright Blender Hair Curves.';
  const exportedMsg = isRu
    ? 'Mesh2Hair: готовый UE5 / MetaHuman Groom Alembic (совпадающий с Direct .ABC) сохранён в: {abc_path}'
    : 'Mesh2Hair: UE5 / MetaHuman Groom Alembic (matching Direct .ABC) saved to: {abc_path}';

  return `"""
Mesh2Hair -> Blender 3.6 / 4.x+ Native Hair Curves -> Unreal Engine 5 / MetaHuman Groom (.abc)
==============================================================================================
${headerDoc}
"""

import bpy
import json
import os
import sys

JSON_FILENAME = ${JSON.stringify(jsonFilename)}
ABC_FILENAME = ${JSON.stringify(abcFilename)}
ALLOWED_GROOM_GROUPS = [${allowedGroupIds.join(', ')}]
EXPORT_ALEMBIC_AUTOMATICALLY = True
CREATE_UNIFIED_GROOM_FOR_UE5 = True
ASSIGN_ACTIVE_MESH_SURFACE_REF = True


def _safe_abspath(raw_path):
    if not raw_path:
        return ""
    s = str(raw_path)
    try:
        bpy_path = getattr(bpy, "path", None)
        if bpy_path is not None and s.startswith("//"):
            s = bpy_path.abspath(s)
    except Exception:
        pass
    return os.path.abspath(os.path.expanduser(s))


def _resolve_blender_context_handles():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        wms = getattr(bpy.data, "window_managers", None)
        if wms is not None and len(wms) > 0:
            wm = wms[0]
    win = getattr(bpy.context, "window", None)
    if win is None and wm is not None:
        wins = getattr(wm, "windows", None)
        if wins is not None and len(wins) > 0:
            win = wins[0]
    scene = getattr(bpy.context, "scene", None)
    if scene is None and win is not None:
        scene = getattr(win, "scene", None)
    if scene is None:
        scenes = getattr(bpy.data, "scenes", None)
        if scenes is not None and len(scenes) > 0:
            scene = scenes[0]
    view_layer = getattr(bpy.context, "view_layer", None)
    if view_layer is None and win is not None:
        view_layer = getattr(win, "view_layer", None)
    if view_layer is None and scene is not None:
        vls = getattr(scene, "view_layers", None)
        if vls is not None and len(vls) > 0:
            view_layer = vls[0]
    collection = getattr(bpy.context, "collection", None)
    if collection is None and scene is not None:
        collection = getattr(scene, "collection", None)
    return wm, win, scene, view_layer, collection


def resolve_input_json_path():
    candidates = []

    # 1. Resolve adjacent JSON via __file__ first (works identically for CLI blender --python and Scripting tab)
    script_file = globals().get("__file__")
    if script_file:
        try:
            abs_script = _safe_abspath(script_file)
            if abs_script:
                candidates.append(os.path.join(os.path.dirname(abs_script), JSON_FILENAME))
                real_script = os.path.realpath(abs_script)
                if real_script:
                    candidates.append(os.path.join(os.path.dirname(real_script), JSON_FILENAME))
        except Exception:
            pass

    # 2. Scan sys.argv for --python / -P script path when run from CLI
    try:
        argv = list(getattr(sys, "argv", []) or [])
        for idx, arg in enumerate(argv):
            if arg in ("--python", "-P") and idx + 1 < len(argv):
                cli_script = _safe_abspath(argv[idx + 1])
                if cli_script:
                    candidates.append(os.path.join(os.path.dirname(cli_script), JSON_FILENAME))
            elif isinstance(arg, str) and arg.lower().endswith(".py"):
                cli_script = _safe_abspath(arg)
                if cli_script:
                    candidates.append(os.path.join(os.path.dirname(cli_script), JSON_FILENAME))
    except Exception:
        pass

    # 3. Interactive Blender Text Editor / loaded text blocks / saved .blend directory
    try:
        space = getattr(bpy.context, "space_data", None)
        active_text = getattr(space, "text", None) if space is not None else None
        if active_text is not None and getattr(active_text, "filepath", ""):
            candidates.append(os.path.join(os.path.dirname(_safe_abspath(active_text.filepath)), JSON_FILENAME))
    except Exception:
        pass

    try:
        for txt in getattr(bpy.data, "texts", []) or []:
            if getattr(txt, "filepath", ""):
                candidates.append(os.path.join(os.path.dirname(_safe_abspath(txt.filepath)), JSON_FILENAME))
    except Exception:
        pass

    try:
        blend_fp = getattr(bpy.data, "filepath", "")
        if blend_fp:
            candidates.append(os.path.join(os.path.dirname(_safe_abspath(blend_fp)), JSON_FILENAME))
    except Exception:
        pass

    # 4. Current working directory and user Downloads fallback
    try:
        candidates.append(os.path.join(os.getcwd(), JSON_FILENAME))
    except Exception:
        pass
    candidates.append(os.path.join(os.path.expanduser("~"), "Downloads", JSON_FILENAME))

    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f${JSON.stringify(notFoundMsg)}
    )


def resolve_source_frame(doc):
    """
    Unfitted "Source mesh" documents in threeYUpNormalized hold normalized viewport points: returns the source
    .GLB normalization (normalized = scale * (source + offset)) and import axes needed to restore them, else None.
    """
    if doc.get("coordinateSpace") != "threeYUpNormalized":
        return None
    xf_doc = doc.get("exportTransform") or {}
    norm = doc.get("normalization") or {}
    if xf_doc.get("unfittedFrame") != "sourceMesh" or "scale" not in norm or "offset" not in norm:
        return None
    scale = float(norm["scale"])
    offset = [float(v) for v in norm["offset"]]
    if scale <= 0.0 or len(offset) != 3:
        return None
    return {
        "scale": scale,
        "offset": offset,
        "import_frame": xf_doc.get("sourceImportFrame", "ue5InterchangeXZY"),
    }


def decode_point_to_upright_blender_m_and_ue5_cm(px, py, pz, coord_space, unit_to_m, target_import_frame=None, source_frame=None):
    """
    Returns:
      - upright_bl_m: (bl_x, bl_y, bl_z) upright in Blender Z-Up meters (+X char-left, -Y forward, +Z up)
      - ue5_cm: (ue_x, ue_y, ue_z) canonical UE5 Groom Z-Up centimeters (+X forward, +Y right, +Z up)
    """
    if coord_space == "ue5MetaHumanCentimeters":
        ue_x, ue_y, ue_z = px, py, pz
        return (-ue_y * 0.01, -ue_x * 0.01, ue_z * 0.01), (ue_x, ue_y, ue_z)
    if coord_space == "blenderZUpMeters":
        bl_x, bl_y, bl_z = px, py, pz
        return (bl_x, bl_y, bl_z), (-bl_y * 100.0, -bl_x * 100.0, bl_z * 100.0)
    if source_frame is not None:
        # Source mesh placement: undo the import normalization (glTF meters, original origin), then map the
        # selected import axes into UE5 cm exactly like the Direct .ABC export
        s = source_frame["scale"]
        ox, oy, oz = source_frame["offset"]
        gx = px / s - ox
        gy = py / s - oy
        gz = pz / s - oz
        if source_frame["import_frame"] == "ue5XForwardZNegXY":
            ue_x, ue_y, ue_z = gz * 100.0, -gx * 100.0, gy * 100.0
        else:
            ue_x, ue_y, ue_z = gx * 100.0, gz * 100.0, gy * 100.0
        return (-ue_y * 0.01, -ue_x * 0.01, ue_z * 0.01), (ue_x, ue_y, ue_z)
    # threeYUpNormalized / glTF Y-up (+X char-left, +Y up, +Z forward)
    scale_m = unit_to_m if unit_to_m > 0.0 else 1.0
    if target_import_frame == "ue5InterchangeXZY":
        ue_x = px * scale_m * 100.0
        ue_y = pz * scale_m * 100.0
        ue_z = py * scale_m * 100.0
        return (-ue_y * 0.01, -ue_x * 0.01, ue_z * 0.01), (ue_x, ue_y, ue_z)
    bl_x = px * scale_m
    bl_y = -pz * scale_m
    bl_z = py * scale_m
    return (bl_x, bl_y, bl_z), (pz * scale_m * 100.0, -px * scale_m * 100.0, py * scale_m * 100.0)


def resolve_root_width_cm(entry, coord_space, unit_to_m):
    if "groom_width_cm" in entry and entry["groom_width_cm"] is not None:
        return float(entry["groom_width_cm"])
    raw_w = float(entry.get("groom_width", 0.0001))
    if coord_space == "ue5MetaHumanCentimeters":
        return raw_w
    if coord_space == "blenderZUpMeters":
        return raw_w * 100.0
    return raw_w * (unit_to_m if unit_to_m > 0.0 else 1.0) * 100.0


def build_hair_curves_object(obj_name, entries, pts_per_strand, coord_space, unit_to_m, doc_taper_power=0.68, target_head_obj=None, target_import_frame=None, source_frame=None):
    curve_data = bpy.data.hair_curves.new(name=obj_name)
    strand_count = len(entries)
    curve_data.add_curves([pts_per_strand] * strand_count)

    upright_bl_co = []
    abc_precomp_co = []
    flat_radius_m = []
    abc_radius_cm = []
    flat_width_cm = []
    flat_point_rgb = []
    abc_precomp_rgb = []
    group_ids = []
    guide_flags = []
    root_uvs = []

    for s in entries:
        pts = s["points"]
        taper_power = float(s.get("tipTaperPower", doc_taper_power))
        root_w_cm = resolve_root_width_cm(s, coord_space, unit_to_m)
        pt_cols = s.get("colorsLinear")
        root_col = s.get("rootColorLinear", [0.18, 0.11, 0.07])
        has_pt_cols = isinstance(pt_cols, list) and len(pt_cols) >= pts_per_strand * 3

        for p in range(pts_per_strand):
            i3 = p * 3
            (bl_x, bl_y, bl_z), (ue_x, ue_y, ue_z) = decode_point_to_upright_blender_m_and_ue5_cm(
                float(pts[i3]),
                float(pts[i3 + 1]),
                float(pts[i3 + 2]),
                coord_space,
                unit_to_m,
                target_import_frame=target_import_frame,
                source_frame=source_frame,
            )
            upright_bl_co.extend([bl_x, bl_y, bl_z])
            # Blender's C++ AbcCurveWriter applies copy_yup_from_zup(x, y, z) -> (x, z, -y).
            # Passing (ue_x, -ue_z, ue_y) makes Blender write (ue_x, ue_y, ue_z) into Alembic P!
            abc_precomp_co.extend([ue_x, -ue_z, ue_y])

            t = p / max(1, pts_per_strand - 1)
            taper = max(0.10, (1.0 - t) ** taper_power)
            pw_cm = root_w_cm * taper
            flat_width_cm.append(pw_cm)
            flat_radius_m.append(pw_cm * 0.005)
            # Blender's C++ AbcCurveWriter writes standard Alembic widths = 2.0 * radius (at global_scale=1.0).
            # Temporarily setting radius = pw_cm * 0.5 during .abc write emits widths = pw_cm (cm), matching Direct .ABC!
            abc_radius_cm.append(pw_cm * 0.5)

            if has_pt_cols:
                cr = max(0.0, min(1.0, float(pt_cols[i3])))
                cg = max(0.0, min(1.0, float(pt_cols[i3 + 1])))
                cb = max(0.0, min(1.0, float(pt_cols[i3 + 2])))
            else:
                cr = max(0.0, min(1.0, float(root_col[0])))
                cg = max(0.0, min(1.0, float(root_col[1])))
                cb = max(0.0, min(1.0, float(root_col[2])))
            flat_point_rgb.extend([cr, cg, cb])
            # Blender's C++ AbcCurveWriter applies copy_yup_from_zup(vx, vy, vz) -> (vx, vz, -vy) to FLOAT_VECTOR attributes,
            # which otherwise turns (R, G, B) into (R, B, -G). Temporarily encoding (R, -B, G) during .abc write emits (R, G, B)!
            abc_precomp_rgb.extend([cr, -cb, cg])

        group_ids.append(int(s.get("groom_group_id", 0)))
        guide_flags.append(int(s.get("groom_guide", 0)))
        uv = s.get("groom_root_uv", [0.5, 0.5])
        root_uvs.extend([float(uv[0]), float(uv[1])])

    curve_data.points.foreach_set("position", upright_bl_co)
    curve_data.points.foreach_set("radius", flat_radius_m)

    # Unreal Engine 5 / MetaHuman Groom Schema Attributes
    attr_group = curve_data.attributes.new(name="groom_group_id", type="INT", domain="CURVE")
    attr_group.data.foreach_set("value", group_ids)

    attr_guide = curve_data.attributes.new(name="groom_guide", type="INT", domain="CURVE")
    attr_guide.data.foreach_set("value", guide_flags)

    # 2D UV attribute on CURVE domain (FLOAT2 -> [u, v], NOT 3D FLOAT_VECTOR)
    attr_uv = curve_data.attributes.new(name="groom_root_uv", type="FLOAT2", domain="CURVE")
    attr_uv.data.foreach_set("vector", root_uvs)

    attr_width = curve_data.attributes.new(name="groom_width", type="FLOAT", domain="POINT")
    attr_width.data.foreach_set("value", flat_width_cm)

    # 3-component float3 RGB attribute on POINT domain (UE 5.8 Groom importer expects point float3 RGB)
    attr_col = curve_data.attributes.new(name="groom_color", type="FLOAT_VECTOR", domain="POINT")
    attr_col.data.foreach_set("vector", flat_point_rgb)

    obj = bpy.data.objects.new(obj_name, curve_data)
    _, _, _, _, target_collection = _resolve_blender_context_handles()
    if target_collection is not None:
        target_collection.objects.link(obj)

    if target_head_obj is not None and getattr(target_head_obj, "type", None) == "MESH":
        # Metadata reference ONLY: sets curve_data.surface and active UV map name.
        # Does NOT snap/reproject 3D root positions or overwrite groom_root_uv.
        curve_data.surface = target_head_obj
        if getattr(target_head_obj.data, "uv_layers", None):
            active_uv = target_head_obj.data.uv_layers.active or target_head_obj.data.uv_layers[0]
            curve_data.surface_uv_map = active_uv.name

    return obj, upright_bl_co, abc_precomp_co, flat_radius_m, abc_radius_cm, flat_point_rgb, abc_precomp_rgb


def main():
    json_path = resolve_input_json_path()
    with open(json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    allowed_groups = set(ALLOWED_GROOM_GROUPS)
    raw_strands = doc.get("strands", [])
    strands = [
        s for s in raw_strands
        if int(s.get("groom_group_id", 0)) in allowed_groups
    ]
    pts_per_strand = int(doc.get("pointsPerStrand", 14))
    if not strands:
        print(${JSON.stringify(emptyMsg)})
        return

    coord_space = doc.get("coordinateSpace", "blenderZUpMeters")
    unit_to_m = float(doc.get("unitScaleToMeters", 1.0))
    doc_taper_power = float(doc.get("tipTaperPower", 0.68))
    guide_count = sum(1 for s in strands if int(s.get("groom_guide", 0)) == 1)
    render_count = len(strands) - guide_count

    xf_doc = doc.get("exportTransform") or {}
    target_import_frame = xf_doc.get("targetImportFrame")
    source_frame = resolve_source_frame(doc)
    xf_info = f"scale={xf_doc.get('scale', 1.0)}x, offsetCm={xf_doc.get('offsetCm', [0, 0, 0])}"

    _, win, scene, view_layer, _ = _resolve_blender_context_handles()
    active_obj = getattr(bpy.context, "active_object", None)
    if active_obj is None and view_layer is not None:
        active_obj = getattr(view_layer.objects, "active", None)
    cur_mode = getattr(bpy.context, "mode", "OBJECT")

    if active_obj is not None and cur_mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass

    target_head = (
        active_obj
        if (
            ASSIGN_ACTIVE_MESH_SURFACE_REF
            and active_obj is not None
            and getattr(active_obj, "type", None) == "MESH"
        )
        else None
    )

    created_records = []
    if CREATE_UNIFIED_GROOM_FOR_UE5:
        rec = build_hair_curves_object(
            "MetaHuman_Groom_Unified",
            strands,
            pts_per_strand,
            coord_space=coord_space,
            unit_to_m=unit_to_m,
            doc_taper_power=doc_taper_power,
            target_head_obj=target_head,
            target_import_frame=target_import_frame,
            source_frame=source_frame,
        )
        created_records.append(rec)
    else:
        by_group = {}
        for s in strands:
            gid = int(s.get("groom_group_id", 0))
            by_group.setdefault(gid, []).append(s)
        names = {0: "head_hair", 1: "mustache", 2: "beard", 3: "stubble", 4: "eyebrows"}
        for gid, group_strands in sorted(by_group.items()):
            rec = build_hair_curves_object(
                f"Groom_{names.get(gid, gid)}",
                group_strands,
                pts_per_strand,
                coord_space=coord_space,
                unit_to_m=unit_to_m,
                doc_taper_power=doc_taper_power,
                target_head_obj=target_head,
                target_import_frame=target_import_frame,
                source_frame=source_frame,
            )
            created_records.append(rec)

    created_objs = [rec[0] for rec in created_records]
    if view_layer is not None:
        for existing_obj in view_layer.objects:
            try:
                existing_obj.select_set(False, view_layer=view_layer)
            except TypeError:
                existing_obj.select_set(False)
            except Exception:
                pass
        for obj in created_objs:
            try:
                obj.select_set(True, view_layer=view_layer)
            except TypeError:
                obj.select_set(True)
            except Exception:
                pass
        view_layer.objects.active = created_objs[0]

    print(f${JSON.stringify(importedMsg)})

    if EXPORT_ALEMBIC_AUTOMATICALLY:
        abc_path = os.path.join(os.path.dirname(json_path), ABC_FILENAME)
        export_kwargs = {
            "filepath": abc_path,
            "selected": True,
            "curves_as_mesh": False,
            "export_hair": True,
            "export_custom_properties": True,
            "global_scale": 1.0,
        }
        try:
            rna_props = bpy.ops.wm.alembic_export.get_rna_type().properties
            valid_keys = {p.identifier for p in rna_props}
            export_kwargs = {k: v for k, v in export_kwargs.items() if k in valid_keys}
            if "start" in valid_keys and "end" in valid_keys:
                cur_frame = int(getattr(scene, "frame_current", 1)) if scene is not None else 1
                export_kwargs["start"] = cur_frame
                export_kwargs["end"] = cur_frame
        except Exception:
            pass

        try:
            for obj, _, abc_co, _, abc_rad_cm, _, abc_rgb in created_records:
                obj.data.points.foreach_set("position", abc_co)
                obj.data.points.foreach_set("radius", abc_rad_cm)
                col_attr = obj.data.attributes.get("groom_color")
                if col_attr is not None:
                    col_attr.data.foreach_set("vector", abc_rgb)
                obj.data.update_tag()
            if view_layer is not None:
                view_layer.update()

            if hasattr(bpy.context, "temp_override"):
                override_kwargs = {
                    "selected_objects": created_objs,
                    "active_object": created_objs[0],
                }
                if win is not None:
                    override_kwargs["window"] = win
                    if getattr(win, "screen", None) is not None:
                        override_kwargs["screen"] = win.screen
                if scene is not None:
                    override_kwargs["scene"] = scene
                if view_layer is not None:
                    override_kwargs["view_layer"] = view_layer
                with bpy.context.temp_override(**override_kwargs):
                    bpy.ops.wm.alembic_export(**export_kwargs)
            else:
                bpy.ops.wm.alembic_export(**export_kwargs)
        finally:
            # Always restore upright Z-Up meter coordinates, meter radius, and clean Blender (R, G, B) groom_color
            for obj, upright_co, _, upright_rad_m, _, upright_rgb, _ in created_records:
                obj.data.points.foreach_set("position", upright_co)
                obj.data.points.foreach_set("radius", upright_rad_m)
                col_attr = obj.data.attributes.get("groom_color")
                if col_attr is not None:
                    col_attr.data.foreach_set("vector", upright_rgb)
                obj.data.update_tag()
            if view_layer is not None:
                view_layer.update()
        print(f${JSON.stringify(exportedMsg)})


if __name__ == "__main__":
    main()
`;
}

export interface BlenderBundleFileNames {
  zipFilename: string;
  jsonFilename: string;
  pyFilename: string;
  abcFilename: string;
}

/**
 * Resolves matched relative filenames for a single-ZIP Blender + MetaHuman curves bundle.
 */
export function resolveBlenderBundleFilenames(
  rawModelName: string,
  allowedGroups?: GroomExportFilter | readonly number[] | null,
  unfittedLabel = false
): BlenderBundleFileNames {
  const cleanBase =
    rawModelName.replace(/\.(glb|gltf)$/i, '').trim() || 'model';
  const pyBase = cleanBase.replace(/[^a-zA-Z0-9_]/g, '_') || 'model';

  const groupIds = resolveExportGroupIdList(allowedGroups);
  const isScalpOnly = groupIds.length === 1 && groupIds[0] === 0;
  const isFacialOnly =
    groupIds.length === 4 &&
    groupIds[0] === 1 &&
    groupIds[1] === 2 &&
    groupIds[2] === 3 &&
    groupIds[3] === 4;
  const isAllHair = groupIds.length === 5;

  const groupTag = isScalpOnly
    ? '-scalp'
    : isFacialOnly
      ? '-facial'
      : isAllHair
        ? ''
        : '-custom';
  const pyGroupTag = isScalpOnly
    ? '_scalp'
    : isFacialOnly
      ? '_facial'
      : isAllHair
        ? ''
        : '_custom';
  const fitTag = unfittedLabel ? '-unfitted' : '';
  const pyFitTag = unfittedLabel ? '_unfitted' : '';

  const jsonFilename = `${cleanBase}${groupTag}${fitTag}-groom-curves.json`;
  const abcFilename = `${cleanBase}${groupTag}${fitTag}_MetaHuman_Groom.abc`;
  const pyFilename = `import_${pyBase}${pyGroupTag}${pyFitTag}_to_metahuman.py`;
  const zipFilename = `${cleanBase}${groupTag}${fitTag}-blender-groom.zip`;

  return {
    zipFilename,
    jsonFilename,
    pyFilename,
    abcFilename,
  };
}

