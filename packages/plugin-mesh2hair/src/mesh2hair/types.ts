import type * as THREE from 'three';

export type HairGeometryType = 'ribbons' | 'vLocks' | 'strands' | 'tubes';

export type HairRegionMode =
  | 'hairAndBeard'
  | 'hairOnly'
  | 'beardOnly'
  | 'entireMesh';

/**
 * Explicit semantic hairstyle archetype with top-level auto-heuristic option.
 */
export type HairstyleSemanticType =
  | 'auto'
  | 'longFemale'
  | 'shortMedium'
  | 'none';

export type ResolvedHairstyleType = 'longFemale' | 'shortMedium' | 'none';

/**
 * Character gender / head archetype hint for wizard Step 2 (`Разметка`).
 */
export type CharacterHeadArchetype = 'auto' | 'female' | 'male';

/**
 * Head archetype resolved by Step 2. With `characterArchetype: 'auto'` it is `undetermined`
 * when neither facial hair nor long draped hair decides it, rather than defaulting to male.
 */
export type DetectedHeadArchetype = 'female' | 'male' | 'undetermined';

/**
 * The cue the Auto archetype rests on: detected facial hair (male), long draped head hair
 * without facial hair (female), or neither (`undetermined`).
 */
export type HeadArchetypeEvidence = 'facialHair' | 'longHair' | 'none';

/**
 * Legacy combined facial hair mode kept for full backward compatibility,
 * now augmented with fine-grained 5-zone semantic switches (`SemanticZoneToggle`).
 */
export type FacialHairSemanticMode =
  | 'auto'
  | 'none'
  | 'mustacheOnly'
  | 'beardOnly'
  | 'mustacheAndBeard';

export type ResolvedFacialHairMode =
  | 'none'
  | 'mustacheOnly'
  | 'beardOnly'
  | 'mustacheAndBeard';

/**
 * Tri-state toggle per semantic groom volume:
 * - 'auto': follows Stage 3a anatomical & chroma/texture heuristic
 * - 'on': explicitly enabled
 * - 'off': explicitly excluded
 */
export type SemanticZoneToggle = 'auto' | 'on' | 'off';

/**
 * Two distinct Mesh-to-Hair generation paradigms for direct R&D comparison:
 * - 'macroLocks': 1) Segment mesh into Macro-Locks -> 2) Full geodesic root-to-tip lock spine & length -> 3) Expand 3D sub-strands
 * - 'flowField': Volumetric surface streamline tracing («По объёму»)
 * - 'auto': Automatically picks 'macroLocks' for long/female hair and 'flowField' for short hair
 */
export type HairGenerationMethod = 'auto' | 'macroLocks' | 'flowField';

export type ResolvedGenerationMethod = 'macroLocks' | 'flowField';

/**
 * MetaHuman / UE5 Groom semantic group IDs (`groom_group_id`):
 * 0 = head_hair (scalp & long locks)
 * 1 = mustache (sub-nasal maxillary arch)
 * 2 = beard (mandibular sculpted jaw, chin & sideburns)
 * 3 = stubble (short 2–6 mm mandibular/cheek follicles, e.g. textured over chroma skin)
 * 4 = eyebrows (supra-orbital left/right eyebrow arches)
 */
export type SemanticGroomGroupId = 0 | 1 | 2 | 3 | 4;

/**
 * Manual 3D brush paint value stored per source triangle (`Int8Array`):
 * -1 = auto (default)
 *  0 = force excluded / skin
 *  1 = force groupId 0 (`head_hair`)
 *  2 = force groupId 1 (`mustache`)
 *  3 = force groupId 2 (`beard`)
 *  4 = force groupId 3 (`stubble`)
 *  5 = force groupId 4 (`eyebrows`)
 */
export type ManualTriangleZoneCode = -1 | 0 | 1 | 2 | 3 | 4 | 5;

export type TextureSamplingMode = 'alongStrand' | 'rootOnly';

export type HairStylePresetId = 'sculpted' | 'anime' | 'natural' | 'braided';

/**
 * Export coordinate system target for Blender 4.x & Unreal Engine 5 / MetaHuman Groom pipelines.
 */
export type GroomCoordinateSpace =
  | 'blenderZUpMeters'
  | 'ue5MetaHumanCentimeters'
  | 'threeYUpNormalized';

/**
 * Engine import axis convention used when mapping fitted Target `.GLB` native glTF Y-up `(x, y, z)`
 * coordinates into Unreal Engine 5 Z-up centimeters (`cm`):
 * - `'ue5InterchangeXZY'` (default): UE 5.8 Interchange GLB importer `(x, y, z) -> (x, z, y) * toCm`.
 * - `'ue5XForwardZNegXY'`: X-Forward / MetaHuman skeletal rig `(x, y, z) -> (z, -x, y) * toCm`.
 */
export type TargetImportFrame = 'ue5InterchangeXZY' | 'ue5XForwardZNegXY';

/**
 * Placement of an unfitted groom export (no Target `.GLB` loaded):
 * - `'metaHumanApprox'` (default): heuristic MetaHuman calibration (`faceUnit`-based scale, neck pivot at `Z = 150 cm`).
 * - `'sourceMesh'`: exact inverse of the source `.GLB` normalization, so curves keep the uploaded mesh's
 *   units (glTF meters), axes and origin, mapped into the export space with the selected `TargetImportFrame`.
 */
export type UnfittedExportFrame = 'metaHumanApprox' | 'sourceMesh';

/**
 * Source `.GLB` normalization applied on import: `normalized = scale * (source + offset)`.
 * Matches `AnalyzedSurface.normalizationScale` / `normalizationOffset`.
 */
export interface SourceMeshFrame {
  normalizationScale: number;
  normalizationOffset: [number, number, number];
}

/**
 * Stage 1 & 2 Surface Sample extracted per source mesh triangle.
 */
export interface SurfaceSample {
  /** Centroid position in normalized model space */
  px: number;
  py: number;
  pz: number;
  /** Triangle corners A, B, C */
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  cx: number;
  cy: number;
  cz: number;
  /** Raw geometric normal */
  nx: number;
  ny: number;
  nz: number;
  /** Smoothed sculptural proxy normal for style-preserving lighting transfer */
  pnx: number;
  pny: number;
  pnz: number;
  /** 3D sculptural ridge + boundary-edge + anatomical flow tangent */
  fgx: number;
  fgy: number;
  fgz: number;
  /** 2D UV structure-tensor painted hair-streak flow tangent mapped to 3D */
  ftx: number;
  fty: number;
  ftz: number;
  /** Linear RGB pigment (least-contaminated sample on triangle) */
  cr: number;
  cg: number;
  cb: number;
  /** Multi-ring UV-lookahead clean hair linear RGB candidate near chroma borders */
  cleanCr?: number;
  cleanCg?: number;
  cleanCb?: number;
  /** Chroma-key green skin dominance score (0..1) */
  greenScore: number;
  /** Continuous green/olive/chartreuse color-bleed metric on hair pigment (0..1) */
  greenSpill?: number;
  /** Non-melanin cool accessory chroma dominance (0..1, e.g. cyan/teal/azure/violet cuffs & ties) evaluated before despill */
  accessoryScore?: number;
  /** Triangle surface area */
  area: number;
  /** Concavity / crevice occlusion factor (0..1) */
  cavity: number;
  /** Normalized vertical coordinate (0..1) */
  yNorm: number;
}

export interface NearestSurfaceQuery {
  px: number;
  py: number;
  pz: number;
  pnx: number;
  pny: number;
  pnz: number;
  fgx: number;
  fgy: number;
  fgz: number;
  ftx: number;
  fty: number;
  ftz: number;
  cr: number;
  cg: number;
  cb: number;
  cavity: number;
  distSq: number;
  groupId: number;
}

/**
 * Output of Stages 1–2: Normalized, topology-welded, flow-solved source surface.
 */
export interface AnalyzedSurface {
  name: string;
  totalTriangles: number;
  hasChromaKeyMask: boolean;
  normalizationScale: number;
  normalizationOffset: [number, number, number];
  boundsMin: THREE.Vector3;
  boundsMax: THREE.Vector3;
  center: THREE.Vector3;
  samples: SurfaceSample[];
  /** Raw vertex buffers for reconstructing base/mannequin shells */
  rawPositions: Float32Array;
  rawNormals: Float32Array;
  triRawIndices: Uint32Array;
  /** Welded vertex topology for geodesic root-to-tip lock decomposition */
  triWeldedIndices: Uint32Array;
  weldedPositions: Float32Array;
  /** Normalized display clone of the original input Object3D */
  normalizedSourceGroup: THREE.Group;
}

export interface SemanticZonePresenceFlags {
  headHair: boolean;
  mustache: boolean;
  beard: boolean;
  stubble: boolean;
  eyebrows: boolean;
}

/**
 * Output of Stage 3a: Anatomical facial landmarks, skin collision barrier,
 * and resolved 5-zone semantic presence (auto-heuristic + explicit user overrides).
 */
export type HairRootPoint = [number, number, number];

export interface FacialSemanticAnalysis {
  resolvedHairstyle: ResolvedHairstyleType;
  resolvedFacialHair: ResolvedFacialHairMode;
  detectedHairstyle: ResolvedHairstyleType;
  detectedFacialHair: ResolvedFacialHairMode;
  detectedArchetype: DetectedHeadArchetype;
  resolvedArchetype: DetectedHeadArchetype;
  archetypeEvidence: HeadArchetypeEvidence;
  /**
   * `resolvedHairstyle` is `longFemale` only because Auto detection found hair hanging behind or
   * beside the head down to the bottom cut of a short bust (not by the area-ratio rules, nor by a
   * manual choice). Face zones then keep the behavior they have under short hair.
   */
  longHairFromBustCutOnly: boolean;
  detectedZones: SemanticZonePresenceFlags;
  resolvedZones: SemanticZonePresenceFlags;
  skinGreenBaseline: number;
  noseTip: [number, number, number];
  foreheadHairlineY: number;
  browY: number;
  mouthCleftY: number;
  chinY: number;
  faceUnit: number;
  mustacheMinY: number;
  mustacheMaxY: number;
  craniumCenter: [number, number, number];
  craniumRadii: [number, number, number];
  /** Symmetric ear pinna center [absEarXFromNose, earY, earZ] for supra-auricular hairline & ear pinna exclusion */
  earCenter: [number, number, number];
  /** 3D ear pinna exclusion ellipsoid radii [earRx, earRy, earRz] */
  earRadii: [number, number, number];
  /** Whether bare chroma-keyed ear skin is exposed on the +X (right) and -X (left) lateral sides */
  hasExposedRightEar?: boolean;
  hasExposedLeftEar?: boolean;
  /** Active scalp growth root points (auto-inferred crown/parting points or user-edited in Tab Edit Mode) */
  hairRootPoints: HairRootPoint[];
  /** True when user moved, added, or deleted growth root points in Edit Mode */
  isCustomRootPoints: boolean;
  referenceHairPigment: [number, number, number];
  /** Measured linear RGB of the model's chroma-key green dummy skin for exact linear alpha-spill unmixing */
  skinChromaColor?: [number, number, number];
  getFaceSkinBarrierZ: (x: number, y: number) => number;
}

/**
 * A single full-length Macro-Lock extracted in Stage 3b (`Пряди -> Длина -> Детали`).
 * Parameterized along `stationCount` uniform arc-length stations `s in [0..1]` from scalp root to lock tip.
 */
export interface ExtractedMacroLock {
  id: number;
  /** Total geometric arc-length of this lock from root to tip */
  arcLength: number;
  /** Surface area of mesh triangles belonging to this macro-lock */
  surfaceArea: number;
  /** Number of resampled centerline stations */
  stationCount: number;
  /** Inferred inner scalp root origin [rx, ry, rz] at station 0 */
  inferredRootOrigin: [number, number, number];
  /** Centerline 3D positions: length stationCount * 3 */
  spinePositions: Float32Array;
  /** Unit tangent along spine: length stationCount * 3 */
  spineTangents: Float32Array;
  /** Lateral ribbon width axis perpendicular to spine & surface normal: length stationCount * 3 */
  widthAxes: Float32Array;
  /** Outward surface thickness normal: length stationCount * 3 */
  normalAxes: Float32Array;
  /** Measured half-width of the lock along widthAxis at each station: length stationCount */
  halfWidths: Float32Array;
  /** Measured half-thickness of the lock along normalAxis at each station: length stationCount */
  halfThicknesses: Float32Array;
  /** Despilled linear RGB pigment sampled along the lock: length stationCount * 3 */
  spineColors: Float32Array;
  /** Smooth sculptural proxy normal along the lock: length stationCount * 3 */
  spineProxyNormals: Float32Array;
  /** Cavity / crevice AO along the lock: length stationCount */
  spineCavities: Float32Array;
  /** Per-station inferred inner cranial root positions: length stationCount * 3 */
  stationRootPositions: Float32Array;
  /** Per-station cranial scalp follicle area weight (0 on free-hanging mid-air locks): length stationCount */
  stationScalpWeights: Float32Array;
}

export interface MacroLockDecomposition {
  locks: ExtractedMacroLock[];
  /** Owning macro-lock index per source triangle (-1 if non-scalp / keyed) */
  triangleLockIds: Int32Array;
}

/**
 * Rigid hair-tie / cuff / band accessory ring separated before green-spill compensation.
 * Acts as a volumetric choke-point anchor guiding locks cleanly through overlaps without disintegrating.
 */
export interface RigidCuffAnchor {
  id: number;
  center: [number, number, number];
  /** Unit principal axis of the cuff band (aligned along downward hair flow) */
  axis: [number, number, number];
  minY: number;
  maxY: number;
  /** Effective interior waist radius of the hair channel passing through the cuff */
  innerRadius: number;
  /** Outer sculptural radius of the cuff ring */
  outerRadius: number;
  /** Average raw linear RGB pigment of the accessory cuff */
  color: [number, number, number];
  triangleCount: number;
  surfaceArea: number;
}

/**
 * Triangle counts per semantic zone for UI feedback in Wizard Step 2.
 */
export interface SemanticZoneTriangleCounts {
  headHair: number;
  mustache: number;
  beard: number;
  stubble: number;
  eyebrows: number;
  excludedSkin: number;
  accessory?: number;
}

/**
 * Output of Stage 3: Semantically segmented 5-zone hair volumes,
 * Macro-Lock decomposition, and zone-isolated 3D spatial hash.
 */
export interface SegmentedHairVolume {
  semantics: FacialSemanticAnalysis;
  macroLocks: MacroLockDecomposition;
  zoneTriangleCounts: SemanticZoneTriangleCounts;
  /** Resolved semantic zone ID per source triangle: -2 = rigid accessory cuff/tie, -1 = skin/excluded, 0..4 = groom_group_id */
  triangleZoneIds: Int8Array;
  /** 1 for dermal skin triangles promoted into temporal/supra-auricular/inter-tuft underlayer hair (preserved on faceOnly mannequin) */
  dermalUnderlayerMask?: Uint8Array;
  /** 1 for non-melanin rigid accessory triangles (cuffs/ties/bands) separated before despill */
  accessoryTriangleMask?: Uint8Array;
  /** 1 for active hair triangles separated from cranial dermis by an open exterior air gap or hanging below chin (plait lobes & brush tail) */
  detachedHairMask?: Uint8Array;
  /** Extracted rigid cuff / hair-tie anchors ordered from top to bottom */
  cuffAnchors?: RigidCuffAnchor[];
  /** Returns true if the 3D chord AB exits occupied hair/head volume into >= minAirGapMeters of empty exterior air */
  isEmptyExteriorAirBetween?: (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    minAirGap?: number
  ) => boolean;
  /** Returns true only if (x, y, z) lies in true 6-connected outside open air (`BIT_EXTERIOR_AIR`), false inside watertight 3D hair/plait/cuff/head shells */
  isExteriorOpenAirPoint?: (x: number, y: number, z: number) => boolean;
  /** Probes local 3D occupied hair thickness inward from (px, py, pz) along unit (inDx, inDy, inDz) before hitting exterior air or skin */
  probeLocalHairThickness?: (
    px: number,
    py: number,
    pz: number,
    inDx: number,
    inDy: number,
    inDz: number,
    maxProbeDist?: number
  ) => number;
  activeSampleIndices: Uint32Array;
  activeTriangleMask: Uint8Array;
  cumulativeArea: Float64Array;
  totalActiveArea: number;
  /** Inferred inner root origin [rx, ry, rz] per active sample (length: activeSampleIndices.length * 3) */
  inferredRootPositions: Float32Array;
  /** Outward emergence direction [nx, ny, nz] from inferred root to outer volume */
  inferredRootNormals: Float32Array;
  /** Distance from inferred root origin to outer sculpted hair shell */
  inferredRootDepths: Float32Array;
  /** Semantic group ID per active sample: 0 = head_hair, 1 = mustache, 2 = beard, 3 = stubble, 4 = eyebrows */
  sampleGroupIds: Uint8Array;
  /** Anatomically calibrated arc-length multiplier per active sample */
  sampleLengthScales: Float32Array;
  /** Zone-aware solved 3D tangent flow [fx, fy, fz] per active sample */
  sampleFlowDirections: Float32Array;
  /** Globally coherent unidirectional cranial whorl & parting polarity vector [px, py, pz] per active sample */
  cranialPolarityDirections?: Float32Array;
  /** Zone-despilled linear RGB hair pigment [r, g, b] per active sample */
  sampleCleanColors: Float32Array;
  queryNearestSurface: (
    x: number,
    y: number,
    z: number,
    out: NearestSurfaceQuery,
    preferredGroupId?: number
  ) => boolean;
  /** Projects a 3D scalp strand point cleanly outside bare mannequin skin (forehead, temples, cheeks) & exposed 3D ear pinnae */
  projectOutsideMannequinSkin?: (
    x: number,
    y: number,
    z: number,
    clearance: number,
    outPt: Float32Array,
    isAboveEarRoot?: boolean
  ) => boolean;
  /** Evaluates exact reconstructed grey-mannequin facial dermis [z, nx, ny, nz, qx, qy] at (x, y) via 2D barycentric interpolation */
  evaluateFacialDermisAt?: (
    x: number,
    y: number,
    out: Float32Array
  ) => boolean;
  buildBaseMannequinGeometry: (options?: {
    includeHairUnderCap?: boolean;
  }) => THREE.BufferGeometry;
  /** Builds live chroma-keyed bust + despilled remaining hair mesh preview for Step 01 tuning */
  buildKeyedPreviewGeometry?: () => THREE.BufferGeometry;
  /** Builds full source mesh color-coded by 5 semantic groom zones + excluded skin for Step 2 Brush Mode */
  buildSemanticZonesPreviewGeometry: () => THREE.BufferGeometry;
  /** Builds diagnostic line segments showing inferred inner growth origins -> outer hair volume */
  buildGrowthZonePreviewGeometry: (
    rootDepth?: number,
    maxStems?: number
  ) => THREE.BufferGeometry;
  /** Builds @uni15g-style colored Macro-Lock mesh + full-length spine preview geometry */
  buildMacroLocksPreviewGeometry: () => {
    coloredLocksMeshGeometry: THREE.BufferGeometry;
    lockSpinesLineGeometry: THREE.BufferGeometry;
  };
}

/**
 * Output of Stage 4: Headless, engine-agnostic 3D strand curve cloud (SoA typed buffers).
 */
export interface TracedStrandCloud {
  strandCount: number;
  pointsPerStrand: number;
  resolvedGenerationMethod: ResolvedGenerationMethod;
  /** Length: strandCount * pointsPerStrand * 3 */
  positions: Float32Array;
  /** Unit tangent along curve: strandCount * pointsPerStrand * 3 */
  tangents: Float32Array;
  /** Parallel-transport ribbon side vector (binormal): strandCount * pointsPerStrand * 3 */
  sideVectors: Float32Array;
  /** Fiber geometric normal: strandCount * pointsPerStrand * 3 */
  fiberNormals: Float32Array;
  /** Smooth sculpted mesh proxy normal: strandCount * pointsPerStrand * 3 */
  proxyNormals: Float32Array;
  /** Sampled linear RGB color along strand: strandCount * pointsPerStrand * 3 */
  colors: Float32Array;
  /** Per-point metadata [strandRandomId, clumpId, cavityOcclusion]: strandCount * pointsPerStrand * 3 */
  pointMeta: Float32Array;
  /** Per-strand UE5/MetaHuman groom_group_id (0=head_hair, 1=mustache, 2=beard, 3=stubble, 4=eyebrows) */
  strandGroupIds: Uint8Array;
  /** Per-strand UE5/MetaHuman groom_guide flag (1 = simulation guide, 0 = render strand) */
  strandGuideFlags: Uint8Array;
  /** Optional per-strand width multiplier (e.g. 0.65x for 1-hair anterior transition zone, 1.0x terminal fibers) */
  strandWidthScales?: Float32Array;
  /** Optional active visibility mask (1 = active, 0 = deleted via Refine Delete/Cut tools; omitted = all active) */
  strandActive?: Uint8Array;
}

/**
 * Blender 4.3+ Hair Curves Sculpt Mode tool identifiers.
 */
export type GroomSculptToolId =
  | 'comb'
  | 'cut'
  | 'delete'
  | 'smooth'
  | 'pinch'
  | 'growShrink'
  | 'puff';

export interface GroomSculptConfig {
  enabled: boolean;
  tool: GroomSculptToolId;
  /** Screen-space brush radius in CSS pixels (20..180) */
  radiusPx: number;
  /** Brush strength (0.05..1.0) */
  strength: number;
  /** Mirror strokes symmetrically across head X-plane (noseTip.x) */
  mirrorX: boolean;
  /** Preserve root-to-tip segment arc lengths during Comb/Smooth/Pinch/Puff */
  preserveLength: boolean;
  /** Keep sculpted strands outside anatomical cranium & face skin colliders */
  avoidCollision: boolean;
  /** false = front-layer depth-aware (affects visible layer only); true = X-Ray affect through entire head */
  affectThrough: boolean;
  /** Invert tool action (e.g. Grow instead of Shrink, Repel instead of Pinch, Flatten instead of Puff) */
  invert: boolean;
}

/**
 * Immutable snapshot of sculpted strand buffers for instant Undo/Redo & Reset Sculpt.
 */
export interface StrandSculptSnapshot {
  strandCount: number;
  pointsPerStrand: number;
  positions: Float32Array;
  colors: Float32Array;
  proxyNormals: Float32Array;
  pointMeta: Float32Array;
  strandActive: Uint8Array;
}

export interface SegmentationConfig {
  /** Character archetype hint ('auto' | 'female' | 'male') */
  characterArchetype?: CharacterHeadArchetype;
  /** Semantic hairstyle type ('auto' runs geometric heuristic; or explicit 'longFemale' | 'shortMedium' | 'none') */
  hairstyleType: HairstyleSemanticType;
  /** Combined facial hair preset ('auto' | 'none' | 'mustacheOnly' | 'beardOnly' | 'mustacheAndBeard') */
  facialHairMode: FacialHairSemanticMode;
  /** Individual 5-zone semantic overrides ('auto' | 'on' | 'off') */
  enableScalpHair?: SemanticZoneToggle;
  enableMustache?: SemanticZoneToggle;
  enableBeard?: SemanticZoneToggle;
  enableStubble?: SemanticZoneToggle;
  enableEyebrows?: SemanticZoneToggle;
  /** Optional user-edited 3D scalp growth root points (null/undefined = auto-inferred crown & parting points) */
  customRootPoints?: HairRootPoint[] | null;
  /** 0..1 anatomical reconstruction of temporal peak, sideburn & supra-auricular dermal hair growth above/in front of ear */
  templeUnderlayerFill?: number;
  /** Whether chroma-key green dummy skin should be discarded as throwaway source mask */
  useChromaKey?: boolean;
  /** 0 = disabled; >0 excludes chroma-key green mannequin faces as throwaway source mask */
  chromaThreshold: number;
  /** 0..1 compensation of green/olive/chartreuse chroma-key spill on remaining hair (default: 0.92) */
  chromaSpillSuppression?: number;
  /** Whether non-melanin rigid hair accessories (e.g. cyan/blue/violet cuffs & ties) should be separated before despill and used as lock anchors (default: true) */
  useAccessoryKey?: boolean;
  /** 0..1 chroma threshold for rigid accessory separation before despill (default: 0.16) */
  accessoryThreshold?: number;
  /** Manual 3D brush zone overrides per source triangle (`Int8Array` of ManualTriangleZoneCode) */
  manualTriangleOverrides?: Int8Array | null;
  /** Monotonic counter incremented whenever `manualTriangleOverrides` is mutated by a 3D brush stroke */
  manualOverrideVersion?: number;
  /** Legacy region shorthand kept for backward programmatic compatibility */
  regionMode?: HairRegionMode;
  /** Optional custom user predicate for programmatic library consumers */
  customFilter?: (sample: SurfaceSample, index: number) => boolean;
}

export interface StrandTraceConfig {
  /** 'auto' | 'macroLocks' (Locks -> Length -> Detail) | 'flowField' (По объёму) */
  generationMethod: HairGenerationMethod;
  seed: number;
  strandCount: number;
  strandLength: number;
  segments: number;
  /** 0..1 depth of strand roots anchored into inferred inner growth origin */
  rootDepth: number;
  /** 0..1 multi-layer volumetric inner lock filling so hair needs zero underlying mesh */
  volumeFill: number;
  /** Automatically detects, deflects, and culls impossible strands intersecting the interior of the head/neck/body mesh (default: true) */
  autoCleanInterior?: boolean;
  /** 0..1 optional post-pass residual underfill refiner (0 = off / 100% default output; >0 fills uncovered exterior silhouette regions while culling inner cavity walls) */
  underfillRefinement?: number;
  /** 0..0.55 fraction of scalp strand budget dedicated to Blue-Noise Follicular-Unit dermal under-canopy shingling */
  scalpUnderlayerRatio?: number;
  /** 0..1 acute regional follicle exit angle (10–45 deg) & dermal root shingling stem before lifting into outer locks */
  rootShingling?: number;
  /** 0..1 adherence to sculpted mesh silhouette & contours */
  silhouetteLock: number;
  /** 0..1 grouping into stylized locks/wisps */
  clumping: number;
  /** 0..1 3D elliptical/cylindrical roundness & radial ribbon fan of each Macro-Lock (prevents flat 2D leaf strips) */
  lockRoundness?: number;
  /** 0..1 organic 3D strand-to-strand wander, roll variation & layered tip feathering inside each Macro-Lock */
  lockInternalDisarray?: number;
  /** 0..1 natural outward root lift & airy arch so Macro-Locks don't lie vacuum-glued onto the surface */
  lockRootLift?: number;
  /** Dedicated Mustache (`groom_group_id = 1`) biometric controls — completely decoupled from scalp hair */
  mustacheStrandCount?: number;
  /** 0.4..2.0 multiplier for mustache length relative to anatomical upper-lip vermilion border (1.0 = flush at vermilion border; >1.0 = oversized/walrus overhang) */
  mustacheLengthScale?: number;
  /** 0.4..2.2 bristle caliber multiplier for mustache fibers (default 1.0) */
  mustacheWidthScale?: number;
  /** 8..28 deg FUE acute dermal emergence angle from cutaneous upper lip (default 14.5 deg) */
  mustacheExitAngleDeg?: number;
  /** 0..1 lateral flow sweep from philtral columns toward oral commissures (default 0.55) */
  mustacheWingSweep?: number;
  /** 0..1 multi-tier shingled cutaneous undercoat & volume fill (default 0.82) */
  mustacheLayerFill?: number;
  /** Legacy multiplier kept for backward programmatic compatibility */
  mustacheDensityScale?: number;

  /** Dedicated Mandibular Beard (`groom_group_id = 2`) controls — decoupled from scalp hair */
  beardStrandCount?: number;
  beardLengthScale?: number;
  beardWidthScale?: number;
  beardWaveAmount?: number;
  beardSilhouetteLock?: number;

  /** Dedicated Jaw/Cheek Stubble (`groom_group_id = 3`) controls — decoupled from scalp hair */
  stubbleStrandCount?: number;
  /** 0.3..2.2 multiplier for short mandibular stubble fiber length (default 1.0 -> ~4.5 mm) */
  stubbleLengthScale?: number;
  stubbleWidthScale?: number;

  /** Dedicated Supra-Orbital Eyebrow (`groom_group_id = 4`) controls — decoupled from scalp hair */
  eyebrowStrandCount?: number;
  /** 0.3..2.0 multiplier for supra-orbital eyebrow fiber length (default 1.0 -> ~8.5 mm) */
  eyebrowLengthScale?: number;
  eyebrowWidthScale?: number;

  /** 0..1 helical wave/curl amplitude (cranial scalp hair `groupId = 0`) */
  curlAmount: number;
  curlFrequency: number;
  /** 0..1 stray tip freedom (cranial scalp hair `groupId = 0`) */
  tipFlyaways: number;
  textureMode: TextureSamplingMode;
  /** 0..1 blend between 3D ridge/anatomical flow and 2D painted texture flow */
  textureFlowWeight: number;
}

export interface GeometryBuildConfig {
  geometryType: HairGeometryType;
  /** Base ribbon/strand width for cranial scalp hair (`groupId = 0`) */
  strandWidth: number;
  /** Independent base bristle width for facial hair (`groupId = 1, 2, 3, 4`), decoupled from scalp hair presets */
  facialStrandWidth?: number;
  /** Explicit physical root fiber diameter in millimeters (`mm`) shared by Physical Preview, Direct `.ABC`, and Blender Bundle (default `0.10 mm` = `100 µm`, decoupled from stylized ribbon width) */
  physicalFiberDiameterMm?: number;
  /** Root-to-tip width taper power */
  tipTaperPower?: number;
}

export interface HairShaderConfig {
  /** 0..1 blend from fiber normal to smooth sculpted proxy normal */
  normalTransfer: number;
  /** 0..1.5 Kajiya-Kay / Scheuermann anisotropic specular intensity */
  anisotropyStrength: number;
  specularSharpness: number;
  /** 0..1.5 Marschner TT warm backlight transmission */
  rimTransmission: number;
  /** 0..1 root & crevice ambient occlusion */
  rootAO: number;
  /** 0..0.35 per-strand luminance variation */
  strandVariation: number;
  /** 0.4..1.6 pigment saturation */
  colorSaturation: number;
  /** 0..1 procedural multi-fiber micro-strands inside cards/ribbons */
  fiberMicroDetail: number;
}

/**
 * Real-time Unreal Engine 5 Chaos / Niagara-inspired XPBD Groom Physics Configuration.
 */
export type HeadMotionPreset =
  | 'idle'
  | 'nodYesNo'
  | 'walkCycle'
  | 'whipTurn'
  | 'manualDrag';

export interface ChaosPhysicsConfig {
  enabled: boolean;
  /** 0..2.0 gravity multiplier (1.0 = Earth 9.81 m/s² with UE5 rest-pose pre-roll balance) */
  gravity: number;
  /** 0.05..1.0 Cosserat / Bend & Rest-Pose shape stiffness */
  bendStiffness: number;
  /** 0..1.0 anisotropic follicular canal resistance against folding 180 deg backward against growth direction */
  rootCanalStiffness?: number;
  /** 0.02..0.45 velocity damping & air drag */
  damping: number;
  /** 0..1.5 directional wind force */
  windStrength: number;
  /** -180..180 wind direction azimuth in degrees */
  windAngleDeg: number;
  /** 0..1.0 high-frequency curl turbulence */
  windTurbulence: number;
  /** 0..1.0 friction against Cranium/Face/Neck/Shoulders Physics Asset colliders */
  collisionFriction: number;
  /** Mannequin head motion test preset */
  headMotion: HeadMotionPreset;
  /** 0.2..2.0 motion speed/amplitude scale */
  motionIntensity: number;
  /** Show UE5-style translucent Physics Asset collision capsules/spheres */
  showColliders: boolean;
  /** Per-group simulation binding (true = dynamic Chaos XPBD, false = rigidly skinned to head bone) */
  simulateHeadHair: boolean;
  simulateBeard: boolean;
  simulateMustache: boolean;
}

export interface Mesh2HairPipelineConfig {
  segmentation: SegmentationConfig;
  trace: StrandTraceConfig;
  geometry: GeometryBuildConfig;
  shader: HairShaderConfig;
}

export interface PipelineStageTimings {
  analyzeMs: number;
  segmentMs: number;
  traceMs: number;
  geometryMs: number;
  totalMs: number;
}

export interface GroomGroupStrandCounts {
  headHair: number;
  mustache: number;
  beard: number;
  stubble: number;
  eyebrows: number;
  guides: number;
}

/** Semantic UE5 / MetaHuman groom_group_id: 0=head_hair, 1=mustache, 2=beard, 3=stubble, 4=eyebrows */
export type GroomGroupId = 0 | 1 | 2 | 3 | 4;

export type GroomExportPresetId =
  | 'allHair'
  | 'scalpOnly'
  | 'facialOnly'
  | 'custom';

/**
 * Independent export-time group filter for .ABC, Blender Bundle (.JSON + .PY), .OBJ, .JSON, and .GLB.
 * Filters exported curves/meshes at serialization time without re-running segmentation or strand tracing,
 * preserving the exact generated groom silhouette in the scene.
 */
export interface GroomExportFilter {
  preset: GroomExportPresetId;
  /** groom_group_id = 0 (head_hair / scalp) */
  headHair: boolean;
  /** groom_group_id = 1 (mustache) */
  mustache: boolean;
  /** groom_group_id = 2 (beard) */
  beard: boolean;
  /** groom_group_id = 3 (stubble) */
  stubble: boolean;
  /** groom_group_id = 4 (eyebrows) */
  eyebrows: boolean;
  /** Include reconstructed head mannequin mesh in .GLB export (always false in 'scalpOnly'; never included in .abc or Blender Hair Curves) */
  includeMannequin: boolean;
}

/**
 * Shared Unreal Engine 5 Groom Export Transform applied identically to render strands (`groom_guide = 0`)
 * and simulation guides (`groom_guide = 1`) across Direct `.ABC`, Blender -> UE5 MetaHuman Bundle (`.JSON` + `.PY`),
 * `.OBJ`, `.GLB`, and the live 3D Export Preview.
 *
 * Canonical UE5 Z-Up Axis Convention (units: centimeters `cm`):
 * - `scale`: Uniform scale multiplier around the baseline head/neck pivot (`X = 0, Y = 0, Z = 150 cm`). Default `1.0`.
 * - `offsetXCm`: Translation along UE5 `+X` Forward (`+X` toward nose/face front, `-X` toward back of skull) in `cm`. Default `0`.
 * - `offsetYCm`: Translation along UE5 `+Y` Right (`+Y` toward character's right ear, `-Y` toward character's left ear) in `cm`. Default `0`.
 * - `offsetZCm`: Translation along UE5 `+Z` Up (`+Z` upward toward/above crown, `-Z` downward toward neck/floor) in `cm`. Default `0`.
 */
export interface GroomExportTransform {
  scale: number;
  offsetXCm: number;
  offsetYCm: number;
  offsetZCm: number;
}

/**
 * Live bounding box of the filtered exported curves (strands + guides) in canonical UE5 Z-Up centimeters (`cm`).
 */
export interface GroomExportBoundsCm {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  pivotZCm: number;
  curveCount: number;
  guideCount: number;
}

export interface ReferenceOverlayAdjustment {
  /** Uniform scale multiplier on top of auto ear-centres + crown alignment (default 1.0) */
  scale: number;
  /** Lateral offset in physical millimeters (+X character left / viewer right, default 0) */
  offsetXMm: number;
  /** Vertical offset in physical millimeters (+Y upward toward crown, default 0) */
  offsetYMm: number;
  /** Anterior-posterior offset in physical millimeters (+Z forward toward nose, -Z backward toward occiput, default 0) */
  offsetZMm: number;
  /** Pitch around inter-aural axis in degrees (+ tilts nose up / crown back, default 0) */
  pitchDeg: number;
  /** Yaw around cranial up axis in degrees (default 0) */
  yawDeg: number;
  /** Roll around anterior-posterior axis in degrees (default 0) */
  rollDeg: number;
}

export interface HeadAnatomicalLandmarks {
  /** Character's anatomical Left ear pinna centre (+X when forwardSignZ = +1) */
  leftEarCenter: [number, number, number];
  /** Character's anatomical Right ear pinna centre (-X when forwardSignZ = +1) */
  rightEarCenter: [number, number, number];
  /** Midpoint between left and right ear centres */
  earMidpoint: [number, number, number];
  /** Dermal cranial crown apex */
  crownApex: [number, number, number];
  /** Inter-aural span ||leftEarCenter - rightEarCenter|| in mesh units */
  earSpan: number;
  /** Vertical height from earMidpoint to crownApex along cranial up axis in mesh units */
  earToCrownHeight: number;
  /** Anterior facial forward direction sign along Z (+1 or -1) */
  forwardSignZ: 1 | -1;
  /** Scale factor from mesh native units to centimeters (100 for m, 1 for cm) */
  unitToCm: number;
}

export interface ReferenceToSourceAlignment {
  /** Final uniform scale mapping Reference LOD0 native units -> Source normalized Three.js units */
  refToSrcScale: number;
  /** Auto-computed uniform scale from ear centres & crown before user adjustment.scale */
  autoRefToSrcScale: number;
  /** 3x3 row-major orthonormal rotation matrix mapping Reference LOD0 vectors -> Source normalized vectors */
  refToSrcRotation: [
    number,
    number,
    number,
    number,
    number,
    number,
    number,
    number,
    number,
  ];
  /** Translation in Source normalized space: X_src = refToSrcScale * (R * X_ref) + T */
  refToSrcTranslation: [number, number, number];
  /** Source normalized units per 1.0 physical millimeter of the reference head */
  sourceUnitsPerMm: number;
  referenceLandmarks: HeadAnatomicalLandmarks;
  sourceLandmarks: HeadAnatomicalLandmarks;
  adjustment: ReferenceOverlayAdjustment;
}

/**
 * Baked per-root MetaHuman `LOD0` triangle + barycentric coordinate anchor set.
 * Each strand root `s` (`0..strandCount - 1`) is stored as:
 * - `triIndex = triIndices[s]` (`0..referenceTriangleCount - 1`)
 * - `wB = baryUV[s * 2]`, `wC = baryUV[s * 2 + 1]`, `wA = 1 - wB - wC`
 * allowing exact topology transfer to any compatible MetaHuman `.GLB` and destination UV interpolation.
 */
export interface ReferenceRootAnchorSet {
  referenceName: string;
  referenceMeshName: string;
  referenceTriangleCount: number;
  referenceVertexCount: number;
  /** FNV-1a hex signature over the canonical `LOD0` index buffer (`triCount * 3` indices) */
  referenceTopologyHash: string;
  /** FNV-1a hex signature over welded triangle-edge adjacency (matches compatible `LOD0` topology even across UV seam splits) */
  referenceEdgeAdjacencyHash: string;
  referenceUnitToCm: number;
  referenceLandmarks: HeadAnatomicalLandmarks;
  alignment: ReferenceToSourceAlignment;
  strandCount: number;
  pointsPerStrand: number;
  /** `LOD0` triangle index per strand (`Uint32Array` of length `strandCount`) */
  triIndices: Uint32Array;
  /** Barycentric weights `[wB, wC]` per strand (`Float32Array` of length `strandCount * 2`; `wA = 1 - wB - wC`) */
  baryUV: Float32Array;
  /** Evaluated 3D anchor position `Q_ref` on Reference `LOD0` in Reference native units (`strandCount * 3`) */
  refAnchorPositions: Float32Array;
  /** Smooth outward surface normal `N_ref` at `Q_ref` in Reference native space (`strandCount * 3`) */
  refAnchorNormals: Float32Array;
  anchoredScalpCount: number;
  createdAt: string;
}

export interface SerializedReferenceRootAnchorSet {
  format: 'mesh2hair.lod0_anchors.v1';
  referenceName: string;
  referenceMeshName: string;
  referenceTriangleCount: number;
  referenceVertexCount: number;
  referenceTopologyHash: string;
  referenceEdgeAdjacencyHash: string;
  referenceUnitToCm: number;
  referenceLandmarks: HeadAnatomicalLandmarks;
  alignment: ReferenceToSourceAlignment;
  strandCount: number;
  pointsPerStrand: number;
  anchoredScalpCount: number;
  createdAt: string;
  /** Base64-encoded packed binary buffer (28 bytes/strand: Uint32 triIndex, Float32 wB, Float32 wC, Float32x3 Q_ref, Int16x3 N_ref) */
  packedBinaryBase64: string;
}

export type TopologyCompatibilityReason =
  | 'ok'
  | 'noAnchorSet'
  | 'triangleCountMismatch'
  | 'topologyConnectivityMismatch'
  | 'anchorIndexOutOfBounds';

export interface TopologyCompatibilityResult {
  compatible: boolean;
  matchedBy: 'indexBuffer' | 'edgeAdjacency' | 'none';
  reason: TopologyCompatibilityReason;
  expectedTriangles: number;
  actualTriangles: number;
  expectedTopologyHash: string;
  actualTopologyHash: string;
  expectedAdjacencyHash: string;
  actualAdjacencyHash: string;
  message: string;
}

export interface Mesh2HairBuildOutput {
  surface: AnalyzedSurface;
  volume: SegmentedHairVolume;
  strands: TracedStrandCloud;
  hairGeometry: THREE.BufferGeometry;
  mannequinGeometry: THREE.BufferGeometry;
  timings: PipelineStageTimings;
}

