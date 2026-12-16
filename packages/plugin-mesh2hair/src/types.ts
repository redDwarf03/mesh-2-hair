import type * as THREE from 'three';
import type {
  ChaosPhysicsConfig,
  DetectedHeadArchetype,
  GroomCoordinateSpace,
  GroomExportBoundsCm,
  GroomExportFilter,
  GroomExportTransform,
  GroomGroupStrandCounts,
  GroomPhysicalExportMetrics,
  GroomSculptConfig,
  GroomSculptToolId,
  HairRootPoint,
  HeadArchetypeEvidence,
  HairShaderConfig,
  HairStylePresetId,
  ManualTriangleZoneCode,
  Mesh2HairPipelineConfig,
  PipelineRunOptions,
  PipelineStageTimings,
  ReferenceOverlayAdjustment,
  ResolvedFacialHairMode,
  ResolvedGenerationMethod,
  ResolvedHairstyleType,
  SemanticZonePresenceFlags,
  SemanticZoneTriangleCounts,
  SerializedHairCurveDocument,
  SerializedReferenceRootAnchorSet,
  StrandSculptSnapshot,
  TargetImportFrame,
  TopologyCompatibilityResult,
  UnfittedExportFrame,
} from './mesh2hair';

export type WizardStepId =
  | 'model'
  | 'semantics'
  | 'shape'
  | 'export'
  | 'simulation';

export type ExportDestinationId = 'unreal' | 'blender';

export type TargetFitStatus =
  | 'unfitted'
  | 'fitting'
  | 'fitted'
  | 'stale'
  | 'failed';

export type TargetFitFailureKind =
  | 'none'
  | 'noScalp'
  | 'highResidual'
  | 'parse'
  | 'missingReference'
  | 'topologyMismatch';

export type ExampleModelId = 'tripoMale' | 'femaleLong';

export interface ExampleModelAsset {
  id: ExampleModelId;
  url: string;
  name: string;
}

export type ViewDisplayMode =
  | 'converted'
  | 'split'
  | 'hairOnly'
  | 'original';

export type BaseMeshVisibility = 'full' | 'faceOnly' | 'hidden';

export interface SemanticBrushConfig {
  enabled: boolean;
  /** 1..5 = groom_group_id 0..4, 0 = force skin/exclude, -1 = restore auto */
  targetZoneCode: ManualTriangleZoneCode;
  /** World-space brush radius (0.02..0.24 in 1.8m normalized portrait units) */
  radius: number;
  /** Mirror brush strokes across anatomical head X-symmetry plane */
  mirrorX: boolean;
}

export interface SculptOverlayState {
  visible: boolean;
  tool: GroomSculptToolId;
  x: number;
  y: number;
  radiusPx: number;
  invert: boolean;
  isCutting: boolean;
  cutStartX: number;
  cutStartY: number;
  cutEndX: number;
  cutEndY: number;
}

export interface HairViewportSettings {
  displayMode: ViewDisplayMode;
  baseMeshVisibility: BaseMeshVisibility;
  /** -0.65..0.65 world X split plane position when displayMode === 'split' */
  splitPosition: number;
  /** Show chroma-keyed bust + despilled remaining hair on Step 01 instead of raw green GLB */
  showKeyedPreview?: boolean;
  showSemanticZones: boolean;
  showMacroLocks: boolean;
  showGrowthZone: boolean;
  showFlowGuides: boolean;
  showGrid: boolean;
  sunAzimuth: number;
  sunElevation: number;
}

export interface TargetHeadSummary {
  name: string;
  triangleCount: number;
  scalpTriangleCount: number;
  hasMeshUVs: boolean;
  detectedUnit: 'm' | 'cm';
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  topologyHash?: string;
}

export interface ReferenceHeadSummary {
  name: string;
  meshName: string;
  triangleCount: number;
  vertexCount: number;
  hasMeshUVs: boolean;
  detectedUnit: 'm' | 'cm';
  topologyHash: string;
  anchoredScalpCount: number;
  totalStrands: number;
  isPersistedAnchorsOnly: boolean;
}

export interface ExportPreviewConfig {
  enabled: boolean;
  showGuides: boolean;
  showTargetHead?: boolean;
  compareSource?: boolean;
  targetImportFrame?: TargetImportFrame;
  transform: GroomExportTransform;
  filter: GroomExportFilter;
}

export interface BlenderMetaHumanZipResult {
  blob: Blob;
  zipFilename: string;
  jsonFilename: string;
  pyFilename: string;
  abcFilename: string;
}

export interface HairStats {
  modelName: string;
  hasHairGenerated: boolean;
  sourceTriangles: number;
  hairRegionTriangles: number;
  generatedStrands: number;
  deletedStrands: number;
  hasSculptEdits: boolean;
  generatedTriangles: number;
  hasChromaKeyHead: boolean;
  detectedArchetype: DetectedHeadArchetype;
  resolvedArchetype: DetectedHeadArchetype;
  archetypeEvidence: HeadArchetypeEvidence;
  resolvedHairstyle: ResolvedHairstyleType;
  resolvedFacialHair: ResolvedFacialHairMode;
  detectedHairstyle: ResolvedHairstyleType;
  detectedFacialHair: ResolvedFacialHairMode;
  detectedZones: SemanticZonePresenceFlags;
  resolvedZones: SemanticZonePresenceFlags;
  zoneTriangleCounts: SemanticZoneTriangleCounts;
  groomStrandCounts: GroomGroupStrandCounts;
  resolvedGenerationMethod: ResolvedGenerationMethod;
  macroLockCount: number;
  manualStrokeCount: number;
  overriddenTriangleCount: number;
  hairRootPoints: HairRootPoint[];
  isCustomRootPoints: boolean;
  timings: PipelineStageTimings;
}

export interface Mesh2HairPluginHistorySlice {
  config: Mesh2HairPipelineConfig;
  activePreset: HairStylePresetId;
  physics: ChaosPhysicsConfig;
  manualOverrides: Int8Array | null;
  sculptSnapshot: StrandSculptSnapshot | null;
  referenceOverlayAdjustment?: ReferenceOverlayAdjustment;
}

export interface Mesh2HairPluginCallbacks {
  onStatsChange: (stats: HairStats) => void;
  onManualBrushChange?: (
    strokeCount: number,
    overriddenTriangles: number
  ) => void;
  onBrushCommit?: (overrides: Int8Array | null) => void;
  onSculptCommit?: (snapshot: StrandSculptSnapshot | null) => void;
  onSculptOverlayChange?: (overlay: SculptOverlayState) => void;
  onRootPointsCommit?: (points: HairRootPoint[] | null) => void;
  onRootEditSelectionChange?: (selectedIndex: number) => void;
  /**
   * Progress (`0..1`) of a strand regeneration running in the background, `0` while one waits
   * for the hair steps (they were left during it, or an update made outside them left the shown
   * strands stale), or `null` once none is pending: reported after the result is committed and
   * shown, or when it was cancelled by a newer config or has failed.
   */
  onStrandGenerationProgress?: (progress: number | null) => void;
}

export interface Mesh2HairPipelineUpdateOptions extends PipelineRunOptions {
  /**
   * On the hair steps, regenerate (segmentation included) a few milliseconds at a time between
   * browser tasks instead of blocking the main thread; elsewhere the update runs synchronously as
   * before, and a strand regeneration it calls for waits for the hair steps. The result replaces
   * what is shown only once complete; a newer update cancels the pending one, and leaving the
   * hair steps postpones it until they are shown again. Sculpt restores and resets asked for
   * meanwhile apply to the regenerated strands (kept by an update that traces the same strands,
   * dropped by one that traces others); a reset is reported to `onSculptCommit` when asked for.
   */
  inBackground?: boolean;
}

export interface Mesh2HairPluginController {
  setWizardStep(step: WizardStepId): void;
  updatePipelineConfig(
    nextConfig: Mesh2HairPipelineConfig,
    options?: Mesh2HairPipelineUpdateOptions
  ): void;
  updateShaderOnly(shaderConfig: HairShaderConfig): void;
  applyViewportSettings(settings: HairViewportSettings): void;
  setSemanticBrushConfig(brush: SemanticBrushConfig): void;
  setGroomSculptConfig(sculpt: GroomSculptConfig): void;
  setRootEditMode(enabled: boolean): void;
  selectRootPoint(index: number): void;
  addRootPoint(pos?: HairRootPoint): void;
  deleteSelectedRootPoint(): void;
  applyStrandSculptSnapshot(snapshot: StrandSculptSnapshot | null): void;
  resetSculptEdits(): void;
  /**
   * Completes a pending background regeneration, or runs one postponed by leaving the hair steps,
   * now, synchronously, and applies it (for saves, which must match the current config).
   */
  finishPendingRegeneration(): void;
  undoBrushStroke(): boolean;
  clearBrushStrokes(): void;
  getManualOverridesSnapshot(): Int8Array | null;
  applyManualOverridesSnapshot(snapshot: Int8Array | null): void;
  updatePhysicsConfig(nextPhysics: ChaosPhysicsConfig): void;
  triggerPhysicsImpulse(): void;
  resetPhysicsState(): void;
  loadReferenceHeadFromFile(file: File): Promise<ReferenceHeadSummary>;
  loadReferenceHeadFromBytes(
    bytes: ArrayBuffer | Uint8Array,
    name: string,
    adjustment?: Partial<ReferenceOverlayAdjustment> | null
  ): Promise<ReferenceHeadSummary>;
  setReferenceHeadObject(
    rawRoot: THREE.Object3D | null,
    name?: string,
    adjustment?: Partial<ReferenceOverlayAdjustment> | null
  ): ReferenceHeadSummary | null;
  useTargetHeadAsReference(): ReferenceHeadSummary | null;
  useReferenceHeadAsTarget(): TargetHeadSummary | null;
  clearReferenceHead(): void;
  getReferenceHeadSummary(): ReferenceHeadSummary | null;
  getReferenceHeadBytes(): Uint8Array | null;
  setReferenceOverlayVisible(visible: boolean): void;
  isReferenceOverlayVisible(): boolean;
  previewReferenceOverlayAdjustment(
    adjustment: Partial<ReferenceOverlayAdjustment> | null
  ): void;
  setReferenceOverlayAdjustment(
    adjustment: Partial<ReferenceOverlayAdjustment> | null
  ): ReferenceHeadSummary | null;
  getReferenceOverlayAdjustment(): ReferenceOverlayAdjustment;
  getSerializedReferenceAnchors(): SerializedReferenceRootAnchorSet | null;
  setSerializedReferenceAnchors(
    doc: SerializedReferenceRootAnchorSet | null
  ): ReferenceHeadSummary | null;
  getTopologyCompatibility(): TopologyCompatibilityResult | null;
  loadTargetHeadFromFile(file: File): Promise<TargetHeadSummary>;
  setTargetHeadObject(
    rawRoot: THREE.Object3D | null,
    name?: string
  ): TargetHeadSummary | null;
  clearTargetHead(): void;
  getTargetHeadSummary(): TargetHeadSummary | null;
  setTargetImportFrame(frame: TargetImportFrame): void;
  getTargetImportFrame(): TargetImportFrame;
  /** Placement of unfitted exports: approximate MetaHuman scale (default) or the source `.GLB` frame */
  setUnfittedExportFrame(frame: UnfittedExportFrame): void;
  getUnfittedExportFrame(): UnfittedExportFrame;
  setExportPreview(config: ExportPreviewConfig): void;
  getExportBoundsCm(
    exportFilter?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null
  ): GroomExportBoundsCm | null;
  getPhysicalExportMetrics(
    exportFilter?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null
  ): GroomPhysicalExportMetrics | null;
  exportHairGLB(
    filterOrIncludeMannequin?: boolean | GroomExportFilter,
    exportTransform?: Partial<GroomExportTransform> | null
  ): Promise<Blob>;
  exportCurvesJSON(
    coordinateSpace?: GroomCoordinateSpace,
    exportFilter?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null
  ): SerializedHairCurveDocument;
  exportBlenderCurvesOBJ(
    coordinateSpace?: GroomCoordinateSpace,
    exportFilter?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null
  ): string;
  exportBlenderMetaHumanScript(
    jsonFilename: string,
    abcFilename: string,
    locale?: 'en' | 'ru',
    exportFilter?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null
  ): string;
  exportBlenderMetaHumanZip(options?: {
    locale?: 'en' | 'ru';
    coordinateSpace?: GroomCoordinateSpace;
    exportFilter?: GroomExportFilter | readonly number[] | null;
    exportTransform?: Partial<GroomExportTransform> | null;
    unfittedLabel?: boolean;
  }): BlenderMetaHumanZipResult;
  exportGroomAlembic(
    coordinateSpace?: GroomCoordinateSpace,
    exportFilter?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null
  ): Blob;
}
