import * as THREE from 'three';
import { createDefaultPipelineConfig } from './presets';
import {
  collectRenderAndGuideStrands,
  computeGroomExportBoundsInUE5Cm,
  computeGroomPhysicalExportMetrics,
  serializeStrandCloudToAlembicBlob,
} from './alembicExporter';
import {
  DEFAULT_TARGET_IMPORT_FRAME,
  buildPhysicalExportPreviewGuidesGeometry,
  buildPhysicalExportPreviewHairGeometry,
  buildUnifiedGroomExportPayload,
  type GroomPhysicalExportMetrics,
  type UnifiedGroomExportPayload,
} from './groomExportContract';
import {
  type BlenderBundleFileNames,
  type SerializedHairCurveDocument,
  buildBlenderMetaHumanPythonScript,
  resolveBlenderBundleFilenames,
  resolveExportAllowedGroupIds,
  sanitizeUnfittedExportFrame,
  serializeStrandCloudToBlenderOBJ,
  serializeStrandCloudToJSON,
} from './serializers';
import { buildZipArchive } from './zipBundler';
import type { ProgressSteps } from './incremental';
import { runStepsToCompletion, scaleStepProgress } from './incremental';
import { extractIntermediateSurface } from './stages/1_surfaceExtractor';
import { solveSurfaceFlowField } from './stages/2_flowFieldSolver';
import { segmentHairVolumeSteps } from './stages/3_regionSegmenter';
import { traceStrandCloudSteps } from './stages/4_strandTracer';
import {
  buildFlowGuideLinesGeometry,
  buildHairBufferGeometry,
  buildHairBufferGeometrySteps,
} from './stages/5_geometryBuilder';
import {
  captureStrandSculptSnapshot,
  restoreStrandSculptSnapshot,
  restoreStrandSculptSnapshotSteps,
} from './groom/StrandSculptEngine';
import {
  type CanonicalLod0HeadMesh,
  type TargetHeadSurface,
  bakeReferenceLod0RootAnchors,
  computeReferenceToSourceAlignment,
  createDefaultReferenceOverlayAdjustment,
  deserializeReferenceRootAnchorSet,
  extractCanonicalLod0HeadMesh,
  extractTargetHeadSurface,
  sanitizeReferenceOverlayAdjustment,
  serializeReferenceRootAnchorSet,
  verifyTargetHeadTopology,
} from './targetFitting';
import type {
  AnalyzedSurface,
  GeometryBuildConfig,
  GroomCoordinateSpace,
  GroomExportBoundsCm,
  GroomExportFilter,
  GroomExportTransform,
  Mesh2HairBuildOutput,
  Mesh2HairPipelineConfig,
  ReferenceOverlayAdjustment,
  ReferenceRootAnchorSet,
  ReferenceToSourceAlignment,
  SegmentationConfig,
  SegmentedHairVolume,
  SerializedReferenceRootAnchorSet,
  SourceMeshFrame,
  StrandSculptSnapshot,
  StrandTraceConfig,
  TargetImportFrame,
  TopologyCompatibilityResult,
  TracedStrandCloud,
  UnfittedExportFrame,
} from './types';

function buildSegmentationCacheKey(cfg: SegmentationConfig): string {
  return [
    cfg.characterArchetype ?? 'auto',
    cfg.hairstyleType ?? 'auto',
    cfg.facialHairMode ?? 'auto',
    cfg.enableScalpHair ?? 'auto',
    cfg.enableMustache ?? 'auto',
    cfg.enableBeard ?? 'auto',
    cfg.enableStubble ?? 'auto',
    cfg.enableEyebrows ?? 'auto',
    (cfg.templeUnderlayerFill ?? 0.85).toFixed(4),
    cfg.useChromaKey ?? true ? 'ck1' : 'ck0',
    cfg.regionMode ?? '',
    cfg.chromaThreshold.toFixed(4),
    (cfg.chromaSpillSuppression ?? 0.92).toFixed(4),
    (cfg.useAccessoryKey ?? true) ? 'ak1' : 'ak0',
    (cfg.accessoryThreshold ?? 0.16).toFixed(4),
    cfg.customRootPoints && cfg.customRootPoints.length > 0
      ? cfg.customRootPoints
          .map((p) => `${p[0].toFixed(4)},${p[1].toFixed(4)},${p[2].toFixed(4)}`)
          .join(';')
      : 'autoRoots',
    cfg.manualOverrideVersion ?? 0,
    cfg.customFilter ? 'custom' : 'std',
  ].join('|');
}

function buildTraceCacheKey(cfg: StrandTraceConfig): string {
  return [
    cfg.generationMethod ?? 'auto',
    cfg.seed,
    Math.round(cfg.strandCount),
    cfg.strandLength.toFixed(4),
    Math.round(cfg.segments),
    (cfg.rootDepth ?? 0.88).toFixed(4),
    (cfg.volumeFill ?? 0.78).toFixed(4),
    cfg.autoCleanInterior ?? true ? 'ic1' : 'ic0',
    (cfg.underfillRefinement ?? 0).toFixed(4),
    (cfg.scalpUnderlayerRatio ?? 0.3).toFixed(4),
    (cfg.rootShingling ?? 0.82).toFixed(4),
    cfg.silhouetteLock.toFixed(4),
    cfg.clumping.toFixed(4),
    (cfg.lockRoundness ?? 0.64).toFixed(4),
    (cfg.lockInternalDisarray ?? 0.52).toFixed(4),
    (cfg.lockRootLift ?? 0.45).toFixed(4),
    Math.round(cfg.mustacheStrandCount ?? 3800),
    (cfg.mustacheLengthScale ?? 1.0).toFixed(4),
    (cfg.mustacheWidthScale ?? 1.0).toFixed(4),
    (cfg.mustacheExitAngleDeg ?? 14.5).toFixed(2),
    (cfg.mustacheWingSweep ?? 0.55).toFixed(4),
    (cfg.mustacheLayerFill ?? 0.82).toFixed(4),
    (cfg.mustacheDensityScale ?? 1.0).toFixed(4),
    Math.round(cfg.beardStrandCount ?? 2600),
    (cfg.beardLengthScale ?? 1.0).toFixed(4),
    (cfg.beardWidthScale ?? 1.0).toFixed(4),
    (cfg.beardWaveAmount ?? 0.22).toFixed(4),
    (cfg.beardSilhouetteLock ?? 0.8).toFixed(4),
    Math.round(cfg.stubbleStrandCount ?? 3200),
    (cfg.stubbleLengthScale ?? 1.0).toFixed(4),
    (cfg.stubbleWidthScale ?? 1.0).toFixed(4),
    Math.round(cfg.eyebrowStrandCount ?? 950),
    (cfg.eyebrowLengthScale ?? 1.0).toFixed(4),
    (cfg.eyebrowWidthScale ?? 1.0).toFixed(4),
    cfg.curlAmount.toFixed(4),
    cfg.curlFrequency.toFixed(4),
    cfg.tipFlyaways.toFixed(4),
    cfg.textureMode,
    cfg.textureFlowWeight.toFixed(4),
  ].join('|');
}

export interface PipelineRunOptions {
  forceSegment?: boolean;
  forceTrace?: boolean;
}

/**
 * Thrown when a time-sliced run ({@link Mesh2HairPipeline.runSteps} or
 * {@link Mesh2HairPipeline.commitPreparedRun}) finishes after a newer run, a new source, a
 * re-segmentation or `dispose()`: its result is dropped and never committed.
 */
export class PipelineRunSupersededError extends Error {
  constructor() {
    super('Mesh2HairPipeline run superseded by a newer pipeline change.');
    this.name = 'PipelineRunSupersededError';
  }
}

/**
 * Stateful, incremental 6-stage Mesh-to-Hair Pipeline Orchestrator.
 *
 * Caches intermediate representations (`AnalyzedSurface`, `SegmentedHairVolume`, `TracedStrandCloud`)
 * so upstream stages are skipped automatically when only downstream parameters (such as ribbon profile,
 * strand width, or GPU shader properties) change.
 */
/** Share of {@link Mesh2HairPipeline.prepareRunSteps} progress spent tracing strands. */
const PREPARE_TRACE_PROGRESS_SHARE = 0.85;

interface StagedSegmentation {
  volume: SegmentedHairVolume;
  mannequinGeometry: THREE.BufferGeometry;
  segKey: string;
  segmentMs: number;
}

/**
 * A run computed by {@link Mesh2HairPipeline.prepareRunSteps} and not committed yet: the pipeline
 * still holds its previous volume and strands.
 */
export interface PreparedPipelineRun {
  /** The volume, strands and geometry the run shows once committed. */
  readonly volume: SegmentedHairVolume;
  strands: TracedStrandCloud;
  readonly mannequinGeometry: THREE.BufferGeometry;
  /** Set by {@link Mesh2HairPipeline.buildPreparedGeometrySteps}. */
  hairGeometry: THREE.BufferGeometry | null;
  readonly token: number;
  readonly segmentation: StagedSegmentation | null;
  readonly traced: {
    untouchedSculptSnapshot: StrandSculptSnapshot;
    traceKey: string;
    traceMs: number;
  } | null;
  /** `strands` is a staged copy of the committed strands with a sculpt snapshot restored. */
  sculptedCopy: boolean;
  geometryMs: number;
  readonly totalStart: number;
}

/** Copies every typed array of a strand cloud. */
function cloneStrandCloud(cloud: TracedStrandCloud): TracedStrandCloud {
  const copy = { ...cloud } as Record<string, unknown>;
  for (const [key, value] of Object.entries(cloud)) {
    if (ArrayBuffer.isView(value)) {
      copy[key] = (value as unknown as { slice(): unknown }).slice();
    }
  }
  return copy as unknown as TracedStrandCloud;
}

export class Mesh2HairPipeline {
  private surface: AnalyzedSurface | null = null;
  private volume: SegmentedHairVolume | null = null;
  private strands: TracedStrandCloud | null = null;
  private untouchedSculptSnapshot: StrandSculptSnapshot | null = null;
  private mannequinGeometry: THREE.BufferGeometry | null = null;
  private targetHead: TargetHeadSurface | null = null;
  private targetImportFrame: TargetImportFrame = DEFAULT_TARGET_IMPORT_FRAME;
  private unfittedExportFrame: UnfittedExportFrame = 'metaHumanApprox';
  private referenceHead: CanonicalLod0HeadMesh | null = null;
  private referenceOverlayAdjustment: ReferenceOverlayAdjustment =
    createDefaultReferenceOverlayAdjustment();
  private referenceAlignment: ReferenceToSourceAlignment | null = null;
  private referenceAnchors: ReferenceRootAnchorSet | null = null;

  private lastSegKey = '';
  private lastTraceKey = '';
  /** Bumped by every change a running `runSteps` generator must not overwrite (see `runSteps`). */
  private runToken = 0;

  private lastAnalyzeMs = 0;
  private lastSegmentMs = 0;
  private lastTraceMs = 0;

  /**
   * Loads & analyzes a Three.js Object3D (Stages 1 & 2):
   * normalizes scale, extracts & despills embedded UV textures, welds topology,
   * and solves smoothed proxy normals + 3D ridge & 2D painted texture flow fields.
   */
  public setSource(
    rawRoot: THREE.Object3D,
    name = 'model',
    targetHeight = 1.8
  ): AnalyzedSurface {
    const t0 = performance.now();
    const intermediate = extractIntermediateSurface(rawRoot, name, targetHeight);
    const analyzed = solveSurfaceFlowField(intermediate);
    this.lastAnalyzeMs = performance.now() - t0;

    this.disposeMannequin();
    this.runToken++;
    this.surface = analyzed;
    this.volume = null;
    this.strands = null;
    this.untouchedSculptSnapshot = null;
    this.referenceAlignment = this.referenceHead
      ? computeReferenceToSourceAlignment(
          this.referenceHead,
          analyzed,
          null,
          this.referenceOverlayAdjustment
        )
      : null;
    this.referenceAnchors = null;
    this.lastSegKey = '';
    this.lastTraceKey = '';

    return analyzed;
  }

  public hasSource(): boolean {
    return this.surface !== null;
  }

  public getSurface(): AnalyzedSurface | null {
    return this.surface;
  }

  public getVolume(): SegmentedHairVolume | null {
    return this.volume;
  }

  public getStrandCloud(): TracedStrandCloud | null {
    return this.strands;
  }

  public getUntouchedSculptSnapshot(): StrandSculptSnapshot | null {
    return this.untouchedSculptSnapshot;
  }

  public restoreSculptSnapshot(snapshot: StrandSculptSnapshot | null): boolean {
    if (!this.strands) return false;
    const target = snapshot ?? this.untouchedSculptSnapshot;
    if (!target) return false;
    const ok = restoreStrandSculptSnapshot(this.strands, target);
    if (ok) {
      if (this.referenceHead && this.surface) {
        this.rebakeReferenceAnchors();
      } else if (
        this.referenceAnchors &&
        this.referenceAnchors.strandCount !== this.strands.strandCount
      ) {
        this.referenceAnchors = null;
      }
    }
    return ok;
  }

  /**
   * Attaches or clears a custom Reference MetaHuman `LOD0` Head `.GLB` (`metahuman-head.glb`),
   * aligns it to the SOURCE mannequin via bilateral ear centres and crown, and bakes per-root
   * `(LOD0 triangleIndex, barycentricWeights)` anchors whenever traced strands exist.
   */
  public setReferenceHead(
    rawRoot: THREE.Object3D | null,
    name = 'metahuman-head.glb',
    adjustment?: Partial<ReferenceOverlayAdjustment> | null
  ): CanonicalLod0HeadMesh | null {
    if (adjustment !== undefined) {
      this.referenceOverlayAdjustment =
        sanitizeReferenceOverlayAdjustment(adjustment);
    }
    if (!rawRoot) {
      this.referenceHead = null;
      this.referenceAlignment = null;
      this.referenceAnchors = null;
      return null;
    }
    this.referenceHead = extractCanonicalLod0HeadMesh(rawRoot, name);
    this.refreshReferenceAlignmentAndAnchors();
    return this.referenceHead;
  }

  public getReferenceHead(): CanonicalLod0HeadMesh | null {
    return this.referenceHead;
  }

  public setReferenceOverlayAdjustment(
    adjustment: Partial<ReferenceOverlayAdjustment> | null
  ): ReferenceToSourceAlignment | null {
    this.referenceOverlayAdjustment =
      sanitizeReferenceOverlayAdjustment(adjustment);
    this.refreshReferenceAlignmentAndAnchors();
    return this.referenceAlignment;
  }

  public getReferenceOverlayAdjustment(): ReferenceOverlayAdjustment {
    return { ...this.referenceOverlayAdjustment };
  }

  public getReferenceAlignment(): ReferenceToSourceAlignment | null {
    return this.referenceAlignment;
  }

  public rebakeReferenceAnchors(): ReferenceRootAnchorSet | null {
    this.refreshReferenceAlignmentAndAnchors();
    return this.referenceAnchors;
  }

  public getReferenceAnchors(): ReferenceRootAnchorSet | null {
    return this.referenceAnchors;
  }

  public setSerializedReferenceAnchors(
    doc: SerializedReferenceRootAnchorSet | null
  ): ReferenceRootAnchorSet | null {
    if (!doc) {
      if (!this.referenceHead) {
        this.referenceAnchors = null;
        this.referenceAlignment = null;
      }
      return null;
    }
    const restored = deserializeReferenceRootAnchorSet(doc);
    if (this.strands && restored.strandCount !== this.strands.strandCount) {
      if (this.referenceHead && this.surface) {
        this.referenceOverlayAdjustment = sanitizeReferenceOverlayAdjustment(
          restored.alignment.adjustment
        );
        this.refreshReferenceAlignmentAndAnchors();
        return this.referenceAnchors;
      }
      return null;
    }
    this.referenceAnchors = restored;
    this.referenceAlignment = restored.alignment;
    this.referenceOverlayAdjustment = sanitizeReferenceOverlayAdjustment(
      restored.alignment.adjustment
    );
    return restored;
  }

  public getSerializedReferenceAnchors(): SerializedReferenceRootAnchorSet | null {
    if (!this.referenceAnchors) return null;
    return serializeReferenceRootAnchorSet(this.referenceAnchors);
  }

  public verifyCurrentTargetTopology(): TopologyCompatibilityResult | null {
    if (!this.targetHead) return null;
    const anchorOrRef: ReferenceRootAnchorSet | null =
      this.referenceAnchors ??
      (this.referenceHead && this.referenceAlignment
        ? {
            referenceName: this.referenceHead.name,
            referenceMeshName: this.referenceHead.meshName,
            referenceTriangleCount: this.referenceHead.triangleCount,
            referenceVertexCount: this.referenceHead.vertexCount,
            referenceTopologyHash: this.referenceHead.indexBufferHash,
            referenceEdgeAdjacencyHash: this.referenceHead.edgeAdjacencyHash,
            referenceUnitToCm: this.referenceHead.unitToCm,
            referenceLandmarks: this.referenceHead.landmarks,
            alignment: this.referenceAlignment,
            strandCount: 0,
            pointsPerStrand: 0,
            triIndices: new Uint32Array(0),
            baryUV: new Float32Array(0),
            refAnchorPositions: new Float32Array(0),
            refAnchorNormals: new Float32Array(0),
            anchoredScalpCount: 0,
            createdAt: '',
          }
        : null);
    return verifyTargetHeadTopology(anchorOrRef, this.targetHead.canonicalLod0);
  }

  private refreshReferenceAlignmentAndAnchors(): void {
    if (!this.referenceHead || !this.surface) {
      if (!this.referenceHead && !this.referenceAnchors) {
        this.referenceAlignment = null;
      }
      return;
    }
    this.referenceAlignment = computeReferenceToSourceAlignment(
      this.referenceHead,
      this.surface,
      this.volume,
      this.referenceOverlayAdjustment
    );
    if (this.strands) {
      this.referenceAnchors = bakeReferenceLod0RootAnchors(
        this.strands,
        this.referenceHead,
        this.referenceAlignment
      );
    } else {
      this.referenceAnchors = null;
    }
  }

  /**
   * Attaches or clears a lightweight MetaHuman / custom Target Head `.GLB` (`Object3D`)
   * in its untouched native coordinates (zero re-centering or re-normalization) for scalp root
   * snapping, `FLOAT2` `groom_root_uv` interpolation, preview, and unified `.ABC` / Blender Bundle export.
   */
  public setTargetHead(
    rawRoot: THREE.Object3D | null,
    name = 'target-head.glb',
    targetImportFrame?: TargetImportFrame
  ): TargetHeadSurface | null {
    if (targetImportFrame) {
      this.targetImportFrame = targetImportFrame;
    }
    if (!rawRoot) {
      this.targetHead = null;
      return null;
    }
    this.targetHead = extractTargetHeadSurface(rawRoot, name);
    return this.targetHead;
  }

  public getTargetHead(): TargetHeadSurface | null {
    return this.targetHead;
  }

  public setTargetImportFrame(frame: TargetImportFrame): void {
    this.targetImportFrame = frame;
  }

  public getTargetImportFrame(): TargetImportFrame {
    return this.targetImportFrame;
  }

  /**
   * Chooses where unfitted exports (no Target `.GLB`) are placed: the heuristic MetaHuman calibration
   * (`'metaHumanApprox'`, default) or the source `.GLB` frame (`'sourceMesh'`: inverse of the import normalization).
   */
  public setUnfittedExportFrame(frame: UnfittedExportFrame): void {
    this.unfittedExportFrame = sanitizeUnfittedExportFrame(frame);
  }

  public getUnfittedExportFrame(): UnfittedExportFrame {
    return this.unfittedExportFrame;
  }

  /** Source normalization to invert for unfitted exports, or `null` for the MetaHuman heuristic. */
  public getUnfittedSourceMeshFrame(): SourceMeshFrame | null {
    if (this.unfittedExportFrame !== 'sourceMesh' || !this.surface) return null;
    return {
      normalizationScale: this.surface.normalizationScale,
      normalizationOffset: [
        this.surface.normalizationOffset[0],
        this.surface.normalizationOffset[1],
        this.surface.normalizationOffset[2],
      ],
    };
  }

  public buildUnifiedExportPayload(
    geoConfig: GeometryBuildConfig,
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null,
    targetImportFrame?: TargetImportFrame
  ): UnifiedGroomExportPayload | null {
    if (!this.strands) return null;
    return buildUnifiedGroomExportPayload(this.strands, {
      volume: this.volume,
      targetHead: this.targetHead,
      referenceAnchors: this.referenceAnchors,
      targetImportFrame: targetImportFrame ?? this.targetImportFrame,
      sourceMeshFrame: this.getUnfittedSourceMeshFrame(),
      allowedGroups,
      exportTransform,
      baseStrandWidth: geoConfig.strandWidth,
      facialStrandWidth: geoConfig.facialStrandWidth,
      physicalFiberDiameterMm: geoConfig.physicalFiberDiameterMm,
      tipTaperPower: geoConfig.tipTaperPower ?? 0.68,
    });
  }

  public buildPhysicalExportPreviewGeometries(
    geoConfig: GeometryBuildConfig,
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null,
    targetImportFrame?: TargetImportFrame
  ): {
    hairGeometry: THREE.BufferGeometry;
    guidesGeometry: THREE.BufferGeometry;
    payload: UnifiedGroomExportPayload;
  } | null {
    const payload = this.buildUnifiedExportPayload(
      geoConfig,
      allowedGroups,
      exportTransform,
      targetImportFrame
    );
    if (!payload) return null;
    return {
      hairGeometry: buildPhysicalExportPreviewHairGeometry(payload),
      guidesGeometry: buildPhysicalExportPreviewGuidesGeometry(payload),
      payload,
    };
  }

  public getPhysicalExportMetrics(
    geoConfig: GeometryBuildConfig,
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null,
    targetImportFrame?: TargetImportFrame
  ): GroomPhysicalExportMetrics | null {
    if (!this.strands) return null;
    return computeGroomPhysicalExportMetrics(this.strands, {
      volume: this.volume,
      targetHead: this.targetHead,
      referenceAnchors: this.referenceAnchors,
      targetImportFrame: targetImportFrame ?? this.targetImportFrame,
      sourceMeshFrame: this.getUnfittedSourceMeshFrame(),
      allowedGroups,
      exportTransform,
      baseStrandWidth: geoConfig.strandWidth,
      facialStrandWidth: geoConfig.facialStrandWidth,
      physicalFiberDiameterMm: geoConfig.physicalFiberDiameterMm,
      tipTaperPower: geoConfig.tipTaperPower ?? 0.68,
    });
  }

  public buildCleanExportGeometry(
    geoConfig: GeometryBuildConfig,
    allowedGroups?: GroomExportFilter | readonly number[] | null
  ): THREE.BufferGeometry {
    if (!this.strands) return new THREE.BufferGeometry();
    return buildHairBufferGeometry(this.strands, geoConfig, {
      skipInactive: true,
      allowedGroupIds: resolveExportAllowedGroupIds(allowedGroups),
    });
  }

  /**
   * Builds a `THREE.LineSegments` geometry for the exported simulation guide curves (`groom_guide = 1`)
   * matching the active `allowedGroups` filter so render strands and guides can be previewed together
   * under the shared UE5 Export Transform.
   */
  public buildExportGuideLinesGeometry(
    allowedGroups?: GroomExportFilter | readonly number[] | null
  ): THREE.BufferGeometry {
    const geo = new THREE.BufferGeometry();
    if (!this.strands) return geo;
    const allowedSet = resolveExportAllowedGroupIds(allowedGroups);
    const { guideIndices } = collectRenderAndGuideStrands(
      this.strands,
      allowedSet
    );
    const P = this.strands.pointsPerStrand;
    if (guideIndices.length === 0 || P < 2) return geo;

    const segsPerGuide = P - 1;
    const totalVerts = guideIndices.length * segsPerGuide * 2;
    const positions = new Float32Array(totalVerts * 3);
    const colors = new Float32Array(totalVerts * 3);
    const srcPos = this.strands.positions;

    let dst = 0;
    for (let g = 0; g < guideIndices.length; g++) {
      const s = guideIndices[g];
      const sBase = s * P * 3;
      for (let p = 0; p < segsPerGuide; p++) {
        const t0 = p / segsPerGuide;
        const t1 = (p + 1) / segsPerGuide;
        const i0 = sBase + p * 3;
        const i1 = sBase + (p + 1) * 3;

        positions[dst] = srcPos[i0];
        positions[dst + 1] = srcPos[i0 + 1];
        positions[dst + 2] = srcPos[i0 + 2];
        // Root-to-tip gradient: bright cyan-teal at root -> warm amber-gold at tip
        colors[dst] = 0.16 + t0 * 0.82;
        colors[dst + 1] = 0.86 - t0 * 0.18;
        colors[dst + 2] = 0.96 - t0 * 0.74;
        dst += 3;

        positions[dst] = srcPos[i1];
        positions[dst + 1] = srcPos[i1 + 1];
        positions[dst + 2] = srcPos[i1 + 2];
        colors[dst] = 0.16 + t1 * 0.82;
        colors[dst + 1] = 0.86 - t1 * 0.18;
        colors[dst + 2] = 0.96 - t1 * 0.74;
        dst += 3;
      }
    }

    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return geo;
  }

  /**
   * Computes live UE5 Z-Up (`cm`) bounding box of the filtered exported strands & guides.
   */
  public computeUE5ExportBoundsCm(
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null,
    targetImportFrame?: TargetImportFrame
  ): GroomExportBoundsCm | null {
    if (!this.strands) return null;
    return computeGroomExportBoundsInUE5Cm(
      this.strands,
      this.volume,
      allowedGroups,
      exportTransform,
      this.targetHead,
      targetImportFrame ?? this.targetImportFrame,
      this.referenceAnchors,
      this.getUnfittedSourceMeshFrame()
    );
  }

  /**
   * Runs ONLY Stage 3 (Semantic Zone & Volume Segmentation + Base Mannequin shell)
   * without tracing any 3D hair strands or building hair ribbon geometry (used on Steps 1 & 2).
   */
  public runSegmentation(
    segConfig: SegmentationConfig,
    options: { forceSegment?: boolean } = {}
  ): {
    surface: AnalyzedSurface;
    volume: SegmentedHairVolume;
    mannequinGeometry: THREE.BufferGeometry;
    didResegment: boolean;
    timings: Mesh2HairBuildOutput['timings'];
  } {
    if (!this.surface) {
      throw new Error(
        'Mesh2HairPipeline.runSegmentation() called before setSource(object3d).'
      );
    }

    const totalStart = performance.now();
    const needsSegment = this.needsSegmentation(segConfig, options);

    let segmentMs = 0;
    if (needsSegment) {
      const staged = runStepsToCompletion(
        this.computeSegmentationSteps(this.surface, segConfig)
      );
      this.commitSegmentation(staged);
      segmentMs = staged.segmentMs;
    }

    const totalMs = performance.now() - totalStart;
    return {
      surface: this.surface,
      volume: this.volume!,
      mannequinGeometry: this.mannequinGeometry!,
      didResegment: needsSegment,
      timings: {
        analyzeMs: this.lastAnalyzeMs,
        segmentMs: segmentMs || this.lastSegmentMs,
        traceMs: 0,
        geometryMs: 0,
        totalMs,
      },
    };
  }

  /**
   * Whether `runSegmentation` (and so `run`) would re-segment for this config instead of
   * reusing the cached volume.
   */
  private needsSegmentation(
    segConfig: SegmentationConfig,
    options: { forceSegment?: boolean } = {}
  ): boolean {
    return (
      Boolean(options.forceSegment) ||
      !this.volume ||
      !this.mannequinGeometry ||
      buildSegmentationCacheKey(segConfig) !== this.lastSegKey ||
      Boolean(segConfig.customFilter)
    );
  }

  /** Segments `surface` without touching the pipeline state (yields progress `0`). */
  private *computeSegmentationSteps(
    surface: AnalyzedSurface,
    segConfig: SegmentationConfig
  ): ProgressSteps<StagedSegmentation> {
    const tSeg = performance.now();
    const volume = yield* segmentHairVolumeSteps(surface, segConfig);
    yield 0;
    const mannequinGeometry = volume.buildBaseMannequinGeometry();
    return {
      volume,
      mannequinGeometry,
      segKey: buildSegmentationCacheKey(segConfig),
      segmentMs: performance.now() - tSeg,
    };
  }

  private commitSegmentation(staged: StagedSegmentation): void {
    this.runToken++;
    this.volume = staged.volume;
    this.disposeMannequin();
    this.mannequinGeometry = staged.mannequinGeometry;
    this.lastSegmentMs = staged.segmentMs;
    this.lastSegKey = staged.segKey;
    // Segmentation invalidates any previously traced strands until Step 3 runs
    this.strands = null;
    this.untouchedSculptSnapshot = null;
    this.lastTraceKey = '';
    if (this.referenceHead) {
      this.referenceAlignment = computeReferenceToSourceAlignment(
        this.referenceHead,
        this.surface!,
        this.volume,
        this.referenceOverlayAdjustment
      );
      this.referenceAnchors = null;
    }
  }

  /**
   * Runs Stages 3–5 incrementally, reusing cached segmentation and traced curves whenever valid.
   */
  public run(
    config: Mesh2HairPipelineConfig,
    options: PipelineRunOptions = {}
  ): Mesh2HairBuildOutput {
    return runStepsToCompletion(this.runSteps(config, options));
  }

  /**
   * Time-sliceable form of {@link run}: {@link prepareRunSteps} then {@link commitPreparedRun}.
   * Closing the generator early (`return()`) leaves the pipeline state untouched.
   */
  public *runSteps(
    config: Mesh2HairPipelineConfig,
    options: PipelineRunOptions = {}
  ): ProgressSteps<Mesh2HairBuildOutput> {
    const prepared = yield* this.prepareRunSteps(config, options);
    return this.commitPreparedRun(prepared);
  }

  /**
   * Computes what {@link run} would produce without changing the pipeline state: yields a
   * progress (`0..1`) and returns the staged volume, strands and geometry. It is
   * {@link prepareStrandsSteps} followed by {@link buildPreparedGeometrySteps}.
   *
   * Hand the result to {@link commitPreparedRun}, or to {@link discardPreparedRun} to drop it.
   * Closing the generator early (`return()`) drops what it had staged.
   */
  public *prepareRunSteps(
    config: Mesh2HairPipelineConfig,
    options: PipelineRunOptions = {}
  ): ProgressSteps<PreparedPipelineRun> {
    const prepared = yield* scaleStepProgress(
      this.prepareStrandsSteps(config, options),
      0,
      PREPARE_TRACE_PROGRESS_SHARE
    );
    let handedOver = false;
    try {
      yield* scaleStepProgress(
        this.buildPreparedGeometrySteps(prepared, config.geometry),
        PREPARE_TRACE_PROGRESS_SHARE,
        1 - PREPARE_TRACE_PROGRESS_SHARE
      );
      handedOver = true;
      return prepared;
    } finally {
      if (!handedOver) this.discardPreparedRun(prepared);
    }
  }

  /**
   * First part of {@link prepareRunSteps}: stages the segmentation (when needed, yielding
   * progress `0`) and the strands (traced, or the committed ones when still valid), with no
   * geometry yet. Closing it early drops what it had staged.
   */
  public *prepareStrandsSteps(
    config: Mesh2HairPipelineConfig,
    options: PipelineRunOptions = {}
  ): ProgressSteps<PreparedPipelineRun> {
    if (!this.surface) {
      throw new Error(
        'Mesh2HairPipeline.run() called before setSource(object3d).'
      );
    }

    const totalStart = performance.now();
    const token = ++this.runToken;
    const surface = this.surface;
    let segmentation: StagedSegmentation | null = null;
    let handedOver = false;
    try {
      if (this.needsSegmentation(config.segmentation, options)) {
        segmentation = yield* this.computeSegmentationSteps(
          surface,
          config.segmentation
        );
        yield 0;
      }
      const volume = segmentation?.volume ?? this.volume!;

      const traceKey = buildTraceCacheKey(config.trace);
      const needsTrace =
        options.forceTrace ||
        segmentation !== null ||
        !this.strands ||
        traceKey !== this.lastTraceKey;

      let strands: TracedStrandCloud;
      let traced: PreparedPipelineRun['traced'] = null;
      if (needsTrace) {
        const tTrace = performance.now();
        strands = yield* traceStrandCloudSteps(surface, volume, config.trace);
        traced = {
          untouchedSculptSnapshot: captureStrandSculptSnapshot(strands),
          traceKey,
          traceMs: performance.now() - tTrace,
        };
        yield 1;
      } else {
        strands = this.strands!;
      }

      handedOver = true;
      return {
        volume,
        strands,
        mannequinGeometry:
          segmentation?.mannequinGeometry ?? this.mannequinGeometry!,
        hairGeometry: null,
        token,
        segmentation,
        traced,
        sculptedCopy: false,
        geometryMs: 0,
        totalStart,
      };
    } finally {
      if (!handedOver) segmentation?.mannequinGeometry.dispose();
    }
  }

  /**
   * Restores a sculpt snapshot (`null`: the untouched strands) onto a prepared run's strands, as
   * {@link restoreSculptSnapshot} does on committed ones, a slice at a time. Committed strands
   * that the run reuses are copied first, so what is shown does not change before the commit.
   * Build the geometry after this. Returns `false`, changing nothing, when the snapshot does not
   * fit the strands.
   */
  public *restorePreparedSculptSteps(
    prepared: PreparedPipelineRun,
    snapshot: StrandSculptSnapshot | null
  ): ProgressSteps<boolean> {
    const target =
      snapshot ??
      prepared.traced?.untouchedSculptSnapshot ??
      this.untouchedSculptSnapshot;
    const strands = prepared.strands;
    if (
      !target ||
      strands.strandCount !== target.strandCount ||
      strands.pointsPerStrand !== target.pointsPerStrand
    ) {
      return false;
    }
    if (!prepared.traced && !prepared.sculptedCopy) {
      prepared.strands = cloneStrandCloud(strands);
      prepared.sculptedCopy = true;
      yield 0;
    }
    return yield* restoreStrandSculptSnapshotSteps(prepared.strands, target);
  }

  /**
   * Second part of {@link prepareRunSteps}: builds the hair geometry of the prepared strands,
   * replacing any built before (yields the share of strands built).
   */
  public *buildPreparedGeometrySteps(
    prepared: PreparedPipelineRun,
    geometryConfig: GeometryBuildConfig
  ): ProgressSteps<void> {
    const tGeo = performance.now();
    const hairGeometry = yield* buildHairBufferGeometrySteps(
      prepared.strands,
      geometryConfig
    );
    prepared.hairGeometry?.dispose();
    prepared.hairGeometry = hairGeometry;
    prepared.geometryMs = performance.now() - tGeo;
  }

  /**
   * Makes a prepared run, geometry built, the pipeline state and returns it as {@link run}
   * would. If a newer run, `setSource`, re-segmentation or `dispose()` happened since it was
   * prepared, it drops the run and throws {@link PipelineRunSupersededError} instead.
   */
  public commitPreparedRun(prepared: PreparedPipelineRun): Mesh2HairBuildOutput {
    if (
      prepared.token !== this.runToken ||
      !this.surface ||
      !prepared.hairGeometry
    ) {
      this.discardPreparedRun(prepared);
      throw new PipelineRunSupersededError();
    }

    if (prepared.segmentation) {
      this.commitSegmentation(prepared.segmentation);
    }
    if (prepared.traced || prepared.sculptedCopy) {
      this.strands = prepared.strands;
      if (prepared.traced) {
        this.untouchedSculptSnapshot = prepared.traced.untouchedSculptSnapshot;
        this.lastTraceMs = prepared.traced.traceMs;
        this.lastTraceKey = prepared.traced.traceKey;
      }

      if (this.referenceHead) {
        this.refreshReferenceAlignmentAndAnchors();
      } else if (
        this.referenceAnchors &&
        this.referenceAnchors.strandCount !== this.strands.strandCount
      ) {
        this.referenceAnchors = null;
      }
    }

    return {
      surface: this.surface,
      volume: this.volume!,
      strands: this.strands!,
      hairGeometry: prepared.hairGeometry,
      mannequinGeometry: this.mannequinGeometry!,
      timings: {
        analyzeMs: this.lastAnalyzeMs,
        segmentMs: prepared.segmentation?.segmentMs || this.lastSegmentMs,
        traceMs: prepared.traced?.traceMs || this.lastTraceMs,
        geometryMs: prepared.geometryMs,
        totalMs: performance.now() - prepared.totalStart,
      },
    };
  }

  /** Releases the geometry a prepared run staged, without committing it. */
  public discardPreparedRun(prepared: PreparedPipelineRun): void {
    prepared.segmentation?.mannequinGeometry.dispose();
    prepared.hairGeometry?.dispose();
    prepared.hairGeometry = null;
  }

  /** Whether the committed strands are those `config` traces (segmentation and trace settings). */
  public isStrandCloudCurrent(config: Mesh2HairPipelineConfig): boolean {
    return (
      this.strands !== null &&
      !this.needsSegmentation(config.segmentation) &&
      buildTraceCacheKey(config.trace) === this.lastTraceKey
    );
  }

  /** Whether two configs trace the same strands (same segmentation and trace settings). */
  public tracesSameStrands(
    a: Mesh2HairPipelineConfig,
    b: Mesh2HairPipelineConfig
  ): boolean {
    return (
      !a.segmentation.customFilter &&
      !b.segmentation.customFilter &&
      buildSegmentationCacheKey(a.segmentation) ===
        buildSegmentationCacheKey(b.segmentation) &&
      buildTraceCacheKey(a.trace) === buildTraceCacheKey(b.trace)
    );
  }

  /**
   * Builds diagnostic vector lines showing the solved tangent flow field over the active hair region.
   */
  public buildFlowGuides(
    textureFlowWeight = 0.55,
    maxArrows = 1400
  ): THREE.BufferGeometry {
    if (!this.surface || !this.volume) {
      return new THREE.BufferGeometry();
    }
    return buildFlowGuideLinesGeometry(
      this.surface,
      this.volume,
      textureFlowWeight,
      maxArrows
    );
  }

  /**
   * Builds diagnostic stems visualizing the inferred inner growth origins (`место начала роста`)
   * emerging outward to the sculpted hair volume.
   */
  public buildGrowthZoneGuides(
    rootDepth = 0.88,
    maxStems = 1600
  ): THREE.BufferGeometry {
    if (!this.volume) {
      return new THREE.BufferGeometry();
    }
    return this.volume.buildGrowthZonePreviewGeometry(rootDepth, maxStems);
  }

  /**
   * Builds @uni15g-style colored Macro-Lock mesh + full-length spine preview geometries
   * for inspecting Stage 3b Geodesic Lock Decomposition (`Пряди -> Длина -> Детали`).
   */
  public buildMacroLocksPreview(): {
    coloredLocksMeshGeometry: THREE.BufferGeometry;
    lockSpinesLineGeometry: THREE.BufferGeometry;
  } {
    if (!this.volume) {
      return {
        coloredLocksMeshGeometry: new THREE.BufferGeometry(),
        lockSpinesLineGeometry: new THREE.BufferGeometry(),
      };
    }
    return this.volume.buildMacroLocksPreviewGeometry();
  }

  /**
   * Builds color-coded 5-zone semantic mesh geometry for Wizard Step 2 (`Разметка объёмов`)
   * and interactive 3D brush painting.
   */
  public buildSemanticZonesPreview(): THREE.BufferGeometry {
    if (!this.volume) {
      return new THREE.BufferGeometry();
    }
    return this.volume.buildSemanticZonesPreviewGeometry();
  }

  /**
   * Builds live chroma-keyed bust + despilled remaining hair mesh geometry for Step 01 (`01. Модель`).
   */
  public buildKeyedPreviewGeometry(): THREE.BufferGeometry {
    if (!this.volume || !this.volume.buildKeyedPreviewGeometry) {
      return new THREE.BufferGeometry();
    }
    return this.volume.buildKeyedPreviewGeometry();
  }

  /**
   * Paints source mesh triangles within `radius` around `(x, y, z)` (and optionally X-mirrored
   * across `semantics.noseTip[0]`) into `targetZoneCode` (`0 = exclude/skin`, `1..5 = groupId 0..4`, `-1 = restore auto`).
   * Returns the number of triangles modified.
   */
  public paintTrianglesAtSphere(
    overridesBuffer: Int8Array,
    x: number,
    y: number,
    z: number,
    hitNormalX: number,
    hitNormalY: number,
    hitNormalZ: number,
    radius: number,
    targetZoneCode: number,
    mirrorX = true
  ): number {
    if (!this.surface || overridesBuffer.length !== this.surface.totalTriangles) {
      return 0;
    }
    const { samples, totalTriangles } = this.surface;
    const r2 = radius * radius;
    const noseX = this.volume ? this.volume.semantics.noseTip[0] : 0;
    const mx = 2 * noseX - x;
    const mnx = -hitNormalX;

    let changed = 0;
    for (let t = 0; t < totalTriangles; t++) {
      const s = samples[t];
      const dx = s.px - x;
      const dy = s.py - y;
      const dz = s.pz - z;
      let hit =
        dx * dx + dy * dy + dz * dz <= r2 &&
        s.pnx * hitNormalX + s.pny * hitNormalY + s.pnz * hitNormalZ > -0.15;

      if (!hit && mirrorX) {
        const mdx = s.px - mx;
        hit =
          mdx * mdx + dy * dy + dz * dz <= r2 &&
          s.pnx * mnx + s.pny * hitNormalY + s.pnz * hitNormalZ > -0.15;
      }

      if (hit && overridesBuffer[t] !== targetZoneCode) {
        overridesBuffer[t] = targetZoneCode;
        changed++;
      }
    }
    return changed;
  }

  /**
   * Builds a mannequin shell containing ONLY the non-hair triangles (e.g. face/neck),
   * completely removing the original mesh's hair/beard polygons.
   */
  public buildFaceOnlyMannequinGeometry(): THREE.BufferGeometry {
    if (!this.volume) {
      return new THREE.BufferGeometry();
    }
    return this.volume.buildBaseMannequinGeometry({
      includeHairUnderCap: false,
    });
  }

  /**
   * Exports the headless 3D strand curve cloud to a portable `mesh2hair.curves.v3` JSON structure,
   * respecting both `allowedGroups` and the shared `exportTransform` without modifying the scene groom.
   */
  public exportCurvesJSON(
    maxStrands = 100000,
    coordinateSpace: GroomCoordinateSpace = 'blenderZUpMeters',
    baseStrandWidth = 0.0165,
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null,
    facialStrandWidth?: number,
    tipTaperPower = 0.68,
    targetImportFrame?: TargetImportFrame,
    physicalFiberDiameterMm?: number
  ): SerializedHairCurveDocument {
    if (!this.strands) {
      throw new Error(
        'Mesh2HairPipeline.exportCurvesJSON() requires at least one pipeline run.'
      );
    }
    return serializeStrandCloudToJSON(
      this.strands,
      this.surface,
      maxStrands,
      this.volume,
      coordinateSpace,
      baseStrandWidth,
      allowedGroups,
      exportTransform,
      {
        targetHead: this.targetHead,
        referenceAnchors: this.referenceAnchors,
        targetImportFrame: targetImportFrame ?? this.targetImportFrame,
        sourceMeshFrame: this.getUnfittedSourceMeshFrame(),
        facialStrandWidth,
        physicalFiberDiameterMm,
        tipTaperPower,
      }
    );
  }

  /**
   * Exports native Wavefront `.OBJ` polyline hair curves (`v` + `l`) separated by
   * `groom_group_id` and `groom_guide` for direct plugin-free import into Blender, Houdini, or Maya.
   */
  public exportBlenderCurvesOBJ(
    coordinateSpace: GroomCoordinateSpace = 'blenderZUpMeters',
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null,
    targetImportFrame?: TargetImportFrame
  ): string {
    if (!this.strands) {
      throw new Error(
        'Mesh2HairPipeline.exportBlenderCurvesOBJ() requires at least one pipeline run.'
      );
    }
    return serializeStrandCloudToBlenderOBJ(
      this.strands,
      this.volume,
      coordinateSpace,
      this.surface?.name ?? 'model',
      allowedGroups,
      exportTransform,
      this.targetHead,
      targetImportFrame ?? this.targetImportFrame,
      this.referenceAnchors,
      this.getUnfittedSourceMeshFrame()
    );
  }

  /**
   * Generates a ready-to-run Blender 3.6 / 4.x+ Python script (`bpy.data.hair_curves`)
   * that stamps UE5 MetaHuman Groom attributes (`groom_root_uv` as FLOAT2, `groom_width` in UE5 cm),
   * enforces `allowedGroups`, documents the baked UE5 Export Transform & metadata-only `surface` reference,
   * and exports a curves-only `.abc` matching Direct `.ABC`.
   */
  public exportBlenderMetaHumanScript(
    jsonFilename: string,
    abcFilename: string,
    locale: 'en' | 'ru' = 'en',
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null
  ): string {
    return buildBlenderMetaHumanPythonScript(
      jsonFilename,
      abcFilename,
      locale,
      allowedGroups,
      exportTransform,
      this.targetHead ? null : this.unfittedExportFrame
    );
  }

  /**
   * Packages matched `<base>-groom-curves.json` (`ue5MetaHumanCentimeters`) + `import_<base>_to_metahuman.py`
   * into ONE `.zip` archive so browsers never block a second automatic file download.
   */
  public exportBlenderMetaHumanZipBytes(options: {
    rawModelName?: string;
    locale?: 'en' | 'ru';
    coordinateSpace?: GroomCoordinateSpace;
    baseStrandWidth?: number;
    facialStrandWidth?: number;
    physicalFiberDiameterMm?: number;
    tipTaperPower?: number;
    allowedGroups?: GroomExportFilter | readonly number[] | null;
    exportTransform?: Partial<GroomExportTransform> | null;
    targetImportFrame?: TargetImportFrame;
    unfittedLabel?: boolean;
  } = {}): {
    zipBytes: Uint8Array;
    filenames: BlenderBundleFileNames;
    curvesDoc: SerializedHairCurveDocument;
    pythonScript: string;
  } {
    if (!this.strands) {
      throw new Error(
        'Mesh2HairPipeline.exportBlenderMetaHumanZipBytes() requires at least one pipeline run.'
      );
    }
    const modelName = options.rawModelName ?? this.surface?.name ?? 'model';
    const isUnfitted = options.unfittedLabel ?? this.targetHead === null;
    const filenames = resolveBlenderBundleFilenames(
      modelName,
      options.allowedGroups,
      isUnfitted
    );
    const curvesDoc = this.exportCurvesJSON(
      100000,
      options.coordinateSpace ?? 'ue5MetaHumanCentimeters',
      options.baseStrandWidth ?? 0.0165,
      options.allowedGroups,
      options.exportTransform,
      options.facialStrandWidth,
      options.tipTaperPower ?? 0.68,
      options.targetImportFrame,
      options.physicalFiberDiameterMm
    );
    const jsonText = JSON.stringify(curvesDoc, null, 2);
    const pythonScript = this.exportBlenderMetaHumanScript(
      filenames.jsonFilename,
      filenames.abcFilename,
      options.locale ?? 'en',
      options.allowedGroups,
      options.exportTransform
    );
    const zipBytes = buildZipArchive([
      { filename: filenames.jsonFilename, content: jsonText },
      { filename: filenames.pyFilename, content: pythonScript },
    ]);
    return {
      zipBytes,
      filenames,
      curvesDoc,
      pythonScript,
    };
  }

  /**
   * Exports a binary Ogawa v1 `.abc` Alembic Groom directly in the browser (zero Blender/Python intermediate step)
   * conforming to Epic Games' Unreal Engine 5 Groom Spec v1.5 and applying the shared `exportTransform`
   * identically across `/Groom/Guides` and `/Groom/RenderStrands`.
   */
  public exportGroomAlembic(
    coordinateSpace: GroomCoordinateSpace = 'ue5MetaHumanCentimeters',
    baseStrandWidth = 0.0165,
    tipTaperPower = 0.68,
    allowedGroups?: GroomExportFilter | readonly number[] | null,
    exportTransform?: Partial<GroomExportTransform> | null,
    facialStrandWidth?: number,
    targetImportFrame?: TargetImportFrame,
    physicalFiberDiameterMm?: number
  ): Blob {
    if (!this.strands) {
      throw new Error(
        'Mesh2HairPipeline.exportGroomAlembic() requires at least one pipeline run.'
      );
    }
    return serializeStrandCloudToAlembicBlob(this.strands, {
      coordinateSpace,
      volume: this.volume,
      targetHead: this.targetHead,
      referenceAnchors: this.referenceAnchors,
      targetImportFrame: targetImportFrame ?? this.targetImportFrame,
      sourceMeshFrame: this.getUnfittedSourceMeshFrame(),
      sourceName: this.surface?.name ?? 'model',
      baseStrandWidth,
      facialStrandWidth,
      physicalFiberDiameterMm,
      tipTaperPower,
      allowedGroups,
      exportTransform,
    });
  }

  private disposeMannequin(): void {
    if (this.mannequinGeometry) {
      this.mannequinGeometry.dispose();
      this.mannequinGeometry = null;
    }
  }

  public dispose(): void {
    this.disposeMannequin();
    this.runToken++;
    this.surface = null;
    this.volume = null;
    this.strands = null;
    this.targetHead = null;
    this.referenceHead = null;
    this.referenceAlignment = null;
    this.referenceAnchors = null;
    this.lastSegKey = '';
    this.lastTraceKey = '';
  }
}

export interface PartialPipelineConfig {
  segmentation?: Partial<Mesh2HairPipelineConfig['segmentation']>;
  trace?: Partial<Mesh2HairPipelineConfig['trace']>;
  geometry?: Partial<Mesh2HairPipelineConfig['geometry']>;
  shader?: Partial<Mesh2HairPipelineConfig['shader']>;
}

/**
 * Stateless single-call convenience helper for converting a Three.js Object3D into stylized 3D hair.
 */
export function convertMeshToHair(
  source: THREE.Object3D,
  partialConfig: PartialPipelineConfig = {},
  name = 'model'
): Mesh2HairBuildOutput {
  const defaults = createDefaultPipelineConfig();
  const merged: Mesh2HairPipelineConfig = {
    segmentation: { ...defaults.segmentation, ...partialConfig.segmentation },
    trace: { ...defaults.trace, ...partialConfig.trace },
    geometry: { ...defaults.geometry, ...partialConfig.geometry },
    shader: { ...defaults.shader, ...partialConfig.shader },
  };
  const pipeline = new Mesh2HairPipeline();
  pipeline.setSource(source, name);
  return pipeline.run(merged);
}
