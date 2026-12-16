import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Columns2,
  Crosshair,
  Eye,
  EyeOff,
  Focus,
  Layers,
  Paintbrush,
  Plus,
  RotateCcw,
  ScanFace,
  Scissors,
  Sprout,
  Trash2,
  Wind,
} from 'lucide-react';
import {
  MiniSlider,
  StudioViewportEngine,
  StudioWorkspaceShell,
  areTransformsEqual,
  createIdentityTransform,
  useStudioHistory,
  type CameraBasisState,
  type CameraPreset,
  type ManipMode,
  type StudioHistoryEnvelope,
  type StudioToolRailItem,
  type StudioTopBarTabItem,
} from '@vibegameengine/studio-engine';
import { createMesh2HairStudioPlugin } from '../Mesh2HairStudioPlugin';
import { useI18n } from '../i18n';
import {
  DEFAULT_TARGET_IMPORT_FRAME,
  applyPresetToConfig,
  createDefaultChaosPhysicsConfig,
  createDefaultGroomExportTransform,
  createDefaultGroomSculptConfig,
  createDefaultPipelineConfig,
  createDefaultReferenceOverlayAdjustment,
  createGroomExportFilter,
  sanitizeGroomExportTransform,
  sanitizeHairCardsExportConfig,
  sanitizeUnfittedExportFrame,
  sanitizeReferenceOverlayAdjustment,
  type ChaosPhysicsConfig,
  type GroomCoordinateSpace,
  type GroomExportFilter,
  type GroomExportTransform,
  type GroomSculptConfig,
  type GroomSculptToolId,
  type HairCardsExportConfig,
  type HairCardsExportMetrics,
  type HairRootPoint,
  type HairStylePresetId,
  type Mesh2HairPipelineConfig,
  type ReferenceOverlayAdjustment,
  type TargetImportFrame,
  type TextureSamplingMode,
  type TopologyCompatibilityResult,
  type UnfittedExportFrame,
} from '../mesh2hair';
import {
  createProjectDocumentV1,
  loadWorkspaceProjectFromIndexedDb,
  parseProjectFromJsonString,
  saveWorkspaceProjectToIndexedDb,
  serializeProjectToJsonString,
} from '../projectPersistence';
import type {
  BaseMeshVisibility,
  ExampleModelId,
  ExportDestinationId,
  HairStats,
  HairViewportSettings,
  Mesh2HairPluginController,
  Mesh2HairPluginHistorySlice,
  ReferenceHeadSummary,
  SculptOverlayState,
  SemanticBrushConfig,
  TargetFitFailureKind,
  TargetFitStatus,
  TargetHeadSummary,
  ViewDisplayMode,
  WizardStepId,
} from '../types';
import {
  PipelineSplashModal,
  type PipelineStageImages,
} from './PipelineSplashModal';
import { PropertiesSidebar } from './PropertiesSidebar';
import { SculptAssetShelf } from './SculptAssetShelf';

const SCULPT_TOOL_CURSOR_COLORS: Record<GroomSculptToolId, string> = {
  comb: '#f58220',
  cut: '#fb7185',
  delete: '#f43f5e',
  smooth: '#38bdf8',
  pinch: '#34d399',
  growShrink: '#a78bfa',
  puff: '#fb923c',
};

const INITIAL_VIEWPORT: HairViewportSettings = {
  displayMode: 'original',
  baseMeshVisibility: 'hidden',
  splitPosition: 0,
  showKeyedPreview: true,
  showSemanticZones: false,
  showMacroLocks: false,
  showGrowthZone: false,
  showFlowGuides: false,
  showGrid: true,
  sunAzimuth: 36,
  sunElevation: 42,
};

const INITIAL_BRUSH: SemanticBrushConfig = {
  enabled: false,
  targetZoneCode: 1,
  radius: 0.065,
  mirrorX: true,
};

const DEFAULT_PIPELINE_IMAGES: PipelineStageImages = {
  step1ChromaKeyGlb:
    '/src/assets/images/pipeline_step1_chromakey_glb_1797258585544.jpg',
  step2SemanticZones:
    '/src/assets/images/pipeline_step2_semantic_zones_1797258587864.jpg',
  step3StrandsGroom:
    '/src/assets/images/pipeline_step3_strands_groom_1797258586833.jpg',
  step4PhysicsExport:
    '/src/assets/images/pipeline_step4_physics_export_1797258588464.jpg',
};

export interface Mesh2HairWorkspaceProps {
  exampleModels: Record<ExampleModelId, { url: string; name: string }>;
  initialExampleId?: ExampleModelId;
  pipelineImages?: Partial<PipelineStageImages>;
}

function sanitizeConfigForSnapshot(
  config: Mesh2HairPipelineConfig
): Mesh2HairPipelineConfig {
  return {
    segmentation: {
      ...config.segmentation,
      manualTriangleOverrides: null,
    },
    trace: { ...config.trace },
    geometry: { ...config.geometry },
    shader: { ...config.shader },
  };
}

function clonePluginHistorySlice(
  s: Mesh2HairPluginHistorySlice
): Mesh2HairPluginHistorySlice {
  return {
    config: sanitizeConfigForSnapshot(s.config),
    activePreset: s.activePreset,
    physics: { ...s.physics },
    manualOverrides: s.manualOverrides,
    sculptSnapshot: s.sculptSnapshot,
    referenceOverlayAdjustment: s.referenceOverlayAdjustment
      ? { ...s.referenceOverlayAdjustment }
      : createDefaultReferenceOverlayAdjustment(),
  };
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function inferConfigCoalesceKey(
  prev: Mesh2HairPipelineConfig,
  next: Mesh2HairPipelineConfig
): string | undefined {
  const changed: string[] = [];
  const checkSection = <T extends object>(
    name: string,
    a: T,
    b: T
  ): boolean => {
    const keys = Object.keys(b) as (keyof T)[];
    for (const k of keys) {
      if (k === 'manualTriangleOverrides' || k === 'manualOverrideVersion') {
        continue;
      }
      if (a[k] !== b[k]) {
        if (typeof b[k] !== 'number') {
          return false;
        }
        changed.push(`${name}.${String(k)}`);
      }
    }
    return true;
  };

  if (
    !checkSection('seg', prev.segmentation, next.segmentation) ||
    !checkSection('trace', prev.trace, next.trace) ||
    !checkSection('geom', prev.geometry, next.geometry) ||
    !checkSection('shader', prev.shader, next.shader)
  ) {
    return undefined;
  }

  return changed.length === 1 ? `cfg:${changed[0]}` : undefined;
}

function inferPhysicsCoalesceKey(
  prev: ChaosPhysicsConfig,
  next: ChaosPhysicsConfig
): string | undefined {
  const changed: string[] = [];
  for (const k of Object.keys(next) as (keyof ChaosPhysicsConfig)[]) {
    if (k === 'enabled') continue;
    if (prev[k] !== next[k]) {
      if (typeof next[k] !== 'number') return undefined;
      changed.push(String(k));
    }
  }
  return changed.length === 1 ? `phys:${changed[0]}` : undefined;
}

/**
 * Complete Mesh2Hair Grooming, Sculpting & WebGPU Chaos/Niagara Physics Workspace
 * powered by `@vibegameengine/studio-engine` (`StudioViewportEngine` + `StudioWorkspaceShell`)
 * and `@vibegameengine/plugin-mesh2hair` (`createMesh2HairStudioPlugin`).
 */
export function Mesh2HairWorkspace({
  exampleModels,
  initialExampleId = 'femaleLong',
  pipelineImages,
}: Mesh2HairWorkspaceProps) {
  const { locale, enabledLocales, setLocale, t, formatCameraViewLabel } = useI18n();
  const canvasContainerRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<StudioViewportEngine | null>(null);
  const pluginRef = useRef<Mesh2HairPluginController | null>(null);
  const cpuRebuildTimerRef = useRef<number | null>(null);
  const preSimBaseVisibilityRef = useRef<BaseMeshVisibility>('hidden');
  const hasInitiatedModelLoadRef = useRef(false);

  const [splashOpen, setSplashOpen] = useState(true);
  const [wizardStep, setWizardStep] = useState<WizardStepId>('model');
  const [config, setConfig] = useState<Mesh2HairPipelineConfig>(() =>
    createDefaultPipelineConfig()
  );
  const [physics, setPhysics] = useState<ChaosPhysicsConfig>(() =>
    createDefaultChaosPhysicsConfig()
  );
  const physicsEnabledRef = useRef(physics.enabled);
  physicsEnabledRef.current = physics.enabled;

  const [brush, setBrush] = useState<SemanticBrushConfig>(INITIAL_BRUSH);
  const [sculpt, setSculpt] = useState<GroomSculptConfig>(() =>
    createDefaultGroomSculptConfig()
  );
  const [sculptShelfOpen, setSculptShelfOpen] = useState(true);
  const [exportDestination, setExportDestination] =
    useState<ExportDestinationId>('unreal');
  const [exportSpace, setExportSpace] = useState<GroomCoordinateSpace>(
    'ue5MetaHumanCentimeters'
  );
  const [exportFilter, setExportFilter] = useState<GroomExportFilter>(() =>
    createGroomExportFilter('allHair')
  );
  const [exportTransform, setExportTransform] = useState<GroomExportTransform>(
    () => createDefaultGroomExportTransform()
  );
  const [hairCardsConfig, setHairCardsConfig] = useState<HairCardsExportConfig>(
    () => sanitizeHairCardsExportConfig()
  );
  const [exportPreviewEnabled, setExportPreviewEnabled] = useState(true);
  const [exportPreviewShowGuides, setExportPreviewShowGuides] = useState(true);
  const [exportPreviewShowTargetHead, setExportPreviewShowTargetHead] =
    useState(true);
  const [exportCompareSource, setExportCompareSource] = useState(false);
  const [isCpuRebuildPending, setIsCpuRebuildPending] = useState(false);
  const [referenceHeadSummary, setReferenceHeadSummary] =
    useState<ReferenceHeadSummary | null>(null);
  const [referenceOverlayVisible, setReferenceOverlayVisible] = useState(false);
  const [referenceOverlayAdjustment, setReferenceOverlayAdjustment] =
    useState<ReferenceOverlayAdjustment>(() =>
      createDefaultReferenceOverlayAdjustment()
    );
  const [topologyCompatibility, setTopologyCompatibility] =
    useState<TopologyCompatibilityResult | null>(null);
  const [targetHeadSummary, setTargetHeadSummary] =
    useState<TargetHeadSummary | null>(null);
  const [targetFitLifecycle, setTargetFitLifecycle] = useState<
    'idle' | 'fitting' | 'failedNoScalp' | 'failedParse'
  >('idle');
  const [failedTargetName, setFailedTargetName] = useState<string | null>(null);
  const [targetImportFrame, setTargetImportFrame] =
    useState<TargetImportFrame>(DEFAULT_TARGET_IMPORT_FRAME);
  const [unfittedExportFrame, setUnfittedExportFrame] =
    useState<UnfittedExportFrame>('metaHumanApprox');
  const hasRestoredWorkspaceRef = useRef(false);
  const latestConfigRef = useRef(config);
  latestConfigRef.current = config;

  // Direct imperative DOM refs for zero-latency 120Hz brush cursor & scissors cut-line overlay
  const sculptOverlaySvgRef = useRef<SVGSVGElement | null>(null);
  const sculptCircleRef = useRef<SVGCircleElement | null>(null);
  const sculptCenterDotRef = useRef<SVGCircleElement | null>(null);
  const sculptCutLineRef = useRef<SVGLineElement | null>(null);
  const sculptCutStartDotRef = useRef<SVGCircleElement | null>(null);
  const sculptCutEndDotRef = useRef<SVGCircleElement | null>(null);

  const [activePreset, setActivePreset] =
    useState<HairStylePresetId>('sculpted');
  const [activeExample, setActiveExample] = useState<ExampleModelId | null>(
    null
  );
  const [viewport, setViewport] =
    useState<HairViewportSettings>(INITIAL_VIEWPORT);
  const [manipMode, setManipMode] = useState<ManipMode>('orbit');
  const [rootEditMode, setRootEditMode] = useState(false);
  const [selectedRootIndex, setSelectedRootIndex] = useState(0);
  const commitRootPointsRef = useRef<(points: HairRootPoint[] | null) => void>(
    () => {}
  );
  const [renderMenuOpen, setRenderMenuOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const [stats, setStats] = useState<HairStats | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [exportingGlb, setExportingGlb] = useState(false);

  const [cameraBasis, setCameraBasis] = useState<CameraBasisState>({
    matrixElements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    projection: 'perspective',
    viewKey: 'perspective',
  });

  const initialHistorySlice = useMemo<Mesh2HairPluginHistorySlice>(
    () => ({
      config: createDefaultPipelineConfig(),
      activePreset: 'sculpted',
      physics: createDefaultChaosPhysicsConfig(),
      manualOverrides: null,
      sculptSnapshot: null,
      referenceOverlayAdjustment: createDefaultReferenceOverlayAdjustment(),
    }),
    []
  );

  const history = useStudioHistory<Mesh2HairPluginHistorySlice>(
    initialHistorySlice,
    clonePluginHistorySlice
  );

  const updateSculptOverlayDom = useCallback((ov: SculptOverlayState) => {
    const svg = sculptOverlaySvgRef.current;
    const circle = sculptCircleRef.current;
    const dot = sculptCenterDotRef.current;
    const cutLine = sculptCutLineRef.current;
    const cutStart = sculptCutStartDotRef.current;
    const cutEnd = sculptCutEndDotRef.current;
    if (!svg || !circle || !dot || !cutLine || !cutStart || !cutEnd) return;

    if (!ov.visible) {
      svg.classList.add('hidden');
      return;
    }

    svg.classList.remove('hidden');
    const color = SCULPT_TOOL_CURSOR_COLORS[ov.tool] ?? '#f58220';

    if (ov.tool === 'cut') {
      circle.classList.add('hidden');
      dot.classList.add('hidden');
      if (ov.isCutting) {
        cutLine.classList.remove('hidden');
        cutStart.classList.remove('hidden');
        cutEnd.classList.remove('hidden');
        cutLine.setAttribute('x1', String(ov.cutStartX));
        cutLine.setAttribute('y1', String(ov.cutStartY));
        cutLine.setAttribute('x2', String(ov.cutEndX));
        cutLine.setAttribute('y2', String(ov.cutEndY));
        cutLine.setAttribute('stroke', color);
        cutStart.setAttribute('cx', String(ov.cutStartX));
        cutStart.setAttribute('cy', String(ov.cutStartY));
        cutStart.setAttribute('fill', color);
        cutEnd.setAttribute('cx', String(ov.cutEndX));
        cutEnd.setAttribute('cy', String(ov.cutEndY));
        cutEnd.setAttribute('fill', color);
      } else {
        cutLine.classList.add('hidden');
        cutStart.classList.add('hidden');
        cutEnd.classList.add('hidden');
      }
    } else {
      cutLine.classList.add('hidden');
      cutStart.classList.add('hidden');
      cutEnd.classList.add('hidden');
      circle.classList.remove('hidden');
      dot.classList.remove('hidden');
      circle.setAttribute('cx', String(ov.x));
      circle.setAttribute('cy', String(ov.y));
      circle.setAttribute('r', String(ov.radiusPx));
      circle.setAttribute('stroke', color);
      circle.setAttribute('stroke-dasharray', ov.invert ? '6 4' : 'none');
      dot.setAttribute('cx', String(ov.x));
      dot.setAttribute('cy', String(ov.y));
      dot.setAttribute('fill', color);
    }
  }, []);

  useEffect(() => {
    const container = canvasContainerRef.current;
    if (!container) return;

    const initialCfg = createDefaultPipelineConfig();
    const engine = new StudioViewportEngine(
      container,
      {
        showGrid: INITIAL_VIEWPORT.showGrid,
        sunAzimuth: INITIAL_VIEWPORT.sunAzimuth,
        sunElevation: INITIAL_VIEWPORT.sunElevation,
        splitEnabled: false,
        splitPosition: INITIAL_VIEWPORT.splitPosition,
      },
      {
        onCameraBasisChange: (basis) => setCameraBasis(basis),
        onLoadingChange: (isLoading, err) => {
          setLoading(isLoading);
          if (err !== undefined) setErrorMsg(err);
        },
        onTransformCommit: (modelTransform) => {
          history.commit((prev) => ({
            ...prev,
            modelTransform,
          }));
        },
        onModelIngested: () => {
          const cur = history.getPresent();
          history.reset({
            modelTransform: createIdentityTransform(),
            pluginState: {
              ...cur.pluginState,
              manualOverrides: null,
              sculptSnapshot: null,
            },
          });
        },
      }
    );

    const hairPlugin = createMesh2HairStudioPlugin({
      initialConfig: initialCfg,
      initialViewport: INITIAL_VIEWPORT,
      callbacks: {
        onStatsChange: (nextStats) => {
          setStats(nextStats);
          if (pluginRef.current) {
            setReferenceHeadSummary(pluginRef.current.getReferenceHeadSummary());
            setTopologyCompatibility(pluginRef.current.getTopologyCompatibility());
          }
        },
        onBrushCommit: (overrides) => {
          history.commit((prev) => ({
            ...prev,
            pluginState: {
              ...prev.pluginState,
              manualOverrides: overrides,
              sculptSnapshot: null,
            },
          }));
        },
        onSculptCommit: (sculptSnapshot) => {
          history.commit((prev) => ({
            ...prev,
            pluginState: {
              ...prev.pluginState,
              sculptSnapshot,
            },
          }));
        },
        onSculptOverlayChange: updateSculptOverlayDom,
        onRootPointsCommit: (points) => {
          commitRootPointsRef.current(points);
        },
        onRootEditSelectionChange: (idx) => {
          setSelectedRootIndex(idx);
        },
      },
    });

    const hairApi = engine.registerPlugin(hairPlugin);
    engineRef.current = engine;
    pluginRef.current = hairApi;

    let cancelled = false;
    void loadWorkspaceProjectFromIndexedDb().then(async (bundle) => {
      if (cancelled) return;
      if (bundle) {
        const proj = bundle.project;
        setExportDestination(proj.exportDestination);
        setExportSpace(proj.exportSpace);
        setExportFilter(proj.exportFilter);
        setExportTransform(proj.exportTransform);
        setHairCardsConfig(
          sanitizeHairCardsExportConfig(proj.hairCardsConfig)
        );
        setTargetImportFrame(proj.targetImportFrame);
        hairApi.setTargetImportFrame(proj.targetImportFrame);
        const restoredUnfittedFrame = sanitizeUnfittedExportFrame(
          proj.unfittedExportFrame
        );
        setUnfittedExportFrame(restoredUnfittedFrame);
        hairApi.setUnfittedExportFrame(restoredUnfittedFrame);
        setReferenceOverlayAdjustment(proj.referenceOverlayAdjustment);

        if (bundle.referenceHeadGlbBytes) {
          try {
            const refSum = await hairApi.loadReferenceHeadFromBytes(
              bundle.referenceHeadGlbBytes,
              bundle.referenceHeadName || 'metahuman-head.glb',
              proj.referenceOverlayAdjustment
            );
            if (!cancelled) {
              setReferenceHeadSummary(refSum);
              setTopologyCompatibility(hairApi.getTopologyCompatibility());
            }
          } catch {
            if (!cancelled && proj.referenceAnchors) {
              setReferenceHeadSummary(
                hairApi.setSerializedReferenceAnchors(proj.referenceAnchors)
              );
              setTopologyCompatibility(hairApi.getTopologyCompatibility());
            }
          }
        } else if (proj.referenceAnchors) {
          setReferenceHeadSummary(
            hairApi.setSerializedReferenceAnchors(proj.referenceAnchors)
          );
          setTopologyCompatibility(hairApi.getTopologyCompatibility());
        }
      }
      hasRestoredWorkspaceRef.current = true;
    });

    return () => {
      cancelled = true;
      if (cpuRebuildTimerRef.current !== null) {
        window.clearTimeout(cpuRebuildTimerRef.current);
      }
      engine.dispose();
      engineRef.current = null;
      pluginRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const syncViewportAndEnvironment = useCallback(
    (next: HairViewportSettings) => {
      engineRef.current?.applyEnvironmentSettings({
        showGrid: next.showGrid,
        sunAzimuth: next.sunAzimuth,
        sunElevation: next.sunElevation,
        splitEnabled: next.displayMode === 'split',
        splitPosition: next.splitPosition,
      });
      pluginRef.current?.applyViewportSettings(next);
    },
    []
  );

  const applyPipelineConfig = useCallback(
    (
      nextConfig: Mesh2HairPipelineConfig,
      prevConfig: Mesh2HairPipelineConfig
    ) => {
      const hairApi = pluginRef.current;
      if (!hairApi) return;

      const traceOrSegChanged =
        nextConfig.segmentation !== prevConfig.segmentation ||
        nextConfig.trace !== prevConfig.trace;
      const geometryChanged = nextConfig.geometry !== prevConfig.geometry;

      hairApi.updateShaderOnly(nextConfig.shader);

      if (!traceOrSegChanged && !geometryChanged) {
        return;
      }

      if (cpuRebuildTimerRef.current !== null) {
        window.clearTimeout(cpuRebuildTimerRef.current);
        cpuRebuildTimerRef.current = null;
      }

      const delayMs = traceOrSegChanged ? 120 : 80;
      setIsCpuRebuildPending(true);
      cpuRebuildTimerRef.current = window.setTimeout(() => {
        cpuRebuildTimerRef.current = null;
        setIsCpuRebuildPending(false);
        pluginRef.current?.updatePipelineConfig(nextConfig);
      }, delayMs);
    },
    []
  );

  const applyRestoredSnapshot = useCallback(
    (
      prev: StudioHistoryEnvelope<Mesh2HairPluginHistorySlice>,
      next: StudioHistoryEnvelope<Mesh2HairPluginHistorySlice>
    ) => {
      const engine = engineRef.current;
      const hairApi = pluginRef.current;
      if (cpuRebuildTimerRef.current !== null) {
        window.clearTimeout(cpuRebuildTimerRef.current);
        cpuRebuildTimerRef.current = null;
      }
      setIsCpuRebuildPending(false);

      const prevP = prev.pluginState;
      const nextP = next.pluginState;

      setConfig(nextP.config);
      setActivePreset(nextP.activePreset);

      setPhysics((cur) => {
        const nextPhys: ChaosPhysicsConfig = {
          ...nextP.physics,
          enabled: cur.enabled,
        };
        hairApi?.updatePhysicsConfig(nextPhys);
        return nextPhys;
      });

      if (
        engine &&
        !areTransformsEqual(prev.modelTransform, next.modelTransform)
      ) {
        engine.applyModelTransform(next.modelTransform);
      }

      if (hairApi) {
        const overridesChanged = prevP.manualOverrides !== nextP.manualOverrides;
        const configChanged = prevP.config !== nextP.config;
        const sculptChanged = prevP.sculptSnapshot !== nextP.sculptSnapshot;

        if (overridesChanged) {
          if (configChanged) {
            hairApi.updatePipelineConfig(nextP.config);
          }
          hairApi.applyManualOverridesSnapshot(nextP.manualOverrides);
        } else if (configChanged) {
          hairApi.updatePipelineConfig(nextP.config);
        }

        if (
          sculptChanged ||
          (nextP.sculptSnapshot !== null && (configChanged || overridesChanged))
        ) {
          hairApi.applyStrandSculptSnapshot(nextP.sculptSnapshot);
        }

        const prevAdj =
          prevP.referenceOverlayAdjustment ??
          createDefaultReferenceOverlayAdjustment();
        const nextAdj =
          nextP.referenceOverlayAdjustment ??
          createDefaultReferenceOverlayAdjustment();
        if (
          prevAdj.scale !== nextAdj.scale ||
          prevAdj.offsetXMm !== nextAdj.offsetXMm ||
          prevAdj.offsetYMm !== nextAdj.offsetYMm ||
          prevAdj.offsetZMm !== nextAdj.offsetZMm ||
          prevAdj.pitchDeg !== nextAdj.pitchDeg
        ) {
          setReferenceOverlayAdjustment(nextAdj);
          setReferenceHeadSummary(
            hairApi.setReferenceOverlayAdjustment(nextAdj)
          );
          setTopologyCompatibility(hairApi.getTopologyCompatibility());
        } else {
          setReferenceHeadSummary(hairApi.getReferenceHeadSummary());
          setTopologyCompatibility(hairApi.getTopologyCompatibility());
        }
      }
    },
    []
  );

  const handleUndo = useCallback(() => {
    const transition = history.undo();
    if (!transition) return;
    applyRestoredSnapshot(transition.prev, transition.next);
  }, [applyRestoredSnapshot, history]);

  const handleRedo = useCallback(() => {
    const transition = history.redo();
    if (!transition) return;
    applyRestoredSnapshot(transition.prev, transition.next);
  }, [applyRestoredSnapshot, history]);

  const handleUpdateConfig = useCallback(
    (nextConfig: Mesh2HairPipelineConfig) => {
      const prevConfig = history.getPresent().pluginState.config;
      const traceOrSegChanged =
        nextConfig.segmentation !== prevConfig.segmentation ||
        nextConfig.trace !== prevConfig.trace;
      const coalesceKey = inferConfigCoalesceKey(prevConfig, nextConfig);
      history.commit(
        (prev) => ({
          ...prev,
          pluginState: {
            ...prev.pluginState,
            config: nextConfig,
            sculptSnapshot: traceOrSegChanged
              ? null
              : prev.pluginState.sculptSnapshot,
          },
        }),
        coalesceKey
      );
      setConfig(nextConfig);
      applyPipelineConfig(nextConfig, prevConfig);
    },
    [applyPipelineConfig, history]
  );

  const handleSelectPreset = useCallback(
    (presetId: HairStylePresetId) => {
      const prevConfig = history.getPresent().pluginState.config;
      const nextConfig = applyPresetToConfig(prevConfig, presetId);
      history.commit((prev) => ({
        ...prev,
        pluginState: {
          ...prev.pluginState,
          activePreset: presetId,
          config: nextConfig,
          sculptSnapshot: null,
        },
      }));
      if (cpuRebuildTimerRef.current !== null) {
        window.clearTimeout(cpuRebuildTimerRef.current);
        cpuRebuildTimerRef.current = null;
      }
      setIsCpuRebuildPending(false);
      setActivePreset(presetId);
      setConfig(nextConfig);
      pluginRef.current?.updatePipelineConfig(nextConfig);
    },
    [history]
  );

  const handleUpdateShader = useCallback(
    (patch: Partial<Mesh2HairPipelineConfig['shader']>) => {
      const prevConfig = history.getPresent().pluginState.config;
      const nextShader = { ...prevConfig.shader, ...patch };
      const nextConfig: Mesh2HairPipelineConfig = {
        ...prevConfig,
        shader: nextShader,
      };
      const coalesceKey = inferConfigCoalesceKey(prevConfig, nextConfig);
      history.commit(
        (prev) => ({
          ...prev,
          pluginState: { ...prev.pluginState, config: nextConfig },
        }),
        coalesceKey
      );
      setConfig(nextConfig);
      pluginRef.current?.updateShaderOnly(nextShader);
    },
    [history]
  );

  const handleUpdateTextureMode = useCallback(
    (mode: TextureSamplingMode) => {
      const prevConfig = history.getPresent().pluginState.config;
      const nextConfig: Mesh2HairPipelineConfig = {
        ...prevConfig,
        trace: { ...prevConfig.trace, textureMode: mode },
      };
      history.commit((prev) => ({
        ...prev,
        pluginState: { ...prev.pluginState, config: nextConfig },
      }));
      if (cpuRebuildTimerRef.current !== null) {
        window.clearTimeout(cpuRebuildTimerRef.current);
        cpuRebuildTimerRef.current = null;
      }
      setIsCpuRebuildPending(false);
      setConfig(nextConfig);
      pluginRef.current?.updatePipelineConfig(nextConfig);
    },
    [history]
  );

  const handleUpdateViewport = useCallback(
    (patch: Partial<HairViewportSettings>) => {
      setViewport((prev) => {
        const next = { ...prev, ...patch };
        syncViewportAndEnvironment(next);
        return next;
      });
    },
    [syncViewportAndEnvironment]
  );

  const handleCommitRootPoints = useCallback(
    (points: HairRootPoint[] | null) => {
      const prevConfig = history.getPresent().pluginState.config;
      const nextConfig: Mesh2HairPipelineConfig = {
        ...prevConfig,
        segmentation: {
          ...prevConfig.segmentation,
          customRootPoints: points
            ? points.map((p) => [p[0], p[1], p[2]] as HairRootPoint)
            : null,
        },
      };
      handleUpdateConfig(nextConfig);
    },
    [handleUpdateConfig, history]
  );
  commitRootPointsRef.current = handleCommitRootPoints;

  const handleSetRootEditMode = useCallback((enabled: boolean) => {
    setRootEditMode(enabled);
    if (enabled) {
      setPhysics((p) => {
        if (!p.enabled) return p;
        const nextP = { ...p, enabled: false };
        physicsEnabledRef.current = false;
        pluginRef.current?.updatePhysicsConfig(nextP);
        return nextP;
      });
      setBrush((b) => {
        if (!b.enabled) return b;
        const nextB = { ...b, enabled: false };
        pluginRef.current?.setSemanticBrushConfig(nextB);
        return nextB;
      });
      setSculpt((sc) => {
        if (!sc.enabled) return sc;
        const nextSc = { ...sc, enabled: false };
        pluginRef.current?.setGroomSculptConfig(nextSc);
        return nextSc;
      });
      setManipMode('orbit');
      engineRef.current?.setManipMode('orbit');
    }
    pluginRef.current?.setRootEditMode(enabled);
  }, []);

  const handleToggleRootEditMode = useCallback(() => {
    setRootEditMode((prev) => {
      const next = !prev;
      if (next) {
        setPhysics((p) => {
          if (!p.enabled) return p;
          const nextP = { ...p, enabled: false };
          physicsEnabledRef.current = false;
          pluginRef.current?.updatePhysicsConfig(nextP);
          return nextP;
        });
        setBrush((b) => {
          if (!b.enabled) return b;
          const nextB = { ...b, enabled: false };
          pluginRef.current?.setSemanticBrushConfig(nextB);
          return nextB;
        });
        setSculpt((sc) => {
          if (!sc.enabled) return sc;
          const nextSc = { ...sc, enabled: false };
          pluginRef.current?.setGroomSculptConfig(nextSc);
          return nextSc;
        });
        setManipMode('orbit');
        engineRef.current?.setManipMode('orbit');
      }
      pluginRef.current?.setRootEditMode(next);
      return next;
    });
  }, []);

  const handleSelectRootPoint = useCallback((index: number) => {
    setSelectedRootIndex(index);
    pluginRef.current?.selectRootPoint(index);
  }, []);

  const handleAddRootPoint = useCallback(() => {
    if (!rootEditMode) {
      handleSetRootEditMode(true);
    }
    pluginRef.current?.addRootPoint();
  }, [handleSetRootEditMode, rootEditMode]);

  const handleDeleteSelectedRootPoint = useCallback(() => {
    pluginRef.current?.deleteSelectedRootPoint();
  }, []);

  const handleResetRootPoints = useCallback(() => {
    handleCommitRootPoints(null);
  }, [handleCommitRootPoints]);

  const handleUpdateBrush = useCallback(
    (patch: Partial<SemanticBrushConfig>) => {
      setBrush((prev) => {
        const next = { ...prev, ...patch };
        if (next.enabled) {
          setRootEditMode(false);
          pluginRef.current?.setRootEditMode(false);
          setManipMode('orbit');
          engineRef.current?.setManipMode('orbit');
          setSculpt((sc) => {
            if (!sc.enabled) return sc;
            const nextSc = { ...sc, enabled: false };
            pluginRef.current?.setGroomSculptConfig(nextSc);
            return nextSc;
          });
          if (!prev.enabled) {
            setViewport((v) => {
              const nextV: HairViewportSettings = {
                ...v,
                displayMode: 'converted',
                showSemanticZones: true,
              };
              syncViewportAndEnvironment(nextV);
              return nextV;
            });
          }
        }
        pluginRef.current?.setSemanticBrushConfig(next);
        return next;
      });
    },
    [syncViewportAndEnvironment]
  );

  const handleUpdateSculpt = useCallback(
    (patch: Partial<GroomSculptConfig>) => {
      setSculpt((prev) => {
        const next = { ...prev, ...patch };
        if (next.enabled) {
          setRootEditMode(false);
          pluginRef.current?.setRootEditMode(false);
          setManipMode('orbit');
          engineRef.current?.setManipMode('orbit');
          setBrush((b) => {
            if (!b.enabled) return b;
            const nextB = { ...b, enabled: false };
            pluginRef.current?.setSemanticBrushConfig(nextB);
            return nextB;
          });
          setViewport((v) => {
            if (
              v.displayMode === 'original' ||
              v.showSemanticZones ||
              v.showMacroLocks
            ) {
              const nextV: HairViewportSettings = {
                ...v,
                displayMode:
                  v.displayMode === 'original' ? 'converted' : v.displayMode,
                showSemanticZones: false,
                showMacroLocks: false,
              };
              syncViewportAndEnvironment(nextV);
              return nextV;
            }
            return v;
          });
        }
        pluginRef.current?.setGroomSculptConfig(next);
        return next;
      });
    },
    [syncViewportAndEnvironment]
  );

  const handleSelectSculptTool = useCallback(
    (tool: GroomSculptToolId) => {
      setSculptShelfOpen(true);
      handleUpdateSculpt({ enabled: true, tool });
    },
    [handleUpdateSculpt]
  );

  const handleExitSculpt = useCallback(() => {
    handleUpdateSculpt({ enabled: false });
  }, [handleUpdateSculpt]);

  const handleToggleSculptShelf = useCallback(() => {
    setWizardStep((curStep) => {
      if (curStep !== 'shape') {
        setRootEditMode(false);
        pluginRef.current?.setRootEditMode(false);
        setBrush((b) => {
          if (!b.enabled) return b;
          const nextB = { ...b, enabled: false };
          pluginRef.current?.setSemanticBrushConfig(nextB);
          return nextB;
        });
        setPhysics((p) => {
          if (!p.enabled) return p;
          const nextP = { ...p, enabled: false };
          physicsEnabledRef.current = false;
          pluginRef.current?.updatePhysicsConfig(nextP);
          return nextP;
        });
        setViewport((v) => {
          const nextV: HairViewportSettings = {
            ...v,
            displayMode: 'converted',
            showSemanticZones: false,
            showMacroLocks: false,
          };
          syncViewportAndEnvironment(nextV);
          pluginRef.current?.setWizardStep('shape');
          return nextV;
        });
        setSculptShelfOpen(true);
        return 'shape';
      }
      setSculptShelfOpen((prev) => {
        const next = !prev;
        if (!next) {
          handleUpdateSculpt({ enabled: false });
        }
        return next;
      });
      return curStep;
    });
  }, [handleUpdateSculpt, syncViewportAndEnvironment]);

  const handleUpdatePhysics = useCallback(
    (patch: Partial<ChaosPhysicsConfig>) => {
      const prevPhysics = history.getPresent().pluginState.physics;
      const liveEnabled =
        patch.enabled !== undefined ? patch.enabled : physicsEnabledRef.current;
      const nextPhysics: ChaosPhysicsConfig = {
        ...prevPhysics,
        ...patch,
        enabled: liveEnabled,
      };
      const patchKeys = Object.keys(patch);
      const onlyPlaybackToggle =
        patchKeys.length === 1 && patchKeys[0] === 'enabled';

      if (!onlyPlaybackToggle) {
        const coalesceKey = inferPhysicsCoalesceKey(prevPhysics, nextPhysics);
        history.commit(
          (cur) => ({
            ...cur,
            pluginState: {
              ...cur.pluginState,
              physics: {
                ...nextPhysics,
                enabled: cur.pluginState.physics.enabled,
              },
            },
          }),
          coalesceKey
        );
      }

      if (nextPhysics.enabled) {
        setExportPreviewEnabled(false);
      }

      physicsEnabledRef.current = nextPhysics.enabled;
      setPhysics(nextPhysics);
      pluginRef.current?.updatePhysicsConfig(nextPhysics);
    },
    [history]
  );

  // Coordinated 5-step wizard progression (Model -> Markup -> Shape -> Export -> Physics)
  const handleSelectStep = useCallback(
    (nextStep: WizardStepId) => {
      if (
        nextStep !== 'model' &&
        !stats &&
        !hasInitiatedModelLoadRef.current
      ) {
        return;
      }
      setWizardStep((prevStep) => {
        if (prevStep === nextStep) return prevStep;

        const wasExportOrSim =
          prevStep === 'export' || prevStep === 'simulation';
        const nextIsExportOrSim =
          nextStep === 'export' || nextStep === 'simulation';

        if (prevStep === 'export' && nextStep !== 'export') {
          setExportCompareSource(false);
          setReferenceOverlayVisible(false);
          pluginRef.current?.setReferenceOverlayVisible(false);
        }

        if (prevStep === 'simulation' && nextStep !== 'simulation') {
          setPhysics((p) => {
            const nextP = { ...p, enabled: false };
            physicsEnabledRef.current = false;
            pluginRef.current?.updatePhysicsConfig(nextP);
            return nextP;
          });
        }

        if (wasExportOrSim && !nextIsExportOrSim) {
          setExportPreviewEnabled(false);
          setExportCompareSource(false);
          setViewport((v) => {
            const restored: HairViewportSettings = {
              ...v,
              baseMeshVisibility: preSimBaseVisibilityRef.current,
            };
            syncViewportAndEnvironment(restored);
            return restored;
          });
        }

        if (prevStep === 'semantics' && nextStep !== 'semantics') {
          setBrush((b) => {
            if (!b.enabled) return b;
            const nextB = { ...b, enabled: false };
            pluginRef.current?.setSemanticBrushConfig(nextB);
            return nextB;
          });
        }

        if (prevStep === 'shape' && nextStep !== 'shape') {
          setSculpt((sc) => {
            if (!sc.enabled) return sc;
            const nextSc = { ...sc, enabled: false };
            pluginRef.current?.setGroomSculptConfig(nextSc);
            return nextSc;
          });
        }

        if (nextStep === 'model') {
          setRootEditMode(false);
          pluginRef.current?.setRootEditMode(false);
          setBrush((b) => {
            if (!b.enabled) return b;
            const nextB = { ...b, enabled: false };
            pluginRef.current?.setSemanticBrushConfig(nextB);
            return nextB;
          });
          setSculpt((sc) => {
            if (!sc.enabled) return sc;
            const nextSc = { ...sc, enabled: false };
            pluginRef.current?.setGroomSculptConfig(nextSc);
            return nextSc;
          });
          setViewport((v) => {
            const nextV: HairViewportSettings = {
              ...v,
              displayMode: 'original',
              showSemanticZones: false,
              showMacroLocks: false,
              showGrowthZone: false,
              showFlowGuides: false,
            };
            syncViewportAndEnvironment(nextV);
            pluginRef.current?.setWizardStep('model');
            return nextV;
          });
        }

        if (nextStep === 'semantics') {
          setSculpt((sc) => {
            if (!sc.enabled) return sc;
            const nextSc = { ...sc, enabled: false };
            pluginRef.current?.setGroomSculptConfig(nextSc);
            return nextSc;
          });
          setViewport((v) => {
            const nextV: HairViewportSettings = {
              ...v,
              displayMode: 'converted',
              showSemanticZones: true,
              showMacroLocks: false,
            };
            syncViewportAndEnvironment(nextV);
            pluginRef.current?.setWizardStep('semantics');
            return nextV;
          });
        }

        if (nextStep === 'shape') {
          setBrush((b) => {
            if (!b.enabled) return b;
            const nextB = { ...b, enabled: false };
            pluginRef.current?.setSemanticBrushConfig(nextB);
            return nextB;
          });
          setViewport((v) => {
            const nextV: HairViewportSettings = {
              ...v,
              displayMode: 'converted',
              showSemanticZones: false,
              showMacroLocks: false,
            };
            syncViewportAndEnvironment(nextV);
            pluginRef.current?.setWizardStep('shape');
            return nextV;
          });
        }

        if (nextStep === 'export') {
          // Pause live simulation on entry and default to actual physical export preview
          setRootEditMode(false);
          pluginRef.current?.setRootEditMode(false);
          setManipMode('orbit');
          engineRef.current?.setManipMode('orbit');
          setBrush((b) => {
            if (!b.enabled) return b;
            const nextB = { ...b, enabled: false };
            pluginRef.current?.setSemanticBrushConfig(nextB);
            return nextB;
          });
          setSculpt((sc) => {
            if (!sc.enabled) return sc;
            const nextSc = { ...sc, enabled: false };
            pluginRef.current?.setGroomSculptConfig(nextSc);
            return nextSc;
          });
          setPhysics((p) => {
            if (!p.enabled) return p;
            const nextP = { ...p, enabled: false };
            physicsEnabledRef.current = false;
            pluginRef.current?.updatePhysicsConfig(nextP);
            return nextP;
          });
          setExportPreviewEnabled(true);
          setExportCompareSource(false);
          setViewport((v) => {
            if (!wasExportOrSim) {
              preSimBaseVisibilityRef.current = v.baseMeshVisibility;
            }
            const nextV: HairViewportSettings = {
              ...v,
              displayMode: 'converted',
              showSemanticZones: false,
              showMacroLocks: false,
              baseMeshVisibility:
                v.baseMeshVisibility === 'hidden'
                  ? 'faceOnly'
                  : v.baseMeshVisibility,
            };
            syncViewportAndEnvironment(nextV);
            pluginRef.current?.setWizardStep('export');
            return nextV;
          });
        }

        if (nextStep === 'simulation') {
          setRootEditMode(false);
          pluginRef.current?.setRootEditMode(false);
          setBrush((b) => {
            const nextB = { ...b, enabled: false };
            pluginRef.current?.setSemanticBrushConfig(nextB);
            return nextB;
          });
          setSculpt((sc) => {
            if (!sc.enabled) return sc;
            const nextSc = { ...sc, enabled: false };
            pluginRef.current?.setGroomSculptConfig(nextSc);
            return nextSc;
          });
          setExportPreviewEnabled(false);
          setExportCompareSource(false);
          setViewport((v) => {
            if (!wasExportOrSim) {
              preSimBaseVisibilityRef.current = v.baseMeshVisibility;
            }
            const nextV: HairViewportSettings = {
              ...v,
              displayMode: 'converted',
              showSemanticZones: false,
              showMacroLocks: false,
              baseMeshVisibility:
                v.baseMeshVisibility === 'hidden'
                  ? 'faceOnly'
                  : v.baseMeshVisibility,
            };
            syncViewportAndEnvironment(nextV);
            pluginRef.current?.setWizardStep('simulation');
            return nextV;
          });
          setPhysics((p) => {
            const nextP = { ...p, enabled: true };
            physicsEnabledRef.current = true;
            pluginRef.current?.updatePhysicsConfig(nextP);
            return nextP;
          });
        }

        return nextStep;
      });
    },
    [stats, syncViewportAndEnvironment]
  );

  const handleToggleBrushShortcut = useCallback(() => {
    setBrush((prev) => {
      const nextEnabled = !prev.enabled;
      const next = { ...prev, enabled: nextEnabled };
      if (nextEnabled) {
        setRootEditMode(false);
        pluginRef.current?.setRootEditMode(false);
        setManipMode('orbit');
        engineRef.current?.setManipMode('orbit');
        setSculpt((sc) => {
          if (!sc.enabled) return sc;
          const nextSc = { ...sc, enabled: false };
          pluginRef.current?.setGroomSculptConfig(nextSc);
          return nextSc;
        });
        setViewport((v) => {
          const nextV: HairViewportSettings = {
            ...v,
            displayMode: 'converted',
            showSemanticZones: true,
          };
          syncViewportAndEnvironment(nextV);
          return nextV;
        });
      }
      pluginRef.current?.setSemanticBrushConfig(next);
      return next;
    });
  }, [syncViewportAndEnvironment]);

  const handleToggleSemanticZones = useCallback(() => {
    setViewport((prev) => {
      const nextShow = !prev.showSemanticZones;
      const next: HairViewportSettings = {
        ...prev,
        displayMode:
          prev.displayMode === 'original' ? 'converted' : prev.displayMode,
        showSemanticZones: nextShow,
      };
      syncViewportAndEnvironment(next);
      return next;
    });
  }, [syncViewportAndEnvironment]);

  const handleToggleMacroLocks = useCallback(() => {
    setViewport((prev) => {
      const nextShow = !prev.showMacroLocks;
      const next: HairViewportSettings = {
        ...prev,
        displayMode:
          prev.displayMode === 'original' ? 'converted' : prev.displayMode,
        showSemanticZones: nextShow ? false : prev.showSemanticZones,
        showMacroLocks: nextShow,
      };
      syncViewportAndEnvironment(next);
      return next;
    });
  }, [syncViewportAndEnvironment]);

  const handleToggleGrowthZone = useCallback(() => {
    setViewport((prev) => {
      const nextShow = !prev.showGrowthZone;
      const next: HairViewportSettings = {
        ...prev,
        displayMode:
          prev.displayMode === 'original' ? 'converted' : prev.displayMode,
        showGrowthZone: nextShow,
      };
      syncViewportAndEnvironment(next);
      return next;
    });
  }, [syncViewportAndEnvironment]);

  const handleSelectDisplayMode = useCallback(
    (displayMode: ViewDisplayMode) => {
      setViewport((prev) => {
        const next: HairViewportSettings =
          displayMode === 'converted'
            ? {
                ...prev,
                displayMode: 'converted',
                showSemanticZones: false,
                showMacroLocks: false,
                showGrowthZone: false,
              }
            : displayMode === 'split'
              ? {
                  ...prev,
                  displayMode: 'split',
                  showSemanticZones: false,
                  showMacroLocks: false,
                  baseMeshVisibility:
                    prev.baseMeshVisibility === 'hidden'
                      ? 'faceOnly'
                      : prev.baseMeshVisibility,
                }
              : {
                  ...prev,
                  displayMode,
                };
        syncViewportAndEnvironment(next);
        return next;
      });
    },
    [syncViewportAndEnvironment]
  );

  const handleToggleBaseReference = useCallback(() => {
    setViewport((prev) => {
      const isConvertedOrSplit =
        prev.displayMode === 'converted' || prev.displayMode === 'split';
      const isHidden =
        prev.displayMode === 'hairOnly' ||
        !isConvertedOrSplit ||
        prev.baseMeshVisibility === 'hidden';
      const nextBase: BaseMeshVisibility = isHidden ? 'faceOnly' : 'hidden';
      const nextDisplayMode: ViewDisplayMode =
        prev.displayMode === 'split' ? 'split' : 'converted';
      preSimBaseVisibilityRef.current = nextBase;
      const next: HairViewportSettings = {
        ...prev,
        displayMode: nextDisplayMode,
        showSemanticZones: false,
        baseMeshVisibility: nextBase,
      };
      syncViewportAndEnvironment(next);
      return next;
    });
  }, [syncViewportAndEnvironment]);

  const handleToggleSplitCompare = useCallback(() => {
    setViewport((prev) => {
      const nextMode = prev.displayMode === 'split' ? 'converted' : 'split';
      const next: HairViewportSettings =
        nextMode === 'split'
          ? {
              ...prev,
              displayMode: 'split',
              showSemanticZones: false,
              showMacroLocks: false,
              baseMeshVisibility:
                prev.baseMeshVisibility === 'hidden'
                  ? 'faceOnly'
                  : prev.baseMeshVisibility,
            }
          : {
              ...prev,
              displayMode: 'converted',
            };
      syncViewportAndEnvironment(next);
      return next;
    });
  }, [syncViewportAndEnvironment]);

  const handleSelectManipMode = useCallback((mode: ManipMode) => {
    setManipMode(mode);
    setRootEditMode(false);
    pluginRef.current?.setRootEditMode(false);
    setBrush((b) => {
      if (!b.enabled) return b;
      const nextB = { ...b, enabled: false };
      pluginRef.current?.setSemanticBrushConfig(nextB);
      return nextB;
    });
    setSculpt((sc) => {
      if (!sc.enabled) return sc;
      const nextSc = { ...sc, enabled: false };
      pluginRef.current?.setGroomSculptConfig(nextSc);
      return nextSc;
    });
    engineRef.current?.setManipMode(mode);
  }, []);

  const resetSemanticsToAutoForNewMesh = useCallback(() => {
    setRootEditMode(false);
    pluginRef.current?.setRootEditMode(false);
    const present = history.getPresent();
    const nextCfg: Mesh2HairPipelineConfig = {
      ...present.pluginState.config,
      segmentation: {
        ...present.pluginState.config.segmentation,
        characterArchetype: 'auto',
        hairstyleType: 'auto',
        facialHairMode: 'auto',
        enableScalpHair: 'auto',
        enableMustache: 'auto',
        enableBeard: 'auto',
        enableStubble: 'auto',
        enableEyebrows: 'auto',
        regionMode: undefined,
        customRootPoints: null,
      },
    };
    history.reset({
      modelTransform: createIdentityTransform(),
      pluginState: {
        ...present.pluginState,
        config: nextCfg,
        manualOverrides: null,
        sculptSnapshot: null,
      },
    });
    setConfig(nextCfg);
    if (cpuRebuildTimerRef.current !== null) {
      window.clearTimeout(cpuRebuildTimerRef.current);
      cpuRebuildTimerRef.current = null;
    }
    setIsCpuRebuildPending(false);
    pluginRef.current?.updatePipelineConfig(nextCfg);
  }, [history]);

  const handleUploadFile = useCallback(
    (file: File) => {
      hasInitiatedModelLoadRef.current = true;
      setSplashOpen(false);
      setActiveExample(null);
      resetSemanticsToAutoForNewMesh();
      void engineRef.current?.loadModelFromFile(file);
    },
    [resetSemanticsToAutoForNewMesh]
  );

  const handleLoadExample = useCallback(
    (exampleId: ExampleModelId) => {
      hasInitiatedModelLoadRef.current = true;
      setSplashOpen(false);
      const target = exampleModels[exampleId];
      setActiveExample(exampleId);
      resetSemanticsToAutoForNewMesh();
      void engineRef.current?.loadModelFromUrl(target.url, target.name);
    },
    [exampleModels, resetSemanticsToAutoForNewMesh]
  );

  const handleDismissSplash = useCallback(() => {
    setSplashOpen(false);
    if (!hasInitiatedModelLoadRef.current && !stats) {
      handleLoadExample(initialExampleId);
    }
  }, [handleLoadExample, initialExampleId, stats]);

  const getCleanBaseName = useCallback(() => {
    return (stats?.modelName ?? 'model')
      .replace(/\.(glb|gltf)$/i, '')
      .replace(/\s+/g, '_');
  }, [stats?.modelName]);

  const getExportGroupSuffix = useCallback(() => {
    if (exportFilter.preset === 'scalpOnly') return '-scalp-only';
    if (exportFilter.preset === 'facialOnly') return '-facial-only';
    if (exportFilter.preset === 'custom') return '-filtered';
    return '';
  }, [exportFilter.preset]);

  const handleToggleExportPreview = useCallback(
    (nextEnabled: boolean) => {
      setExportPreviewEnabled(nextEnabled);
      if (nextEnabled) {
        setPhysics((p) => {
          if (!p.enabled) return p;
          const nextP = { ...p, enabled: false };
          physicsEnabledRef.current = false;
          pluginRef.current?.updatePhysicsConfig(nextP);
          return nextP;
        });
        setViewport((v) => {
          const nextV: HairViewportSettings = {
            ...v,
            displayMode:
              v.displayMode === 'original' ? 'converted' : v.displayMode,
            baseMeshVisibility:
              v.baseMeshVisibility === 'hidden'
                ? 'faceOnly'
                : v.baseMeshVisibility,
          };
          syncViewportAndEnvironment(nextV);
          return nextV;
        });
      }
    },
    [syncViewportAndEnvironment]
  );

  const handleChangeExportTransform = useCallback(
    (rawNext: GroomExportTransform) => {
      const sanitized = sanitizeGroomExportTransform(rawNext);
      setExportTransform(sanitized);
      if (
        !exportPreviewEnabled &&
        (wizardStep === 'export' || wizardStep === 'simulation') &&
        stats
      ) {
        handleToggleExportPreview(true);
      }
    },
    [exportPreviewEnabled, handleToggleExportPreview, stats, wizardStep]
  );

  const handleRefreshTargetFit = useCallback(() => {
    if (cpuRebuildTimerRef.current !== null) {
      window.clearTimeout(cpuRebuildTimerRef.current);
      cpuRebuildTimerRef.current = null;
    }
    setIsCpuRebuildPending(false);
    const hairApi = pluginRef.current;
    if (hairApi) {
      hairApi.updatePipelineConfig(latestConfigRef.current, {
        forceTrace: true,
      });
      setReferenceHeadSummary(hairApi.getReferenceHeadSummary());
      setTopologyCompatibility(hairApi.getTopologyCompatibility());
    }
    engineRef.current?.frameModel();
  }, []);

  const handleUploadReferenceHeadFile = useCallback(
    async (file: File) => {
      const hairApi = pluginRef.current;
      if (!hairApi) return;
      setErrorMsg(null);
      try {
        if (cpuRebuildTimerRef.current !== null) {
          window.clearTimeout(cpuRebuildTimerRef.current);
          cpuRebuildTimerRef.current = null;
          setIsCpuRebuildPending(false);
          hairApi.updatePipelineConfig(latestConfigRef.current);
        }
        const refSummary = await hairApi.loadReferenceHeadFromFile(file);
        setReferenceHeadSummary(refSummary);
        setReferenceOverlayAdjustment(hairApi.getReferenceOverlayAdjustment());
        setTopologyCompatibility(hairApi.getTopologyCompatibility());
        if (!targetHeadSummary) {
          setExportCompareSource(false);
          hairApi.setReferenceOverlayVisible(true);
          setReferenceOverlayVisible(true);
        } else {
          hairApi.setReferenceOverlayVisible(false);
          setReferenceOverlayVisible(false);
          if (wizardStep === 'export' && stats) {
            handleToggleExportPreview(true);
            engineRef.current?.frameModel();
          }
        }
      } catch (err) {
        setErrorMsg(
          err instanceof Error ? err.message : t.app.errorLoadReferenceGlb
        );
      }
    },
    [
      handleToggleExportPreview,
      stats,
      t.app.errorLoadReferenceGlb,
      targetHeadSummary,
      wizardStep,
    ]
  );

  const handleClearReferenceHead = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    hairApi.clearReferenceHead();
    setReferenceHeadSummary(null);
    setReferenceOverlayVisible(false);
    setTopologyCompatibility(hairApi.getTopologyCompatibility());
  }, []);

  const handleUseTargetAsReference = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    const refSummary = hairApi.useTargetHeadAsReference();
    setReferenceHeadSummary(refSummary);
    setReferenceOverlayAdjustment(hairApi.getReferenceOverlayAdjustment());
    setTopologyCompatibility(hairApi.getTopologyCompatibility());
    hairApi.setReferenceOverlayVisible(false);
    setReferenceOverlayVisible(false);
    if (wizardStep === 'export' && stats) {
      handleToggleExportPreview(true);
      engineRef.current?.frameModel();
    }
  }, [handleToggleExportPreview, stats, wizardStep]);

  const handleUseReferenceAsTarget = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    const tgtSummary = hairApi.useReferenceHeadAsTarget();
    if (!tgtSummary) return;
    setTargetHeadSummary(tgtSummary);
    setTargetFitLifecycle(
      tgtSummary.scalpTriangleCount === 0 ? 'failedNoScalp' : 'idle'
    );
    setFailedTargetName(null);
    setReferenceOverlayVisible(false);
    setExportCompareSource(false);
    setTopologyCompatibility(hairApi.getTopologyCompatibility());
    if (wizardStep === 'export' && stats) {
      handleToggleExportPreview(true);
      engineRef.current?.frameModel();
    }
  }, [handleToggleExportPreview, stats, wizardStep]);

  const handleToggleReferenceOverlay = useCallback((visible: boolean) => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    if (visible) {
      setExportCompareSource(false);
    }
    hairApi.setReferenceOverlayVisible(visible);
    setReferenceOverlayVisible(hairApi.isReferenceOverlayVisible());
    engineRef.current?.frameModel();
  }, []);

  const handlePreviewReferenceOverlayAdjustment = useCallback(
    (next: ReferenceOverlayAdjustment) => {
      const clean = sanitizeReferenceOverlayAdjustment(next);
      pluginRef.current?.previewReferenceOverlayAdjustment(clean);
    },
    []
  );

  const handleCommitReferenceOverlayAdjustment = useCallback(
    (next: ReferenceOverlayAdjustment) => {
      const hairApi = pluginRef.current;
      if (!hairApi) return;
      const clean = sanitizeReferenceOverlayAdjustment(next);
      setReferenceOverlayAdjustment(clean);
      const refSummary = hairApi.setReferenceOverlayAdjustment(clean);
      setReferenceHeadSummary(refSummary);
      setTopologyCompatibility(hairApi.getTopologyCompatibility());
      history.commit(
        (prev) => ({
          ...prev,
          pluginState: {
            ...prev.pluginState,
            referenceOverlayAdjustment: clean,
          },
        }),
        'refOverlayAdj'
      );
    },
    [history]
  );

  const handleSaveProjectJson = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    const doc = createProjectDocumentV1({
      sourceModelName: stats?.modelName ?? 'model.glb',
      activeExample,
      activePreset,
      config,
      manualOverrides: hairApi.getManualOverridesSnapshot(),
      exportDestination,
      exportSpace,
      exportFilter,
      exportTransform,
      hairCardsConfig,
      targetImportFrame,
      unfittedExportFrame,
      referenceOverlayAdjustment,
      referenceAnchors: hairApi.getSerializedReferenceAnchors(),
    });
    const blob = new Blob([serializeProjectToJsonString(doc)], {
      type: 'application/json',
    });
    triggerBlobDownload(blob, `${getCleanBaseName()}.mesh2hair.json`);
  }, [
    activeExample,
    activePreset,
    config,
    exportDestination,
    exportFilter,
    exportSpace,
    exportTransform,
    getCleanBaseName,
    hairCardsConfig,
    referenceOverlayAdjustment,
    stats?.modelName,
    targetImportFrame,
    unfittedExportFrame,
  ]);

  const handleLoadProjectJsonFile = useCallback(
    async (file: File) => {
      const hairApi = pluginRef.current;
      const engine = engineRef.current;
      if (!hairApi || !engine) return;
      setErrorMsg(null);
      try {
        const text = await file.text();
        const proj = parseProjectFromJsonString(text);

        if (
          proj.activeExample &&
          proj.activeExample !== activeExample &&
          exampleModels[proj.activeExample]
        ) {
          hasInitiatedModelLoadRef.current = true;
          setSplashOpen(false);
          setActiveExample(proj.activeExample);
          const ex = exampleModels[proj.activeExample];
          await engine.loadModelFromUrl(ex.url, ex.name);
        }

        setActivePreset(proj.activePreset);
        setConfig(proj.config);
        setExportDestination(proj.exportDestination);
        setExportSpace(proj.exportSpace);
        setExportFilter(proj.exportFilter);
        setExportTransform(proj.exportTransform);
        setHairCardsConfig(
          sanitizeHairCardsExportConfig(proj.hairCardsConfig)
        );
        setTargetImportFrame(proj.targetImportFrame);
        hairApi.setTargetImportFrame(proj.targetImportFrame);
        const restoredUnfittedFrame = sanitizeUnfittedExportFrame(
          proj.unfittedExportFrame
        );
        setUnfittedExportFrame(restoredUnfittedFrame);
        hairApi.setUnfittedExportFrame(restoredUnfittedFrame);
        setReferenceOverlayAdjustment(proj.referenceOverlayAdjustment);

        hairApi.updatePipelineConfig(proj.config, {
          forceSegment: true,
          forceTrace: true,
        });
        if (proj.manualOverrides) {
          hairApi.applyManualOverridesSnapshot(
            new Int8Array(proj.manualOverrides)
          );
        }
        hairApi.setReferenceOverlayAdjustment(proj.referenceOverlayAdjustment);
        if (proj.referenceAnchors) {
          setReferenceHeadSummary(
            hairApi.setSerializedReferenceAnchors(proj.referenceAnchors)
          );
        } else {
          setReferenceHeadSummary(hairApi.getReferenceHeadSummary());
        }
        setTopologyCompatibility(hairApi.getTopologyCompatibility());

        history.reset({
          modelTransform: createIdentityTransform(),
          pluginState: {
            config: proj.config,
            activePreset: proj.activePreset,
            physics,
            manualOverrides: proj.manualOverrides
              ? new Int8Array(proj.manualOverrides)
              : null,
            sculptSnapshot: null,
            referenceOverlayAdjustment: proj.referenceOverlayAdjustment,
          },
        });
      } catch (err) {
        setErrorMsg(
          err instanceof Error ? err.message : t.app.errorLoadProjectJson
        );
      }
    },
    [activeExample, exampleModels, history, physics, t.app.errorLoadProjectJson]
  );

  const handleUploadTargetHeadFile = useCallback(
    async (file: File) => {
      const hairApi = pluginRef.current;
      if (!hairApi) return;
      setErrorMsg(null);
      setTargetFitLifecycle('fitting');
      setFailedTargetName(file.name);
      setExportCompareSource(false);
      setReferenceOverlayVisible(false);
      hairApi.setReferenceOverlayVisible(false);

      // Yield a paint tick so fitting progress renders before GLB parse + scalp BVH fitting
      await new Promise<void>((resolve) =>
        window.setTimeout(() => resolve(), 24)
      );

      try {
        if (cpuRebuildTimerRef.current !== null) {
          window.clearTimeout(cpuRebuildTimerRef.current);
          cpuRebuildTimerRef.current = null;
          setIsCpuRebuildPending(false);
          hairApi.updatePipelineConfig(latestConfigRef.current);
        }
        const summary = await hairApi.loadTargetHeadFromFile(file);
        setTargetHeadSummary(summary);
        setTopologyCompatibility(hairApi.getTopologyCompatibility());
        setExportPreviewShowTargetHead(true);
        if (summary.scalpTriangleCount === 0) {
          setTargetFitLifecycle('failedNoScalp');
        } else {
          setTargetFitLifecycle('idle');
          setFailedTargetName(null);
        }
        if (
          (wizardStep === 'export' || wizardStep === 'simulation') &&
          stats
        ) {
          handleToggleExportPreview(true);
        }
      } catch (err) {
        hairApi.clearTargetHead();
        setTargetHeadSummary(null);
        setTopologyCompatibility(hairApi.getTopologyCompatibility());
        setTargetFitLifecycle('failedParse');
        setErrorMsg(
          err instanceof Error ? err.message : t.app.errorLoadTargetGlb
        );
      }
    },
    [handleToggleExportPreview, stats, t.app.errorLoadTargetGlb, wizardStep]
  );

  const handleClearTargetHead = useCallback(() => {
    const hairApi = pluginRef.current;
    hairApi?.clearTargetHead();
    setTargetHeadSummary(null);
    setTopologyCompatibility(hairApi?.getTopologyCompatibility() ?? null);
    setTargetFitLifecycle('idle');
    setFailedTargetName(null);
    setExportCompareSource(false);
  }, []);

  const handleChangeTargetImportFrame = useCallback(
    (nextFrame: TargetImportFrame) => {
      setTargetImportFrame(nextFrame);
      pluginRef.current?.setTargetImportFrame(nextFrame);
    },
    []
  );

  const handleChangeUnfittedExportFrame = useCallback(
    (nextFrame: UnfittedExportFrame) => {
      setUnfittedExportFrame(nextFrame);
      pluginRef.current?.setUnfittedExportFrame(nextFrame);
    },
    []
  );

  const handleExportCameraView = useCallback(
    (view: 'front' | 'side' | 'back') => {
      if (view === 'front') {
        engineRef.current?.setCameraPreset('front');
        return;
      }
      if (view === 'back') {
        engineRef.current?.setCameraPreset('back');
        return;
      }
      const nextPreset: CameraPreset =
        cameraBasis.viewKey === 'right' ? 'left' : 'right';
      engineRef.current?.setCameraPreset(nextPreset);
    },
    [cameraBasis.viewKey]
  );

  const handleFrameExportFit = useCallback(() => {
    if (
      !exportPreviewEnabled &&
      (wizardStep === 'export' || wizardStep === 'simulation') &&
      stats
    ) {
      handleToggleExportPreview(true);
    }
    engineRef.current?.frameModel();
  }, [exportPreviewEnabled, handleToggleExportPreview, stats, wizardStep]);

  const handleChangeHairCardsConfig = useCallback(
    (patch: Partial<HairCardsExportConfig>) => {
      setHairCardsConfig((prev) =>
        sanitizeHairCardsExportConfig({ ...prev, ...patch })
      );
    },
    []
  );

  useEffect(() => {
    pluginRef.current?.setExportPreview({
      enabled:
        (wizardStep === 'export' || wizardStep === 'simulation') &&
        exportPreviewEnabled &&
        Boolean(stats),
      mode: exportDestination === 'hairCards' ? 'hairCards' : 'strands',
      showGuides: exportPreviewShowGuides,
      showTargetHead: exportPreviewShowTargetHead,
      compareSource: wizardStep === 'export' && exportCompareSource,
      targetImportFrame,
      transform: exportTransform,
      filter: exportFilter,
      hairCards: hairCardsConfig,
    });
  }, [
    wizardStep,
    exportDestination,
    exportPreviewEnabled,
    exportPreviewShowGuides,
    exportPreviewShowTargetHead,
    exportCompareSource,
    targetImportFrame,
    exportTransform,
    exportFilter,
    hairCardsConfig,
    targetHeadSummary,
    stats,
  ]);

  // Auto-persist workspace project & reference LOD0 anchors to browser IndexedDB
  useEffect(() => {
    if (!hasRestoredWorkspaceRef.current) return;
    const hairApi = pluginRef.current;
    if (!hairApi) return;

    const timer = window.setTimeout(() => {
      const doc = createProjectDocumentV1({
        sourceModelName: stats?.modelName ?? 'model.glb',
        activeExample,
        activePreset,
        config,
        manualOverrides: hairApi.getManualOverridesSnapshot(),
        exportDestination,
        exportSpace,
        exportFilter,
        exportTransform,
        hairCardsConfig,
        targetImportFrame,
        unfittedExportFrame,
        referenceOverlayAdjustment,
        referenceAnchors: hairApi.getSerializedReferenceAnchors(),
      });
      void saveWorkspaceProjectToIndexedDb({
        project: doc,
        referenceHeadGlbBytes: hairApi.getReferenceHeadBytes(),
        referenceHeadName: referenceHeadSummary?.name ?? null,
      });
    }, 380);

    return () => window.clearTimeout(timer);
  }, [
    activeExample,
    activePreset,
    config,
    exportDestination,
    exportFilter,
    exportSpace,
    exportTransform,
    hairCardsConfig,
    referenceHeadSummary,
    referenceOverlayAdjustment,
    stats,
    targetImportFrame,
    unfittedExportFrame,
  ]);

  const exportBoundsCm = useMemo(
    () =>
      stats
        ? pluginRef.current?.getExportBoundsCm(exportFilter, exportTransform) ??
          null
        : null,
    [
      stats,
      exportFilter,
      exportTransform,
      referenceHeadSummary,
      referenceOverlayAdjustment,
      topologyCompatibility,
      targetHeadSummary,
      targetImportFrame,
      unfittedExportFrame,
    ]
  );

  const physicalExportMetrics = useMemo(
    () =>
      stats
        ? pluginRef.current?.getPhysicalExportMetrics(
            exportFilter,
            exportTransform
          ) ?? null
        : null,
    [
      stats,
      exportFilter,
      exportTransform,
      referenceHeadSummary,
      referenceOverlayAdjustment,
      topologyCompatibility,
      targetHeadSummary,
      targetImportFrame,
      unfittedExportFrame,
      config.geometry.strandWidth,
      config.geometry.facialStrandWidth,
      config.geometry.physicalFiberDiameterMm,
      config.geometry.tipTaperPower,
    ]
  );

  const hairCardsMetrics = useMemo<HairCardsExportMetrics | null>(
    () =>
      stats && exportDestination === 'hairCards'
        ? pluginRef.current?.getHairCardsExportMetrics(
            exportFilter,
            exportTransform,
            hairCardsConfig
          ) ?? null
        : null,
    [
      stats,
      exportDestination,
      exportFilter,
      exportTransform,
      hairCardsConfig,
      referenceHeadSummary,
      referenceOverlayAdjustment,
      topologyCompatibility,
      targetHeadSummary,
      targetImportFrame,
      unfittedExportFrame,
      config.geometry.strandWidth,
      config.geometry.facialStrandWidth,
      config.geometry.physicalFiberDiameterMm,
      config.geometry.tipTaperPower,
    ]
  );

  const { effectiveTargetFitStatus, targetFitFailureKind } = useMemo((): {
    effectiveTargetFitStatus: TargetFitStatus;
    targetFitFailureKind: TargetFitFailureKind;
  } => {
    if (targetFitLifecycle === 'fitting') {
      return {
        effectiveTargetFitStatus: 'fitting',
        targetFitFailureKind: 'none',
      };
    }
    if (targetFitLifecycle === 'failedParse') {
      return {
        effectiveTargetFitStatus: 'failed',
        targetFitFailureKind: 'parse',
      };
    }
    if (
      targetFitLifecycle === 'failedNoScalp' ||
      (targetHeadSummary && targetHeadSummary.scalpTriangleCount === 0)
    ) {
      return {
        effectiveTargetFitStatus: 'failed',
        targetFitFailureKind: 'noScalp',
      };
    }
    if (!targetHeadSummary) {
      return {
        effectiveTargetFitStatus: 'unfitted',
        targetFitFailureKind: 'none',
      };
    }
    if (isCpuRebuildPending) {
      return {
        effectiveTargetFitStatus: 'stale',
        targetFitFailureKind: 'none',
      };
    }
    if (!referenceHeadSummary) {
      return {
        effectiveTargetFitStatus: 'failed',
        targetFitFailureKind: 'missingReference',
      };
    }
    if (topologyCompatibility && !topologyCompatibility.compatible) {
      return {
        effectiveTargetFitStatus: 'failed',
        targetFitFailureKind: 'topologyMismatch',
      };
    }
    if (
      physicalExportMetrics &&
      exportFilter.headHair &&
      physicalExportMetrics.totalTargetScalpRoots > 0 &&
      (physicalExportMetrics.fittedTargetRoots === 0 ||
        (physicalExportMetrics.targetResiduals !== null &&
          physicalExportMetrics.targetResiduals.p95AbsMm > 15))
    ) {
      return {
        effectiveTargetFitStatus: 'failed',
        targetFitFailureKind: 'highResidual',
      };
    }
    return {
      effectiveTargetFitStatus: 'fitted',
      targetFitFailureKind: 'none',
    };
  }, [
    exportFilter.headHair,
    isCpuRebuildPending,
    physicalExportMetrics,
    referenceHeadSummary,
    targetFitLifecycle,
    targetHeadSummary,
    topologyCompatibility,
  ]);

  const handleExportGLB = useCallback(async () => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    setExportingGlb(true);
    try {
      const blob = await hairApi.exportHairGLB(exportFilter, exportTransform);
      const groupTag = getExportGroupSuffix();
      const glbSuffix =
        exportFilter.preset === 'scalpOnly'
          ? '-scalp-only.glb'
          : exportFilter.includeMannequin
            ? `${groupTag}-with-mannequin.glb`
            : `${groupTag || '-hair-only'}.glb`;
      triggerBlobDownload(blob, `${getCleanBaseName()}${glbSuffix}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : t.app.errorExportGlb);
    } finally {
      setExportingGlb(false);
    }
  }, [
    exportFilter,
    exportTransform,
    getCleanBaseName,
    getExportGroupSuffix,
    t.app.errorExportGlb,
  ]);

  const handleExportCurvesJSON = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    try {
      const doc = hairApi.exportCurvesJSON(
        exportSpace,
        exportFilter,
        exportTransform
      );
      const blob = new Blob([JSON.stringify(doc, null, 2)], {
        type: 'application/json',
      });
      triggerBlobDownload(
        blob,
        `${getCleanBaseName()}${getExportGroupSuffix()}-groom-curves.json`
      );
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : t.app.errorExportCurvesJson
      );
    }
  }, [
    exportFilter,
    exportSpace,
    exportTransform,
    getCleanBaseName,
    getExportGroupSuffix,
    t.app.errorExportCurvesJson,
  ]);

  const handleExportBlenderOBJ = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    try {
      const objText = hairApi.exportBlenderCurvesOBJ(
        exportSpace,
        exportFilter,
        exportTransform
      );
      const blob = new Blob([objText], { type: 'text/plain;charset=utf-8' });
      triggerBlobDownload(
        blob,
        `${getCleanBaseName()}${getExportGroupSuffix()}-blender-curves.obj`
      );
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : t.app.errorExportBlenderObj
      );
    }
  }, [
    exportFilter,
    exportSpace,
    exportTransform,
    getCleanBaseName,
    getExportGroupSuffix,
    t.app.errorExportBlenderObj,
  ]);

  const handleExportAlembic = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    try {
      // Direct Groom .ABC and Blender .ZIP share the unified canonical UE5 Z-Up cm Groom contract
      const abcBlob = hairApi.exportGroomAlembic(
        'ue5MetaHumanCentimeters',
        exportFilter,
        exportTransform
      );
      const groupTag = getExportGroupSuffix();
      const unfittedTag = targetHeadSummary ? '' : '-unfitted';
      triggerBlobDownload(
        abcBlob,
        `${getCleanBaseName()}${groupTag}${unfittedTag}-ue5-groom.abc`
      );
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : t.app.errorExportAlembic
      );
    }
  }, [
    exportFilter,
    exportTransform,
    getCleanBaseName,
    getExportGroupSuffix,
    t.app.errorExportAlembic,
    targetHeadSummary,
  ]);

  const handleExportMetaHumanBundle = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    try {
      // Deliver ONE real .zip archive containing matched <base>-groom-curves.json + import_<base>_to_metahuman.py
      // so Chrome and other browsers never block a second automatic file download.
      const zipResult = hairApi.exportBlenderMetaHumanZip({
        locale,
        coordinateSpace: 'ue5MetaHumanCentimeters',
        exportFilter,
        exportTransform,
        unfittedLabel: targetHeadSummary === null,
      });
      triggerBlobDownload(zipResult.blob, zipResult.zipFilename);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : t.app.errorExportMetaHuman
      );
    }
  }, [
    exportFilter,
    exportTransform,
    locale,
    t.app.errorExportMetaHuman,
    targetHeadSummary,
  ]);

  const handleExportHairCardsGLB = useCallback(() => {
    const hairApi = pluginRef.current;
    if (!hairApi) return;
    try {
      const result = hairApi.exportHairCardsGLB({
        hairCardsConfig,
        exportFilter,
        exportTransform,
        unfittedLabel: targetHeadSummary === null,
      });
      triggerBlobDownload(result.blob, result.filename);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : t.app.errorExportHairCards
      );
    }
  }, [
    exportFilter,
    exportTransform,
    hairCardsConfig,
    t.app.errorExportHairCards,
    targetHeadSummary,
  ]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (splashOpen) return;

      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.ctrlKey || e.metaKey) {
        const lower = e.key.toLowerCase();
        if (lower === 'z') {
          e.preventDefault();
          if (e.shiftKey) {
            handleRedo();
          } else {
            handleUndo();
          }
          return;
        }
        if (lower === 'y' && !e.shiftKey) {
          e.preventDefault();
          handleRedo();
          return;
        }
        return;
      }

      if (e.altKey) return;

      if (e.key === 'Tab') {
        e.preventDefault();
        if (!stats) return;
        if (wizardStep === 'model') {
          handleSelectStep('semantics');
          handleSetRootEditMode(true);
        } else if (wizardStep !== 'simulation' && wizardStep !== 'export') {
          handleToggleRootEditMode();
        }
        return;
      }

      if (rootEditMode) {
        const k = e.key.toLowerCase();
        if (k === 'x' || k === 'delete' || k === 'backspace') {
          e.preventDefault();
          handleDeleteSelectedRootPoint();
          return;
        }
        if (k === 'a') {
          e.preventDefault();
          handleAddRootPoint();
          return;
        }
        if (k === 'escape') {
          e.preventDefault();
          handleSetRootEditMode(false);
          return;
        }
      }

      switch (e.key.toLowerCase()) {
        case 'escape':
          handleSetRootEditMode(false);
          handleSelectManipMode('orbit');
          handleUpdateBrush({ enabled: false });
          handleExitSculpt();
          if (exportCompareSource) {
            setExportCompareSource(false);
          }
          break;
        case 'b':
          if (!stats) break;
          if (wizardStep === 'model') {
            handleSelectStep('semantics');
            handleUpdateBrush({ enabled: true });
          } else if (wizardStep !== 'simulation' && wizardStep !== 'export') {
            handleToggleBrushShortcut();
          }
          break;
        case 'c':
          if (!stats) break;
          if (wizardStep === 'shape' || wizardStep === 'simulation') {
            handleToggleSculptShelf();
          }
          break;
        case '[':
          if (sculpt.enabled) {
            handleUpdateSculpt({
              radiusPx: Math.max(20, sculpt.radiusPx - 8),
            });
          }
          break;
        case ']':
          if (sculpt.enabled) {
            handleUpdateSculpt({
              radiusPx: Math.min(170, sculpt.radiusPx + 8),
            });
          }
          break;
        case 'z':
          if (stats && wizardStep !== 'model') {
            handleToggleSemanticZones();
          }
          break;
        case 'n':
          setRenderMenuOpen((v) => !v);
          break;
        case 'g':
          handleSelectManipMode(
            manipMode === 'translate' ? 'orbit' : 'translate'
          );
          break;
        case 'r':
          handleSelectManipMode(manipMode === 'rotate' ? 'orbit' : 'rotate');
          break;
        case 's':
          handleSelectManipMode(manipMode === 'scale' ? 'orbit' : 'scale');
          break;
        case 'l':
          if (stats && wizardStep !== 'model') {
            handleToggleMacroLocks();
          }
          break;
        case 'f':
        case '.':
          engineRef.current?.frameModel();
          break;
        case '5':
          engineRef.current?.toggleProjection();
          break;
        case '1':
          engineRef.current?.setCameraPreset('front');
          break;
        case '3':
          engineRef.current?.setCameraPreset('right');
          break;
        case '7':
          engineRef.current?.setCameraPreset('top');
          break;
        case '0':
        case 'home':
          engineRef.current?.setCameraPreset('home');
          break;
        case 'h':
          setSidebarOpen((v) => !v);
          break;
        case 'm':
          if (stats && (wizardStep === 'shape' || wizardStep === 'simulation')) {
            handleToggleBaseReference();
          }
          break;
        default:
          break;
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    exportCompareSource,
    handleAddRootPoint,
    handleDeleteSelectedRootPoint,
    handleExitSculpt,
    handleRedo,
    handleSelectManipMode,
    handleSelectStep,
    handleSetRootEditMode,
    handleToggleBaseReference,
    handleToggleBrushShortcut,
    handleToggleMacroLocks,
    handleToggleRootEditMode,
    handleToggleSculptShelf,
    handleToggleSemanticZones,
    handleUndo,
    handleUpdateBrush,
    handleUpdateSculpt,
    manipMode,
    rootEditMode,
    sculpt.enabled,
    sculpt.radiusPx,
    splashOpen,
    stats,
    wizardStep,
  ]);

  const isModelStep = wizardStep === 'model';
  const isExportStep = wizardStep === 'export';
  const isHairStep =
    wizardStep === 'shape' ||
    wizardStep === 'export' ||
    wizardStep === 'simulation';
  const isPureResult =
    isHairStep &&
    !exportCompareSource &&
    (viewport.displayMode === 'converted' ||
      viewport.displayMode === 'hairOnly') &&
    !viewport.showSemanticZones &&
    !viewport.showMacroLocks &&
    !viewport.showGrowthZone;
  const isBaseMeshVisible =
    isHairStep &&
    (viewport.displayMode === 'converted' ||
      viewport.displayMode === 'split') &&
    viewport.baseMeshVisibility !== 'hidden';

  // PluginTopBar Center Tabs contributed to `@vibegameengine/studio-engine`
  const topBarTabs = useMemo<StudioTopBarTabItem[]>(() => {
    if (isExportStep) {
      return [
        {
          id: 'result',
          label: t.topBar.result,
          active: !exportCompareSource,
          activeBorderClassName: 'border-[#f58220]',
          onClick: () => setExportCompareSource(false),
        },
        {
          id: 'compareSource',
          label: t.sidebar.exportStep.compareSource,
          active: exportCompareSource,
          activeBorderClassName: 'border-[#f58220]',
          onClick: () => setExportCompareSource((v) => !v),
        },
      ];
    }
    const tabs: StudioTopBarTabItem[] = [];
    if (isHairStep) {
      tabs.push({
        id: 'result',
        label: t.topBar.result,
        active: isPureResult,
        activeBorderClassName: 'border-[#f58220]',
        onClick: () => handleSelectDisplayMode('converted'),
      });
    }
    if (wizardStep === 'semantics') {
      tabs.push({
        id: 'semanticMap',
        label: t.viewportPreview.semanticMap,
        active:
          viewport.showSemanticZones &&
          !viewport.showMacroLocks &&
          viewport.displayMode !== 'original',
        activeBorderClassName: 'border-[#60a5fa]',
        onClick: handleToggleSemanticZones,
      });
    }
    if (!isModelStep) {
      tabs.push({
        id: 'macroLocks',
        label: t.topBar.macroLocks,
        active: viewport.showMacroLocks && viewport.displayMode !== 'original',
        activeBorderClassName: 'border-[#d67a94]',
        onClick: handleToggleMacroLocks,
      });
      tabs.push({
        id: 'growthZone',
        label: t.topBar.growthZone,
        active: viewport.showGrowthZone && viewport.displayMode !== 'original',
        activeBorderClassName: 'border-[#38d39f]',
        onClick: handleToggleGrowthZone,
      });
    }
    if (isHairStep) {
      tabs.push({
        id: 'split',
        label: t.topBar.splitCompare,
        active: viewport.displayMode === 'split',
        activeBorderClassName: 'border-[#f58220]',
        onClick: () => handleSelectDisplayMode('split'),
      });
    }
    tabs.push({
      id: 'original',
      label: t.topBar.original,
      active:
        wizardStep === 'model' ||
        viewport.displayMode === 'original' ||
        (wizardStep === 'semantics' &&
          !viewport.showSemanticZones &&
          !viewport.showMacroLocks),
      activeBorderClassName: 'border-[#f58220]',
      onClick: () => handleSelectDisplayMode('original'),
    });
    return tabs;
  }, [
    exportCompareSource,
    handleSelectDisplayMode,
    handleToggleGrowthZone,
    handleToggleMacroLocks,
    handleToggleSemanticZones,
    isExportStep,
    isHairStep,
    isModelStep,
    isPureResult,
    t.sidebar.exportStep.compareSource,
    t.topBar,
    t.viewportPreview.semanticMap,
    viewport.displayMode,
    viewport.showGrowthZone,
    viewport.showMacroLocks,
    viewport.showSemanticZones,
    wizardStep,
  ]);

  // Plugin Manipulator & Modal Tools contributed to `@vibegameengine/studio-engine` ToolRail
  const pluginManipTools = useMemo<StudioToolRailItem[]>(() => {
    if (isExportStep) return [];
    const items: StudioToolRailItem[] = [];
    if (!isModelStep) {
      items.push({
        id: 'rootEdit',
        title: t.toolRail.rootEditMode,
        Icon: Crosshair,
        active: rootEditMode,
        onClick: handleToggleRootEditMode,
      });
      items.push({
        id: 'semanticBrush',
        title: `${t.toolRail.brush} (B)`,
        Icon: Paintbrush,
        active: brush.enabled,
        onClick: handleToggleBrushShortcut,
      });
    }
    if (isHairStep) {
      const shelfHighlighted = wizardStep === 'shape' && sculptShelfOpen;
      items.push({
        id: 'sculptShelf',
        title: t.toolRail.sculptShelf,
        Icon: Scissors,
        active: sculpt.enabled || shelfHighlighted,
        activeClassName: sculpt.enabled
          ? 'bg-[#f58220] text-[#15171b]'
          : 'bg-[#2a313d] text-[#f58220]',
        onClick: handleToggleSculptShelf,
      });
    }
    return items;
  }, [
    brush.enabled,
    handleToggleBrushShortcut,
    handleToggleRootEditMode,
    handleToggleSculptShelf,
    isExportStep,
    isHairStep,
    isModelStep,
    rootEditMode,
    sculpt.enabled,
    sculptShelfOpen,
    t.toolRail,
    wizardStep,
  ]);

  // Plugin Diagnostic Overlay Toggles contributed to `@vibegameengine/studio-engine` ToolRail
  const pluginOverlayTools = useMemo<StudioToolRailItem[]>(() => {
    if (isExportStep) return [];
    const items: StudioToolRailItem[] = [];
    if (!isModelStep) {
      items.push({
        id: 'semanticZones',
        title: t.toolRail.semanticZones,
        Icon: ScanFace,
        active: viewport.showSemanticZones,
        activeClassName: 'bg-[#2a313d] text-[#60a5fa]',
        onClick: handleToggleSemanticZones,
      });
      items.push({
        id: 'macroLocks',
        title: t.toolRail.macroLocks,
        Icon: Layers,
        active: viewport.showMacroLocks,
        activeClassName: 'bg-[#36222c] text-[#f08aa7]',
        onClick: handleToggleMacroLocks,
      });
      items.push({
        id: 'growthZone',
        title: t.toolRail.growthZone,
        Icon: Sprout,
        active: viewport.showGrowthZone,
        activeClassName: 'bg-[#1e332c] text-[#38d39f]',
        onClick: handleToggleGrowthZone,
      });
      items.push({
        id: 'flowGuides',
        title: t.toolRail.flowGuides,
        Icon: Wind,
        active: viewport.showFlowGuides,
        activeClassName: 'bg-[#2a313d] text-[#f58220]',
        onClick: () =>
          handleUpdateViewport({ showFlowGuides: !viewport.showFlowGuides }),
      });
    }
    if (isHairStep) {
      items.push({
        id: 'baseRef',
        title: t.toolRail.baseReference,
        Icon: isBaseMeshVisible ? Eye : EyeOff,
        active: isBaseMeshVisible,
        activeClassName: 'bg-[#2a313d] text-[#f58220]',
        onClick: handleToggleBaseReference,
      });
      items.push({
        id: 'splitCompare',
        title: t.toolRail.splitCompare,
        Icon: Columns2,
        active: viewport.displayMode === 'split',
        activeClassName: 'bg-[#2a313d] text-[#f58220]',
        onClick: handleToggleSplitCompare,
      });
    }
    return items;
  }, [
    handleToggleBaseReference,
    handleToggleGrowthZone,
    handleToggleMacroLocks,
    handleToggleSemanticZones,
    handleToggleSplitCompare,
    handleUpdateViewport,
    isBaseMeshVisible,
    isExportStep,
    isHairStep,
    isModelStep,
    t.toolRail,
    viewport.displayMode,
    viewport.showFlowGuides,
    viewport.showGrowthZone,
    viewport.showMacroLocks,
    viewport.showSemanticZones,
  ]);

  const handleBrandClick = useCallback(() => {
    if (wizardStep === 'model') {
      handleSelectDisplayMode('original');
    } else if (wizardStep === 'semantics') {
      if (!viewport.showSemanticZones || viewport.displayMode === 'original') {
        handleToggleSemanticZones();
      }
    } else {
      handleSelectDisplayMode('converted');
    }
  }, [
    handleSelectDisplayMode,
    handleToggleSemanticZones,
    viewport.displayMode,
    viewport.showSemanticZones,
    wizardStep,
  ]);

  const shader = config.shader;
  const textureMode = config.trace.textureMode;

  const pluginRenderDrawerContent = isHairStep ? (
    <>
      <div className="flex flex-col gap-1.5">
        <span className="text-[11px] text-[#9aa1ae]">
          {t.toolRail.uvColorInheritance}
        </span>
        <div className="grid grid-cols-2 gap-1 p-1 bg-[#111317] rounded-md">
          {(
            [
              { id: 'alongStrand', label: t.toolRail.uvAlongStrand },
              { id: 'rootOnly', label: t.toolRail.uvRootOnly },
            ] as { id: TextureSamplingMode; label: string }[]
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => handleUpdateTextureMode(m.id)}
              className={`py-1 px-2 text-[11px] font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                textureMode === m.id
                  ? 'bg-[#2a2f3a] text-white'
                  : 'text-[#8e96a4] hover:text-white'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      <MiniSlider
        label={t.toolRail.normalTransfer}
        value={shader.normalTransfer}
        min={0}
        max={1}
        step={0.02}
        display={`${Math.round(shader.normalTransfer * 100)}%`}
        onChange={(normalTransfer) => handleUpdateShader({ normalTransfer })}
      />

      <MiniSlider
        label={t.toolRail.anisotropyStrength}
        value={shader.anisotropyStrength}
        min={0}
        max={1.4}
        step={0.02}
        display={shader.anisotropyStrength.toFixed(2)}
        onChange={(anisotropyStrength) =>
          handleUpdateShader({ anisotropyStrength })
        }
      />

      <MiniSlider
        label={t.toolRail.rimTransmission}
        value={shader.rimTransmission}
        min={0}
        max={1.3}
        step={0.02}
        display={shader.rimTransmission.toFixed(2)}
        onChange={(rimTransmission) => handleUpdateShader({ rimTransmission })}
      />

      <MiniSlider
        label={t.toolRail.rootAO}
        value={shader.rootAO}
        min={0}
        max={1}
        step={0.02}
        display={`${Math.round(shader.rootAO * 100)}%`}
        onChange={(rootAO) => handleUpdateShader({ rootAO })}
      />

      <MiniSlider
        label={t.toolRail.fiberMicroDetail}
        value={shader.fiberMicroDetail}
        min={0}
        max={1}
        step={0.02}
        display={`${Math.round(shader.fiberMicroDetail * 100)}%`}
        onChange={(fiberMicroDetail) =>
          handleUpdateShader({ fiberMicroDetail })
        }
      />

      <MiniSlider
        label={t.toolRail.colorSaturation}
        value={shader.colorSaturation}
        min={0.5}
        max={1.5}
        step={0.02}
        display={`${Math.round(shader.colorSaturation * 100)}%`}
        onChange={(colorSaturation) => handleUpdateShader({ colorSaturation })}
      />

      <div className="h-px bg-white/10" />
    </>
  ) : null;

  const topBarRightExtra =
    enabledLocales.length > 1 ? (
      <div
        className="flex items-center p-0.5 bg-[#101216] border border-white/10 rounded-md text-[11px] font-mono"
        title={t.topBar.languageTooltip}
      >
        {enabledLocales.map((lang) => {
          const active = locale === lang;
          return (
            <button
              key={lang}
              type="button"
              onClick={() => setLocale(lang)}
              className={`px-2 py-1 rounded transition-colors uppercase cursor-pointer ${
                active
                  ? 'bg-[#2a2f3a] text-white font-semibold'
                  : 'text-[#8e96a4] hover:text-white'
              }`}
            >
              {lang}
            </button>
          );
        })}
      </div>
    ) : null;

  const viewportOverlaySlot = (
    <svg
      ref={sculptOverlaySvgRef}
      className="hidden absolute inset-0 w-full h-full pointer-events-none z-10"
    >
      <circle
        ref={sculptCircleRef}
        cx={0}
        cy={0}
        r={68}
        fill="none"
        stroke="#f58220"
        strokeWidth={1.75}
        opacity={0.92}
      />
      <circle
        ref={sculptCenterDotRef}
        cx={0}
        cy={0}
        r={2.5}
        fill="#f58220"
        opacity={0.95}
      />
      <line
        ref={sculptCutLineRef}
        x1={0}
        y1={0}
        x2={0}
        y2={0}
        stroke="#fb7185"
        strokeWidth={2.25}
        strokeDasharray="7 5"
        strokeLinecap="round"
        className="hidden"
      />
      <circle
        ref={sculptCutStartDotRef}
        cx={0}
        cy={0}
        r={4}
        fill="#fb7185"
        className="hidden"
      />
      <circle
        ref={sculptCutEndDotRef}
        cx={0}
        cy={0}
        r={4}
        fill="#fb7185"
        className="hidden"
      />
    </svg>
  );

  const topCenterHudSlot = isExportStep ? (
    <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-1 p-1 rounded-lg bg-[#191b21] border border-white/12 shadow-md select-none max-w-[calc(100%-24px)] overflow-x-auto">
      <button
        type="button"
        onClick={() => handleExportCameraView('front')}
        className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
          cameraBasis.viewKey === 'front'
            ? 'bg-[#2c313d] text-white font-semibold'
            : 'text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
        }`}
      >
        {t.sidebar.exportStep.viewFront}
      </button>
      <button
        type="button"
        onClick={() => handleExportCameraView('side')}
        className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
          cameraBasis.viewKey === 'right' || cameraBasis.viewKey === 'left'
            ? 'bg-[#2c313d] text-white font-semibold'
            : 'text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
        }`}
      >
        {t.sidebar.exportStep.viewSide}
      </button>
      <button
        type="button"
        onClick={() => handleExportCameraView('back')}
        className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
          cameraBasis.viewKey === 'back'
            ? 'bg-[#2c313d] text-white font-semibold'
            : 'text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
        }`}
      >
        {t.sidebar.exportStep.viewBack}
      </button>
      <button
        type="button"
        onClick={handleFrameExportFit}
        className="px-2.5 py-1 rounded-md text-xs font-medium text-[#c5cbd6] hover:bg-[#232730] hover:text-white flex items-center gap-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
      >
        <Focus className="w-3.5 h-3.5 text-[#9aa1ae]" />
        <span>{t.sidebar.exportStep.frameFit}</span>
      </button>

      <div className="w-px h-4 bg-white/10 mx-0.5 shrink-0" />

      <button
        type="button"
        onClick={() => {
          const next = !exportCompareSource;
          if (next && referenceOverlayVisible) {
            pluginRef.current?.setReferenceOverlayVisible(false);
            setReferenceOverlayVisible(false);
          }
          setExportCompareSource(next);
        }}
        className={`px-2.5 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
          exportCompareSource
            ? 'bg-[#302216] border border-[#c86b1c] text-[#f58220] font-semibold'
            : 'border border-transparent text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
        }`}
      >
        <Eye className="w-3.5 h-3.5" />
        <span>
          {exportCompareSource
            ? t.sidebar.exportStep.comparingSourceActive
            : t.sidebar.exportStep.compareSource}
        </span>
      </button>
    </div>
  ) : wizardStep !== 'model' ? (
    <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2 select-none">
      <button
        type="button"
        onClick={handleToggleSemanticZones}
        className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer shadow-md whitespace-nowrap ${
          viewport.showSemanticZones
            ? 'bg-[#212b38] border-[#60a5fa] text-white'
            : 'bg-[#1a1c22]/90 border-white/12 text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
        }`}
      >
        <ScanFace className="w-3.5 h-3.5 text-[#60a5fa]" />
        <span>{t.viewportPreview.semanticMap}</span>
      </button>

      <button
        type="button"
        onClick={handleToggleMacroLocks}
        className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer shadow-md whitespace-nowrap ${
          viewport.showMacroLocks
            ? 'bg-[#36222c] border-[#d67a94] text-white'
            : 'bg-[#1a1c22]/90 border-white/12 text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
        }`}
      >
        <Layers className="w-3.5 h-3.5 text-[#f08aa7]" />
        <span>{t.viewportPreview.macroLocks}</span>
      </button>

      <button
        type="button"
        onClick={handleToggleGrowthZone}
        className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer shadow-md whitespace-nowrap ${
          viewport.showGrowthZone
            ? 'bg-[#1d322c] border-[#38d39f] text-white'
            : 'bg-[#1a1c22]/90 border-white/12 text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
        }`}
      >
        <Sprout className="w-3.5 h-3.5 text-[#38d39f]" />
        <span>{t.viewportPreview.growthRoots}</span>
      </button>

      {isHairStep && (
        <button
          type="button"
          onClick={handleToggleBaseReference}
          className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer shadow-md whitespace-nowrap ${
            isBaseMeshVisible
              ? 'bg-[#2a241e] border-[#f58220] text-white'
              : 'bg-[#1a1c22]/90 border-white/12 text-[#c5cbd6] hover:bg-[#232730] hover:text-white'
          }`}
        >
          {isBaseMeshVisible ? (
            <>
              <Eye className="w-3.5 h-3.5 text-[#f58220]" />
              <span>{t.viewportPreview.hideMannequin}</span>
            </>
          ) : (
            <>
              <EyeOff className="w-3.5 h-3.5 text-[#9aa1ae]" />
              <span>{t.viewportPreview.showFaceContour}</span>
            </>
          )}
        </button>
      )}
    </div>
  ) : null;

  const bottomCenterHudSlot = (
    <>
      {isHairStep && !isExportStep && viewport.displayMode === 'split' && (
        <div className="absolute bottom-5 left-1/2 -translate-x-1/2 z-20 flex items-center gap-3 px-4 py-2.5 rounded-lg bg-[#17191e] border border-white/15 shadow-lg select-none">
          <span className="text-xs text-[#9aa1ae] whitespace-nowrap">
            {t.app.splitRawGlb}
          </span>
          <input
            type="range"
            min={-0.48}
            max={0.48}
            step={0.01}
            value={viewport.splitPosition}
            onChange={(e) =>
              handleUpdateViewport({
                splitPosition: Number(e.target.value),
              })
            }
            className="w-44 studio-slider"
          />
          <span className="text-xs font-medium text-white whitespace-nowrap">
            {t.app.splitCleanHair}
          </span>
        </div>
      )}

      {rootEditMode && (
        <div className="absolute bottom-5 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2 px-3 py-2 rounded-lg bg-[#171a20] border border-[#f58220]/50 shadow-xl select-none max-w-[calc(100%-24px)] overflow-x-auto">
          <div className="flex items-center gap-1.5 pr-2 border-r border-white/10 shrink-0">
            <Crosshair className="w-3.5 h-3.5 text-[#f58220]" />
            <span className="text-xs font-semibold text-white whitespace-nowrap">
              {t.rootEdit.modeBadge}
            </span>
            <span className="px-1.5 py-0.5 rounded bg-[#232730] text-[10px] font-mono text-[#c5cbd6] tabular-nums">
              {stats?.hairRootPoints.length ?? 0}{' '}
              {t.rootEdit.pointsCountSuffix}
            </span>
          </div>

          {stats && stats.hairRootPoints.length > 0 && (
            <div className="flex items-center gap-1 shrink-0">
              {stats.hairRootPoints.map((_, idx) => {
                const active = idx === selectedRootIndex;
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => handleSelectRootPoint(idx)}
                    className={`px-2 py-1 rounded text-[11px] font-mono transition-colors cursor-pointer ${
                      active
                        ? 'bg-[#f58220] text-[#15171b] font-semibold'
                        : 'bg-[#222630] text-[#c5cbd6] hover:bg-[#2c313d] hover:text-white'
                    }`}
                  >
                    #{idx + 1}
                  </button>
                );
              })}
            </div>
          )}

          <div className="w-px h-5 bg-white/10 shrink-0" />

          <button
            type="button"
            onClick={handleAddRootPoint}
            disabled={(stats?.hairRootPoints.length ?? 0) >= 12}
            title={t.rootEdit.addTitle}
            className="px-2.5 py-1 rounded bg-[#232730] hover:bg-[#2e3440] disabled:opacity-40 text-xs font-medium text-white flex items-center gap-1 transition-colors cursor-pointer shrink-0"
          >
            <Plus className="w-3.5 h-3.5 text-[#38d39f]" />
            <span>{t.rootEdit.addBtn}</span>
          </button>

          <button
            type="button"
            onClick={handleDeleteSelectedRootPoint}
            disabled={!stats || stats.hairRootPoints.length === 0}
            title={t.rootEdit.deleteTitle}
            className="px-2.5 py-1 rounded bg-[#232730] hover:bg-[#3a2026] disabled:opacity-40 text-xs font-medium text-[#fda4af] hover:text-white flex items-center gap-1 transition-colors cursor-pointer shrink-0"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>{t.rootEdit.deleteBtn}</span>
          </button>

          {stats?.isCustomRootPoints && (
            <button
              type="button"
              onClick={handleResetRootPoints}
              title={t.rootEdit.resetAutoTitle}
              className="px-2 py-1 rounded bg-[#232730] hover:bg-[#2e3440] text-xs font-medium text-[#c5cbd6] hover:text-white flex items-center gap-1 transition-colors cursor-pointer shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{t.rootEdit.resetAutoBtn}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => handleSetRootEditMode(false)}
            className="px-2.5 py-1 rounded bg-[#f58220] hover:bg-[#ff9438] text-[#15171b] text-xs font-semibold flex items-center gap-1 transition-colors cursor-pointer shrink-0"
          >
            <Check className="w-3.5 h-3.5" />
            <span>{t.rootEdit.doneBtn}</span>
          </button>
        </div>
      )}

      {wizardStep === 'shape' &&
        !rootEditMode &&
        viewport.displayMode !== 'split' && (
          <SculptAssetShelf
            open={sculptShelfOpen}
            sculpt={sculpt}
            hasSculptEdits={Boolean(stats?.hasSculptEdits)}
            deletedStrands={stats?.deletedStrands ?? 0}
            disabledByPhysics={physics.enabled}
            onToggleOpen={handleToggleSculptShelf}
            onSelectTool={handleSelectSculptTool}
            onExitSculpt={handleExitSculpt}
            onUpdateSculpt={handleUpdateSculpt}
            onResetSculpt={() => pluginRef.current?.resetSculptEdits()}
          />
        )}
    </>
  );

  const bottomLeftHintSlot = rootEditMode ? (
    <>
      <span className="text-[#f58220] font-medium">{t.app.rootEditHint}</span>
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>{t.app.ctrlZUndo}</span>
    </>
  ) : sculpt.enabled && !physics.enabled ? (
    <>
      <span className="text-[#f58220] font-medium">
        {sculpt.tool === 'cut' ? t.app.sculptCutHint : t.app.sculptBrushHint}
      </span>
      {sculpt.tool !== 'cut' && (
        <>
          <span className="mx-1.5" aria-hidden="true">
            ·
          </span>
          <span>{t.app.radiusShortcut}</span>
        </>
      )}
      {(sculpt.tool === 'pinch' ||
        sculpt.tool === 'growShrink' ||
        sculpt.tool === 'puff') && (
        <>
          <span className="mx-1.5" aria-hidden="true">
            ·
          </span>
          <span>{t.app.altInvertShortcut}</span>
        </>
      )}
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>{t.app.ctrlZUndo}</span>
    </>
  ) : brush.enabled ? (
    <>
      <span className="text-[#f58220] font-medium">
        {t.app.brushActiveHint}
      </span>
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>{t.app.mmbOrbit}</span>
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>{t.app.rmbPan}</span>
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>{t.app.ctrlZUndo}</span>
    </>
  ) : (
    <>
      <span>{t.app.lmbMmbOrbit}</span>
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>{t.app.rmbShiftPan}</span>
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>{t.app.renderLightShortcut}</span>
      <span className="mx-1.5" aria-hidden="true">
        ·
      </span>
      <span>
        {formatCameraViewLabel(cameraBasis.viewKey, cameraBasis.projection)}
      </span>
    </>
  );

  const resolvedPipelineImages = useMemo<PipelineStageImages>(
    () => ({
      ...DEFAULT_PIPELINE_IMAGES,
      ...pipelineImages,
    }),
    [pipelineImages]
  );

  const inspectorSidebarSlot = (
    <PropertiesSidebar
      wizardStep={wizardStep}
      config={config}
      physics={physics}
      brush={brush}
      rootEditMode={rootEditMode}
      selectedRootIndex={selectedRootIndex}
      exportDestination={exportDestination}
      onChangeExportDestination={setExportDestination}
      exportSpace={exportSpace}
      exportFilter={exportFilter}
      activePreset={activePreset}
      activeExample={activeExample}
      stats={stats}
      loading={loading}
      exportingGlb={exportingGlb}
      canUndo={history.status.canUndo}
      canRedo={history.status.canRedo}
      showKeyedPreview={viewport.showKeyedPreview ?? true}
      onToggleKeyedPreview={(showKeyedPreview) =>
        handleUpdateViewport({ showKeyedPreview })
      }
      onOpenPipelineGuide={() => setSplashOpen(true)}
      onSelectStep={handleSelectStep}
      onSelectPreset={handleSelectPreset}
      onUpdateConfig={handleUpdateConfig}
      onUpdatePhysics={handleUpdatePhysics}
      onTriggerPhysicsImpulse={() => pluginRef.current?.triggerPhysicsImpulse()}
      onResetPhysics={() => pluginRef.current?.resetPhysicsState()}
      onUpdateBrush={handleUpdateBrush}
      onToggleRootEditMode={handleToggleRootEditMode}
      onSelectRootPoint={handleSelectRootPoint}
      onAddRootPoint={handleAddRootPoint}
      onDeleteSelectedRootPoint={handleDeleteSelectedRootPoint}
      onResetRootPoints={handleResetRootPoints}
      onUndo={handleUndo}
      onRedo={handleRedo}
      onClearBrush={() => pluginRef.current?.clearBrushStrokes()}
      onLoadExample={handleLoadExample}
      onUploadFile={handleUploadFile}
      onUploadReferenceHeadFile={handleUploadReferenceHeadFile}
      onClearReferenceHead={handleClearReferenceHead}
      onUseTargetAsReference={handleUseTargetAsReference}
      onUseReferenceAsTarget={handleUseReferenceAsTarget}
      onToggleReferenceOverlay={handleToggleReferenceOverlay}
      onPreviewReferenceOverlayAdjustment={
        handlePreviewReferenceOverlayAdjustment
      }
      onCommitReferenceOverlayAdjustment={
        handleCommitReferenceOverlayAdjustment
      }
      onSaveProjectJson={handleSaveProjectJson}
      onLoadProjectJsonFile={handleLoadProjectJsonFile}
      onUploadTargetHeadFile={handleUploadTargetHeadFile}
      onClearTargetHead={handleClearTargetHead}
      onRefreshTargetFit={handleRefreshTargetFit}
      onChangeTargetImportFrame={handleChangeTargetImportFrame}
      onChangeUnfittedExportFrame={handleChangeUnfittedExportFrame}
      onChangeExportSpace={setExportSpace}
      onChangeExportFilter={setExportFilter}
      onChangeExportTransform={handleChangeExportTransform}
      onToggleExportPreview={handleToggleExportPreview}
      onToggleExportPreviewGuides={setExportPreviewShowGuides}
      onToggleExportPreviewTargetHead={setExportPreviewShowTargetHead}
      exportCompareSource={exportCompareSource}
      onToggleExportCompareSource={(next) => {
        if (next && referenceOverlayVisible) {
          pluginRef.current?.setReferenceOverlayVisible(false);
          setReferenceOverlayVisible(false);
        }
        setExportCompareSource(next);
      }}
      activeCameraViewKey={cameraBasis.viewKey}
      onSelectExportCameraView={handleExportCameraView}
      onFrameExportFit={handleFrameExportFit}
      exportTransform={exportTransform}
      exportPreviewEnabled={exportPreviewEnabled}
      exportPreviewShowGuides={exportPreviewShowGuides}
      exportPreviewShowTargetHead={exportPreviewShowTargetHead}
      exportBoundsCm={exportBoundsCm}
      referenceHeadSummary={referenceHeadSummary}
      referenceOverlayVisible={referenceOverlayVisible}
      referenceOverlayAdjustment={referenceOverlayAdjustment}
      topologyCompatibility={topologyCompatibility}
      targetHeadSummary={targetHeadSummary}
      targetFitStatus={effectiveTargetFitStatus}
      targetFitFailureKind={targetFitFailureKind}
      failedTargetName={failedTargetName}
      targetImportFrame={targetImportFrame}
      unfittedExportFrame={unfittedExportFrame}
      physicalExportMetrics={physicalExportMetrics}
      hairCardsConfig={hairCardsConfig}
      hairCardsMetrics={hairCardsMetrics}
      onChangeHairCardsConfig={handleChangeHairCardsConfig}
      onExportAlembic={handleExportAlembic}
      onExportMetaHumanBundle={handleExportMetaHumanBundle}
      onExportHairCardsGLB={handleExportHairCardsGLB}
      onExportBlenderOBJ={handleExportBlenderOBJ}
      onExportCurvesJSON={handleExportCurvesJSON}
      onExportGLB={handleExportGLB}
    />
  );

  const workspaceModalSlot = (
    <PipelineSplashModal
      open={splashOpen}
      hasLoadedModel={Boolean(stats)}
      images={resolvedPipelineImages}
      onUploadFile={handleUploadFile}
      onSelectExample={handleLoadExample}
      onDismiss={handleDismissSplash}
    />
  );

  return (
    <StudioWorkspaceShell
      canvasContainerRef={canvasContainerRef}
      brandTitle="Mesh2Hair"
      onBrandClick={handleBrandClick}
      canUndo={history.status.canUndo}
      canRedo={history.status.canRedo}
      undoTitle={t.topBar.undoTitle}
      redoTitle={t.topBar.redoTitle}
      onUndo={handleUndo}
      onRedo={handleRedo}
      topBarTabs={topBarTabs}
      topBarRightExtra={topBarRightExtra}
      uploadLabel={t.topBar.uploadGlb}
      onUploadFile={handleUploadFile}
      manipMode={manipMode}
      pluginModalToolActive={brush.enabled || sculpt.enabled || rootEditMode}
      pluginManipTools={pluginManipTools}
      pluginOverlayTools={pluginOverlayTools}
      pluginRenderDrawerContent={pluginRenderDrawerContent}
      renderMenuOpen={renderMenuOpen}
      showGrid={viewport.showGrid}
      sunAzimuth={viewport.sunAzimuth}
      sunElevation={viewport.sunElevation}
      sidebarOpen={sidebarOpen}
      toolRailLabels={{
        orbit: t.toolRail.orbit,
        translate: t.toolRail.translate,
        rotate: t.toolRail.rotate,
        scale: t.toolRail.scale,
        resetTransform: t.toolRail.resetTransform,
        renderMenu: t.toolRail.renderMenu,
        renderDrawerTitle: t.toolRail.renderDrawerTitle,
        closeRenderMenu: t.toolRail.closeRenderMenu,
        grid: t.toolRail.grid,
        hideSidebar: t.toolRail.hideSidebar,
        showSidebar: t.toolRail.showSidebar,
        sunAzimuth: t.toolRail.sunAzimuth,
        sunElevation: t.toolRail.sunElevation,
      }}
      axisGizmoLabels={{
        sphereTitle: t.axisGizmo.sphereTitle,
        toOrthoTitle: t.axisGizmo.toOrthoTitle,
        toPerspTitle: t.axisGizmo.toPerspTitle,
        frameSelectedTitle: t.axisGizmo.frameSelectedTitle,
        homeTitle: t.axisGizmo.homeTitle,
      }}
      cameraBasis={cameraBasis}
      onSelectManipMode={handleSelectManipMode}
      onResetTransform={() => engineRef.current?.resetModelTransform()}
      onToggleRenderMenu={() => setRenderMenuOpen((v) => !v)}
      onToggleGrid={() =>
        handleUpdateViewport({ showGrid: !viewport.showGrid })
      }
      onToggleSidebar={() => setSidebarOpen((v) => !v)}
      onUpdateSun={(patch) => handleUpdateViewport(patch)}
      onSelectCameraPreset={(preset: CameraPreset) =>
        engineRef.current?.setCameraPreset(preset)
      }
      onOrbitDrag={(dx, dy) => engineRef.current?.orbitByDelta(dx, dy)}
      onToggleProjection={() => engineRef.current?.toggleProjection()}
      onFrameSelected={() => engineRef.current?.frameModel()}
      viewportOverlaySlot={viewportOverlaySlot}
      topCenterHudSlot={topCenterHudSlot}
      bottomCenterHudSlot={bottomCenterHudSlot}
      bottomLeftHintSlot={bottomLeftHintSlot}
      inspectorSidebarSlot={inspectorSidebarSlot}
      workspaceModalSlot={workspaceModalSlot}
      loading={loading}
      loadingLabel={t.app.loadingPipeline}
      errorMsg={errorMsg}
      closeErrorLabel={t.app.closeError}
      onClearError={() => setErrorMsg(null)}
      dropPromptLabel={t.app.dropGlbPrompt}
    />
  );
}
