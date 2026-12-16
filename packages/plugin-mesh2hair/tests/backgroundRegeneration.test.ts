// tests/backgroundRegeneration.test.ts
import { equal, ok, throws } from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import * as THREE_WEBGPU from 'three/webgpu';
import type {
  StudioPluginContext,
  StudioPointerEventContext,
} from '@vibegameengine/studio-engine';
import { createMesh2HairStudioPlugin } from '../src/Mesh2HairStudioPlugin';
import {
  ChaosHairSimulator,
  Mesh2HairPipeline,
  PipelineRunSupersededError,
  buildHairBufferGeometry,
  captureStrandSculptSnapshot,
  createDefaultGroomSculptConfig,
  createDefaultPipelineConfig,
  type Mesh2HairPipelineConfig,
  type StrandSculptSnapshot,
  type TracedStrandCloud,
} from '../src/mesh2hair';

/**
 * Deterministic chroma-keyed bust (green skin head, ears, nose, neck; chestnut scalp cap;
 * dark mustache and beard), as in exportAndTargetFit.test.ts.
 */
function buildChromaKeyedHeadHairBeardBust(): {
  group: THREE.Group;
  dispose: () => void;
} {
  const group = new THREE.Group();
  const disposables: { dispose: () => void }[] = [];

  const addPart = (
    geo: THREE.BufferGeometry,
    colorHex: number,
    pos: [number, number, number],
    scale: [number, number, number] = [1, 1, 1]
  ) => {
    const g = geo.clone();
    g.scale(scale[0], scale[1], scale[2]);
    g.translate(pos[0], pos[1], pos[2]);
    g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      color: colorHex,
      roughness: 0.7,
    });
    group.add(new THREE.Mesh(g, mat));
    disposables.push(g, mat);
  };

  const CHROMA_GREEN = 0x16e038;
  addPart(
    new THREE.SphereGeometry(0.11, 32, 24),
    CHROMA_GREEN,
    [0, 1.62, 0],
    [0.92, 1.12, 1.0]
  );
  addPart(
    new THREE.CylinderGeometry(0.052, 0.062, 0.16, 20, 4),
    CHROMA_GREEN,
    [0, 1.45, -0.015]
  );
  addPart(
    new THREE.ConeGeometry(0.02, 0.042, 12),
    CHROMA_GREEN,
    [0, 1.6, 0.118],
    [0.85, 1.0, 1.15]
  );
  addPart(
    new THREE.SphereGeometry(0.022, 12, 10),
    CHROMA_GREEN,
    [-0.104, 1.605, -0.01],
    [0.45, 1.1, 0.7]
  );
  addPart(
    new THREE.SphereGeometry(0.022, 12, 10),
    CHROMA_GREEN,
    [0.104, 1.605, -0.01],
    [0.45, 1.1, 0.7]
  );

  const scalpGeo = new THREE.SphereGeometry(
    0.118,
    36,
    28,
    0,
    Math.PI * 2,
    0,
    Math.PI * 0.68
  );
  const sPos = scalpGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < sPos.count; i++) {
    const vx = sPos.getX(i) * 0.94;
    let vy = sPos.getY(i) * 1.13;
    const vz = sPos.getZ(i) * 1.02;
    if (vz > 0.03 && vy < 0.055) {
      vy = 0.055 + (vy - 0.055) * 0.2;
    }
    if (Math.abs(vx) > 0.088 && Math.abs(vz + 0.01) < 0.042 && vy < 0.02) {
      vy = 0.022;
    }
    sPos.setXYZ(i, vx, vy + 1.625, vz - 0.006);
  }
  scalpGeo.computeVertexNormals();
  const scalpMat = new THREE.MeshStandardMaterial({
    color: 0x7c3f1c,
    roughness: 0.55,
  });
  group.add(new THREE.Mesh(scalpGeo, scalpMat));
  disposables.push(scalpGeo, scalpMat);

  addPart(
    new THREE.BoxGeometry(0.064, 0.018, 0.026, 8, 3, 3),
    0x241710,
    [0, 1.568, 0.102]
  );
  addPart(
    new THREE.SphereGeometry(0.068, 20, 14),
    0x22150f,
    [0, 1.515, 0.058],
    [1.05, 0.72, 0.95]
  );

  group.updateMatrixWorld(true);
  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

function configWithStrands(strandCount: number): Mesh2HairPipelineConfig {
  const cfg = createDefaultPipelineConfig();
  cfg.trace.strandCount = strandCount;
  cfg.trace.segments = 14;
  return cfg;
}

const CLOUD_ARRAYS = [
  'positions',
  'tangents',
  'sideVectors',
  'fiberNormals',
  'proxyNormals',
  'colors',
  'pointMeta',
  'strandGroupIds',
  'strandGuideFlags',
  'strandWidthScales',
] as const;

/** Asserts two strand clouds are byte-for-byte identical. */
function assertSameCloud(
  actual: TracedStrandCloud | null,
  expected: TracedStrandCloud | null,
  label: string
): void {
  ok(actual && expected, `${label}: both clouds exist`);
  equal(actual.strandCount, expected.strandCount, `${label}: strandCount`);
  equal(actual.pointsPerStrand, expected.pointsPerStrand, `${label}: points`);
  for (const key of CLOUD_ARRAYS) {
    const a = actual[key];
    const b = expected[key];
    ok(a && b, `${label}: ${key} exists`);
    ok(
      Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(
        Buffer.from(b.buffer, b.byteOffset, b.byteLength)
      ),
      `${label}: ${key} differs`
    );
  }
}

interface GeometryLike {
  attributes: Record<string, { array: ArrayLike<number> & ArrayBufferView }>;
  index: { array: ArrayLike<number> & ArrayBufferView } | null;
}

function sameBytes(a: ArrayBufferView, b: ArrayBufferView): boolean {
  return Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(
    Buffer.from(b.buffer, b.byteOffset, b.byteLength)
  );
}

/** Asserts two geometries have byte-for-byte identical attributes and index. */
function assertSameGeometry(
  actual: GeometryLike,
  expected: GeometryLike,
  label: string
): void {
  const names = Object.keys(expected.attributes).sort();
  equal(
    Object.keys(actual.attributes).sort().join(','),
    names.join(','),
    `${label}: attribute names`
  );
  ok(names.length > 0, `${label}: has attributes`);
  for (const name of names) {
    ok(
      sameBytes(actual.attributes[name].array, expected.attributes[name].array),
      `${label}: ${name} differs`
    );
  }
  ok(actual.index && expected.index, `${label}: both indexed`);
  ok(sameBytes(actual.index.array, expected.index.array), `${label}: index differs`);
}

/** The strands a fresh pipeline traces for `cfg`, with the plugin's empty manual overrides. */
function expectedCloudFor(
  reference: Mesh2HairPipeline,
  cfg: Mesh2HairPipelineConfig
): TracedStrandCloud {
  return reference.run({
    ...cfg,
    segmentation: {
      ...cfg.segmentation,
      manualTriangleOverrides: new Int8Array(
        reference.getSurface()!.totalTriangles
      ).fill(-1),
      manualOverrideVersion: 0,
    },
  }).strands;
}

function withChromaThreshold(
  cfg: Mesh2HairPipelineConfig,
  delta: number
): Mesh2HairPipelineConfig {
  return {
    ...cfg,
    segmentation: {
      ...cfg.segmentation,
      chromaThreshold: cfg.segmentation.chromaThreshold + delta,
    },
  };
}

interface PluginHarness {
  api: ReturnType<typeof createMesh2HairStudioPlugin> extends {
    activate: (ctx: StudioPluginContext) => infer I;
  }
    ? I extends { api?: infer A }
      ? NonNullable<A>
      : never
    : never;
  runtime: {
    pipeline: Mesh2HairPipeline;
    hairMesh: THREE_WEBGPU.Mesh;
    backgroundRun: unknown;
    isSculpting: boolean;
    hasSculptEdits: boolean;
    onPointerDown: (e: PointerEvent, ptr: StudioPointerEventContext) => boolean;
    setReferenceHeadObject: (root: THREE_WEBGPU.Object3D | null, name?: string) => unknown;
    dispose: () => void;
  };
  progressLog: (number | null)[];
  /** Snapshots reported by `onSculptCommit` (`null`: a sculpt reset). */
  sculptCommits: (StrandSculptSnapshot | null)[];
  /** Called with each progress report, after it is logged. */
  onProgress: ((progress: number | null) => void) | null;
}

function createPluginHarness(
  bust: { group: THREE.Group },
  initialConfig: Mesh2HairPipelineConfig
): PluginHarness {
  const scene = new THREE_WEBGPU.Scene();
  const subjectRoot = new THREE_WEBGPU.Group();
  const leftClipGroup = new THREE_WEBGPU.ClippingGroup();
  const rightClipGroup = new THREE_WEBGPU.ClippingGroup();
  subjectRoot.add(leftClipGroup, rightClipGroup);
  scene.add(subjectRoot);
  const perspCam = new THREE_WEBGPU.PerspectiveCamera(38, 16 / 9, 0.05, 60);
  const orthoCam = new THREE_WEBGPU.OrthographicCamera(-2, 2, 2, -2, -60, 60);

  const mockCtx: StudioPluginContext = {
    engine: {
      applyEnvironmentSettings: () => {},
    } as unknown as StudioPluginContext['engine'],
    scene,
    subjectRoot,
    leftClipGroup,
    rightClipGroup,
    getActiveCamera: () => perspCam,
    getPerspCamera: () => perspCam,
    getOrthoCamera: () => orthoCam,
    getProjection: () => 'perspective',
    getManipMode: () => 'orbit',
    isSoftwareRasterizer: () => true,
    getSunDirection: (target = new THREE_WEBGPU.Vector3()) =>
      target.set(0.4, 0.8, 0.5).normalize(),
    setOrbitEnabled: () => {},
    setCanvasCursor: () => {},
    setSplitPlane: () => {},
    attachCustomGizmo: () => {},
    detachCustomGizmo: () => {},
    isTransformGizmoHovered: () => false,
    isTransformGizmoDragging: () => false,
    getTransformGizmoObject: () => undefined,
    frameSubject: () => {},
    requestRender: () => {},
  };

  const progressLog: (number | null)[] = [];
  const sculptCommits: (StrandSculptSnapshot | null)[] = [];
  let harness: PluginHarness | null = null;
  const pluginDef = createMesh2HairStudioPlugin({
    initialConfig,
    callbacks: {
      onStatsChange: () => {},
      onStrandGenerationProgress: (progress) => {
        progressLog.push(progress);
        harness?.onProgress?.(progress);
      },
      onSculptCommit: (snapshot) => sculptCommits.push(snapshot),
    },
    initialViewport: {
      displayMode: 'converted',
      baseMeshVisibility: 'faceOnly',
      showSemanticZones: false,
      showMacroLocks: false,
      showFlowGuides: false,
      showGrowthZone: false,
      showGrid: true,
      splitPosition: 0,
      sunAzimuth: 38,
      sunElevation: 48,
    },
  });
  const instance = pluginDef.activate(mockCtx);
  instance.onModelLoaded!(
    bust.group as unknown as THREE_WEBGPU.Object3D,
    'bust.glb'
  );
  instance.api!.setWizardStep('shape');
  harness = {
    api: instance.api! as PluginHarness['api'],
    runtime: instance as unknown as PluginHarness['runtime'],
    progressLog,
    sculptCommits,
    onProgress: null,
  };
  return harness;
}

/** Counts synchronous `ChaosHairSimulator.bind` calls (a background run binds in slices instead). */
function countSynchronousBinds(): { count: () => number; restore: () => void } {
  const original = ChaosHairSimulator.prototype.bind;
  let calls = 0;
  ChaosHairSimulator.prototype.bind = function (this: ChaosHairSimulator, ...args) {
    calls++;
    return original.apply(this, args);
  };
  return {
    count: () => calls,
    restore: () => {
      ChaosHairSimulator.prototype.bind = original;
    },
  };
}

/** A sculpt edit of `cloud`: moved points and a few deleted strands. */
function editedSculptOf(cloud: TracedStrandCloud, shift: number): StrandSculptSnapshot {
  const edited = captureStrandSculptSnapshot(cloud);
  for (let i = 0; i < edited.positions.length; i += 3) edited.positions[i] += shift;
  for (let s = 0; s < edited.strandCount; s += 11) edited.strandActive[s] = 0;
  return edited;
}

/** Starts recording event-loop ticks; `stop()` returns the longest gap between two of them. */
function watchEventLoop(): { stop: () => { maxGap: number; ticks: number } } {
  const ticks: number[] = [performance.now()];
  const ticker = setInterval(() => ticks.push(performance.now()), 1);
  return {
    stop: () => {
      clearInterval(ticker);
      ticks.push(performance.now());
      let maxGap = 0;
      for (let i = 1; i < ticks.length; i++) {
        maxGap = Math.max(maxGap, ticks[i] - ticks[i - 1]);
      }
      return { maxGap, ticks: ticks.length - 2 };
    },
  };
}

async function waitForBackgroundRun(
  harness: PluginHarness,
  timeoutMs = 30000
): Promise<void> {
  const start = performance.now();
  while (harness.runtime.backgroundRun !== null) {
    if (performance.now() - start > timeoutMs) {
      throw new Error('background regeneration did not finish');
    }
    await new Promise((resolve) => setTimeout(resolve, 2));
  }
}

test('#4: runSteps yields between strands and commits only when it finishes, with the same strands as run()', () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  try {
    const cfg0 = configWithStrands(720);
    const cfg1 = configWithStrands(900);

    const reference = new Mesh2HairPipeline();
    reference.setSource(bust.group, 'bust');
    reference.run(cfg0);
    const expected = reference.run(cfg1).strands;

    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'bust');
    const cloud0 = pipeline.run(cfg0).strands;

    const steps = pipeline.runSteps(cfg1);
    let yields = 0;
    let lastProgress = -1;
    let result = steps.next();
    while (!result.done) {
      yields++;
      ok(result.value >= lastProgress, 'progress never goes back');
      ok(result.value >= 0 && result.value <= 1, 'progress stays in 0..1');
      lastProgress = result.value;
      ok(
        pipeline.getStrandCloud() === cloud0,
        'old strands stay committed while the trace is suspended'
      );
      result = steps.next();
    }
    ok(yields > 900, `expected a checkpoint per strand, got ${yields}`);
    ok(result.value.strands === pipeline.getStrandCloud(), 'result committed');
    assertSameCloud(result.value.strands, expected, 'runSteps vs run');
    result.value.hairGeometry.dispose();
  } finally {
    bust.dispose();
  }
});

test('#4: a newer run, a new source or closing the generator drops a suspended runSteps', () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  try {
    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'bust');
    pipeline.run(configWithStrands(720));

    // A synchronous run while a background trace is suspended wins
    const stale = pipeline.runSteps(configWithStrands(900));
    for (let i = 0; i < 50; i++) stale.next();
    const newer = pipeline.run(configWithStrands(600)).strands;
    throws(
      () => {
        for (let r = stale.next(); !r.done; r = stale.next());
      },
      PipelineRunSupersededError,
      'the stale trace must not commit'
    );
    ok(pipeline.getStrandCloud() === newer, 'newer run kept');
    ok(newer.strandCount > 0);

    // Closing the generator early commits nothing
    const closed = pipeline.runSteps(configWithStrands(1000));
    for (let i = 0; i < 50; i++) closed.next();
    closed.return(undefined as never);
    ok(pipeline.getStrandCloud() === newer, 'closing commits nothing');

    // A run that re-segments stages the new volume: nothing changes until it commits
    const volumeBefore = pipeline.getVolume();
    const resegmenting = pipeline.runSteps(
      withChromaThreshold(configWithStrands(700), 0.01)
    );
    // Segmentation reports progress 0: go on until the trace has started
    let reseg = resegmenting.next();
    while (!reseg.done && reseg.value === 0) reseg = resegmenting.next();
    ok(!reseg.done && reseg.value > 0, 'suspended in the trace, after segmentation');
    ok(pipeline.getVolume() === volumeBefore, 'volume kept while suspended');
    ok(pipeline.getStrandCloud() === newer, 'strands kept while suspended');
    resegmenting.return(undefined as never);
    ok(pipeline.getVolume() === volumeBefore, 'closing keeps the volume');
    ok(pipeline.getStrandCloud() === newer, 'closing keeps the strands');

    // A new source supersedes it too
    const beforeSource = pipeline.runSteps(configWithStrands(1000));
    for (let i = 0; i < 50; i++) beforeSource.next();
    pipeline.setSource(bust.group, 'bust');
    throws(() => {
      for (let r = beforeSource.next(); !r.done; r = beforeSource.next());
    }, PipelineRunSupersededError);
    ok(pipeline.getStrandCloud() === null, 'new source has no strands');
  } finally {
    bust.dispose();
  }
});

test('#4: background updatePipelineConfig keeps the event loop free, shows old strands until done, then applies the synchronous result', async () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const cfg0 = configWithStrands(720);
  const cfg1 = configWithStrands(2400);
  const background = createPluginHarness(bust, cfg0);
  const synchronous = createPluginHarness(bust, cfg0);
  let ticker: ReturnType<typeof setInterval> | undefined;
  try {
    const syncStart = performance.now();
    synchronous.api.updatePipelineConfig(cfg1);
    const syncMs = performance.now() - syncStart;
    equal(synchronous.progressLog.length, 0, 'no progress without inBackground');

    const cloud0 = background.runtime.pipeline.getStrandCloud();
    const geometry0 = background.runtime.hairMesh.geometry;
    ok(cloud0);

    const callStart = performance.now();
    const ticks: number[] = [callStart];
    ticker = setInterval(() => ticks.push(performance.now()), 1);
    background.api.updatePipelineConfig(cfg1, { inBackground: true });
    const callMs = performance.now() - callStart;
    ok(
      background.runtime.pipeline.getStrandCloud() === cloud0,
      'old strands stay committed'
    );
    ok(
      background.runtime.hairMesh.geometry === geometry0,
      'old geometry stays shown'
    );
    ok(background.runtime.backgroundRun !== null, 'a run is pending');
    equal(background.progressLog[0], 0);

    await waitForBackgroundRun(background);
    clearInterval(ticker);
    ticker = undefined;
    ticks.push(performance.now());

    let maxGap = 0;
    for (let i = 1; i < ticks.length; i++) {
      maxGap = Math.max(maxGap, ticks[i] - ticks[i - 1]);
    }
    ok(
      callMs < syncMs / 4,
      `the call returns before tracing (${callMs.toFixed(1)} ms vs ${syncMs.toFixed(1)} ms synchronous)`
    );
    ok(
      ticks.length > 10,
      `the event loop ran ${ticks.length - 2} timer ticks during the run`
    );
    ok(
      maxGap < syncMs / 10,
      `longest event-loop block ${maxGap.toFixed(1)} ms vs ${syncMs.toFixed(1)} ms synchronous`
    );
    equal(background.progressLog.at(-1), null);
    for (const p of background.progressLog.slice(1, -1)) {
      ok(p !== null && p > 0 && p <= 1, `intermediate progress ${p}`);
    }

    ok(
      background.runtime.hairMesh.geometry !== geometry0,
      'new geometry shown'
    );
    assertSameCloud(
      background.runtime.pipeline.getStrandCloud(),
      synchronous.runtime.pipeline.getStrandCloud(),
      'background vs synchronous plugin update'
    );
    // Includes the physics binding written into aGuideBind by the simulator bound in the background
    assertSameGeometry(
      background.runtime.hairMesh.geometry as unknown as GeometryLike,
      synchronous.runtime.hairMesh.geometry as unknown as GeometryLike,
      'background vs synchronous hair geometry'
    );
  } finally {
    if (ticker !== undefined) clearInterval(ticker);
    background.runtime.dispose();
    synchronous.runtime.dispose();
    bust.dispose();
  }
});

test('#4: a newer config or leaving the hair steps cancels a pending run, exports finish it, and step changes or sculpt strokes do not block on it', async () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const harness = createPluginHarness(bust, configWithStrands(720));
  const reference = new Mesh2HairPipeline();
  reference.setSource(bust.group, 'bust');
  const expectedCloud = (strandCount: number) =>
    expectedCloudFor(reference, configWithStrands(strandCount));
  const pending = () => harness.runtime.backgroundRun !== null;
  const committed = () => harness.runtime.pipeline.getStrandCloud();
  try {
    // A second background update replaces the first, whose strands never show
    harness.api.updatePipelineConfig(configWithStrands(900), {
      inBackground: true,
    });
    harness.api.updatePipelineConfig(configWithStrands(600), {
      inBackground: true,
    });
    await waitForBackgroundRun(harness);
    assertSameCloud(committed(), expectedCloud(600), 'last background config wins');
    equal(
      harness.progressLog.filter((p) => p === 0).length,
      2,
      'each background update reports its start'
    );

    // An export during a pending run exports the strands of the latest config
    harness.progressLog.length = 0;
    harness.api.updatePipelineConfig(configWithStrands(1000), {
      inBackground: true,
    });
    ok(pending(), 'a run is pending');
    const doc = harness.api.exportCurvesJSON('blenderZUpMeters');
    ok(!pending(), 'export settled the run');
    const expected1000 = expectedCloud(1000);
    equal(doc.strandCount, expected1000.strandCount);
    assertSameCloud(committed(), expected1000, 'settled by export');
    equal(harness.progressLog.at(-1), null);

    // Moving between hair steps lets the run go on; it applies in the new step
    const before700 = committed();
    harness.api.updatePipelineConfig(configWithStrands(700), {
      inBackground: true,
    });
    harness.api.setWizardStep('export');
    ok(pending(), 'a hair step change does not finish the run');
    ok(committed() === before700, 'nothing committed by the step change');
    await waitForBackgroundRun(harness);
    assertSameCloud(committed(), expectedCloud(700), 'applied in the export step');
    harness.api.setWizardStep('shape');

    // Leaving the hair steps drops the run; coming back restarts it, old strands shown meanwhile
    const before880 = committed();
    harness.api.updatePipelineConfig(configWithStrands(880), {
      inBackground: true,
    });
    harness.api.setWizardStep('semantics');
    ok(!pending(), 'leaving the hair steps cancelled the run');
    equal(harness.progressLog.at(-1), 0, 'postponed: still reported as pending');
    ok(committed() === before880, 'the cancelled run committed nothing');
    await new Promise((resolve) => setTimeout(resolve, 20));
    ok(committed() === before880, 'no late commit after leaving');
    harness.api.setWizardStep('shape');
    ok(pending(), 'coming back restarted the run');
    ok(committed() === before880, 'old strands stay until it is done');
    await waitForBackgroundRun(harness);
    assertSameCloud(committed(), expectedCloud(880), 'restarted run applied');

    // A sculpt stroke during a pending run is ignored instead of finishing the run
    harness.api.setGroomSculptConfig({
      ...createDefaultGroomSculptConfig(),
      enabled: true,
      tool: 'comb',
    });
    harness.api.updatePipelineConfig(configWithStrands(820), {
      inBackground: true,
    });
    let stopped = false;
    const consumed = harness.runtime.onPointerDown(
      {
        button: 0,
        shiftKey: false,
        altKey: false,
        ctrlKey: false,
        metaKey: false,
        stopPropagation: () => {
          stopped = true;
        },
      } as unknown as PointerEvent,
      {
        localX: 20,
        localY: 20,
        raycaster: new THREE_WEBGPU.Raycaster(),
      } as unknown as StudioPointerEventContext
    );
    ok(consumed && stopped, 'the pointer event is consumed');
    equal(harness.runtime.isSculpting, false, 'no stroke started');
    ok(pending(), 'the run is still pending');
    harness.api.setGroomSculptConfig(createDefaultGroomSculptConfig());
    await waitForBackgroundRun(harness);
    assertSameCloud(committed(), expectedCloud(820), 'run applied after the ignored stroke');

    // A synchronous update cancels the pending run and wins
    harness.api.updatePipelineConfig(configWithStrands(950), {
      inBackground: true,
    });
    harness.api.updatePipelineConfig(configWithStrands(650));
    ok(!pending(), 'sync update cancelled the run');
    assertSameCloud(committed(), expectedCloud(650), 'synchronous update wins');
    await new Promise((resolve) => setTimeout(resolve, 20));
    assertSameCloud(committed(), expectedCloud(650), 'no late commit from the cancelled run');
  } finally {
    harness.runtime.dispose();
    bust.dispose();
  }
});

test('#4: undo and sculpt restores during pending runs regenerate in the background and apply the sculpt to the strands before their geometry is built', async () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const cfgA = configWithStrands(720);
  const harness = createPluginHarness(bust, cfgA);
  const reference = new Mesh2HairPipeline();
  reference.setSource(bust.group, 'bust');
  const pipeline = harness.runtime.pipeline;
  const pending = () => harness.runtime.backgroundRun !== null;
  const restoreCalls: (StrandSculptSnapshot | null)[] = [];
  const originalRestore = pipeline.restoreSculptSnapshot.bind(pipeline);
  pipeline.restoreSculptSnapshot = (snapshot) => {
    restoreCalls.push(snapshot);
    return originalRestore(snapshot);
  };
  const binds = countSynchronousBinds();
  try {
    // A -> B -> C while both are pending, then undo to B as the workspace does it
    const committedA = pipeline.getStrandCloud();
    const cfgB = configWithStrands(900);
    harness.api.updatePipelineConfig(cfgB, { inBackground: true });
    harness.api.updatePipelineConfig(configWithStrands(1000), {
      inBackground: true,
    });
    harness.api.updatePipelineConfig(cfgB, { inBackground: true });
    harness.api.applyStrandSculptSnapshot(null);
    ok(pending(), 'undo regenerates B in the background');
    ok(pipeline.getStrandCloud() === committedA, 'A stays shown, B was not traced synchronously');
    await waitForBackgroundRun(harness);
    const expectedB = expectedCloudFor(reference, cfgB);
    reference.restoreSculptSnapshot(null); // what the undo restore does to B
    assertSameCloud(pipeline.getStrandCloud(), expectedB, 'B applied with its sculpt restore');

    // Undo back to the committed config while C is pending reuses the committed strands
    const committedB = pipeline.getStrandCloud();
    harness.api.updatePipelineConfig(configWithStrands(1000), {
      inBackground: true,
    });
    harness.api.updatePipelineConfig(cfgB, { inBackground: true });
    await waitForBackgroundRun(harness);
    ok(pipeline.getStrandCloud() === committedB, 'committed strands reused, not retraced');

    // A sculpt snapshot restored during a geometry-only run lands on a copy of the strands it
    // keeps, so the shown strands do not change before the result is complete
    const cloud = pipeline.getStrandCloud()!;
    const shownPositions = cloud.positions.slice();
    const edited = editedSculptOf(cloud, 0.002);
    const wider: Mesh2HairPipelineConfig = {
      ...cfgB,
      geometry: { ...cfgB.geometry, strandWidth: cfgB.geometry.strandWidth * 1.5 },
    };
    harness.api.updatePipelineConfig(wider, { inBackground: true });
    harness.api.applyStrandSculptSnapshot(edited);
    ok(pending(), 'the restore did not finish the run');
    const atDone: { cloud: TracedStrandCloud | null; geometry: unknown }[] = [];
    harness.onProgress = (p) => {
      if (p === null) {
        atDone.push({
          cloud: pipeline.getStrandCloud(),
          geometry: harness.runtime.hairMesh.geometry,
        });
      }
    };
    await waitForBackgroundRun(harness);
    harness.onProgress = null;
    const sculpted = pipeline.getStrandCloud()!;
    ok(sameBytes(cloud.positions, shownPositions), 'the shown strands were never modified');
    ok(sameBytes(sculpted.positions, edited.positions), 'restored snapshot applied');
    reference.restoreSculptSnapshot(edited);
    assertSameCloud(sculpted, reference.getStrandCloud(), 'same as a synchronous restore');
    equal(harness.runtime.hasSculptEdits, true);
    equal(atDone.length, 1, 'completion reported once');
    ok(atDone[0].cloud === sculpted, 'completion reported with the result committed');
    ok(atDone[0].geometry === harness.runtime.hairMesh.geometry, 'and shown');
    // The geometry and physics binding a synchronous run builds for these strands
    const expectedGeometry = buildHairBufferGeometry(reference.getStrandCloud()!, wider.geometry);
    const simulator = new ChaosHairSimulator();
    simulator.bind(reference.getStrandCloud()!, reference.getVolume()!);
    simulator.attachGpuSkinning(expectedGeometry, wider.geometry);
    simulator.dispose();
    assertSameGeometry(
      harness.runtime.hairMesh.geometry as unknown as GeometryLike,
      expectedGeometry as unknown as GeometryLike,
      'hair geometry and physics binding of the sculpted strands'
    );
    expectedGeometry.dispose();
    const bindsBefore = binds.count();
    equal(bindsBefore, 1, 'only the reference binding above was synchronous');

    // A reset asked during a pending run is recorded in history at once, as a synchronous reset
    // is, and applied to the regenerated strands
    harness.api.updatePipelineConfig(cfgB, { inBackground: true });
    harness.api.resetSculptEdits();
    ok(pending(), 'the reset did not finish the run');
    equal(harness.runtime.hasSculptEdits, true, 'not reset yet');
    equal(harness.sculptCommits.length, 1, 'recorded when asked for');
    equal(harness.sculptCommits[0], null);
    await waitForBackgroundRun(harness);
    equal(harness.runtime.hasSculptEdits, false, 'reset applied after the run');
    ok(!sameBytes(pipeline.getStrandCloud()!.positions, edited.positions), 'sculpt edits removed');
    reference.restoreSculptSnapshot(null);
    assertSameCloud(pipeline.getStrandCloud(), reference.getStrandCloud(), 'same as a synchronous reset');
    equal(harness.sculptCommits.length, 1, 'the reset is reported once');

    equal(restoreCalls.length, 0, 'no synchronous sculpt restore');
    equal(binds.count(), bindsBefore, 'no synchronous simulator binding');
  } finally {
    binds.restore();
    harness.runtime.dispose();
    bust.dispose();
  }
});

test('#4: a sculpt restore survives leaving the hair steps and geometry-only updates, keeps the event loop free, and a postponed regeneration counts as pending until it is applied', async () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const cfgA = configWithStrands(2400);
  const cfgB = configWithStrands(2000);
  const background = createPluginHarness(bust, cfgA);
  const synchronous = createPluginHarness(bust, cfgA);
  const reference = new Mesh2HairPipeline();
  reference.setSource(bust.group, 'bust');
  const pipeline = background.runtime.pipeline;
  const pending = () => background.runtime.backgroundRun !== null;
  const binds = countSynchronousBinds();
  let loop: ReturnType<typeof watchEventLoop> | null = null;
  try {
    // A sculpted A, then B, then an undo back to sculpted A
    const sculptA = editedSculptOf(pipeline.getStrandCloud()!, 0.003);
    background.api.applyStrandSculptSnapshot(sculptA);
    synchronous.api.applyStrandSculptSnapshot(sculptA);
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    await waitForBackgroundRun(background);
    synchronous.api.updatePipelineConfig(cfgB);

    // What the undo did before #4: a synchronous regeneration, then the restore
    const syncStart = performance.now();
    synchronous.api.updatePipelineConfig(cfgA);
    synchronous.api.applyStrandSculptSnapshot(sculptA);
    const syncMs = performance.now() - syncStart;
    const expected = synchronous.runtime.pipeline.getStrandCloud()!;
    ok(sameBytes(expected.positions, sculptA.positions), 'synchronous undo restored the sculpt');

    // In the background, leaving the hair steps postpones it with its sculpt restore
    const shownB = pipeline.getStrandCloud();
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    background.api.applyStrandSculptSnapshot(sculptA);
    background.api.setWizardStep('semantics');
    ok(!pending(), 'postponed');
    equal(background.progressLog.at(-1), 0, 'still pending while postponed');
    ok(pipeline.getStrandCloud() === shownB, 'B stays committed');
    const bindsBefore = binds.count();
    loop = watchEventLoop();
    background.api.setWizardStep('shape');
    ok(pending(), 'restarted on return');
    await waitForBackgroundRun(background);
    const { maxGap, ticks } = loop.stop();
    loop = null;
    ok(ticks > 10, `the event loop ran ${ticks} timer ticks during the run`);
    ok(
      maxGap < syncMs / 10,
      `longest event-loop block ${maxGap.toFixed(1)} ms vs ${syncMs.toFixed(1)} ms synchronous undo`
    );
    equal(binds.count(), bindsBefore, 'no synchronous simulator binding');
    assertSameCloud(pipeline.getStrandCloud(), expected, 'sculpted A, as the synchronous undo');
    assertSameGeometry(
      background.runtime.hairMesh.geometry as unknown as GeometryLike,
      synchronous.runtime.hairMesh.geometry as unknown as GeometryLike,
      'hair geometry and physics binding, as the synchronous undo'
    );
    equal(background.runtime.hasSculptEdits, true);
    equal(background.progressLog.at(-1), null);

    // An update that keeps the strands (geometry only) keeps a pending sculpt restore
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    await waitForBackgroundRun(background);
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    background.api.applyStrandSculptSnapshot(sculptA);
    const widerA: Mesh2HairPipelineConfig = {
      ...cfgA,
      geometry: { ...cfgA.geometry, strandWidth: cfgA.geometry.strandWidth * 1.25 },
    };
    background.api.updatePipelineConfig(widerA, { inBackground: true });
    await waitForBackgroundRun(background);
    assertSameCloud(pipeline.getStrandCloud(), expected, 'restore kept across a geometry-only update');
    equal(background.runtime.hasSculptEdits, true);

    // A restore asked while the physics binding is being built makes the run build again
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    await waitForBackgroundRun(background);
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    const run = background.runtime.backgroundRun as { steps: Generator<number> } | null;
    ok(run);
    let step = run.steps.next();
    while (!step.done && step.value <= 0.9) step = run.steps.next();
    ok(!step.done && step.value > 0.9, 'run suspended while binding');
    background.api.applyStrandSculptSnapshot(sculptA);
    await waitForBackgroundRun(background);
    assertSameCloud(pipeline.getStrandCloud(), expected, 'late restore applied');
    assertSameGeometry(
      background.runtime.hairMesh.geometry as unknown as GeometryLike,
      synchronous.runtime.hairMesh.geometry as unknown as GeometryLike,
      'late restore: geometry and binding rebuilt'
    );

    // ... and one that traces other strands drops it, as a synchronous retrace would
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    await waitForBackgroundRun(background);
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    background.api.applyStrandSculptSnapshot(sculptA);
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    await waitForBackgroundRun(background);
    assertSameCloud(pipeline.getStrandCloud(), expectedCloudFor(reference, cfgB), 'B, untouched');
    equal(background.runtime.hasSculptEdits, false);

    // A save outside the hair steps applies a postponed regeneration first
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    background.api.setWizardStep('semantics');
    equal(background.progressLog.at(-1), 0, 'postponed');
    background.api.finishPendingRegeneration();
    equal(background.progressLog.at(-1), null, 'nothing pending after the save flush');
    assertSameCloud(pipeline.getStrandCloud(), expectedCloudFor(reference, cfgA), 'A applied for the save');
    background.api.setWizardStep('shape');
    ok(!pending(), 'nothing left to restart');

    // Re-segmenting outside the hair steps drops the strands a postponed run would replace
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    background.api.setWizardStep('semantics');
    equal(background.progressLog.at(-1), 0, 'postponed');
    background.api.updatePipelineConfig(withChromaThreshold(cfgB, 0.01));
    equal(pipeline.getStrandCloud(), null, 're-segmented, strands dropped');
    equal(background.progressLog.at(-1), null, 'nothing pending any more');
  } finally {
    loop?.stop();
    binds.restore();
    background.runtime.dispose();
    synchronous.runtime.dispose();
    bust.dispose();
  }
});

test('#4: an update outside the hair steps that leaves the shown hair stale waits for them, asking for other strands drops a sculpt, and a reset is recorded when asked for', async () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const cfgA = configWithStrands(900);
  const cfgB = configWithStrands(1100);
  const widerB: Mesh2HairPipelineConfig = {
    ...cfgB,
    geometry: { ...cfgB.geometry, strandWidth: cfgB.geometry.strandWidth * 1.5 },
  };
  const background = createPluginHarness(bust, cfgA);
  const synchronous = createPluginHarness(bust, cfgA);
  const reference = new Mesh2HairPipeline();
  reference.setSource(bust.group, 'bust');
  const pipeline = background.runtime.pipeline;
  const pending = () => background.runtime.backgroundRun !== null;
  const assertAsSynchronous = (label: string) => {
    assertSameCloud(
      pipeline.getStrandCloud(),
      synchronous.runtime.pipeline.getStrandCloud(),
      label
    );
    assertSameGeometry(
      background.runtime.hairMesh.geometry as unknown as GeometryLike,
      synchronous.runtime.hairMesh.geometry as unknown as GeometryLike,
      `${label}: hair geometry and physics binding`
    );
    equal(
      background.runtime.hasSculptEdits,
      synchronous.runtime.hasSculptEdits,
      `${label}: sculpt flag`
    );
  };
  try {
    // A Step 3 slider update the workspace sends after Step 3 was left (its debounce): the
    // strands it calls for are regenerated on return, and until then they count as pending
    const shownA = pipeline.getStrandCloud();
    background.api.setWizardStep('semantics');
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    ok(!pending());
    equal(background.progressLog.at(-1), 0, 'stale strands: the regeneration waits');
    ok(pipeline.getStrandCloud() === shownA, 'A stays committed');
    background.api.setWizardStep('shape');
    ok(pending(), 'regenerated on return');
    await waitForBackgroundRun(background);
    assertSameCloud(pipeline.getStrandCloud(), expectedCloudFor(reference, cfgB), 'B applied on return');
    equal(background.progressLog.at(-1), null);

    // The same for an update that changes only the geometry
    background.api.setWizardStep('semantics');
    background.api.updatePipelineConfig(widerB, { inBackground: true });
    equal(background.progressLog.at(-1), 0, 'stale geometry: the regeneration waits');
    background.api.setWizardStep('shape');
    ok(pending(), 'regenerated on return');
    await waitForBackgroundRun(background);
    synchronous.api.updatePipelineConfig(widerB);
    assertAsSynchronous('wider B applied on return');

    // An update outside the hair steps that leaves the shown hair as it is does not wait
    const reports = background.progressLog.length;
    background.api.setWizardStep('semantics');
    background.api.updatePipelineConfig(widerB, { inBackground: true });
    background.api.setWizardStep('shape');
    ok(!pending(), 'nothing to regenerate');
    equal(background.progressLog.length, reports, 'nothing reported');

    // Sculpted B, then A, then B again before A is done (presets or sliders, whose history
    // entries clear the sculpt): B is traced afresh, as after a synchronous A, rather than
    // brought back with its sculpt
    const sculptB = editedSculptOf(pipeline.getStrandCloud()!, 0.003);
    background.api.applyStrandSculptSnapshot(sculptB);
    synchronous.api.applyStrandSculptSnapshot(sculptB);
    equal(background.runtime.hasSculptEdits, true);
    const sculptedB = pipeline.getStrandCloud();
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    background.api.updatePipelineConfig(widerB, { inBackground: true });
    ok(pipeline.getStrandCloud() === sculptedB, 'sculpted B shown until done');
    await waitForBackgroundRun(background);
    synchronous.api.updatePipelineConfig(cfgA);
    synchronous.api.updatePipelineConfig(widerB);
    assertAsSynchronous('B traced afresh');
    equal(background.runtime.hasSculptEdits, false);

    // ... while an undo back to sculpted B restores its sculpt on the fresh strands
    background.api.applyStrandSculptSnapshot(sculptB);
    synchronous.api.applyStrandSculptSnapshot(sculptB);
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    background.api.updatePipelineConfig(widerB, { inBackground: true });
    background.api.applyStrandSculptSnapshot(sculptB);
    await waitForBackgroundRun(background);
    synchronous.api.updatePipelineConfig(cfgA);
    synchronous.api.updatePipelineConfig(widerB);
    synchronous.api.applyStrandSculptSnapshot(sculptB);
    assertAsSynchronous('undo to sculpted B');
    equal(background.runtime.hasSculptEdits, true);

    // A reset asked for during a run is recorded in history at once, as a synchronous reset
    // is. Undoing it before the run is done restores the sculpt, and nothing is reported again
    const commits = background.sculptCommits.length;
    background.api.updatePipelineConfig(cfgB, { inBackground: true });
    background.api.resetSculptEdits();
    equal(background.sculptCommits.length, commits + 1, 'reset recorded when asked for');
    equal(background.sculptCommits.at(-1), null);
    background.api.resetSculptEdits();
    equal(background.sculptCommits.length, commits + 1, 'a second reset has nothing left to reset');
    background.api.applyStrandSculptSnapshot(sculptB); // the undo of that reset
    await waitForBackgroundRun(background);
    synchronous.api.updatePipelineConfig(cfgB);
    synchronous.api.resetSculptEdits();
    synchronous.api.applyStrandSculptSnapshot(sculptB);
    assertAsSynchronous('reset, then its undo');
    equal(background.runtime.hasSculptEdits, true);
    equal(background.sculptCommits.length, commits + 1, 'nothing reported when the run is done');

    // A reset of strands that the pending run traces afresh has nothing to reset
    background.api.updatePipelineConfig(cfgA, { inBackground: true });
    background.api.resetSculptEdits();
    equal(background.sculptCommits.length, commits + 1, 'nothing recorded');
    await waitForBackgroundRun(background);
    equal(background.runtime.hasSculptEdits, false);

    // A reset asked for while a regeneration waits for the hair steps is recorded then, and not
    // again when a save applies that regeneration
    background.api.applyStrandSculptSnapshot(editedSculptOf(pipeline.getStrandCloud()!, 0.002));
    background.api.setWizardStep('semantics');
    background.api.updatePipelineConfig(
      { ...cfgA, geometry: { ...cfgA.geometry, strandWidth: cfgA.geometry.strandWidth * 1.5 } },
      { inBackground: true }
    );
    equal(background.progressLog.at(-1), 0, 'waits for the hair steps');
    background.api.resetSculptEdits();
    equal(background.sculptCommits.length, commits + 2, 'reset recorded when asked for');
    background.api.finishPendingRegeneration();
    equal(background.progressLog.at(-1), null);
    equal(background.runtime.hasSculptEdits, false, 'reset applied with the regeneration');
    equal(background.sculptCommits.length, commits + 2, 'and not recorded again');
  } finally {
    background.runtime.dispose();
    synchronous.runtime.dispose();
    bust.dispose();
  }
});

test('#4: a segmentation change regenerates in the background without touching the committed state until done; outside the hair steps updates stay synchronous', async () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const harness = createPluginHarness(bust, configWithStrands(720));
  const reference = new Mesh2HairPipeline();
  reference.setSource(bust.group, 'bust');
  const pipeline = harness.runtime.pipeline;
  try {
    const resegment = withChromaThreshold(configWithStrands(720), 0.01);
    const volume0 = pipeline.getVolume();
    const cloud0 = pipeline.getStrandCloud();
    harness.api.updatePipelineConfig(resegment, { inBackground: true });
    ok(harness.runtime.backgroundRun !== null, 'resegmentation runs in the background');
    // Let it run past segmentation (progress above 0), then leave the hair steps
    const waitStart = performance.now();
    while (!harness.progressLog.some((p) => p !== null && p > 0)) {
      ok(harness.runtime.backgroundRun !== null, 'still pending');
      ok(performance.now() - waitStart < 30000, 'progress reported');
      await new Promise((resolve) => setTimeout(resolve, 2));
    }
    ok(harness.runtime.backgroundRun !== null, 'still pending');
    ok(pipeline.getVolume() === volume0, 'committed volume kept while pending');
    ok(pipeline.getStrandCloud() === cloud0, 'committed strands kept while pending');
    harness.api.setWizardStep('semantics');
    ok(harness.runtime.backgroundRun === null, 'cancelled');
    ok(pipeline.getVolume() === volume0, 'cancelling kept the volume');
    ok(pipeline.getStrandCloud() === cloud0, 'cancelling kept the strands');

    harness.api.setWizardStep('shape');
    await waitForBackgroundRun(harness);
    ok(pipeline.getVolume() !== volume0, 'volume re-segmented once done');
    assertSameCloud(
      pipeline.getStrandCloud(),
      expectedCloudFor(reference, resegment),
      'resegmented strands match a synchronous run'
    );

    harness.api.setWizardStep('semantics');
    harness.progressLog.length = 0;
    harness.api.updatePipelineConfig(configWithStrands(900), {
      inBackground: true,
    });
    ok(harness.runtime.backgroundRun === null, 'non-hair step ran synchronously');
    equal(harness.progressLog.length, 0);
  } finally {
    harness.runtime.dispose();
    bust.dispose();
  }
});
