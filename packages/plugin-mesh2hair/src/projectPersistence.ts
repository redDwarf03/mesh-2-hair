import {
  createDefaultGroomExportTransform,
  createDefaultPipelineConfig,
  createDefaultReferenceOverlayAdjustment,
  createGroomExportFilter,
  sanitizeGroomExportTransform,
  sanitizeHairCardsExportConfig,
  sanitizeReferenceOverlayAdjustment,
  sanitizeUnfittedExportFrame,
  type GroomCoordinateSpace,
  type GroomExportFilter,
  type GroomExportTransform,
  type HairCardsExportConfig,
  type HairStylePresetId,
  type Mesh2HairPipelineConfig,
  type ReferenceOverlayAdjustment,
  type SerializedReferenceRootAnchorSet,
  type TargetImportFrame,
  type UnfittedExportFrame,
} from './mesh2hair';
import type { ExampleModelId, ExportDestinationId } from './types';

export interface Mesh2HairProjectFileV1 {
  format: 'mesh2hair.project.v1';
  version: 1;
  savedAt: string;
  sourceModelName: string;
  activeExample: ExampleModelId | null;
  activePreset: HairStylePresetId;
  config: Mesh2HairPipelineConfig;
  manualOverrides: number[] | null;
  exportDestination: ExportDestinationId;
  exportSpace: GroomCoordinateSpace;
  exportFilter: GroomExportFilter;
  exportTransform: GroomExportTransform;
  hairCardsConfig?: HairCardsExportConfig;
  targetImportFrame: TargetImportFrame;
  /** Placement of unfitted exports (absent in older project files: `'metaHumanApprox'`) */
  unfittedExportFrame: UnfittedExportFrame;
  referenceOverlayAdjustment: ReferenceOverlayAdjustment;
  referenceAnchors: SerializedReferenceRootAnchorSet | null;
}

export interface PersistedWorkspaceBundle {
  project: Mesh2HairProjectFileV1;
  referenceHeadGlbBytes: Uint8Array | null;
  referenceHeadName: string | null;
}

function encodeCompactManualOverrides(
  overrides: Int8Array | readonly number[] | null | undefined
): number[] | null {
  if (!overrides || overrides.length === 0) return null;
  let hasNonDefault = false;
  for (let i = 0; i < overrides.length; i++) {
    if (overrides[i] !== -1) {
      hasNonDefault = true;
      break;
    }
  }
  if (!hasNonDefault) return null;
  return Array.from(overrides);
}

export function createProjectDocumentV1(input: {
  sourceModelName: string;
  activeExample: ExampleModelId | null;
  activePreset: HairStylePresetId;
  config: Mesh2HairPipelineConfig;
  manualOverrides?: Int8Array | readonly number[] | null;
  exportDestination: ExportDestinationId;
  exportSpace: GroomCoordinateSpace;
  exportFilter: GroomExportFilter;
  exportTransform: Partial<GroomExportTransform> | null;
  hairCardsConfig?: Partial<HairCardsExportConfig> | null;
  targetImportFrame: TargetImportFrame;
  unfittedExportFrame?: UnfittedExportFrame;
  referenceOverlayAdjustment: Partial<ReferenceOverlayAdjustment> | null;
  referenceAnchors: SerializedReferenceRootAnchorSet | null;
}): Mesh2HairProjectFileV1 {
  const cleanConfig: Mesh2HairPipelineConfig = {
    segmentation: {
      ...input.config.segmentation,
      manualTriangleOverrides: null,
      manualOverrideVersion: 0,
    },
    trace: { ...input.config.trace },
    geometry: { ...input.config.geometry },
    shader: { ...input.config.shader },
  };

  return {
    format: 'mesh2hair.project.v1',
    version: 1,
    savedAt: new Date().toISOString(),
    sourceModelName: input.sourceModelName || 'model.glb',
    activeExample: input.activeExample ?? null,
    activePreset: input.activePreset,
    config: cleanConfig,
    manualOverrides: encodeCompactManualOverrides(input.manualOverrides),
    exportDestination:
      input.exportDestination === 'blender'
        ? 'blender'
        : input.exportDestination === 'hairCards'
          ? 'hairCards'
          : 'unreal',
    exportSpace: input.exportSpace,
    exportFilter: { ...input.exportFilter },
    exportTransform: sanitizeGroomExportTransform(
      input.exportTransform ?? createDefaultGroomExportTransform()
    ),
    hairCardsConfig: sanitizeHairCardsExportConfig(input.hairCardsConfig),
    targetImportFrame: input.targetImportFrame,
    unfittedExportFrame: sanitizeUnfittedExportFrame(input.unfittedExportFrame),
    referenceOverlayAdjustment: sanitizeReferenceOverlayAdjustment(
      input.referenceOverlayAdjustment ??
        createDefaultReferenceOverlayAdjustment()
    ),
    referenceAnchors: input.referenceAnchors ?? null,
  };
}

export function serializeProjectToJsonString(
  project: Mesh2HairProjectFileV1
): string {
  return JSON.stringify(project, null, 2);
}

export function parseProjectFromJsonString(
  jsonText: string
): Mesh2HairProjectFileV1 {
  const raw = JSON.parse(jsonText) as Partial<Mesh2HairProjectFileV1> | null;
  if (
    !raw ||
    typeof raw !== 'object' ||
    raw.format !== 'mesh2hair.project.v1' ||
    !raw.config ||
    typeof raw.config !== 'object'
  ) {
    throw new Error('Invalid Mesh2Hair project file format.');
  }

  const activeExample: ExampleModelId | null =
    raw.activeExample === 'tripoMale' || raw.activeExample === 'femaleLong'
      ? raw.activeExample
      : null;

  const activePreset: HairStylePresetId =
    raw.activePreset === 'sculpted' ||
    raw.activePreset === 'anime' ||
    raw.activePreset === 'natural' ||
    raw.activePreset === 'braided'
      ? raw.activePreset
      : 'natural';

  const exportSpace: GroomCoordinateSpace =
    raw.exportSpace === 'blenderZUpMeters' ||
    raw.exportSpace === 'threeYUpNormalized' ||
    raw.exportSpace === 'ue5MetaHumanCentimeters'
      ? raw.exportSpace
      : 'ue5MetaHumanCentimeters';

  const targetImportFrame: TargetImportFrame =
    raw.targetImportFrame === 'ue5XForwardZNegXY' || String(raw.targetImportFrame) === 'ue5XForwardZUp'
    ? 'ue5XForwardZNegXY' : 'ue5InterchangeXZY';

  const unfittedExportFrame: UnfittedExportFrame = sanitizeUnfittedExportFrame(
    raw.unfittedExportFrame
  );

  const exportFilter: GroomExportFilter =
    raw.exportFilter && typeof raw.exportFilter === 'object'
      ? {
          ...createGroomExportFilter('allHair'),
          ...raw.exportFilter,
        }
      : createGroomExportFilter('allHair');

  const manualOverrides = Array.isArray(raw.manualOverrides)
    ? raw.manualOverrides.map((v) => Math.trunc(Number(v)))
    : null;

  const defaults = createDefaultPipelineConfig();
  const cleanConfig: Mesh2HairPipelineConfig = {
    segmentation: {
      ...defaults.segmentation,
      ...raw.config.segmentation,
      manualTriangleOverrides: null,
      manualOverrideVersion: 0,
    },
    trace: { ...defaults.trace, ...raw.config.trace },
    geometry: { ...defaults.geometry, ...raw.config.geometry },
    shader: { ...defaults.shader, ...raw.config.shader },
  };

  return {
    format: 'mesh2hair.project.v1',
    version: 1,
    savedAt:
      typeof raw.savedAt === 'string' ? raw.savedAt : new Date().toISOString(),
    sourceModelName:
      typeof raw.sourceModelName === 'string' && raw.sourceModelName.length > 0
        ? raw.sourceModelName
        : 'model.glb',
    activeExample,
    activePreset,
    config: cleanConfig,
    manualOverrides,
    exportDestination:
      raw.exportDestination === 'blender'
        ? 'blender'
        : raw.exportDestination === 'hairCards'
          ? 'hairCards'
          : 'unreal',
    exportSpace,
    exportFilter,
    exportTransform: sanitizeGroomExportTransform(raw.exportTransform),
    hairCardsConfig: sanitizeHairCardsExportConfig(raw.hairCardsConfig),
    targetImportFrame,
    unfittedExportFrame,
    referenceOverlayAdjustment: sanitizeReferenceOverlayAdjustment(
      raw.referenceOverlayAdjustment
    ),
    referenceAnchors:
      raw.referenceAnchors &&
      raw.referenceAnchors.format === 'mesh2hair.lod0_anchors.v1'
        ? raw.referenceAnchors
        : null,
  };
}

const IDB_DB_NAME = 'mesh2hair_workspace_v1';
const IDB_STORE_NAME = 'projects';
const IDB_ACTIVE_KEY = 'active';

function openWorkspaceDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(IDB_DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
          db.createObjectStore(IDB_STORE_NAME);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveWorkspaceProjectToIndexedDb(
  bundle: PersistedWorkspaceBundle
): Promise<boolean> {
  const db = await openWorkspaceDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE_NAME, 'readwrite');
      const store = tx.objectStore(IDB_STORE_NAME);
      store.put(bundle, IDB_ACTIVE_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      db.close();
      resolve(false);
    }
  });
}

export async function loadWorkspaceProjectFromIndexedDb(): Promise<PersistedWorkspaceBundle | null> {
  const db = await openWorkspaceDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE_NAME, 'readonly');
      const store = tx.objectStore(IDB_STORE_NAME);
      const req = store.get(IDB_ACTIVE_KEY);
      req.onsuccess = () => {
        const val = req.result as Partial<PersistedWorkspaceBundle> | undefined;
        db.close();
        if (
          !val ||
          typeof val !== 'object' ||
          !val.project ||
          val.project.format !== 'mesh2hair.project.v1'
        ) {
          resolve(null);
          return;
        }
        const storedBytes: unknown = val.referenceHeadGlbBytes;
        const bytes =
          storedBytes instanceof Uint8Array
            ? storedBytes
            : storedBytes instanceof ArrayBuffer
              ? new Uint8Array(storedBytes)
              : null;
        resolve({
          project: val.project,
          referenceHeadGlbBytes: bytes,
          referenceHeadName:
            typeof val.referenceHeadName === 'string'
              ? val.referenceHeadName
              : null,
        });
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    } catch {
      db.close();
      resolve(null);
    }
  });
}

export async function clearWorkspaceProjectFromIndexedDb(): Promise<boolean> {
  const db = await openWorkspaceDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE_NAME, 'readwrite');
      const store = tx.objectStore(IDB_STORE_NAME);
      store.delete(IDB_ACTIVE_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      db.close();
      resolve(false);
    }
  });
}
