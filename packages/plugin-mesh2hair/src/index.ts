export {
  createMesh2HairStudioPlugin,
  type CreateMesh2HairPluginOptions,
} from './Mesh2HairStudioPlugin';
export {
  I18nProvider,
  useI18n,
  type Locale,
  type TranslationCatalog,
} from './i18n';
export * from './mesh2hair';
export {
  clearWorkspaceProjectFromIndexedDb,
  createProjectDocumentV1,
  loadWorkspaceProjectFromIndexedDb,
  parseProjectFromJsonString,
  saveWorkspaceProjectToIndexedDb,
  serializeProjectToJsonString,
  type Mesh2HairProjectFileV1,
  type PersistedWorkspaceBundle,
} from './projectPersistence';
export type {
  BaseMeshVisibility,
  BlenderMetaHumanZipResult,
  ExampleModelAsset,
  ExampleModelId,
  ExportDestinationId,
  ExportPreviewConfig,
  ExportPreviewMode,
  HairCardsGlbDownloadResult,
  HairStats,
  HairViewportSettings,
  Mesh2HairPluginCallbacks,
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
} from './types';
export {
  Mesh2HairWorkspace,
  type Mesh2HairWorkspaceProps,
} from './ui/Mesh2HairWorkspace';
export {
  PipelineSplashModal,
  type PipelineSplashModalProps,
  type PipelineStageImages,
} from './ui/PipelineSplashModal';
export { PropertiesSidebar } from './ui/PropertiesSidebar';
export { SculptAssetShelf } from './ui/SculptAssetShelf';
