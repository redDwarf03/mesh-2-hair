export * from './types';
export * from './presets';
export * from './targetFitting';
export * from './groomExportContract';
export * from './serializers';
export * from './zipBundler';
export * from './alembicExporter';
export {
  Mesh2HairPipeline,
  PipelineRunSupersededError,
  convertMeshToHair,
  type PartialPipelineConfig,
  type PipelineRunOptions,
  type PreparedPipelineRun,
} from './Mesh2HairPipeline';
export {
  runStepsToCompletion,
  scaleStepProgress,
  type ProgressSteps,
} from './incremental';

// Individual pipeline stages exported for custom / low-level library consumers
export {
  extractIntermediateSurface,
  extractTexturePixelBuffer,
  samplePigmentAndChroma,
  type IntermediateSurfaceMesh,
  type TexturePixelBuffer,
} from './stages/1_surfaceExtractor';
export { solveSurfaceFlowField } from './stages/2_flowFieldSolver';
export {
  analyzeHairSemantics,
  resolveRequestedSemantics,
} from './stages/3a_semanticClassifier';
export {
  buildMacroLockDiagnosticGeometries,
  extractMacroLocks,
} from './stages/3b_macroLockAnalyzer';
export { segmentHairVolume } from './stages/3_regionSegmenter';
export {
  resolveGenerationMethod,
  traceStrandCloud,
  traceStrandCloudSteps,
} from './stages/4_strandTracer';
export {
  buildFlowGuideLinesGeometry,
  buildHairBufferGeometry,
  buildHairBufferGeometrySteps,
  getGroomGroupWidthScale,
  updateHairBufferGeometryDeformation,
  updateHairBufferGeometryFromCloud,
} from './stages/5_geometryBuilder';
export {
  createStylizedHairMaterial,
  updateHairPhysicsUniforms,
  updateHairShaderUniforms,
  type StylizedHairMaterial,
} from './stages/6_hairShaderMaterial';
export { ChaosHairSimulator } from './physics/ChaosHairSimulator';
export {
  applyBrushSculptDab,
  applyScissorsCutStroke,
  captureStrandSculptSnapshot,
  countActiveStrands,
  createDefaultGroomSculptConfig,
  ensureStrandActiveMask,
  recomputeSingleStrandFrames,
  restoreStrandSculptSnapshot,
  type SculptOperationResult,
  type SculptViewportContext,
} from './groom/StrandSculptEngine';


