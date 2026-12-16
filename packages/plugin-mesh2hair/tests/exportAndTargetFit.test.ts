// Run with `bun test` from the workspace root.
import { equal, ok } from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { test } from 'node:test';
import * as THREE from 'three';
import * as THREE_WEBGPU from 'three/webgpu';
import type { StudioPluginContext } from '@vibegameengine/studio-engine';
import { createMesh2HairStudioPlugin } from '../src/Mesh2HairStudioPlugin';
import {
  Mesh2HairPipeline,
  buildUnifiedGroomExportPayload,
  createDefaultGroomExportTransform,
  createDefaultPipelineConfig,
  createGroomExportFilter,
  inspectAlembicGroomArchive,
  inspectZipArchive,
  serializeStrandCloudToAlembicBytes,
  type SerializedHairCurveDocument,
} from '../src/mesh2hair';
import {
  createProjectDocumentV1,
  parseProjectFromJsonString,
  serializeProjectToJsonString,
} from '../src/projectPersistence';

/**
 * Builds a deterministic chroma-keyed portrait bust reproducing the `Tripo-raw-head-hair-beard` case:
 * - Bright chroma-green skin head, nose (+Z forward), left/right ears, and neck
 * - Authored warm chestnut scalp hair cap + locks (`groupId = 0`)
 * - Authored dark mustache (`groupId = 1`) and beard (`groupId = 2`)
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
    const mesh = new THREE.Mesh(g, mat);
    group.add(mesh);
    disposables.push(g, mat);
  };

  // Chroma-key green skin cranium, neck, nose (+Z), and ears (+/-X)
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

  // Authored warm chestnut scalp hair shell covering crown, temples (above ears), and back nape, leaving forehead exposed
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
    // Raise anterior forehead hairline so forehead skin stays green & uncovered, while nape extends lower in back
    if (vz > 0.03 && vy < 0.055) {
      vy = 0.055 + (vy - 0.055) * 0.2;
    }
    // Arch cleanly above the left/right ears
    if (Math.abs(vx) > 0.088 && Math.abs(vz + 0.01) < 0.042 && vy < 0.02) {
      vy = 0.022;
    }
    sPos.setXYZ(i, vx, vy + 1.625, vz - 0.006);
  }
  scalpGeo.computeVertexNormals();
  const scalpMat = new THREE.MeshStandardMaterial({
    color: 0x7c3f1c, // warm chestnut brown (R > G > B)
    roughness: 0.55,
  });
  group.add(new THREE.Mesh(scalpGeo, scalpMat));
  disposables.push(scalpGeo, scalpMat);

  // Authored dark espresso mustache & beard volumes (must be excluded by `scalpOnly`)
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

/**
 * Simulates the exact coordinate decoding + Alembic pre-compensation + Blender C++ `copy_yup_from_zup`
 * executed by `buildBlenderMetaHumanPythonScript` (`import_<model>_to_metahuman.py`).
 */
function simulateBlenderScriptPointExport(
  px: number,
  py: number,
  pz: number,
  coordSpace: string,
  unitScaleToMeters: number,
  fittedTarget = false,
  targetImportFrame = 'ue5InterchangeXZY'
): {
  uprightBlenderM: [number, number, number];
  exportedAlembicCm: [number, number, number];
} {
  let uprightBl: [number, number, number];
  let ue5Cm: [number, number, number];

  if (coordSpace === 'ue5MetaHumanCentimeters') {
    if (fittedTarget && targetImportFrame === 'ue5InterchangeXZY') {
      uprightBl = [px * 0.01, -py * 0.01, pz * 0.01];
    } else {
      uprightBl = [-py * 0.01, -px * 0.01, pz * 0.01];
    }
    ue5Cm = [px, py, pz];
  } else if (coordSpace === 'blenderZUpMeters') {
    uprightBl = [px, py, pz];
    if (fittedTarget && targetImportFrame === 'ue5InterchangeXZY') {
      ue5Cm = [px * 100.0, -py * 100.0, pz * 100.0];
    } else {
      ue5Cm = [-py * 100.0, -px * 100.0, pz * 100.0];
    }
  } else {
    const s = unitScaleToMeters > 0 ? unitScaleToMeters : 1.0;
    uprightBl = [px * s, -pz * s, py * s];
    if (fittedTarget && targetImportFrame === 'ue5InterchangeXZY') {
      ue5Cm = [px * s * 100.0, pz * s * 100.0, py * s * 100.0];
    } else {
      ue5Cm = [pz * s * 100.0, -px * s * 100.0, py * s * 100.0];
    }
  }

  // Script pre-compensates in float32 Blender `position` buffer: (ue_x, -ue_z, ue_y)
  const precompX = Math.fround(ue5Cm[0]);
  const precompY = Math.fround(-ue5Cm[2]);
  const precompZ = Math.fround(ue5Cm[1]);

  // Blender C++ `AbcCurveWriter` (`copy_yup_from_zup`) writes `(x, z, -y)` to Ogawa `.abc`
  const abcX = precompX;
  const abcY = precompZ;
  const abcZ = Math.fround(-precompY === 0 ? 0 : -precompY);

  return {
    uprightBlenderM: uprightBl,
    exportedAlembicCm: [abcX, abcY, abcZ],
  };
}

test(
  'Unified UE5 Groom export contract: zero lost visible curves and exact coordinate/attribute parity between Direct .ABC and Blender Bundle',
  { timeout: 20000 },
  () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const cfg = createDefaultPipelineConfig();
  cfg.trace.strandCount = 1800;
  cfg.trace.segments = 20; // 21 points per curve
  const pipeline = new Mesh2HairPipeline();
  pipeline.setSource(bust.group, 'tripo_head_hair_beard');
  const out = pipeline.run(cfg);

  try {
    const cloud = out.strands;
    const P = cloud.pointsPerStrand;
    equal(P, 21);

    // Count active scalp (`groupId === 0`) vs facial (`groupId > 0`) strands in generated cloud
    let activeScalpStrands = 0;
    let activeFacialStrands = 0;
    for (let s = 0; s < cloud.strandCount; s++) {
      if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
      if ((cloud.strandGroupIds[s] ?? 0) === 0) activeScalpStrands++;
      else activeFacialStrands++;
    }
    ok(
      activeScalpStrands > 800,
      `expected substantial active scalp strands, got ${activeScalpStrands}`
    );
    ok(
      activeFacialStrands > 0,
      'expected facial hair strands on bust so scalpOnly filter exclusion is exercised'
    );

    const scalpOnlyFilter = createGroomExportFilter('scalpOnly');

    // 1. Direct Unreal Groom (.ABC) binary Ogawa archive
    const abcBytes = serializeStrandCloudToAlembicBytes(cloud, {
      coordinateSpace: 'ue5MetaHumanCentimeters',
      volume: out.volume,
      allowedGroups: scalpOnlyFilter,
      baseStrandWidth: cfg.geometry.strandWidth,
      facialStrandWidth: cfg.geometry.facialStrandWidth,
      tipTaperPower: cfg.geometry.tipTaperPower,
    });
    const parsedAbc = inspectAlembicGroomArchive(abcBytes);
    ok(
      parsedAbc.objects.Guides !== undefined,
      'Direct .ABC must contain Guides object'
    );
    ok(
      parsedAbc.objects.RenderStrands !== undefined,
      'Direct .ABC must contain RenderStrands object'
    );

    const abcGuides = parsedAbc.objects.Guides;
    const abcRender = parsedAbc.objects.RenderStrands;

    // CRITICAL INVARIANT: 100% of active scalp strands remain visible (`groom_guide = 0`),
    // and `groom_guide = 1` guides are emitted as SEPARATE copies (zero lost visible curves!)
    equal(
      abcRender.nVertices.length,
      activeScalpStrands,
      'Direct .ABC RenderStrands must preserve 100% of active scalp curves without losing guides'
    );
    ok(
      abcGuides.nVertices.length >= 20,
      `Direct .ABC must emit separate simulation guide copies, got ${abcGuides.nVertices.length}`
    );

    for (let i = 0; i < abcRender.groomGuide.length; i++) {
      equal(abcRender.groomGuide[i], 0, 'RenderStrands must have groom_guide = 0');
      equal(abcRender.groomGroupId[i], 0, 'scalpOnly must emit only group 0');
    }
    for (let i = 0; i < abcGuides.groomGuide.length; i++) {
      equal(abcGuides.groomGuide[i], 1, 'Guides must have groom_guide = 1');
      equal(abcGuides.groomGroupId[i], 0, 'scalpOnly guides must emit only group 0');
    }

    // FLOAT2 `groom_root_uv` verification
    equal(abcRender.groomRootUvExtent, 2, 'RenderStrands groom_root_uv must be FLOAT2');
    equal(abcGuides.groomRootUvExtent, 2, 'Guides groom_root_uv must be FLOAT2');
    equal(abcRender.groomRootUv.length, activeScalpStrands * 2);
    equal(abcGuides.groomRootUv.length, abcGuides.nVertices.length * 2);

    // Standard `.geom/width`, physical `groom_width` (`cm`, never 12.5x ribbon or 100x meter-scaled), and UE 5.8 point `float3` RGB `groom_color`
    equal(
      abcRender.groomColorExtent,
      3,
      'Direct .ABC RenderStrands groom_color must be 3-component float3 RGB (extent=3), never RGBA'
    );
    equal(
      abcGuides.groomColorExtent,
      3,
      'Direct .ABC Guides groom_color must be 3-component float3 RGB (extent=3), never RGBA'
    );
    equal(abcRender.groomColorPod, 10, 'groom_color POD must be float32 (10)');
    equal(
      abcRender.width.length,
      abcRender.groomWidth.length,
      'Direct .ABC standard .geom/width must have 1 float per vertex matching groom_width'
    );
    equal(
      abcGuides.width.length,
      abcGuides.groomWidth.length,
      'Direct .ABC Guides standard .geom/width must match groom_width length'
    );

    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    for (let v = 0; v < abcRender.groomWidth.length; v++) {
      const wCm = abcRender.groomWidth[v];
      equal(
        abcRender.width[v],
        wCm,
        `Direct .ABC standard width[${v}] must match groom_width in cm`
      );
      ok(
        wCm >= 0.00039 && wCm <= 0.035,
        `exported groom_width[${v}] out of physical range: ${wCm} cm`
      );
      sumR += abcRender.groomColor[v * 3];
      sumG += abcRender.groomColor[v * 3 + 1];
      sumB += abcRender.groomColor[v * 3 + 2];
    }
    ok(
      sumR > sumG && sumG > sumB && sumR > 0,
      `expected warm chestnut authored groom_color (R > G > B), got (${sumR}, ${sumG}, ${sumB})`
    );

    // Verify generated Blender Python script carries FLOAT2 UV, point FLOAT_VECTOR float3 RGB groom_color,
    // temporary cm radius scaling during Alembic write + upright meter restore
    const pyScript = pipeline.exportBlenderMetaHumanScript(
      'tripo-scalp-only-groom-curves.json',
      'tripo-scalp-only-metahuman-groom.abc',
      'en',
      scalpOnlyFilter
    );
    ok(
      pyScript.includes('name="groom_root_uv", type="FLOAT2", domain="CURVE"'),
      'Blender Python script must write FLOAT2 groom_root_uv on CURVE domain'
    );
    ok(
      pyScript.includes(
        'name="groom_color", type="FLOAT_VECTOR", domain="POINT"'
      ),
      'Blender Python script must write 3-component FLOAT_VECTOR float3 RGB groom_color on POINT domain for UE 5.8'
    );
    ok(
      !pyScript.includes('FLOAT_COLOR'),
      'Blender Python script must never write 4-channel RGBA FLOAT_COLOR for groom_color'
    );
    ok(
      pyScript.includes('abc_radius_cm') &&
        pyScript.includes('obj.data.points.foreach_set("radius", abc_rad_cm)') &&
        pyScript.includes(
          'obj.data.points.foreach_set("radius", upright_rad_m)'
        ),
      'Blender Python script must scale radius to cm during Alembic write and restore meter radius in finally'
    );
    ok(
      pyScript.includes('abc_precomp_co') &&
        pyScript.includes('upright_bl_co'),
      'Blender Python script must pre-compensate Alembic axes and restore upright Blender positions'
    );

    // 2. Verify point-for-point parity across BOTH JSON coordinate modes (`ue5MetaHumanCentimeters` & `blenderZUpMeters`)
    for (const jsonSpace of [
      'ue5MetaHumanCentimeters',
      'blenderZUpMeters',
    ] as const) {
      const doc = pipeline.exportCurvesJSON(
        100000,
        jsonSpace,
        cfg.geometry.strandWidth,
        scalpOnlyFilter,
        null,
        cfg.geometry.facialStrandWidth,
        cfg.geometry.tipTaperPower
      );
      equal(doc.renderStrandCount, activeScalpStrands);
      equal(doc.guideStrandCount, abcGuides.nVertices.length);
      equal(
        doc.strands.length,
        abcGuides.nVertices.length + abcRender.nVertices.length
      );

      let maxCoordDiffCm = 0;
      let minBlenderZ = Infinity;
      let maxBlenderZ = -Infinity;

      // Guides come first in `doc.strands`, followed by RenderStrands
      const nGuides = abcGuides.nVertices.length;
      for (let c = 0; c < doc.strands.length; c++) {
        const entry = doc.strands[c];
        const isGuideEntry = c < nGuides;
        equal(entry.groom_guide, isGuideEntry ? 1 : 0);
        equal(entry.groom_group_id, 0);
        equal(entry.groom_root_uv.length, 2);

        const targetPositions = isGuideEntry
          ? abcGuides.positions
          : abcRender.positions;
        const localCurveIdx = isGuideEntry ? c : c - nGuides;

        for (let p = 0; p < P; p++) {
          const j3 = p * 3;
          const sim = simulateBlenderScriptPointExport(
            entry.points[j3],
            entry.points[j3 + 1],
            entry.points[j3 + 2],
            doc.coordinateSpace,
            doc.unitScaleToMeters
          );

          if (sim.uprightBlenderM[2] < minBlenderZ) {
            minBlenderZ = sim.uprightBlenderM[2];
          }
          if (sim.uprightBlenderM[2] > maxBlenderZ) {
            maxBlenderZ = sim.uprightBlenderM[2];
          }

          const a3 = (localCurveIdx * P + p) * 3;
          const dx = Math.abs(sim.exportedAlembicCm[0] - targetPositions[a3]);
          const dy = Math.abs(
            sim.exportedAlembicCm[1] - targetPositions[a3 + 1]
          );
          const dz = Math.abs(
            sim.exportedAlembicCm[2] - targetPositions[a3 + 2]
          );
          maxCoordDiffCm = Math.max(maxCoordDiffCm, dx, dy, dz);
        }
      }

      // Upright Blender Hair Curves object sits upright in meters (~1.45 m .. ~1.85 m along +Z)
      ok(
        minBlenderZ > 1.25 && maxBlenderZ < 2.05 && maxBlenderZ > minBlenderZ + 0.08,
        `Blender Hair Curves object must remain upright in meters (+Z), got Z=[${minBlenderZ}, ${maxBlenderZ}]`
      );

      const tolCm = jsonSpace === 'ue5MetaHumanCentimeters' ? 1e-6 : 1e-4;
      ok(
        maxCoordDiffCm <= tolCm,
        `Direct .ABC vs Blender Bundle (${jsonSpace}) coordinate mismatch: maxDiff=${maxCoordDiffCm} cm > ${tolCm} cm`
      );
    }
  } finally {
    out.hairGeometry.dispose();
    out.mannequinGeometry.dispose();
    bust.dispose();
  }
  }
);

test(
  'Short scalp coverage under-layer (< 2 cm) preserves long lock silhouette, excludes forehead/ears/face, and renders physical caliber in preview',
  { timeout: 20000 },
  () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const scalpOnlyFilter = createGroomExportFilter('scalpOnly');

  const cfgNoUnderlayer = createDefaultPipelineConfig();
  cfgNoUnderlayer.trace.strandCount = 1100;
  cfgNoUnderlayer.trace.segments = 16;
  cfgNoUnderlayer.trace.scalpUnderlayerRatio = 0;

  const cfgWithUnderlayer = createDefaultPipelineConfig();
  cfgWithUnderlayer.trace.strandCount = 1100;
  cfgWithUnderlayer.trace.segments = 16;
  cfgWithUnderlayer.trace.scalpUnderlayerRatio = 0.52;

  const pipeBase = new Mesh2HairPipeline();
  pipeBase.setSource(bust.group, 'tripo_base');
  const outBase = pipeBase.run(cfgNoUnderlayer);

  const pipeCovered = new Mesh2HairPipeline();
  pipeCovered.setSource(bust.group, 'tripo_covered');
  const outCovered = pipeCovered.run(cfgWithUnderlayer);

  try {

    const baseScalpIndices: number[] = [];
    for (let s = 0; s < outBase.strands.strandCount; s++) {
      if ((outBase.strands.strandGroupIds[s] ?? 0) === 0) {
        baseScalpIndices.push(s);
      }
    }

    const coveredScalpIndices: number[] = [];
    for (let s = 0; s < outCovered.strands.strandCount; s++) {
      if ((outCovered.strands.strandGroupIds[s] ?? 0) === 0) {
        coveredScalpIndices.push(s);
      }
    }

    ok(
      coveredScalpIndices.length > baseScalpIndices.length + 280,
      `expected additive short scalp coverage layer, got ${coveredScalpIndices.length} vs ${baseScalpIndices.length}`
    );

    // 1. Long locks retain 100% of their exact silhouette & PRNG trajectory when short coverage layer is enabled
    const P = outBase.strands.pointsPerStrand;
    for (let i = 0; i < baseScalpIndices.length; i++) {
      const s0 = baseScalpIndices[i];
      const s1 = coveredScalpIndices[i];
      for (let k = 0; k < P * 3; k++) {
        equal(
          outCovered.strands.positions[s1 * P * 3 + k],
          outBase.strands.positions[s0 * P * 3 + k],
          `primary long lock ${i} silhouette changed when enabling short coverage layer`
        );
      }
    }

    // 2. Physical metrics verify distinct long locks (>= 2 cm) + short coverage layer (< 2 cm, ~4–10 mm median, ~0.04–0.14 mm root Ø)
    const baseMetrics = pipeBase.getPhysicalExportMetrics(
      cfgNoUnderlayer.geometry,
      scalpOnlyFilter
    );
    const metrics = pipeCovered.getPhysicalExportMetrics(
      cfgWithUnderlayer.geometry,
      scalpOnlyFilter
    );
    ok(baseMetrics !== null && metrics !== null, 'expected physical export metrics');
    ok(
      metrics!.longStrandCount > 700,
      `expected primary long locks >= 2 cm, got ${metrics!.longStrandCount}`
    );
    equal(
      metrics!.longStrandCount,
      baseMetrics!.longStrandCount,
      'short scalp coverage layer (< 2 cm) must leave >= 2 cm long lock count 100% unchanged'
    );
    ok(
      metrics!.shortCoverageCount >= baseMetrics!.shortCoverageCount + 280,
      `expected dense additive short coverage layer < 2 cm, got ${metrics!.shortCoverageCount} vs ${baseMetrics!.shortCoverageCount}`
    );
    ok(
      metrics!.shortMedianLengthMm >= 3.5 && metrics!.shortMedianLengthMm <= 11.5,
      `expected short coverage median length ~6.5 mm (3.5..11.5 mm), got ${metrics!.shortMedianLengthMm} mm`
    );
    ok(
      metrics!.minRootDiameterMm >= 0.038 && metrics!.maxRootDiameterMm <= 0.25,
      `expected physical root diameters in mm (not 12.5x ribbons), got ${metrics!.minRootDiameterMm}–${metrics!.maxRootDiameterMm} mm`
    );
    ok(
      metrics!.minRootDiameterMm < metrics!.maxRootDiameterMm,
      'short coverage fibers should have finer physical root diameter than primary long locks'
    );

    // 3. Forehead, ears, and lower facial zones must receive ZERO short scalp coverage roots
    const sem = outCovered.volume.semantics;
    const addedCoverageIndices = coveredScalpIndices.slice(
      baseScalpIndices.length
    );
    for (const s of addedCoverageIndices) {
      const rBase = s * P * 3;
      const rx = outCovered.strands.positions[rBase];
      const ry = outCovered.strands.positions[rBase + 1];
      const rz = outCovered.strands.positions[rBase + 2];

      // Must never land on anterior chin / mouth / lower cheek facial zones, or below occipital nape floor
      if (rz > sem.craniumCenter[2] + sem.craniumRadii[2] * 0.1) {
        ok(
          ry > sem.mouthCleftY + sem.faceUnit * 0.35,
          `short coverage root (${rx.toFixed(3)}, ${ry.toFixed(3)}, ${rz.toFixed(3)}) leaked onto anterior face`
        );
      } else {
        ok(
          ry >= sem.chinY - sem.faceUnit * 0.15,
          `short coverage root (${rx.toFixed(3)}, ${ry.toFixed(3)}, ${rz.toFixed(3)}) leaked below occipital nape`
        );
      }

      // Must never land on exposed anterior forehead skin well below hairline
      const isCentralForehead =
        Math.abs(rx - sem.noseTip[0]) < sem.craniumRadii[0] * 0.62 &&
        rz > sem.craniumCenter[2] + sem.craniumRadii[2] * 0.55;
      if (isCentralForehead) {
        ok(
          ry >= sem.foreheadHairlineY - sem.faceUnit * 0.08,
          `short coverage root (${rx.toFixed(3)}, ${ry.toFixed(3)}, ${rz.toFixed(3)}) leaked onto forehead below hairline (${sem.foreheadHairlineY.toFixed(3)})`
        );
      }

      // Must never land inside left/right ear exclusion core
      const earDx =
        (Math.abs(rx - sem.craniumCenter[0]) - sem.earCenter[0]) /
        Math.max(0.02, sem.earRadii[0]);
      const earDy =
        (ry - sem.earCenter[1]) / Math.max(0.02, sem.earRadii[1]);
      const earDz =
        (rz - sem.earCenter[2]) / Math.max(0.02, sem.earRadii[2]);
      const earEllipsoidSq = earDx * earDx + earDy * earDy + earDz * earDz;
      ok(
        earEllipsoidSq >= 0.68,
        `short coverage root (${rx.toFixed(3)}, ${ry.toFixed(3)}, ${rz.toFixed(3)}) leaked onto ear`
      );
    }

    // 4. Both Result geometry and Physical Export Preview geometry include both layers,
    //    and Physical Export Preview uses true physical fiber caliber (no 12.5x inflation)
    const previewGeos = pipeCovered.buildPhysicalExportPreviewGeometries(
      cfgWithUnderlayer.geometry,
      scalpOnlyFilter
    );
    ok(previewGeos !== null, 'expected physical export preview geometries');
    const physPos = previewGeos!.hairGeometry.getAttribute(
      'position'
    ) as THREE.BufferAttribute;
    equal(
      physPos.count,
      coveredScalpIndices.length * P * 3,
      'Physical Export Preview must render 3-vertex prism rings for 100% of visible long + short curves'
    );

    // Measure cross-section edge length between prism vertices 0 and 1 at root of curve 0
    const e01 = Math.hypot(
      physPos.getX(1) - physPos.getX(0),
      physPos.getY(1) - physPos.getY(0),
      physPos.getZ(1) - physPos.getZ(0)
    );
    // In normalized ~1.8m portrait space, 0.10 mm is ~0.00057 normalized units (12.5x ribbon would be > 0.007)
    ok(
      e01 > 0 && e01 < 0.003,
      `Physical Export Preview cross-section must be true physical fiber caliber, got ${e01}`
    );
    previewGeos!.hairGeometry.dispose();
    previewGeos!.guidesGeometry.dispose();
  } finally {
    outBase.hairGeometry.dispose();
    outBase.mannequinGeometry.dispose();
    outCovered.hairGeometry.dispose();
    outCovered.mannequinGeometry.dispose();
    bust.dispose();
  }
  }
);

test(
  'Lightweight MetaHuman Target .GLB fitting keeps untouched native coordinates, snaps scalp roots + FLOAT2 UVs within mask/distance, preserves lock curls, and matches preview to both exports',
  { timeout: 20000 },
  () => {
  const bust = buildChromaKeyedHeadHairBeardBust();
  const cfg = createDefaultPipelineConfig();
  cfg.trace.strandCount = 1200;
  cfg.trace.segments = 16;
  const pipeline = new Mesh2HairPipeline();

    // Build a realistic off-origin neutral MegaCop-proportioned head in native meters:
    // - Deliberately wider at lateral temples, steeper/higher forehead trichion, protruding brow ridge, nose (+Z),
    //   protruding left/right ear pinnae, jaw/neck taper, and off-origin offset (X=+0.065m, Y=1.635m, Z=-0.045m).
    // Reproduces the exact growth-region registration challenge (avoiding bare temples, forehead overhang, and >2mm leaks).
    const targetOffset = new THREE.Vector3(0.065, 1.635, -0.045);
    const targetGroup = new THREE.Group();
    const craniumGeo = new THREE.SphereGeometry(1, 48, 36);
    const uvAttr = craniumGeo.getAttribute('uv') as THREE.BufferAttribute;
    for (let i = 0; i < uvAttr.count; i++) {
      const u = 0.22 + uvAttr.getX(i) * 0.56;
      const v = 0.31 + uvAttr.getY(i) * 0.58;
      uvAttr.setXY(i, u, v);
    }

    const posAttr = craniumGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < posAttr.count; i++) {
      const ux = posAttr.getX(i);
      const uy = posAttr.getY(i);
      const uz = posAttr.getZ(i);
      let x = ux * 0.083; // slightly wider parietal/temple cranium
      let y = uy * 0.106;
      let z = uz * 0.101;

      // Prominent brow ridge
      if (uz > 0.35 && uy > -0.15 && uy < 0.56) {
        z +=
          0.005 *
          Math.exp(-Math.pow((uy - 0.04) / 0.18, 2)) *
          (1 - 0.5 * ux * ux);
      }
      // Nose bridge & tip at anterior mid-face (+Z)
      if (uz > 0.65 && Math.abs(ux) < 0.24 && uy > -0.5 && uy < 0.04) {
        z +=
          0.026 *
          (1 - Math.abs(ux) / 0.24) *
          Math.exp(-Math.pow((uy + 0.22) / 0.22, 2));
      }
      // Protruding left/right ear pinnae
      if (
        Math.abs(ux) > 0.85 &&
        uy > -0.42 &&
        uy < 0.02 &&
        uz > -0.24 &&
        uz < 0.05
      ) {
        const ew =
          Math.exp(-Math.pow((uy + 0.2) / 0.16, 2)) *
          Math.exp(-Math.pow((uz + 0.09) / 0.11, 2));
        x += Math.sign(ux) * 0.014 * ew;
      }
      // Jaw & neck column below cranium
      if (uy < -0.56) {
        const t = Math.min(1, (-0.56 - uy) / 0.44);
        x *= 1 - 0.34 * t;
        z = z * (1 - 0.38 * t) - 0.012 * t;
        y -= 0.042 * t;
      }
      posAttr.setXYZ(i, x, y, z);
    }
    craniumGeo.computeVertexNormals();

    const targetMat = new THREE.MeshStandardMaterial({ color: 0xb0b5be });
    const targetMesh = new THREE.Mesh(craniumGeo, targetMat);
    targetMesh.position.copy(targetOffset);
    targetGroup.add(targetMesh);
    targetGroup.updateMatrixWorld(true);

    // Snapshot native world vertex positions (float64) BEFORE calling `setTargetHead`
    const beforeWorldVerts = new Float64Array(posAttr.count * 3);
    const tmpV = new THREE.Vector3();
    for (let i = 0; i < posAttr.count; i++) {
      tmpV.fromBufferAttribute(posAttr, i).applyMatrix4(targetMesh.matrixWorld);
      beforeWorldVerts[i * 3] = tmpV.x;
      beforeWorldVerts[i * 3 + 1] = tmpV.y;
      beforeWorldVerts[i * 3 + 2] = tmpV.z;
    }

    pipeline.setSource(bust.group, 'tripo_source');
    const out = pipeline.run(cfg);

    try {
      const scalpOnlyFilter = createGroomExportFilter('scalpOnly');

      const rawTargetSurface = pipeline.setTargetHead(
        targetGroup,
        'mh_target_head.glb'
      );
      ok(rawTargetSurface !== null, 'expected non-null TargetHeadSurface');
      const targetSurface = rawTargetSurface!;
      equal(targetSurface.unitLabel, 'm');
      equal(targetSurface.hasMeshUVs, true);
      ok(
        targetSurface.scalpTriangleCount > 0 &&
          targetSurface.scalpTriangleCount < targetSurface.triangleCount,
        'target scalp mask must select cranial scalp triangles while excluding forehead, face, ears, and neck'
      );

      // 1. Target .GLB must remain in its exact native coordinates (zero re-centering or normalization)
      targetGroup.updateMatrixWorld(true);
      equal(targetMesh.position.x, targetOffset.x);
      equal(targetMesh.position.y, targetOffset.y);
      equal(targetMesh.position.z, targetOffset.z);
      for (let i = 0; i < posAttr.count; i++) {
        tmpV
          .fromBufferAttribute(posAttr, i)
          .applyMatrix4(targetMesh.matrixWorld);
        equal(tmpV.x, beforeWorldVerts[i * 3]);
        equal(tmpV.y, beforeWorldVerts[i * 3 + 1]);
        equal(tmpV.z, beforeWorldVerts[i * 3 + 2]);
      }

      // 2. Build unified export/preview payload with Target .GLB active
      const payload = buildUnifiedGroomExportPayload(out.strands, {
        volume: out.volume,
        targetHead: targetSurface,
        allowedGroups: scalpOnlyFilter,
        baseStrandWidth: cfg.geometry.strandWidth,
        facialStrandWidth: cfg.geometry.facialStrandWidth,
        tipTaperPower: cfg.geometry.tipTaperPower,
      });

      ok(payload.fittedTarget !== null, 'expected fittedTarget result');
      // ZERO unprojected free-space rejects and ZERO partial snaps: 100% of active scalp roots project onto valid scalp UVs!
      equal(
        payload.metrics.fittedTargetRoots,
        payload.metrics.totalTargetScalpRoots,
        '100% of active exported scalp roots must project onto valid target scalp triangles (zero free-space rejects)'
      );
      ok(
        payload.metrics.targetResiduals !== null,
        'expected exposed full-head BVH targetResiduals on physical export metrics'
      );
      const res = payload.metrics.targetResiduals!;
      equal(res.evaluatedRootCount, payload.renderStrands.curveCount);
      equal(
        res.insideOver2MmCount,
        0,
        `expected 0 roots >2 mm inside skin, got ${res.insideOver2MmCount}`
      );
      equal(
        res.outsideOver2MmCount,
        0,
        `expected 0 roots >2 mm outside skin, got ${res.outsideOver2MmCount}`
      );
      equal(
        res.shortMissOver2MmCount,
        0,
        `expected 0 short coverage roots missing 2 mm, got ${res.shortMissOver2MmCount}/${res.shortRootCount}`
      );
      ok(
        res.p95AbsMm < 0.05 && res.maxAbsMm < 0.2,
        `expected sub-millimeter p95/max root-to-skin residuals, got p95=${res.p95AbsMm} mm, max=${res.maxAbsMm} mm`
      );

      // 3. Emit ACTUAL Direct .ABC bytes + JSON + Blender Python script, and test the emitted .ABC directly!
      const abcBytes = serializeStrandCloudToAlembicBytes(out.strands, {
        coordinateSpace: 'ue5MetaHumanCentimeters',
        volume: out.volume,
        targetHead: targetSurface,
        allowedGroups: scalpOnlyFilter,
        baseStrandWidth: cfg.geometry.strandWidth,
        facialStrandWidth: cfg.geometry.facialStrandWidth,
        tipTaperPower: cfg.geometry.tipTaperPower,
      });
      const parsedAbc = inspectAlembicGroomArchive(abcBytes);
      const jsonDoc = pipeline.exportCurvesJSON(
        100000,
        'ue5MetaHumanCentimeters',
        cfg.geometry.strandWidth,
        scalpOnlyFilter,
        null,
        cfg.geometry.facialStrandWidth,
        cfg.geometry.tipTaperPower
      );
      ok(
        jsonDoc.exportTransform.targetResiduals !== undefined,
        'Serialized JSON exportTransform must expose targetResiduals'
      );
      equal(jsonDoc.exportTransform.targetResiduals!.insideOver2MmCount, 0);
      equal(jsonDoc.exportTransform.targetResiduals!.outsideOver2MmCount, 0);

      const abcRender = parsedAbc.objects.RenderStrands;
      const nGuides = parsedAbc.objects.Guides.nVertices.length;
      const P = payload.renderStrands.pointsPerStrand;

      // Build an INDEPENDENT brute-force full-head triangle list directly from `craniumGeo` + `targetMesh.matrixWorld`
      // (completely independent of `targetFitting.ts`) to audit every root in the ACTUAL emitted `.ABC` archive!
      const rawIdx = craniumGeo.getIndex()!;
      const triCount = Math.floor(rawIdx.count / 3);
      const indepTris = new Float64Array(triCount * 9);
      for (let t = 0; t < triCount; t++) {
        for (let k = 0; k < 3; k++) {
          const vi = rawIdx.getX(t * 3 + k);
          indepTris[t * 9 + k * 3] = beforeWorldVerts[vi * 3];
          indepTris[t * 9 + k * 3 + 1] = beforeWorldVerts[vi * 3 + 1];
          indepTris[t * 9 + k * 3 + 2] = beforeWorldVerts[vi * 3 + 2];
        }
      }
      const indepClosestDistMm = (px: number, py: number, pz: number): number => {
        let bestD2 = Infinity;
        for (let t = 0; t < triCount; t++) {
          const b = t * 9;
          const ax = indepTris[b];
          const ay = indepTris[b + 1];
          const az = indepTris[b + 2];
          const bx = indepTris[b + 3];
          const by = indepTris[b + 4];
          const bz = indepTris[b + 5];
          const cx = indepTris[b + 6];
          const cy = indepTris[b + 7];
          const cz = indepTris[b + 8];

          const abx = bx - ax;
          const aby = by - ay;
          const abz = bz - az;
          const acx = cx - ax;
          const acy = cy - ay;
          const acz = cz - az;
          const apx = px - ax;
          const apy = py - ay;
          const apz = pz - az;
          const d1 = abx * apx + aby * apy + abz * apz;
          const d2 = acx * apx + acy * apy + acz * apz;
          let qx: number;
          let qy: number;
          let qz: number;
          if (d1 <= 0 && d2 <= 0) {
            qx = ax;
            qy = ay;
            qz = az;
          } else {
            const bpx = px - bx;
            const bpy = py - by;
            const bpz = pz - bz;
            const d3 = abx * bpx + aby * bpy + abz * bpz;
            const d4 = acx * bpx + acy * bpy + acz * bpz;
            if (d3 >= 0 && d4 <= d3) {
              qx = bx;
              qy = by;
              qz = bz;
            } else {
              const vc = d1 * d4 - d3 * d2;
              if (vc <= 0 && d1 >= 0 && d3 <= 0) {
                const v = d1 / (d1 - d3);
                qx = ax + v * abx;
                qy = ay + v * aby;
                qz = az + v * abz;
              } else {
                const cpx = px - cx;
                const cpy = py - cy;
                const cpz = pz - cz;
                const d5 = abx * cpx + aby * cpy + abz * cpz;
                const d6 = acx * cpx + acy * cpy + acz * cpz;
                if (d6 >= 0 && d5 <= d6) {
                  qx = cx;
                  qy = cy;
                  qz = cz;
                } else {
                  const vb = d5 * d2 - d1 * d6;
                  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
                    const w = d2 / (d2 - d6);
                    qx = ax + w * acx;
                    qy = ay + w * acy;
                    qz = az + w * acz;
                  } else {
                    const va = d3 * d6 - d5 * d4;
                    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
                      const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
                      qx = bx + w * (cx - bx);
                      qy = by + w * (cy - by);
                      qz = bz + w * (cz - bz);
                    } else {
                      const denom = 1 / (va + vb + vc);
                      const v = vb * denom;
                      const w = vc * denom;
                      qx = ax + abx * v + acx * w;
                      qy = ay + aby * v + acy * w;
                      qz = az + abz * v + acz * w;
                    }
                  }
                }
              }
            }
          }
          const d2Cur =
            (px - qx) * (px - qx) +
            (py - qy) * (py - qy) +
            (pz - qz) * (pz - qz);
          if (d2Cur < bestD2) bestD2 = d2Cur;
        }
        return Math.sqrt(bestD2) * 1000; // meters -> mm
      };

      let sumRootX = 0;
      let sumRootZ = 0;
      let foreheadLeakCount = 0;
      let earLeakCount = 0;
      let leftTempleRootCount = 0;
      let rightTempleRootCount = 0;
      let maxIndepAbcRootMm = 0;
      let maxPreviewToAbcDiffCm = 0;
      let maxBundleToAbcDiffCm = 0;

      const [tcx, tcy, tcz] = targetSurface.cranCenter;
      const [trx, tryR, trz] = targetSurface.cranRadii;

      for (let c = 0; c < abcRender.nVertices.length; c++) {
        const s = payload.renderStrands.sourceStrandIndices[c];
        const root3 = c * P * 3;
        // Convert actual emitted `.ABC` UE 5.8 Interchange GLB Z-Up cm root `(x, z, y)` -> native glTF Y-Up meters `(x, y, z)`
        const abcGx = abcRender.positions[root3] * 0.01;
        const abcGz = abcRender.positions[root3 + 1] * 0.01;
        const abcGy = abcRender.positions[root3 + 2] * 0.01;

        sumRootX += abcGx;
        sumRootZ += abcGz;

        // Independent brute-force root-to-full-head distance on actual emitted .ABC coordinates
        const indepMm = indepClosestDistMm(abcGx, abcGy, abcGz);
        if (indepMm > maxIndepAbcRootMm) maxIndepAbcRootMm = indepMm;
        ok(
          indepMm <= 2.0,
          `emitted .ABC root ${c} missed full-head skin by ${indepMm.toFixed(3)} mm (> 2 mm)`
        );

        const qx = (abcGx - tcx) / trx;
        const qy = (abcGy - tcy) / tryR;
        const qz = ((abcGz - tcz) * targetSurface.forwardSignZ) / trz;

        // Central & mid forehead below trichion (`|qx| < 0.66, qz > 0.50, qy < 0.58`) must have ZERO roots
        if (Math.abs(qx) < 0.66 && qz > 0.5 && qy < 0.58) {
          foreheadLeakCount++;
        }
        // Left & right temples (`|qx| > 0.72, qz in [0.06, 0.58], qy in [-0.06, 0.54]`) must both receive coverage
        if (qx > 0.72 && qz > 0.06 && qz < 0.58 && qy > -0.06 && qy < 0.54) {
          leftTempleRootCount++;
        }
        if (qx < -0.72 && qz > 0.06 && qz < 0.58 && qy > -0.06 && qy < 0.54) {
          rightTempleRootCount++;
        }
        // Ear pinna core must receive ZERO roots
        const earDist = Math.hypot(
          (Math.abs(qx) - 1.01) / 0.16,
          (qy + 0.22) / 0.25,
          (qz + 0.08) / 0.15
        );
        if (earDist < 0.92) {
          earLeakCount++;
        }

        // 100% of emitted .ABC `groom_root_uv` must come from target mesh UV map [0.22..0.78, 0.31..0.89]
        const u = abcRender.groomRootUv[c * 2];
        const v = abcRender.groomRootUv[c * 2 + 1];
        ok(
          u >= 0.219 && u <= 0.781 && v >= 0.309 && v <= 0.891,
          `emitted .ABC root UV (${u}, ${v}) must come from target mesh UV attribute [0.22..0.78, 0.31..0.89]`
        );

        // Lock arc-length preservation (`p = 1..P-1`)
        let srcArcLen = 0;
        let fitArcLenM = 0;
        for (let p = 1; p < P; p++) {
          const si0 = (s * P + p - 1) * 3;
          const si1 = (s * P + p) * 3;
          srcArcLen += Math.hypot(
            out.strands.positions[si1] - out.strands.positions[si0],
            out.strands.positions[si1 + 1] - out.strands.positions[si0 + 1],
            out.strands.positions[si1 + 2] - out.strands.positions[si0 + 2]
          );

          const fi0 = (c * P + p - 1) * 3;
          const fi1 = (c * P + p) * 3;
          fitArcLenM +=
            Math.hypot(
              abcRender.positions[fi1] - abcRender.positions[fi0],
              abcRender.positions[fi1 + 1] - abcRender.positions[fi0 + 1],
              abcRender.positions[fi1 + 2] - abcRender.positions[fi0 + 2]
            ) * 0.01;
        }
        const expectedArcLenM =
          srcArcLen * payload.fittedTarget!.lengthScaleToCm * 0.01;
        ok(
          Math.abs(fitArcLenM - expectedArcLenM) <=
            Math.max(0.0005, expectedArcLenM * 0.03),
          `curve ${c} lock length distorted during target fit: got ${fitArcLenM} m vs expected ${expectedArcLenM} m`
        );

        const jsonEntry = jsonDoc.strands[nGuides + c];
        equal(
          Math.abs(jsonEntry.groom_root_uv[0] - u) < 1e-6 &&
            Math.abs(jsonEntry.groom_root_uv[1] - v) < 1e-6,
          true
        );

        for (let p = 0; p < P; p++) {
          const i3 = (c * P + p) * 3;
          const gx = payload.renderStrands.previewPositions[i3];
          const gy = payload.renderStrands.previewPositions[i3 + 1];
          const gz = payload.renderStrands.previewPositions[i3 + 2];

          maxPreviewToAbcDiffCm = Math.max(
            maxPreviewToAbcDiffCm,
            Math.abs(abcRender.positions[i3] - gx * 100),
            Math.abs(abcRender.positions[i3 + 1] - gz * 100),
            Math.abs(abcRender.positions[i3 + 2] - gy * 100)
          );

          const sim = simulateBlenderScriptPointExport(
            jsonEntry.points[p * 3],
            jsonEntry.points[p * 3 + 1],
            jsonEntry.points[p * 3 + 2],
            jsonDoc.coordinateSpace,
            jsonDoc.unitScaleToMeters
          );
          maxBundleToAbcDiffCm = Math.max(
            maxBundleToAbcDiffCm,
            Math.abs(sim.exportedAlembicCm[0] - abcRender.positions[i3]),
            Math.abs(sim.exportedAlembicCm[1] - abcRender.positions[i3 + 1]),
            Math.abs(sim.exportedAlembicCm[2] - abcRender.positions[i3 + 2])
          );
        }
      }

      equal(
        foreheadLeakCount,
        0,
        `expected 0 roots over central/mid forehead in emitted .ABC, got ${foreheadLeakCount}`
      );
      equal(
        earLeakCount,
        0,
        `expected 0 roots on ear pinnae in emitted .ABC, got ${earLeakCount}`
      );
      ok(
        leftTempleRootCount >= 25 && rightTempleRootCount >= 25,
        `expected populated left and right temples (no bare temple), got left=${leftTempleRootCount}, right=${rightTempleRootCount}`
      );
      ok(
        maxIndepAbcRootMm < 0.25,
        `expected all emitted .ABC roots within <0.25 mm of independent full-head triangles, got max=${maxIndepAbcRootMm} mm`
      );

      const meanRootX = sumRootX / abcRender.nVertices.length;
      const meanRootZ = sumRootZ / abcRender.nVertices.length;
      ok(
        Math.abs(meanRootX - targetOffset.x) < 0.03 &&
          Math.abs(meanRootZ - targetOffset.z) < 0.045,
        `fitted hair must sit at untouched off-origin Target .GLB coordinates (${targetOffset.x}, ${targetOffset.z}), got (${meanRootX}, ${meanRootZ})`
      );

      ok(
        maxPreviewToAbcDiffCm < 1e-4,
        `Target Preview vs Direct .ABC coordinate mismatch: ${maxPreviewToAbcDiffCm} cm`
      );
      ok(
        maxBundleToAbcDiffCm < 1e-6,
        `Target Blender Bundle vs Direct .ABC coordinate mismatch: ${maxBundleToAbcDiffCm} cm`
      );
    } finally {
      out.hairGeometry.dispose();
      out.mannequinGeometry.dispose();
      craniumGeo.dispose();
      targetMat.dispose();
      bust.dispose();
    }
  }
);

test(
  'Blender Bundle Python script executes cleanly in python3: emits cm standard ABC widths (matching Direct .ABC 1:1), restores meter radius/positions afterward, and writes UE 5.8 point float3 RGB groom_color',
  { timeout: 15000 },
  () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 420;
    cfg.trace.segments = 12;
    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'bundle_verify');
    const out = pipeline.run(cfg);

    // Stamp the exact user-reproduced non-symmetric linear RGB on the very first strand root
    // so any (R, B, -G) swizzle or 6-decimal truncation is caught immediately.
    const REPRO_R = Math.fround(0.01700056);
    const REPRO_G = Math.fround(0.00953935);
    const REPRO_B = Math.fround(0.00413475);
    for (let s = 0; s < out.strands.strandCount; s++) {
      if ((out.strands.strandGroupIds[s] ?? 0) === 0) {
        const b = s * out.strands.pointsPerStrand * 3;
        out.strands.colors[b] = REPRO_R;
        out.strands.colors[b + 1] = REPRO_G;
        out.strands.colors[b + 2] = REPRO_B;
      }
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'm2h-bundle-test-'));
    try {
      const filter = createGroomExportFilter('scalpOnly');
      const jsonFilename = 'bundle_verify-groom-curves.json';
      const abcFilename = 'bundle_verify-metahuman-groom.abc';

      const abcBytes = serializeStrandCloudToAlembicBytes(out.strands, {
        coordinateSpace: 'ue5MetaHumanCentimeters',
        volume: out.volume,
        allowedGroups: filter,
        baseStrandWidth: cfg.geometry.strandWidth,
        facialStrandWidth: cfg.geometry.facialStrandWidth,
        tipTaperPower: cfg.geometry.tipTaperPower,
      });
      const directAbc = inspectAlembicGroomArchive(abcBytes);
      const directGuides = directAbc.objects.Guides;
      const directRender = directAbc.objects.RenderStrands;

      equal(directRender.groomColor[0], REPRO_R);
      equal(directRender.groomColor[1], REPRO_G);
      equal(directRender.groomColor[2], REPRO_B);

      const jsonDoc = pipeline.exportCurvesJSON(
        100000,
        'ue5MetaHumanCentimeters',
        cfg.geometry.strandWidth,
        filter,
        null,
        cfg.geometry.facialStrandWidth,
        cfg.geometry.tipTaperPower
      );
      const pyScript = pipeline.exportBlenderMetaHumanScript(
        jsonFilename,
        abcFilename,
        'en',
        filter
      );

      fs.writeFileSync(
        path.join(tmpDir, jsonFilename),
        JSON.stringify(jsonDoc)
      );
      const scriptPath = path.join(tmpDir, 'import_bundle_verify.py');
      fs.writeFileSync(scriptPath, pyScript);

      // Harness executes the real generated `import_bundle_verify.py` inside python3 with a faithful `bpy` mock
      // replicating Blender 4.x `bpy.data.hair_curves` + C++ `AbcCurveWriter` (`copy_yup_from_zup` on BOTH P AND FLOAT_VECTOR attributes,
      // plus `widths = 2.0 * radius`).
      const harnessPath = path.join(tmpDir, 'run_harness.py');
      const reportPath = path.join(tmpDir, 'abc_capture.json');
      fs.writeFileSync(
        harnessPath,
        `import sys, types, json, runpy

bpy = types.ModuleType("bpy")

class AttrData:
    def __init__(self):
        self.prop_name = None
        self.values = []
    def foreach_set(self, prop, seq):
        self.prop_name = prop
        self.values = [float(x) if isinstance(x, float) else x for x in seq]

class Attr:
    def __init__(self, name, typ, domain):
        self.name = name
        self.type = typ
        self.domain = domain
        self.data = AttrData()

class AttrGroup(dict):
    def new(self, name, type, domain):
        a = Attr(name, type, domain)
        self[name] = a
        return a

class PointsCollection:
    def __init__(self):
        self.position = []
        self.radius = []
    def foreach_set(self, prop, seq):
        setattr(self, prop, [float(x) for x in seq])

class HairCurvesData:
    def __init__(self, name):
        self.name = name
        self.curve_lengths = []
        self.points = PointsCollection()
        self.attributes = AttrGroup()
        self.surface = None
        self.surface_uv_map = ""
    def add_curves(self, lengths):
        self.curve_lengths = list(lengths)
    def update_tag(self):
        pass

class BlenderObj:
    def __init__(self, name, data, obj_type="CURVES"):
        self.name = name
        self.data = data
        self.type = obj_type
        self.selected = False
    def select_set(self, val):
        self.selected = bool(val)

created_objects = []
abc_snapshot = {}

class HairCurvesFactory:
    def new(self, name):
        return HairCurvesData(name)

class ObjectsFactory:
    def new(self, name, data):
        o = BlenderObj(name, data)
        created_objects.append(o)
        return o

class CollectionObjects:
    def link(self, obj):
        pass

class ViewLayerObjects(list):
    def __init__(self):
        super().__init__()
        self.active = None

view_layer_objs = ViewLayerObjects()

def alembic_export(**kwargs):
    obj = created_objects[0]
    pos = obj.data.points.position
    rad = obj.data.points.radius
    # Blender C++ AbcCurveWriter: copy_yup_from_zup(x, y, z) -> (x, z, -y) on P AND on FLOAT_VECTOR attributes!
    emitted_P = []
    for i in range(0, len(pos), 3):
        emitted_P.extend([pos[i], pos[i + 2], -pos[i + 1]])
    emitted_std_widths = [2.0 * r for r in rad]
    attrs = {}
    for k, a in obj.data.attributes.items():
        raw_vals = list(a.data.values)
        if a.type == "FLOAT_VECTOR":
            emitted_vals = []
            for i in range(0, len(raw_vals), 3):
                emitted_vals.extend([raw_vals[i], raw_vals[i + 2], -raw_vals[i + 1]])
        else:
            emitted_vals = raw_vals
        attrs[k] = {
            "type": a.type,
            "domain": a.domain,
            "prop": a.data.prop_name,
            "len": len(emitted_vals),
            "raw_during_write_head": raw_vals[:6],
            "values": emitted_vals,
        }
    abc_snapshot["kwargs"] = kwargs
    abc_snapshot["emitted_P"] = emitted_P
    abc_snapshot["emitted_std_widths"] = emitted_std_widths
    abc_snapshot["attrs"] = attrs

bpy.data = types.SimpleNamespace(
    texts=[types.SimpleNamespace(filepath=${JSON.stringify(scriptPath)})],
    filepath="",
    hair_curves=HairCurvesFactory(),
    objects=ObjectsFactory(),
)
bpy.path = types.SimpleNamespace(abspath=lambda p: p)
bpy.context = types.SimpleNamespace(
    active_object=None,
    mode="OBJECT",
    collection=types.SimpleNamespace(objects=CollectionObjects()),
    view_layer=types.SimpleNamespace(objects=view_layer_objs, update=lambda: None),
)
bpy.ops = types.SimpleNamespace(
    object=types.SimpleNamespace(mode_set=lambda mode="OBJECT": None),
    wm=types.SimpleNamespace(alembic_export=alembic_export),
)
sys.modules["bpy"] = bpy

runpy.run_path(${JSON.stringify(scriptPath)}, run_name="__main__")

obj = created_objects[0]
abc_snapshot["restored_position_head"] = obj.data.points.position[:12]
abc_snapshot["restored_min_z"] = min(obj.data.points.position[2::3])
abc_snapshot["restored_max_z"] = max(obj.data.points.position[2::3])
abc_snapshot["restored_radius"] = obj.data.points.radius
abc_snapshot["restored_groom_color"] = list(obj.data.attributes["groom_color"].data.values)

with open(${JSON.stringify(reportPath)}, "w", encoding="utf-8") as f:
    json.dump(abc_snapshot, f)
`
      );

      const res = spawnSync('python3', [harnessPath], { encoding: 'utf-8' });
      equal(
        res.status,
        0,
        `python3 execution of generated Blender script failed: ${res.stderr || res.stdout}`
      );

      const snap = JSON.parse(fs.readFileSync(reportPath, 'utf-8'));
      const totalPts =
        directGuides.groomWidth.length + directRender.groomWidth.length;
      const totalCurves =
        directGuides.nVertices.length + directRender.nVertices.length;

      // 1. Verify UE 5.8 `groom_color` is POINT FLOAT_VECTOR (3 floats per point RGB),
      //    encoded as (R, -B, G) ONLY while writing .ABC so Blender emits (R, G, B), then restored to (R, G, B) in Blender!
      equal(snap.attrs.groom_color.type, 'FLOAT_VECTOR');
      equal(snap.attrs.groom_color.domain, 'POINT');
      equal(snap.attrs.groom_color.prop, 'vector');
      equal(
        snap.attrs.groom_color.len,
        totalPts * 3,
        'Bundle groom_color must have exactly 3 RGB floats per point (never 4 RGBA)'
      );
      ok(
        Math.abs(snap.attrs.groom_color.raw_during_write_head[0] - REPRO_R) < 1e-7 &&
          Math.abs(snap.attrs.groom_color.raw_during_write_head[1] - -REPRO_B) < 1e-7 &&
          Math.abs(snap.attrs.groom_color.raw_during_write_head[2] - REPRO_G) < 1e-7,
        `During ABC write, Blender FLOAT_VECTOR must temporarily hold (R, -B, G), got ${JSON.stringify(snap.attrs.groom_color.raw_during_write_head.slice(0, 3))}`
      );

      // 2. Verify `groom_root_uv` is CURVE FLOAT2 (2 floats per curve)
      equal(snap.attrs.groom_root_uv.type, 'FLOAT2');
      equal(snap.attrs.groom_root_uv.domain, 'CURVE');
      equal(snap.attrs.groom_root_uv.len, totalCurves * 2);

      // 3. Verify emitted standard `.ABC` widths, P, emitted `groom_color` `(R, G, B)`, AND restored Blender `(R, G, B)` + meter radius!
      const nGuidePts = directGuides.width.length;
      let maxWidthDiffCm = 0;
      let maxRestoredRadiusDiffM = 0;
      let maxPosDiffCm = 0;
      let maxEmittedColorDiff = 0;
      let maxRestoredColorDiff = 0;

      for (let v = 0; v < totalPts; v++) {
        const expectedWidthCm =
          v < nGuidePts
            ? directGuides.width[v]
            : directRender.width[v - nGuidePts];
        const emittedStdWidthCm = snap.emitted_std_widths[v];
        const emittedGroomWidthCm = snap.attrs.groom_width.values[v];
        const restoredRadiusM = snap.restored_radius[v];

        maxWidthDiffCm = Math.max(
          maxWidthDiffCm,
          Math.abs(emittedStdWidthCm - expectedWidthCm),
          Math.abs(emittedGroomWidthCm - expectedWidthCm)
        );
        maxRestoredRadiusDiffM = Math.max(
          maxRestoredRadiusDiffM,
          Math.abs(restoredRadiusM - expectedWidthCm * 0.005)
        );

        for (let k = 0; k < 3; k++) {
          const expectedPosCm =
            v < nGuidePts
              ? directGuides.positions[v * 3 + k]
              : directRender.positions[(v - nGuidePts) * 3 + k];
          maxPosDiffCm = Math.max(
            maxPosDiffCm,
            Math.abs(snap.emitted_P[v * 3 + k] - expectedPosCm)
          );

          const expectedCol =
            v < nGuidePts
              ? directGuides.groomColor[v * 3 + k]
              : directRender.groomColor[(v - nGuidePts) * 3 + k];
          maxEmittedColorDiff = Math.max(
            maxEmittedColorDiff,
            Math.abs(snap.attrs.groom_color.values[v * 3 + k] - expectedCol)
          );
          maxRestoredColorDiff = Math.max(
            maxRestoredColorDiff,
            Math.abs(snap.restored_groom_color[v * 3 + k] - expectedCol)
          );
        }
      }

      ok(
        maxWidthDiffCm < 1e-6,
        `Blender Bundle standard ABC widths vs Direct .ABC width mismatch: ${maxWidthDiffCm} cm`
      );
      ok(
        maxRestoredRadiusDiffM < 1e-8,
        `Blender scene radius must be restored to meters after ABC write: maxDiff=${maxRestoredRadiusDiffM} m`
      );
      ok(
        maxPosDiffCm < 1e-4,
        `Blender Bundle emitted P vs Direct .ABC P mismatch: ${maxPosDiffCm} cm`
      );
      ok(
        maxEmittedColorDiff < 1e-7,
        `Blender Bundle emitted ABC float3 RGB groom_color vs Direct .ABC mismatch: ${maxEmittedColorDiff}`
      );
      ok(
        maxRestoredColorDiff < 1e-7,
        `Blender scene groom_color must be restored to clean (R, G, B) after ABC write: maxDiff=${maxRestoredColorDiff}`
      );
      ok(
        snap.restored_min_z > 1.25 && snap.restored_max_z < 2.05,
        `Blender Hair Curves object must be restored to upright meters (+Z), got [${snap.restored_min_z}, ${snap.restored_max_z}]`
      );
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
      out.hairGeometry.dispose();
      out.mannequinGeometry.dispose();
      bust.dispose();
    }
  }
);

test(
  'Explicit TargetImportFrame aligns asymmetric target head landmarks with 0 yaw and 0 >2mm engine-space misses in both UE 5.8 Interchange (x,z,y) and X-Forward (z,-x,y) while preserving GLB preview and generic export axes',
  { timeout: 20000 },
  async () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 600;
    cfg.trace.segments = 12;
    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'asym_frame_source');
    const out = pipeline.run(cfg);

    // Deliberately ASYMMETRIC off-origin target head in glTF meters:
    // - Distinct horizontal semi-axes (`rx = 0.073 m` vs `rz = 0.111 m`)
    // - Asymmetric nose deflected +X (+1.1 cm), asymmetric larger +X ear (+1.8 cm vs +0.7 cm),
    //   asymmetric +X parietal/temple bossing (+0.9 cm), and off-origin translation `(0.135, 1.605, -0.082)`.
    // Any 90-deg yaw mismatch between `(x, z, y)` and `(z, -x, y)` shifts the head center by >20 cm and misses skin!
    const targetGroup = new THREE.Group();
    const headGeo = new THREE.SphereGeometry(1, 40, 30);
    const posAttr = headGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < posAttr.count; i++) {
      const ux = posAttr.getX(i);
      const uy = posAttr.getY(i);
      const uz = posAttr.getZ(i);
      let x = ux * 0.073;
      let y = uy * 0.105;
      let z = uz * 0.111;

      // Asymmetric right-side parietal bossing (`ux > 0.25, uy > 0.05`)
      if (ux > 0.25 && uy > 0.05) {
        x += 0.009 * ux * Math.exp(-Math.pow((uy - 0.35) / 0.45, 2));
      }
      // Asymmetric nose deflected toward +X (`ux ~ +0.14`) on anterior face (`+Z`)
      if (uz > 0.62 && Math.abs(ux - 0.14) < 0.26 && uy > -0.48 && uy < 0.05) {
        z +=
          0.028 *
          (1 - Math.abs(ux - 0.14) / 0.26) *
          Math.exp(-Math.pow((uy + 0.2) / 0.22, 2));
      }
      // Asymmetric ears: prominent on +X (`+1.8 cm`), small on -X (`-0.7 cm`)
      if (Math.abs(ux) > 0.84 && uy > -0.42 && uy < 0.02 && uz > -0.25 && uz < 0.06) {
        const ew =
          Math.exp(-Math.pow((uy + 0.2) / 0.16, 2)) *
          Math.exp(-Math.pow((uz + 0.08) / 0.11, 2));
        x += (ux > 0 ? 0.018 : -0.007) * ew;
      }
      if (uy < -0.56) {
        const t = Math.min(1, (-0.56 - uy) / 0.44);
        x *= 1 - 0.34 * t;
        z = z * (1 - 0.38 * t) - 0.012 * t;
        y -= 0.04 * t;
      }
      posAttr.setXYZ(i, x, y, z);
    }
    headGeo.computeVertexNormals();

    const headMat = new THREE.MeshStandardMaterial({ color: 0xb0b5be });
    const headMesh = new THREE.Mesh(headGeo, headMat);
    headMesh.position.set(0.135, 1.605, -0.082);
    targetGroup.add(headMesh);
    targetGroup.updateMatrixWorld(true);

    const worldVertsM = new Float64Array(posAttr.count * 3);
    const tmpV = new THREE.Vector3();
    for (let i = 0; i < posAttr.count; i++) {
      tmpV.fromBufferAttribute(posAttr, i).applyMatrix4(headMesh.matrixWorld);
      worldVertsM[i * 3] = tmpV.x;
      worldVertsM[i * 3 + 1] = tmpV.y;
      worldVertsM[i * 3 + 2] = tmpV.z;
    }
    const rawIdx = headGeo.getIndex()!;
    const triCount = Math.floor(rawIdx.count / 3);

    const buildEngineTrisCm = (
      frame: 'ue5InterchangeXZY' | 'ue5XForwardZNegXY'
    ): Float64Array => {
      const tris = new Float64Array(triCount * 9);
      for (let t = 0; t < triCount; t++) {
        for (let k = 0; k < 3; k++) {
          const vi = rawIdx.getX(t * 3 + k);
          const gx = worldVertsM[vi * 3];
          const gy = worldVertsM[vi * 3 + 1];
          const gz = worldVertsM[vi * 3 + 2];
          if (frame === 'ue5InterchangeXZY') {
            tris[t * 9 + k * 3] = gx * 100;
            tris[t * 9 + k * 3 + 1] = gz * 100;
            tris[t * 9 + k * 3 + 2] = gy * 100;
          } else {
            tris[t * 9 + k * 3] = gz * 100;
            tris[t * 9 + k * 3 + 1] = -gx * 100;
            tris[t * 9 + k * 3 + 2] = gy * 100;
          }
        }
      }
      return tris;
    };

    const closestEngineDistMm = (
      trisCm: Float64Array,
      px: number,
      py: number,
      pz: number
    ): number => {
      let bestD2 = Infinity;
      for (let t = 0; t < triCount; t++) {
        const b = t * 9;
        const ax = trisCm[b];
        const ay = trisCm[b + 1];
        const az = trisCm[b + 2];
        const bx = trisCm[b + 3];
        const by = trisCm[b + 4];
        const bz = trisCm[b + 5];
        const cx = trisCm[b + 6];
        const cy = trisCm[b + 7];
        const cz = trisCm[b + 8];
        const abx = bx - ax;
        const aby = by - ay;
        const abz = bz - az;
        const acx = cx - ax;
        const acy = cy - ay;
        const acz = cz - az;
        const apx = px - ax;
        const apy = py - ay;
        const apz = pz - az;
        const d1 = abx * apx + aby * apy + abz * apz;
        const d2 = acx * apx + acy * apy + acz * apz;
        let qx: number;
        let qy: number;
        let qz: number;
        if (d1 <= 0 && d2 <= 0) {
          qx = ax;
          qy = ay;
          qz = az;
        } else {
          const bpx = px - bx;
          const bpy = py - by;
          const bpz = pz - bz;
          const d3 = abx * bpx + aby * bpy + abz * bpz;
          const d4 = acx * bpx + acy * bpy + acz * bpz;
          if (d3 >= 0 && d4 <= d3) {
            qx = bx;
            qy = by;
            qz = bz;
          } else {
            const vc = d1 * d4 - d3 * d2;
            if (vc <= 0 && d1 >= 0 && d3 <= 0) {
              const v = d1 / (d1 - d3);
              qx = ax + v * abx;
              qy = ay + v * aby;
              qz = az + v * abz;
            } else {
              const cpx = px - cx;
              const cpy = py - cy;
              const cpz = pz - cz;
              const d5 = abx * cpx + aby * cpy + abz * cpz;
              const d6 = acx * cpx + acy * cpy + acz * cpz;
              if (d6 >= 0 && d5 <= d6) {
                qx = cx;
                qy = cy;
                qz = cz;
              } else {
                const vb = d5 * d2 - d1 * d6;
                if (vb <= 0 && d2 >= 0 && d6 <= 0) {
                  const w = d2 / (d2 - d6);
                  qx = ax + w * acx;
                  qy = ay + w * acy;
                  qz = az + w * acz;
                } else {
                  const va = d3 * d6 - d5 * d4;
                  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
                    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
                    qx = bx + w * (cx - bx);
                    qy = by + w * (cy - by);
                    qz = bz + w * (cz - bz);
                  } else {
                    const denom = 1 / (va + vb + vc);
                    const v = vb * denom;
                    const w = vc * denom;
                    qx = ax + abx * v + acx * w;
                    qy = ay + aby * v + acy * w;
                    qz = az + abz * v + acz * w;
                  }
                }
              }
            }
          }
        }
        const d2Cur =
          (px - qx) * (px - qx) + (py - qy) * (py - qy) + (pz - qz) * (pz - qz);
        if (d2Cur < bestD2) bestD2 = d2Cur;
      }
      return Math.sqrt(bestD2) * 10; // cm -> mm
    };

    try {
      const filter = createGroomExportFilter('scalpOnly');

      // 1. Capture generic (non-target-fitted) export BEFORE setting Target Head
      const genericPayloadBefore = pipeline.buildUnifiedExportPayload(
        cfg.geometry,
        filter
      )!;

      // 2. Attach asymmetric Target Head -> default frame MUST be `ue5InterchangeXZY` `(x, z, y)`
      pipeline.setTargetHead(targetGroup, 'asym_megacop_head.glb');
      equal(pipeline.getTargetImportFrame(), 'ue5InterchangeXZY');

      const interchangeTrisCm = buildEngineTrisCm('ue5InterchangeXZY');
      const xForwardTrisCm = buildEngineTrisCm('ue5XForwardZNegXY');

      const payloadXZY = pipeline.buildUnifiedExportPayload(
        cfg.geometry,
        filter
      )!;
      const abcBytesXZY = new Uint8Array(
        await pipeline
          .exportGroomAlembic(
            'ue5MetaHumanCentimeters',
            cfg.geometry.strandWidth,
            cfg.geometry.tipTaperPower,
            filter
          )
          .arrayBuffer()
      );
      const parsedXZY = inspectAlembicGroomArchive(abcBytesXZY);
      const jsonXZY = pipeline.exportCurvesJSON(
        100000,
        'ue5MetaHumanCentimeters',
        cfg.geometry.strandWidth,
        filter
      );
      equal(jsonXZY.exportTransform.targetImportFrame, 'ue5InterchangeXZY');

      // Switch to `ue5XForwardZNegXY` `(z, -x, y)`
      pipeline.setTargetImportFrame('ue5XForwardZNegXY');
      const payloadZNegXY = pipeline.buildUnifiedExportPayload(
        cfg.geometry,
        filter
      )!;
      const abcBytesZNegXY = new Uint8Array(
        await pipeline
          .exportGroomAlembic(
            'ue5MetaHumanCentimeters',
            cfg.geometry.strandWidth,
            cfg.geometry.tipTaperPower,
            filter
          )
          .arrayBuffer()
      );
      const parsedZNegXY = inspectAlembicGroomArchive(abcBytesZNegXY);
      const jsonZNegXY = pipeline.exportCurvesJSON(
        100000,
        'ue5MetaHumanCentimeters',
        cfg.geometry.strandWidth,
        filter
      );
      equal(jsonZNegXY.exportTransform.targetImportFrame, 'ue5XForwardZNegXY');

      const P = payloadXZY.renderStrands.pointsPerStrand;
      const nCurves = payloadXZY.renderStrands.curveCount;
      const nGuides = payloadXZY.guides.curveCount;

      let missesXZYOnInterchange = 0;
      let missesZNegXYOnInterchange = 0;
      let missesZNegXYOnXForward = 0;
      let maxPreviewDiffBetweenFrames = 0;
      let maxBundleParityDiffCm = 0;

      for (let c = 0; c < nCurves; c++) {
        const r3 = c * P * 3;
        const ux = parsedXZY.objects.RenderStrands.positions[r3];
        const uy = parsedXZY.objects.RenderStrands.positions[r3 + 1];
        const uz = parsedXZY.objects.RenderStrands.positions[r3 + 2];

        const fx = parsedZNegXY.objects.RenderStrands.positions[r3];
        const fy = parsedZNegXY.objects.RenderStrands.positions[r3 + 1];
        const fz = parsedZNegXY.objects.RenderStrands.positions[r3 + 2];

        // Exact 90-deg yaw relationship between the two frames: `(fx, fy, fz) == (uy, -ux, uz)`
        ok(
          Math.abs(fx - uy) < 1e-4 &&
            Math.abs(fy - -ux) < 1e-4 &&
            Math.abs(fz - uz) < 1e-4,
          `expected exact 90-deg yaw relationship between XZY and Z,-X,Y frames`
        );

        if (closestEngineDistMm(interchangeTrisCm, ux, uy, uz) > 2.0) {
          missesXZYOnInterchange++;
        }
        if (closestEngineDistMm(interchangeTrisCm, fx, fy, fz) > 2.0) {
          missesZNegXYOnInterchange++;
        }
        if (closestEngineDistMm(xForwardTrisCm, fx, fy, fz) > 2.0) {
          missesZNegXYOnXForward++;
        }

        // Bundle parity in both frames
        const simXZY = simulateBlenderScriptPointExport(
          jsonXZY.strands[nGuides + c].points[0],
          jsonXZY.strands[nGuides + c].points[1],
          jsonXZY.strands[nGuides + c].points[2],
          jsonXZY.coordinateSpace,
          jsonXZY.unitScaleToMeters
        );
        const simZNegXY = simulateBlenderScriptPointExport(
          jsonZNegXY.strands[nGuides + c].points[0],
          jsonZNegXY.strands[nGuides + c].points[1],
          jsonZNegXY.strands[nGuides + c].points[2],
          jsonZNegXY.coordinateSpace,
          jsonZNegXY.unitScaleToMeters
        );
        maxBundleParityDiffCm = Math.max(
          maxBundleParityDiffCm,
          Math.abs(simXZY.exportedAlembicCm[0] - ux),
          Math.abs(simXZY.exportedAlembicCm[1] - uy),
          Math.abs(simXZY.exportedAlembicCm[2] - uz),
          Math.abs(simZNegXY.exportedAlembicCm[0] - fx),
          Math.abs(simZNegXY.exportedAlembicCm[1] - fy),
          Math.abs(simZNegXY.exportedAlembicCm[2] - fz)
        );

        for (let p = 0; p < P * 3; p++) {
          maxPreviewDiffBetweenFrames = Math.max(
            maxPreviewDiffBetweenFrames,
            Math.abs(
              payloadXZY.renderStrands.previewPositions[r3 + p] -
                payloadZNegXY.renderStrands.previewPositions[r3 + p]
            )
          );
        }
      }

      equal(
        missesXZYOnInterchange,
        0,
        `expected 0 >2mm misses on UE 5.8 Interchange GLB (x,z,y), got ${missesXZYOnInterchange}/${nCurves}`
      );
      equal(
        missesZNegXYOnXForward,
        0,
        `expected 0 >2mm misses on X-Forward rig (z,-x,y), got ${missesZNegXYOnXForward}/${nCurves}`
      );
      ok(
        missesZNegXYOnInterchange > nCurves * 0.7,
        `asymmetric target head must detect 90-deg yaw mismatch (>70% roots >2mm off skin), got ${missesZNegXYOnInterchange}/${nCurves}`
      );
      equal(
        maxPreviewDiffBetweenFrames,
        0,
        'Three.js GLB previewPositions must stay completely unchanged across targetImportFrame switches'
      );
      ok(
        maxBundleParityDiffCm < 1e-5,
        `Direct .ABC and Blender Bundle must match in both targetImportFrame modes, maxDiff=${maxBundleParityDiffCm} cm`
      );

      // 3. Clearing Target Head must preserve generic (non-target) UE5 export axes `(z, -x, y)` regardless of `targetImportFrame`
      pipeline.setTargetHead(null);
      pipeline.setTargetImportFrame('ue5InterchangeXZY');
      const genericPayloadAfter = pipeline.buildUnifiedExportPayload(
        cfg.geometry,
        filter
      )!;
      for (let i = 0; i < genericPayloadBefore.renderStrands.ue5PositionsCm.length; i++) {
        equal(
          genericPayloadAfter.renderStrands.ue5PositionsCm[i],
          genericPayloadBefore.renderStrands.ue5PositionsCm[i]
        );
      }
    } finally {
      out.hairGeometry.dispose();
      out.mannequinGeometry.dispose();
      headGeo.dispose();
      headMat.dispose();
      bust.dispose();
    }
  }
);

test(
  'V-Locks 4 mm regression: preserves >=0.08 mm physical median root diameter, explicit physical caliber parity across Preview/Direct/Bundle, 3D internal lock volume, and front/profile silhouettes at matching head landmarks',
  { timeout: 25000 },
  () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 2400;
    cfg.trace.segments = 16;
    // Exact repro setting: V-Locks at 4 mm stylized card width (`0.004`)
    cfg.geometry.geometryType = 'vLocks';
    cfg.geometry.strandWidth = 0.004;
    cfg.geometry.physicalFiberDiameterMm = 0.1;

    const pipeline = new Mesh2HairPipeline();
    const scalpOnly = createGroomExportFilter('scalpOnly');

    // Build neutral MegaCop-proportioned target head in native meters with landmarks (brow, nose, ears, temples)
    const targetOffset = new THREE.Vector3(0.03, 1.64, -0.02);
    const targetGroup = new THREE.Group();
    const headGeo = new THREE.SphereGeometry(1, 48, 36);
    const uvAttr = headGeo.getAttribute('uv') as THREE.BufferAttribute;
    for (let i = 0; i < uvAttr.count; i++) {
      uvAttr.setXY(
        i,
        0.2 + uvAttr.getX(i) * 0.6,
        0.28 + uvAttr.getY(i) * 0.62
      );
    }
    const posAttr = headGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < posAttr.count; i++) {
      const ux = posAttr.getX(i);
      const uy = posAttr.getY(i);
      const uz = posAttr.getZ(i);
      let x = ux * 0.082;
      let y = uy * 0.106;
      let z = uz * 0.101;

      if (uz > 0.65 && Math.abs(ux) < 0.24 && uy > -0.5 && uy < 0.04) {
        z +=
          0.025 *
          (1 - Math.abs(ux) / 0.24) *
          Math.exp(-Math.pow((uy + 0.22) / 0.22, 2));
      }
      if (
        Math.abs(ux) > 0.85 &&
        uy > -0.42 &&
        uy < 0.02 &&
        uz > -0.24 &&
        uz < 0.05
      ) {
        x +=
          Math.sign(ux) *
          0.015 *
          Math.exp(-Math.pow((uy + 0.2) / 0.18, 2)) *
          Math.exp(-Math.pow((uz + 0.09) / 0.11, 2));
      }
      if (uy < -0.25) {
        const neckT = Math.min(1, (-0.25 - uy) / 0.75);
        x *= 1 - 0.34 * neckT;
        z *= 1 - 0.3 * neckT;
      }
      posAttr.setXYZ(
        i,
        x + targetOffset.x,
        y + targetOffset.y,
        z + targetOffset.z
      );
    }
    headGeo.computeVertexNormals();
    const headMat = new THREE.MeshStandardMaterial({ color: 0xd0c6bc });
    targetGroup.add(new THREE.Mesh(headGeo, headMat));
    targetGroup.updateMatrixWorld(true);

    pipeline.setSource(bust.group, 'Tripo-raw-head-hair-beard-vlocks4mm');
    const targetSurface = pipeline.setTargetHead(
      targetGroup,
      'MegaCop-neutral-head.glb',
      'ue5InterchangeXZY'
    )!;
    const out = pipeline.run(cfg);

    const preview100 = pipeline.buildPhysicalExportPreviewGeometries(
      cfg.geometry,
      scalpOnly
    )!;
    const cfg140 = {
      ...cfg.geometry,
      physicalFiberDiameterMm: 0.14,
    };
    const preview140 = pipeline.buildPhysicalExportPreviewGeometries(
      cfg140,
      scalpOnly
    )!;

    try {
      const payload100 = preview100.payload;
      const metrics100 = payload100.metrics;
      const P = payload100.renderStrands.pointsPerStrand;
      const nRender = payload100.renderStrands.curveCount;
      const nGuides = payload100.guides.curveCount;

      // 1. Reproducible density & width regression at V-Locks 4 mm (`strandWidth = 0.004`):
      //    Median root diameter must NEVER collapse to the 0.04 mm floor!
      ok(
        metrics100.longStrandCount >= 1200 &&
          metrics100.shortCoverageCount >= 900,
        `expected dense dual-layer scalp coverage, got long=${metrics100.longStrandCount}, short=${metrics100.shortCoverageCount}`
      );
      ok(
        metrics100.medianRootDiameterMm >= 0.074 &&
          metrics100.medianRootDiameterMm <= 0.115,
        `at V-Locks 4 mm, emitted median root diameter must stay ~0.08-0.10 mm (not 0.04 mm), got ${metrics100.medianRootDiameterMm} mm`
      );
      ok(
        metrics100.minRootDiameterMm >= 0.062,
        `at V-Locks 4 mm, short underlayer root diameter must stay >=0.062 mm (not 0.04 mm), got ${metrics100.minRootDiameterMm} mm`
      );

      // Direct .ABC and Blender Bundle JSON must emit the exact same fitted strands and explicit physical widths
      const abcBytes100 = serializeStrandCloudToAlembicBytes(out.strands, {
        coordinateSpace: 'ue5MetaHumanCentimeters',
        volume: out.volume,
        targetHead: targetSurface,
        targetImportFrame: 'ue5InterchangeXZY',
        baseStrandWidth: cfg.geometry.strandWidth,
        facialStrandWidth: cfg.geometry.facialStrandWidth,
        physicalFiberDiameterMm: cfg.geometry.physicalFiberDiameterMm,
        tipTaperPower: cfg.geometry.tipTaperPower,
        allowedGroups: scalpOnly,
      });
      const abcInspected100 = inspectAlembicGroomArchive(abcBytes100);
      const abcRender100 = abcInspected100.objects.RenderStrands!;
      const json100 = pipeline.exportCurvesJSON(
        100000,
        'blenderZUpMeters',
        cfg.geometry.strandWidth,
        scalpOnly,
        null,
        cfg.geometry.facialStrandWidth,
        cfg.geometry.tipTaperPower ?? 0.68,
        'ue5InterchangeXZY',
        cfg.geometry.physicalFiberDiameterMm
      );

      equal(abcRender100.nVertices.length, nRender);
      equal(json100.strands.length, nGuides + nRender);

      // Compute median root diameter directly from emitted Direct .ABC `groom_width` (cm -> mm)
      const abcRootDiamsMm: number[] = [];
      for (let c = 0; c < nRender; c++) {
        const dAbcMm = abcRender100.groomWidth[c * P] * 10;
        const dStdMm = abcRender100.width[c * P] * 10;
        const dJsonMm = (json100.strands[nGuides + c].groom_width_cm ?? 0) * 10;
        abcRootDiamsMm.push(dAbcMm);
        ok(
          Math.abs(dAbcMm - dStdMm) < 1e-5 &&
            Math.abs(dAbcMm - dJsonMm) < 1e-5,
          `width mismatch on curve ${c}: groom_width=${dAbcMm} mm, widths=${dStdMm} mm, json=${dJsonMm} mm`
        );
      }
      abcRootDiamsMm.sort((a, b) => a - b);
      const abcMedianMm = abcRootDiamsMm[abcRootDiamsMm.length >>> 1];
      ok(
        abcMedianMm >= 0.074 &&
          Math.abs(abcMedianMm - metrics100.medianRootDiameterMm) < 0.002,
        `emitted Direct .ABC median root diameter must match metrics (${metrics100.medianRootDiameterMm} mm) and exceed 0.074 mm, got ${abcMedianMm} mm`
      );

      // Changing explicit `physicalFiberDiameterMm` (0.10 -> 0.14 mm = 1.40x) must scale Physical Preview,
      // Direct .ABC, and Blender Bundle 1:1 on the exact same fitted curve centerlines!
      const physPos100 = preview100.hairGeometry.getAttribute(
        'position'
      ) as THREE.BufferAttribute;
      const physPos140 = preview140.hairGeometry.getAttribute(
        'position'
      ) as THREE.BufferAttribute;
      const edge100 = Math.hypot(
        physPos100.getX(1) - physPos100.getX(0),
        physPos100.getY(1) - physPos100.getY(0),
        physPos100.getZ(1) - physPos100.getZ(0)
      );
      const edge140 = Math.hypot(
        physPos140.getX(1) - physPos140.getX(0),
        physPos140.getY(1) - physPos140.getY(0),
        physPos140.getZ(1) - physPos140.getZ(0)
      );
      ok(
        Math.abs(edge140 / edge100 - 1.4) < 1e-3,
        `Physical Preview prism width must scale 1.40x with explicit physicalFiberDiameterMm, got ${edge140 / edge100}`
      );
      for (let i = 0; i < payload100.renderStrands.ue5PositionsCm.length; i++) {
        equal(
          preview140.payload.renderStrands.ue5PositionsCm[i],
          payload100.renderStrands.ue5PositionsCm[i]
        );
      }

      // 2. 3D internal lock fiber stratification: physical fibers must be distributed across AND inside locks
      //    (both dermal-cushion fibers near skin and elevated outer lock-crest fibers > 6 mm above target skull surface)
      const [tcx, tcy, tcz] = targetSurface.cranCenter;
      const [trx, tryR, trz] = targetSurface.cranRadii;
      const crownHeightsAboveSkinMm: number[] = [];
      const templeLeftOuterMarginsMm: number[] = [];
      const templeRightOuterMarginsMm: number[] = [];

      const skinHit = {
        qx: 0,
        qy: 0,
        qz: 0,
        nx: 0,
        ny: 1,
        nz: 0,
        pnx: 0,
        pny: 1,
        pnz: 0,
        u: 0.5,
        v: 0.5,
        dist: 0,
        signedDist: 0,
        triIndex: -1,
      };

      for (let c = 0; c < nRender; c++) {
        const cBase = c * P * 3;
        const rx0 = payload100.renderStrands.previewPositions[cBase];
        const ry0 = payload100.renderStrands.previewPositions[cBase + 1];
        const rz0 = payload100.renderStrands.previewPositions[cBase + 2];
        const qx0 = (rx0 - tcx) / trx;
        const qy0 = (ry0 - tcy) / tryR;
        const qz0 = ((rz0 - tcz) * targetSurface.forwardSignZ) / trz;

        // Measure peak shaft height above the curved local target head surface (in meters -> mm)
        let maxSkinClearM = 0;
        for (let p = 1; p < P; p++) {
          const idx = cBase + p * 3;
          const vx = payload100.renderStrands.previewPositions[idx];
          const vy = payload100.renderStrands.previewPositions[idx + 1];
          const vz = payload100.renderStrands.previewPositions[idx + 2];
          if (
            targetSurface.queryNearestHeadPoint(vx, vy, vz, 0.08, skinHit) &&
            skinHit.signedDist > maxSkinClearM
          ) {
            maxSkinClearM = skinHit.signedDist;
          }
        }

        if (qy0 > 0.55) {
          crownHeightsAboveSkinMm.push(maxSkinClearM * 1000);
        }
        if (qx0 > 0.7 && qz0 > -0.15 && qz0 < 0.56 && qy0 > -0.06 && qy0 < 0.58) {
          templeLeftOuterMarginsMm.push(maxSkinClearM * 1000);
        }
        if (qx0 < -0.7 && qz0 > -0.15 && qz0 < 0.56 && qy0 > -0.06 && qy0 < 0.58) {
          templeRightOuterMarginsMm.push(maxSkinClearM * 1000);
        }
      }

      crownHeightsAboveSkinMm.sort((a, b) => a - b);
      const crownP15Mm =
        crownHeightsAboveSkinMm[
          Math.floor(crownHeightsAboveSkinMm.length * 0.15)
        ] ?? 0;
      const crownP90Mm =
        crownHeightsAboveSkinMm[
          Math.floor(crownHeightsAboveSkinMm.length * 0.9)
        ] ?? 0;
      ok(
        crownP90Mm - crownP15Mm >= 6.0 && crownP90Mm >= 8.0,
        `expected stratified 3D lock volume from inner scalp cushion to outer lock crest (p90-p15 >= 6.0 mm, p90 >= 8.0 mm), got p15=${crownP15Mm.toFixed(2)} mm, p90=${crownP90Mm.toFixed(2)} mm`
      );
      ok(
        templeLeftOuterMarginsMm.length >= 45 &&
          templeRightOuterMarginsMm.length >= 45,
        `expected dense physical fibers distributed across both left and right temples, got left=${templeLeftOuterMarginsMm.length}, right=${templeRightOuterMarginsMm.length}`
      );

      // 3. Front (X-Y) and Profile (Z-Y) silhouette comparison at matching head landmarks:
      //    Compare source visible Result hair geometry (normalized by source cranial radii) against
      //    fitted Physical Preview & emitted Direct .ABC (normalized by target cranial radii).
      const sem = out.volume.semantics;
      const resPos = out.hairGeometry.getAttribute(
        'position'
      ) as THREE.BufferAttribute;

      let srcFrontMaxLeft = 0;
      let srcFrontMaxRight = 0;
      let srcCrownMaxY = 0;
      let srcProfileMaxFwd = 0;
      let srcProfileMaxBack = 0;
      // Note: Result geometry includes all active strands; filter vertices belonging to cranial region above ear floor
      for (let i = 0; i < resPos.count; i++) {
        const vx = resPos.getX(i);
        const vy = resPos.getY(i);
        const vz = resPos.getZ(i);
        if (vy < sem.earCenter[1] - sem.earRadii[1] * 0.35) continue;
        // Exclude lower anterior facial mustache/beard region below brow
        if (vz > sem.craniumCenter[2] + sem.craniumRadii[2] * 0.45 && vy < sem.browY) {
          continue;
        }
        const nx = (vx - sem.craniumCenter[0]) / sem.craniumRadii[0];
        const ny = (vy - sem.craniumCenter[1]) / sem.craniumRadii[1];
        const nz = (vz - sem.craniumCenter[2]) / sem.craniumRadii[2];
        if (nx > srcFrontMaxLeft) srcFrontMaxLeft = nx;
        if (-nx > srcFrontMaxRight) srcFrontMaxRight = -nx;
        if (ny > srcCrownMaxY) srcCrownMaxY = ny;
        if (nz > srcProfileMaxFwd) srcProfileMaxFwd = nz;
        if (-nz > srcProfileMaxBack) srcProfileMaxBack = -nz;
      }

      let fitFrontMaxLeft = 0;
      let fitFrontMaxRight = 0;
      let fitCrownMaxY = 0;
      let fitProfileMaxFwd = 0;
      let fitProfileMaxBack = 0;
      for (let i = 0; i < physPos100.count; i++) {
        const vx = physPos100.getX(i);
        const vy = physPos100.getY(i);
        const vz = physPos100.getZ(i);
        const nx = (vx - tcx) / trx;
        const ny = (vy - tcy) / tryR;
        const nz = ((vz - tcz) * targetSurface.forwardSignZ) / trz;
        if (nx > fitFrontMaxLeft) fitFrontMaxLeft = nx;
        if (-nx > fitFrontMaxRight) fitFrontMaxRight = -nx;
        if (ny > fitCrownMaxY) fitCrownMaxY = ny;
        if (nz > fitProfileMaxFwd) fitProfileMaxFwd = nz;
        if (-nz > fitProfileMaxBack) fitProfileMaxBack = -nz;
      }

      // Emitted Direct .ABC silhouette in UE 5.8 Interchange `(x, z, y)` cm converted back to target landmark ratios
      let abcFrontMaxLeft = 0;
      let abcFrontMaxRight = 0;
      let abcCrownMaxY = 0;
      let abcProfileMaxFwd = 0;
      let abcProfileMaxBack = 0;
      for (let i = 0; i < abcRender100.positions.length; i += 3) {
        const gx = abcRender100.positions[i] * 0.01;
        const gz = abcRender100.positions[i + 1] * 0.01;
        const gy = abcRender100.positions[i + 2] * 0.01;
        const nx = (gx - tcx) / trx;
        const ny = (gy - tcy) / tryR;
        const nz = ((gz - tcz) * targetSurface.forwardSignZ) / trz;
        if (nx > abcFrontMaxLeft) abcFrontMaxLeft = nx;
        if (-nx > abcFrontMaxRight) abcFrontMaxRight = -nx;
        if (ny > abcCrownMaxY) abcCrownMaxY = ny;
        if (nz > abcProfileMaxFwd) abcProfileMaxFwd = nz;
        if (-nz > abcProfileMaxBack) abcProfileMaxBack = -nz;
      }

      // Front (X-Y) & Profile (Z-Y) silhouettes must extend cleanly outside bare target cranium (`> 1.05x`)
      // on crown, left/right temples, and occiput, remain bilaterally symmetric, and match between Preview and .ABC
      ok(
        fitFrontMaxLeft >= 1.06 &&
          fitFrontMaxRight >= 1.06 &&
          Math.abs(fitFrontMaxLeft - fitFrontMaxRight) < 0.08,
        `Front silhouette lateral temple envelope must exceed bare head (>1.06x) symmetrically, got L=${fitFrontMaxLeft.toFixed(3)}, R=${fitFrontMaxRight.toFixed(3)}`
      );
      ok(
        fitCrownMaxY >= 1.07 && fitProfileMaxBack >= 1.06,
        `Front/profile crown & occipital envelope must preserve visible lock volume above target skull, got crown=${fitCrownMaxY.toFixed(3)}, back=${fitProfileMaxBack.toFixed(3)}`
      );
      ok(
        Math.abs(fitCrownMaxY - srcCrownMaxY) < 0.24 &&
          Math.abs(fitFrontMaxLeft - srcFrontMaxLeft) < 0.24 &&
          Math.abs(fitProfileMaxBack - srcProfileMaxBack) < 0.26,
        `Fitted Physical Preview front/profile silhouette ratios must track Result envelope at matching head landmarks: fit=(L:${fitFrontMaxLeft.toFixed(2)}, Y:${fitCrownMaxY.toFixed(2)}, Back:${fitProfileMaxBack.toFixed(2)}) vs src=(L:${srcFrontMaxLeft.toFixed(2)}, Y:${srcCrownMaxY.toFixed(2)}, Back:${srcProfileMaxBack.toFixed(2)})`
      );
      ok(
        Math.abs(abcFrontMaxLeft - fitFrontMaxLeft) < 0.01 &&
          Math.abs(abcFrontMaxRight - fitFrontMaxRight) < 0.01 &&
          Math.abs(abcCrownMaxY - fitCrownMaxY) < 0.01 &&
          Math.abs(abcProfileMaxFwd - fitProfileMaxFwd) < 0.01 &&
          Math.abs(abcProfileMaxBack - fitProfileMaxBack) < 0.01,
        `Direct .ABC front/profile silhouette must match Physical Preview 1:1`
      );

      // Zero > 2 mm root-to-skin misses preserved
      equal(payload100.metrics.targetResiduals!.insideOver2MmCount, 0);
      equal(payload100.metrics.targetResiduals!.outsideOver2MmCount, 0);
    } finally {
      preview100.hairGeometry.dispose();
      preview100.guidesGeometry.dispose();
      preview140.hairGeometry.dispose();
      preview140.guidesGeometry.dispose();
      out.hairGeometry.dispose();
      out.mannequinGeometry.dispose();
      headGeo.dispose();
      headMat.dispose();
      bust.dispose();
    }
  }
);

test(
  'Single-file Blender .ZIP bundle packages matched JSON + Python with valid PKZIP CRC-32, explicit unfitted naming, and 1:1 Direct .ABC curve/width/RGB/axes parity',
  { timeout: 20000 },
  async () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 960;
    cfg.trace.segments = 16;

    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'Tripo-raw-head-hair-beard.glb');
    const out = pipeline.run(cfg);

    const headGeo = new THREE.SphereGeometry(1, 44, 32);
    const uvAttr = headGeo.getAttribute('uv') as THREE.BufferAttribute;
    for (let i = 0; i < uvAttr.count; i++) {
      uvAttr.setXY(i, 0.2 + uvAttr.getX(i) * 0.6, 0.25 + uvAttr.getY(i) * 0.6);
    }
    const posAttr = headGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < posAttr.count; i++) {
      const ux = posAttr.getX(i);
      const uy = posAttr.getY(i);
      const uz = posAttr.getZ(i);
      const x = ux * 0.082;
      const y = uy * 0.105;
      let z = uz * 0.1;
      if (uz > 0.65 && Math.abs(ux) < 0.24 && uy > -0.5 && uy < 0.04) {
        z += 0.025 * (1 - Math.abs(ux) / 0.24);
      }
      posAttr.setXYZ(i, x, y + 1.65, z);
    }
    headGeo.computeVertexNormals();
    const headMat = new THREE.MeshStandardMaterial({ color: 0xb0b5be });
    const headMesh = new THREE.Mesh(headGeo, headMat);
    const targetGroup = new THREE.Group();
    targetGroup.add(headMesh);
    targetGroup.updateMatrixWorld(true);

    try {
      const scalpOnlyFilter = createGroomExportFilter('scalpOnly');

      // 1. Unfitted export explicitly tags archive & relative JSON/PY filenames
      const unfittedZip = pipeline.exportBlenderMetaHumanZipBytes({
        locale: 'en',
        coordinateSpace: 'ue5MetaHumanCentimeters',
        baseStrandWidth: cfg.geometry.strandWidth,
        facialStrandWidth: cfg.geometry.facialStrandWidth,
        physicalFiberDiameterMm: cfg.geometry.physicalFiberDiameterMm,
        tipTaperPower: cfg.geometry.tipTaperPower,
        allowedGroups: scalpOnlyFilter,
        unfittedLabel: true,
      });

      ok(
        unfittedZip.filenames.zipFilename.endsWith('.zip') &&
          unfittedZip.filenames.zipFilename.includes('unfitted'),
        `expected explicit unfitted .zip filename, got ${unfittedZip.filenames.zipFilename}`
      );
      const unfittedEntries = inspectZipArchive(unfittedZip.zipBytes);
      equal(unfittedEntries.length, 2);
      equal(unfittedEntries[0].crcValid, true);
      equal(unfittedEntries[1].crcValid, true);
      equal(unfittedEntries[0].filename, unfittedZip.filenames.jsonFilename);
      equal(unfittedEntries[1].filename, unfittedZip.filenames.pyFilename);
      ok(
        unfittedZip.filenames.jsonFilename.includes('unfitted'),
        `expected explicit unfitted tag in JSON filename, got ${unfittedZip.filenames.jsonFilename}`
      );
      const unfittedPy = unfittedEntries[1].text();
      ok(
        unfittedPy.includes(
          `JSON_FILENAME = ${JSON.stringify(unfittedZip.filenames.jsonFilename)}`
        ),
        'Python script inside unfitted ZIP must reference exact sibling JSON_FILENAME'
      );

      // 2. Fitted export on target head GLB emits clean single ZIP matching Direct .ABC 1:1
      const targetSurface = pipeline.setTargetHead(
        targetGroup,
        'MegaCopTarget.glb'
      );
      ok(targetSurface !== null);
      pipeline.setTargetImportFrame('ue5InterchangeXZY');

      const fittedZip = pipeline.exportBlenderMetaHumanZipBytes({
        locale: 'en',
        coordinateSpace: 'ue5MetaHumanCentimeters',
        baseStrandWidth: cfg.geometry.strandWidth,
        facialStrandWidth: cfg.geometry.facialStrandWidth,
        physicalFiberDiameterMm: cfg.geometry.physicalFiberDiameterMm,
        tipTaperPower: cfg.geometry.tipTaperPower,
        allowedGroups: scalpOnlyFilter,
        unfittedLabel: false,
      });

      ok(
        fittedZip.filenames.zipFilename.endsWith('.zip') &&
          !fittedZip.filenames.zipFilename.includes('unfitted'),
        `expected fitted .zip filename without unfitted tag, got ${fittedZip.filenames.zipFilename}`
      );
      const fittedEntries = inspectZipArchive(fittedZip.zipBytes);
      equal(fittedEntries.length, 2);
      equal(fittedEntries[0].crcValid, true);
      equal(fittedEntries[1].crcValid, true);
      equal(fittedEntries[0].filename, fittedZip.filenames.jsonFilename);
      equal(fittedEntries[1].filename, fittedZip.filenames.pyFilename);

      const jsonText = fittedEntries[0].text();
      const pyText = fittedEntries[1].text();
      ok(
        pyText.includes(
          `JSON_FILENAME = ${JSON.stringify(fittedZip.filenames.jsonFilename)}`
        ),
        'Python script inside fitted ZIP must reference exact sibling JSON_FILENAME'
      );
      ok(
        pyText.includes('resolve_input_json_path()') &&
          /['"]FLOAT2['"]/.test(pyText),
        'Python script must resolve sibling JSON path inside extracted ZIP folder and write FLOAT2 groom_root_uv'
      );

      const parsedDoc = JSON.parse(jsonText) as {
        coordinateSpace: string;
        strands: {
          groom_group_id: number;
          groom_guide: number;
          groom_width: number;
          groom_width_cm?: number;
          groom_root_uv: [number, number];
          rootColorLinear: [number, number, number];
          colorsLinear?: number[];
          points: number[];
        }[];
      };

      const abcBlob = pipeline.exportGroomAlembic(
        'ue5MetaHumanCentimeters',
        cfg.geometry.strandWidth,
        cfg.geometry.tipTaperPower,
        scalpOnlyFilter,
        undefined,
        cfg.geometry.facialStrandWidth,
        undefined,
        cfg.geometry.physicalFiberDiameterMm
      );
      const abcBytes = new Uint8Array(await abcBlob.arrayBuffer());
      const abcInfo = inspectAlembicGroomArchive(abcBytes);
      const abcRender = abcInfo.objects.RenderStrands;
      const abcGuides = abcInfo.objects.Guides;

      const jsonRenderCurves = parsedDoc.strands.filter(
        (c) => c.groom_guide === 0
      );
      const jsonGuideCurves = parsedDoc.strands.filter(
        (c) => c.groom_guide === 1
      );
      equal(jsonRenderCurves.length, abcRender.nVertices.length);
      equal(jsonGuideCurves.length, abcGuides.nVertices.length);

      // Verify first curve linear RGB, root width, FLOAT2 UV, and UE 5.8 Interchange (x, z, y) axes match Direct .ABC
      const c0 = jsonRenderCurves[0];
      const c0WidthCm =
        c0.groom_width_cm ??
        (parsedDoc.coordinateSpace === 'ue5MetaHumanCentimeters'
          ? c0.groom_width
          : c0.groom_width * 100);
      ok(Math.abs(c0WidthCm - abcRender.width[0]) < 1e-4);
      const c0Rgb = c0.colorsLinear ?? c0.rootColorLinear;
      ok(Math.abs(c0Rgb[0] - abcRender.groomColor[0]) < 1e-5);
      ok(Math.abs(c0Rgb[1] - abcRender.groomColor[1]) < 1e-5);
      ok(Math.abs(c0Rgb[2] - abcRender.groomColor[2]) < 1e-5);
      ok(Math.abs(c0.groom_root_uv[0] - abcRender.groomRootUv[0]) < 1e-5);
      ok(Math.abs(c0.groom_root_uv[1] - abcRender.groomRootUv[1]) < 1e-5);

      const scaleToCm =
        parsedDoc.coordinateSpace === 'ue5MetaHumanCentimeters' ? 1 : 100;
      const ySign =
        parsedDoc.coordinateSpace === 'ue5MetaHumanCentimeters' ? 1 : -1;
      ok(Math.abs(c0.points[0] * scaleToCm - abcRender.positions[0]) < 1e-3);
      ok(
        Math.abs(ySign * c0.points[1] * scaleToCm - abcRender.positions[1]) <
          1e-3
      );
      ok(Math.abs(c0.points[2] * scaleToCm - abcRender.positions[2]) < 1e-3);
    } finally {
      out.hairGeometry.dispose();
      out.mannequinGeometry.dispose();
      headGeo.dispose();
      headMat.dispose();
      bust.dispose();
    }
  }
);

test(
  'Auto-framing active full-body / off-origin Target Head + fitted hair centers cranial head & hair without top clipping, origin cursor pull, or any change to exported coordinates',
  { timeout: 20000 },
  async () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 720;
    cfg.trace.segments = 14;

    const scene = new THREE_WEBGPU.Scene();
    const subjectRoot = new THREE_WEBGPU.Group();
    const leftClipGroup = new THREE_WEBGPU.ClippingGroup();
    const rightClipGroup = new THREE_WEBGPU.ClippingGroup();
    subjectRoot.add(leftClipGroup, rightClipGroup);
    scene.add(subjectRoot);

    const perspCam = new THREE_WEBGPU.PerspectiveCamera(38, 16 / 9, 0.05, 60);
    const orthoCam = new THREE_WEBGPU.OrthographicCamera(-2, 2, 2, -2, -60, 60);
    let frameSubjectCalls = 0;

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
      frameSubject: () => {
        frameSubjectCalls++;
      },
      requestRender: () => {},
    };

    const pluginDef = createMesh2HairStudioPlugin({
      initialConfig: cfg,
      callbacks: {
        onStatsChange: () => {},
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
    const api = instance.api!;

    // Build an off-origin target character with a cranium at Y=1.66 m AND a long neck/torso column down to Y=0.15 m
    // (reproducing full-body / bust target GLBs + origin cursor ring pull that previously made MegaCopTarget.glb tiny and top-clipped)
    const targetRoot = new THREE_WEBGPU.Group();
    const craniumGeo = new THREE_WEBGPU.SphereGeometry(0.1, 40, 28);
    const cUv = craniumGeo.getAttribute('uv') as THREE_WEBGPU.BufferAttribute;
    for (let i = 0; i < cUv.count; i++) {
      cUv.setXY(i, 0.2 + cUv.getX(i) * 0.6, 0.2 + cUv.getY(i) * 0.6);
    }
    const cPos = craniumGeo.getAttribute(
      'position'
    ) as THREE_WEBGPU.BufferAttribute;
    for (let i = 0; i < cPos.count; i++) {
      const ux = cPos.getX(i) / 0.1;
      const uy = cPos.getY(i) / 0.1;
      const uz = cPos.getZ(i) / 0.1;
      let z = cPos.getZ(i);
      if (uz > 0.65 && Math.abs(ux) < 0.24 && uy > -0.5 && uy < 0.05) {
        z += 0.024 * (1 - Math.abs(ux) / 0.24);
      }
      cPos.setXYZ(
        i,
        cPos.getX(i) * 0.85 + 0.12,
        cPos.getY(i) * 1.06 + 1.66,
        z - 0.08
      );
    }
    craniumGeo.computeVertexNormals();

    const torsoGeo = new THREE_WEBGPU.CylinderGeometry(0.16, 0.14, 1.35, 20, 4);
    torsoGeo.translate(0.12, 0.82, -0.08);
    torsoGeo.computeVertexNormals();

    const targetMat = new THREE_WEBGPU.MeshStandardMaterial({ color: 0xb0b5be });
    targetRoot.add(
      new THREE_WEBGPU.Mesh(craniumGeo, targetMat),
      new THREE_WEBGPU.Mesh(torsoGeo, targetMat)
    );
    targetRoot.updateMatrixWorld(true);

    try {
      instance.onModelLoaded!(
        bust.group as unknown as THREE_WEBGPU.Object3D,
        'Tripo-raw-head-hair-beard.glb'
      );

      const scalpOnlyFilter = createGroomExportFilter('scalpOnly');
      const runtimeWithTarget = instance as unknown as {
        setTargetHeadObject: (
          root: THREE_WEBGPU.Object3D | null,
          name?: string
        ) => unknown;
      };
      const summary = runtimeWithTarget.setTargetHeadObject(
        targetRoot,
        'MegaCopTarget.glb'
      );
      ok(summary !== null, 'expected valid target head summary');

      // Baseline exports BEFORE entering Export preview / framing / compareSource
      const abcBeforeBlob = api.exportGroomAlembic(
        'ue5MetaHumanCentimeters',
        scalpOnlyFilter
      );
      const abcBefore = new Uint8Array(await abcBeforeBlob.arrayBuffer());
      const zipBeforeResult = api.exportBlenderMetaHumanZip({
        coordinateSpace: 'ue5MetaHumanCentimeters',
        exportFilter: scalpOnlyFilter,
      });
      const zipBeforeBytes = new Uint8Array(
        await zipBeforeResult.blob.arrayBuffer()
      );

      // Enter dedicated Export step with Physical Preview active
      const prevFrames = frameSubjectCalls;
      api.setWizardStep('export');
      api.setExportPreview({
        enabled: true,
        showGuides: false,
        showTargetHead: true,
        compareSource: false,
        targetImportFrame: 'ue5InterchangeXZY',
        filter: scalpOnlyFilter,
        transform: createDefaultGroomExportTransform(),
      });
      ok(
        frameSubjectCalls > prevFrames,
        'entering Export preview with active target head must auto-frame the fitted head + hair'
      );

      const focusBox = new THREE_WEBGPU.Box3();
      const focusRes = instance.getCustomFocusBounds!(focusBox);
      ok(focusRes !== false, 'expected active custom focus bounds in Export step');

      // Focus bounds must isolate the cranial head + fitted hair (NOT pulled down to Y=0 origin cursor or Y=0.14 torso bottom,
      // and NEVER clipping the top crown of the fitted hair above Y=1.76 m!)
      ok(
        focusBox.min.y > 1.38,
        `expected focusBox.min.y to exclude lower torso & origin cursor (> 1.38 m), got ${focusBox.min.y.toFixed(3)}`
      );
      ok(
        focusBox.max.y > 1.77,
        `expected focusBox.max.y to encompass full fitted crown hair without top clipping (> 1.77 m), got ${focusBox.max.y.toFixed(3)}`
      );
      const focusHeight = focusBox.max.y - focusBox.min.y;
      ok(
        focusHeight > 0.2 && focusHeight < 0.65,
        `expected tight head+hair framing span (0.20..0.65 m), got ${focusHeight.toFixed(3)} m`
      );

      // Toggle same-camera Compare Source on and off and verify exported coordinates are 100% unchanged
      api.setExportPreview({
        enabled: true,
        showGuides: false,
        showTargetHead: true,
        compareSource: true,
        targetImportFrame: 'ue5InterchangeXZY',
        filter: scalpOnlyFilter,
        transform: createDefaultGroomExportTransform(),
      });

      const abcDuringBlob = api.exportGroomAlembic(
        'ue5MetaHumanCentimeters',
        scalpOnlyFilter
      );
      const abcDuringCompare = new Uint8Array(
        await abcDuringBlob.arrayBuffer()
      );
      const zipDuringResult = api.exportBlenderMetaHumanZip({
        coordinateSpace: 'ue5MetaHumanCentimeters',
        exportFilter: scalpOnlyFilter,
      });
      const zipDuringBytes = new Uint8Array(
        await zipDuringResult.blob.arrayBuffer()
      );

      equal(abcDuringCompare.byteLength, abcBefore.byteLength);
      for (let i = 0; i < abcBefore.byteLength; i++) {
        if (abcDuringCompare[i] !== abcBefore[i]) {
          throw new Error(
            `Direct .ABC byte ${i} mutated after auto-framing / compareSource`
          );
        }
      }

      const entriesBefore = inspectZipArchive(zipBeforeBytes);
      const entriesAfter = inspectZipArchive(zipDuringBytes);
      const docBefore = JSON.parse(entriesBefore[0].text()) as {
        strands: unknown[];
      };
      const docAfter = JSON.parse(entriesAfter[0].text()) as {
        strands: unknown[];
      };
      const strandsJsonBefore = JSON.stringify(docBefore.strands);
      const strandsJsonAfter = JSON.stringify(docAfter.strands);
      equal(
        strandsJsonAfter,
        strandsJsonBefore,
        'Blender .ZIP exported strand coordinates, widths, RGB, and UVs must remain bit-identical after auto-framing and compareSource'
      );
    } finally {
      instance.dispose?.();
      craniumGeo.dispose();
      torsoGeo.dispose();
      targetMat.dispose();
      bust.dispose();
    }
  }
);

/** Median distance (m) from each sampled point to the nearest triangle of every mesh in `root` (world space). */
function medianDistanceToMeshM(
  root: THREE.Object3D,
  points: [number, number, number][]
): number {
  root.updateMatrixWorld(true);
  const tris: THREE.Triangle[] = [];
  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const pos = obj.geometry.getAttribute('position');
    const idx = obj.geometry.getIndex();
    const triCount = idx ? idx.count / 3 : pos.count / 3;
    const v = (i: number) =>
      new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld);
    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx.getX(t * 3) : t * 3;
      const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
      tris.push(new THREE.Triangle(v(i0), v(i1), v(i2)));
    }
  });
  const q = new THREE.Vector3();
  const hit = new THREE.Vector3();
  const dists = points.map(([x, y, z]) => {
    q.set(x, y, z);
    let best = Infinity;
    for (const tri of tris) {
      tri.closestPointToPoint(q, hit);
      const d = hit.distanceToSquared(q);
      if (d < best) best = d;
    }
    return Math.sqrt(best);
  });
  dists.sort((a, b) => a - b);
  return dists[dists.length >> 1];
}

/** Every `stride`-th visible render-strand root of a `ue5MetaHumanCentimeters` curves document. */
function sampleRenderRootsCm(
  doc: SerializedHairCurveDocument,
  stride: number
): [number, number, number][] {
  const roots: [number, number, number][] = [];
  const render = doc.strands.filter((s) => s.groom_guide === 0);
  for (let i = 0; i < render.length; i += stride) {
    const p = render[i].points;
    roots.push([p[0], p[1], p[2]]);
  }
  return roots;
}

test(
  'Unfitted "Source mesh" placement keeps the uploaded GLB meters, axes and origin; MetaHuman placement metadata inverts exactly (#2)',
  { timeout: 60000 },
  () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    // Real-scale head (meters, Y-up) moved off the origin, so the inverse must restore the original origin too
    bust.group.position.set(0.37, -0.21, 0.29);
    bust.group.updateMatrixWorld(true);

    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 1200;
    cfg.trace.segments = 12;
    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'real_scale_offset_bust');
    const out = pipeline.run(cfg);

    try {
      equal(pipeline.getTargetHead(), null);
      equal(pipeline.getUnfittedExportFrame(), 'metaHumanApprox');

      const exportDoc = (
        frame?: 'ue5InterchangeXZY' | 'ue5XForwardZNegXY',
        transform = createDefaultGroomExportTransform()
      ) =>
        pipeline.exportCurvesJSON(
          100000,
          'ue5MetaHumanCentimeters',
          cfg.geometry.strandWidth,
          createGroomExportFilter('allHair'),
          transform,
          cfg.geometry.facialStrandWidth,
          cfg.geometry.tipTaperPower,
          frame,
          cfg.geometry.physicalFiberDiameterMm
        );

      // Default (unchanged): approximate MetaHuman placement, plus the metadata needed to invert it
      const approxDoc = exportDoc();
      equal(approxDoc.exportTransform.unfittedFrame, 'metaHumanApprox');
      equal(approxDoc.exportTransform.pivotZCm, 150);
      ok(approxDoc.normalization, 'unfitted JSON must carry the source normalization');
      const base = approxDoc.exportTransform.baseCmPerNormalizedUnit!;
      const pivot = approxDoc.exportTransform.pivotNormalized!;
      ok(base > 0 && pivot.length === 3);

      // Source mesh placement, UE 5.8 Interchange axes (x, y, z) -> (x, z, y) * 100
      pipeline.setUnfittedExportFrame('sourceMesh');
      const srcDoc = exportDoc('ue5InterchangeXZY');
      equal(srcDoc.exportTransform.unfittedFrame, 'sourceMesh');
      equal(srcDoc.exportTransform.sourceImportFrame, 'ue5InterchangeXZY');
      equal(srcDoc.strands.length, approxDoc.strands.length);

      const toGltfInterchange = ([x, y, z]: [number, number, number]) =>
        [x / 100, z / 100, y / 100] as [number, number, number];
      const toGltfXForward = ([x, y, z]: [number, number, number]) =>
        [-y / 100, z / 100, x / 100] as [number, number, number];

      // Independent ground truth: the source bust triangles, in their own world space
      const srcRoots = sampleRenderRootsCm(srcDoc, 6).map(toGltfInterchange);
      const srcMedianM = medianDistanceToMeshM(bust.group, srcRoots);
      const approxRoots = sampleRenderRootsCm(approxDoc, 6).map(toGltfInterchange);
      const approxMedianM = medianDistanceToMeshM(bust.group, approxRoots);
      ok(
        srcMedianM < 0.006,
        `Source mesh roots must sit on the source bust (median ${(srcMedianM * 1000).toFixed(2)} mm)`
      );
      ok(
        approxMedianM > 0.1,
        `MetaHuman placement is expected away from the source bust (median ${(approxMedianM * 1000).toFixed(1)} mm)`
      );

      // X-Forward axes (x, y, z) -> (z, -x, y) * 100 land on the same source points
      const xfwdDoc = exportDoc('ue5XForwardZNegXY');
      equal(xfwdDoc.exportTransform.sourceImportFrame, 'ue5XForwardZNegXY');
      let maxAxisDiffCm = 0;
      for (let i = 0; i < srcDoc.strands.length; i++) {
        const a = srcDoc.strands[i].points;
        const b = xfwdDoc.strands[i].points;
        for (let k = 0; k < a.length; k += 3) {
          const ga = toGltfInterchange([a[k], a[k + 1], a[k + 2]]);
          const gb = toGltfXForward([b[k], b[k + 1], b[k + 2]]);
          maxAxisDiffCm = Math.max(
            maxAxisDiffCm,
            Math.abs(ga[0] - gb[0]) * 100,
            Math.abs(ga[1] - gb[1]) * 100,
            Math.abs(ga[2] - gb[2]) * 100
          );
        }
      }
      ok(
        maxAxisDiffCm < 1e-3,
        `Both import axes must map back to the same source points (max ${maxAxisDiffCm} cm)`
      );

      // A MetaHuman-placed document with a custom transform (values that do not survive 5-decimal rounding),
      // inverted with its own metadata only, lands exactly on the source-frame document
      pipeline.setUnfittedExportFrame('metaHumanApprox');
      const oddTransform = {
        scale: 1.0000037,
        offsetXCm: 1.2345678,
        offsetYCm: -0.0000042,
        offsetZCm: 2.7182818,
      };
      const movedDoc = exportDoc(undefined, oddTransform);
      pipeline.setUnfittedExportFrame('sourceMesh');
      const mxf = movedDoc.exportTransform;
      equal(mxf.scale, oddTransform.scale);
      equal(mxf.offsetCm[2], oddTransform.offsetZCm);
      const cmPerUnit = mxf.baseCmPerNormalizedUnit! * mxf.scale;
      const pivotUe = mxf.pivotUE5Cm!;
      const mPivot = mxf.pivotNormalized!;
      const s = movedDoc.normalization!.scale;
      const [ox, oy, oz] = movedDoc.normalization!.offset;
      let maxInverseDiffCm = 0;
      for (let i = 0; i < movedDoc.strands.length; i++) {
        const a = movedDoc.strands[i].points;
        const b = srcDoc.strands[i].points;
        for (let k3 = 0; k3 < a.length; k3 += 3) {
          const dx = (a[k3] - pivotUe[0]) / cmPerUnit;
          const dy = (a[k3 + 1] - pivotUe[1]) / cmPerUnit;
          const dz = (a[k3 + 2] - pivotUe[2]) / cmPerUnit;
          const nx = mPivot[0] - dy;
          const ny = mPivot[1] + dz;
          const nz = mPivot[2] + dx;
          const g = [nx / s - ox, ny / s - oy, nz / s - oz];
          const gb = toGltfInterchange([b[k3], b[k3 + 1], b[k3 + 2]]);
          for (let c = 0; c < 3; c++) {
            maxInverseDiffCm = Math.max(maxInverseDiffCm, Math.abs(g[c] - gb[c]) * 100);
          }
        }
      }
      ok(
        maxInverseDiffCm < 1e-3,
        `MetaHuman metadata must invert onto source coordinates (max ${maxInverseDiffCm} cm)`
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Unfitted "Source mesh" placement: export transform, preview, Blender meters and Direct .ABC stay consistent; projects persist the choice (#2)',
  { timeout: 30000 },
  () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    bust.group.position.set(-0.12, 0.08, 0.4);
    bust.group.updateMatrixWorld(true);
    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 700;
    cfg.trace.segments = 10;
    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'source_frame_consistency');
    const out = pipeline.run(cfg);

    try {
      const sourceMeshFrame = {
        normalizationScale: out.surface.normalizationScale,
        normalizationOffset: out.surface.normalizationOffset,
      };
      const s = sourceMeshFrame.normalizationScale;
      const [ox, oy, oz] = sourceMeshFrame.normalizationOffset;
      const transform = { scale: 1.2, offsetXCm: 3.5, offsetYCm: -2, offsetZCm: 7.25 };

      for (const frame of ['ue5InterchangeXZY', 'ue5XForwardZNegXY'] as const) {
        const identity = buildUnifiedGroomExportPayload(out.strands, {
          volume: out.volume,
          sourceMeshFrame,
          targetImportFrame: frame,
        });
        const moved = buildUnifiedGroomExportPayload(out.strands, {
          volume: out.volume,
          sourceMeshFrame,
          targetImportFrame: frame,
          exportTransform: transform,
        });
        equal(identity.unfittedFrame, 'sourceMesh');
        const gltfToUe = (g: number[]) =>
          frame === 'ue5XForwardZNegXY'
            ? [g[2] * 100, -g[0] * 100, g[1] * 100]
            : [g[0] * 100, g[2] * 100, g[1] * 100];

        const set = moved.renderStrands;
        let maxPreviewDiffCm = 0;
        let maxBlenderDiffM = 0;
        for (let v = 0; v < set.curveCount * set.pointsPerStrand; v++) {
          const i3 = v * 3;
          // Preview (normalized viewport) is exactly the normalization of the exported point
          const ue = gltfToUe([
            set.previewPositions[i3] / s - ox,
            set.previewPositions[i3 + 1] / s - oy,
            set.previewPositions[i3 + 2] / s - oz,
          ]);
          for (let c = 0; c < 3; c++) {
            maxPreviewDiffCm = Math.max(
              maxPreviewDiffCm,
              Math.abs(ue[c] - set.ue5PositionsCm[i3 + c])
            );
          }
          maxBlenderDiffM = Math.max(
            maxBlenderDiffM,
            Math.abs(set.blenderPositionsM[i3] + set.ue5PositionsCm[i3 + 1] * 0.01),
            Math.abs(set.blenderPositionsM[i3 + 1] + set.ue5PositionsCm[i3] * 0.01),
            Math.abs(set.blenderPositionsM[i3 + 2] - set.ue5PositionsCm[i3 + 2] * 0.01)
          );
        }
        ok(maxPreviewDiffCm < 1e-3, `${frame}: preview must match export (max ${maxPreviewDiffCm} cm)`);
        ok(maxBlenderDiffM < 1e-6, `${frame}: Blender meters must derive from UE5 cm (max ${maxBlenderDiffM} m)`);

        // Scale acts around one pivot and offsets add in UE5 cm: p1 = pivot + (p0 - pivot) * scale + offset.
        // Solve the pivot from the first point, then check every other point against it.
        const idSet = identity.renderStrands;
        const p0 = idSet.ue5PositionsCm;
        const p1 = set.ue5PositionsCm;
        const offs = [transform.offsetXCm, transform.offsetYCm, transform.offsetZCm];
        const pivotCm = [0, 1, 2].map(
          (c) => (p1[c] - offs[c] - p0[c] * transform.scale) / (1 - transform.scale)
        );
        let maxAffineDiffCm = 0;
        for (let v = 0; v < idSet.curveCount * idSet.pointsPerStrand; v++) {
          for (let c = 0; c < 3; c++) {
            const expected = pivotCm[c] + (p0[v * 3 + c] - pivotCm[c]) * transform.scale + offs[c];
            maxAffineDiffCm = Math.max(maxAffineDiffCm, Math.abs(expected - p1[v * 3 + c]));
          }
        }
        ok(maxAffineDiffCm < 2e-3, `${frame}: export transform must be one uniform scale + offset (max ${maxAffineDiffCm} cm)`);
        ok(
          Math.abs(moved.pivotZCm - (pivotCm[2] + transform.offsetZCm)) < 0.02,
          `${frame}: pivotZCm must report the source-frame pivot (${moved.pivotZCm} vs ${pivotCm[2] + transform.offsetZCm})`
        );

        // Direct .ABC carries the same source-frame coordinates
        const abc = inspectAlembicGroomArchive(
          serializeStrandCloudToAlembicBytes(out.strands, {
            coordinateSpace: 'ue5MetaHumanCentimeters',
            volume: out.volume,
            sourceMeshFrame,
            targetImportFrame: frame,
            exportTransform: transform,
          })
        );
        const abcPos = abc.objects.RenderStrands.positions;
        equal(abcPos.length, p1.length);
        for (let i = 0; i < abcPos.length; i++) {
          if (abcPos[i] !== p1[i]) {
            throw new Error(`${frame}: .ABC position ${i} differs: ${abcPos[i]} vs ${p1[i]}`);
          }
        }
      }

      // Normalized JSON reports the source unit scale; fitted targets would ignore the source frame
      pipeline.setUnfittedExportFrame('sourceMesh');
      const normDoc = pipeline.exportCurvesJSON(100000, 'threeYUpNormalized');
      ok(Math.abs(normDoc.unitScaleToMeters - 1 / s) < 1e-9);
      equal(normDoc.exportTransform.unfittedFrame, 'sourceMesh');
      ok(
        pipeline
          .exportBlenderMetaHumanScript('a.json', 'a.abc')
          .includes('source mesh coordinates (glTF meters'),
        'Blender script header must describe the source-mesh placement'
      );

      // Project files keep the choice; older files (no field) fall back to the MetaHuman default
      const projectInput = {
        sourceModelName: 'bust.glb',
        activeExample: null,
        activePreset: 'natural' as const,
        config: cfg,
        exportDestination: 'unreal' as const,
        exportSpace: 'ue5MetaHumanCentimeters' as const,
        exportFilter: createGroomExportFilter('allHair'),
        exportTransform: createDefaultGroomExportTransform(),
        targetImportFrame: 'ue5InterchangeXZY' as const,
        referenceOverlayAdjustment: null,
        referenceAnchors: null,
      };
      const saved = createProjectDocumentV1({
        ...projectInput,
        unfittedExportFrame: 'sourceMesh',
      });
      equal(
        parseProjectFromJsonString(serializeProjectToJsonString(saved)).unfittedExportFrame,
        'sourceMesh'
      );
      const legacy = JSON.parse(
        serializeProjectToJsonString(createProjectDocumentV1(projectInput))
      ) as Record<string, unknown>;
      delete legacy.unfittedExportFrame;
      equal(
        parseProjectFromJsonString(JSON.stringify(legacy)).unfittedExportFrame,
        'metaHumanApprox'
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Blender bundle decoder restores Source mesh coordinates from a normalized (threeYUpNormalized) curves JSON (#2)',
  { timeout: 60000 },
  () => {
    const bust = buildChromaKeyedHeadHairBeardBust();
    bust.group.position.set(0.42, -0.33, -0.18);
    bust.group.updateMatrixWorld(true);
    const cfg = createDefaultPipelineConfig();
    cfg.trace.strandCount = 500;
    cfg.trace.segments = 8;
    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'normalized_bundle_source');
    pipeline.run(cfg);
    pipeline.setUnfittedExportFrame('sourceMesh');

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'm2h-src-frame-'));
    try {
      const transform = { scale: 1.15, offsetXCm: 2.5, offsetYCm: -1.75, offsetZCm: 4 };
      const scriptPath = path.join(tmpDir, 'import_bundle.py');
      fs.writeFileSync(
        scriptPath,
        pipeline.exportBlenderMetaHumanScript('bundle.json', 'bundle.abc', 'en', null, transform),
        'utf-8'
      );

      for (const frame of ['ue5InterchangeXZY', 'ue5XForwardZNegXY'] as const) {
        const docFor = (space: 'threeYUpNormalized' | 'ue5MetaHumanCentimeters') =>
          pipeline.exportCurvesJSON(
            100000,
            space,
            cfg.geometry.strandWidth,
            createGroomExportFilter('allHair'),
            transform,
            cfg.geometry.facialStrandWidth,
            cfg.geometry.tipTaperPower,
            frame,
            cfg.geometry.physicalFiberDiameterMm
          );
        const normDoc = docFor('threeYUpNormalized');
        const ueDoc = docFor('ue5MetaHumanCentimeters');
        const jsonPath = path.join(tmpDir, `${frame}.json`);
        const reportPath = path.join(tmpDir, `${frame}-report.json`);
        fs.writeFileSync(jsonPath, JSON.stringify(normDoc), 'utf-8');

        const harnessPath = path.join(tmpDir, `${frame}-harness.py`);
        fs.writeFileSync(
          harnessPath,
          `import json, runpy, sys, types
sys.modules["bpy"] = types.ModuleType("bpy")
ns = runpy.run_path(${JSON.stringify(scriptPath)}, run_name="mesh2hair_decoder_test")
with open(${JSON.stringify(jsonPath)}, "r", encoding="utf-8") as f:
    doc = json.load(f)
source_frame = ns["resolve_source_frame"](doc)
xf_doc = doc.get("exportTransform") or {}
ue = []
for s in doc["strands"]:
    pts = s["points"]
    for i in range(0, len(pts), 3):
        _, (ux, uy, uz) = ns["decode_point_to_upright_blender_m_and_ue5_cm"](
            float(pts[i]), float(pts[i + 1]), float(pts[i + 2]),
            doc["coordinateSpace"], float(doc["unitScaleToMeters"]),
            target_import_frame=xf_doc.get("targetImportFrame"),
            source_frame=source_frame,
        )
        ue.extend([ux, uy, uz])
with open(${JSON.stringify(reportPath)}, "w", encoding="utf-8") as f:
    json.dump({"has_source_frame": source_frame is not None, "ue": ue}, f)
`,
          'utf-8'
        );
        const res = spawnSync('python3', [harnessPath], { encoding: 'utf-8' });
        equal(res.status, 0, `python3 decoder harness failed: ${res.stderr || res.stdout}`);

        const report = JSON.parse(fs.readFileSync(reportPath, 'utf-8')) as {
          has_source_frame: boolean;
          ue: number[];
        };
        equal(report.has_source_frame, true, `${frame}: decoder must detect the source mesh frame`);
        const expected = ueDoc.strands.flatMap((st) => st.points);
        equal(report.ue.length, expected.length);
        let maxDiffCm = 0;
        for (let i = 0; i < expected.length; i++) {
          maxDiffCm = Math.max(maxDiffCm, Math.abs(report.ue[i] - expected[i]));
        }
        ok(
          maxDiffCm < 1e-3,
          `${frame}: decoded UE5 cm must match the Direct export (max ${maxDiffCm} cm)`
        );
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
      bust.dispose();
    }
  }
);
