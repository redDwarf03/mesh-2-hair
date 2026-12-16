// Run with `bun test` from the workspace root.
import { equal, ok } from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import {
  Mesh2HairPipeline,
  createDefaultPipelineConfig,
  type CharacterHeadArchetype,
  type FacialSemanticAnalysis,
  type SegmentationConfig,
  type SegmentedHairVolume,
} from '../src/mesh2hair';

interface HeadOnlyBustOptions {
  /** Hair hanging below the chin around the head: 'none', or the arc it covers. */
  hangingHair: 'none' | 'back' | 'frontCenter';
  /** World Y where the hanging hair stops; defaults to the bottom cut of the bust. */
  hangingHairBottomY?: number;
  /** Vertical rows of triangles in the hanging hair sheet (coarse meshes use few). */
  hangingHairRows?: number;
  /** Rigid cyan accessory sheet hanging down the back to the cut (keyed as an accessory). */
  backAccessory?: boolean;
  beard?: boolean;
  /** Painted darker-green jaw stubble over the lower face (still chroma-keyed skin). */
  paintedStubble?: boolean;
  /** Dark eyebrow arches above the eyes. */
  eyebrows?: boolean;
}

const BUST_CUT_Y = 1.35;

/**
 * Head-only chroma-keyed bust with no shoulders: the neck is cut shortly below the chin, as when
 * a head and its hair are exported alone. Chroma-green skin head, nose (+Z forward), ears and
 * neck, a chestnut scalp hair cap, and optionally hair hanging below the chin down to the cut.
 * With the default back sheet, the draped-below-chin share of the hair is ~0.10 (under the 0.13
 * area-ratio rule) and the bust reaches ~0.77 face unit below the chin (under the 1.15 rule), as
 * on the head-only bust reported in #3: only the bust-cut rule can find this hair long.
 */
function buildHeadOnlyBust(options: HeadOnlyBustOptions): {
  group: THREE.Group;
  dispose: () => void;
} {
  const group = new THREE.Group();
  const disposables: { dispose: () => void }[] = [];
  const addPart = (
    geo: THREE.BufferGeometry,
    colorHex: number,
    pos: [number, number, number],
    scale: [number, number, number] = [1, 1, 1],
    name = ''
  ) => {
    const g = geo.clone();
    g.scale(scale[0], scale[1], scale[2]);
    g.translate(pos[0], pos[1], pos[2]);
    g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.7 });
    const mesh = new THREE.Mesh(g, mat);
    mesh.name = name;
    group.add(mesh);
    disposables.push(geo, g, mat);
  };

  const CHROMA_GREEN = 0x16e038;
  const HAIR_CHESTNUT = 0x7c3f1c;
  // The stubble fixture needs denser skin so the bright-skin green baseline is not taken from
  // the (denser) painted jaw shell.
  const [headW, headH] = options.paintedStubble ? [64, 48] : [32, 24];
  addPart(new THREE.SphereGeometry(0.11, headW, headH), CHROMA_GREEN, [0, 1.62, 0], [0.92, 1.12, 1.0]);
  const neckTopY = 1.53;
  const neckHeight = neckTopY - BUST_CUT_Y;
  addPart(
    new THREE.CylinderGeometry(0.052, 0.062, neckHeight, 20, 4),
    CHROMA_GREEN,
    [0, BUST_CUT_Y + neckHeight / 2, -0.015]
  );
  addPart(new THREE.ConeGeometry(0.02, 0.042, 12), CHROMA_GREEN, [0, 1.6, 0.118], [0.85, 1.0, 1.15]);
  addPart(new THREE.SphereGeometry(0.022, 12, 10), CHROMA_GREEN, [-0.104, 1.605, -0.01], [0.45, 1.1, 0.7]);
  addPart(new THREE.SphereGeometry(0.022, 12, 10), CHROMA_GREEN, [0.104, 1.605, -0.01], [0.45, 1.1, 0.7]);

  // Scalp hair cap over crown, temples and nape, leaving the forehead and ears uncovered
  const scalpGeo = new THREE.SphereGeometry(0.118, 36, 28, 0, Math.PI * 2, 0, Math.PI * 0.68);
  const sPos = scalpGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < sPos.count; i++) {
    const vx = sPos.getX(i) * 0.94;
    let vy = sPos.getY(i) * 1.13;
    const vz = sPos.getZ(i) * 1.02;
    if (vz > 0.03 && vy < 0.055) vy = 0.055 + (vy - 0.055) * 0.2;
    if (Math.abs(vx) > 0.088 && Math.abs(vz + 0.01) < 0.042 && vy < 0.02) vy = 0.022;
    sPos.setXYZ(i, vx, vy + 1.625, vz - 0.006);
  }
  addPart(scalpGeo, HAIR_CHESTNUT, [0, 0, 0]);

  // Open sheet hanging from ear level; three.js cylinders put theta = 0 at +Z (front)
  const addHangingSheet = (
    colorHex: number,
    placement: 'back' | 'frontCenter',
    bottomY: number,
    rows: number
  ) => {
    const topY = 1.6;
    const height = topY - bottomY;
    const arc = placement === 'back' ? Math.PI * 0.6 : Math.PI * 0.4;
    const thetaStart = placement === 'back' ? Math.PI - arc / 2 : -arc / 2;
    addPart(
      new THREE.CylinderGeometry(0.112, 0.092, height, 40, rows, true, thetaStart, arc),
      colorHex,
      [0, bottomY + height / 2, -0.01]
    );
  };
  if (options.hangingHair !== 'none') {
    addHangingSheet(
      HAIR_CHESTNUT,
      options.hangingHair,
      options.hangingHairBottomY ?? BUST_CUT_Y,
      options.hangingHairRows ?? 24
    );
  }
  if (options.backAccessory) {
    addHangingSheet(0x18b4d8, 'back', BUST_CUT_Y, 24);
  }

  if (options.beard) {
    addPart(new THREE.SphereGeometry(0.068, 20, 14), 0x22150f, [0, 1.515, 0.058], [1.05, 0.72, 0.95], 'beard');
  }
  if (options.paintedStubble) {
    addPart(
      new THREE.SphereGeometry(0.1115, 72, 40, Math.PI * 0.15, Math.PI * 0.7, Math.PI * 0.58, Math.PI * 0.42),
      0x0c7a20,
      [0, 1.62, 0.002],
      [0.92, 1.12, 1.0]
    );
  }
  if (options.eyebrows) {
    for (const side of [-1, 1]) {
      addPart(new THREE.BoxGeometry(0.032, 0.008, 0.012, 6, 2, 2), 0x2a1a10, [side * 0.035, 1.655, 0.1]);
    }
  }

  group.updateMatrixWorld(true);
  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

function segment(
  options: HeadOnlyBustOptions,
  characterArchetype: CharacterHeadArchetype = 'auto',
  segmentationOverrides: Partial<SegmentationConfig> = {}
): SegmentedHairVolume & { meshTriangleRanges: Map<string, [number, number]> } {
  const bust = buildHeadOnlyBust(options);
  try {
    const cfg = createDefaultPipelineConfig();
    cfg.segmentation.characterArchetype = characterArchetype;
    Object.assign(cfg.segmentation, segmentationOverrides);
    // Source triangles follow the meshes in scene order; record each named part's range
    const meshTriangleRanges = new Map<string, [number, number]>();
    let triangleCursor = 0;
    for (const child of bust.group.children) {
      const geo = (child as THREE.Mesh).geometry;
      const count = (geo.index ? geo.index.count : geo.getAttribute('position').count) / 3;
      if (child.name) meshTriangleRanges.set(child.name, [triangleCursor, triangleCursor + count]);
      triangleCursor += count;
    }
    const pipeline = new Mesh2HairPipeline();
    const surface = pipeline.setSource(bust.group, 'head_only_bust');
    equal(surface.totalTriangles, triangleCursor, 'surface triangles should map 1:1 to the bust meshes');
    return { ...pipeline.runSegmentation(cfg.segmentation).volume, meshTriangleRanges };
  } finally {
    bust.dispose();
  }
}

function classify(
  options: HeadOnlyBustOptions,
  characterArchetype: CharacterHeadArchetype = 'auto'
): FacialSemanticAnalysis {
  return segment(options, characterArchetype).semantics;
}

test('Auto archetype: long hair hanging to the cut of a head-only bust is detected as long and female (#3)', () => {
  const s = classify({ hangingHair: 'back' });
  equal(s.detectedHairstyle, 'longFemale');
  equal(s.detectedArchetype, 'female');
  equal(s.archetypeEvidence, 'longHair');
  equal(s.detectedFacialHair, 'none');
  equal(s.resolvedArchetype, 'female');
  equal(s.resolvedHairstyle, 'longFemale');

  // Coarse sheet: the bottom row's centroids sit ~0.19 face unit above the cut it touches
  const coarse = classify({ hangingHair: 'back', hangingHairRows: 3 });
  equal(coarse.detectedHairstyle, 'longFemale', 'a coarse hair mesh reaching the cut must still count');

  // A manual archetype still wins over the detection
  const forced = classify({ hangingHair: 'back' }, 'male');
  equal(forced.detectedArchetype, 'female');
  equal(forced.resolvedArchetype, 'male');
  equal(forced.resolvedHairstyle, 'shortMedium');
});

test('Auto archetype: hair stopping above the cut, a front-central sheet or a keyed accessory is not taken as long (#3)', () => {
  const stopsAboveCut = classify({ hangingHair: 'back', hangingHairBottomY: 1.42 });
  equal(stopsAboveCut.detectedHairstyle, 'shortMedium');

  const frontCenter = classify({ hangingHair: 'frontCenter' });
  equal(
    frontCenter.detectedHairstyle,
    'shortMedium',
    'a front-central sheet below the chin (beard or collar) must not count as long hair'
  );

  const accessory = segment({ hangingHair: 'none', backAccessory: true });
  ok(
    (accessory.zoneTriangleCounts.accessory ?? 0) > 0,
    'the cyan back sheet should be keyed as an accessory by the segmenter'
  );
  equal(
    accessory.semantics.detectedHairstyle,
    'shortMedium',
    'a keyed accessory hanging to the cut must not count as long hair'
  );
});

test('Auto archetype: undetermined without facial hair or long hair, male only on facial hair (#3)', () => {
  const shortHair = classify({ hangingHair: 'none' });
  equal(shortHair.detectedHairstyle, 'shortMedium');
  equal(shortHair.detectedArchetype, 'undetermined');
  equal(shortHair.archetypeEvidence, 'none');
  equal(shortHair.resolvedArchetype, 'undetermined');

  // Long hair hanging to the cut plus a sculpted beard: male, and the beard keeps its groom zone
  const beardedVolume = segment({ hangingHair: 'back', beard: true });
  const bearded = beardedVolume.semantics;
  ok(bearded.detectedFacialHair !== 'none', `expected facial hair, got ${bearded.detectedFacialHair}`);
  equal(bearded.detectedArchetype, 'male');
  equal(bearded.archetypeEvidence, 'facialHair');
  equal(bearded.resolvedHairstyle, 'longFemale');
  equal(bearded.longHairFromBustCutOnly, true);
  equal(bearded.resolvedZones.beard, true);
  ok(
    beardedVolume.zoneTriangleCounts.beard > 0,
    'a detected beard must keep beard-zone triangles when the long hair comes from the bust-cut rule'
  );

  // Same bust with facial hair switched off: the beard geometry is excluded exactly as under
  // short-hair rules (the hairstyle forced to Short Cut), not turned into scalp hair
  const beardOff = segment({ hangingHair: 'back', beard: true }, 'auto', { facialHairMode: 'none' });
  equal(beardOff.semantics.resolvedHairstyle, 'longFemale');
  equal(beardOff.semantics.longHairFromBustCutOnly, true);
  equal(beardOff.semantics.resolvedZones.beard, false);
  equal(beardOff.semantics.resolvedZones.mustache, false);
  const beardOffShortRules = segment({ hangingHair: 'back', beard: true }, 'auto', {
    facialHairMode: 'none',
    hairstyleType: 'shortMedium',
  });
  const [beardStart, beardEnd] = beardOff.meshTriangleRanges.get('beard')!;
  let beardTrianglesAsScalp = 0;
  let beardTrianglesExcluded = 0;
  let zoneMismatches = 0;
  for (let t = beardStart; t < beardEnd; t++) {
    if (beardOff.triangleZoneIds[t] === 0) beardTrianglesAsScalp++;
    else if (beardOff.triangleZoneIds[t] === -1) beardTrianglesExcluded++;
    if (beardOff.triangleZoneIds[t] !== beardOffShortRules.triangleZoneIds[t]) zoneMismatches++;
  }
  equal(zoneMismatches, 0, 'disabled beard triangles must be zoned as under short-hair rules');
  ok(
    beardTrianglesExcluded > beardTrianglesAsScalp * 4,
    `most disabled beard triangles must be excluded, got ${beardTrianglesExcluded} excluded vs ${beardTrianglesAsScalp} scalp`
  );

  const forcedFemale = classify({ hangingHair: 'none' }, 'female');
  equal(forcedFemale.detectedArchetype, 'undetermined');
  equal(forcedFemale.resolvedArchetype, 'female');
});

test('Auto archetype: hair found long only by the bust-cut rule keeps painted stubble and eyebrows (#3)', () => {
  const stubbled = classify({ hangingHair: 'back', paintedStubble: true });
  equal(stubbled.detectedHairstyle, 'longFemale');
  equal(stubbled.detectedZones.stubble, true, 'painted stubble must not be suppressed by the bust-cut rule');
  equal(stubbled.detectedArchetype, 'male');
  equal(stubbled.archetypeEvidence, 'facialHair');

  const browed = classify({ hangingHair: 'back', eyebrows: true });
  equal(browed.detectedHairstyle, 'longFemale');
  equal(browed.detectedZones.eyebrows, true, 'eyebrows must not be suppressed by the bust-cut rule');
  equal(browed.detectedArchetype, 'female');
});
