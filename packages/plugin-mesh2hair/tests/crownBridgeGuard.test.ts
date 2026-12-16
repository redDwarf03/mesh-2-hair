// Run with `bun test` from the workspace root.
import { ok } from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import {
  Mesh2HairPipeline,
  applyPresetToConfig,
  createDefaultPipelineConfig,
  type AnalyzedSurface,
  type FacialSemanticAnalysis,
  type SegmentedHairVolume,
  type TracedStrandCloud,
} from '../src/mesh2hair';
import { cleanInteriorMeshStrands } from '../src/mesh2hair/stages/4b_interiorCleanup';

const BUST_CUT_Y = 1.35;
const DETACHED_HAIR_BOTTOM_Y = 1.2;

/**
 * Head-only chroma-keyed bust with a thick sculpted hair shell: the hair cap stands ~25 mm (in
 * source units) off the scalp, as the crown of a sculpted long hairstyle does, and a back sheet
 * hangs from ear level to below the bust cut, so the segmenter marks its lower part detached.
 * The air between the scalp and the shell is reached by the exterior flood fill, like the crown
 * of the long-hair sample in #5.
 */
function buildThickCrownBust(): { group: THREE.Group; dispose: () => void } {
  const group = new THREE.Group();
  const disposables: { dispose: () => void }[] = [];
  const addPart = (
    geo: THREE.BufferGeometry,
    colorHex: number,
    pos: [number, number, number],
    scale: [number, number, number] = [1, 1, 1]
  ) => {
    geo.scale(scale[0], scale[1], scale[2]);
    geo.translate(pos[0], pos[1], pos[2]);
    geo.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.7 });
    group.add(new THREE.Mesh(geo, mat));
    disposables.push(geo, mat);
  };

  const CHROMA_GREEN = 0x16e038;
  const HAIR_CHESTNUT = 0x7c3f1c;
  addPart(new THREE.SphereGeometry(0.11, 32, 24), CHROMA_GREEN, [0, 1.62, 0], [0.92, 1.12, 1.0]);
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

  // Thick hair shell over crown, temples and nape (the thin cap of other fixtures uses 0.118)
  const shellRadius = 0.135;
  const shellGeo = new THREE.SphereGeometry(shellRadius, 40, 30, 0, Math.PI * 2, 0, Math.PI * 0.68);
  const sPos = shellGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < sPos.count; i++) {
    const vx = sPos.getX(i) * 0.94;
    let vy = sPos.getY(i) * 1.13;
    const vz = sPos.getZ(i) * 1.02;
    if (vz > 0.03 && vy < 0.055) vy = 0.055 + (vy - 0.055) * 0.2;
    if (Math.abs(vx) > 0.088 && Math.abs(vz + 0.01) < 0.042 && vy < 0.02) vy = 0.022;
    sPos.setXYZ(i, vx, vy + 1.625, vz - 0.006);
  }
  addPart(shellGeo, HAIR_CHESTNUT, [0, 0, 0]);

  // Open back sheet from ear level to below the bust cut; three.js cylinders put theta = 0 at +Z
  const sheetTopY = 1.6;
  const sheetHeight = sheetTopY - DETACHED_HAIR_BOTTOM_Y;
  const arc = Math.PI * 0.6;
  addPart(
    new THREE.CylinderGeometry(
      shellRadius * 0.95,
      shellRadius * 0.8,
      sheetHeight,
      40,
      24,
      true,
      Math.PI - arc / 2,
      arc
    ),
    HAIR_CHESTNUT,
    [0, DETACHED_HAIR_BOTTOM_Y + sheetHeight / 2, -0.01]
  );

  group.updateMatrixWorld(true);
  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

interface RawGroom {
  surface: AnalyzedSurface;
  volume: SegmentedHairVolume;
  semantics: FacialSemanticAnalysis;
  raw: TracedStrandCloud;
}

let cachedGroom: RawGroom | null = null;

/** Anime-preset groom of the thick-crown bust, traced without the interior cleanup. */
function traceRawGroom(): RawGroom {
  if (cachedGroom) return cachedGroom;
  const bust = buildThickCrownBust();
  try {
    const pipeline = new Mesh2HairPipeline();
    pipeline.setSource(bust.group, 'thick_crown_bust');
    const cfg = applyPresetToConfig(createDefaultPipelineConfig(), 'anime');
    cfg.trace.autoCleanInterior = false;
    const out = pipeline.run(cfg);
    cachedGroom = {
      surface: out.surface,
      volume: out.volume,
      semantics: out.volume.semantics,
      raw: out.strands,
    };
    return cachedGroom;
  } finally {
    bust.dispose();
  }
}

/** Upper ear level: the segmenter skips its skin-gap detachment test above it, and the cleanup's cranial-dome exemption starts there. */
function upperEarY(semantics: FacialSemanticAnalysis): number {
  return semantics.earCenter[1] + semantics.earRadii[1] * 0.62;
}

function rootKey(cloud: TracedStrandCloud, s: number): string {
  const o = s * cloud.pointsPerStrand * 3;
  const p = cloud.positions;
  return `${p[o].toFixed(6)},${p[o + 1].toFixed(6)},${p[o + 2].toFixed(6)}`;
}

function strandLength(cloud: TracedStrandCloud, s: number): number {
  const P = cloud.pointsPerStrand;
  const p = cloud.positions;
  let length = 0;
  for (let k = 1; k < P; k++) {
    const i = (s * P + k) * 3;
    length += Math.hypot(p[i] - p[i - 3], p[i + 1] - p[i - 2], p[i + 2] - p[i - 1]);
  }
  return length;
}

/** The cleanup with the open-air bridge guard switched off (it needs the exterior-air query). */
function cleanWithoutBridgeGuard(groom: RawGroom, cloud: TracedStrandCloud): TracedStrandCloud {
  return cleanInteriorMeshStrands(
    groom.surface,
    { ...groom.volume, isEmptyExteriorAirBetween: undefined },
    cloud
  );
}

/** Physical millimetre in source units, as the groom export scales it (0.074 m per face unit). */
function sourceMm(semantics: FacialSemanticAnalysis): number {
  return Math.max(0.16, semantics.faceUnit) / 74;
}

/** Overwrites strand `s` with a polyline through `controls`, control `i` at point `atPoint[i]`. */
function setStrandPolyline(
  cloud: TracedStrandCloud,
  s: number,
  controls: THREE.Vector3[],
  atPoint: number[]
): void {
  const P = cloud.pointsPerStrand;
  const point = new THREE.Vector3();
  for (let c = 0; c + 1 < controls.length; c++) {
    for (let k = atPoint[c]; k <= atPoint[c + 1]; k++) {
      point.lerpVectors(controls[c], controls[c + 1], (k - atPoint[c]) / (atPoint[c + 1] - atPoint[c]));
      const i = (s * P + k) * 3;
      cloud.positions[i] = point.x;
      cloud.positions[i + 1] = point.y;
      cloud.positions[i + 2] = point.z;
    }
  }
}

/** Distance from the tip of the strand rooted at `key` to `target`; Infinity when it was culled. */
function tipDistance(cleaned: TracedStrandCloud, key: string, target: THREE.Vector3): number {
  const P = cleaned.pointsPerStrand;
  for (let s = 0; s < cleaned.strandCount; s++) {
    if (rootKey(cleaned, s) !== key) continue;
    const i = (s * P + P - 1) * 3;
    return Math.hypot(
      cleaned.positions[i] - target.x,
      cleaned.positions[i + 1] - target.y,
      cleaned.positions[i + 2] - target.z
    );
  }
  return Infinity;
}

/** The most posterior crown strand, and the horizontal outward direction at its root. */
function posteriorCrownStrand(groom: RawGroom): { strand: number; root: THREE.Vector3; outward: THREE.Vector3 } {
  const cloud = groom.raw;
  const P = cloud.pointsPerStrand;
  const earY = upperEarY(groom.semantics);
  let strand = -1;
  for (let s = 0; s < cloud.strandCount; s++) {
    if (cloud.strandGroupIds[s] !== 0) continue;
    const o = s * P * 3;
    if (cloud.positions[o + 1] < earY) continue;
    if (strand < 0 || cloud.positions[o + 2] < cloud.positions[strand * P * 3 + 2]) strand = s;
  }
  ok(strand >= 0, 'expected a crown strand');
  const o = strand * P * 3;
  const root = new THREE.Vector3(cloud.positions[o], cloud.positions[o + 1], cloud.positions[o + 2]);
  const [cranCx, , cranCz] = groom.semantics.craniumCenter;
  const outward = new THREE.Vector3(root.x - cranCx, 0, root.z - cranCz).normalize();
  return { strand, root, outward };
}

/** The lowest detached sheet sample behind the head. */
function lowestPosteriorDetachedSample(groom: RawGroom): THREE.Vector3 {
  const [cranCx, , cranCz] = groom.semantics.craniumCenter;
  const mask = groom.volume.detachedHairMask!;
  let lowest: THREE.Vector3 | null = null;
  for (let t = 0; t < mask.length; t++) {
    if (mask[t] !== 1) continue;
    const s = groom.surface.samples[t];
    if (s.pz > cranCz - Math.abs(s.px - cranCx)) continue;
    if (!lowest || s.py < lowest.y) lowest = new THREE.Vector3(s.px, s.py, s.pz);
  }
  ok(lowest, 'expected detached sheet samples behind the head');
  return lowest;
}

test('Bridge guard: crown strands under a thick hair shell are neither culled nor cut to stubs (#5)', () => {
  const groom = traceRawGroom();
  const { semantics, volume } = groom;
  ok(semantics.resolvedHairstyle === 'longFemale', `expected long hair, got ${semantics.resolvedHairstyle}`);
  ok(volume.detachedHairMask?.includes(1), 'the sheet below the bust cut should be marked detached');

  const guarded = cleanInteriorMeshStrands(groom.surface, volume, structuredClone(groom.raw));
  const unguarded = cleanWithoutBridgeGuard(groom, structuredClone(groom.raw));
  const guardedByRoot = new Map<string, number>();
  for (let s = 0; s < guarded.strandCount; s++) guardedByRoot.set(rootKey(guarded, s), s);

  const earY = upperEarY(semantics);
  const fourCm = 40 * sourceMm(semantics);
  const [cranCx, cranCy, cranCz] = semantics.craniumCenter;
  const P = unguarded.pointsPerStrand;
  let crownStrands = 0;
  let culled = 0;
  let cut = 0;
  let cutUnderFourCm = 0;
  // Crown patches: 4 elevation bands x 8 azimuth sectors around the cranium center
  const patches = new Map<number, { strands: number; lost: number }>();
  for (let s = 0; s < unguarded.strandCount; s++) {
    if (unguarded.strandGroupIds[s] !== 0) continue;
    const o = s * P * 3;
    const [x, y, z] = [unguarded.positions[o], unguarded.positions[o + 1], unguarded.positions[o + 2]];
    if (y < earY) continue;
    crownStrands++;
    const r = Math.hypot(x - cranCx, y - cranCy, z - cranCz);
    const band = Math.min(3, Math.max(0, Math.floor((Math.asin((y - cranCy) / r) / (Math.PI / 2)) * 4)));
    const sector = Math.min(7, Math.floor(((Math.atan2(x - cranCx, z - cranCz) + Math.PI) / (2 * Math.PI)) * 8));
    const patch = patches.get(band * 8 + sector) ?? { strands: 0, lost: 0 };
    patch.strands++;
    const g = guardedByRoot.get(rootKey(unguarded, s));
    const unguardedLength = strandLength(unguarded, s);
    if (g === undefined) {
      culled++;
      patch.lost++;
    } else {
      const guardedLength = strandLength(guarded, g);
      if (guardedLength < unguardedLength * 0.8) {
        cut++;
        patch.lost++;
        if (guardedLength < fourCm && unguardedLength >= fourCm) cutUnderFourCm++;
      }
    }
    patches.set(band * 8 + sector, patch);
  }
  ok(crownStrands > 1000, `expected a dense crown, got ${crownStrands} strands`);

  // Before #5 the guard took 15.2% of these strands: 1583 culled and 782 cut, 142 of them from
  // 4 cm or longer to stubs under 4 cm, and a crown patch lost 55% of its strands. What it still
  // takes runs below the ear toward the detached sheet (1.2%, 7 stubs, 10% in the worst patch).
  const lostShare = (culled + cut) / crownStrands;
  ok(
    lostShare < 0.025,
    `the bridge guard culled ${culled} and cut ${cut} of ${crownStrands} crown strands (${(lostShare * 100).toFixed(1)}%)`
  );
  ok(cutUnderFourCm <= 20, `the bridge guard cut ${cutUnderFourCm} crown strands to stubs under 4 cm`);
  let worstPatchShare = 0;
  for (const patch of patches.values()) {
    if (patch.strands >= 50) worstPatchShare = Math.max(worstPatchShare, patch.lost / patch.strands);
  }
  ok(
    worstPatchShare < 0.2,
    `the bridge guard took ${(worstPatchShare * 100).toFixed(0)}% of the strands of one crown patch`
  );
});

test('Bridge guard: a strand crossing open air below the ear to detached hair is still cut (#5)', () => {
  const groom = traceRawGroom();
  const { surface, volume, semantics } = groom;
  const faceUnit = semantics.faceUnit;
  const land = lowestPosteriorDetachedSample(groom);
  const { strand, root, outward } = posteriorCrownStrand(groom);
  const cloud = structuredClone(groom.raw);
  const P = cloud.pointsPerStrand;

  // Out of the back of the head, down through open air well behind the sheet, then onto it
  const offset = outward.clone().multiplyScalar(faceUnit * 0.45);
  setStrandPolyline(
    cloud,
    strand,
    [root, root.clone().add(offset), land.clone().add(offset), land],
    [0, 4, 18, P - 1]
  );
  const key = rootKey(cloud, strand);

  const unguardedTip = tipDistance(cleanWithoutBridgeGuard(groom, structuredClone(cloud)), key, land);
  ok(unguardedTip < faceUnit * 0.1, `without the guard the strand should still land on the sheet (${unguardedTip})`);
  const guardedTip = tipDistance(cleanInteriorMeshStrands(surface, volume, cloud), key, land);
  ok(
    guardedTip > faceUnit * 0.3,
    `the guard should cut the open-air bridge below the ear (tip ${guardedTip} from the landing)`
  );
});

test('Bridge guard: an excursion above the ear far outside the crown shell is still cut (#5)', () => {
  const groom = traceRawGroom();
  const { surface, volume, semantics } = groom;
  const faceUnit = semantics.faceUnit;
  const earY = upperEarY(semantics);
  const land = lowestPosteriorDetachedSample(groom);
  const { strand, root, outward } = posteriorCrownStrand(groom);
  const cloud = structuredClone(groom.raw);
  const P = cloud.pointsPerStrand;

  // Out of the back of the head, sideways through open air behind it at root height (above the
  // ear), then straight onto the detached sheet: no floating point lies below the ear
  ok(root.y >= earY, 'the posterior crown root should sit at or above the upper ear level');
  const offset = outward.clone().multiplyScalar(faceUnit * 0.45);
  const sideways = new THREE.Vector3(-outward.z, 0, outward.x).multiplyScalar(faceUnit * 0.3);
  const rootOut = root.clone().add(offset);
  setStrandPolyline(
    cloud,
    strand,
    [root, rootOut, rootOut.clone().add(sideways), land],
    [0, 4, P - 2, P - 1]
  );
  const key = rootKey(cloud, strand);

  const unguardedTip = tipDistance(cleanWithoutBridgeGuard(groom, structuredClone(cloud)), key, land);
  ok(unguardedTip < faceUnit * 0.1, `without the guard the strand should still land on the sheet (${unguardedTip})`);
  const guardedTip = tipDistance(cleanInteriorMeshStrands(surface, volume, cloud), key, land);
  ok(
    guardedTip > faceUnit * 0.3,
    `the guard should cut an excursion far outside the crown shell (tip ${guardedTip} from the landing)`
  );
});

test('Bridge guard: on the crown, only points near attached hair are exempt, not points near detached hair (#5)', () => {
  const groom = traceRawGroom();
  const { surface, volume, semantics } = groom;
  const faceUnit = semantics.faceUnit;
  const earY = upperEarY(semantics);
  const [cranCx, , cranCz] = semantics.craniumCenter;
  const { strand, root, outward } = posteriorCrownStrand(groom);

  // Landing: a posterior shell sample, still above the ear, about 0.3 face unit below the root
  let land: THREE.Vector3 | null = null;
  for (let i = 0; i < volume.activeSampleIndices.length; i++) {
    if (volume.sampleGroupIds[i] !== 0) continue;
    const s = surface.samples[volume.activeSampleIndices[i]];
    if (s.py < earY + faceUnit * 0.05 || s.pz > cranCz - Math.abs(s.px - cranCx)) continue;
    const score = Math.abs(root.y - s.py - faceUnit * 0.3) + Math.abs(s.px - root.x);
    if (!land || score < Math.abs(root.y - land.y - faceUnit * 0.3) + Math.abs(land.x - root.x)) {
      land = new THREE.Vector3(s.px, s.py, s.pz);
    }
  }
  ok(land, 'expected a posterior shell sample above the ear');

  // A lock floating 0.15 face unit off the back of the shell, then back onto it
  const cloud = structuredClone(groom.raw);
  const P = cloud.pointsPerStrand;
  const offset = outward.clone().multiplyScalar(faceUnit * 0.15);
  setStrandPolyline(
    cloud,
    strand,
    [root, root.clone().add(offset), land.clone().add(offset), land],
    [0, 4, 18, P - 1]
  );
  const key = rootKey(cloud, strand);

  const attachedTip = tipDistance(cleanInteriorMeshStrands(surface, volume, structuredClone(cloud)), key, land);
  ok(attachedTip < faceUnit * 0.1, `a lock floating off attached crown hair should be kept (${attachedTip})`);

  // Same lock when the back of the crown is detached hair, as below a high posterior gather cuff
  const detachedHairMask = new Uint8Array(volume.detachedHairMask!);
  for (let i = 0; i < volume.activeSampleIndices.length; i++) {
    const t = volume.activeSampleIndices[i];
    const s = surface.samples[t];
    if (volume.sampleGroupIds[i] === 0 && s.py >= earY && s.pz < cranCz) detachedHairMask[t] = 1;
  }
  const detachedTip = tipDistance(
    cleanInteriorMeshStrands(surface, { ...volume, detachedHairMask }, cloud),
    key,
    land
  );
  ok(
    detachedTip > faceUnit * 0.1,
    `the guard should cut a bridge across open air to detached crown hair (tip ${detachedTip} from the landing)`
  );
});

test('Bridge guard: a lock floating off attached crown hair that jumps straight onto detached hair is cut (#5)', () => {
  const groom = traceRawGroom();
  const { surface, volume, semantics } = groom;
  const faceUnit = semantics.faceUnit;
  const land = lowestPosteriorDetachedSample(groom);
  const { strand, root, outward } = posteriorCrownStrand(groom);
  const cloud = structuredClone(groom.raw);
  const P = cloud.pointsPerStrand;

  // Floating 0.15 face unit off the back of the attached shell at root height (within the
  // cranial-dome exemption), then a single segment straight onto the detached sheet
  const offset = outward.clone().multiplyScalar(faceUnit * 0.15);
  const sideways = new THREE.Vector3(-outward.z, 0, outward.x).multiplyScalar(faceUnit * 0.15);
  const rootOut = root.clone().add(offset);
  setStrandPolyline(
    cloud,
    strand,
    [root, rootOut, rootOut.clone().add(sideways), land],
    [0, 4, P - 2, P - 1]
  );
  const key = rootKey(cloud, strand);

  const unguardedTip = tipDistance(cleanWithoutBridgeGuard(groom, structuredClone(cloud)), key, land);
  ok(unguardedTip < faceUnit * 0.1, `without the guard the strand should still land on the sheet (${unguardedTip})`);
  const guardedTip = tipDistance(cleanInteriorMeshStrands(surface, volume, cloud), key, land);
  ok(
    guardedTip > faceUnit * 0.3,
    `the guard should cut a jump from attached crown hair onto detached hair (tip ${guardedTip} from the landing)`
  );
});
