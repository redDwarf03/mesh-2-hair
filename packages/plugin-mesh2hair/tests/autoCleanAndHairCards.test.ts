// Run with `bun test` from the workspace root.
import { equal, ok } from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import {
  ChaosHairSimulator,
  Mesh2HairPipeline,
  applyPresetToConfig,
  cleanInteriorMeshStrands,
  createDefaultChaosPhysicsConfig,
  createDefaultGroomExportTransform,
  createDefaultPipelineConfig,
  createDefaultReferenceOverlayAdjustment,
  createGroomExportFilter,
  createMaskedHairCardsPreviewMaterial,
  decodePngToRgba,
  encodeRgbaToPng,
  inspectHairCardsGlbBytes,
  parseHairCardsGlbToThreeGroup,
  type TracedStrandCloud,
} from '../src/mesh2hair';
import {
  createProjectDocumentV1,
  parseProjectFromJsonString,
  serializeProjectToJsonString,
} from '../src/projectPersistence';

const CHROMA_GREEN = 0x16e038;
const HAIR_CHESTNUT = 0x7c3f1c;
const CUFF_CYAN = 0x14c6de;

function addMeshPart(
  group: THREE.Group,
  disposables: { dispose: () => void }[],
  geo: THREE.BufferGeometry,
  colorHex: number,
  pos: [number, number, number] = [0, 0, 0],
  scale: [number, number, number] = [1, 1, 1],
  rotX = 0
): THREE.Mesh {
  const g = geo.clone();
  g.scale(scale[0], scale[1], scale[2]);
  if (rotX !== 0) g.rotateX(rotX);
  g.translate(pos[0], pos[1], pos[2]);
  g.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    roughness: 0.65,
  });
  const mesh = new THREE.Mesh(g, mat);
  group.add(mesh);
  disposables.push(geo, g, mat);
  return mesh;
}

/**
 * Builds a green chroma-keyed bust with wide lateral shoulders (to stress-test posterior `-Z`
 * torso/neck depth clamping), anatomical head/ears/nose/neck, and a scalp hair cap.
 */
function createBaseShoulderBust(): {
  group: THREE.Group;
  disposables: { dispose: () => void }[];
} {
  const group = new THREE.Group();
  const disposables: { dispose: () => void }[] = [];

  // Cranium centered at Y = 1.62 m
  addMeshPart(
    group,
    disposables,
    new THREE.SphereGeometry(0.108, 36, 28),
    CHROMA_GREEN,
    [0, 1.62, 0],
    [0.92, 1.12, 1.0]
  );
  // Neck column (Y = 1.38..1.54, Z = -0.014, radius ~ 0.052..0.060)
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.05, 0.058, 0.17, 24, 6),
    CHROMA_GREEN,
    [0, 1.455, -0.014]
  );
  // Wide lateral shoulders / upper chest bust (wide X = ±0.21 m, flat AP Z = 0.085 m)
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.18, 0.21, 0.16, 32, 6),
    CHROMA_GREEN,
    [0, 1.3, -0.01],
    [1.05, 1.0, 0.44]
  );
  // Nose (+Z) & bilateral ears
  addMeshPart(
    group,
    disposables,
    new THREE.ConeGeometry(0.02, 0.042, 12),
    CHROMA_GREEN,
    [0, 1.6, 0.116],
    [0.85, 1.0, 1.15]
  );
  addMeshPart(
    group,
    disposables,
    new THREE.SphereGeometry(0.022, 12, 10),
    CHROMA_GREEN,
    [-0.103, 1.605, -0.01],
    [0.45, 1.1, 0.7]
  );
  addMeshPart(
    group,
    disposables,
    new THREE.SphereGeometry(0.022, 12, 10),
    CHROMA_GREEN,
    [0.103, 1.605, -0.01],
    [0.45, 1.1, 0.7]
  );

  // Attached cranial scalp hair cap leaving forehead and ear pinnae exposed
  const scalpGeo = new THREE.SphereGeometry(
    0.118,
    38,
    28,
    0,
    Math.PI * 2,
    0,
    Math.PI * 0.68
  );
  const sPos = scalpGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < sPos.count; i++) {
    const vx = sPos.getX(i) * 0.95;
    let vy = sPos.getY(i) * 1.13;
    const vz = sPos.getZ(i) * 1.03;
    if (vz > 0.032 && vy < 0.054) vy = 0.054 + (vy - 0.054) * 0.18;
    if (Math.abs(vx) > 0.086 && Math.abs(vz + 0.01) < 0.04 && vy < 0.02) {
      vy = 0.022;
    }
    sPos.setXYZ(i, vx, vy + 1.624, vz - 0.006);
  }
  addMeshPart(group, disposables, scalpGeo, HAIR_CHESTNUT);

  return { group, disposables };
}

/**
 * Single rear chestnut plait with clear open-air neck gap (`Z ~ -0.148` vs neck back `Z ~ -0.072`),
 * alternating woven lobes, two rigid cyan cuffs (`Y = 1.46` and `Y = 1.31`), and a full lower brush.
 */
function buildSinglePlaitTwoCyanCuffsBust(): {
  group: THREE.Group;
  upperCuffY: number;
  lowerCuffY: number;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const upperCuffY = 1.46;
  const lowerCuffY = 1.31;

  // Closed 3D braided plait tube arching out from high occiput (Y = 1.57, Z = -0.116)
  // across clear open neck air (`Z = -0.148`) through upper cuff, woven mid-plait, lower cuff, and full brush tip (Y = 1.21)
  const plaitTopY = 1.57;
  const plaitBotY = 1.21;
  const plaitH = plaitTopY - plaitBotY;
  const plaitGeo = new THREE.CylinderGeometry(
    0.032,
    0.026,
    plaitH,
    24,
    44,
    false
  );
  const pPos = plaitGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pPos.count; i++) {
    let x = pPos.getX(i);
    const yLocal = pPos.getY(i);
    let z = pPos.getZ(i);
    const yWorld = yLocal + (plaitTopY + plaitBotY) * 0.5;
    const t = (plaitTopY - yWorld) / plaitH;

    const dUpper = Math.abs(yWorld - upperCuffY);
    const dLower = Math.abs(yWorld - lowerCuffY);
    const cuffPinch =
      1 -
      0.24 * Math.exp(-Math.pow(dUpper / 0.018, 2)) -
      0.26 * Math.exp(-Math.pow(dLower / 0.018, 2));
    const lobeWave = 1 + 0.14 * Math.sin(t * Math.PI * 12);
    const brushFlare =
      yWorld < lowerCuffY
        ? 1 +
          0.35 *
            Math.sin(
              ((lowerCuffY - yWorld) / (lowerCuffY - plaitBotY)) * Math.PI
            )
        : 1;

    x =
      x * cuffPinch * lobeWave * brushFlare +
      0.004 * Math.sin(t * Math.PI * 10);
    const centerZ =
      -0.116 - 0.036 * Math.sin(Math.min(1, t * 1.35) * Math.PI * 0.82);
    z = z * cuffPinch * brushFlare + centerZ;
    pPos.setXYZ(i, x, yWorld, z);
  }
  addMeshPart(group, disposables, plaitGeo, HAIR_CHESTNUT);

  // Two rigid cyan cuffs (`CUFF_CYAN`) wrapping the plait at `upperCuffY` and `lowerCuffY`
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.031, 0.031, 0.024, 22, 3, false),
    CUFF_CYAN,
    [0, upperCuffY, -0.147]
  );
  addMeshPart(
    group,
    disposables,
    new THREE.CylinderGeometry(0.028, 0.028, 0.024, 22, 3, false),
    CUFF_CYAN,
    [0, lowerCuffY, -0.149]
  );

  group.updateMatrixWorld(true);
  return {
    group,
    upperCuffY,
    lowerCuffY,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Real-GLB single-shell Tripo braided bust:
 * - One continuous welded mesh for the entire S-woven plait AND both cyan cuffs (no separate inner hair cylinder inside cuffs!),
 * - Bilinear UV-seam green bleed (`G > max(R, B)`) along the chestnut-to-cyan transition rings at both cuffs,
 * - Small isolated green chroma-spill patches on the `+Z` neck-facing inner wall of the mid-plait between cuffs.
 */
function buildSingleShellBleedSWeavePlaitBust(): {
  group: THREE.Group;
  upperCuffY: number;
  lowerCuffY: number;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const upperCuffY = 1.46;
  const lowerCuffY = 1.31;
  const plaitTopY = 1.575;
  const plaitBotY = 1.205;
  const plaitH = plaitTopY - plaitBotY;

  const radialSegs = 26;
  const heightSegs = 72;
  const shellGeo = new THREE.CylinderGeometry(
    0.032,
    0.025,
    plaitH,
    radialSegs,
    heightSegs,
    false
  );
  const pPos = shellGeo.getAttribute('position') as THREE.BufferAttribute;
  const uvs = new Float32Array(pPos.count * 2);

  for (let i = 0; i < pPos.count; i++) {
    let x = pPos.getX(i);
    const yLocal = pPos.getY(i);
    let z = pPos.getZ(i);
    const yWorld = yLocal + (plaitTopY + plaitBotY) * 0.5;
    const t = (plaitTopY - yWorld) / plaitH;
    const radialAngle = Math.atan2(z, x);

    const dUpper = Math.abs(yWorld - upperCuffY);
    const dLower = Math.abs(yWorld - lowerCuffY);
    const inUpperCuff = dUpper <= 0.0115;
    const inLowerCuff = dLower <= 0.0115;

    // Single-shell waist pinch at cuffs + alternating S-woven lobes between cuffs
    const cuffPinch =
      1 -
      0.27 * Math.exp(-Math.pow(dUpper / 0.017, 2)) -
      0.29 * Math.exp(-Math.pow(dLower / 0.017, 2));
    const lobeWave =
      inUpperCuff || inLowerCuff
        ? 1.04
        : 1 + 0.19 * Math.sin(t * Math.PI * 13 + Math.sin(radialAngle * 2) * 0.5);
    const brushFlare =
      yWorld < lowerCuffY - 0.012
        ? 1 +
          0.38 *
            Math.sin(
              Math.min(
                1,
                (lowerCuffY - 0.012 - yWorld) / (lowerCuffY - 0.012 - plaitBotY)
              ) * Math.PI
            )
        : 1;

    const sCurveX = 0.011 * Math.sin(t * Math.PI * 6.5);
    const centerZ =
      -0.115 -
      0.038 * Math.sin(Math.min(1, t * 1.32) * Math.PI * 0.82) +
      0.006 * Math.cos(t * Math.PI * 8.0);

    x = x * cuffPinch * lobeWave * brushFlare + sCurveX;
    z = z * cuffPinch * (0.92 + 0.08 * lobeWave) * brushFlare + centerZ;
    pPos.setXYZ(i, x, yWorld, z);

    // Explicit cylindrical UV mapping (`u` wraps radial angle, `v` spans plaitBotY..plaitTopY)
    const uCoord = (radialAngle + Math.PI) / (Math.PI * 2);
    const vCoord = Math.min(0.999, Math.max(0.001, (yWorld - plaitBotY) / plaitH));
    uvs[i * 2] = uCoord;
    uvs[i * 2 + 1] = vCoord;
  }

  // Paint a 256x256 RGBA UV DataTexture replicating real 4K UV-textured Tripo GLBs:
  // chestnut plait, two cyan cuff bands, brown+cyan green-bleed UV seam rows, and isolated `+Z` inner chroma-spill patches
  const texSize = 256;
  const texData = new Uint8Array(texSize * texSize * 4);
  for (let py = 0; py < texSize; py++) {
    const v = py / (texSize - 1);
    const yWorld = plaitBotY + v * plaitH;
    const dUpper = Math.abs(yWorld - upperCuffY);
    const dLower = Math.abs(yWorld - lowerCuffY);
    const inCuff = dUpper <= 0.0115 || dLower <= 0.0115;
    const inSeamBleed =
      !inCuff && (dUpper <= 0.0175 || dLower <= 0.0175);

    for (let px = 0; px < texSize; px++) {
      const u = px / (texSize - 1);
      const radialAngle = u * Math.PI * 2 - Math.PI;
      // `+Z` neck-facing inner wall corresponds to `radialAngle` near `+PI/2` (`sin(radialAngle) > 0.85`)
      const inInnerSpillPatch =
        Math.sin(radialAngle) > 0.86 &&
        ((yWorld > 1.386 && yWorld < 1.401) ||
          (yWorld > 1.346 && yWorld < 1.358));

      let r = 0x7c;
      let g = 0x3f;
      let b = 0x1c;
      if (inCuff) {
        r = 0x14;
        g = 0xc6;
        b = 0xde;
      } else if (inSeamBleed) {
        r = 0x32;
        g = 0xa8;
        b = 0x42;
      } else if (inInnerSpillPatch) {
        r = 0x2d;
        g = 0xb0;
        b = 0x3b;
      }

      const pIdx = (py * texSize + px) * 4;
      texData[pIdx] = r;
      texData[pIdx + 1] = g;
      texData[pIdx + 2] = b;
      texData[pIdx + 3] = 255;
    }
  }

  const shellTex = new THREE.DataTexture(texData, texSize, texSize);
  shellTex.colorSpace = THREE.SRGBColorSpace;
  shellTex.flipY = false;
  shellTex.needsUpdate = true;

  shellGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  shellGeo.computeVertexNormals();
  const shellMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: shellTex,
    roughness: 0.65,
  });
  const shellMesh = new THREE.Mesh(shellGeo, shellMat);
  group.add(shellMesh);
  disposables.push(shellGeo, shellTex, shellMat);

  group.updateMatrixWorld(true);
  return {
    group,
    upperCuffY,
    lowerCuffY,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Twin tails bust: two closed 3D hanging tails on left and right (`X = ±0.125`, `Z = -0.065`)
 * draping from `Y = 1.585` down to `Y = 1.23` with open air between each tail and the neck.
 */
function buildTwinTailsBust(): {
  group: THREE.Group;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const topY = 1.585;
  const botY = 1.23;
  const h = topY - botY;

  for (const side of [-1, 1] as const) {
    const tailGeo = new THREE.CylinderGeometry(0.03, 0.018, h, 22, 36, false);
    const pos = tailGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      const yWorld = pos.getY(i) + (topY + botY) * 0.5;
      let z = pos.getZ(i);
      const t = (topY - yWorld) / h;
      const archOut = Math.sin(Math.min(1, t * 1.2) * Math.PI * 0.78);
      x += side * (0.102 + 0.034 * archOut);
      z += -0.055 - 0.022 * archOut;
      pos.setXYZ(i, x, yWorld, z);
    }
    addMeshPart(group, disposables, tailGeo, HAIR_CHESTNUT);
  }

  group.updateMatrixWorld(true);
  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Long thick draped back locks (closed 3D hair curtain behind occiput, neck, and upper back)
 * reproducing the Female Long Locks thick back-volume geometry.
 */
function buildThickDrapedBackLocksBust(): {
  group: THREE.Group;
  dispose: () => void;
} {
  const { group, disposables } = createBaseShoulderBust();
  const topY = 1.61;
  const botY = 1.24;
  const h = topY - botY;

  const curtainGeo = new THREE.BoxGeometry(0.21, h, 0.068, 26, 34, 10);
  const pos = curtainGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    const yWorld = pos.getY(i) + (topY + botY) * 0.5;
    let z = pos.getZ(i);
    const t = (topY - yWorld) / h;
    const curveZ =
      -0.112 - 0.026 * Math.sin(t * Math.PI * 0.85) + 0.22 * (x * x);
    x *= 1 + 0.1 * t;
    z += curveZ;
    pos.setXYZ(i, x, yWorld, z);
  }
  addMeshPart(group, disposables, curtainGeo, HAIR_CHESTNUT);

  group.updateMatrixWorld(true);
  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Builds a topology-compatible procedural MetaHuman-like LOD0 head mesh in either meters (`unitScale = 1`)
 * or centimeters (`unitScale = 100`) to test fitted Hair Cards `.GLB` scale roundtrip.
 */
function buildCompatibleLod0Head(opts: {
  unitScale: number;
  cranialScale?: [number, number, number];
  worldOffsetMeters?: [number, number, number];
}): {
  group: THREE.Group;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  dispose: () => void;
} {
  const u = opts.unitScale;
  const [sx, sy, sz] = opts.cranialScale ?? [1, 1, 1];
  const [ox, oy, oz] = opts.worldOffsetMeters ?? [0, 1.62, 0];

  const geo = new THREE.SphereGeometry(1, 36, 28);
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const minB: [number, number, number] = [Infinity, Infinity, Infinity];
  const maxB: [number, number, number] = [-Infinity, -Infinity, -Infinity];

  for (let i = 0; i < pos.count; i++) {
    const ux = pos.getX(i);
    const uy = pos.getY(i);
    const uz = pos.getZ(i);

    let x = ux * 0.095 * sx;
    let y = uy * 0.118 * sy;
    let z = uz * 0.104 * sz;

    if (
      Math.abs(ux) > 0.82 &&
      uy > -0.34 &&
      uy < 0.05 &&
      uz > -0.25 &&
      uz < 0.08
    ) {
      const ew =
        Math.exp(-Math.pow((uy + 0.16) / 0.15, 2)) *
        Math.exp(-Math.pow((uz + 0.08) / 0.11, 2));
      x += Math.sign(ux) * 0.016 * sx * ew;
    }
    if (Math.abs(ux) < 0.22 && uy > -0.25 && uy < 0.08 && uz > 0.82) {
      z += 0.018 * sz * (1 - Math.abs(ux) / 0.22);
    }

    const wx = (x + ox) * u;
    const wy = (y + oy) * u;
    const wz = (z + oz) * u;
    pos.setXYZ(i, wx, wy, wz);

    if (wx < minB[0]) minB[0] = wx;
    if (wy < minB[1]) minB[1] = wy;
    if (wz < minB[2]) minB[2] = wz;
    if (wx > maxB[0]) maxB[0] = wx;
    if (wy > maxB[1]) maxB[1] = wy;
    if (wz > maxB[2]) maxB[2] = wz;
  }
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({ color: 0xb5bcc6 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'Head_LOD0';
  const group = new THREE.Group();
  group.add(mesh);
  group.updateMatrixWorld(true);

  return {
    group,
    boundsMin: minB,
    boundsMax: maxB,
    dispose: () => {
      geo.dispose();
      mat.dispose();
    },
  };
}

function countActiveStrandsAndBandPoints(
  cloud: TracedStrandCloud,
  predicate: (x: number, y: number, z: number) => boolean
): { activeStrands: number; matchingPoints: number } {
  const P = cloud.pointsPerStrand;
  let activeStrands = 0;
  let matchingPoints = 0;
  for (let s = 0; s < cloud.strandCount; s++) {
    if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
    activeStrands++;
    const base = s * P * 3;
    for (let p = 0; p < P; p++) {
      const idx = base + p * 3;
      if (
        predicate(
          cloud.positions[idx],
          cloud.positions[idx + 1],
          cloud.positions[idx + 2]
        )
      ) {
        matchingPoints++;
      }
    }
  }
  return { activeStrands, matchingPoints };
}

function appendSyntheticStrands(
  base: TracedStrandCloud,
  extraPolylines: { points: Float32Array; markerId: number }[]
): TracedStrandCloud {
  const P = base.pointsPerStrand;
  const oldN = base.strandCount;
  const addN = extraPolylines.length;
  const totalN = oldN + addN;

  const growVec3 = (src: Float32Array) => {
    const out = new Float32Array(totalN * P * 3);
    out.set(src);
    return out;
  };

  const positions = growVec3(base.positions);
  const tangents = growVec3(base.tangents);
  const sideVectors = growVec3(base.sideVectors);
  const fiberNormals = growVec3(base.fiberNormals);
  const proxyNormals = growVec3(base.proxyNormals);
  const colors = growVec3(base.colors);
  const pointMeta = growVec3(base.pointMeta);

  const strandGroupIds = new Uint8Array(totalN);
  strandGroupIds.set(base.strandGroupIds);
  const strandGuideFlags = new Uint8Array(totalN);
  strandGuideFlags.set(base.strandGuideFlags);
  const strandWidthScales = new Float32Array(totalN);
  if (base.strandWidthScales) {
    strandWidthScales.set(base.strandWidthScales);
  } else {
    strandWidthScales.fill(1, 0, oldN);
  }
  const strandActive = new Uint8Array(totalN);
  if (base.strandActive) {
    strandActive.set(base.strandActive);
  } else {
    strandActive.fill(1, 0, oldN);
  }

  for (let i = 0; i < addN; i++) {
    const s = oldN + i;
    const poly = extraPolylines[i].points;
    const marker = extraPolylines[i].markerId;
    positions.set(poly, s * P * 3);
    colors.fill(0.45, s * P * 3, (s + 1) * P * 3);
    for (let p = 0; p < P; p++) {
      const idx = (s * P + p) * 3;
      const pPrev = Math.max(0, p - 1) * 3;
      const pNext = Math.min(P - 1, p + 1) * 3;
      let tx = poly[pNext] - poly[pPrev];
      let ty = poly[pNext + 1] - poly[pPrev + 1];
      let tz = poly[pNext + 2] - poly[pPrev + 2];
      const tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;
      tangents[idx] = tx;
      tangents[idx + 1] = ty;
      tangents[idx + 2] = tz;
      sideVectors[idx] = 1;
      fiberNormals[idx + 2] = -1;
      proxyNormals[idx + 2] = -1;
      pointMeta[idx] = marker;
      pointMeta[idx + 1] = -1;
      pointMeta[idx + 2] = 1;
    }
    strandGroupIds[s] = 0;
    strandGuideFlags[s] = 0;
    strandWidthScales[s] = 1;
    strandActive[s] = 1;
  }

  return {
    strandCount: totalN,
    pointsPerStrand: P,
    resolvedGenerationMethod: base.resolvedGenerationMethod,
    positions,
    tangents,
    sideVectors,
    fiberNormals,
    proxyNormals,
    colors,
    pointMeta,
    strandGroupIds,
    strandGuideFlags,
    strandWidthScales,
    strandActive,
  };
}

function hasStrandWithMarker(
  cloud: TracedStrandCloud,
  markerId: number
): boolean {
  const P = cloud.pointsPerStrand;
  for (let s = 0; s < cloud.strandCount; s++) {
    if (cloud.strandActive && cloud.strandActive[s] === 0) continue;
    if (Math.abs(cloud.pointMeta[s * P * 3] - markerId) < 1e-3) {
      return true;
    }
  }
  return false;
}

test(
  'Auto-Clean: Dense Braids 7200 single plait preserves braid between two cyan cuffs & lower brush while removing open-air neck bridges and hollow throat strands',
  { timeout: 25000 },
  () => {
    const bust = buildSinglePlaitTwoCyanCuffsBust();
    try {
      const cfgOff = applyPresetToConfig(
        createDefaultPipelineConfig(),
        'braided'
      );
      cfgOff.segmentation.useAccessoryKey = true;
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 7200;
      cfgOff.trace.segments = 16;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'single-plait-cyan-cuffs.glb');
      const outOff = pipelineOff.run(cfgOff);

      // Verify both cyan cuffs were keyed as rigid cuff anchors (`zId === -2`)
      ok(
        (outOff.volume.cuffAnchors?.length ?? 0) >= 2,
        `expected >= 2 keyed cyan cuff anchors, got ${outOff.volume.cuffAnchors?.length ?? 0}`
      );

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'single-plait-cyan-cuffs.glb');
      const outOn = pipelineOn.run(cfgOn);

      // Convert world coordinates into normalized pipeline units (`p_norm = (p_world + offset) * scale`)
      const off = outOff.surface.normalizationOffset;
      const sc = outOff.surface.normalizationScale;
      const normY = (worldY: number) => (worldY + off[1]) * sc;
      const normZ = (worldZ: number) => (worldZ + off[2]) * sc;

      const upperCuffNormY = normY(bust.upperCuffY);
      const lowerCuffNormY = normY(bust.lowerCuffY);
      const plaitRearThresholdZ = normZ(-0.095);

      const betweenCuffsOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );
      const betweenCuffsOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );

      const lowerBrushOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );
      const lowerBrushOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );

      ok(
        betweenCuffsOff.matchingPoints > 400,
        `expected substantial braid coverage between the two cyan cuffs before Auto-Clean, got ${betweenCuffsOff.matchingPoints} points`
      );

      const totalRetention =
        betweenCuffsOn.activeStrands /
        Math.max(1, betweenCuffsOff.activeStrands);
      const midCuffRetention =
        betweenCuffsOn.matchingPoints /
        Math.max(1, betweenCuffsOff.matchingPoints);
      const brushRetention =
        lowerBrushOn.matchingPoints /
        Math.max(1, lowerBrushOff.matchingPoints);

      ok(
        totalRetention >= 0.92,
        `Auto-Clean must not collapse Dense Braids 7200 strand count (expected >= 92% retention, got ${(totalRetention * 100).toFixed(1)}%: ${betweenCuffsOff.activeStrands} -> ${betweenCuffsOn.activeStrands})`
      );
      ok(
        midCuffRetention >= 0.92,
        `Braid must NOT vanish between the two cyan cuffs (expected >= 92% retention, got ${(midCuffRetention * 100).toFixed(1)}%: ${betweenCuffsOff.matchingPoints} -> ${betweenCuffsOn.matchingPoints})`
      );
      ok(
        brushRetention >= 0.9,
        `Lower plait brush below bottom cuff must remain full (expected >= 90% retention, got ${(brushRetention * 100).toFixed(1)}%)`
      );

      // Inject explicit horizontal open-air NECK BRIDGES (attached nape -> empty neck air -> detached plait),
      // an valid control strand inside the mid-plait between the cyan cuffs, AND an impossible strand
      // deep inside the hollow green neck/throat cylinder, and verify Auto-Clean removes the defects!
      const P = outOff.strands.pointsPerStrand;
      const normPt = (
        wx: number,
        wy: number,
        wz: number
      ): [number, number, number] => [
        (wx + off[0]) * sc,
        (wy + off[1]) * sc,
        (wz + off[2]) * sc,
      ];

      const makeLinearPolyline = (
        a: [number, number, number],
        b: [number, number, number]
      ): Float32Array => {
        const arr = new Float32Array(P * 3);
        for (let p = 0; p < P; p++) {
          const t = p / (P - 1);
          arr[p * 3] = a[0] + (b[0] - a[0]) * t;
          arr[p * 3 + 1] = a[1] + (b[1] - a[1]) * t;
          arr[p * 3 + 2] = a[2] + (b[2] - a[2]) * t;
        }
        return arr;
      };

      // 1) Horizontal neck bridge from attached scalp hair (`Y = 1.56, Z = -0.075`) across open neck air onto mid-plait (`Y = 1.41, Z = -0.148`)
      const neckBridge1 = makeLinearPolyline(
        normPt(0.01, 1.56, -0.075),
        normPt(0.0, 1.41, -0.148)
      );
      // 2) Diagonal temple/ear-to-plait open-air bridge (`X = 0.088, Y = 1.58, Z = -0.02` -> `X = 0.0, Y = 1.38, Z = -0.148`)
      const neckBridge2 = makeLinearPolyline(
        normPt(0.088, 1.58, -0.02),
        normPt(0.0, 1.38, -0.148)
      );
      // 3) Impossible interior strand running straight down the hollow green throat/neck axis (`X = 0, Y = 1.52..1.39, Z = -0.014`)
      const throatInteriorStrand = makeLinearPolyline(
        normPt(0.0, 1.52, -0.014),
        normPt(0.0, 1.39, -0.014)
      );
      // 4) Valid hanging braid strand running cleanly inside the mid-plait between the two cyan cuffs (`Y = 1.47..1.30, Z = -0.148`)
      const validMidPlaitStrand = makeLinearPolyline(
        normPt(0.0, 1.47, -0.148),
        normPt(0.0, 1.3, -0.148)
      );

      const polluted = appendSyntheticStrands(outOff.strands, [
        { points: neckBridge1, markerId: -101 },
        { points: neckBridge2, markerId: -102 },
        { points: throatInteriorStrand, markerId: -103 },
        { points: validMidPlaitStrand, markerId: -104 },
      ]);
      const cleaned = cleanInteriorMeshStrands(
        outOff.surface,
        outOff.volume,
        polluted
      );

      equal(
        hasStrandWithMarker(cleaned, -101),
        false,
        'horizontal nape-to-braid open-air neck bridge must be culled'
      );
      equal(
        hasStrandWithMarker(cleaned, -102),
        false,
        'diagonal temple-to-braid open-air bridge must be culled'
      );
      equal(
        hasStrandWithMarker(cleaned, -103),
        false,
        'impossible strand inside hollow throat/neck skin cavity must be culled'
      );
      equal(
        hasStrandWithMarker(cleaned, -104),
        true,
        'valid braid strand running inside the plait between the cyan cuffs must be preserved'
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Auto-Clean: Real single-shell welded S-woven plait with brown+cyan UV-seam green bleed & inner chroma spill preserves full braid between cuffs (no stub truncation to threads)',
  { timeout: 25000 },
  () => {
    const bust = buildSingleShellBleedSWeavePlaitBust();
    try {
      const cfgOff = applyPresetToConfig(
        createDefaultPipelineConfig(),
        'braided'
      );
      cfgOff.segmentation.useAccessoryKey = true;
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 7200;
      cfgOff.trace.segments = 16;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'tripo-single-shell-bleed-plait.glb');
      const outOff = pipelineOff.run(cfgOff);

      ok(
        (outOff.volume.cuffAnchors?.length ?? 0) >= 2,
        `expected >= 2 cyan cuff anchors on single-shell welded plait, got ${outOff.volume.cuffAnchors?.length ?? 0}`
      );

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'tripo-single-shell-bleed-plait.glb');
      const outOn = pipelineOn.run(cfgOn);

      const off = outOff.surface.normalizationOffset;
      const sc = outOff.surface.normalizationScale;
      const normY = (worldY: number) => (worldY + off[1]) * sc;
      const normZ = (worldZ: number) => (worldZ + off[2]) * sc;

      const upperCuffNormY = normY(bust.upperCuffY);
      const lowerCuffNormY = normY(bust.lowerCuffY);
      const plaitRearThresholdZ = normZ(-0.095);

      const betweenCuffsOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );
      const betweenCuffsOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) =>
          z < plaitRearThresholdZ &&
          y <= upperCuffNormY &&
          y >= lowerCuffNormY
      );

      const lowerBrushOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );
      const lowerBrushOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, y, z) => z < plaitRearThresholdZ && y < lowerCuffNormY
      );

      ok(
        betweenCuffsOff.matchingPoints > 400,
        `expected substantial single-shell braid coverage between cuffs before Auto-Clean, got ${betweenCuffsOff.matchingPoints}`
      );

      const totalRetention =
        betweenCuffsOn.activeStrands /
        Math.max(1, betweenCuffsOff.activeStrands);
      const midCuffRetention =
        betweenCuffsOn.matchingPoints /
        Math.max(1, betweenCuffsOff.matchingPoints);
      const brushRetention =
        lowerBrushOn.matchingPoints /
        Math.max(1, lowerBrushOff.matchingPoints);

      ok(
        totalRetention >= 0.92,
        `Single-shell welded plait must retain >= 92% active strands (got ${(totalRetention * 100).toFixed(1)}%: ${betweenCuffsOff.activeStrands} -> ${betweenCuffsOn.activeStrands})`
      );
      ok(
        midCuffRetention >= 0.92,
        `Single-shell welded plait must NOT truncate braid into scalp stubs leaving only threads between cuffs (expected >= 92% mid-cuff point retention, got ${(midCuffRetention * 100).toFixed(1)}%: ${betweenCuffsOff.matchingPoints} -> ${betweenCuffsOn.matchingPoints})`
      );
      ok(
        brushRetention >= 0.9,
        `Single-shell welded plait lower brush must remain full (expected >= 90% retention, got ${(brushRetention * 100).toFixed(1)}%: ${lowerBrushOff.matchingPoints} -> ${lowerBrushOn.matchingPoints})`
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Auto-Clean: Twin Tails preserves continuous left and right hanging tails without mid-tail gaps while removing cross-gap bridges',
  { timeout: 25000 },
  () => {
    const bust = buildTwinTailsBust();
    try {
      const cfgOff = createDefaultPipelineConfig();
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 5400;
      cfgOff.trace.segments = 16;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'twin-tails.glb');
      const outOff = pipelineOff.run(cfgOff);

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'twin-tails.glb');
      const outOn = pipelineOn.run(cfgOn);

      const off = outOff.surface.normalizationOffset;
      const sc = outOff.surface.normalizationScale;
      const normX = (wx: number) => (wx + off[0]) * sc;
      const normY = (wy: number) => (wy + off[1]) * sc;

      const totalOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        () => true
      ).activeStrands;
      const totalOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        () => true
      ).activeStrands;
      const retention = totalOn / Math.max(1, totalOff);

      ok(
        retention >= 0.92,
        `Auto-Clean must not collapse Twin Tails strand count (expected >= 92% retention, got ${(retention * 100).toFixed(1)}%: ${totalOff} -> ${totalOn})`
      );

      // Check 6 vertical Y slices along BOTH left (`X < -0.07 m`) and right (`X > +0.07 m`) tails for zero gaps
      const bandTopM = 1.56;
      const bandBotM = 1.26;
      const numBands = 6;
      const stepM = (bandTopM - bandBotM) / numBands;

      for (const side of [-1, 1] as const) {
        for (let b = 0; b < numBands; b++) {
          const yHi = normY(bandTopM - b * stepM);
          const yLo = normY(bandTopM - (b + 1) * stepM);
          const xThresh = normX(side * 0.07);

          const offBand = countActiveStrandsAndBandPoints(
            outOff.strands,
            (x, y) =>
              (side < 0 ? x < xThresh : x > xThresh) && y <= yHi && y >= yLo
          ).matchingPoints;
          const onBand = countActiveStrandsAndBandPoints(
            outOn.strands,
            (x, y) =>
              (side < 0 ? x < xThresh : x > xThresh) && y <= yHi && y >= yLo
          ).matchingPoints;

          if (offBand >= 25) {
            const bandRetention = onBand / offBand;
            ok(
              bandRetention >= 0.88,
              `Twin tail (${side < 0 ? 'left' : 'right'}) band ${b} must have zero gaps (expected >= 88% retention, got ${(bandRetention * 100).toFixed(1)}%: ${offBand} -> ${onBand})`
            );
          }
        }
      }

      // Inject an open-air bridge jumping horizontally from the left tail across empty air behind the neck to the right tail
      const P = outOff.strands.pointsPerStrand;
      const bridge = new Float32Array(P * 3);
      for (let p = 0; p < P; p++) {
        const t = p / (P - 1);
        const wx = -0.13 + 0.26 * t;
        const wy = 1.4;
        const wz = -0.075;
        bridge[p * 3] = (wx + off[0]) * sc;
        bridge[p * 3 + 1] = (wy + off[1]) * sc;
        bridge[p * 3 + 2] = (wz + off[2]) * sc;
      }
      const polluted = appendSyntheticStrands(outOff.strands, [
        { points: bridge, markerId: -201 },
      ]);
      const cleaned = cleanInteriorMeshStrands(
        outOff.surface,
        outOff.volume,
        polluted
      );
      equal(
        hasStrandWithMarker(cleaned, -201),
        false,
        'cross-tail open-air bridge behind neck must be culled'
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Auto-Clean: Female Long Locks thick draped back curtain retains full rear coverage without a back bald patch',
  { timeout: 25000 },
  () => {
    const bust = buildThickDrapedBackLocksBust();
    try {
      const cfgOff = createDefaultPipelineConfig();
      cfgOff.trace.generationMethod = 'macroLocks';
      cfgOff.trace.strandCount = 4800;
      cfgOff.trace.underfillRefinement = 1.0;
      cfgOff.geometry.strandWidth = 0.007;
      cfgOff.trace.autoCleanInterior = false;

      const pipelineOff = new Mesh2HairPipeline();
      pipelineOff.setSource(bust.group, 'female-long-locks.glb');
      const outOff = pipelineOff.run(cfgOff);

      const cfgOn = structuredClone(cfgOff);
      cfgOn.trace.autoCleanInterior = true;
      const pipelineOn = new Mesh2HairPipeline();
      pipelineOn.setSource(bust.group, 'female-long-locks.glb');
      const outOn = pipelineOn.run(cfgOn);

      const rearZThresh =
        outOff.volume.semantics.craniumCenter[2] -
        outOff.volume.semantics.craniumRadii[2] * 0.45;
      const rearOff = countActiveStrandsAndBandPoints(
        outOff.strands,
        (_x, _y, z) => z < rearZThresh
      );
      const rearOn = countActiveStrandsAndBandPoints(
        outOn.strands,
        (_x, _y, z) => z < rearZThresh
      );

      const rearRetention =
        rearOn.matchingPoints / Math.max(1, rearOff.matchingPoints);
      ok(
        rearRetention >= 0.92,
        `Thick draped back hair curtain must not develop a back bald patch with Auto-Clean ON (expected >= 92% rear point retention, got ${(rearRetention * 100).toFixed(1)}%: ${rearOff.matchingPoints} -> ${rearOn.matchingPoints})`
      );
    } finally {
      bust.dispose();
    }
  }
);

test(
  'Hair Cards Export: clusters strands by lock and flow into tapered strips, bakes lossless Color+Alpha/Alpha/Flow/Depth PNG atlases, roundtrips masked .GLB into Three.js preview, and keeps 1:1 fitted Target Head scale',
  { timeout: 30000 },
  () => {
    // 1. Direct lossless PNG codec roundtrip validation
    const sampleW = 23;
    const sampleH = 19;
    const sampleRgba = new Uint8Array(sampleW * sampleH * 4);
    for (let i = 0; i < sampleRgba.length; i += 4) {
      sampleRgba[i] = (i * 37) & 0xff;
      sampleRgba[i + 1] = (i * 73 + 19) & 0xff;
      sampleRgba[i + 2] = (i * 113 + 91) & 0xff;
      sampleRgba[i + 3] = (i * 53 + 7) & 0xff;
    }
    const encodedPng = encodeRgbaToPng(sampleRgba, sampleW, sampleH);
    const decodedPng = decodePngToRgba(encodedPng);
    equal(decodedPng.width, sampleW);
    equal(decodedPng.height, sampleH);
    equal(decodedPng.rgba.length, sampleRgba.length);
    for (let i = 0; i < sampleRgba.length; i++) {
      equal(decodedPng.rgba[i], sampleRgba[i]);
    }

    // 2. Full pipeline -> LOD0 Reference Head -> fitted Target Head -> Hair Cards .GLB roundtrip
    const bust = buildTwinTailsBust();
    const refHead = buildCompatibleLod0Head({
      unitScale: 1,
      cranialScale: [1, 1, 1],
      worldOffsetMeters: [0, 1.62, 0],
    });
    const destHeadMeters = buildCompatibleLod0Head({
      unitScale: 1,
      cranialScale: [1.05, 1.04, 1.03],
      worldOffsetMeters: [0.08, 1.68, -0.05],
    });
    // Centimeter-authored target head (100x glTF coordinates, e.g. Y ~ 168 cm)
    const destHeadCentimeters = buildCompatibleLod0Head({
      unitScale: 100,
      cranialScale: [1.05, 1.04, 1.03],
      worldOffsetMeters: [0.08, 1.68, -0.05],
    });

    try {
      const cfg = createDefaultPipelineConfig();
      cfg.trace.strandCount = 1600;
      cfg.trace.segments = 14;

      const pipeline = new Mesh2HairPipeline();
      pipeline.setSource(bust.group, 'twin-tails-cards.glb');
      pipeline.run(cfg);

      const refSurf = pipeline.setReferenceHead(
        refHead.group,
        'ref-metahuman-lod0.glb'
      );
      ok(refSurf !== null, 'expected valid reference LOD0 surface');

      const tgtSurfM = pipeline.setTargetHead(
        destHeadMeters.group,
        'target-head-meters.glb'
      );
      ok(tgtSurfM !== null, 'expected valid meter-scale target head');

      const scalpOnly = createGroomExportFilter('scalpOnly');
      const transform = createDefaultGroomExportTransform();

      const cardsExportM = pipeline.exportHairCardsGlbBytes({
        geoConfig: cfg.geometry,
        hairCardsConfig: {
          targetCardCount: 96,
          atlasSize: 512,
          lengthSegments: 10,
          alphaCutoff: 0.34,
        },
        allowedGroups: scalpOnly,
        exportTransform: transform,
        unfittedLabel: false,
      });

      equal(cardsExportM.filename, 'twin-tails-cards-scalp-only-hair-cards.glb');
      ok(
        cardsExportM.metrics.cardCount >= 24 &&
          cardsExportM.metrics.cardCount <= 160,
        `expected clustered strip count near target budget, got ${cardsExportM.metrics.cardCount}`
      );
      equal(cardsExportM.metrics.atlasSize, 512);
      equal(cardsExportM.metrics.alphaCutoff, 0.34);

      // Inspect binary glTF 2.0 `.GLB` container and all 4 embedded PNG atlases
      const inspected = inspectHairCardsGlbBytes(cardsExportM.glbBytes);
      equal(inspected.version, 2);
      equal(inspected.images.length, 4);
      equal(inspected.alphaMode, 'MASK');
      equal(inspected.alphaCutoff, 0.34);
      equal(inspected.doubleSided, true);

      // Re-decode raw PNG bytes from each embedded `.GLB` image view
      const colorAlphaImg = decodePngToRgba(inspected.images[0].pngBytes);
      const alphaImg = decodePngToRgba(inspected.images[1].pngBytes);
      const flowImg = decodePngToRgba(inspected.images[2].pngBytes);
      const depthImg = decodePngToRgba(inspected.images[3].pngBytes);

      equal(colorAlphaImg.width, 512);
      equal(colorAlphaImg.height, 512);
      equal(alphaImg.width, 512);
      equal(flowImg.width, 512);
      equal(depthImg.width, 512);

      let opaquePixels = 0;
      let cutoutOrFeatheredPixelsNearHair = 0;
      let dilatedBorderPixels = 0;
      let validFlowVectors = 0;
      let minDepthVal = 255;
      let maxDepthVal = 0;
      let sumOpaqueR = 0;
      let sumOpaqueG = 0;
      let sumOpaqueB = 0;

      for (let i = 0; i < 512 * 512; i++) {
        const p = i * 4;
        const r = colorAlphaImg.rgba[p];
        const g = colorAlphaImg.rgba[p + 1];
        const b = colorAlphaImg.rgba[p + 2];
        const a = colorAlphaImg.rgba[p + 3];

        // Alpha atlas must match Color+Alpha's alpha channel
        equal(alphaImg.rgba[p], a);

        if (a >= 110) {
          opaquePixels++;
          sumOpaqueR += r;
          sumOpaqueG += g;
          sumOpaqueB += b;
          const fx = (flowImg.rgba[p] / 255) * 2 - 1;
          const fy = (flowImg.rgba[p + 1] / 255) * 2 - 1;
          const fLen = Math.hypot(fx, fy);
          if (fLen > 0.75 && fLen < 1.25) {
            validFlowVectors++;
          }
          const dv = depthImg.rgba[p];
          if (dv < minDepthVal) minDepthVal = dv;
          if (dv > maxDepthVal) maxDepthVal = dv;
        } else {
          if (a > 0 && a < 110) {
            cutoutOrFeatheredPixelsNearHair++;
          }
          if (a === 0 && r + g + b > 30) {
            // Zero-alpha pixel carrying dilated non-black hair RGB to prevent dark mipmap fringes
            dilatedBorderPixels++;
          }
        }
      }

      ok(
        opaquePixels > 4000,
        `expected > 4000 covered hair pixels in 512x512 atlas, got ${opaquePixels}`
      );
      ok(
        cutoutOrFeatheredPixelsNearHair + dilatedBorderPixels > 1200,
        `expected genuine serrated multi-fiber tip/margin alpha cutouts rather than 100% solid opaque rectangular sheets (feathered=${cutoutOrFeatheredPixelsNearHair}, dilated=${dilatedBorderPixels})`
      );
      ok(
        dilatedBorderPixels > 500,
        `expected 4px RGB edge dilation outside alpha mask, got ${dilatedBorderPixels} dilated pixels`
      );
      const meanOpaqueR = sumOpaqueR / Math.max(1, opaquePixels);
      const meanOpaqueG = sumOpaqueG / Math.max(1, opaquePixels);
      const meanOpaqueB = sumOpaqueB / Math.max(1, opaquePixels);
      ok(
        meanOpaqueR > meanOpaqueG &&
          meanOpaqueG > meanOpaqueB &&
          meanOpaqueR >= 55 &&
          meanOpaqueR <= 155,
        `baked chestnut hair color must remain rich dark brown rather than washed-out pale grey/white (mean sRGB = [${meanOpaqueR.toFixed(1)}, ${meanOpaqueG.toFixed(1)}, ${meanOpaqueB.toFixed(1)}])`
      );

      const gltfMat0 = (inspected.gltfJson.materials as any[])?.[0];
      ok(
        (gltfMat0?.pbrMetallicRoughness?.roughnessFactor ?? 0) >= 0.8,
        `Hair Cards GLB roughnessFactor must be >= 0.8 to prevent plastic specular washout (got ${gltfMat0?.pbrMetallicRoughness?.roughnessFactor})`
      );
      ok(
        (gltfMat0?.extensions?.KHR_materials_specular?.specularFactor ?? 1) <=
          0.3,
        `Hair Cards GLB KHR_materials_specular.specularFactor must be <= 0.3 to prevent dielectric Fresnel glare`
      );
      ok(
        validFlowVectors > opaquePixels * 0.95,
        `expected unit tangent directions in Flow PNG atlas (${validFlowVectors}/${opaquePixels})`
      );
      ok(
        maxDepthVal - minDepthVal >= 40,
        `expected non-flat relief in Depth PNG atlas (min=${minDepthVal}, max=${maxDepthVal})`
      );

      // Parse the actual emitted `.GLB` bytes back into a Three.js preview group (`parseHairCardsGlbToThreeGroup`)
      const parsedPreviewM = parseHairCardsGlbToThreeGroup(
        cardsExportM.glbBytes
      );
      try {
        const stdMat = parsedPreviewM.mesh
          .material as THREE.MeshStandardMaterial;
        equal(stdMat.alphaTest, 0.34);
        equal(stdMat.side, THREE.DoubleSide);
        equal(parsedPreviewM.colorAlphaTexture.colorSpace, THREE.SRGBColorSpace);

        // Also verify the WebGPU TSL anisotropic Hair Cards preview material (`createMaskedHairCardsPreviewMaterial`)
        const tslCardsPreview = parseHairCardsGlbToThreeGroup(
          cardsExportM.glbBytes,
          {
            createMaterial: (p) =>
              createMaskedHairCardsPreviewMaterial(p, cfg.shader),
          }
        );
        try {
          const tslMat = tslCardsPreview.mesh.material as THREE.Material;
          equal(tslMat.name, 'MaskedHairCardsTSLNodeMaterial');
          ok(
            Boolean(tslMat.userData?._hairTslUniforms),
            'expected TSL anisotropic hair uniform handles on masked Hair Cards preview material'
          );
        } finally {
          tslCardsPreview.dispose();
        }

        const geoM = parsedPreviewM.mesh.geometry;
        const posAttr = geoM.getAttribute('position') as THREE.BufferAttribute;
        const uvAttr = geoM.getAttribute('uv') as THREE.BufferAttribute;
        const idxAttr = geoM.getIndex()!;
        equal(idxAttr.count / 3, cardsExportM.metrics.triangleCount);

        // Verify all UVs lie cleanly in [0, 1] and no triangle bridges laterally across the entire head
        for (let i = 0; i < uvAttr.count; i++) {
          const u = uvAttr.getX(i);
          const v = uvAttr.getY(i);
          ok(u >= -1e-4 && u <= 1.0001 && v >= -1e-4 && v <= 1.0001);
        }

        let maxTriEdgeM = 0;
        let sumRootWidths = 0;
        let sumMidWidths = 0;
        let sumTipWidths = 0;
        const rowsPerCard = 10 + 1; // lengthSegments + 1
        const colsPerRow = 3; // V-cambered ribbon: left, center spine, right
        const vertsPerCard = rowsPerCard * colsPerRow;
        const cardCount = Math.floor(posAttr.count / vertsPerCard);
        equal(cardCount, cardsExportM.metrics.cardCount);

        for (let cIdx = 0; cIdx < cardCount; cIdx++) {
          const vBase = cIdx * vertsPerCard;
          const widthAtRow = (row: number) => {
            const iL = vBase + row * 3;
            const iR = vBase + row * 3 + 2;
            return Math.hypot(
              posAttr.getX(iR) - posAttr.getX(iL),
              posAttr.getY(iR) - posAttr.getY(iL),
              posAttr.getZ(iR) - posAttr.getZ(iL)
            );
          };
          sumRootWidths += widthAtRow(0);
          sumMidWidths += widthAtRow(4);
          sumTipWidths += widthAtRow(rowsPerCard - 1);
        }

        // Strips must taper cleanly at tips (`avgTipWidth < avgMidWidth * 0.72`)
        const avgMidW = sumMidWidths / Math.max(1, cardCount);
        const avgTipW = sumTipWidths / Math.max(1, cardCount);
        const avgRootW = sumRootWidths / Math.max(1, cardCount);
        ok(
          avgTipW < avgMidW * 0.72 && avgRootW < avgMidW,
          `card strips must taper cleanly toward tips and roots (root=${(avgRootW * 1000).toFixed(2)}mm, mid=${(avgMidW * 1000).toFixed(2)}mm, tip=${(avgTipW * 1000).toFixed(2)}mm)`
        );
        ok(
          avgMidW <= 0.017,
          `card strips must remain slender lock ribbons rather than wide rigid sheets (expected avgMidW <= 17mm, got ${(avgMidW * 1000).toFixed(2)}mm)`
        );

        for (let t = 0; t < idxAttr.count; t += 3) {
          const i0 = idxAttr.getX(t);
          const i1 = idxAttr.getX(t + 1);
          const i2 = idxAttr.getX(t + 2);
          const e01 = Math.hypot(
            posAttr.getX(i1) - posAttr.getX(i0),
            posAttr.getY(i1) - posAttr.getY(i0),
            posAttr.getZ(i1) - posAttr.getZ(i0)
          );
          const e12 = Math.hypot(
            posAttr.getX(i2) - posAttr.getX(i1),
            posAttr.getY(i2) - posAttr.getY(i1),
            posAttr.getZ(i2) - posAttr.getZ(i1)
          );
          maxTriEdgeM = Math.max(maxTriEdgeM, e01, e12);
        }
        ok(
          maxTriEdgeM < 0.14,
          `no card triangle may bridge across separate locks/sides of the head (max edge = ${(maxTriEdgeM * 100).toFixed(2)} cm)`
        );

        // Verify 1:1 fitted scale & alignment with meter-scale Target Head `.GLB`
        geoM.computeBoundingBox();
        const boxM = geoM.boundingBox!;
        const headCenterXM =
          0.5 * (destHeadMeters.boundsMin[0] + destHeadMeters.boundsMax[0]);
        const cardsCenterXM = 0.5 * (boxM.min.x + boxM.max.x);
        ok(
          Math.abs(cardsCenterXM - headCenterXM) < 0.025,
          `fitted Hair Cards X center (${cardsCenterXM.toFixed(3)} m) must align with Target Head X center (${headCenterXM.toFixed(3)} m)`
        );
        ok(
          Math.abs(boxM.max.y - destHeadMeters.boundsMax[1]) < 0.045,
          `fitted Hair Cards crown Y (${boxM.max.y.toFixed(3)} m) must match Target Head crown Y (${destHeadMeters.boundsMax[1].toFixed(3)} m)`
        );

        // 3. Now switch to the 100x centimeter-authored Target Head `.GLB` and verify Hair Cards `.GLB` keeps exact 100x fitted scale!
        const tgtSurfCm = pipeline.setTargetHead(
          destHeadCentimeters.group,
          'target-head-centimeters.glb'
        );
        ok(tgtSurfCm !== null, 'expected valid centimeter-scale target head');

        const cardsExportCm = pipeline.exportHairCardsGlbBytes({
          geoConfig: cfg.geometry,
          hairCardsConfig: {
            targetCardCount: 96,
            atlasSize: 512,
            lengthSegments: 10,
            alphaCutoff: 0.34,
          },
          allowedGroups: scalpOnly,
          exportTransform: transform,
          unfittedLabel: false,
        });
        const parsedPreviewCm = parseHairCardsGlbToThreeGroup(
          cardsExportCm.glbBytes
        );
        try {
          const geoCm = parsedPreviewCm.mesh.geometry;
          geoCm.computeBoundingBox();
          const boxCm = geoCm.boundingBox!;
          const spanRatioY =
            (boxCm.max.y - boxCm.min.y) /
            Math.max(1e-6, boxM.max.y - boxM.min.y);
          ok(
            Math.abs(spanRatioY - 100) < 0.5,
            `centimeter-authored Target Head must produce 100x scaled Hair Cards GLB matching native target units (got ratio ${spanRatioY.toFixed(3)})`
          );
          ok(
            Math.abs(boxCm.max.y - destHeadCentimeters.boundsMax[1]) < 4.5,
            `centimeter Hair Cards crown (${boxCm.max.y.toFixed(2)} cm) must match Target Head crown (${destHeadCentimeters.boundsMax[1].toFixed(2)} cm)`
          );
        } finally {
          parsedPreviewCm.dispose();
        }
      } finally {
        parsedPreviewM.dispose();
      }

      // 4. Project JSON persistence roundtrip for `exportDestination: 'hairCards'` & `hairCardsConfig`
      const doc = createProjectDocumentV1({
        sourceModelName: 'twin-tails-cards.glb',
        activeExample: null,
        activePreset: 'sculpted',
        config: cfg,
        manualOverrides: null,
        exportDestination: 'hairCards',
        exportSpace: 'ue5MetaHumanCentimeters',
        exportFilter: scalpOnly,
        exportTransform: transform,
        hairCardsConfig: {
          targetCardCount: 240,
          atlasSize: 2048,
          lengthSegments: 12,
          alphaCutoff: 0.42,
        },
        targetImportFrame: 'ue5InterchangeXZY',
        unfittedExportFrame: 'metaHumanApprox',
        referenceOverlayAdjustment: createDefaultReferenceOverlayAdjustment(),
        referenceAnchors: null,
      });
      const restored = parseProjectFromJsonString(
        serializeProjectToJsonString(doc)
      );
      equal(restored.exportDestination, 'hairCards');
      equal(restored.hairCardsConfig?.targetCardCount, 240);
      equal(restored.hairCardsConfig?.atlasSize, 2048);
      equal(restored.hairCardsConfig?.alphaCutoff, 0.42);
    } finally {
      bust.dispose();
      refHead.dispose();
      destHeadMeters.dispose();
      destHeadCentimeters.dispose();
    }
  }
);

test(
  'Physics 60Hz Manual Yaw Head-Local Drift: Twin Tails pins swept scalp & rear nape through ties (0 drift) while loose tail lengths & untied hair swing dynamically',
  { timeout: 45000 },
  () => {
    const twinBust = buildTwinTailsBust();
    const untiedBust = buildThickDrapedBackLocksBust();
    const simTwin = new ChaosHairSimulator();
    const simUntied = new ChaosHairSimulator();

    const napeGeo = new THREE.CylinderGeometry(
      0.048,
      0.044,
      0.075,
      20,
      8,
      false,
      Math.PI * 0.65,
      Math.PI * 0.7
    );
    napeGeo.translate(0, 1.525, -0.024);
    napeGeo.computeVertexNormals();
    const napeMat = new THREE.MeshStandardMaterial({
      color: HAIR_CHESTNUT,
      roughness: 0.65,
    });
    const napeMesh = new THREE.Mesh(napeGeo, napeMat);
    twinBust.group.add(napeMesh);
    twinBust.group.updateMatrixWorld(true);

    try {
      // --- Part A: Twin Tails (Tied Groom) under vigorous 60Hz Manual Yaw ---
      const twinPipeline = new Mesh2HairPipeline();
      let twinCfg = createDefaultPipelineConfig();
      twinCfg = applyPresetToConfig(twinCfg, 'sculpted');
      twinCfg.trace.generationMethod = 'macroLocks';
      twinCfg.trace.strandCount = 3000;
      twinCfg.trace.autoCleanInterior = true;

      twinPipeline.setSource(twinBust.group);
      const twinOut = twinPipeline.run(twinCfg);
      const twinCloud = twinOut.strands;
      const twinVol = twinPipeline.getVolume()!;

      simTwin.bind(twinCloud, twinVol);
      simTwin.attachGpuSkinning(twinOut.hairGeometry, twinCfg.geometry);

      equal(
        simTwin.isTiedGroom(),
        true,
        'Twin Tails must be detected as a tied hairstyle so swept scalp & rear nape pin rigidly through ties'
      );

      const pinEnds = simTwin.getStrandPinEnds();
      const S = twinCloud.strandCount;
      const P = twinCloud.pointsPerStrand;
      const activeMask = twinCloud.strandActive;

      // Verify GPU `aGuideBind` attribute disables guide displacement (`x === -1`) on every pinned vertex `p <= pinEnd`
      const bindAttr = twinOut.hairGeometry.getAttribute(
        'aGuideBind'
      ) as THREE.BufferAttribute;
      ok(Boolean(bindAttr), 'expected aGuideBind attribute on hairGeometry');
      const colsPerRing =
        twinCfg.geometry.geometryType === 'ribbons'
          ? 2
          : twinCfg.geometry.geometryType === 'vLocks' ||
              twinCfg.geometry.geometryType === 'strands'
            ? 3
            : 4;

      let fullPinnedScalpNapeStrands = 0;
      let rearNapePinnedStrands = 0;
      let tailDynamicStrands = 0;
      const cy = twinVol.semantics.craniumCenter[1];
      const cz = twinVol.semantics.craniumCenter[2];
      const crz = twinVol.semantics.craniumRadii[2];

      for (let s = 0; s < S; s++) {
        if (activeMask && activeMask[s] === 0) continue;
        if ((twinCloud.strandGroupIds[s] ?? 0) !== 0) continue;
        const pinS = pinEnds[s];
        const sBase = s * P * 3;
        const rootY = twinCloud.positions[sBase + 1];
        const rootZ = twinCloud.positions[sBase + 2];

        if (pinS >= P - 1) {
          fullPinnedScalpNapeStrands++;
          if (rootZ < cz - crz * 0.28 && rootY < cy) {
            rearNapePinnedStrands++;
          }
        } else {
          tailDynamicStrands++;
        }

        for (let p = 0; p < P; p++) {
          const ringVert = (s * P + p) * colsPerRing;
          const g0 = bindAttr.getX(ringVert);
          if (p <= pinS) {
            equal(
              g0,
              -1,
              `GPU aGuideBind.x must be -1 for pinned vertex (s=${s}, p=${p}, pinEnd=${pinS})`
            );
          } else {
            ok(
              g0 >= 0,
              `GPU aGuideBind.x must reference an active guide for loose tail vertex (s=${s}, p=${p}, pinEnd=${pinS})`
            );
          }
        }
      }

      ok(
        fullPinnedScalpNapeStrands >= 40 && rearNapePinnedStrands >= 12,
        `expected swept scalp & posterior nape strands to be pinned (fullPinned=${fullPinnedScalpNapeStrands}, rearNape=${rearNapePinnedStrands})`
      );
      ok(
        tailDynamicStrands >= 60,
        `expected loose hanging twin-tail strands to remain dynamic past ties (got ${tailDynamicStrands})`
      );

      // Step 120 frames at 60Hz (`dt = 1/60`) in `manualDrag` mode with vigorous head yaw sweeps
      const physCfg = createDefaultChaosPhysicsConfig();
      physCfg.enabled = true;
      physCfg.headMotion = 'manualDrag';
      physCfg.windStrength = 0;

      const restPos = twinCloud.positions;
      const invScaleMeters =
        1 / Math.max(1e-6, twinOut.surface.normalizationScale);
      const invQuat = new THREE.Quaternion();
      const tmpLocal = new THREE.Vector3();

      let maxNapeAndSweptDriftMeters = 0;
      let maxTiePrefixDriftMeters = 0;
      let maxLooseTailSwingMeters = 0;

      for (let frame = 0; frame < 120; frame++) {
        const yawRad = Math.sin((frame + 1) * 0.24) * 0.68;
        simTwin.setManualHeadAngles(yawRad, 0);
        simTwin.step(1 / 60, physCfg, twinOut.hairGeometry, twinCfg.geometry);

        const { pivot, translation, quaternion } = simTwin.getHeadTransform();
        invQuat.copy(quaternion).invert();
        const defPos = simTwin.getDeformedStrandPositions();

        for (let s = 0; s < S; s++) {
          if (activeMask && activeMask[s] === 0) continue;
          if ((twinCloud.strandGroupIds[s] ?? 0) !== 0) continue;
          const pinS = pinEnds[s];
          const sBase = s * P * 3;

          for (let p = 0; p < P; p++) {
            const idx = sBase + p * 3;
            const wx = defPos[idx];
            const wy = defPos[idx + 1];
            const wz = defPos[idx + 2];
            ok(
              Number.isFinite(wx) && Number.isFinite(wy) && Number.isFinite(wz),
              `non-finite physics vertex at frame=${frame}, s=${s}, p=${p}`
            );

            // Transform world vertex back into head-local space:
            // p_local = invQuat * (p_world - pivot - translation) + pivot
            tmpLocal
              .set(
                wx - pivot[0] - translation.x,
                wy - pivot[1] - translation.y,
                wz - pivot[2] - translation.z
              )
              .applyQuaternion(invQuat);
            const lx = tmpLocal.x + pivot[0];
            const ly = tmpLocal.y + pivot[1];
            const lz = tmpLocal.z + pivot[2];

            const driftMeters =
              Math.hypot(
                lx - restPos[idx],
                ly - restPos[idx + 1],
                lz - restPos[idx + 2]
              ) * invScaleMeters;

            if (pinS >= P - 1) {
              if (driftMeters > maxNapeAndSweptDriftMeters) {
                maxNapeAndSweptDriftMeters = driftMeters;
              }
            } else if (p <= pinS) {
              if (driftMeters > maxTiePrefixDriftMeters) {
                maxTiePrefixDriftMeters = driftMeters;
              }
            } else if (driftMeters > maxLooseTailSwingMeters) {
              maxLooseTailSwingMeters = driftMeters;
            }
          }
        }
      }

      ok(
        maxNapeAndSweptDriftMeters < 0.00005,
        `rear nape & swept scalp hair must have ~0 head-local drift during 60Hz manual yaw (got ${(maxNapeAndSweptDriftMeters * 1000).toFixed(4)} mm)`
      );
      ok(
        maxTiePrefixDriftMeters < 0.00005,
        `swept hair upstream of ties (p <= pinEnd) must have ~0 head-local drift during 60Hz manual yaw (got ${(maxTiePrefixDriftMeters * 1000).toFixed(4)} mm)`
      );
      ok(
        maxLooseTailSwingMeters > 0.025,
        `loose twin-tail lengths beyond ties must swing dynamically under 60Hz manual yaw (expected > 25 mm excursion, got ${(maxLooseTailSwingMeters * 1000).toFixed(2)} mm)`
      );

      twinOut.hairGeometry.dispose();

      // --- Part B: Untied Loose Hair (Female Long Locks draped curtain) remains dynamic ---
      const untiedPipeline = new Mesh2HairPipeline();
      let untiedCfg = createDefaultPipelineConfig();
      untiedCfg = applyPresetToConfig(untiedCfg, 'sculpted');
      untiedCfg.trace.generationMethod = 'macroLocks';
      untiedCfg.trace.strandCount = 2400;
      untiedCfg.trace.autoCleanInterior = true;

      untiedPipeline.setSource(untiedBust.group);
      const untiedOut = untiedPipeline.run(untiedCfg);
      const untiedCloud = untiedOut.strands;
      const untiedVol = untiedPipeline.getVolume()!;

      simUntied.bind(untiedCloud, untiedVol);
      equal(
        simUntied.isTiedGroom(),
        false,
        'Untied draped hair (Female Long Locks) must NOT be classified as a tied hairstyle'
      );

      const untiedRest = untiedCloud.positions;
      const untiedInvScaleM =
        1 / Math.max(1e-6, untiedOut.surface.normalizationScale);
      const uS = untiedCloud.strandCount;
      const uP = untiedCloud.pointsPerStrand;
      const uActive = untiedCloud.strandActive;
      const uCz = untiedVol.semantics.craniumCenter[2];
      let maxUntiedRearSwingMeters = 0;

      for (let frame = 0; frame < 90; frame++) {
        const yawRad = Math.sin((frame + 1) * 0.24) * 0.68;
        simUntied.setManualHeadAngles(yawRad, 0);
        simUntied.step(
          1 / 60,
          physCfg,
          untiedOut.hairGeometry,
          untiedCfg.geometry
        );

        const { pivot, translation, quaternion } = simUntied.getHeadTransform();
        invQuat.copy(quaternion).invert();
        const defPos = simUntied.getDeformedStrandPositions();

        for (let s = 0; s < uS; s++) {
          if (uActive && uActive[s] === 0) continue;
          if ((untiedCloud.strandGroupIds[s] ?? 0) !== 0) continue;
          const sBase = s * uP * 3;
          if (untiedRest[sBase + 2] >= uCz) continue; // measure rear strands

          const tipIdx = sBase + (uP - 1) * 3;
          tmpLocal
            .set(
              defPos[tipIdx] - pivot[0] - translation.x,
              defPos[tipIdx + 1] - pivot[1] - translation.y,
              defPos[tipIdx + 2] - pivot[2] - translation.z
            )
            .applyQuaternion(invQuat);
          const lx = tmpLocal.x + pivot[0];
          const ly = tmpLocal.y + pivot[1];
          const lz = tmpLocal.z + pivot[2];

          const swingM =
            Math.hypot(
              lx - untiedRest[tipIdx],
              ly - untiedRest[tipIdx + 1],
              lz - untiedRest[tipIdx + 2]
            ) * untiedInvScaleM;
          if (swingM > maxUntiedRearSwingMeters) {
            maxUntiedRearSwingMeters = swingM;
          }
        }
      }

      ok(
        maxUntiedRearSwingMeters > 0.025,
        `untied rear locks must remain dynamic during 60Hz manual yaw (expected > 25 mm excursion, got ${(maxUntiedRearSwingMeters * 1000).toFixed(2)} mm)`
      );

      untiedOut.hairGeometry.dispose();
    } finally {
      simTwin.dispose();
      simUntied.dispose();
      napeGeo.dispose();
      napeMat.dispose();
      twinBust.dispose();
      untiedBust.dispose();
    }
  }
);

