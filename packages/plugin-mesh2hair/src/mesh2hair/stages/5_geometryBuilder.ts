import * as THREE from 'three';
import type {
  AnalyzedSurface,
  GeometryBuildConfig,
  SegmentedHairVolume,
  TracedStrandCloud,
} from '../types';
import { runStepsToCompletion, type ProgressSteps } from '../incremental';

/**
 * Returns the anatomical fiber width scale per UE5/MetaHuman `groom_group_id`:
 * - 0 (`head_hair`): 1.0x (scalp lock/strand width)
 * - 1 (`mustache`): 0.94x (coarse elliptical androgenic terminal mustache bristles, ~110–145 µm)
 * - 2 (`beard`): 0.98x (coarse mandibular terminal beard fibers)
 * - 3 (`stubble`): 0.60x (short mandibular stubble bristles)
 * - 4 (`eyebrows`): 0.64x (fine tapered supra-orbital eyebrow hairs)
 */
export function getGroomGroupWidthScale(groupId: number): number {
  if (groupId === 1) return 0.94;
  if (groupId === 2) return 0.98;
  if (groupId === 3) return 0.6;
  if (groupId === 4) return 0.64;
  return 1.0;
}

function getCrossSectionProfile(
  type: GeometryBuildConfig['geometryType']
): {
  colsPerRing: number;
  closedRing: boolean;
  profile: [number, number, number][];
} {
  if (type === 'ribbons') {
    return {
      colsPerRing: 2,
      closedRing: false,
      profile: [
        [-1, 0, 0],
        [1, 0, 1],
      ],
    };
  }
  if (type === 'vLocks') {
    return {
      colsPerRing: 3,
      closedRing: false,
      profile: [
        [-1, -0.18, 0],
        [0, 0.48, 0.5],
        [1, -0.18, 1],
      ],
    };
  }
  if (type === 'strands') {
    return {
      colsPerRing: 3,
      closedRing: true,
      profile: [
        [-0.866, -0.5, 0],
        [0, 1.0, 0.5],
        [0.866, -0.5, 1],
      ],
    };
  }
  return {
    colsPerRing: 4,
    closedRing: true,
    profile: [
      [-1, 0, 0],
      [0, 0.85, 0.33],
      [1, 0, 0.67],
      [0, -0.85, 1],
    ],
  };
}

/**
 * Rounded 3D elliptical bristle cross-section matching `colsPerRing` of the shared single-draw-call buffer,
 * preventing facial bristles (`groupId = 1..4`) from looking like flat wide scalp V-lock cards.
 */
function getFacialBristleProfile(colsPerRing: number): [number, number, number][] {
  if (colsPerRing === 2) {
    return [
      [-0.86, 0.06, 0],
      [0.86, 0.06, 1],
    ];
  }
  if (colsPerRing === 3) {
    return [
      [-0.86, -0.07, 0],
      [0, 0.22, 0.5],
      [0.86, -0.07, 1],
    ];
  }
  return [
    [-0.88, 0, 0],
    [0, 0.42, 0.33],
    [0.88, 0, 0.67],
    [0, -0.42, 1],
  ];
}

/**
 * Stage 5: Builds a single-draw-call indexed THREE.BufferGeometry from a TracedStrandCloud.
 * - Includes static `aGuideBind` (`vec4`: `[guide0, guide1, weight0, pointIndex]`) for zero-CPU GPU Chaos Physics skinning.
 * - Respects `cloud.strandActive`: deleted strands collapse to zero-area points during live sculpting (preserving instant Undo/Redo)
 *   or are omitted completely when `options.skipInactive = true` (e.g. for clean GLB export).
 */
function createEmptyHairBufferGeometry(): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute(
    'position',
    new THREE.BufferAttribute(new Float32Array(0), 3)
  );
  geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(0), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(0), 2));
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(0), 3));
  geo.setAttribute(
    'aProxyNormal',
    new THREE.BufferAttribute(new Float32Array(0), 3)
  );
  geo.setAttribute(
    'aHairTangent',
    new THREE.BufferAttribute(new Float32Array(0), 3)
  );
  geo.setAttribute(
    'aHairMeta',
    new THREE.BufferAttribute(new Float32Array(0), 3)
  );
  geo.setAttribute(
    'aGuideBind',
    new THREE.BufferAttribute(new Float32Array(0), 4)
  );
  geo.setIndex(new THREE.BufferAttribute(new Uint16Array(0), 1));
  return geo;
}

export function buildHairBufferGeometry(
  cloud: TracedStrandCloud,
  config: GeometryBuildConfig,
  options?: {
    skipInactive?: boolean;
    allowedGroupIds?: ReadonlySet<number> | null;
  }
): THREE.BufferGeometry {
  return runStepsToCompletion(
    buildHairBufferGeometrySteps(cloud, config, options)
  );
}

/**
 * Time-sliceable form of {@link buildHairBufferGeometry}: yields the share of strands built
 * (`0..1`) every 256 strands and returns the same geometry.
 */
export function* buildHairBufferGeometrySteps(
  cloud: TracedStrandCloud,
  config: GeometryBuildConfig,
  options?: {
    skipInactive?: boolean;
    allowedGroupIds?: ReadonlySet<number> | null;
  }
): ProgressSteps<THREE.BufferGeometry> {
  const { strandCount, pointsPerStrand } = cloud;
  if (strandCount === 0 || pointsPerStrand < 2) {
    return createEmptyHairBufferGeometry();
  }

  const skipInactive = Boolean(options?.skipInactive && cloud.strandActive);
  const allowedGroupIds = options?.allowedGroupIds ?? null;
  const activeMask = cloud.strandActive;

  let buildStrandIndices: number[] | null = null;
  let effectiveStrandCount = strandCount;
  if ((skipInactive && activeMask) || allowedGroupIds) {
    buildStrandIndices = [];
    for (let s = 0; s < strandCount; s++) {
      if (skipInactive && activeMask && activeMask[s] === 0) continue;
      const gid = Math.min(4, Math.max(0, cloud.strandGroupIds?.[s] ?? 0));
      if (allowedGroupIds && !allowedGroupIds.has(gid)) continue;
      buildStrandIndices.push(s);
    }
    effectiveStrandCount = buildStrandIndices.length;
    if (effectiveStrandCount === 0) {
      return createEmptyHairBufferGeometry();
    }
  }

  const segments = pointsPerStrand - 1;
  const type = config.geometryType;
  const halfWidthScalp = config.strandWidth * 0.5;
  const halfWidthFacial = (config.facialStrandWidth ?? 0.0042) * 0.5;
  const taperPow = config.tipTaperPower ?? 0.72;

  const { colsPerRing, closedRing, profile } = getCrossSectionProfile(type);
  const facialProfile = getFacialBristleProfile(colsPerRing);
  const quadsPerSegment = closedRing ? colsPerRing : colsPerRing - 1;

  const totalVerts = effectiveStrandCount * pointsPerStrand * colsPerRing;
  const totalIndices = effectiveStrandCount * segments * quadsPerSegment * 6;

  const posArr = new Float32Array(totalVerts * 3);
  const normArr = new Float32Array(totalVerts * 3);
  const uvArr = new Float32Array(totalVerts * 2);
  const colArr = new Float32Array(totalVerts * 3);
  const proxyNormArr = new Float32Array(totalVerts * 3);
  const tangentArr = new Float32Array(totalVerts * 3);
  const metaArr = new Float32Array(totalVerts * 3);
  const guideBindArr = new Float32Array(totalVerts * 4);
  const indexArr =
    totalVerts > 65535
      ? new Uint32Array(totalIndices)
      : new Uint16Array(totalIndices);

  let vPtr = 0;
  let uvPtr = 0;
  let bindPtr = 0;
  let idxPtr = 0;

  for (let outIdx = 0; outIdx < effectiveStrandCount; outIdx++) {
    if ((outIdx & 255) === 0) yield outIdx / effectiveStrandCount;
    const s = buildStrandIndices ? buildStrandIndices[outIdx] : outIdx;
    const isActive = !activeMask || activeMask[s] !== 0;

    const strandVertBase = outIdx * pointsPerStrand * colsPerRing;
    const cloudStrandBase = s * pointsPerStrand * 3;
    const groupId = cloud.strandGroupIds ? cloud.strandGroupIds[s] : 0;
    const isFacial = groupId !== 0;
    const activeProfile = isFacial ? facialProfile : profile;
    const halfWidthBase = isFacial ? halfWidthFacial : halfWidthScalp;
    const strandCaliber = cloud.strandWidthScales ? cloud.strandWidthScales[s] : 1.0;
    const groupWidthScale = getGroomGroupWidthScale(groupId) * strandCaliber;

    const rootX = cloud.positions[cloudStrandBase];
    const rootY = cloud.positions[cloudStrandBase + 1];
    const rootZ = cloud.positions[cloudStrandBase + 2];

    for (let p = 0; p < pointsPerStrand; p++) {
      const t = p / segments;
      const rootEase = isFacial
        ? p === 0
          ? 0.28
          : p === 1
            ? 0.74
            : 1.0
        : p === 0
          ? 0.82
          : 1.0;
      const tipTaper = isFacial
        ? Math.max(0.03, Math.pow(1 - t * 0.985, 0.82))
        : Math.max(0.035, Math.pow(1 - t, taperPow));
      const radius = isActive
        ? halfWidthBase * groupWidthScale * rootEase * tipTaper
        : 0;

      const cIdx = cloudStrandBase + p * 3;
      const px = isActive ? cloud.positions[cIdx] : rootX;
      const py = isActive ? cloud.positions[cIdx + 1] : rootY;
      const pz = isActive ? cloud.positions[cIdx + 2] : rootZ;

      const tx = cloud.tangents[cIdx];
      const ty = cloud.tangents[cIdx + 1];
      const tz = cloud.tangents[cIdx + 2];

      const sx = cloud.sideVectors[cIdx];
      const sy = cloud.sideVectors[cIdx + 1];
      const sz = cloud.sideVectors[cIdx + 2];

      const fnx = cloud.fiberNormals[cIdx];
      const fny = cloud.fiberNormals[cIdx + 1];
      const fnz = cloud.fiberNormals[cIdx + 2];

      const pnx = cloud.proxyNormals[cIdx];
      const pny = cloud.proxyNormals[cIdx + 1];
      const pnz = cloud.proxyNormals[cIdx + 2];

      const cr = cloud.colors[cIdx];
      const cg = cloud.colors[cIdx + 1];
      const cb = cloud.colors[cIdx + 2];

      const m0 = cloud.pointMeta[cIdx];
      const m1 = cloud.pointMeta[cIdx + 1];
      const m2 = cloud.pointMeta[cIdx + 2];

      for (let c = 0; c < colsPerRing; c++) {
        const [sw, nw, uCoord] = activeProfile[c];

        const ox = sx * sw + fnx * nw;
        const oy = sy * sw + fny * nw;
        const oz = sz * sw + fnz * nw;

        posArr[vPtr] = px + ox * radius;
        posArr[vPtr + 1] = py + oy * radius;
        posArr[vPtr + 2] = pz + oz * radius;

        let gnx = fnx + sx * sw * 0.45;
        let gny = fny + sy * sw * 0.45;
        let gnz = fnz + sz * sw * 0.45;
        if (isFacial) {
          gnx = closedRing ? ox * 0.52 + fnx * 0.78 : fnx * 0.88 + sx * sw * 0.36;
          gny = closedRing ? oy * 0.52 + fny * 0.78 : fny * 0.88 + sy * sw * 0.36;
          gnz = closedRing ? oz * 0.52 + fnz * 0.78 : fnz * 0.88 + sz * sw * 0.36;
        } else if (closedRing) {
          gnx = ox;
          gny = oy;
          gnz = oz;
        }
        const gnLen = Math.hypot(gnx, gny, gnz) || 1;
        normArr[vPtr] = gnx / gnLen;
        normArr[vPtr + 1] = gny / gnLen;
        normArr[vPtr + 2] = gnz / gnLen;

        uvArr[uvPtr] = uCoord;
        uvArr[uvPtr + 1] = t;

        colArr[vPtr] = cr;
        colArr[vPtr + 1] = cg;
        colArr[vPtr + 2] = cb;

        proxyNormArr[vPtr] = pnx;
        proxyNormArr[vPtr + 1] = pny;
        proxyNormArr[vPtr + 2] = pnz;

        tangentArr[vPtr] = tx;
        tangentArr[vPtr + 1] = ty;
        tangentArr[vPtr + 2] = tz;

        metaArr[vPtr] = m0;
        metaArr[vPtr + 1] = m1;
        metaArr[vPtr + 2] = m2;

        // Default un-skinned GPU guide binding (populated by ChaosHairSimulator.attachGpuSkinning)
        guideBindArr[bindPtr] = -1;
        guideBindArr[bindPtr + 1] = -1;
        guideBindArr[bindPtr + 2] = 1;
        guideBindArr[bindPtr + 3] = p;

        vPtr += 3;
        uvPtr += 2;
        bindPtr += 4;
      }
    }

    for (let p = 0; p < segments; p++) {
      const ring0 = strandVertBase + p * colsPerRing;
      const ring1 = ring0 + colsPerRing;

      for (let q = 0; q < quadsPerSegment; q++) {
        const c0 = q;
        const c1 = (q + 1) % colsPerRing;

        const a = ring0 + c0;
        const b = ring0 + c1;
        const c = ring1 + c0;
        const d = ring1 + c1;

        // Wind across the profile before advancing along the strand so side × tangent points out.
        indexArr[idxPtr++] = a;
        indexArr[idxPtr++] = b;
        indexArr[idxPtr++] = c;

        indexArr[idxPtr++] = b;
        indexArr[idxPtr++] = d;
        indexArr[idxPtr++] = c;
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normArr, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  geo.setAttribute('aProxyNormal', new THREE.BufferAttribute(proxyNormArr, 3));
  geo.setAttribute('aTangent', new THREE.BufferAttribute(tangentArr, 3));
  geo.setAttribute('aStrandMeta', new THREE.BufferAttribute(metaArr, 3));
  geo.setAttribute('aGuideBind', new THREE.BufferAttribute(guideBindArr, 4));
  geo.setIndex(new THREE.BufferAttribute(indexArr, 1));
  geo.computeBoundingSphere();

  return geo;
}

/**
 * Fast incremental zero-allocation vertex updater for live 60fps Blender-style Groom Sculpting.
 * When `dirtyMask` is supplied, updates ONLY the vertices of strands touched by the current brush dab/cut!
 */
export function updateHairBufferGeometryFromCloud(
  geometry: THREE.BufferGeometry,
  cloud: TracedStrandCloud,
  config: GeometryBuildConfig,
  dirtyMask?: Uint8Array | null
): void {
  const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
  const normAttr = geometry.getAttribute('normal') as THREE.BufferAttribute | undefined;
  const tanAttr = geometry.getAttribute('aTangent') as THREE.BufferAttribute | undefined;
  const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
  const proxyAttr = geometry.getAttribute('aProxyNormal') as THREE.BufferAttribute | undefined;
  const metaAttr = geometry.getAttribute('aStrandMeta') as THREE.BufferAttribute | undefined;
  if (!posAttr || !normAttr) return;

  const { strandCount, pointsPerStrand } = cloud;
  const { colsPerRing, closedRing, profile } = getCrossSectionProfile(config.geometryType);
  const facialProfile = getFacialBristleProfile(colsPerRing);
  const expectedVerts = strandCount * pointsPerStrand * colsPerRing;
  if (posAttr.count !== expectedVerts) return;

  const posArr = posAttr.array as Float32Array;
  const normArr = normAttr.array as Float32Array;
  const tanArr = tanAttr ? (tanAttr.array as Float32Array) : null;
  const colArr = colAttr ? (colAttr.array as Float32Array) : null;
  const proxyArr = proxyAttr ? (proxyAttr.array as Float32Array) : null;
  const metaArr = metaAttr ? (metaAttr.array as Float32Array) : null;

  const segments = pointsPerStrand - 1;
  const halfWidthScalp = config.strandWidth * 0.5;
  const halfWidthFacial = (config.facialStrandWidth ?? 0.0042) * 0.5;
  const taperPow = config.tipTaperPower ?? 0.72;
  const activeMask = cloud.strandActive;
  const vertsPerStrand = pointsPerStrand * colsPerRing;

  for (let s = 0; s < strandCount; s++) {
    if (dirtyMask && dirtyMask[s] === 0) continue;

    const isActive = !activeMask || activeMask[s] !== 0;
    const cloudStrandBase = s * pointsPerStrand * 3;
    const groupId = cloud.strandGroupIds?.[s] ?? 0;
    const isFacial = groupId !== 0;
    const activeProfile = isFacial ? facialProfile : profile;
    const halfWidthBase = isFacial ? halfWidthFacial : halfWidthScalp;
    const strandCaliber = cloud.strandWidthScales ? cloud.strandWidthScales[s] : 1.0;
    const groupWidthScale = getGroomGroupWidthScale(groupId) * strandCaliber;
    let vPtr = s * vertsPerStrand * 3;

    const rootX = cloud.positions[cloudStrandBase];
    const rootY = cloud.positions[cloudStrandBase + 1];
    const rootZ = cloud.positions[cloudStrandBase + 2];

    for (let p = 0; p < pointsPerStrand; p++) {
      const t = p / segments;
      const rootEase = isFacial
        ? p === 0
          ? 0.28
          : p === 1
            ? 0.74
            : 1.0
        : p === 0
          ? 0.82
          : 1.0;
      const tipTaper = isFacial
        ? Math.max(0.03, Math.pow(1 - t * 0.985, 0.82))
        : Math.max(0.035, Math.pow(1 - t, taperPow));
      const radius = isActive
        ? halfWidthBase * groupWidthScale * rootEase * tipTaper
        : 0;

      const cIdx = cloudStrandBase + p * 3;
      const px = isActive ? cloud.positions[cIdx] : rootX;
      const py = isActive ? cloud.positions[cIdx + 1] : rootY;
      const pz = isActive ? cloud.positions[cIdx + 2] : rootZ;

      const tx = cloud.tangents[cIdx];
      const ty = cloud.tangents[cIdx + 1];
      const tz = cloud.tangents[cIdx + 2];

      const sx = cloud.sideVectors[cIdx];
      const sy = cloud.sideVectors[cIdx + 1];
      const sz = cloud.sideVectors[cIdx + 2];

      const fnx = cloud.fiberNormals[cIdx];
      const fny = cloud.fiberNormals[cIdx + 1];
      const fnz = cloud.fiberNormals[cIdx + 2];

      const cr = cloud.colors[cIdx];
      const cg = cloud.colors[cIdx + 1];
      const cb = cloud.colors[cIdx + 2];

      const pnx = cloud.proxyNormals[cIdx];
      const pny = cloud.proxyNormals[cIdx + 1];
      const pnz = cloud.proxyNormals[cIdx + 2];

      const m0 = cloud.pointMeta[cIdx];
      const m1 = cloud.pointMeta[cIdx + 1];
      const m2 = cloud.pointMeta[cIdx + 2];

      for (let c = 0; c < colsPerRing; c++) {
        const sw = activeProfile[c][0];
        const nw = activeProfile[c][1];

        const ox = sx * sw + fnx * nw;
        const oy = sy * sw + fny * nw;
        const oz = sz * sw + fnz * nw;

        posArr[vPtr] = px + ox * radius;
        posArr[vPtr + 1] = py + oy * radius;
        posArr[vPtr + 2] = pz + oz * radius;

        let gnx = fnx + sx * sw * 0.45;
        let gny = fny + sy * sw * 0.45;
        let gnz = fnz + sz * sw * 0.45;
        if (isFacial) {
          gnx = closedRing ? ox * 0.52 + fnx * 0.78 : fnx * 0.88 + sx * sw * 0.36;
          gny = closedRing ? oy * 0.52 + fny * 0.78 : fny * 0.88 + sy * sw * 0.36;
          gnz = closedRing ? oz * 0.52 + fnz * 0.78 : fnz * 0.88 + sz * sw * 0.36;
        } else if (closedRing) {
          gnx = ox;
          gny = oy;
          gnz = oz;
        }
        const gnLen = Math.hypot(gnx, gny, gnz) || 1;
        normArr[vPtr] = gnx / gnLen;
        normArr[vPtr + 1] = gny / gnLen;
        normArr[vPtr + 2] = gnz / gnLen;

        if (tanArr) {
          tanArr[vPtr] = tx;
          tanArr[vPtr + 1] = ty;
          tanArr[vPtr + 2] = tz;
        }
        if (colArr) {
          colArr[vPtr] = cr;
          colArr[vPtr + 1] = cg;
          colArr[vPtr + 2] = cb;
        }
        if (proxyArr) {
          proxyArr[vPtr] = pnx;
          proxyArr[vPtr + 1] = pny;
          proxyArr[vPtr + 2] = pnz;
        }
        if (metaArr) {
          metaArr[vPtr] = m0;
          metaArr[vPtr + 1] = m1;
          metaArr[vPtr + 2] = m2;
        }

        vPtr += 3;
      }
    }
  }

  posAttr.needsUpdate = true;
  normAttr.needsUpdate = true;
  if (tanAttr) tanAttr.needsUpdate = true;
  if (colAttr) colAttr.needsUpdate = true;
  if (proxyAttr) proxyAttr.needsUpdate = true;
  if (metaAttr) metaAttr.needsUpdate = true;
}

/**
 * In-place zero-allocation vertex updater (kept for programmatic / CPU fallback consumers).
 */
export function updateHairBufferGeometryDeformation(
  geometry: THREE.BufferGeometry,
  strandCount: number,
  pointsPerStrand: number,
  strandGroupIds: Uint8Array,
  deformedPositions: Float32Array,
  deformedTangents: Float32Array,
  deformedSides: Float32Array,
  deformedNormals: Float32Array,
  config: GeometryBuildConfig,
  strandActive?: Uint8Array,
  strandWidthScales?: Float32Array
): void {
  const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
  const normAttr = geometry.getAttribute('normal') as THREE.BufferAttribute | undefined;
  const tanAttr = geometry.getAttribute('aTangent') as THREE.BufferAttribute | undefined;
  if (!posAttr || !normAttr) return;

  const posArr = posAttr.array as Float32Array;
  const normArr = normAttr.array as Float32Array;
  const tanArr = tanAttr ? (tanAttr.array as Float32Array) : null;

  const segments = pointsPerStrand - 1;
  const halfWidthScalp = config.strandWidth * 0.5;
  const halfWidthFacial = (config.facialStrandWidth ?? 0.0042) * 0.5;
  const taperPow = config.tipTaperPower ?? 0.72;
  const { colsPerRing, closedRing, profile } = getCrossSectionProfile(config.geometryType);
  const facialProfile = getFacialBristleProfile(colsPerRing);

  let vPtr = 0;
  for (let s = 0; s < strandCount; s++) {
    const isActive = !strandActive || strandActive[s] !== 0;
    const cloudStrandBase = s * pointsPerStrand * 3;
    const groupId = strandGroupIds[s] ?? 0;
    const isFacial = groupId !== 0;
    const activeProfile = isFacial ? facialProfile : profile;
    const halfWidthBase = isFacial ? halfWidthFacial : halfWidthScalp;
    const strandCaliber = strandWidthScales ? strandWidthScales[s] : 1.0;
    const groupWidthScale = getGroomGroupWidthScale(groupId) * strandCaliber;
    const rootX = deformedPositions[cloudStrandBase];
    const rootY = deformedPositions[cloudStrandBase + 1];
    const rootZ = deformedPositions[cloudStrandBase + 2];

    for (let p = 0; p < pointsPerStrand; p++) {
      const t = p / segments;
      const rootEase = isFacial
        ? p === 0
          ? 0.28
          : p === 1
            ? 0.74
            : 1.0
        : p === 0
          ? 0.82
          : 1.0;
      const tipTaper = isFacial
        ? Math.max(0.03, Math.pow(1 - t * 0.985, 0.82))
        : Math.max(0.035, Math.pow(1 - t, taperPow));
      const radius = isActive
        ? halfWidthBase * groupWidthScale * rootEase * tipTaper
        : 0;

      const cIdx = cloudStrandBase + p * 3;
      const px = isActive ? deformedPositions[cIdx] : rootX;
      const py = isActive ? deformedPositions[cIdx + 1] : rootY;
      const pz = isActive ? deformedPositions[cIdx + 2] : rootZ;

      const tx = deformedTangents[cIdx];
      const ty = deformedTangents[cIdx + 1];
      const tz = deformedTangents[cIdx + 2];

      const sx = deformedSides[cIdx];
      const sy = deformedSides[cIdx + 1];
      const sz = deformedSides[cIdx + 2];

      const fnx = deformedNormals[cIdx];
      const fny = deformedNormals[cIdx + 1];
      const fnz = deformedNormals[cIdx + 2];

      for (let c = 0; c < colsPerRing; c++) {
        const sw = activeProfile[c][0];
        const nw = activeProfile[c][1];

        const ox = sx * sw + fnx * nw;
        const oy = sy * sw + fny * nw;
        const oz = sz * sw + fnz * nw;

        posArr[vPtr] = px + ox * radius;
        posArr[vPtr + 1] = py + oy * radius;
        posArr[vPtr + 2] = pz + oz * radius;

        let gnx = fnx + sx * sw * 0.45;
        let gny = fny + sy * sw * 0.45;
        let gnz = fnz + sz * sw * 0.45;
        if (isFacial) {
          gnx = closedRing ? ox * 0.52 + fnx * 0.78 : fnx * 0.88 + sx * sw * 0.36;
          gny = closedRing ? oy * 0.52 + fny * 0.78 : fny * 0.88 + sy * sw * 0.36;
          gnz = closedRing ? oz * 0.52 + fnz * 0.78 : fnz * 0.88 + sz * sw * 0.36;
        } else if (closedRing) {
          gnx = ox;
          gny = oy;
          gnz = oz;
        }
        const gnLen = Math.hypot(gnx, gny, gnz) || 1;
        normArr[vPtr] = gnx / gnLen;
        normArr[vPtr + 1] = gny / gnLen;
        normArr[vPtr + 2] = gnz / gnLen;

        if (tanArr) {
          tanArr[vPtr] = tx;
          tanArr[vPtr + 1] = ty;
          tanArr[vPtr + 2] = tz;
        }

        vPtr += 3;
      }
    }
  }

  posAttr.needsUpdate = true;
  normAttr.needsUpdate = true;
  if (tanAttr) tanAttr.needsUpdate = true;
}

/**
 * Optional diagnostic helper: builds lightweight vector lines visualizing the solved hair flow field.
 */
export function buildFlowGuideLinesGeometry(
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  textureFlowWeight: number,
  maxArrows = 1400
): THREE.BufferGeometry {
  const { activeSampleIndices, sampleFlowDirections, sampleGroupIds } = volume;
  const count = Math.min(maxArrows, activeSampleIndices.length);
  const stride = Math.max(
    1,
    Math.floor(activeSampleIndices.length / Math.max(1, count))
  );

  const positions: number[] = [];
  const colors: number[] = [];

  for (let i = 0; i < activeSampleIndices.length; i += stride) {
    const s = surface.samples[activeSampleIndices[i]];
    const groupId = sampleGroupIds[i];
    const effTexW =
      groupId === 1
        ? textureFlowWeight * 0.18
        : groupId === 2
          ? textureFlowWeight * 0.34
          : groupId === 3 || groupId === 4
            ? 0
            : textureFlowWeight;

    const sfx = sampleFlowDirections[i * 3];
    const sfy = sampleFlowDirections[i * 3 + 1];
    const sfz = sampleFlowDirections[i * 3 + 2];

    let fx = sfx * (1 - effTexW) + s.ftx * effTexW;
    let fy = sfy * (1 - effTexW) + s.fty * effTexW;
    let fz = sfz * (1 - effTexW) + s.ftz * effTexW;
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl;
    fy /= fl;
    fz /= fl;

    const arrowLen =
      groupId === 3 ? 0.012 : groupId === 4 ? 0.018 : groupId === 1 ? 0.026 : 0.042;
    const x0 = s.px + s.pnx * 0.005;
    const y0 = s.py + s.pny * 0.005;
    const z0 = s.pz + s.pnz * 0.005;

    const x1 = x0 + fx * arrowLen;
    const y1 = y0 + fy * arrowLen;
    const z1 = z0 + fz * arrowLen;

    positions.push(x0, y0, z0, x1, y1, z1);
    if (groupId === 1) {
      colors.push(0.98, 0.32, 0.48, 0.98, 0.82, 0.35);
    } else if (groupId === 2) {
      colors.push(0.42, 0.88, 0.56, 0.25, 0.85, 0.98);
    } else if (groupId === 3) {
      colors.push(0.18, 0.85, 0.74, 0.65, 0.98, 0.92);
    } else if (groupId === 4) {
      colors.push(0.65, 0.54, 0.98, 0.88, 0.82, 1.0);
    } else {
      colors.push(0.96, 0.51, 0.13, 0.25, 0.85, 0.98);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  return geo;
}
