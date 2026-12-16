import * as THREE from 'three';
import type {
  AnalyzedSurface,
  CharacterHeadArchetype,
  DetectedHeadArchetype,
  FacialHairSemanticMode,
  FacialSemanticAnalysis,
  HairstyleSemanticType,
  HeadArchetypeEvidence,
  ResolvedFacialHairMode,
  ResolvedHairstyleType,
  SegmentationConfig,
  SemanticZonePresenceFlags,
  SemanticZoneToggle,
} from '../types';

/**
 * Resolves effective semantic config values, honoring legacy `regionMode` if supplied
 * by programmatic SDK callers.
 */
export function resolveRequestedSemantics(config: SegmentationConfig): {
  characterArchetype: CharacterHeadArchetype;
  hairstyleType: HairstyleSemanticType;
  facialHairMode: FacialHairSemanticMode;
  useChromaKey: boolean;
} {
  const characterArchetype: CharacterHeadArchetype =
    config.characterArchetype ?? 'auto';
  let hairstyleType: HairstyleSemanticType = config.hairstyleType ?? 'auto';
  let facialHairMode: FacialHairSemanticMode = config.facialHairMode ?? 'auto';
  let useChromaKey = config.useChromaKey ?? true;

  if (config.regionMode) {
    if (config.regionMode === 'entireMesh') {
      useChromaKey = false;
    } else if (
      config.regionMode === 'hairOnly' &&
      hairstyleType === 'auto' &&
      facialHairMode === 'auto'
    ) {
      facialHairMode = 'none';
    } else if (
      config.regionMode === 'beardOnly' &&
      hairstyleType === 'auto' &&
      facialHairMode === 'auto'
    ) {
      hairstyleType = 'none';
      facialHairMode = 'mustacheAndBeard';
    }
  }

  if (config.chromaThreshold <= 0.005) {
    useChromaKey = false;
  }

  return { characterArchetype, hairstyleType, facialHairMode, useChromaKey };
}

function resolveZoneToggle(
  toggle: SemanticZoneToggle | undefined,
  fallback: boolean
): boolean {
  if (toggle === 'on') return true;
  if (toggle === 'off') return false;
  return fallback;
}

/**
 * Optional non-melanin rigid accessory keying (e.g. cyan/blue/violet hair cuffs & ties), shared by
 * the Stage 3a classifier and the Stage 3 segmenter. A non-skin triangle is an accessory when its
 * `accessoryScore` reaches `threshold` and keying is `active`: enabled, and accessory candidates stay
 * a minority (natural melanin hair > 55% of non-skin area), which protects 100%-cyan stylized wigs.
 */
export function resolveAccessoryKeying(
  surface: AnalyzedSurface,
  config: SegmentationConfig,
  chromaActive: boolean
): { threshold: number; active: boolean } {
  const { samples, totalTriangles } = surface;
  const threshold = THREE.MathUtils.clamp(
    config.accessoryThreshold ?? 0.16,
    0.04,
    0.85
  );
  const wantAccessoryKey =
    (config.useAccessoryKey ?? true) &&
    (config.accessoryThreshold ?? 0.16) > 0.005;
  let melaninHairAreaPre = 0;
  let candidateAccessoryAreaPre = 0;
  if (wantAccessoryKey) {
    for (let t = 0; t < totalTriangles; t++) {
      const s = samples[t];
      if (s.area < 1e-9) continue;
      if (chromaActive && s.greenScore > config.chromaThreshold) continue;
      if ((s.accessoryScore ?? 0) >= threshold) {
        candidateAccessoryAreaPre += s.area;
      } else {
        melaninHairAreaPre += s.area;
      }
    }
  }
  const active =
    wantAccessoryKey &&
    candidateAccessoryAreaPre > 1e-7 &&
    melaninHairAreaPre > 1e-6 &&
    candidateAccessoryAreaPre <
      0.45 * (melaninHairAreaPre + candidateAccessoryAreaPre);
  return { threshold, active };
}

/**
 * Stage 3a: Anatomical Facial Landmark Solver & 5-Zone Auto-Heuristic Semantic Classifier.
 *
 * Detects and resolves all 5 Unreal Engine / MetaHuman Groom Volumes:
 * 0. `head_hair` (Long female draped hair vs Short/Medium haircut)
 * 1. `mustache` (Sub-nasal maxillary arch)
 * 2. `beard` (Sculpted 3D mandibular beard volume)
 * 3. `stubble` (Painted/textured mandibular & cheek stubble over chroma-keyed skin, e.g. `Tripo` jaw!)
 * 4. `eyebrows` (Supra-orbital eyebrow arches)
 */
export function analyzeHairSemantics(
  surface: AnalyzedSurface,
  config: SegmentationConfig,
  options: {
    /** Accessory keying already resolved by the caller (Stage 3), to skip a second pass. */
    accessoryKeying?: { threshold: number; active: boolean };
  } = {}
): FacialSemanticAnalysis {
  const { samples, totalTriangles, boundsMin, boundsMax, center, rawPositions, triRawIndices } =
    surface;
  const { characterArchetype, hairstyleType, facialHairMode, useChromaKey } =
    resolveRequestedSemantics(config);

  const widthSpan = Math.max(0.05, boundsMax.x - boundsMin.x);
  const heightSpan = Math.max(0.05, boundsMax.y - boundsMin.y);
  const depthSpan = Math.max(0.05, boundsMax.z - boundsMin.z);

  const chromaActive = useChromaKey && surface.hasChromaKeyMask;

  // 1. Calibrate baseline green chroma + exact linear chroma-key skin vector + spill-free interior hair pigment
  const greenValues: number[] = [];
  let hairRefR = 0,
    hairRefG = 0,
    hairRefB = 0,
    hairRefW = 0;
  let fallbackHairR = 0,
    fallbackHairG = 0,
    fallbackHairB = 0,
    fallbackHairW = 0;
  let skinKeyR = 0,
    skinKeyG = 0,
    skinKeyB = 0,
    skinKeyW = 0;

  const domeMinY = boundsMax.y - heightSpan * 0.3;
  let domeMinX = Infinity,
    domeMaxX = -Infinity,
    domeMinZ = Infinity,
    domeMaxZ = -Infinity;

  for (let t = 0; t < totalTriangles; t++) {
    const s = samples[t];
    if (s.area < 1e-9) continue;

    if (s.py >= domeMinY) {
      if (s.px < domeMinX) domeMinX = s.px;
      if (s.px > domeMaxX) domeMaxX = s.px;
      if (s.pz < domeMinZ) domeMinZ = s.pz;
      if (s.pz > domeMaxZ) domeMaxZ = s.pz;
    }

    if (s.greenScore > 0.08) {
      greenValues.push(s.greenScore);
      if (s.greenScore > 0.16) {
        const kw = s.area * s.greenScore;
        skinKeyR += s.cr * kw;
        skinKeyG += s.cg * kw;
        skinKeyB += s.cb * kw;
        skinKeyW += kw;
      }
    } else if (
      s.greenScore < 0.045 &&
      (s.accessoryScore ?? 0) < 0.14 &&
      s.yNorm > 0.6
    ) {
      const spill = s.greenSpill ?? 0;
      const isCleanMelanin =
        !chromaActive ||
        (spill < 0.045 && s.cg <= 0.54 * s.cr + 0.46 * s.cb + 0.004);
      if (isCleanMelanin) {
        hairRefR += s.cr * s.area;
        hairRefG += s.cg * s.area;
        hairRefB += s.cb * s.area;
        hairRefW += s.area;
      } else {
        const cR = s.cleanCr ?? s.cr;
        const cG = Math.min(s.cleanCg ?? s.cg, 0.48 * cR + 0.44 * (s.cleanCb ?? s.cb));
        const cB = s.cleanCb ?? s.cb;
        fallbackHairR += cR * s.area;
        fallbackHairG += cG * s.area;
        fallbackHairB += cB * s.area;
        fallbackHairW += s.area;
      }
    }
  }

  if (domeMinX > domeMaxX) {
    domeMinX = boundsMin.x;
    domeMaxX = boundsMax.x;
    domeMinZ = boundsMin.z;
    domeMaxZ = boundsMax.z;
  }

  greenValues.sort((a, b) => a - b);
  const skinGreenBaseline =
    greenValues.length > 20
      ? greenValues[Math.floor(greenValues.length * 0.8)]
      : 0.35;

  const bareSkinThreshold = chromaActive
    ? Math.max(config.chromaThreshold, skinGreenBaseline * 0.66)
    : 999;

  const skinChromaColor: [number, number, number] =
    skinKeyW > 1e-8
      ? [skinKeyR / skinKeyW, skinKeyG / skinKeyW, skinKeyB / skinKeyW]
      : [0.055, 0.66, 0.032];

  const referenceHairPigment: [number, number, number] =
    hairRefW > 1e-6
      ? [hairRefR / hairRefW, hairRefG / hairRefW, hairRefB / hairRefW]
      : fallbackHairW > 1e-6
        ? [
            fallbackHairR / fallbackHairW,
            fallbackHairG / fallbackHairW,
            fallbackHairB / fallbackHairW,
          ]
        : [0.16, 0.082, 0.045];

  // 2. Locate central facial landmarks (Nose Tip, Forehead Hairline, Mouth Cleft, Chin)
  let noseX = (domeMinX + domeMaxX) * 0.5;
  let noseY = boundsMin.y + heightSpan * 0.55;
  let noseZ = boundsMax.z;
  let foreheadHairlineY = boundsMax.y - heightSpan * 0.16;
  let skinMinX = Infinity,
    skinMaxX = -Infinity;

  if (chromaActive) {
    const centralCandidates: { x: number; y: number; z: number }[] = [];
    const foreheadYs: number[] = [];

    for (let t = 0; t < totalTriangles; t++) {
      const s = samples[t];
      if (s.area < 1e-9 || s.greenScore < bareSkinThreshold) continue;

      if (s.py > boundsMin.y + heightSpan * 0.28) {
        if (s.px < skinMinX) skinMinX = s.px;
        if (s.px > skinMaxX) skinMaxX = s.px;
      }

      if (
        Math.abs(s.px - center.x) < widthSpan * 0.13 &&
        s.yNorm >= 0.32 &&
        s.yNorm <= 0.82 &&
        s.pz > center.z
      ) {
        centralCandidates.push({ x: s.px, y: s.py, z: s.pz });
      }
    }

    if (centralCandidates.length >= 8) {
      centralCandidates.sort((a, b) => b.z - a.z);
      const topK = Math.max(
        3,
        Math.min(18, Math.floor(centralCandidates.length * 0.08))
      );
      let sx = 0,
        sy = 0,
        sz = 0;
      for (let k = 0; k < topK; k++) {
        sx += centralCandidates[k].x;
        sy += centralCandidates[k].y;
        sz += centralCandidates[k].z;
      }
      noseX = sx / topK;
      noseY = sy / topK;
      noseZ = sz / topK;

      for (let t = 0; t < totalTriangles; t++) {
        const s = samples[t];
        if (
          s.area >= 1e-9 &&
          s.greenScore >= bareSkinThreshold &&
          s.py > noseY + heightSpan * 0.04 &&
          Math.abs(s.px - noseX) < widthSpan * 0.15 &&
          s.pz > center.z
        ) {
          foreheadYs.push(s.py);
        }
      }

      if (foreheadYs.length >= 6) {
        foreheadYs.sort((a, b) => a - b);
        foreheadHairlineY = foreheadYs[Math.floor(foreheadYs.length * 0.94)];
      } else {
        foreheadHairlineY = Math.min(
          boundsMax.y - heightSpan * 0.08,
          noseY + (domeMaxX - domeMinX) * 0.36
        );
      }
    }
  }

  const domeWidth = Math.max(0.22, domeMaxX - domeMinX);
  const faceUnit = THREE.MathUtils.clamp(
    foreheadHairlineY - noseY,
    Math.min(heightSpan * 0.14, domeWidth * 0.24),
    Math.max(heightSpan * 0.36, domeWidth * 0.56)
  );

  const browY = noseY + faceUnit * 0.38;
  const mouthCleftY = noseY - faceUnit * 0.34;
  const chinY = noseY - faceUnit * 0.84;

  // 3. Calibrate Anatomical Cranial Scalp Dome
  const hasSkinSpan = skinMinX < skinMaxX;
  const rawHeadHalfW = hasSkinSpan
    ? Math.max(Math.abs(skinMinX - noseX), Math.abs(skinMaxX - noseX))
    : domeWidth * 0.36;
  const craniumRx = THREE.MathUtils.clamp(
    rawHeadHalfW * 0.92,
    domeWidth * 0.24,
    domeWidth * 0.43
  );
  const craniumRy = THREE.MathUtils.clamp(
    faceUnit * 0.92,
    heightSpan * 0.14,
    heightSpan * 0.28
  );
  const craniumRz = THREE.MathUtils.clamp(
    Math.max(domeMaxZ - domeMinZ, depthSpan * 0.72) * 0.38,
    depthSpan * 0.22,
    depthSpan * 0.4
  );
  const craniumCx = noseX;
  const craniumCy = Math.min(
    boundsMax.y - craniumRy * 0.95,
    noseY + faceUnit * 0.44
  );
  const craniumCz = chromaActive
    ? Math.min((domeMinZ + domeMaxZ) * 0.5, noseZ - craniumRz * 1.02)
    : (domeMinZ + domeMaxZ) * 0.5;

  // 3b. Detect Lateral Ear Pinna Protrusion & 3D Exclusion Ellipsoid
  //     Covers both the outer helix AND inner concha bowl while tracking whether each side (+X / -X) has exposed ear skin
  let absEarApexX = craniumRx * 0.94;
  let earApexY = noseY + faceUnit * 0.16;
  let earApexZ = craniumCz - craniumRz * 0.1;
  let hasExposedRightEar = !chromaActive;
  let hasExposedLeftEar = !chromaActive;
  if (chromaActive) {
    const earSkinThreshold = Math.max(
      config.chromaThreshold,
      bareSkinThreshold * 0.8
    );
    const earCandidates: { absX: number; y: number; z: number }[] = [];
    let rightEarTris = 0;
    let leftEarTris = 0;
    for (let t = 0; t < totalTriangles; t++) {
      const s = samples[t];
      if (s.area < 1e-9 || s.greenScore < earSkinThreshold) continue;
      const dxSigned = s.px - noseX;
      const absDx = Math.abs(dxSigned);
      if (
        absDx >= craniumRx * 0.68 &&
        s.py >= mouthCleftY - faceUnit * 0.08 &&
        s.py <= browY + faceUnit * 0.16 &&
        s.pz >= craniumCz - craniumRz * 0.52 &&
        s.pz <= noseZ - faceUnit * 0.42
      ) {
        earCandidates.push({ absX: absDx, y: s.py, z: s.pz });
        if (dxSigned >= 0) rightEarTris++;
        else leftEarTris++;
      }
    }
    hasExposedRightEar = rightEarTris >= 4;
    hasExposedLeftEar = leftEarTris >= 4;
    if (earCandidates.length >= 6) {
      earCandidates.sort((a, b) => b.absX - a.absX);
      const topE = Math.max(
        3,
        Math.min(16, Math.floor(earCandidates.length * 0.1))
      );
      let sx = 0,
        sy = 0,
        sz = 0;
      for (let k = 0; k < topE; k++) {
        sx += earCandidates[k].absX;
        sy += earCandidates[k].y;
        sz += earCandidates[k].z;
      }
      absEarApexX = sx / topE;
      earApexY = sy / topE;
      earApexZ = sz / topE;
    }
  }
  const earCenter: [number, number, number] = [
    Math.max(craniumRx * 0.72, absEarApexX - faceUnit * 0.052),
    earApexY - faceUnit * 0.072,
    earApexZ - faceUnit * 0.012,
  ];
  const earRadii: [number, number, number] = [
    Math.max(0.036, faceUnit * 0.096),
    Math.max(0.042, faceUnit * 0.125),
    Math.max(0.036, faceUnit * 0.118),
  ];

  // 3c. Reconstruct 2D Anterior Exterior Facial Skin Barrier Z-Map (`getFaceSkinBarrierZ(x, y)`)
  //     Uses the 85th-percentile FRONTMOST exterior skin Z per cell (rejecting steep downward-facing
  //     internal hard-palate / nasal-roof walls that may carry green texture inside the head!) so
  //     exterior lips, philtrum, cheeks, chin, and sculpted mustache are cleanly separated from the
  //     enclosed internal oral cavity (teeth, gums, tongue, palate).
  const BARRIER_NX = 24;
  const BARRIER_NY = 24;
  const barrierMinX = noseX - faceUnit * 0.64;
  const barrierMaxX = noseX + faceUnit * 0.64;
  const barrierMinY = chinY - faceUnit * 0.18;
  const barrierMaxY = browY + faceUnit * 0.14;
  const barrierInvSpanX = 1 / Math.max(1e-4, barrierMaxX - barrierMinX);
  const barrierInvSpanY = 1 / Math.max(1e-4, barrierMaxY - barrierMinY);

  const barrierCellZ = new Float32Array(BARRIER_NX * BARRIER_NY).fill(NaN);
  const barrierCellSamples: number[][] = Array.from(
    { length: BARRIER_NX * BARRIER_NY },
    () => []
  );

  const skinBarrierChromaMin = chromaActive
    ? Math.max(config.chromaThreshold * 0.82, bareSkinThreshold * 0.52)
    : -1;

  for (let t = 0; t < totalTriangles; t++) {
    const s = samples[t];
    if (s.area < 1e-9) continue;
    if (
      s.px < barrierMinX ||
      s.px > barrierMaxX ||
      s.py < barrierMinY ||
      s.py > barrierMaxY ||
      s.pz < craniumCz - craniumRz * 0.05
    ) {
      continue;
    }
    // Only sample genuinely outward-facing anterior exterior skin (reject steep downward/upward internal palate & tongue floors!)
    if (s.pnz < 0.24 || s.nz < 0.2 || Math.abs(s.ny) > 0.78) continue;
    if (chromaActive && s.greenScore < skinBarrierChromaMin) continue;

    // Clamp only the protruding nasal tip/bridge cone to sub-nasal philtrum depth (`noseZ - 0.082 * faceUnit`)
    const inProtrudingNoseCone =
      Math.abs(s.px - noseX) < faceUnit * 0.16 &&
      s.py >= noseY - faceUnit * 0.055 &&
      s.py <= noseY + faceUnit * 0.28 &&
      s.pz > noseZ - faceUnit * 0.082;
    const clampedSkinZ = inProtrudingNoseCone
      ? noseZ - faceUnit * 0.082
      : s.pz;

    const ix = THREE.MathUtils.clamp(
      Math.floor((s.px - barrierMinX) * barrierInvSpanX * BARRIER_NX),
      0,
      BARRIER_NX - 1
    );
    const iy = THREE.MathUtils.clamp(
      Math.floor((s.py - barrierMinY) * barrierInvSpanY * BARRIER_NY),
      0,
      BARRIER_NY - 1
    );
    barrierCellSamples[iy * BARRIER_NX + ix].push(clampedSkinZ);
  }

  const barrierKnown = new Uint8Array(BARRIER_NX * BARRIER_NY);
  let knownCellCount = 0;
  const fallbackAnteriorZ = noseZ - faceUnit * 0.12;
  for (let c = 0; c < BARRIER_NX * BARRIER_NY; c++) {
    const zs = barrierCellSamples[c];
    if (zs.length > 0) {
      zs.sort((a, b) => a - b);
      // 85th-percentile Z locks onto the true exterior facial skin shell even if an internal mouth triangle slipped in
      const pIdx = Math.min(zs.length - 1, Math.floor((zs.length - 1) * 0.85));
      barrierCellZ[c] = zs[pIdx];
      barrierKnown[c] = 1;
      knownCellCount++;
    } else {
      barrierCellZ[c] = fallbackAnteriorZ;
    }
  }

  // Reject any isolated recessed cell that sits > 0.075 * faceUnit behind its immediate horizontal/vertical exterior skin neighbors
  if (knownCellCount > 4) {
    for (let iy = 0; iy < BARRIER_NY; iy++) {
      for (let ix = 0; ix < BARRIER_NX; ix++) {
        const c = iy * BARRIER_NX + ix;
        if (!barrierKnown[c]) continue;
        let maxNb = -Infinity;
        if (ix > 0 && barrierKnown[c - 1])
          maxNb = Math.max(maxNb, barrierCellZ[c - 1]);
        if (ix + 1 < BARRIER_NX && barrierKnown[c + 1])
          maxNb = Math.max(maxNb, barrierCellZ[c + 1]);
        if (iy > 0 && barrierKnown[c - BARRIER_NX])
          maxNb = Math.max(maxNb, barrierCellZ[c - BARRIER_NX]);
        if (iy + 1 < BARRIER_NY && barrierKnown[c + BARRIER_NX])
          maxNb = Math.max(maxNb, barrierCellZ[c + BARRIER_NX]);
        if (
          Number.isFinite(maxNb) &&
          barrierCellZ[c] < maxNb - faceUnit * 0.075
        ) {
          barrierKnown[c] = 0;
          knownCellCount--;
        }
      }
    }
  }

  // Harmonic Laplace inpainting across unpopulated cells (e.g. under sculpted 3D mustache/beard islands)
  // smoothly interpolates skin depth between sub-nasal philtrum, lateral cheeks/commissures, and lower lip/chin!
  if (knownCellCount > 0 && knownCellCount < BARRIER_NX * BARRIER_NY) {
    for (let iy = 0; iy < BARRIER_NY; iy++) {
      for (let ix = 0; ix < BARRIER_NX; ix++) {
        const c = iy * BARRIER_NX + ix;
        if (barrierKnown[c]) continue;
        let bestD2 = Infinity;
        let bestZ = fallbackAnteriorZ;
        for (let ky = 0; ky < BARRIER_NY; ky++) {
          for (let kx = 0; kx < BARRIER_NX; kx++) {
            const kc = ky * BARRIER_NX + kx;
            if (!barrierKnown[kc]) continue;
            const d2 = (kx - ix) * (kx - ix) + (ky - iy) * (ky - iy);
            if (d2 < bestD2) {
              bestD2 = d2;
              bestZ = barrierCellZ[kc];
            }
          }
        }
        barrierCellZ[c] = bestZ;
      }
    }

    const barrierScratch = new Float32Array(barrierCellZ);
    for (let iter = 0; iter < 22; iter++) {
      for (let iy = 0; iy < BARRIER_NY; iy++) {
        for (let ix = 0; ix < BARRIER_NX; ix++) {
          const c = iy * BARRIER_NX + ix;
          if (barrierKnown[c]) {
            barrierScratch[c] = barrierCellZ[c];
            continue;
          }
          let sum = 0;
          let cnt = 0;
          if (ix > 0) {
            sum += barrierCellZ[c - 1];
            cnt++;
          }
          if (ix + 1 < BARRIER_NX) {
            sum += barrierCellZ[c + 1];
            cnt++;
          }
          if (iy > 0) {
            sum += barrierCellZ[c - BARRIER_NX];
            cnt++;
          }
          if (iy + 1 < BARRIER_NY) {
            sum += barrierCellZ[c + BARRIER_NX];
            cnt++;
          }
          barrierScratch[c] = cnt > 0 ? sum / cnt : barrierCellZ[c];
        }
      }
      barrierCellZ.set(barrierScratch);
    }
  }

  const getFaceSkinBarrierZ = (x: number, y: number): number => {
    if (knownCellCount === 0) return -Infinity;
    if (
      x < barrierMinX ||
      x > barrierMaxX ||
      y < barrierMinY ||
      y > barrierMaxY
    ) {
      return -Infinity;
    }
    const fx = THREE.MathUtils.clamp(
      (x - barrierMinX) * barrierInvSpanX * BARRIER_NX - 0.5,
      0,
      BARRIER_NX - 1.0001
    );
    const fy = THREE.MathUtils.clamp(
      (y - barrierMinY) * barrierInvSpanY * BARRIER_NY - 0.5,
      0,
      BARRIER_NY - 1.0001
    );
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(BARRIER_NX - 1, x0 + 1);
    const y1 = Math.min(BARRIER_NY - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const z00 = barrierCellZ[y0 * BARRIER_NX + x0];
    const z10 = barrierCellZ[y0 * BARRIER_NX + x1];
    const z01 = barrierCellZ[y1 * BARRIER_NX + x0];
    const z11 = barrierCellZ[y1 * BARRIER_NX + x1];
    const z0 = z00 * (1 - tx) + z10 * tx;
    const z1 = z01 * (1 - tx) + z11 * tx;
    return z0 * (1 - ty) + z1 * ty;
  };

  // 4. Measure 5 Semantic Volumes (Head Hair, Mustache, Sculpted Beard, Textured Stubble, Eyebrows)
  let scalpHairArea = 0;
  let drapedBelowChinArea = 0;
  // Draped surface behind or beside the head (excludes the front-central band, where a long
  // beard or a collar would sit, and keyed accessories), and the lowest vertex it reaches.
  let drapedBehindOrBesideArea = 0;
  let lowestDrapedBehindOrBesideY = Infinity;
  const accessoryKeying =
    options.accessoryKeying ?? resolveAccessoryKeying(surface, config, chromaActive);
  let centralMustacheArea = 0;
  let philtrumMustacheArea = 0;
  let sculptedChinBeardArea = 0;
  let paintedStubbleArea = 0;
  let paintedEyebrowArea = 0;
  const jawGreenScores: number[] = [];

  let mustacheMinY = mouthCleftY;
  let mustacheMaxY = noseY - faceUnit * 0.03;
  let foundMustacheMinY = Infinity;
  let foundMustacheMaxY = -Infinity;

  for (let t = 0; t < totalTriangles; t++) {
    const s = samples[t];
    if (s.area < 1e-9) continue;

    const absDx = Math.abs(s.px - noseX);

    // Surgical 3D Oral / Nasal / Inner-Lip Cavity Exclusion using reconstructed exterior facial skin barrier
    const localSkinBarrierZ = getFaceSkinBarrierZ(s.px, s.py);
    const oralMarginZ = Math.max(0.0045, faceUnit * 0.046);
    const inOralOrNasalCavity =
      absDx <= faceUnit * 0.42 &&
      s.py >= chinY + faceUnit * 0.02 &&
      s.py <= noseY + faceUnit * 0.05 &&
      s.pz > craniumCz - craniumRz * 0.28 &&
      ((Number.isFinite(localSkinBarrierZ) &&
        s.pz < localSkinBarrierZ - oralMarginZ) ||
        (s.pz <
          (Number.isFinite(localSkinBarrierZ)
            ? localSkinBarrierZ - oralMarginZ * 0.35
            : noseZ - faceUnit * 0.14) &&
          (s.pnz < -0.04 || s.nz < -0.08)) ||
        (chromaActive &&
          absDx < faceUnit * 0.34 &&
          s.py >= mouthCleftY - faceUnit * 0.22 &&
          s.py <= noseY - faceUnit * 0.06 &&
          s.pz < noseZ - faceUnit * 0.25));
    if (inOralOrNasalCavity) continue;

    // Check mandibular jaw/cheek chroma modulation BEFORE rejecting chroma-keyed faces so we detect painted stubble!
    const inMustacheBox =
      absDx <= faceUnit * 0.42 &&
      s.py >= mouthCleftY - faceUnit * 0.03 &&
      s.py <= noseY + faceUnit * 0.04 &&
      s.pz >=
        (Number.isFinite(localSkinBarrierZ)
          ? localSkinBarrierZ - oralMarginZ
          : noseZ - faceUnit * 0.24);

    const inJawStubbleEnvelope =
      chromaActive &&
      !inMustacheBox &&
      absDx <= faceUnit * 0.65 &&
      s.py >= chinY - faceUnit * 0.12 &&
      s.py <= noseY - faceUnit * 0.1 &&
      s.pz >= noseZ - faceUnit * 0.74 &&
      s.ny > -0.68;

    if (inJawStubbleEnvelope) {
      jawGreenScores.push(s.greenScore);
      if (
        s.greenScore > config.chromaThreshold &&
        s.greenScore < skinGreenBaseline * 0.7
      ) {
        paintedStubbleArea += s.area;
      }
    }

    // Supra-orbital eyebrow arch check (detects painted/sculpted dark brows above the eyes)
    const inEyebrowEnvelope =
      chromaActive &&
      absDx >= faceUnit * 0.09 &&
      absDx <= faceUnit * 0.45 &&
      s.py >= browY - faceUnit * 0.09 &&
      s.py <= browY + faceUnit * 0.12 &&
      s.pz >= noseZ - faceUnit * 0.28 &&
      s.pnz > 0.25;

    if (
      inEyebrowEnvelope &&
      s.greenScore < Math.max(config.chromaThreshold * 1.35, skinGreenBaseline * 0.48)
    ) {
      paintedEyebrowArea += s.area;
    }

    if (chromaActive && s.greenScore > config.chromaThreshold) continue;

    const inChinBeardBox =
      absDx <= faceUnit * 0.54 &&
      s.py >= chinY - faceUnit * 0.16 &&
      s.py < mouthCleftY - faceUnit * 0.04 &&
      s.pz >= noseZ - faceUnit * 0.46;

    if (inMustacheBox) {
      centralMustacheArea += s.area;
      if (absDx <= faceUnit * 0.24) {
        philtrumMustacheArea += s.area;
      }
      if (s.pnz > 0.08 && s.ny > -0.52) {
        if (s.py < foundMustacheMinY) foundMustacheMinY = s.py;
        if (s.py > foundMustacheMaxY) foundMustacheMaxY = s.py;
      }
    } else if (inChinBeardBox) {
      sculptedChinBeardArea += s.area;
    } else if (inEyebrowEnvelope) {
      // Already counted in paintedEyebrowArea
    } else if (s.py < chinY - faceUnit * 0.18) {
      drapedBelowChinArea += s.area;
      const isKeyedAccessory =
        accessoryKeying.active &&
        (s.accessoryScore ?? 0) >= accessoryKeying.threshold;
      if (!isKeyedAccessory && (s.pz < craniumCz || absDx > faceUnit * 0.5)) {
        drapedBehindOrBesideArea += s.area;
        // Lowest vertex, not the centroid: the bounds come from vertices, and a coarse
        // bottom row of triangles has its centroids well above the cut it touches.
        const lowestVertexY = Math.min(
          rawPositions[triRawIndices[t * 3] * 3 + 1],
          rawPositions[triRawIndices[t * 3 + 1] * 3 + 1],
          rawPositions[triRawIndices[t * 3 + 2] * 3 + 1]
        );
        if (lowestVertexY < lowestDrapedBehindOrBesideY) {
          lowestDrapedBehindOrBesideY = lowestVertexY;
        }
      }
    } else {
      scalpHairArea += s.area;
    }
  }

  if (foundMustacheMinY < foundMustacheMaxY) {
    mustacheMinY = foundMustacheMinY;
    mustacheMaxY = foundMustacheMaxY;
  }

  // Heuristic 1: Hairstyle Type
  let detectedHairstyle: ResolvedHairstyleType = 'shortMedium';
  const totalHairRef = Math.max(
    1e-6,
    scalpHairArea +
      drapedBelowChinArea +
      centralMustacheArea +
      sculptedChinBeardArea
  );
  // A bust cut off shortly below the chin leaves little room for draped hair, so the area
  // ratios below can miss long hair (head + hair busts with no shoulders). Hair hanging behind
  // or beside the head down to the bottom cut of the bust continues past it, so it is long.
  const bustDepthBelowChin = chinY - boundsMin.y;
  const longHairByArea =
    drapedBelowChinArea / Math.max(1e-6, scalpHairArea + drapedBelowChinArea) >
      0.13 ||
    (bustDepthBelowChin > faceUnit * 1.15 &&
      drapedBelowChinArea > totalHairRef * 0.04);
  const hairHangsToBustCut =
    bustDepthBelowChin >= faceUnit * 0.6 &&
    lowestDrapedBehindOrBesideY <= boundsMin.y + faceUnit * 0.1 &&
    drapedBehindOrBesideArea > totalHairRef * 0.04;
  if (scalpHairArea + drapedBelowChinArea < totalHairRef * 0.08) {
    detectedHairstyle = 'none';
  } else if (longHairByArea || hairHangsToBustCut) {
    detectedHairstyle = 'longFemale';
  } else {
    detectedHairstyle = 'shortMedium';
  }
  // The stubble and eyebrow suppression below stays tied to the area-ratio rules it was tuned
  // with. Hair found only by the bust-cut rule hangs behind or beside the head, so the face
  // zones keep their own evidence (and stubble still points to male).
  const suppressFaceZonesForLongHair =
    detectedHairstyle === 'longFemale' && longHairByArea;

  // Heuristic 2: 5-Zone Facial Hair & Stubble Detection
  let hasMustache = false;
  let hasBeard = false;
  let hasStubble = false;
  let hasEyebrows = false;

  if (chromaActive) {
    const mustacheRefUnit = faceUnit * faceUnit * 0.022;
    const philtrumRefUnit = faceUnit * faceUnit * 0.008;
    const beardRefUnit = faceUnit * faceUnit * 0.036;
    const stubbleRefUnit = faceUnit * faceUnit * 0.055;
    const browRefUnit = faceUnit * faceUnit * 0.009;

    hasMustache =
      centralMustacheArea > mustacheRefUnit &&
      philtrumMustacheArea > philtrumRefUnit;
    hasBeard = sculptedChinBeardArea > beardRefUnit;

    jawGreenScores.sort((a, b) => a - b);
    const jawGreenMedian =
      jawGreenScores.length >= 16
        ? jawGreenScores[Math.floor(jawGreenScores.length * 0.5)]
        : skinGreenBaseline;

    // Stubble is present when the lower jaw has dark textured streaks reducing median greenScore < 68% of bare forehead green!
    hasStubble =
      !hasBeard &&
      !suppressFaceZonesForLongHair &&
      paintedStubbleArea > stubbleRefUnit &&
      jawGreenMedian < skinGreenBaseline * 0.68;

    hasEyebrows =
      !suppressFaceZonesForLongHair && paintedEyebrowArea > browRefUnit;
  }

  let detectedFacialHair: ResolvedFacialHairMode = 'none';
  if (hasMustache && hasBeard) {
    detectedFacialHair = 'mustacheAndBeard';
  } else if (hasMustache) {
    detectedFacialHair = 'mustacheOnly';
  } else if (hasBeard) {
    detectedFacialHair = 'beardOnly';
  }

  // Facial hair points to male and long draped hair without facial hair to female. With neither
  // cue the archetype stays undetermined instead of defaulting to male (short hair alone does
  // not tell, and a missed long-hair detection must not turn a female head into a male one).
  const archetypeEvidence: HeadArchetypeEvidence =
    hasMustache || hasBeard || hasStubble
      ? 'facialHair'
      : detectedHairstyle === 'longFemale'
        ? 'longHair'
        : 'none';
  const detectedArchetype: DetectedHeadArchetype =
    archetypeEvidence === 'facialHair'
      ? 'male'
      : archetypeEvidence === 'longHair'
        ? 'female'
        : 'undetermined';

  const resolvedArchetype: DetectedHeadArchetype =
    characterArchetype === 'auto' ? detectedArchetype : characterArchetype;

  // Resolve Hairstyle Type (respecting characterArchetype if hairstyleType is 'auto')
  let resolvedHairstyle: ResolvedHairstyleType;
  if (hairstyleType !== 'auto') {
    resolvedHairstyle = hairstyleType;
  } else if (characterArchetype === 'female') {
    resolvedHairstyle =
      detectedHairstyle === 'none' ? 'none' : 'longFemale';
  } else if (characterArchetype === 'male' && detectedHairstyle === 'longFemale') {
    resolvedHairstyle = 'shortMedium';
  } else {
    resolvedHairstyle = detectedHairstyle;
  }

  // Resolve legacy combined facialHairMode first
  let baseWantMustache = hasMustache;
  let baseWantBeard = hasBeard;
  let baseWantStubble = hasStubble;

  if (characterArchetype === 'female' && facialHairMode === 'auto') {
    baseWantMustache = false;
    baseWantBeard = false;
    baseWantStubble = false;
  } else if (facialHairMode !== 'auto') {
    baseWantMustache =
      facialHairMode === 'mustacheOnly' ||
      facialHairMode === 'mustacheAndBeard';
    baseWantBeard =
      facialHairMode === 'beardOnly' || facialHairMode === 'mustacheAndBeard';
    if (facialHairMode === 'none') {
      baseWantStubble = false;
    }
  }

  const detectedZones: SemanticZonePresenceFlags = {
    headHair: detectedHairstyle !== 'none',
    mustache: hasMustache,
    beard: hasBeard,
    stubble: hasStubble,
    eyebrows: hasEyebrows,
  };

  // Apply explicit per-zone switches ('auto' | 'on' | 'off') from Wizard Step 2
  const resolvedZones: SemanticZonePresenceFlags = {
    headHair: resolveZoneToggle(
      config.enableScalpHair,
      resolvedHairstyle !== 'none'
    ),
    mustache: resolveZoneToggle(config.enableMustache, baseWantMustache),
    beard: resolveZoneToggle(config.enableBeard, baseWantBeard),
    stubble: resolveZoneToggle(config.enableStubble, baseWantStubble),
    eyebrows: resolveZoneToggle(config.enableEyebrows, hasEyebrows),
  };

  if (!resolvedZones.headHair) {
    resolvedHairstyle = 'none';
  } else if (resolvedHairstyle === 'none') {
    resolvedHairstyle =
      resolvedArchetype === 'female' ? 'longFemale' : 'shortMedium';
  }

  // The resolved long profile comes only from the Auto bust-cut rule (not from the area-ratio
  // rules nor a manual choice): Stage 3 then keeps its short-hair face-zone behavior.
  const longHairFromBustCutOnly =
    resolvedHairstyle === 'longFemale' &&
    hairstyleType === 'auto' &&
    characterArchetype === 'auto' &&
    detectedHairstyle === 'longFemale' &&
    !longHairByArea;

  let resolvedFacialHair: ResolvedFacialHairMode = 'none';
  if (resolvedZones.mustache && resolvedZones.beard) {
    resolvedFacialHair = 'mustacheAndBeard';
  } else if (resolvedZones.mustache) {
    resolvedFacialHair = 'mustacheOnly';
  } else if (resolvedZones.beard) {
    resolvedFacialHair = 'beardOnly';
  }

  // 5. Infer anatomical scalp growth root points (front parting, top crown, back whorl) snapped onto upper hair surface,
  //    or apply user-edited root points from Blender-style Tab Edit Mode.
  const snapToUpperHairSurface = (
    tx: number,
    ty: number,
    tz: number
  ): [number, number, number] => {
    let bestD2 = Infinity;
    let bx = tx;
    let by = ty;
    let bz = tz;
    const minSnapY = Math.max(browY, boundsMin.y + heightSpan * 0.56);
    for (let t = 0; t < totalTriangles; t++) {
      const s = samples[t];
      if (s.area < 1e-9 || s.py < minSnapY) continue;
      if (chromaActive && s.greenScore > config.chromaThreshold) continue;
      const dx = s.px - tx;
      const dy = s.py - ty;
      const dz = s.pz - tz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bx = s.px;
        by = s.py;
        bz = s.pz;
      }
    }
    return [bx, by, bz];
  };

  const autoTopY = Math.min(boundsMax.y - heightSpan * 0.025, craniumCy + craniumRy * 0.92);
  const autoFrontZ = craniumCz + craniumRz * 0.36;
  const autoMidZ = craniumCz - craniumRz * 0.06;
  const autoBackZ = craniumCz - craniumRz * 0.44;

  const autoRootPoints: [number, number, number][] = [
    snapToUpperHairSurface(craniumCx, autoTopY - heightSpan * 0.035, autoFrontZ),
    snapToUpperHairSurface(craniumCx, autoTopY, autoMidZ),
    snapToUpperHairSurface(craniumCx, autoTopY - heightSpan * 0.045, autoBackZ),
  ];

  // Deduplicate any auto points that snapped too close on compact hair meshes
  const dedupedAutoRoots: [number, number, number][] = [];
  for (const pt of autoRootPoints) {
    const tooClose = dedupedAutoRoots.some(
      (o) =>
        Math.hypot(pt[0] - o[0], pt[1] - o[1], pt[2] - o[2]) <
        Math.max(0.055, faceUnit * 0.14)
    );
    if (!tooClose) dedupedAutoRoots.push(pt);
  }
  if (dedupedAutoRoots.length === 0) {
    dedupedAutoRoots.push([craniumCx, autoTopY, autoMidZ]);
  }

  const rawCustomRoots = config.customRootPoints;
  const validCustomRoots: [number, number, number][] = Array.isArray(rawCustomRoots)
    ? rawCustomRoots
        .filter(
          (p): p is [number, number, number] =>
            Array.isArray(p) &&
            p.length === 3 &&
            Number.isFinite(p[0]) &&
            Number.isFinite(p[1]) &&
            Number.isFinite(p[2])
        )
        .map((p) => [p[0], p[1], p[2]])
    : [];

  const isCustomRootPoints = validCustomRoots.length > 0;
  const hairRootPoints = isCustomRootPoints ? validCustomRoots : dedupedAutoRoots;

  let resolvedCraniumCx = craniumCx;
  let resolvedCraniumCy = craniumCy;
  let resolvedCraniumCz = craniumCz;
  if (isCustomRootPoints) {
    let sx = 0;
    let sy = 0;
    let sz = 0;
    for (const pt of hairRootPoints) {
      sx += pt[0];
      sy += pt[1];
      sz += pt[2];
    }
    const invN = 1 / hairRootPoints.length;
    resolvedCraniumCx = sx * invN;
    resolvedCraniumCy = Math.min(
      boundsMax.y - craniumRy * 0.42,
      sy * invN - craniumRy * 0.72
    );
    resolvedCraniumCz = sz * invN;
  }

  return {
    resolvedHairstyle,
    resolvedFacialHair,
    detectedHairstyle,
    detectedFacialHair,
    detectedArchetype,
    resolvedArchetype,
    archetypeEvidence,
    longHairFromBustCutOnly,
    detectedZones,
    resolvedZones,
    skinGreenBaseline,
    noseTip: [noseX, noseY, noseZ],
    foreheadHairlineY,
    browY,
    mouthCleftY,
    chinY,
    faceUnit,
    mustacheMinY,
    mustacheMaxY,
    craniumCenter: [resolvedCraniumCx, resolvedCraniumCy, resolvedCraniumCz],
    craniumRadii: [craniumRx, craniumRy, craniumRz],
    earCenter,
    earRadii,
    hasExposedRightEar,
    hasExposedLeftEar,
    hairRootPoints,
    isCustomRootPoints,
    referenceHairPigment,
    skinChromaColor,
    getFaceSkinBarrierZ,
  };
}
