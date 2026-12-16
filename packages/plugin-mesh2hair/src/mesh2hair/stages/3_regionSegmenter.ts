import * as THREE from 'three';
import type {
  AnalyzedSurface,
  FacialSemanticAnalysis,
  NearestSurfaceQuery,
  RigidCuffAnchor,
  SegmentationConfig,
  SegmentedHairVolume,
  SemanticZoneTriangleCounts,
} from '../types';
import {
  analyzeHairSemantics,
  resolveAccessoryKeying,
  resolveRequestedSemantics,
} from './3a_semanticClassifier';
import {
  buildMacroLockDiagnosticGeometries,
  extractMacroLocks,
} from './3b_macroLockAnalyzer';

function hashCell(ix: number, iy: number, iz: number): number {
  return (
    ((ix + 512) & 1023) |
    (((iy + 512) & 1023) << 10) |
    (((iz + 512) & 1023) << 20)
  );
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0 || 1e-6)));
  return t * t * (3 - 2 * t);
}

/**
 * Evaluates the globally coherent anatomical Cranial Geodesic Polarity Director `P_cranial(x)`
 * (Headington 1984; Ziering & Kuntz 2013; Takashima 1998):
 * - Eliminates 180-degree sign ambiguity on 3D principal curvature ridges and 2D UV Sobel gradients.
 * - Radiates smoothly from the posterior-superior parietal whorl (`shortMedium`), sagittal crown parting
 *   (`longFemale`), or user-edited `Tab` Growth Root Hubs (`isCustomRootPoints`).
 */
export function evaluateCranialPolarityAt(
  px: number,
  py: number,
  pz: number,
  pnx: number,
  pny: number,
  pnz: number,
  semantics: FacialSemanticAnalysis,
  outDir: Float32Array,
  outOffset = 0,
  earApexYOverride?: number
): void {
  const [noseX, , noseZ] = semantics.noseTip;
  const [cranCx, cranCy, cranCz] = semantics.craniumCenter;
  const [cranRx, cranRy, cranRz] = semantics.craniumRadii;
  const [earCx, earCy, earCz] = semantics.earCenter;
  const [earRx, earRy, earRz] = semantics.earRadii;
  const { browY, chinY, foreheadHairlineY, faceUnit, resolvedHairstyle } =
    semantics;

  // Smooth outward cranial dome normal prevents deep curl-trench walls from inverting tangent projection
  let gnx = pnx;
  let gny = pny;
  let gnz = pnz;
  if (py >= chinY) {
    let cnx = (px - cranCx) / Math.max(1e-4, cranRx * cranRx);
    let cny = (py - cranCy) / Math.max(1e-4, cranRy * cranRy);
    let cnz = (pz - cranCz) / Math.max(1e-4, cranRz * cranRz);
    const cnl = Math.hypot(cnx, cny, cnz) || 1;
    cnx /= cnl;
    cny /= cnl;
    cnz /= cnl;

    if (resolvedHairstyle === 'shortMedium' || py >= browY) {
      const surfW = resolvedHairstyle === 'shortMedium' ? 0.24 : 0.4;
      gnx = cnx * (1 - surfW) + pnx * surfW;
      gny = cny * (1 - surfW) + pny * surfW;
      gnz = cnz * (1 - surfW) + pnz * surfW;
      const gnl = Math.hypot(gnx, gny, gnz) || 1;
      gnx /= gnl;
      gny /= gnl;
      gnz /= gnl;
    }
  }

  let dirX = 0;
  let dirY = -1;
  let dirZ = 0;

  if (semantics.isCustomRootPoints && semantics.hairRootPoints.length > 0) {
    const roots = semantics.hairRootPoints;
    let outX = 0;
    let outY = 0;
    let outZ = 0;
    let wSum = 0;
    let minDist = Infinity;

    for (let k = 0; k < roots.length; k++) {
      const rpt = roots[k];
      const vx = px - rpt[0];
      const vy = py - rpt[1];
      const vz = pz - rpt[2];
      const d = Math.hypot(vx, vy, vz);
      if (d < minDist) minDist = d;
      const invD = d > 1e-5 ? 1 / d : 0;
      const w = 1 / (d * d * d + 0.0025);
      outX += vx * invD * w;
      outY += vy * invD * w;
      outZ += vz * invD * w;
      wSum += w;
    }
    if (wSum > 1e-6) {
      outX /= wSum;
      outY /= wSum;
      outZ /= wSum;
    }
    const radDot = outX * gnx + outY * gny + outZ * gnz;
    outX -= radDot * gnx;
    outY -= radDot * gny;
    outZ -= radDot * gnz;
    const radLen = Math.hypot(outX, outY, outZ) || 1;
    outX /= radLen;
    outY /= radLen;
    outZ /= radLen;

    const gravMix = smoothstep(0.08, 0.54, minDist) * 0.46;
    dirX = outX * (1 - gravMix);
    dirY = outY * (1 - gravMix) - gravMix;
    dirZ = outZ * (1 - gravMix);
  } else if (resolvedHairstyle === 'shortMedium') {
    // Swept-Back / Pompadour Short-to-Medium Haircut (`от лба назад` + swept-back temples around ear):
    // - Frontal hairline climbs UP and BACKWARD (+Y, -Z) over the pompadour crown (never +Z downward bangs onto forehead!)
    // - Crown sweeps continuously front-to-back (-Z) into downward occipital/nape taper (-Z, -Y)
    // - Lateral temples (`виски`) sweep BACKWARD (-Z) around the upper-rear ear margin and terminate behind the ear
    const sideSign = px >= noseX ? 1 : -1;
    const absDx = Math.abs(px - noseX);

    const lateralAlpha = smoothstep(cranRx * 0.46, cranRx * 0.82, absDx);
    const frontAlpha = smoothstep(
      cranCz - cranRz * 0.05,
      cranCz + cranRz * 0.78,
      pz
    );
    const backAlpha = smoothstep(
      cranCz - cranRz * 0.08,
      cranCz - cranRz * 0.74,
      pz
    );
    const lowerNapeAlpha = smoothstep(
      earCy + faceUnit * 0.18,
      chinY + faceUnit * 0.05,
      py
    );

    // Central frontal -> crown -> occiput sweep (`от лба назад`)
    const crownX = sideSign * (0.14 + 0.08 * (1 - backAlpha));
    const crownY = THREE.MathUtils.lerp(
      THREE.MathUtils.lerp(-0.08, 0.62, frontAlpha),
      -0.9,
      Math.max(backAlpha, lowerNapeAlpha * 0.85)
    );
    const crownZ = THREE.MathUtils.lerp(-0.94, -0.38, backAlpha);

    // Lateral temple (`виски`) -> behind-ear tuck vector (never droops straight vertically across the ear!)
    const hasSideEar =
      sideSign >= 0
        ? (semantics.hasExposedRightEar ?? true)
        : (semantics.hasExposedLeftEar ?? true);
    let templeX = sideSign * 0.1;
    let templeY = -0.22;
    let templeZ = -0.96;
    if (hasSideEar && pz > earCz - earRz * 1.1) {
      // Aim lateral temple locks cleanly backward toward the upper retro-auricular sulcus behind the ear
      const gateX = sideSign * Math.max(cranRx * 0.76, earCx - earRx * 0.15);
      const gateY = earCy + earRy * 0.42;
      const gateZ = earCz - earRz * 1.18;
      const gvx = gateX - px;
      const gvy = gateY - py;
      const gvz = Math.min(-0.04, gateZ - pz);
      const gvl = Math.hypot(gvx, gvy, gvz) || 1;
      templeX = (gvx / gvl) * 0.35 + sideSign * 0.08;
      templeY = THREE.MathUtils.clamp((gvy / gvl) * 0.65 - 0.1, -0.46, 0.18);
      templeZ = Math.min(-0.82, gvz / gvl);
    }

    const templeWeight =
      lateralAlpha *
      (1 - 0.72 * backAlpha) *
      (1 - smoothstep(foreheadHairlineY + faceUnit * 0.02, foreheadHairlineY + faceUnit * 0.24, py));

    dirX = crownX * (1 - templeWeight) + templeX * templeWeight;
    dirY = crownY * (1 - templeWeight) + templeY * templeWeight;
    dirZ = crownZ * (1 - templeWeight) + templeZ * templeWeight;
  } else {
    // Long / Draped Hairstyle (Female or Long-Haired Male):
    // - Upper sagittal parting radiates outward (±X) & backward (-Z) — zero artificial straight bangs on center forehead!
    // - Lateral temple & parietal locks funnel diagonally (-Y, -Z) around and BEHIND the ear (`закладываются за ухо`)
    //   and continue seamlessly down the posterior retro-auricular hair column!
    const sideSign = px >= noseX ? 1 : -1;
    const absDx = Math.abs(px - noseX);

    if (py < chinY + faceUnit * 0.04) {
      dirX = sideSign * 0.05;
      dirY = -0.98;
      dirZ = pz >= cranCz ? 0.08 : -0.08;
    } else {
      const crownAlpha = smoothstep(
        browY + faceUnit * 0.08,
        foreheadHairlineY + faceUnit * 0.1,
        py
      );
      const frontalCenterGuard =
        (1 - smoothstep(cranRx * 0.18, cranRx * 0.62, absDx)) *
        smoothstep(cranCz, noseZ - faceUnit * 0.2, pz) *
        smoothstep(browY, foreheadHairlineY - faceUnit * 0.04, py);

      // Crown parting sweeps outward & backward (never straight forward/down over center forehead)
      const partX = sideSign * (0.58 + 0.24 * frontalCenterGuard);
      const partY = -0.52 + 0.22 * frontalCenterGuard;
      const partZ = -0.36 - 0.26 * frontalCenterGuard;

      let drapeX = sideSign * 0.12;
      let drapeY = -0.93;
      let drapeZ = pz >= noseZ - faceUnit * 0.42 ? 0.1 : -0.24;

      const partWeight = 0.22 + 0.56 * crownAlpha;
      dirX = partX * partWeight + drapeX * (1 - partWeight);
      dirY = partY * partWeight + drapeY * (1 - partWeight);
      dirZ = partZ * partWeight + drapeZ * (1 - partWeight);

      // Length-adaptive Behind-the-Ear Tuck Funnel (`закладывание локона за ухо`):
      // Guides the lateral temple/parietal dome diagonally behind the exposed ear cutout into the posterior column
      // while leaving anterior face-framing tendrils (`pz > noseZ - 0.40 * faceUnit`) 100% free!
      const hasSideEar =
        sideSign >= 0
          ? (semantics.hasExposedRightEar ?? true)
          : (semantics.hasExposedLeftEar ?? true);
      if (hasSideEar) {
        const latT = smoothstep(cranRx * 0.44, cranRx * 0.68, absDx);
        const yLowT = smoothstep(
          earCy - faceUnit * 0.12,
          earCy + faceUnit * 0.04,
          py
        );
        const yHighT =
          1 -
          smoothstep(
            foreheadHairlineY + faceUnit * 0.02,
            foreheadHairlineY + faceUnit * 0.22,
            py
          );
        const zFrontT =
          1 -
          smoothstep(
            noseZ - faceUnit * 0.48,
            noseZ - faceUnit * 0.34,
            pz
          );
        const zBackT = smoothstep(
          earCz - earRz * 2.1,
          earCz - earRz * 0.55,
          pz
        );
        const earTuckAlpha = latT * yLowT * yHighT * zFrontT * zBackT;

        if (earTuckAlpha > 0.01) {
          // Two-phase Behind-the-Ear S-Arch:
          // 1) In front of ear apex (`pz > earCz - earRz * 0.3`): clear OVER the supra-auricular cutout arch (`earCy + faceUnit * 0.25`)
          // 2) Past ear apex (`pz <= earCz - earRz * 0.3`): bend smoothly downward into the retro-auricular back hair column!
          const pastEarApex = smoothstep(
            earCz + earRz * 0.68,
            earCz - earRz * 1.18,
            pz
          );
          const supraEarApexY =
            earApexYOverride !== undefined
              ? earApexYOverride + 0.014
              : earCy + Math.max(earRy * 1.55, faceUnit * 0.27);
          const gateX = sideSign * Math.max(cranRx * 0.72, earCx - earRx * 0.24);
          const gateY = THREE.MathUtils.lerp(
            supraEarApexY,
            earCy - faceUnit * 0.16,
            pastEarApex
          );
          const gateZ = THREE.MathUtils.lerp(
            earCz - earRz * 0.92,
            earCz - earRz * 1.65,
            pastEarApex
          );

          let tx = gateX - px;
          let ty = gateY - py;
          let tz = Math.min(-0.06, gateZ - pz);
          const tl = Math.hypot(tx, ty, tz) || 1;
          tx = (tx / tl) * (1 - pastEarApex * 0.65);
          ty = (ty / tl) * (1 - pastEarApex * 0.52) - 0.92 * pastEarApex * 0.52;
          tz = (tz / tl) * (1 - pastEarApex * 0.45) - 0.28 * pastEarApex * 0.45;
          const tnl = Math.hypot(tx, ty, tz) || 1;
          tx /= tnl;
          ty /= tnl;
          tz /= tnl;

          const tuckW = Math.min(0.94, earTuckAlpha * 0.94);
          dirX = dirX * (1 - tuckW) + tx * tuckW;
          dirY = dirY * (1 - tuckW) + ty * tuckW;
          dirZ = dirZ * (1 - tuckW) + tz * tuckW;
        }
      }
    }
  }

  // Project onto smooth guide tangent plane so polarity lies cleanly along the head/lock surface
  const dDotN = dirX * gnx + dirY * gny + dirZ * gnz;
  dirX -= dDotN * gnx;
  dirY -= dDotN * gny;
  dirZ -= dDotN * gnz;
  const dl = Math.hypot(dirX, dirY, dirZ);
  if (dl > 1e-5) {
    outDir[outOffset] = dirX / dl;
    outDir[outOffset + 1] = dirY / dl;
    outDir[outOffset + 2] = dirZ / dl;
  } else {
    let fx: number;
    let fy: number;
    let fz: number;
    if (Math.abs(gny) < 0.9) {
      fx = gny * gnx;
      fy = -1 + gny * gny;
      fz = gny * gnz;
    } else {
      fx = gnz * gnx;
      fy = gnz * gny;
      fz = -1 + gnz * gnz;
    }
    const fl = Math.hypot(fx, fy, fz) || 1;
    outDir[outOffset] = fx / fl;
    outDir[outOffset + 1] = fy / fl;
    outDir[outOffset + 2] = fz / fl;
  }
}

/**
 * Stage 3:
 * 1. Runs Stage 3a 5-Zone Semantic & Facial Landmark Analyzer (`analyzeHairSemantics`).
 * 2. Honors manual 3D brush overrides (`config.manualTriangleOverrides`) + automatic 5-zone segmentation:
 *    - `0 = head_hair` (cranial scalp, temporal/supra-auricular dermal underlayer & long locks)
 *    - `1 = mustache` (sub-nasal maxillary arch)
 *    - `2 = beard` (sculpted mandibular 3D beard)
 *    - `3 = stubble` (short mandibular/cheek follicles textured over chroma-keyed jaw skin)
 *    - `4 = eyebrows` (supra-orbital left/right eyebrow arches)
 * 3. Reconstructs natural Temporal, Preauricular & Supra-Auricular Dermal Underlayer (`dermalUnderlayerMask`)
 *    under overhanging locks while strictly excluding the 3D ear pinna & preserving 100% of mannequin skin triangles.
 * 4. Solves the globally coherent Cranial Geodesic Polarity Field (`cranialPolarityDirections`) and extracts
 *    unidirectional Stage 3b Geodesic Macro-Locks (`extractMacroLocks`) for `groupId = 0`.
 */
export function segmentHairVolume(
  surface: AnalyzedSurface,
  config: SegmentationConfig
): SegmentedHairVolume {
  const { samples, totalTriangles, triWeldedIndices, weldedPositions } =
    surface;
  const { useChromaKey } = resolveRequestedSemantics(config);
  const chromaActive = useChromaKey && surface.hasChromaKeyMask;
  // Optional non-melanin rigid accessory keying (e.g. cyan/blue/violet hair cuffs & ties), resolved
  // once BEFORE despill and shared with the classifier.
  const accessoryKeying = resolveAccessoryKeying(surface, config, chromaActive);
  const semantics = analyzeHairSemantics(surface, config, { accessoryKeying });

  const {
    resolvedHairstyle,
    resolvedZones,
    detectedZones,
    skinGreenBaseline,
    noseTip,
    foreheadHairlineY,
    browY,
    mouthCleftY,
    chinY,
    faceUnit,
    mustacheMinY,
    mustacheMaxY,
    craniumCenter,
    craniumRadii,
    earCenter,
    earRadii,
    referenceHairPigment,
  } = semantics;

  const [noseX, noseY, noseZ] = noseTip;
  const [cranCx, cranCy, cranCz] = craniumCenter;
  const [cranRx, cranRy, cranRz] = craniumRadii;
  const [earCx, earCy, earCz] = earCenter;
  const [earRx, earRy, earRz] = earRadii;

  const manualOverrides =
    config.manualTriangleOverrides &&
    config.manualTriangleOverrides.length === totalTriangles
      ? config.manualTriangleOverrides
      : null;

  const activeMask = new Uint8Array(totalTriangles);
  const dermalUnderlayerMask = new Uint8Array(totalTriangles);
  const accessoryTriangleMask = new Uint8Array(totalTriangles);
  const oralCavityMask = new Uint8Array(totalTriangles);
  const mannequinFacialBevelMask = new Uint8Array(totalTriangles);
  const triangleZoneIds = new Int8Array(totalTriangles).fill(-1);
  const activeList: number[] = [];
  const rawGroupList: number[] = [];
  let keyedSkinList: number[] = [];

  const zoneCounts: SemanticZoneTriangleCounts = {
    headHair: 0,
    mustache: 0,
    beard: 0,
    stubble: 0,
    eyebrows: 0,
    excludedSkin: 0,
    accessory: 0,
  };

  const { threshold: accThreshold, active: accessoryKeyActive } = accessoryKeying;

  // Long hair switches the face zones to long-hair rules (no anatomical beard region; with no facial
  // zone resolved, every non-skin triangle outside the brow arches is head hair). Long hair found
  // only by the bust-cut rule hangs behind or beside the head, so its face zones keep the short-hair
  // rules: the bust-cut rule changes the hairstyle profile and the archetype, not the face zones.
  const longHairFaceZoneRules =
    resolvedHairstyle === 'longFemale' && !semantics.longHairFromBustCutOnly;

  // When user explicitly forces Stubble or Eyebrows ON even on bare skin without painted streaks
  const synthesizeCleanJawStubble =
    resolvedZones.stubble && !detectedZones.stubble;
  const synthesizeCleanBrows =
    resolvedZones.eyebrows && !detectedZones.eyebrows;

  for (let t = 0; t < totalTriangles; t++) {
    const s = samples[t];
    if (s.area < 1e-9) continue;

    // 0. Check manual 3D Brush Override first (`-1` = auto, `0` = force skin, `1..5` = force groupId `0..4`)
    const manualCode = manualOverrides ? manualOverrides[t] : -1;
    if (manualCode === 0) {
      keyedSkinList.push(t);
      zoneCounts.excludedSkin++;
      continue;
    }
    if (manualCode >= 1 && manualCode <= 5) {
      const forcedGroupId = manualCode - 1;
      activeMask[t] = 1;
      triangleZoneIds[t] = forcedGroupId;
      activeList.push(t);
      rawGroupList.push(forcedGroupId);
      if (forcedGroupId === 0) zoneCounts.headHair++;
      else if (forcedGroupId === 1) zoneCounts.mustache++;
      else if (forcedGroupId === 2) zoneCounts.beard++;
      else if (forcedGroupId === 3) zoneCounts.stubble++;
      else if (forcedGroupId === 4) zoneCounts.eyebrows++;
      continue;
    }

    const absDx = Math.abs(s.px - noseX);
    const localSkinBarrierZ = semantics.getFaceSkinBarrierZ(s.px, s.py);
    const oralMarginZ = Math.max(0.0045, faceUnit * 0.046);

    // Surgical 3D Internal Oral / Nasal / Pharyngeal Cavity Culling (behind parted/closed lips & anterior face skin)
    // Prevents dark inner-mouth pouch, tongue, teeth, gums, and inner lip walls from spawning mustache/beard/scalp hair!
    const inInternalOralPocket =
      absDx <= faceUnit * 0.42 &&
      s.py >= chinY - faceUnit * 0.04 &&
      s.py <= noseY + faceUnit * 0.06 &&
      s.pz > cranCz - cranRz * 0.32 &&
      ((Number.isFinite(localSkinBarrierZ) &&
        s.pz < localSkinBarrierZ - oralMarginZ) ||
        (absDx <= faceUnit * 0.36 &&
          s.pz <
            (Number.isFinite(localSkinBarrierZ)
              ? localSkinBarrierZ - oralMarginZ * 0.35
              : noseZ - faceUnit * 0.14) &&
          (s.pnz < -0.04 || s.nz < -0.08)) ||
        (chromaActive &&
          absDx < faceUnit * 0.34 &&
          s.py >= mouthCleftY - faceUnit * 0.22 &&
          s.py <= noseY - faceUnit * 0.06 &&
          s.pz < noseZ - faceUnit * 0.25));

    if (inInternalOralPocket) {
      oralCavityMask[t] = 1;
      keyedSkinList.push(t);
      zoneCounts.excludedSkin++;
      continue;
    }

    const inMustacheRegion =
      absDx <= faceUnit * 0.44 &&
      s.py >= mouthCleftY - faceUnit * 0.03 &&
      s.py <= noseY + faceUnit * 0.04 &&
      s.pz >=
        (Number.isFinite(localSkinBarrierZ)
          ? localSkinBarrierZ - oralMarginZ
          : noseZ - faceUnit * 0.25);

    // Supra-orbital Eyebrow Arch geometry test (left & right curved brow ridges above eyes)
    const browU = (absDx - faceUnit * 0.095) / (faceUnit * 0.31);
    const browArchCenterY =
      browY +
      faceUnit *
        (0.032 * Math.sin(THREE.MathUtils.clamp(browU, 0, 1) * Math.PI) -
          0.018 * Math.max(0, browU - 0.65));
    const browHalfThickness =
      faceUnit * (0.046 * (1 - 0.38 * THREE.MathUtils.clamp(browU, 0, 1)));
    const inAnatomicalBrowArch =
      browU >= 0 &&
      browU <= 1.0 &&
      Math.abs(s.py - browArchCenterY) <= browHalfThickness &&
      s.pz >= noseZ - faceUnit * 0.27 &&
      s.pnz > 0.28;

    // Mandibular Jaw / Chin / Lower-Cheek Stubble envelope (strictly outside mouth/lips & mustache)
    const inLipsExclusion =
      absDx <= faceUnit * 0.27 &&
      s.py >= mouthCleftY - faceUnit * 0.11 &&
      s.py <= mouthCleftY + faceUnit * 0.09 &&
      s.pz >= noseZ - faceUnit * 0.26;

    const cheekUpperLineY =
      mouthCleftY -
      faceUnit * 0.04 +
      smoothstep(faceUnit * 0.24, faceUnit * 0.56, absDx) * (faceUnit * 0.38);

    const inJawStubbleEnvelope =
      !inMustacheRegion &&
      !inLipsExclusion &&
      absDx <= faceUnit * 0.64 &&
      s.py >= chinY - faceUnit * 0.11 &&
      s.py <= cheekUpperLineY &&
      s.pz >= noseZ - faceUnit * 0.75 &&
      s.ny > -0.66;

    const isChromaGreen = chromaActive && s.greenScore > config.chromaThreshold;

    // Check Zone 4 (Eyebrows) & Zone 3 (Stubble) over chroma-keyed skin before discarding green faces!
    if (isChromaGreen) {
      // 4a. Eyebrows painted darkly on green forehead OR synthesized on anatomical brow arch when toggled ON
      if (resolvedZones.eyebrows && inAnatomicalBrowArch) {
        const hasDarkBrowTint = s.greenScore < skinGreenBaseline * 0.62;
        if (hasDarkBrowTint || synthesizeCleanBrows) {
          activeMask[t] = 1;
          triangleZoneIds[t] = 4;
          activeList.push(t);
          rawGroupList.push(4);
          zoneCounts.eyebrows++;
          continue;
        }
      }

      // 3a. Stubble painted as dark streaks over green jaw (`Tripo-raw-head-hair-beard.glb`) OR synthesized when toggled ON
      if (resolvedZones.stubble && inJawStubbleEnvelope) {
        const hasPaintedStubbleStreaks =
          s.greenScore < skinGreenBaseline * 0.72;
        if (hasPaintedStubbleStreaks || synthesizeCleanJawStubble) {
          activeMask[t] = 1;
          triangleZoneIds[t] = 3;
          activeList.push(t);
          rawGroupList.push(3);
          zoneCounts.stubble++;
          continue;
        }
      }

      keyedSkinList.push(t);
      zoneCounts.excludedSkin++;
      continue;
    }

    // Separate non-melanin rigid hair accessories (e.g. cyan/blue/violet cuffs & ties) BEFORE hair classification & despill
    if (accessoryKeyActive && (s.accessoryScore ?? 0) >= accThreshold) {
      accessoryTriangleMask[t] = 1;
      triangleZoneIds[t] = -2;
      activeMask[t] = 0;
      zoneCounts.accessory = (zoneCounts.accessory ?? 0) + 1;
      continue;
    }

    // Exclude anti-aliased dark shadow pixels sitting inside an exposed 3D ear concha bowl
    if (chromaActive) {
      const sideHasEar =
        s.px >= noseX
          ? (semantics.hasExposedRightEar ?? false)
          : (semantics.hasExposedLeftEar ?? false);
      if (sideHasEar) {
        const qEarConcha = Math.hypot(
          (absDx - earCx) / Math.max(1e-4, earRx * 0.96),
          (s.py - earCy) / Math.max(1e-4, earRy * 0.94),
          (s.pz - earCz) / Math.max(1e-4, earRz * 0.94)
        );
        if (qEarConcha < 1.0) {
          keyedSkinList.push(t);
          zoneCounts.excludedSkin++;
          continue;
        }
      }
    }

    // Protect central painted eyes/nostrils when no facial hair or brows match there
    if (
      chromaActive &&
      !resolvedZones.mustache &&
      !resolvedZones.beard &&
      !(resolvedZones.eyebrows && inAnatomicalBrowArch)
    ) {
      const inCentralEyesOrNose =
        absDx < faceUnit * 0.32 &&
        s.py >= mouthCleftY - faceUnit * 0.05 &&
        s.py <= browY - faceUnit * 0.04 &&
        s.pz > noseZ - faceUnit * 0.24;
      if (inCentralEyesOrNose) {
        keyedSkinList.push(t);
        zoneCounts.excludedSkin++;
        continue;
      }
    }

    const inBeardRegion =
      !longHairFaceZoneRules &&
      absDx <= faceUnit * 0.62 &&
      s.py >= chinY - faceUnit * 0.18 &&
      s.py < mouthCleftY - faceUnit * 0.03 &&
      s.pz >= noseZ - faceUnit * 0.52;

    let groupId = 0;
    if (resolvedZones.eyebrows && inAnatomicalBrowArch) {
      groupId = 4;
    } else if (
      longHairFaceZoneRules &&
      !resolvedZones.mustache &&
      !resolvedZones.beard &&
      !resolvedZones.stubble
    ) {
      if (!resolvedZones.headHair) {
        keyedSkinList.push(t);
        zoneCounts.excludedSkin++;
        continue;
      }
      groupId = 0;
    } else if (inMustacheRegion) {
      if (!resolvedZones.mustache) {
        keyedSkinList.push(t);
        zoneCounts.excludedSkin++;
        continue;
      }
      groupId = 1;
    } else if (inBeardRegion) {
      if (resolvedZones.beard) {
        groupId = 2;
      } else if (resolvedZones.stubble) {
        groupId = 3;
      } else {
        keyedSkinList.push(t);
        zoneCounts.excludedSkin++;
        continue;
      }
    } else {
      if (!resolvedZones.headHair) {
        keyedSkinList.push(t);
        zoneCounts.excludedSkin++;
        continue;
      }
      groupId = 0;
    }

    if (config.customFilter && !config.customFilter(s, t)) {
      zoneCounts.excludedSkin++;
      continue;
    }

    activeMask[t] = 1;
    triangleZoneIds[t] = groupId;
    activeList.push(t);
    rawGroupList.push(groupId);
    if (groupId === 0) zoneCounts.headHair++;
    else if (groupId === 1) zoneCounts.mustache++;
    else if (groupId === 2) zoneCounts.beard++;
    else if (groupId === 3) zoneCounts.stubble++;
    else if (groupId === 4) zoneCounts.eyebrows++;
  }

  // ============================================================================
  // TOPOLOGICAL ORAL-POUCH FLOOD-FILL & MUSTACHE PROTRUDING-LEDGE ABSORPTION:
  // 1) Sweep any remaining connected internal mouth/throat pouch triangles sitting
  //    behind the anterior facial skin barrier out of active hair zones (`0..4`).
  // 2) Absorb 1–2 topological rings of chroma-spilled protruding mustache roof/bevel
  //    triangles into `zId = 1` so the grey mannequin upper lip relaxes completely
  //    smooth without leaving a sharp protruding grey shelf above the mustache!
  // ============================================================================
  {
    const WN_FACE = weldedPositions.length / 3;
    const oralVertFlag = new Uint8Array(WN_FACE);
    let hasOralSeed = false;
    for (let t = 0; t < totalTriangles; t++) {
      if (oralCavityMask[t] === 0) continue;
      hasOralSeed = true;
      oralVertFlag[triWeldedIndices[t * 3]] = 1;
      oralVertFlag[triWeldedIndices[t * 3 + 1]] = 1;
      oralVertFlag[triWeldedIndices[t * 3 + 2]] = 1;
    }

    let modifiedOralOrMustache = false;

    const oralFloodMarginZ = Math.max(0.004, faceUnit * 0.038);
    if (hasOralSeed) {
      for (let ring = 0; ring < 4; ring++) {
        let added = false;
        for (let t = 0; t < totalTriangles; t++) {
          if (oralCavityMask[t] === 1) continue;
          if (manualOverrides && manualOverrides[t] !== -1) continue;
          const w0 = triWeldedIndices[t * 3];
          const w1 = triWeldedIndices[t * 3 + 1];
          const w2 = triWeldedIndices[t * 3 + 2];
          if ((oralVertFlag[w0] | oralVertFlag[w1] | oralVertFlag[w2]) === 0) {
            continue;
          }
          const s = samples[t];
          const absDx = Math.abs(s.px - noseX);
          if (
            absDx <= faceUnit * 0.44 &&
            s.py >= chinY - faceUnit * 0.06 &&
            s.py <= browY - faceUnit * 0.02 &&
            s.pz > cranCz - cranRz * 0.36
          ) {
            const bZ = semantics.getFaceSkinBarrierZ(s.px, s.py);
            const isBehindFaceBarrier = Number.isFinite(bZ)
              ? s.pz < bZ - oralFloodMarginZ
              : s.pz < noseZ - faceUnit * 0.24;
            if (
              isBehindFaceBarrier ||
              (s.pnz < -0.05 &&
                Number.isFinite(bZ) &&
                s.pz < bZ - oralFloodMarginZ * 0.35)
            ) {
              oralCavityMask[t] = 1;
              if (triangleZoneIds[t] !== -1) {
                triangleZoneIds[t] = -1;
                activeMask[t] = 0;
                modifiedOralOrMustache = true;
              }
              oralVertFlag[w0] = 1;
              oralVertFlag[w1] = 1;
              oralVertFlag[w2] = 1;
              added = true;
            }
          }
        }
        if (!added) break;
      }
    }

    // 2) Clean Mustache Auto-Layout (`zId === 1`) via Welded-Edge Connectivity & Spur Pruning
    //    (Eliminates corner-touching cheek triangles, upper philtrum tabs, and dangling lower-lip spurs on Step 2!)
    //    AND build a separate `mannequinFacialBevelMask` ONLY for relaxing the grey mannequin upper-lip roof shelf!
    if (resolvedZones.mustache && zoneCounts.mustache > 0) {
      const buildMustEdgeMap = () => {
        const edgeMap = new Map<number, number[]>();
        for (let t = 0; t < totalTriangles; t++) {
          if (triangleZoneIds[t] !== 1) continue;
          const w0 = triWeldedIndices[t * 3];
          const w1 = triWeldedIndices[t * 3 + 1];
          const w2 = triWeldedIndices[t * 3 + 2];
          const pairs: [number, number][] = [
            [w0, w1],
            [w1, w2],
            [w2, w0],
          ];
          for (let e = 0; e < 3; e++) {
            const a = pairs[e][0];
            const b = pairs[e][1];
            if (a === b) continue;
            const key = a < b ? a * WN_FACE + b : b * WN_FACE + a;
            let list = edgeMap.get(key);
            if (!list) {
              list = [];
              edgeMap.set(key, list);
            }
            list.push(t);
          }
        }
        return edgeMap;
      };

      // 2a. Keep only edge-connected components of `zId === 1` (>= 5 triangles) so disconnected corner/cheek islands vanish
      {
        const edgeMap = buildMustEdgeMap();
        const visited = new Uint8Array(totalTriangles);
        const comps: number[][] = [];
        let maxCompLen = 0;
        for (let t = 0; t < totalTriangles; t++) {
          if (triangleZoneIds[t] !== 1 || visited[t]) continue;
          const comp: number[] = [];
          const queue: number[] = [t];
          visited[t] = 1;
          while (queue.length > 0) {
            const cur = queue.pop()!;
            comp.push(cur);
            const w0 = triWeldedIndices[cur * 3];
            const w1 = triWeldedIndices[cur * 3 + 1];
            const w2 = triWeldedIndices[cur * 3 + 2];
            const pairs: [number, number][] = [
              [w0, w1],
              [w1, w2],
              [w2, w0],
            ];
            for (let e = 0; e < 3; e++) {
              const a = pairs[e][0];
              const b = pairs[e][1];
              if (a === b) continue;
              const key = a < b ? a * WN_FACE + b : b * WN_FACE + a;
              const nbs = edgeMap.get(key);
              if (!nbs) continue;
              for (let m = 0; m < nbs.length; m++) {
                const nb = nbs[m];
                if (!visited[nb]) {
                  visited[nb] = 1;
                  queue.push(nb);
                }
              }
            }
          }
          if (comp.length > maxCompLen) maxCompLen = comp.length;
          comps.push(comp);
        }

        const minKeepSize = Math.max(5, Math.floor(maxCompLen * 0.12));
        for (let c = 0; c < comps.length; c++) {
          const comp = comps[c];
          if (comp.length < minKeepSize && maxCompLen >= 6) {
            for (let k = 0; k < comp.length; k++) {
              const ct = comp[k];
              if (manualOverrides && manualOverrides[ct] !== -1) continue;
              triangleZoneIds[ct] = -1;
              activeMask[ct] = 0;
              modifiedOralOrMustache = true;
            }
          }
        }
      }

      // 2b. Prune 0-edge (corner-only) and dangling 1-edge boundary spur triangles sticking out of the mustache contour
      for (let pass = 0; pass < 4; pass++) {
        let curMaxAbsX = 0;
        for (let t = 0; t < totalTriangles; t++) {
          if (triangleZoneIds[t] !== 1) continue;
          const adx = Math.abs(samples[t].px - noseX);
          if (adx > curMaxAbsX) curMaxAbsX = adx;
        }
        const edgeMap = buildMustEdgeMap();
        let prunedAny = false;
        for (let t = 0; t < totalTriangles; t++) {
          if (triangleZoneIds[t] !== 1) continue;
          if (manualOverrides && manualOverrides[t] !== -1) continue;
          const w0 = triWeldedIndices[t * 3];
          const w1 = triWeldedIndices[t * 3 + 1];
          const w2 = triWeldedIndices[t * 3 + 2];
          const pairs: [number, number][] = [
            [w0, w1],
            [w1, w2],
            [w2, w0],
          ];
          let sharedEdges = 0;
          for (let e = 0; e < 3; e++) {
            const a = pairs[e][0];
            const b = pairs[e][1];
            if (a === b) continue;
            const key = a < b ? a * WN_FACE + b : b * WN_FACE + a;
            if ((edgeMap.get(key)?.length ?? 0) > 1) sharedEdges++;
          }
          const s = samples[t];
          const absDx = Math.abs(s.px - noseX);
          // Any 1-edge triangle along the upper/lower border (away from the two extreme pointed wing tips)
          // or protruding past the lateral cheek boundary is a sawtooth tab/spur
          const isProtectedWingApex =
            curMaxAbsX > 1e-4 &&
            absDx >= curMaxAbsX * 0.86 &&
            absDx <= faceUnit * 0.38 &&
            s.py >= mouthCleftY + faceUnit * 0.055 &&
            s.pnz >= 0.08;
          const isDanglingSpur =
            sharedEdges === 0 || (sharedEdges === 1 && !isProtectedWingApex);
          if (isDanglingSpur) {
            triangleZoneIds[t] = -1;
            activeMask[t] = 0;
            prunedAny = true;
            modifiedOralOrMustache = true;
          }
        }
        if (!prunedAny) break;
      }

      // 2c. Build `mannequinFacialBevelMask` (strictly for grey mannequin dermal smoothing — NEVER alters `triangleZoneIds`!)
      let mustMaxAbsX = 0;
      let cleanMustMinY = Infinity;
      for (let t = 0; t < totalTriangles; t++) {
        if (triangleZoneIds[t] !== 1) continue;
        const s = samples[t];
        const adx = Math.abs(s.px - noseX);
        if (adx > mustMaxAbsX) mustMaxAbsX = adx;
        if (s.py < cleanMustMinY) cleanMustMinY = s.py;
      }
      if (mustMaxAbsX > 0 && Number.isFinite(cleanMustMinY)) {
        const activeBevelEdges = new Set<number>();
        const registerTriEdges = (t: number) => {
          const w0 = triWeldedIndices[t * 3];
          const w1 = triWeldedIndices[t * 3 + 1];
          const w2 = triWeldedIndices[t * 3 + 2];
          if (w0 !== w1)
            activeBevelEdges.add(w0 < w1 ? w0 * WN_FACE + w1 : w1 * WN_FACE + w0);
          if (w1 !== w2)
            activeBevelEdges.add(w1 < w2 ? w1 * WN_FACE + w2 : w2 * WN_FACE + w1);
          if (w2 !== w0)
            activeBevelEdges.add(w2 < w0 ? w2 * WN_FACE + w0 : w0 * WN_FACE + w2);
        };
        for (let t = 0; t < totalTriangles; t++) {
          if (triangleZoneIds[t] === 1) registerTriEdges(t);
        }

        const ledgeProtrudeEps = Math.max(0.002, faceUnit * 0.012);
        for (let ring = 0; ring < 2; ring++) {
          const ringHits: number[] = [];
          for (let t = 0; t < totalTriangles; t++) {
            if (
              triangleZoneIds[t] !== -1 ||
              oralCavityMask[t] === 1 ||
              mannequinFacialBevelMask[t] === 1
            ) {
              continue;
            }
            const w0 = triWeldedIndices[t * 3];
            const w1 = triWeldedIndices[t * 3 + 1];
            const w2 = triWeldedIndices[t * 3 + 2];
            const e01 = w0 < w1 ? w0 * WN_FACE + w1 : w1 * WN_FACE + w0;
            const e12 = w1 < w2 ? w1 * WN_FACE + w2 : w2 * WN_FACE + w1;
            const e20 = w2 < w0 ? w2 * WN_FACE + w0 : w0 * WN_FACE + w2;
            if (
              !activeBevelEdges.has(e01) &&
              !activeBevelEdges.has(e12) &&
              !activeBevelEdges.has(e20)
            ) {
              continue;
            }
            const s = samples[t];
            const absDx = Math.abs(s.px - noseX);
            // Strictly upper/side sculpted roof bevel above lower lip!
            if (
              absDx > mustMaxAbsX + faceUnit * 0.025 ||
              s.py < Math.max(mouthCleftY + faceUnit * 0.06, cleanMustMinY + faceUnit * 0.02) ||
              s.py > noseY - faceUnit * 0.042
            ) {
              continue;
            }
            const bZ = semantics.getFaceSkinBarrierZ(s.px, s.py);
            const isUpperRoofOrSideShelf =
              (s.ny > 0.22 && s.pnz > 0.14) ||
              (Number.isFinite(bZ) &&
                s.pz > bZ + ledgeProtrudeEps &&
                Math.abs(s.nx) > 0.42);
            if (isUpperRoofOrSideShelf) {
              ringHits.push(t);
            }
          }
          if (ringHits.length === 0) break;
          for (let k = 0; k < ringHits.length; k++) {
            mannequinFacialBevelMask[ringHits[k]] = 1;
            registerTriEdges(ringHits[k]);
          }
        }
      }
    }

    if (modifiedOralOrMustache) {
      activeList.length = 0;
      rawGroupList.length = 0;
      keyedSkinList = [];
      zoneCounts.headHair = 0;
      zoneCounts.mustache = 0;
      zoneCounts.beard = 0;
      zoneCounts.stubble = 0;
      zoneCounts.eyebrows = 0;
      zoneCounts.excludedSkin = 0;
      zoneCounts.accessory = 0;
      for (let t = 0; t < totalTriangles; t++) {
        if (samples[t].area < 1e-9) continue;
        const zId = triangleZoneIds[t];
        if (zId === -2) {
          zoneCounts.accessory = (zoneCounts.accessory ?? 0) + 1;
        } else if (zId < 0) {
          keyedSkinList.push(t);
          zoneCounts.excludedSkin++;
        } else {
          activeList.push(t);
          rawGroupList.push(zId);
          if (zId === 0) zoneCounts.headHair++;
          else if (zId === 1) zoneCounts.mustache++;
          else if (zId === 2) zoneCounts.beard++;
          else if (zId === 3) zoneCounts.stubble++;
          else if (zId === 4) zoneCounts.eyebrows++;
        }
      }
    }
  }

  // ============================================================================
  // SURGICAL TOPOLOGICAL EAR-HELIX SHADOW RECOVERY & STRICT CHROMA EXCLUSION:
  // Protruding 3D ear pinnae often sit under baked dark hair shadow on their rounded
  // upper-lateral helix rim (`greenScore ≈ 0.03..0.13`, `absDx > earCx + earRx`),
  // causing simple ellipsoid concha checks to miss the outer helix rim and chop off
  // the top of the grey mannequin ear. Recover 1-to-3 topological rings of shaded
  // ear-helix cartilage directly connected to the green ear skin island while keeping
  // outer overhanging hair locks (`absDx > greenEarMaxX + 13mm` or `py > greenEarMaxY + 24mm`) untouched.
  // ============================================================================
  if (
    chromaActive &&
    ((semantics.hasExposedRightEar ?? false) ||
      (semantics.hasExposedLeftEar ?? false))
  ) {
    const WN_EAR = weldedPositions.length / 3;
    const earSkinVertSide = new Uint8Array(WN_EAR); // bit 1 = right ear skin, bit 2 = left ear skin
    let rightGreenMaxX = earCx + earRx;
    let rightGreenMaxY = earCy + earRy;
    let leftGreenMaxX = earCx + earRx;
    let leftGreenMaxY = earCy + earRy;

    for (let t = 0; t < totalTriangles; t++) {
      if (triangleZoneIds[t] !== -1) continue;
      const s = samples[t];
      const sideBit = s.px >= noseX ? 1 : 2;
      const sideEnabled =
        sideBit === 1
          ? (semantics.hasExposedRightEar ?? false)
          : (semantics.hasExposedLeftEar ?? false);
      if (!sideEnabled) continue;
      const absDx = Math.abs(s.px - noseX);
      if (
        absDx >= earCx - earRx * 0.55 &&
        absDx <= earCx + earRx * 2.15 &&
        s.py >= earCy - earRy * 1.35 &&
        s.py <= earCy + earRy * 1.55 &&
        s.pz >= earCz - earRz * 1.45 &&
        s.pz <= earCz + earRz * 1.45
      ) {
        earSkinVertSide[triWeldedIndices[t * 3]] |= sideBit;
        earSkinVertSide[triWeldedIndices[t * 3 + 1]] |= sideBit;
        earSkinVertSide[triWeldedIndices[t * 3 + 2]] |= sideBit;
        if (s.greenScore > config.chromaThreshold * 0.75) {
          if (sideBit === 1) {
            if (absDx > rightGreenMaxX) rightGreenMaxX = absDx;
            if (s.py > rightGreenMaxY) rightGreenMaxY = s.py;
          } else {
            if (absDx > leftGreenMaxX) leftGreenMaxX = absDx;
            if (s.py > leftGreenMaxY) leftGreenMaxY = s.py;
          }
        }
      }
    }

    let recoveredAny = false;
    for (let ring = 0; ring < 3; ring++) {
      let ringAdded = false;
      for (let t = 0; t < totalTriangles; t++) {
        if (triangleZoneIds[t] !== 0) continue;
        if (manualOverrides && manualOverrides[t] !== -1) continue;
        const s = samples[t];
        const sideBit = s.px >= noseX ? 1 : 2;
        const w0 = triWeldedIndices[t * 3];
        const w1 = triWeldedIndices[t * 3 + 1];
        const w2 = triWeldedIndices[t * 3 + 2];
        if (
          ((earSkinVertSide[w0] | earSkinVertSide[w1] | earSkinVertSide[w2]) &
            sideBit) ===
          0
        ) {
          continue;
        }
        const absDx = Math.abs(s.px - noseX);
        const sideMaxX = sideBit === 1 ? rightGreenMaxX : leftGreenMaxX;
        const sideMaxY = sideBit === 1 ? rightGreenMaxY : leftGreenMaxY;
        const inEarHelixCap =
          absDx >= earCx - earRx * 0.4 &&
          absDx <= Math.max(earCx + earRx * 1.68, sideMaxX + 0.012) &&
          s.py >= earCy - earRy * 0.65 &&
          s.py <=
            Math.min(foreheadHairlineY - faceUnit * 0.08, sideMaxY + 0.023) &&
          s.pz >= earCz - earRz * 1.38 &&
          s.pz <= earCz + earRz * 1.38;
        if (!inEarHelixCap) continue;

        const isShadedHelixCartilage =
          (s.ny < 0.07 && s.greenScore > 0.024) ||
          (s.ny < -0.09 && absDx <= sideMaxX + 0.009);
        if (isShadedHelixCartilage) {
          triangleZoneIds[t] = -1;
          activeMask[t] = 0;
          earSkinVertSide[w0] |= sideBit;
          earSkinVertSide[w1] |= sideBit;
          earSkinVertSide[w2] |= sideBit;
          ringAdded = true;
          recoveredAny = true;
        }
      }
      if (!ringAdded) break;
    }

    if (recoveredAny) {
      activeList.length = 0;
      rawGroupList.length = 0;
      keyedSkinList = [];
      zoneCounts.headHair = 0;
      zoneCounts.mustache = 0;
      zoneCounts.beard = 0;
      zoneCounts.stubble = 0;
      zoneCounts.eyebrows = 0;
      zoneCounts.excludedSkin = 0;
      zoneCounts.accessory = 0;
      for (let t = 0; t < totalTriangles; t++) {
        if (samples[t].area < 1e-9) continue;
        const zId = triangleZoneIds[t];
        if (zId === -2) {
          zoneCounts.accessory = (zoneCounts.accessory ?? 0) + 1;
        } else if (zId < 0) {
          keyedSkinList.push(t);
          zoneCounts.excludedSkin++;
        } else {
          activeList.push(t);
          rawGroupList.push(zId);
          if (zId === 0) zoneCounts.headHair++;
          else if (zId === 1) zoneCounts.mustache++;
          else if (zId === 2) zoneCounts.beard++;
          else if (zId === 3) zoneCounts.stubble++;
          else if (zId === 4) zoneCounts.eyebrows++;
        }
      }
    }
  }

  // ============================================================================
  // RIGID ACCESSORY CUFF / HAIR-TIE BOUNDARY CLEANUP & CHOKE-POINT ANCHOR EXTRACTION:
  // 1) Absorbs 1 shared-edge ring of anti-aliased cyan/chestnut cuff border triangles so
  //    zero cyan border slivers leak into hair strands.
  // 2) Prunes tiny 1-2 triangle noise speckles and extracts 3D `RigidCuffAnchor` rings
  //    (center, downward flow axis, minY..maxY span, inner waist radius, outer radius).
  // ============================================================================
  const cuffAnchors: RigidCuffAnchor[] = [];
  if (accessoryKeyActive && (zoneCounts.accessory ?? 0) > 0) {
    const WN_ACC = weldedPositions.length / 3;
    const accVertFlag = new Uint8Array(WN_ACC);
    for (let t = 0; t < totalTriangles; t++) {
      if (accessoryTriangleMask[t] === 0) continue;
      accVertFlag[triWeldedIndices[t * 3]] = 1;
      accVertFlag[triWeldedIndices[t * 3 + 1]] = 1;
      accVertFlag[triWeldedIndices[t * 3 + 2]] = 1;
    }

    let modifiedAccessory = false;
    // Absorb 1 edge-adjacent ring of anti-aliased cuff-border triangles (`accessoryScore >= 0.58 * accThreshold`)
    for (let t = 0; t < totalTriangles; t++) {
      if (triangleZoneIds[t] !== 0) continue;
      if (manualOverrides && manualOverrides[t] !== -1) continue;
      const s = samples[t];
      if ((s.accessoryScore ?? 0) < accThreshold * 0.58) continue;
      const hits =
        accVertFlag[triWeldedIndices[t * 3]] +
        accVertFlag[triWeldedIndices[t * 3 + 1]] +
        accVertFlag[triWeldedIndices[t * 3 + 2]];
      if (hits >= 2) {
        accessoryTriangleMask[t] = 1;
        triangleZoneIds[t] = -2;
        activeMask[t] = 0;
        modifiedAccessory = true;
      }
    }

    // Build welded-vertex -> accessory triangles adjacency to cluster rigid cuff components
    const vAccCounts = new Uint32Array(WN_ACC);
    for (let t = 0; t < totalTriangles; t++) {
      if (accessoryTriangleMask[t] === 0) continue;
      vAccCounts[triWeldedIndices[t * 3]]++;
      vAccCounts[triWeldedIndices[t * 3 + 1]]++;
      vAccCounts[triWeldedIndices[t * 3 + 2]]++;
    }
    const vAccOffsets = new Uint32Array(WN_ACC + 1);
    for (let w = 0; w < WN_ACC; w++) {
      vAccOffsets[w + 1] = vAccOffsets[w] + vAccCounts[w];
    }
    const vAccTris = new Uint32Array(vAccOffsets[WN_ACC]);
    vAccCounts.fill(0);
    for (let t = 0; t < totalTriangles; t++) {
      if (accessoryTriangleMask[t] === 0) continue;
      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        vAccTris[vAccOffsets[w] + vAccCounts[w]++] = t;
      }
    }

    const visitedAcc = new Uint8Array(totalTriangles);
    const rawCuffs: Omit<RigidCuffAnchor, 'id'>[] = [];

    for (let t = 0; t < totalTriangles; t++) {
      if (accessoryTriangleMask[t] === 0 || visitedAcc[t]) continue;
      const comp: number[] = [];
      const queue: number[] = [t];
      visitedAcc[t] = 1;
      while (queue.length > 0) {
        const cur = queue.pop()!;
        comp.push(cur);
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[cur * 3 + k];
          for (let ptr = vAccOffsets[w]; ptr < vAccOffsets[w + 1]; ptr++) {
            const nb = vAccTris[ptr];
            if (!visitedAcc[nb]) {
              visitedAcc[nb] = 1;
              queue.push(nb);
            }
          }
        }
      }

      if (comp.length < 3) {
        // Restore isolated 1-2 triangle texture speckles back to head_hair if enabled
        for (let i = 0; i < comp.length; i++) {
          const ct = comp[i];
          if (manualOverrides && manualOverrides[ct] !== -1) continue;
          accessoryTriangleMask[ct] = 0;
          if (resolvedZones.headHair) {
            triangleZoneIds[ct] = 0;
            activeMask[ct] = 1;
          } else {
            triangleZoneIds[ct] = -1;
            activeMask[ct] = 0;
          }
          modifiedAccessory = true;
        }
        continue;
      }

      let areaSum = 0;
      let cx = 0,
        cy = 0,
        cz = 0;
      let colR = 0,
        colG = 0,
        colB = 0;
      let minY = Infinity,
        maxY = -Infinity;
      for (let i = 0; i < comp.length; i++) {
        const s = samples[comp[i]];
        areaSum += s.area;
        cx += s.px * s.area;
        cy += s.py * s.area;
        cz += s.pz * s.area;
        colR += s.cr * s.area;
        colG += s.cg * s.area;
        colB += s.cb * s.area;
        const tMinY = Math.min(s.ay, s.by, s.cy);
        const tMaxY = Math.max(s.ay, s.by, s.cy);
        if (tMinY < minY) minY = tMinY;
        if (tMaxY > maxY) maxY = tMaxY;
      }
      if (areaSum < 1e-8) continue;
      cx /= areaSum;
      cy /= areaSum;
      cz /= areaSum;
      colR /= areaSum;
      colG /= areaSum;
      colB /= areaSum;

      // Estimate cuff channel axis from adjacent active hair flow above & below the cuff ring
      const searchR = Math.max(0.045, (maxY - minY) * 1.8);
      const searchRSq = searchR * searchR;
      let axSum = 0,
        aySum = -0.35,
        azSum = 0;
      for (let h = 0; h < totalTriangles; h++) {
        if (triangleZoneIds[h] !== 0) continue;
        const sh = samples[h];
        const d2 =
          (sh.px - cx) * (sh.px - cx) +
          (sh.py - cy) * (sh.py - cy) +
          (sh.pz - cz) * (sh.pz - cz);
        if (d2 > searchRSq) continue;
        let fx = sh.fgx;
        let fy = sh.fgy;
        let fz = sh.fgz;
        if (fy > 0) {
          fx = -fx;
          fy = -fy;
          fz = -fz;
        }
        axSum += fx * sh.area;
        aySum += fy * sh.area;
        azSum += fz * sh.area;
      }
      const axLen = Math.hypot(axSum, aySum, azSum) || 1;
      let axisX = axSum / axLen;
      let axisY = aySum / axLen;
      let axisZ = azSum / axLen;
      if (axisY > 0) {
        axisX = -axisX;
        axisY = -axisY;
        axisZ = -axisZ;
      }

      const perpRadii: number[] = [];
      for (let i = 0; i < comp.length; i++) {
        const s = samples[comp[i]];
        const pts3 = [
          [s.ax, s.ay, s.az],
          [s.bx, s.by, s.bz],
          [s.cx, s.cy, s.cz],
          [s.px, s.py, s.pz],
        ];
        for (let p = 0; p < 4; p++) {
          const vx = pts3[p][0] - cx;
          const vy = pts3[p][1] - cy;
          const vz = pts3[p][2] - cz;
          const along = vx * axisX + vy * axisY + vz * axisZ;
          const rx = vx - along * axisX;
          const ry = vy - along * axisY;
          const rz = vz - along * axisZ;
          perpRadii.push(Math.hypot(rx, ry, rz));
        }
      }
      perpRadii.sort((a, b) => a - b);
      const outerRadius = Math.max(
        0.008,
        perpRadii[Math.min(perpRadii.length - 1, Math.floor(perpRadii.length * 0.9))] ?? 0.02
      );
      const p15Radius =
        perpRadii[Math.floor(perpRadii.length * 0.15)] ?? outerRadius * 0.65;
      const innerRadius = THREE.MathUtils.clamp(
        Math.min(p15Radius * 0.92, outerRadius * 0.74),
        0.0045,
        outerRadius * 0.84
      );

      rawCuffs.push({
        center: [cx, cy, cz],
        axis: [axisX, axisY, axisZ],
        minY,
        maxY,
        innerRadius,
        outerRadius,
        color: [colR, colG, colB],
        triangleCount: comp.length,
        surfaceArea: areaSum,
      });
    }

    rawCuffs.sort((a, b) => b.center[1] - a.center[1]);
    for (let i = 0; i < rawCuffs.length; i++) {
      cuffAnchors.push({ id: i, ...rawCuffs[i] });
    }

    // Reclaim UV-bleed seam rings around detected rigid cuffs: on 4K UV-textured Tripo GLBs,
    // bilinear/mip mixing between chestnut brown hair (high R, mid G) and cyan cuffs (high G, high B)
    // yields green-dominant seam texels (`G > max(R, B)`) that get miskeyed as `triangleZoneIds[t] = -1` (mannequin skin)!
    if (cuffAnchors.length > 0) {
      for (let t = 0; t < totalTriangles; t++) {
        if (triangleZoneIds[t] !== -1) continue;
        if (manualOverrides && manualOverrides[t] !== -1) continue;
        const s = samples[t];
        const adjAcc =
          accVertFlag[triWeldedIndices[t * 3]] +
          accVertFlag[triWeldedIndices[t * 3 + 1]] +
          accVertFlag[triWeldedIndices[t * 3 + 2]];
        let inCuffSeam = false;
        for (let ci = 0; ci < cuffAnchors.length; ci++) {
          const cuff = cuffAnchors[ci];
          const seamPadY = Math.max(0.018, (cuff.maxY - cuff.minY) * 0.65);
          if (s.py < cuff.minY - seamPadY || s.py > cuff.maxY + seamPadY) {
            continue;
          }
          const rcx = s.px - cuff.center[0];
          const rcy = s.py - cuff.center[1];
          const rcz = s.pz - cuff.center[2];
          const axProj =
            rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
          const halfSpan =
            Math.max(0.01, (cuff.maxY - cuff.minY) * 0.78) + seamPadY;
          if (Math.abs(axProj) > halfSpan) continue;
          const radX = rcx - axProj * cuff.axis[0];
          const radY = rcy - axProj * cuff.axis[1];
          const radZ = rcz - axProj * cuff.axis[2];
          const radDist = Math.hypot(radX, radY, radZ);
          if (
            radDist <= cuff.outerRadius * 1.48 + 0.014 ||
            (adjAcc >= 1 && radDist <= cuff.outerRadius * 1.85 + 0.02)
          ) {
            inCuffSeam = true;
            break;
          }
        }
        if (inCuffSeam) {
          accessoryTriangleMask[t] = 1;
          triangleZoneIds[t] = -2;
          activeMask[t] = 0;
          modifiedAccessory = true;
        }
      }
    }

    if (modifiedAccessory) {
      activeList.length = 0;
      rawGroupList.length = 0;
      keyedSkinList = [];
      zoneCounts.headHair = 0;
      zoneCounts.mustache = 0;
      zoneCounts.beard = 0;
      zoneCounts.stubble = 0;
      zoneCounts.eyebrows = 0;
      zoneCounts.excludedSkin = 0;
      zoneCounts.accessory = 0;
      for (let t = 0; t < totalTriangles; t++) {
        if (samples[t].area < 1e-9) continue;
        const zId = triangleZoneIds[t];
        if (zId === -2) {
          zoneCounts.accessory = (zoneCounts.accessory ?? 0) + 1;
        } else if (zId < 0) {
          keyedSkinList.push(t);
          zoneCounts.excludedSkin++;
        } else {
          activeList.push(t);
          rawGroupList.push(zId);
          if (zId === 0) zoneCounts.headHair++;
          else if (zId === 1) zoneCounts.mustache++;
          else if (zId === 2) zoneCounts.beard++;
          else if (zId === 3) zoneCounts.stubble++;
          else if (zId === 4) zoneCounts.eyebrows++;
        }
      }
    }
  }

  // Reclaim tiny isolated chroma-spill islands (`triangleZoneIds[t] === -1`) welded inside posterior/lateral
  // hair locks (e.g. green bust bounce spill on the inner `+Z` face of a hanging chestnut plait or twin-tail)
  // so they never act as fake bare-skin colliders inside the hair volume!
  if (chromaActive && resolvedZones.headHair && keyedSkinList.length > 0) {
    const WN_SP = weldedPositions.length / 3;
    const vSkinCnt = new Uint32Array(WN_SP);
    const vHairTouch = new Uint8Array(WN_SP);
    let totalSkinArea = 0;
    for (let t = 0; t < totalTriangles; t++) {
      const zId = triangleZoneIds[t];
      if (zId === -1) {
        totalSkinArea += samples[t].area;
        vSkinCnt[triWeldedIndices[t * 3]]++;
        vSkinCnt[triWeldedIndices[t * 3 + 1]]++;
        vSkinCnt[triWeldedIndices[t * 3 + 2]]++;
      } else if (zId === 0 || zId === -2) {
        vHairTouch[triWeldedIndices[t * 3]] = 1;
        vHairTouch[triWeldedIndices[t * 3 + 1]] = 1;
        vHairTouch[triWeldedIndices[t * 3 + 2]] = 1;
      }
    }
    const vSkinOff = new Uint32Array(WN_SP + 1);
    for (let w = 0; w < WN_SP; w++) vSkinOff[w + 1] = vSkinOff[w] + vSkinCnt[w];
    const vSkinAdj = new Uint32Array(vSkinOff[WN_SP]);
    vSkinCnt.fill(0);
    for (let t = 0; t < totalTriangles; t++) {
      if (triangleZoneIds[t] !== -1) continue;
      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        vSkinAdj[vSkinOff[w] + vSkinCnt[w]++] = t;
      }
    }

    const visSkin = new Uint8Array(totalTriangles);
    const maxSpillIslandArea = Math.min(0.0045, totalSkinArea * 0.014);
    let reclaimedSpill = false;

    for (let t = 0; t < totalTriangles; t++) {
      if (triangleZoneIds[t] !== -1 || visSkin[t]) continue;
      const comp: number[] = [];
      const q: number[] = [t];
      visSkin[t] = 1;
      let compArea = 0;
      let meanZ = 0;
      let meanY = 0;
      let hairBorderVerts = 0;
      let hasManual = false;
      while (q.length > 0) {
        const cur = q.pop()!;
        comp.push(cur);
        const sc = samples[cur];
        compArea += sc.area;
        meanZ += sc.pz * sc.area;
        meanY += sc.py * sc.area;
        if (manualOverrides && manualOverrides[cur] !== -1) hasManual = true;
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[cur * 3 + k];
          if (vHairTouch[w]) hairBorderVerts++;
          for (let ptr = vSkinOff[w]; ptr < vSkinOff[w + 1]; ptr++) {
            const nb = vSkinAdj[ptr];
            if (!visSkin[nb]) {
              visSkin[nb] = 1;
              q.push(nb);
            }
          }
        }
      }
      if (hasManual || compArea <= 0 || compArea > maxSpillIslandArea) continue;
      meanZ /= compArea;
      meanY /= compArea;
      // Protect exposed ear pinnae & anterior face features; reclaim posterior/hanging-lock spill islands surrounded by hair!
      const isEarOrFrontFace =
        meanZ > cranCz - cranRz * 0.12 &&
        meanY >= chinY - faceUnit * 0.05 &&
        meanY <= earCy + earRy * 1.45;
      if (!isEarOrFrontFace && hairBorderVerts >= Math.max(2, comp.length)) {
        for (let i = 0; i < comp.length; i++) {
          const ct = comp[i];
          triangleZoneIds[ct] = 0;
          activeMask[ct] = 1;
        }
        reclaimedSpill = true;
      }
    }

    if (reclaimedSpill) {
      activeList.length = 0;
      rawGroupList.length = 0;
      keyedSkinList = [];
      zoneCounts.headHair = 0;
      zoneCounts.mustache = 0;
      zoneCounts.beard = 0;
      zoneCounts.stubble = 0;
      zoneCounts.eyebrows = 0;
      zoneCounts.excludedSkin = 0;
      zoneCounts.accessory = 0;
      for (let t = 0; t < totalTriangles; t++) {
        if (samples[t].area < 1e-9) continue;
        const zId = triangleZoneIds[t];
        if (zId === -2) {
          zoneCounts.accessory = (zoneCounts.accessory ?? 0) + 1;
        } else if (zId < 0) {
          keyedSkinList.push(t);
          zoneCounts.excludedSkin++;
        } else {
          activeList.push(t);
          rawGroupList.push(zId);
          if (zId === 0) zoneCounts.headHair++;
          else if (zId === 1) zoneCounts.mustache++;
          else if (zId === 2) zoneCounts.beard++;
          else if (zId === 3) zoneCounts.stubble++;
          else if (zId === 4) zoneCounts.eyebrows++;
        }
      }
    }
  }

  // Measure high-resolution 24-bin 3D Ear Pinna Contour & Retro-Auricular Groove Profile per side (`right` & `left`)
  // Captures the true rounded upper helix arch `topY(z)`, lateral flare `maxX(z)`, and medial groove ceiling `sulcusX(z)`.
  interface MeasuredEarPinnaProfile {
    valid: boolean;
    zMin: number;
    zMax: number;
    invZSpan: number;
    bins: number;
    rearZ: number;
    frontZ: number;
    peakTopY: number;
    topY: Float32Array;
    botY: Float32Array;
    maxX: Float32Array;
    sulcusX: Float32Array;
  }

  const buildEarPinnaProfile = (sideSign: 1 | -1): MeasuredEarPinnaProfile => {
    const BINS = 24;
    const zMin = earCz - earRz * 1.65;
    const zMax = earCz + earRz * 1.65;
    const zSpan = Math.max(1e-4, zMax - zMin);
    const invZSpan = 1 / zSpan;
    const rawTopY = new Float32Array(BINS).fill(-Infinity);
    const rawBotY = new Float32Array(BINS).fill(Infinity);
    const rawMaxX = new Float32Array(BINS).fill(-Infinity);
    const rawSulcusX = new Float32Array(BINS).fill(-Infinity);
    const binHits = new Uint16Array(BINS);

    let rearZ = earCz - earRz * 1.05;
    let frontZ = earCz + earRz * 1.05;
    let minMeasuredZ = Infinity;
    let maxMeasuredZ = -Infinity;
    let peakTopY = earCy + earRy;
    let totalEarSkinTris = 0;

    for (let t = 0; t < totalTriangles; t++) {
      if (triangleZoneIds[t] !== -1) continue;
      const s = samples[t];
      if ((s.px >= noseX ? 1 : -1) !== sideSign) continue;
      const absDx = Math.abs(s.px - noseX);
      if (
        absDx < earCx - earRx * 0.6 ||
        absDx > earCx + earRx * 2.25 ||
        s.py < earCy - earRy * 1.45 ||
        s.py > earCy + earRy * 1.75 ||
        s.pz < zMin ||
        s.pz > zMax
      ) {
        continue;
      }
      totalEarSkinTris++;
      const vxArr = [s.ax, s.bx, s.cx, s.px];
      const vyArr = [s.ay, s.by, s.cy, s.py];
      const vzArr = [s.az, s.bz, s.cz, s.pz];
      for (let k = 0; k < 4; k++) {
        const vz = vzArr[k];
        if (vz < zMin || vz > zMax) continue;
        const vy = vyArr[k];
        const vxAbs = Math.abs(vxArr[k] - noseX);
        const b = Math.min(
          BINS - 1,
          Math.max(0, Math.floor((vz - zMin) * invZSpan * BINS))
        );
        if (vy > rawTopY[b]) rawTopY[b] = vy;
        if (vy < rawBotY[b]) rawBotY[b] = vy;
        if (vxAbs > rawMaxX[b]) rawMaxX[b] = vxAbs;
        binHits[b]++;
        if (vz < minMeasuredZ) minMeasuredZ = vz;
        if (vz > maxMeasuredZ) maxMeasuredZ = vz;
        if (vy > peakTopY) peakTopY = vy;
      }
    }

    if (totalEarSkinTris < 6) {
      return {
        valid: false,
        zMin,
        zMax,
        invZSpan,
        bins: BINS,
        rearZ,
        frontZ,
        peakTopY,
        topY: new Float32Array(BINS),
        botY: new Float32Array(BINS),
        maxX: new Float32Array(BINS),
        sulcusX: new Float32Array(BINS),
      };
    }

    rearZ = minMeasuredZ;
    frontZ = maxMeasuredZ;

    // Fill unpopulated edge bins from nearest measured bin / ellipsoid taper
    let firstValid = 0;
    while (firstValid < BINS && binHits[firstValid] === 0) firstValid++;
    let lastValid = BINS - 1;
    while (lastValid >= 0 && binHits[lastValid] === 0) lastValid--;

    for (let b = 0; b < BINS; b++) {
      if (binHits[b] > 0) continue;
      const bz = zMin + ((b + 0.5) / BINS) * zSpan;
      const eqz = THREE.MathUtils.clamp((bz - earCz) / Math.max(1e-4, earRz * 1.15), -1, 1);
      const arch = Math.sqrt(Math.max(0.04, 1 - eqz * eqz));
      const nearB =
        b < firstValid
          ? firstValid
          : b > lastValid
            ? lastValid
            : Math.max(0, b - 1);
      rawTopY[b] = Math.min(
        rawTopY[nearB],
        earCy + (peakTopY - earCy) * arch
      );
      rawBotY[b] = Math.max(rawBotY[nearB], earCy - earRy * arch);
      rawMaxX[b] = Math.min(rawMaxX[nearB], earCx + earRx * arch);
    }

    // Measure medial retro-auricular groove ceiling `sulcusX[b]` from active hair triangles tucked behind the ear flap
    for (let t = 0; t < totalTriangles; t++) {
      if (triangleZoneIds[t] !== 0) continue;
      const s = samples[t];
      if ((s.px >= noseX ? 1 : -1) !== sideSign) continue;
      if (s.pz < zMin || s.pz > zMax) continue;
      const b = Math.min(
        BINS - 1,
        Math.max(0, Math.floor((s.pz - zMin) * invZSpan * BINS))
      );
      const absDx = Math.abs(s.px - noseX);
      if (
        s.py >= rawBotY[b] - 0.01 &&
        s.py <= rawTopY[b] - 0.004 &&
        absDx < rawMaxX[b] - 0.016
      ) {
        if (absDx > rawSulcusX[b]) rawSulcusX[b] = absDx;
      }
    }

    for (let b = 0; b < BINS; b++) {
      const defaultSulcus = Math.min(cranRx * 0.77, rawMaxX[b] - 0.026);
      if (rawSulcusX[b] < 0) {
        rawSulcusX[b] = defaultSulcus;
      } else {
        rawSulcusX[b] = THREE.MathUtils.clamp(
          rawSulcusX[b] + 0.004,
          cranRx * 0.62,
          rawMaxX[b] - 0.016
        );
      }
    }

    // 2-pass C1 upper-envelope-preserving smoothing so `topY(z)` forms a clean rounded ear curve
    const topY = new Float32Array(rawTopY);
    const botY = new Float32Array(rawBotY);
    const maxX = new Float32Array(rawMaxX);
    const sulcusX = new Float32Array(rawSulcusX);
    const scratch = new Float32Array(BINS);

    for (let pass = 0; pass < 2; pass++) {
      for (let b = 0; b < BINS; b++) {
        const bp = Math.max(0, b - 1);
        const bn = Math.min(BINS - 1, b + 1);
        scratch[b] = Math.max(
          rawTopY[b] - 0.0012,
          topY[bp] * 0.25 + topY[b] * 0.5 + topY[bn] * 0.25
        );
      }
      topY.set(scratch);

      for (let b = 0; b < BINS; b++) {
        const bp = Math.max(0, b - 1);
        const bn = Math.min(BINS - 1, b + 1);
        scratch[b] = botY[bp] * 0.25 + botY[b] * 0.5 + botY[bn] * 0.25;
      }
      botY.set(scratch);

      for (let b = 0; b < BINS; b++) {
        const bp = Math.max(0, b - 1);
        const bn = Math.min(BINS - 1, b + 1);
        scratch[b] = Math.max(
          rawMaxX[b] - 0.0015,
          maxX[bp] * 0.25 + maxX[b] * 0.5 + maxX[bn] * 0.25
        );
      }
      maxX.set(scratch);

      for (let b = 0; b < BINS; b++) {
        const bp = Math.max(0, b - 1);
        const bn = Math.min(BINS - 1, b + 1);
        scratch[b] = sulcusX[bp] * 0.25 + sulcusX[b] * 0.5 + sulcusX[bn] * 0.25;
      }
      sulcusX.set(scratch);
    }

    return {
      valid: true,
      zMin,
      zMax,
      invZSpan,
      bins: BINS,
      rearZ,
      frontZ,
      peakTopY,
      topY,
      botY,
      maxX,
      sulcusX,
    };
  };

  const rightEarProfile =
    semantics.hasExposedRightEar ?? false
      ? buildEarPinnaProfile(1)
      : null;
  const leftEarProfile =
    semantics.hasExposedLeftEar ?? false
      ? buildEarPinnaProfile(-1)
      : null;

  const templeFill = THREE.MathUtils.clamp(
    config.templeUnderlayerFill ?? 0.85,
    0,
    1
  );

  // Fallback only if zero zones were explicitly turned off and nothing matched
  if (
    activeList.length === 0 &&
    (resolvedZones.headHair ||
      resolvedZones.mustache ||
      resolvedZones.beard ||
      resolvedZones.stubble ||
      resolvedZones.eyebrows)
  ) {
    for (let t = 0; t < totalTriangles; t++) {
      const s = samples[t];
      if (
        s.area >= 1e-9 &&
        accessoryTriangleMask[t] === 0 &&
        (!chromaActive || s.greenScore <= config.chromaThreshold)
      ) {
        activeMask[t] = 1;
        triangleZoneIds[t] = 0;
        activeList.push(t);
        rawGroupList.push(0);
        zoneCounts.headHair++;
      }
    }
  }

  const activeSampleIndices = new Uint32Array(activeList);
  const N = activeSampleIndices.length;

  // ============================================================================
  // 3D HAIR + HEAD SOLID OCCUPANCY & EXTERIOR OPEN-AIR VOXEL GRID:
  // Rasterizes all watertight hair, accessory cuff, and mannequin skin triangles
  // into a 3D voxel grid and flood-fills true outside open air (`BIT_EXTERIOR_AIR`)
  // from the 6 domain borders. Enables:
  // 1) `isEmptyExteriorAirBetween(A, B)` — detects open neck-to-braid air gaps (`> ~4-6 mm`)
  //    so roots, locks, follicle bindings, and streamlines NEVER bridge empty air!
  // 2) `probeLocalHairThickness(P, inDir)` — measures true 3D plait/brush chord thickness
  //    so detached braid lobes and lower brush tails seat roots on their 3D medial centerline!
  // 3) `detachedHairMask[t]` — marks overhanging plait lobes & brush tails separated from the
  //    cranial/neck skin by open exterior air (even when `py >= chinY`!).
  // ============================================================================
  const BIT_HAIR_SURF = 1;
  const BIT_SKIN_SURF = 2;
  const BIT_EXTERIOR_AIR = 4;

  const occSpanX = Math.max(0.08, surface.boundsMax.x - surface.boundsMin.x);
  const occSpanY = Math.max(0.08, surface.boundsMax.y - surface.boundsMin.y);
  const occSpanZ = Math.max(0.08, surface.boundsMax.z - surface.boundsMin.z);
  const occVoxelSize = Math.max(
    0.01,
    Math.min(
      0.015,
      Math.max(faceUnit * 0.036, Math.max(occSpanX, occSpanY, occSpanZ) / 140)
    )
  );
  const occPad = occVoxelSize * 2.5;
  const occMinX = surface.boundsMin.x - occPad;
  const occMinY = surface.boundsMin.y - occPad;
  const occMinZ = surface.boundsMin.z - occPad;
  const occNx = Math.max(
    8,
    Math.min(156, Math.ceil((occSpanX + occPad * 2) / occVoxelSize) + 1)
  );
  const occNy = Math.max(
    8,
    Math.min(164, Math.ceil((occSpanY + occPad * 2) / occVoxelSize) + 1)
  );
  const occNz = Math.max(
    8,
    Math.min(156, Math.ceil((occSpanZ + occPad * 2) / occVoxelSize) + 1)
  );
  const occSlice = occNx * occNy;
  const occTotal = occSlice * occNz;
  const occGrid = new Uint8Array(occTotal);
  const shellRadius = occVoxelSize * 0.72;
  const shellRadiusSq = shellRadius * shellRadius;

  for (let t = 0; t < totalTriangles; t++) {
    const s = samples[t];
    if (s.area < 1e-9) continue;
    const zId = triangleZoneIds[t];
    const isHairOrCuff =
      (zId === 0 || zId === 1 || zId === 2 || zId === -2) &&
      dermalUnderlayerMask[t] === 0;
    const bit = isHairOrCuff ? BIT_HAIR_SURF : BIT_SKIN_SURF;

    const minTx = Math.min(s.ax, s.bx, s.cx) - shellRadius;
    const maxTx = Math.max(s.ax, s.bx, s.cx) + shellRadius;
    const minTy = Math.min(s.ay, s.by, s.cy) - shellRadius;
    const maxTy = Math.max(s.ay, s.by, s.cy) + shellRadius;
    const minTz = Math.min(s.az, s.bz, s.cz) - shellRadius;
    const maxTz = Math.max(s.az, s.bz, s.cz) + shellRadius;

    const ix0 = Math.max(0, Math.floor((minTx - occMinX) / occVoxelSize));
    const ix1 = Math.min(occNx - 1, Math.floor((maxTx - occMinX) / occVoxelSize));
    const iy0 = Math.max(0, Math.floor((minTy - occMinY) / occVoxelSize));
    const iy1 = Math.min(occNy - 1, Math.floor((maxTy - occMinY) / occVoxelSize));
    const iz0 = Math.max(0, Math.floor((minTz - occMinZ) / occVoxelSize));
    const iz1 = Math.min(occNz - 1, Math.floor((maxTz - occMinZ) / occVoxelSize));

    const abx = s.bx - s.ax,
      aby = s.by - s.ay,
      abz = s.bz - s.az;
    const acx = s.cx - s.ax,
      acy = s.cy - s.ay,
      acz = s.cz - s.az;

    for (let iz = iz0; iz <= iz1; iz++) {
      const vz = occMinZ + (iz + 0.5) * occVoxelSize;
      const zOff = iz * occSlice;
      for (let iy = iy0; iy <= iy1; iy++) {
        const vy = occMinY + (iy + 0.5) * occVoxelSize;
        const yzOff = zOff + iy * occNx;
        for (let ix = ix0; ix <= ix1; ix++) {
          const cellIdx = yzOff + ix;
          if ((occGrid[cellIdx] & bit) !== 0) continue;
          const vx = occMinX + (ix + 0.5) * occVoxelSize;

          // Inline closest-point distance^2 from voxel center V to triangle ABC
          const apx = vx - s.ax,
            apy = vy - s.ay,
            apz = vz - s.az;
          const d1 = abx * apx + aby * apy + abz * apz;
          const d2 = acx * apx + acy * apy + acz * apz;
          let qx: number, qy: number, qz: number;
          if (d1 <= 0 && d2 <= 0) {
            qx = s.ax;
            qy = s.ay;
            qz = s.az;
          } else {
            const bpx = vx - s.bx,
              bpy = vy - s.by,
              bpz = vz - s.bz;
            const d3 = abx * bpx + aby * bpy + abz * bpz;
            const d4 = acx * bpx + acy * bpy + acz * bpz;
            if (d3 >= 0 && d4 <= d3) {
              qx = s.bx;
              qy = s.by;
              qz = s.bz;
            } else {
              const vc = d1 * d4 - d3 * d2;
              if (vc <= 0 && d1 >= 0 && d3 <= 0) {
                const v = d1 / (d1 - d3 || 1);
                qx = s.ax + v * abx;
                qy = s.ay + v * aby;
                qz = s.az + v * abz;
              } else {
                const cpx = vx - s.cx,
                  cpy = vy - s.cy,
                  cpz = vz - s.cz;
                const d5 = abx * cpx + aby * cpy + abz * cpz;
                const d6 = acx * cpx + acy * cpy + acz * cpz;
                if (d6 >= 0 && d5 <= d6) {
                  qx = s.cx;
                  qy = s.cy;
                  qz = s.cz;
                } else {
                  const vb = d5 * d2 - d1 * d6;
                  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
                    const w = d2 / (d2 - d6 || 1);
                    qx = s.ax + w * acx;
                    qy = s.ay + w * acy;
                    qz = s.az + w * acz;
                  } else {
                    const va = d3 * d6 - d5 * d4;
                    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
                      const w = (d4 - d3) / (d4 - d3 + (d5 - d6) || 1);
                      qx = s.bx + w * (s.cx - s.bx);
                      qy = s.by + w * (s.cy - s.by);
                      qz = s.bz + w * (s.cz - s.bz);
                    } else {
                      const denom = 1 / (va + vb + vc || 1);
                      const v = vb * denom;
                      const w = vc * denom;
                      qx = s.ax + abx * v + acx * w;
                      qy = s.ay + aby * v + acy * w;
                      qz = s.az + abz * v + acz * w;
                    }
                  }
                }
              }
            }
          }

          const dx = vx - qx,
            dy = vy - qy,
            dz = vz - qz;
          if (dx * dx + dy * dy + dz * dz <= shellRadiusSq) {
            occGrid[cellIdx] |= bit;
          }
        }
      }
    }
  }

  // 6-connected BFS flood-fill from bounding-box boundary voxels to mark true outside air (`BIT_EXTERIOR_AIR`)
  {
    const bfsQueue = new Int32Array(occTotal);
    let qHead = 0;
    let qTail = 0;
    const trySeedAir = (ix: number, iy: number, iz: number) => {
      const idx = iz * occSlice + iy * occNx + ix;
      if (occGrid[idx] === 0) {
        occGrid[idx] = BIT_EXTERIOR_AIR;
        bfsQueue[qTail++] = idx;
      }
    };
    for (let iz = 0; iz < occNz; iz++) {
      for (let iy = 0; iy < occNy; iy++) {
        trySeedAir(0, iy, iz);
        trySeedAir(occNx - 1, iy, iz);
      }
    }
    for (let iz = 0; iz < occNz; iz++) {
      for (let ix = 0; ix < occNx; ix++) {
        trySeedAir(ix, 0, iz);
        trySeedAir(ix, occNy - 1, iz);
      }
    }
    for (let iy = 0; iy < occNy; iy++) {
      for (let ix = 0; ix < occNx; ix++) {
        trySeedAir(ix, iy, 0);
        trySeedAir(ix, iy, occNz - 1);
      }
    }

    while (qHead < qTail) {
      const cur = bfsQueue[qHead++];
      const iz = (cur / occSlice) | 0;
      const rem = cur - iz * occSlice;
      const iy = (rem / occNx) | 0;
      const ix = rem - iy * occNx;

      if (ix > 0 && occGrid[cur - 1] === 0) {
        occGrid[cur - 1] = BIT_EXTERIOR_AIR;
        bfsQueue[qTail++] = cur - 1;
      }
      if (ix + 1 < occNx && occGrid[cur + 1] === 0) {
        occGrid[cur + 1] = BIT_EXTERIOR_AIR;
        bfsQueue[qTail++] = cur + 1;
      }
      if (iy > 0 && occGrid[cur - occNx] === 0) {
        occGrid[cur - occNx] = BIT_EXTERIOR_AIR;
        bfsQueue[qTail++] = cur - occNx;
      }
      if (iy + 1 < occNy && occGrid[cur + occNx] === 0) {
        occGrid[cur + occNx] = BIT_EXTERIOR_AIR;
        bfsQueue[qTail++] = cur + occNx;
      }
      if (iz > 0 && occGrid[cur - occSlice] === 0) {
        occGrid[cur - occSlice] = BIT_EXTERIOR_AIR;
        bfsQueue[qTail++] = cur - occSlice;
      }
      if (iz + 1 < occNz && occGrid[cur + occSlice] === 0) {
        occGrid[cur + occSlice] = BIT_EXTERIOR_AIR;
        bfsQueue[qTail++] = cur + occSlice;
      }
    }
  }

  const sampleOccAt = (x: number, y: number, z: number): number => {
    const ix = Math.floor((x - occMinX) / occVoxelSize);
    const iy = Math.floor((y - occMinY) / occVoxelSize);
    const iz = Math.floor((z - occMinZ) / occVoxelSize);
    if (
      ix < 0 ||
      ix >= occNx ||
      iy < 0 ||
      iy >= occNy ||
      iz < 0 ||
      iz >= occNz
    ) {
      return BIT_EXTERIOR_AIR;
    }
    return occGrid[iz * occSlice + iy * occNx + ix];
  };

  const isExteriorOpenAirPoint = (x: number, y: number, z: number): boolean =>
    (sampleOccAt(x, y, z) & BIT_EXTERIOR_AIR) !== 0;

  const defaultMinAirGap = Math.max(occVoxelSize * 1.25, faceUnit * 0.13);

  const isEmptyExteriorAirBetween = (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    minAirGap = defaultMinAirGap
  ): boolean => {
    const dx = bx - ax;
    const dy = by - ay;
    const dz = bz - az;
    const dist = Math.hypot(dx, dy, dz);
    if (dist <= minAirGap) return false;
    const step = occVoxelSize * 0.52;
    const invDist = 1 / dist;
    const ux = dx * invDist;
    const uy = dy * invDist;
    const uz = dz * invDist;
    const startD = Math.min(dist * 0.25, occVoxelSize * 0.6);
    const endD = Math.max(startD, dist - Math.min(dist * 0.25, occVoxelSize * 0.6));
    let curAirRun = 0;
    let maxAirRun = 0;
    for (let d = startD; d <= endD; d += step) {
      const cell = sampleOccAt(ax + ux * d, ay + uy * d, az + uz * d);
      if ((cell & BIT_EXTERIOR_AIR) !== 0) {
        curAirRun += step;
        if (curAirRun > maxAirRun) maxAirRun = curAirRun;
        if (maxAirRun >= minAirGap) return true;
      } else {
        curAirRun = 0;
      }
    }
    return false;
  };

  const probeLocalHairThickness = (
    px: number,
    py: number,
    pz: number,
    inDx: number,
    inDy: number,
    inDz: number,
    maxProbeDist = 0.14
  ): number => {
    const step = occVoxelSize * 0.45;
    let lastValidD = Math.min(0.008, maxProbeDist);
    let hitInteriorOrHair = false;
    for (let d = step; d <= maxProbeDist; d += step) {
      const cell = sampleOccAt(px + inDx * d, py + inDy * d, pz + inDz * d);
      if ((cell & BIT_EXTERIOR_AIR) !== 0) {
        if (hitInteriorOrHair || d > occVoxelSize * 1.1) {
          break;
        }
      } else if ((cell & BIT_SKIN_SURF) !== 0 && (cell & BIT_HAIR_SURF) === 0) {
        lastValidD = d;
        break;
      } else {
        hitInteriorOrHair = true;
        lastValidD = d;
      }
    }
    return Math.max(0.006, Math.min(maxProbeDist, lastValidD));
  };

  // Mark `detachedHairMask[t] = 1` on any active scalp/plait hair triangle separated from the
  // cranial/neck dermis by open exterior air (e.g. posterior hanging braid above OR below chinY,
  // free brush tail below lower cuff, or anterior free face-framing tendrils).
  const detachedHairMask = new Uint8Array(totalTriangles);
  const upperGatherCuff = cuffAnchors.length > 0 ? cuffAnchors[0] : null;
  const detSkinTris: number[] = [];
  let skinMinY = Infinity;
  for (let t = 0; t < totalTriangles; t++) {
    const zId = triangleZoneIds[t];
    if (
      (zId === -1 && oralCavityMask[t] === 0) ||
      zId === 3 ||
      zId === 4 ||
      dermalUnderlayerMask[t] === 1
    ) {
      detSkinTris.push(t);
      const syMin = Math.min(samples[t].ay, samples[t].by, samples[t].cy);
      if (syMin < skinMinY) skinMinY = syMin;
    }
  }

  const hasSkinOrCuffDomain = detSkinTris.length > 0 || cuffAnchors.length > 0;
  if (hasSkinOrCuffDomain) {
    const DET_SKIN_BUCKETS = 2048;
    const DET_SKIN_MASK = DET_SKIN_BUCKETS - 1;
    const detSkinCell = Math.max(0.036, faceUnit * 0.14);
    const hashDetSkin = (ix: number, iy: number, iz: number): number =>
      (Math.imul(ix, 73856093) ^
        Math.imul(iy, 19349663) ^
        Math.imul(iz, 83492791)) &
      DET_SKIN_MASK;
    const detSkinHead = new Int32Array(DET_SKIN_BUCKETS).fill(-1);
    const detSkinNext = new Int32Array(detSkinTris.length).fill(-1);
    for (let si = 0; si < detSkinTris.length; si++) {
      const st = samples[detSkinTris[si]];
      const h = hashDetSkin(
        Math.floor(st.px / detSkinCell),
        Math.floor(st.py / detSkinCell),
        Math.floor(st.pz / detSkinCell)
      );
      detSkinNext[si] = detSkinHead[h];
      detSkinHead[h] = si;
    }

    const minDetachedSkinDist = Math.max(occVoxelSize * 1.65, faceUnit * 0.16);
    const minDetachedSkinDistSq = minDetachedSkinDist * minDetachedSkinDist;
    const minDetachedAirRun = Math.max(occVoxelSize * 1.2, faceUnit * 0.12);

    for (let i = 0; i < N; i++) {
      if (rawGroupList[i] !== 0) continue;
      const t = activeSampleIndices[i];
      if (dermalUnderlayerMask[t] === 1) continue;
      const s = samples[t];

      // 1. Hair hanging below the entire bottom of the mannequin neck/bust skin
      if (
        Number.isFinite(skinMinY) &&
        s.py < skinMinY - faceUnit * 0.035
      ) {
        detachedHairMask[t] = 1;
        continue;
      }

      // 2. Hair below an explicit posterior rigid gather cuff
      if (
        upperGatherCuff &&
        upperGatherCuff.center[2] < cranCz - cranRz * 0.12 &&
        s.pz < cranCz - cranRz * 0.1 &&
        s.py <=
          upperGatherCuff.minY +
            (upperGatherCuff.maxY - upperGatherCuff.minY) * 0.35
      ) {
        detachedHairMask[t] = 1;
        continue;
      }

      // Upper cranial crown/top dome above upper ear level is always attached cranial hair
      if (s.py >= earCy + earRy * 0.62) {
        continue;
      }

      // 3. Query nearest actual head/neck skin triangle point and test for an exterior open-air gap
      if (detSkinTris.length > 0) {
        const gx = Math.floor(s.px / detSkinCell);
        const gy = Math.floor(s.py / detSkinCell);
        const gz = Math.floor(s.pz / detSkinCell);
        let bestSkinD2 = Infinity;
        let bestSkinX = cranCx;
        let bestSkinY = THREE.MathUtils.clamp(s.py, chinY, cranCy);
        let bestSkinZ = cranCz;

        for (let r = 1; r <= 3; r++) {
          for (let dz = -r; dz <= r; dz++) {
            for (let dy = -r; dy <= r; dy++) {
              for (let dx = -r; dx <= r; dx++) {
                if (
                  r > 1 &&
                  Math.abs(dx) < r &&
                  Math.abs(dy) < r &&
                  Math.abs(dz) < r
                ) {
                  continue;
                }
                let si = detSkinHead[hashDetSkin(gx + dx, gy + dy, gz + dz)];
                while (si !== -1) {
                  const st = samples[detSkinTris[si]];
                  const ddx = s.px - st.px;
                  const ddy = s.py - st.py;
                  const ddz = s.pz - st.pz;
                  const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                  if (d2 < bestSkinD2) {
                    bestSkinD2 = d2;
                    bestSkinX = st.px;
                    bestSkinY = st.py;
                    bestSkinZ = st.pz;
                  }
                  si = detSkinNext[si];
                }
              }
            }
          }
          if (bestSkinD2 < minDetachedSkinDistSq || (r >= 2 && Number.isFinite(bestSkinD2))) {
            break;
          }
        }

        if (!Number.isFinite(bestSkinD2)) {
          for (let si = 0; si < detSkinTris.length; si += 3) {
            const st = samples[detSkinTris[si]];
            const ddx = s.px - st.px;
            const ddy = s.py - st.py;
            const ddz = s.pz - st.pz;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 < bestSkinD2) {
              bestSkinD2 = d2;
              bestSkinX = st.px;
              bestSkinY = st.py;
              bestSkinZ = st.pz;
            }
          }
        }

        if (
          bestSkinD2 > minDetachedSkinDistSq &&
          isEmptyExteriorAirBetween(
            s.px,
            s.py,
            s.pz,
            bestSkinX,
            bestSkinY,
            bestSkinZ,
            minDetachedAirRun
          )
        ) {
          detachedHairMask[t] = 1;
        }
      }
    }
  }

  // 1-pass topological majority cleanup on `detachedHairMask` so isolated single-triangle creases don't flicker
  {
    const WN_DET = weldedPositions.length / 3;
    const vDetHit = new Uint16Array(WN_DET);
    const vTotHit = new Uint16Array(WN_DET);
    for (let i = 0; i < N; i++) {
      if (rawGroupList[i] !== 0) continue;
      const t = activeSampleIndices[i];
      if (dermalUnderlayerMask[t] === 1) continue;
      const isDet = detachedHairMask[t];
      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        vTotHit[w]++;
        if (isDet) vDetHit[w]++;
      }
    }
    const cleanedDet = new Uint8Array(detachedHairMask);
    for (let i = 0; i < N; i++) {
      if (rawGroupList[i] !== 0) continue;
      const t = activeSampleIndices[i];
      if (dermalUnderlayerMask[t] === 1 || samples[t].py < chinY - faceUnit * 0.03) {
        continue;
      }
      let detSum = 0;
      let totSum = 0;
      for (let k = 0; k < 3; k++) {
        const w = triWeldedIndices[t * 3 + k];
        detSum += vDetHit[w];
        totSum += vTotHit[w];
      }
      if (totSum >= 4) {
        if (detachedHairMask[t] === 1 && detSum * 4 < totSum) {
          cleanedDet[t] = 0;
        } else if (detachedHairMask[t] === 0 && detSum * 4 > totSum * 3) {
          cleanedDet[t] = 1;
        }
      }
    }
    detachedHairMask.set(cleanedDet);
  }

  // Build spatial grid over remaining keyed bare skin to measure hairline seam proximity
  const seamCellSize = 0.065;
  const keyedGrid = new Map<number, number[]>();
  if (keyedSkinList.length > 0) {
    const kStride = Math.max(1, Math.floor(keyedSkinList.length / 5500));
    for (let i = 0; i < keyedSkinList.length; i += kStride) {
      const sIdx = keyedSkinList[i];
      const s = samples[sIdx];
      const key = hashCell(
        Math.floor(s.px / seamCellSize),
        Math.floor(s.py / seamCellSize),
        Math.floor(s.pz / seamCellSize)
      );
      let bucket = keyedGrid.get(key);
      if (!bucket) {
        bucket = [];
        keyedGrid.set(key, bucket);
      }
      if (bucket.length < 16) bucket.push(sIdx);
    }
  }

  const queryKeyedSeamDistance = (x: number, y: number, z: number): number => {
    if (keyedGrid.size === 0) return Infinity;
    const cx = Math.floor(x / seamCellSize);
    const cy = Math.floor(y / seamCellSize);
    const cz = Math.floor(z / seamCellSize);
    let minD2 = Infinity;
    for (let dz = -2; dz <= 2; dz++) {
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const bucket = keyedGrid.get(hashCell(cx + dx, cy + dy, cz + dz));
          if (!bucket) continue;
          for (let i = 0; i < bucket.length; i++) {
            const ks = samples[bucket[i]];
            const ddx = x - ks.px;
            const ddy = y - ks.py;
            const ddz = z - ks.pz;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 < minD2) minD2 = d2;
          }
        }
      }
    }
    return Math.sqrt(minD2);
  };

  const inferredRootPositions = new Float32Array(N * 3);
  const inferredRootNormals = new Float32Array(N * 3);
  const inferredRootDepths = new Float32Array(N);
  const sampleGroupIds = new Uint8Array(N);
  const sampleLengthScales = new Float32Array(N);
  const sampleFlowDirections = new Float32Array(N * 3);
  const cranialPolarityDirections = new Float32Array(N * 3);
  const sampleCleanColors = new Float32Array(N * 3);
  const cumulativeArea = new Float64Array(N);
  let runningArea = 0;

  const mustacheHeight = Math.max(0.014, mustacheMaxY - mustacheMinY);

  // -------------------------------------------------------------------------
  // Coupled Dermal Skin Reconstruction Underneath Sculpted Facial Hair (Zones 1 & 2)
  // Solves a Dirichlet-boundary Laplacian membrane over welded vertices of sculpted
  // mustache (`zId === 1`) and beard (`zId === 2`) pinned to surrounding bare facial skin
  // (`zId === -1, 3, 4`), eliminating upper-lip/chin holes on the face mannequin and
  // providing true anatomical dermal root coordinates.
  // -------------------------------------------------------------------------
  const facialWeldedCount = surface.weldedPositions.length / 3;
  const dermalFacialWeldedPos = new Float32Array(surface.weldedPositions);
  const dermalFacialWeldedNorm = new Float32Array(facialWeldedCount * 3);
  const vertRole = new Uint8Array(facialWeldedCount); // 0 = unused, 1 = facial sculpt (zId 1|2), 2 = pinned skin/other
  let hasFacialSculptTris = false;

  for (let t = 0; t < totalTriangles; t++) {
    const zId = triangleZoneIds[t];
    const isFacialSculpt =
      (zId === 1 || zId === 2 || mannequinFacialBevelMask[t] === 1) &&
      dermalUnderlayerMask[t] === 0;
    if (isFacialSculpt) {
      hasFacialSculptTris = true;
      for (let k = 0; k < 3; k++) {
        const w = surface.triWeldedIndices[t * 3 + k];
        if (vertRole[w] === 0) vertRole[w] = 1;
      }
    } else {
      // Pin ALL non-reconstructed seam vertices (`vertRole = 2`) so `dermalFacialWeldedPos` matches
      // `rawPositions` 100% water-tightly along the philtrum, cheeks, and upper-lip vermilion margin (zero mouth slits!)
      for (let k = 0; k < 3; k++) {
        const w = surface.triWeldedIndices[t * 3 + k];
        vertRole[w] = 2;
      }
    }
  }

  if (hasFacialSculptTris) {
    const freeVerts: number[] = [];
    const freeMap = new Int32Array(facialWeldedCount).fill(-1);
    for (let w = 0; w < facialWeldedCount; w++) {
      if (vertRole[w] === 1) {
        freeMap[w] = freeVerts.length;
        freeVerts.push(w);
      }
    }

    if (freeVerts.length > 0) {
      const adj: number[][] = Array.from({ length: freeVerts.length }, () => []);
      let hasPinnedNeighbor = false;
      const addEdge = (u: number, v: number) => {
        const fu = freeMap[u];
        if (fu === -1 || vertRole[v] === 0) return;
        if (vertRole[v] === 2) hasPinnedNeighbor = true;
        const list = adj[fu];
        for (let m = 0; m < list.length; m++) {
          if (list[m] === v) return;
        }
        list.push(v);
      };

      for (let t = 0; t < totalTriangles; t++) {
        const zId = triangleZoneIds[t];
        if (
          (zId !== 1 && zId !== 2 && mannequinFacialBevelMask[t] !== 1) ||
          dermalUnderlayerMask[t] !== 0
        ) {
          continue;
        }
        const w0 = surface.triWeldedIndices[t * 3];
        const w1 = surface.triWeldedIndices[t * 3 + 1];
        const w2 = surface.triWeldedIndices[t * 3 + 2];
        addEdge(w0, w1);
        addEdge(w0, w2);
        addEdge(w1, w0);
        addEdge(w1, w2);
        addEdge(w2, w0);
        addEdge(w2, w1);
      }

      if (hasPinnedNeighbor) {
        const nextPos = new Float32Array(freeVerts.length * 3);
        const RELAX_ITERS = 32;
        for (let iter = 0; iter < RELAX_ITERS; iter++) {
          for (let fi = 0; fi < freeVerts.length; fi++) {
            const list = adj[fi];
            const deg = list.length;
            const w = freeVerts[fi];
            if (deg === 0) {
              nextPos[fi * 3] = dermalFacialWeldedPos[w * 3];
              nextPos[fi * 3 + 1] = dermalFacialWeldedPos[w * 3 + 1];
              nextPos[fi * 3 + 2] = dermalFacialWeldedPos[w * 3 + 2];
              continue;
            }
            let sx = 0,
              sy = 0,
              sz = 0;
            for (let m = 0; m < deg; m++) {
              const nb = list[m] * 3;
              sx += dermalFacialWeldedPos[nb];
              sy += dermalFacialWeldedPos[nb + 1];
              sz += dermalFacialWeldedPos[nb + 2];
            }
            const invDeg = 1 / deg;
            nextPos[fi * 3] = sx * invDeg;
            nextPos[fi * 3 + 1] = sy * invDeg;
            nextPos[fi * 3 + 2] = sz * invDeg;
          }
          for (let fi = 0; fi < freeVerts.length; fi++) {
            const w3 = freeVerts[fi] * 3;
            dermalFacialWeldedPos[w3] = nextPos[fi * 3];
            dermalFacialWeldedPos[w3 + 1] = nextPos[fi * 3 + 1];
            dermalFacialWeldedPos[w3 + 2] = nextPos[fi * 3 + 2];
          }
        }

        // Preserve subtle natural convex maxillary upper-lip arch without ever bulging past origZ
        const maxChordDip = Math.max(0.003, faceUnit * 0.028);
        const maxArchLift = Math.max(0.0008, faceUnit * 0.0035);
        for (let fi = 0; fi < freeVerts.length; fi++) {
          const w = freeVerts[fi];
          const w3 = w * 3;
          const origZ = surface.weldedPositions[w3 + 2];
          const curX = dermalFacialWeldedPos[w3];
          const curY = dermalFacialWeldedPos[w3 + 1];
          let curZ = dermalFacialWeldedPos[w3 + 2];
          const bZ = semantics.getFaceSkinBarrierZ(curX, curY);
          if (Number.isFinite(bZ) && curZ < bZ - maxChordDip) {
            curZ = Math.min(origZ, bZ - maxChordDip);
            dermalFacialWeldedPos[w3 + 2] = curZ;
          }
          const recess = Math.max(0, origZ - curZ);
          if (recess > 1e-4) {
            const uArch = THREE.MathUtils.clamp(
              (curX - noseX) / (faceUnit * 0.48),
              -1,
              1
            );
            const archLift = Math.min(recess * 0.14, maxArchLift);
            dermalFacialWeldedPos[w3] += Math.sin(uArch * 0.65) * archLift;
            dermalFacialWeldedPos[w3 + 2] = Math.min(
              origZ,
              dermalFacialWeldedPos[w3 + 2] + Math.cos(uArch * 0.65) * archLift
            );
          }
        }
      }
    }

    // Compute smooth welded normals across all skin + reconstructed facial-dermal triangles
    for (let t = 0; t < totalTriangles; t++) {
      const zId = triangleZoneIds[t];
      if (zId === 0 && dermalUnderlayerMask[t] === 0) continue;
      const w0 = surface.triWeldedIndices[t * 3] * 3;
      const w1 = surface.triWeldedIndices[t * 3 + 1] * 3;
      const w2 = surface.triWeldedIndices[t * 3 + 2] * 3;
      const e1x = dermalFacialWeldedPos[w1] - dermalFacialWeldedPos[w0];
      const e1y = dermalFacialWeldedPos[w1 + 1] - dermalFacialWeldedPos[w0 + 1];
      const e1z = dermalFacialWeldedPos[w1 + 2] - dermalFacialWeldedPos[w0 + 2];
      const e2x = dermalFacialWeldedPos[w2] - dermalFacialWeldedPos[w0];
      const e2y = dermalFacialWeldedPos[w2 + 1] - dermalFacialWeldedPos[w0 + 1];
      const e2z = dermalFacialWeldedPos[w2 + 2] - dermalFacialWeldedPos[w0 + 2];
      const fnx = e1y * e2z - e1z * e2y;
      const fny = e1z * e2x - e1x * e2z;
      const fnz = e1x * e2y - e1y * e2x;
      dermalFacialWeldedNorm[w0] += fnx;
      dermalFacialWeldedNorm[w0 + 1] += fny;
      dermalFacialWeldedNorm[w0 + 2] += fnz;
      dermalFacialWeldedNorm[w1] += fnx;
      dermalFacialWeldedNorm[w1 + 1] += fny;
      dermalFacialWeldedNorm[w1 + 2] += fnz;
      dermalFacialWeldedNorm[w2] += fnx;
      dermalFacialWeldedNorm[w2 + 1] += fny;
      dermalFacialWeldedNorm[w2 + 2] += fnz;
    }
    for (let w = 0; w < facialWeldedCount; w++) {
      const w3 = w * 3;
      const nl = Math.hypot(
        dermalFacialWeldedNorm[w3],
        dermalFacialWeldedNorm[w3 + 1],
        dermalFacialWeldedNorm[w3 + 2]
      );
      if (nl > 1e-9) {
        dermalFacialWeldedNorm[w3] /= nl;
        dermalFacialWeldedNorm[w3 + 1] /= nl;
        dermalFacialWeldedNorm[w3 + 2] /= nl;
      }
    }
  }

  // Build exact 2D `(x, y)` barycentric evaluator over the anterior relaxed facial mannequin triangles
  // (`zId === 1, 2`, `mannequinFacialBevelMask === 1`, and immediate adjacent anterior lip/cheek skin)
  // so every mustache follicle root (`p = 0`) and shaft vertex sits 100% flush with the actual grey mannequin mesh!
  const facialDermPatchTris: number[] = [];
  if (hasFacialSculptTris) {
    const lipBoxHalfW = faceUnit * 0.52;
    const lipBoxMinY = chinY - faceUnit * 0.14;
    const lipBoxMaxY = noseY + faceUnit * 0.04;
    for (let t = 0; t < totalTriangles; t++) {
      if (oralCavityMask[t] === 1) continue;
      const zId = triangleZoneIds[t];
      if (zId === 0 && dermalUnderlayerMask[t] === 0) continue;
      const w0 = surface.triWeldedIndices[t * 3] * 3;
      const w1 = surface.triWeldedIndices[t * 3 + 1] * 3;
      const w2 = surface.triWeldedIndices[t * 3 + 2] * 3;
      const cx =
        (dermalFacialWeldedPos[w0] +
          dermalFacialWeldedPos[w1] +
          dermalFacialWeldedPos[w2]) /
        3;
      const cy =
        (dermalFacialWeldedPos[w0 + 1] +
          dermalFacialWeldedPos[w1 + 1] +
          dermalFacialWeldedPos[w2 + 1]) /
        3;
      const cz =
        (dermalFacialWeldedPos[w0 + 2] +
          dermalFacialWeldedPos[w1 + 2] +
          dermalFacialWeldedPos[w2 + 2]) /
        3;
      if (
        Math.abs(cx - noseX) > lipBoxHalfW ||
        cy < lipBoxMinY ||
        cy > lipBoxMaxY ||
        cz < cranCz
      ) {
        continue;
      }
      // Compute 2D projected signed area (= 2 * XY face normal Z) on the relaxed mannequin surface; keep outward anterior skin faces!
      const ax = dermalFacialWeldedPos[w0],
        ay = dermalFacialWeldedPos[w0 + 1];
      const bx = dermalFacialWeldedPos[w1],
        by = dermalFacialWeldedPos[w1 + 1];
      const dx = dermalFacialWeldedPos[w2],
        dy = dermalFacialWeldedPos[w2 + 1];
      const area2D = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
      const avgNz =
        (dermalFacialWeldedNorm[w0 + 2] +
          dermalFacialWeldedNorm[w1 + 2] +
          dermalFacialWeldedNorm[w2 + 2]) /
        3;
      if (Math.abs(area2D) > 1e-8 && avgNz > 0.12) {
        facialDermPatchTris.push(t);
      }
    }
  }

  const evaluateFacialDermisAt = (
    x: number,
    y: number,
    out: Float32Array
  ): boolean => {
    if (facialDermPatchTris.length === 0) return false;
    let bestInsideZ = -Infinity;
    let foundInside = false;
    let bestDist2 = Infinity;
    let bestT = -1;
    let bestW0 = 1,
      bestW1 = 0,
      bestW2 = 0;

    for (let idx = 0; idx < facialDermPatchTris.length; idx++) {
      const t = facialDermPatchTris[idx];
      const i0 = surface.triWeldedIndices[t * 3] * 3;
      const i1 = surface.triWeldedIndices[t * 3 + 1] * 3;
      const i2 = surface.triWeldedIndices[t * 3 + 2] * 3;
      const ax = dermalFacialWeldedPos[i0],
        ay = dermalFacialWeldedPos[i0 + 1],
        az = dermalFacialWeldedPos[i0 + 2];
      const bx = dermalFacialWeldedPos[i1],
        by = dermalFacialWeldedPos[i1 + 1],
        bz = dermalFacialWeldedPos[i1 + 2];
      const cx = dermalFacialWeldedPos[i2],
        cy = dermalFacialWeldedPos[i2 + 1],
        cz = dermalFacialWeldedPos[i2 + 2];

      const minTx = Math.min(ax, bx, cx) - 0.025;
      const maxTx = Math.max(ax, bx, cx) + 0.025;
      const minTy = Math.min(ay, by, cy) - 0.025;
      const maxTy = Math.max(ay, by, cy) + 0.025;
      if (x < minTx || x > maxTx || y < minTy || y > maxTy) continue;

      const v0x = bx - ax,
        v0y = by - ay;
      const v1x = cx - ax,
        v1y = cy - ay;
      const v2x = x - ax,
        v2y = y - ay;
      const denom = v0x * v1y - v1x * v0y;
      if (Math.abs(denom) < 1e-10) continue;
      const invD = 1 / denom;
      const u = (v2x * v1y - v1x * v2y) * invD;
      const v = (v0x * v2y - v2x * v0y) * invD;
      const w = 1 - u - v;

      if (u >= -1e-4 && v >= -1e-4 && w >= -1e-4) {
        const zInterp = az * w + bz * u + cz * v;
        if (!foundInside || zInterp > bestInsideZ) {
          foundInside = true;
          bestInsideZ = zInterp;
          bestT = t;
          bestW0 = w;
          bestW1 = u;
          bestW2 = v;
        }
      } else if (!foundInside) {
        // Project (x, y) to closest barycentric point on 2D triangle
        const cw = Math.max(0, w);
        const cu = Math.max(0, u);
        const cv = Math.max(0, v);
        const sum = cw + cu + cv || 1;
        const nw0 = cw / sum;
        const nw1 = cu / sum;
        const nw2 = cv / sum;
        const qx = ax * nw0 + bx * nw1 + cx * nw2;
        const qy = ay * nw0 + by * nw1 + cy * nw2;
        const d2 = (x - qx) * (x - qx) + (y - qy) * (y - qy);
        if (d2 < bestDist2) {
          bestDist2 = d2;
          bestT = t;
          bestW0 = nw0;
          bestW1 = nw1;
          bestW2 = nw2;
        }
      }
    }

    if (bestT === -1) return false;
    const i0 = surface.triWeldedIndices[bestT * 3] * 3;
    const i1 = surface.triWeldedIndices[bestT * 3 + 1] * 3;
    const i2 = surface.triWeldedIndices[bestT * 3 + 2] * 3;
    const qx =
      dermalFacialWeldedPos[i0] * bestW0 +
      dermalFacialWeldedPos[i1] * bestW1 +
      dermalFacialWeldedPos[i2] * bestW2;
    const qy =
      dermalFacialWeldedPos[i0 + 1] * bestW0 +
      dermalFacialWeldedPos[i1 + 1] * bestW1 +
      dermalFacialWeldedPos[i2 + 1] * bestW2;
    const qz =
      dermalFacialWeldedPos[i0 + 2] * bestW0 +
      dermalFacialWeldedPos[i1 + 2] * bestW1 +
      dermalFacialWeldedPos[i2 + 2] * bestW2;

    let nx =
      dermalFacialWeldedNorm[i0] * bestW0 +
      dermalFacialWeldedNorm[i1] * bestW1 +
      dermalFacialWeldedNorm[i2] * bestW2;
    let ny =
      dermalFacialWeldedNorm[i0 + 1] * bestW0 +
      dermalFacialWeldedNorm[i1 + 1] * bestW1 +
      dermalFacialWeldedNorm[i2 + 1] * bestW2;
    let nz =
      dermalFacialWeldedNorm[i0 + 2] * bestW0 +
      dermalFacialWeldedNorm[i1 + 2] * bestW1 +
      dermalFacialWeldedNorm[i2 + 2] * bestW2;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl;
    ny /= nl;
    nz /= nl;
    if (nz < 0.22) {
      nz = 0.28;
      const nl2 = Math.hypot(nx, ny, nz) || 1;
      nx /= nl2;
      ny /= nl2;
      nz /= nl2;
    }

    out[0] = qz;
    out[1] = nx;
    out[2] = ny;
    out[3] = nz;
    if (out.length >= 6) {
      out[4] = qx;
      out[5] = qy;
    }
    return true;
  };

  // -------------------------------------------------------------------------
  // Physically Grounded 3-Stage Chroma-Key Green-Spill Compensation:
  // 1) Multi-ring UV clean hair texel blend
  // 2) Exact Linear Alpha-Spill Unmixing against measured `skinChromaColor` (K)
  //    & adaptive melanin chroma ratio calibrated from interior `referenceHairPigment` (H)
  // 3) 5-Pass Welded-Mesh Geodesic Chromaticity Inpainting from clean interior hair
  //    outward to chroma-adjacent boundary triangles (preserving local shading contrast!)
  // -------------------------------------------------------------------------
  const despillStrength = chromaActive
    ? THREE.MathUtils.clamp(config.chromaSpillSuppression ?? 0.92, 0, 1)
    : 0;
  const skinKeyCol = semantics.skinChromaColor ?? [0.055, 0.66, 0.032];
  const refR = referenceHairPigment[0];
  const refG = referenceHairPigment[1];
  const refB = referenceHairPigment[2];
  const refLuma = Math.max(0.022, 0.34 * refR + 0.48 * refG + 0.18 * refB);
  const refNaturalBaselineG = Math.max(1e-4, 0.52 * refR + 0.48 * refB);
  // Adaptive linear melanin green ratio: ~0.64 for warm brown/auburn, ~0.98 for blonde/grey/ash
  const refMelaninGRatio = THREE.MathUtils.clamp(
    (refG / refNaturalBaselineG) * 1.06,
    0.58,
    1.02
  );
  const seamDespillRadius = Math.max(0.032, faceUnit * 0.16);
  const rawActiveColors = new Float32Array(N * 3);
  const sampleColorConf = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const triIdx = activeSampleIndices[i];
    const s = samples[triIdx];
    const groupId = rawGroupList[i];
    const isDermalUnderlayer = dermalUnderlayerMask[triIdx] === 1;
    sampleGroupIds[i] = groupId;

    const origR = s.cr;
    const origG = s.cg;
    const origB = s.cb;
    rawActiveColors[i * 3] = origR;
    rawActiveColors[i * 3 + 1] = origG;
    rawActiveColors[i * 3 + 2] = origB;

    let cr = origR;
    let cg = origG;
    let cb = origB;
    let conf = 1.0;

    // Stubble (3), Eyebrows (4), Dermal Underlayer, or manually painted triangles over green dummy skin:
    // completely synthesize clean hair melanin modulated by painted follicle darkness!
    if (
      isDermalUnderlayer ||
      groupId === 3 ||
      groupId === 4 ||
      (chromaActive && s.greenScore > 0.1)
    ) {
      const darkness = THREE.MathUtils.clamp(
        1 - s.greenScore / Math.max(0.18, skinGreenBaseline),
        0.15,
        1.0
      );
      const toneScale = isDermalUnderlayer
        ? 0.68 + 0.26 * darkness
        : groupId === 3
          ? 0.62 + 0.45 * darkness
          : 0.72 + 0.35 * darkness;
      cr = refR * toneScale;
      cg = refG * toneScale;
      cb = refB * toneScale;
      conf = 0.92;
    } else if (despillStrength > 0.001) {
      const spill = Math.max(s.greenSpill ?? 0, s.greenScore * 1.4);
      const dSeam = queryKeyedSeamDistance(s.px, s.py, s.pz);
      const seamProx =
        Number.isFinite(dSeam) && dSeam < seamDespillRadius
          ? 1 - dSeam / seamDespillRadius
          : 0;

      // Stage A: Blend toward multi-ring clean UV hair candidate near spill borders
      const uvBlend = THREE.MathUtils.clamp(
        Math.max(spill * 0.92, seamProx * 0.65) * despillStrength,
        0,
        0.92
      );
      if (uvBlend > 0.01 && s.cleanCr !== undefined) {
        cr = cr * (1 - uvBlend) + s.cleanCr * uvBlend;
        cg = cg * (1 - uvBlend) + (s.cleanCg ?? cg) * uvBlend;
        cb = cb * (1 - uvBlend) + (s.cleanCb ?? cb) * uvBlend;
      }

      // Stage B: Exact Linear Alpha-Spill Unmixing: C_obs = (1 - alpha) * C_hair + alpha * K_chroma
      const targetMaxG = (0.52 * cr + 0.48 * cb) * refMelaninGRatio;
      if (cg > targetMaxG) {
        const denom = Math.max(0.045, skinKeyCol[1] - targetMaxG);
        const alphaRaw = THREE.MathUtils.clamp(
          (cg - targetMaxG) / denom,
          0,
          0.86
        );
        const alpha = alphaRaw * despillStrength;
        const invOneMinusA = 1 / Math.max(0.14, 1 - alpha);

        // Preserve non-green warmth luminance while subtracting neon-green key bleed
        const preWarmLuma = Math.max(
          0.012,
          0.62 * cr + 0.16 * Math.min(cg, targetMaxG) + 0.22 * cb
        );
        let unmixR = Math.max(0.003, (cr - alpha * skinKeyCol[0]) * invOneMinusA);
        let unmixG = Math.max(0.002, (cg - alpha * skinKeyCol[1]) * invOneMinusA);
        let unmixB = Math.max(0.002, (cb - alpha * skinKeyCol[2]) * invOneMinusA);

        const capG = (0.52 * unmixR + 0.48 * unmixB) * refMelaninGRatio;
        if (unmixG > capG) {
          unmixG = unmixG * (1 - despillStrength) + capG * despillStrength;
        }

        const postWarmLuma = Math.max(
          0.008,
          0.62 * unmixR + 0.16 * unmixG + 0.22 * unmixB
        );
        const energyRestore = THREE.MathUtils.clamp(
          preWarmLuma / postWarmLuma,
          0.72,
          1.28
        );
        cr = unmixR * energyRestore;
        cg = unmixG * energyRestore;
        cb = unmixB * energyRestore;
      }

      // Cleanliness confidence for Stage C topological chromaticity diffusion:
      // High (1.0) in deep clean interior hair; low (0.04..0.30) on chroma-bleed boundary polygons
      const rawExpectedG = (0.52 * origR + 0.48 * origB) * refMelaninGRatio;
      const rawRelExcess =
        origG > rawExpectedG
          ? (origG - rawExpectedG) / Math.max(0.025, origG + 0.2 * origR)
          : 0;
      const contamination = THREE.MathUtils.clamp(
        Math.max(spill * 1.15, rawRelExcess * 1.35, seamProx * 0.78),
        0,
        1
      );
      conf = THREE.MathUtils.clamp(
        (1 - contamination) * (1 - contamination),
        0.03,
        1.0
      );
    }

    sampleCleanColors[i * 3] = cr;
    sampleCleanColors[i * 3 + 1] = cg;
    sampleCleanColors[i * 3 + 2] = cb;
    sampleColorConf[i] = conf;

    let rx = s.px;
    let ry = s.py;
    let rz = s.pz;
    let enx = s.pnx;
    let eny = s.pny;
    let enz = s.pnz;
    let fx = s.fgx;
    let fy = s.fgy;
    let fz = s.fgz;
    let lengthScale = 1.0;
    let spawnWeight = 1.0;

    if (groupId === 1) {
      // ==========================================================
      // ZONE 1: ANATOMICAL MUSTACHE MODEL (Cutaneous Upper-Lip Dermis)
      // ==========================================================
      const uLip = THREE.MathUtils.clamp(
        (s.px - noseX) / (faceUnit * 0.42),
        -1,
        1
      );
      const hMust = THREE.MathUtils.clamp(
        (s.py - mustacheMinY) / mustacheHeight,
        0,
        1
      );

      const archAngle = uLip * 0.72;
      let lipNx = Math.sin(archAngle);
      let lipNy = -0.08;
      let lipNz = Math.cos(archAngle);
      const lipNl = Math.hypot(lipNx, lipNy, lipNz) || 1;
      lipNx /= lipNl;
      lipNy /= lipNl;
      lipNz /= lipNl;

      const w0 = surface.triWeldedIndices[triIdx * 3] * 3;
      const w1 = surface.triWeldedIndices[triIdx * 3 + 1] * 3;
      const w2 = surface.triWeldedIndices[triIdx * 3 + 2] * 3;
      const dermCx =
        (dermalFacialWeldedPos[w0] +
          dermalFacialWeldedPos[w1] +
          dermalFacialWeldedPos[w2]) /
        3;
      const dermCy =
        (dermalFacialWeldedPos[w0 + 1] +
          dermalFacialWeldedPos[w1 + 1] +
          dermalFacialWeldedPos[w2 + 1]) /
        3;
      const dermCz =
        (dermalFacialWeldedPos[w0 + 2] +
          dermalFacialWeldedPos[w1 + 2] +
          dermalFacialWeldedPos[w2 + 2]) /
        3;

      let dnx =
        dermalFacialWeldedNorm[w0] +
        dermalFacialWeldedNorm[w1] +
        dermalFacialWeldedNorm[w2];
      let dny =
        dermalFacialWeldedNorm[w0 + 1] +
        dermalFacialWeldedNorm[w1 + 1] +
        dermalFacialWeldedNorm[w2 + 1];
      let dnz =
        dermalFacialWeldedNorm[w0 + 2] +
        dermalFacialWeldedNorm[w1 + 2] +
        dermalFacialWeldedNorm[w2 + 2];
      const dnl = Math.hypot(dnx, dny, dnz);
      if (dnl > 1e-6) {
        dnx = (dnx / dnl) * 0.65 + lipNx * 0.35;
        dny = (dny / dnl) * 0.65 + lipNy * 0.35;
        dnz = (dnz / dnl) * 0.65 + lipNz * 0.35;
        const nl2 = Math.hypot(dnx, dny, dnz) || 1;
        lipNx = dnx / nl2;
        lipNy = dny / nl2;
        lipNz = dnz / nl2;
      }

      const mmScale = Math.max(0.001, faceUnit / 76);
      const sculptOffset = Math.hypot(
        s.px - dermCx,
        s.py - dermCy,
        s.pz - dermCz
      );
      if (sculptOffset > 0.25 * mmScale) {
        // Seat follicle infundibulum ~0.4 mm inside the reconstructed cutaneous upper-lip dermis
        const mustSeat = 0.4 * mmScale;
        rx = dermCx - lipNx * mustSeat;
        ry = dermCy - lipNy * mustSeat;
        rz = dermCz - lipNz * mustSeat;
      } else {
        const fallbackDepth = (1.2 + 2.2 * Math.sin(hMust * Math.PI)) * mmScale;
        rx = s.px - lipNx * fallbackDepth;
        ry = s.py - lipNy * fallbackDepth;
        rz = s.pz - lipNz * fallbackDepth;
      }

      // FUE trichology flow: subtle philtral divergence near center (±8 deg), sweeping 22..42 deg toward oral commissures
      const absU = Math.abs(uLip);
      const sweepLateral =
        uLip * (0.15 + 0.44 * smoothstep(0.08, 0.88, absU));
      let anatFx = sweepLateral;
      let anatFy = -(0.96 - 0.16 * absU);
      let anatFz = 0.08 * (1 - absU * 1.1);
      const afl = Math.hypot(anatFx, anatFy, anatFz) || 1;
      anatFx /= afl;
      anatFy /= afl;
      anatFz /= afl;

      let uvx = s.ftx;
      let uvy = s.fty;
      let uvz = s.ftz;
      if (uvx * anatFx + uvy * anatFy + uvz * anatFz < 0) {
        uvx = -uvx;
        uvy = -uvy;
        uvz = -uvz;
      }
      if (uvy > -0.25) uvy = -0.25;

      fx = anatFx * 0.78 + uvx * 0.22;
      fy = anatFy * 0.78 + uvy * 0.22;
      fz = anatFz * 0.78 + uvz * 0.22;
      const fl = Math.hypot(fx, fy, fz) || 1;
      fx /= fl;
      fy /= fl;
      fz /= fl;

      // FUE 14-degree acute cutaneous emergence normal
      enx = lipNx;
      eny = lipNy;
      enz = lipNz;

      const remainingToVermilion = THREE.MathUtils.clamp(
        Math.max(0.004, ry - mustacheMinY) * 1.04,
        0.005,
        mustacheHeight * 1.05
      );
      lengthScale = remainingToVermilion / 0.215;

      if (s.ny < -0.36 && hMust < 0.35) {
        spawnWeight = 0.01;
      } else {
        spawnWeight = 1.6 + 0.85 * hMust;
      }
      cranialPolarityDirections[i * 3] = fx;
      cranialPolarityDirections[i * 3 + 1] = fy;
      cranialPolarityDirections[i * 3 + 2] = fz;
    } else if (groupId === 2) {
      // ==========================================================
      // ZONE 2: SCULPTED MANDIBULAR BEARD MODEL
      // ==========================================================
      const uJaw = THREE.MathUtils.clamp(
        (s.px - noseX) / (faceUnit * 0.62),
        -1,
        1
      );
      const jawAxisZ = noseZ - faceUnit * 0.55;
      let jawNx = s.px - noseX;
      let jawNy = -0.2 * faceUnit;
      let jawNz = Math.max(0.08 * faceUnit, s.pz - jawAxisZ);
      const jnl = Math.hypot(jawNx, jawNy, jawNz) || 1;
      jawNx /= jnl;
      jawNy /= jnl;
      jawNz /= jnl;

      const w0 = surface.triWeldedIndices[triIdx * 3] * 3;
      const w1 = surface.triWeldedIndices[triIdx * 3 + 1] * 3;
      const w2 = surface.triWeldedIndices[triIdx * 3 + 2] * 3;
      const dermCx =
        (dermalFacialWeldedPos[w0] +
          dermalFacialWeldedPos[w1] +
          dermalFacialWeldedPos[w2]) /
        3;
      const dermCy =
        (dermalFacialWeldedPos[w0 + 1] +
          dermalFacialWeldedPos[w1 + 1] +
          dermalFacialWeldedPos[w2 + 1]) /
        3;
      const dermCz =
        (dermalFacialWeldedPos[w0 + 2] +
          dermalFacialWeldedPos[w1 + 2] +
          dermalFacialWeldedPos[w2 + 2]) /
        3;
      const sculptOffset = Math.hypot(
        s.px - dermCx,
        s.py - dermCy,
        s.pz - dermCz
      );

      if (sculptOffset > 0.0005) {
        rx = dermCx - jawNx * 0.0015;
        ry = dermCy - jawNy * 0.0015;
        rz = dermCz - jawNz * 0.0015;
      } else {
        const dSeam = queryKeyedSeamDistance(s.px, s.py, s.pz);
        const seamFactor = Number.isFinite(dSeam)
          ? smoothstep(0.01, 0.11, dSeam)
          : 1.0;
        const beardDepth = 0.004 + 0.024 * seamFactor;
        rx = s.px - jawNx * beardDepth;
        ry = s.py - jawNy * beardDepth;
        rz = s.pz - jawNz * beardDepth;
      }

      let anatFx = -uJaw * 0.2;
      let anatFy = -0.93;
      let anatFz = 0.18 * (1 - Math.abs(uJaw) * 0.45);
      const afl = Math.hypot(anatFx, anatFy, anatFz) || 1;
      anatFx /= afl;
      anatFy /= afl;
      anatFz /= afl;

      let uvx = s.ftx;
      let uvy = s.fty;
      let uvz = s.ftz;
      if (uvx * anatFx + uvy * anatFy + uvz * anatFz < 0) {
        uvx = -uvx;
        uvy = -uvy;
        uvz = -uvz;
      }
      if (uvy > -0.2) uvy = -0.2;

      fx = anatFx * 0.6 + uvx * 0.4;
      fy = anatFy * 0.6 + uvy * 0.4;
      fz = anatFz * 0.6 + uvz * 0.4;
      const fl = Math.hypot(fx, fy, fz) || 1;
      fx /= fl;
      fy /= fl;
      fz /= fl;

      enx = jawNx;
      eny = jawNy;
      enz = jawNz;

      lengthScale = 0.72;
      spawnWeight = 1.15;
      cranialPolarityDirections[i * 3] = fx;
      cranialPolarityDirections[i * 3 + 1] = fy;
      cranialPolarityDirections[i * 3 + 2] = fz;
    } else if (groupId === 3) {
      // ==========================================================
      // ZONE 3: MANDIBULAR & CHEEK STUBBLE MODEL (`Щетина`, 3.5–6 mm)
      // ==========================================================
      const uJaw = THREE.MathUtils.clamp(
        (s.px - noseX) / (faceUnit * 0.62),
        -1,
        1
      );
      const stubbleSeat = 0.0014;
      rx = s.px - s.pnx * stubbleSeat;
      ry = s.py - s.pny * stubbleSeat;
      rz = s.pz - s.pnz * stubbleSeat;

      let downX = -uJaw * 0.16;
      let downY = -0.88;
      let downZ = 0.24;
      const dl = Math.hypot(downX, downY, downZ) || 1;
      downX /= dl;
      downY /= dl;
      downZ /= dl;

      fx = s.pnx * 0.48 + downX * 0.52;
      fy = s.pny * 0.48 + downY * 0.52;
      fz = s.pnz * 0.48 + downZ * 0.52;
      const fl = Math.hypot(fx, fy, fz) || 1;
      fx /= fl;
      fy /= fl;
      fz /= fl;

      enx = s.pnx * 0.72 + fx * 0.28;
      eny = s.pny * 0.72 + fy * 0.28;
      enz = s.pnz * 0.72 + fz * 0.28;
      const el = Math.hypot(enx, eny, enz) || 1;
      enx /= el;
      eny /= el;
      enz /= el;

      lengthScale = 0.028;

      const streakIntensity = synthesizeCleanJawStubble
        ? 0.85
        : THREE.MathUtils.clamp(
            1 - s.greenScore / Math.max(0.15, skinGreenBaseline * 0.76),
            0.18,
            1.0
          );
      spawnWeight = 1.35 * streakIntensity;
      cranialPolarityDirections[i * 3] = fx;
      cranialPolarityDirections[i * 3 + 1] = fy;
      cranialPolarityDirections[i * 3 + 2] = fz;
    } else if (groupId === 4) {
      // ==========================================================
      // ZONE 4: SUPRA-ORBITAL EYEBROW ARCHES (`Брови`, 8–11 mm)
      // ==========================================================
      const sideSign = s.px >= noseX ? 1 : -1;
      const browU = THREE.MathUtils.clamp(
        (Math.abs(s.px - noseX) - faceUnit * 0.095) / (faceUnit * 0.31),
        0,
        1
      );
      const browSeat = 0.0014;
      rx = s.px - s.pnx * browSeat;
      ry = s.py - s.pny * browSeat;
      rz = s.pz - s.pnz * browSeat;

      const verticalAngle = THREE.MathUtils.lerp(0.62, -0.34, browU);
      let browFx = sideSign * Math.cos(verticalAngle);
      let browFy = Math.sin(verticalAngle);
      let browFz = 0.14 * (1 - browU);
      const fDotN = browFx * s.pnx + browFy * s.pny + browFz * s.pnz;
      browFx = browFx - fDotN * s.pnx * 0.75;
      browFy = browFy - fDotN * s.pny * 0.75;
      browFz = browFz - fDotN * s.pnz * 0.75;
      const bfl = Math.hypot(browFx, browFy, browFz) || 1;
      fx = browFx / bfl;
      fy = browFy / bfl;
      fz = browFz / bfl;

      enx = s.pnx * 0.45 + fx * 0.55;
      eny = s.pny * 0.45 + fy * 0.55;
      enz = s.pnz * 0.45 + fz * 0.55;
      const el = Math.hypot(enx, eny, enz) || 1;
      enx /= el;
      eny /= el;
      enz /= el;

      lengthScale = 0.046 * (1.05 - 0.22 * browU);
      spawnWeight = 1.9;
      cranialPolarityDirections[i * 3] = fx;
      cranialPolarityDirections[i * 3 + 1] = fy;
      cranialPolarityDirections[i * 3 + 2] = fz;
    } else {
      // ==========================================================
      // ZONE 0: CRANIAL SCALP, DERMAL UNDERLAYER & LONG DRAPED LOCKS
      // ==========================================================
      const sideProf = s.px >= noseX ? rightEarProfile : leftEarProfile;
      evaluateCranialPolarityAt(
        s.px,
        s.py,
        s.pz,
        s.pnx,
        s.pny,
        s.pnz,
        semantics,
        cranialPolarityDirections,
        i * 3,
        sideProf && sideProf.valid ? sideProf.peakTopY : undefined
      );
      const pcx = cranialPolarityDirections[i * 3];
      const pcy = cranialPolarityDirections[i * 3 + 1];
      const pcz = cranialPolarityDirections[i * 3 + 2];

      if (isDermalUnderlayer) {
        // Bare dermal skin under overhanging hair locks: seat follicle bulb 2.0 mm inside the dermis
        const dermalBulbDepth = 0.002;
        rx = s.px - s.pnx * dermalBulbDepth;
        ry = s.py - s.pny * dermalBulbDepth;
        rz = s.pz - s.pnz * dermalBulbDepth;

        // Acute anatomical emergence (~18 deg elevation off dermal skin along cranial polarity)
        enx = s.pnx * 0.31 + pcx * 0.69;
        eny = s.pny * 0.31 + pcy * 0.69;
        enz = s.pnz * 0.31 + pcz * 0.69;
        const enl = Math.hypot(enx, eny, enz) || 1;
        enx /= enl;
        eny /= enl;
        enz /= enl;

        fx = pcx;
        fy = pcy;
        fz = pcz;
        lengthScale = resolvedHairstyle === 'longFemale' ? 0.62 : 0.34;
        spawnWeight = 1.55 * templeFill;
      } else {
        const dSeam = queryKeyedSeamDistance(s.px, s.py, s.pz);
        const seamFactor = Number.isFinite(dSeam)
          ? smoothstep(0.014, 0.145, dSeam)
          : 1.0;

        const isAnteriorFreeTendril =
          resolvedHairstyle === 'longFemale' &&
          s.pz > noseZ - faceUnit * 0.42 &&
          s.py < foreheadHairlineY - faceUnit * 0.08;
        const isDrapedLowerLock =
          detachedHairMask[triIdx] === 1 ||
          s.py < chinY ||
          isAnteriorFreeTendril;

        if (detachedHairMask[triIdx] === 1) {
          // Detached plait lobe or lower brush tail: seat inferred medial root strictly
          // at the local 3D cross-section centerline (~48% of local occupied hair chord thickness) — NEVER across open neck air!
          const localChord = probeLocalHairThickness(
            s.px,
            s.py,
            s.pz,
            -s.pnx,
            -s.pny,
            -s.pnz,
            0.13
          );
          const lockSpineDepth = THREE.MathUtils.clamp(
            localChord * 0.48,
            0.0045,
            0.055
          );
          rx = s.px - s.pnx * lockSpineDepth;
          ry = s.py - s.pny * lockSpineDepth;
          rz = s.pz - s.pnz * lockSpineDepth;
        } else if (isDrapedLowerLock) {
          const lockSpineDepth = 0.008 + 0.015 * seamFactor;
          rx = s.px - s.pnx * lockSpineDepth;
          ry = s.py - s.pny * lockSpineDepth;
          rz = s.pz - s.pnz * lockSpineDepth;
        } else {
          const dx = s.px - cranCx;
          const dy = s.py - cranCy;
          const dz = s.pz - cranCz;
          const q = Math.hypot(dx / cranRx, dy / cranRy, dz / cranRz) || 1;

          if (q > 1.0) {
            const coreX = cranCx + dx / q;
            const coreY = cranCy + dy / q;
            const coreZ = cranCz + dz / q;
            const dCore = Math.hypot(
              s.px - coreX,
              s.py - coreY,
              s.pz - coreZ
            );
            const maxDepth =
              resolvedHairstyle === 'longFemale' ? 0.095 : 0.135;
            const clampedDepth = Math.min(maxDepth, dCore);

            const dirCoreX = (coreX - s.px) / (dCore || 1);
            const dirCoreY = (coreY - s.py) / (dCore || 1);
            const dirCoreZ = (coreZ - s.pz) / (dCore || 1);

            let inX = dirCoreX * 0.72 - s.pnx * 0.28;
            let inY = dirCoreY * 0.72 - s.pny * 0.28;
            let inZ = dirCoreZ * 0.72 - s.pnz * 0.28;
            const inLen = Math.hypot(inX, inY, inZ) || 1;
            inX /= inLen;
            inY /= inLen;
            inZ /= inLen;

            const finalDepth = 0.0035 + clampedDepth * seamFactor;
            rx = s.px + inX * finalDepth;
            ry = s.py + inY * finalDepth;
            rz = s.pz + inZ * finalDepth;
          } else {
            const shallowDepth = 0.004 + 0.0075 * seamFactor;
            rx = s.px - s.pnx * shallowDepth;
            ry = s.py - s.pny * shallowDepth;
            rz = s.pz - s.pnz * shallowDepth;
          }
        }

        const ex = s.px - rx;
        const ey = s.py - ry;
        const ez = s.pz - rz;
        const eDist = Math.hypot(ex, ey, ez);
        if (eDist > 1e-5) {
          enx = ex / eDist;
          eny = ey / eDist;
          enz = ez / eDist;
        }

        // Orient BOTH unoriented 3D curvature ridge `s.fg` and 2D UV painted streak `s.ft` into the Cranial Polarity hemisphere
        let rfx = s.fgx;
        let rfy = s.fgy;
        let rfz = s.fgz;
        if (rfx * pcx + rfy * pcy + rfz * pcz < 0) {
          rfx = -rfx;
          rfy = -rfy;
          rfz = -rfz;
        }
        let uvx = s.ftx;
        let uvy = s.fty;
        let uvz = s.ftz;
        if (uvx * pcx + uvy * pcy + uvz * pcz < 0) {
          uvx = -uvx;
          uvy = -uvy;
          uvz = -uvz;
        }

        const sideSign = s.px >= noseX ? 1 : -1;
        const absDx = Math.abs(s.px - noseX);
        const hasSideEar =
          sideSign >= 0
            ? (semantics.hasExposedRightEar ?? true)
            : (semantics.hasExposedLeftEar ?? true);
        const earTuckZoneAlpha =
          hasSideEar && !isDrapedLowerLock
            ? smoothstep(cranRx * 0.44, cranRx * 0.68, absDx) *
              smoothstep(earCy - faceUnit * 0.1, earCy + faceUnit * 0.05, s.py) *
              (1 -
                smoothstep(
                  foreheadHairlineY + faceUnit * 0.02,
                  foreheadHairlineY + faceUnit * 0.2,
                  s.py
                )) *
              (1 -
                smoothstep(
                  noseZ - faceUnit * 0.48,
                  noseZ - faceUnit * 0.34,
                  s.pz
                )) *
              smoothstep(earCz - earRz * 2.0, earCz - earRz * 0.45, s.pz)
            : 0;

        let polarityBlend: number;
        if (
          semantics.isCustomRootPoints &&
          semantics.hairRootPoints.length > 0
        ) {
          polarityBlend = 0.78;
          const roots = semantics.hairRootPoints;
          let minDist = Infinity;
          let nearRx = roots[0][0];
          let nearRy = roots[0][1];
          let nearRz = roots[0][2];
          for (let k = 0; k < roots.length; k++) {
            const rpt = roots[k];
            const d = Math.hypot(
              s.px - rpt[0],
              s.py - rpt[1],
              s.pz - rpt[2]
            );
            if (d < minDist) {
              minDist = d;
              nearRx = rpt[0];
              nearRy = rpt[1];
              nearRz = rpt[2];
            }
          }
          const rootBias = (1 - smoothstep(0.02, 0.22, minDist)) * 0.45;
          if (rootBias > 0.005) {
            rx = rx * (1 - rootBias) + nearRx * rootBias;
            ry = ry * (1 - rootBias) + nearRy * rootBias;
            rz = rz * (1 - rootBias) + nearRz * rootBias;
          }
        } else if (resolvedHairstyle === 'shortMedium') {
          // Preserve 82% of true 3D sculpted wave ridges on crown & lateral swoops while enforcing behind-ear temple sweep
          // and a localized anterior hairline anti-bangs guard so frontal roots never droop onto the forehead
          const baseShortPol = 0.18 + 0.48 * earTuckZoneAlpha * templeFill;
          let frontalAntiBangs = 0;
          if (
            s.pz > cranCz + cranRz * 0.30 &&
            s.py < foreheadHairlineY + faceUnit * 0.08 &&
            absDx < cranRx * 0.68 &&
            rfy < -0.06 &&
            rfz > 0.10
          ) {
            const frontRim =
              smoothstep(cranCz + cranRz * 0.30, cranCz + cranRz * 0.72, s.pz) *
              (1 -
                smoothstep(
                  foreheadHairlineY - faceUnit * 0.02,
                  foreheadHairlineY + faceUnit * 0.08,
                  s.py
                )) *
              (1 - smoothstep(cranRx * 0.48, cranRx * 0.68, absDx));
            const droopSeverity = smoothstep(0.06, 0.38, -rfy * 0.6 + rfz * 0.5);
            frontalAntiBangs = frontRim * droopSeverity * 0.62;
          }
          polarityBlend = Math.min(0.84, baseShortPol + frontalAntiBangs);
        } else {
          // Preserve 94% of sculpted S-locks on free/lower hair, while guiding smooth temple dome behind the ear
          const basePol = isDrapedLowerLock ? 0.06 : 0.18;
          polarityBlend = Math.min(
            0.86,
            basePol + 0.66 * earTuckZoneAlpha * templeFill
          );
        }

        const uvStreakAssist = earTuckZoneAlpha * 0.34 * templeFill;
        const surfX = rfx * (1 - uvStreakAssist) + uvx * uvStreakAssist;
        const surfY = rfy * (1 - uvStreakAssist) + uvy * uvStreakAssist;
        const surfZ = rfz * (1 - uvStreakAssist) + uvz * uvStreakAssist;

        let combX = pcx * polarityBlend + surfX * (1 - polarityBlend);
        let combY = pcy * polarityBlend + surfY * (1 - polarityBlend);
        let combZ = pcz * polarityBlend + surfZ * (1 - polarityBlend);
        const cDotN = combX * s.pnx + combY * s.pny + combZ * s.pnz;
        combX -= cDotN * s.pnx;
        combY -= cDotN * s.pny;
        combZ -= cDotN * s.pnz;
        const cLen = Math.hypot(combX, combY, combZ);
        if (cLen > 1e-5) {
          fx = combX / cLen;
          fy = combY / cLen;
          fz = combZ / cLen;
        } else {
          fx = pcx;
          fy = pcy;
          fz = pcz;
        }

        lengthScale = 1.0;
        spawnWeight = 1.0;
      }
    }

    const depth = Math.hypot(s.px - rx, s.py - ry, s.pz - rz);
    inferredRootPositions[i * 3] = rx;
    inferredRootPositions[i * 3 + 1] = ry;
    inferredRootPositions[i * 3 + 2] = rz;

    inferredRootNormals[i * 3] = enx;
    inferredRootNormals[i * 3 + 1] = eny;
    inferredRootNormals[i * 3 + 2] = enz;

    inferredRootDepths[i] = depth;
    sampleLengthScales[i] = lengthScale;

    sampleFlowDirections[i * 3] = fx;
    sampleFlowDirections[i * 3 + 1] = fy;
    sampleFlowDirections[i * 3 + 2] = fz;

    runningArea += s.area * spawnWeight;
    cumulativeArea[i] = runningArea;
  }

  // Topological Welded-Vertex Flow Smoothing over Cranial Scalp (`groupId === 0`, `py >= chinY`)
  // Eliminates residual curl-slope reversals while preserving crisp parting discontinuities
  const WN = weldedPositions.length / 3;
  if (WN > 0 && N > 0) {
    const vCounts = new Uint32Array(WN);
    for (let i = 0; i < N; i++) {
      if (sampleGroupIds[i] !== 0) continue;
      const t = activeSampleIndices[i];
      if (samples[t].py < chinY) continue;
      vCounts[triWeldedIndices[t * 3]]++;
      vCounts[triWeldedIndices[t * 3 + 1]]++;
      vCounts[triWeldedIndices[t * 3 + 2]]++;
    }
    const vOffsets = new Uint32Array(WN + 1);
    for (let w = 0; w < WN; w++) vOffsets[w + 1] = vOffsets[w] + vCounts[w];
    if (vOffsets[WN] > 0) {
      const vActivePos = new Uint32Array(vOffsets[WN]);
      vCounts.fill(0);
      for (let i = 0; i < N; i++) {
        if (sampleGroupIds[i] !== 0) continue;
        const t = activeSampleIndices[i];
        if (samples[t].py < chinY) continue;
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[t * 3 + k];
          vActivePos[vOffsets[w] + vCounts[w]++] = i;
        }
      }

      const smoothPasses = 2;
      const scratchFlow = new Float32Array(N * 3);
      for (let pass = 0; pass < smoothPasses; pass++) {
        scratchFlow.set(sampleFlowDirections);
        for (let i = 0; i < N; i++) {
          if (sampleGroupIds[i] !== 0) continue;
          const t = activeSampleIndices[i];
          const s = samples[t];
          if (s.py < chinY) continue;

          const pcx = cranialPolarityDirections[i * 3];
          const pcy = cranialPolarityDirections[i * 3 + 1];
          const pcz = cranialPolarityDirections[i * 3 + 2];

          let sx = sampleFlowDirections[i * 3] * 2.0;
          let sy = sampleFlowDirections[i * 3 + 1] * 2.0;
          let sz = sampleFlowDirections[i * 3 + 2] * 2.0;

          for (let k = 0; k < 3; k++) {
            const w = triWeldedIndices[t * 3 + k];
            for (let ptr = vOffsets[w]; ptr < vOffsets[w + 1]; ptr++) {
              const nb = vActivePos[ptr];
              if (nb === i) continue;
              const snb = samples[activeSampleIndices[nb]];
              const nDot =
                s.pnx * snb.pnx + s.pny * snb.pny + s.pnz * snb.pnz;
              if (nDot < 0.42) continue;
              const npcDot =
                pcx * cranialPolarityDirections[nb * 3] +
                pcy * cranialPolarityDirections[nb * 3 + 1] +
                pcz * cranialPolarityDirections[nb * 3 + 2];
              if (npcDot < 0.15) continue;
              const wNb = npcDot * nDot;
              sx += sampleFlowDirections[nb * 3] * wNb;
              sy += sampleFlowDirections[nb * 3 + 1] * wNb;
              sz += sampleFlowDirections[nb * 3 + 2] * wNb;
            }
          }

          const sdn = sx * s.pnx + sy * s.pny + sz * s.pnz;
          sx -= sdn * s.pnx;
          sy -= sdn * s.pny;
          sz -= sdn * s.pnz;
          const sl = Math.hypot(sx, sy, sz);
          if (sl > 1e-5) {
            let nfx = sx / sl;
            let nfy = sy / sl;
            let nfz = sz / sl;
            if (nfx * pcx + nfy * pcy + nfz * pcz < 0) {
              nfx = -nfx;
              nfy = -nfy;
              nfz = -nfz;
            }
            scratchFlow[i * 3] = nfx;
            scratchFlow[i * 3 + 1] = nfy;
            scratchFlow[i * 3 + 2] = nfz;
          }
        }
        sampleFlowDirections.set(scratchFlow);
      }
    }
  }

  // Stage C: 5-Pass Welded-Mesh Geodesic Chromaticity Inpainting (Interior Hair -> Chroma Boundary)
  // Propagates clean interior hair hue/chromaticity outward into chroma-adjacent boundary rings
  // (scalp hairlines, temples, ear cutouts, mustache wings, beard borders) while preserving local
  // sculptural shading luminance so multi-toned highlights remain crisp with 0% olive/green fringe!
  if (despillStrength > 0.001 && N > 0) {
    const WN_COL = surface.weldedPositions.length / 3;
    const vCounts = new Uint32Array(WN_COL);
    for (let i = 0; i < N; i++) {
      const t = activeSampleIndices[i];
      vCounts[surface.triWeldedIndices[t * 3]]++;
      vCounts[surface.triWeldedIndices[t * 3 + 1]]++;
      vCounts[surface.triWeldedIndices[t * 3 + 2]]++;
    }
    const vOffsets = new Uint32Array(WN_COL + 1);
    for (let w = 0; w < WN_COL; w++) {
      vOffsets[w + 1] = vOffsets[w] + vCounts[w];
    }
    const vActiveList = new Uint32Array(vOffsets[WN_COL]);
    vCounts.fill(0);
    for (let i = 0; i < N; i++) {
      const t = activeSampleIndices[i];
      for (let k = 0; k < 3; k++) {
        const w = surface.triWeldedIndices[t * 3 + k];
        vActiveList[vOffsets[w] + vCounts[w]++] = i;
      }
    }

    // Separate local shading luminance from normalized chromaticity (R/L, G/L, B/L)
    const baseLuma = new Float32Array(N);
    let chromCur = new Float32Array(N * 3);
    let chromNext = new Float32Array(N * 3);
    let confCur = new Float32Array(sampleColorConf);
    let confNext = new Float32Array(N);

    const refChromaR = refR / refLuma;
    const refChromaG = refG / refLuma;
    const refChromaB = refB / refLuma;

    for (let i = 0; i < N; i++) {
      const r = sampleCleanColors[i * 3];
      const g = sampleCleanColors[i * 3 + 1];
      const b = sampleCleanColors[i * 3 + 2];
      // Clamp extreme neon-green luma spikes on low-confidence boundary faces so bleached tips don't appear
      let L = Math.max(0.008, 0.34 * r + 0.48 * g + 0.18 * b);
      if (confCur[i] < 0.35) {
        const clampedL = THREE.MathUtils.clamp(L, refLuma * 0.42, refLuma * 1.42);
        L = L * confCur[i] + clampedL * (1 - confCur[i]);
      }
      baseLuma[i] = L;
      chromCur[i * 3] = r / L;
      chromCur[i * 3 + 1] = g / L;
      chromCur[i * 3 + 2] = b / L;
    }

    for (let pass = 0; pass < 5; pass++) {
      for (let i = 0; i < N; i++) {
        const cSelf = confCur[i];
        const gid = sampleGroupIds[i];
        if (cSelf >= 0.88 || gid === 3 || gid === 4) {
          chromNext[i * 3] = chromCur[i * 3];
          chromNext[i * 3 + 1] = chromCur[i * 3 + 1];
          chromNext[i * 3 + 2] = chromCur[i * 3 + 2];
          confNext[i] = cSelf;
          continue;
        }

        const selfW = cSelf * 1.6 + 0.02;
        let sr = chromCur[i * 3] * selfW;
        let sg = chromCur[i * 3 + 1] * selfW;
        let sb = chromCur[i * 3 + 2] * selfW;
        let sw = selfW;
        let maxNbConf = cSelf;

        const t = activeSampleIndices[i];
        for (let k = 0; k < 3; k++) {
          const w = surface.triWeldedIndices[t * 3 + k];
          const start = vOffsets[w];
          const end = vOffsets[w + 1];
          for (let p = start; p < end; p++) {
            const nb = vActiveList[p];
            if (nb === i || sampleGroupIds[nb] !== gid) continue;
            const cNb = confCur[nb];
            const nw = cNb * cNb + 0.015;
            sr += chromCur[nb * 3] * nw;
            sg += chromCur[nb * 3 + 1] * nw;
            sb += chromCur[nb * 3 + 2] * nw;
            sw += nw;
            if (cNb > maxNbConf) maxNbConf = cNb;
          }
        }

        chromNext[i * 3] = sr / sw;
        chromNext[i * 3 + 1] = sg / sw;
        chromNext[i * 3 + 2] = sb / sw;
        confNext[i] = Math.min(0.95, cSelf * 0.35 + maxNbConf * 0.65);
      }

      const tmpC = chromCur;
      chromCur = chromNext;
      chromNext = tmpC;
      const tmpConf = confCur;
      confCur = confNext;
      confNext = tmpConf;
    }

    for (let i = 0; i < N; i++) {
      const gid = sampleGroupIds[i];
      if (gid === 3 || gid === 4) continue;
      let chrR = chromCur[i * 3];
      let chrG = chromCur[i * 3 + 1];
      let chrB = chromCur[i * 3 + 2];

      // Fallback anchor to `referenceHairPigment` chromaticity on isolated islands (e.g. small mustache wing)
      // if local neighborhood confidence remained low after 5 geodesic passes
      const residFallback =
        THREE.MathUtils.clamp(1 - confCur[i] * 1.25, 0, 0.85) * despillStrength;
      if (residFallback > 0.01) {
        chrR = chrR * (1 - residFallback) + refChromaR * residFallback;
        chrG = chrG * (1 - residFallback) + refChromaG * residFallback;
        chrB = chrB * (1 - residFallback) + refChromaB * residFallback;
      }

      const maxChrG = (0.52 * chrR + 0.48 * chrB) * refMelaninGRatio;
      if (chrG > maxChrG) {
        chrG = chrG * (1 - despillStrength) + maxChrG * despillStrength;
      }

      const normL = Math.max(1e-4, 0.34 * chrR + 0.48 * chrG + 0.18 * chrB);
      const scale = baseLuma[i] / normL;
      const cleanR = chrR * scale;
      const cleanG = chrG * scale;
      const cleanB = chrB * scale;

      const rawR = rawActiveColors[i * 3];
      const rawG = rawActiveColors[i * 3 + 1];
      const rawB = rawActiveColors[i * 3 + 2];
      const applyMix =
        sampleColorConf[i] < 0.96 ? despillStrength : despillStrength * 0.5;

      sampleCleanColors[i * 3] = rawR * (1 - applyMix) + cleanR * applyMix;
      sampleCleanColors[i * 3 + 1] = rawG * (1 - applyMix) + cleanG * applyMix;
      sampleCleanColors[i * 3 + 2] = rawB * (1 - applyMix) + cleanB * applyMix;
    }
  }

  // Stage 3b: Extract Flow-Directed Macro-Locks strictly over outer sculpted scalp hair (`groupId = 0`, non-dermal)
  // (Dermal underlayer triangles grow dedicated anatomical imbricated follicular-unit strands in Stage 4!)
  const scalpOnlyMask = new Uint8Array(totalTriangles);
  for (let t = 0; t < totalTriangles; t++) {
    if (triangleZoneIds[t] === 0 && dermalUnderlayerMask[t] === 0) {
      scalpOnlyMask[t] = 1;
    }
  }

  const macroLocks = extractMacroLocks(
    surface,
    semantics,
    activeSampleIndices,
    sampleGroupIds,
    inferredRootPositions,
    sampleCleanColors,
    sampleFlowDirections,
    scalpOnlyMask,
    cranialPolarityDirections,
    dermalUnderlayerMask,
    templeFill,
    cuffAnchors,
    detachedHairMask,
    isEmptyExteriorAirBetween
  );

  // Build Fast Zero-GC 3D Bare Mannequin Skin & Exposed Ear Pinna Clearance Index
  // Guarantees scalp hair strands NEVER pierce the forehead, temple, cheek, neck, or exposed ear cartilage!
  const skinTriIndices: number[] = [];
  for (let t = 0; t < totalTriangles; t++) {
    const zId = triangleZoneIds[t];
    if (zId === -1 || zId === 3 || zId === 4) {
      skinTriIndices.push(t);
    }
  }
  const skinTriArr = new Uint32Array(skinTriIndices);
  const skinCount = skinTriArr.length;
  const skinCellSize = 0.042;
  const SKIN_BUCKETS = 8192;
  const SKIN_MASK = SKIN_BUCKETS - 1;
  const hashSkinCell = (ix: number, iy: number, iz: number): number =>
    (Math.imul(ix, 73856093) ^
      Math.imul(iy, 19349663) ^
      Math.imul(iz, 83492791)) &
    SKIN_MASK;
  const skinCellHead = new Int32Array(SKIN_BUCKETS).fill(-1);
  const skinCellNext = new Int32Array(skinCount).fill(-1);
  for (let si = 0; si < skinCount; si++) {
    const s = samples[skinTriArr[si]];
    const h = hashSkinCell(
      Math.floor(s.px / skinCellSize),
      Math.floor(s.py / skinCellSize),
      Math.floor(s.pz / skinCellSize)
    );
    skinCellNext[si] = skinCellHead[h];
    skinCellHead[h] = si;
  }

  const projectOutsideMannequinSkin = (
    x: number,
    y: number,
    z: number,
    clearance: number,
    outPt: Float32Array,
    isAboveEarRoot = false
  ): boolean => {
    let px = x;
    let py = y;
    let pz = z;
    let adjusted = false;

    // 1. Side-aware 3D Exposed Ear Pinna Contour & Retro-Auricular Groove Wrapping
    const sideSign = px >= noseX ? 1 : -1;
    const hasSideEar =
      sideSign >= 0
        ? (semantics.hasExposedRightEar ?? true)
        : (semantics.hasExposedLeftEar ?? true);
    if (hasSideEar) {
      const prof = sideSign >= 0 ? rightEarProfile : leftEarProfile;
      const absDx = Math.abs(px - noseX);

      if (prof && prof.valid) {
        const rearLimit = prof.rearZ - clearance - 0.003;
        const frontLimit = prof.frontZ + clearance + 0.003;
        if (pz >= rearLimit && pz <= frontLimit) {
          const bf = THREE.MathUtils.clamp(
            (pz - prof.zMin) * prof.invZSpan * prof.bins - 0.5,
            0,
            prof.bins - 1
          );
          const b0 = Math.floor(bf);
          const b1 = Math.min(prof.bins - 1, b0 + 1);
          const tB = bf - b0;
          const invB = 1 - tB;

          const pTopY = prof.topY[b0] * invB + prof.topY[b1] * tB;
          const pBotY = prof.botY[b0] * invB + prof.botY[b1] * tB;
          const pMaxX = prof.maxX[b0] * invB + prof.maxX[b1] * tB;
          const pSulcusX = prof.sulcusX[b0] * invB + prof.sulcusX[b1] * tB;

          // Respect hair already tucked medially inside the retro-auricular groove behind the ear attachment!
          const inRetroGrooveZ = pz < earCz + earRz * 0.36;
          const isTuckedInRetroGroove = inRetroGrooveZ && absDx <= pSulcusX;

          if (
            !isTuckedInRetroGroove &&
            absDx > pSulcusX &&
            absDx <= pMaxX + clearance + 0.012
          ) {
            const reqTopY = pTopY + clearance + 0.0024;
            const reqBotY = pBotY - clearance - 0.002;
            if (py < reqTopY && py > reqBotY) {
              const lateralGate =
                1 -
                smoothstep(
                  pMaxX + clearance,
                  pMaxX + clearance + 0.012,
                  absDx
                );
              if (lateralGate > 0.005) {
                const dUp = reqTopY - py;
                const dBack = pz - rearLimit;
                const dFront = frontLimit - pz;
                const dTuckMedial = absDx - (pSulcusX - 0.0006);

                if (
                  inRetroGrooveZ &&
                  dTuckMedial <= 0.012 &&
                  dTuckMedial < dUp * 0.65
                ) {
                  // Point is just 1–12 mm lateral to the retro-auricular sulcus behind the ear attachment:
                  // tuck smoothly medially into the retro-auricular groove instead of jumping +10 cm upward!
                  px = noseX + sideSign * (absDx - dTuckMedial * lateralGate);
                  adjusted = true;
                } else if (
                  pz > earCz + earRz * 0.24 &&
                  dFront < dUp * 0.95 &&
                  dFront <= 0.022
                ) {
                  // Anterior sideburn tendril right at the front tragus edge: step cleanly forward (+Z)
                  pz += dFront * lateralGate;
                  adjusted = true;
                } else if (
                  (isAboveEarRoot || py >= earCy - earRy * 0.24) &&
                  !(pz < earCz - earRz * 0.24 && dBack < dUp * 1.18)
                ) {
                  // Smoothly trace OVER the rounded upper helix contour `pTopY(z)`
                  const medialRamp = inRetroGrooveZ
                    ? smoothstep(pSulcusX, pSulcusX + 0.007, absDx)
                    : 1.0;
                  const g = lateralGate * medialRamp;
                  py += dUp * g;
                  pz -= Math.min(0.0045, dUp * 0.24) * g;
                  adjusted = true;
                } else {
                  // Behind the upper helix apex: wrap cleanly BEHIND the posterior ear margin into the retro-auricular column
                  pz -= dBack * lateralGate;
                  if (absDx > pSulcusX + 0.006) {
                    const tuckIn =
                      Math.min(0.009, (absDx - (pSulcusX + 0.004)) * 0.4) *
                      lateralGate;
                    px = noseX + sideSign * (absDx - tuckIn);
                  }
                  adjusted = true;
                }
              }
            }
          }
        }
      } else {
        // Analytical fallback when no chroma ear profile was measured
        const rxE = earRx * 1.15 + clearance;
        const ryE = earRy * 1.08 + clearance;
        const rzE = earRz * 1.06 + clearance;
        const eqx = (absDx - earCx) / rxE;
        const eqy = (py - earCy) / ryE;
        const eqz = (pz - earCz) / rzE;
        const isInGroove = pz < earCz + earRz * 0.35 && eqx < -0.42;
        const qEar = Math.hypot(Math.max(0, eqx), eqy, eqz);
        if (!isInGroove && eqx > -0.45 && qEar < 1.0) {
          let dyDir = eqy;
          let dzDir = eqz;
          if (isAboveEarRoot || dyDir >= -0.22) {
            if (dzDir > -0.18) {
              dyDir = Math.max(0.52, dyDir);
              dzDir -= 0.38;
            } else {
              dzDir = Math.min(-0.52, dzDir);
            }
          } else if (Math.hypot(dyDir, dzDir) < 0.15) {
            dzDir = -0.88;
            dyDir = 0.45;
          }
          const yzLen = Math.hypot(dyDir, dzDir) || 1;
          const push = 1.03 / yzLen;
          py = earCy + dyDir * push * ryE;
          pz = earCz + dzDir * push * rzE;
          adjusted = true;
        }
      }
    }

    // 2. Exact Bare Mannequin Skin Surface Half-Space Repulsion (forehead, glabella, temples, cheeks, jaw, neck)
    if (skinCount > 0) {
      const gx = Math.floor(px / skinCellSize);
      const gy = Math.floor(py / skinCellSize);
      const gz = Math.floor(pz / skinCellSize);
      let bestSi = -1;
      let bestD2 = 0.038 * 0.038;
      let bestQx = 0;
      let bestQy = 0;
      let bestQz = 0;

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            let si = skinCellHead[hashSkinCell(gx + dx, gy + dy, gz + dz)];
            while (si !== -1) {
              const s = samples[skinTriArr[si]];
              // Closest point on skin triangle (A, B, C)
              const abx = s.bx - s.ax,
                aby = s.by - s.ay,
                abz = s.bz - s.az;
              const acx = s.cx - s.ax,
                acy = s.cy - s.ay,
                acz = s.cz - s.az;
              const apx = px - s.ax,
                apy = py - s.ay,
                apz = pz - s.az;
              const d1 = abx * apx + aby * apy + abz * apz;
              const d2 = acx * apx + acy * apy + acz * apz;
              let qx: number, qy: number, qz: number;
              if (d1 <= 0 && d2 <= 0) {
                qx = s.ax;
                qy = s.ay;
                qz = s.az;
              } else {
                const bpx = px - s.bx,
                  bpy = py - s.by,
                  bpz = pz - s.bz;
                const d3 = abx * bpx + aby * bpy + abz * bpz;
                const d4 = acx * bpx + acy * bpy + acz * bpz;
                if (d3 >= 0 && d4 <= d3) {
                  qx = s.bx;
                  qy = s.by;
                  qz = s.bz;
                } else {
                  const vc = d1 * d4 - d3 * d2;
                  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
                    const v = d1 / (d1 - d3 || 1);
                    qx = s.ax + v * abx;
                    qy = s.ay + v * aby;
                    qz = s.az + v * abz;
                  } else {
                    const cpx = px - s.cx,
                      cpy = py - s.cy,
                      cpz = pz - s.cz;
                    const d5 = abx * cpx + aby * cpy + abz * cpz;
                    const d6 = acx * cpx + acy * cpy + acz * cpz;
                    if (d6 >= 0 && d5 <= d6) {
                      qx = s.cx;
                      qy = s.cy;
                      qz = s.cz;
                    } else {
                      const vb = d5 * d2 - d1 * d6;
                      if (vb <= 0 && d2 >= 0 && d6 <= 0) {
                        const w = d2 / (d2 - d6 || 1);
                        qx = s.ax + w * acx;
                        qy = s.ay + w * acy;
                        qz = s.az + w * acz;
                      } else {
                        const va = d3 * d6 - d5 * d4;
                        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
                          const w = (d4 - d3) / (d4 - d3 + (d5 - d6) || 1);
                          qx = s.bx + w * (s.cx - s.bx);
                          qy = s.by + w * (s.cy - s.by);
                          qz = s.bz + w * (s.cz - s.bz);
                        } else {
                          const denom = 1 / (va + vb + vc || 1);
                          const v = vb * denom;
                          const w = vc * denom;
                          qx = s.ax + abx * v + acx * w;
                          qy = s.ay + aby * v + acy * w;
                          qz = s.az + abz * v + acz * w;
                        }
                      }
                    }
                  }
                }
              }
              const rdx = px - qx;
              const rdy = py - qy;
              const rdz = pz - qz;
              const dist2 = rdx * rdx + rdy * rdy + rdz * rdz;
              if (dist2 < bestD2) {
                bestD2 = dist2;
                bestSi = si;
                bestQx = qx;
                bestQy = qy;
                bestQz = qz;
              }
              si = skinCellNext[si];
            }
          }
        }
      }

      if (bestSi !== -1) {
        const sSkin = samples[skinTriArr[bestSi]];
        const rdx = px - bestQx;
        const rdy = py - bestQy;
        const rdz = pz - bestQz;
        const signed =
          rdx * sSkin.pnx + rdy * sSkin.pny + rdz * sSkin.pnz;
        const tangSq = Math.max(0, bestD2 - signed * signed);
        // Tight 4.8 mm seam fade at upper cranial hairlines (`py >= browY`), wider 2.2 cm triangle-edge seal on face/jaw/neck/chest
        const maxTang = py < browY ? 0.022 : 0.0048;
        if (
          tangSq <= maxTang * maxTang &&
          signed < clearance &&
          signed > -0.038
        ) {
          const edgeFade = 1 - Math.sqrt(tangSq) / maxTang;
          const minPushFactor = py < browY ? 0.85 : 0.35;
          const push =
            (clearance - signed) *
            Math.min(1, minPushFactor + (1 - minPushFactor + 0.2) * edgeFade);
          px += sSkin.pnx * push;
          py += sSkin.pny * push;
          pz += sSkin.pnz * push;
          adjusted = true;
        }
      }
    }

    outPt[0] = px;
    outPt[1] = py;
    outPt[2] = pz;
    return adjusted;
  };

  // Build Zone-Tagged O(1) 3D Spatial Hash Grid
  const cellSize = 0.055;
  const spatialGrid = new Map<number, number[]>();
  const stride = Math.max(1, Math.floor(N / 16000));

  for (let i = 0; i < N; i += stride) {
    const s = samples[activeSampleIndices[i]];
    const key = hashCell(
      Math.floor(s.px / cellSize),
      Math.floor(s.py / cellSize),
      Math.floor(s.pz / cellSize)
    );
    let bucket = spatialGrid.get(key);
    if (!bucket) {
      bucket = [];
      spatialGrid.set(key, bucket);
    }
    if (bucket.length < 28 || sampleGroupIds[i] !== 0) {
      bucket.push(i);
    }
  }
  if (stride > 1) {
    for (let i = 0; i < N; i++) {
      if (sampleGroupIds[i] === 0 || i % stride === 0) continue;
      const s = samples[activeSampleIndices[i]];
      const key = hashCell(
        Math.floor(s.px / cellSize),
        Math.floor(s.py / cellSize),
        Math.floor(s.pz / cellSize)
      );
      let bucket = spatialGrid.get(key);
      if (!bucket) {
        bucket = [];
        spatialGrid.set(key, bucket);
      }
      if (bucket.length < 36) bucket.push(i);
    }
  }

  const queryNearestSurface = (
    x: number,
    y: number,
    z: number,
    out: NearestSurfaceQuery,
    preferredGroupId?: number
  ): boolean => {
    const cx = Math.floor(x / cellSize);
    const cy = Math.floor(y / cellSize);
    const cz = Math.floor(z / cellSize);

    let bestActivePos = -1;
    let bestDistSq = Infinity;
    const filterGroup = preferredGroupId !== undefined;

    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const bucket = spatialGrid.get(hashCell(cx + dx, cy + dy, cz + dz));
          if (!bucket) continue;
          for (let i = 0; i < bucket.length; i++) {
            const aPos = bucket[i];
            if (filterGroup && sampleGroupIds[aPos] !== preferredGroupId) {
              continue;
            }
            const s = samples[activeSampleIndices[aPos]];
            const ddx = x - s.px;
            const ddy = y - s.py;
            const ddz = z - s.pz;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 < bestDistSq) {
              bestDistSq = d2;
              bestActivePos = aPos;
            }
          }
        }
      }
    }

    if (bestActivePos === -1) {
      for (let dz = -2; dz <= 2; dz += 2) {
        for (let dy = -2; dy <= 2; dy += 2) {
          for (let dx = -2; dx <= 2; dx += 2) {
            const bucket = spatialGrid.get(hashCell(cx + dx, cy + dy, cz + dz));
            if (!bucket) continue;
            for (let i = 0; i < bucket.length; i++) {
              const aPos = bucket[i];
              if (filterGroup && sampleGroupIds[aPos] !== preferredGroupId) {
                continue;
              }
              const s = samples[activeSampleIndices[aPos]];
              const ddx = x - s.px;
              const ddy = y - s.py;
              const ddz = z - s.pz;
              const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
              if (d2 < bestDistSq) {
                bestDistSq = d2;
                bestActivePos = aPos;
              }
            }
          }
        }
      }
    }

    if (bestActivePos === -1) return false;
    const hitTriIdx = activeSampleIndices[bestActivePos];
    const hit = samples[hitTriIdx];
    const sfx = sampleFlowDirections[bestActivePos * 3];
    const sfy = sampleFlowDirections[bestActivePos * 3 + 1];
    const sfz = sampleFlowDirections[bestActivePos * 3 + 2];

    out.px = hit.px;
    out.py = hit.py;
    out.pz = hit.pz;
    out.pnx = hit.pnx;
    out.pny = hit.pny;
    out.pnz = hit.pnz;
    out.fgx = sfx;
    out.fgy = sfy;
    out.fgz = sfz;

    if (
      sampleGroupIds[bestActivePos] === 0 &&
      dermalUnderlayerMask[hitTriIdx] === 0
    ) {
      // Orient 2D UV Sobel tangent strictly into the solved unidirectional cranial flow hemisphere
      const uvSign =
        hit.ftx * sfx + hit.fty * sfy + hit.ftz * sfz < 0 ? -1 : 1;
      out.ftx = hit.ftx * uvSign;
      out.fty = hit.fty * uvSign;
      out.ftz = hit.ftz * uvSign;
    } else {
      out.ftx = sfx;
      out.fty = sfy;
      out.ftz = sfz;
    }

    out.cr = sampleCleanColors[bestActivePos * 3];
    out.cg = sampleCleanColors[bestActivePos * 3 + 1];
    out.cb = sampleCleanColors[bestActivePos * 3 + 2];
    out.cavity = hit.cavity;
    out.distSq = bestDistSq;
    out.groupId = sampleGroupIds[bestActivePos];
    return true;
  };

  /**
   * Builds the dark matte studio reference head/face mannequin (`Контур лица` / `Вся подложка`).
   * Note: Skin-flush zones `stubble (3)`, `eyebrows (4)`, AND `dermalUnderlayerMask` sit directly on
   * anatomical head/temple skin, so `faceOnly` preserves 100% of their skin triangles without holes!
   */
  const buildBaseMannequinGeometry = (options?: {
    includeHairUnderCap?: boolean;
  }): THREE.BufferGeometry => {
    const includeFullHairCap = options?.includeHairUnderCap ?? true;

    const triToActivePos = includeFullHairCap
      ? new Int32Array(totalTriangles).fill(-1)
      : null;
    if (triToActivePos) {
      for (let i = 0; i < N; i++) {
        triToActivePos[activeSampleIndices[i]] = i;
      }
    }

    const isRigidAccessoryTriangle = (t: number): boolean =>
      triangleZoneIds[t] === -2 || accessoryTriangleMask[t] === 1;

    const isSkinSurfaceTriangle = (t: number): boolean => {
      const zId = triangleZoneIds[t];
      return (
        (zId === -1 && mannequinFacialBevelMask[t] === 0) ||
        zId === 3 ||
        zId === 4 ||
        dermalUnderlayerMask[t] === 1
      );
    };

    const isReconstructedFacialDermisTriangle = (t: number): boolean => {
      if (!hasFacialSculptTris) return false;
      const zId = triangleZoneIds[t];
      return (
        (zId === 1 || zId === 2 || mannequinFacialBevelMask[t] === 1) &&
        dermalUnderlayerMask[t] === 0
      );
    };

    const shouldEmitTriangle = (t: number): boolean => {
      if (
        isRigidAccessoryTriangle(t) ||
        isSkinSurfaceTriangle(t) ||
        isReconstructedFacialDermisTriangle(t)
      ) {
        return true;
      }
      return includeFullHairCap;
    };

    let emittedTris = 0;
    for (let t = 0; t < totalTriangles; t++) {
      if (shouldEmitTriangle(t)) emittedTris++;
    }

    const posOut = new Float32Array(emittedTris * 9);
    const normOut = new Float32Array(emittedTris * 9);
    const colOut = new Float32Array(emittedTris * 9);

    const clayR = 0.026,
      clayG = 0.029,
      clayB = 0.035;

    let ptr = 0;
    for (let t = 0; t < totalTriangles; t++) {
      if (!shouldEmitTriangle(t)) continue;
      const isRigidAccessory = isRigidAccessoryTriangle(t);
      const isReconstructedFacial =
        !isRigidAccessory && isReconstructedFacialDermisTriangle(t);
      const isSculptedHairBlock =
        !isRigidAccessory &&
        !isSkinSurfaceTriangle(t) &&
        !isReconstructedFacial;
      const s = samples[t];

      let offX = 0,
        offY = 0,
        offZ = 0;
      if (isSculptedHairBlock && triToActivePos) {
        const aPos = triToActivePos[t];
        if (aPos >= 0) {
          // Seat sculpted cranial hair under-cap 6 mm beneath inferred dermal roots so under-canopy shingles blanket it cleanly
          offX =
            (inferredRootPositions[aPos * 3] - s.px) * 0.98 - s.pnx * 0.006;
          offY =
            (inferredRootPositions[aPos * 3 + 1] - s.py) * 0.98 -
            s.pny * 0.006;
          offZ =
            (inferredRootPositions[aPos * 3 + 2] - s.pz) * 0.98 -
            s.pnz * 0.006;
        }
      }

      for (let k = 0; k < 3; k++) {
        const rIdx = surface.triRawIndices[t * 3 + k];
        if (isReconstructedFacial) {
          const w3 = surface.triWeldedIndices[t * 3 + k] * 3;
          posOut[ptr] = dermalFacialWeldedPos[w3];
          posOut[ptr + 1] = dermalFacialWeldedPos[w3 + 1];
          posOut[ptr + 2] = dermalFacialWeldedPos[w3 + 2];

          const dnx = dermalFacialWeldedNorm[w3];
          const dny = dermalFacialWeldedNorm[w3 + 1];
          const dnz = dermalFacialWeldedNorm[w3 + 2];
          if (dnx * dnx + dny * dny + dnz * dnz > 1e-6) {
            normOut[ptr] = dnx;
            normOut[ptr + 1] = dny;
            normOut[ptr + 2] = dnz;
          } else {
            normOut[ptr] = surface.rawNormals[rIdx * 3];
            normOut[ptr + 1] = surface.rawNormals[rIdx * 3 + 1];
            normOut[ptr + 2] = surface.rawNormals[rIdx * 3 + 2];
          }

          colOut[ptr] = clayR;
          colOut[ptr + 1] = clayG;
          colOut[ptr + 2] = clayB;
        } else {
          const nx = surface.rawNormals[rIdx * 3];
          const ny = surface.rawNormals[rIdx * 3 + 1];
          const nz = surface.rawNormals[rIdx * 3 + 2];

          if (
            !isRigidAccessory &&
            !isSculptedHairBlock &&
            hasFacialSculptTris
          ) {
            const w3 = surface.triWeldedIndices[t * 3 + k] * 3;
            posOut[ptr] = dermalFacialWeldedPos[w3];
            posOut[ptr + 1] = dermalFacialWeldedPos[w3 + 1];
            posOut[ptr + 2] = dermalFacialWeldedPos[w3 + 2];
          } else {
            posOut[ptr] = surface.rawPositions[rIdx * 3] + offX;
            posOut[ptr + 1] = surface.rawPositions[rIdx * 3 + 1] + offY;
            posOut[ptr + 2] = surface.rawPositions[rIdx * 3 + 2] + offZ;
          }

          normOut[ptr] = nx;
          normOut[ptr + 1] = ny;
          normOut[ptr + 2] = nz;

          if (isRigidAccessory) {
            colOut[ptr] = s.cr;
            colOut[ptr + 1] = s.cg;
            colOut[ptr + 2] = s.cb;
          } else if (isSculptedHairBlock) {
            const aPos = triToActivePos ? triToActivePos[t] : -1;
            const ucR = aPos >= 0 ? sampleCleanColors[aPos * 3] : refR;
            const ucG = aPos >= 0 ? sampleCleanColors[aPos * 3 + 1] : refG;
            const ucB = aPos >= 0 ? sampleCleanColors[aPos * 3 + 2] : refB;
            colOut[ptr] = ucR * 0.24;
            colOut[ptr + 1] = ucG * 0.24;
            colOut[ptr + 2] = ucB * 0.24;
          } else {
            colOut[ptr] = clayR;
            colOut[ptr + 1] = clayG;
            colOut[ptr + 2] = clayB;
          }
        }
        ptr += 3;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(posOut, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(normOut, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colOut, 3));
    return geo;
  };

  /**
   * Builds the live Step 01 Chroma-Key + Green-Spill Compensated Mesh Preview:
   * - Keyed-out green dummy skin renders as clean neutral matte studio clay mannequin
   * - Separated rigid accessory cuffs (`zId === -2`) render at their original un-despilled raw RGB & geometry
   * - Remaining sculpted hair / mustache / beard / brows / stubble render at their original
   *   3D surface positions using their live despilled `sampleCleanColors` pigment!
   */
  const buildKeyedPreviewGeometry = (): THREE.BufferGeometry => {
    const posOut = new Float32Array(totalTriangles * 9);
    const normOut = new Float32Array(totalTriangles * 9);
    const colOut = new Float32Array(totalTriangles * 9);

    const triToActivePos = new Int32Array(totalTriangles).fill(-1);
    for (let i = 0; i < N; i++) {
      triToActivePos[activeSampleIndices[i]] = i;
    }

    const clayR = 0.032,
      clayG = 0.036,
      clayB = 0.043;

    let ptr = 0;
    for (let t = 0; t < totalTriangles; t++) {
      const zId = triangleZoneIds[t];
      const isDermal = dermalUnderlayerMask[t] === 1;
      const aPos = triToActivePos[t];

      let triR = clayR;
      let triG = clayG;
      let triB = clayB;

      if (zId === -2 || accessoryTriangleMask[t] === 1) {
        // Keyed-out rigid hair accessory / cuff anchor renders as neutral cool slate clay in After Keying preview
        triR = 0.046;
        triG = 0.058;
        triB = 0.072;
      } else if (aPos >= 0 && !isDermal) {
        if (zId === 3 || zId === 4) {
          // Subtle despilled follicle preview tint over skin for keyed stubble & brows
          const s = samples[t];
          const dark = THREE.MathUtils.clamp(
            1 - s.greenScore / Math.max(0.18, skinGreenBaseline),
            0,
            0.75
          );
          const mixF = dark * 0.55;
          triR = clayR * (1 - mixF) + sampleCleanColors[aPos * 3] * 0.5 * mixF;
          triG =
            clayG * (1 - mixF) + sampleCleanColors[aPos * 3 + 1] * 0.5 * mixF;
          triB =
            clayB * (1 - mixF) + sampleCleanColors[aPos * 3 + 2] * 0.5 * mixF;
        } else {
          triR = sampleCleanColors[aPos * 3];
          triG = sampleCleanColors[aPos * 3 + 1];
          triB = sampleCleanColors[aPos * 3 + 2];
        }
      }

      for (let k = 0; k < 3; k++) {
        const rIdx = surface.triRawIndices[t * 3 + k];
        posOut[ptr] = surface.rawPositions[rIdx * 3];
        posOut[ptr + 1] = surface.rawPositions[rIdx * 3 + 1];
        posOut[ptr + 2] = surface.rawPositions[rIdx * 3 + 2];

        normOut[ptr] = surface.rawNormals[rIdx * 3];
        normOut[ptr + 1] = surface.rawNormals[rIdx * 3 + 1];
        normOut[ptr + 2] = surface.rawNormals[rIdx * 3 + 2];

        colOut[ptr] = triR;
        colOut[ptr + 1] = triG;
        colOut[ptr + 2] = triB;
        ptr += 3;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(posOut, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(normOut, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colOut, 3));
    return geo;
  };

  /**
   * Builds the full source mesh color-coded by all 5 Semantic Groom Volumes + Rigid Accessories + Excluded Skin
   * for Wizard Step 2 (`Разметка зон` & 3D Semantic Brush painting).
   */
  const buildSemanticZonesPreviewGeometry = (): THREE.BufferGeometry => {
    const posOut = new Float32Array(totalTriangles * 9);
    const normOut = new Float32Array(totalTriangles * 9);
    const colOut = new Float32Array(totalTriangles * 9);

    const palette: Record<number, [number, number, number]> = {
      [-2]: [0.06, 0.78, 0.92],
      [-1]: [0.026, 0.031, 0.04],
      [0]: [0.85, 0.23, 0.02],
      [1]: [0.95, 0.62, 0.02],
      [2]: [0.84, 0.11, 0.05],
      [3]: [0.04, 0.66, 0.52],
      [4]: [0.39, 0.26, 0.92],
    };

    let ptr = 0;
    for (let t = 0; t < totalTriangles; t++) {
      const zId = triangleZoneIds[t];
      const isDermal = dermalUnderlayerMask[t] === 1;
      const baseCol = isDermal
        ? [0.96, 0.44, 0.08]
        : (palette[zId] ?? palette[-1]);
      const isManual = manualOverrides && manualOverrides[t] !== -1;
      const boost = isManual ? 1.18 : 1.0;

      for (let k = 0; k < 3; k++) {
        const rIdx = surface.triRawIndices[t * 3 + k];
        posOut[ptr] = surface.rawPositions[rIdx * 3];
        posOut[ptr + 1] = surface.rawPositions[rIdx * 3 + 1];
        posOut[ptr + 2] = surface.rawPositions[rIdx * 3 + 2];

        normOut[ptr] = surface.rawNormals[rIdx * 3];
        normOut[ptr + 1] = surface.rawNormals[rIdx * 3 + 1];
        normOut[ptr + 2] = surface.rawNormals[rIdx * 3 + 2];

        colOut[ptr] = Math.min(1, baseCol[0] * boost);
        colOut[ptr + 1] = Math.min(1, baseCol[1] * boost);
        colOut[ptr + 2] = Math.min(1, baseCol[2] * boost);
        ptr += 3;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(posOut, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(normOut, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colOut, 3));
    return geo;
  };

  const buildGrowthZonePreviewGeometry = (
    rootDepth = 0.88,
    maxStems = 1600
  ): THREE.BufferGeometry => {
    const count = Math.min(maxStems, N);
    const step = Math.max(1, Math.floor(N / Math.max(1, count)));
    const positions: number[] = [];
    const colors: number[] = [];

    for (let i = 0; i < N; i += step) {
      const s = samples[activeSampleIndices[i]];
      const rx = s.px + (inferredRootPositions[i * 3] - s.px) * rootDepth;
      const ry = s.py + (inferredRootPositions[i * 3 + 1] - s.py) * rootDepth;
      const rz = s.pz + (inferredRootPositions[i * 3 + 2] - s.pz) * rootDepth;

      const gid = sampleGroupIds[i];
      positions.push(rx, ry, rz, s.px, s.py, s.pz);

      if (gid === 1) {
        colors.push(1.0, 0.78, 0.18, 1.0, 0.92, 0.62);
      } else if (gid === 2) {
        colors.push(0.98, 0.42, 0.24, 0.95, 0.72, 0.44);
      } else if (gid === 3) {
        colors.push(0.18, 0.85, 0.74, 0.55, 0.96, 0.88);
      } else if (gid === 4) {
        colors.push(0.65, 0.54, 0.98, 0.85, 0.78, 1.0);
      } else {
        colors.push(0.22, 0.92, 0.68, 0.96, 0.65, 0.2);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(positions, 3)
    );
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    return geo;
  };

  const buildMacroLocksPreviewGeometry = () =>
    buildMacroLockDiagnosticGeometries(surface, macroLocks);

  return {
    semantics,
    macroLocks,
    zoneTriangleCounts: zoneCounts,
    triangleZoneIds,
    dermalUnderlayerMask,
    accessoryTriangleMask,
    detachedHairMask,
    cuffAnchors,
    isEmptyExteriorAirBetween,
    isExteriorOpenAirPoint,
    probeLocalHairThickness,
    activeSampleIndices,
    activeTriangleMask: activeMask,
    cumulativeArea,
    totalActiveArea: runningArea,
    inferredRootPositions,
    inferredRootNormals,
    inferredRootDepths,
    sampleGroupIds,
    sampleLengthScales,
    sampleFlowDirections,
    cranialPolarityDirections,
    sampleCleanColors,
    queryNearestSurface,
    projectOutsideMannequinSkin,
    evaluateFacialDermisAt,
    buildBaseMannequinGeometry,
    buildKeyedPreviewGeometry,
    buildSemanticZonesPreviewGeometry,
    buildGrowthZonePreviewGeometry,
    buildMacroLocksPreviewGeometry,
  };
}
