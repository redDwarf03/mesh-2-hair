import {
  computeCurvePointTangent,
  stepNormalBishopFrame,
} from '../strandFrameMath';
import type {
  AnalyzedSurface,
  SegmentedHairVolume,
  SurfaceSample,
  TracedStrandCloud,
} from '../types';

const _cleanupTanScratch = new Float64Array(3);
const _cleanupFrameScratch = new Float64Array(6);

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

const HASH_BUCKETS = 8192;
const HASH_MASK = HASH_BUCKETS - 1;

function hashCell3D(ix: number, iy: number, iz: number): number {
  return (
    (Math.imul(ix, 73856093) ^
      Math.imul(iy, 19349663) ^
      Math.imul(iz, 83492791)) &
    HASH_MASK
  );
}

/**
 * Closest point on 3D triangle (A, B, C) with barycentric weights written into `outBary` [wA, wB, wC, qx, qy, qz].
 */
function closestPointOnTriangleBary(
  px: number,
  py: number,
  pz: number,
  s: SurfaceSample,
  outBary: Float32Array
): number {
  const abx = s.bx - s.ax;
  const aby = s.by - s.ay;
  const abz = s.bz - s.az;
  const acx = s.cx - s.ax;
  const acy = s.cy - s.ay;
  const acz = s.cz - s.az;
  const apx = px - s.ax;
  const apy = py - s.ay;
  const apz = pz - s.az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    outBary[0] = 1;
    outBary[1] = 0;
    outBary[2] = 0;
    outBary[3] = s.ax;
    outBary[4] = s.ay;
    outBary[5] = s.az;
    return apx * apx + apy * apy + apz * apz;
  }

  const bpx = px - s.bx;
  const bpy = py - s.by;
  const bpz = pz - s.bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    outBary[0] = 0;
    outBary[1] = 1;
    outBary[2] = 0;
    outBary[3] = s.bx;
    outBary[4] = s.by;
    outBary[5] = s.bz;
    return bpx * bpx + bpy * bpy + bpz * bpz;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3 || 1);
    const qx = s.ax + v * abx;
    const qy = s.ay + v * aby;
    const qz = s.az + v * abz;
    outBary[0] = 1 - v;
    outBary[1] = v;
    outBary[2] = 0;
    outBary[3] = qx;
    outBary[4] = qy;
    outBary[5] = qz;
    const dx = px - qx;
    const dy = py - qy;
    const dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const cpx = px - s.cx;
  const cpy = py - s.cy;
  const cpz = pz - s.cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    outBary[0] = 0;
    outBary[1] = 0;
    outBary[2] = 1;
    outBary[3] = s.cx;
    outBary[4] = s.cy;
    outBary[5] = s.cz;
    return cpx * cpx + cpy * cpy + cpz * cpz;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6 || 1);
    const qx = s.ax + w * acx;
    const qy = s.ay + w * acy;
    const qz = s.az + w * acz;
    outBary[0] = 1 - w;
    outBary[1] = 0;
    outBary[2] = w;
    outBary[3] = qx;
    outBary[4] = qy;
    outBary[5] = qz;
    const dx = px - qx;
    const dy = py - qy;
    const dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6) || 1);
    const qx = s.bx + w * (s.cx - s.bx);
    const qy = s.by + w * (s.cy - s.by);
    const qz = s.bz + w * (s.cz - s.bz);
    outBary[0] = 0;
    outBary[1] = 1 - w;
    outBary[2] = w;
    outBary[3] = qx;
    outBary[4] = qy;
    outBary[5] = qz;
    const dx = px - qx;
    const dy = py - qy;
    const dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
  }

  const denom = 1 / (va + vb + vc || 1);
  const v = vb * denom;
  const w = vc * denom;
  const u = 1 - v - w;
  const qx = s.ax + abx * v + acx * w;
  const qy = s.ay + aby * v + acy * w;
  const qz = s.az + abz * v + acz * w;
  outBary[0] = u;
  outBary[1] = v;
  outBary[2] = w;
  outBary[3] = qx;
  outBary[4] = qy;
  outBary[5] = qz;
  const dx = px - qx;
  const dy = py - qy;
  const dz = pz - qz;
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Recomputes Bishop parallel-transport frames (`tangents`, `sideVectors`, `fiberNormals`) in-place
 * for a single adjusted strand index `sIdx`.
 */
function recomputeStrandBishopFrame(
  cloud: TracedStrandCloud,
  sIdx: number
): void {
  const P = cloud.pointsPerStrand;
  const base = sIdx * P * 3;
  const pos = cloud.positions;
  const tan = cloud.tangents;
  const side = cloud.sideVectors;
  const fNorm = cloud.fiberNormals;

  let prevNx = fNorm[base];
  let prevNy = fNorm[base + 1];
  let prevNz = fNorm[base + 2];
  const initLen = Math.hypot(prevNx, prevNy, prevNz);
  if (initLen < 1e-5) {
    prevNx = cloud.proxyNormals[base];
    prevNy = cloud.proxyNormals[base + 1];
    prevNz = cloud.proxyNormals[base + 2];
    const pLen = Math.hypot(prevNx, prevNy, prevNz);
    if (pLen > 1e-5) {
      prevNx /= pLen;
      prevNy /= pLen;
      prevNz /= pLen;
    }
  } else {
    prevNx /= initLen;
    prevNy /= initLen;
    prevNz /= initLen;
  }
  const initNx = prevNx;
  const initNy = prevNy;
  const initNz = prevNz;

  let prevTx = 0;
  let prevTy = -1;
  let prevTz = 0;

  for (let p = 0; p < P; p++) {
    const idx = base + p * 3;
    computeCurvePointTangent(
      pos,
      base,
      P,
      p,
      _cleanupTanScratch,
      prevTx,
      prevTy,
      prevTz
    );
    const tx = _cleanupTanScratch[0];
    const ty = _cleanupTanScratch[1];
    const tz = _cleanupTanScratch[2];
    prevTx = tx;
    prevTy = ty;
    prevTz = tz;

    stepNormalBishopFrame(
      tx,
      ty,
      tz,
      prevNx,
      prevNy,
      prevNz,
      initNx,
      initNy,
      initNz,
      _cleanupFrameScratch
    );
    const sx = _cleanupFrameScratch[0];
    const sy = _cleanupFrameScratch[1];
    const sz = _cleanupFrameScratch[2];
    const fnx = _cleanupFrameScratch[3];
    const fny = _cleanupFrameScratch[4];
    const fnz = _cleanupFrameScratch[5];

    prevNx = fnx;
    prevNy = fny;
    prevNz = fnz;

    tan[idx] = tx;
    tan[idx + 1] = ty;
    tan[idx + 2] = tz;
    side[idx] = sx;
    side[idx + 1] = sy;
    side[idx + 2] = sz;
    fNorm[idx] = fnx;
    fNorm[idx + 1] = fny;
    fNorm[idx + 2] = fnz;
  }
}

function buildChamferDepthGrid(
  insideGrid: Uint8Array,
  G: number,
  stepX: number,
  stepY: number,
  stepZ: number
): Float32Array {
  const G2 = G * G;
  const G3 = G * G * G;
  const depthGrid = new Float32Array(G3);
  const INF = 10.0;
  for (let i = 0; i < G3; i++) {
    depthGrid[i] = insideGrid[i] ? INF : 0;
  }
  const diagXY = Math.hypot(stepX, stepY);
  const diagXZ = Math.hypot(stepX, stepZ);
  const diagYZ = Math.hypot(stepY, stepZ);

  for (let iz = 0; iz < G; iz++) {
    for (let iy = 0; iy < G; iy++) {
      for (let ix = 0; ix < G; ix++) {
        const idx = iz * G2 + iy * G + ix;
        let d = depthGrid[idx];
        if (d === 0) continue;
        if (ix > 0) d = Math.min(d, depthGrid[idx - 1] + stepX);
        if (iy > 0) d = Math.min(d, depthGrid[idx - G] + stepY);
        if (iz > 0) d = Math.min(d, depthGrid[idx - G2] + stepZ);
        if (ix > 0 && iy > 0)
          d = Math.min(d, depthGrid[idx - G - 1] + diagXY);
        if (ix < G - 1 && iy > 0)
          d = Math.min(d, depthGrid[idx - G + 1] + diagXY);
        if (ix > 0 && iz > 0)
          d = Math.min(d, depthGrid[idx - G2 - 1] + diagXZ);
        if (iy > 0 && iz > 0)
          d = Math.min(d, depthGrid[idx - G2 - G] + diagYZ);
        depthGrid[idx] = d;
      }
    }
  }

  for (let iz = G - 1; iz >= 0; iz--) {
    for (let iy = G - 1; iy >= 0; iy--) {
      for (let ix = G - 1; ix >= 0; ix--) {
        const idx = iz * G2 + iy * G + ix;
        let d = depthGrid[idx];
        if (d === 0) continue;
        if (ix < G - 1) d = Math.min(d, depthGrid[idx + 1] + stepX);
        if (iy < G - 1) d = Math.min(d, depthGrid[idx + G] + stepY);
        if (iz < G - 1) d = Math.min(d, depthGrid[idx + G2] + stepZ);
        if (ix < G - 1 && iy < G - 1)
          d = Math.min(d, depthGrid[idx + G + 1] + diagXY);
        if (ix > 0 && iy < G - 1)
          d = Math.min(d, depthGrid[idx + G - 1] + diagXY);
        if (ix < G - 1 && iz < G - 1)
          d = Math.min(d, depthGrid[idx + G2 + 1] + diagXZ);
        if (iy < G - 1 && iz < G - 1)
          d = Math.min(d, depthGrid[idx + G2 + G] + diagYZ);
        depthGrid[idx] = d;
      }
    }
  }
  return depthGrid;
}

const WALL_SKIN = 1;
const WALL_HAIR_OR_CUFF = 2;

/**
 * Stage 4b: Automatic Cleanup of Impossible Interior-Mesh & Open-Air Neck-Bridge Hair Strands.
 *
 * Detects and removes/deflects strands that physically intersect the anatomical body interior
 * (hollow throat/jaw/neck/chest/oral/skull cavity) or bridge across open exterior air between
 * disconnected hair masses (e.g. horizontal nape-to-braid neck bridges), while preserving 100%
 * of hanging plaits (including segments between keyed accessory cuffs), twin tails, thick draped
 * back hair curtains, dermal scalp roots, and intentional 3D lock volume fill.
 */
export function cleanInteriorMeshStrands(
  surface: AnalyzedSurface,
  volume: SegmentedHairVolume,
  cloud: TracedStrandCloud
): TracedStrandCloud {
  const S = cloud.strandCount;
  const P = cloud.pointsPerStrand;
  if (S <= 0 || P < 2 || surface.samples.length === 0) {
    return cloud;
  }

  const samples = surface.samples;
  const totalTris = samples.length;
  const { triWeldedIndices, weldedPositions } = surface;
  const {
    triangleZoneIds,
    semantics,
    inferredRootPositions,
    inferredRootNormals,
    activeSampleIndices,
    sampleGroupIds,
    dermalUnderlayerMask,
    detachedHairMask,
  } = volume;

  const [noseX, noseY] = semantics.noseTip;
  const [cranCx, cranCy, cranCz] = semantics.craniumCenter;
  const [cranRxRaw, cranRyRaw, cranRzRaw] = semantics.craniumRadii;
  const cranRx = Math.max(0.035, cranRxRaw);
  const cranRy = Math.max(0.035, cranRyRaw);
  const cranRz = Math.max(0.035, cranRzRaw);
  const { chinY, faceUnit } = semantics;

  // -------------------------------------------------------------------------
  // 1. Seam-Free Welded-Vertex Pseudonormal Bare Skin Spatial Hash
  //    + Anatomical AP-Flattened Neck / Throat / Chest / Jaw Body Core
  // -------------------------------------------------------------------------
  const WN = weldedPositions.length / 3;
  const skinVertNormals = new Float32Array(WN * 3);
  const skinTriList: number[] = [];
  const supportHairTriList: number[] = [];

  const mmFacial = Math.max(0.001, faceUnit / 76);
  const oralSkinExcludeMargin = Math.max(0.0045, faceUnit * 0.046);

  const cuffs = volume.cuffAnchors ?? [];
  const isNearCuffSeamCollar = (px: number, py: number, pz: number): boolean => {
    const collarPad = Math.max(0.036, faceUnit * 0.075);
    for (let ci = 0; ci < cuffs.length; ci++) {
      const cuff = cuffs[ci];
      if (py < cuff.minY - collarPad || py > cuff.maxY + collarPad) continue;
      const rcx = px - cuff.center[0];
      const rcy = py - cuff.center[1];
      const rcz = pz - cuff.center[2];
      const axProj =
        rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
      const halfSpan =
        Math.max(0.014, (cuff.maxY - cuff.minY) * 0.78) + collarPad;
      if (Math.abs(axProj) > halfSpan) continue;
      const radX = rcx - axProj * cuff.axis[0];
      const radY = rcy - axProj * cuff.axis[1];
      const radZ = rcz - axProj * cuff.axis[2];
      if (Math.hypot(radX, radY, radZ) <= cuff.outerRadius * 1.38 + 0.012) {
        return true;
      }
    }
    return false;
  };

  // Detect false `zId === -1` chroma-spill triangles on 4K UV-textured single-mesh GLBs:
  // (a) brown+cyan bilinear UV seam rings around rigid accessory cuffs (where `G > max(R, B)`), and
  // (b) tiny isolated green-bounce islands welded inside posterior/hanging hair locks outside the face & ears.
  const falseSpillSkinMask = new Uint8Array(totalTris);
  {
    const vSkinCnt = new Uint32Array(WN);
    const vHairTouch = new Uint8Array(WN);
    let totalRawSkinArea = 0;
    for (let t = 0; t < totalTris; t++) {
      const zId = triangleZoneIds[t];
      if (zId === -1) {
        const s = samples[t];
        if (
          cuffs.length > 0 &&
          (isNearCuffSeamCollar(s.px, s.py, s.pz) ||
            isNearCuffSeamCollar(s.ax, s.ay, s.az) ||
            isNearCuffSeamCollar(s.bx, s.by, s.bz) ||
            isNearCuffSeamCollar(s.cx, s.cy, s.cz))
        ) {
          falseSpillSkinMask[t] = 1;
          continue;
        }
        totalRawSkinArea += s.area;
        vSkinCnt[triWeldedIndices[t * 3]]++;
        vSkinCnt[triWeldedIndices[t * 3 + 1]]++;
        vSkinCnt[triWeldedIndices[t * 3 + 2]]++;
      } else if (zId === 0 || zId === -2) {
        vHairTouch[triWeldedIndices[t * 3]] = 1;
        vHairTouch[triWeldedIndices[t * 3 + 1]] = 1;
        vHairTouch[triWeldedIndices[t * 3 + 2]] = 1;
      }
    }

    if (totalRawSkinArea > 0) {
      const vSkinOff = new Uint32Array(WN + 1);
      for (let w = 0; w < WN; w++) {
        vSkinOff[w + 1] = vSkinOff[w] + vSkinCnt[w];
      }
      const vSkinAdj = new Uint32Array(vSkinOff[WN]);
      vSkinCnt.fill(0);
      for (let t = 0; t < totalTris; t++) {
        if (triangleZoneIds[t] !== -1 || falseSpillSkinMask[t]) continue;
        for (let k = 0; k < 3; k++) {
          const w = triWeldedIndices[t * 3 + k];
          vSkinAdj[vSkinOff[w] + vSkinCnt[w]++] = t;
        }
      }
      const visSpill = new Uint8Array(totalTris);
      const maxSpillArea = Math.min(0.024, totalRawSkinArea * 0.03);
      const [earCxVal, earCyVal] = [
        semantics.earCenter[0],
        semantics.earCenter[1],
      ];
      const earRyVal = semantics.earRadii[1];
      void earCxVal;
      for (let t = 0; t < totalTris; t++) {
        if (triangleZoneIds[t] !== -1 || falseSpillSkinMask[t] || visSpill[t]) {
          continue;
        }
        const comp: number[] = [];
        const q: number[] = [t];
        visSpill[t] = 1;
        let compArea = 0;
        let meanY = 0;
        let meanZ = 0;
        let hairContacts = 0;
        while (q.length > 0) {
          const cur = q.pop()!;
          comp.push(cur);
          const sc = samples[cur];
          compArea += sc.area;
          meanY += sc.py * sc.area;
          meanZ += sc.pz * sc.area;
          for (let k = 0; k < 3; k++) {
            const w = triWeldedIndices[cur * 3 + k];
            if (vHairTouch[w]) hairContacts++;
            for (let ptr = vSkinOff[w]; ptr < vSkinOff[w + 1]; ptr++) {
              const nb = vSkinAdj[ptr];
              if (!visSpill[nb]) {
                visSpill[nb] = 1;
                q.push(nb);
              }
            }
          }
        }
        if (compArea <= 0 || compArea > maxSpillArea) continue;
        meanY /= compArea;
        meanZ /= compArea;
        const isFrontFaceOrEar =
          meanZ > cranCz - cranRz * 0.12 &&
          meanY >= chinY - faceUnit * 0.05 &&
          meanY <= earCyVal + earRyVal * 1.45;
        if (!isFrontFaceOrEar && hairContacts >= Math.max(2, comp.length)) {
          for (let i = 0; i < comp.length; i++) {
            falseSpillSkinMask[comp[i]] = 1;
          }
        }
      }
    }
  }

  const buriedInternalSkinMask = new Uint8Array(totalTris);
  if (volume.isExteriorOpenAirPoint) {
    const d1 = Math.max(0.016, faceUnit * 0.038);
    const d2 = Math.max(0.034, faceUnit * 0.075);
    for (let t = 0; t < totalTris; t++) {
      if (triangleZoneIds[t] !== -1 || falseSpillSkinMask[t] === 1) continue;
      if (dermalUnderlayerMask && dermalUnderlayerMask[t] === 1) continue;
      const s = samples[t];
      const isFrontFaceOrForehead =
        s.pz > cranCz + cranRz * 0.12 &&
        Math.abs(s.px - cranCx) < cranRx * 0.85 &&
        s.py >= chinY - faceUnit * 0.05;
      if (!isFrontFaceOrForehead) {
        if (
          !volume.isExteriorOpenAirPoint(
            s.px + s.nx * d1,
            s.py + s.ny * d1,
            s.pz + s.nz * d1
          ) &&
          !volume.isExteriorOpenAirPoint(
            s.px + s.nx * d2,
            s.py + s.ny * d2,
            s.pz + s.nz * d2
          )
        ) {
          buriedInternalSkinMask[t] = 1;
        }
      }
    }
  }

  for (let t = 0; t < totalTris; t++) {
    const zId = triangleZoneIds[t];
    const isFalseSpill = falseSpillSkinMask[t] === 1;
    const isDermUnder = Boolean(
      !isFalseSpill && dermalUnderlayerMask && dermalUnderlayerMask[t] === 1
    );
    if (zId === 0 || zId === -2 || isFalseSpill) {
      if (!isDermUnder) {
        supportHairTriList.push(t);
      }
    }
    if (
      !isFalseSpill &&
      !buriedInternalSkinMask[t] &&
      (zId === -1 || zId === 3 || zId === 4 || isDermUnder)
    ) {
      const s = samples[t];
      // Exclude recessed internal oral/nasal cavity walls so bare-skin half-space checks test ONLY true exterior skin!
      if (
        !isDermUnder &&
        Math.abs(s.px - cranCx) <= faceUnit * 0.42 &&
        s.py >= chinY - faceUnit * 0.04 &&
        s.py <= noseY + faceUnit * 0.06 &&
        s.pz > cranCz - cranRz * 0.32
      ) {
        const bZ = semantics.getFaceSkinBarrierZ(s.px, s.py);
        if (Number.isFinite(bZ) && s.pz < bZ - oralSkinExcludeMargin) {
          continue;
        }
      }
      skinTriList.push(t);
      const wA = triWeldedIndices[t * 3] * 3;
      const wB = triWeldedIndices[t * 3 + 1] * 3;
      const wC = triWeldedIndices[t * 3 + 2] * 3;
      const wt = Math.max(1e-8, s.area);
      skinVertNormals[wA] += s.nx * wt;
      skinVertNormals[wA + 1] += s.ny * wt;
      skinVertNormals[wA + 2] += s.nz * wt;
      skinVertNormals[wB] += s.nx * wt;
      skinVertNormals[wB + 1] += s.ny * wt;
      skinVertNormals[wB + 2] += s.nz * wt;
      skinVertNormals[wC] += s.nx * wt;
      skinVertNormals[wC + 1] += s.ny * wt;
      skinVertNormals[wC + 2] += s.nz * wt;
    }
  }

  for (let w = 0; w < WN; w++) {
    const w3 = w * 3;
    const nl = Math.hypot(
      skinVertNormals[w3],
      skinVertNormals[w3 + 1],
      skinVertNormals[w3 + 2]
    );
    if (nl > 1e-8) {
      skinVertNormals[w3] /= nl;
      skinVertNormals[w3 + 1] /= nl;
      skinVertNormals[w3 + 2] /= nl;
    }
  }

  const skinTris = new Uint32Array(skinTriList);
  const skinCount = skinTris.length;
  const skinCell = 0.048;
  const invSkinCell = 1 / skinCell;
  const skinHead = new Int32Array(HASH_BUCKETS).fill(-1);
  const skinNext = new Int32Array(skinCount).fill(-1);
  for (let i = 0; i < skinCount; i++) {
    const s = samples[skinTris[i]];
    const h = hashCell3D(
      Math.floor(s.px * invSkinCell),
      Math.floor(s.py * invSkinCell),
      Math.floor(s.pz * invSkinCell)
    );
    skinNext[i] = skinHead[h];
    skinHead[h] = i;
  }

  // AABB-bucketed spatial hash over active scalp hair (`zId === 0`), keyed accessory cuffs (`zId === -2`),
  // and reclaimed UV-bleed cuff seam triangles so large Tripo braid triangles are never missed near vertices/edges!
  const supportTris = new Uint32Array(supportHairTriList);
  const supportCount = supportTris.length;
  const supportCell = 0.042;
  const invSupportCell = 1 / supportCell;
  const supportHead = new Int32Array(HASH_BUCKETS).fill(-1);
  const supportNodeTriList: number[] = [];
  const supportNodeNextList: number[] = [];
  for (let i = 0; i < supportCount; i++) {
    const t = supportTris[i];
    const s = samples[t];
    const cx = Math.floor(s.px * invSupportCell);
    const cy = Math.floor(s.py * invSupportCell);
    const cz = Math.floor(s.pz * invSupportCell);
    const ix0 = Math.max(
      cx - 2,
      Math.floor(Math.min(s.ax, s.bx, s.cx) * invSupportCell)
    );
    const ix1 = Math.min(
      cx + 2,
      Math.floor(Math.max(s.ax, s.bx, s.cx) * invSupportCell)
    );
    const iy0 = Math.max(
      cy - 2,
      Math.floor(Math.min(s.ay, s.by, s.cy) * invSupportCell)
    );
    const iy1 = Math.min(
      cy + 2,
      Math.floor(Math.max(s.ay, s.by, s.cy) * invSupportCell)
    );
    const iz0 = Math.max(
      cz - 2,
      Math.floor(Math.min(s.az, s.bz, s.cz) * invSupportCell)
    );
    const iz1 = Math.min(
      cz + 2,
      Math.floor(Math.max(s.az, s.bz, s.cz) * invSupportCell)
    );
    for (let iz = iz0; iz <= iz1; iz++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        for (let ix = ix0; ix <= ix1; ix++) {
          const h = hashCell3D(ix, iy, iz);
          const nodeIdx = supportNodeTriList.length;
          supportNodeTriList.push(t);
          supportNodeNextList.push(supportHead[h]);
          supportHead[h] = nodeIdx;
        }
      }
    }
  }
  const supportNodeTri = new Uint32Array(supportNodeTriList);
  const supportNodeNext = new Int32Array(supportNodeNextList);

  // Reconstruct Bilateral Lower Body Core (`y <= bodyTopY`) across 26 Y-slices x 24 Azimuth bins,
  // with anatomical anterior-posterior neck/back depth clamping so wide lateral shoulders NEVER
  // inflate a deep posterior `-Z` cylinder behind the back that swallows braids, twin tails, or draped hair!
  const BODY_Y_BINS = 26;
  const BODY_AZ_BINS = 24;
  const bodyMinY = surface.boundsMin.y;
  const bodyTopY = chinY + faceUnit * 0.06;
  const bodySpanY = Math.max(0.06, bodyTopY - bodyMinY);
  const invBodySpanY = 1 / bodySpanY;

  const sliceZSum = new Float64Array(BODY_Y_BINS);
  const sliceZWeight = new Float64Array(BODY_Y_BINS);
  const sliceMaxAbsX = new Float32Array(BODY_Y_BINS);
  for (let i = 0; i < skinCount; i++) {
    const s = samples[skinTris[i]];
    if (s.py < bodyMinY || s.py > bodyTopY) continue;
    const yb = clamp(
      Math.floor((s.py - bodyMinY) * invBodySpanY * BODY_Y_BINS),
      0,
      BODY_Y_BINS - 1
    );
    sliceZSum[yb] += s.pz * s.area;
    sliceZWeight[yb] += s.area;
    const absDx = Math.abs(s.px - noseX);
    if (absDx > sliceMaxAbsX[yb]) {
      sliceMaxAbsX[yb] = absDx;
    }
  }

  const sliceCenterZ = new Float32Array(BODY_Y_BINS);
  const anatNeckCenterZ = cranCz - cranRz * 0.08;
  let lastValidCz = anatNeckCenterZ;
  for (let yb = BODY_Y_BINS - 1; yb >= 0; yb--) {
    if (sliceZWeight[yb] > 1e-8) {
      // Blend measured skin Z (often front-biased when hair covers the nape) toward anatomical neck center Z
      const rawCz = sliceZSum[yb] / sliceZWeight[yb];
      lastValidCz = Math.min(rawCz, rawCz * 0.65 + anatNeckCenterZ * 0.35);
    }
    sliceCenterZ[yb] = lastValidCz;
  }

  const bodyCoreRad = new Float32Array(BODY_Y_BINS * BODY_AZ_BINS).fill(-1);
  const bodyBinMeasured = new Uint8Array(BODY_Y_BINS * BODY_AZ_BINS);

  const recordBodyPolar = (yb: number, dxFromNose: number, dz: number) => {
    const r = Math.hypot(dxFromNose, dz);
    if (r < 0.008) return;
    const az = Math.atan2(dxFromNose, dz);
    const azIdx = clamp(
      Math.floor(((az + Math.PI) / (Math.PI * 2)) * BODY_AZ_BINS),
      0,
      BODY_AZ_BINS - 1
    );
    const cell = yb * BODY_AZ_BINS + azIdx;
    if (bodyCoreRad[cell] < 0 || r < bodyCoreRad[cell]) {
      bodyCoreRad[cell] = r;
    } else {
      bodyCoreRad[cell] = bodyCoreRad[cell] * 0.65 + r * 0.35;
    }
    bodyBinMeasured[cell] = 1;
  };

  for (let i = 0; i < skinCount; i++) {
    const s = samples[skinTris[i]];
    const recordPt = (px: number, py: number, pz: number) => {
      if (py < bodyMinY || py > bodyTopY) return;
      const yb = clamp(
        Math.floor((py - bodyMinY) * invBodySpanY * BODY_Y_BINS),
        0,
        BODY_Y_BINS - 1
      );
      const cz = sliceCenterZ[yb];
      const dx = px - noseX;
      const dz = pz - cz;
      recordBodyPolar(yb, dx, dz);
      recordBodyPolar(yb, -dx, dz);
    };
    recordPt(s.px, s.py, s.pz);
    recordPt(s.ax, s.ay, s.az);
    recordPt(s.bx, s.by, s.bz);
    recordPt(s.cx, s.cy, s.cz);
    recordPt(0.5 * (s.ax + s.bx), 0.5 * (s.ay + s.by), 0.5 * (s.az + s.bz));
    recordPt(0.5 * (s.bx + s.cx), 0.5 * (s.by + s.cy), 0.5 * (s.bz + s.cz));
    recordPt(0.5 * (s.cx + s.ax), 0.5 * (s.cy + s.ay), 0.5 * (s.cz + s.az));
  }

  const anatNeckHalfW = Math.min(cranRx * 0.62, faceUnit * 0.36);
  const anatNeckBackHalfD = Math.min(cranRz * 0.56, faceUnit * 0.34);

  // Azimuthally interpolate hair-occluded bins while bounding unmeasured posterior (`-Z`) bins
  // by an anatomical AP-flattened neck/torso ellipse so shoulder X-width never inflates back `-Z` depth!
  for (let yb = 0; yb < BODY_Y_BINS; yb++) {
    const rowOff = yb * BODY_AZ_BINS;
    let validCount = 0;
    for (let a = 0; a < BODY_AZ_BINS; a++) {
      if (bodyBinMeasured[rowOff + a]) validCount++;
    }
    if (validCount === 0) continue;

    const sliceY = bodyMinY + ((yb + 0.5) / BODY_Y_BINS) * bodySpanY;
    const isNeckColumn = sliceY > chinY - faceUnit * 0.32;
    const maxLatA = isNeckColumn
      ? anatNeckHalfW
      : Math.max(anatNeckHalfW, sliceMaxAbsX[yb] * 0.92);
    const maxBackB = isNeckColumn
      ? anatNeckBackHalfD
      : Math.min(cranRz * 0.72, faceUnit * 0.44);

    for (let a = 0; a < BODY_AZ_BINS; a++) {
      if (bodyBinMeasured[rowOff + a]) continue;
      let leftD = 1;
      while (
        leftD < BODY_AZ_BINS &&
        !bodyBinMeasured[rowOff + ((a - leftD + BODY_AZ_BINS) % BODY_AZ_BINS)]
      ) {
        leftD++;
      }
      let rightD = 1;
      while (
        rightD < BODY_AZ_BINS &&
        !bodyBinMeasured[rowOff + ((a + rightD) % BODY_AZ_BINS)]
      ) {
        rightD++;
      }
      if (leftD < BODY_AZ_BINS && rightD < BODY_AZ_BINS) {
        const rL =
          bodyCoreRad[rowOff + ((a - leftD + BODY_AZ_BINS) % BODY_AZ_BINS)];
        const rR = bodyCoreRad[rowOff + ((a + rightD) % BODY_AZ_BINS)];
        const t = leftD / (leftD + rightD);
        let rEst = rL * (1 - t) + rR * t;
        const theta = ((a + 0.5) / BODY_AZ_BINS) * Math.PI * 2 - Math.PI;
        if (Math.cos(theta) < 0.15) {
          const denom = Math.hypot(
            maxBackB * Math.sin(theta),
            maxLatA * Math.cos(theta)
          );
          if (denom > 1e-6) {
            const rEllipse = (maxLatA * maxBackB) / denom;
            rEst = Math.min(rEst, rEllipse);
          }
        }
        bodyCoreRad[rowOff + a] = Math.max(0, rEst - 0.008);
      }
    }
  }

  // Vertically bridge any intermediate Y-slices between coarse neck cylinder vertex rings
  for (let a = 0; a < BODY_AZ_BINS; a++) {
    for (let yb = 0; yb < BODY_Y_BINS; yb++) {
      if (bodyCoreRad[yb * BODY_AZ_BINS + a] > 0) continue;
      let prevY = yb - 1;
      while (prevY >= 0 && bodyCoreRad[prevY * BODY_AZ_BINS + a] <= 0) prevY--;
      let nextY = yb + 1;
      while (
        nextY < BODY_Y_BINS &&
        bodyCoreRad[nextY * BODY_AZ_BINS + a] <= 0
      ) {
        nextY++;
      }
      if (prevY >= 0 && nextY < BODY_Y_BINS) {
        const t = (yb - prevY) / (nextY - prevY);
        bodyCoreRad[yb * BODY_AZ_BINS + a] =
          bodyCoreRad[prevY * BODY_AZ_BINS + a] * (1 - t) +
          bodyCoreRad[nextY * BODY_AZ_BINS + a] * t;
      }
    }
  }

  const queryBodyCoreRadiusAt = (
    x: number,
    y: number,
    z: number,
    outRadInfo?: Float32Array
  ): number => {
    if (y < bodyMinY || y > bodyTopY) return -1;
    const yb = clamp(
      Math.floor((y - bodyMinY) * invBodySpanY * BODY_Y_BINS),
      0,
      BODY_Y_BINS - 1
    );
    const cz = sliceCenterZ[yb];
    const dx = x - noseX;
    const dz = z - cz;
    const r = Math.hypot(dx, dz);
    const az = Math.atan2(dx, dz);
    const azF =
      clamp((az + Math.PI) / (Math.PI * 2), 0, 0.999999) * BODY_AZ_BINS;
    const a0 = Math.floor(azF);
    const a1 = (a0 + 1) % BODY_AZ_BINS;
    const tA = azF - a0;
    const r0 = bodyCoreRad[yb * BODY_AZ_BINS + a0];
    const r1 = bodyCoreRad[yb * BODY_AZ_BINS + a1];
    if (outRadInfo) {
      outRadInfo[0] = dx;
      outRadInfo[1] = dz;
      outRadInfo[2] = r;
    }
    if (r0 <= 0.005 || r1 <= 0.005) return -1;
    return r0 * (1 - tA) + r1 * tA - 0.003;
  };

  // -------------------------------------------------------------------------
  // 2. Build 64^3 Orthogonal Scanline Grids Separating:
  //    (A) `bodyDepthGrid`: True Forbidden Mannequin Head/Neck/Throat/Chest Interior
  //    (B) `hairDepthGrid`: Valid Enclosed 3D Sculpted Hair / Plait / Twin-Tail / Cuff Volume
  //    (C) `fullMeshDepthGrid`: Total Closed-Shell Depth (used strictly inside cranial skull core)
  // -------------------------------------------------------------------------
  const G = 64;
  const G2 = G * G;
  const G3 = G * G * G;
  const pad = 0.035;
  const minX = surface.boundsMin.x - pad;
  const minY = surface.boundsMin.y - pad;
  const minZ = surface.boundsMin.z - pad;
  const spanX = Math.max(0.12, surface.boundsMax.x - surface.boundsMin.x + pad * 2);
  const spanY = Math.max(0.12, surface.boundsMax.y - surface.boundsMin.y + pad * 2);
  const spanZ = Math.max(0.12, surface.boundsMax.z - surface.boundsMin.z + pad * 2);
  const stepX = spanX / G;
  const stepY = spanY / G;
  const stepZ = spanZ / G;
  const invStepX = 1 / stepX;
  const invStepY = 1 / stepY;
  const invStepZ = 1 / stepZ;
  const meanStep = (stepX + stepY + stepZ) / 3;

  const hitsXCoord: number[][] = Array.from({ length: G2 }, () => []);
  const hitsXSign: number[][] = Array.from({ length: G2 }, () => []);
  const hitsXKind: number[][] = Array.from({ length: G2 }, () => []);
  const hitsZCoord: number[][] = Array.from({ length: G2 }, () => []);
  const hitsZSign: number[][] = Array.from({ length: G2 }, () => []);
  const hitsZKind: number[][] = Array.from({ length: G2 }, () => []);
  const hitsYCoord: number[][] = Array.from({ length: G2 }, () => []);
  const hitsYSign: number[][] = Array.from({ length: G2 }, () => []);
  const hitsYKind: number[][] = Array.from({ length: G2 }, () => []);

  for (let t = 0; t < totalTris; t++) {
    if (buriedInternalSkinMask[t]) continue;
    const s = samples[t];
    if (s.area < 1e-10) continue;
    const zId = triangleZoneIds[t];
    const isFalseSpill = falseSpillSkinMask[t] === 1;
    const isDermUnder = Boolean(
      !isFalseSpill && dermalUnderlayerMask && dermalUnderlayerMask[t] === 1
    );
    const wallKind =
      !isFalseSpill && (zId === -1 || zId === 3 || zId === 4 || isDermUnder)
        ? WALL_SKIN
        : WALL_HAIR_OR_CUFF;

    // 2A. Rasterize onto X-rays (2D projection onto Y-Z)
    if (Math.abs(s.nx) > 1e-4) {
      const detX =
        (s.by - s.ay) * (s.cz - s.az) - (s.bz - s.az) * (s.cy - s.ay);
      if (Math.abs(detX) > 1e-10) {
        const invDet = 1 / detX;
        const tMinY = Math.min(s.ay, s.by, s.cy);
        const tMaxY = Math.max(s.ay, s.by, s.cy);
        const tMinZ = Math.min(s.az, s.bz, s.cz);
        const tMaxZ = Math.max(s.az, s.bz, s.cz);
        const iy0 = clamp(Math.floor((tMinY - minY) * invStepY - 0.5), 0, G - 1);
        const iy1 = clamp(Math.ceil((tMaxY - minY) * invStepY - 0.5), 0, G - 1);
        const iz0 = clamp(Math.floor((tMinZ - minZ) * invStepZ - 0.5), 0, G - 1);
        const iz1 = clamp(Math.ceil((tMaxZ - minZ) * invStepZ - 0.5), 0, G - 1);
        const sign = s.nx >= 0 ? 1 : -1;
        for (let iz = iz0; iz <= iz1; iz++) {
          const rz = minZ + (iz + 0.5) * stepZ;
          const dAz = rz - s.az;
          for (let iy = iy0; iy <= iy1; iy++) {
            const ry = minY + (iy + 0.5) * stepY;
            const dAy = ry - s.ay;
            const u = (dAy * (s.cz - s.az) - dAz * (s.cy - s.ay)) * invDet;
            if (u < -1e-5 || u > 1.00001) continue;
            const v = ((s.by - s.ay) * dAz - (s.bz - s.az) * dAy) * invDet;
            if (v < -1e-5 || u + v > 1.00001) continue;
            const xHit = s.ax + u * (s.bx - s.ax) + v * (s.cx - s.ax);
            const rIdx = iz * G + iy;
            hitsXCoord[rIdx].push(xHit);
            hitsXSign[rIdx].push(sign);
            hitsXKind[rIdx].push(wallKind);
          }
        }
      }
    }

    // 2B. Rasterize onto Z-rays (2D projection onto X-Y)
    if (Math.abs(s.nz) > 1e-4) {
      const detZ =
        (s.bx - s.ax) * (s.cy - s.ay) - (s.by - s.ay) * (s.cx - s.ax);
      if (Math.abs(detZ) > 1e-10) {
        const invDet = 1 / detZ;
        const tMinX = Math.min(s.ax, s.bx, s.cx);
        const tMaxX = Math.max(s.ax, s.bx, s.cx);
        const tMinY = Math.min(s.ay, s.by, s.cy);
        const tMaxY = Math.max(s.ay, s.by, s.cy);
        const ix0 = clamp(Math.floor((tMinX - minX) * invStepX - 0.5), 0, G - 1);
        const ix1 = clamp(Math.ceil((tMaxX - minX) * invStepX - 0.5), 0, G - 1);
        const iy0 = clamp(Math.floor((tMinY - minY) * invStepY - 0.5), 0, G - 1);
        const iy1 = clamp(Math.ceil((tMaxY - minY) * invStepY - 0.5), 0, G - 1);
        const sign = s.nz >= 0 ? 1 : -1;
        for (let iy = iy0; iy <= iy1; iy++) {
          const ry = minY + (iy + 0.5) * stepY;
          const dAy = ry - s.ay;
          for (let ix = ix0; ix <= ix1; ix++) {
            const rx = minX + (ix + 0.5) * stepX;
            const dAx = rx - s.ax;
            const u = (dAx * (s.cy - s.ay) - dAy * (s.cx - s.ax)) * invDet;
            if (u < -1e-5 || u > 1.00001) continue;
            const v = ((s.bx - s.ax) * dAy - (s.by - s.ay) * dAx) * invDet;
            if (v < -1e-5 || u + v > 1.00001) continue;
            const zHit = s.az + u * (s.bz - s.az) + v * (s.cz - s.az);
            const rIdx = iy * G + ix;
            hitsZCoord[rIdx].push(zHit);
            hitsZSign[rIdx].push(sign);
            hitsZKind[rIdx].push(wallKind);
          }
        }
      }
    }

    // 2C. Rasterize onto Y-rays (2D projection onto X-Z)
    if (Math.abs(s.ny) > 1e-4) {
      const detY =
        (s.bx - s.ax) * (s.cz - s.az) - (s.bz - s.az) * (s.cx - s.ax);
      if (Math.abs(detY) > 1e-10) {
        const invDet = 1 / detY;
        const tMinX = Math.min(s.ax, s.bx, s.cx);
        const tMaxX = Math.max(s.ax, s.bx, s.cx);
        const tMinZ = Math.min(s.az, s.bz, s.cz);
        const tMaxZ = Math.max(s.az, s.bz, s.cz);
        const ix0 = clamp(Math.floor((tMinX - minX) * invStepX - 0.5), 0, G - 1);
        const ix1 = clamp(Math.ceil((tMaxX - minX) * invStepX - 0.5), 0, G - 1);
        const iz0 = clamp(Math.floor((tMinZ - minZ) * invStepZ - 0.5), 0, G - 1);
        const iz1 = clamp(Math.ceil((tMaxZ - minZ) * invStepZ - 0.5), 0, G - 1);
        const sign = s.ny >= 0 ? 1 : -1;
        for (let iz = iz0; iz <= iz1; iz++) {
          const rz = minZ + (iz + 0.5) * stepZ;
          const dAz = rz - s.az;
          for (let ix = ix0; ix <= ix1; ix++) {
            const rx = minX + (ix + 0.5) * stepX;
            const dAx = rx - s.ax;
            const u = (dAx * (s.cz - s.az) - dAz * (s.cx - s.ax)) * invDet;
            if (u < -1e-5 || u > 1.00001) continue;
            const v = ((s.bx - s.ax) * dAz - (s.bz - s.az) * dAx) * invDet;
            if (v < -1e-5 || u + v > 1.00001) continue;
            const yHit = s.ay + u * (s.by - s.ay) + v * (s.cy - s.ay);
            const rIdx = iz * G + ix;
            hitsYCoord[rIdx].push(yHit);
            hitsYSign[rIdx].push(sign);
            hitsYKind[rIdx].push(wallKind);
          }
        }
      }
    }
  }

  const sortAndDedupRay = (
    coords: number[],
    signs: number[],
    kinds: number[]
  ) => {
    const n = coords.length;
    if (n <= 1) return;
    for (let i = 1; i < n; i++) {
      const c = coords[i];
      const sg = signs[i];
      const kd = kinds[i];
      let j = i - 1;
      while (j >= 0 && coords[j] > c) {
        coords[j + 1] = coords[j];
        signs[j + 1] = signs[j];
        kinds[j + 1] = kinds[j];
        j--;
      }
      coords[j + 1] = c;
      signs[j + 1] = sg;
      kinds[j + 1] = kd;
    }
    let write = 1;
    for (let i = 1; i < n; i++) {
      if (
        coords[i] - coords[write - 1] < 0.0018 &&
        signs[i] === signs[write - 1]
      ) {
        if (kinds[i] === WALL_SKIN) {
          kinds[write - 1] = WALL_SKIN;
        }
        continue;
      }
      coords[write] = coords[i];
      signs[write] = signs[i];
      kinds[write] = kinds[i];
      write++;
    }
    coords.length = write;
    signs.length = write;
    kinds.length = write;
  };

  for (let r = 0; r < G2; r++) {
    sortAndDedupRay(hitsXCoord[r], hitsXSign[r], hitsXKind[r]);
    sortAndDedupRay(hitsZCoord[r], hitsZSign[r], hitsZKind[r]);
    sortAndDedupRay(hitsYCoord[r], hitsYSign[r], hitsYKind[r]);
  }

  const fullInsideGrid = new Uint8Array(G3);
  const bodyInsideGrid = new Uint8Array(G3);
  const hairInsideGrid = new Uint8Array(G3);
  const coreInfoScratch = new Float32Array(3);

  for (let iz = 0; iz < G; iz++) {
    for (let iy = 0; iy < G; iy++) {
      const cy = minY + (iy + 0.5) * stepY;
      const cz = minZ + (iz + 0.5) * stepZ;
      const rxIdx = iz * G + iy;
      const xCoords = hitsXCoord[rxIdx];
      const xSigns = hitsXSign[rxIdx];
      const xKinds = hitsXKind[rxIdx];
      const xLen = xCoords.length;

      for (let ix = 0; ix < G; ix++) {
        const cx = minX + (ix + 0.5) * stepX;

        let backVotes = 0;
        let frontVotes = 0;
        let skinBackVotes = 0;
        let hairBackVotes = 0;
        let frontSkinVotes = 0;

        let negXBack = false;
        let posXBack = false;
        let negXSkinBack = false;
        let posXSkinBack = false;
        let negXHairBack = false;
        let posXHairBack = false;
        if (xLen > 0) {
          let split = 0;
          while (split < xLen && xCoords[split] < cx) split++;
          if (split > 0) {
            const kd = xKinds[split - 1];
            if (xSigns[split - 1] < 0) {
              negXBack = true;
              backVotes++;
              if (kd === WALL_SKIN) {
                skinBackVotes++;
                negXSkinBack = true;
              } else {
                hairBackVotes++;
                negXHairBack = true;
              }
            } else {
              frontVotes++;
              if (kd === WALL_SKIN) frontSkinVotes++;
            }
          }
          if (split < xLen) {
            const kd = xKinds[split];
            if (xSigns[split] > 0) {
              posXBack = true;
              backVotes++;
              if (kd === WALL_SKIN) {
                skinBackVotes++;
                posXSkinBack = true;
              } else {
                hairBackVotes++;
                posXHairBack = true;
              }
            } else {
              frontVotes++;
              if (kd === WALL_SKIN) frontSkinVotes++;
            }
          }
        }

        let negZBack = false;
        let posZBack = false;
        let negZSkinBack = false;
        let posZSkinBack = false;
        let negZHairBack = false;
        let posZHairBack = false;
        const rzIdx = iy * G + ix;
        const zCoords = hitsZCoord[rzIdx];
        const zSigns = hitsZSign[rzIdx];
        const zKinds = hitsZKind[rzIdx];
        const zLen = zCoords.length;
        if (zLen > 0) {
          let split = 0;
          while (split < zLen && zCoords[split] < cz) split++;
          if (split > 0) {
            const kd = zKinds[split - 1];
            if (zSigns[split - 1] < 0) {
              negZBack = true;
              backVotes++;
              if (kd === WALL_SKIN) {
                skinBackVotes++;
                negZSkinBack = true;
              } else {
                hairBackVotes++;
                negZHairBack = true;
              }
            } else {
              frontVotes++;
              if (kd === WALL_SKIN) frontSkinVotes++;
            }
          }
          if (split < zLen) {
            const kd = zKinds[split];
            if (zSigns[split] > 0) {
              posZBack = true;
              backVotes++;
              if (kd === WALL_SKIN) {
                skinBackVotes++;
                posZSkinBack = true;
              } else {
                hairBackVotes++;
                posZHairBack = true;
              }
            } else {
              frontVotes++;
              if (kd === WALL_SKIN) frontSkinVotes++;
            }
          }
        }

        const ryIdx = iz * G + ix;
        const yCoords = hitsYCoord[ryIdx];
        const ySigns = hitsYSign[ryIdx];
        const yKinds = hitsYKind[ryIdx];
        const yLen = yCoords.length;
        if (yLen > 0) {
          let split = 0;
          while (split < yLen && yCoords[split] <= cy) split++;
          if (split < yLen) {
            const kd = yKinds[split];
            if (ySigns[split] > 0) {
              backVotes++;
              if (kd === WALL_SKIN) skinBackVotes++;
              else hairBackVotes++;
            } else {
              frontVotes++;
              if (kd === WALL_SKIN) frontSkinVotes++;
            }
          }
        }

        const enclosedHoriz =
          (negXBack && posXBack) || (negZBack && posZBack);
        const enclosedSkinHoriz =
          (negXSkinBack && posXSkinBack) || (negZSkinBack && posZSkinBack);
        const enclosedHairHoriz =
          (negXHairBack && posXHairBack) || (negZHairBack && posZHairBack);
        if (backVotes >= 3 && backVotes > frontVotes && enclosedHoriz) {
          const vIdx = iz * G2 + iy * G + ix;
          fullInsideGrid[vIdx] = 1;

          // Determine whether this enclosed voxel belongs to the anatomical mannequin body interior
          // vs valid 3D sculpted hair volume (braid lobes, twin tails, draped back hair curtains).
          // Allows `frontSkinVotes === 1` when horizontally enclosed by outward-facing skin walls
          // (`enclosedSkinHoriz && skinBackVotes > frontSkinVotes`) so CSG head-sphere caps overlapping
          // inside a neck cylinder never mask out the hollow neck interior!
          let isBodyInterior = false;
          if (
            (enclosedSkinHoriz && skinBackVotes > frontSkinVotes) ||
            (frontSkinVotes === 0 && skinBackVotes >= 2)
          ) {
            isBodyInterior = true;
          } else if (frontSkinVotes === 0 && cy > chinY) {
            const cdx = (cx - cranCx) / cranRx;
            const cdy = (cy - cranCy) / cranRy;
            const cdz = (cz - cranCz) / cranRz;
            if (cdx * cdx + cdy * cdy + cdz * cdz < 0.84 * 0.84) {
              isBodyInterior = true;
            }
          } else if (frontSkinVotes === 0 && skinBackVotes >= 1) {
            const coreR = queryBodyCoreRadiusAt(
              cx,
              cy,
              cz,
              coreInfoScratch
            );
            if (coreR > 0.008 && coreInfoScratch[2] < coreR - 0.003) {
              isBodyInterior = true;
            }
          }

          if (isBodyInterior) {
            bodyInsideGrid[vIdx] = 1;
          }
          if (enclosedHairHoriz || (!isBodyInterior && hairBackVotes >= 2)) {
            hairInsideGrid[vIdx] = 1;
          }
        }
      }
    }
  }

  const fullMeshDepthGrid = buildChamferDepthGrid(
    fullInsideGrid,
    G,
    stepX,
    stepY,
    stepZ
  );
  const bodyDepthGrid = buildChamferDepthGrid(
    bodyInsideGrid,
    G,
    stepX,
    stepY,
    stepZ
  );
  const hairDepthGrid = buildChamferDepthGrid(
    hairInsideGrid,
    G,
    stepX,
    stepY,
    stepZ
  );

  const sampleDepthGridTrilinear = (
    grid: Float32Array,
    x: number,
    y: number,
    z: number,
    outGrad?: Float32Array
  ): number => {
    const fx = (x - minX) * invStepX - 0.5;
    const fy = (y - minY) * invStepY - 0.5;
    const fz = (z - minZ) * invStepZ - 0.5;
    if (
      fx < 0 ||
      fy < 0 ||
      fz < 0 ||
      fx >= G - 1 ||
      fy >= G - 1 ||
      fz >= G - 1
    ) {
      if (outGrad) {
        outGrad[0] = 0;
        outGrad[1] = 1;
        outGrad[2] = 0;
      }
      return 0;
    }
    const ix = Math.floor(fx);
    const iy = Math.floor(fy);
    const iz = Math.floor(fz);
    const tx = fx - ix;
    const ty = fy - iy;
    const tz = fz - iz;

    const c000 = grid[iz * G2 + iy * G + ix];
    const c100 = grid[iz * G2 + iy * G + ix + 1];
    const c010 = grid[iz * G2 + (iy + 1) * G + ix];
    const c110 = grid[iz * G2 + (iy + 1) * G + ix + 1];
    const c001 = grid[(iz + 1) * G2 + iy * G + ix];
    const c101 = grid[(iz + 1) * G2 + iy * G + ix + 1];
    const c011 = grid[(iz + 1) * G2 + (iy + 1) * G + ix];
    const c111 = grid[(iz + 1) * G2 + (iy + 1) * G + ix + 1];

    const c00 = c000 * (1 - tx) + c100 * tx;
    const c10 = c010 * (1 - tx) + c110 * tx;
    const c01 = c001 * (1 - tx) + c101 * tx;
    const c11 = c011 * (1 - tx) + c111 * tx;
    const c0 = c00 * (1 - ty) + c10 * ty;
    const c1 = c01 * (1 - ty) + c11 * ty;
    const depth = c0 * (1 - tz) + c1 * tz;

    if (outGrad && depth > 1e-5) {
      const ixM = Math.max(0, ix - 1);
      const ixP = Math.min(G - 1, ix + 2);
      const iyM = Math.max(0, iy - 1);
      const iyP = Math.min(G - 1, iy + 2);
      const izM = Math.max(0, iz - 1);
      const izP = Math.min(G - 1, iz + 2);
      const gx = grid[iz * G2 + iy * G + ixM] - grid[iz * G2 + iy * G + ixP];
      const gy = grid[iz * G2 + iyM * G + ix] - grid[iz * G2 + iyP * G + ix];
      const gz = grid[izM * G2 + iy * G + ix] - grid[izP * G2 + iy * G + ix];
      const gl = Math.hypot(gx, gy, gz);
      if (gl > 1e-6) {
        outGrad[0] = gx / gl;
        outGrad[1] = gy / gl;
        outGrad[2] = gz / gl;
      } else {
        const rdx = x - noseX;
        const rdz = z - surface.center.z;
        const rl = Math.hypot(rdx, rdz) || 1;
        outGrad[0] = rdx / rl;
        outGrad[1] = 0;
        outGrad[2] = rdz / rl;
      }
    }
    return depth;
  };

  // -------------------------------------------------------------------------
  // 3. Spatial Hash over Attached Cranial Dermal Roots (`groupId === 0`, `y >= chinY`)
  //    Excludes detached twin-tail arches / braids so detached medial spines never cast
  //    a false skull-tunneling kill-zone onto adjacent valid locks!
  // -------------------------------------------------------------------------
  const dermCell = 0.055;
  const invDermCell = 1 / dermCell;
  const dermHead = new Int32Array(HASH_BUCKETS).fill(-1);
  const dermNext = new Int32Array(activeSampleIndices.length).fill(-1);
  let hasDermCap = false;
  for (let i = 0; i < activeSampleIndices.length; i++) {
    if (sampleGroupIds[i] !== 0) continue;
    const triIdx = activeSampleIndices[i];
    if (detachedHairMask && detachedHairMask[triIdx] === 1) continue;
    const ry = inferredRootPositions[i * 3 + 1];
    if (ry < chinY) continue;
    const rx = inferredRootPositions[i * 3];
    const rz = inferredRootPositions[i * 3 + 2];
    const cdx = (rx - cranCx) / cranRx;
    const cdy = (ry - cranCy) / cranRy;
    const cdz = (rz - cranCz) / cranRz;
    if (cdx * cdx + cdy * cdy + cdz * cdz > 1.22 * 1.22) continue;
    const h = hashCell3D(
      Math.floor(rx * invDermCell),
      Math.floor(ry * invDermCell),
      Math.floor(rz * invDermCell)
    );
    dermNext[i] = dermHead[h];
    dermHead[h] = i;
    hasDermCap = true;
  }

  const baryScratch = new Float32Array(6);
  const gradScratch = new Float32Array(3);
  const fullGradScratch = new Float32Array(3);

  const isNearHairOrCuffMesh = (
    px: number,
    py: number,
    pz: number,
    maxDist: number
  ): boolean => {
    const maxD2 = maxDist * maxDist;
    const gx = Math.floor(px * invSupportCell);
    const gy = Math.floor(py * invSupportCell);
    const gz = Math.floor(pz * invSupportCell);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          let ni = supportHead[hashCell3D(gx + dx, gy + dy, gz + dz)];
          while (ni !== -1) {
            const t = supportNodeTri[ni];
            if (
              closestPointOnTriangleBary(
                px,
                py,
                pz,
                samples[t],
                baryScratch
              ) <= maxD2
            ) {
              return true;
            }
            ni = supportNodeNext[ni];
          }
        }
      }
    }
    return false;
  };

  /**
   * Returns positive interior penetration depth (in model units) if `(x, y, z)` is physically inside
   * the forbidden mannequin body/skull/oral interior, writing the unit outward escape direction into `outPushDir`.
   */
  const queryInteriorPenetration = (
    x: number,
    y: number,
    z: number,
    pIdx: number,
    tNorm: number,
    groupId: number,
    outPushDir: Float32Array
  ): number => {
    const bodyDepth = sampleDepthGridTrilinear(
      bodyDepthGrid,
      x,
      y,
      z,
      gradScratch
    );
    const hairDepth = sampleDepthGridTrilinear(hairDepthGrid, x, y, z);
    let maxPen = 0;
    let pushX = gradScratch[0];
    let pushY = gradScratch[1];
    let pushZ = gradScratch[2];

    const isRootZone = pIdx <= 1 || tNorm < 0.16;

    const inFrontFaceSkinBox =
      Math.abs(x - cranCx) <= faceUnit * 0.42 &&
      y >= chinY - faceUnit * 0.02 &&
      z > cranCz - cranRz * 0.25;

    const inSculptedHairLock =
      groupId === 0 &&
      !inFrontFaceSkinBox &&
      (hairDepth > 0.001 ||
        (y < chinY + faceUnit * 0.03 &&
          (!volume.isExteriorOpenAirPoint ||
            !volume.isExteriorOpenAirPoint(x, y, z)) &&
          isNearHairOrCuffMesh(x, y, z, Math.max(0.02, meanStep * 0.7))));

    // Check A: Seam-free Welded-Vertex Pseudonormal Bare Skin Half-Space
    if (
      skinCount > 0 &&
      (groupId === 0 || !isRootZone) &&
      !inSculptedHairLock
    ) {
      const gx = Math.floor(x * invSkinCell);
      const gy = Math.floor(y * invSkinCell);
      const gz = Math.floor(z * invSkinCell);
      let bestIdx = -1;
      let bestD2 = groupId === 0 ? 0.042 * 0.042 : 0.016 * 0.016;
      let bestU = 1;
      let bestV = 0;
      let bestW = 0;
      let bestQx = 0;
      let bestQy = 0;
      let bestQz = 0;

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            let si = skinHead[hashCell3D(gx + dx, gy + dy, gz + dz)];
            while (si !== -1) {
              const t = skinTris[si];
              if (groupId !== 0 && triangleZoneIds[t] !== -1) {
                si = skinNext[si];
                continue;
              }
              const d2 = closestPointOnTriangleBary(
                x,
                y,
                z,
                samples[t],
                baryScratch
              );
              if (d2 < bestD2) {
                bestD2 = d2;
                bestIdx = t;
                bestU = baryScratch[0];
                bestV = baryScratch[1];
                bestW = baryScratch[2];
                bestQx = baryScratch[3];
                bestQy = baryScratch[4];
                bestQz = baryScratch[5];
              }
              si = skinNext[si];
            }
          }
        }
      }

      if (bestIdx !== -1) {
        const wA = triWeldedIndices[bestIdx * 3] * 3;
        const wB = triWeldedIndices[bestIdx * 3 + 1] * 3;
        const wC = triWeldedIndices[bestIdx * 3 + 2] * 3;
        let pnx =
          skinVertNormals[wA] * bestU +
          skinVertNormals[wB] * bestV +
          skinVertNormals[wC] * bestW;
        let pny =
          skinVertNormals[wA + 1] * bestU +
          skinVertNormals[wB + 1] * bestV +
          skinVertNormals[wC + 1] * bestW;
        let pnz =
          skinVertNormals[wA + 2] * bestU +
          skinVertNormals[wB + 2] * bestV +
          skinVertNormals[wC + 2] * bestW;
        const pnl = Math.hypot(pnx, pny, pnz);
        if (pnl > 1e-6) {
          pnx /= pnl;
          pny /= pnl;
          pnz /= pnl;
        } else {
          const st = samples[bestIdx];
          pnx = st.pnx;
          pny = st.pny;
          pnz = st.pnz;
        }

        const rdx = x - bestQx;
        const rdy = y - bestQy;
        const rdz = z - bestQz;
        const signed = rdx * pnx + rdy * pny + rdz * pnz;
        const tangSq = Math.max(0, bestD2 - signed * signed);
        // Never extrapolate a bordering skin triangle's plane far tangentially into enclosed 3D hair volume!
        const maxTang =
          groupId !== 0
            ? Math.max(0.0045, 2.2 * mmFacial)
            : hairDepth > meanStep * 0.18
              ? 0.0045
              : bodyDepth > meanStep * 0.35
                ? 0.032
                : y < chinY + faceUnit * 0.04
                  ? 0.011
                  : 0.0055;
        const allow =
          groupId === 0
            ? isRootZone && y >= chinY - faceUnit * 0.02
              ? 0.0045
              : 0.0014
            : Math.max(0.0022, 1.5 * mmFacial);

        if (tangSq <= maxTang * maxTang && signed < -allow) {
          const skinPen = -signed - allow;
          if (skinPen > maxPen) {
            maxPen = skinPen;
            pushX = pnx;
            pushY = pny;
            pushZ = pnz;
          }
        }
      }
    }

    // Check B: Anatomical AP-Flattened Neck / Throat / Chest / Jaw Solid Body Core (`y <= bodyTopY`)
    if (
      (groupId === 0 || (groupId === 2 && !isRootZone)) &&
      bodyDepth > 0.001 &&
      !inSculptedHairLock &&
      hairDepth <= 0.001 &&
      y >= bodyMinY &&
      y <= bodyTopY
    ) {
      const coreR = queryBodyCoreRadiusAt(x, y, z, coreInfoScratch);
      const r = coreInfoScratch[2];
      if (coreR > 0.005 && r < coreR) {
        const bodyPen = Math.min(coreR - r, Math.max(bodyDepth, coreR - r));
        if (bodyPen > maxPen) {
          maxPen = bodyPen;
          if (r > 1e-5) {
            pushX = coreInfoScratch[0] / r;
            pushY = 0;
            pushZ = coreInfoScratch[1] / r;
          }
        }
      }
    }

    // Check C: Deep Hollow Lower-Bust / Neck Mannequin Body Cavity
    // Uses `bodyDepth` (NOT `fullMeshDepth`) so thick 3D sculpted braids, twin tails, and draped
    // back hair curtains below `chinY` are NEVER mistaken for the hollow mannequin torso cavity!
    const deepCavityThresh =
      groupId === 0 ? 0.024 : Math.max(0.035, faceUnit * 0.145);
    if (
      (groupId === 0
        ? y < chinY + faceUnit * 0.03 && !inSculptedHairLock && hairDepth <= 0.001
        : groupId !== 1 && !isRootZone) &&
      bodyDepth > deepCavityThresh
    ) {
      const deepCavityPen = bodyDepth - (deepCavityThresh - 0.004);
      if (deepCavityPen > maxPen) {
        maxPen = deepCavityPen;
        pushX = gradScratch[0];
        pushY = gradScratch[1];
        pushZ = gradScratch[2];
      }
    }

    // Check D: Deep Inner Cranial Skull Tunneling (`groupId === 0`, non-root shaft `p >= 2`, `y >= chinY`)
    if (
      hasDermCap &&
      groupId === 0 &&
      pIdx >= 2 &&
      tNorm >= 0.14 &&
      y >= chinY
    ) {
      const cdx = (x - cranCx) / cranRx;
      const cdy = (y - cranCy) / cranRy;
      const cdz = (z - cranCz) / cranRz;
      if (cdx * cdx + cdy * cdy + cdz * cdz < 0.84 * 0.84) {
        const fullDepth = sampleDepthGridTrilinear(
          fullMeshDepthGrid,
          x,
          y,
          z,
          fullGradScratch
        );
        const dermPenFloor = Math.max(0.024, faceUnit * 0.055);
        if (fullDepth > dermPenFloor) {
          const gx = Math.floor(x * invDermCell);
          const gy = Math.floor(y * invDermCell);
          const gz = Math.floor(z * invDermCell);
          let bestI = -1;
          let bestD2 = 0.056 * 0.056;
          for (let dz = -1; dz <= 1; dz++) {
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                let ai = dermHead[hashCell3D(gx + dx, gy + dy, gz + dz)];
                while (ai !== -1) {
                  const rx = x - inferredRootPositions[ai * 3];
                  const ry = y - inferredRootPositions[ai * 3 + 1];
                  const rz = z - inferredRootPositions[ai * 3 + 2];
                  const d2 = rx * rx + ry * ry + rz * rz;
                  if (d2 < bestD2) {
                    bestD2 = d2;
                    bestI = ai;
                  }
                  ai = dermNext[ai];
                }
              }
            }
          }
          if (bestI !== -1) {
            const enx = inferredRootNormals[bestI * 3];
            const eny = inferredRootNormals[bestI * 3 + 1];
            const enz = inferredRootNormals[bestI * 3 + 2];
            const signedDerm =
              (x - inferredRootPositions[bestI * 3]) * enx +
              (y - inferredRootPositions[bestI * 3 + 1]) * eny +
              (z - inferredRootPositions[bestI * 3 + 2]) * enz;
            if (signedDerm < -dermPenFloor) {
              const skullPen = -signedDerm - dermPenFloor * 0.85;
              if (skullPen > maxPen) {
                maxPen = skullPen;
                pushX = enx;
                pushY = eny;
                pushZ = enz;
              }
            }
          }
        }
      }
    }

    // Check E: Oral / Perioral / Nasal Interior Cavity Barrier (All Zones `0..4`, Roots & Shafts)
    if (
      Math.abs(x - cranCx) <= faceUnit * 0.38 &&
      y >= chinY + faceUnit * 0.02 &&
      y <= noseY + faceUnit * 0.04 &&
      z > cranCz - cranRz * 0.28
    ) {
      const faceBarrierZ = semantics.getFaceSkinBarrierZ(x, y);
      if (Number.isFinite(faceBarrierZ)) {
        const oralAllowance =
          groupId !== 0 && isRootZone
            ? Math.max(0.0045, 3.6 * mmFacial)
            : Math.max(0.003, 2.6 * mmFacial);
        if (z < faceBarrierZ - oralAllowance) {
          const oralPen = faceBarrierZ - oralAllowance - z;
          if (oralPen > maxPen) {
            maxPen = oralPen;
            pushX = 0;
            pushY = 0;
            pushZ = 1;
          }
        }
      }
    }

    outPushDir[0] = pushX;
    outPushDir[1] = pushY;
    outPushDir[2] = pushZ;
    return maxPen;
  };

  // -------------------------------------------------------------------------
  // 4. Cuff-Aware & Watertight-Shell-Aware Support Helpers for Open-Air Neck Bridge Removal
  // -------------------------------------------------------------------------
  const defaultCuffAxialPad = Math.max(0.032, faceUnit * 0.068);
  const isInsideCuffChannel = (
    px: number,
    py: number,
    pz: number,
    axialPad = defaultCuffAxialPad,
    radialScale = 1.25
  ): boolean => {
    for (let ci = 0; ci < cuffs.length; ci++) {
      const cuff = cuffs[ci];
      if (py < cuff.minY - axialPad || py > cuff.maxY + axialPad) continue;
      const rcx = px - cuff.center[0];
      const rcy = py - cuff.center[1];
      const rcz = pz - cuff.center[2];
      const axProj =
        rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
      const halfSpan =
        Math.max(0.012, (cuff.maxY - cuff.minY) * 0.82) + axialPad;
      if (Math.abs(axProj) > halfSpan) continue;
      const radX = rcx - axProj * cuff.axis[0];
      const radY = rcy - axProj * cuff.axis[1];
      const radZ = rcz - axProj * cuff.axis[2];
      const radDist = Math.hypot(radX, radY, radZ);
      if (radDist <= cuff.outerRadius * radialScale + 0.006) {
        return true;
      }
    }
    return false;
  };

  /**
   * Checks whether segment `A -> B` passes through or steps across any keyed rigid cuff channel
   * (including reclaimed brown+cyan UV-seam bleed collars on single-mesh Tripo GLBs!).
   */
  const doesSegmentPassCuff = (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number
  ): boolean => {
    if (cuffs.length === 0) return false;
    const segMinY = Math.min(ay, by) - defaultCuffAxialPad;
    const segMaxY = Math.max(ay, by) + defaultCuffAxialPad;
    const dy = by - ay;
    for (let ci = 0; ci < cuffs.length; ci++) {
      const cuff = cuffs[ci];
      if (segMaxY < cuff.minY || segMinY > cuff.maxY) continue;
      const tY =
        Math.abs(dy) > 1e-6 ? clamp((cuff.center[1] - ay) / dy, 0, 1) : 0.5;
      for (let s = 0; s < 5; s++) {
        const t = s === 0 ? tY : s * 0.2 - 0.05;
        const tc = clamp(t, 0, 1);
        const qx = ax + (bx - ax) * tc;
        const qy = ay + (by - ay) * tc;
        const qz = az + (bz - az) * tc;
        if (isInsideCuffChannel(qx, qy, qz, defaultCuffAxialPad, 1.3)) {
          return true;
        }
      }
    }
    return false;
  };

  // Returns `[distSq, domainTag]` to nearest active hair (`zId === 0`), accessory cuff (`zId === -2`),
  // or reclaimed cuff-seam triangle:
  // `domainTag`: 0 = attached hair, 1 = detached plait/tail hair, 2 = rigid cuff accessory, -1 = none nearby.
  const supportHitInfo = new Float32Array(2);
  const queryNearestHairOrCuffSupport = (
    px: number,
    py: number,
    pz: number,
    maxDist: number
  ): void => {
    let bestD2 = maxDist * maxDist;
    let bestTri = -1;
    const gx = Math.floor(px * invSupportCell);
    const gy = Math.floor(py * invSupportCell);
    const gz = Math.floor(pz * invSupportCell);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          let ni = supportHead[hashCell3D(gx + dx, gy + dy, gz + dz)];
          while (ni !== -1) {
            const t = supportNodeTri[ni];
            const d2 = closestPointOnTriangleBary(
              px,
              py,
              pz,
              samples[t],
              baryScratch
            );
            if (d2 < bestD2) {
              bestD2 = d2;
              bestTri = t;
            }
            ni = supportNodeNext[ni];
          }
        }
      }
    }
    supportHitInfo[0] = bestD2;
    if (bestTri === -1) {
      supportHitInfo[1] = -1;
    } else if (
      triangleZoneIds[bestTri] === -2 ||
      (falseSpillSkinMask[bestTri] === 1 &&
        isInsideCuffChannel(px, py, pz, 0.02, 1.6))
    ) {
      supportHitInfo[1] = 2;
    } else if (detachedHairMask && detachedHairMask[bestTri] === 1) {
      supportHitInfo[1] = 1;
    } else {
      supportHitInfo[1] = 0;
    }
  };

  const maxSupportSurfDist = Math.max(0.022, faceUnit * 0.088);
  const maxSupportSurfSq = maxSupportSurfDist * maxSupportSurfDist;
  const minTrueBridgeAirRun = Math.max(0.024, faceUnit * 0.095);
  const minBridgeChordDist = Math.max(0.032, faceUnit * 0.13);
  const minBridgeChordSq = minBridgeChordDist * minBridgeChordDist;
  const longSingleSegJumpDist = Math.max(0.075, faceUnit * 0.24);
  const longSingleSegJumpSq = longSingleSegJumpDist * longSingleSegJumpDist;
  const minTrimmedPrefixArc = Math.max(0.028, faceUnit * 0.12);

  // -------------------------------------------------------------------------
  // 5. Evaluate All Strands: Deflect Shallow Skin Grazes, Remove Open-Air Neck Bridges,
  //    and Cull Impossible Body-Interior Strands
  // -------------------------------------------------------------------------
  const keepMask = new Uint8Array(S).fill(1);
  const pos = cloud.positions;
  const segments = P - 1;
  const pushDir = new Float32Array(3);
  const segLengths = new Float32Array(segments);
  const vertAdjusted = new Uint8Array(P);
  const ptSupported = new Uint8Array(P);
  const ptCuff = new Uint8Array(P);
  const ptDomain = new Int8Array(P);
  const segCuffPass = new Uint8Array(segments);

  let culledCount = 0;

  for (let sIdx = 0; sIdx < S; sIdx++) {
    const groupId = cloud.strandGroupIds[sIdx];
    const base = sIdx * P * 3;

    // 5A. Root validity check: roots originating inside the oral cavity, hollow mannequin neck/throat/chest,
    //     or deep behind face skin cannot physically exist. (Detached braid/tail roots have `bodyDepth === 0`!)
    const rx = pos[base];
    const ry = pos[base + 1];
    const rz = pos[base + 2];
    const rootPen = queryInteriorPenetration(rx, ry, rz, 0, 0, groupId, pushDir);
    const facialRootCullThresh = Math.max(0.004, 2.6 * mmFacial);
    const inAnteriorOralRootBox =
      Math.abs(rx - cranCx) <= faceUnit * 0.38 &&
      ry >= chinY + faceUnit * 0.02 &&
      ry <= noseY + faceUnit * 0.04 &&
      rz > cranCz - cranRz * 0.28;
    const cranialRootCullThresh = Math.max(0.028, faceUnit * 0.062);
    if (
      (groupId === 0 && ry < chinY - faceUnit * 0.02 && rootPen > 0.003) ||
      (groupId === 0 && inAnteriorOralRootBox && rootPen > 0.0045) ||
      (groupId === 0 && rootPen > cranialRootCullThresh) ||
      (groupId !== 0 && rootPen > facialRootCullThresh)
    ) {
      keepMask[sIdx] = 0;
      culledCount++;
      continue;
    }
    // Gently seat sub-dermal cranial follicles (`rootDepth = 0.88` above `chinY`) onto the outer skin shell
    if (
      groupId === 0 &&
      rootPen > 0.001 &&
      ry >= chinY - faceUnit * 0.02 &&
      !inAnteriorOralRootBox
    ) {
      pos[base] += pushDir[0] * (rootPen + 0.0008);
      pos[base + 1] += pushDir[1] * (rootPen + 0.0008);
      pos[base + 2] += pushDir[2] * (rootPen + 0.0008);
    }

    // 5A-2. Gentle Outer Cuff Silhouette Containment & Excursion-Only Open-Air Bridge Removal (`groupId === 0`)
    if (groupId === 0) {
      let cuffAdjusted = false;
      if (cuffs.length > 0) {
        for (let p = 1; p < P; p++) {
          const idx = base + p * 3;
          const px = pos[idx];
          const py = pos[idx + 1];
          const pz = pos[idx + 2];
          for (let ci = 0; ci < cuffs.length; ci++) {
            const cuff = cuffs[ci];
            if (py < cuff.minY - 0.0015 || py > cuff.maxY + 0.0015) continue;
            const rcx = px - cuff.center[0];
            const rcy = py - cuff.center[1];
            const rcz = pz - cuff.center[2];
            const axProj =
              rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
            const radX = rcx - axProj * cuff.axis[0];
            const radY = rcy - axProj * cuff.axis[1];
            const radZ = rcz - axProj * cuff.axis[2];
            const radDist = Math.hypot(radX, radY, radZ);
            // On single-mesh Tripo GLBs, the cyan cuff is painted directly on the outer braid waist surface;
            // only tuck points poking outside `outerRadius * 1.02` back to `outerRadius * 0.96` (never crush innerRadius!).
            if (
              radDist > cuff.outerRadius * 1.02 &&
              radDist <= cuff.outerRadius * 1.38 + 0.008
            ) {
              const maxR = Math.max(0.0035, cuff.outerRadius * 0.96);
              const sClamp = maxR / radDist;
              pos[idx] = cuff.center[0] + axProj * cuff.axis[0] + radX * sClamp;
              pos[idx + 1] =
                cuff.center[1] + axProj * cuff.axis[1] + radY * sClamp;
              pos[idx + 2] =
                cuff.center[2] + axProj * cuff.axis[2] + radZ * sClamp;
              cuffAdjusted = true;
            }
          }
        }
      }

      if (volume.isEmptyExteriorAirBetween) {
        const checkExtOpenAir = volume.isExteriorOpenAirPoint;
        const clearAirSurfDist = Math.max(0.028, faceUnit * 0.115);
        const clearAirSurfSq = clearAirSurfDist * clearAirSurfDist;

        for (let p = 0; p < P; p++) {
          const idx = base + p * 3;
          const px = pos[idx];
          const py = pos[idx + 1];
          const pz = pos[idx + 2];
          if (p < segments) {
            segCuffPass[p] = doesSegmentPassCuff(
              px,
              py,
              pz,
              pos[idx + 3],
              pos[idx + 4],
              pos[idx + 5]
            )
              ? 1
              : 0;
          }
          const inCuff = isInsideCuffChannel(px, py, pz);
          ptCuff[p] = inCuff ? 1 : 0;
          if (inCuff) {
            ptSupported[p] = 1;
            ptDomain[p] = 2;
          } else {
            const insideWatertightHairShell =
              checkExtOpenAir !== undefined &&
              !checkExtOpenAir(px, py, pz) &&
              sampleDepthGridTrilinear(bodyDepthGrid, px, py, pz) <= 0.002;
            const hDepth = sampleDepthGridTrilinear(hairDepthGrid, px, py, pz);
            queryNearestHairOrCuffSupport(
              px,
              py,
              pz,
              Math.max(0.036, maxSupportSurfDist * 1.9)
            );
            ptDomain[p] = supportHitInfo[1];
            ptSupported[p] =
              insideWatertightHairShell ||
              hDepth > 0.0005 ||
              (supportHitInfo[1] >= 0 && supportHitInfo[0] <= maxSupportSurfSq)
                ? 1
                : 0;
          }
        }

        const isPointInClearOpenAir = (
          px: number,
          py: number,
          pz: number
        ): boolean => {
          if (isInsideCuffChannel(px, py, pz)) return false;
          if (checkExtOpenAir !== undefined && !checkExtOpenAir(px, py, pz)) {
            return false;
          }
          if (sampleDepthGridTrilinear(hairDepthGrid, px, py, pz) > 0.0004) {
            return false;
          }
          queryNearestHairOrCuffSupport(px, py, pz, clearAirSurfDist);
          return supportHitInfo[1] < 0 || supportHitInfo[0] > clearAirSurfSq;
        };

        const measureSegmentOpenAirRun = (
          ax: number,
          ay: number,
          az: number,
          bx: number,
          by: number,
          bz: number
        ): number => {
          const segLen = Math.hypot(bx - ax, by - ay, bz - az);
          if (segLen <= 1e-6) return 0;
          let airHits = 0;
          const SAMPLES = 4;
          for (let s = 1; s <= SAMPLES; s++) {
            const t = s / (SAMPLES + 1);
            if (
              isPointInClearOpenAir(
                ax + (bx - ax) * t,
                ay + (by - ay) * t,
                az + (bz - az) * t
              )
            ) {
              airHits++;
            }
          }
          return segLen * (airHits / SAMPLES);
        };

        let bridgeCutP = -1;
        let bridgeAirLen = 0;

        // Unified Excursion & Domain-Cross Open-Air Bridge Detector:
        // Only cuts when the strand ACTUALLY leaves support at `pLeave`, travels `>= minTrueBridgeAirRun`
        // along its polyline through genuine exterior open air (never passing through a cuff channel or
        // enclosed 3D braid/tail shell!), and RE-LANDS on supported hair/cuff at `pLand < P` across a gap!
        let p = 1;
        while (p < P) {
          if (!ptSupported[p]) {
            const pLeave = p - 1;
            let pEndAir = p;
            while (pEndAir + 1 < P && !ptSupported[pEndAir + 1]) {
              pEndAir++;
            }
            const pLand = pEndAir + 1;
            if (
              pLand < P &&
              (ptSupported[pLeave] || pLeave === 0) &&
              ptSupported[pLand]
            ) {
              let passedCuff = Boolean(ptCuff[pLeave] || ptCuff[pLand]);
              let polyOpenAirLen = 0;
              for (let k = pLeave; k < pLand; k++) {
                if (segCuffPass[k] || ptCuff[k]) {
                  passedCuff = true;
                  break;
                }
                const k0 = base + k * 3;
                const k1 = k0 + 3;
                polyOpenAirLen += measureSegmentOpenAirRun(
                  pos[k0],
                  pos[k0 + 1],
                  pos[k0 + 2],
                  pos[k1],
                  pos[k1 + 1],
                  pos[k1 + 2]
                );
              }

              if (!passedCuff && polyOpenAirLen >= minTrueBridgeAirRun) {
                const sx0 = pos[base + pLeave * 3];
                const sy0 = pos[base + pLeave * 3 + 1];
                const sz0 = pos[base + pLeave * 3 + 2];
                const lx = pos[base + pLand * 3];
                const ly = pos[base + pLand * 3 + 1];
                const lz = pos[base + pLand * 3 + 2];
                const horizJump = Math.hypot(lx - sx0, lz - sz0);
                const vertDrop = sy0 - ly;
                const domA = ptDomain[pLeave];
                const domB = ptDomain[pLand];
                const domainChanged =
                  (domA === 0 && domB === 1) || (domA === 1 && domB === 0);
                const crossedMidlineGap =
                  (sx0 - noseX) * (lx - noseX) < -0.0004 &&
                  Math.abs(lx - sx0) > faceUnit * 0.16;
                const isCrossGapBridge =
                  vertDrop <= 0.0015 ||
                  crossedMidlineGap ||
                  (domainChanged
                    ? horizJump > 0.52 * vertDrop
                    : horizJump > 0.65 * vertDrop);
                const chordD2 =
                  (lx - sx0) * (lx - sx0) +
                  (ly - sy0) * (ly - sy0) +
                  (lz - sz0) * (lz - sz0);

                if (
                  isCrossGapBridge &&
                  chordD2 >= minBridgeChordSq &&
                  volume.isEmptyExteriorAirBetween(
                    sx0,
                    sy0,
                    sz0,
                    lx,
                    ly,
                    lz,
                    minTrueBridgeAirRun
                  )
                ) {
                  bridgeCutP = p;
                  bridgeAirLen = polyOpenAirLen;
                  break;
                }
              }
            }
            p = pEndAir + 1;
            continue;
          }

          // Coarse single-segment jump (`p - 1 -> p`) straight across exterior open air between two disconnected domains/sides
          if (
            ptSupported[p - 1] &&
            !segCuffPass[p - 1] &&
            !ptCuff[p - 1] &&
            !ptCuff[p]
          ) {
            const i0 = base + (p - 1) * 3;
            const i1 = base + p * 3;
            const ax = pos[i0];
            const ay = pos[i0 + 1];
            const az = pos[i0 + 2];
            const bx = pos[i1];
            const by = pos[i1 + 1];
            const bz = pos[i1 + 2];
            const segD2 =
              (bx - ax) * (bx - ax) +
              (by - ay) * (by - ay) +
              (bz - az) * (bz - az);
            const domA = ptDomain[p - 1];
            const domB = ptDomain[p];
            const domainChanged =
              (domA === 0 && domB === 1) || (domA === 1 && domB === 0);
            const crossedMidlineGap =
              (ax - noseX) * (bx - noseX) < -0.0004 &&
              Math.abs(bx - ax) > faceUnit * 0.18;
            if (
              segD2 >= minBridgeChordSq &&
              (domainChanged ||
                crossedMidlineGap ||
                segD2 >= longSingleSegJumpSq)
            ) {
              const horizJump = Math.hypot(bx - ax, bz - az);
              const vertDrop = ay - by;
              const isCrossGapBridge =
                vertDrop <= 0.0015 ||
                crossedMidlineGap ||
                (domainChanged
                  ? horizJump > 0.52 * vertDrop
                  : horizJump > 0.95 * vertDrop);
              const segAirRun = measureSegmentOpenAirRun(ax, ay, az, bx, by, bz);
              if (
                isCrossGapBridge &&
                segAirRun >= minTrueBridgeAirRun * 0.75 &&
                volume.isEmptyExteriorAirBetween(
                  ax,
                  ay,
                  az,
                  bx,
                  by,
                  bz,
                  minTrueBridgeAirRun
                )
              ) {
                bridgeCutP = p;
                bridgeAirLen = segAirRun;
                break;
              }
            }
          }
          p++;
        }

        if (bridgeCutP > 0) {
          let prefixArc = 0;
          for (let k = 1; k < bridgeCutP; k++) {
            const k0 = base + (k - 1) * 3;
            const k1 = base + k * 3;
            prefixArc += Math.hypot(
              pos[k1] - pos[k0],
              pos[k1 + 1] - pos[k0 + 1],
              pos[k1 + 2] - pos[k0 + 2]
            );
          }
          if (
            bridgeCutP <= Math.max(5, Math.floor(P * 0.25)) ||
            prefixArc < minTrimmedPrefixArc ||
            bridgeAirLen > prefixArc * 1.1
          ) {
            keepMask[sIdx] = 0;
            culledCount++;
            continue;
          }
          // Smoothly resample valid cranial prefix [0 .. bridgeCutP - 1] across all P points so zero open-air bridge remains
          const validCount = bridgeCutP;
          const prefixCopy = new Float32Array(validCount * 3);
          prefixCopy.set(pos.subarray(base, base + validCount * 3));
          for (let q = 1; q < P; q++) {
            const u = (q / segments) * (validCount - 1);
            const k0 = Math.min(validCount - 1, Math.floor(u));
            const k1 = Math.min(validCount - 1, k0 + 1);
            const f = u - k0;
            const inv = 1 - f;
            pos[base + q * 3] =
              prefixCopy[k0 * 3] * inv + prefixCopy[k1 * 3] * f;
            pos[base + q * 3 + 1] =
              prefixCopy[k0 * 3 + 1] * inv + prefixCopy[k1 * 3 + 1] * f;
            pos[base + q * 3 + 2] =
              prefixCopy[k0 * 3 + 2] * inv + prefixCopy[k1 * 3 + 2] * f;
          }
          cuffAdjusted = true;
        }
      }

      if (cuffAdjusted) {
        recomputeStrandBishopFrame(cloud, sIdx);
      }
    }

    let maxShaftPen = 0;
    let penVertCount = 0;
    vertAdjusted.fill(0);

    for (let p = 1; p < P; p++) {
      const idx = base + p * 3;
      const tNorm = p / segments;
      const px = pos[idx];
      const py = pos[idx + 1];
      const pz = pos[idx + 2];

      const pen = queryInteriorPenetration(
        px,
        py,
        pz,
        p,
        tNorm,
        groupId,
        pushDir
      );
      if (pen > maxShaftPen) maxShaftPen = pen;
      if (p >= 2 && pen > 0.0075) penVertCount++;

      // Also check segment midpoint so long segments slicing chords through neck/jaw/skull are caught
      const mx = 0.5 * (pos[idx - 3] + px);
      const my = 0.5 * (pos[idx - 2] + py);
      const mz = 0.5 * (pos[idx - 1] + pz);
      const midPen = queryInteriorPenetration(
        mx,
        my,
        mz,
        p,
        (p - 0.5) / segments,
        groupId,
        pushDir
      );
      if (midPen > maxShaftPen) maxShaftPen = midPen;
      if (p >= 2 && midPen > 0.0085 && pen <= 0.0075) penVertCount++;
    }

    if (maxShaftPen <= 0.0005) {
      continue;
    }

    const shaftVerts = Math.max(1, P - 2);
    const penFraction = penVertCount / shaftVerts;

    // Deeply intersecting or multi-segment deep interior strands are physically impossible -> cull cleanly!
    // (Shallow 1-3 mm scalp grazes proceed to 5B outward deflection and strict residualPen verification.)
    if (
      groupId === 0
        ? maxShaftPen > 0.0185 || penFraction >= 0.25
        : maxShaftPen > Math.max(0.024, 5.5 * mmFacial)
    ) {
      keepMask[sIdx] = 0;
      culledCount++;
      continue;
    }

    // 5B. Shallow grazing exterior strand:
    //     Save original segment lengths, push grazing vertices outward, relax, and re-verify!
    for (let p = 0; p < segments; p++) {
      const i0 = base + p * 3;
      const i1 = i0 + 3;
      segLengths[p] = Math.hypot(
        pos[i1] - pos[i0],
        pos[i1 + 1] - pos[i0 + 1],
        pos[i1 + 2] - pos[i0 + 2]
      );
    }

    const projectSkin =
      groupId === 0 ? volume.projectOutsideMannequinSkin : undefined;
    const isAboveEarRoot =
      ry >= semantics.earCenter[1] - semantics.earRadii[1] * 0.16;

    const clearPad =
      groupId === 0 ? 0.0018 : Math.min(0.0012, 0.22 * mmFacial);

    for (let pass = 0; pass < 2; pass++) {
      for (let p = 1; p < P; p++) {
        const idx = base + p * 3;
        const tNorm = p / segments;
        let px = pos[idx];
        let py = pos[idx + 1];
        let pz = pos[idx + 2];
        const pen = queryInteriorPenetration(
          px,
          py,
          pz,
          p,
          tNorm,
          groupId,
          pushDir
        );
        if (pen > 0) {
          const rootEase =
            groupId === 0 ? 1.0 : p === 1 ? 0.45 : p === 2 ? 0.78 : 1.0;
          const lift = (pen + clearPad) * rootEase;
          px += pushDir[0] * lift;
          py += pushDir[1] * lift;
          pz += pushDir[2] * lift;
          if (
            projectSkin &&
            projectSkin(px, py, pz, 0.0018, baryScratch, isAboveEarRoot)
          ) {
            px = baryScratch[0];
            py = baryScratch[1];
            pz = baryScratch[2];
          }
          pos[idx] = px;
          pos[idx + 1] = py;
          pos[idx + 2] = pz;
          vertAdjusted[p] = 1;
        }

        // Midpoint chord push
        const mx = 0.5 * (pos[idx - 3] + pos[idx]);
        const my = 0.5 * (pos[idx - 2] + pos[idx + 1]);
        const mz = 0.5 * (pos[idx - 1] + pos[idx + 2]);
        const midPen = queryInteriorPenetration(
          mx,
          my,
          mz,
          p,
          (p - 0.5) / segments,
          groupId,
          pushDir
        );
        if (midPen > 0.0005) {
          const lift = midPen + clearPad;
          const p1Gain = groupId === 0 ? 1.25 : 0.48;
          if (p > 1) {
            pos[idx - 3] += pushDir[0] * lift * 0.65;
            pos[idx - 2] += pushDir[1] * lift * 0.65;
            pos[idx - 1] += pushDir[2] * lift * 0.65;
            vertAdjusted[p - 1] = 1;
          }
          pos[idx] += pushDir[0] * lift * (p === 1 ? p1Gain : 0.85);
          pos[idx + 1] += pushDir[1] * lift * (p === 1 ? p1Gain : 0.85);
          pos[idx + 2] += pushDir[2] * lift * (p === 1 ? p1Gain : 0.85);
          vertAdjusted[p] = 1;
        }
      }

      // Light forward segment-length restoration so deflected curves don't stretch kinkily
      for (let p = 1; p < P; p++) {
        if (!vertAdjusted[p] && !vertAdjusted[p - 1]) continue;
        const i0 = base + (p - 1) * 3;
        const i1 = base + p * 3;
        const dx = pos[i1] - pos[i0];
        const dy = pos[i1 + 1] - pos[i0 + 1];
        const dz = pos[i1 + 2] - pos[i0 + 2];
        const curLen = Math.hypot(dx, dy, dz);
        const targetLen = segLengths[p - 1];
        if (curLen > 1e-6 && targetLen > 1e-6) {
          const blendLen = curLen * 0.35 + targetLen * 0.65;
          const scale = blendLen / curLen;
          pos[i1] = pos[i0] + dx * scale;
          pos[i1 + 1] = pos[i0 + 1] + dy * scale;
          pos[i1 + 2] = pos[i0 + 2] + dz * scale;
        }
      }
    }

    // For short facial bristles (`groupId !== 0`), smooth any deflected interior vertices so cleanup never introduces a root kink
    if (groupId !== 0) {
      let anyDeflected = false;
      for (let p = 1; p < P; p++) {
        if (vertAdjusted[p]) {
          anyDeflected = true;
          break;
        }
      }
      if (anyDeflected) {
        for (let sp = 0; sp < 2; sp++) {
          for (let p = 1; p < segments; p++) {
            const im = base + (p - 1) * 3;
            const ic = base + p * 3;
            const ip = base + (p + 1) * 3;
            pos[ic] = 0.22 * pos[im] + 0.56 * pos[ic] + 0.22 * pos[ip];
            pos[ic + 1] =
              0.22 * pos[im + 1] + 0.56 * pos[ic + 1] + 0.22 * pos[ip + 1];
            pos[ic + 2] =
              0.22 * pos[im + 2] + 0.56 * pos[ic + 2] + 0.22 * pos[ip + 2];
          }
        }
      }
    }

    // Re-verify that deflection completely cleared the interior; if still trapped inside, cull!
    let residualPen = 0;
    for (let p = 1; p < P; p++) {
      const idx = base + p * 3;
      const pen = queryInteriorPenetration(
        pos[idx],
        pos[idx + 1],
        pos[idx + 2],
        p,
        p / segments,
        groupId,
        pushDir
      );
      if (pen > residualPen) residualPen = pen;
    }
    const maxResidual = groupId === 0 ? 0.0035 : 0.0085;
    if (residualPen > maxResidual) {
      keepMask[sIdx] = 0;
      culledCount++;
    } else {
      recomputeStrandBishopFrame(cloud, sIdx);
    }
  }

  if (culledCount === 0) {
    return cloud;
  }

  const keptCount = S - culledCount;
  if (keptCount <= 0) {
    return {
      strandCount: 0,
      pointsPerStrand: P,
      resolvedGenerationMethod: cloud.resolvedGenerationMethod,
      positions: new Float32Array(0),
      tangents: new Float32Array(0),
      sideVectors: new Float32Array(0),
      fiberNormals: new Float32Array(0),
      proxyNormals: new Float32Array(0),
      colors: new Float32Array(0),
      pointMeta: new Float32Array(0),
      strandGroupIds: new Uint8Array(0),
      strandGuideFlags: new Uint8Array(0),
      strandWidthScales: cloud.strandWidthScales
        ? new Float32Array(0)
        : undefined,
    };
  }

  // Compact kept strands into tight contiguous SoA buffers & ensure at least 1 simulation guide per group
  const stride = P * 3;
  const totalFloats = keptCount * stride;
  const newPositions = new Float32Array(totalFloats);
  const newTangents = new Float32Array(totalFloats);
  const newSideVectors = new Float32Array(totalFloats);
  const newFiberNormals = new Float32Array(totalFloats);
  const newProxyNormals = new Float32Array(totalFloats);
  const newColors = new Float32Array(totalFloats);
  const newPointMeta = new Float32Array(totalFloats);
  const newGroupIds = new Uint8Array(keptCount);
  const newGuideFlags = new Uint8Array(keptCount);
  const newWidthScales = cloud.strandWidthScales
    ? new Float32Array(keptCount)
    : undefined;

  const groupHasGuide = new Uint8Array(8);
  const groupFirstIdx = new Int32Array(8).fill(-1);

  let dst = 0;
  for (let sIdx = 0; sIdx < S; sIdx++) {
    if (!keepMask[sIdx]) continue;
    const srcOff = sIdx * stride;
    const dstOff = dst * stride;

    newPositions.set(cloud.positions.subarray(srcOff, srcOff + stride), dstOff);
    newTangents.set(cloud.tangents.subarray(srcOff, srcOff + stride), dstOff);
    newSideVectors.set(
      cloud.sideVectors.subarray(srcOff, srcOff + stride),
      dstOff
    );
    newFiberNormals.set(
      cloud.fiberNormals.subarray(srcOff, srcOff + stride),
      dstOff
    );
    newProxyNormals.set(
      cloud.proxyNormals.subarray(srcOff, srcOff + stride),
      dstOff
    );
    newColors.set(cloud.colors.subarray(srcOff, srcOff + stride), dstOff);
    newPointMeta.set(cloud.pointMeta.subarray(srcOff, srcOff + stride), dstOff);

    const gid = cloud.strandGroupIds[sIdx];
    const gFlag = cloud.strandGuideFlags[sIdx];
    newGroupIds[dst] = gid;
    newGuideFlags[dst] = gFlag;
    if (newWidthScales && cloud.strandWidthScales) {
      newWidthScales[dst] = cloud.strandWidthScales[sIdx];
    }
    if (gid < 8) {
      if (groupFirstIdx[gid] === -1) groupFirstIdx[gid] = dst;
      if (gFlag === 1) groupHasGuide[gid] = 1;
    }
    dst++;
  }

  for (let g = 0; g < 8; g++) {
    if (groupFirstIdx[g] !== -1 && !groupHasGuide[g]) {
      newGuideFlags[groupFirstIdx[g]] = 1;
    }
  }

  return {
    strandCount: keptCount,
    pointsPerStrand: P,
    resolvedGenerationMethod: cloud.resolvedGenerationMethod,
    positions: newPositions,
    tangents: newTangents,
    sideVectors: newSideVectors,
    fiberNormals: newFiberNormals,
    proxyNormals: newProxyNormals,
    colors: newColors,
    pointMeta: newPointMeta,
    strandGroupIds: newGroupIds,
    strandGuideFlags: newGuideFlags,
    strandWidthScales: newWidthScales,
  };
}
