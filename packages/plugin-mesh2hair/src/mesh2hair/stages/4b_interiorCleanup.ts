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

/**
 * Stage 4b: Automatic Cleanup of Impossible Interior-Mesh Hair Strands.
 *
 * Detects and removes/deflects strands that physically intersect the interior cavity of the source mesh
 * (e.g., hollow throat/jaw/neck/chest interior on open-bottom busts or deep inner-skull chords)
 * while preserving 100% of valid dermal scalp roots and intentional outer lock volume fill.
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
  const { triangleZoneIds, semantics, inferredRootPositions, inferredRootNormals, activeSampleIndices, sampleGroupIds } =
    volume;

  const [noseX, noseY] = semantics.noseTip;
  const [cranCx, , cranCz] = semantics.craniumCenter;
  const [, , cranRz] = semantics.craniumRadii;
  const { chinY, faceUnit } = semantics;

  // -------------------------------------------------------------------------
  // 1. Build 64^3 Orthogonal Scanline Source-Mesh Interior Grid + Chamfer SDF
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

  // Per-ray hit arrays: each entry stores signed coordinate (`+coord` if ray-aligned normal >= 0, `-coord - 100` encoded via parallel arrays)
  const hitsXCoord: number[][] = Array.from({ length: G2 }, () => []);
  const hitsXSign: number[][] = Array.from({ length: G2 }, () => []);
  const hitsZCoord: number[][] = Array.from({ length: G2 }, () => []);
  const hitsZSign: number[][] = Array.from({ length: G2 }, () => []);
  const hitsYCoord: number[][] = Array.from({ length: G2 }, () => []);
  const hitsYSign: number[][] = Array.from({ length: G2 }, () => []);

  for (let t = 0; t < totalTris; t++) {
    const s = samples[t];
    if (s.area < 1e-10) continue;

    // 1A. Rasterize onto X-rays (2D projection onto Y-Z)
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
          }
        }
      }
    }

    // 1B. Rasterize onto Z-rays (2D projection onto X-Y)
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
          }
        }
      }
    }

    // 1C. Rasterize onto Y-rays (2D projection onto X-Z, used for upward +Y ceiling check on open-bottom busts)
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
          }
        }
      }
    }
  }

  const sortAndDedupRay = (coords: number[], signs: number[]) => {
    const n = coords.length;
    if (n <= 1) return;
    // Insertion sort (average ray has 2..8 intersections)
    for (let i = 1; i < n; i++) {
      const c = coords[i];
      const sg = signs[i];
      let j = i - 1;
      while (j >= 0 && coords[j] > c) {
        coords[j + 1] = coords[j];
        signs[j + 1] = signs[j];
        j--;
      }
      coords[j + 1] = c;
      signs[j + 1] = sg;
    }
    let write = 1;
    for (let i = 1; i < n; i++) {
      if (
        coords[i] - coords[write - 1] < 0.0018 &&
        signs[i] === signs[write - 1]
      ) {
        continue;
      }
      coords[write] = coords[i];
      signs[write] = signs[i];
      write++;
    }
    coords.length = write;
    signs.length = write;
  };

  for (let r = 0; r < G2; r++) {
    sortAndDedupRay(hitsXCoord[r], hitsXSign[r]);
    sortAndDedupRay(hitsZCoord[r], hitsZSign[r]);
    sortAndDedupRay(hitsYCoord[r], hitsYSign[r]);
  }

  const insideGrid = new Uint8Array(G3);
  for (let iz = 0; iz < G; iz++) {
    for (let iy = 0; iy < G; iy++) {
      const cy = minY + (iy + 0.5) * stepY;
      const cz = minZ + (iz + 0.5) * stepZ;
      const rxIdx = iz * G + iy;
      const xCoords = hitsXCoord[rxIdx];
      const xSigns = hitsXSign[rxIdx];
      const xLen = xCoords.length;

      for (let ix = 0; ix < G; ix++) {
        const cx = minX + (ix + 0.5) * stepX;

        let backVotes = 0;
        let frontVotes = 0;

        // X-axis check (-X and +X nearest intersections)
        let negXBack = false;
        let posXBack = false;
        if (xLen > 0) {
          let split = 0;
          while (split < xLen && xCoords[split] < cx) split++;
          if (split > 0) {
            if (xSigns[split - 1] < 0) {
              negXBack = true;
              backVotes++;
            } else {
              frontVotes++;
            }
          }
          if (split < xLen) {
            if (xSigns[split] > 0) {
              posXBack = true;
              backVotes++;
            } else {
              frontVotes++;
            }
          }
        }

        // Z-axis check (-Z and +Z nearest intersections)
        let negZBack = false;
        let posZBack = false;
        const rzIdx = iy * G + ix;
        const zCoords = hitsZCoord[rzIdx];
        const zSigns = hitsZSign[rzIdx];
        const zLen = zCoords.length;
        if (zLen > 0) {
          let split = 0;
          while (split < zLen && zCoords[split] < cz) split++;
          if (split > 0) {
            if (zSigns[split - 1] < 0) {
              negZBack = true;
              backVotes++;
            } else {
              frontVotes++;
            }
          }
          if (split < zLen) {
            if (zSigns[split] > 0) {
              posZBack = true;
              backVotes++;
            } else {
              frontVotes++;
            }
          }
        }

        // +Y ceiling check (open-bottom busts have no -Y floor)
        const ryIdx = iz * G + ix;
        const yCoords = hitsYCoord[ryIdx];
        const ySigns = hitsYSign[ryIdx];
        const yLen = yCoords.length;
        if (yLen > 0) {
          let split = 0;
          while (split < yLen && yCoords[split] <= cy) split++;
          if (split < yLen) {
            if (ySigns[split] > 0) {
              backVotes++;
            } else {
              frontVotes++;
            }
          }
        }

        const enclosedHoriz =
          (negXBack && posXBack) || (negZBack && posZBack);
        if (backVotes >= 3 && backVotes > frontVotes && enclosedHoriz) {
          insideGrid[iz * G2 + iy * G + ix] = 1;
        }
      }
    }
  }

  // 3D Chamfer Distance Transform over `insideGrid` -> metric depth to outside air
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

  const sampleSourceDepthAndGrad = (
    x: number,
    y: number,
    z: number,
    outGrad: Float32Array
  ): number => {
    const fx = (x - minX) * invStepX - 0.5;
    const fy = (y - minY) * invStepY - 0.5;
    const fz = (z - minZ) * invStepZ - 0.5;
    if (fx < 0 || fy < 0 || fz < 0 || fx >= G - 1 || fy >= G - 1 || fz >= G - 1) {
      outGrad[0] = 0;
      outGrad[1] = 1;
      outGrad[2] = 0;
      return 0;
    }
    const ix = Math.floor(fx);
    const iy = Math.floor(fy);
    const iz = Math.floor(fz);
    const tx = fx - ix;
    const ty = fy - iy;
    const tz = fz - iz;

    const c000 = depthGrid[iz * G2 + iy * G + ix];
    const c100 = depthGrid[iz * G2 + iy * G + ix + 1];
    const c010 = depthGrid[iz * G2 + (iy + 1) * G + ix];
    const c110 = depthGrid[iz * G2 + (iy + 1) * G + ix + 1];
    const c001 = depthGrid[(iz + 1) * G2 + iy * G + ix];
    const c101 = depthGrid[(iz + 1) * G2 + iy * G + ix + 1];
    const c011 = depthGrid[(iz + 1) * G2 + (iy + 1) * G + ix];
    const c111 = depthGrid[(iz + 1) * G2 + (iy + 1) * G + ix + 1];

    const c00 = c000 * (1 - tx) + c100 * tx;
    const c10 = c010 * (1 - tx) + c110 * tx;
    const c01 = c001 * (1 - tx) + c101 * tx;
    const c11 = c011 * (1 - tx) + c111 * tx;
    const c0 = c00 * (1 - ty) + c10 * ty;
    const c1 = c01 * (1 - ty) + c11 * ty;
    const depth = c0 * (1 - tz) + c1 * tz;

    if (depth > 1e-5) {
      const ixM = Math.max(0, ix - 1);
      const ixP = Math.min(G - 1, ix + 2);
      const iyM = Math.max(0, iy - 1);
      const iyP = Math.min(G - 1, iy + 2);
      const izM = Math.max(0, iz - 1);
      const izP = Math.min(G - 1, iz + 2);
      // Outward direction = negative gradient of interior depth
      let gx =
        depthGrid[iz * G2 + iy * G + ixM] - depthGrid[iz * G2 + iy * G + ixP];
      let gy =
        depthGrid[iz * G2 + iyM * G + ix] - depthGrid[iz * G2 + iyP * G + ix];
      let gz =
        depthGrid[izM * G2 + iy * G + ix] - depthGrid[izP * G2 + iy * G + ix];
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
  // 2. Seam-Free Welded-Vertex Pseudonormal Bare Skin Spatial Hash
  //    + Bilateral Neck / Throat / Chest / Jaw Cross-Sectional Body Core
  // -------------------------------------------------------------------------
  const WN = weldedPositions.length / 3;
  const skinVertNormals = new Float32Array(WN * 3);
  const skinTriList: number[] = [];

  const mmFacial = Math.max(0.001, faceUnit / 76);
  const oralSkinExcludeMargin = Math.max(0.0045, faceUnit * 0.046);

  for (let t = 0; t < totalTris; t++) {
    const zId = triangleZoneIds[t];
    if (zId === -1 || zId === 3 || zId === 4) {
      const s = samples[t];
      // Exclude recessed internal oral/nasal cavity walls so bare-skin half-space checks test ONLY true exterior skin!
      if (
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

  // Reconstruct Bilateral Lower Body Core (`y <= bodyTopY`) across 26 Y-slices x 24 Azimuth bins
  const BODY_Y_BINS = 26;
  const BODY_AZ_BINS = 24;
  const bodyMinY = surface.boundsMin.y;
  const bodyTopY = chinY + faceUnit * 0.06;
  const bodySpanY = Math.max(0.06, bodyTopY - bodyMinY);
  const invBodySpanY = 1 / bodySpanY;

  const sliceZSum = new Float64Array(BODY_Y_BINS);
  const sliceZWeight = new Float64Array(BODY_Y_BINS);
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
  }

  const sliceCenterZ = new Float32Array(BODY_Y_BINS);
  let lastValidCz = surface.center.z;
  for (let yb = BODY_Y_BINS - 1; yb >= 0; yb--) {
    if (sliceZWeight[yb] > 1e-8) {
      lastValidCz = sliceZSum[yb] / sliceZWeight[yb];
    }
    sliceCenterZ[yb] = lastValidCz;
  }

  const bodyCoreRad = new Float32Array(BODY_Y_BINS * BODY_AZ_BINS).fill(-1);
  const bodyBinMeasured = new Uint8Array(BODY_Y_BINS * BODY_AZ_BINS);

  const recordBodyPolar = (yb: number, dxFromNose: number, dz: number) => {
    const r = Math.hypot(dxFromNose, dz);
    if (r < 0.008) return;
    const az = Math.atan2(dxFromNose, dz);
    const azIdx =
      clamp(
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
    if (s.py < bodyMinY || s.py > bodyTopY) continue;
    const yb = clamp(
      Math.floor((s.py - bodyMinY) * invBodySpanY * BODY_Y_BINS),
      0,
      BODY_Y_BINS - 1
    );
    const cz = sliceCenterZ[yb];
    const dx = s.px - noseX;
    const dz = s.pz - cz;
    // Record both actual side and bilateral mirror `±dx` so asymmetric hair-occluded neck/collarbone receives exact twin-side body skin radius!
    recordBodyPolar(yb, dx, dz);
    recordBodyPolar(yb, -dx, dz);
  }

  // Azimuthally & vertically interpolate missing body-core azimuth bins where hair covers both sides (e.g. back of neck)
  for (let yb = 0; yb < BODY_Y_BINS; yb++) {
    const rowOff = yb * BODY_AZ_BINS;
    let validCount = 0;
    for (let a = 0; a < BODY_AZ_BINS; a++) {
      if (bodyBinMeasured[rowOff + a]) validCount++;
    }
    if (validCount === 0) continue;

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
        // Apply conservative 8 mm inward safety margin on hair-occluded azimuths so locks resting ON the nape/shoulder are untouched
        bodyCoreRad[rowOff + a] = Math.max(0, rL * (1 - t) + rR * t - 0.008);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 3. Spatial Hash over Inferred Cranial Dermal Roots (`groupId === 0`, `y >= chinY`)
  //    Prevents non-root shaft segments (`p >= 2`) from tunneling deep inside the skull
  //    while allowing 100% of deep dermal root seating (`p <= 1`) & outer pompadour fill!
  // -------------------------------------------------------------------------
  const dermCell = 0.055;
  const invDermCell = 1 / dermCell;
  const dermHead = new Int32Array(HASH_BUCKETS).fill(-1);
  const dermNext = new Int32Array(activeSampleIndices.length).fill(-1);
  let hasDermCap = false;
  for (let i = 0; i < activeSampleIndices.length; i++) {
    if (sampleGroupIds[i] !== 0) continue;
    const ry = inferredRootPositions[i * 3 + 1];
    if (ry < chinY) continue;
    const rx = inferredRootPositions[i * 3];
    const rz = inferredRootPositions[i * 3 + 2];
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

  /**
   * Returns positive interior penetration depth (in model units) if `(x, y, z)` is physically inside
   * the forbidden mesh/body interior, writing the unit outward escape direction into `outPushDir`.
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
    const srcDepth = sampleSourceDepthAndGrad(x, y, z, gradScratch);
    let maxPen = 0;
    let pushX = gradScratch[0];
    let pushY = gradScratch[1];
    let pushZ = gradScratch[2];

    // Allowance for intentional dermal root seating at p=0..1
    const isRootZone = pIdx <= 1 || tNorm < 0.16;

    // Check A: Seam-free Welded-Vertex Pseudonormal Bare Skin Half-Space
    // For facial hair (`groupId !== 0`), skip Check A in the dermal root zone (roots sit inside the reconstructed lip/jaw dermis)
    // and only test tight direct bare-skin contact (`4.5 mm` footprint) on non-root shaft points so sculpted 3D mustache/beard
    // protrusions are never false-flagged by wide tangential extrapolation of neighboring philtrum/lip/cheek triangles.
    if (skinCount > 0 && (groupId === 0 || !isRootZone)) {
      const gx = Math.floor(x * invSkinCell);
      const gy = Math.floor(y * invSkinCell);
      const gz = Math.floor(z * invSkinCell);
      let bestIdx = -1;
      let bestD2 =
        groupId === 0 ? 0.044 * 0.044 : 0.016 * 0.016;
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
        const maxTang =
          groupId !== 0
            ? Math.max(0.0045, 2.2 * mmFacial)
            : srcDepth > meanStep * 0.35
              ? 0.036
              : y < chinY + faceUnit * 0.04
                ? 0.016
                : 0.0055;
        const allow =
          groupId === 0
            ? isRootZone && y >= chinY - faceUnit * 0.02
              ? 0.0045
              : 0.0012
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

    // Check B: Bilateral Neck / Throat / Chest / Jaw Solid Body Core (`y <= bodyTopY`)
    // Catches impossible strands inside the hollow throat/chest cavity even where outer hair merges directly with neck/shoulders!
    if (
      (groupId === 0 || (groupId === 2 && !isRootZone)) &&
      srcDepth > meanStep * 0.3 &&
      y >= bodyMinY &&
      y <= bodyTopY
    ) {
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
      if (r0 > 0.005 && r1 > 0.005) {
        const coreR = r0 * (1 - tA) + r1 * tA - 0.003;
        if (r < coreR) {
          const bodyPen = Math.min(coreR - r, srcDepth);
          if (bodyPen > maxPen) {
            maxPen = bodyPen;
            if (r > 1e-5) {
              pushX = dx / r;
              pushY = 0;
              pushZ = dz / r;
            }
          }
        }
      }
    }

    // Check C: Deep Hollow Lower-Bust / Neck Interior Cavity
    // (Note: `srcDepth` measures depth inside the entire source mesh INCLUDING sculpted 3D mustache/beard blocks,
    // which are up to `0.12 * faceUnit` thick on head busts — so scale facial threshold past sculpted block thickness!)
    const deepCavityThresh =
      groupId === 0 ? 0.025 : Math.max(0.035, faceUnit * 0.145);
    if (
      (groupId === 0
        ? y < chinY + faceUnit * 0.03
        : groupId !== 1 && !isRootZone) &&
      srcDepth > deepCavityThresh
    ) {
      const deepCavityPen = srcDepth - (deepCavityThresh - 0.004);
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
      y >= chinY &&
      srcDepth > 0.014
    ) {
      const gx = Math.floor(x * invDermCell);
      const gy = Math.floor(y * invDermCell);
      const gz = Math.floor(z * invDermCell);
      let bestI = -1;
      let bestD2 = 0.052 * 0.052;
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
        if (signedDerm < -0.0085) {
          const skullPen = -signedDerm - 0.006;
          if (skullPen > maxPen) {
            maxPen = skullPen;
            pushX = enx;
            pushY = eny;
            pushZ = enz;
          }
        }
      }
    }

    // Check E: Oral / Perioral / Nasal Interior Cavity Barrier (All Zones `0..4`, Roots & Shafts)
    // Physically prevents any strand from originating inside or tunneling into the hollow mouth cavity behind the lips,
    // using anatomical `mmFacial = faceUnit / 76` scaling so valid exterior lip follicles are 100% preserved!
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
  // 4. Evaluate All Strands: Deflect Shallow Exterior Grazes & Cull Impossible Interior Strands
  // -------------------------------------------------------------------------
  const keepMask = new Uint8Array(S).fill(1);
  const pos = cloud.positions;
  const segments = P - 1;
  const pushDir = new Float32Array(3);
  const segLengths = new Float32Array(segments);
  const vertAdjusted = new Uint8Array(P);

  const airHitScratch = {
    px: 0,
    py: 0,
    pz: 0,
    pnx: 0,
    pny: 1,
    pnz: 0,
    fgx: 0,
    fgy: -1,
    fgz: 0,
    ftx: 0,
    fty: -1,
    ftz: 0,
    cr: 0.3,
    cg: 0.2,
    cb: 0.15,
    cavity: 0,
    distSq: 0,
    groupId: 0,
    triangleIndex: -1,
  };

  let hasDetachedHair = Boolean(
    volume.cuffAnchors && volume.cuffAnchors.length > 0
  );
  if (!hasDetachedHair && volume.detachedHairMask) {
    for (let t = 0; t < volume.detachedHairMask.length; t++) {
      if (volume.detachedHairMask[t] === 1) {
        hasDetachedHair = true;
        break;
      }
    }
  }
  const minBridgeMidAirDist = Math.max(0.02, faceUnit * 0.085);
  const minBridgeMidAirSq = minBridgeMidAirDist * minBridgeMidAirDist;
  const maxBridgeLandSurfDist = Math.max(0.022, faceUnit * 0.095);
  const maxBridgeLandSurfSq = maxBridgeLandSurfDist * maxBridgeLandSurfDist;
  const minBridgeChordDist = Math.max(0.03, faceUnit * 0.12);
  const minBridgeChordSq = minBridgeChordDist * minBridgeChordDist;
  // On the cranial dome a strand runs through the cranial hair volume, not across a gap: a root
  // under a thick sculpted shell (crown, parting) climbs from the scalp through air the exterior
  // flood fill reaches, and a volumized lock floats a few millimetres off the shell. Both points are
  // farther than `minBridgeMidAirDist` from the hair surface, and `isEmptyExteriorAirBetween` counts
  // any few-millimetre run of that air, so testing them culled crown strands or cut them to stubs
  // (#5). Above the upper ear level (where the segmenter stops its skin-gap detachment test), a
  // point within a shell depth of attached hair is therefore no bridge start when it lies under
  // that hair; when it floats above it, it is a bridge start only if the strand jumps from it
  // straight onto detached hair. A point near detached hair or farther out is tested in full.
  const cranialVolumeMinY = semantics.earCenter[1] + semantics.earRadii[1] * 0.62;
  const maxCranialShellDepth = Math.max(minBridgeMidAirDist * 2, faceUnit * 0.3);
  const maxCranialShellDepthSq = maxCranialShellDepth * maxCranialShellDepth;
  const cranCy = semantics.craniumCenter[1];
  const detachedHairMask = volume.detachedHairMask;
  /** Whether (x, y, z) lies above the `airHitScratch` hit surface, its normal turned away from the cranium */
  const isAboveHitSurface = (x: number, y: number, z: number): boolean => {
    const ox = airHitScratch.px - cranCx;
    const oy = airHitScratch.py - cranCy;
    const oz = airHitScratch.pz - cranCz;
    const facing =
      airHitScratch.pnx * ox + airHitScratch.pny * oy + airHitScratch.pnz * oz < 0 ? -1 : 1;
    return (
      facing *
        ((x - airHitScratch.px) * airHitScratch.pnx +
          (y - airHitScratch.py) * airHitScratch.pny +
          (z - airHitScratch.pz) * airHitScratch.pnz) >
      0
    );
  };

  let culledCount = 0;

  for (let sIdx = 0; sIdx < S; sIdx++) {
    const groupId = cloud.strandGroupIds[sIdx];
    const base = sIdx * P * 3;

    // 4A. Root validity check: roots originating inside the oral cavity, hollow neck/throat/chest, or deep behind face skin cannot physically exist
    const rx = pos[base];
    const ry = pos[base + 1];
    const rz = pos[base + 2];
    const rootPen = queryInteriorPenetration(rx, ry, rz, 0, 0, groupId, pushDir);
    const facialRootCullThresh = Math.max(0.004, 2.6 * mmFacial);
    if (
      (groupId === 0 && ry < chinY - faceUnit * 0.02 && rootPen > 0.0025) ||
      (groupId === 0 && rootPen > 0.0055) ||
      (groupId !== 0 && rootPen > facialRootCullThresh)
    ) {
      keepMask[sIdx] = 0;
      culledCount++;
      continue;
    }

    // 4A-2. Post-curl Rigid Cuff Waist Containment & Exterior Open-Air Neck Bridge Guard (`groupId === 0`)
    if (groupId === 0) {
      let cuffAdjusted = false;
      if (volume.cuffAnchors && volume.cuffAnchors.length > 0) {
        for (let p = 1; p < P; p++) {
          const idx = base + p * 3;
          const px = pos[idx];
          const py = pos[idx + 1];
          const pz = pos[idx + 2];
          for (let ci = 0; ci < volume.cuffAnchors.length; ci++) {
            const cuff = volume.cuffAnchors[ci];
            if (py < cuff.minY - 0.0015 || py > cuff.maxY + 0.0015) continue;
            const rcx = px - cuff.center[0];
            const rcy = py - cuff.center[1];
            const rcz = pz - cuff.center[2];
            const axProj =
              rcx * cuff.axis[0] + rcy * cuff.axis[1] + rcz * cuff.axis[2];
            let radX = rcx - axProj * cuff.axis[0];
            let radY = rcy - axProj * cuff.axis[1];
            let radZ = rcz - axProj * cuff.axis[2];
            const radDist = Math.hypot(radX, radY, radZ);
            if (
              radDist > cuff.innerRadius * 0.85 &&
              radDist <= cuff.outerRadius * 1.32 + 0.008
            ) {
              const maxR = Math.max(0.0028, cuff.innerRadius * 0.83);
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

      if (hasDetachedHair && volume.isEmptyExteriorAirBetween) {
        let bridgeCutP = -1;
        for (let p = 1; p < P - 1; p++) {
          const idxM = base + p * 3;
          const mx = pos[idxM];
          const my = pos[idxM + 1];
          const mz = pos[idxM + 2];
          // Check if interior point `p` is floating far out in open air away from any active hair surface
          airHitScratch.triangleIndex = -1;
          const hasNearHair = volume.queryNearestSurface(mx, my, mz, airHitScratch, 0);
          if (hasNearHair && airHitScratch.distSq <= minBridgeMidAirSq) {
            continue;
          }
          // Within a shell depth of attached hair on the dome (#5): under it, the strand climbs or
          // flows through the cranial hair volume; above it, only a jump onto detached hair counts
          const inCranialHairVolume =
            hasNearHair &&
            my >= cranialVolumeMinY &&
            airHitScratch.distSq <= maxCranialShellDepthSq &&
            airHitScratch.triangleIndex >= 0 &&
            detachedHairMask?.[airHitScratch.triangleIndex] !== 1;
          if (inCranialHairVolume && !isAboveHitSurface(mx, my, mz)) {
            continue;
          }
          // Only treat as an open-air bridge if a downstream point `pLand > p` re-enters near an active hair surface across exterior air!
          const pStart = Math.max(0, p - 2);
          const sx0 = pos[base + pStart * 3];
          const sy0 = pos[base + pStart * 3 + 1];
          const sz0 = pos[base + pStart * 3 + 2];
          let landedOnDistantMass = false;
          for (let pLand = p + 1; pLand < P; pLand++) {
            const lx = pos[base + pLand * 3];
            const ly = pos[base + pLand * 3 + 1];
            const lz = pos[base + pLand * 3 + 2];
            const chordD2 =
              (lx - sx0) * (lx - sx0) +
              (ly - sy0) * (ly - sy0) +
              (lz - sz0) * (lz - sz0);
            if (inCranialHairVolume) {
              // Only the first point back near hair ends this float above attached crown hair: a
              // bridge if it is detached hair reached from `p` across exterior air
              airHitScratch.triangleIndex = -1;
              if (
                !volume.queryNearestSurface(lx, ly, lz, airHitScratch, 0) ||
                airHitScratch.distSq > maxBridgeLandSurfSq
              ) {
                continue;
              }
              landedOnDistantMass =
                chordD2 >= minBridgeChordSq &&
                airHitScratch.triangleIndex >= 0 &&
                detachedHairMask?.[airHitScratch.triangleIndex] === 1 &&
                volume.isEmptyExteriorAirBetween(mx, my, mz, lx, ly, lz);
              break;
            }
            if (chordD2 < minBridgeChordSq) continue;
            if (
              volume.queryNearestSurface(lx, ly, lz, airHitScratch, 0) &&
              airHitScratch.distSq <= maxBridgeLandSurfSq &&
              volume.isEmptyExteriorAirBetween(sx0, sy0, sz0, lx, ly, lz)
            ) {
              landedOnDistantMass = true;
              break;
            }
          }
          if (landedOnDistantMass) {
            bridgeCutP = p;
            break;
          }
        }

        if (bridgeCutP > 0) {
          if (bridgeCutP <= 3) {
            keepMask[sIdx] = 0;
            culledCount++;
            continue;
          }
          // Smoothly resample valid prefix [0 .. bridgeCutP - 1] across all P points so zero open-air bridge remains
          const validCount = bridgeCutP;
          const prefixCopy = new Float32Array(validCount * 3);
          prefixCopy.set(pos.subarray(base, base + validCount * 3));
          for (let p = 1; p < P; p++) {
            const u = (p / segments) * (validCount - 1);
            const k0 = Math.min(validCount - 1, Math.floor(u));
            const k1 = Math.min(validCount - 1, k0 + 1);
            const f = u - k0;
            const inv = 1 - f;
            pos[base + p * 3] =
              prefixCopy[k0 * 3] * inv + prefixCopy[k1 * 3] * f;
            pos[base + p * 3 + 1] =
              prefixCopy[k0 * 3 + 1] * inv + prefixCopy[k1 * 3 + 1] * f;
            pos[base + p * 3 + 2] =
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
      if (p >= 2 && pen > 0.002) penVertCount++;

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
      if (p >= 2 && midPen > 0.003 && pen <= 0.002) penVertCount++;
    }

    if (maxShaftPen <= 0.0005) {
      continue;
    }

    const shaftVerts = Math.max(1, P - 2);
    const penFraction = penVertCount / shaftVerts;

    // Deeply intersecting or multi-segment interior strands are physically impossible -> cull cleanly!
    // For facial hair (`groupId !== 0`), always attempt outward skin deflection first unless deeply buried (> 2.4 cm).
    if (
      groupId === 0
        ? maxShaftPen > 0.015 || penFraction >= 0.22
        : maxShaftPen > Math.max(0.024, 5.5 * mmFacial)
    ) {
      keepMask[sIdx] = 0;
      culledCount++;
      continue;
    }

    // 4B. Shallow grazing exterior strand:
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
