import {
  type GroomPhysicalExportMetrics,
  type UnifiedGroomCurveSet,
  buildUnifiedGroomExportPayload,
  readCurveSetPointForSpace,
  selectUnifiedRenderAndGuideIndices,
} from './groomExportContract';
import {
  isIdentityGroomExportTransform,
  sanitizeGroomExportTransform,
} from './serializers';
import type { TargetHeadSurface } from './targetFitting';
import type {
  GroomCoordinateSpace,
  GroomExportBoundsCm,
  GroomExportFilter,
  GroomExportTransform,
  ReferenceRootAnchorSet,
  SegmentedHairVolume,
  SourceMeshFrame,
  TargetImportFrame,
  TracedStrandCloud,
} from './types';

/**
 * Pure TypeScript Ogawa v1 Binary Alembic (`.abc`) Exporter for Unreal Engine 5 Groom & Blender 4.x/5.x.
 *
 * Implements Epic Games' Alembic Hair Groom Specification v1.5 (`groom_version_major = 1`,
 * `groom_version_minor = 5`) directly in the browser with zero external dependencies:
 * - `/Groom` (`AbcGeom_Xform_v3`)
 *   - `/Groom/Guides` (`AbcGeom_Curve_v2`, `groom_guide = 1`, separate simulation guide copies)
 *   - `/Groom/RenderStrands` (`AbcGeom_Curve_v2`, `groom_guide = 0`, 100% of visible filtered curves)
 *
 * Consumes the shared `buildUnifiedGroomExportPayload` contract identically with Blender Bundle (`.JSON` + `.PY`)
 * and Live 3D Physical Export Preview.
 */

const DATA_BIT = 1n << 63n;
const PROP_SCALAR = 1;
const PROP_ARRAY = 2;

const POD_BOOL = 0;
const POD_UINT8 = 1;
const POD_INT16 = 4;
const POD_INT32 = 6;
const POD_F32 = 10;
const POD_F64 = 11;

const CURVE_SCHEMA = 'schema=AbcGeom_Curve_v2;schemaBaseType=AbcGeom_GeomBase_v1';
const XFORM_SCHEMA = 'schema=AbcGeom_Xform_v3';

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

class ByteSink {
  private chunks: Uint8Array[] = [];
  private offset = 0;

  public tell(): number {
    return this.offset;
  }

  public write(bytes: Uint8Array): void {
    if (bytes.byteLength === 0) return;
    const owned =
      bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
        ? bytes
        : bytes.slice();
    this.chunks.push(owned);
    this.offset += owned.byteLength;
  }

  public writeRawView(bytes: Uint8Array): void {
    if (bytes.byteLength === 0) return;
    this.chunks.push(bytes);
    this.offset += bytes.byteLength;
  }

  public toBlob(mime = 'application/octet-stream'): Blob {
    return new Blob(this.chunks as BlobPart[], { type: mime });
  }

  public toUint8Array(): Uint8Array {
    return concatBytes(this.chunks);
  }
}

function u64LE(v: bigint): Uint8Array {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setBigUint64(0, v, true);
  return b;
}

function u32LE(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v >>> 0, true);
  return b;
}

function i32LE(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setInt32(0, v | 0, true);
  return b;
}

function i16LE(v: number): Uint8Array {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setInt16(0, v, true);
  return b;
}

function asBytes(arr: ArrayBufferView): Uint8Array {
  return new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  let total = 0;
  for (let i = 0; i < parts.length; i++) {
    total += parts[i].byteLength;
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (let i = 0; i < parts.length; i++) {
    out.set(parts[i], off);
    off += parts[i].byteLength;
  }
  return out;
}

function computeContentKey(blocks: Uint8Array[]): Uint8Array {
  let h1 = 0x6c62272e07bb0142n;
  let h2 = 0x62b821756295c58dn;
  const prime = 0x00000100000001b3n;
  const mask64 = 0xffffffffffffffffn;

  for (let bIdx = 0; bIdx < blocks.length; bIdx++) {
    const block = blocks[bIdx];
    const step = block.byteLength > 65536 ? 7 : 1;
    for (let i = 0; i < block.byteLength; i += step) {
      const byteVal = BigInt(block[i]);
      h1 = ((h1 ^ byteVal) * prime) & mask64;
      h2 = ((h2 ^ (byteVal + BigInt(i & 255))) * prime) & mask64;
    }
    h1 = ((h1 ^ BigInt(block.byteLength)) * prime) & mask64;
  }

  const out = new Uint8Array(16);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, h1, true);
  dv.setBigUint64(8, h2, true);
  return out;
}

interface OgawaPropNode {
  name: string;
  flags: number;
  meta: string;
  pointer: bigint;
  key: Uint8Array;
}

interface OgawaObjectNode {
  header: Uint8Array;
  pointer: bigint;
  key: Uint8Array;
}

function encodePropHeader(p: OgawaPropNode): Uint8Array {
  const nameB = textEncoder.encode(p.name);
  const metaB = textEncoder.encode(p.meta);
  const flags = p.flags | (metaB.length > 0 ? 0xff << 20 : 0);
  const parts: Uint8Array[] = [u32LE(flags)];
  if (p.flags !== 0) {
    parts.push(new Uint8Array([1]));
  }
  parts.push(new Uint8Array([nameB.length]), nameB);
  if (metaB.length > 0) {
    parts.push(new Uint8Array([metaB.length]), metaB);
  }
  return concatBytes(parts);
}

class OgawaArchiveWriter {
  private sink = new ByteSink();
  private headerBytes = new Uint8Array(16);

  constructor() {
    this.headerBytes.set(textEncoder.encode('Ogawa'), 0);
    this.headerBytes[5] = 0x00;
    this.headerBytes[6] = 0x00;
    this.headerBytes[7] = 0x01;
    this.sink.writeRawView(this.headerBytes);
  }

  public data(...blocks: Uint8Array[]): bigint {
    let size = 0;
    for (let i = 0; i < blocks.length; i++) {
      size += blocks[i].byteLength;
    }
    if (size === 0) return DATA_BIT;
    const addr = BigInt(this.sink.tell());
    this.sink.write(u64LE(BigInt(size)));
    for (let i = 0; i < blocks.length; i++) {
      this.sink.write(blocks[i]);
    }
    return addr | DATA_BIT;
  }

  public group(entries: bigint[]): bigint {
    if (entries.length === 0) return 0n;
    const addr = BigInt(this.sink.tell());
    const buf = new Uint8Array((entries.length + 1) * 8);
    const dv = new DataView(buf.buffer);
    dv.setBigUint64(0, BigInt(entries.length), true);
    for (let i = 0; i < entries.length; i++) {
      dv.setBigUint64((i + 1) * 8, entries[i], true);
    }
    this.sink.writeRawView(buf);
    return addr;
  }

  public leaf(
    name: string,
    pod: number,
    extent: number,
    raw: Uint8Array,
    isArray = false,
    meta = ''
  ): OgawaPropNode {
    const key = computeContentKey([raw]);
    const sample = this.data(key, raw);
    const entries = isArray ? [sample, DATA_BIT] : [sample];
    const flags =
      (extent << 12) |
      (pod << 4) |
      0x0c00 |
      (isArray ? PROP_ARRAY : PROP_SCALAR);
    return {
      name,
      flags,
      meta,
      pointer: this.group(entries),
      key,
    };
  }

  public compound(
    name: string,
    children: OgawaPropNode[],
    meta = ''
  ): OgawaPropNode {
    const headers = concatBytes(children.map(encodePropHeader));
    const entries = children.map((c) => c.pointer);
    if (entries.length > 0) {
      entries.push(this.data(headers));
    }
    const key = computeContentKey([headers, ...children.map((c) => c.key)]);
    return {
      name,
      flags: 0,
      meta,
      pointer: this.group(entries),
      key,
    };
  }

  public object(
    name: string,
    meta: string,
    props: OgawaPropNode,
    children: OgawaObjectNode[] = []
  ): OgawaObjectNode {
    const childHeaders = concatBytes(children.map((c) => c.header));
    const childKey = computeContentKey([
      childHeaders,
      ...children.map((c) => c.key),
    ]);
    const headers = this.data(childHeaders, props.key, childKey);
    const pointer = this.group([
      props.pointer,
      ...children.map((c) => c.pointer),
      headers,
    ]);
    const nameB = textEncoder.encode(name);
    const metaB = textEncoder.encode(meta);
    const header =
      metaB.length > 0
        ? concatBytes([
            u32LE(nameB.length),
            nameB,
            new Uint8Array([0xff]),
            u32LE(metaB.length),
            metaB,
          ])
        : concatBytes([u32LE(nameB.length), nameB, new Uint8Array([0])]);
    return {
      header,
      pointer,
      key: computeContentKey([props.key, childKey]),
    };
  }

  private finalizeArchive(topPointer: bigint, archiveInfo: string): void {
    const tsBuf = new Uint8Array(24);
    const dv = new DataView(tsBuf.buffer);
    dv.setUint32(0, 1, true);
    dv.setFloat64(4, 1.0, true);
    dv.setUint32(12, 1, true);
    dv.setFloat64(16, 0.0, true);

    const archive = this.group([
      this.data(i32LE(0)),
      this.data(i32LE(10809)), // Alembic 1.8.9 archive version tag
      topPointer,
      this.data(textEncoder.encode(archiveInfo)),
      this.data(tsBuf),
      DATA_BIT,
    ]);

    this.headerBytes[5] = 0xff;
    this.headerBytes[6] = 0x00;
    this.headerBytes[7] = 0x01;
    new DataView(this.headerBytes.buffer).setBigUint64(8, archive, true);
  }

  public finishBlob(topPointer: bigint, archiveInfo: string): Blob {
    this.finalizeArchive(topPointer, archiveInfo);
    return this.sink.toBlob('application/octet-stream');
  }

  public finishBytes(topPointer: bigint, archiveInfo: string): Uint8Array {
    this.finalizeArchive(topPointer, archiveInfo);
    return this.sink.toUint8Array();
  }
}

function buildGeomParamMeta(scope: 'uni' | 'vtx', pod: number, extent = 1): string {
  const podName = pod === POD_INT32 ? 'int32_t' : 'float32_t';
  const interp = extent > 1 ? 'interpretation=vector;' : '';
  return `arrayExtent=1;geoScope=${scope};${interp}isGeomParam=true;podExtent=${extent};podName=${podName}`;
}

interface AlembicCurveSetPayload {
  cv: Int32Array;
  xyz: Float32Array;
  groups: Int32Array;
  ids: Int32Array;
  guideFlags: Int32Array;
  uv: Float32Array;
  width: Float32Array;
  rgb: Float32Array;
}

function adaptUnifiedCurveSetForAlembic(
  set: UnifiedGroomCurveSet,
  coordinateSpace: GroomCoordinateSpace
): AlembicCurveSetPayload {
  if (coordinateSpace === 'ue5MetaHumanCentimeters') {
    return {
      cv: set.cv,
      xyz: set.ue5PositionsCm,
      groups: set.groups,
      ids: set.ids,
      guideFlags: set.guideFlags,
      uv: set.uv,
      width: set.widthCm,
      rgb: set.rgb,
    };
  }

  const nVerts = set.curveCount * set.pointsPerStrand;
  const xyz = new Float32Array(nVerts * 3);
  const width = new Float32Array(nVerts);
  const isBlenderMeters = coordinateSpace === 'blenderZUpMeters';

  for (let v = 0; v < nVerts; v++) {
    const [px, py, pz] = readCurveSetPointForSpace(
      set,
      v,
      coordinateSpace,
      true
    );
    xyz[v * 3] = px;
    xyz[v * 3 + 1] = py;
    xyz[v * 3 + 2] = pz;
    width[v] = isBlenderMeters ? set.widthCm[v] * 0.01 : set.previewWidth[v];
  }

  return {
    cv: set.cv,
    xyz,
    groups: set.groups,
    ids: set.ids,
    guideFlags: set.guideFlags,
    uv: set.uv,
    width,
    rgb: set.rgb,
  };
}

function writeAlembicCurveObject(
  w: OgawaArchiveWriter,
  name: string,
  data: AlembicCurveSetPayload
): OgawaObjectNode {
  const geomParam = (
    propName: string,
    values: ArrayBufferView,
    scope: 'uni' | 'vtx',
    pod = POD_F32,
    extent = 1
  ) =>
    w.leaf(
      propName,
      pod,
      extent,
      asBytes(values),
      true,
      buildGeomParamMeta(scope, pod, extent)
    );

  const groomWidthProp = geomParam('groom_width', data.width, 'vtx', POD_F32, 1);
  const arbGeomParams = w.compound('.arbGeomParams', [
    geomParam('groom_guide', data.guideFlags, 'uni', POD_INT32, 1),
    geomParam('groom_group_id', data.groups, 'uni', POD_INT32, 1),
    geomParam('groom_id', data.ids, 'uni', POD_INT32, 1),
    geomParam('groom_root_uv', data.uv, 'uni', POD_F32, 2),
    groomWidthProp,
    geomParam('groom_color', data.rgb, 'vtx', POD_F32, 3),
  ]);

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < data.xyz.length; i += 3) {
    const x = data.xyz[i];
    const y = data.xyz[i + 1];
    const z = data.xyz[i + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  if (!Number.isFinite(minX)) {
    minX = minY = minZ = 0;
    maxX = maxY = maxZ = 0;
  }

  const selfBounds = new Float64Array([minX, minY, minZ, maxX, maxY, maxZ]);
  const standardWidthAlias: OgawaPropNode = {
    ...groomWidthProp,
    name: 'width',
  };

  const geomSchema = w.compound(
    '.geom',
    [
      w.leaf(
        '.selfBnds',
        POD_F64,
        6,
        asBytes(selfBounds),
        false,
        'interpretation=box'
      ),
      w.leaf(
        'P',
        POD_F32,
        3,
        asBytes(data.xyz),
        true,
        'geoScope=vtx;interpretation=point'
      ),
      w.leaf('nVertices', POD_INT32, 1, asBytes(data.cv), true),
      w.leaf('curveBasisAndType', POD_UINT8, 4, new Uint8Array([1, 0, 0, 0])),
      standardWidthAlias,
      arbGeomParams,
    ],
    CURVE_SCHEMA
  );

  return w.object(
    name,
    `${CURVE_SCHEMA};schemaObjTitle=AbcGeom_Curve_v2:.geom`,
    w.compound('', [geomSchema])
  );
}

/**
 * Selects active render strands (`groom_guide = 0`) and separate simulation guide copies (`groom_guide = 1`).
 */
export function collectRenderAndGuideStrands(
  cloud: TracedStrandCloud,
  allowedSet: Set<number> | null = null
): {
  renderIndices: number[];
  guideIndices: number[];
} {
  return selectUnifiedRenderAndGuideIndices(cloud, allowedSet);
}

/**
 * Computes the exact bounding box of the filtered exported curves (both render strands and guides)
 * in canonical UE5 Z-Up centimeters (`+X` Forward, `+Y` Right, `+Z` Up).
 */
export function computeGroomExportBoundsInUE5Cm(
  cloud: TracedStrandCloud,
  volume?: SegmentedHairVolume | null,
  allowedGroups?: GroomExportFilter | readonly number[] | null,
  exportTransform?: Partial<GroomExportTransform> | null,
  targetHead?: TargetHeadSurface | null,
  targetImportFrame?: TargetImportFrame,
  referenceAnchors?: ReferenceRootAnchorSet | null,
  sourceMeshFrame?: SourceMeshFrame | null
): GroomExportBoundsCm | null {
  try {
    const payload = buildUnifiedGroomExportPayload(cloud, {
      volume,
      targetHead,
      referenceAnchors,
      targetImportFrame,
      sourceMeshFrame,
      allowedGroups,
      exportTransform,
    });
    return payload.boundsUE5Cm;
  } catch {
    return null;
  }
}

export function computeGroomPhysicalExportMetrics(
  cloud: TracedStrandCloud,
  options: {
    volume?: SegmentedHairVolume | null;
    targetHead?: TargetHeadSurface | null;
    referenceAnchors?: ReferenceRootAnchorSet | null;
    targetImportFrame?: TargetImportFrame;
    sourceMeshFrame?: SourceMeshFrame | null;
    allowedGroups?: GroomExportFilter | readonly number[] | null;
    exportTransform?: Partial<GroomExportTransform> | null;
    baseStrandWidth?: number;
    facialStrandWidth?: number;
    physicalFiberDiameterMm?: number;
    tipTaperPower?: number;
  } = {}
): GroomPhysicalExportMetrics | null {
  try {
    return buildUnifiedGroomExportPayload(cloud, options).metrics;
  } catch {
    return null;
  }
}

export interface AlembicExportOptions {
  coordinateSpace?: GroomCoordinateSpace;
  volume?: SegmentedHairVolume | null;
  targetHead?: TargetHeadSurface | null;
  /** Baked Reference `LOD0` triangle + barycentric root anchors for exact topology transfer & destination UV interpolation */
  referenceAnchors?: ReferenceRootAnchorSet | null;
  targetImportFrame?: TargetImportFrame;
  /** Unfitted only (ignored with `targetHead`): export in the source `.GLB` frame (inverse normalization) */
  sourceMeshFrame?: SourceMeshFrame | null;
  sourceName?: string;
  baseStrandWidth?: number;
  facialStrandWidth?: number;
  /** Explicit physical root fiber diameter in millimeters (`mm`, default `0.10 mm`) */
  physicalFiberDiameterMm?: number;
  tipTaperPower?: number;
  guidesOnly?: boolean;
  /** Independent export group filter (e.g. 'scalpOnly' -> group 0 only, excluding mustache & beard) */
  allowedGroups?: GroomExportFilter | readonly number[] | null;
  /** Shared UE5 Z-Up export transform (uniform scale + XYZ offset in cm) applied to both Guides and RenderStrands */
  exportTransform?: Partial<GroomExportTransform> | null;
}

/**
 * Encodes a `TracedStrandCloud` directly into a binary Ogawa v1 `.abc` Alembic Groom `Blob`
 * ready for drag-and-drop import into Unreal Engine 5 (`GroomAsset`) or Blender 4.x/5.x.
 */
export function serializeStrandCloudToAlembicBlob(
  cloud: TracedStrandCloud,
  options: AlembicExportOptions = {}
): Blob {
  const bytes = serializeStrandCloudToAlembicBytes(cloud, options);
  return new Blob([bytes as BlobPart], { type: 'application/octet-stream' });
}

export function serializeStrandCloudToAlembicBytes(
  cloud: TracedStrandCloud,
  options: AlembicExportOptions = {}
): Uint8Array {
  const coordinateSpace = options.coordinateSpace ?? 'ue5MetaHumanCentimeters';
  const baseStrandWidth = options.baseStrandWidth ?? 0.0165;
  const facialStrandWidth = options.facialStrandWidth ?? 0.0042;
  const tipTaperPower = options.tipTaperPower ?? 0.68;
  const guidesOnly = options.guidesOnly ?? false;
  const sourceName = options.sourceName ?? 'Mesh2Hair';
  const cleanTransform = sanitizeGroomExportTransform(options.exportTransform);

  const unified = buildUnifiedGroomExportPayload(cloud, {
    volume: options.volume,
    targetHead: options.targetHead,
    referenceAnchors: options.referenceAnchors,
    targetImportFrame: options.targetImportFrame,
    sourceMeshFrame: options.targetHead ? null : options.sourceMeshFrame,
    allowedGroups: options.allowedGroups,
    exportTransform: cleanTransform,
    baseStrandWidth,
    facialStrandWidth,
    physicalFiberDiameterMm: options.physicalFiberDiameterMm,
    tipTaperPower,
  });

  const w = new OgawaArchiveWriter();
  const children: OgawaObjectNode[] = [];

  const guidesPayload = adaptUnifiedCurveSetForAlembic(
    unified.guides,
    coordinateSpace
  );
  children.push(writeAlembicCurveObject(w, 'Guides', guidesPayload));

  if (!guidesOnly) {
    const renderPayload = adaptUnifiedCurveSetForAlembic(
      unified.renderStrands,
      coordinateSpace
    );
    children.push(writeAlembicCurveObject(w, 'RenderStrands', renderPayload));
  }

  const userProps = w.compound('.userProperties', [
    w.leaf('groom_version_major', POD_INT16, 1, i16LE(1)),
    w.leaf('groom_version_minor', POD_INT16, 1, i16LE(5)),
  ]);

  const identityMat = new Float64Array(16);
  identityMat[0] = 1.0;
  identityMat[5] = 1.0;
  identityMat[10] = 1.0;
  identityMat[15] = 1.0;

  const xformSchema = w.compound(
    '.xform',
    [
      w.leaf('.inherits', POD_BOOL, 1, new Uint8Array([1])),
      w.leaf('.ops', POD_UINT8, 1, new Uint8Array([0x30])),
      w.leaf('.vals', POD_F64, 16, asBytes(identityMat)),
      userProps,
    ],
    XFORM_SCHEMA
  );

  const groomRoot = w.object(
    'Groom',
    `${XFORM_SCHEMA};schemaObjTitle=AbcGeom_Xform_v3:.xform`,
    w.compound('', [xformSchema]),
    children
  );

  const topObj = w.object('', '', w.compound('', []), [groomRoot]);
  const spaceDesc =
    coordinateSpace === 'ue5MetaHumanCentimeters'
      ? 'UE5 Groom (cm, +X forward, +Z up)'
      : coordinateSpace === 'blenderZUpMeters'
        ? 'Blender Groom (m)'
        : 'Normalized Y-Up';
  const targetDesc = options.targetHead
    ? ` [TargetGLB=${options.targetHead.name}, frame=${unified.targetImportFrame}]`
    : unified.unfittedFrame === 'sourceMesh'
      ? ` [SourceMeshFrame=glTF meters, frame=${unified.targetImportFrame}]`
      : ' [Unfitted=approximate MetaHuman scale]';
  const xfDesc = isIdentityGroomExportTransform(cleanTransform)
    ? ''
    : ` [UE5 scale=${cleanTransform.scale.toFixed(3)}, offsetCm=(${cleanTransform.offsetXCm.toFixed(2)},${cleanTransform.offsetYCm.toFixed(2)},${cleanTransform.offsetZCm.toFixed(2)})]`;

  return w.finishBytes(
    topObj.pointer,
    `_ai_Application=Mesh2Hair Studio;_ai_Description=${sourceName} ${spaceDesc}${targetDesc}${xfDesc}`
  );
}

// ============================================================================
// Lightweight Ogawa v1 Binary Alembic Inspector (for automated parity tests)
// ============================================================================

export interface ParsedAlembicCurveObject {
  name: string;
  nVertices: Int32Array;
  positions: Float32Array;
  width: Float32Array;
  groomGuide: Int32Array;
  groomGroupId: Int32Array;
  groomId: Int32Array;
  groomRootUv: Float32Array;
  groomRootUvExtent: number;
  groomWidth: Float32Array;
  groomColor: Float32Array;
  groomColorExtent: number;
  groomColorPod: number;
}

export function inspectAlembicGroomArchive(bytes: Uint8Array): {
  objects: Record<string, ParsedAlembicCurveObject>;
} {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = textDecoder.decode(bytes.subarray(0, 5));
  if (magic !== 'Ogawa') {
    throw new Error(`Invalid Ogawa magic header: ${magic}`);
  }
  const archiveGroupPtr = dv.getBigUint64(8, true);

  const readData = (ptr: bigint): Uint8Array => {
    if ((ptr & DATA_BIT) === 0n) {
      throw new Error('Expected Ogawa data pointer bit set');
    }
    const addr = Number(ptr & ~DATA_BIT);
    if (addr === 0) return new Uint8Array(0);
    const len = Number(dv.getBigUint64(addr, true));
    return bytes.subarray(addr + 8, addr + 8 + len);
  };

  const readGroup = (ptr: bigint): bigint[] => {
    if (ptr === 0n) return [];
    const addr = Number(ptr);
    const count = Number(dv.getBigUint64(addr, true));
    const out: bigint[] = new Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = dv.getBigUint64(addr + (i + 1) * 8, true);
    }
    return out;
  };

  interface RawProp {
    name: string;
    flags: number;
    extent: number;
    pod: number;
    meta: string;
    ptr: bigint;
  }

  const readCompoundProps = (compoundPtr: bigint): Map<string, RawProp> => {
    const entries = readGroup(compoundPtr);
    const map = new Map<string, RawProp>();
    if (entries.length === 0) return map;
    const headersBuf = readData(entries[entries.length - 1]);
    const hdv = new DataView(
      headersBuf.buffer,
      headersBuf.byteOffset,
      headersBuf.byteLength
    );
    let off = 0;
    let idx = 0;
    while (off < headersBuf.byteLength && idx < entries.length - 1) {
      const flags = hdv.getUint32(off, true);
      off += 4;
      const isCompound = (flags & 0x03) === 0;
      if (!isCompound) {
        off += 1; // first sample index byte
      }
      const nameLen = headersBuf[off++];
      const name = textDecoder.decode(headersBuf.subarray(off, off + nameLen));
      off += nameLen;
      const hasMeta = ((flags >>> 20) & 0xff) === 0xff;
      let meta = '';
      if (hasMeta) {
        const metaLen = headersBuf[off++];
        meta = textDecoder.decode(headersBuf.subarray(off, off + metaLen));
        off += metaLen;
      }
      const extent = (flags >>> 12) & 0xff;
      const pod = (flags >>> 4) & 0x0f;
      map.set(name, {
        name,
        flags,
        extent,
        pod,
        meta,
        ptr: entries[idx++],
      });
    }
    return map;
  };

  const readLeafRawSample = (prop: RawProp): Uint8Array => {
    const g = readGroup(prop.ptr);
    const rawWithKey = readData(g[0]);
    return rawWithKey.subarray(16); // strip 16-byte Ogawa content key
  };

  const toF32 = (u8: Uint8Array): Float32Array => {
    const copy = u8.slice();
    return new Float32Array(copy.buffer);
  };

  const toI32 = (u8: Uint8Array): Int32Array => {
    const copy = u8.slice();
    return new Int32Array(copy.buffer);
  };

  const objects: Record<string, ParsedAlembicCurveObject> = {};

  const walkObject = (objPtr: bigint, objName: string): void => {
    const entries = readGroup(objPtr);
    if (entries.length === 0) return;
    const propsPtr = entries[0];
    const headersData = readData(entries[entries.length - 1]);
    // Last 32 bytes of object headers block are (props.key [16], childKey [16])
    const childHdrLen = Math.max(0, headersData.byteLength - 32);
    const childHdr = headersData.subarray(0, childHdrLen);
    const cdv = new DataView(
      childHdr.buffer,
      childHdr.byteOffset,
      childHdr.byteLength
    );

    const topProps = readCompoundProps(propsPtr);
    const geomProp = topProps.get('.geom');
    if (geomProp) {
      const geomChildren = readCompoundProps(geomProp.ptr);
      const pProp = geomChildren.get('P');
      const nVertsProp = geomChildren.get('nVertices');
      const widthProp =
        geomChildren.get('width') ?? geomChildren.get('widths');
      const arbProp = geomChildren.get('.arbGeomParams');
      if (pProp && nVertsProp && arbProp) {
        const arb = readCompoundProps(arbProp.ptr);
        const uvProp = arb.get('groom_root_uv')!;
        const colProp = arb.get('groom_color')!;
        objects[objName] = {
          name: objName,
          nVertices: toI32(readLeafRawSample(nVertsProp)),
          positions: toF32(readLeafRawSample(pProp)),
          width: widthProp
            ? toF32(readLeafRawSample(widthProp))
            : new Float32Array(0),
          groomGuide: toI32(readLeafRawSample(arb.get('groom_guide')!)),
          groomGroupId: toI32(readLeafRawSample(arb.get('groom_group_id')!)),
          groomId: toI32(readLeafRawSample(arb.get('groom_id')!)),
          groomRootUv: toF32(readLeafRawSample(uvProp)),
          groomRootUvExtent: uvProp.extent,
          groomWidth: toF32(readLeafRawSample(arb.get('groom_width')!)),
          groomColor: toF32(readLeafRawSample(colProp)),
          groomColorExtent: colProp.extent,
          groomColorPod: colProp.pod,
        };
      }
    }

    let off = 0;
    let childIdx = 1;
    while (off < childHdr.byteLength && childIdx < entries.length - 1) {
      const nLen = cdv.getUint32(off, true);
      off += 4;
      const cName = textDecoder.decode(childHdr.subarray(off, off + nLen));
      off += nLen;
      const metaFlag = childHdr[off++];
      if (metaFlag === 0xff) {
        const mLen = cdv.getUint32(off, true);
        off += 4 + mLen;
      }
      walkObject(entries[childIdx++], cName);
    }
  };

  const archiveEntries = readGroup(archiveGroupPtr);
  walkObject(archiveEntries[2], '');

  return { objects };
}
