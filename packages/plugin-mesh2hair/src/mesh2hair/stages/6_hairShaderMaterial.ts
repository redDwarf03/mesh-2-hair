import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  Discard,
  dot,
  float,
  floor,
  Fn,
  fract,
  frontFacing,
  If,
  int,
  ivec2,
  max,
  min,
  mix,
  modelWorldMatrix,
  normalLocal,
  positionLocal,
  pow,
  select,
  sin,
  smoothstep,
  sqrt,
  texture,
  uniform,
  uv,
  varyingProperty,
  vec3,
  vec4,
} from 'three/tsl';
import type { HairShaderConfig } from '../types';

export type StylizedHairMaterial = THREE.NodeMaterial;

type TslFloatInput = THREE.Node<'float'>;
type TslVec3Input = THREE.Node<'vec3'>;
type TslVec4Like = THREE.Node<'vec4'>;

interface HairTslUniformHandles {
  uKeyLightDir: { value: THREE.Vector3 };
  uNormalTransfer: { value: number };
  uAnisotropy: { value: number };
  uSpecSharpness: { value: number };
  uRimTransmission: { value: number };
  uRootAO: { value: number };
  uStrandVariation: { value: number };
  uSaturation: { value: number };
  uFiberDetail: { value: number };
  uChromaDespill: { value: number };
  uPhysicsActive: { value: number };
  uHeadPivot: { value: THREE.Vector3 };
  uHeadTrans: { value: THREE.Vector3 };
  uHeadQuat: { value: THREE.Vector4 };
  uGuideDispTexNode: ReturnType<typeof texture>;
  uGuideDispTexSize: { value: THREE.Vector2 };
  fallbackTex: THREE.DataTexture;
}

function createFallbackGuideDispTexture(): THREE.DataTexture {
  const data = new Float32Array([0, 0, 0, 0.05]);
  const tex = new THREE.DataTexture(
    data,
    1,
    1,
    THREE.RGBAFormat,
    THREE.FloatType
  );
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Stage 6 (WebGPU TSL Edition): Creates a real-time Anisotropic Stylized Hair `THREE.NodeMaterial`
 * written 100% in Three.js Shading Language (`three/tsl`) for native `WebGPURenderer` WGSL execution:
 * - WebGPU Vertex-Stage 2-Guide FTL-XPBD Hair Physics Skinning via `textureLoad` (`uGuideDispTexNode.load(ivec2(...))`)
 *   on compact RGBA32F `DataTexture` (zero per-frame vertex buffer uploads, 100% WGSL vertex-stage compliant)
 * - Sculptural Proxy Normal Transfer (Guilty Gear / Genshin / Arcane unified volume lighting)
 * - Dual Shifted Kajiya-Kay / Scheuermann Anisotropic Specular Streaks (R + TRT lobes)
 * - Marschner TT Warm Subsurface Backlight Transmission
 * - Inherited 3D Mesh Texture Color + Root/Cavity AO + Strand ID Variation
 * - Procedural Multi-Fiber Micro-Grooves & Alpha-Cutout Taper (casts crisp alpha-tested WebGPU shadows)
 * - Native `THREE.ClippingGroup` support for live 3D 50/50 split comparison
 */
export function createStylizedHairMaterial(
  initial: HairShaderConfig,
  clippingPlanes: THREE.Plane[] = []
): StylizedHairMaterial {
  const fallbackTex = createFallbackGuideDispTexture();

  const uKeyLightDir = uniform(new THREE.Vector3(0.45, 0.72, 0.52).normalize());
  const uKeyLightColor = uniform(new THREE.Color('#fff4e4'));
  const uSkyColor = uniform(new THREE.Color('#9ab8e8'));
  const uGroundColor = uniform(new THREE.Color('#272930'));

  const uNormalTransfer = uniform(initial.normalTransfer);
  const uAnisotropy = uniform(initial.anisotropyStrength);
  const uSpecSharpness = uniform(initial.specularSharpness);
  const uRimTransmission = uniform(initial.rimTransmission);
  const uRootAO = uniform(initial.rootAO);
  const uStrandVariation = uniform(initial.strandVariation);
  const uSaturation = uniform(initial.colorSaturation);
  const uFiberDetail = uniform(initial.fiberMicroDetail);
  const uChromaDespill = uniform(0.92);

  // GPU Chaos / Niagara Hair Physics Skinning uniforms
  const uPhysicsActive = uniform(0.0);
  const uHeadPivot = uniform(new THREE.Vector3(0, 0.65, 0));
  const uHeadTrans = uniform(new THREE.Vector3(0, 0, 0));
  const uHeadQuat = uniform(new THREE.Vector4(0, 0, 0, 1));
  const uGuideDispTexNode = texture(fallbackTex);
  const uGuideDispTexSize = uniform(new THREE.Vector2(1, 1));

  // Varyings interpolated from WebGPU vertex stage to fragment stage
  const vFiberNormal = varyingProperty('vec3', 'vHairFiberNormal');
  const vProxyNormal = varyingProperty('vec3', 'vHairProxyNormal');
  const vTangent = varyingProperty('vec3', 'vHairTangent');
  const vWorldPos = varyingProperty('vec3', 'vHairWorldPos');
  const vMeta = varyingProperty('vec3', 'vHairMeta');
  const vColor = varyingProperty('vec3', 'vHairColor');

  // WGSL evaluates both branches of `select(...)` eagerly; dividing by `sqrt(max(lenSq, 1e-12))`
  // prevents `inverseSqrt(0.0)` / `0.0 / 0.0` NaN poisoning on every WebGPU & WebGL2 driver.
  const safeNormalize3 = (vNode: TslVec3Input, fallbackNode: TslVec3Input) => {
    const v = vec3(vNode);
    const lenSq = dot(v, v);
    return select(
      lenSq.greaterThan(1e-8),
      v.div(sqrt(max(lenSq, float(1e-12)))),
      vec3(fallbackNode)
    );
  };

  const safeNormalize4 = (vNode: TslVec4Like, fallbackNode: TslVec4Like) => {
    const v = vec4(vNode);
    const lenSq = dot(v, v);
    return select(
      lenSq.greaterThan(1e-10),
      v.div(sqrt(max(lenSq, float(1e-12)))),
      vec4(fallbackNode)
    );
  };

  const rotateByQuat = (vNode: TslVec3Input, q: TslVec4Like) => {
    const v = vec3(vNode);
    const qxyz = vec3(q.x, q.y, q.z);
    const t = cross(qxyz, v).mul(2.0);
    return v.add(t.mul(q.w)).add(cross(qxyz, t));
  };

  const loadGuideDisp = (guideIdx: TslFloatInput, ptIdx: TslFloatInput) => {
    const maxPx = max(float(0.0), uGuideDispTexSize.x.sub(1.0));
    const maxGy = max(float(0.0), uGuideDispTexSize.y.sub(1.0));
    const px = int(clamp(floor(float(ptIdx).add(0.5)), float(0.0), maxPx));
    const gy = int(clamp(floor(float(guideIdx).add(0.5)), float(0.0), maxGy));
    return uGuideDispTexNode.load(ivec2(px, gy));
  };

  // 1. WebGPU Vertex Stage: 2-Guide FTL-XPBD Skinning + World Normal/Tangent Transport
  const hairPositionNode = Fn(() => {
    const aColor = attribute('color', 'vec3');
    const aProxyNormal = attribute('aProxyNormal', 'vec3');
    const aTangent = attribute('aTangent', 'vec3');
    const aStrandMeta = attribute('aStrandMeta', 'vec3');
    const aGuideBind = attribute('aGuideBind', 'vec4');

    const localPos = vec3(positionLocal).toVar();
    const localNorm = vec3(normalLocal).toVar();
    const localProxyNorm = vec3(aProxyNormal).toVar();
    const localTan = vec3(aTangent).toVar();

    If(uPhysicsActive.greaterThan(0.5), () => {
      // 1a. Rigid head rotation around anatomical neck pivot + translation
      localPos.assign(
        uHeadPivot
          .add(rotateByQuat(localPos.sub(uHeadPivot), uHeadQuat))
          .add(uHeadTrans)
      );
      localNorm.assign(rotateByQuat(localNorm, uHeadQuat));
      localProxyNorm.assign(rotateByQuat(localProxyNorm, uHeadQuat));
      localTan.assign(rotateByQuat(localTan, uHeadQuat));

      // 1b. 2-Guide barycentric FTL-XPBD displacement + exact deformed tangent/normal frame
      const g0 = float(aGuideBind.x);
      If(g0.greaterThanEqual(0.0), () => {
        const g1 = select(
          aGuideBind.y.greaterThanEqual(0.0),
          float(aGuideBind.y),
          g0
        );
        const w0 = float(aGuideBind.z);
        const pIdx = floor(aGuideBind.w);
        const fracScale = fract(aGuideBind.w);
        const lenScale = select(
          fracScale.greaterThan(0.05),
          fracScale.mul(2.0),
          float(1.0)
        );
        const maxP = max(float(0.0), uGuideDispTexSize.x.sub(1.0));

        const s0 = loadGuideDisp(g0, pIdx);
        const s1 = loadGuideDisp(g1, pIdx);
        const disp = mix(s1.xyz, s0.xyz, w0).mul(lenScale);
        const segSpan = max(
          float(0.004),
          mix(s1.w, s0.w, w0).mul(lenScale)
        );
        localPos.addAssign(disp);

        const pPrev = max(float(0.0), pIdx.sub(1.0));
        const pNext = min(maxP, pIdx.add(1.0));
        const dPrev = mix(
          loadGuideDisp(g1, pPrev).xyz,
          loadGuideDisp(g0, pPrev).xyz,
          w0
        ).mul(lenScale);
        const dNext = mix(
          loadGuideDisp(g1, pNext).xyz,
          loadGuideDisp(g0, pNext).xyz,
          w0
        ).mul(lenScale);

        const rigidTan = safeNormalize3(localTan, vec3(0.0, -1.0, 0.0));
        const rawTan = rigidTan.mul(segSpan).add(dNext.sub(dPrev));
        const deformedTan = safeNormalize3(rawTan, rigidTan);

        // Minimal-arc parallel-transport quaternion rotation of fiber normal
        const r = dot(rigidTan, deformedTan).add(1.0);
        const isOpposite = r.lessThan(1e-5);
        const fallbackAxis = select(
          abs(rigidTan.x).greaterThan(abs(rigidTan.z)),
          vec3(rigidTan.y.negate(), rigidTan.x, 0.0),
          vec3(0.0, rigidTan.z.negate(), rigidTan.y)
        );
        const bendAxis = select(
          isOpposite,
          fallbackAxis,
          cross(rigidTan, deformedTan)
        );
        const bendW = select(isOpposite, float(0.0), r);
        const qBend = safeNormalize4(
          vec4(bendAxis.x, bendAxis.y, bendAxis.z, bendW),
          vec4(0.0, 0.0, 0.0, 1.0)
        );

        const rotatedNorm = rotateByQuat(localNorm, qBend);
        const orthoNorm = rotatedNorm.sub(
          deformedTan.mul(dot(rotatedNorm, deformedTan))
        );
        localNorm.assign(
          safeNormalize3(
            orthoNorm,
            safeNormalize3(rotatedNorm, vec3(0.0, 0.0, 1.0))
          )
        );
        localTan.assign(deformedTan);
      });
    });

    vFiberNormal.assign(
      safeNormalize3(
        modelWorldMatrix.mul(vec4(localNorm, 0.0)).xyz,
        vec3(0.0, 0.0, 1.0)
      )
    );
    vProxyNormal.assign(
      safeNormalize3(
        modelWorldMatrix.mul(vec4(localProxyNorm, 0.0)).xyz,
        vec3(0.0, 1.0, 0.0)
      )
    );
    vTangent.assign(
      safeNormalize3(
        modelWorldMatrix.mul(vec4(localTan, 0.0)).xyz,
        vec3(0.0, -1.0, 0.0)
      )
    );
    vWorldPos.assign(modelWorldMatrix.mul(vec4(localPos, 1.0)).xyz);
    vMeta.assign(aStrandMeta);
    vColor.assign(aColor);

    return localPos;
  })();

  // Shared procedural micro-fiber alpha coverage for both color & shadow-map alpha cutout
  const computeAlphaCoverage = Fn(() => {
    const uvCoord = uv();
    const u = uvCoord.x;
    const t = uvCoord.y;
    const aStrandMeta = attribute('aStrandMeta', 'vec3');
    const strandRand = aStrandMeta.x;
    const clumpRand = aStrandMeta.y;

    const edgeDist = abs(u.sub(0.5)).mul(2.0);
    const freq1 = float(4.0).add(floor(strandRand.mul(3.0)));
    const microWave = float(0.5).add(
      cos(u.mul(freq1).add(strandRand.mul(6.2831)).mul(6.28318)).mul(0.5)
    );
    const microWave2 = float(0.5).add(
      sin(u.mul(9.0).add(clumpRand.mul(5.1)).mul(6.28318)).mul(0.5)
    );
    const fiberMask = mix(
      float(1.0),
      float(0.55).add(
        microWave.mul(0.7).add(microWave2.mul(0.3)).mul(0.45)
      ),
      uFiberDetail
    );

    const tipFade = float(1.0).sub(
      smoothstep(0.76, 1.0, t).mul(float(0.55).add(edgeDist.mul(0.45)))
    );
    const edgeFade = float(1.0).sub(
      smoothstep(0.68, 1.0, edgeDist.mul(float(1.0).sub(fiberMask.mul(0.25))))
    );
    return tipFade
      .mul(edgeFade)
      .mul(mix(float(1.0), fiberMask, uFiberDetail.mul(0.65).mul(t)));
  });

  // 2. WebGPU Fragment Stage: Dual-Lobe Marschner/Kajiya-Kay Anisotropic Hair Shading
  const hairColorNode = Fn(() => {
    const uvCoord = uv();
    const u = uvCoord.x;
    const t = uvCoord.y;
    const strandRand = vMeta.x;
    const clumpRand = vMeta.y;
    const cavity = vMeta.z;

    const edgeDist = abs(u.sub(0.5)).mul(2.0);
    const freq1 = float(4.0).add(floor(strandRand.mul(3.0)));
    const microWave = float(0.5).add(
      cos(u.mul(freq1).add(strandRand.mul(6.2831)).mul(6.28318)).mul(0.5)
    );
    const microWave2 = float(0.5).add(
      sin(u.mul(9.0).add(clumpRand.mul(5.1)).mul(6.28318)).mul(0.5)
    );
    const fiberMask = mix(
      float(1.0),
      float(0.55).add(
        microWave.mul(0.7).add(microWave2.mul(0.3)).mul(0.45)
      ),
      uFiberDetail
    );

    const tipFade = float(1.0).sub(
      smoothstep(0.76, 1.0, t).mul(float(0.55).add(edgeDist.mul(0.45)))
    );
    const edgeFade = float(1.0).sub(
      smoothstep(0.68, 1.0, edgeDist.mul(float(1.0).sub(fiberMask.mul(0.25))))
    );
    const alphaCoverage = tipFade
      .mul(edgeFade)
      .mul(mix(float(1.0), fiberMask, uFiberDetail.mul(0.65).mul(t)));

    If(alphaCoverage.lessThan(0.26), () => {
      Discard();
    });

    const baseFiberNorm = safeNormalize3(vFiberNormal, vec3(0.0, 0.0, 1.0));
    const facingFiberNorm = select(
      frontFacing,
      baseFiberNorm,
      baseFiberNorm.negate()
    );
    const pNorm = safeNormalize3(vProxyNormal, facingFiberNorm);

    // Micro-groove normal perturbation across ribbon/bristle width
    const groove = sin(u.mul(freq1).add(strandRand).mul(6.28318))
      .mul(0.24)
      .mul(uFiberDetail);
    const T = safeNormalize3(vTangent, vec3(0.0, -1.0, 0.0));
    const fallbackB = safeNormalize3(
      select(
        abs(T.y).lessThan(0.9),
        vec3(T.z.negate(), 0.0, T.x),
        vec3(T.y, T.x.negate(), 0.0)
      ),
      vec3(1.0, 0.0, 0.0)
    );
    const B = safeNormalize3(cross(T, facingFiberNorm), fallbackB);
    const fNorm = safeNormalize3(
      facingFiberNorm.add(B.mul(groove)),
      facingFiberNorm
    );

    // Style-Lock Normal Transfer: blend fiber normal with smooth sculpted proxy normal
    // (safeNormalize3 prevents NaN on back-facing ribbons when `fNorm ≈ -pNorm` and `uNormalTransfer ≈ 0.5`)
    const N = safeNormalize3(mix(fNorm, pNorm, uNormalTransfer), fNorm);
    const V = safeNormalize3(
      cameraPosition.sub(vWorldPos),
      vec3(0.0, 0.0, 1.0)
    );
    const L = safeNormalize3(uKeyLightDir, vec3(0.0, 1.0, 0.0));

    // Inherited 3D texture pigment + GPU chroma-spill guard + saturation + per-strand value variation
    const baseVertCol = max(vec3(0.005), vColor);
    const maxMelaninG = baseVertCol.x.mul(0.54).add(baseVertCol.z.mul(0.48));
    const despilledG = mix(
      baseVertCol.y,
      min(baseVertCol.y, maxMelaninG),
      uChromaDespill.mul(0.88)
    );
    const preLuma = dot(baseVertCol, vec3(0.34, 0.48, 0.18));
    const despilledCol = vec3(baseVertCol.x, despilledG, baseVertCol.z);
    const postLuma = max(float(0.004), dot(despilledCol, vec3(0.34, 0.48, 0.18)));
    const rawAlbedo = despilledCol.mul(
      clamp(preLuma.div(postLuma), float(0.82), float(1.18))
    );
    const luma = dot(rawAlbedo, vec3(0.2126, 0.7152, 0.0722));
    const satAlbedo = max(
      vec3(0.004),
      mix(vec3(luma), rawAlbedo, uSaturation)
    );
    const idJitter = strandRand.sub(0.5).mul(2.0).mul(uStrandVariation);
    const fiberShade = mix(
      float(1.0),
      float(0.84).add(microWave.mul(0.26)),
      uFiberDetail.mul(0.75)
    );
    const albedo = satAlbedo
      .mul(clamp(float(1.0).add(idJitter), 0.55, 1.55))
      .mul(fiberShade);

    // Root & sculpted crevice Ambient Occlusion
    const rootShadow = mix(
      float(1.0).sub(uRootAO.mul(0.72)),
      float(1.0),
      smoothstep(0.0, 0.52, t)
    );
    const cavityShadow = float(1.0).sub(cavity.mul(uRootAO).mul(0.55));
    const ao = clamp(rootShadow.mul(cavityShadow), 0.14, 1.0);

    // Wrapped studio diffuse + subtle cel ramp sharpening at high normalTransfer
    const nDotL = dot(N, L);
    const wrappedDiff = clamp(nDotL.add(0.42).div(1.42), 0.0, 1.0);
    const celDiff = smoothstep(0.28, 0.62, wrappedDiff);
    const diffFactor = mix(
      wrappedDiff,
      mix(wrappedDiff, celDiff, 0.45),
      uNormalTransfer
    );

    const hemiLight = mix(
      uGroundColor,
      uSkyColor,
      N.y.mul(0.5).add(0.5)
    ).mul(0.62);
    const diffuse = albedo
      .mul(uKeyLightColor.mul(diffFactor).mul(1.12).add(hemiLight))
      .mul(ao);

    // Dual Shifted Kajiya-Kay / Scheuermann Anisotropic Highlights (R + TRT lobes)
    const shiftJitter = strandRand
      .sub(0.5)
      .mul(0.18)
      .add(microWave.sub(0.5).mul(0.08).mul(uFiberDetail));
    const tPrimary = safeNormalize3(
      T.add(N.mul(float(-0.14).add(shiftJitter))),
      T
    );
    const tSecondary = safeNormalize3(
      T.add(N.mul(float(0.22).sub(shiftJitter.mul(1.2)))),
      T
    );

    // Safe half-vector prevents `normalize(vec3(0))` NaN when viewing backlit hair (`L ≈ -V`)
    const H = safeNormalize3(L.add(V), T);
    const strandSpecular = (
      shiftedT: TslVec3Input,
      exponent: TslFloatInput
    ) => {
      const dotTH = clamp(dot(shiftedT, H), -1.0, 1.0);
      const sinTH = sqrt(max(float(0.0001), float(1.0).sub(dotTH.mul(dotTH))));
      const dirAtten = smoothstep(-1.0, 0.0, dotTH);
      return dirAtten.mul(pow(sinTH, exponent));
    };

    const specMask = smoothstep(0.05, 0.35, t)
      .mul(float(1.0).sub(smoothstep(0.88, 1.0, t)))
      .mul(clamp(nDotL.add(0.35), 0.0, 1.0));
    const spec1 = strandSpecular(tPrimary, max(float(4.0), uSpecSharpness));
    const spec2 = strandSpecular(
      tSecondary,
      max(float(12.0), uSpecSharpness.mul(0.45))
    );

    const specColor1 = mix(
      vec3(1.0, 0.97, 0.92),
      albedo.mul(2.2).add(vec3(0.25)),
      0.2
    );
    const specColor2 = albedo.mul(2.8).add(vec3(0.14, 0.09, 0.05));
    const specular = specColor1
      .mul(spec1)
      .mul(0.42)
      .add(specColor2.mul(spec2).mul(0.48))
      .mul(uAnisotropy)
      .mul(specMask)
      .mul(ao);

    // Marschner TT Subsurface Backlight / Fresnel Rim Transmission
    const fresnel = pow(float(1.0).sub(max(float(0.0), dot(N, V))), 3.2);
    const backLight = pow(
      clamp(dot(L.negate(), V).mul(0.5).add(0.5), 0.0, 1.0),
      2.0
    );
    const transmissionColor = albedo.mul(1.9).add(vec3(0.18, 0.11, 0.06));
    const rim = transmissionColor
      .mul(fresnel)
      .mul(float(0.35).add(backLight.mul(0.85)))
      .mul(uRimTransmission)
      .mul(float(0.35).add(t.mul(0.65)));

    return vec4(diffuse.add(specular).add(rim), 1.0);
  })();

  const mat = new THREE.NodeMaterial();
  mat.name = 'StylizedHairTSLNodeMaterial';
  mat.side = THREE.DoubleSide;
  mat.lights = false;
  mat.clippingPlanes = clippingPlanes;
  mat.positionNode = hairPositionNode;
  mat.colorNode = hairColorNode;
  mat.opacityNode = computeAlphaCoverage();
  mat.alphaTestNode = float(0.26);

  const handles: HairTslUniformHandles = {
    uKeyLightDir,
    uNormalTransfer,
    uAnisotropy,
    uSpecSharpness,
    uRimTransmission,
    uRootAO,
    uStrandVariation,
    uSaturation,
    uFiberDetail,
    uChromaDespill,
    uPhysicsActive,
    uHeadPivot,
    uHeadTrans,
    uHeadQuat,
    uGuideDispTexNode,
    uGuideDispTexSize,
    fallbackTex,
  };
  mat.userData._hairTslUniforms = handles;
  mat.userData._fallbackGuideTex = fallbackTex;

  return mat;
}

export function updateHairShaderUniforms(
  material: StylizedHairMaterial,
  config: HairShaderConfig,
  sunDirection?: THREE.Vector3,
  chromaDespill?: number
): void {
  const u = material.userData._hairTslUniforms as
    | HairTslUniformHandles
    | undefined;
  if (!u) return;

  u.uNormalTransfer.value = config.normalTransfer;
  u.uAnisotropy.value = config.anisotropyStrength;
  u.uSpecSharpness.value = config.specularSharpness;
  u.uRimTransmission.value = config.rimTransmission;
  u.uRootAO.value = config.rootAO;
  u.uStrandVariation.value = config.strandVariation;
  u.uSaturation.value = config.colorSaturation;
  u.uFiberDetail.value = config.fiberMicroDetail;
  if (typeof chromaDespill === 'number' && Number.isFinite(chromaDespill)) {
    u.uChromaDespill.value = THREE.MathUtils.clamp(chromaDespill, 0, 1);
  }
  if (
    sunDirection &&
    Number.isFinite(sunDirection.x) &&
    Number.isFinite(sunDirection.y) &&
    Number.isFinite(sunDirection.z) &&
    sunDirection.lengthSq() > 1e-8
  ) {
    u.uKeyLightDir.value.copy(sunDirection).normalize();
  }
}

export function updateHairPhysicsUniforms(
  material: StylizedHairMaterial,
  active: boolean,
  pivot?: [number, number, number],
  translation?: THREE.Vector3,
  quaternion?: THREE.Quaternion,
  guideDispTex?: THREE.DataTexture | null,
  texWidth?: number,
  texHeight?: number
): void {
  const u = material.userData._hairTslUniforms as
    | HairTslUniformHandles
    | undefined;
  if (!u) return;

  u.uPhysicsActive.value = active ? 1.0 : 0.0;
  if (pivot) {
    u.uHeadPivot.value.set(pivot[0], pivot[1], pivot[2]);
  }
  if (translation) {
    u.uHeadTrans.value.copy(translation);
  }
  if (quaternion) {
    u.uHeadQuat.value.set(
      quaternion.x,
      quaternion.y,
      quaternion.z,
      quaternion.w
    );
  }
  if (guideDispTex) {
    u.uGuideDispTexNode.value = guideDispTex;
    u.uGuideDispTexSize.value.set(
      Math.max(1, texWidth ?? 1),
      Math.max(1, texHeight ?? 1)
    );
  }
}

export interface MaskedHairCardsPreviewMaterialParams {
  colorAlphaTexture: THREE.DataTexture;
  flowTexture: THREE.DataTexture;
  depthTexture: THREE.DataTexture;
  alphaCutoff: number;
  doubleSided: boolean;
}

/**
 * Creates a real-time WebGPU TSL Anisotropic Hair-Card `THREE.NodeMaterial` directly from the
 * parsed `.GLB`'s embedded `Color+Alpha`, `Flow`, and `Depth` PNG atlases:
 * - Enforces exact glTF `alphaMode: "MASK"` cutout (`alpha < alphaCutoff` -> `Discard()` + shadow `alphaTestNode`)
 * - Decodes per-texel 2D UV fiber tangent from `Flow` PNG into 3D world fiber tangent along the card's TBN frame
 * - Perturbs card normal across fiber grooves from `Depth` PNG relief
 * - Evaluates Dual-Shifted Kajiya-Kay / Marschner anisotropic hair lighting with ZERO isotropic plastic environment washout!
 */
export function createMaskedHairCardsPreviewMaterial(
  params: MaskedHairCardsPreviewMaterialParams,
  shaderConfig: HairShaderConfig,
  sunDirection?: THREE.Vector3,
  clippingPlanes: THREE.Plane[] = []
): StylizedHairMaterial {
  const initSun =
    sunDirection && sunDirection.lengthSq() > 1e-8
      ? sunDirection.clone().normalize()
      : new THREE.Vector3(0.45, 0.72, 0.52).normalize();

  const uKeyLightDir = uniform(initSun);
  const uKeyLightColor = uniform(new THREE.Color('#fff4e4'));
  const uSkyColor = uniform(new THREE.Color('#9ab8e8'));
  const uGroundColor = uniform(new THREE.Color('#272930'));

  const uNormalTransfer = uniform(shaderConfig.normalTransfer);
  const uAnisotropy = uniform(shaderConfig.anisotropyStrength);
  const uSpecSharpness = uniform(shaderConfig.specularSharpness);
  const uRimTransmission = uniform(shaderConfig.rimTransmission);
  const uRootAO = uniform(shaderConfig.rootAO);
  const uStrandVariation = uniform(shaderConfig.strandVariation);
  const uSaturation = uniform(shaderConfig.colorSaturation);
  const uFiberDetail = uniform(shaderConfig.fiberMicroDetail);
  const uChromaDespill = uniform(0.92);
  const uAlphaCutoff = uniform(params.alphaCutoff);

  const vCardNormal = varyingProperty('vec3', 'vCardWorldNormal');
  const vCardBitangentU = varyingProperty('vec3', 'vCardWorldBitangentU');
  const vCardTangentV = varyingProperty('vec3', 'vCardWorldTangentV');
  const vCardWorldPos = varyingProperty('vec3', 'vCardWorldPos');

  const safeNorm3 = (vNode: TslVec3Input, fallbackNode: TslVec3Input) => {
    const v = vec3(vNode);
    const lenSq = dot(v, v);
    return select(
      lenSq.greaterThan(1e-8),
      v.div(sqrt(max(lenSq, float(1e-12)))),
      vec3(fallbackNode)
    );
  };

  const cardPositionNode = Fn(() => {
    const aTangent4 = attribute('tangent', 'vec4');
    const localPos = vec3(positionLocal);
    const worldN = safeNorm3(
      modelWorldMatrix.mul(vec4(normalLocal, 0.0)).xyz,
      vec3(0.0, 0.0, 1.0)
    );
    // glTF `TANGENT.xyz` points along `+U` (across strip width); `cross(N, U)` points along `+V` (root-to-tip)
    const rawWorldU = modelWorldMatrix.mul(vec4(aTangent4.xyz, 0.0)).xyz;
    const orthoU = rawWorldU.sub(worldN.mul(dot(rawWorldU, worldN)));
    const worldU = safeNorm3(orthoU, vec3(1.0, 0.0, 0.0));
    const worldV = safeNorm3(
      cross(worldN, worldU).mul(aTangent4.w),
      vec3(0.0, -1.0, 0.0)
    );

    vCardNormal.assign(worldN);
    vCardBitangentU.assign(worldU);
    vCardTangentV.assign(worldV);
    vCardWorldPos.assign(modelWorldMatrix.mul(vec4(localPos, 1.0)).xyz);
    return localPos;
  })();

  const cardOpacityNode = Fn(() => {
    return texture(params.colorAlphaTexture, uv()).w;
  })();

  const cardColorNode = Fn(() => {
    const uvCoord = uv();
    const texCol = texture(params.colorAlphaTexture, uvCoord);

    If(texCol.w.lessThan(uAlphaCutoff), () => {
      Discard();
    });

    const texFlow = texture(params.flowTexture, uvCoord);
    const texDepth = texture(params.depthTexture, uvCoord);

    const baseN = safeNorm3(vCardNormal, vec3(0.0, 0.0, 1.0));
    const facingN = select(frontFacing, baseN, baseN.negate());
    const axisU = safeNorm3(vCardBitangentU, vec3(1.0, 0.0, 0.0));
    const axisV = safeNorm3(vCardTangentV, vec3(0.0, -1.0, 0.0));

    // Reconstruct 3D world fiber tangent from the baked `Flow` PNG (`R = fx`, `G = fy` in UV space)
    const flowX = texFlow.x.mul(2.0).sub(1.0);
    const flowY = texFlow.y.mul(2.0).sub(1.0);
    const T = safeNorm3(axisU.mul(flowX).add(axisV.mul(flowY)), axisV);

    // Cylindrical micro-relief normal perturbation & inter-fiber crevice occlusion from the baked `Depth` PNG
    const relief = texDepth.x;
    const grooveTilt = float(0.5).sub(relief).mul(0.38).mul(uFiberDetail);
    const N = safeNorm3(facingN.add(axisU.mul(grooveTilt)), facingN);

    const V = safeNorm3(
      cameraPosition.sub(vCardWorldPos),
      vec3(0.0, 0.0, 1.0)
    );
    const L = safeNorm3(uKeyLightDir, vec3(0.0, 1.0, 0.0));

    // Sampled sRGB-decoded linear melanin color + saturation & depth crevice contrast
    const rawCol = max(vec3(0.003), texCol.xyz);
    const luma = dot(rawCol, vec3(0.2126, 0.7152, 0.0722));
    const satAlbedo = max(vec3(0.003), mix(vec3(luma), rawCol, uSaturation));
    const depthAo = clamp(
      mix(float(1.0), float(0.72).add(relief.mul(0.34)), uRootAO),
      0.35,
      1.06
    );
    const albedo = satAlbedo;

    const nDotL = dot(N, L);
    const wrappedDiff = clamp(nDotL.add(0.42).div(1.42), 0.0, 1.0);
    const celDiff = smoothstep(0.28, 0.62, wrappedDiff);
    const diffFactor = mix(
      wrappedDiff,
      mix(wrappedDiff, celDiff, 0.35),
      uNormalTransfer
    );

    const hemiLight = mix(
      uGroundColor,
      uSkyColor,
      N.y.mul(0.5).add(0.5)
    ).mul(0.58);
    const diffuse = albedo
      .mul(uKeyLightColor.mul(diffFactor).mul(1.1).add(hemiLight))
      .mul(depthAo);

    // Dual Shifted Kajiya-Kay Anisotropic Hair Specular Streaks (zero flat plastic sheet reflection!)
    const microShift = relief.sub(0.5).mul(0.16);
    const tPrimary = safeNorm3(
      T.add(N.mul(float(-0.14).add(microShift))),
      T
    );
    const tSecondary = safeNorm3(
      T.add(N.mul(float(0.22).sub(microShift))),
      T
    );
    const H = safeNorm3(L.add(V), T);

    const evalSpec = (shiftedT: TslVec3Input, exponent: TslFloatInput) => {
      const dotTH = clamp(dot(shiftedT, H), -1.0, 1.0);
      const sinTH = sqrt(max(float(0.0001), float(1.0).sub(dotTH.mul(dotTH))));
      const dirAtten = smoothstep(-1.0, 0.0, dotTH);
      return dirAtten.mul(pow(sinTH, exponent));
    };

    const specGate = clamp(nDotL.add(0.32), 0.0, 1.0).mul(
      smoothstep(0.18, 0.72, relief)
    );
    const spec1 = evalSpec(tPrimary, max(float(6.0), uSpecSharpness));
    const spec2 = evalSpec(
      tSecondary,
      max(float(14.0), uSpecSharpness.mul(0.5))
    );

    // Tint highlights richly by melanin albedo so dark brown hair gets warm chestnut sheen, never white plastic!
    const specColor1 = mix(
      albedo.mul(2.4).add(vec3(0.16, 0.13, 0.1)),
      vec3(0.95, 0.9, 0.84),
      0.18
    );
    const specColor2 = albedo.mul(3.0).add(vec3(0.12, 0.07, 0.04));
    const specular = specColor1
      .mul(spec1)
      .mul(0.32)
      .add(specColor2.mul(spec2).mul(0.42))
      .mul(uAnisotropy)
      .mul(specGate)
      .mul(depthAo);

    // Warm Marschner TT Rim Transmission
    const fresnel = pow(float(1.0).sub(max(float(0.0), dot(N, V))), 3.4);
    const backLight = pow(
      clamp(dot(L.negate(), V).mul(0.5).add(0.5), 0.0, 1.0),
      2.0
    );
    const rimCol = albedo.mul(1.85).add(vec3(0.12, 0.07, 0.035));
    const rim = rimCol
      .mul(fresnel)
      .mul(float(0.28).add(backLight.mul(0.75)))
      .mul(uRimTransmission)
      .mul(0.75);

    return vec4(diffuse.add(specular).add(rim), 1.0);
  })();

  const mat = new THREE.NodeMaterial();
  mat.name = 'MaskedHairCardsTSLNodeMaterial';
  mat.side = params.doubleSided ? THREE.DoubleSide : THREE.FrontSide;
  mat.lights = false;
  mat.transparent = false;
  mat.clippingPlanes = clippingPlanes;
  mat.positionNode = cardPositionNode;
  mat.colorNode = cardColorNode;
  mat.opacityNode = cardOpacityNode;
  mat.alphaTestNode = uAlphaCutoff;

  const fallbackTex = createFallbackGuideDispTexture();
  const handles: HairTslUniformHandles = {
    uKeyLightDir,
    uNormalTransfer,
    uAnisotropy,
    uSpecSharpness,
    uRimTransmission,
    uRootAO,
    uStrandVariation,
    uSaturation,
    uFiberDetail,
    uChromaDespill,
    uPhysicsActive: uniform(0.0),
    uHeadPivot: uniform(new THREE.Vector3()),
    uHeadTrans: uniform(new THREE.Vector3()),
    uHeadQuat: uniform(new THREE.Vector4(0, 0, 0, 1)),
    uGuideDispTexNode: texture(fallbackTex),
    uGuideDispTexSize: uniform(new THREE.Vector2(1, 1)),
    fallbackTex,
  };
  mat.userData._hairTslUniforms = handles;
  mat.userData._fallbackGuideTex = fallbackTex;

  return mat;
}
