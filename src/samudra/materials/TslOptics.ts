import * as THREE from 'three/webgpu';
import {
  Fn,
  float,
  vec3,
  vec4,
  uniform,
  attribute,
  instancedBufferAttribute,
  texture,
  uv,
  positionLocal,
  positionWorld,
  normalWorld,
  cameraPosition,
  screenUV,
  sin,
  cos,
  abs,
  floor,
  fract,
  dot,
  length,
  distance,
  max,
  clamp,
  pow,
  exp,
  mix,
  smoothstep,
  normalize,
  refract,
  atan,
} from 'three/tsl';

export interface UniformHandle<T> {
  value: T;
}

/**
 * Shared live TSL uniforms updated every frame or on instant UI slider change
 * (ZERO geometry or shader rebuilds when tweaking optics, surface patterns, or bioluminescence!).
 */
export interface SharedOpticsUniforms {
  uTime: any;
  uStepProgress: any;
  uContractWave: any;
  uSwimDistance: any;
  uLocalPosScale: any;
  uBellCenterY: any;

  // Interactive 3D touch bioluminescent stimulus wave
  uTouchOrigin: any;
  uTouchAge: any;
  uTouchStrength: any;

  // Optical properties
  uClarity: any;
  uRefractionStrength: any;
  uDispersion: any;
  uClearcoat: any;
  uIridescence: any;
  uSubsurface: any;
  uCanalDepth: any;

  // Pattern & bioluminescence
  uPatternMode: any;
  uPatternIntensity: any;
  uPatternScale: any;
  uBiolumeMode: any;
  uBiolumeIntensity: any;

  // 4-stop natural bioluminescent palette
  uCoreColor: any;
  uMesogleaColor: any;
  uCanalAccentColor: any;
  uMarginTipColor: any;

  // Pelagic key light direction (for wrapped subsurface scattering)
  uKeyLightDir: any;
}

export function createSharedOpticsUniforms(): SharedOpticsUniforms {
  return {
    uTime: uniform(0),
    uStepProgress: uniform(1),
    uContractWave: uniform(0),
    uSwimDistance: uniform(0),
    uLocalPosScale: uniform(1.0),
    uBellCenterY: uniform(14.0),
    uTouchOrigin: uniform(new THREE.Vector3(0, 22, 0)),
    uTouchAge: uniform(10),
    uTouchStrength: uniform(0),
    uClarity: uniform(0.82),
    uRefractionStrength: uniform(1.0),
    uDispersion: uniform(0.72),
    uClearcoat: uniform(0.95),
    uIridescence: uniform(0.42),
    uSubsurface: uniform(0.88),
    uCanalDepth: uniform(0.85),
    uPatternMode: uniform(0),
    uPatternIntensity: uniform(0.85),
    uPatternScale: uniform(1.0),
    uBiolumeMode: uniform(0),
    uBiolumeIntensity: uniform(0.92),
    uCoreColor: uniform(new THREE.Color('#ffbe6b')),
    uMesogleaColor: uniform(new THREE.Color('#48c8ff')),
    uCanalAccentColor: uniform(new THREE.Color('#7cf2ff')),
    uMarginTipColor: uniform(new THREE.Color('#ff7d52')),
    uKeyLightDir: uniform(new THREE.Vector3(0.28, 0.9, 0.34).normalize()),
  };
}

// ── SHARED PURE-TSL PROCEDURAL HELPERS (POLE-FREE 3D & ANALYTICAL OPTICS) ──

const selectWeight: any = Fn(([val, idx]: [any, any]) => {
  return clamp(float(1.0).sub(abs(val.sub(idx))), float(0.0), float(1.0));
});

const hash31: any = Fn(([p]: [any]) => {
  const p3: any = fract(p.mul(vec3(0.1031, 0.103, 0.0973)));
  const d: any = dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33));
  return fract(p3.x.add(p3.y).mul(p3.z.add(d)));
});

const noise3D: any = Fn(([p]: [any]) => {
  const i: any = floor(p);
  const f: any = fract(p);
  const u: any = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));

  const n000: any = hash31(i);
  const n100: any = hash31(i.add(vec3(1.0, 0.0, 0.0)));
  const n010: any = hash31(i.add(vec3(0.0, 1.0, 0.0)));
  const n110: any = hash31(i.add(vec3(1.0, 1.0, 0.0)));
  const n001: any = hash31(i.add(vec3(0.0, 0.0, 1.0)));
  const n101: any = hash31(i.add(vec3(1.0, 0.0, 1.0)));
  const n011: any = hash31(i.add(vec3(0.0, 1.0, 1.0)));
  const n111: any = hash31(i.add(vec3(1.0, 1.0, 1.0)));

  const nx00: any = mix(n000, n100, u.x);
  const nx10: any = mix(n010, n110, u.x);
  const nx01: any = mix(n001, n101, u.x);
  const nx11: any = mix(n011, n111, u.x);

  const nxy0: any = mix(nx00, nx10, u.y);
  const nxy1: any = mix(nx01, nx11, u.y);
  return mix(nxy0, nxy1, u.z);
});

const fbm3D: any = Fn(([p]: [any]) => {
  const a: any = noise3D(p).mul(0.55);
  const b: any = noise3D(p.mul(2.07).add(vec3(11.3, 7.1, 19.4))).mul(0.3);
  const c: any = noise3D(p.mul(4.15).add(vec3(23.7, 15.2, 5.8))).mul(0.15);
  return a.add(b).add(c);
});

/** Thin-film spectral rainbow (Airy interference approximation for ctenophore comb rows & opal sheen) */
const thinFilmSpectrum: any = Fn(([phase]: [any]) => {
  const r: any = cos(phase).mul(0.5).add(0.5);
  const g: any = cos(phase.add(2.0944)).mul(0.5).add(0.5);
  const b: any = cos(phase.add(4.1888)).mul(0.5).add(0.5);
  return vec3(r, g, b);
});

/** Shared GPU Verlet sub-frame interpolation node */
function createInterpolatedPositionNode(uStepProgress: any): any {
  const posCurr: any = attribute('position', 'vec3');
  const posPrev: any = attribute('positionPrev', 'vec3');
  return mix(posPrev, posCurr, uStepProgress);
}

/**
 * Evaluate multi-depth biological tissue patterns in pole-free 3D space + parallax-shifted canals.
 * Returns vec3(canalPattern, epidermalMicroRelief, iridescentCombBand).
 */
function buildBellPatternEvaluator(u: SharedOpticsUniforms): any {
  return Fn(([localPos, viewDir, surfNorm, polarV]: [any, any, any, any]) => {
    const t: any = u.uTime;
    const sc: any = u.uPatternScale;

    // Pole-free 3D unit vector on the dome centered around bell core (works in both scene units & SI-meter NeDO meshes)
    const relPos: any = localPos.mul(u.uLocalPosScale).sub(vec3(0.0, u.uBellCenterY, 0.0));
    const unitDir: any = normalize(relPos.add(vec3(0.0001, 0.0001, 0.0001)));

    // Parallax offset inward along refracted view ray -> makes internal canals visibly sit INSIDE the mesoglea!
    const refrRay: any = refract(viewDir.negate(), surfNorm, float(0.74));
    const innerPos: any = relPos.add(refrRay.mul(u.uCanalDepth.mul(2.4)));
    const innerDir: any = normalize(innerPos.add(vec3(0.0001, 0.0001, 0.0001)));

    const azInner: any = (atan as any)(innerDir.z, innerDir.x); // [-PI, PI], completely seamless!
    const azOuter: any = (atan as any)(unitDir.z, unitDir.x);

    // 1) Branching Gastrovascular Radial Canals + Coronal Muscle Striations + Ring Canal
    const organicWarp: any = fbm3D(innerDir.mul(4.5).add(vec3(0.0, t.mul(0.08), 0.0))).sub(0.5).mul(0.28);
    const primAngle: any = azInner.mul(float(16.0).mul(sc)).add(organicWarp.mul(4.0));
    const primaryCanals: any = pow(clamp(float(1.0).sub(abs(sin(primAngle.mul(0.5)))), float(0.0), float(1.0)), float(11.0));
    // Secondary bifurcating radial sub-canals emerge toward outer half of bell
    const secAngle: any = azInner.mul(float(32.0).mul(sc)).sub(organicWarp.mul(5.5));
    const secondaryCanals: any = pow(clamp(float(1.0).sub(abs(sin(secAngle.mul(0.5)))), float(0.0), float(1.0)), float(14.0))
      .mul(smoothstep(float(0.32), float(0.85), polarV))
      .mul(0.68);
    // Marginal ring canal running parallel to the scalloped bell rim
    const ringCanal: any = exp(pow(polarV.sub(0.91).div(0.042), float(2.0)).negate()).mul(0.88);
    // Fine concentric coronal swimming muscle rings pulsing visibly during contraction
    const coronalMuscles: any = pow(sin(polarV.mul(float(46.0).mul(sc)).sub(u.uContractWave.mul(2.4))).mul(0.5).add(0.5), float(4.0))
      .mul(smoothstep(float(0.22), float(0.85), polarV))
      .mul(0.32);
    const apexSoft: any = smoothstep(float(0.03), float(0.18), polarV);
    const patCanals: any = clamp(
      primaryCanals.add(secondaryCanals).mul(apexSoft).add(ringCanal).add(coronalMuscles),
      float(0.0),
      float(1.4),
    );

    // 2) Pelagia / Aurelia 3D Dermal Papules & Micro-Wart Clusters (zero UV pinching!)
    const p3Papule: any = unitDir.mul(float(18.0).mul(sc));
    const papCell: any = fbm3D(p3Papule);
    const papFine: any = noise3D(p3Papule.mul(2.8));
    const papules: any = smoothstep(float(0.56), float(0.82), papCell.mul(0.65).add(papFine.mul(0.45)))
      .mul(smoothstep(float(0.05), float(0.22), polarV))
      .mul(float(1.0).sub(smoothstep(float(0.86), float(1.0), polarV)).mul(0.65).add(0.35));
    const patPapules: any = clamp(papules.mul(1.15).add(primaryCanals.mul(0.28)).add(ringCanal.mul(0.45)), float(0.0), float(1.3));

    // 3) Mastigias Lagoon Organic Exumbrella Spots in 3D spherical cells
    const spotP: any = unitDir.mul(float(10.5).mul(sc));
    const spotN: any = noise3D(spotP);
    const spotFine: any = noise3D(spotP.mul(2.1).add(vec3(5.2, 1.9, 8.7)));
    const spots: any = smoothstep(float(0.62), float(0.78), spotN.mul(0.75).add(spotFine.mul(0.28)))
      .mul(smoothstep(float(0.04), float(0.16), polarV))
      .mul(float(1.0).sub(smoothstep(float(0.76), float(0.96), polarV)));
    const patSpots: any = clamp(spots.mul(1.25).add(ringCanal.mul(0.42)), float(0.0), float(1.3));

    // 4) Ctenophore 8 Iridescent Comb-Cilia Rows with Metachronal Wave Ripples
    const combRow: any = pow(clamp(cos(azOuter.mul(8.0)).mul(0.5).add(0.5), float(0.0), float(1.0)), float(18.0));
    const ciliaTeeth: any = sin(polarV.mul(float(88.0).mul(sc)).sub(t.mul(8.5))).mul(0.45).add(0.55);
    const combMask: any = combRow
      .mul(smoothstep(float(0.06), float(0.22), polarV))
      .mul(float(1.0).sub(smoothstep(float(0.84), float(0.98), polarV)));
    const patComb: any = clamp(combMask.mul(ciliaTeeth).mul(1.35).add(coronalMuscles.mul(0.4)), float(0.0), float(1.4));

    // 5) Atolla Abyssal Coronal Groove & Lappet Chevrons
    const grooveBand: any = exp(pow(polarV.sub(0.64).div(0.065), float(2.0)).negate());
    const lappetChevron: any = pow(clamp(cos(azInner.mul(float(20.0).mul(sc))).mul(0.5).add(0.5), float(0.0), float(1.0)), float(6.0))
      .mul(smoothstep(float(0.56), float(0.95), polarV));
    const patCorona: any = clamp(grooveBand.mul(0.95).add(lappetChevron.mul(0.78)).add(ringCanal.mul(0.85)), float(0.0), float(1.4));

    const m: any = u.uPatternMode;
    const patternVal: any = patCanals
      .mul(selectWeight(m, float(0.0)))
      .add(patPapules.mul(selectWeight(m, float(1.0))))
      .add(patSpots.mul(selectWeight(m, float(2.0))))
      .add(patComb.mul(selectWeight(m, float(3.0))))
      .add(patCorona.mul(selectWeight(m, float(4.0))));

    // Epidermal micro-bump variation (gives subtle organic wet-tissue roughness variance)
    const microRelief: any = fbm3D(unitDir.mul(22.0)).mul(0.6).add(papules.mul(0.4));
    const combBandActive: any = combMask.mul(selectWeight(m, float(3.0)));

    return vec3(patternVal, microRelief, combBandActive);
  });
}

/**
 * Evaluate living luciferin-luciferase bioluminescence excitation wave (both automatic
 * biological rhythm and interactive 3D click stimulus wave).
 * Returns vec4(rgbGlow, scalarEnergy).
 */
function buildBiolumeEvaluator(u: SharedOpticsUniforms): any {
  return Fn(([worldPos, localPos, polarV, patternVal]: [any, any, any, any]) => {
    const t: any = u.uTime;
    const relPos: any = localPos.mul(u.uLocalPosScale).sub(vec3(0.0, u.uBellCenterY, 0.0));
    const az: any = (atan as any)(relPos.z, relPos.x);

    // Mode 0: Contractile peristaltic wave racing from apex -> margin on each stroke
    const waveFront: any = fract(t.mul(0.34));
    const distWave: any = polarV.sub(waveFront.mul(1.25).sub(0.1));
    // Fast attack behind wave front, slow exponential photoprotein decay trail!
    const attack: any = smoothstep(float(0.14), float(0.0), distWave);
    const decay: any = exp(max(float(0.0), distWave.negate()).mul(4.2).negate());
    const contractEnergy: any = attack.mul(decay).mul(0.75).add(0.22);

    // Mode 1: Atolla wyvillei rotating electric burglar-alarm ring around marginal canal!
    const ringBand: any = exp(pow(polarV.sub(0.86).div(0.12), float(2.0)).negate())
      .add(exp(pow(polarV.sub(0.64).div(0.09), float(2.0)).negate()).mul(0.65));
    const spinA: any = pow(sin(az.mul(2.0).sub(t.mul(4.8))).mul(0.5).add(0.5), float(5.0));
    const spinB: any = pow(sin(az.mul(3.0).add(t.mul(3.2))).mul(0.5).add(0.5), float(6.0)).mul(0.55);
    const alarmEnergy: any = ringBand.mul(spinA.add(spinB)).mul(1.35).add(0.12);

    // Mode 2: Ctenophore metachronal rainbow comb-row shimmer
    const combPhase: any = polarV.mul(10.0).sub(t.mul(5.2)).add(az.mul(1.5));
    const combSpec: any = thinFilmSpectrum(combPhase);
    const combEnergy: any = pow(sin(polarV.mul(14.0).sub(t.mul(5.8))).mul(0.5).add(0.5), float(2.0)).mul(0.95).add(0.22);

    // Mode 3: Calm steady breathing hearth
    const steadyEnergy: any = sin(t.mul(1.4).sub(polarV.mul(2.5))).mul(0.18).add(0.55);

    const bm: any = u.uBiolumeMode;
    const autoEnergy: any = contractEnergy
      .mul(selectWeight(bm, float(0.0)))
      .add(alarmEnergy.mul(selectWeight(bm, float(1.0))))
      .add(combEnergy.mul(selectWeight(bm, float(2.0))))
      .add(steadyEnergy.mul(selectWeight(bm, float(3.0))));

    // Interactive 3D touch-stimulus bioluminescent flash expanding radially from click point!
    const touchDist: any = distance(worldPos, u.uTouchOrigin);
    const waveR: any = u.uTouchAge.mul(26.0);
    const ringSharp: any = exp(pow(touchDist.sub(waveR).div(4.8), float(2.0)).negate());
    const touchDecay: any = exp(u.uTouchAge.mul(0.95).negate());
    const touchBurst: any = ringSharp.mul(touchDecay).mul(u.uTouchStrength).mul(2.1);

    const totalEnergy: any = autoEnergy.mul(u.uBiolumeIntensity).add(touchBurst);

    // Spectral tint shifts from white-hot core/accent during flash into deep margin hue
    const baseHue: any = mix(u.uCanalAccentColor, u.uMarginTipColor, smoothstep(float(0.55), float(0.98), polarV));
    const modeHue: any = mix(baseHue, combSpec.mul(1.15), selectWeight(bm, float(2.0)));
    const flashTint: any = mix(modeHue, vec3(0.86, 0.98, 1.0), clamp(touchBurst.mul(0.65), float(0.0), float(0.75)));
    const canalWeight: any = float(0.28).add(patternVal.mul(0.92));
    const glowRgb: any = flashTint.mul(totalEnergy).mul(canalWeight);

    return vec4(glowRgb.x, glowRgb.y, glowRgb.z, totalEnergy);
  });
}

export interface MesogleaBellMaterialHandle {
  material: THREE.MeshPhysicalNodeMaterial;
  setRefractionTexture: (tex: THREE.Texture) => void;
}

/**
 * 1. OUTER MESOGLEA BELL SHELL (Three.js WebGPU TSL MeshPhysicalNodeMaterial)
 *    - True two-pass internal-organ chromatic refraction (bends light from gonads, oral curtains & shafts!)
 *    - Beer-Lambert thickness absorption + overhead pelagic subsurface scattering
 *    - Physical wet-mucus clearcoat (IOR 1.36) + thin-film Airy iridescence
 *    - 3D parallax gastrovascular canals & living bioluminescent wave emission
 */
export function createMesogleaBellMaterial(
  u: SharedOpticsUniforms,
  initialRefractionTex: THREE.Texture,
): MesogleaBellMaterialHandle {
  const mat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  mat.positionNode = createInterpolatedPositionNode(u.uStepProgress);

  const evalPatterns = buildBellPatternEvaluator(u);
  const evalBiolume = buildBiolumeEvaluator(u);

  const viewDirNode: any = cameraPosition.sub(positionWorld).normalize();
  const surfNormNode: any = normalize(normalWorld);
  const nDotVNode: any = abs(dot(viewDirNode, surfNormNode));
  const rimNode: any = clamp(float(1.0).sub(nDotVNode), float(0.0), float(1.0));
  const fresnelNode: any = pow(rimNode, float(2.4));

  const patRes: any = evalPatterns(positionLocal, viewDirNode, surfNormNode, uv().y);
  const patVal: any = patRes.x.mul(u.uPatternIntensity);
  const microRelief: any = patRes.y;
  const combBand: any = patRes.z;

  // Physical PBR wet-jelly surface properties (lit by real pelagic directional + rim + RoomEnvironment IBL!)
  mat.metalnessNode = float(0.0);
  mat.roughnessNode = clamp(float(0.065).add(microRelief.mul(0.12)), float(0.05), float(0.28));
  mat.iorNode = float(1.36);
  mat.clearcoatNode = u.uClearcoat;
  mat.clearcoatRoughnessNode = float(0.05);
  mat.specularIntensityNode = float(1.0);
  mat.iridescenceNode = clamp(u.uIridescence.mul(0.75).add(combBand.mul(0.85)), float(0.0), float(1.0));
  mat.iridescenceIORNode = float(1.33);
  mat.iridescenceThicknessNode = mix(
    float(190.0),
    float(540.0),
    sin(uv().y.mul(8.0).sub(u.uTime.mul(1.8)).add(rimNode.mul(4.5))).mul(0.5).add(0.5),
  );

  // Two-pass screen-space chromatic refraction sampling Pass 1 (gonads + oral arms + pelagic shafts)
  const incident: any = viewDirNode.negate();
  const disp: any = u.uDispersion.mul(0.032);
  const refR: any = refract(incident, surfNormNode, float(1.0).div(float(1.36).sub(disp)));
  const refG: any = refract(incident, surfNormNode, float(1.0).div(float(1.36)));
  const refB: any = refract(incident, surfNormNode, float(1.0).div(float(1.36).add(disp)));

  // Refraction strength scales gently with grazing curvature so thick rim bends internal organs richly!
  const bendMag: any = u.uRefractionStrength.mul(float(0.032).add(fresnelNode.mul(0.045)));
  const uvR: any = screenUV.add(refR.xy.mul(bendMag)).clamp(0.002, 0.998);
  const uvG: any = screenUV.add(refG.xy.mul(bendMag)).clamp(0.002, 0.998);
  const uvB: any = screenUV.add(refB.xy.mul(bendMag)).clamp(0.002, 0.998);

  const texNodeR: any = texture(initialRefractionTex, uvR);
  const texNodeG: any = texture(initialRefractionTex, uvG);
  const texNodeB: any = texture(initialRefractionTex, uvB);

  // Base physical PBR albedo for lit wet-gelatin scattering, specular & clearcoat highlights
  mat.colorNode = Fn(() => {
    const marginTint: any = mix(u.uMesogleaColor, u.uMarginTipColor, smoothstep(float(0.64), float(1.0), uv().y));
    const backScatter: any = pow(
      clamp(dot(viewDirNode.negate(), u.uKeyLightDir).mul(0.5).add(0.5), float(0.0), float(1.0)),
      float(2.2),
    );
    const sssColor: any = mix(u.uMesogleaColor, u.uCoreColor, float(0.38))
      .mul(backScatter.mul(0.55).add(0.25))
      .mul(u.uSubsurface);
    return marginTint.mul(float(0.22).add(fresnelNode.mul(0.55))).add(sssColor.mul(0.38));
  })();

  // Emissive + transmitted optical channel:
  // Keeps Pass-1 chromatic refraction of internal gonads & oral curtains bright from ALL angles
  // (never darkened by N·L shadow side!) layered with Beer-Lambert absorption, 3D parallax canals,
  // living bioluminescent waves, and thin-film iridescence!
  mat.emissiveNode = Fn(() => {
    const refracted: any = vec3(texNodeR.r, texNodeG.g, texNodeB.b);

    // Beer-Lambert optical path length: thicker near bell apex & grazing edges, clearer head-on
    const apexThickness: any = float(1.0).sub(smoothstep(float(0.0), float(0.55), uv().y)).mul(0.45);
    const opticalPath: any = float(0.22).add(fresnelNode.mul(1.18)).add(apexThickness);
    const absorptionTint: any = mix(
      vec3(1.0, 1.0, 1.0),
      u.uMesogleaColor,
      clamp(float(1.0).sub(exp(opticalPath.mul(-0.9))), float(0.0), float(0.78)),
    );
    const transmitted: any = refracted.mul(absorptionTint).mul(mix(float(0.62), float(1.08), u.uClarity));

    // Wrapped pelagic subsurface scatter glow
    const backScatter: any = pow(
      clamp(dot(viewDirNode.negate(), u.uKeyLightDir).mul(0.5).add(0.5), float(0.0), float(1.0)),
      float(2.4),
    );
    const sssGlow: any = mix(u.uMesogleaColor, u.uCoreColor, float(0.4))
      .mul(backScatter.mul(0.32).add(0.08))
      .mul(u.uSubsurface);

    const biolume: any = evalBiolume(positionWorld, positionLocal, uv().y, patVal);
    const biolumeRgb: any = biolume.xyz;

    // Warm internal cavity hearth scattering upward through the dome apex
    const apexGlow: any = exp(pow(uv().y.div(0.38), float(2.0)).negate()).mul(u.uSubsurface).mul(0.24);
    const hearthScatter: any = u.uCoreColor.mul(apexGlow);

    // Subtle edge iridescence glint (boosted on Ctenophore comb-rows)
    const iridPhase: any = rimNode.mul(5.8).add(uv().y.mul(4.2)).sub(u.uTime.mul(1.2));
    const iridRim: any = thinFilmSpectrum(iridPhase)
      .mul(fresnelNode.mul(u.uIridescence).mul(0.48).add(combBand.mul(0.68)));

    // Luminous margin lip highlights scalloped lappets cleanly
    const lipGlow: any = u.uMarginTipColor
      .mul(smoothstep(float(0.86), float(1.0), uv().y))
      .mul(fresnelNode.mul(0.68).add(0.24))
      .mul(u.uBiolumeIntensity.mul(0.52));

    // Rim grazing mesoglea glass sheen
    const marginTint: any = mix(u.uMesogleaColor, u.uMarginTipColor, smoothstep(float(0.68), float(1.0), uv().y));
    const rimSheen: any = marginTint.mul(fresnelNode.mul(0.46));

    const glowing: any = biolumeRgb.mul(0.56).add(hearthScatter).add(iridRim).add(lipGlow).add(sssGlow).add(rimSheen);
    // Filmic soft shoulder on emission preserves jewel-like chroma while transmitted interior stays true
    const softGlow: any = glowing.div(glowing.mul(0.34).add(1.0));
    return transmitted.add(softGlow);
  })();

  // Crystal-clear head-on alpha rising smoothly at grazing wet Fresnel edges & luminous canals
  mat.opacityNode = Fn(() => {
    const centerClear: any = mix(float(0.48), float(0.24), u.uClarity);
    const rimAlpha: any = fresnelNode.mul(0.68);
    const canalAlpha: any = patVal.mul(0.24);
    const marginLip: any = smoothstep(float(0.88), float(1.0), uv().y).mul(0.22);
    return clamp(centerClear.add(rimAlpha).add(canalAlpha).add(marginLip), float(0.16), float(0.94));
  })();

  return {
    material: mat,
    setRefractionTexture(tex: THREE.Texture) {
      if (texNodeR.value !== tex) {
        texNodeR.value = tex;
        texNodeG.value = tex;
        texNodeB.value = tex;
      }
    },
  };
}

/**
 * 2. CONTINUOUS SUBUMBRELLA & VELARIUM INNER WALL (TSL MeshPhysicalNodeMaterial)
 *    Forms the optical inner wall of the gelatinous bell and converges into the Manubrium collar.
 */
export function createSubumbrellaMaterial(u: SharedOpticsUniforms): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  mat.positionNode = createInterpolatedPositionNode(u.uStepProgress);
  mat.metalnessNode = float(0.0);
  mat.roughnessNode = float(0.18);
  mat.clearcoatNode = u.uClearcoat.mul(0.55);
  mat.clearcoatRoughnessNode = float(0.14);

  const viewDir: any = cameraPosition.sub(positionWorld).normalize();
  const nDotV: any = abs(dot(viewDir, normalize(normalWorld)));
  const fresnel: any = pow(clamp(float(1.0).sub(nDotV), float(0.0), float(1.0)), float(2.1));

  // Concentric coronal muscle fibers along the inner bell wall
  const muscles: any = sin(uv().y.mul(36.0).sub(u.uContractWave.mul(2.8))).mul(0.5).add(0.5);
  const radials: any = pow(sin(uv().x.mul(100.53)).mul(0.5).add(0.5), float(6.0));

  mat.colorNode = mix(u.uMarginTipColor, u.uCoreColor, smoothstep(float(0.12), float(0.88), uv().y))
    .mul(muscles.mul(0.25).add(0.75));

  mat.emissiveNode = Fn(() => {
    const lipRing: any = exp(pow(uv().y.sub(0.08).div(0.1), float(2.0)).negate()).mul(0.55);
    const innerTint: any = mix(u.uCanalAccentColor, u.uCoreColor, uv().y);
    return innerTint
      .mul(fresnel.mul(0.45).add(radials.mul(0.28)).add(lipRing))
      .mul(u.uBiolumeIntensity.mul(0.48));
  })();

  mat.opacityNode = Fn(() => {
    const throatSoft: any = float(1.0).sub(smoothstep(float(0.84), float(1.0), uv().y)).mul(0.45).add(0.55);
    const marginSoft: any = smoothstep(float(0.0), float(0.08), uv().y).mul(0.4).add(0.6);
    const base: any = fresnel.mul(0.48).add(0.12).add(muscles.mul(0.06));
    return clamp(base.mul(throatSoft).mul(marginSoft), float(0.06), float(0.62));
  })();

  return mat;
}

/**
 * 3. INTERNAL 4-FOLD HORSESHOE GONAD CLOVER & MANUBRIUM CORE (TSL MeshStandardNodeMaterial)
 *    Rendered in Pass 1 so the outer crystal mesoglea bell visibly refracts and magnifies it!
 */
export function createGonadCoreMaterial(u: SharedOpticsUniforms): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  mat.positionNode = createInterpolatedPositionNode(u.uStepProgress);
  mat.metalnessNode = float(0.0);
  mat.roughnessNode = float(0.32);

  const viewDir: any = cameraPosition.sub(positionWorld).normalize();
  const nDotV: any = abs(dot(viewDir, normalize(normalWorld)));
  const centerDepth: any = pow(clamp(nDotV, float(0.0), float(1.0)), float(1.15));
  const rimGlow: any = pow(clamp(float(1.0).sub(nDotV), float(0.0), float(1.0)), float(2.0));

  // Fine biological horseshoe gonad pleats
  const pleats: any = sin(uv().x.mul(50.265).add(sin(uv().y.mul(10.0).sub(u.uTime.mul(1.2))).mul(0.9))).mul(0.22).add(0.78);
  const pulse: any = sin(u.uTime.mul(2.0).sub(uv().y.mul(3.5))).mul(0.14).add(0.92);

  mat.colorNode = mix(u.uMesogleaColor, u.uCoreColor, clamp(centerDepth.mul(1.15), float(0.0), float(1.0))).mul(pleats);

  mat.emissiveNode = Fn(() => {
    const warmHeart: any = u.uCoreColor.mul(centerDepth.mul(0.88).add(0.18)).mul(pleats);
    const rimAccent: any = u.uCanalAccentColor.mul(rimGlow.mul(0.55));
    const raw: any = warmHeart.add(rimAccent).mul(pulse).mul(u.uSubsurface.mul(0.92));
    return raw.div(raw.mul(0.4).add(1.0));
  })();

  mat.opacityNode = Fn(() => {
    const vCap: any = sin(clamp(uv().y, float(0.0), float(1.0)).mul(3.14159));
    return clamp(centerDepth.mul(0.58).add(0.22).mul(vCap.mul(0.65).add(0.35)), float(0.14), float(0.86));
  })();

  return mat;
}

/**
 * 4. HYPERBOLIC RUFFLED SILK ORAL CURTAINS (TSL MeshPhysicalNodeMaterial)
 *    Gossamer translucent center with bright ruffled lace borders emerging smoothly from the Manubrium.
 */
export function createOralCurtainMaterial(u: SharedOpticsUniforms): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  mat.positionNode = createInterpolatedPositionNode(u.uStepProgress);
  mat.metalnessNode = float(0.0);
  mat.roughnessNode = float(0.26);
  mat.sheenNode = float(0.85);
  mat.sheenRoughnessNode = float(0.35);

  const viewDir: any = cameraPosition.sub(positionWorld).normalize();
  const nDotV: any = abs(dot(viewDir, normalize(normalWorld)));
  const fresnel: any = pow(clamp(float(1.0).sub(nDotV), float(0.0), float(1.0)), float(1.85));

  // uv.x in [0, 1]: center midrib = 0.5, ruffled lace margins = 0 and 1!
  const edgeDist: any = abs(uv().x.sub(0.5)).mul(2.0);
  const v: any = uv().y;

  // Fine longitudinal silk pleats + micro-lace edge detail
  const silkFold: any = sin(edgeDist.mul(18.0).add(v.mul(22.0)).sub(u.uTime.mul(1.8))).mul(0.18).add(0.82);
  const laceEdge: any = smoothstep(float(0.68), float(0.98), edgeDist);
  const midribVein: any = exp(pow(edgeDist.div(0.14), float(2.0)).negate());

  // Traveling wave cascading smoothly down the oral curtains from the bell beat
  const travelWave: any = sin(v.mul(7.0).sub(u.uTime.mul(2.4))).mul(0.24).add(0.84);

  mat.colorNode = Fn(() => {
    const rootToMid: any = mix(u.uCoreColor, u.uMesogleaColor, smoothstep(float(0.0), float(0.45), v));
    const midToTip: any = mix(rootToMid, u.uCanalAccentColor, smoothstep(float(0.38), float(0.88), v));
    const withLace: any = mix(midToTip, u.uMarginTipColor, laceEdge.mul(0.82));
    return withLace.mul(silkFold);
  })();

  mat.emissiveNode = Fn(() => {
    const laceGlow: any = mix(u.uMarginTipColor, u.uCoreColor, float(0.35)).mul(laceEdge.mul(0.68).add(fresnel.mul(0.42)));
    const midribGlow: any = u.uCoreColor.mul(midribVein.mul(0.32)).mul(float(1.0).sub(v.mul(0.65)));
    const touchDist: any = distance(positionWorld, u.uTouchOrigin);
    const touchFlash: any = exp(pow(touchDist.sub(u.uTouchAge.mul(24.0)).div(6.5), float(2.0)).negate())
      .mul(exp(u.uTouchAge.mul(0.9).negate()))
      .mul(u.uTouchStrength);

    const raw: any = laceGlow
      .add(midribGlow)
      .mul(travelWave)
      .mul(u.uBiolumeIntensity.mul(0.52))
      .add(u.uCanalAccentColor.mul(touchFlash.mul(1.15)));
    return raw.div(raw.mul(0.42).add(1.0));
  })();

  mat.opacityNode = Fn(() => {
    // Seamless manubrium root blend + delicate tip feathering
    const rootSoft: any = smoothstep(float(0.0), float(0.07), v).mul(0.55).add(0.45);
    const tipFade: any = float(1.0).sub(smoothstep(float(0.68), float(1.0), v)).mul(0.84).add(0.12);
    const membrane: any = float(0.16).add(fresnel.mul(0.48)).add(laceEdge.mul(0.32)).add(midribVein.mul(0.18));
    return clamp(membrane.mul(rootSoft).mul(tipFade), float(0.04), float(0.84));
  })();

  return mat;
}

/**
 * 4B. MODULAR CENTRAL TAIL / AXIAL STREAMER MATERIAL (TSL MeshPhysicalNodeMaterial)
 *     Renders iridescent comet veils, feathered siphonophore plumes, helical flagella,
 *     tri-ribbon trains, and glowing photophore lantern chains with silky depth & wave pulses.
 */
export function createTailMaterial(u: SharedOpticsUniforms): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  mat.positionNode = createInterpolatedPositionNode(u.uStepProgress);
  mat.metalnessNode = float(0.0);
  mat.roughnessNode = float(0.18);
  mat.clearcoatNode = u.uClearcoat.mul(0.7);
  mat.clearcoatRoughnessNode = float(0.12);
  mat.iridescenceNode = clamp(u.uIridescence.mul(0.85), float(0.0), float(1.0));
  mat.iridescenceIORNode = float(1.34);

  const viewDir: any = cameraPosition.sub(positionWorld).normalize();
  const nDotV: any = abs(dot(viewDir, normalize(normalWorld)));
  const fresnel: any = pow(clamp(float(1.0).sub(nDotV), float(0.0), float(1.0)), float(1.8));

  const v: any = uv().y;
  const edgeDist: any = abs(uv().x.sub(0.5)).mul(2.0);
  const spineCore: any = exp(pow(edgeDist.div(0.24), float(2.0)).negate());
  const edgeRim: any = smoothstep(float(0.62), float(0.98), edgeDist);

  // Traveling bioluminescence pulse racing down the axial tail train
  const cascade: any = pow(sin(v.mul(10.0).sub(u.uTime.mul(3.0))).mul(0.5).add(0.5), float(2.2)).mul(0.65).add(0.35);
  // Subtle rhythmic photophore nodes (glows brightly on Lantern Chain & Siphon Plume bracts!)
  const nodePulse: any = pow(sin(v.mul(37.699).sub(u.uTime.mul(2.2))).mul(0.5).add(0.5), float(6.0));

  mat.colorNode = Fn(() => {
    const coreToMid: any = mix(u.uCoreColor, u.uCanalAccentColor, smoothstep(float(0.0), float(0.55), v));
    const midToTip: any = mix(coreToMid, u.uMarginTipColor, smoothstep(float(0.45), float(0.95), v));
    return mix(midToTip, u.uCoreColor, spineCore.mul(0.42));
  })();

  mat.emissiveNode = Fn(() => {
    const iridPhase: any = v.mul(6.5).add(fresnel.mul(4.0)).sub(u.uTime.mul(1.6));
    const iridTint: any = thinFilmSpectrum(iridPhase).mul(u.uIridescence.mul(0.45));

    const spineGlow: any = mix(u.uCoreColor, u.uCanalAccentColor, float(0.4)).mul(spineCore.mul(0.65).add(nodePulse.mul(0.55)));
    const edgeGlow: any = u.uMarginTipColor.mul(edgeRim.mul(0.55).add(fresnel.mul(0.55)));

    const touchDist: any = distance(positionWorld, u.uTouchOrigin);
    const touchFlash: any = exp(pow(touchDist.sub(u.uTouchAge.mul(24.0)).div(7.0), float(2.0)).negate())
      .mul(exp(u.uTouchAge.mul(0.85).negate()))
      .mul(u.uTouchStrength);

    const raw: any = spineGlow
      .add(edgeGlow)
      .add(iridTint)
      .mul(cascade)
      .mul(u.uBiolumeIntensity.mul(0.68))
      .add(u.uCanalAccentColor.mul(touchFlash.mul(1.3)));
    return raw.div(raw.mul(0.4).add(1.0));
  })();

  mat.opacityNode = Fn(() => {
    const rootBlend: any = smoothstep(float(0.0), float(0.05), v).mul(0.55).add(0.45);
    const tipFade: any = float(1.0).sub(smoothstep(float(0.72), float(1.0), v)).mul(0.86).add(0.1);
    const body: any = float(0.24).add(fresnel.mul(0.52)).add(spineCore.mul(0.32)).add(edgeRim.mul(0.22));
    return clamp(body.mul(rootBlend).mul(tipFade), float(0.05), float(0.9));
  })();

  return mat;
}

/**
 * 5. MARGIN-SOCKETED PEDALIA BULBS -> BEADED NEMATOCYST TENTACLES (TSL MeshStandardNodeMaterial)
 *    Bright glowing basal pedalium seamlessly matching the velarium lip, spiraling nematocyst
 *    pearl batteries along the strand, and traveling bioluminescent wave cascades.
 */
export function createTentacleMaterial(u: SharedOpticsUniforms): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
  });

  mat.positionNode = createInterpolatedPositionNode(u.uStepProgress);
  mat.metalnessNode = float(0.0);
  mat.roughnessNode = float(0.22);

  const viewDir: any = cameraPosition.sub(positionWorld).normalize();
  const nDotV: any = abs(dot(viewDir, normalize(normalWorld)));
  const fresnel: any = pow(clamp(float(1.0).sub(nDotV), float(0.0), float(1.0)), float(1.9));

  const v: any = uv().y;
  // Basal pedalium bulb region nestled directly inside the subumbrella margin
  const pedaliumBulb: any = exp(pow(v.sub(0.025).div(0.04), float(2.0)).negate());
  // Spiraling nematocyst stinging-cell pearl beads along the filament
  const beadZone: any = smoothstep(float(0.08), float(0.18), v).mul(float(1.0).sub(smoothstep(float(0.82), float(1.0), v)));
  const beadPearl: any = pow(
    clamp(sin(v.mul(78.0).add(uv().x.mul(6.283))).mul(0.5).add(0.5), float(0.0), float(1.0)),
    float(7.0),
  ).mul(beadZone);

  // Traveling bioluminescence cascade racing down from bell rim to tentacle tip
  const waveCascade: any = pow(sin(v.mul(8.0).sub(u.uTime.mul(2.8))).mul(0.5).add(0.5), float(2.4)).mul(0.65).add(0.35);

  mat.colorNode = Fn(() => {
    const bulbToBody: any = mix(u.uMarginTipColor, u.uMesogleaColor, smoothstep(float(0.02), float(0.22), v));
    const bodyToTip: any = mix(bulbToBody, u.uCanalAccentColor, smoothstep(float(0.35), float(0.95), v));
    return mix(bodyToTip, vec3(0.95, 0.99, 1.0), beadPearl.mul(0.55));
  })();

  mat.emissiveNode = Fn(() => {
    const bulbGlow: any = mix(u.uCoreColor, u.uMarginTipColor, float(0.55)).mul(pedaliumBulb.mul(1.05));
    const pearlGlow: any = mix(u.uCanalAccentColor, vec3(0.95, 0.99, 1.0), float(0.45)).mul(beadPearl.mul(1.15));
    const rimGlow: any = mix(u.uMesogleaColor, u.uMarginTipColor, float(0.5)).mul(fresnel.mul(0.52));

    const touchDist: any = distance(positionWorld, u.uTouchOrigin);
    const touchFlash: any = exp(pow(touchDist.sub(u.uTouchAge.mul(24.0)).div(7.5), float(2.0)).negate())
      .mul(exp(u.uTouchAge.mul(0.85).negate()))
      .mul(u.uTouchStrength);

    const raw: any = bulbGlow
      .add(pearlGlow.add(rimGlow).mul(waveCascade))
      .mul(u.uBiolumeIntensity.mul(0.68))
      .add(u.uCanalAccentColor.mul(touchFlash.mul(1.25)));
    return raw.div(raw.mul(0.4).add(1.0));
  })();

  mat.opacityNode = Fn(() => {
    // Smooth fade right into subumbrella socket at v=0 (eliminates hard seam!) + ethereal pelagic tip fade
    const rootSocketBlend: any = smoothstep(float(0.0), float(0.025), v).mul(0.65).add(0.35);
    const tipFade: any = float(1.0).sub(smoothstep(float(0.68), float(1.0), v)).mul(0.88).add(0.08);
    const base: any = float(0.32).add(fresnel.mul(0.48)).add(pedaliumBulb.mul(0.35)).add(beadPearl.mul(0.42));
    return clamp(base.mul(rootSocketBlend).mul(tipFade), float(0.04), float(0.94));
  })();

  return mat;
}

/**
 * 6. PHYSICS CONSTRAINT X-RAY LINE MATERIAL (Pure TSL LineBasicNodeMaterial)
 */
export function createXrayConstraintMaterial(
  u: SharedOpticsUniforms,
): THREE.LineBasicNodeMaterial {
  const mat = new THREE.LineBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    opacity: 0.34,
  });
  mat.positionNode = createInterpolatedPositionNode(u.uStepProgress);
  mat.colorNode = u.uCanalAccentColor;
  return mat;
}

export interface PelagicBackdropHandle {
  material: THREE.MeshBasicNodeMaterial;
  uTopColor: UniformHandle<THREE.Color>;
  uBottomColor: UniformHandle<THREE.Color>;
  uShaftIntensity: UniformHandle<number>;
}

/**
 * 7. PELAGIC WATER COLUMN BACKDROP WITH VOLUMETRIC OVERHEAD LIGHT SHAFTS (Pure TSL)
 */
export function createPelagicBackdropMaterial(
  uTime: any,
  uSwimDistance: any,
): PelagicBackdropHandle {
  const uTopColor: any = uniform(new THREE.Color('#0c2c4c'));
  const uBottomColor: any = uniform(new THREE.Color('#020916'));
  const uShaftIntensity: any = uniform(0.56);

  const mat = new THREE.MeshBasicNodeMaterial({
    side: THREE.BackSide,
    depthWrite: false,
  });

  mat.colorNode = Fn(() => {
    const dir: any = normalize(positionLocal);
    const heightT: any = clamp(dir.y.mul(0.5).add(0.5), float(0.0), float(1.0));
    const baseGrad: any = mix(uBottomColor, uTopColor, pow(heightT, float(1.35)));

    // Animated underwater crepuscular caustic light shafts gently gliding with propulsion
    const az: any = (atan as any)(dir.z, dir.x);
    const swimDrift: any = uSwimDistance.mul(0.012);
    const shaftA: any = pow(
      sin(az.mul(5.0).add(dir.y.mul(2.4)).add(uTime.mul(0.18)).add(swimDrift)).mul(0.5).add(0.5),
      float(5.0),
    );
    const shaftB: any = pow(
      sin(az.mul(9.0).sub(dir.y.mul(1.8)).sub(uTime.mul(0.14)).add(swimDrift.mul(0.7))).mul(0.5).add(0.5),
      float(6.0),
    );
    const upperCone: any = smoothstep(float(0.32), float(0.96), heightT);
    const shafts: any = shaftA.mul(0.6).add(shaftB.mul(0.4)).mul(upperCone).mul(uShaftIntensity);

    const shaftColor: any = mix(uTopColor, vec3(0.45, 0.85, 1.0), float(0.45));
    return baseGrad.add(shaftColor.mul(shafts.mul(0.42)));
  })();

  return { material: mat, uTopColor, uBottomColor, uShaftIntensity };
}

export interface MarineSnowHandle {
  sprite: THREE.Sprite;
  material: THREE.SpriteNodeMaterial;
  uColor: UniformHandle<THREE.Color>;
  uOpacity: UniformHandle<number>;
}

/**
 * 8. DUAL-DEPTH JET-STREAMING MARINE SNOW & BOKEH MICRO-PLANKTON (WebGPU-Native Instanced SpriteNodeMaterial)
 *    Streams continuously downward coupled directly to the organism's live jet-propulsion swimDistance
 *    (matching particulate-medusae's pelagic dust stream), with smooth vertical wrap fading so the
 *    creature unmistakably feels like it is thrusting upward through deep ocean water!
 */
export function createMarineSnowSystem(
  uTime: any,
  uSwimDistance: any,
  count: number = 1400,
): MarineSnowHandle {
  const positions = new Float32Array(count * 3);
  const seeds = new Float32Array(count * 3);
  const spanY = 260;

  for (let i = 0; i < count; i++) {
    // Include mid-near plankton (r >= 26) so upward jet speed reads unmistakably against the water column
    const r = 26 + Math.pow(Math.random(), 0.78) * 215;
    const theta = Math.random() * Math.PI * 2;
    const y = (Math.random() - 0.5) * spanY;
    positions[i * 3] = Math.cos(theta) * r;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = Math.sin(theta) * r;

    seeds[i * 3] = Math.random() * 100; // phase
    seeds[i * 3 + 1] = Math.random(); // depth parallax & drift speed weight [0..1]
    seeds[i * 3 + 2] = Math.random(); // bokeh radius & twinkle weight [0..1]
  }

  const posAttr = new THREE.InstancedBufferAttribute(positions, 3);
  const seedAttr = new THREE.InstancedBufferAttribute(seeds, 3);

  const uColor: any = uniform(new THREE.Color('#a6dcff'));
  const uOpacity: any = uniform(0.46);

  const mat = new THREE.SpriteNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  });

  const aPos: any = instancedBufferAttribute(posAttr);
  const aSeed: any = instancedBufferAttribute(seedAttr);

  const spanNode: any = float(spanY);
  // Seamless downward ocean stream driven by live jet propulsion distance (spikes on contraction, coasts on refill)
  const streamSpeed: any = mix(float(0.75), float(1.42), aSeed.y);
  const wrappedNormY: any = fract(
    aPos.y.sub(uSwimDistance.mul(streamSpeed)).div(spanNode).add(0.5),
  );
  const wrappedY: any = wrappedNormY.sub(0.5).mul(spanNode);

  // Subtle lateral turbulence swirl as particles pass through the medusa's wake
  mat.positionNode = Fn(() => {
    const phase: any = aSeed.x;
    const swirlT: any = uTime.mul(0.32).add(wrappedY.mul(0.035)).add(phase);
    const dx: any = sin(swirlT).mul(3.8);
    const dz: any = cos(swirlT.mul(0.87).add(phase.mul(0.5))).mul(3.8);
    return vec3(aPos.x.add(dx), wrappedY, aPos.z.add(dz));
  })();

  // Varied foreground bokeh & distant pinpoint micro-plankton sizes in world units
  mat.scaleNode = mix(float(0.55), float(2.0), pow(aSeed.z, float(1.6)));

  mat.colorNode = Fn(() => {
    const twinkle: any = sin(uTime.mul(1.4).add(aSeed.x)).mul(0.28).add(0.82);
    return uColor.mul(twinkle);
  })();

  mat.opacityNode = Fn(() => {
    // True soft circular bokeh disc per instanced sprite quad
    const pUv: any = uv().sub(0.5);
    const d: any = length(pUv);
    const softDisc: any = float(1.0).sub(smoothstep(float(0.06), float(0.5), d));
    const bokeh: any = pow(softDisc, mix(float(2.4), float(1.35), aSeed.z));
    // Smooth top & bottom wrap envelope so plankton glides in/out seamlessly with zero popping
    const edgeFade: any = smoothstep(float(0.0), float(0.14), wrappedNormY).mul(
      float(1.0).sub(smoothstep(float(0.86), float(1.0), wrappedNormY)),
    );
    return bokeh.mul(edgeFade).mul(uOpacity).mul(mix(float(0.35), float(0.95), aSeed.z));
  })();

  const sprite = new THREE.Sprite(mat);
  sprite.count = count;
  sprite.frustumCulled = false;

  return { sprite, material: mat, uColor, uOpacity };
}
