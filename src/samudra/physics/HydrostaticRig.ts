import * as THREE from 'three/webgpu';
import * as Particulate from 'particulate';
import type {
  AnatomyConfig,
  BellVariant,
  InnerBellVariant,
  OralArmsVariant,
  TailVariant,
  TentacleVariant,
} from '../types';

export interface ScalableConstraint {
  constraint: Particulate.DistanceConstraint;
  restMin: number;
  restMax: number;
}

export interface BellRib {
  start: number;
  yFrac: number;
  baseRadius: number;
  outerLoop: ScalableConstraint[];
  innerChords: ScalableConstraint[];
  spineSpokes: ScalableConstraint[];
}

export interface OralCurtainChain {
  midribIndices: number[];
  outerIndices: number[];
  variant: OralArmsVariant;
  armIndex: number;
  phaseOffset: number;
  baseWidth: number;
  ruffleDepth: number;
}

export interface TailStrandChain {
  nodeIndices: number[];
  variant: TailVariant;
  strandIndex: number;
  strandTotal: number;
  tailScale: number;
}

export interface TentacleStrandChain {
  nodeIndices: number[];
  variant: TentacleVariant;
  strandIndex: number;
  strandTotal: number;
  baseRadius: number;
  tipRadius: number;
  pedaliaSize: number;
  nematocystBeads: number;
}

export interface SkinnedCurtainRuntime {
  chain: OralCurtainChain;
  geometry: THREE.BufferGeometry;
  rows: number;
  cols: number;
  positions: Float32Array;
  positionsPrev: Float32Array;
  normals: Float32Array;
  midSpline: Float32Array;
  outSpline: Float32Array;
}

export interface SkinnedTailRuntime {
  chain: TailStrandChain;
  mode: 'ribbon' | 'tube';
  geometry: THREE.BufferGeometry;
  rows: number;
  cols: number; // cols for ribbon OR radialSegs for tube
  positions: Float32Array;
  positionsPrev: Float32Array;
  normals: Float32Array;
  splinePts: Float32Array;
}

export interface SkinnedTentacleRuntime {
  chain: TentacleStrandChain;
  geometry: THREE.BufferGeometry;
  rings: number;
  radialSegs: number;
  positions: Float32Array;
  positionsPrev: Float32Array;
  normals: Float32Array;
  splinePts: Float32Array;
}

interface ParticleRanges {
  bellEnd: number;
  subumbrellaEnd: number;
  gonadEnd: number;
  oralStart: number;
  oralEnd: number;
  tailStart: number;
  tailEnd: number;
  tentacleStart: number;
  tentacleEnd: number;
}

/**
 * Analytical toroidal vortex-ring wake + gentle abyssal drift + live cursor fluid dipole.
 * Runs natively inside Particulate.ParticleSystem.tick() so outer bell, inner subumbrella,
 * gonads, oral arms, central tail, and marginal tentacles share one continuous fluid medium.
 */
export class VortexWakeForce extends Particulate.Force {
  public time = 0;
  public jetStrength = 0;
  public vortexStrength = 0.8;
  public bellRadius = 21;
  public ringY = 4;
  public vortexDrop = 0;

  public cursorActive = false;
  public cursorPos = new THREE.Vector3();
  public cursorVel = new THREE.Vector3();

  private ranges: ParticleRanges;

  constructor(ranges: ParticleRanges, bellRadius: number) {
    super();
    this.ranges = ranges;
    this.bellRadius = bellRadius;
  }

  override applyForce(ix: number, f0: Float32Array, p0: Float32Array, _p1: Float32Array): void {
    const pIdx = ix / 3;
    if (pIdx < 5) return;

    const x = p0[ix];
    const y = p0[ix + 1];
    const z = p0[ix + 2];

    const rXZ = Math.hypot(x, z);
    const invR = rXZ > 1e-4 ? 1 / rXZ : 0;
    const rx = x * invR;
    const rz = z * invR;
    const tx = -rz;
    const tz = rx;

    const t = this.time;
    const swirlA = Math.sin(t * 0.42 + y * 0.045 + z * 0.03);
    const swirlB = Math.cos(t * 0.36 + y * 0.038 - x * 0.03);
    const currentX = swirlA * 1.15 + tx * Math.sin(t * 0.25 + y * 0.025) * 0.65;
    const currentZ = swirlB * 1.15 + tz * Math.sin(t * 0.25 + y * 0.025) * 0.65;

    const ringRadius = this.bellRadius * 0.82;
    const vortexCenterY = this.ringY - 6.0 - this.vortexDrop * 24.0;
    const dy = y - vortexCenterY;
    const dRingR = rXZ - ringRadius;
    const coreDistSq = dRingR * dRingR + dy * dy + 28.0;
    const vortexGain = (this.jetStrength * 26.0 + 3.2) * this.vortexStrength;

    const vRad = (dy / coreDistSq) * vortexGain * 14.0;
    const vDown = (-dRingR / coreDistSq) * vortexGain * 11.0;

    if (pIdx >= this.ranges.tentacleStart && pIdx < this.ranges.tentacleEnd) {
      f0[ix] += rx * vRad * 0.95 + currentX * 1.45;
      f0[ix + 1] += -12.5 + vDown * 0.85 - this.jetStrength * 4.5;
      f0[ix + 2] += rz * vRad * 0.95 + currentZ * 1.45;
    } else if (pIdx >= this.ranges.tailStart && pIdx < this.ranges.tailEnd) {
      // Central axial tail rides straight inside the jet core with graceful sinusoidal S-sway
      f0[ix] += rx * vRad * 0.35 + currentX * 1.3;
      f0[ix + 1] += -13.5 + vDown * 1.05 - this.jetStrength * 7.2;
      f0[ix + 2] += rz * vRad * 0.35 + currentZ * 1.3;
    } else if (pIdx >= this.ranges.oralStart && pIdx < this.ranges.oralEnd) {
      f0[ix] += rx * vRad * 0.62 + currentX * 0.95;
      f0[ix + 1] += -10.8 + vDown * 0.95 - this.jetStrength * 6.0;
      f0[ix + 2] += rz * vRad * 0.62 + currentZ * 0.95;
    } else if (pIdx >= this.ranges.bellEnd && pIdx < this.ranges.subumbrellaEnd) {
      f0[ix] += currentX * 0.14;
      f0[ix + 1] += -1.8 - this.jetStrength * 1.8;
      f0[ix + 2] += currentZ * 0.14;
    } else if (pIdx >= this.ranges.subumbrellaEnd && pIdx < this.ranges.gonadEnd) {
      f0[ix] += currentX * 0.1;
      f0[ix + 1] += -1.2;
      f0[ix + 2] += currentZ * 0.1;
    } else {
      f0[ix] += currentX * 0.12;
      f0[ix + 2] += currentZ * 0.12;
    }

    if (this.cursorActive && pIdx >= this.ranges.subumbrellaEnd) {
      const cdx = x - this.cursorPos.x;
      const cdy = y - this.cursorPos.y;
      const cdz = z - this.cursorPos.z;
      const cDistSq = cdx * cdx + cdy * cdy + cdz * cdz;
      const maxR = 46.0;
      if (cDistSq < maxR * maxR) {
        const cDist = Math.sqrt(cDistSq);
        const falloff = 1.0 - cDist / maxR;
        const influence = falloff * falloff;
        const pushScale = pIdx >= this.ranges.tailStart ? 42.0 : 24.0;
        f0[ix] += this.cursorVel.x * influence * pushScale + (cdx / (cDist + 2.0)) * influence * 9.0;
        f0[ix + 1] += this.cursorVel.y * influence * pushScale + (cdy / (cDist + 2.0)) * influence * 6.0;
        f0[ix + 2] += this.cursorVel.z * influence * pushScale + (cdz / (cDist + 2.0)) * influence * 9.0;
      }
    }
  }
}

export interface HydrostaticRigData {
  anatomy: AnatomyConfig;
  system: Particulate.ParticleSystem;
  vortexForce: VortexWakeForce;
  positionAttr: THREE.BufferAttribute;
  positionPrevAttr: THREE.BufferAttribute;
  uvAttr: THREE.BufferAttribute;
  bellGeometry: THREE.BufferGeometry;
  subumbrellaGeometry: THREE.BufferGeometry;
  gonadGeometry: THREE.BufferGeometry;
  xrayLineGeometry: THREE.BufferGeometry;
  curtainRuntimes: SkinnedCurtainRuntime[];
  tailRuntimes: SkinnedTailRuntime[];
  tentacleRuntimes: SkinnedTentacleRuntime[];
  bellRibs: BellRib[];
  subRibs: BellRib[];
  gonadConstraints: ScalableConstraint[];
  pins: {
    top: Particulate.PointConstraint;
    mid: Particulate.PointConstraint;
    bottom: Particulate.PointConstraint;
    tail: Particulate.PointConstraint;
    tentacle: Particulate.PointConstraint;
  };
  pinRestY: {
    top: number;
    mid: number;
    bottom: number;
    tail: number;
    tentacle: number;
  };
  ranges: ParticleRanges;
  parentIndices: Int32Array;
  surgeY: number;
  contractPulse: number;
  lastStrokePeak: boolean;
}

// Pre-allocated scratch vectors (ZERO allocations inside animation loop)
const _tan = new THREE.Vector3();
const _prevTan = new THREE.Vector3();
const _norm = new THREE.Vector3();
const _binorm = new THREE.Vector3();
const _rotAxis = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _vNorm = new THREE.Vector3();
const _vPos = new THREE.Vector3();
const _edgeVec = new THREE.Vector3();
const _surfNorm = new THREE.Vector3();

// ── 1. OUTER BELL SCULPTURAL 3D TOPOLOGY EVALUATOR (8 DISTINCT FORMS) ──

function evalBellPoint(
  variant: BellVariant,
  t: number,
  ang: number,
  R: number,
  H: number,
  lappets: number,
  lappetDepth: number,
): { r: number; y: number } {
  const u = Math.max(0.001, Math.min(1.0, t));
  const lappetZone = Math.pow(Math.max(0, (u - 0.58) / 0.42), 1.4);
  const lobeCos = Math.cos(ang * lappets);

  switch (variant) {
    case 'atollaCrown': {
      // Deep horizontal coronal furrow at u ~ 0.62 + helmet-like flaring lappets
      const dome = Math.pow(Math.sin(u * Math.PI * 0.56), 0.72);
      const furrow = 1.0 - 0.16 * Math.exp(-Math.pow((u - 0.62) / 0.095, 2));
      const flare = 1.0 + 0.15 * Math.pow(Math.max(0, (u - 0.66) / 0.34), 1.3);
      const grooveRidge = 1.0 + 0.055 * Math.cos(ang * lappets) * Math.sin(u * Math.PI);
      const radScallop = 1.0 + lobeCos * lappetDepth * 0.65 * lappetZone;
      const r = Math.max(0.06, dome * furrow * flare * grooveRidge * radScallop) * R;
      const y =
        H * (1.0 - Math.pow(u, 1.3) - 0.055 * Math.exp(-Math.pow((u - 0.62) / 0.09, 2))) -
        Math.max(0, lobeCos) * H * lappetDepth * 0.55 * lappetZone;
      return { r, y };
    }
    case 'crystalSaucer': {
      // Broad convex optical lens saucer
      const lens = Math.pow(Math.sin(u * Math.PI * 0.52), 0.56);
      const edgeTuck = 1.0 - 0.05 * Math.pow(u, 4);
      const radScallop = 1.0 + lobeCos * lappetDepth * 0.35 * lappetZone;
      const r = Math.max(0.08, lens * edgeTuck * radScallop) * R;
      const y =
        H * (1.0 - Math.pow(u, 1.52)) -
        Math.max(0, lobeCos) * H * lappetDepth * 0.28 * lappetZone;
      return { r, y };
    }
    case 'lotusCalyx': {
      // 8 sculpted outward-arching botanical lotus petals with recessed inter-petal flutes!
      const petalN = 8;
      const petalWave = Math.cos(ang * petalN);
      const petalShape = Math.pow(Math.max(0, petalWave * 0.5 + 0.5), 1.35);
      const calyxBase = Math.pow(Math.sin(u * Math.PI * 0.6), 0.72);
      const petalFlare = 1.0 + (0.26 * petalShape - 0.08) * Math.pow(u, 1.15);
      const tipCurl = 1.0 + 0.14 * Math.pow(Math.max(0, (u - 0.72) / 0.28), 1.5) * petalShape;
      const r = Math.max(0.07, calyxBase * petalFlare * tipCurl) * R;
      // Petals arch upward slightly at tips while notches dip gracefully!
      const petalLift = (petalShape * 0.18 - 0.06) * H * Math.pow(u, 1.8) * (0.6 + lappetDepth * 2.5);
      const y = H * (1.0 - Math.pow(u, 1.18)) + petalLift;
      return { r, y };
    }
    case 'starCrown': {
      // 8-pointed superformula star cross-section with crisp sculptural meridian ridges!
      const starN = 8;
      const starAbs = Math.pow(Math.abs(Math.cos((ang * starN) / 2)), 2.2);
      const starRad = 0.84 + 0.34 * starAbs * Math.pow(Math.sin(u * Math.PI * 0.82), 0.85);
      const dome = Math.pow(Math.sin(u * Math.PI * 0.58), 0.7);
      const r = Math.max(0.07, dome * starRad * (1.0 + lobeCos * lappetDepth * 0.35 * lappetZone)) * R;
      const y =
        H * (1.0 - Math.pow(u, 1.24)) -
        (1.0 - starAbs) * H * 0.14 * lappetZone;
      return { r, y };
    }
    case 'orchidMantle': {
      // 4-fold sculptural orchid hood with deeply pleated undulating lower mantle skirt
      const hood4 = 1.0 + 0.16 * Math.cos(ang * 4.0) * Math.sin(u * Math.PI * 0.9);
      const pleats = 1.0 + 0.08 * Math.cos(ang * 12.0 + Math.sin(u * 6.0) * 0.6) * lappetZone;
      const dome = Math.pow(Math.sin(u * Math.PI * 0.66), 0.74);
      const flare = 1.0 + 0.16 * Math.pow(Math.max(0, (u - 0.62) / 0.38), 1.4);
      const r = Math.max(0.07, dome * hood4 * pleats * flare) * R;
      const skirtWave = Math.sin(ang * 4.0) * 0.12 + Math.cos(ang * 12.0) * 0.06;
      const y = H * (1.0 - Math.pow(u, 1.12)) + skirtWave * H * lappetZone * (0.8 + lappetDepth * 2.2);
      return { r, y };
    }
    case 'flutedCathedral': {
      // Elongated ovoid comb-jelly cathedral with 8 crisp raised meridian comb-cilia ridges
      const ovoid = Math.sin(u * Math.PI * 0.78);
      const combRidge = 1.0 + 0.11 * Math.pow(Math.cos(ang * 8.0) * 0.5 + 0.5, 4.0) * Math.sin(u * Math.PI);
      const r = Math.max(0.07, Math.pow(Math.max(0.001, ovoid), 0.76) * 1.02 * combRidge) * R;
      const y = H * (1.0 - Math.pow(u, 1.06)) - Math.max(0, lobeCos) * H * lappetDepth * 0.35 * lappetZone;
      return { r, y };
    }
    case 'ruffledParasol': {
      // Wide low baroque parasol canopy with dramatic undulating double-wave brim!
      const canopy = Math.pow(Math.sin(u * Math.PI * 0.54), 0.6);
      const brimFlare = 1.0 + 0.18 * Math.pow(Math.max(0, (u - 0.55) / 0.45), 1.35);
      const ruffleWave =
        Math.cos(ang * lappets) * 0.65 + Math.sin(ang * lappets * 2.0) * 0.35;
      const radMod = 1.0 + ruffleWave * (0.08 + lappetDepth * 0.75) * lappetZone;
      const r = Math.max(0.08, canopy * brimFlare * radMod) * R;
      const yRuffle = ruffleWave * H * (0.14 + lappetDepth * 0.9) * Math.pow(lappetZone, 1.1);
      const y = H * (1.0 - Math.pow(u, 1.42)) + yRuffle;
      return { r, y };
    }
    case 'nettleDome':
    default: {
      const primary = Math.pow(Math.sin(u * Math.PI * 0.58), 0.74);
      const shoulder = 1.0 + 0.07 * Math.sin(u * Math.PI * 1.15);
      const rimOut = 1.0 + 0.05 * Math.pow(Math.max(0, (u - 0.75) / 0.25), 1.6);
      const fluteMod = 1.0 + Math.cos(ang * lappets) * 0.024 * Math.sin(u * Math.PI);
      const radScallop = 1.0 + lobeCos * lappetDepth * 0.55 * lappetZone;
      const r = Math.max(0.06, primary * shoulder * rimOut * fluteMod * radScallop) * R;
      const y =
        H * (1.0 - Math.pow(u, 1.24)) -
        Math.max(0, lobeCos) * H * lappetDepth * 0.52 * lappetZone;
      return { r, y };
    }
  }
}

// ── 2. INNER BELL & GONAD CORE 3D TOPOLOGY EVALUATORS (6 DISTINCT FORMS) ──

function evalSubumbrellaOffset(
  variant: InnerBellVariant,
  t: number, // 0 at outer bell margin -> 1 at manubrium throat
  ang: number,
  H: number,
  velariumTuck: number,
): { radialFrac: number; vaultY: number } {
  switch (variant) {
    case 'concentricFrill': {
      // Tiered undulating sinusoidal inner diaphragm ripples!
      const frillWave = Math.sin(t * Math.PI * 5.0) * 0.09 * Math.sin(t * Math.PI);
      const radialFrac = Math.max(0.16, (1.0 - t * 0.82) * (1.0 + frillWave));
      const vaultY =
        Math.cos(t * Math.PI * 5.0) * H * 0.08 * Math.sin(t * Math.PI) +
        Math.pow(t, 0.85) * H * 0.44;
      return { radialFrac, vaultY };
    }
    case 'velvetCollar': {
      // Deeply tucked inward-curling tubular velarium shelf
      const tuck = Math.min(0.48, velariumTuck * 1.5);
      const radialFrac = Math.max(0.15, (1.0 - t * 0.84) * (1.0 - tuck * Math.sin(t * Math.PI)));
      const vaultY =
        -Math.sin(Math.min(1, t * 2.2) * Math.PI) * H * 0.14 * (0.6 + velariumTuck) +
        Math.pow(t, 0.9) * H * 0.54;
      return { radialFrac, vaultY };
    }
    case 'emeraldVeils': {
      // Scalloped hanging subumbrella veil apron cascading down below the bell margin before vaulting up!
      const drapeDrop = Math.sin(Math.min(1, t * 2.1) * Math.PI) * (0.24 + 0.09 * Math.cos(ang * 12.0));
      const radialFrac = Math.max(
        0.16,
        (1.0 - t * 0.82) * (1.0 + 0.08 * Math.cos(ang * 12.0) * Math.sin(t * Math.PI)),
      );
      const vaultY = -drapeDrop * H + Math.pow(t, 1.15) * H * 0.46;
      return { radialFrac, vaultY };
    }
    case 'gastricFlower': {
      // Arching 8-fluted inner collar framing the blossom core
      const flute = 1.0 + 0.09 * Math.cos(ang * 8.0) * Math.sin(t * Math.PI);
      const radialFrac = Math.max(0.16, (1.0 - t * 0.82) * flute);
      const vaultY =
        -Math.sin(Math.min(1, t * 2.8) * Math.PI) * H * 0.07 +
        Math.pow(t, 0.78) * H * 0.52 +
        Math.cos(ang * 8.0) * H * 0.045 * Math.sin(t * Math.PI);
      return { radialFrac, vaultY };
    }
    case 'crystallineCore': {
      // High sleek sheer optical dome vault leaving maximum clarity around the 6-ribbed crystal spire
      const radialFrac = Math.max(0.15, (1.0 - t * 0.84) * (1.0 - velariumTuck * 0.14 * Math.sin(t * Math.PI)));
      const vaultY = Math.pow(t, 0.72) * H * 0.62;
      return { radialFrac, vaultY };
    }
    case 'horseshoeClover':
    default: {
      const radialFrac = Math.max(
        0.16,
        (1.0 - t * 0.82) * (1.0 - velariumTuck * 0.25 * Math.sin(t * Math.PI)),
      );
      const vaultY =
        -Math.sin(Math.min(1, t * 3.0) * Math.PI) * H * 0.06 * velariumTuck +
        Math.pow(t, 0.82) * H * 0.48;
      return { radialFrac, vaultY };
    }
  }
}

function evalGonadRadius(
  variant: InnerBellVariant,
  t: number, // 0 top -> 1 bottom
  ang: number,
  gonadR: number,
): number {
  const sinT = Math.sin(t * Math.PI);
  switch (variant) {
    case 'gastricFlower': {
      // Dramatic 8-petal open lotus/rosette gastric blossom!
      const env = Math.sin(Math.pow(t, 0.68) * Math.PI) * 0.92 + 0.14 * (1.0 - t);
      const petals8 = 0.72 + 0.52 * Math.pow(Math.cos(ang * 8.0) * 0.5 + 0.5, 1.6) * sinT;
      return Math.max(0.55, gonadR * 1.15 * env * petals8);
    }
    case 'concentricFrill': {
      // Tiered ringed lantern bell organ
      const tiers = 0.75 + 0.28 * Math.sin(t * Math.PI * 5.0);
      const env = Math.sin(Math.pow(t, 0.72) * Math.PI) * 0.85 + 0.15;
      const ribs = 1.0 + 0.14 * Math.cos(ang * 12.0) * sinT;
      return Math.max(0.55, gonadR * env * tiers * ribs);
    }
    case 'velvetCollar': {
      // Compact spherical glowing lantern hearth with warm vertical pleats
      const sphere = Math.sin(t * Math.PI);
      const pleats = 1.0 + 0.12 * Math.cos(ang * 10.0) * sphere;
      return Math.max(0.5, gonadR * 0.86 * (0.25 + 0.85 * sphere) * pleats);
    }
    case 'emeraldVeils': {
      // Wide 6-lobed pleated chalice
      const env = Math.sin(Math.pow(t, 0.8) * Math.PI) * 0.88 + 0.2 * t;
      const lobes6 = 1.0 + 0.34 * Math.cos(ang * 6.0) * sinT;
      return Math.max(0.55, gonadR * 1.08 * env * lobes6);
    }
    case 'crystallineCore': {
      // Tall sharp 6-ribbed crystal spire lantern
      const spire = Math.pow(Math.sin(t * Math.PI), 0.65) * (1.1 - t * 0.45);
      const crystal6 = 0.72 + 0.46 * Math.pow(Math.abs(Math.cos(ang * 3.0)), 2.0);
      return Math.max(0.45, gonadR * 0.82 * spire * crystal6);
    }
    case 'horseshoeClover':
    default: {
      const env = Math.sin(Math.pow(t, 0.75) * Math.PI) * 0.82 + 0.18 * (1.0 - t);
      const clover4 = 1.0 + 0.38 * Math.cos(ang * 4.0) * sinT;
      const pleatedMicro = 1.0 + 0.09 * Math.sin(ang * 16.0 + t * 5.0);
      return Math.max(0.6, gonadR * env * clover4 * pleatedMicro);
    }
  }
}

function cubicMassRamp(t: number): number {
  return 0.06 + 0.94 * (t * t * t);
}

/**
 * Biologically accurate asymmetric jellyfish swimming wave:
 * ~34% sharp muscular power contraction followed by ~66% smooth elastic bell refill.
 */
export function asymmetricMedusaWave(cyclePhase: number): {
  contraction: number;
  powerRate: number;
} {
  const p = ((cyclePhase % 1) + 1) % 1;
  const split = 0.34;
  if (p < split) {
    const u = p / split;
    const c = 0.5 - 0.5 * Math.cos(u * Math.PI);
    const rate = Math.sin(u * Math.PI);
    return { contraction: c, powerRate: rate };
  }
  const u = (p - split) / (1.0 - split);
  const c = 0.5 + 0.5 * Math.cos(u * Math.PI);
  return { contraction: c, powerRate: 0 };
}

function sampleChainCatmullRom(
  indices: number[],
  sysPos: Float32Array,
  out: Float32Array,
  sampleCount: number,
): void {
  const n = indices.length;
  if (n < 2) return;
  const lastIdx = n - 1;

  for (let s = 0; s < sampleCount; s++) {
    const u = (s / Math.max(1, sampleCount - 1)) * lastIdx;
    const i1 = Math.min(lastIdx - 1, Math.floor(u));
    const i0 = Math.max(0, i1 - 1);
    const i2 = Math.min(lastIdx, i1 + 1);
    const i3 = Math.min(lastIdx, i1 + 2);
    const t = u - i1;
    const t2 = t * t;
    const t3 = t2 * t;

    const p0 = indices[i0] * 3;
    const p1 = indices[i1] * 3;
    const p2 = indices[i2] * 3;
    const p3 = indices[i3] * 3;

    const o = s * 3;
    for (let k = 0; k < 3; k++) {
      const v0 = sysPos[p0 + k];
      const v1 = sysPos[p1 + k];
      const v2 = sysPos[p2 + k];
      const v3 = sysPos[p3 + k];
      out[o + k] =
        0.5 *
        (2 * v1 +
          (-v0 + v2) * t +
          (2 * v0 - 5 * v1 + 4 * v2 - v3) * t2 +
          (-v0 + 3 * v1 - 3 * v2 + v3) * t3);
    }
  }
}

// ── 3. ORAL ARMS SKINNING (6 DISTINCT 3D TOPOLOGIES) ──

function createOralCurtainRuntime(
  chain: OralCurtainChain,
  sysPos: Float32Array,
): SkinnedCurtainRuntime {
  const rows = 56;
  const cols = 11;
  const vertCount = rows * cols;
  const positions = new Float32Array(vertCount * 3);
  const positionsPrev = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  for (let r = 0; r < rows; r++) {
    const v = r / (rows - 1);
    for (let c = 0; c < cols; c++) {
      const u = c / (cols - 1);
      const ui = (r * cols + c) * 2;
      uvs[ui] = u;
      uvs[ui + 1] = v;
    }
  }

  const indices: number[] = [];
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c;
      const b = a + 1;
      const d = (r + 1) * cols + c;
      const e = d + 1;
      indices.push(a, b, e, a, e, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('positionPrev', new THREE.BufferAttribute(positionsPrev, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);

  const rt: SkinnedCurtainRuntime = {
    chain,
    geometry,
    rows,
    cols,
    positions,
    positionsPrev,
    normals,
    midSpline: new Float32Array(rows * 3),
    outSpline: new Float32Array(rows * 3),
  };

  updateOralCurtainRuntime(rt, sysPos, 0, true);
  return rt;
}

function updateOralCurtainRuntime(
  rt: SkinnedCurtainRuntime,
  sysPos: Float32Array,
  time: number,
  initial: boolean,
): void {
  const { chain, rows, cols, positions, positionsPrev, midSpline, outSpline } = rt;
  if (!initial) {
    positionsPrev.set(positions);
  }

  sampleChainCatmullRom(chain.midribIndices, sysPos, midSpline, rows);
  sampleChainCatmullRom(chain.outerIndices, sysPos, outSpline, rows);

  const ruffleAmp = chain.ruffleDepth;
  const phase = chain.phaseOffset;
  const variant = chain.variant;

  for (let r = 0; r < rows; r++) {
    const t = r / (rows - 1);
    const o = r * 3;
    const mx = midSpline[o];
    const my = midSpline[o + 1];
    const mz = midSpline[o + 2];
    const ox = outSpline[o];
    const oy = outSpline[o + 1];
    const oz = outSpline[o + 2];

    if (r === 0) {
      _tan.set(midSpline[3] - mx, midSpline[4] - my, midSpline[5] - mz);
    } else if (r === rows - 1) {
      const pO = (r - 1) * 3;
      _tan.set(mx - midSpline[pO], my - midSpline[pO + 1], mz - midSpline[pO + 2]);
    } else {
      const pO = (r - 1) * 3;
      const nO = (r + 1) * 3;
      _tan.set(
        midSpline[nO] - midSpline[pO],
        midSpline[nO + 1] - midSpline[pO + 1],
        midSpline[nO + 2] - midSpline[pO + 2],
      );
    }
    if (_tan.lengthSq() < 1e-8) _tan.set(0, -1, 0);
    else _tan.normalize();

    _edgeVec.set(ox - mx, oy - my, oz - mz);
    const rawW = _edgeVec.length();
    if (rawW > 1e-4) _edgeVec.divideScalar(rawW);
    else _edgeVec.set(1, 0, 0);

    _surfNorm.crossVectors(_tan, _edgeVec);
    if (_surfNorm.lengthSq() < 1e-8) _surfNorm.set(0, 0, 1);
    else _surfNorm.normalize();

    // Rotate cross-section dynamically for Helical Spirals!
    if (variant === 'helicalSpirals') {
      const helixAng = t * Math.PI * 5.2 - time * 1.15 + phase;
      const cA = Math.cos(helixAng);
      const sA = Math.sin(helixAng);
      const ex = _edgeVec.x;
      const ey = _edgeVec.y;
      const ez = _edgeVec.z;
      const nx = _surfNorm.x;
      const ny = _surfNorm.y;
      const nz = _surfNorm.z;
      _edgeVec.set(ex * cA + nx * sA, ey * cA + ny * sA, ez * cA + nz * sA).normalize();
      _surfNorm.set(-ex * sA + nx * cA, -ey * sA + ny * cA, -ez * sA + nz * cA).normalize();
    }

    const rootEase = Math.min(1, t / 0.14);
    let widthProfile = (0.55 + 0.65 * rootEase) * Math.pow(Math.max(0.05, 1.0 - t * 0.84), 0.78);

    if (variant === 'kelpFronds') {
      // Broad botanical kelp leaf: swells dramatically at t = 0.35 then tapers into spear leaf
      const leaf = Math.sin(Math.pow(t, 0.75) * Math.PI);
      const scallop = 1.0 + 0.24 * Math.sin(t * 24.0 + phase) * leaf;
      widthProfile = (0.38 + 1.38 * leaf) * scallop;
    } else if (variant === 'cauliflowerClusters') {
      // Compact thick multi-lobed rhizostome bouquet clusters
      const cluster = 0.72 + 0.48 * Math.abs(Math.sin(t * 14.0 + phase));
      widthProfile = (0.5 + 0.95 * Math.sin(Math.min(1, t * 1.1) * Math.PI)) * cluster;
    } else if (variant === 'petalCalyx') {
      // Wide cupped tulip-like petals near the bell, sweeping gracefully inward
      const cup = Math.sin(Math.pow(t, 0.62) * Math.PI);
      widthProfile = 0.45 + 1.55 * cup;
    } else if (variant === 'frilledLace') {
      // Extra-wide bridal veil lace ribbons
      widthProfile = (0.68 + 0.95 * rootEase) * Math.pow(Math.max(0.06, 1.0 - t * 0.78), 0.72);
    } else if (variant === 'helicalSpirals') {
      // Sleek corkscrewing double-helix vane
      widthProfile = (0.48 + 0.58 * rootEase) * Math.pow(Math.max(0.08, 1.0 - t * 0.8), 0.82);
    }

    const spanW = Math.max(0.55, rawW * widthProfile);
    const envelope = Math.sin(Math.min(1, t * 1.06) * Math.PI) * (0.35 + 0.65 * rootEase);
    const w1 = Math.sin(t * 28.0 - time * 2.2 + phase);
    const w2 = Math.cos(t * 58.0 - time * 3.1 + phase * 1.9);
    const w3 = Math.sin(t * 116.0 - time * 4.2 + phase * 2.7);

    for (let c = 0; c < cols; c++) {
      const u = c / (cols - 1);
      const s = u * 2.0 - 1.0;
      const absS = Math.abs(s);

      let crossWidth = s * spanW * (1.0 + 0.16 * w1 * absS * ruffleAmp);
      let edgeBuckle =
        Math.pow(absS, 1.75) *
        (w1 * 0.52 + w2 * 0.31 + w3 * 0.17) *
        spanW *
        0.58 *
        ruffleAmp *
        envelope;
      let gutterArch = (1.0 - absS * absS) * spanW * 0.18;
      let vertRipple = Math.pow(absS, 2.0) * w2 * spanW * 0.12 * ruffleAmp * envelope;

      if (variant === 'kelpFronds') {
        // Gentle long-wavelength botanical leaf undulation + strong raised midrib spine
        edgeBuckle = Math.pow(absS, 1.4) * w1 * spanW * 0.32 * ruffleAmp * envelope;
        gutterArch = Math.exp(-absS * absS * 6.0) * spanW * 0.28;
        vertRipple = Math.pow(absS, 1.8) * w1 * spanW * 0.08 * envelope;
      } else if (variant === 'cauliflowerClusters') {
        // Deep sculpted 3D pleated cauliflower bud rosettes across the entire width!
        const budWave = Math.sin(s * Math.PI * 3.5 + t * 22.0) * Math.cos(t * 32.0 + phase);
        crossWidth = s * spanW * (1.0 + 0.28 * budWave);
        edgeBuckle = (budWave * 0.65 + w2 * 0.35) * spanW * 0.68 * ruffleAmp * envelope;
        gutterArch = (1.0 - absS) * spanW * 0.35;
      } else if (variant === 'petalCalyx') {
        // Deep smooth concave botanical petal cup
        edgeBuckle = Math.pow(absS, 2.2) * w1 * spanW * 0.2 * ruffleAmp * envelope;
        gutterArch = (1.0 - absS * absS) * spanW * 0.52 * envelope;
        vertRipple = 0;
      } else if (variant === 'frilledLace') {
        // Intense high-frequency Victorian lace buckling
        edgeBuckle =
          Math.pow(absS, 1.55) *
          (w1 * 0.38 + w2 * 0.42 + w3 * 0.34) *
          spanW *
          0.78 *
          ruffleAmp *
          envelope;
        vertRipple = Math.pow(absS, 1.7) * (w2 + w3 * 0.6) * spanW * 0.18 * ruffleAmp * envelope;
      } else if (variant === 'helicalSpirals') {
        // Sculptural ribbon corkscrew flare
        edgeBuckle = Math.pow(absS, 1.8) * w2 * spanW * 0.28 * ruffleAmp * envelope;
        gutterArch = (1.0 - absS * absS) * spanW * 0.22;
      }

      const vIdx = (r * cols + c) * 3;
      positions[vIdx] =
        mx +
        _edgeVec.x * crossWidth +
        _surfNorm.x * (edgeBuckle + gutterArch) +
        _tan.x * vertRipple;
      positions[vIdx + 1] =
        my +
        _edgeVec.y * crossWidth +
        _surfNorm.y * (edgeBuckle + gutterArch) +
        _tan.y * vertRipple;
      positions[vIdx + 2] =
        mz +
        _edgeVec.z * crossWidth +
        _surfNorm.z * (edgeBuckle + gutterArch) +
        _tan.z * vertRipple;
    }
  }

  if (initial) {
    positionsPrev.set(positions);
  }

  rt.geometry.computeVertexNormals();
  (rt.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  (rt.geometry.getAttribute('positionPrev') as THREE.BufferAttribute).needsUpdate = true;
}

// ── 4. CENTRAL TAIL SKINNING (5 DISTINCT 3D AXIAL TOPOLOGIES) ──

function createTailRuntime(
  chain: TailStrandChain,
  sysPos: Float32Array,
): SkinnedTailRuntime {
  const mode: 'ribbon' | 'tube' =
    chain.variant === 'spiralFilament' || chain.variant === 'lanternChain' ? 'tube' : 'ribbon';
  const rows = mode === 'tube' ? 62 : 58;
  const cols = mode === 'tube' ? 8 : 9;
  const stride = mode === 'tube' ? cols + 1 : cols;
  const vertCount = rows * stride;

  const positions = new Float32Array(vertCount * 3);
  const positionsPrev = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  for (let r = 0; r < rows; r++) {
    const v = r / (rows - 1);
    for (let c = 0; c < stride; c++) {
      const u = c / Math.max(1, stride - 1);
      const ui = (r * stride + c) * 2;
      uvs[ui] = u;
      uvs[ui + 1] = v;
    }
  }

  const indices: number[] = [];
  const segCount = mode === 'tube' ? cols : cols - 1;
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < segCount; c++) {
      const a = r * stride + c;
      const b = a + 1;
      const d = (r + 1) * stride + c;
      const e = d + 1;
      indices.push(a, b, e, a, e, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('positionPrev', new THREE.BufferAttribute(positionsPrev, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);

  const rt: SkinnedTailRuntime = {
    chain,
    mode,
    geometry,
    rows,
    cols,
    positions,
    positionsPrev,
    normals,
    splinePts: new Float32Array(rows * 3),
  };

  updateTailRuntime(rt, sysPos, 0, true);
  return rt;
}

function updateTailRuntime(
  rt: SkinnedTailRuntime,
  sysPos: Float32Array,
  time: number,
  initial: boolean,
): void {
  const { chain, mode, rows, cols, positions, positionsPrev, normals, splinePts } = rt;
  if (!initial) {
    positionsPrev.set(positions);
  }

  sampleChainCatmullRom(chain.nodeIndices, sysPos, splinePts, rows);
  const scale = chain.tailScale;
  const phase = chain.strandIndex * 2.094;

  for (let i = 0; i < rows; i++) {
    const t = i / (rows - 1);
    const o = i * 3;
    let cx = splinePts[o];
    let cy = splinePts[o + 1];
    let cz = splinePts[o + 2];

    if (i === 0) {
      _tan.set(splinePts[3] - cx, splinePts[4] - cy, splinePts[5] - cz);
    } else if (i === rows - 1) {
      const pO = (i - 1) * 3;
      _tan.set(cx - splinePts[pO], cy - splinePts[pO + 1], cz - splinePts[pO + 2]);
    } else {
      const pO = (i - 1) * 3;
      const nO = (i + 1) * 3;
      _tan.set(
        splinePts[nO] - splinePts[pO],
        splinePts[nO + 1] - splinePts[pO + 1],
        splinePts[nO + 2] - splinePts[pO + 2],
      );
    }
    if (_tan.lengthSq() < 1e-8) _tan.set(0, -1, 0);
    else _tan.normalize();

    if (i === 0) {
      _norm.set(Math.cos(phase), 0, Math.sin(phase));
      _norm.addScaledVector(_tan, -_norm.dot(_tan));
      if (_norm.lengthSq() < 1e-6) {
        _norm.set(1, 0, 0);
        _norm.addScaledVector(_tan, -_norm.dot(_tan));
      }
      _norm.normalize();
      _binorm.crossVectors(_tan, _norm).normalize();
      _prevTan.copy(_tan);
    } else {
      _rotAxis.crossVectors(_prevTan, _tan);
      const axisLen = _rotAxis.length();
      if (axisLen > 1e-6) {
        _rotAxis.divideScalar(axisLen);
        const angle = Math.acos(Math.max(-1, Math.min(1, _prevTan.dot(_tan))));
        _quat.setFromAxisAngle(_rotAxis, angle);
        _norm.applyQuaternion(_quat).normalize();
      }
      _binorm.crossVectors(_tan, _norm).normalize();
      _prevTan.copy(_tan);
    }

    if (mode === 'tube') {
      // Helical centerline offset for Whip Helix tail!
      if (chain.variant === 'spiralFilament') {
        const spiralEnv = Math.sin(Math.min(1, t * 1.05) * Math.PI) * Math.pow(t, 0.55);
        const coilR = (2.8 + 2.2 * t) * scale * spiralEnv;
        const coilAng = t * Math.PI * 9.5 - time * 2.4;
        cx += (_norm.x * Math.cos(coilAng) + _binorm.x * Math.sin(coilAng)) * coilR;
        cy += (_norm.y * Math.cos(coilAng) + _binorm.y * Math.sin(coilAng)) * coilR;
        cz += (_norm.z * Math.cos(coilAng) + _binorm.z * Math.sin(coilAng)) * coilR;
      }

      let r = 0.5 * scale;
      if (chain.variant === 'lanternChain') {
        // Sculpted photophore lantern bladders strung along a delicate glowing filament!
        const cord = (0.24 * (1.0 - t * 0.55) + 0.08) * scale;
        const lanternWave = Math.pow(Math.max(0, Math.sin(t * Math.PI * 12.0)), 6.0);
        const lanternEnv = Math.min(1, t / 0.08) * (1.0 - t * 0.35);
        const lanternBulb = lanternWave * 1.85 * scale * lanternEnv;
        r = cord + lanternBulb;
      } else {
        // Whip Helix: sculpted basal root tapering smoothly into glowing coil
        const rootSwell = Math.exp(-Math.pow((t - 0.03) / 0.045, 2)) * 0.65 * scale;
        r = (0.58 * Math.pow(Math.max(0.08, 1.0 - t * 0.85), 0.72) + 0.1) * scale + rootSwell;
      }

      const stride = cols + 1;
      for (let j = 0; j <= cols; j++) {
        const ang = (j / cols) * Math.PI * 2;
        const cosA = Math.cos(ang);
        const sinA = Math.sin(ang);
        _vNorm.set(0, 0, 0).addScaledVector(_norm, cosA).addScaledVector(_binorm, sinA).normalize();
        _vPos.set(cx, cy, cz).addScaledVector(_vNorm, r);
        const vIdx = (i * stride + j) * 3;
        positions[vIdx] = _vPos.x;
        positions[vIdx + 1] = _vPos.y;
        positions[vIdx + 2] = _vPos.z;
        normals[vIdx] = _vNorm.x;
        normals[vIdx + 1] = _vNorm.y;
        normals[vIdx + 2] = _vNorm.z;
      }
    } else {
      // Ribbon tail modes: Comet Veil, Siphonophore Plume, or Tri-Ribbon Train
      const twistAng =
        chain.variant === 'siphonPlume'
          ? t * Math.PI * 1.8 - time * 0.6
          : t * Math.PI * 2.4 - time * 0.85 + phase;
      const cA = Math.cos(twistAng);
      const sA = Math.sin(twistAng);
      _edgeVec.set(
        _norm.x * cA + _binorm.x * sA,
        _norm.y * cA + _binorm.y * sA,
        _norm.z * cA + _binorm.z * sA,
      );
      _surfNorm.set(
        -_norm.x * sA + _binorm.x * cA,
        -_norm.y * sA + _binorm.y * cA,
        -_norm.z * sA + _binorm.z * cA,
      );

      const rootEase = Math.min(1, t / 0.12);
      const tipTaper = Math.pow(Math.max(0.04, 1.0 - t * 0.88), 0.75);
      let halfW = 3.2 * scale * (0.4 + 0.85 * rootEase) * tipTaper;

      if (chain.variant === 'siphonPlume') {
        // Feathered bilateral siphonophore bracts fanning rhythmically along central spine!
        const feather = 0.28 + 0.92 * Math.pow(Math.abs(Math.sin(t * Math.PI * 16.0)), 1.5);
        halfW = 4.6 * scale * Math.sin(Math.pow(t, 0.7) * Math.PI) * feather + 0.45 * scale;
      } else if (chain.variant === 'ribbonTassels') {
        // Sleek braided streamer ribbons
        halfW = 1.95 * scale * (0.45 + 0.7 * rootEase) * tipTaper;
      } else {
        // Comet Veil: sweeping broad translucent axial comet tail with gentle twin fin flare
        halfW = 3.8 * scale * (0.42 + 0.92 * Math.sin(Math.pow(t, 0.72) * Math.PI)) * (0.35 + 0.65 * tipTaper);
      }

      const waveA = Math.sin(t * 22.0 - time * 2.4 + phase);
      const waveB = Math.cos(t * 48.0 - time * 3.2 + phase * 1.4);

      for (let c = 0; c < cols; c++) {
        const s = (c / (cols - 1)) * 2.0 - 1.0;
        const absS = Math.abs(s);
        const cross = s * halfW;
        const buckle =
          chain.variant === 'siphonPlume'
            ? Math.pow(absS, 1.3) * Math.sin(t * Math.PI * 16.0) * halfW * 0.36
            : Math.pow(absS, 1.6) * (waveA * 0.6 + waveB * 0.4) * halfW * 0.45;
        const spineRidge = Math.exp(-absS * absS * 7.0) * halfW * 0.22;

        const vIdx = (i * cols + c) * 3;
        positions[vIdx] = cx + _edgeVec.x * cross + _surfNorm.x * (buckle + spineRidge);
        positions[vIdx + 1] = cy + _edgeVec.y * cross + _surfNorm.y * (buckle + spineRidge);
        positions[vIdx + 2] = cz + _edgeVec.z * cross + _surfNorm.z * (buckle + spineRidge);
      }
    }
  }

  if (initial) {
    positionsPrev.set(positions);
  }

  if (mode === 'ribbon') {
    rt.geometry.computeVertexNormals();
  } else {
    (rt.geometry.getAttribute('normal') as THREE.BufferAttribute).needsUpdate = true;
  }
  (rt.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  (rt.geometry.getAttribute('positionPrev') as THREE.BufferAttribute).needsUpdate = true;
}

// ── 5. MARGINAL TENTACLE SKINNING (6 DISTINCT 3D TOPOLOGIES) ──

function createTentacleRuntime(
  chain: TentacleStrandChain,
  sysPos: Float32Array,
): SkinnedTentacleRuntime {
  const rings = chain.variant === 'crystalTendrils' || chain.variant === 'articulatedSpines' ? 52 : 44;
  const radialSegs = 7;
  const vertCount = rings * (radialSegs + 1);
  const positions = new Float32Array(vertCount * 3);
  const positionsPrev = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  for (let i = 0; i < rings; i++) {
    const v = i / (rings - 1);
    for (let j = 0; j <= radialSegs; j++) {
      const u = j / radialSegs;
      const ui = (i * (radialSegs + 1) + j) * 2;
      uvs[ui] = u;
      uvs[ui + 1] = v;
    }
  }

  const indices: number[] = [];
  for (let i = 0; i < rings - 1; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * (radialSegs + 1) + j;
      const b = a + 1;
      const d = (i + 1) * (radialSegs + 1) + j;
      const e = d + 1;
      indices.push(a, b, e, a, e, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('positionPrev', new THREE.BufferAttribute(positionsPrev, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);

  const rt: SkinnedTentacleRuntime = {
    chain,
    geometry,
    rings,
    radialSegs,
    positions,
    positionsPrev,
    normals,
    splinePts: new Float32Array(rings * 3),
  };

  updateTentacleRuntime(rt, sysPos, 0, true);
  return rt;
}

function updateTentacleRuntime(
  rt: SkinnedTentacleRuntime,
  sysPos: Float32Array,
  time: number,
  initial: boolean,
): void {
  const { chain, rings, radialSegs, positions, positionsPrev, normals, splinePts } = rt;
  if (!initial) {
    positionsPrev.set(positions);
  }

  sampleChainCatmullRom(chain.nodeIndices, sysPos, splinePts, rings);
  const variant = chain.variant;

  for (let i = 0; i < rings; i++) {
    const o = i * 3;
    let cx = splinePts[o];
    let cy = splinePts[o + 1];
    let cz = splinePts[o + 2];

    if (i === 0) {
      _tan.set(splinePts[3] - cx, splinePts[4] - cy, splinePts[5] - cz);
    } else if (i === rings - 1) {
      const pO = (i - 1) * 3;
      _tan.set(cx - splinePts[pO], cy - splinePts[pO + 1], cz - splinePts[pO + 2]);
    } else {
      const pO = (i - 1) * 3;
      const nO = (i + 1) * 3;
      _tan.set(
        splinePts[nO] - splinePts[pO],
        splinePts[nO + 1] - splinePts[pO + 1],
        splinePts[nO + 2] - splinePts[pO + 2],
      );
    }
    if (_tan.lengthSq() < 1e-8) _tan.set(0, -1, 0);
    else _tan.normalize();

    if (i === 0) {
      const rLen = Math.hypot(cx, cz);
      if (rLen > 1e-4) {
        _norm.set(cx / rLen, 0, cz / rLen);
        _norm.addScaledVector(_tan, -_norm.dot(_tan));
      } else {
        _norm.set(1, 0, 0);
      }
      if (_norm.lengthSq() < 1e-6) {
        _norm.set(Math.abs(_tan.x) < 0.9 ? 1 : 0, 0, Math.abs(_tan.x) < 0.9 ? 0 : 1);
        _norm.addScaledVector(_tan, -_norm.dot(_tan));
      }
      _norm.normalize();
      _binorm.crossVectors(_tan, _norm).normalize();
      _prevTan.copy(_tan);
    } else {
      _rotAxis.crossVectors(_prevTan, _tan);
      const axisLen = _rotAxis.length();
      if (axisLen > 1e-6) {
        _rotAxis.divideScalar(axisLen);
        const angle = Math.acos(Math.max(-1, Math.min(1, _prevTan.dot(_tan))));
        _quat.setFromAxisAngle(_rotAxis, angle);
        _norm.applyQuaternion(_quat).normalize();
      }
      _binorm.crossVectors(_tan, _norm).normalize();
      _prevTan.copy(_tan);
    }

    const t = i / (rings - 1);

    // Crystal Tendrils: graceful corkscrewing helical tip curls over lower 55%!
    if (variant === 'crystalTendrils' && t > 0.35) {
      const curlT = (t - 0.35) / 0.65;
      const curlR = (0.35 + 1.15 * curlT) * Math.sin(curlT * Math.PI * 0.85);
      const curlAng = curlT * Math.PI * 8.0 + chain.strandIndex * 1.1 - time * 1.6;
      cx += (_norm.x * Math.cos(curlAng) + _binorm.x * Math.sin(curlAng)) * curlR;
      cy += (_norm.y * Math.cos(curlAng) + _binorm.y * Math.sin(curlAng)) * curlR;
      cz += (_norm.z * Math.cos(curlAng) + _binorm.z * Math.sin(curlAng)) * curlR;
    }

    let rX = 0.25;
    let rY = 0.25;
    let twistAng = 0;

    if (variant === 'bulbAnchors') {
      // Heavy tear-drop basal pedalia bulbs + muscular tapered stalks + glowing terminal lure bulbs!
      const bigPedalia =
        Math.exp(-Math.pow((t - 0.04) / 0.045, 2)) * chain.baseRadius * 3.1 * chain.pedaliaSize;
      const tipLure =
        Math.exp(-Math.pow((t - 0.94) / 0.045, 2)) * chain.baseRadius * 2.15 * (0.6 + 0.5 * chain.nematocystBeads);
      const stalk = chain.baseRadius * (1.15 - Math.pow(t, 0.5) * 0.72) + chain.tipRadius;
      rX = rY = Math.max(0.05, stalk + bigPedalia + tipLure);
    } else if (variant === 'crystalTendrils') {
      // Hair-fine gossamer filaments with subtle glassy root collar
      const pedalia = Math.exp(-Math.pow((t - 0.02) / 0.028, 2)) * chain.baseRadius * 1.1 * chain.pedaliaSize;
      const fine = chain.baseRadius * 0.58 * (1.0 - Math.pow(t, 0.5) * 0.76) + 0.032;
      rX = rY = Math.max(0.03, fine + pedalia);
    } else if (variant === 'ribbonWhiskers') {
      // Flattened sinusoidal twisting silk ribbon-band tentacles!
      const ribbonBase = chain.baseRadius * (1.25 - t * 0.75) + chain.tipRadius;
      rX = Math.max(0.08, ribbonBase * 3.1);
      rY = Math.max(0.03, ribbonBase * 0.42);
      twistAng = t * Math.PI * 5.0 - time * 1.4 + chain.strandIndex * 0.9;
    } else if (variant === 'curtainVeil') {
      // Dense sheer ribbon fringe forming a continuous shimmering marginal skirt
      const skirtBase = chain.baseRadius * (1.05 - t * 0.7) + 0.04;
      rX = Math.max(0.07, skirtBase * 2.35);
      rY = Math.max(0.03, skirtBase * 0.36);
      twistAng = Math.sin(t * 9.0 + chain.strandIndex * 0.5 - time * 1.1) * 0.6;
    } else if (variant === 'articulatedSpines') {
      // Segmented bamboo-like rhythmic photophore nodal collars!
      const stalk = chain.baseRadius * (1.0 - t * 0.64) + 0.055;
      const pedalia = Math.exp(-Math.pow((t - 0.025) / 0.035, 2)) * chain.baseRadius * 1.8 * chain.pedaliaSize;
      const nodeRing =
        Math.pow(Math.max(0, Math.sin(t * Math.PI * 18.0)), 10.0) *
        chain.baseRadius *
        1.15 *
        (0.5 + 0.75 * chain.nematocystBeads) *
        (1.0 - t * 0.35);
      rX = rY = Math.max(0.04, stalk + pedalia + nodeRing);
    } else {
      // Classic beadedFilaments: pedalia bulb + exponential taper + periodic nematocyst pearl beads
      const pedaliaEnvelope =
        Math.exp(-Math.pow((t - 0.025) / 0.034, 2)) * chain.baseRadius * 1.75 * chain.pedaliaSize;
      const baseTaper = chain.baseRadius * (1.0 - Math.pow(t, 0.55) * 0.78) + chain.tipRadius;
      const beadZone = Math.min(1, Math.max(0, (t - 0.1) / 0.12)) * (1.0 - t * 0.5);
      const beadWave = Math.pow(Math.max(0, Math.sin(t * 78.0 + chain.strandIndex * 1.7)), 6);
      const beadBump = beadWave * chain.baseRadius * 0.48 * chain.nematocystBeads * beadZone;
      rX = rY = Math.max(0.035, baseTaper + pedaliaEnvelope + beadBump);
    }

    const cosTw = Math.cos(twistAng);
    const sinTw = Math.sin(twistAng);

    for (let j = 0; j <= radialSegs; j++) {
      const ang = (j / radialSegs) * Math.PI * 2;
      const lx = Math.cos(ang) * rX;
      const ly = Math.sin(ang) * rY;
      const rx = lx * cosTw - ly * sinTw;
      const ry = lx * sinTw + ly * cosTw;

      _vPos
        .set(cx, cy, cz)
        .addScaledVector(_norm, rx)
        .addScaledVector(_binorm, ry);

      // Analytical elliptical normal
      const nxL = Math.cos(ang) / Math.max(0.01, rX);
      const nyL = Math.sin(ang) / Math.max(0.01, rY);
      const nrx = nxL * cosTw - nyL * sinTw;
      const nry = nxL * sinTw + nyL * cosTw;
      _vNorm.set(0, 0, 0).addScaledVector(_norm, nrx).addScaledVector(_binorm, nry).normalize();

      const vIdx = (i * (radialSegs + 1) + j) * 3;
      positions[vIdx] = _vPos.x;
      positions[vIdx + 1] = _vPos.y;
      positions[vIdx + 2] = _vPos.z;
      normals[vIdx] = _vNorm.x;
      normals[vIdx + 1] = _vNorm.y;
      normals[vIdx + 2] = _vNorm.z;
    }
  }

  if (initial) {
    positionsPrev.set(positions);
  }

  (rt.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  (rt.geometry.getAttribute('positionPrev') as THREE.BufferAttribute).needsUpdate = true;
  (rt.geometry.getAttribute('normal') as THREE.BufferAttribute).needsUpdate = true;
}

/**
 * Build one unified, fully modular Particulate.js hydrostatic organism:
 * Spine -> Modular Outer Bell -> Continuous Modular Inner Bell & Gonad Core ->
 * Modular Oral Arms -> Modular Central Tail -> Modular Marginal Tentacles.
 */
export function buildHydrostaticRig(anatomy: AnatomyConfig): HydrostaticRigData {
  const verts: number[] = [];
  const uvs: number[] = [];
  const weights: number[] = [];
  const queuedConstraints: Particulate.Constraint[] = [];
  const xrayLinks: number[] = [];

  const bellFaces: number[] = [];
  const subumbrellaFaces: number[] = [];
  const gonadFaces: number[] = [];

  const segments = 48;
  const bellRibCount = 22;
  const subRibCount = 11;

  const yOffset = 18;
  const H = anatomy.bellHeight;
  const R = anatomy.bellRadius;

  const pushVert = (x: number, y: number, z: number, u: number, v: number, w: number): number => {
    const idx = verts.length / 3;
    verts.push(x, y, z);
    uvs.push(u, v);
    weights.push(w);
    return idx;
  };

  // ── 1. FLOATING ELASTIC CORE SPINE ──
  const posTop = yOffset + H * 1.15;
  const posMid = yOffset + H * 0.25;
  const posBottom = yOffset - H * 0.55;
  const posTail = yOffset - Math.max(anatomy.oralArmLength, anatomy.tailLength) * 1.15;
  const posTentacle = yOffset - anatomy.tentacleLength * 1.2;

  const pinTop = pushVert(0, posTop, 0, 0.5, 0, 0);
  const pinMid = pushVert(0, posMid, 0, 0.5, 0.5, 0);
  const pinBottom = pushVert(0, posBottom, 0, 0.5, 1, 0);
  const pinTail = pushVert(0, posTail, 0, 0.5, 1, 0);
  const pinTentacle = pushVert(0, posTentacle, 0, 0.5, 1, 0);

  const indexTop = pushVert(0, yOffset + H, 0, 0.5, 0, 0.85);
  const indexMid = pushVert(0, yOffset + H * 0.38, 0, 0.5, 0.5, 0.85);
  const indexBottom = pushVert(0, yOffset - H * 0.12, 0, 0.5, 1, 0.85);

  queuedConstraints.push(
    Particulate.DistanceConstraint.create([H * 0.05, H * 0.42], [pinTop, indexTop]),
    Particulate.DistanceConstraint.create([H * 0.48, H * 0.78], [indexTop, indexMid]),
    Particulate.DistanceConstraint.create([H * 0.35, H * 0.68], [indexMid, indexBottom]),
    Particulate.DistanceConstraint.create([H * 0.08, H * 0.55], [pinBottom, indexBottom]),
    Particulate.AxisConstraint.create(pinTop, pinBottom, [indexTop, indexMid, indexBottom]),
  );

  // ── 2. MODULAR OUTER EXUMBRELLA BELL (8 DISTINCT 3D TOPOLOGIES) ──
  const bellRibs: BellRib[] = [];
  const stepAng = (Math.PI * 2) / segments;
  const lappets = Math.max(4, Math.round(anatomy.lappetCount));

  for (let r = 0; r < bellRibCount; r++) {
    const t = (r + 1) / bellRibCount;
    const start = verts.length / 3;
    const vertWeight = 0.68 - 0.22 * t;
    let avgR = 0;

    for (let s = 0; s < segments; s++) {
      const ang = s * stepAng;
      const pt = evalBellPoint(
        anatomy.bellVariant,
        t,
        ang,
        R,
        H,
        lappets,
        anatomy.lappetDepth,
      );
      avgR += pt.r;
      pushVert(Math.cos(ang) * pt.r, yOffset + pt.y, Math.sin(ang) * pt.r, s / segments, t, vertWeight);
    }
    avgR /= segments;

    const compMin = 0.92 - 0.2 * t;
    const compMax = 1.04 + 0.04 * t;
    const outerLoop: ScalableConstraint[] = [];
    for (let s = 0; s < segments; s++) {
      const a = start + s;
      const b = start + ((s + 1) % segments);
      const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
      const c = Particulate.DistanceConstraint.create([d * compMin, d * compMax], [a, b]);
      outerLoop.push({ constraint: c, restMin: d * compMin, restMax: d * compMax });
      queuedConstraints.push(c);
      if (r % 3 === 0) xrayLinks.push(a, b);
    }

    const innerChords: ScalableConstraint[] = [];
    const chordStep = Math.floor(segments / 3);
    for (let s = 0; s < segments; s += 2) {
      const a = start + s;
      const b = start + ((s + chordStep) % segments);
      const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
      const c = Particulate.DistanceConstraint.create([d * 0.78, d * 1.03], [a, b]);
      innerChords.push({ constraint: c, restMin: d * 0.78, restMax: d * 1.03 });
      queuedConstraints.push(c);
    }

    const spineSpokes: ScalableConstraint[] = [];
    if (r === 0 || r === 1) {
      for (let s = 0; s < segments; s += 2) {
        const vIdx = start + s;
        const d = Math.max(0.1, Particulate.Vec3.distance(verts, indexTop, vIdx));
        const c = Particulate.DistanceConstraint.create([d * 0.84, d * 1.08], [indexTop, vIdx]);
        spineSpokes.push({ constraint: c, restMin: d * 0.84, restMax: d * 1.08 });
        queuedConstraints.push(c);
        if (r === 0) xrayLinks.push(indexTop, vIdx);
      }
    }

    if (r === 0) {
      for (let s = 0; s < segments; s++) {
        const next = (s + 1) % segments;
        bellFaces.push(indexTop, start + next, start + s);
      }
    } else {
      const prevStart = bellRibs[r - 1].start;
      for (let s = 0; s < segments; s++) {
        const a = prevStart + s;
        const b = start + s;
        const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
        queuedConstraints.push(Particulate.DistanceConstraint.create([d * 0.72, d * 1.04], [a, b]));
        if (s % 4 === 0) xrayLinks.push(a, b);

        if (r < bellRibCount * 0.65 && s % 2 === 0) {
          const diagB = start + ((s + (r % 2 === 0 ? 1 : segments - 1)) % segments);
          const dDiag = Math.max(0.05, Particulate.Vec3.distance(verts, a, diagB));
          queuedConstraints.push(Particulate.DistanceConstraint.create([dDiag * 0.82, dDiag * 1.08], [a, diagB]));
        }

        const nextS = (s + 1) % segments;
        const a2 = prevStart + nextS;
        const b2 = start + nextS;
        bellFaces.push(a, a2, b2, a, b2, b);
      }
    }

    bellRibs.push({ start, yFrac: t, baseRadius: avgR, outerLoop, innerChords, spineSpokes });
  }

  // ── 3. CONTINUOUS MODULAR INNER BELL / SUBUMBRELLA COLLAR (6 DISTINCT TOPOLOGIES) ──
  const subRibs: BellRib[] = [];
  const marginRib = bellRibs[bellRibCount - 1];

  for (let tr = 0; tr < subRibCount; tr++) {
    const t = (tr + 1) / subRibCount;
    const start = verts.length / 3;
    let avgR = 0;

    for (let s = 0; s < segments; s++) {
      const ang = s * stepAng;
      const mIdx = marginRib.start + s;
      const mx = verts[mIdx * 3];
      const my = verts[mIdx * 3 + 1];
      const mz = verts[mIdx * 3 + 2];

      const { radialFrac, vaultY } = evalSubumbrellaOffset(
        anatomy.innerBellVariant,
        t,
        ang,
        H,
        anatomy.velariumTuck,
      );

      const px = mx * radialFrac;
      const pz = mz * radialFrac;
      const py = my + vaultY;
      avgR += Math.hypot(px, pz);
      pushVert(px, py, pz, s / segments, t, 0.45 + 0.12 * t);
    }
    avgR /= segments;

    const outerLoop: ScalableConstraint[] = [];
    for (let s = 0; s < segments; s++) {
      const a = start + s;
      const b = start + ((s + 1) % segments);
      const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
      const c = Particulate.DistanceConstraint.create([d * 0.74, d * 1.12], [a, b]);
      outerLoop.push({ constraint: c, restMin: d * 0.74, restMax: d * 1.12 });
      queuedConstraints.push(c);
    }

    const innerChords: ScalableConstraint[] = [];
    const chordStep = Math.floor(segments / 3);
    for (let s = 0; s < segments; s += 3) {
      const a = start + s;
      const b = start + ((s + chordStep) % segments);
      const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
      const c = Particulate.DistanceConstraint.create([d * 0.78, d * 1.06], [a, b]);
      innerChords.push({ constraint: c, restMin: d * 0.78, restMax: d * 1.06 });
      queuedConstraints.push(c);
    }

    const spineSpokes: ScalableConstraint[] = [];
    if (tr === subRibCount - 1) {
      for (let s = 0; s < segments; s += 2) {
        const vIdx = start + s;
        const d = Math.max(0.1, Particulate.Vec3.distance(verts, indexMid, vIdx));
        const c = Particulate.DistanceConstraint.create([d * 0.78, d * 1.12], [indexMid, vIdx]);
        spineSpokes.push({ constraint: c, restMin: d * 0.78, restMax: d * 1.12 });
        queuedConstraints.push(c);
      }
    }

    const prevStart = tr === 0 ? marginRib.start : subRibs[tr - 1].start;
    for (let s = 0; s < segments; s++) {
      const a = prevStart + s;
      const b = start + s;
      const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
      queuedConstraints.push(Particulate.DistanceConstraint.create([d * 0.75, d * 1.08], [a, b]));

      const nextS = (s + 1) % segments;
      const a2 = prevStart + nextS;
      const b2 = start + nextS;
      subumbrellaFaces.push(a, b2, a2, a, b, b2);
    }

    subRibs.push({ start, yFrac: 1.0 - t, baseRadius: avgR, outerLoop, innerChords, spineSpokes });
  }

  const bellEnd = marginRib.start + segments;
  const subumbrellaEnd = verts.length / 3;

  // ── 4. MODULAR INTERNAL GONAD / GASTRIC ORGAN CORE ──
  const gonadConstraints: ScalableConstraint[] = [];
  const gonadRings = 13;
  const gonadSegs = 36;
  const gonadH =
    H *
    (anatomy.innerBellVariant === 'crystallineCore' ? 0.68 : 0.52) *
    (0.75 + 0.35 * anatomy.gonadFullness);
  const gonadR = R * 0.42 * (0.75 + 0.35 * anatomy.gonadFullness);
  const gonadTopY = yOffset + H * 0.76;
  const gonadRingStarts: number[] = [];

  for (let gr = 0; gr < gonadRings; gr++) {
    const t = gr / (gonadRings - 1);
    const py = gonadTopY - t * gonadH;
    const start = verts.length / 3;
    gonadRingStarts.push(start);

    for (let gs = 0; gs < gonadSegs; gs++) {
      const ang = (gs / gonadSegs) * Math.PI * 2;
      const rad = evalGonadRadius(anatomy.innerBellVariant, t, ang, gonadR);
      pushVert(Math.cos(ang) * rad, py, Math.sin(ang) * rad, gs / gonadSegs, t, 0.42);
    }

    for (let gs = 0; gs < gonadSegs; gs++) {
      const a = start + gs;
      const b = start + ((gs + 1) % gonadSegs);
      const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
      const c = Particulate.DistanceConstraint.create([d * 0.84, d * 1.12], [a, b]);
      gonadConstraints.push({ constraint: c, restMin: d * 0.84, restMax: d * 1.12 });
      queuedConstraints.push(c);

      if (gs % 3 === 0) {
        const anchorSpine = t < 0.45 ? indexTop : indexMid;
        const ds = Math.max(0.1, Particulate.Vec3.distance(verts, anchorSpine, a));
        const cs = Particulate.DistanceConstraint.create([ds * 0.85, ds * 1.12], [anchorSpine, a]);
        gonadConstraints.push({ constraint: cs, restMin: ds * 0.85, restMax: ds * 1.12 });
        queuedConstraints.push(cs);
      }
    }

    if (gr > 0) {
      const prevStart = gonadRingStarts[gr - 1];
      for (let gs = 0; gs < gonadSegs; gs++) {
        const a = prevStart + gs;
        const b = start + gs;
        const d = Math.max(0.05, Particulate.Vec3.distance(verts, a, b));
        queuedConstraints.push(Particulate.DistanceConstraint.create([d * 0.84, d * 1.12], [a, b]));
        const nextGs = (gs + 1) % gonadSegs;
        gonadFaces.push(a, prevStart + nextGs, start + nextGs, a, start + nextGs, b);
      }
    }
  }

  const gonadEnd = verts.length / 3;

  // ── 5. MODULAR ORAL ARMS (ANCHORED DIRECTLY TO MANUBRIUM THROAT) ──
  const oralStart = verts.length / 3;
  const oralChains: OralCurtainChain[] = [];
  const manubriumRib = subRibs[subRibCount - 1];

  if (anatomy.oralArmsVariant !== 'none') {
    const armCount = Math.max(2, Math.min(8, Math.round(anatomy.oralArmCount)));
    const armNodes = 22;
    const lenMul =
      anatomy.oralArmsVariant === 'cauliflowerClusters'
        ? 0.68
        : anatomy.oralArmsVariant === 'petalCalyx'
          ? 0.78
          : 1.0;
    const armLen = anatomy.oralArmLength * lenMul;

    for (let a = 0; a < armCount; a++) {
      const segIdx = Math.floor((a / armCount) * segments) % segments;
      const adjSegIdx = (segIdx + 2) % segments;
      const rootMid = manubriumRib.start + segIdx;
      const rootOut = manubriumRib.start + adjSegIdx;

      const rmx = verts[rootMid * 3];
      const rmy = verts[rootMid * 3 + 1];
      const rmz = verts[rootMid * 3 + 2];
      const ang = Math.atan2(rmz, rmx);
      const rx = Math.cos(ang);
      const rz = Math.sin(ang);
      const tx = -rz;
      const tz = rx;

      const baseWidth = Math.max(2.6, R * 0.21);
      const stepLen = (armLen * (0.92 + 0.16 * ((a % 2) * 0.8))) / armNodes;

      const midribIndices: number[] = [rootMid];
      const outerIndices: number[] = [rootOut];

      for (let s = 1; s <= armNodes; s++) {
        const t = s / armNodes;
        const twist = t * Math.PI * 1.15 + a * 0.9;
        const radialFlare =
          anatomy.oralArmsVariant === 'petalCalyx'
            ? 5.2 * Math.sin(t * Math.PI * 0.9)
            : anatomy.oralArmsVariant === 'cauliflowerClusters'
              ? 3.2 * Math.sin(t * Math.PI)
              : 1.6 * Math.sin(t * Math.PI);
        const sway = Math.sin(t * Math.PI * 1.6 + a * 1.57) * 1.8 * t;
        const w = baseWidth * (1.0 - t * 0.62);

        const cx = rmx + rx * radialFlare + tx * sway;
        const cy = rmy - s * stepLen;
        const cz = rmz + rz * radialFlare + tz * sway;

        const ox = cx + (rx * Math.cos(twist) + tx * Math.sin(twist)) * w;
        const oz = cz + (rz * Math.cos(twist) + tz * Math.sin(twist)) * w;

        const wgt = cubicMassRamp(t) * 0.72;
        const mIdx = pushVert(cx, cy, cz, 0.5, t, wgt);
        const oIdx = pushVert(ox, cy, oz, 1.0, t, wgt * 0.95);
        midribIndices.push(mIdx);
        outerIndices.push(oIdx);
      }

      for (let s = 1; s < midribIndices.length; s++) {
        const mPrev = midribIndices[s - 1];
        const mCurr = midribIndices[s];
        const oPrev = outerIndices[s - 1];
        const oCurr = outerIndices[s];

        const dW = Math.max(0.1, Particulate.Vec3.distance(verts, mCurr, oCurr));
        const dM = Math.max(0.1, Particulate.Vec3.distance(verts, mPrev, mCurr));
        const dO = Math.max(0.1, Particulate.Vec3.distance(verts, oPrev, oCurr));
        const dDiag = Math.max(0.1, Particulate.Vec3.distance(verts, mPrev, oCurr));

        queuedConstraints.push(
          Particulate.DistanceConstraint.create([dW * 0.84, dW * 1.14], [mCurr, oCurr]),
          Particulate.DistanceConstraint.create([dM * 0.88, dM * 1.08], [mPrev, mCurr]),
          Particulate.DistanceConstraint.create([dO * 0.86, dO * 1.18], [oPrev, oCurr]),
          Particulate.DistanceConstraint.create([dDiag * 0.84, dDiag * 1.16], [mPrev, oCurr]),
        );
        xrayLinks.push(mPrev, mCurr);

        if (s >= 2) {
          const mPrev2 = midribIndices[s - 2];
          const d2 = Math.max(0.1, Particulate.Vec3.distance(verts, mPrev2, mCurr));
          queuedConstraints.push(Particulate.DistanceConstraint.create([d2 * 0.78, d2 * 1.14], [mPrev2, mCurr]));
        }
      }

      oralChains.push({
        midribIndices,
        outerIndices,
        variant: anatomy.oralArmsVariant,
        armIndex: a,
        phaseOffset: a * 1.618,
        baseWidth,
        ruffleDepth: anatomy.oralRuffleDepth,
      });
    }
  }

  const oralEnd = verts.length / 3;

  // ── 6. MODULAR CENTRAL TAIL / AXIAL TRAILING TRAIN (5 DISTINCT TOPOLOGIES) ──
  const tailStart = verts.length / 3;
  const tailChains: TailStrandChain[] = [];

  if (anatomy.tailVariant !== 'none') {
    const strandTotal = anatomy.tailVariant === 'ribbonTassels' ? 3 : 1;
    const tailNodes = 26;

    for (let ti = 0; ti < strandTotal; ti++) {
      // Anchor directly onto the central manubrium throat ring or floating central spine!
      const anchorSeg = Math.floor((ti / strandTotal) * segments) % segments;
      const rootIdx = strandTotal === 1 ? indexBottom : manubriumRib.start + anchorSeg;
      const rx0 = verts[rootIdx * 3];
      const ry0 = verts[rootIdx * 3 + 1];
      const rz0 = verts[rootIdx * 3 + 2];

      const lengthFactor = strandTotal === 3 ? 0.88 + 0.16 * (ti === 1 ? 1 : 0.4) : 1.0;
      const stepLen = (anatomy.tailLength * lengthFactor) / tailNodes;
      const nodeIndices: number[] = [rootIdx];
      const angOff = (ti / strandTotal) * Math.PI * 2;

      for (let s = 1; s <= tailNodes; s++) {
        const t = s / tailNodes;
        const braidR = strandTotal === 3 ? (1.4 + 1.1 * Math.sin(t * Math.PI)) : 0.65 * Math.sin(t * Math.PI);
        const swirl = t * Math.PI * 2.2 + angOff;
        const px = rx0 * (1.0 - t * 0.6) + Math.cos(swirl) * braidR;
        const py = ry0 - s * stepLen;
        const pz = rz0 * (1.0 - t * 0.6) + Math.sin(swirl) * braidR;
        const idx = pushVert(px, py, pz, 0.5, t, cubicMassRamp(t) * 0.92);
        nodeIndices.push(idx);
      }

      // Brace first axial node softly to opposite manubrium collar vertices so tail emerges organically
      const braceA = manubriumRib.start + (anchorSeg % segments);
      const braceB = manubriumRib.start + ((anchorSeg + Math.floor(segments / 2)) % segments);
      const dBA = Math.max(0.1, Particulate.Vec3.distance(verts, braceA, nodeIndices[1]));
      const dBB = Math.max(0.1, Particulate.Vec3.distance(verts, braceB, nodeIndices[1]));
      queuedConstraints.push(
        Particulate.DistanceConstraint.create([dBA * 0.82, dBA * 1.16], [braceA, nodeIndices[1]]),
        Particulate.DistanceConstraint.create([dBB * 0.82, dBB * 1.16], [braceB, nodeIndices[1]]),
      );

      for (let s = 1; s < nodeIndices.length; s++) {
        const a = nodeIndices[s - 1];
        const b = nodeIndices[s];
        const d = Math.max(0.1, Particulate.Vec3.distance(verts, a, b));
        queuedConstraints.push(Particulate.DistanceConstraint.create([d * 0.88, d * 1.08], [a, b]));
        xrayLinks.push(a, b);
        if (s >= 2) {
          const prev2 = nodeIndices[s - 2];
          const d2 = Math.max(0.1, Particulate.Vec3.distance(verts, prev2, b));
          queuedConstraints.push(Particulate.DistanceConstraint.create([d2 * 0.78, d2 * 1.16], [prev2, b]));
        }
      }

      tailChains.push({
        nodeIndices,
        variant: anatomy.tailVariant,
        strandIndex: ti,
        strandTotal,
        tailScale: anatomy.tailScale,
      });
    }
  }

  const tailEnd = verts.length / 3;

  // ── 7. MODULAR MARGINAL TENTACLES (6 DISTINCT TOPOLOGIES SOCKETED INTO SUBUMBRELLA) ──
  const tentacleStart = verts.length / 3;
  const tentacleChains: TentacleStrandChain[] = [];

  if (anatomy.tentacleVariant !== 'none') {
    const minStrands = anatomy.tentacleVariant === 'curtainVeil' ? 36 : 4;
    const strandCount = Math.max(minStrands, Math.min(48, Math.round(anatomy.tentacleCount)));
    const strandNodes = 22;

    for (let i = 0; i < strandCount; i++) {
      const ringChoice = i % 2;
      const attachRib = subRibs[ringChoice === 0 ? 0 : 1];
      const segFloat = ((i + ringChoice * 0.35) / strandCount) * segments;
      const segIdx = Math.floor(segFloat) % segments;
      const rootIdx = attachRib.start + segIdx;
      const rootAdjA = attachRib.start + ((segIdx + 1) % segments);
      const rootAdjB = attachRib.start + ((segIdx + segments - 1) % segments);

      const bx = verts[rootIdx * 3];
      const by = verts[rootIdx * 3 + 1];
      const bz = verts[rootIdx * 3 + 2];
      const rad = Math.hypot(bx, bz) || 1;
      const rx = bx / rad;
      const rz = bz / rad;
      const tx = -rz;
      const tz = rx;

      const hashLen = 0.76 + 0.42 * (((i * 7 + 3) % 11) / 10);
      const totalLen = anatomy.tentacleLength * hashLen;
      const stepLen = totalLen / strandNodes;

      const nodeIndices: number[] = [rootIdx];
      for (let s = 1; s <= strandNodes; s++) {
        const t = s / strandNodes;
        const inwardCurve = -rad * 0.06 * Math.sin(t * Math.PI * 0.8);
        const sway = Math.sin(t * Math.PI * 1.4 + i * 1.25) * 1.15 * t;
        const px = bx + rx * inwardCurve + tx * sway;
        const py = by - s * stepLen;
        const pz = bz + rz * inwardCurve + tz * sway;
        const idx = pushVert(px, py, pz, i / strandCount, t, cubicMassRamp(t) * 1.05);
        nodeIndices.push(idx);
      }

      const dBraceA = Math.max(0.1, Particulate.Vec3.distance(verts, rootAdjA, nodeIndices[1]));
      const dBraceB = Math.max(0.1, Particulate.Vec3.distance(verts, rootAdjB, nodeIndices[1]));
      queuedConstraints.push(
        Particulate.DistanceConstraint.create([dBraceA * 0.85, dBraceA * 1.14], [rootAdjA, nodeIndices[1]]),
        Particulate.DistanceConstraint.create([dBraceB * 0.85, dBraceB * 1.14], [rootAdjB, nodeIndices[1]]),
      );

      for (let s = 1; s < nodeIndices.length; s++) {
        const a = nodeIndices[s - 1];
        const b = nodeIndices[s];
        const d = Math.max(0.1, Particulate.Vec3.distance(verts, a, b));
        queuedConstraints.push(Particulate.DistanceConstraint.create([d * 0.88, d * 1.06], [a, b]));
        if (i % 2 === 0) xrayLinks.push(a, b);

        if (s >= 2) {
          const prev2 = nodeIndices[s - 2];
          const d2 = Math.max(0.1, Particulate.Vec3.distance(verts, prev2, b));
          queuedConstraints.push(Particulate.DistanceConstraint.create([d2 * 0.78, d2 * 1.14], [prev2, b]));
        }
      }

      const isPrimary = i % 3 === 0;
      tentacleChains.push({
        nodeIndices,
        variant: anatomy.tentacleVariant,
        strandIndex: i,
        strandTotal: strandCount,
        baseRadius: isPrimary ? 0.34 : 0.22,
        tipRadius: isPrimary ? 0.055 : 0.038,
        pedaliaSize: anatomy.pedaliaSize * (isPrimary ? 1.15 : 0.82),
        nematocystBeads: anatomy.nematocystBeads,
      });
    }
  }

  const tentacleEnd = verts.length / 3;

  const ranges: ParticleRanges = {
    bellEnd,
    subumbrellaEnd,
    gonadEnd,
    oralStart,
    oralEnd,
    tailStart,
    tailEnd,
    tentacleStart,
    tentacleEnd,
  };

  // ── 8. ASSEMBLE UNIFIED PARTICULATE SYSTEM ──
  const system = Particulate.ParticleSystem.create(verts, 5);
  system.weights.set(weights);

  const pinConstraintTop = Particulate.PointConstraint.create([0, posTop, 0], pinTop);
  const pinConstraintMid = Particulate.PointConstraint.create([0, posMid, 0], pinMid);
  const pinConstraintBottom = Particulate.PointConstraint.create([0, posBottom, 0], pinBottom);
  const pinConstraintTail = Particulate.PointConstraint.create([0, posTail, 0], pinTail);
  const pinConstraintTentacle = Particulate.PointConstraint.create([0, posTentacle, 0], pinTentacle);

  system.addPinConstraint(pinConstraintTop);
  system.addPinConstraint(pinConstraintMid);
  system.addPinConstraint(pinConstraintBottom);
  system.addPinConstraint(pinConstraintTail);
  system.addPinConstraint(pinConstraintTentacle);

  for (let i = 0; i < queuedConstraints.length; i++) {
    system.addConstraint(queuedConstraints[i]);
  }

  const vortexForce = new VortexWakeForce(ranges, R);
  system.addForce(vortexForce);

  for (let i = 0; i < 6; i++) {
    system.tick(1 / 60);
  }

  const positionAttr = new THREE.BufferAttribute(system.positions, 3);
  const positionPrevAttr = new THREE.BufferAttribute(system.positionsPrev, 3);
  const uvAttr = new THREE.BufferAttribute(new Float32Array(uvs), 2);

  const bellGeometry = new THREE.BufferGeometry();
  bellGeometry.setAttribute('position', positionAttr);
  bellGeometry.setAttribute('positionPrev', positionPrevAttr);
  bellGeometry.setAttribute('uv', uvAttr);
  bellGeometry.setIndex(bellFaces);
  bellGeometry.computeVertexNormals();

  const subumbrellaGeometry = new THREE.BufferGeometry();
  subumbrellaGeometry.setAttribute('position', positionAttr);
  subumbrellaGeometry.setAttribute('positionPrev', positionPrevAttr);
  subumbrellaGeometry.setAttribute('uv', uvAttr);
  subumbrellaGeometry.setIndex(subumbrellaFaces);
  subumbrellaGeometry.computeVertexNormals();

  const gonadGeometry = new THREE.BufferGeometry();
  gonadGeometry.setAttribute('position', positionAttr);
  gonadGeometry.setAttribute('positionPrev', positionPrevAttr);
  gonadGeometry.setAttribute('uv', uvAttr);
  gonadGeometry.setIndex(gonadFaces);
  gonadGeometry.computeVertexNormals();

  const xrayLineGeometry = new THREE.BufferGeometry();
  xrayLineGeometry.setAttribute('position', positionAttr);
  xrayLineGeometry.setAttribute('positionPrev', positionPrevAttr);
  xrayLineGeometry.setIndex(xrayLinks);

  const curtainRuntimes = oralChains.map((ch) => createOralCurtainRuntime(ch, system.positions));
  const tailRuntimes = tailChains.map((ch) => createTailRuntime(ch, system.positions));
  const tentacleRuntimes = tentacleChains.map((ch) => createTentacleRuntime(ch, system.positions));

  // Build exact per-particle parent lookup for anisotropic underwater drag along oral arms, tail & tentacles
  const parentIndices = new Int32Array(verts.length / 3).fill(-1);
  for (const ch of oralChains) {
    for (let s = 1; s < ch.midribIndices.length; s++) {
      parentIndices[ch.midribIndices[s]] = ch.midribIndices[s - 1];
      parentIndices[ch.outerIndices[s]] = ch.outerIndices[s - 1];
    }
  }
  for (const ch of tailChains) {
    for (let s = 1; s < ch.nodeIndices.length; s++) {
      parentIndices[ch.nodeIndices[s]] = ch.nodeIndices[s - 1];
    }
  }
  for (const ch of tentacleChains) {
    for (let s = 1; s < ch.nodeIndices.length; s++) {
      parentIndices[ch.nodeIndices[s]] = ch.nodeIndices[s - 1];
    }
  }

  return {
    anatomy,
    system,
    vortexForce,
    positionAttr,
    positionPrevAttr,
    uvAttr,
    bellGeometry,
    subumbrellaGeometry,
    gonadGeometry,
    xrayLineGeometry,
    curtainRuntimes,
    tailRuntimes,
    tentacleRuntimes,
    bellRibs,
    subRibs,
    gonadConstraints,
    pins: {
      top: pinConstraintTop,
      mid: pinConstraintMid,
      bottom: pinConstraintBottom,
      tail: pinConstraintTail,
      tentacle: pinConstraintTentacle,
    },
    pinRestY: {
      top: posTop,
      mid: posMid,
      bottom: posBottom,
      tail: posTail,
      tentacle: posTentacle,
    },
    ranges,
    parentIndices,
    surgeY: 0,
    contractPulse: 0,
    lastStrokePeak: false,
  };
}

export function stepHydrostaticRig(
  rig: HydrostaticRigData,
  time: number,
  dtSec: number,
  strokePower: number,
  vortexStrength: number,
  onStrokePeak?: () => void,
): void {
  const { system, ranges, parentIndices, bellRibs, subRibs, gonadConstraints } = rig;
  const p0 = system.positions;
  const p1 = system.positionsPrev;
  const weights = system.weights;
  const count = weights.length;

  for (let i = 5; i < count; i++) {
    if (weights[i] <= 0) continue;
    const ix = i * 3;
    const vx = p0[ix] - p1[ix];
    const vy = p0[ix + 1] - p1[ix + 1];
    const vz = p0[ix + 2] - p1[ix + 2];

    const parentIdx = parentIndices[i];
    if (i >= ranges.oralStart && parentIdx >= 0) {
      const prevIx = parentIdx * 3;
      let dx = p0[ix] - p0[prevIx];
      let dy = p0[ix + 1] - p0[prevIx + 1];
      let dz = p0[ix + 2] - p0[prevIx + 2];
      const lenSq = dx * dx + dy * dy + dz * dz;
      if (lenSq > 1e-6) {
        const invL = 1 / Math.sqrt(lenSq);
        dx *= invL;
        dy *= invL;
        dz *= invL;
        const vDotT = vx * dx + vy * dy + vz * dz;
        const vtX = dx * vDotT;
        const vtY = dy * vDotT;
        const vtZ = dz * vDotT;
        const vnX = vx - vtX;
        const vnY = vy - vtY;
        const vnZ = vz - vtZ;
        const dTan = 0.95;
        const dNorm = 0.86;
        p1[ix] = p0[ix] - (vtX * dTan + vnX * dNorm);
        p1[ix + 1] = p0[ix + 1] - (vtY * dTan + vnY * dNorm);
        p1[ix + 2] = p0[ix + 2] - (vtZ * dTan + vnZ * dNorm);
      } else {
        p1[ix] = p0[ix] - vx * 0.91;
        p1[ix + 1] = p0[ix + 1] - vy * 0.91;
        p1[ix + 2] = p0[ix + 2] - vz * 0.91;
      }
    } else {
      const bellDamp = 0.935;
      p1[ix] = p0[ix] - vx * bellDamp;
      p1[ix + 1] = p0[ix + 1] - vy * bellDamp;
      p1[ix + 2] = p0[ix + 2] - vz * bellDamp;
    }
  }

  const cyclePhase = time * 0.34;
  const master = asymmetricMedusaWave(cyclePhase);
  rig.contractPulse = master.contraction;

  const isPeak = master.powerRate > 0.86;
  if (isPeak && !rig.lastStrokePeak) {
    onStrokePeak?.();
  }
  rig.lastStrokePeak = isPeak;

  const targetSurge =
    (Math.sin((cyclePhase - 0.16) * Math.PI * 2) * 0.65 +
      Math.sin((cyclePhase - 0.34) * Math.PI * 4) * 0.12) *
    (3.2 + strokePower * 4.2);
  rig.surgeY += (targetSurge - rig.surgeY) * 0.18;

  const stretch = (master.contraction - 0.45) * rig.anatomy.bellHeight * 0.16 * strokePower;
  rig.pins.top.setPosition(0, rig.pinRestY.top + rig.surgeY + stretch * 0.55, 0);
  rig.pins.mid.setPosition(0, rig.pinRestY.mid + rig.surgeY, 0);
  rig.pins.bottom.setPosition(0, rig.pinRestY.bottom + rig.surgeY - stretch * 0.35, 0);

  const amp = 0.08 + strokePower * 0.24;

  for (let r = 0; r < bellRibs.length; r++) {
    const rib = bellRibs[r];
    const localWave = asymmetricMedusaWave(cyclePhase - rib.yFrac * 0.16);
    const marginWeight = 0.16 + 0.92 * Math.pow(rib.yFrac, 1.25);
    const radialScale = 1.0 - (localWave.contraction - 0.36) * amp * marginWeight;

    for (let i = 0; i < rib.outerLoop.length; i++) {
      const c = rib.outerLoop[i];
      c.constraint.setDistance(c.restMin * radialScale, c.restMax * radialScale);
    }
    for (let i = 0; i < rib.innerChords.length; i++) {
      const c = rib.innerChords[i];
      c.constraint.setDistance(c.restMin * radialScale, c.restMax * radialScale);
    }
    for (let i = 0; i < rib.spineSpokes.length; i++) {
      const c = rib.spineSpokes[i];
      c.constraint.setDistance(c.restMin * radialScale, c.restMax * radialScale);
    }
  }

  for (let tr = 0; tr < subRibs.length; tr++) {
    const rib = subRibs[tr];
    const phaseLag = 0.16 + (1.0 - rib.yFrac) * 0.08;
    const localWave = asymmetricMedusaWave(cyclePhase - phaseLag);
    const marginWeight = 0.22 + 0.82 * Math.pow(rib.yFrac, 1.15);
    const radialScale = 1.0 - (localWave.contraction - 0.36) * amp * marginWeight;

    for (let i = 0; i < rib.outerLoop.length; i++) {
      const c = rib.outerLoop[i];
      c.constraint.setDistance(c.restMin * radialScale, c.restMax * radialScale);
    }
    for (let i = 0; i < rib.innerChords.length; i++) {
      const c = rib.innerChords[i];
      c.constraint.setDistance(c.restMin * radialScale, c.restMax * radialScale);
    }
    for (let i = 0; i < rib.spineSpokes.length; i++) {
      const c = rib.spineSpokes[i];
      c.constraint.setDistance(c.restMin * radialScale, c.restMax * radialScale);
    }
  }

  const gonadScale = 1.0 - (master.contraction - 0.4) * amp * 0.26;
  for (let i = 0; i < gonadConstraints.length; i++) {
    const c = gonadConstraints[i];
    c.constraint.setDistance(c.restMin * gonadScale, c.restMax * gonadScale);
  }

  const vf = rig.vortexForce;
  vf.time = time;
  vf.jetStrength = master.powerRate * strokePower;
  vf.vortexStrength = vortexStrength;
  vf.ringY = rig.pinRestY.mid + rig.surgeY - rig.anatomy.bellHeight * 0.35;
  vf.vortexDrop = ((cyclePhase % 1) + 1) % 1;

  system.tick(dtSec);

  rig.bellGeometry.computeVertexNormals();
  rig.subumbrellaGeometry.computeVertexNormals();
  rig.gonadGeometry.computeVertexNormals();

  for (let i = 0; i < rig.curtainRuntimes.length; i++) {
    updateOralCurtainRuntime(rig.curtainRuntimes[i], system.positions, time, false);
  }
  for (let i = 0; i < rig.tailRuntimes.length; i++) {
    updateTailRuntime(rig.tailRuntimes[i], system.positions, time, false);
  }
  for (let i = 0; i < rig.tentacleRuntimes.length; i++) {
    updateTentacleRuntime(rig.tentacleRuntimes[i], system.positions, time, false);
  }

  rig.positionAttr.needsUpdate = true;
  rig.positionPrevAttr.needsUpdate = true;
}

export function disposeHydrostaticRig(rig: HydrostaticRigData): void {
  rig.bellGeometry.dispose();
  rig.subumbrellaGeometry.dispose();
  rig.gonadGeometry.dispose();
  rig.xrayLineGeometry.dispose();
  for (const rt of rig.curtainRuntimes) {
    rt.geometry.dispose();
  }
  for (const rt of rig.tailRuntimes) {
    rt.geometry.dispose();
  }
  for (const rt of rig.tentacleRuntimes) {
    rt.geometry.dispose();
  }
}
