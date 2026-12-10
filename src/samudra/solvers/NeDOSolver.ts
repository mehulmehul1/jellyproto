import * as THREE from 'three/webgpu';
import {
  MeshValidationError,
  SoftBodyPresets,
  computeBarycentricEmbedding,
  createWorld,
  probeCapabilities,
  validateTetMesh,
  type BodyReadbackStream,
  type Collider,
  type MeshValidationReport,
  type SoftBody,
  type SoftBodyMaterial,
  type SpringHandle,
  type Vec3Tuple,
  type World,
} from 'nedo-web-sim';
import {
  createThreeBinding,
  createThreeSyncGroup,
  getWebGPUDevice,
  type ThreeBinding,
  type ThreeRendererLike,
  type ThreeSyncGroup,
} from 'nedo-web-sim/three';
import { asymmetricMedusaWave, evalBellPoint } from '../physics/HydrostaticRig';
import type { AnatomyConfig, SpecimenRecipe } from '../types';
import {
  NEDO_METERS_PER_UNIT,
  NEDO_UNITS_PER_METER,
  SANDBOX_FLOOR_Y,
  sceneToNedoVec,
  type IJellyfishSolver,
  type SandboxColliderState,
  type SandboxControlsState,
  type SolverMaterialSet,
  type SolverMetrics,
  type SolverStepResult,
  type StiffnessPreset,
} from './JellyfishSolver';
import { VerletAppendages, type AppendageAnchorSpec } from './VerletAppendages';

interface VolumetricBellTetData {
  tetPositions: Float32Array;
  tetrahedra: Uint32Array;
  vertexCount: number;
  tetCount: number;
  apexOuterIdx: number;
  apexInnerIdx: number;
  apexTopVertIndices: number[];
  simYFrac: Float32Array;
  simRadialDirX: Float32Array;
  simRadialDirZ: Float32Array;
  crownInnerIndices: number[];
  marginInnerIndices: number[];
  restPositions: Float32Array;
  dropPositions: Float32Array;
  spawnApexY: number;
  thickApexM: number;
  bellRadiusM: number;
  bellHeightM: number;
}

const VOLUMETRIC_STIFFNESS: Record<StiffnessPreset, SoftBodyMaterial> = {
  silk: {
    density: 920,
    youngModulus: 14_000,
    poissonRatio: 0.42,
    friction: 0.42,
    clothFriction: 0.4,
    lameShift: true,
    dampingRate: 0.55,
    strainDamping: 0.003,
  },
  jelly: {
    ...SoftBodyPresets.jelly,
    dampingRate: 0.5,
    strainDamping: 0.0028,
  },
  firmGel: {
    ...SoftBodyPresets.firmGel,
    dampingRate: 0.45,
    strainDamping: 0.0025,
  },
  canvas: {
    density: 1150,
    youngModulus: 650_000,
    poissonRatio: 0.39,
    friction: 0.62,
    clothFriction: 0.6,
    lameShift: true,
    dampingRate: 0.42,
    strainDamping: 0.0025,
  },
};

function assertValidTetMesh(report: MeshValidationReport, label: string): void {
  if (!report.valid) {
    throw new MeshValidationError(
      `${label} failed tet mesh validation (${report.issues.length} issue(s)): ${report.issues
        .slice(0, 3)
        .map((i) => `${i.kind}@${i.elementIndex}`)
        .join(', ')}`,
      report.issues,
    );
  }
}

function signedTetVolume6(p: Float32Array, a: number, b: number, c: number, d: number): number {
  const ax = p[a * 3];
  const ay = p[a * 3 + 1];
  const az = p[a * 3 + 2];
  const bpx = p[b * 3] - ax;
  const bpy = p[b * 3 + 1] - ay;
  const bpz = p[b * 3 + 2] - az;
  const cpx = p[c * 3] - ax;
  const cpy = p[c * 3 + 1] - ay;
  const cpz = p[c * 3 + 2] - az;
  const dpx = p[d * 3] - ax;
  const dpy = p[d * 3 + 1] - ay;
  const dpz = p[d * 3 + 2] - az;
  const cx = bpy * cpz - bpz * cpy;
  const cy = bpz * cpx - bpx * cpz;
  const cz = bpx * cpy - bpy * cpx;
  return cx * dpx + cy * dpy + cz * dpz;
}

function pushOrientedTet(
  out: number[],
  p: Float32Array,
  a: number,
  b: number,
  c: number,
  d: number,
): void {
  const vol6 = signedTetVolume6(p, a, b, c, d);
  if (vol6 >= 0) {
    out.push(a, b, c, d);
  } else {
    out.push(a, c, b, d);
  }
}

function offsetPackedPositions(src: Float32Array, dx: number, dy: number, dz: number): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i += 3) {
    out[i] = src[i] + dx;
    out[i + 1] = src[i + 1] + dy;
    out[i + 2] = src[i + 2] + dz;
  }
  return out;
}

/**
 * Evaluate a thick gelatinous dome point at meridional fraction `t` in [0..1], angle `ang`,
 * and radial thickness fraction `layerFrac` in [0=inner subumbrella .. 1=outer exumbrella].
 * Uses smooth meridional inward normals so the thick dome wall never self-intersects on ANY
 * of the 10 Samudra bell forms.
 */
function evalThickBellLayer(
  anatomy: AnatomyConfig,
  t: number,
  ang: number,
  layerFrac: number,
  R: number,
  H: number,
  spawnApexY: number,
  apexTopOffset: number,
  thickApexM: number,
  thickRimM: number,
): { x: number; y: number; z: number; r: number } {
  const lappets = Math.max(4, Math.round(anatomy.lappetCount));
  const pt = evalBellPoint(anatomy.bellVariant, t, ang, R, H, lappets, anatomy.lappetDepth);

  // Finite-difference meridional tangent for smooth inward offset normal
  const eps = 0.015;
  const tPrev = Math.max(0.002, t - eps);
  const tNext = Math.min(1.0, t + eps);
  const pPrev = evalBellPoint(anatomy.bellVariant, tPrev, ang, R, H, lappets, anatomy.lappetDepth);
  const pNext = evalBellPoint(anatomy.bellVariant, tNext, ang, R, H, lappets, anatomy.lappetDepth);
  const dr = pNext.r - pPrev.r;
  const dy = pNext.y - pPrev.y;
  const len = Math.hypot(dr, dy) || 1;
  // Inward cavity normal: points (-y) at apex and (-r) along side walls
  let nr = dy / len;
  let ny = -dr / len;
  // Keep inward normal safely pointing downward/inward even on upturned lotus lips
  if (ny > 0.15) {
    ny = -0.35;
    nr = -0.936;
  }

  const thick = thickApexM * Math.pow(1 - t, 1.15) + thickRimM * Math.pow(t, 1.15);
  const inset = (1 - layerFrac) * thick;
  const minR = 0.022 + layerFrac * 0.014;
  const rad = Math.max(minR, pt.r + nr * inset);
  const y = spawnApexY + (pt.y - apexTopOffset) + ny * inset;

  return {
    x: Math.cos(ang) * rad,
    y,
    z: Math.sin(ang) * rad,
    r: rad,
  };
}

/**
 * Generate a 100% conforming, strictly positive-volume thick volumetric dome tetrahedral mesh
 * (2 radial shell layers, 24 circumferential segments, 8 meridional rings = 579 verts, 1,824 tets)
 * passing `validateTetMesh()` with zero degenerate or inverted tetrahedra across ALL 10 bell forms.
 */
export function buildVolumetricBellTetMesh(
  anatomy: AnatomyConfig,
  spawnApexY: number,
  dropExtraY: number,
): VolumetricBellTetData {
  const segments = 24; // Must be EVEN for exact alternating-parity 5-tet face matching!
  const rings = 9;
  const layers = 2; // 3 radial surfaces: k = 0 (inner), 1 (mid), 2 (outer)
  const layerCount = layers + 1;

  // Clamp physical diameter neatly into ~0.62 m .. 0.80 m in NeDO SI meters
  const R = Math.max(0.28, Math.min(0.42, anatomy.bellRadius * NEDO_METERS_PER_UNIT));
  const H = Math.max(0.2, Math.min(0.42, anatomy.bellHeight * NEDO_METERS_PER_UNIT));
  const thickApexM = Math.max(0.068, H * 0.34);
  const thickRimM = Math.max(0.036, R * 0.15);

  const lappets = Math.max(4, Math.round(anatomy.lappetCount));
  const apexTopOffset = evalBellPoint(
    anatomy.bellVariant,
    0.001,
    0,
    R,
    H,
    lappets,
    anatomy.lappetDepth,
  ).y;

  const vertexCount = layerCount + rings * layerCount * segments;
  const tetPositions = new Float32Array(vertexCount * 3);
  const simYFrac = new Float32Array(vertexCount);
  const simRadialDirX = new Float32Array(vertexCount);
  const simRadialDirZ = new Float32Array(vertexCount);

  const poleIdx = (k: number) => k;
  const gridIdx = (ri: number, k: number, s: number) =>
    layerCount + (ri * layerCount + k) * segments + ((s % segments) + segments) % segments;

  // 3 stacked apex pole vertices (inner -> mid -> outer)
  for (let k = 0; k < layerCount; k++) {
    const f = k / layers;
    const idx = poleIdx(k);
    tetPositions[idx * 3] = 0;
    tetPositions[idx * 3 + 1] = spawnApexY - (1 - f) * thickApexM;
    tetPositions[idx * 3 + 2] = 0;
    simYFrac[idx] = 0;
  }

  // Concentric meridional rings across all 3 radial layers
  for (let ri = 0; ri < rings; ri++) {
    const t = 0.1 + (ri / (rings - 1)) * 0.9;
    for (let k = 0; k < layerCount; k++) {
      const f = k / layers;
      for (let s = 0; s < segments; s++) {
        const ang = (s / segments) * Math.PI * 2;
        const pt = evalThickBellLayer(
          anatomy,
          t,
          ang,
          f,
          R,
          H,
          spawnApexY,
          apexTopOffset,
          thickApexM,
          thickRimM,
        );
        const idx = gridIdx(ri, k, s);
        tetPositions[idx * 3] = pt.x;
        tetPositions[idx * 3 + 1] = pt.y;
        tetPositions[idx * 3 + 2] = pt.z;
        simYFrac[idx] = t;
        simRadialDirX[idx] = Math.cos(ang);
        simRadialDirZ[idx] = Math.sin(ang);
      }
    }
  }

  const tets: number[] = [];

  // 1. Conforming Apex Polar Cap Prisms (3 positive-volume tets per wedge, matching ring-0 face parity!)
  for (let k = 0; k < layers; k++) {
    const p0 = poleIdx(k);
    const p1 = poleIdx(k + 1);
    for (let s = 0; s < segments; s++) {
      const sNext = (s + 1) % segments;
      const a0 = gridIdx(0, k, s);
      const b0 = gridIdx(0, k, sNext);
      const a1 = gridIdx(0, k + 1, s);
      const b1 = gridIdx(0, k + 1, sNext);
      const parity = (0 + k + s) & 1;
      if (parity === 0) {
        // Shared quad diagonal (a0, b1)
        pushOrientedTet(tets, tetPositions, p0, a0, b0, b1);
        pushOrientedTet(tets, tetPositions, p0, a0, b1, a1);
        pushOrientedTet(tets, tetPositions, p0, p1, a1, b1);
      } else {
        // Shared quad diagonal (b0, a1)
        pushOrientedTet(tets, tetPositions, p0, a0, b0, a1);
        pushOrientedTet(tets, tetPositions, p0, b0, b1, a1);
        pushOrientedTet(tets, tetPositions, p0, p1, a1, b1);
      }
    }
  }

  // 2. Conforming Ring Hexahedra (5-tet alternating-parity decomposition!)
  for (let ri = 0; ri < rings - 1; ri++) {
    for (let k = 0; k < layers; k++) {
      for (let s = 0; s < segments; s++) {
        const sNext = (s + 1) % segments;
        const c0 = gridIdx(ri, k, s);
        const c1 = gridIdx(ri, k, sNext);
        const c2 = gridIdx(ri, k + 1, s);
        const c3 = gridIdx(ri, k + 1, sNext);
        const c4 = gridIdx(ri + 1, k, s);
        const c5 = gridIdx(ri + 1, k, sNext);
        const c6 = gridIdx(ri + 1, k + 1, s);
        const c7 = gridIdx(ri + 1, k + 1, sNext);

        const parity = (ri + k + s) & 1;
        if (parity === 0) {
          pushOrientedTet(tets, tetPositions, c0, c1, c3, c5);
          pushOrientedTet(tets, tetPositions, c0, c2, c3, c6);
          pushOrientedTet(tets, tetPositions, c0, c4, c5, c6);
          pushOrientedTet(tets, tetPositions, c3, c5, c6, c7);
          pushOrientedTet(tets, tetPositions, c0, c3, c5, c6);
        } else {
          pushOrientedTet(tets, tetPositions, c0, c1, c2, c4);
          pushOrientedTet(tets, tetPositions, c1, c2, c3, c7);
          pushOrientedTet(tets, tetPositions, c1, c4, c5, c7);
          pushOrientedTet(tets, tetPositions, c2, c4, c6, c7);
          pushOrientedTet(tets, tetPositions, c1, c2, c4, c7);
        }
      }
    }
  }

  const tetrahedra = new Uint32Array(tets);
  const report = validateTetMesh(tetPositions, tetrahedra);
  assertValidTetMesh(report, 'SamudraVolumetricBell');

  const crownInnerIndices: number[] = [];
  const marginInnerIndices: number[] = [];
  // Up to 4 vertices per NeDO spring anchor: apex pole + 120-deg symmetric tripod on ring 0
  const apexTopVertIndices: number[] = [
    poleIdx(layers),
    gridIdx(0, layers, 0),
    gridIdx(0, layers, 8),
    gridIdx(0, layers, 16),
  ];
  for (let s = 0; s < segments; s++) {
    crownInnerIndices.push(gridIdx(1, 0, s));
    marginInnerIndices.push(gridIdx(rings - 1, 0, s));
  }

  const restPositions = new Float32Array(tetPositions);
  const dropPositions = offsetPackedPositions(restPositions, 0, dropExtraY, 0);

  return {
    tetPositions,
    tetrahedra,
    vertexCount,
    tetCount: tetrahedra.length / 4,
    apexOuterIdx: poleIdx(layers),
    apexInnerIdx: poleIdx(0),
    apexTopVertIndices,
    simYFrac,
    simRadialDirX,
    simRadialDirZ,
    crownInnerIndices,
    marginInnerIndices,
    restPositions,
    dropPositions,
    spawnApexY,
    thickApexM,
    bellRadiusM: R,
    bellHeightM: H,
  };
}

/**
 * High-resolution smooth outer mesoglea bell visual geometry embedded inside the volumetric tet cage
 * via `computeBarycentricEmbedding()`. Preserves 100% seamless TSL UVs and all 10 sculptural silhouettes!
 */
export function buildVisualOuterBellGeometry(
  anatomy: AnatomyConfig,
  tet: VolumetricBellTetData,
): THREE.BufferGeometry {
  const segments = 36;
  const rings = 18;
  const cols = segments + 1;
  const vertCount = 1 + rings * cols;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  const lappets = Math.max(4, Math.round(anatomy.lappetCount));
  const apexTopOffset = evalBellPoint(
    anatomy.bellVariant,
    0.001,
    0,
    tet.bellRadiusM,
    tet.bellHeightM,
    lappets,
    anatomy.lappetDepth,
  ).y;

  // Slightly tuck outer surface (layerFrac = 0.85) inside the tet cage so exteriorCount ≈ 0
  // and the visual crystal dome never clips into analytic colliders
  positions[0] = 0;
  positions[1] = tet.spawnApexY - tet.thickApexM * 0.15;
  positions[2] = 0;
  uvs[0] = 0.5;
  uvs[1] = 0;

  for (let r = 1; r <= rings; r++) {
    const t = 0.08 + ((r - 1) / (rings - 1)) * 0.91;
    for (let s = 0; s < cols; s++) {
      const u = s / segments;
      const ang = (s % segments) * ((Math.PI * 2) / segments);
      const pt = evalThickBellLayer(
        anatomy,
        t,
        ang,
        0.85,
        tet.bellRadiusM,
        tet.bellHeightM,
        tet.spawnApexY,
        apexTopOffset,
        tet.thickApexM,
        Math.max(0.036, tet.bellRadiusM * 0.15),
      );
      const idx = 1 + (r - 1) * cols + s;
      positions[idx * 3] = pt.x;
      positions[idx * 3 + 1] = pt.y;
      positions[idx * 3 + 2] = pt.z;
      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = t;
    }
  }

  const indices: number[] = [];
  for (let s = 0; s < segments; s++) {
    indices.push(0, 1 + s + 1, 1 + s);
  }
  for (let r = 1; r < rings; r++) {
    const rowA = 1 + (r - 1) * cols;
    const rowB = 1 + r * cols;
    for (let s = 0; s < segments; s++) {
      const a = rowA + s;
      const b = rowA + s + 1;
      const d = rowB + s;
      const e = rowB + s + 1;
      indices.push(a, b, e, a, e, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('positionPrev', new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Smooth glowing internal clover-lobed gonad lens embedded strictly inside the volumetric bell's
 * thick upper mesoglea wall (`layerFrac` in `[0.12 .. 0.62]`) so `exteriorCount === 0` across all
 * 10 bell forms and it squishes cleanly with the soft body.
 */
export function buildVisualInnerBulbGeometry(
  anatomy: AnatomyConfig,
  tet: VolumetricBellTetData,
): THREE.BufferGeometry {
  const segs = 32;
  const radialRings = 8;
  const cols = segs + 1;
  const lobes =
    anatomy.innerBellVariant === 'gastricFlower'
      ? 8
      : anatomy.innerBellVariant === 'crystallineCore'
        ? 6
        : 4;
  const fullness = Math.max(0.65, Math.min(1.25, anatomy.gonadFullness));
  const maxT = Math.min(0.56, 0.34 + fullness * 0.14);
  const thickRimM = Math.max(0.036, tet.bellRadiusM * 0.15);

  const lappets = Math.max(4, Math.round(anatomy.lappetCount));
  const apexTopOffset = evalBellPoint(
    anatomy.bellVariant,
    0.001,
    0,
    tet.bellRadiusM,
    tet.bellHeightM,
    lappets,
    anatomy.lappetDepth,
  ).y;

  // Closed bi-convex lens: top pole -> radialRings on upper surface -> radialRings-1 on lower surface -> bottom pole
  const ringRows = radialRings * 2 - 1;
  const vertCount = 2 + ringRows * cols;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  // Top pole (idx 0)
  positions[0] = 0;
  positions[1] = tet.spawnApexY - tet.thickApexM * 0.44;
  positions[2] = 0;
  uvs[0] = 0.5;
  uvs[1] = 0;

  // Bottom pole (idx vertCount - 1)
  const botPoleIdx = vertCount - 1;
  positions[botPoleIdx * 3] = 0;
  positions[botPoleIdx * 3 + 1] = tet.spawnApexY - tet.thickApexM * 0.84;
  positions[botPoleIdx * 3 + 2] = 0;
  uvs[botPoleIdx * 2] = 0.5;
  uvs[botPoleIdx * 2 + 1] = 1;

  for (let row = 0; row < ringRows; row++) {
    const isUpper = row < radialRings;
    const uRing = isUpper
      ? (row + 1) / radialRings
      : (ringRows - row) / radialRings; // 1 -> 1/radialRings back toward center
    const vUv = (row + 1) / (ringRows + 1);

    for (let s = 0; s < cols; s++) {
      const ang = (s % segs) * ((Math.PI * 2) / segs);
      const clover = 0.82 + 0.18 * Math.cos(ang * lobes);
      const t = Math.max(0.04, Math.min(0.62, uRing * maxT * clover));

      // Lens thickness tapers smoothly to mid-wall (0.36) at the equator (uRing = 1)
      const domeBulge = Math.sqrt(Math.max(0, 1 - uRing * uRing)) * (0.2 + 0.04 * clover);
      const layerFrac = isUpper ? 0.36 + domeBulge : 0.36 - domeBulge;

      const pt = evalThickBellLayer(
        anatomy,
        t,
        ang,
        layerFrac,
        tet.bellRadiusM,
        tet.bellHeightM,
        tet.spawnApexY,
        apexTopOffset,
        tet.thickApexM,
        thickRimM,
      );

      const idx = 1 + row * cols + s;
      positions[idx * 3] = pt.x;
      positions[idx * 3 + 1] = pt.y;
      positions[idx * 3 + 2] = pt.z;
      uvs[idx * 2] = s / segs;
      uvs[idx * 2 + 1] = vUv;
    }
  }

  const indices: number[] = [];
  // Top cap
  for (let s = 0; s < segs; s++) {
    indices.push(0, 1 + s + 1, 1 + s);
  }
  // Body quads
  for (let row = 0; row < ringRows - 1; row++) {
    const rowA = 1 + row * cols;
    const rowB = 1 + (row + 1) * cols;
    for (let s = 0; s < segs; s++) {
      const a = rowA + s;
      const b = rowA + s + 1;
      const d = rowB + s;
      const e = rowB + s + 1;
      indices.push(a, b, e, a, e, d);
    }
  }
  // Bottom cap
  const lastRow = 1 + (ringRows - 1) * cols;
  for (let s = 0; s < segs; s++) {
    indices.push(botPoleIdx, lastRow + s, lastRow + s + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('positionPrev', new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * NeDOSolver — Hybrid Volumetric Neo-Hookean Bell + Smooth Particulate Verlet Appendages.
 *
 * 1. BELL & INNER BULB: Thick 2-layer volumetric tetrahedral dome (`world.addSoftBody` +
 *    `SoftBodyPresets.jelly` / `firmGel`) at realistic ~0.70 m SI diameter, driving high-res smooth
 *    TSL outer mesoglea bell & glowing inner bulb via `computeBarycentricEmbedding()` +
 *    zero-CPU-readback `createThreeBinding()`. Never collapses or crumples like paper!
 * 2. TENTACLES, ORAL CURTAINS & TAIL: Driven by silky Particulate.js Verlet chains anchored
 *    every frame to the live deformed rim & underside of the volumetric NeDO bell via
 *    non-blocking triple-buffered `body.createReadbackStream()`, with clean analytical draping
 *    against the floor plane, raised ledge box, and mouse-draggable sphere.
 */
export class NeDOSolver implements IJellyfishSolver {
  public readonly kind = 'nedo' as const;
  public readonly rootGroup = new THREE.Group();
  public bellMesh: THREE.Mesh | null = null;
  public xrayLines: THREE.LineSegments | null = null;

  private renderer: THREE.WebGPURenderer;
  private bellGroup = new THREE.Group();
  private world: World | null = null;
  private syncGroup: ThreeSyncGroup | null = null;
  private bindings: ThreeBinding[] = [];

  private bellBody: SoftBody | null = null;
  private bellTet: VolumetricBellTetData | null = null;
  private bellForceBuf: Float32Array = new Float32Array(0);
  private apexSpring: SpringHandle | null = null;
  private bellReadbackStream: BodyReadbackStream | null = null;
  private liveSimPositions: Float32Array = new Float32Array(0);
  private liveBellCenterM = new THREE.Vector3(0, 1.0, 0);

  private gonadMesh: THREE.Mesh | null = null;
  private appendages: VerletAppendages | null = null;

  private floorCollider: Collider | null = null;
  private ledgeCollider: Collider | null = null;
  private sphereCollider: Collider | null = null;

  private currentFloorY = SANDBOX_FLOOR_Y;
  private dropExtraY = 0.42;
  private lastAdvanceMs = 0;
  private lastSubsteps = 0;
  private swimVelocity = 10;
  private swimDistance = 0;
  private surgeY = 0;
  private contractPulse = 0;
  private currentGravityMode: SandboxControlsState['gravityMode'] = 'underwater';
  private currentStiffness: StiffnessPreset = 'jelly';
  private validationSummary = 'Volumetric Tet · 0 inverted';
  private backendTag = 'NeDO WebGPU';
  private bindingMode = 'webgpu-direct';

  private cursorActive = false;
  private cursorNedoPos = new THREE.Vector3();
  private cursorNedoVel = new THREE.Vector3();
  private cursorScenePos = new THREE.Vector3();
  private cursorSceneVel = new THREE.Vector3();

  private needsInitialSync = true;
  private isDisposed = false;

  constructor(renderer: THREE.WebGPURenderer) {
    this.renderer = renderer;
    // `rootGroup` lives in Samudra scene units; `bellGroup` scales NeDO SI meters -> scene units!
    this.bellGroup.scale.setScalar(NEDO_UNITS_PER_METER);
    this.bellGroup.position.set(0, SANDBOX_FLOOR_Y, 0);
    this.rootGroup.add(this.bellGroup);
  }

  public async init(
    anatomy: AnatomyConfig,
    materials: SolverMaterialSet,
    sandbox: SandboxControlsState,
    colliders: SandboxColliderState,
  ): Promise<void> {
    this.cleanupSimulation();
    if (this.isDisposed) return;

    this.currentFloorY = colliders.floorY;
    this.bellGroup.position.set(0, colliders.floorY, 0);
    this.currentGravityMode = sandbox.gravityMode;
    this.currentStiffness = sandbox.stiffnessPreset;

    const sharedDevice = getWebGPUDevice(this.renderer as unknown as ThreeRendererLike);
    const caps = await probeCapabilities();
    if (this.isDisposed) return;

    const useCpuRef = !sharedDevice && !caps.webgpu;
    const isAirDrop = sandbox.gravityMode === 'airDrop';
    const initialGravity: Vec3Tuple = isAirDrop ? [0, -9.81, 0] : [0, 0, 0];

    const world = await createWorld({
      device: sharedDevice,
      backend: useCpuRef ? 'cpu-ref' : 'webgpu',
      precision: 'auto',
      gravity: initialGravity,
      fixedDt: useCpuRef ? 1 / 120 : 1 / 240,
      maxSubsteps: useCpuRef ? 2 : 4,
      solverIterations: useCpuRef ? 3 : 6,
      contact: {
        dat: true,
        datGamma: 0.85,
        selfContact: false, // Single volumetric soft body against analytic colliders: fast & zero self-jam
        refreshMode: 'substep',
        tetInversionGuard: true,
        tetMinJacobian: 0.12,
        analyticSurfaceContact: true,
        queryRadius: 0.025,
        bodyContactRadius: 0.008,
      },
      preloadPipelines: useCpuRef ? undefined : ['tet', 'skinning', 'analyticSurface'],
    });
    if (this.isDisposed) {
      world.dispose();
      return;
    }
    this.world = world;

    // Place the plump volumetric bell cleanly above the sphere (top ~0.53 m) & ledge (top ~0.42 m)
    const spawnApexY = 1.06;
    this.dropExtraY = 0.38;
    const tet = buildVolumetricBellTetMesh(anatomy, spawnApexY, this.dropExtraY);
    this.bellTet = tet;
    this.bellForceBuf = new Float32Array(tet.vertexCount * 3);
    this.liveSimPositions = new Float32Array(tet.restPositions);
    this.liveBellCenterM.set(0, spawnApexY - tet.bellHeightM * 0.45, 0);

    // ── 1. VOLUMETRIC NEO-HOOKEAN JELLY BELL SOFT BODY ──
    const baseMat = this.resolveSoftBodyMaterial(sandbox.stiffnessPreset, sandbox.gravityMode);
    const bellBody = world.addSoftBody({
      positions: tet.tetPositions,
      tetrahedra: tet.tetrahedra,
      selfContact: false,
      fixInvertedRestTets: true,
      material: baseMat,
      label: 'samudra-volumetric-bell',
    });
    this.bellBody = bellBody;

    // Non-blocking triple-buffered readback stream for live tentacle/oral-arm rim anchoring
    this.bellReadbackStream = bellBody.createReadbackStream({ ringSize: 3 });

    // Soft apex suspension spring (holds JELLY gently centered in Underwater mode; 0 in Air Drop)
    const apexRestY = tet.restPositions[tet.apexOuterIdx * 3 + 1];
    this.apexSpring = world.addSpring({
      body: bellBody,
      vertices: tet.apexTopVertIndices,
      target: [0, apexRestY, 0],
      stiffness: isAirDrop ? 0 : 140,
      damping: 22,
      maxForce: 55,
    });

    // ── 2. BARYCENTRIC-EMBEDDED HIGH-RES TSL OUTER BELL + GLOWING INNER BULB ──
    const bellGeo = buildVisualOuterBellGeometry(anatomy, tet);
    const bellVisPos = new Float32Array(
      (bellGeo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array,
    );
    const bellEmbedding = computeBarycentricEmbedding(bellVisPos, tet.tetPositions, tet.tetrahedra);

    const bellMesh = new THREE.Mesh(bellGeo, materials.bellMat);
    bellMesh.renderOrder = 30;
    bellMesh.frustumCulled = false;
    this.bellGroup.add(bellMesh);
    this.bellMesh = bellMesh;

    const bellBinding = createThreeBinding({
      renderer: this.renderer as unknown as ThreeRendererLike,
      world,
      body: bellBody,
      mesh: bellMesh,
      embedding: bellEmbedding,
      normalMode: 'recompute', // Smooth C1 mirror-glaze normals across the curved crystal dome
      syncNormals: true,
    });
    this.bindings.push(bellBinding);

    const gonadGeo = buildVisualInnerBulbGeometry(anatomy, tet);
    const gonadVisPos = new Float32Array(
      (gonadGeo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array,
    );
    const gonadEmbedding = computeBarycentricEmbedding(gonadVisPos, tet.tetPositions, tet.tetrahedra);

    const gonadMesh = new THREE.Mesh(gonadGeo, materials.gonadMat);
    gonadMesh.renderOrder = 20;
    gonadMesh.frustumCulled = false;
    this.bellGroup.add(gonadMesh);
    this.gonadMesh = gonadMesh;

    const gonadBinding = createThreeBinding({
      renderer: this.renderer as unknown as ThreeRendererLike,
      world,
      body: bellBody,
      mesh: gonadMesh,
      embedding: gonadEmbedding,
      normalMode: 'cofactor',
      syncNormals: true,
    });
    this.bindings.push(gonadBinding);

    // ── 3. SILKY VERLET TENTACLES, ORAL CURTAINS & CENTRAL TAIL (Anchored to live NeDO rim!) ──
    const toSceneAnchor = (simIdx: number): AppendageAnchorSpec => {
      const sx = tet.restPositions[simIdx * 3] * NEDO_UNITS_PER_METER;
      const sy = tet.restPositions[simIdx * 3 + 1] * NEDO_UNITS_PER_METER + colliders.floorY;
      const sz = tet.restPositions[simIdx * 3 + 2] * NEDO_UNITS_PER_METER;
      const r = Math.hypot(sx, sz) || 1;
      return {
        position: [sx, sy, sz],
        simVertexIndex: simIdx,
        radialX: sx / r,
        radialZ: sz / r,
      };
    };

    const crownAnchors = tet.crownInnerIndices.map(toSceneAnchor);
    const marginAnchors = tet.marginInnerIndices.map(toSceneAnchor);
    const centerAnchor = toSceneAnchor(tet.apexInnerIdx);

    this.appendages = new VerletAppendages(
      anatomy,
      materials,
      crownAnchors,
      marginAnchors,
      centerAnchor,
    );
    this.rootGroup.add(this.appendages.group);

    // ── 4. ANALYTIC SANDBOX COLLIDERS (Floor y=0, Raised Ledge Box, Draggable Sphere) ──
    this.floorCollider = world.addCollider({
      type: 'plane',
      normal: [0, 1, 0],
      offset: 0,
      friction: 0.55,
      label: 'sandbox-floor',
    });

    const ledgePos = sceneToNedoVec(colliders.ledgeCenter, colliders.floorY);
    const ledgeHalf: Vec3Tuple = [
      colliders.ledgeHalfExtents[0] * NEDO_METERS_PER_UNIT,
      colliders.ledgeHalfExtents[1] * NEDO_METERS_PER_UNIT,
      colliders.ledgeHalfExtents[2] * NEDO_METERS_PER_UNIT,
    ];
    this.ledgeCollider = world.addCollider({
      type: 'box',
      center: ledgePos,
      halfExtents: ledgeHalf,
      friction: 0.6,
      label: 'sandbox-ledge',
    });

    const spherePos = sceneToNedoVec(colliders.sphereCenter, colliders.floorY);
    this.sphereCollider = world.addCollider({
      type: 'sphere',
      center: spherePos,
      radius: colliders.sphereRadius * NEDO_METERS_PER_UNIT,
      friction: 0.45,
      label: 'sandbox-sphere',
    });

    this.floorCollider.setEnabled(colliders.enabled);
    this.ledgeCollider.setEnabled(colliders.enabled);
    this.sphereCollider.setEnabled(colliders.enabled);

    // ── 5. SINGLE-ENCODER BATCHED GPU SYNC GROUP ──
    this.syncGroup = createThreeSyncGroup({
      renderer: this.renderer as unknown as ThreeRendererLike,
      world,
      bindings: this.bindings,
    });

    const stats = world.getStats();
    this.bindingMode = bellBinding.mode;
    this.backendTag =
      stats.backend === 'webgpu'
        ? `NeDO WebGPU (${stats.precision.toUpperCase()})`
        : 'NeDO (CPU Fallback)';
    this.validationSummary = `Volumetric ${tet.tetCount} tets (${(tet.bellRadiusM * 2).toFixed(2)}m) · 0 invalid`;
    this.needsInitialSync = true;
  }

  private resolveSoftBodyMaterial(
    preset: StiffnessPreset,
    gravityMode: SandboxControlsState['gravityMode'],
  ): SoftBodyMaterial {
    const base = VOLUMETRIC_STIFFNESS[preset];
    // Smooth viscous water damping underwater vs bouncy gelatin squish in Air Drop
    if (gravityMode === 'underwater') {
      return {
        ...base,
        dampingRate: 2.35,
        strainDamping: 0.005,
      };
    }
    return {
      ...base,
      dampingRate: 0.42,
      strainDamping: 0.0024,
    };
  }

  public step(
    dtSec: number,
    simTime: number,
    recipe: SpecimenRecipe,
    sandbox: SandboxControlsState,
    colliders: SandboxColliderState,
  ): SolverStepResult {
    const world = this.world;
    const bellBody = this.bellBody;
    const tet = this.bellTet;
    const syncGroup = this.syncGroup;

    if (!world || !bellBody || !tet || !syncGroup) {
      return {
        stepProgress: 1,
        contractPulse: 0,
        surgeY: 0,
        swimVelocity: 0,
        swimDistance: this.swimDistance,
        localPosScale: NEDO_UNITS_PER_METER,
        bellCenterY: 36,
        advanceMs: 0,
        substeps: 0,
      };
    }

    const hydro = recipe.hydrodynamics;
    this.applySandboxConfig(sandbox);

    const cyclePhase = simTime * (0.34 + hydro.pulseTempo * 0.22);
    const wave = asymmetricMedusaWave(cyclePhase);
    this.contractPulse = wave.contraction;

    const pulsePower = sandbox.sandboxMode ? sandbox.pulseStrength : hydro.strokePower;
    const expansion = sandbox.sandboxMode ? sandbox.bellExpansion : 0.35;
    const isAirDrop = sandbox.sandboxMode && sandbox.gravityMode === 'airDrop';

    // Integrate pelagic stream speed for ocean plankton motion
    const jetThrust = isAirDrop ? 0 : wave.powerRate * (22 + pulsePower * 34);
    const ambientCruise = isAirDrop ? 1.2 : 5.5 + pulsePower * 4.5;
    this.swimVelocity += (jetThrust - (this.swimVelocity - ambientCruise) * 2.1) * dtSec;
    this.swimVelocity = Math.max(0.5, Math.min(42, this.swimVelocity));
    if (hydro.playing) {
      this.swimDistance += this.swimVelocity * dtSec;
    }

    const surgeTargetM = isAirDrop ? 0 : (this.swimVelocity - (ambientCruise + 5.0)) * 0.0045;
    this.surgeY += (surgeTargetM * NEDO_UNITS_PER_METER - this.surgeY) * 0.14;

    // ── APPLY CLEAN HARMONIC NEO-HOOKEAN SWIMMING & PARACHUTE DOME FORCES ──
    if (hydro.playing) {
      if (this.apexSpring) {
        if (isAirDrop) {
          this.apexSpring.setStiffness(0);
        } else {
          const restApexY = tet.restPositions[tet.apexOuterIdx * 3 + 1];
          const bobY = restApexY + (wave.contraction - 0.42) * 0.075 * pulsePower + surgeTargetM;
          this.apexSpring.setTarget([0, bobY, 0]);
          this.apexSpring.setStiffness(135 + pulsePower * 45);
          this.apexSpring.setDamping(24);
        }
      }

      // Scale force gently with stiffness so firmGel/canvas still visibly breathe without exploding jelly!
      const modulusScale = Math.sqrt(
        (VOLUMETRIC_STIFFNESS[sandbox.stiffnessPreset].youngModulus ?? 30_000) / 30_000,
      );
      const f = this.bellForceBuf;
      const n = tet.vertexCount;

      // Total volumetric bell mass is ~12-18 kg (0.7m water-density jelly dome), so per-vertex forces
      // are smooth, well-conditioned Newton values!
      // Power contraction squeezes lower rim inward -> then relaxes so Neo-Hookean jelly naturally rebounds!
      const squeezeStrength = Math.max(0, wave.contraction - 0.32) * pulsePower * 0.42 * modulusScale;
      const parachuteExpand = expansion * 0.28 * modulusScale;
      // In Air Drop, `bellExpansion` acts as upward parachute canopy air resistance (up to ~65% of weight)
      const canopyDragUp = isAirDrop ? expansion * 0.24 : wave.powerRate * pulsePower * 0.12;

      for (let i = 0; i < n; i++) {
        const yFrac = tet.simYFrac[i];
        const rx = tet.simRadialDirX[i];
        const rz = tet.simRadialDirZ[i];

        // Traveling peristaltic squeeze focused on the lower flexible bell margin (yFrac > 0.35)
        const localWave = asymmetricMedusaWave(cyclePhase - yFrac * 0.18);
        const rimMask = Math.pow(Math.max(0, (yFrac - 0.28) / 0.72), 1.4);
        const localSqueeze = Math.max(0, localWave.contraction - 0.32) * pulsePower * 0.48 * modulusScale;

        const radialF = (-localSqueeze * rimMask + parachuteExpand * (0.25 + 0.75 * rimMask));
        let fx = rx * radialF;
        let fy = canopyDragUp * (1.0 - yFrac * 0.55) + squeezeStrength * 0.08 * (1.0 - yFrac);
        let fz = rz * radialF;

        // Interactive cursor fluid wake on the volumetric bell
        if (this.cursorActive) {
          const rIdx = i * 3;
          const dx = this.liveSimPositions[rIdx] - this.cursorNedoPos.x;
          const dy = this.liveSimPositions[rIdx + 1] - this.cursorNedoPos.y;
          const dz = this.liveSimPositions[rIdx + 2] - this.cursorNedoPos.z;
          const dSq = dx * dx + dy * dy + dz * dz;
          if (dSq < 0.36) {
            const falloff = 1 - Math.sqrt(dSq) / 0.6;
            const push = falloff * falloff * 1.4;
            fx += this.cursorNedoVel.x * push;
            fy += this.cursorNedoVel.y * push;
            fz += this.cursorNedoVel.z * push;
          }
        }

        const ix = i * 3;
        f[ix] = fx;
        f[ix + 1] = fy;
        f[ix + 2] = fz;
      }
      bellBody.setExternalForces(f);
    }

    // ── STEP NEDO WEBGPU SOFT BODY + ZERO-READBACK GPU SKINNING IN 1 COMMAND BUFFER ──
    const t0 = performance.now();
    let substeps = 0;
    if (hydro.playing) {
      const clampedDt = Math.min(0.033, Math.max(0.001, dtSec));
      substeps = syncGroup.advanceAndSync(clampedDt);
      if (substeps === 0 && this.needsInitialSync) {
        syncGroup.sync();
        this.needsInitialSync = false;
      } else if (substeps > 0) {
        this.needsInitialSync = false;
      }
    } else if (this.needsInitialSync) {
      syncGroup.sync();
      this.needsInitialSync = false;
    }
    this.lastAdvanceMs = performance.now() - t0;
    this.lastSubsteps = substeps;

    // ── NON-BLOCKING GPU READBACK -> ANCHOR SILKY VERLET TENTACLES & ORAL ARMS TO LIVE BELL RIM ──
    if (this.bellReadbackStream) {
      this.bellReadbackStream.scheduleReadback();
      if (this.bellReadbackStream.consumeLatest(this.liveSimPositions)) {
        // Compute live bell centroid for TSL radial canal centering & radial offset vectors
        let cx = 0;
        let cy = 0;
        let cz = 0;
        const n = tet.vertexCount;
        for (let i = 0; i < n; i++) {
          cx += this.liveSimPositions[i * 3];
          cy += this.liveSimPositions[i * 3 + 1];
          cz += this.liveSimPositions[i * 3 + 2];
        }
        if (n > 0 && Number.isFinite(cx) && Number.isFinite(cy) && Number.isFinite(cz)) {
          this.liveBellCenterM.set(cx / n, cy / n, cz / n);
        }
      }
    }

    if (this.appendages) {
      this.appendages.syncAnchorsFromBell(
        this.liveSimPositions,
        NEDO_UNITS_PER_METER,
        this.currentFloorY,
        this.liveBellCenterM.x * NEDO_UNITS_PER_METER,
        this.liveBellCenterM.z * NEDO_UNITS_PER_METER,
      );
      this.appendages.applyCursorWake(this.cursorScenePos, this.cursorSceneVel, this.cursorActive);
      this.appendages.step(dtSec, simTime, hydro.playing, this.swimVelocity, sandbox, colliders);
    }

    return {
      stepProgress: 1.0,
      contractPulse: this.contractPulse,
      surgeY: this.surgeY,
      swimVelocity: this.swimVelocity,
      swimDistance: this.swimDistance,
      localPosScale: NEDO_UNITS_PER_METER,
      bellCenterY: this.liveBellCenterM.y * NEDO_UNITS_PER_METER,
      advanceMs: this.lastAdvanceMs,
      substeps,
    };
  }

  public updateColliders(colliders: SandboxColliderState): void {
    if (!this.world) return;
    this.currentFloorY = colliders.floorY;
    this.bellGroup.position.set(0, colliders.floorY, 0);

    if (this.floorCollider) {
      this.floorCollider.setEnabled(colliders.enabled);
    }
    if (this.ledgeCollider) {
      this.ledgeCollider.setEnabled(colliders.enabled);
      this.ledgeCollider.setTransform(sceneToNedoVec(colliders.ledgeCenter, colliders.floorY));
    }
    if (this.sphereCollider) {
      this.sphereCollider.setEnabled(colliders.enabled);
      this.sphereCollider.setTransform(sceneToNedoVec(colliders.sphereCenter, colliders.floorY));
    }
    if (colliders.enabled) {
      this.world.wakeAll();
    }
  }

  public applySandboxConfig(sandbox: SandboxControlsState): void {
    if (!this.world || !this.bellBody) return;

    const gravityChanged = sandbox.gravityMode !== this.currentGravityMode;
    const stiffnessChanged = sandbox.stiffnessPreset !== this.currentStiffness;

    if (gravityChanged) {
      this.currentGravityMode = sandbox.gravityMode;
      const g: Vec3Tuple = sandbox.gravityMode === 'airDrop' ? [0, -9.81, 0] : [0, 0, 0];
      this.world.setGravity(g);
      if (this.apexSpring) {
        this.apexSpring.setStiffness(sandbox.gravityMode === 'airDrop' ? 0 : 140);
      }
    }

    if (stiffnessChanged) {
      this.currentStiffness = sandbox.stiffnessPreset;
    }

    if (gravityChanged || stiffnessChanged) {
      this.bellBody.setMaterial(
        this.resolveSoftBodyMaterial(sandbox.stiffnessPreset, sandbox.gravityMode),
      );
      this.world.wakeAll();
    }
  }

  public resetDrop(colliders: SandboxColliderState, sandbox: SandboxControlsState): void {
    if (!this.world || !this.bellBody || !this.bellTet) return;
    const useDropHeight = sandbox.gravityMode === 'airDrop';
    const targetPos = useDropHeight ? this.bellTet.dropPositions : this.bellTet.restPositions;
    this.bellBody.reset(targetPos, new Float32Array(targetPos.length));
    this.liveSimPositions.set(targetPos);

    if (this.appendages) {
      const offsetSceneY = useDropHeight ? this.dropExtraY * NEDO_UNITS_PER_METER : 0;
      this.appendages.resetWithOffset(offsetSceneY);
    }

    this.updateColliders(colliders);
    this.applySandboxConfig(sandbox);
    this.world.wakeAll();
    this.needsInitialSync = true;
  }

  public applyCursorWake(pos: THREE.Vector3, vel: THREE.Vector3, active: boolean): void {
    this.cursorActive = active;
    if (active) {
      this.cursorScenePos.copy(pos);
      this.cursorSceneVel.copy(vel);
      this.cursorNedoPos.set(
        pos.x * NEDO_METERS_PER_UNIT,
        (pos.y - this.currentFloorY) * NEDO_METERS_PER_UNIT,
        pos.z * NEDO_METERS_PER_UNIT,
      );
      this.cursorNedoVel.copy(vel).multiplyScalar(NEDO_METERS_PER_UNIT);
    }
  }

  public getFramingBox(out: THREE.Box3): boolean {
    out.makeEmpty();
    out.min.set(-34, this.currentFloorY, -28);
    out.max.set(44, this.currentFloorY + 76, 28);
    return true;
  }

  public getMetrics(): Omit<SolverMetrics, 'fps'> {
    const stats = this.world?.getStats();
    return {
      advanceMs: this.lastAdvanceMs,
      substeps: this.lastSubsteps,
      solverKind: 'nedo',
      backendTag: this.backendTag,
      bindingMode: this.bindingMode,
      vertexCount: stats?.vertexCount ?? 0,
      validationSummary: this.validationSummary,
    };
  }

  private cleanupSimulation(): void {
    this.bellReadbackStream?.dispose();
    this.bellReadbackStream = null;

    this.syncGroup?.dispose();
    this.syncGroup = null;

    for (const b of this.bindings) b.dispose();
    this.bindings = [];

    const disposeMesh = (m: THREE.Mesh | null) => {
      if (!m) return;
      this.bellGroup.remove(m);
      m.geometry.dispose();
    };
    disposeMesh(this.bellMesh);
    disposeMesh(this.gonadMesh);

    if (this.appendages) {
      this.rootGroup.remove(this.appendages.group);
      this.appendages.dispose();
      this.appendages = null;
    }

    this.bellMesh = null;
    this.gonadMesh = null;
    this.bellBody = null;
    this.bellTet = null;
    this.apexSpring = null;
    this.floorCollider = null;
    this.ledgeCollider = null;
    this.sphereCollider = null;

    if (this.world) {
      this.world.dispose();
      this.world = null;
    }
  }

  public dispose(): void {
    this.isDisposed = true;
    this.cleanupSimulation();
  }
}
