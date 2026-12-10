import * as THREE from 'three/webgpu';
import {
  ClothPresets,
  MeshValidationError,
  SoftBodyPresets,
  computeBarycentricEmbedding,
  createTetSphere,
  createWorld,
  probeCapabilities,
  validateClothMesh,
  validateTetMesh,
  weldSurfaceMesh,
  type ClothBody,
  type ClothMaterial,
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

interface BellSimMetadata {
  apexSimIndex: number;
  simVertexCount: number;
  simYFrac: Float32Array;
  simAngle: Float32Array;
  simRadialDirX: Float32Array;
  simRadialDirZ: Float32Array;
  marginSimIndices: number[];
  crownSimIndices: number[];
  restPositions: Float32Array;
  dropPositions: Float32Array;
}

interface StripBodyRecord {
  body: ClothBody;
  mesh: THREE.Mesh;
  binding: ThreeBinding;
  restPositions: Float32Array;
  dropPositions: Float32Array;
  forceBuffer: Float32Array;
  phase: number;
  rows: number;
  cols: number;
}

const STIFFNESS_TABLE: Record<
  StiffnessPreset,
  {
    bell: Partial<ClothMaterial>;
    appendage: Partial<ClothMaterial>;
    gonad: Partial<SoftBodyMaterial>;
  }
> = {
  jelly: {
    bell: {
      density: 0.24,
      triKe: 14,
      triKa: 28,
      edgeKe: 0.0014,
      friction: 0.45,
      clothFriction: 0.35,
      dampingRate: 0.55,
      strainDamping: 0.002,
    },
    appendage: {
      density: 0.14,
      triKe: 9,
      triKa: 18,
      edgeKe: 0.00025,
      friction: 0.4,
      clothFriction: 0.3,
      dampingRate: 0.65,
      strainDamping: 0.0015,
    },
    gonad: {
      ...SoftBodyPresets.jelly,
      dampingRate: 0.55,
      strainDamping: 0.002,
    },
  },
  silk: {
    bell: {
      ...ClothPresets.silk,
      dampingRate: 0.42,
      strainDamping: 0.0012,
    },
    appendage: {
      ...ClothPresets.silk,
      density: 0.09,
      edgeKe: 0.00008,
      dampingRate: 0.5,
      strainDamping: 0.001,
    },
    gonad: {
      ...SoftBodyPresets.foam,
      density: 650,
      youngModulus: 18_000,
      poissonRatio: 0.38,
      dampingRate: 0.7,
      strainDamping: 0.002,
    },
  },
  firmGel: {
    bell: {
      density: 0.38,
      triKe: 32,
      triKa: 64,
      edgeKe: 0.0045,
      friction: 0.55,
      clothFriction: 0.5,
      dampingRate: 0.48,
      strainDamping: 0.0025,
    },
    appendage: {
      density: 0.22,
      triKe: 18,
      triKa: 36,
      edgeKe: 0.0008,
      friction: 0.5,
      clothFriction: 0.45,
      dampingRate: 0.55,
      strainDamping: 0.002,
    },
    gonad: {
      ...SoftBodyPresets.firmGel,
      dampingRate: 0.45,
      strainDamping: 0.002,
    },
  },
  canvas: {
    bell: {
      ...ClothPresets.canvas,
      density: 0.55,
      triKe: 55,
      triKa: 110,
      edgeKe: 0.0085,
      dampingRate: 0.55,
      strainDamping: 0.003,
    },
    appendage: {
      ...ClothPresets.denim,
      dampingRate: 0.6,
      strainDamping: 0.0025,
    },
    gonad: {
      ...SoftBodyPresets.firmGel,
      youngModulus: 480_000,
      dampingRate: 0.4,
      strainDamping: 0.0025,
    },
  },
};

function assertValidMesh(report: MeshValidationReport, label: string): void {
  if (!report.valid) {
    throw new MeshValidationError(
      `${label} failed mesh validation (${report.issues.length} issue(s))`,
      report.issues,
    );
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
 * Build a clean manifold sculptural Samudra bell mesh in SI meters (y = 0 is floor plane),
 * weld its UV seam via `weldSurfaceMesh()`, and verify zero degenerate triangles via `validateClothMesh()`.
 */
function buildValidatedSamudraBellCloth(
  anatomy: AnatomyConfig,
  spawnApexY: number,
  dropExtraY: number,
): {
  renderPositions: Float32Array;
  renderUvs: Float32Array;
  renderTriangles: Uint32Array;
  welded: ReturnType<typeof weldSurfaceMesh>;
  meta: BellSimMetadata;
} {
  const segments = 28;
  const rings = 13;
  const R = anatomy.bellRadius * NEDO_METERS_PER_UNIT;
  const H = anatomy.bellHeight * NEDO_METERS_PER_UNIT;
  const lappets = Math.max(4, Math.round(anatomy.lappetCount));
  const lappetDepth = anatomy.lappetDepth;

  // Render vertices: 1 apex vertex (idx 0) + `rings` concentric rings of `segments + 1` vertices (UV seam kept intact!)
  const cols = segments + 1;
  const renderVertCount = 1 + rings * cols;
  const renderPositions = new Float32Array(renderVertCount * 3);
  const renderUvs = new Float32Array(renderVertCount * 2);

  // Apex vertex at (0, spawnApexY, 0)
  const apexEval = evalBellPoint(anatomy.bellVariant, 0.001, 0, R, H, lappets, lappetDepth);
  const apexTopOffset = apexEval.y;
  renderPositions[0] = 0;
  renderPositions[1] = spawnApexY;
  renderPositions[2] = 0;
  renderUvs[0] = 0.5;
  renderUvs[1] = 0.0;

  for (let r = 1; r <= rings; r++) {
    // Non-zero first ring (t >= 0.09) prevents tiny near-degenerate slivers around the apex
    const t = 0.09 + ((r - 1) / (rings - 1)) * 0.91;
    for (let s = 0; s < cols; s++) {
      const u = s / segments;
      const ang = (s % segments) * ((Math.PI * 2) / segments);
      const pt = evalBellPoint(anatomy.bellVariant, t, ang, R, H, lappets, lappetDepth);
      const rad = Math.max(0.025, pt.r);
      const y = spawnApexY + (pt.y - apexTopOffset);
      const vIdx = 1 + (r - 1) * cols + s;
      renderPositions[vIdx * 3] = Math.cos(ang) * rad;
      renderPositions[vIdx * 3 + 1] = y;
      renderPositions[vIdx * 3 + 2] = Math.sin(ang) * rad;
      renderUvs[vIdx * 2] = u;
      renderUvs[vIdx * 2 + 1] = t;
    }
  }

  const tris: number[] = [];
  // Apex fan (ring 1)
  for (let s = 0; s < segments; s++) {
    const b = 1 + s;
    const c = 1 + s + 1;
    tris.push(0, c, b);
  }
  // Ring quads
  for (let r = 1; r < rings; r++) {
    const rowA = 1 + (r - 1) * cols;
    const rowB = 1 + r * cols;
    for (let s = 0; s < segments; s++) {
      const a = rowA + s;
      const b = rowA + s + 1;
      const d = rowB + s;
      const e = rowB + s + 1;
      tris.push(a, b, e, a, e, d);
    }
  }

  const renderTriangles = new Uint32Array(tris);
  const welded = weldSurfaceMesh(renderPositions, renderTriangles, 1e-5);
  const report = validateClothMesh(welded.simPositions, welded.simTriangles);
  assertValidMesh(report, 'SamudraBellCloth');

  // Map per-sim-vertex cylindrical coordinates for smooth swimming wave forces
  const simCount = welded.simVertexCount;
  const simYFrac = new Float32Array(simCount);
  const simAngle = new Float32Array(simCount);
  const simRadialDirX = new Float32Array(simCount);
  const simRadialDirZ = new Float32Array(simCount);

  for (let rv = 0; rv < renderVertCount; rv++) {
    const sv = welded.renderToSim[rv];
    simYFrac[sv] = renderUvs[rv * 2 + 1];
    const x = welded.simPositions[sv * 3];
    const z = welded.simPositions[sv * 3 + 2];
    const rad = Math.hypot(x, z);
    simAngle[sv] = Math.atan2(z, x);
    if (rad > 1e-4) {
      simRadialDirX[sv] = x / rad;
      simRadialDirZ[sv] = z / rad;
    }
  }

  const marginRowStart = 1 + (rings - 1) * cols;
  const crownRowStart = 1 + 2 * cols;
  const marginSimIndices: number[] = [];
  const crownSimIndices: number[] = [];
  for (let s = 0; s < segments; s++) {
    marginSimIndices.push(welded.renderToSim[marginRowStart + s]);
    crownSimIndices.push(welded.renderToSim[crownRowStart + s]);
  }

  const apexSimIndex = welded.renderToSim[0];
  const restPositions = new Float32Array(welded.simPositions);
  const dropPositions = offsetPackedPositions(restPositions, 0, dropExtraY, 0);

  return {
    renderPositions,
    renderUvs,
    renderTriangles,
    welded,
    meta: {
      apexSimIndex,
      simVertexCount: simCount,
      simYFrac,
      simAngle,
      simRadialDirX,
      simRadialDirZ,
      marginSimIndices,
      crownSimIndices,
      restPositions,
      dropPositions,
    },
  };
}

/**
 * Build a validated cloth ribbon strip (used for both ruffled oral silk curtains & marginal tentacles).
 */
function buildValidatedRibbonStrip(
  rootPos: Vec3Tuple,
  radialDir: readonly [number, number],
  lengthM: number,
  topHalfWidthM: number,
  tipHalfWidthM: number,
  rows: number,
  cols: number,
  phase: number,
  curveAmp: number,
): {
  positions: Float32Array;
  uvs: Float32Array;
  triangles: Uint32Array;
} {
  const vertCount = rows * cols;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  const rx = radialDir[0];
  const rz = radialDir[1];
  const tx = -rz;
  const tz = rx;

  for (let r = 0; r < rows; r++) {
    const v = r / (rows - 1);
    const halfW = Math.max(0.008, topHalfWidthM * (1 - v) + tipHalfWidthM * v);
    const sway = Math.sin(v * Math.PI * 1.6 + phase) * curveAmp * v;
    const radOut = Math.sin(v * Math.PI * 1.2 + phase * 0.5) * curveAmp * 0.45 * v;
    const cy = rootPos[1] - v * lengthM;
    const cx = rootPos[0] + rx * radOut + tx * sway;
    const cz = rootPos[2] + rz * radOut + tz * sway;

    for (let c = 0; c < cols; c++) {
      const u = c / (cols - 1);
      const s = u * 2 - 1;
      const idx = r * cols + c;
      positions[idx * 3] = cx + tx * (s * halfW);
      positions[idx * 3 + 1] = cy;
      positions[idx * 3 + 2] = cz + tz * (s * halfW);
      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  const tris: number[] = [];
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c;
      const b = a + 1;
      const d = (r + 1) * cols + c;
      const e = d + 1;
      tris.push(a, b, e, a, e, d);
    }
  }
  const triangles = new Uint32Array(tris);
  const report = validateClothMesh(positions, triangles);
  assertValidMesh(report, 'SamudraRibbonStrip');

  return { positions, uvs, triangles };
}

/**
 * Build a smooth 4-fold visual gonad clover geometry embedded inside a NeDO volumetric tetrahedral sphere.
 */
function buildVisualGonadGeometry(center: Vec3Tuple, radiusM: number): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(radiusM * 0.86, 20, 14);
  const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < posAttr.count; i++) {
    const vx = posAttr.getX(i);
    const vy = posAttr.getY(i);
    const vz = posAttr.getZ(i);
    const ang = Math.atan2(vz, vx);
    const lobe = 0.82 + 0.22 * Math.cos(ang * 4);
    posAttr.setXYZ(
      i,
      center[0] + vx * lobe,
      center[1] + vy * 0.85,
      center[2] + vz * lobe,
    );
  }
  geo.setAttribute('positionPrev', new THREE.BufferAttribute(new Float32Array(posAttr.array), 3));
  geo.computeVertexNormals();
  return geo;
}

/**
 * NeDOSolver — WebGPU-native deformable physics solver powered by `nedo-web-sim@0.5.0`.
 *
 * - Shares Three.js `WebGPURenderer`'s `GPUDevice` via `getWebGPUDevice(renderer)` (`precision: 'auto'`)
 * - Zero-CPU-readback GPU-to-GPU sync via `createThreeBinding()` + single-submit `createThreeSyncGroup()`
 * - Runs `weldSurfaceMesh()` + `validateClothMesh()` on the Samudra bell shell (preserving TSL UVs via `renderToSim`)
 * - Embeds the visual gonad clover inside a volumetric `SoftBody` tet cage via `computeBarycentricEmbedding()`
 * - Stitches oral silk curtains & marginal tentacle strips via `world.addStitch()`
 * - Drives signature jellyfish jet propulsion, buoyancy, Parachute Dome air-drag, and analytic collider contacts
 */
export class NeDOSolver implements IJellyfishSolver {
  public readonly kind = 'nedo' as const;
  public readonly rootGroup = new THREE.Group();
  public bellMesh: THREE.Mesh | null = null;
  public xrayLines: THREE.LineSegments | null = null;

  private renderer: THREE.WebGPURenderer;
  private world: World | null = null;
  private syncGroup: ThreeSyncGroup | null = null;
  private bindings: ThreeBinding[] = [];

  private bellBody: ClothBody | null = null;
  private bellMeta: BellSimMetadata | null = null;
  private bellForceBuf: Float32Array = new Float32Array(0);
  private apexSpring: SpringHandle | null = null;

  private gonadBody: SoftBody | null = null;
  private gonadMesh: THREE.Mesh | null = null;
  private gonadRestPos: Float32Array = new Float32Array(0);
  private gonadDropPos: Float32Array = new Float32Array(0);

  private oralRecords: StripBodyRecord[] = [];
  private tentacleRecords: StripBodyRecord[] = [];

  private floorCollider: Collider | null = null;
  private ledgeCollider: Collider | null = null;
  private sphereCollider: Collider | null = null;

  private spawnApexY = 1.62;
  private dropExtraY = 0.56;
  private currentFloorY = SANDBOX_FLOOR_Y;
  private lastAdvanceMs = 0;
  private lastSubsteps = 0;
  private swimVelocity = 12;
  private swimDistance = 0;
  private surgeY = 0;
  private contractPulse = 0;
  private currentGravityMode: SandboxControlsState['gravityMode'] = 'underwater';
  private currentStiffness: StiffnessPreset = 'jelly';
  private validationSummary = 'Validated · 0 degenerate';
  private backendTag = 'NeDO (WebGPU)';
  private bindingMode = 'webgpu-direct';

  private cursorActive = false;
  private cursorNedoPos = new THREE.Vector3();
  private cursorNedoVel = new THREE.Vector3();

  private needsInitialSync = true;
  private isDisposed = false;

  constructor(renderer: THREE.WebGPURenderer) {
    this.renderer = renderer;
    // Scale SI meters (1 m) -> Samudra scene units (40 units) with floor at y = 0 m -> y = SANDBOX_FLOOR_Y
    this.rootGroup.scale.setScalar(NEDO_UNITS_PER_METER);
    this.rootGroup.position.set(0, SANDBOX_FLOOR_Y, 0);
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
    this.rootGroup.position.set(0, colliders.floorY, 0);
    this.currentGravityMode = sandbox.gravityMode;
    this.currentStiffness = sandbox.stiffnessPreset;

    const sharedDevice = getWebGPUDevice(this.renderer as unknown as ThreeRendererLike);
    const caps = await probeCapabilities();
    if (this.isDisposed) return;

    const useCpuRef = !sharedDevice && !caps.webgpu;
    const initialGravity: Vec3Tuple =
      sandbox.gravityMode === 'airDrop' ? [0, -9.81, 0] : [0, 0, 0];

    const world = await createWorld({
      device: sharedDevice,
      backend: useCpuRef ? 'cpu-ref' : 'webgpu',
      precision: 'auto',
      gravity: initialGravity,
      fixedDt: useCpuRef ? 1 / 120 : 1 / 240,
      maxSubsteps: useCpuRef ? 2 : 4,
      solverIterations: useCpuRef ? 2 : 5,
      contact: {
        dat: true,
        datGamma: 0.85,
        selfContact: !useCpuRef,
        refreshMode: 'substep',
        tetInversionGuard: true,
        analyticSurfaceContact: true,
        queryRadius: 0.028,
        clothContactRadius: 0.005,
        bodyContactRadius: 0.008,
        restExclusionRadius: 0.016,
      },
      preloadPipelines: useCpuRef
        ? undefined
        : ['cloth', 'tet', 'selfContact', 'skinning', 'analyticSurface'],
    });
    if (this.isDisposed) {
      world.dispose();
      return;
    }
    this.world = world;

    const stiffness = STIFFNESS_TABLE[sandbox.stiffnessPreset];
    const R = anatomy.bellRadius * NEDO_METERS_PER_UNIT;
    const H = anatomy.bellHeight * NEDO_METERS_PER_UNIT;
    // Start comfortably above the sphere (top ~0.86 m) and ledge (top ~0.65 m)
    this.spawnApexY = Math.max(1.52, 1.15 + H * 0.95);
    this.dropExtraY = 0.48;

    // ── 1. WELDED & VALIDATED SAMUDRA BELL SHELL (ClothBody + renderToSim UV preservation) ──
    const bellData = buildValidatedSamudraBellCloth(anatomy, this.spawnApexY, this.dropExtraY);
    this.bellMeta = bellData.meta;
    this.bellForceBuf = new Float32Array(bellData.meta.simVertexCount * 3);

    const bellBody = world.addCloth({
      positions: bellData.welded.simPositions,
      triangles: bellData.welded.simTriangles,
      preserveRestCurvature: true,
      selfContact: !useCpuRef,
      material: stiffness.bell,
      label: 'samudra-bell',
    });
    this.bellBody = bellBody;

    const bellGeo = new THREE.BufferGeometry();
    bellGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(bellData.renderPositions), 3));
    bellGeo.setAttribute(
      'positionPrev',
      new THREE.BufferAttribute(new Float32Array(bellData.renderPositions), 3),
    );
    bellGeo.setAttribute('uv', new THREE.BufferAttribute(bellData.renderUvs, 2));
    bellGeo.setIndex(new THREE.BufferAttribute(bellData.renderTriangles, 1));
    bellGeo.computeVertexNormals();

    const bellMesh = new THREE.Mesh(bellGeo, materials.bellMat);
    bellMesh.renderOrder = 30;
    bellMesh.frustumCulled = false;
    this.rootGroup.add(bellMesh);
    this.bellMesh = bellMesh;

    const bellBinding = createThreeBinding({
      renderer: this.renderer as unknown as ThreeRendererLike,
      world,
      body: bellBody,
      mesh: bellMesh,
      renderToSim: bellData.welded.renderToSim,
      syncNormals: true,
    });
    this.bindings.push(bellBinding);

    // Soft apex suspension spring (active in Underwater mode, released in Air Drop mode)
    const apexY = bellData.meta.restPositions[bellData.meta.apexSimIndex * 3 + 1];
    this.apexSpring = world.addSpring({
      body: bellBody,
      vertexIndex: bellData.meta.apexSimIndex,
      target: [0, apexY, 0],
      stiffness: sandbox.gravityMode === 'airDrop' ? 0 : 42,
      damping: 4.5,
      maxForce: 22,
    });

    // ── 2. VOLUMETRIC TETRAHEDRAL GONAD CORE (SoftBodyPresets.jelly + computeBarycentricEmbedding) ──
    const gonadRadius = Math.max(0.08, Math.min(R * 0.38, R * 0.32 * anatomy.gonadFullness));
    const gonadCenterY = this.spawnApexY - H * 0.36;
    const tetCage = createTetSphere({
      radius: gonadRadius,
      resolution: 2,
      center: [0, gonadCenterY, 0],
    });
    const tetReport = validateTetMesh(tetCage.positions, tetCage.tetrahedra);
    assertValidMesh(tetReport, 'SamudraGonadTet');

    const gonadGeo = buildVisualGonadGeometry([0, gonadCenterY, 0], gonadRadius);
    const gonadVisPositions = new Float32Array(
      (gonadGeo.getAttribute('position') as THREE.BufferAttribute).array as Float32Array,
    );
    const gonadEmbedding = computeBarycentricEmbedding(
      gonadVisPositions,
      tetCage.positions,
      tetCage.tetrahedra,
    );

    const gonadBody = world.addSoftBody({
      positions: tetCage.positions,
      tetrahedra: tetCage.tetrahedra,
      selfContact: false,
      fixInvertedRestTets: true,
      material: stiffness.gonad,
      label: 'samudra-gonad-core',
    });
    this.gonadBody = gonadBody;
    this.gonadRestPos = new Float32Array(tetCage.positions);
    this.gonadDropPos = offsetPackedPositions(this.gonadRestPos, 0, this.dropExtraY, 0);

    const gonadMesh = new THREE.Mesh(gonadGeo, materials.gonadMat);
    gonadMesh.renderOrder = 20;
    gonadMesh.frustumCulled = false;
    this.rootGroup.add(gonadMesh);
    this.gonadMesh = gonadMesh;

    const gonadBinding = createThreeBinding({
      renderer: this.renderer as unknown as ThreeRendererLike,
      world,
      body: gonadBody,
      mesh: gonadMesh,
      embedding: gonadEmbedding,
      normalMode: 'cofactor',
      syncNormals: true,
    });
    this.bindings.push(gonadBinding);

    // Stitch top vertices of the volumetric tet core cleanly to the upper crown of the bell!
    let topTetIdx = 0;
    let maxTetY = -Infinity;
    for (let i = 0; i < tetCage.positions.length / 3; i++) {
      if (tetCage.positions[i * 3 + 1] > maxTetY) {
        maxTetY = tetCage.positions[i * 3 + 1];
        topTetIdx = i;
      }
    }
    world.addStitch({
      bodyA: gonadBody,
      vertexA: topTetIdx,
      bodyB: bellBody,
      edgeVertexB0: bellData.meta.apexSimIndex,
      edgeVertexB1: bellData.meta.crownSimIndices[0],
      ratio: 0.15,
      stiffness: 1800,
    });
    // Stabilize gonad inside crown with 3 radial stitches
    for (let k = 0; k < 3; k++) {
      const crownIdx = bellData.meta.crownSimIndices[Math.floor((k / 3) * bellData.meta.crownSimIndices.length)];
      const cx = bellData.welded.simPositions[crownIdx * 3];
      const cy = bellData.welded.simPositions[crownIdx * 3 + 1];
      const cz = bellData.welded.simPositions[crownIdx * 3 + 2];
      let bestTetV = 0;
      let bestDist = Infinity;
      for (let v = 0; v < tetCage.positions.length / 3; v++) {
        const d = Math.hypot(
          tetCage.positions[v * 3] - cx,
          tetCage.positions[v * 3 + 1] - cy,
          tetCage.positions[v * 3 + 2] - cz,
        );
        if (d < bestDist) {
          bestDist = d;
          bestTetV = v;
        }
      }
      world.addStitch({
        bodyA: gonadBody,
        vertexA: bestTetV,
        bodyB: bellBody,
        edgeVertexB0: crownIdx,
        edgeVertexB1: bellData.meta.apexSimIndex,
        ratio: 0.2,
        stiffness: 1200,
      });
    }

    // ── 3. STITCHED ORAL SILK CURTAIN STRIPS ──
    const oralCount = Math.min(4, Math.max(2, Math.round(anatomy.oralArmCount)));
    const oralLenM = Math.min(0.95, Math.max(0.45, anatomy.oralArmLength * NEDO_METERS_PER_UNIT * 0.78));
    const crownIndices = bellData.meta.crownSimIndices;
    for (let a = 0; a < oralCount; a++) {
      const crownSlot = Math.floor((a / oralCount) * crownIndices.length);
      const b0 = crownIndices[crownSlot];
      const b1 = crownIndices[(crownSlot + 1) % crownIndices.length];
      const bx = bellData.welded.simPositions[b0 * 3];
      const by = bellData.welded.simPositions[b0 * 3 + 1] - 0.03;
      const bz = bellData.welded.simPositions[b0 * 3 + 2];
      const rad = Math.hypot(bx, bz) || 1;
      const rows = 10;
      const cols = 3;
      const strip = buildValidatedRibbonStrip(
        [bx * 0.72, by, bz * 0.72],
        [bx / rad, bz / rad],
        oralLenM,
        0.075,
        0.022,
        rows,
        cols,
        a * 1.57,
        0.055,
      );

      const oralBody = world.addCloth({
        positions: strip.positions,
        triangles: strip.triangles,
        selfContact: false,
        material: stiffness.appendage,
        label: `samudra-oral-${a}`,
      });

      const oralGeo = new THREE.BufferGeometry();
      oralGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(strip.positions), 3));
      oralGeo.setAttribute(
        'positionPrev',
        new THREE.BufferAttribute(new Float32Array(strip.positions), 3),
      );
      oralGeo.setAttribute('uv', new THREE.BufferAttribute(strip.uvs, 2));
      oralGeo.setIndex(new THREE.BufferAttribute(strip.triangles, 1));
      oralGeo.computeVertexNormals();

      const oralMesh = new THREE.Mesh(oralGeo, materials.curtainMat);
      oralMesh.renderOrder = 15;
      oralMesh.frustumCulled = false;
      this.rootGroup.add(oralMesh);

      const binding = createThreeBinding({
        renderer: this.renderer as unknown as ThreeRendererLike,
        world,
        body: oralBody,
        mesh: oralMesh,
        syncNormals: true,
      });
      this.bindings.push(binding);

      // Stitch top edge of oral curtain to crown ring of the bell
      world.addStitch({
        bodyA: oralBody,
        vertexA: 0,
        bodyB: bellBody,
        edgeVertexB0: b0,
        edgeVertexB1: b1,
        ratio: 0.25,
        stiffness: 1800,
      });
      world.addStitch({
        bodyA: oralBody,
        vertexA: cols - 1,
        bodyB: bellBody,
        edgeVertexB0: b0,
        edgeVertexB1: b1,
        ratio: 0.75,
        stiffness: 1800,
      });

      this.oralRecords.push({
        body: oralBody,
        mesh: oralMesh,
        binding,
        restPositions: new Float32Array(strip.positions),
        dropPositions: offsetPackedPositions(strip.positions, 0, this.dropExtraY, 0),
        forceBuffer: new Float32Array(strip.positions.length),
        phase: a * 1.57,
        rows,
        cols,
      });
    }

    // ── 4. STITCHED MARGINAL TENTACLE RIBBONS (12 fluid strips around bell margin) ──
    if (anatomy.tentacleVariant !== 'none') {
      const tentacleCount = useCpuRef ? 6 : 12;
      const marginIndices = bellData.meta.marginSimIndices;
      const baseTentLen = Math.min(1.05, Math.max(0.55, anatomy.tentacleLength * NEDO_METERS_PER_UNIT * 0.78));

      for (let t = 0; t < tentacleCount; t++) {
        const slot = Math.floor((t / tentacleCount) * marginIndices.length);
        const m0 = marginIndices[slot];
        const m1 = marginIndices[(slot + 1) % marginIndices.length];
        const mx = bellData.welded.simPositions[m0 * 3];
        const my = bellData.welded.simPositions[m0 * 3 + 1] - 0.015;
        const mz = bellData.welded.simPositions[m0 * 3 + 2];
        const rad = Math.hypot(mx, mz) || 1;
        const lenScale = 0.82 + 0.36 * (((t * 5 + 2) % 7) / 6);
        const rows = 12;
        const cols = 2;

        const strip = buildValidatedRibbonStrip(
          [mx * 0.96, my, mz * 0.96],
          [mx / rad, mz / rad],
          baseTentLen * lenScale,
          0.022,
          0.008,
          rows,
          cols,
          t * 0.85,
          0.04,
        );

        const tentBody = world.addCloth({
          positions: strip.positions,
          triangles: strip.triangles,
          selfContact: false,
          material: stiffness.appendage,
          label: `samudra-tentacle-${t}`,
        });

        const tentGeo = new THREE.BufferGeometry();
        tentGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(strip.positions), 3));
        tentGeo.setAttribute(
          'positionPrev',
          new THREE.BufferAttribute(new Float32Array(strip.positions), 3),
        );
        tentGeo.setAttribute('uv', new THREE.BufferAttribute(strip.uvs, 2));
        tentGeo.setIndex(new THREE.BufferAttribute(strip.triangles, 1));
        tentGeo.computeVertexNormals();

        const tentMesh = new THREE.Mesh(tentGeo, materials.tentacleMat);
        tentMesh.renderOrder = 10;
        tentMesh.frustumCulled = false;
        this.rootGroup.add(tentMesh);

        const binding = createThreeBinding({
          renderer: this.renderer as unknown as ThreeRendererLike,
          world,
          body: tentBody,
          mesh: tentMesh,
          syncNormals: true,
        });
        this.bindings.push(binding);

        // Stitch both root vertices directly to the bell margin rim!
        world.addStitch({
          bodyA: tentBody,
          vertexA: 0,
          bodyB: bellBody,
          edgeVertexB0: m0,
          edgeVertexB1: m1,
          ratio: 0.15,
          stiffness: 2200,
        });
        world.addStitch({
          bodyA: tentBody,
          vertexA: 1,
          bodyB: bellBody,
          edgeVertexB0: m0,
          edgeVertexB1: m1,
          ratio: 0.45,
          stiffness: 2200,
        });

        this.tentacleRecords.push({
          body: tentBody,
          mesh: tentMesh,
          binding,
          restPositions: new Float32Array(strip.positions),
          dropPositions: offsetPackedPositions(strip.positions, 0, this.dropExtraY, 0),
          forceBuffer: new Float32Array(strip.positions.length),
          phase: t * 0.85,
          rows,
          cols,
        });
      }
    }

    // ── 5. ANALYTIC SANDBOX COLLIDERS (Floor plane y=0, Raised Ledge Box, Draggable Sphere) ──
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

    // ── 6. SINGLE-ENCODER BATCHED GPU SYNC GROUP ──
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
    this.validationSummary = `Cloth ${bellData.welded.simVertexCount}v + Tet ${tetCage.tetrahedra.length / 4}t · 0 invalid`;
    this.needsInitialSync = true;
  }

  public step(
    dtSec: number,
    simTime: number,
    recipe: SpecimenRecipe,
    sandbox: SandboxControlsState,
    _colliders: SandboxColliderState,
  ): SolverStepResult {
    const world = this.world;
    const bellBody = this.bellBody;
    const bellMeta = this.bellMeta;
    const syncGroup = this.syncGroup;

    if (!world || !bellBody || !bellMeta || !syncGroup) {
      return {
        stepProgress: 1,
        contractPulse: 0,
        surgeY: 0,
        swimVelocity: 0,
        swimDistance: this.swimDistance,
        localPosScale: NEDO_UNITS_PER_METER,
        bellCenterY: this.spawnApexY * NEDO_UNITS_PER_METER,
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

    // Integrate pelagic stream velocity so marine snow flows smoothly when swimming underwater
    const jetThrust = isAirDrop ? 0 : wave.powerRate * (24 + pulsePower * 38);
    const ambientCruise = isAirDrop ? 1.5 : 5.5 + pulsePower * 4.5;
    this.swimVelocity += (jetThrust - (this.swimVelocity - ambientCruise) * 2.1) * dtSec;
    this.swimVelocity = Math.max(0.5, Math.min(44, this.swimVelocity));
    if (hydro.playing) {
      this.swimDistance += this.swimVelocity * dtSec;
    }

    const surgeTargetM = isAirDrop ? 0 : (this.swimVelocity - (ambientCruise + 5.5)) * 0.008;
    this.surgeY += (surgeTargetM * NEDO_UNITS_PER_METER - this.surgeY) * 0.14;

    // ── APPLY BIOLOGICAL SWIMMING, PARACHUTE DOME EXPANSION & BUOYANCY FORCES ──
    if (hydro.playing) {
      if (this.apexSpring) {
        if (isAirDrop) {
          this.apexSpring.setStiffness(0);
        } else {
          const restApexY = bellMeta.restPositions[bellMeta.apexSimIndex * 3 + 1];
          const bobY = restApexY + (wave.contraction - 0.42) * 0.14 * pulsePower + surgeTargetM;
          this.apexSpring.setTarget([0, bobY, 0]);
          this.apexSpring.setStiffness(36 + pulsePower * 18);
          this.apexSpring.setDamping(4.2);
        }
      }

      const f = this.bellForceBuf;
      const n = bellMeta.simVertexCount;
      // Bell force distribution in SI Newtons (calibrated to ~0.12-0.35 kg bell mass)
      const radialBase =
        -(wave.contraction - 0.46) * (0.28 + pulsePower * 0.52) + expansion * 0.24;
      // Upward parachute-dome canopy braking when dropping in Air Drop, or jet lift underwater
      const canopyLift = isAirDrop ? expansion * 0.055 : wave.powerRate * pulsePower * 0.065;

      for (let i = 0; i < n; i++) {
        const yFrac = bellMeta.simYFrac[i];
        const rx = bellMeta.simRadialDirX[i];
        const rz = bellMeta.simRadialDirZ[i];
        const ang = bellMeta.simAngle[i];

        // Peristaltic traveling contraction wave from mid-bell down to margin
        const localWave = asymmetricMedusaWave(cyclePhase - yFrac * 0.22);
        const marginW = Math.pow(yFrac, 1.25);
        const radialForce =
          (-(localWave.contraction - 0.46) * (0.26 + pulsePower * 0.56) * marginW +
            expansion * 0.26 * (0.25 + 0.75 * marginW)) *
          0.16;

        // Subtle organic swirl
        const swirl = Math.sin(simTime * 1.4 + ang * 2.0 + yFrac * 3.0) * 0.008;
        let fx = rx * radialForce - rz * swirl;
        let fy = canopyLift * (1.0 - yFrac * 0.65) + radialBase * 0.012;
        let fz = rz * radialForce + rx * swirl;

        // Interactive cursor fluid push
        if (this.cursorActive) {
          const rIdx = i * 3;
          const dx = bellMeta.restPositions[rIdx] - this.cursorNedoPos.x;
          const dy = bellMeta.restPositions[rIdx + 1] - this.cursorNedoPos.y;
          const dz = bellMeta.restPositions[rIdx + 2] - this.cursorNedoPos.z;
          const dSq = dx * dx + dy * dy + dz * dz;
          if (dSq < 0.75) {
            const falloff = 1 - Math.sqrt(dSq) / 0.87;
            const push = falloff * falloff * 0.42;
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

      // Gentle downward slipstream & swaying current on oral curtains + tentacles
      const slipDown = isAirDrop ? 0 : -0.022 - wave.powerRate * pulsePower * 0.045;
      this.applyStripForces(this.oralRecords, simTime, slipDown, pulsePower, 0.016);
      this.applyStripForces(this.tentacleRecords, simTime, slipDown * 1.15, pulsePower, 0.014);
    }

    // ── STEP NEDO WEBGPU WORLD + ZERO-READBACK SYNC IN 1 GPU COMMAND BUFFER ──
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

    const bellCenterSceneY =
      (isAirDrop ? this.spawnApexY * 0.55 : this.spawnApexY - 0.18) * NEDO_UNITS_PER_METER;

    return {
      stepProgress: 1.0, // NeDO writes live positions directly to `position` on GPU
      contractPulse: this.contractPulse,
      surgeY: this.surgeY,
      swimVelocity: this.swimVelocity,
      swimDistance: this.swimDistance,
      localPosScale: NEDO_UNITS_PER_METER,
      bellCenterY: bellCenterSceneY,
      advanceMs: this.lastAdvanceMs,
      substeps,
    };
  }

  private applyStripForces(
    records: StripBodyRecord[],
    simTime: number,
    slipDown: number,
    pulsePower: number,
    swayAmp: number,
  ): void {
    for (let k = 0; k < records.length; k++) {
      const rec = records[k];
      const buf = rec.forceBuffer;
      const totalV = rec.rows * rec.cols;
      for (let i = 0; i < totalV; i++) {
        const r = Math.floor(i / rec.cols);
        const vFrac = r / Math.max(1, rec.rows - 1);
        const w = 0.2 + 0.8 * vFrac;
        const phase = vFrac * 5.2 - simTime * 2.4 + rec.phase;
        const ix = i * 3;
        buf[ix] = Math.sin(phase) * swayAmp * w * (0.6 + pulsePower * 0.7);
        buf[ix + 1] = slipDown * w;
        buf[ix + 2] = Math.cos(phase * 0.88 + rec.phase) * swayAmp * w * (0.6 + pulsePower * 0.7);
      }
      rec.body.setExternalForces(buf);
    }
  }

  public updateColliders(colliders: SandboxColliderState): void {
    if (!this.world) return;
    this.currentFloorY = colliders.floorY;
    this.rootGroup.position.set(0, colliders.floorY, 0);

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
    if (!this.world) return;

    if (sandbox.gravityMode !== this.currentGravityMode) {
      this.currentGravityMode = sandbox.gravityMode;
      const g: Vec3Tuple = sandbox.gravityMode === 'airDrop' ? [0, -9.81, 0] : [0, 0, 0];
      this.world.setGravity(g);
      if (this.apexSpring) {
        this.apexSpring.setStiffness(sandbox.gravityMode === 'airDrop' ? 0 : 42);
      }
      this.world.wakeAll();
    }

    if (sandbox.stiffnessPreset !== this.currentStiffness) {
      this.currentStiffness = sandbox.stiffnessPreset;
      const preset = STIFFNESS_TABLE[sandbox.stiffnessPreset];
      this.bellBody?.setMaterial(preset.bell);
      this.gonadBody?.setMaterial(preset.gonad);
      for (const r of this.oralRecords) r.body.setMaterial(preset.appendage);
      for (const r of this.tentacleRecords) r.body.setMaterial(preset.appendage);
      this.world.wakeAll();
    }
  }

  public resetDrop(colliders: SandboxColliderState, sandbox: SandboxControlsState): void {
    if (!this.world || !this.bellBody || !this.bellMeta) return;
    const useDropHeight = sandbox.gravityMode === 'airDrop';
    const zeroBell = new Float32Array(this.bellMeta.restPositions.length);
    this.bellBody.reset(
      useDropHeight ? this.bellMeta.dropPositions : this.bellMeta.restPositions,
      zeroBell,
    );

    if (this.gonadBody) {
      this.gonadBody.reset(
        useDropHeight ? this.gonadDropPos : this.gonadRestPos,
        new Float32Array(this.gonadRestPos.length),
      );
    }

    for (const r of this.oralRecords) {
      r.body.reset(
        useDropHeight ? r.dropPositions : r.restPositions,
        new Float32Array(r.restPositions.length),
      );
    }
    for (const r of this.tentacleRecords) {
      r.body.reset(
        useDropHeight ? r.dropPositions : r.restPositions,
        new Float32Array(r.restPositions.length),
      );
    }

    this.updateColliders(colliders);
    this.applySandboxConfig(sandbox);
    this.world.wakeAll();
    this.needsInitialSync = true;
  }

  public applyCursorWake(pos: THREE.Vector3, vel: THREE.Vector3, active: boolean): void {
    this.cursorActive = active;
    if (active) {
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
    // Cover both the jellyfish and the sandbox floor/sphere/ledge cleanly
    out.min.set(-34, this.currentFloorY, -28);
    out.max.set(44, this.currentFloorY + this.spawnApexY * NEDO_UNITS_PER_METER + 16, 28);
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
    this.syncGroup?.dispose();
    this.syncGroup = null;

    for (const b of this.bindings) b.dispose();
    this.bindings = [];

    const disposeMesh = (m: THREE.Mesh | null) => {
      if (!m) return;
      this.rootGroup.remove(m);
      m.geometry.dispose();
    };
    disposeMesh(this.bellMesh);
    disposeMesh(this.gonadMesh);
    for (const r of this.oralRecords) disposeMesh(r.mesh);
    for (const r of this.tentacleRecords) disposeMesh(r.mesh);

    this.bellMesh = null;
    this.gonadMesh = null;
    this.oralRecords = [];
    this.tentacleRecords = [];
    this.bellBody = null;
    this.bellMeta = null;
    this.gonadBody = null;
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
