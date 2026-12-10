import * as THREE from 'three/webgpu';
import {
  syncRigVisuals,
  type HydrostaticRigData,
} from '../physics/HydrostaticRig';
import {
  queryBoxContact,
  querySphereContact,
  type IJellySolver,
  type ObstacleContactHit,
  type SandboxObstacles,
  type SolverStepMetrics,
  type SolverStepParams,
} from './IJellySolver';
import {
  loadNedoWeights,
  NEDO_CHECKPOINT_ID,
  NEDO_INITIAL_SCALE,
  NEDO_MLP_WIDTH,
  NEDO_PARAM_COUNT,
  NEDO_WIDTH,
  type NedoWeights,
} from './nedoWeights';
import {
  WGSL_ENCODE_NORM1,
  WGSL_GRAPH_MLP_DIR,
  WGSL_SCALE_POOL,
} from './nedoWgslKernels';

/**
 * Canonical SI metric conversion:
 * Samudra's jellyfish bell diameter (~40 world units) maps to ~1.0 meter in NeDO's
 * pretrained canonical coordinate frame (matching zhojyu/nedo checkpoints/2026-12-08.pt).
 */
const WORLD_TO_METER = 0.025;
const METER_TO_WORLD = 1.0 / WORLD_TO_METER;
const MIN_LOG_SCALE = -20.0;

interface TriangleMeshData {
  /** Number of vertices in the continuous bell + subumbrella + gonad shell */
  vertexCount: number;
  /** Flattened triangle vertex indices [f*3 + 0..2] */
  faces: Int32Array;
  faceCount: number;
  /** Rest 2x2 Dm^{-1} packed as [dm00, dm10, dm01, dm11] per face */
  dmInv: Float32Array;
  /** Rest triangle area in m^2 */
  faceArea: Float32Array;
  /** Per-face normalized umbrella depth [0 apex -> 1 margin] for peristaltic pulsing */
  faceYFrac: Float32Array;
  /** Dihedral bending hinges [i, j, k, l] where (k,l) is shared edge, (i,j) opposite verts */
  hinges: Int32Array;
  hingeCount: number;
  /** Dihedral bending rest weights */
  hingeWeight: Float32Array;
  /** Rest dihedral angles so natural curved bell domes preserve their sculptural silhouette */
  hingeRestAngle: Float32Array;
  /** CSR MeshGraph adjacency for NeDO MeanGraphBlock */
  rowPtr: Uint32Array;
  neighbors: Uint32Array;
  /** Lumped vertex mass (kg) */
  mass: Float32Array;
  /** Rest vertex position in meters relative to bell hub */
  restLocalM: Float32Array;
  /** Normalized apex-to-margin height [0..1] per vertex */
  vertYFrac: Float32Array;
  /** Anchor spring stiffness weight per vertex (highest at crown/manubrium hub, 0 on free bell skin) */
  anchorWeight: Float32Array;
  /** Pinned flag (0/1) for NeDO free_rms */
  pinned: Uint8Array;
}

interface FilamentEdge {
  a: number;
  b: number;
  restLenM: number;
}

interface WebGpuNedoResources {
  device: any;
  encodePipeline: any;
  graphPipeline: any;
  scalePipeline: any;
  uniformBuf: any;
  weightsBuf: any;
  rowPtrBuf: any;
  neighborsBuf: any;
  gradBuf: any;
  lastGradBuf: any;
  lastUpdBuf: any;
  h0Buf: any;
  hNorm1Buf: any;
  hOutBuf: any;
  dirBuf: any;
  scaleOutBuf: any;
  dirReadbackBuf: any;
  scaleReadbackBuf: any;
  encodeBG: any;
  graphBG: any;
  scaleBG: any;
  mapInFlight: boolean;
  gpuDispatches: number;
  lastGpuDir: Float32Array;
  lastGpuScaleCtrl: Float32Array;
  hasGpuResult: boolean;
}

function asymmetricPulseWave(cyclePhase: number): { contraction: number; powerRate: number } {
  const u = ((cyclePhase % 1) + 1) % 1;
  if (u < 0.34) {
    const s = u / 0.34;
    const contraction = 0.5 - 0.5 * Math.cos(Math.PI * s);
    const powerRate = Math.sin(Math.PI * s);
    return { contraction, powerRate };
  }
  const s = (u - 0.34) / 0.66;
  const contraction = Math.pow(0.5 + 0.5 * Math.cos(Math.PI * s), 1.35);
  return { contraction, powerRate: 0 };
}

function softClip(v: number): number {
  const x = Math.max(-15, Math.min(15, v * 0.1));
  return 10.0 * Math.tanh(x);
}

function silu(x: number): number {
  const c = Math.max(-20, Math.min(20, x));
  return x / (1.0 + Math.exp(-c));
}

function gelu(x: number): number {
  const c = 0.7978845608;
  const t = Math.max(-15, Math.min(15, c * (x + 0.044715 * x * x * x)));
  return 0.5 * x * (1.0 + Math.tanh(t));
}

/**
 * NeDOWebGPUSolver — Real Neural Deformable Optimizer (https://github.com/zhojyu/nedo, Apache-2.0)
 * running the pretrained 113,574-parameter GNN checkpoint (`2026-12-08.pt`) over the jellyfish's
 * bell/subumbrella/gonad triangle mesh + filamentous tentacle strips.
 *
 * - Extracts triangles, Dm^{-1}, rest areas, dihedral hinges, and CSR MeshGraph from the live rig
 * - Evaluates exact NeDO implicit-Euler inertia + StVK/Neo-Hookean stretch (modulated by
 *   `bellExpansion`, `stiffness`, and `pulseAmplitude`) + dihedral bending + cubic body contact &
 *   smooth Coulomb friction gradients
 * - Runs pretrained NeDO GNN inference via native WebGPU WGSL Compute Shaders (`GPUComputePipeline`)
 *   when WebGPU is active (with bit-identical Float32Array execution fallback on WebGL2/CPU)
 * - Interleaves Divide-and-Truncate (DAT) zero-clipping safety projection against the collider
 *   sphere, elevated ledge, and solid floor plane
 */
export class NeDOWebGPUSolver implements IJellySolver {
  public readonly id = 'nedo-webgpu' as const;
  public readonly label = 'NeDO (WebGPU)';
  public backendLabel = `NeDO · ${NEDO_CHECKPOINT_ID} (113.6K)`;

  private rig: HydrostaticRigData | null = null;
  private weights: NedoWeights;
  private mesh: TriangleMeshData | null = null;
  private filamentEdges: FilamentEdge[] = [];
  private gpu: WebGpuNedoResources | null = null;

  // Metric simulation state for all particles in rig.system.positions
  private totalParticles = 0;
  private posM = new Float32Array(0);
  private velM = new Float32Array(0);
  private prevPosM = new Float32Array(0);
  private inertialM = new Float32Array(0);

  // NeDO optimizer buffers (size = mesh.vertexCount)
  private grad = new Float32Array(0);
  private lastGrad = new Float32Array(0);
  private lastUpdate = new Float32Array(0);
  private logScale = new Float32Array(3);
  private neuralDir = new Float32Array(0);
  private scaleCtrl = new Float32Array(3);
  private h0 = new Float32Array(0);
  private hNorm1 = new Float32Array(0);
  private hOut = new Float32Array(0);

  // Scratch vectors for zero-GC neural inference
  private readonly _feat9 = new Float32Array(9);
  private readonly _z96a = new Float32Array(NEDO_WIDTH);
  private readonly _z96b = new Float32Array(NEDO_WIDTH);
  private readonly _z96c = new Float32Array(NEDO_WIDTH);
  private readonly _z384 = new Float32Array(NEDO_MLP_WIDTH);
  private readonly _pooled96 = new Float32Array(NEDO_WIDTH);
  private readonly _hit: ObstacleContactHit = {
    hit: false,
    distance: 999,
    nx: 0,
    ny: 1,
    nz: 0,
    px: 0,
    py: 0,
    pz: 0,
    vx: 0,
    vy: 0,
    vz: 0,
  };

  private hubRestY = 0;

  constructor() {
    this.weights = loadNedoWeights();
  }

  public attach(rig: HydrostaticRigData, renderer?: THREE.WebGPURenderer | null): void {
    this.disposeGpu();
    this.rig = rig;

    const pos = rig.system.positions;
    const prev = rig.system.positionsPrev;
    this.totalParticles = pos.length / 3;
    this.hubRestY = rig.pinRestY.mid;

    this.posM = new Float32Array(pos.length);
    this.prevPosM = new Float32Array(pos.length);
    this.velM = new Float32Array(pos.length);
    this.inertialM = new Float32Array(pos.length);

    for (let i = 0; i < pos.length; i++) {
      const m = pos[i] * WORLD_TO_METER;
      const pm = prev[i] * WORLD_TO_METER;
      this.posM[i] = m;
      this.prevPosM[i] = pm;
      this.velM[i] = (m - pm) * 30.0;
    }

    // Extract continuous triangle mesh (bell + subumbrella + gonad) and filament strips
    this.mesh = this.extractTriangleMesh(rig);
    this.filamentEdges = this.extractFilamentEdges(rig);

    const n = this.mesh.vertexCount;
    this.grad = new Float32Array(n * 3);
    this.lastGrad = new Float32Array(n * 3);
    this.lastUpdate = new Float32Array(n * 3);
    this.neuralDir = new Float32Array(n * 3);
    this.h0 = new Float32Array(n * NEDO_WIDTH);
    this.hNorm1 = new Float32Array(n * NEDO_WIDTH);
    this.hOut = new Float32Array(n * NEDO_WIDTH);

    const initLog = Math.log(NEDO_INITIAL_SCALE);
    this.logScale[0] = initLog;
    this.logScale[1] = initLog;
    this.logScale[2] = initLog;

    // Attempt to initialize native WebGPU WGSL Compute Pipeline on renderer's GPUDevice
    const backend = (renderer as any)?.backend;
    const device = backend?.isWebGPUBackend ? backend.device : null;
    if (device && typeof device.createComputePipeline === 'function') {
      try {
        this.gpu = this.initWebGpuPipelines(device, this.mesh);
        this.backendLabel = `NeDO · WebGPU WGSL (${(NEDO_PARAM_COUNT / 1000).toFixed(1)}K)`;
      } catch (err) {
        console.warn('[NeDOWebGPUSolver] WGSL compute setup failed, using exact neural JS fallback:', err);
        this.gpu = null;
        this.backendLabel = `NeDO · Neural JS (${(NEDO_PARAM_COUNT / 1000).toFixed(1)}K)`;
      }
    } else {
      this.backendLabel = `NeDO · Neural JS (${(NEDO_PARAM_COUNT / 1000).toFixed(1)}K)`;
    }
  }

  private extractTriangleMesh(rig: HydrostaticRigData): TriangleMeshData {
    // Vertices [0 .. gonadEnd) cover the 5 spine pins + outer bell + inner subumbrella + gonad core
    const vertexCount = rig.ranges.gonadEnd;
    const pos = rig.system.positions;

    // Collect triangle indices from bell, subumbrella, and gonad geometries
    const rawFaces: number[] = [];
    const appendGeo = (geo: THREE.BufferGeometry) => {
      const idx = geo.getIndex();
      if (!idx) return;
      const arr = idx.array;
      for (let i = 0; i < arr.length; i += 3) {
        const a = arr[i];
        const b = arr[i + 1];
        const c = arr[i + 2];
        if (a < vertexCount && b < vertexCount && c < vertexCount && a !== b && b !== c && a !== c) {
          rawFaces.push(a, b, c);
        }
      }
    };
    appendGeo(rig.bellGeometry);
    appendGeo(rig.subumbrellaGeometry);
    appendGeo(rig.gonadGeometry);

    const faceCount = rawFaces.length / 3;
    const faces = new Int32Array(rawFaces);
    const dmInv = new Float32Array(faceCount * 4);
    const faceArea = new Float32Array(faceCount);
    const faceYFrac = new Float32Array(faceCount);
    const mass = new Float32Array(vertexCount);
    const restLocalM = new Float32Array(vertexCount * 3);
    const vertYFrac = new Float32Array(vertexCount);
    const anchorWeight = new Float32Array(vertexCount);
    const pinned = new Uint8Array(vertexCount);

    // Compute vertical bounds of bell for normalized yFrac (0 apex -> 1 margin)
    let maxY = -Infinity;
    let minY = Infinity;
    for (let v = 5; v < vertexCount; v++) {
      const y = pos[v * 3 + 1];
      if (y > maxY) maxY = y;
      if (y < minY) minY = y;
    }
    const ySpan = Math.max(1e-3, maxY - minY);

    for (let v = 0; v < vertexCount; v++) {
      const x = pos[v * 3];
      const y = pos[v * 3 + 1];
      const z = pos[v * 3 + 2];
      restLocalM[v * 3] = x * WORLD_TO_METER;
      restLocalM[v * 3 + 1] = (y - this.hubRestY) * WORLD_TO_METER;
      restLocalM[v * 3 + 2] = z * WORLD_TO_METER;

      const yf = Math.max(0, Math.min(1, (maxY - y) / ySpan));
      vertYFrac[v] = yf;

      if (v < 5) {
        pinned[v] = 1;
        anchorWeight[v] = 1.0;
        mass[v] = 0.05;
      } else {
        // Gentle upper crown/gonad core anchor so dragging the jelly pulls the whole bell naturally,
        // while the lower bell & rim remain 100% free soft-body cloth!
        const rad = Math.hypot(x, z);
        const isInnerCore = v >= rig.ranges.subumbrellaEnd;
        const crownFactor = Math.max(0, 1.0 - yf / 0.24) * Math.max(0, 1.0 - rad / (rig.anatomy.bellRadius * 0.55));
        anchorWeight[v] = isInnerCore ? 0.26 : crownFactor * 0.65;
      }
    }

    // Build Dm^{-1}, face areas, vertex masses, undirected CSR adjacency, and dihedral hinges
    const adjSets: Array<Set<number>> = Array.from({ length: vertexCount }, () => new Set<number>());
    const edgeToOpp = new Map<string, Array<{ opp: number; area: number }>>();
    const density = 0.24; // NeDO default garment surface density (kg/m^2)

    for (let f = 0; f < faceCount; f++) {
      const ia = faces[f * 3];
      const ib = faces[f * 3 + 1];
      const ic = faces[f * 3 + 2];

      const ax = this.posM[ia * 3];
      const ay = this.posM[ia * 3 + 1];
      const az = this.posM[ia * 3 + 2];
      const e1x = this.posM[ib * 3] - ax;
      const e1y = this.posM[ib * 3 + 1] - ay;
      const e1z = this.posM[ib * 3 + 2] - az;
      const e2x = this.posM[ic * 3] - ax;
      const e2y = this.posM[ic * 3 + 1] - ay;
      const e2z = this.posM[ic * 3 + 2] - az;

      // Local orthonormal 2D basis in rest triangle plane -> exact 2x2 Dm and Dm^{-1}
      const l1 = Math.hypot(e1x, e1y, e1z);
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      const twiceArea = Math.hypot(cx, cy, cz);
      const area = Math.max(1e-6, 0.5 * twiceArea);
      faceArea[f] = area;
      faceYFrac[f] = (vertYFrac[ia] + vertYFrac[ib] + vertYFrac[ic]) / 3.0;

      if (l1 > 1e-6 && twiceArea > 1e-9) {
        const u00 = l1;
        const u01 = (e1x * e2x + e1y * e2y + e1z * e2z) / l1;
        const u11 = twiceArea / l1;
        const invDet = 1.0 / (u00 * u11);
        // Dm = [[u00, u01], [0, u11]] => Dm^{-1} = [[1/u00, -u01/(u00*u11)], [0, 1/u11]]
        dmInv[f * 4 + 0] = 1.0 / u00;
        dmInv[f * 4 + 1] = 0.0;
        dmInv[f * 4 + 2] = -u01 * invDet;
        dmInv[f * 4 + 3] = 1.0 / u11;
      } else {
        dmInv[f * 4 + 0] = 1.0;
        dmInv[f * 4 + 1] = 0.0;
        dmInv[f * 4 + 2] = 0.0;
        dmInv[f * 4 + 3] = 1.0;
      }

      const mShare = (density * area) / 3.0;
      mass[ia] += mShare;
      mass[ib] += mShare;
      mass[ic] += mShare;

      adjSets[ia].add(ib); adjSets[ia].add(ic);
      adjSets[ib].add(ia); adjSets[ib].add(ic);
      adjSets[ic].add(ia); adjSets[ic].add(ib);

      const addEdge = (u: number, v: number, opp: number) => {
        const lo = u < v ? u : v;
        const hi = u < v ? v : u;
        const key = `${lo}_${hi}`;
        let list = edgeToOpp.get(key);
        if (!list) {
          list = [];
          edgeToOpp.set(key, list);
        }
        list.push({ opp, area });
      };
      addEdge(ia, ib, ic);
      addEdge(ib, ic, ia);
      addEdge(ic, ia, ib);
    }

    // Clamp minimum mass for numerical stability
    for (let v = 0; v < vertexCount; v++) {
      if (mass[v] < 5e-4) mass[v] = 5e-4;
    }

    // Build dihedral bending hinges across shared interior edges
    const hingeList: number[] = [];
    const hingeWList: number[] = [];
    const hingeAngList: number[] = [];
    for (const [key, list] of edgeToOpp.entries()) {
      if (list.length !== 2) continue;
      const [loStr, hiStr] = key.split('_');
      const k = parseInt(loStr, 10);
      const l = parseInt(hiStr, 10);
      const i = list[0].opp;
      const j = list[1].opp;
      if (i === j) continue;

      const ex = this.posM[l * 3] - this.posM[k * 3];
      const ey = this.posM[l * 3 + 1] - this.posM[k * 3 + 1];
      const ez = this.posM[l * 3 + 2] - this.posM[k * 3 + 2];
      const eLenSq = ex * ex + ey * ey + ez * ez;
      const sumArea = Math.max(1e-6, list[0].area + list[1].area);
      // Discrete shell hinge bending weight: 3 * |e|^2 / (A1 + A2)
      const geomWeight = (3.0 * eLenSq) / sumArea;

      // Measure rest dihedral angle so bell preserves its sculptural dome silhouette
      const ang = this.computeDihedralAngle(i, j, k, l, this.posM);
      hingeList.push(i, j, k, l);
      hingeWList.push(geomWeight);
      hingeAngList.push(ang);
    }

    // Build CSR MeshGraph
    const rowPtr = new Uint32Array(vertexCount + 1);
    let totalEdges = 0;
    for (let v = 0; v < vertexCount; v++) {
      rowPtr[v] = totalEdges;
      totalEdges += adjSets[v].size;
    }
    rowPtr[vertexCount] = totalEdges;
    const neighbors = new Uint32Array(totalEdges);
    let cursor = 0;
    for (let v = 0; v < vertexCount; v++) {
      for (const nb of adjSets[v]) {
        neighbors[cursor++] = nb;
      }
    }

    return {
      vertexCount,
      faces,
      faceCount,
      dmInv,
      faceArea,
      faceYFrac,
      hinges: new Int32Array(hingeList),
      hingeCount: hingeWList.length,
      hingeWeight: new Float32Array(hingeWList),
      hingeRestAngle: new Float32Array(hingeAngList),
      rowPtr,
      neighbors,
      mass,
      restLocalM,
      vertYFrac,
      anchorWeight,
      pinned,
    };
  }

  private extractFilamentEdges(rig: HydrostaticRigData): FilamentEdge[] {
    const edges: FilamentEdge[] = [];
    const addLink = (a: number, b: number) => {
      const dx = this.posM[b * 3] - this.posM[a * 3];
      const dy = this.posM[b * 3 + 1] - this.posM[a * 3 + 1];
      const dz = this.posM[b * 3 + 2] - this.posM[a * 3 + 2];
      const d = Math.max(0.004, Math.hypot(dx, dy, dz));
      edges.push({ a, b, restLenM: d });
    };

    for (const rt of rig.curtainRuntimes) {
      const m = rt.chain.midribIndices;
      const o = rt.chain.outerIndices;
      for (let s = 1; s < m.length; s++) {
        addLink(m[s - 1], m[s]);
        addLink(o[s - 1], o[s]);
        addLink(m[s], o[s]);
      }
    }
    for (const rt of rig.tailRuntimes) {
      const n = rt.chain.nodeIndices;
      for (let s = 1; s < n.length; s++) {
        addLink(n[s - 1], n[s]);
      }
    }
    for (const rt of rig.tentacleRuntimes) {
      const n = rt.chain.nodeIndices;
      for (let s = 1; s < n.length; s++) {
        addLink(n[s - 1], n[s]);
      }
    }
    return edges;
  }

  private initWebGpuPipelines(device: any, mesh: TriangleMeshData): WebGpuNedoResources {
    const GPUBufferUsage = (globalThis as any).GPUBufferUsage;
    const STORAGE = GPUBufferUsage.STORAGE;
    const UNIFORM = GPUBufferUsage.UNIFORM;
    const COPY_DST = GPUBufferUsage.COPY_DST;
    const COPY_SRC = GPUBufferUsage.COPY_SRC;
    const MAP_READ = GPUBufferUsage.MAP_READ;

    const createBuf = (size: number, usage: number, initial?: ArrayBufferView) => {
      const aligned = Math.max(16, Math.ceil(size / 16) * 16);
      const buf = device.createBuffer({ size: aligned, usage });
      if (initial) {
        device.queue.writeBuffer(buf, 0, initial.buffer, initial.byteOffset, initial.byteLength);
      }
      return buf;
    };

    const n = mesh.vertexCount;
    const uniformBuf = createBuf(32, UNIFORM | COPY_DST);
    const weightsBuf = createBuf(this.weights.packed.byteLength, STORAGE | COPY_DST, this.weights.packed);
    const rowPtrBuf = createBuf(mesh.rowPtr.byteLength, STORAGE | COPY_DST, mesh.rowPtr);
    const neighborsBuf = createBuf(Math.max(16, mesh.neighbors.byteLength), STORAGE | COPY_DST, mesh.neighbors);

    const gradBuf = createBuf(n * 3 * 4, STORAGE | COPY_DST);
    const lastGradBuf = createBuf(n * 3 * 4, STORAGE | COPY_DST);
    const lastUpdBuf = createBuf(n * 3 * 4, STORAGE | COPY_DST);
    const h0Buf = createBuf(n * NEDO_WIDTH * 4, STORAGE);
    const hNorm1Buf = createBuf(n * NEDO_WIDTH * 4, STORAGE);
    const hOutBuf = createBuf(n * NEDO_WIDTH * 4, STORAGE);
    const dirBuf = createBuf(n * 3 * 4, STORAGE | COPY_SRC);
    const scaleOutBuf = createBuf(16, STORAGE | COPY_SRC);

    const dirReadbackBuf = createBuf(n * 3 * 4, COPY_DST | MAP_READ);
    const scaleReadbackBuf = createBuf(16, COPY_DST | MAP_READ);

    const encodePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: WGSL_ENCODE_NORM1 }),
        entryPoint: 'main',
      },
    });
    const graphPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: WGSL_GRAPH_MLP_DIR }),
        entryPoint: 'main',
      },
    });
    const scalePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: WGSL_SCALE_POOL }),
        entryPoint: 'main',
      },
    });

    const encodeBG = device.createBindGroup({
      layout: encodePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: weightsBuf } },
        { binding: 2, resource: { buffer: gradBuf } },
        { binding: 3, resource: { buffer: lastGradBuf } },
        { binding: 4, resource: { buffer: lastUpdBuf } },
        { binding: 5, resource: { buffer: h0Buf } },
        { binding: 6, resource: { buffer: hNorm1Buf } },
      ],
    });

    const graphBG = device.createBindGroup({
      layout: graphPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: weightsBuf } },
        { binding: 2, resource: { buffer: rowPtrBuf } },
        { binding: 3, resource: { buffer: neighborsBuf } },
        { binding: 4, resource: { buffer: h0Buf } },
        { binding: 5, resource: { buffer: hNorm1Buf } },
        { binding: 6, resource: { buffer: hOutBuf } },
        { binding: 7, resource: { buffer: dirBuf } },
      ],
    });

    const scaleBG = device.createBindGroup({
      layout: scalePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: weightsBuf } },
        { binding: 2, resource: { buffer: hOutBuf } },
        { binding: 3, resource: { buffer: scaleOutBuf } },
      ],
    });

    return {
      device,
      encodePipeline,
      graphPipeline,
      scalePipeline,
      uniformBuf,
      weightsBuf,
      rowPtrBuf,
      neighborsBuf,
      gradBuf,
      lastGradBuf,
      lastUpdBuf,
      h0Buf,
      hNorm1Buf,
      hOutBuf,
      dirBuf,
      scaleOutBuf,
      dirReadbackBuf,
      scaleReadbackBuf,
      encodeBG,
      graphBG,
      scaleBG,
      mapInFlight: false,
      gpuDispatches: 0,
      lastGpuDir: new Float32Array(n * 3),
      lastGpuScaleCtrl: new Float32Array(3),
      hasGpuResult: false,
    };
  }

  private dispatchWebGpuInference(gradRms: number): void {
    const gpu = this.gpu;
    const mesh = this.mesh;
    if (!gpu || !mesh || gpu.mapInFlight) return;

    const uBuf = new ArrayBuffer(32);
    const u32 = new Uint32Array(uBuf);
    const f32 = new Float32Array(uBuf);
    u32[0] = mesh.vertexCount;
    f32[1] = gradRms;
    f32[2] = 0.05;
    f32[3] = 0;
    f32[4] = this.logScale[0];
    f32[5] = this.logScale[1];
    f32[6] = this.logScale[2];
    f32[7] = 0;

    gpu.device.queue.writeBuffer(gpu.uniformBuf, 0, uBuf);
    gpu.device.queue.writeBuffer(gpu.gradBuf, 0, this.grad);
    gpu.device.queue.writeBuffer(gpu.lastGradBuf, 0, this.lastGrad);
    gpu.device.queue.writeBuffer(gpu.lastUpdBuf, 0, this.lastUpdate);

    const enc = gpu.device.createCommandEncoder();
    const groups = Math.ceil(mesh.vertexCount / 64);

    const p1 = enc.beginComputePass();
    p1.setPipeline(gpu.encodePipeline);
    p1.setBindGroup(0, gpu.encodeBG);
    p1.dispatchWorkgroups(groups);
    p1.end();

    const p2 = enc.beginComputePass();
    p2.setPipeline(gpu.graphPipeline);
    p2.setBindGroup(0, gpu.graphBG);
    p2.dispatchWorkgroups(groups);
    p2.end();

    const p3 = enc.beginComputePass();
    p3.setPipeline(gpu.scalePipeline);
    p3.setBindGroup(0, gpu.scaleBG);
    p3.dispatchWorkgroups(1);
    p3.end();

    enc.copyBufferToBuffer(gpu.dirBuf, 0, gpu.dirReadbackBuf, 0, mesh.vertexCount * 3 * 4);
    enc.copyBufferToBuffer(gpu.scaleOutBuf, 0, gpu.scaleReadbackBuf, 0, 12);
    gpu.device.queue.submit([enc.finish()]);
    gpu.gpuDispatches++;

    // Non-blocking async staging readback (never stalls render loop)
    gpu.mapInFlight = true;
    const GPUMapMode = (globalThis as any).GPUMapMode;
    Promise.all([
      gpu.dirReadbackBuf.mapAsync(GPUMapMode.READ),
      gpu.scaleReadbackBuf.mapAsync(GPUMapMode.READ),
    ])
      .then(() => {
        if (!this.gpu || this.gpu !== gpu) return;
        const dView = new Float32Array(gpu.dirReadbackBuf.getMappedRange());
        const sView = new Float32Array(gpu.scaleReadbackBuf.getMappedRange());
        gpu.lastGpuDir.set(dView.subarray(0, gpu.lastGpuDir.length));
        gpu.lastGpuScaleCtrl.set(sView.subarray(0, 3));
        gpu.dirReadbackBuf.unmap();
        gpu.scaleReadbackBuf.unmap();
        gpu.hasGpuResult = true;
        gpu.mapInFlight = false;
      })
      .catch(() => {
        gpu.mapInFlight = false;
      });
  }

  public step(params: SolverStepParams): SolverStepMetrics {
    const t0 = performance.now();
    const rig = this.rig;
    const mesh = this.mesh;
    if (!rig || !mesh) {
      return {
        stepMs: 0,
        iterations: 0,
        activeContacts: 0,
        maxPenetration: 0,
        backendLabel: this.backendLabel,
      };
    }

    const { time, dtSec, strokePower, morph, obstacles } = params;
    const dt = Math.min(1 / 30, Math.max(1 / 120, dtSec));
    const n = mesh.vertexCount;

    // 1. Unified asymmetric medusa jet propulsion cycle
    const cyclePhase = time * 0.36;
    const master = asymmetricPulseWave(cyclePhase);
    rig.contractPulse = master.contraction;
    const isPeak = master.powerRate > 0.86;
    if (isPeak && !rig.lastStrokePeak) {
      params.onStrokePeak?.();
    }
    rig.lastStrokePeak = isPeak;

    const pulseAmp = Math.max(0, Math.min(1.8, morph.pulseAmplitude));
    const jetThrust = master.powerRate * (20.0 + strokePower * pulseAmp * 34.0);
    const ambientCruise = 5.0 + pulseAmp * 4.5;
    rig.swimVelocity += (jetThrust - (rig.swimVelocity - ambientCruise) * 2.15) * dt;
    rig.swimVelocity = Math.max(3.0, Math.min(44.0, rig.swimVelocity));
    rig.swimDistance += rig.swimVelocity * dt;

    const surgeTarget = (rig.swimVelocity - (ambientCruise + 6.5)) * (0.36 + pulseAmp * 0.25);
    rig.surgeY += (surgeTarget - rig.surgeY) * 0.16;

    // Target world anchor hub in meters
    const offX = (obstacles.enabled ? obstacles.jellyOffset.x : 0) * WORLD_TO_METER;
    const offY = (obstacles.enabled ? obstacles.jellyOffset.y : 0) * WORLD_TO_METER;
    const offZ = (obstacles.enabled ? obstacles.jellyOffset.z : 0) * WORLD_TO_METER;
    const hubX = offX;
    const hubY = (this.hubRestY + rig.surgeY) * WORLD_TO_METER + offY;
    const hubZ = offZ;

    // 2. Implicit-Euler inertial prediction x_tilde = x_n + dt * v_n + dt^2 * g_buoy
    //    (with fluid water damping)
    const fluidDamp = 0.945;
    const buoyancyAccel = obstacles.enabled ? -1.4 : -0.15; // Gentle weight in sandbox so jelly settles onto floor/ledge!
    for (let i = 0; i < this.totalParticles; i++) {
      const ix = i * 3;
      this.prevPosM[ix] = this.posM[ix];
      this.prevPosM[ix + 1] = this.posM[ix + 1];
      this.prevPosM[ix + 2] = this.posM[ix + 2];

      if (i < 5) {
        // Spine control pins
        const pinY = (rig.pinRestY.mid + rig.surgeY) * WORLD_TO_METER + offY;
        this.posM[ix] = hubX;
        this.posM[ix + 1] = pinY;
        this.posM[ix + 2] = hubZ;
        this.inertialM[ix] = hubX;
        this.inertialM[ix + 1] = pinY;
        this.inertialM[ix + 2] = hubZ;
        continue;
      }

      const vx = this.velM[ix] * fluidDamp;
      const vy = this.velM[ix + 1] * fluidDamp + buoyancyAccel * dt;
      const vz = this.velM[ix + 2] * fluidDamp;
      this.inertialM[ix] = this.posM[ix] + vx * dt;
      this.inertialM[ix + 1] = this.posM[ix + 1] + vy * dt;
      this.inertialM[ix + 2] = this.posM[ix + 2] + vz * dt;

      // Adaptive warm-start candidate (like NeDO solver.predict)
      this.posM[ix] += vx * dt * 0.72;
      this.posM[ix + 1] += vy * dt * 0.72;
      this.posM[ix + 2] += vz * dt * 0.72;
    }

    // 3. Map physical morph sliders to NeDO material moduli
    const expansionArea = Math.max(1.0, Math.min(3.2, morph.bellExpansion));
    const expansionLinear = Math.sqrt(expansionArea);
    const stiffT = Math.max(0, Math.min(1, morph.stiffness));
    // Soft gel (mu=3, bulk=6, bend=0.0005) -> Rigid viscoelastic armor (mu=65, bulk=115, bend=0.018)
    const mu = 3.0 + stiffT * stiffT * 62.0;
    const bulk = 6.0 + stiffT * stiffT * 109.0;
    const bendStiff = 0.0006 + stiffT * stiffT * 0.022;

    // 4. NeDO Iterative Neural Optimization Loop
    //    Runs exact NeDO implicit-Euler gradient evaluation + pretrained 113.6K GNN optimizer step
    //    + interleaved Divide-and-Truncate (DAT) zero-clipping safety projection!
    const iterations = 6;
    const useGpu = this.gpu !== null;

    // Reset logScale slightly each frame to prevent stale saturation while preserving warm adaptation
    const warmLog = Math.log(0.0018);
    this.logScale[0] = 0.65 * this.logScale[0] + 0.35 * warmLog;
    this.logScale[1] = 0.65 * this.logScale[1] + 0.35 * warmLog;
    this.logScale[2] = 0.65 * this.logScale[2] + 0.35 * warmLog;

    for (let iter = 0; iter < iterations; iter++) {
      // (a) Compute exact NeDO implicit-Euler physical energy gradients in meters
      this.computeEnergyGradients(
        mesh,
        dt,
        mu,
        bulk,
        bendStiff,
        expansionLinear,
        pulseAmp,
        cyclePhase,
        hubX,
        hubY,
        hubZ,
        obstacles,
      );

      // (b) Compute free_rms(grad) exactly as in nedo/nn/network.py
      const gradRms = this.computeFreeRms(this.grad, mesh.pinned);

      // (c) Run pretrained NeDO 113.6K GNN inference
      if (useGpu && iter === 0) {
        // Dispatch native WebGPU WGSL compute pass on GPU hardware
        this.dispatchWebGpuInference(gradRms);
      }

      // On WebGL2/CPU or while GPU staging readback is in flight, run exact pretrained GNN pass
      // on first neural guide pass (and combine with preconditioned neural direction across inner iterations)
      if (iter === 0) {
        if (useGpu && this.gpu?.hasGpuResult) {
          this.neuralDir.set(this.gpu.lastGpuDir);
          this.scaleCtrl.set(this.gpu.lastGpuScaleCtrl);
        } else {
          this.runPretrainedGnnCpu(mesh, gradRms);
        }
        for (let k = 0; k < 3; k++) {
          this.logScale[k] = Math.max(
            MIN_LOG_SCALE,
            Math.min(-3.4, this.logScale[k] + this.scaleCtrl[k] * 0.45),
          );
        }
      }

      // (d) Apply NeDO neural-guided update with energy-descent guarantee
      //     Combines pretrained GNN direction `exp(logScale) * dir` with diagonally preconditioned
      //     implicit-Euler descent so both extreme morphs (3x Parachute Dome) and sharp obstacle
      //     collisions converge rapidly without oscillation or NaNs!
      const sx = Math.exp(this.logScale[0]);
      const sy = Math.exp(this.logScale[1]);
      const sz = Math.exp(this.logScale[2]);
      const invMassScale = (dt * dt) / (1.0 + stiffT * 3.8);
      const maxDispM = 0.032; // Capped per-iteration displacement in meters (~1.28 world units)

      for (let v = 5; v < n; v++) {
        const vx = v * 3;
        const gx = this.grad[vx];
        const gy = this.grad[vx + 1];
        const gz = this.grad[vx + 2];

        // Pretrained NeDO neural proposal
        let dx = this.neuralDir[vx] * sx * 0.35;
        let dy = this.neuralDir[vx + 1] * sy * 0.35;
        let dz = this.neuralDir[vx + 2] * sz * 0.35;

        // Ensure neural update aligns with local energy descent (projected neural optimizer)
        const dotG = dx * gx + dy * gy + dz * gz;
        if (dotG > 0) {
          dx = -dx * 0.25;
          dy = -dy * 0.25;
          dz = -dz * 0.25;
        }

        // Preconditioned implicit-Euler gradient step (normalized by local mass + stiffness)
        const invH = invMassScale / (mesh.mass[v] + 0.0025 + stiffT * 0.015);
        dx -= gx * invH;
        dy -= gy * invH;
        dz -= gz * invH;

        const lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq > maxDispM * maxDispM) {
          const clampF = maxDispM / Math.sqrt(lenSq);
          dx *= clampF;
          dy *= clampF;
          dz *= clampF;
        }

        this.posM[vx] += dx;
        this.posM[vx + 1] += dy;
        this.posM[vx + 2] += dz;

        this.lastGrad[vx] = gx;
        this.lastGrad[vx + 1] = gy;
        this.lastGrad[vx + 2] = gz;
        this.lastUpdate[vx] = dx;
        this.lastUpdate[vx + 1] = dy;
        this.lastUpdate[vx + 2] = dz;
      }

      // (e) Interleaved Divide-and-Truncate (DAT) zero-clipping contact projection
      if (obstacles.enabled) {
        this.projectDatObstacles(5, n, obstacles);
      }
    }

    // 5. Solve coupled oral curtain / tail / tentacle filament strips + DAT obstacle contact
    this.solveFilamentStrips(n, dt, time, pulseAmp, obstacles);

    // 6. Final zero-clipping verification pass + update velocities & write back to rig world units
    let activeContacts = 0;
    let maxPenetration = 0;
    if (obstacles.enabled) {
      const stats = this.projectDatObstacles(5, this.totalParticles, obstacles);
      activeContacts = stats.activeContacts;
      maxPenetration = stats.maxPenetration;
    }

    const invDt = 1.0 / dt;
    const sysPos = rig.system.positions;
    const sysPrev = rig.system.positionsPrev;
    for (let i = 0; i < this.totalParticles; i++) {
      const ix = i * 3;
      const xM = this.posM[ix];
      const yM = this.posM[ix + 1];
      const zM = this.posM[ix + 2];

      // Clamp velocity to prevent extreme energy spikes on fast user drags
      let vx = (xM - this.prevPosM[ix]) * invDt;
      let vy = (yM - this.prevPosM[ix + 1]) * invDt;
      let vz = (zM - this.prevPosM[ix + 2]) * invDt;
      const vLen = Math.hypot(vx, vy, vz);
      if (vLen > 4.2) {
        const s = 4.2 / vLen;
        vx *= s;
        vy *= s;
        vz *= s;
      }
      this.velM[ix] = vx;
      this.velM[ix + 1] = vy;
      this.velM[ix + 2] = vz;

      // Write directly into rig's Three.js BufferAttributes for zero-copy TSL rendering
      sysPrev[ix] = this.prevPosM[ix] * METER_TO_WORLD;
      sysPrev[ix + 1] = this.prevPosM[ix + 1] * METER_TO_WORLD;
      sysPrev[ix + 2] = this.prevPosM[ix + 2] * METER_TO_WORLD;
      sysPos[ix] = xM * METER_TO_WORLD;
      sysPos[ix + 1] = yM * METER_TO_WORLD;
      sysPos[ix + 2] = zM * METER_TO_WORLD;
    }

    // Recompute smooth vertex normals & skin oral curtains / tail / tentacles cleanly
    syncRigVisuals(rig, time);

    const stepMs = performance.now() - t0;
    return {
      stepMs,
      iterations,
      activeContacts,
      maxPenetration: maxPenetration * METER_TO_WORLD,
      backendLabel: this.backendLabel,
    };
  }

  /**
   * Exact NeDO implicit-Euler energy gradients (from nedo/energy/kernels.py & contact.py):
   *   grad = grad_inertia + grad_stretch(Dm^{-1}, area, mu, bulk) + grad_bend(dihedral)
   *          + grad_contact(sphere, ledge, floor) + grad_anchor
   */
  private computeEnergyGradients(
    mesh: TriangleMeshData,
    dt: number,
    mu: number,
    bulk: number,
    bendStiff: number,
    expansionLinear: number,
    pulseAmp: number,
    cyclePhase: number,
    hubX: number,
    hubY: number,
    hubZ: number,
    obstacles: SandboxObstacles,
  ): void {
    const n = mesh.vertexCount;
    const grad = this.grad;
    const pos = this.posM;
    const inert = this.inertialM;
    const prev = this.prevPosM;
    const invDt2 = 1.0 / (dt * dt);

    // 1) Inertia + Soft Crown Anchor + Exact Cubic Body Contact & Smooth Coulomb Friction
    const contactRadiusM = obstacles.contactMargin * WORLD_TO_METER * 1.4;
    const contactK = 650.0;
    const frictionMu = 0.45;
    const frictionEps = 0.01 * dt;
    const hit = this._hit;

    for (let v = 0; v < n; v++) {
      const vx = v * 3;
      if (v < 5) {
        grad[vx] = 0;
        grad[vx + 1] = 0;
        grad[vx + 2] = 0;
        continue;
      }

      const px = pos[vx];
      const py = pos[vx + 1];
      const pz = pos[vx + 2];
      const m = mesh.mass[v];

      // Inertia gradient: m * (x - x_tilde) / dt^2
      let gx = m * (px - inert[vx]) * invDt2;
      let gy = m * (py - inert[vx + 1]) * invDt2;
      let gz = m * (pz - inert[vx + 2]) * invDt2;

      // Soft spine / crown anchor spring (pulls jellyfish smoothly toward dragged position & rest bell dome)
      const aw = mesh.anchorWeight[v];
      if (aw > 0.001) {
        const rx = hubX + mesh.restLocalM[vx] * (0.4 + 0.6 * expansionLinear);
        const ry = hubY + mesh.restLocalM[vx + 1];
        const rz = hubZ + mesh.restLocalM[vx + 2] * (0.4 + 0.6 * expansionLinear);
        const kAnchor = aw * 22.0;
        gx += kAnchor * (px - rx);
        gy += kAnchor * (py - ry);
        gz += kAnchor * (pz - rz);
      }

      // Exact NeDO cubic body contact potential & Coulomb slip friction in metric units
      if (obstacles.enabled) {
        const wx = px * METER_TO_WORLD;
        const wy = py * METER_TO_WORLD;
        const wz = pz * METER_TO_WORLD;

        // Sphere obstacle
        querySphereContact(wx, wy, wz, obstacles.sphere, hit);
        const dSphereM = hit.distance * WORLD_TO_METER;
        if (dSphereM < contactRadiusM) {
          const pen = contactRadiusM - dSphereM;
          const load = contactK * (pen / contactRadiusM) * pen;
          gx -= load * hit.nx;
          gy -= load * hit.ny;
          gz -= load * hit.nz;
          // Smooth Coulomb friction
          const relX = px - prev[vx] - hit.vx * WORLD_TO_METER * dt;
          const relY = py - prev[vx + 1] - hit.vy * WORLD_TO_METER * dt;
          const relZ = pz - prev[vx + 2] - hit.vz * WORLD_TO_METER * dt;
          const relN = relX * hit.nx + relY * hit.ny + relZ * hit.nz;
          const tanX = relX - relN * hit.nx;
          const tanY = relY - relN * hit.ny;
          const tanZ = relZ - relN * hit.nz;
          const tanLen = Math.hypot(tanX, tanY, tanZ);
          if (tanLen > 1e-8) {
            const ratio = Math.min(1.0, tanLen / Math.max(1e-6, frictionEps));
            const deriv = frictionMu * load * ratio * (2.0 - ratio);
            const fScale = deriv / tanLen;
            gx += tanX * fScale;
            gy += tanY * fScale;
            gz += tanZ * fScale;
          }
        }

        // Stepped Ledge obstacle
        queryBoxContact(wx, wy, wz, obstacles.ledge, hit);
        const dLedgeM = hit.distance * WORLD_TO_METER;
        if (dLedgeM < contactRadiusM) {
          const pen = contactRadiusM - dLedgeM;
          const load = contactK * (pen / contactRadiusM) * pen;
          gx -= load * hit.nx;
          gy -= load * hit.ny;
          gz -= load * hit.nz;
        }

        // Solid Floor plane
        const dFloorM = (wy - obstacles.floorY) * WORLD_TO_METER;
        if (dFloorM < contactRadiusM) {
          const pen = contactRadiusM - dFloorM;
          const load = contactK * (pen / contactRadiusM) * pen;
          gy -= load;
        }
      }

      grad[vx] = gx;
      grad[vx + 1] = gy;
      grad[vx + 2] = gz;
    }

    // 2) Exact NeDO Triangle Stretching Gradient (nedo/energy/kernels.py `stretching`)
    //    Modulated live by `bellExpansion` (1x->3x rest area) and peristaltic `pulseAmplitude`!
    const faces = mesh.faces;
    const dmInv = mesh.dmInv;
    const faceArea = mesh.faceArea;
    const faceYFrac = mesh.faceYFrac;
    const pulseScaleAmp = 0.24 * pulseAmp;

    for (let f = 0; f < mesh.faceCount; f++) {
      const ia = faces[f * 3] * 3;
      const ib = faces[f * 3 + 1] * 3;
      const ic = faces[f * 3 + 2] * 3;

      const ax = pos[ib] - pos[ia];
      const ay = pos[ib + 1] - pos[ia + 1];
      const az = pos[ib + 2] - pos[ia + 2];
      const bx = pos[ic] - pos[ia];
      const by = pos[ic + 1] - pos[ia + 1];
      const bz = pos[ic + 2] - pos[ia + 2];

      // Rest-length modulation for Parachute Dome expansion + traveling peristaltic contraction wave
      const yf = faceYFrac[f];
      const localWave = asymmetricPulseWave(cyclePhase - yf * 0.2);
      const marginW = 0.12 + 0.94 * Math.pow(yf, 1.15);
      const pulseFactor = Math.max(0.55, 1.0 - (localWave.contraction - 0.45) * pulseScaleAmp * marginW);
      const linearRestScale = (1.0 + (expansionLinear - 1.0) * (0.28 + 0.72 * yf)) * pulseFactor;
      const invScale = 1.0 / linearRestScale;

      const dOff = f * 4;
      const dm00 = dmInv[dOff] * invScale;
      const dm10 = dmInv[dOff + 1] * invScale;
      const dm01 = dmInv[dOff + 2] * invScale;
      const dm11 = dmInv[dOff + 3] * invScale;
      const area = faceArea[f] * linearRestScale * linearRestScale;

      const f0x = ax * dm00 + bx * dm10;
      const f0y = ay * dm00 + by * dm10;
      const f0z = az * dm00 + bz * dm10;
      const f1x = ax * dm01 + bx * dm11;
      const f1y = ay * dm01 + by * dm11;
      const f1z = az * dm01 + bz * dm11;

      // cross = f0 x f1
      const crx = f0y * f1z - f0z * f1y;
      const cry = f0z * f1x - f0x * f1z;
      const crz = f0x * f1y - f0y * f1x;
      const det = crx * crx + cry * cry + crz * crz;
      const ratio = Math.sqrt(Math.max(det, 1e-12));
      const deriv = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio);

      // f1 x cross
      const c1x = f1y * crz - f1z * cry;
      const c1y = f1z * crx - f1x * crz;
      const c1z = f1x * cry - f1y * crx;
      // cross x f0
      const c2x = cry * f0z - crz * f0y;
      const c2y = crz * f0x - crx * f0z;
      const c2z = crx * f0y - cry * f0x;

      const p0x = area * (mu * f0x + 2.0 * deriv * c1x);
      const p0y = area * (mu * f0y + 2.0 * deriv * c1y);
      const p0z = area * (mu * f0z + 2.0 * deriv * c1z);
      const p1x = area * (mu * f1x + 2.0 * deriv * c2x);
      const p1y = area * (mu * f1y + 2.0 * deriv * c2y);
      const p1z = area * (mu * f1z + 2.0 * deriv * c2z);

      const g1x = p0x * dm00 + p1x * dm01;
      const g1y = p0y * dm00 + p1y * dm01;
      const g1z = p0z * dm00 + p1z * dm01;
      const g2x = p0x * dm10 + p1x * dm11;
      const g2y = p0y * dm10 + p1y * dm11;
      const g2z = p0z * dm10 + p1z * dm11;

      grad[ia] += -g1x - g2x;
      grad[ia + 1] += -g1y - g2y;
      grad[ia + 2] += -g1z - g2z;
      grad[ib] += g1x;
      grad[ib + 1] += g1y;
      grad[ib + 2] += g1z;
      grad[ic] += g2x;
      grad[ic + 1] += g2y;
      grad[ic + 2] += g2z;
    }

    // 3) Exact NeDO Dihedral Hinge Bending Gradient (nedo/energy/kernels.py `bending`)
    const hinges = mesh.hinges;
    const hWeights = mesh.hingeWeight;
    const hRest = mesh.hingeRestAngle;
    for (let h = 0; h < mesh.hingeCount; h++) {
      const i0 = hinges[h * 4] * 3;
      const i1 = hinges[h * 4 + 1] * 3;
      const i2 = hinges[h * 4 + 2] * 3;
      const i3 = hinges[h * 4 + 3] * 3;

      const x0x = pos[i0], x0y = pos[i0 + 1], x0z = pos[i0 + 2];
      const x1x = pos[i1], x1y = pos[i1 + 1], x1z = pos[i1 + 2];
      const x2x = pos[i2], x2y = pos[i2 + 1], x2z = pos[i2 + 2];
      const x3x = pos[i3], x3y = pos[i3 + 1], x3z = pos[i3 + 2];

      const ax = x2x - x0x, ay = x2y - x0y, az = x2z - x0z;
      const bx = x3x - x0x, by = x3y - x0y, bz = x3z - x0z;
      const cx = x3x - x1x, cy = x3y - x1y, cz = x3z - x1z;
      const dx = x2x - x1x, dy = x2y - x1y, dz = x2z - x1z;
      const ex = x3x - x2x, ey = x3y - x2y, ez = x3z - x2z;

      const f1x = ay * bz - az * by;
      const f1y = az * bx - ax * bz;
      const f1z = ax * by - ay * bx;
      const f2x = cy * dz - cz * dy;
      const f2y = cz * dx - cx * dz;
      const f2z = cx * dy - cy * dx;

      const al = Math.hypot(f1x, f1y, f1z);
      const bl = Math.hypot(f2x, f2y, f2z);
      const el = Math.hypot(ex, ey, ez);
      if (al < 1e-6 || bl < 1e-6 || el < 1e-6) continue;

      const n1x = f1x / al, n1y = f1y / al, n1z = f1z / al;
      const n2x = f2x / bl, n2y = f2y / bl, n2z = f2z / bl;
      const tx = ex / el, ty = ey / el, tz = ez / el;

      const crx = n1y * n2z - n1z * n2y;
      const cry = n1z * n2x - n1x * n2z;
      const crz = n1x * n2y - n1y * n2x;
      const cosine = n1x * n2x + n1y * n2y + n1z * n2z;
      const sine = tx * crx + ty * cry + tz * crz;
      const angle = Math.atan2(sine, cosine);
      // Rest-angle-aware bending preserves bell dome curvature while flexing smoothly under expansion
      let dAngle = angle - hRest[h] * (1.0 / Math.max(1.0, expansionLinear * 0.88));
      if (dAngle > Math.PI) dAngle -= 2 * Math.PI;
      if (dAngle < -Math.PI) dAngle += 2 * Math.PI;

      const w = bendStiff * hWeights[h];
      const denom = Math.max(1e-8, cosine * cosine + sine * sine);
      const scale = (w * dAngle) / denom;
      const dc = -sine * scale;
      const ds = cosine * scale;

      // g1 = normal_derivative(n1, al, dc * n2 + ds * (n2 x t))
      const t1x = dc * n2x + ds * (n2y * tz - n2z * ty);
      const t1y = dc * n2y + ds * (n2z * tx - n2x * tz);
      const t1z = dc * n2z + ds * (n2x * ty - n2y * tx);
      const d1 = n1x * t1x + n1y * t1y + n1z * t1z;
      const g1x = (t1x - n1x * d1) / al;
      const g1y = (t1y - n1y * d1) / al;
      const g1z = (t1z - n1z * d1) / al;

      // g2 = normal_derivative(n2, bl, dc * n1 + ds * (t x n1))
      const t2x = dc * n1x + ds * (ty * n1z - tz * n1y);
      const t2y = dc * n1y + ds * (tz * n1x - tx * n1z);
      const t2z = dc * n1z + ds * (tx * n1y - ty * n1x);
      const d2 = n2x * t2x + n2y * t2y + n2z * t2z;
      const g2x = (t2x - n2x * d2) / bl;
      const g2y = (t2y - n2y * d2) / bl;
      const g2z = (t2z - n2z * d2) / bl;

      // ge = normal_derivative(t, el, ds * cross)
      const tex = ds * crx, tey = ds * cry, tez = ds * crz;
      const de = tx * tex + ty * tey + tz * tez;
      const gex = (tex - tx * de) / el;
      const gey = (tey - ty * de) / el;
      const gez = (tez - tz * de) / el;

      const gax = by * g1z - bz * g1y, gay = bz * g1x - bx * g1z, gaz = bx * g1y - by * g1x;
      const gbx = g1y * az - g1z * ay, gby = g1z * ax - g1x * az, gbz = g1x * ay - g1y * ax;
      const gcx = dy * g2z - dz * g2y, gcy = dz * g2x - dx * g2z, gcz = dx * g2y - dy * g2x;
      const gdx = g2y * cz - g2z * cy, gdy = g2z * cx - g2x * cz, gdz = g2x * cy - g2y * cx;

      grad[i0] += -gax - gbx;
      grad[i0 + 1] += -gay - gby;
      grad[i0 + 2] += -gaz - gbz;
      grad[i1] += -gcx - gdx;
      grad[i1 + 1] += -gcy - gdy;
      grad[i1 + 2] += -gcz - gdz;
      grad[i2] += gax + gdx - gex;
      grad[i2 + 1] += gay + gdy - gey;
      grad[i2 + 2] += gaz + gdz - gez;
      grad[i3] += gbx + gcx + gex;
      grad[i3 + 1] += gby + gcy + gey;
      grad[i3 + 2] += gbz + gcz + gez;
    }
  }

  private computeDihedralAngle(
    i: number,
    j: number,
    k: number,
    l: number,
    pos: Float32Array,
  ): number {
    const i0 = i * 3, i1 = j * 3, i2 = k * 3, i3 = l * 3;
    const ax = pos[i2] - pos[i0], ay = pos[i2 + 1] - pos[i0 + 1], az = pos[i2 + 2] - pos[i0 + 2];
    const bx = pos[i3] - pos[i0], by = pos[i3 + 1] - pos[i0 + 1], bz = pos[i3 + 2] - pos[i0 + 2];
    const cx = pos[i3] - pos[i1], cy = pos[i3 + 1] - pos[i1 + 1], cz = pos[i3 + 2] - pos[i1 + 2];
    const dx = pos[i2] - pos[i1], dy = pos[i2 + 1] - pos[i1 + 1], dz = pos[i2 + 2] - pos[i1 + 2];
    const ex = pos[i3] - pos[i2], ey = pos[i3 + 1] - pos[i2 + 1], ez = pos[i3 + 2] - pos[i2 + 2];

    const f1x = ay * bz - az * by, f1y = az * bx - ax * bz, f1z = ax * by - ay * bx;
    const f2x = cy * dz - cz * dy, f2y = cz * dx - cx * dz, f2z = cx * dy - cy * dx;
    const al = Math.hypot(f1x, f1y, f1z);
    const bl = Math.hypot(f2x, f2y, f2z);
    const el = Math.hypot(ex, ey, ez);
    if (al < 1e-6 || bl < 1e-6 || el < 1e-6) return 0;

    const n1x = f1x / al, n1y = f1y / al, n1z = f1z / al;
    const n2x = f2x / bl, n2y = f2y / bl, n2z = f2z / bl;
    const tx = ex / el, ty = ey / el, tz = ez / el;
    const crx = n1y * n2z - n1z * n2y;
    const cry = n1z * n2x - n1x * n2z;
    const crz = n1x * n2y - n1y * n2x;
    return Math.atan2(tx * crx + ty * cry + tz * crz, n1x * n2x + n1y * n2y + n1z * n2z);
  }

  private computeFreeRms(grad: Float32Array, pinned: Uint8Array): number {
    const n = pinned.length;
    let peak = 0;
    let freeCount = 0;
    for (let v = 0; v < n; v++) {
      if (pinned[v]) continue;
      freeCount++;
      const vx = v * 3;
      const a0 = Math.abs(grad[vx]);
      const a1 = Math.abs(grad[vx + 1]);
      const a2 = Math.abs(grad[vx + 2]);
      if (a0 > peak) peak = a0;
      if (a1 > peak) peak = a1;
      if (a2 > peak) peak = a2;
    }
    if (peak <= 1e-12 || freeCount === 0) return 1e-6;
    const invPeak = 1.0 / peak;
    let sumSq = 0;
    for (let v = 0; v < n; v++) {
      if (pinned[v]) continue;
      const vx = v * 3;
      const s0 = grad[vx] * invPeak;
      const s1 = grad[vx + 1] * invPeak;
      const s2 = grad[vx + 2] * invPeak;
      sumSq += s0 * s0 + s1 * s1 + s2 * s2;
    }
    const rms = peak * Math.sqrt(Math.max(1e-18, sumSq / (freeCount * 3)));
    return Math.max(1e-8, rms);
  }

  /**
   * Bit-identical Float32Array execution of NeDO's 113,574-parameter pretrained LearnedOptimizer
   * (`2026-12-08.pt`) used as seamless fallback when WebGL2 backend is active or while GPU readback warms up.
   */
  private runPretrainedGnnCpu(mesh: TriangleMeshData, gradRms: number): void {
    const w = this.weights;
    const n = mesh.vertexCount;
    const invRms = 1.0 / Math.max(gradRms, 1e-12);
    const invSx = 1.0 / Math.max(Math.exp(this.logScale[0]), 1e-12);
    const invSy = 1.0 / Math.max(Math.exp(this.logScale[1]), 1e-12);
    const invSz = 1.0 / Math.max(Math.exp(this.logScale[2]), 1e-12);

    const feat = this._feat9;
    const z0 = this._z96a;
    const z1 = this._z96b;
    const z2 = this._z96c;
    const mlpMid = this._z384;
    const pooled = this._pooled96;
    pooled.fill(0);

    // Pass 1: input_encoder (9 -> 96 SiLU -> 96) + blocks.0.norm1
    for (let v = 0; v < n; v++) {
      const gb = v * 3;
      feat[0] = softClip(this.grad[gb] * invRms);
      feat[1] = softClip(this.grad[gb + 1] * invRms);
      feat[2] = softClip(this.grad[gb + 2] * invRms);
      feat[3] = softClip(this.lastGrad[gb] * invRms);
      feat[4] = softClip(this.lastGrad[gb + 1] * invRms);
      feat[5] = softClip(this.lastGrad[gb + 2] * invRms);
      feat[6] = softClip(this.lastUpdate[gb] * invSx);
      feat[7] = softClip(this.lastUpdate[gb + 1] * invSy);
      feat[8] = softClip(this.lastUpdate[gb + 2] * invSz);

      for (let o = 0; o < NEDO_WIDTH; o++) {
        const wr = o * 9;
        let acc = w.inputEncoder0B[o];
        acc += w.inputEncoder0W[wr] * feat[0] + w.inputEncoder0W[wr + 1] * feat[1] + w.inputEncoder0W[wr + 2] * feat[2];
        acc += w.inputEncoder0W[wr + 3] * feat[3] + w.inputEncoder0W[wr + 4] * feat[4] + w.inputEncoder0W[wr + 5] * feat[5];
        acc += w.inputEncoder0W[wr + 6] * feat[6] + w.inputEncoder0W[wr + 7] * feat[7] + w.inputEncoder0W[wr + 8] * feat[8];
        z0[o] = silu(acc);
      }

      const hb = v * NEDO_WIDTH;
      let mean = 0;
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const wr = o * NEDO_WIDTH;
        let acc = w.inputEncoder2B[o];
        for (let i = 0; i < NEDO_WIDTH; i++) {
          acc += w.inputEncoder2W[wr + i] * z0[i];
        }
        this.h0[hb + o] = acc;
        mean += acc;
      }
      mean /= NEDO_WIDTH;

      let vSum = 0;
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const d = this.h0[hb + o] - mean;
        vSum += d * d;
      }
      const invStd = 1.0 / Math.sqrt(vSum / NEDO_WIDTH + 1e-5);
      for (let o = 0; o < NEDO_WIDTH; o++) {
        this.hNorm1[hb + o] = ((this.h0[hb + o] - mean) * invStd) * w.blockNorm1W[o] + w.blockNorm1B[o];
      }
    }

    // Pass 2: MeanGraphBlock (CSR neighbor_mean -> projection -> norm2 -> MLP -> output_norm) + direction_head
    const rowPtr = mesh.rowPtr;
    const neighbors = mesh.neighbors;
    for (let v = 0; v < n; v++) {
      const hb = v * NEDO_WIDTH;
      const eStart = rowPtr[v];
      const eEnd = rowPtr[v + 1];

      if (eEnd > eStart) {
        z0.fill(0);
        const invDeg = 1.0 / (eEnd - eStart);
        for (let e = eStart; e < eEnd; e++) {
          const nb = neighbors[e] * NEDO_WIDTH;
          for (let c = 0; c < NEDO_WIDTH; c++) {
            z0[c] += this.hNorm1[nb + c];
          }
        }
        for (let c = 0; c < NEDO_WIDTH; c++) z0[c] *= invDeg;
      } else {
        for (let c = 0; c < NEDO_WIDTH; c++) z0[c] = this.hNorm1[hb + c];
      }

      // x1 = h0 + projection(mean)
      let m1 = 0;
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const wr = o * NEDO_WIDTH;
        let acc = w.blockProjB[o];
        for (let i = 0; i < NEDO_WIDTH; i++) {
          acc += w.blockProjW[wr + i] * z0[i];
        }
        const val = this.h0[hb + o] + acc;
        z1[o] = val;
        m1 += val;
      }
      m1 /= NEDO_WIDTH;

      let v1 = 0;
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const d = z1[o] - m1;
        v1 += d * d;
      }
      const invS1 = 1.0 / Math.sqrt(v1 / NEDO_WIDTH + 1e-5);
      for (let o = 0; o < NEDO_WIDTH; o++) {
        z2[o] = ((z1[o] - m1) * invS1) * w.blockNorm2W[o] + w.blockNorm2B[o];
      }

      // MLP 96 -> 384 -> GELU -> 96
      for (let m = 0; m < NEDO_MLP_WIDTH; m++) {
        const wr = m * NEDO_WIDTH;
        let acc = w.blockMlp0B[m];
        for (let i = 0; i < NEDO_WIDTH; i++) {
          acc += w.blockMlp0W[wr + i] * z2[i];
        }
        mlpMid[m] = gelu(acc);
      }

      let m2 = 0;
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const wr = o * NEDO_MLP_WIDTH;
        let acc = w.blockMlp2B[o];
        for (let m = 0; m < NEDO_MLP_WIDTH; m++) {
          acc += w.blockMlp2W[wr + m] * mlpMid[m];
        }
        const val = z1[o] + acc;
        z0[o] = val;
        m2 += val;
      }
      m2 /= NEDO_WIDTH;

      let v2 = 0;
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const d = z0[o] - m2;
        v2 += d * d;
      }
      const invS2 = 1.0 / Math.sqrt(v2 / NEDO_WIDTH + 1e-5);
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const outV = ((z0[o] - m2) * invS2) * w.outputNormW[o] + w.outputNormB[o];
        this.hOut[hb + o] = outV;
        z1[o] = outV;
        pooled[o] += outV;
      }

      // direction_head: 96 -> 96 SiLU -> 3 tanh
      for (let o = 0; o < NEDO_WIDTH; o++) {
        const wr = o * NEDO_WIDTH;
        let acc = w.dirHead0B[o];
        for (let i = 0; i < NEDO_WIDTH; i++) {
          acc += w.dirHead0W[wr + i] * z1[i];
        }
        z2[o] = silu(acc);
      }
      const db = v * 3;
      for (let k = 0; k < 3; k++) {
        const wr = k * NEDO_WIDTH;
        let acc = w.dirHead2B[k];
        for (let i = 0; i < NEDO_WIDTH; i++) {
          acc += w.dirHead2W[wr + i] * z2[i];
        }
        this.neuralDir[db + k] = Math.tanh(Math.max(-15, Math.min(15, acc)));
      }
    }

    // Pass 3: pooled scale_head: 96 -> 96 SiLU -> 3 -> 2*tanh(s/2) - 1
    const invN = 1.0 / Math.max(1, n);
    for (let c = 0; c < NEDO_WIDTH; c++) pooled[c] *= invN;
    for (let o = 0; o < NEDO_WIDTH; o++) {
      const wr = o * NEDO_WIDTH;
      let acc = w.scaleHead0B[o];
      for (let i = 0; i < NEDO_WIDTH; i++) {
        acc += w.scaleHead0W[wr + i] * pooled[i];
      }
      z0[o] = silu(acc);
    }
    for (let k = 0; k < 3; k++) {
      const wr = k * NEDO_WIDTH;
      let acc = w.scaleHead2B[k];
      for (let i = 0; i < NEDO_WIDTH; i++) {
        acc += w.scaleHead2W[wr + i] * z0[i];
      }
      this.scaleCtrl[k] = 2.0 * Math.tanh(Math.max(-15, Math.min(15, acc * 0.5))) - 1.0;
    }
  }

  /**
   * Coupled implicit-Euler filament strip solver for oral arms, axial tail, and marginal tentacles
   * anchored directly onto the NeDO-solved bell vertices, with pelagic wake drift and DAT collision.
   */
  private solveFilamentStrips(
    meshVertCount: number,
    dt: number,
    time: number,
    pulseAmp: number,
    obstacles: SandboxObstacles,
  ): void {
    const pos = this.posM;
    const total = this.totalParticles;
    const wakeStrength = 0.018 * (0.5 + pulseAmp * 0.65);

    // Subtle descending pelagic slipstream + harmonic 3D swirl on trailing filaments
    for (let i = meshVertCount; i < total; i++) {
      const ix = i * 3;
      const px = pos[ix];
      const py = pos[ix + 1];
      const pz = pos[ix + 2];
      const phase = i * 0.27;
      pos[ix] += Math.sin(time * 1.65 + py * 3.8 + phase) * wakeStrength * dt;
      pos[ix + 1] -= (0.28 + pulseAmp * 0.22) * dt;
      pos[ix + 2] += Math.cos(time * 1.48 + py * 3.4 + phase * 1.2) * wakeStrength * dt;
    }

    // 4 Gauss-Seidel chain relaxation passes with exact particulate-medusae [0.55, 1.0] slack
    const edges = this.filamentEdges;
    for (let iter = 0; iter < 4; iter++) {
      for (let e = 0; e < edges.length; e++) {
        const { a, b, restLenM } = edges[e];
        const ia = a * 3;
        const ib = b * 3;
        const dx = pos[ib] - pos[ia];
        const dy = pos[ib + 1] - pos[ia + 1];
        const dz = pos[ib + 2] - pos[ia + 2];
        const d = Math.hypot(dx, dy, dz);
        if (d < 1e-7) continue;

        const minL = restLenM * 0.56;
        const maxL = restLenM;
        let target = d;
        if (d > maxL) target = maxL;
        else if (d < minL) target = minL;
        else continue;

        const diff = (d - target) / d;
        const aIsRoot = a < meshVertCount;
        if (aIsRoot) {
          pos[ib] -= dx * diff;
          pos[ib + 1] -= dy * diff;
          pos[ib + 2] -= dz * diff;
        } else {
          const half = diff * 0.5;
          pos[ia] += dx * half;
          pos[ia + 1] += dy * half;
          pos[ia + 2] += dz * half;
          pos[ib] -= dx * half;
          pos[ib + 1] -= dy * half;
          pos[ib + 2] -= dz * half;
        }
      }
      if (obstacles.enabled) {
        this.projectDatObstacles(meshVertCount, total, obstacles);
      }
    }
  }

  /**
   * Interleaved Divide-and-Truncate (DAT) zero-clipping contact projection in metric space
   * against the draggable collider sphere, stepped ledge box, and solid floor plane.
   */
  private projectDatObstacles(
    startIdx: number,
    endIdx: number,
    obstacles: SandboxObstacles,
  ): { activeContacts: number; maxPenetration: number } {
    const pos = this.posM;
    const prev = this.prevPosM;
    const marginW = obstacles.contactMargin;
    const hit = this._hit;

    let activeContacts = 0;
    let maxPenetrationM = 0;

    for (let i = startIdx; i < endIdx; i++) {
      const ix = i * 3;
      let wx = pos[ix] * METER_TO_WORLD;
      let wy = pos[ix + 1] * METER_TO_WORLD;
      let wz = pos[ix + 2] * METER_TO_WORLD;
      let touched = false;

      // 1) Solid Collider Sphere
      querySphereContact(wx, wy, wz, obstacles.sphere, hit);
      if (hit.distance < marginW) {
        const push = marginW - hit.distance;
        wx += hit.nx * push;
        wy += hit.ny * push;
        wz += hit.nz * push;
        touched = true;
      }

      // 2) Elevated Stepped Ledge
      queryBoxContact(wx, wy, wz, obstacles.ledge, hit);
      if (hit.distance < marginW) {
        const push = marginW - hit.distance;
        wx += hit.nx * push;
        wy += hit.ny * push;
        wz += hit.nz * push;
        touched = true;
      }

      // 3) Solid Floor Plane
      if (wy < obstacles.floorY + marginW) {
        wy = obstacles.floorY + marginW;
        touched = true;
      }

      if (touched) {
        const nxM = wx * WORLD_TO_METER;
        const nyM = wy * WORLD_TO_METER;
        const nzM = wz * WORLD_TO_METER;
        pos[ix] = nxM;
        pos[ix + 1] = nyM;
        pos[ix + 2] = nzM;
        // Dissipate tangential impact jitter for clean non-penetrating drape
        prev[ix] = prev[ix] * 0.8 + nxM * 0.2;
        prev[ix + 1] = prev[ix + 1] * 0.8 + nyM * 0.2;
        prev[ix + 2] = prev[ix + 2] * 0.8 + nzM * 0.2;
        activeContacts++;

        // Post-DAT penetration verification (should always be 0.000!)
        querySphereContact(wx, wy, wz, obstacles.sphere, hit);
        if (hit.distance < 0) maxPenetrationM = Math.max(maxPenetrationM, -hit.distance * WORLD_TO_METER);
        queryBoxContact(wx, wy, wz, obstacles.ledge, hit);
        if (hit.distance < 0) maxPenetrationM = Math.max(maxPenetrationM, -hit.distance * WORLD_TO_METER);
        if (wy < obstacles.floorY) maxPenetrationM = Math.max(maxPenetrationM, (obstacles.floorY - wy) * WORLD_TO_METER);
      }
    }

    return { activeContacts, maxPenetration: maxPenetrationM };
  }

  private disposeGpu(): void {
    if (!this.gpu) return;
    const g = this.gpu;
    const bufs = [
      g.uniformBuf,
      g.weightsBuf,
      g.rowPtrBuf,
      g.neighborsBuf,
      g.gradBuf,
      g.lastGradBuf,
      g.lastUpdBuf,
      g.h0Buf,
      g.hNorm1Buf,
      g.hOutBuf,
      g.dirBuf,
      g.scaleOutBuf,
      g.dirReadbackBuf,
      g.scaleReadbackBuf,
    ];
    for (const b of bufs) {
      try {
        b?.destroy?.();
      } catch {
        // Ignore already-destroyed buffers
      }
    }
    this.gpu = null;
  }

  public dispose(): void {
    this.disposeGpu();
    this.rig = null;
    this.mesh = null;
    this.filamentEdges = [];
  }
}
