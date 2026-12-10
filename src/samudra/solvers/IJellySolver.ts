import * as THREE from 'three/webgpu';
import type { HydrostaticRigData } from '../physics/HydrostaticRig';

export type JellySolverId = 'particulate' | 'nedo-webgpu';

export interface JellyMorphParams {
  /** Rest-area / radial bell expansion multiplier: 1.0 (base) -> 3.0 (Parachute Dome) */
  bellExpansion: number;
  /** Material stiffness: 0.0 (soft biological gel) -> 1.0 (rigid viscoelastic armor) */
  stiffness: number;
  /** Swimming peristaltic contraction wave strength: 0.0 -> 1.5 */
  pulseAmplitude: number;
}

export const DEFAULT_JELLY_MORPH: JellyMorphParams = {
  bellExpansion: 1.0,
  stiffness: 0.25,
  pulseAmplitude: 0.85,
};

export interface SolidSphereObstacle {
  center: THREE.Vector3;
  velocity: THREE.Vector3;
  radius: number;
}

export interface SolidBoxLedge {
  min: THREE.Vector3;
  max: THREE.Vector3;
}

export interface SandboxObstacles {
  enabled: boolean;
  /** Draggable solid collider sphere */
  sphere: SolidSphereObstacle;
  /** Solid horizontal floor plane Y coordinate */
  floorY: number;
  /** Elevated stepped ledge box for draping / overhang zero-clipping tests */
  ledge: SolidBoxLedge;
  /** World-space drag offset applied to the jellyfish anchor spine (drag jelly into obstacles!) */
  jellyOffset: THREE.Vector3;
  /** Velocity of the dragged jellyfish offset */
  jellyDragVelocity: THREE.Vector3;
  /** Contact thickness margin to prevent any visual clipping */
  contactMargin: number;
}

export function createDefaultSandboxObstacles(): SandboxObstacles {
  return {
    enabled: false,
    sphere: {
      center: new THREE.Vector3(24, 6, 8),
      velocity: new THREE.Vector3(0, 0, 0),
      radius: 11.5,
    },
    floorY: -44,
    ledge: {
      min: new THREE.Vector3(-42, -44, -22),
      max: new THREE.Vector3(-8, -14, 22),
    },
    jellyOffset: new THREE.Vector3(0, 0, 0),
    jellyDragVelocity: new THREE.Vector3(0, 0, 0),
    contactMargin: 0.75,
  };
}

export interface SolverStepParams {
  time: number;
  dtSec: number;
  strokePower: number;
  vortexStrength: number;
  morph: JellyMorphParams;
  obstacles: SandboxObstacles;
  onStrokePeak?: () => void;
}

export interface SolverStepMetrics {
  /** Solver wall-clock execution time for this step in milliseconds */
  stepMs: number;
  /** Number of solver iterations executed */
  iterations: number;
  /** Number of vertices actively in obstacle contact */
  activeContacts: number;
  /** Maximum residual penetration after DAT / projection (0.00 = zero clipping) */
  maxPenetration: number;
  /** Active execution backend label */
  backendLabel: string;
}

/**
 * Clean swappable soft-body solver contract separating physics integration
 * (Particulate.js CPU vs NeDO WebGPU/WGSL Neural Optimizer) from Three.js TSL rendering.
 */
export interface IJellySolver {
  readonly id: JellySolverId;
  readonly label: string;
  readonly backendLabel: string;

  /** Bind solver to the active jellyfish rig and optional WebGPU renderer */
  attach(rig: HydrostaticRigData, renderer?: THREE.WebGPURenderer | null): void;

  /** Advance one physics step and update rig.system.positions / geometry normals / skinning */
  step(params: SolverStepParams): SolverStepMetrics;

  /** Release any GPU buffers or solver resources */
  dispose(): void;
}

/**
 * Exact signed distance & outward unit normal from a point to an axis-aligned box (ledge)
 * plus sphere & floor plane, used for both implicit contact gradients and zero-clipping DAT projection.
 */
export interface ObstacleContactHit {
  hit: boolean;
  /** Signed distance (< margin means active contact; < 0 means penetrating) */
  distance: number;
  nx: number;
  ny: number;
  nz: number;
  /** Closest surface point */
  px: number;
  py: number;
  pz: number;
  /** Obstacle surface velocity (for Coulomb slip friction) */
  vx: number;
  vy: number;
  vz: number;
}

export function querySphereContact(
  x: number,
  y: number,
  z: number,
  sphere: SolidSphereObstacle,
  out: ObstacleContactHit,
): void {
  const dx = x - sphere.center.x;
  const dy = y - sphere.center.y;
  const dz = z - sphere.center.z;
  const dSq = dx * dx + dy * dy + dz * dz;
  const d = Math.sqrt(dSq);
  let nx = 0;
  let ny = 1;
  let nz = 0;
  if (d > 1e-6) {
    const inv = 1 / d;
    nx = dx * inv;
    ny = dy * inv;
    nz = dz * inv;
  }
  out.distance = d - sphere.radius;
  out.nx = nx;
  out.ny = ny;
  out.nz = nz;
  out.px = sphere.center.x + nx * sphere.radius;
  out.py = sphere.center.y + ny * sphere.radius;
  out.pz = sphere.center.z + nz * sphere.radius;
  out.vx = sphere.velocity.x;
  out.vy = sphere.velocity.y;
  out.vz = sphere.velocity.z;
  out.hit = true;
}

export function queryBoxContact(
  x: number,
  y: number,
  z: number,
  box: SolidBoxLedge,
  out: ObstacleContactHit,
): void {
  const cx = Math.max(box.min.x, Math.min(box.max.x, x));
  const cy = Math.max(box.min.y, Math.min(box.max.y, y));
  const cz = Math.max(box.min.z, Math.min(box.max.z, z));

  const dx = x - cx;
  const dy = y - cy;
  const dz = z - cz;
  const dSq = dx * dx + dy * dy + dz * dz;

  if (dSq > 1e-10) {
    // Outside box
    const d = Math.sqrt(dSq);
    const inv = 1 / d;
    out.distance = d;
    out.nx = dx * inv;
    out.ny = dy * inv;
    out.nz = dz * inv;
    out.px = cx;
    out.py = cy;
    out.pz = cz;
  } else {
    // Inside box: push out along nearest face
    const dLeft = x - box.min.x;
    const dRight = box.max.x - x;
    const dBottom = y - box.min.y;
    const dTop = box.max.y - y;
    const dBack = z - box.min.z;
    const dFront = box.max.z - z;

    let minD = dTop;
    let nx = 0;
    let ny = 1;
    let nz = 0;
    let px = x;
    let py = box.max.y;
    let pz = z;

    if (dRight < minD) {
      minD = dRight;
      nx = 1; ny = 0; nz = 0;
      px = box.max.x; py = y; pz = z;
    }
    if (dLeft < minD) {
      minD = dLeft;
      nx = -1; ny = 0; nz = 0;
      px = box.min.x; py = y; pz = z;
    }
    if (dFront < minD) {
      minD = dFront;
      nx = 0; ny = 0; nz = 1;
      px = x; py = y; pz = box.max.z;
    }
    if (dBack < minD) {
      minD = dBack;
      nx = 0; ny = 0; nz = -1;
      px = x; py = y; pz = box.min.z;
    }
    if (dBottom < minD) {
      minD = dBottom;
      nx = 0; ny = -1; nz = 0;
      px = x; py = box.min.y; pz = z;
    }

    out.distance = -minD;
    out.nx = nx;
    out.ny = ny;
    out.nz = nz;
    out.px = px;
    out.py = py;
    out.pz = pz;
  }

  out.vx = 0;
  out.vy = 0;
  out.vz = 0;
  out.hit = true;
}
