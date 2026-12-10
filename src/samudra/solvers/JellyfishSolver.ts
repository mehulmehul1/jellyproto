import type * as THREE from 'three/webgpu';
import type { AnatomyConfig, SpecimenRecipe } from '../types';

export type SolverKind = 'particulate' | 'nedo';
export type GravityMode = 'underwater' | 'airDrop';
export type StiffnessPreset = 'jelly' | 'silk' | 'firmGel' | 'canvas';

/**
 * Shared SI conversion between Samudra scene units and NeDO WebGPU physics meters.
 * 1 scene unit = 0.0175 m  <=>  1 m ≈ 57.14 scene units.
 * A Samudra jellyfish (bellRadius ~ 20 units) has a realistic ~0.70 m diameter in NeDO meter space.
 * Floor plane sits at y = 0.0 m in NeDO <=> y = -36 scene units in Samudra space.
 */
export const NEDO_METERS_PER_UNIT = 0.0175;
export const NEDO_UNITS_PER_METER = 1 / NEDO_METERS_PER_UNIT;
export const SANDBOX_FLOOR_Y = -36;

export interface SandboxColliderState {
  enabled: boolean;
  /** Scene-unit Y coordinate of the analytic floor plane (maps to y = 0 m in NeDO) */
  floorY: number;
  /** Scene-unit center of the raised ledge box collider */
  ledgeCenter: [number, number, number];
  /** Scene-unit half-extents of the raised ledge box collider */
  ledgeHalfExtents: [number, number, number];
  /** Scene-unit center of the mouse-draggable sphere collider */
  sphereCenter: [number, number, number];
  /** Scene-unit radius of the mouse-draggable sphere collider */
  sphereRadius: number;
}

export interface SandboxControlsState {
  sandboxMode: boolean;
  solverKind: SolverKind;
  gravityMode: GravityMode;
  /** 0.0..1.5: radial billowing & upward canopy air-drag (Parachute Dome feel) */
  bellExpansion: number;
  /** Material stiffness preset spanning soft membrane to rigid armor */
  stiffnessPreset: StiffnessPreset;
  /** 0.0..1.5: swimming contraction & thrust force multiplier */
  pulseStrength: number;
}

export interface SolverMetrics {
  fps: number;
  advanceMs: number;
  substeps: number;
  solverKind: SolverKind;
  backendTag: string;
  bindingMode: string;
  vertexCount: number;
  validationSummary: string;
}

export interface SolverMaterialSet {
  bellMat: THREE.MeshPhysicalNodeMaterial;
  subMat: THREE.MeshPhysicalNodeMaterial;
  gonadMat: THREE.MeshStandardNodeMaterial;
  curtainMat: THREE.MeshPhysicalNodeMaterial;
  tailMat: THREE.MeshPhysicalNodeMaterial;
  tentacleMat: THREE.MeshStandardNodeMaterial;
  xrayMat: THREE.LineBasicNodeMaterial;
}

export interface SolverStepResult {
  stepProgress: number;
  contractPulse: number;
  surgeY: number;
  swimVelocity: number;
  swimDistance: number;
  localPosScale: number;
  bellCenterY: number;
  advanceMs: number;
  substeps: number;
}

export interface IJellyfishSolver {
  readonly kind: SolverKind;
  readonly rootGroup: THREE.Group;
  readonly bellMesh: THREE.Mesh | null;
  readonly xrayLines: THREE.LineSegments | null;

  init(
    anatomy: AnatomyConfig,
    materials: SolverMaterialSet,
    sandbox: SandboxControlsState,
    colliders: SandboxColliderState,
  ): Promise<void>;

  step(
    dtSec: number,
    simTime: number,
    recipe: SpecimenRecipe,
    sandbox: SandboxControlsState,
    colliders: SandboxColliderState,
  ): SolverStepResult;

  updateColliders(colliders: SandboxColliderState): void;
  applySandboxConfig(sandbox: SandboxControlsState): void;
  resetDrop(colliders: SandboxColliderState, sandbox: SandboxControlsState): void;
  applyCursorWake(pos: THREE.Vector3, vel: THREE.Vector3, active: boolean): void;
  getFramingBox(out: THREE.Box3): boolean;
  getMetrics(): Omit<SolverMetrics, 'fps'>;
  dispose(): void;
}

export function createDefaultSandboxColliders(): SandboxColliderState {
  // Floor at y = -36 (0.0 m in NeDO), raised ledge on right, draggable sphere below & slightly left of JELLY
  return {
    enabled: false,
    floorY: SANDBOX_FLOOR_Y,
    ledgeCenter: [26, SANDBOX_FLOOR_Y + 12, -4],
    ledgeHalfExtents: [16, 12, 16],
    sphereCenter: [-6, SANDBOX_FLOOR_Y + 18, 4],
    sphereRadius: 12.5,
  };
}

export function createDefaultSandboxControls(initialSandboxMode: boolean): SandboxControlsState {
  return {
    sandboxMode: initialSandboxMode,
    solverKind: initialSandboxMode ? 'nedo' : 'particulate',
    gravityMode: 'underwater',
    bellExpansion: 0.45,
    stiffnessPreset: 'jelly',
    pulseStrength: 0.85,
  };
}

export function sceneToNedoVec(
  scenePos: readonly [number, number, number],
  floorY: number = SANDBOX_FLOOR_Y,
): [number, number, number] {
  return [
    scenePos[0] * NEDO_METERS_PER_UNIT,
    (scenePos[1] - floorY) * NEDO_METERS_PER_UNIT,
    scenePos[2] * NEDO_METERS_PER_UNIT,
  ];
}
