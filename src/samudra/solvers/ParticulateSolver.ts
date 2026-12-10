import * as THREE from 'three/webgpu';
import {
  buildHydrostaticRig,
  disposeHydrostaticRig,
  stepHydrostaticRig,
  type HydrostaticRigData,
} from '../physics/HydrostaticRig';
import type { AnatomyConfig, SpecimenRecipe } from '../types';
import type {
  IJellyfishSolver,
  SandboxColliderState,
  SandboxControlsState,
  SolverMaterialSet,
  SolverMetrics,
  SolverStepResult,
} from './JellyfishSolver';

/**
 * ParticulateSolver — wraps the existing `particulate-js` hydrostatic Verlet rig unchanged,
 * implementing the swappable `IJellyfishSolver` interface so the user can live-toggle between
 * `Particulate (CPU)` and `NeDO (WebGPU)` in the sandbox.
 */
export class ParticulateSolver implements IJellyfishSolver {
  public readonly kind = 'particulate' as const;
  public readonly rootGroup = new THREE.Group();
  public bellMesh: THREE.Mesh | null = null;
  public xrayLines: THREE.LineSegments | null = null;

  private rig: HydrostaticRigData | null = null;
  private subMesh: THREE.Mesh | null = null;
  private gonadMesh: THREE.Mesh | null = null;
  private curtainMeshes: THREE.Mesh[] = [];
  private tailMeshes: THREE.Mesh[] = [];
  private tentacleMeshes: THREE.Mesh[] = [];

  private physicsAccumulator = 0;
  private readonly fixedPhysicsMs = 1000 / 30;
  private lastAdvanceMs = 0;
  private lastSubsteps = 0;
  private dropOffsetY = 0;
  private dropVelY = 0;

  private readonly _v1 = new THREE.Vector3();

  public async init(
    anatomy: AnatomyConfig,
    materials: SolverMaterialSet,
    _sandbox: SandboxControlsState,
    _colliders: SandboxColliderState,
  ): Promise<void> {
    this.disposeMeshes();
    const rig = buildHydrostaticRig(anatomy);
    this.rig = rig;

    this.tentacleMeshes = rig.tentacleRuntimes.map((rt) => {
      const mesh = new THREE.Mesh(rt.geometry, materials.tentacleMat);
      mesh.renderOrder = 10;
      mesh.frustumCulled = false;
      this.rootGroup.add(mesh);
      return mesh;
    });

    this.tailMeshes = rig.tailRuntimes.map((rt) => {
      const mesh = new THREE.Mesh(rt.geometry, materials.tailMat);
      mesh.renderOrder = 12;
      mesh.frustumCulled = false;
      this.rootGroup.add(mesh);
      return mesh;
    });

    this.curtainMeshes = rig.curtainRuntimes.map((rt) => {
      const mesh = new THREE.Mesh(rt.geometry, materials.curtainMat);
      mesh.renderOrder = 15;
      mesh.frustumCulled = false;
      this.rootGroup.add(mesh);
      return mesh;
    });

    this.gonadMesh = new THREE.Mesh(rig.gonadGeometry, materials.gonadMat);
    this.gonadMesh.renderOrder = 20;
    this.gonadMesh.frustumCulled = false;
    this.rootGroup.add(this.gonadMesh);

    this.subMesh = new THREE.Mesh(rig.subumbrellaGeometry, materials.subMat);
    this.subMesh.renderOrder = 25;
    this.subMesh.frustumCulled = false;
    this.rootGroup.add(this.subMesh);

    this.bellMesh = new THREE.Mesh(rig.bellGeometry, materials.bellMat);
    this.bellMesh.renderOrder = 30;
    this.bellMesh.frustumCulled = false;
    this.rootGroup.add(this.bellMesh);

    this.xrayLines = new THREE.LineSegments(rig.xrayLineGeometry, materials.xrayMat);
    this.xrayLines.renderOrder = 40;
    this.xrayLines.frustumCulled = false;
    this.rootGroup.add(this.xrayLines);

    this.physicsAccumulator = 0;
    this.dropOffsetY = 0;
    this.dropVelY = 0;
    this.rootGroup.position.set(0, 0, 0);
  }

  public step(
    dtSec: number,
    simTime: number,
    recipe: SpecimenRecipe,
    sandbox: SandboxControlsState,
    colliders: SandboxColliderState,
  ): SolverStepResult {
    const rig = this.rig;
    if (!rig) {
      return {
        stepProgress: 1,
        contractPulse: 0,
        surgeY: 0,
        swimVelocity: 0,
        swimDistance: 0,
        localPosScale: 1,
        bellCenterY: 14,
        advanceMs: 0,
        substeps: 0,
      };
    }

    const hydro = recipe.hydrodynamics;
    const t0 = performance.now();
    let subSteps = 0;

    if (hydro.playing) {
      const scaledMs = dtSec * 1000 * (0.45 + hydro.pulseTempo * 1.15);
      this.physicsAccumulator += scaledMs;

      const effectiveStroke = sandbox.sandboxMode
        ? Math.max(0.05, sandbox.pulseStrength)
        : hydro.strokePower;

      while (this.physicsAccumulator >= this.fixedPhysicsMs && subSteps < 3) {
        stepHydrostaticRig(
          rig,
          simTime,
          this.fixedPhysicsMs * 0.001,
          effectiveStroke,
          hydro.vortexStrength,
        );

        // Simple analytic collider projection when testing Particulate in Sandbox Mode
        if (sandbox.sandboxMode && colliders.enabled) {
          this.projectSandboxColliders(rig, colliders, sandbox, this.fixedPhysicsMs * 0.001);
        }

        this.physicsAccumulator -= this.fixedPhysicsMs;
        subSteps++;
      }
    }

    // Smooth vertical gravity preview when Air Drop is selected in Particulate mode
    if (sandbox.sandboxMode && sandbox.gravityMode === 'airDrop' && hydro.playing) {
      const drag = 0.65 + sandbox.bellExpansion * 1.8;
      this.dropVelY += (-34 - this.dropVelY * drag) * dtSec;
      this.dropOffsetY += this.dropVelY * dtSec;
      const minY = colliders.floorY + 18;
      if (this.dropOffsetY < minY) {
        this.dropOffsetY = minY;
        this.dropVelY = 0;
      }
      this.rootGroup.position.y = this.dropOffsetY;
    } else if (!sandbox.sandboxMode || sandbox.gravityMode === 'underwater') {
      this.dropOffsetY *= Math.exp(-3.5 * dtSec);
      this.dropVelY = 0;
      this.rootGroup.position.y = this.dropOffsetY;
    }

    this.lastAdvanceMs = performance.now() - t0;
    this.lastSubsteps = subSteps;

    const stepProgress = Math.max(0, Math.min(1, this.physicsAccumulator / this.fixedPhysicsMs));
    const liveSwimDist = rig.swimDistance + rig.swimVelocity * (this.physicsAccumulator * 0.001);

    return {
      stepProgress,
      contractPulse: rig.contractPulse,
      surgeY: rig.surgeY + this.dropOffsetY,
      swimVelocity: rig.swimVelocity,
      swimDistance: liveSwimDist,
      localPosScale: 1.0,
      bellCenterY: 14.0 + rig.surgeY * 0.5,
      advanceMs: this.lastAdvanceMs,
      substeps: subSteps,
    };
  }

  /** Lightweight particle-vs-analytic collider push for side-by-side Particulate vs NeDO comparison */
  private projectSandboxColliders(
    rig: HydrostaticRigData,
    colliders: SandboxColliderState,
    _sandbox: SandboxControlsState,
    _dtSec: number,
  ): void {
    const pos = rig.system.positions;
    const weights = rig.system.weights;
    const count = weights.length;
    const offY = this.rootGroup.position.y;
    const floorLocalY = colliders.floorY - offY + 0.6;

    const sx = colliders.sphereCenter[0];
    const sy = colliders.sphereCenter[1] - offY;
    const sz = colliders.sphereCenter[2];
    const sRad = colliders.sphereRadius + 0.8;
    const sRadSq = sRad * sRad;

    const lx = colliders.ledgeCenter[0];
    const ly = colliders.ledgeCenter[1] - offY;
    const lz = colliders.ledgeCenter[2];
    const hx = colliders.ledgeHalfExtents[0] + 0.6;
    const hy = colliders.ledgeHalfExtents[1] + 0.6;
    const hz = colliders.ledgeHalfExtents[2] + 0.6;

    for (let i = 5; i < count; i++) {
      if (weights[i] <= 0) continue;
      const ix = i * 3;
      let px = pos[ix];
      let py = pos[ix + 1];
      let pz = pos[ix + 2];

      // Floor plane
      if (py < floorLocalY) {
        py = floorLocalY;
      }

      // Sphere collider
      const dx = px - sx;
      const dy = py - sy;
      const dz = pz - sz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq < sRadSq && dSq > 1e-6) {
        const invD = sRad / Math.sqrt(dSq);
        px = sx + dx * invD;
        py = sy + dy * invD;
        pz = sz + dz * invD;
      }

      // Raised ledge AABB
      const bx = px - lx;
      const by = py - ly;
      const bz = pz - lz;
      if (Math.abs(bx) < hx && Math.abs(by) < hy && Math.abs(bz) < hz) {
        const penX = hx - Math.abs(bx);
        const penY = hy - Math.abs(by);
        const penZ = hz - Math.abs(bz);
        if (penY <= penX && penY <= penZ) {
          py = ly + (by >= 0 ? hy : -hy);
        } else if (penX <= penZ) {
          px = lx + (bx >= 0 ? hx : -hx);
        } else {
          pz = lz + (bz >= 0 ? hz : -hz);
        }
      }

      pos[ix] = px;
      pos[ix + 1] = py;
      pos[ix + 2] = pz;
    }
    rig.positionAttr.needsUpdate = true;
  }

  public updateColliders(_colliders: SandboxColliderState): void {
    // Colliders are evaluated directly from live SandboxColliderState inside step()
  }

  public applySandboxConfig(_sandbox: SandboxControlsState): void {
    // Applied live on next step()
  }

  public resetDrop(_colliders: SandboxColliderState, sandbox: SandboxControlsState): void {
    this.dropOffsetY = sandbox.gravityMode === 'airDrop' ? 28 : 0;
    this.dropVelY = 0;
    this.rootGroup.position.y = this.dropOffsetY;
  }

  public applyCursorWake(pos: THREE.Vector3, vel: THREE.Vector3, active: boolean): void {
    if (!this.rig) return;
    this.rig.vortexForce.cursorPos.copy(pos);
    this.rig.vortexForce.cursorVel.copy(vel);
    this.rig.vortexForce.cursorActive = active;
  }

  public getFramingBox(out: THREE.Box3): boolean {
    if (!this.rig) return false;
    out.makeEmpty();
    const pos = this.rig.system.positions;
    const offY = this.rootGroup.position.y;
    for (let i = 0; i < pos.length; i += 3) {
      const x = pos[i];
      const y = pos[i + 1] + offY;
      const z = pos[i + 2];
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        this._v1.set(x, y, z);
        out.expandByPoint(this._v1);
      }
    }
    return !out.isEmpty();
  }

  public getMetrics(): Omit<SolverMetrics, 'fps'> {
    return {
      advanceMs: this.lastAdvanceMs,
      substeps: this.lastSubsteps,
      solverKind: 'particulate',
      backendTag: 'Particulate.js (CPU Verlet)',
      bindingMode: 'cpu-buffer',
      vertexCount: this.rig ? this.rig.system.weights.length : 0,
      validationSummary: 'Hydrostatic Verlet · Active',
    };
  }

  private disposeMeshes(): void {
    const remove = (m: THREE.Object3D | null) => {
      if (m) this.rootGroup.remove(m);
    };
    remove(this.bellMesh);
    remove(this.subMesh);
    remove(this.gonadMesh);
    remove(this.xrayLines);
    for (const m of this.curtainMeshes) remove(m);
    for (const m of this.tailMeshes) remove(m);
    for (const m of this.tentacleMeshes) remove(m);

    this.bellMesh = null;
    this.subMesh = null;
    this.gonadMesh = null;
    this.xrayLines = null;
    this.curtainMeshes = [];
    this.tailMeshes = [];
    this.tentacleMeshes = [];

    if (this.rig) {
      disposeHydrostaticRig(this.rig);
      this.rig = null;
    }
  }

  public dispose(): void {
    this.disposeMeshes();
  }
}
