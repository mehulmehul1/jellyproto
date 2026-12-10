import * as THREE from 'three/webgpu';
import * as Particulate from 'particulate';
import {
  createOralCurtainRuntime,
  createTailRuntime,
  createTentacleRuntime,
  updateOralCurtainRuntime,
  updateTailRuntime,
  updateTentacleRuntime,
  type OralCurtainChain,
  type SkinnedCurtainRuntime,
  type SkinnedTailRuntime,
  type SkinnedTentacleRuntime,
  type TailStrandChain,
  type TentacleStrandChain,
} from '../physics/HydrostaticRig';
import type { AnatomyConfig } from '../types';
import type {
  SandboxColliderState,
  SandboxControlsState,
  SolverMaterialSet,
} from './JellyfishSolver';

export interface AppendageAnchorSpec {
  /** Initial 3D world position in Samudra scene units */
  position: [number, number, number];
  /** Sim vertex index on the NeDO volumetric bell tet mesh that drives this anchor */
  simVertexIndex: number;
  /** Outward radial direction in XZ */
  radialX: number;
  radialZ: number;
}

interface PinnedRootBinding {
  pin: Particulate.PointConstraint;
  particleIndex: number;
  simVertexIndex: number;
  offsetY: number;
  offsetRadial: number;
}

class AppendageFluidForce extends Particulate.Force {
  public time = 0;
  public gravityY = -8.5;
  public swayGain = 1.0;
  public slipstreamDown = -14.0;
  public cursorActive = false;
  public cursorPos = new THREE.Vector3();
  public cursorVel = new THREE.Vector3();

  private isPinnedMask: Uint8Array;

  constructor(isPinnedMask: Uint8Array) {
    super();
    this.isPinnedMask = isPinnedMask;
  }

  override applyForce(ix: number, f0: Float32Array, p0: Float32Array, _p1: Float32Array): void {
    const pIdx = ix / 3;
    if (this.isPinnedMask[pIdx]) return;

    const x = p0[ix];
    const y = p0[ix + 1];
    const z = p0[ix + 2];
    const t = this.time;

    const phaseY = y * 0.068 + t * 2.05;
    const waveX =
      (Math.sin(phaseY + z * 0.045) * 4.2 + Math.cos(y * 0.11 - t * 1.45 + x * 0.05) * 2.2) *
      this.swayGain;
    const waveZ =
      (Math.cos(phaseY - x * 0.045) * 4.2 + Math.sin(y * 0.11 - t * 1.38 - z * 0.05) * 2.2) *
      this.swayGain;

    f0[ix] += waveX;
    f0[ix + 1] += this.gravityY + this.slipstreamDown;
    f0[ix + 2] += waveZ;

    if (this.cursorActive) {
      const cdx = x - this.cursorPos.x;
      const cdy = y - this.cursorPos.y;
      const cdz = z - this.cursorPos.z;
      const dSq = cdx * cdx + cdy * cdy + cdz * cdz;
      const maxR = 46.0;
      if (dSq < maxR * maxR) {
        const dist = Math.sqrt(dSq);
        const falloff = 1.0 - dist / maxR;
        const influence = falloff * falloff;
        f0[ix] += this.cursorVel.x * influence * 54.0 + (cdx / (dist + 2.0)) * influence * 10.0;
        f0[ix + 1] += this.cursorVel.y * influence * 54.0 + (cdy / (dist + 2.0)) * influence * 8.0;
        f0[ix + 2] += this.cursorVel.z * influence * 54.0 + (cdz / (dist + 2.0)) * influence * 10.0;
      }
    }
  }
}

function cubicMassRamp(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return 0.08 + 0.92 * c * c * c;
}

/**
 * VerletAppendages — Silky smooth Particulate.js Verlet simulation for Oral Curtains,
 * Central Tail, and Marginal Tentacles in the Hybrid NeDO architecture.
 *
 * - Roots are dynamically pinned every frame to the live deformed underside/rim vertices
 *   of the NeDO volumetric Neo-Hookean bell (zero detachment, zero needle-triangle explosions!).
 * - All particles resolve analytical collisions + friction against the sandbox floor plane,
 *   raised ledge box, and mouse-draggable sphere so tentacles drape cleanly over obstacles.
 */
export class VerletAppendages {
  public readonly group = new THREE.Group();

  private system: Particulate.ParticleSystem;
  private fluidForce: AppendageFluidForce;
  private rootBindings: PinnedRootBinding[] = [];
  private isPinnedMask: Uint8Array;
  private parentIndices: Int32Array;
  private restPositions: Float32Array;

  private curtainRuntimes: SkinnedCurtainRuntime[] = [];
  private tailRuntimes: SkinnedTailRuntime[] = [];
  private tentacleRuntimes: SkinnedTentacleRuntime[] = [];
  private meshes: THREE.Mesh[] = [];

  private physicsAccumulator = 0;
  private readonly fixedPhysicsMs = 1000 / 30;

  constructor(
    anatomy: AnatomyConfig,
    materials: SolverMaterialSet,
    crownAnchors: AppendageAnchorSpec[],
    marginAnchors: AppendageAnchorSpec[],
    centerUndersideAnchor: AppendageAnchorSpec,
  ) {
    const verts: number[] = [];
    const weights: number[] = [];
    const pinnedFlags: number[] = [];
    const constraints: Particulate.DistanceConstraint[] = [];
    const rootBindingsSpec: Array<{
      particleIndex: number;
      simVertexIndex: number;
      pos: [number, number, number];
      offsetY: number;
      offsetRadial: number;
    }> = [];

    const pushVert = (x: number, y: number, z: number, weight: number, pinned: boolean): number => {
      const idx = verts.length / 3;
      verts.push(x, y, z);
      weights.push(pinned ? 0 : weight);
      pinnedFlags.push(pinned ? 1 : 0);
      return idx;
    };

    const oralChains: OralCurtainChain[] = [];
    const tailChains: TailStrandChain[] = [];
    const tentacleChains: TentacleStrandChain[] = [];

    // ── 1. ORAL SILK CURTAINS (anchored to crown underside of NeDO volumetric bell) ──
    const armCount = Math.max(2, Math.min(8, Math.round(anatomy.oralArmCount)));
    const armNodes = 20;
    const armStepLen = anatomy.oralArmLength / armNodes;
    const baseWidth = Math.max(2.6, anatomy.bellRadius * 0.2);

    for (let a = 0; a < armCount; a++) {
      const anchor = crownAnchors[a % crownAnchors.length];
      const [ax, ay, az] = anchor.position;
      const rx = anchor.radialX;
      const rz = anchor.radialZ;
      const tx = -rz;
      const tz = rx;

      const rootMid = pushVert(ax, ay, az, 0, true);
      rootBindingsSpec.push({
        particleIndex: rootMid,
        simVertexIndex: anchor.simVertexIndex,
        pos: [ax, ay, az],
        offsetY: 0,
        offsetRadial: 0,
      });

      const rootOutX = ax + rx * baseWidth * 0.65;
      const rootOutZ = az + rz * baseWidth * 0.65;
      const rootOut = pushVert(rootOutX, ay - 0.5, rootOutZ, 0, true);
      rootBindingsSpec.push({
        particleIndex: rootOut,
        simVertexIndex: anchor.simVertexIndex,
        pos: [rootOutX, ay - 0.5, rootOutZ],
        offsetY: -0.5,
        offsetRadial: baseWidth * 0.65,
      });

      const midribIndices: number[] = [rootMid];
      const outerIndices: number[] = [rootOut];

      for (let s = 1; s <= armNodes; s++) {
        const t = s / armNodes;
        const flare = baseWidth * (0.45 + 0.55 * Math.sin(t * Math.PI * 0.8)) * (1 - t * 0.55);
        const sway = Math.sin(t * Math.PI * 1.9 + a * 1.57) * 2.2 * t;
        const mx = ax + rx * (t * 2.2) + tx * sway;
        const my = ay - s * armStepLen;
        const mz = az + rz * (t * 2.2) + tz * sway;
        const mIdx = pushVert(mx, my, mz, cubicMassRamp(t) * 0.9, false);
        const oIdx = pushVert(mx + rx * flare, my, mz + rz * flare, cubicMassRamp(t) * 0.72, false);
        midribIndices.push(mIdx);
        outerIndices.push(oIdx);
      }

      for (let s = 1; s < midribIndices.length; s++) {
        const m0 = midribIndices[s - 1];
        const m1 = midribIndices[s];
        const o0 = outerIndices[s - 1];
        const o1 = outerIndices[s];
        const dm = Math.max(0.15, Particulate.Vec3.distance(verts, m0, m1));
        const doLen = Math.max(0.15, Particulate.Vec3.distance(verts, o0, o1));
        const crossD = Math.max(0.15, Particulate.Vec3.distance(verts, m1, o1));
        constraints.push(Particulate.DistanceConstraint.create([dm * 0.58, dm], [m0, m1]));
        constraints.push(Particulate.DistanceConstraint.create([doLen * 0.58, doLen], [o0, o1]));
        constraints.push(Particulate.DistanceConstraint.create([crossD * 0.62, crossD * 1.25], [m1, o1]));
      }

      oralChains.push({
        midribIndices,
        outerIndices,
        variant: anatomy.oralArmsVariant,
        armIndex: a,
        phaseOffset: a * 1.57,
        baseWidth,
        ruffleDepth: anatomy.oralRuffleDepth,
      });
    }

    // ── 2. CENTRAL AXIAL TAIL (anchored cleanly to underside center of NeDO bell) ──
    if (anatomy.tailVariant !== 'none') {
      const strandTotal = anatomy.tailVariant === 'ribbonTassels' ? 3 : 1;
      const tailNodes = 24;
      const [cx, cy, cz] = centerUndersideAnchor.position;

      for (let ti = 0; ti < strandTotal; ti++) {
        const ang = (ti / strandTotal) * Math.PI * 2 + 0.35;
        const offR = strandTotal === 1 ? 0 : 1.6;
        const rx = cx + Math.cos(ang) * offR;
        const rz = cz + Math.sin(ang) * offR;
        const rootIdx = pushVert(rx, cy, rz, 0, true);
        rootBindingsSpec.push({
          particleIndex: rootIdx,
          simVertexIndex: centerUndersideAnchor.simVertexIndex,
          pos: [rx, cy, rz],
          offsetY: 0,
          offsetRadial: 0,
        });

        const len = anatomy.tailLength * (strandTotal === 1 ? 1.0 : 0.85 + ti * 0.08);
        const stepLen = len / tailNodes;
        const nodeIndices: number[] = [rootIdx];
        for (let s = 1; s <= tailNodes; s++) {
          const t = s / tailNodes;
          const sway = Math.sin(t * Math.PI * 2.1 + ti * 1.8) * 2.0 * t;
          const idx = pushVert(
            rx + Math.cos(ang) * sway,
            cy - s * stepLen,
            rz + Math.sin(ang) * sway,
            cubicMassRamp(t) * 1.0,
            false,
          );
          nodeIndices.push(idx);
        }
        for (let s = 1; s < nodeIndices.length; s++) {
          const a = nodeIndices[s - 1];
          const b = nodeIndices[s];
          const d = Math.max(0.15, Particulate.Vec3.distance(verts, a, b));
          constraints.push(Particulate.DistanceConstraint.create([d * 0.56, d], [a, b]));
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

    // ── 3. MARGINAL TENTACLES (anchored cleanly around the live deformed rim of NeDO bell) ──
    if (anatomy.tentacleVariant !== 'none' && marginAnchors.length > 0) {
      const strandCount = Math.max(8, Math.min(36, Math.round(anatomy.tentacleCount)));
      const strandNodes = 26;

      for (let i = 0; i < strandCount; i++) {
        const anchor = marginAnchors[Math.floor((i / strandCount) * marginAnchors.length)];
        const [bx, by, bz] = anchor.position;
        const rx = anchor.radialX;
        const rz = anchor.radialZ;
        const tx = -rz;
        const tz = rx;

        const rootIdx = pushVert(bx, by, bz, 0, true);
        rootBindingsSpec.push({
          particleIndex: rootIdx,
          simVertexIndex: anchor.simVertexIndex,
          pos: [bx, by, bz],
          offsetY: 0,
          offsetRadial: 0,
        });

        const hashLen = 0.78 + 0.42 * (((i * 7 + 3) % 11) / 10);
        const totalLen = anatomy.tentacleLength * hashLen;
        const stepLen = totalLen / strandNodes;

        const nodeIndices: number[] = [rootIdx];
        for (let s = 1; s <= strandNodes; s++) {
          const t = s / strandNodes;
          const sway = Math.sin(t * Math.PI * 1.8 + i * 1.25) * 1.6 * t;
          const radDrift = Math.sin(t * Math.PI * 1.5 + i * 0.6) * 1.4 * t;
          const idx = pushVert(
            bx + rx * radDrift + tx * sway,
            by - s * stepLen,
            bz + rz * radDrift + tz * sway,
            cubicMassRamp(t) * 1.15,
            false,
          );
          nodeIndices.push(idx);
        }

        for (let s = 1; s < nodeIndices.length; s++) {
          const a = nodeIndices[s - 1];
          const b = nodeIndices[s];
          const d = Math.max(0.12, Particulate.Vec3.distance(verts, a, b));
          constraints.push(Particulate.DistanceConstraint.create([d * 0.54, d], [a, b]));
        }

        const isPrimary = i % 3 === 0;
        tentacleChains.push({
          nodeIndices,
          variant: anatomy.tentacleVariant,
          strandIndex: i,
          strandTotal: strandCount,
          baseRadius: isPrimary ? 0.34 : 0.22,
          tipRadius: isPrimary ? 0.055 : 0.038,
          pedaliaSize: anatomy.pedaliaSize * (isPrimary ? 1.12 : 0.82),
          nematocystBeads: anatomy.nematocystBeads,
        });
      }
    }

    // Build Particulate.js system for appendages
    this.restPositions = new Float32Array(verts);
    this.isPinnedMask = new Uint8Array(pinnedFlags);
    this.system = Particulate.ParticleSystem.create(verts, 3);
    this.system.weights.set(weights);

    for (const spec of rootBindingsSpec) {
      const pin = Particulate.PointConstraint.create(spec.pos, spec.particleIndex);
      this.system.addPinConstraint(pin);
      this.rootBindings.push({
        pin,
        particleIndex: spec.particleIndex,
        simVertexIndex: spec.simVertexIndex,
        offsetY: spec.offsetY,
        offsetRadial: spec.offsetRadial,
      });
    }

    for (const c of constraints) {
      this.system.addConstraint(c);
    }

    this.fluidForce = new AppendageFluidForce(this.isPinnedMask);
    this.system.addForce(this.fluidForce);

    // Build parent index map for smooth anisotropic drag
    const pCount = verts.length / 3;
    this.parentIndices = new Int32Array(pCount).fill(-1);
    for (const ch of oralChains) {
      for (let s = 1; s < ch.midribIndices.length; s++) {
        this.parentIndices[ch.midribIndices[s]] = ch.midribIndices[s - 1];
        this.parentIndices[ch.outerIndices[s]] = ch.outerIndices[s - 1];
      }
    }
    for (const ch of tailChains) {
      for (let s = 1; s < ch.nodeIndices.length; s++) {
        this.parentIndices[ch.nodeIndices[s]] = ch.nodeIndices[s - 1];
      }
    }
    for (const ch of tentacleChains) {
      for (let s = 1; s < ch.nodeIndices.length; s++) {
        this.parentIndices[ch.nodeIndices[s]] = ch.nodeIndices[s - 1];
      }
    }

    // Create high-res skinned visual meshes sharing our exact TSL materials
    this.curtainRuntimes = oralChains.map((ch) => createOralCurtainRuntime(ch, this.system.positions));
    this.tailRuntimes = tailChains.map((ch) => createTailRuntime(ch, this.system.positions));
    this.tentacleRuntimes = tentacleChains.map((ch) => createTentacleRuntime(ch, this.system.positions));

    for (const rt of this.tentacleRuntimes) {
      const m = new THREE.Mesh(rt.geometry, materials.tentacleMat);
      m.renderOrder = 10;
      m.frustumCulled = false;
      this.group.add(m);
      this.meshes.push(m);
    }
    for (const rt of this.tailRuntimes) {
      const m = new THREE.Mesh(rt.geometry, materials.tailMat);
      m.renderOrder = 12;
      m.frustumCulled = false;
      this.group.add(m);
      this.meshes.push(m);
    }
    for (const rt of this.curtainRuntimes) {
      const m = new THREE.Mesh(rt.geometry, materials.curtainMat);
      m.renderOrder = 15;
      m.frustumCulled = false;
      this.group.add(m);
      this.meshes.push(m);
    }
  }

  /**
   * Pin every appendage root directly to the live deformed rim/underside vertex of the NeDO volumetric bell.
   */
  public syncAnchorsFromBell(
    simPositionsMeters: Float32Array,
    unitsPerMeter: number,
    floorY: number,
    bellCenterSceneX: number,
    bellCenterSceneZ: number,
  ): void {
    const p0 = this.system.positions;
    for (let i = 0; i < this.rootBindings.length; i++) {
      const rb = this.rootBindings[i];
      const sv = rb.simVertexIndex * 3;
      let sx = simPositionsMeters[sv] * unitsPerMeter;
      let sy = simPositionsMeters[sv + 1] * unitsPerMeter + floorY + rb.offsetY;
      let sz = simPositionsMeters[sv + 2] * unitsPerMeter;

      if (rb.offsetRadial !== 0) {
        const dx = sx - bellCenterSceneX;
        const dz = sz - bellCenterSceneZ;
        const r = Math.hypot(dx, dz) || 1;
        sx += (dx / r) * rb.offsetRadial;
        sz += (dz / r) * rb.offsetRadial;
      }

      rb.pin.setPosition(sx, sy, sz);
      const px = rb.particleIndex * 3;
      p0[px] = sx;
      p0[px + 1] = sy;
      p0[px + 2] = sz;
    }
  }

  public step(
    dtSec: number,
    simTime: number,
    playing: boolean,
    swimVelocity: number,
    sandbox: SandboxControlsState,
    colliders: SandboxColliderState,
  ): void {
    if (!playing) return;

    const isAirDrop = sandbox.sandboxMode && sandbox.gravityMode === 'airDrop';
    this.fluidForce.time = simTime;
    this.fluidForce.gravityY = isAirDrop ? -44.0 : -6.0;
    this.fluidForce.slipstreamDown = isAirDrop ? 0 : -6.5 - swimVelocity * 0.9;
    this.fluidForce.swayGain = isAirDrop ? 0.25 : 0.85 + sandbox.pulseStrength * 0.4;

    this.physicsAccumulator += Math.min(66, dtSec * 1000);
    let sub = 0;
    while (this.physicsAccumulator >= this.fixedPhysicsMs && sub < 3) {
      this.applyAnisotropicDrag(isAirDrop);
      this.system.tick(this.fixedPhysicsMs * 0.001);
      if (colliders.enabled) {
        this.resolveAnalyticCollisions(colliders);
      }
      this.physicsAccumulator -= this.fixedPhysicsMs;
      sub++;
    }

    if (sub > 0) {
      for (let i = 0; i < this.curtainRuntimes.length; i++) {
        updateOralCurtainRuntime(this.curtainRuntimes[i], this.system.positions, simTime, false);
      }
      for (let i = 0; i < this.tailRuntimes.length; i++) {
        updateTailRuntime(this.tailRuntimes[i], this.system.positions, simTime, false);
      }
      for (let i = 0; i < this.tentacleRuntimes.length; i++) {
        updateTentacleRuntime(this.tentacleRuntimes[i], this.system.positions, simTime, false);
      }
    }
  }

  private applyAnisotropicDrag(isAirDrop: boolean): void {
    const p0 = this.system.positions;
    const p1 = this.system.positionsPrev;
    const count = this.isPinnedMask.length;
    const dTan = isAirDrop ? 0.96 : 0.985;
    const dNorm = isAirDrop ? 0.92 : 0.955;

    for (let i = 0; i < count; i++) {
      if (this.isPinnedMask[i]) continue;
      const ix = i * 3;
      const vx = p0[ix] - p1[ix];
      const vy = p0[ix + 1] - p1[ix + 1];
      const vz = p0[ix + 2] - p1[ix + 2];

      const parent = this.parentIndices[i];
      if (parent >= 0) {
        const pix = parent * 3;
        let dx = p0[ix] - p0[pix];
        let dy = p0[ix + 1] - p0[pix + 1];
        let dz = p0[ix + 2] - p0[pix + 2];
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
          p1[ix] = p0[ix] - (vtX * dTan + vnX * dNorm);
          p1[ix + 1] = p0[ix + 1] - (vtY * dTan + vnY * dNorm);
          p1[ix + 2] = p0[ix + 2] - (vtZ * dTan + vnZ * dNorm);
          continue;
        }
      }
      p1[ix] = p0[ix] - vx * dNorm;
      p1[ix + 1] = p0[ix + 1] - vy * dNorm;
      p1[ix + 2] = p0[ix + 2] - vz * dNorm;
    }
  }

  /**
   * Clean analytical collision push-out + tangential surface friction against floor plane,
   * raised ledge box, and mouse-draggable sphere so tentacles drape cleanly without clipping!
   */
  private resolveAnalyticCollisions(colliders: SandboxColliderState): void {
    const p0 = this.system.positions;
    const p1 = this.system.positionsPrev;
    const count = this.isPinnedMask.length;
    const margin = 0.65;

    const floorMinY = colliders.floorY + margin;
    const sx = colliders.sphereCenter[0];
    const sy = colliders.sphereCenter[1];
    const sz = colliders.sphereCenter[2];
    const sRad = colliders.sphereRadius + margin;
    const sRadSq = sRad * sRad;

    const lx = colliders.ledgeCenter[0];
    const ly = colliders.ledgeCenter[1];
    const lz = colliders.ledgeCenter[2];
    const hx = colliders.ledgeHalfExtents[0] + margin;
    const hy = colliders.ledgeHalfExtents[1] + margin;
    const hz = colliders.ledgeHalfExtents[2] + margin;

    const frictionDamp = 0.72;

    for (let i = 0; i < count; i++) {
      if (this.isPinnedMask[i]) continue;
      const ix = i * 3;
      let px = p0[ix];
      let py = p0[ix + 1];
      let pz = p0[ix + 2];
      let hit = false;

      // 1. Floor plane y = floorY
      if (py < floorMinY) {
        py = floorMinY;
        hit = true;
      }

      // 2. Draggable sphere collider
      const dx = px - sx;
      const dy = py - sy;
      const dz = pz - sz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq < sRadSq && dSq > 1e-6) {
        const invD = sRad / Math.sqrt(dSq);
        px = sx + dx * invD;
        py = sy + dy * invD;
        pz = sz + dz * invD;
        hit = true;
      }

      // 3. Raised ledge box collider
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
        hit = true;
      }

      if (hit) {
        const vx = (px - p1[ix]) * frictionDamp;
        const vy = (py - p1[ix + 1]) * frictionDamp;
        const vz = (pz - p1[ix + 2]) * frictionDamp;
        p0[ix] = px;
        p0[ix + 1] = py;
        p0[ix + 2] = pz;
        p1[ix] = px - vx;
        p1[ix + 1] = py - vy;
        p1[ix + 2] = pz - vz;
      }
    }
  }

  public resetWithOffset(offsetY: number): void {
    const p0 = this.system.positions;
    const p1 = this.system.positionsPrev;
    for (let i = 0; i < this.restPositions.length; i += 3) {
      p0[i] = this.restPositions[i];
      p0[i + 1] = this.restPositions[i + 1] + offsetY;
      p0[i + 2] = this.restPositions[i + 2];
      p1[i] = p0[i];
      p1[i + 1] = p0[i + 1];
      p1[i + 2] = p0[i + 2];
    }
    for (const rb of this.rootBindings) {
      const px = rb.particleIndex * 3;
      rb.pin.setPosition(p0[px], p0[px + 1], p0[px + 2]);
    }
    for (let i = 0; i < this.curtainRuntimes.length; i++) {
      updateOralCurtainRuntime(this.curtainRuntimes[i], p0, 0, true);
    }
    for (let i = 0; i < this.tailRuntimes.length; i++) {
      updateTailRuntime(this.tailRuntimes[i], p0, 0, true);
    }
    for (let i = 0; i < this.tentacleRuntimes.length; i++) {
      updateTentacleRuntime(this.tentacleRuntimes[i], p0, 0, true);
    }
  }

  public applyCursorWake(pos: THREE.Vector3, vel: THREE.Vector3, active: boolean): void {
    this.fluidForce.cursorActive = active;
    if (active) {
      this.fluidForce.cursorPos.copy(pos);
      this.fluidForce.cursorVel.copy(vel);
    }
  }

  public dispose(): void {
    for (const m of this.meshes) {
      this.group.remove(m);
      m.geometry.dispose();
    }
    this.meshes = [];
    this.curtainRuntimes = [];
    this.tailRuntimes = [];
    this.tentacleRuntimes = [];
  }
}
