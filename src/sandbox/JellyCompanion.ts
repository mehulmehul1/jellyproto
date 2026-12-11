import * as THREE from 'three/webgpu';
import {
  SoftBodyPresets,
  computeBarycentricEmbedding,
  createWorld,
  probeCapabilities,
  type BodyReadbackStream,
  type Collider,
  type SoftBody,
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
import { asymmetricMedusaWave } from '../samudra/physics/HydrostaticRig';
import {
  createGonadCoreMaterial,
  createMesogleaBellMaterial,
  createOralCurtainMaterial,
  createSharedOpticsUniforms,
  createSubumbrellaMaterial,
  createTailMaterial,
  createTentacleMaterial,
  createXrayConstraintMaterial,
  type MesogleaBellMaterialHandle,
  type SharedOpticsUniforms,
} from '../samudra/materials/TslOptics';
import {
  buildVisualInnerBulbGeometry,
  buildVisualOuterBellGeometry,
  buildVolumetricBellTetMesh,
} from '../samudra/solvers/NeDOSolver';
import {
  NEDO_METERS_PER_UNIT,
  NEDO_UNITS_PER_METER,
  createDefaultSandboxColliders,
  createDefaultSandboxControls,
  type SolverMaterialSet,
} from '../samudra/solvers/JellyfishSolver';
import { VerletAppendages, type AppendageAnchorSpec } from '../samudra/solvers/VerletAppendages';
import { SPECIES_PRESETS, type AnatomyConfig } from '../samudra/types';
import type { NedoStaticColliderSpec } from './PlaygroundBuilder';
import type { JellyPhysicsModifiers, PlayerTelemetry } from './PlayerController';

export type AutonomyMode = 'manual' | 'reflex';
export type JellyActiveState = 'companion' | 'stream' | 'parachute' | 'armor';

export interface JellyCompanionTelemetry {
  autonomy: AutonomyMode;
  activeState: JellyActiveState;
  stateLabel: string;
  parachuteActive: boolean;
  armorActive: boolean;
  stiffnessLabel: 'jelly' | 'firmGel';
  backendTag: string;
  advanceMs: number;
  worldPosition: THREE.Vector3;
}

function createFallbackTexture(): THREE.DataTexture {
  const data = new Uint8Array([14, 24, 38, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function offsetArray(src: Float32Array, dx: number, dy: number, dz: number): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i += 3) {
    out[i] = src[i] + dx;
    out[i + 1] = src[i + 1] + dy;
    out[i + 2] = src[i + 2] + dz;
  }
  return out;
}

/**
 * JellyCompanion — Live Volumetric NeDO WebGPU + TSL Jellyfish Companion for `?mode=sandbox`.
 *
 * - Runs a real volumetric Neo-Hookean soft-body bell (`world.addSoftBody`) in 1:1 SI meters
 *   colliding with all 7 playground zones + a live dynamic capsule collider matching the player.
 * - Preserves our exact `v4` TSL optical bell & internal glowing gonad bulb via zero-CPU-readback
 *   `createThreeBinding()` + silky Verlet silk curtains, tail, and marginal tentacles.
 * - Supports live `1: Manual / 2: Reflex Partner` autonomy and our 2 signature physical triggers:
 *   1) Parachute Dome (`E` or Reflex fall > 3.5m)
 *   2) Downhill Skate Armor (`Q` or Reflex high-speed slope / pre-impact)
 */
export class JellyCompanion {
  public readonly rootGroup = new THREE.Group();
  public bellMesh: THREE.Mesh | null = null;
  public readonly worldPosition = new THREE.Vector3(0.8, 2.0, 15.0);

  private renderer: THREE.WebGPURenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;

  private bellGroup = new THREE.Group();
  private appendageScaleGroup = new THREE.Group();
  private uniforms: SharedOpticsUniforms = createSharedOpticsUniforms();
  private bellMatHandle!: MesogleaBellMaterialHandle;
  private materials!: SolverMaterialSet;
  private fallbackTex = createFallbackTexture();
  private anatomy: AnatomyConfig;

  // NeDO WebGPU soft-body world & handles
  private world: World | null = null;
  private syncGroup: ThreeSyncGroup | null = null;
  private bindings: ThreeBinding[] = [];
  private bellBody: SoftBody | null = null;
  private apexSpring: SpringHandle | null = null;
  private playerCapsuleCollider: Collider | null = null;
  private readbackStream: BodyReadbackStream | null = null;
  private tetData: ReturnType<typeof buildVolumetricBellTetMesh> | null = null;
  private forceBuf = new Float32Array(0);
  private liveSimPositions = new Float32Array(0);
  private scaledAnchorPositions = new Float32Array(0);
  private liveCentroid = new THREE.Vector3(0.8, 2.0, 15.0);
  private gonadMesh: THREE.Mesh | null = null;
  private appendages: VerletAppendages | null = null;

  // Bioluminescent companion light + first-person peripheral Skate Armor cushion arcs
  private jellyLight: THREE.PointLight;
  private hudArmorGroup = new THREE.Group();
  private hudArmorPods: THREE.Mesh[] = [];
  private hudArmorMat: THREE.MeshPhysicalMaterial;
  private hudArmorGeos: THREE.BufferGeometry[] = [];

  // Autonomy & signature ability state
  private autonomy: AutonomyMode = 'reflex';
  private manualParachute = false;
  private manualArmor = false;
  private parachuteActive = false;
  private armorActive = false;
  private reflexArmorLatch = 0;
  private currentStiffness: 'jelly' | 'firmGel' = 'jelly';
  private currentBellScale = 1.0;
  private smoothTargetPos = new THREE.Vector3(0.8, 2.0, 15.0);

  private backendTag = 'NeDO WebGPU';
  private lastAdvanceMs = 0;
  private needsInitialSync = true;
  private isDisposed = false;

  // Scratch vectors (zero GC in render loop)
  private readonly _desiredTarget = new THREE.Vector3();
  private readonly _wakePos = new THREE.Vector3();
  private readonly _wakeVel = new THREE.Vector3();
  private readonly _colorNormal = new THREE.Color('#48c8ff');
  private readonly _colorParachute = new THREE.Color('#ffbe66');
  private readonly _colorArmor = new THREE.Color('#52f2ff');
  private readonly _tmpColor = new THREE.Color();
  private readonly _dummySandboxControls = createDefaultSandboxControls(false);
  private readonly _dummySandboxColliders = createDefaultSandboxColliders();

  constructor(
    renderer: THREE.WebGPURenderer,
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
  ) {
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;

    // Compact, radiant companion proportion (~0.56 m bell diameter in normal mode, expanding to ~1.04 m as Parachute Dome!)
    const base = SPECIES_PRESETS[0].recipe.anatomy;
    this.anatomy = {
      ...base,
      bellVariant: 'scallopedCrystal',
      bellRadius: 17.5,
      bellHeight: 13.5,
      oralArmCount: 4,
      oralArmLength: 36,
      tailLength: 42,
      tentacleCount: 20,
      tentacleLength: 44,
    };

    // Scale VerletAppendages cleanly from Samudra scene units -> 1:1 SI meters!
    this.appendageScaleGroup.scale.setScalar(NEDO_METERS_PER_UNIT);
    this.rootGroup.add(this.bellGroup);
    this.rootGroup.add(this.appendageScaleGroup);

    // Warm/cool dynamic bioluminescent point light riding inside JELLY's bell
    this.jellyLight = new THREE.PointLight('#6ce4ff', 10, 18, 1.5);
    this.rootGroup.add(this.jellyLight);
    this.scene.add(this.rootGroup);

    // First-person lower-peripheral glowing Skate Armor cushion arcs attached to the camera
    this.hudArmorMat = new THREE.MeshPhysicalMaterial({
      color: '#6cf0ff',
      emissive: '#28caff',
      emissiveIntensity: 1.35,
      transparent: true,
      opacity: 0.0,
      roughness: 0.14,
      clearcoat: 1.0,
      depthWrite: false,
      depthTest: false,
    });
    this.buildPeripheralArmorCushions();
    this.camera.add(this.hudArmorGroup);

    // Build shared Samudra v4 TSL optical materials
    this.bellMatHandle = createMesogleaBellMaterial(this.uniforms, this.fallbackTex);
    this.materials = {
      bellMat: this.bellMatHandle.material,
      subMat: createSubumbrellaMaterial(this.uniforms),
      gonadMat: createGonadCoreMaterial(this.uniforms),
      curtainMat: createOralCurtainMaterial(this.uniforms),
      tailMat: createTailMaterial(this.uniforms),
      tentacleMat: createTentacleMaterial(this.uniforms),
      xrayMat: createXrayConstraintMaterial(this.uniforms),
    };
    this.uniforms.uLocalPosScale.value = NEDO_UNITS_PER_METER;
    this.uniforms.uClarity.value = 0.84;
    this.uniforms.uRefractionStrength.value = 0.92;
    this.uniforms.uBiolumeIntensity.value = 1.18;
    this.uniforms.uSubsurface.value = 0.96;
  }

  private buildPeripheralArmorCushions(): void {
    // 2 sleek translucent gelatinous cushion bumpers positioned neatly at the lower-left and lower-right
    // periphery of the first-person viewport (never obstructing the center crosshair!)
    const podGeo = new THREE.CapsuleGeometry(0.065, 0.22, 8, 16);
    this.hudArmorGeos.push(podGeo);

    const configs: Array<{ pos: [number, number, number]; rot: [number, number, number] }> = [
      { pos: [-0.46, -0.34, -0.72], rot: [0.35, 0.28, -0.95] },
      { pos: [0.46, -0.34, -0.72], rot: [0.35, -0.28, 0.95] },
    ];
    for (const cfg of configs) {
      const mesh = new THREE.Mesh(podGeo, this.hudArmorMat);
      mesh.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
      mesh.rotation.set(cfg.rot[0], cfg.rot[1], cfg.rot[2]);
      mesh.renderOrder = 99;
      mesh.visible = false;
      this.hudArmorGroup.add(mesh);
      this.hudArmorPods.push(mesh);
    }
  }

  public setRefractionTexture(tex: THREE.Texture): void {
    this.bellMatHandle.setRefractionTexture(tex);
  }

  public async init(
    staticColliders: NedoStaticColliderSpec[],
    initialPlayerPos: THREE.Vector3,
  ): Promise<void> {
    if (this.isDisposed) return;

    const sharedDevice = getWebGPUDevice(this.renderer as unknown as ThreeRendererLike);
    const caps = await probeCapabilities();
    if (this.isDisposed) return;

    const useCpuRef = !sharedDevice && !caps.webgpu;

    const world = await createWorld({
      device: sharedDevice,
      backend: useCpuRef ? 'cpu-ref' : 'webgpu',
      precision: 'auto',
      gravity: [0, 0, 0], // Floating buoyant bioluminescent companion
      fixedDt: useCpuRef ? 1 / 120 : 1 / 240,
      maxSubsteps: useCpuRef ? 2 : 3,
      solverIterations: useCpuRef ? 3 : 5,
      contact: {
        dat: true,
        datGamma: 0.85,
        selfContact: false,
        refreshMode: 'substep',
        tetInversionGuard: true,
        tetMinJacobian: 0.12,
        analyticSurfaceContact: true,
        queryRadius: 0.03,
        bodyContactRadius: 0.01,
      },
      preloadPipelines: useCpuRef ? undefined : ['tet', 'skinning', 'analyticSurface'],
    });
    if (this.isDisposed) {
      world.dispose();
      return;
    }
    this.world = world;

    // Build volumetric tet bell centered at origin first, then spawn beside Mehul's right-forward shoulder
    const spawnX = initialPlayerPos.x + 0.85;
    const spawnY = initialPlayerPos.y + 2.05;
    const spawnZ = initialPlayerPos.z - 1.1;

    const tet = buildVolumetricBellTetMesh(this.anatomy, 0.0, 0.0);
    const shiftedTetPos = offsetArray(tet.tetPositions, spawnX, spawnY, spawnZ);
    this.tetData = tet;
    this.forceBuf = new Float32Array(tet.vertexCount * 3);
    this.liveSimPositions = new Float32Array(shiftedTetPos);
    this.scaledAnchorPositions = new Float32Array(shiftedTetPos.length);
    this.liveCentroid.set(spawnX, spawnY - tet.bellHeightM * 0.45, spawnZ);
    this.smoothTargetPos.set(spawnX, spawnY, spawnZ);
    this.worldPosition.copy(this.liveCentroid);

    const bellBody = world.addSoftBody({
      positions: shiftedTetPos,
      tetrahedra: tet.tetrahedra,
      selfContact: false,
      fixInvertedRestTets: true,
      material: {
        ...SoftBodyPresets.jelly,
        dampingRate: 2.8,
        strainDamping: 0.0055,
      },
      label: 'companion-jelly-bell',
    });
    this.bellBody = bellBody;
    this.readbackStream = bellBody.createReadbackStream({ ringSize: 3 });

    // Responsive 4-vertex companion flight spring (pulls JELLY's apex smoothly to target offset or overhead parachute!)
    this.apexSpring = world.addSpring({
      body: bellBody,
      vertices: tet.apexTopVertIndices,
      target: [spawnX, spawnY, spawnZ],
      stiffness: 240,
      damping: 34,
      maxForce: 140,
    });

    // Embed smooth TSL outer bell + internal glowing gonad lens into the volumetric tet cage
    const bellGeo = buildVisualOuterBellGeometry(this.anatomy, tet);
    const bellPosAttr = bellGeo.getAttribute('position') as THREE.BufferAttribute;
    const bellShifted = offsetArray(bellPosAttr.array as Float32Array, spawnX, spawnY, spawnZ);
    bellPosAttr.array.set(bellShifted);
    (bellGeo.getAttribute('positionPrev') as THREE.BufferAttribute).array.set(bellShifted);
    bellPosAttr.needsUpdate = true;

    const bellEmbedding = computeBarycentricEmbedding(bellShifted, shiftedTetPos, tet.tetrahedra);
    const bellMesh = new THREE.Mesh(bellGeo, this.materials.bellMat);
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
      normalMode: 'recompute',
      syncNormals: true,
    });
    this.bindings.push(bellBinding);

    const gonadGeo = buildVisualInnerBulbGeometry(this.anatomy, tet);
    const gonadPosAttr = gonadGeo.getAttribute('position') as THREE.BufferAttribute;
    const gonadShifted = offsetArray(gonadPosAttr.array as Float32Array, spawnX, spawnY, spawnZ);
    gonadPosAttr.array.set(gonadShifted);
    (gonadGeo.getAttribute('positionPrev') as THREE.BufferAttribute).array.set(gonadShifted);
    gonadPosAttr.needsUpdate = true;

    const gonadEmbedding = computeBarycentricEmbedding(gonadShifted, shiftedTetPos, tet.tetrahedra);
    const gonadMesh = new THREE.Mesh(gonadGeo, this.materials.gonadMat);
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

    // Silky Verlet Appendages anchored live to the deformed rim of the volumetric bell
    const toAppendageAnchor = (simIdx: number): AppendageAnchorSpec => {
      const sx = shiftedTetPos[simIdx * 3] * NEDO_UNITS_PER_METER;
      const sy = shiftedTetPos[simIdx * 3 + 1] * NEDO_UNITS_PER_METER;
      const sz = shiftedTetPos[simIdx * 3 + 2] * NEDO_UNITS_PER_METER;
      const dx = sx - spawnX * NEDO_UNITS_PER_METER;
      const dz = sz - spawnZ * NEDO_UNITS_PER_METER;
      const r = Math.hypot(dx, dz) || 1;
      return {
        position: [sx, sy, sz],
        simVertexIndex: simIdx,
        radialX: dx / r,
        radialZ: dz / r,
      };
    };

    this.appendages = new VerletAppendages(
      this.anatomy,
      this.materials,
      tet.crownInnerIndices.map(toAppendageAnchor),
      tet.marginInnerIndices.map(toAppendageAnchor),
      toAppendageAnchor(tet.apexInnerIdx),
    );
    this.appendageScaleGroup.add(this.appendages.group);

    // Register all playground static colliders in NeDO so JELLY never clips through floors, ramps, or walls!
    for (const spec of staticColliders) {
      if (spec.kind === 'plane') {
        world.addCollider({
          type: 'plane',
          normal: spec.normal,
          offset: spec.offset,
          friction: spec.friction,
          label: spec.label,
        });
      } else {
        world.addCollider({
          type: 'box',
          center: spec.center,
          halfExtents: spec.halfExtents,
          rotation: spec.rotation,
          friction: spec.friction,
          label: spec.label,
        });
      }
    }

    // Dynamic Capsule Collider matching Mehul's live body so JELLY physically collides/drapes around Mehul!
    this.playerCapsuleCollider = world.addCollider({
      type: 'capsule',
      a: [0, -0.52, 0],
      b: [0, 0.52, 0],
      radius: 0.4,
      friction: 0.4,
      label: 'player-body-capsule',
    });
    this.playerCapsuleCollider.setTransform([
      initialPlayerPos.x,
      initialPlayerPos.y + 0.88,
      initialPlayerPos.z,
    ]);

    this.syncGroup = createThreeSyncGroup({
      renderer: this.renderer as unknown as ThreeRendererLike,
      world,
      bindings: this.bindings,
    });

    const stats = world.getStats();
    this.backendTag =
      stats.backend === 'webgpu'
        ? `NeDO WebGPU (${stats.precision.toUpperCase()})`
        : 'NeDO (CPU Fallback)';
    this.needsInitialSync = true;
  }

  public setAutonomy(mode: AutonomyMode): void {
    this.autonomy = mode;
    if (mode === 'reflex') {
      // Clear manual locks when entering Reflex Partner mode
      this.manualParachute = false;
      this.manualArmor = false;
    }
  }

  public toggleManualParachute(): void {
    if (this.autonomy !== 'manual') {
      this.autonomy = 'manual';
    }
    this.manualParachute = !this.manualParachute;
    if (this.manualParachute) {
      this.manualArmor = false;
    }
  }

  public toggleManualArmor(): void {
    if (this.autonomy !== 'manual') {
      this.autonomy = 'manual';
    }
    this.manualArmor = !this.manualArmor;
    if (this.manualArmor) {
      this.manualParachute = false;
    }
  }

  public teleportBesidePlayer(playerPos: THREE.Vector3, forward: THREE.Vector3, right: THREE.Vector3): void {
    if (!this.bellBody || !this.tetData) return;
    const tx = playerPos.x + forward.x * 1.15 + right.x * 0.85;
    const ty = playerPos.y + 2.0;
    const tz = playerPos.z + forward.z * 1.15 + right.z * 0.85;
    const shifted = offsetArray(this.tetData.restPositions, tx, ty, tz);
    this.bellBody.reset(shifted, new Float32Array(shifted.length));
    this.liveSimPositions.set(shifted);
    this.liveCentroid.set(tx, ty - this.tetData.bellHeightM * 0.45, tz);
    this.smoothTargetPos.set(tx, ty, tz);
    this.worldPosition.copy(this.liveCentroid);
    this.apexSpring?.setTarget([tx, ty, tz]);
    this.world?.wakeAll();
    this.needsInitialSync = true;
  }

  /**
   * Evaluate live Reflex/Manual triggers BEFORE stepping PlayerController so Parachute Glide
   * and Skate Armor impact absorption take effect on the exact same physics frame!
   */
  public evaluateTriggers(dt: number, player: PlayerTelemetry): JellyPhysicsModifiers {
    if (this.autonomy === 'manual') {
      // Auto-release manual parachute upon clean touchdown if user was gliding down
      if (this.manualParachute && player.grounded && this.parachuteActive && player.velocity.y >= -0.8) {
        // Keep manual toggle responsive; only auto-clear if user didn't just activate on ground
      }
      this.parachuteActive = this.manualParachute;
      this.armorActive = this.manualArmor;
    } else {
      // ── REFLEX PARTNER AUTONOMY ──
      // 1) Parachute Dome auto-triggers when airborne, falling, and > 3.5m above ground; releases on touchdown!
      if (player.grounded) {
        this.parachuteActive = false;
      } else if (player.velocity.y < -2.1 && player.heightAboveGround > 3.5) {
        this.parachuteActive = true;
      }

      // 2) Downhill Skate Armor auto-triggers when skating fast on slopes/grinds OR right before a hard landing!
      const fastDownhillSkate =
        player.mode === 'skateboard' &&
        player.speedMs > 8.2 &&
        (player.onSlope || player.grinding || !player.grounded);
      const impendingHardLanding =
        !this.parachuteActive &&
        !player.grounded &&
        player.velocity.y < -6.0 &&
        player.heightAboveGround < 4.2;

      if (fastDownhillSkate || impendingHardLanding) {
        this.reflexArmorLatch = 1.1; // keep armor cushioned smoothly across stair landings!
      } else if (this.reflexArmorLatch > 0) {
        this.reflexArmorLatch = Math.max(0, this.reflexArmorLatch - dt);
      }

      this.armorActive = !this.parachuteActive && this.reflexArmorLatch > 0;
    }

    return {
      parachuteActive: this.parachuteActive,
      armorActive: this.armorActive,
    };
  }

  public update(
    dtSec: number,
    elapsed: number,
    player: PlayerTelemetry,
  ): JellyCompanionTelemetry {
    const dt = Math.min(0.033, Math.max(0.001, dtSec));

    if (!this.world || !this.bellBody || !this.tetData || !this.syncGroup) {
      return this.getTelemetry(player);
    }

    // 1. Sync dynamic player body capsule collider in NeDO
    if (this.playerCapsuleCollider) {
      this.playerCapsuleCollider.setTransform([
        player.position.x,
        player.position.y + 0.88,
        player.position.z,
      ]);
    }

    // 2. Live volumetric soft-body stiffness toggle (`jelly` 30 kPa vs `firmGel` 300 kPa for Skate Armor!)
    const desiredStiffness: 'jelly' | 'firmGel' = this.armorActive ? 'firmGel' : 'jelly';
    if (desiredStiffness !== this.currentStiffness) {
      this.currentStiffness = desiredStiffness;
      const preset = desiredStiffness === 'firmGel' ? SoftBodyPresets.firmGel : SoftBodyPresets.jelly;
      this.bellBody.setMaterial({
        ...preset,
        dampingRate: desiredStiffness === 'firmGel' ? 3.2 : 2.8,
        strainDamping: desiredStiffness === 'firmGel' ? 0.0045 : 0.0055,
      });
      this.world.wakeAll();
    }

    // 3. Compute desired 3D companion flight target (framed cleanly in both Third-Person & First-Person!)
    const isThirdPerson = player.cameraView === 'thirdPerson';
    const isStreaming = !this.parachuteActive && !this.armorActive && player.speedMs > 7.0;
    if (this.parachuteActive) {
      // Dart smoothly directly above Mehul's head as an expanding luminous canopy!
      this._desiredTarget.set(
        player.position.x + player.forward.x * (isThirdPerson ? 0.08 : 0.25),
        player.position.y + (isThirdPerson ? 3.05 : 2.95),
        player.position.z + player.forward.z * (isThirdPerson ? 0.08 : 0.25),
      );
    } else if (this.armorActive) {
      // Dive down closely beside Mehul's knees & skateboard trucks to brace heavy landings & downhill carves!
      this._desiredTarget.set(
        player.position.x + player.forward.x * (isThirdPerson ? 0.35 : 1.05) + player.right.x * (isThirdPerson ? 0.96 : 0.78),
        player.position.y + (isThirdPerson ? 1.08 : 1.52) + Math.sin(elapsed * 4.5) * 0.05,
        player.position.z + player.forward.z * (isThirdPerson ? 0.35 : 1.05) + player.right.z * (isThirdPerson ? 0.96 : 0.78),
      );
    } else if (isStreaming) {
      // Sleek trailing companion stream clearly visible alongside Mehul on the right when bombing hills!
      this._desiredTarget.set(
        player.position.x + player.forward.x * (isThirdPerson ? -0.15 : 0.72) + player.right.x * (isThirdPerson ? 1.18 : 0.92),
        player.position.y + (isThirdPerson ? 1.86 : 1.85) + Math.sin(elapsed * 2.4) * 0.08,
        player.position.z + player.forward.z * (isThirdPerson ? -0.15 : 0.72) + player.right.z * (isThirdPerson ? 1.18 : 0.92),
      );
    } else {
      // Calm right-side companion hover clearly framed in Third-Person (never blocking crosshair in First-Person!)
      const idleOrbitX = Math.cos(elapsed * 0.85) * 0.16;
      const idleOrbitY = Math.sin(elapsed * 1.45) * 0.14;
      const fwdDist = isThirdPerson ? 0.42 + idleOrbitX : 1.28 + idleOrbitX;
      const rightDist = isThirdPerson ? 1.16 : 0.88;
      this._desiredTarget.set(
        player.position.x + player.forward.x * fwdDist + player.right.x * rightDist,
        player.position.y + (isThirdPerson ? 1.92 : 1.96) + idleOrbitY,
        player.position.z + player.forward.z * fwdDist + player.right.z * rightDist,
      );
    }

    // Safety leash if player teleported far away
    if (this.liveCentroid.distanceTo(this._desiredTarget) > 14.0) {
      this.teleportBesidePlayer(player.position, player.forward, player.right);
    }

    const trackLambda = this.parachuteActive ? 14.0 : this.armorActive ? 13.0 : 8.5;
    this.smoothTargetPos.lerp(this._desiredTarget, 1 - Math.exp(-trackLambda * dt));

    // Update apex suspension spring pulling JELLY smoothly to target
    if (this.apexSpring) {
      const springStiffness = this.parachuteActive ? 420 : isStreaming ? 360 : 260;
      const springDamp = this.parachuteActive ? 48 : 38;
      this.apexSpring.setTarget([
        this.smoothTargetPos.x,
        this.smoothTargetPos.y,
        this.smoothTargetPos.z,
      ]);
      this.apexSpring.setStiffness(springStiffness);
      this.apexSpring.setDamping(springDamp);
      this.apexSpring.setMaxForce(this.parachuteActive ? 260 : 180);
    }

    // 4. Harmonic jellyfish swim pulse + Parachute Dome radial billowing + player slipstream drag
    const tet = this.tetData;
    const cyclePhase = elapsed * (this.armorActive ? 0.95 : this.parachuteActive ? 0.32 : 0.62);
    const wave = asymmetricMedusaWave(cyclePhase);

    const f = this.forceBuf;
    const n = tet.vertexCount;
    const modulusScale = this.armorActive ? 2.4 : 1.0;
    const expandGain = this.parachuteActive ? 0.88 : this.armorActive ? 0.15 : 0.22;
    const pulseGain = this.parachuteActive ? 0.12 : 0.44;
    const canopyLiftY = this.parachuteActive ? 0.45 : 0.04;

    // Gentle wind stream pushing the lower bell rim backward when skating/sprinting fast
    const streamDragX = -player.velocity.x * 0.016;
    const streamDragZ = -player.velocity.z * 0.016;

    for (let i = 0; i < n; i++) {
      const yFrac = tet.simYFrac[i];
      const rx = tet.simRadialDirX[i];
      const rz = tet.simRadialDirZ[i];
      const rimMask = Math.pow(Math.max(0, (yFrac - 0.26) / 0.74), 1.35);
      const squeeze = Math.max(0, wave.contraction - 0.3) * pulseGain * modulusScale;
      const radialF = -squeeze * rimMask + expandGain * (0.25 + 0.75 * rimMask) * modulusScale;

      const ix = i * 3;
      f[ix] = rx * radialF + streamDragX * rimMask;
      f[ix + 1] = canopyLiftY * (1 - yFrac * 0.45);
      f[ix + 2] = rz * radialF + streamDragZ * rimMask;
    }
    this.bellBody.setExternalForces(f);

    // 5. Advance NeDO WebGPU Soft Body + Zero-Readback Barycentric GPU Skinning
    const t0 = performance.now();
    const substeps = this.syncGroup.advanceAndSync(dt);
    if (substeps === 0 && this.needsInitialSync) {
      this.syncGroup.sync();
      this.needsInitialSync = false;
    } else if (substeps > 0) {
      this.needsInitialSync = false;
    }
    this.lastAdvanceMs = performance.now() - t0;

    // 6. Non-blocking readback -> update live centroid, Parachute Dome scale around centroid, and Verlet rim anchors
    if (this.readbackStream) {
      this.readbackStream.scheduleReadback();
      if (this.readbackStream.consumeLatest(this.liveSimPositions)) {
        let cx = 0;
        let cy = 0;
        let cz = 0;
        for (let i = 0; i < n; i++) {
          cx += this.liveSimPositions[i * 3];
          cy += this.liveSimPositions[i * 3 + 1];
          cz += this.liveSimPositions[i * 3 + 2];
        }
        if (n > 0 && Number.isFinite(cx) && Number.isFinite(cy) && Number.isFinite(cz)) {
          this.liveCentroid.set(cx / n, cy / n, cz / n);
          this.worldPosition.copy(this.liveCentroid);
        }
      }
    }

    // Scale volumetric bell cleanly around its live 3D centroid during Parachute Dome (`1.0 -> 1.85x`)!
    const targetScale = this.parachuteActive ? 1.85 : this.armorActive ? 0.92 : 1.0;
    this.currentBellScale = THREE.MathUtils.damp(this.currentBellScale, targetScale, 7.5, dt);
    const s = this.currentBellScale;
    this.bellGroup.scale.setScalar(s);
    this.bellGroup.position.set(
      this.liveCentroid.x * (1 - s),
      this.liveCentroid.y * (1 - s),
      this.liveCentroid.z * (1 - s),
    );

    // Build centroid-scaled rim anchor coordinates so silky Verlet tentacles stay 100% locked to the expanded canopy rim!
    const cx = this.liveCentroid.x;
    const cy = this.liveCentroid.y;
    const cz = this.liveCentroid.z;
    for (let i = 0; i < this.liveSimPositions.length; i += 3) {
      this.scaledAnchorPositions[i] = cx + (this.liveSimPositions[i] - cx) * s;
      this.scaledAnchorPositions[i + 1] = cy + (this.liveSimPositions[i + 1] - cy) * s;
      this.scaledAnchorPositions[i + 2] = cz + (this.liveSimPositions[i + 2] - cz) * s;
    }

    if (this.appendages) {
      this.appendages.syncAnchorsFromBell(
        this.scaledAnchorPositions,
        NEDO_UNITS_PER_METER,
        0,
        cx * NEDO_UNITS_PER_METER,
        cz * NEDO_UNITS_PER_METER,
      );
      // Feed inverse player velocity as wake current so silk curtains & tentacles stream behind when skating fast!
      this._wakePos.set(
        cx * NEDO_UNITS_PER_METER,
        (cy - 0.35) * NEDO_UNITS_PER_METER,
        cz * NEDO_UNITS_PER_METER,
      );
      this._wakeVel.set(
        -player.velocity.x * 2.4,
        -player.velocity.y * 0.5,
        -player.velocity.z * 2.4,
      );
      this.appendages.applyCursorWake(
        this._wakePos,
        this._wakeVel,
        player.speedMs > 1.2 || this.parachuteActive,
      );
      this.appendages.step(
        dt,
        elapsed,
        true,
        Math.max(4, player.speedMs * 1.6),
        this._dummySandboxControls,
        { ...this._dummySandboxColliders, enabled: false },
      );
    }

    // 7. Update TSL Optical Uniforms + Bioluminescent Companion Light + First-Person Armor Cushions
    this.uniforms.uTime.value = elapsed;
    this.uniforms.uContractWave.value = wave.contraction;
    this.uniforms.uBellCenterY.value = this.liveCentroid.y * NEDO_UNITS_PER_METER;

    const targetBiolume = this.parachuteActive ? 1.65 : this.armorActive ? 1.55 : 1.15;
    this.uniforms.uBiolumeIntensity.value = THREE.MathUtils.damp(
      this.uniforms.uBiolumeIntensity.value,
      targetBiolume,
      6.0,
      dt,
    );

    const targetTint = this.parachuteActive
      ? this._colorParachute
      : this.armorActive
        ? this._colorArmor
        : this._colorNormal;
    this._tmpColor.copy(this.uniforms.uMesogleaColor.value).lerp(targetTint, 1 - Math.exp(-5.0 * dt));
    this.uniforms.uMesogleaColor.value.copy(this._tmpColor);

    this.jellyLight.position.set(
      this.liveCentroid.x,
      this.liveCentroid.y - (this.parachuteActive ? 0.45 : 0.1),
      this.liveCentroid.z,
    );
    this.jellyLight.color.copy(this._tmpColor);
    const targetLightInt = this.parachuteActive ? 28.0 : this.armorActive ? 18.0 : 10.5;
    this.jellyLight.intensity = THREE.MathUtils.damp(this.jellyLight.intensity, targetLightInt, 6.5, dt);
    this.jellyLight.distance = this.parachuteActive ? 26.0 : 16.0;

    // Smooth peripheral Skate Armor cushion arcs in first-person viewport (third-person displays real knee/board wraps!)
    const targetHudArmor = this.armorActive && player.cameraView === 'firstPerson' ? 0.56 : 0.0;
    this.hudArmorMat.opacity = THREE.MathUtils.damp(this.hudArmorMat.opacity, targetHudArmor, 10.0, dt);
    const showHudArmor = this.hudArmorMat.opacity > 0.02;
    const armorPulse = 1.0 + Math.sin(elapsed * 8.0) * 0.05;
    for (let i = 0; i < this.hudArmorPods.length; i++) {
      this.hudArmorPods[i].visible = showHudArmor;
      this.hudArmorPods[i].scale.setScalar(armorPulse);
    }

    return this.getTelemetry(player);
  }

  public getTelemetry(player: PlayerTelemetry): JellyCompanionTelemetry {
    let activeState: JellyActiveState = 'companion';
    let stateLabel = 'Companion Hover';
    if (this.parachuteActive) {
      activeState = 'parachute';
      stateLabel = 'Parachute Dome';
    } else if (this.armorActive) {
      activeState = 'armor';
      stateLabel = 'Skate Armor (firmGel)';
    } else if (player.speedMs > 7.0) {
      activeState = 'stream';
      stateLabel = 'Slipstream Trail';
    }

    return {
      autonomy: this.autonomy,
      activeState,
      stateLabel,
      parachuteActive: this.parachuteActive,
      armorActive: this.armorActive,
      stiffnessLabel: this.currentStiffness,
      backendTag: this.backendTag,
      advanceMs: this.lastAdvanceMs,
      worldPosition: this.worldPosition,
    };
  }

  public dispose(): void {
    this.isDisposed = true;
    this.readbackStream?.dispose();
    this.readbackStream = null;
    this.syncGroup?.dispose();
    this.syncGroup = null;
    for (const b of this.bindings) b.dispose();
    this.bindings = [];

    if (this.bellMesh) {
      this.bellGroup.remove(this.bellMesh);
      this.bellMesh.geometry.dispose();
      this.bellMesh = null;
    }
    if (this.gonadMesh) {
      this.bellGroup.remove(this.gonadMesh);
      this.gonadMesh.geometry.dispose();
      this.gonadMesh = null;
    }
    if (this.appendages) {
      this.appendageScaleGroup.remove(this.appendages.group);
      this.appendages.dispose();
      this.appendages = null;
    }

    this.camera.remove(this.hudArmorGroup);
    for (const g of this.hudArmorGeos) g.dispose();
    this.hudArmorMat.dispose();

    this.scene.remove(this.rootGroup);
    this.materials.bellMat.dispose();
    this.materials.subMat.dispose();
    this.materials.gonadMat.dispose();
    this.materials.curtainMat.dispose();
    this.materials.tailMat.dispose();
    this.materials.tentacleMat.dispose();
    this.materials.xrayMat.dispose();
    this.fallbackTex.dispose();

    this.world?.dispose();
    this.world = null;
  }
}
