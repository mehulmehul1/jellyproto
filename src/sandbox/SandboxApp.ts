import * as THREE from 'three/webgpu';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import RAPIER from '@dimforge/rapier3d-compat';
import { buildPlayground, type PlaygroundBuildResult } from './PlaygroundBuilder';
import {
  PlayerController,
  type CameraViewMode,
  type LocomotionMode,
} from './PlayerController';
import {
  JellyCompanion,
  type AutonomyMode,
  type JellyActiveState,
} from './JellyCompanion';

export interface SandboxHudState {
  ready: boolean;
  pointerLocked: boolean;
  mode: LocomotionMode;
  cameraView: CameraViewMode;
  speedKmh: number;
  altitudeM: number;
  heightAboveGroundM: number;
  zoneName: string;
  autonomy: AutonomyMode;
  jellyState: JellyActiveState;
  jellyStateLabel: string;
  stiffnessLabel: 'jelly' | 'firmGel';
  parachuteActive: boolean;
  armorActive: boolean;
  impactAbsorbedFlash: boolean;
  ollieCharge: number;
  pumping: boolean;
  powersliding: boolean;
  grinding: boolean;
  grindRailLabel: string;
  grindBalance: number;
  wheelContactCount: number;
  bailing: boolean;
  lastLandingGForce: number;
  fps: number;
  nedoAdvanceMs: number;
  backendLabel: string;
  errorMessage: string | null;
}

export interface SandboxAppCallbacks {
  onHudUpdate: (state: SandboxHudState) => void;
}

function detectSoftwareRasterizer(): boolean {
  try {
    const probeCanvas = document.createElement('canvas');
    const gl = probeCanvas.getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

/**
 * SandboxApp — Standalone `?mode=sandbox` First-Person 3D + Skateboard Greybox Playground
 * unifying Three.js WebGPU + TSL, Rapier3D character/skateboard physics, and our live
 * volumetric `nedo-web-sim` TSL jellyfish companion.
 */
export class SandboxApp {
  private host: HTMLElement;
  private canvas: HTMLCanvasElement;
  private callbacks: SandboxAppCallbacks;

  private renderer: THREE.WebGPURenderer | null = null;
  private scene = new THREE.Scene();
  private camera!: THREE.PerspectiveCamera;
  private envRenderTarget: THREE.RenderTarget | null = null;
  private refractionTarget: THREE.RenderTarget | null = null;

  private rapierWorld: RAPIER.World | null = null;
  private playground: PlaygroundBuildResult | null = null;
  private player: PlayerController | null = null;
  private jelly: JellyCompanion | null = null;

  private isSoftwareGl = false;
  private isDisposed = false;
  private frameId = 0;
  private lastTimeMs = 0;
  private elapsedSec = 0;
  private fpsFrames = 0;
  private fpsAccum = 0;
  private currentFps = 60;
  private lastHudEmitMs = 0;
  private backendLabel = 'WebGPU · NeDO';
  private resizeObserver: ResizeObserver | null = null;

  constructor(host: HTMLElement, callbacks: SandboxAppCallbacks) {
    this.host = host;
    this.callbacks = callbacks;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'block w-full h-full outline-none cursor-crosshair';
    this.canvas.setAttribute('aria-label', 'First-person 3D and Skateboard Greybox Playground');
    this.host.appendChild(this.canvas);
  }

  public async init(): Promise<void> {
    if (this.isDisposed) return;
    this.isSoftwareGl = detectSoftwareRasterizer();
    const width = Math.max(1, this.host.clientWidth || window.innerWidth);
    const height = Math.max(1, this.host.clientHeight || window.innerHeight);

    try {
      // 1. Initialize Rapier3D WASM physics & Three.js WebGPURenderer in parallel
      const renderer = new THREE.WebGPURenderer({
        canvas: this.canvas,
        antialias: !this.isSoftwareGl,
        powerPreference: 'high-performance',
      });

      await Promise.all([RAPIER.init(), renderer.init()]);
      if (this.isDisposed) {
        renderer.dispose();
        return;
      }

      this.renderer = renderer;
      const isWebGPU = Boolean((renderer as any).backend?.isWebGPUBackend);
      const dpr = this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(dpr);
      renderer.setSize(width, height, false);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.08;
      renderer.shadowMap.enabled = !this.isSoftwareGl;

      // Studio dusk reflection environment map for metallic rails, glass panes & wet concrete
      try {
        const pmrem = new THREE.PMREMGenerator(renderer as any);
        this.envRenderTarget = pmrem.fromScene(new RoomEnvironment(), 0.04);
        this.scene.environment = this.envRenderTarget.texture;
        pmrem.dispose();
      } catch {
        // Safe fallback if PMREM isn't supported on a minimal backend
      }

      // Half-res Pass-1 refraction capture target so JELLY's TSL crystal bell refracts the live dusk park!
      if (!this.isSoftwareGl) {
        this.refractionTarget = new THREE.RenderTarget(
          Math.max(256, Math.floor(width * 0.5)),
          Math.max(256, Math.floor(height * 0.5)),
          {
            minFilter: THREE.LinearFilter,
            magFilter: THREE.LinearFilter,
            type: THREE.HalfFloatType,
          },
        );
      }

      // First-person camera (added to scene so camera-mounted Skate Armor cushion arcs render!)
      this.camera = new THREE.PerspectiveCamera(72, width / height, 0.08, 260);
      this.scene.add(this.camera);

      // 2. Build Rapier3D world & 7-Zone Interconnected Greybox Playground
      this.rapierWorld = new RAPIER.World({ x: 0, y: -21.5, z: 0 });
      this.playground = buildPlayground(RAPIER, this.rapierWorld, this.scene);
      this.rapierWorld.step(); // Warm Rapier BVH query pipeline before frame 0 raycasts

      // 3. Create Third-Person (default) / First-Person + Skate 3 Controller
      this.player = new PlayerController(
        RAPIER,
        this.rapierWorld,
        this.camera,
        this.canvas,
        this.scene,
        this.playground.spawnPosition,
        this.playground.spawnYaw,
        this.playground.grindRails,
        {
          onActionKey: (code) => this.handleActionKey(code),
          onPointerLockChange: () => this.emitHudNow(),
          onModeToggle: () => this.emitHudNow(),
        },
      );

      // 4. Load Real Skeletal Rigged Human (`Xbot.glb`) & Live Volumetric NeDO WebGPU Jellyfish Companion in parallel
      this.jelly = new JellyCompanion(renderer, this.scene, this.camera);
      if (this.refractionTarget) {
        this.jelly.setRefractionTexture(this.refractionTarget.texture);
      }
      await Promise.all([
        this.player.loadCharacterModel(),
        this.jelly.init(this.playground.nedoColliders, this.playground.spawnPosition),
      ]);
      if (this.isDisposed) return;

      this.backendLabel = isWebGPU ? 'WebGPU · Rapier3D · NeDO' : 'WebGL · Rapier3D · NeDO';

      this.resizeObserver = new ResizeObserver(() => this.handleResize());
      this.resizeObserver.observe(this.host);
      this.canvas.addEventListener('click', this.onCanvasClick);

      this.lastTimeMs = performance.now();
      this.emitHudNow();
      this.frameId = requestAnimationFrame(this.tick);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.callbacks.onHudUpdate({
        ready: false,
        pointerLocked: false,
        mode: 'skateboard',
        cameraView: 'thirdPerson',
        speedKmh: 0,
        altitudeM: 0,
        heightAboveGroundM: 0,
        zoneName: 'Playground',
        autonomy: 'reflex',
        jellyState: 'companion',
        jellyStateLabel: 'Offline',
        stiffnessLabel: 'jelly',
        parachuteActive: false,
        armorActive: false,
        impactAbsorbedFlash: false,
        ollieCharge: 0,
        pumping: false,
        powersliding: false,
        grinding: false,
        grindRailLabel: '',
        grindBalance: 0,
        wheelContactCount: 0,
        bailing: false,
        lastLandingGForce: 0,
        fps: 0,
        nedoAdvanceMs: 0,
        backendLabel: 'Error',
        errorMessage: `Failed to initialize Sandbox: ${msg}`,
      });
    }
  }

  private onCanvasClick = () => {
    this.player?.requestPointerLock();
  };

  private handleActionKey(code: string): void {
    if (!this.jelly || !this.player || !this.playground) return;
    if (code === 'Digit1') {
      this.jelly.setAutonomy('manual');
    } else if (code === 'Digit2') {
      this.jelly.setAutonomy('reflex');
    } else if (code === 'KeyE') {
      this.jelly.toggleManualParachute();
    } else if (code === 'KeyQ') {
      this.jelly.toggleManualArmor();
    } else if (code === 'KeyR') {
      // Quick warp to 12m Rooftop Terrace for rapid Parachute Drop & Downhill Skate Ramp testing!
      this.player.teleport(this.playground.rooftopPosition, this.playground.rooftopYaw);
      this.jelly.teleportBesidePlayer(
        this.playground.rooftopPosition,
        new THREE.Vector3(0, 0, 1),
        new THREE.Vector3(-1, 0, 0),
      );
    } else if (code === 'KeyT') {
      this.player.teleport(this.playground.spawnPosition, this.playground.spawnYaw);
      this.jelly.teleportBesidePlayer(
        this.playground.spawnPosition,
        new THREE.Vector3(0, 0, -1),
        new THREE.Vector3(1, 0, 0),
      );
    }
    this.emitHudNow();
  }

  public requestPointerLock(): void {
    this.player?.requestPointerLock();
  }

  public setAutonomy(mode: AutonomyMode): void {
    this.jelly?.setAutonomy(mode);
    this.emitHudNow();
  }

  public toggleLocomotionMode(): void {
    if (!this.player) return;
    this.player.setMode(this.player.state.mode === 'foot' ? 'skateboard' : 'foot');
    this.emitHudNow();
  }

  public toggleCameraView(): void {
    if (!this.player) return;
    this.player.toggleCameraView();
    this.emitHudNow();
  }

  public warpToRooftop(): void {
    this.handleActionKey('KeyR');
  }

  public warpToSpawn(): void {
    this.handleActionKey('KeyT');
  }

  private handleResize(): void {
    if (!this.renderer || !this.camera) return;
    const width = Math.max(1, this.host.clientWidth || window.innerWidth);
    const height = Math.max(1, this.host.clientHeight || window.innerHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    if (this.refractionTarget) {
      this.refractionTarget.setSize(
        Math.max(256, Math.floor(width * 0.5)),
        Math.max(256, Math.floor(height * 0.5)),
      );
    }
  }

  private tick = (nowMs: number) => {
    if (this.isDisposed) return;

    const dtSec = Math.min(0.05, Math.max(0.001, (nowMs - this.lastTimeMs) * 0.001));
    this.lastTimeMs = nowMs;
    this.elapsedSec += dtSec;

    this.fpsFrames++;
    this.fpsAccum += dtSec;
    if (this.fpsAccum >= 0.4) {
      this.currentFps = Math.round(this.fpsFrames / this.fpsAccum);
      this.fpsFrames = 0;
      this.fpsAccum = 0;
    }

    if (this.player && this.jelly && this.playground && this.renderer) {
      // 1. Evaluate JELLY's Parachute Dome & Downhill Skate Armor triggers
      const jellyMods = this.jelly.evaluateTriggers(dtSec, this.player.state);

      // 2. Step First-Person / Skateboard Rapier3D KinematicCharacterController
      const playerState = this.player.update(dtSec, jellyMods);

      // 3. Step Live Volumetric NeDO Jellyfish Companion + Dynamic Player Capsule Collider
      const jellyState = this.jelly.update(dtSec, this.elapsedSec, playerState);

      // 4. Animate Playground (Dark Pond shimmer, Watcher's Alley spotlight/CCTV, Patrol Dummy)
      this.playground.update(dtSec, this.elapsedSec, jellyState.worldPosition);

      // 5. Render Pass 1 (Refraction capture without outer bell) -> Final Pass
      if (this.refractionTarget && this.jelly.bellMesh) {
        this.jelly.bellMesh.visible = false;
        this.renderer.setRenderTarget(this.refractionTarget);
        this.renderer.render(this.scene, this.camera);
        this.renderer.setRenderTarget(null);
        this.jelly.bellMesh.visible = true;
      }
      this.renderer.render(this.scene, this.camera);

      // 6. Emit lightweight HUD state at ~15 Hz so React never stalls 60fps gameplay
      if (nowMs - this.lastHudEmitMs > 66) {
        this.lastHudEmitMs = nowMs;
        this.emitHudNow();
      }
    }

    this.frameId = requestAnimationFrame(this.tick);
  };

  private emitHudNow(): void {
    if (!this.player || !this.jelly || !this.playground) return;
    const p = this.player.state;
    const j = this.jelly.getTelemetry(p);
    this.callbacks.onHudUpdate({
      ready: true,
      pointerLocked: p.pointerLocked,
      mode: p.mode,
      cameraView: p.cameraView,
      speedKmh: Math.round(p.speedKmh),
      altitudeM: Number(p.position.y.toFixed(1)),
      heightAboveGroundM: Number(p.heightAboveGround.toFixed(1)),
      zoneName: this.playground.getZoneNameAt(p.position),
      autonomy: j.autonomy,
      jellyState: j.activeState,
      jellyStateLabel: j.stateLabel,
      stiffnessLabel: j.stiffnessLabel,
      parachuteActive: j.parachuteActive,
      armorActive: j.armorActive,
      impactAbsorbedFlash: p.landingAbsorbTimer > 0 && p.lastLandingAbsorbed,
      ollieCharge: p.ollieCharge,
      pumping: p.pumping,
      powersliding: p.powersliding,
      grinding: p.grinding,
      grindRailLabel: p.grindRailLabel,
      grindBalance: p.grindBalance,
      wheelContactCount: p.wheelContactCount,
      bailing: p.bailing,
      lastLandingGForce: p.lastLandingGForce,
      fps: this.currentFps,
      nedoAdvanceMs: Number(j.advanceMs.toFixed(2)),
      backendLabel: this.backendLabel,
      errorMessage: null,
    });
  }

  public dispose(): void {
    this.isDisposed = true;
    cancelAnimationFrame(this.frameId);
    this.resizeObserver?.disconnect();
    this.canvas.removeEventListener('click', this.onCanvasClick);

    this.jelly?.dispose();
    this.jelly = null;
    this.player?.dispose();
    this.player = null;
    this.playground?.dispose();
    this.playground = null;
    this.rapierWorld?.free();
    this.rapierWorld = null;

    this.refractionTarget?.dispose();
    this.refractionTarget = null;
    this.envRenderTarget?.dispose();
    this.envRenderTarget = null;
    this.renderer?.dispose();
    this.renderer = null;

    if (this.canvas.parentElement === this.host) {
      this.host.removeChild(this.canvas);
    }
  }
}
