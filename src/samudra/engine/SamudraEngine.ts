import * as THREE from 'three/webgpu';
import { pass, screenUV, float } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  BIOLUME_MODE_INDEX,
  PATTERN_MODE_INDEX,
  WATER_ZONE_CONFIG,
  type SpecimenRecipe,
} from '../types';
import {
  buildHydrostaticRig,
  disposeHydrostaticRig,
  stepHydrostaticRig,
  type HydrostaticRigData,
} from '../physics/HydrostaticRig';
import {
  createGonadCoreMaterial,
  createMarineSnowSystem,
  createMesogleaBellMaterial,
  createOralCurtainMaterial,
  createPelagicBackdropMaterial,
  createSharedOpticsUniforms,
  createSubumbrellaMaterial,
  createTailMaterial,
  createTentacleMaterial,
  createXrayConstraintMaterial,
  type MarineSnowHandle,
  type MesogleaBellMaterialHandle,
  type PelagicBackdropHandle,
  type SharedOpticsUniforms,
} from '../materials/TslOptics';

export interface SamudraEngineCallbacks {
  onFirstInteract?: () => void;
  onBackendReady?: (backendLabel: string) => void;
  onError?: (message: string) => void;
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

function createPlaceholderTexture(): THREE.DataTexture {
  const data = new Uint8Array([4, 14, 28, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * SamudraEngine — 100% Three.js WebGPU + TSL Soft-Body Optical Engine.
 *
 * Rendering Pipeline:
 * - THREE.WebGPURenderer (native WebGPU with automatic Three.js WebGL2 node backend fallback)
 * - Procedural RoomEnvironment PMREM studio IBL + calibrated 3-point pelagic light rig
 * - True Two-Pass Internal-Organ Refraction (Pass 1 captures backdrop + light shafts +
 *   gonads + hyperbolic oral curtains + tentacles; Pass 2 renders refracting outer mesoglea bell)
 * - THREE.RenderPipeline with TSL pass() -> selective bloom() -> subtle TSL pelagic vignette
 */
export class SamudraEngine {
  private host: HTMLElement;
  private canvas: HTMLCanvasElement;
  private callbacks: SamudraEngineCallbacks;

  private renderer: THREE.WebGPURenderer | null = null;
  private renderPipeline: THREE.RenderPipeline | null = null;
  private bloomNode: any = null;

  private scene = new THREE.Scene();
  private camera!: THREE.PerspectiveCamera;
  private controls!: OrbitControls;

  private isSoftwareGl = false;
  private isWebGPU = false;
  private isInitialized = false;
  private isDisposed = false;
  private isRunning = false;
  private frameId = 0;

  // Lighting & environment
  private envRenderTarget: THREE.RenderTarget | null = null;
  private keyLight!: THREE.DirectionalLight;
  private rimLight!: THREE.DirectionalLight;
  private hemiLight!: THREE.HemisphereLight;
  private backdropHandle!: PelagicBackdropHandle;
  private backdropMesh!: THREE.Mesh;
  private snowHandle!: MarineSnowHandle;

  // Refraction capture target
  private refractionTarget: THREE.RenderTarget | null = null;
  private placeholderTex: THREE.DataTexture = createPlaceholderTexture();

  // Shared TSL optical uniforms & tissue materials
  private uniforms: SharedOpticsUniforms = createSharedOpticsUniforms();
  private bellMatHandle!: MesogleaBellMaterialHandle;
  private subMat!: THREE.MeshPhysicalNodeMaterial;
  private gonadMat!: THREE.MeshStandardNodeMaterial;
  private curtainMat!: THREE.MeshPhysicalNodeMaterial;
  private tailMat!: THREE.MeshPhysicalNodeMaterial;
  private tentacleMat!: THREE.MeshStandardNodeMaterial;
  private xrayMat!: THREE.LineBasicNodeMaterial;

  // Creature meshes & live Particulate rig
  private creatureGroup = new THREE.Group();
  private rig: HydrostaticRigData | null = null;
  private bellMesh: THREE.Mesh | null = null;
  private subMesh: THREE.Mesh | null = null;
  private gonadMesh: THREE.Mesh | null = null;
  private xrayLines: THREE.LineSegments | null = null;
  private curtainMeshes: THREE.Mesh[] = [];
  private tailMeshes: THREE.Mesh[] = [];
  private tentacleMeshes: THREE.Mesh[] = [];

  // Simulation timing & fixed-timestep accumulator (30 Hz physics + sub-frame GPU interpolation)
  private currentRecipe!: SpecimenRecipe;
  private lastTimeMs = 0;
  private simTime = 0;
  private physicsAccumulator = 0;
  private readonly fixedPhysicsMs = 1000 / 30;
  private touchAge = 10;
  private touchStrength = 0;

  // Smooth camera framing state
  private creatureCenter = new THREE.Vector3(0, 0, 0);
  private targetDistance: number | null = null;
  private hasInteracted = false;

  // Pointer hydrodynamic fluid current & tap-to-pulse raycasting
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();
  private pointerDownPos = new THREE.Vector2();
  private isPointerDragging = false;
  private interactionPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
  private lastCursorWorld = new THREE.Vector3();
  private hasLastCursor = false;
  private cursorDecay = 0;

  // Zero-allocation scratch helpers
  private readonly _v1 = new THREE.Vector3();
  private readonly _v2 = new THREE.Vector3();
  private readonly _v3 = new THREE.Vector3();
  private readonly _box = new THREE.Box3();
  private resizeObserver: ResizeObserver | null = null;

  constructor(host: HTMLElement, callbacks: SamudraEngineCallbacks = {}) {
    this.host = host;
    this.callbacks = callbacks;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'block w-full h-full touch-none outline-none cursor-grab active:cursor-grabbing';
    this.canvas.setAttribute('aria-label', 'Samudra interactive WebGPU bioluminescent medusa viewport');
    this.host.appendChild(this.canvas);
  }

  public async init(initialRecipe: SpecimenRecipe): Promise<void> {
    if (this.isDisposed) return;
    this.currentRecipe = initialRecipe;
    this.isSoftwareGl = detectSoftwareRasterizer();

    const width = Math.max(1, this.host.clientWidth || window.innerWidth);
    const height = Math.max(1, this.host.clientHeight || window.innerHeight);

    try {
      const renderer = new THREE.WebGPURenderer({
        canvas: this.canvas,
        antialias: !this.isSoftwareGl,
        powerPreference: 'high-performance',
      });
      await renderer.init();
      if (this.isDisposed) {
        renderer.dispose();
        return;
      }

      this.renderer = renderer;
      const backend = (renderer as any).backend;
      this.isWebGPU = Boolean(backend?.isWebGPUBackend);

      const dpr = this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(dpr);
      renderer.setSize(width, height, false);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.08;

      // Monitor WebGPU device loss cleanly
      if (backend?.device?.lost) {
        backend.device.lost.then((info: { reason?: string }) => {
          if (!this.isDisposed && info?.reason !== 'destroyed') {
            this.callbacks.onError?.('WebGPU device was lost. Reloading the viewport restores rendering.');
          }
        });
      }

      this.setupScene(width, height);
      this.setupMaterials();
      this.setupPostProcessing(renderer);
      this.isInitialized = true;

      const latestRecipe = this.currentRecipe ?? initialRecipe;
      this.rebuildAnatomy(latestRecipe, true);
      this.syncUniforms(latestRecipe);
      this.bindEvents();

      this.callbacks.onBackendReady?.(this.isWebGPU ? 'WebGPU · TSL' : 'WebGL2 Node · TSL');
      this.start();
    } catch (err) {
      console.error('[SamudraEngine] Initialization failed:', err);
      this.callbacks.onError?.('Unable to initialize Three.js WebGPU/TSL renderer in this browser.');
    }
  }

  private setupScene(width: number, height: number): void {
    this.scene.fog = new THREE.FogExp2('#041222', 0.0024);

    // Mandatory procedural studio RoomEnvironment IBL so wet clearcoat catches real reflections
    if (this.renderer) {
      try {
        const pmrem = new THREE.PMREMGenerator(this.renderer as any);
        this.envRenderTarget = pmrem.fromScene(new RoomEnvironment(), 0.04);
        this.scene.environment = this.envRenderTarget.texture;
        pmrem.dispose();
      } catch {
        // Safe fallback if PMREM isn't supported on a minimal backend
      }
    }

    // Calibrated 3-point pelagic lighting rig (warm-cool key, deep ocean hemisphere fill, crisp rim)
    this.hemiLight = new THREE.HemisphereLight('#6cc8ff', '#051020', 1.25);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight('#bce8ff', 2.8);
    this.keyLight.position.set(42, 130, 50);
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight('#6ee2ff', 2.6);
    this.rimLight.position.set(-55, -35, -70);
    this.scene.add(this.rimLight);

    // Pelagic water column dome with volumetric overhead crepuscular light shafts
    this.backdropHandle = createPelagicBackdropMaterial(this.uniforms.uTime, this.uniforms.uSwimDistance);
    const domeGeo = new THREE.SphereGeometry(620, 32, 24);
    this.backdropMesh = new THREE.Mesh(domeGeo, this.backdropHandle.material);
    this.backdropMesh.renderOrder = -10;
    this.backdropMesh.frustumCulled = false;
    this.scene.add(this.backdropMesh);

    // Dual-depth marine snow & bokeh plankton streaming downward with live jet propulsion
    this.snowHandle = createMarineSnowSystem(
      this.uniforms.uTime,
      this.uniforms.uSwimDistance,
      this.isSoftwareGl ? 650 : 1400,
    );
    this.snowHandle.sprite.renderOrder = 0;
    this.scene.add(this.snowHandle.sprite);

    this.scene.add(this.creatureGroup);

    // Camera & smooth damped OrbitControls
    this.camera = new THREE.PerspectiveCamera(34, width / height, 2, 1600);
    this.camera.position.set(0, 6, 134);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.055;
    this.controls.enablePan = true;
    this.controls.minDistance = 44;
    this.controls.maxDistance = 310;
    this.controls.autoRotate = !this.isSoftwareGl;
    this.controls.autoRotateSpeed = 0.38;
    this.controls.target.set(0, -2, 0);
    this.controls.addEventListener('start', this.handleControlsStart);

    // Internal-organ refraction render target (scaled cleanly to device pixel ratio)
    const rtScale = this.isSoftwareGl ? 0.5 : 0.75;
    const rtW = Math.max(64, Math.floor(width * rtScale));
    const rtH = Math.max(64, Math.floor(height * rtScale));
    this.refractionTarget = new THREE.RenderTarget(rtW, rtH, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      generateMipmaps: false,
    });
  }

  private setupMaterials(): void {
    const initialTex = this.refractionTarget?.texture ?? this.placeholderTex;
    this.bellMatHandle = createMesogleaBellMaterial(this.uniforms, initialTex);
    this.subMat = createSubumbrellaMaterial(this.uniforms);
    this.gonadMat = createGonadCoreMaterial(this.uniforms);
    this.curtainMat = createOralCurtainMaterial(this.uniforms);
    this.tailMat = createTailMaterial(this.uniforms);
    this.tentacleMat = createTentacleMaterial(this.uniforms);
    this.xrayMat = createXrayConstraintMaterial(this.uniforms);
  }

  private setupPostProcessing(renderer: THREE.WebGPURenderer): void {
    // Skip multi-pass bloom on software rasterizers to keep frame pacing fluid
    if (this.isSoftwareGl) return;
    try {
      const pipeline = new THREE.RenderPipeline(renderer);
      const scenePass = pass(this.scene, this.camera);
      const sceneColor = scenePass.getTextureNode('output');

      const bloomPass = bloom(sceneColor as any, 0.42, 0.48, 0.62);
      this.bloomNode = bloomPass;

      // Subtle pelagic lens vignette in pure TSL
      const dist = screenUV.sub(0.5).length();
      const vig = float(1.0).sub(dist.mul(0.58)).clamp(0.45, 1.0);
      pipeline.outputNode = sceneColor.add(bloomPass).mul(vig);

      this.renderPipeline = pipeline;
    } catch (err) {
      console.warn('[SamudraEngine] RenderPipeline bloom skipped, using direct WebGPURenderer:', err);
      this.renderPipeline = null;
    }
  }

  public rebuildAnatomy(recipe: SpecimenRecipe, immediateCamera: boolean = false): void {
    this.currentRecipe = recipe;
    if (!this.isInitialized || this.isDisposed) return;
    this.disposeRigMeshes();

    const rig = buildHydrostaticRig(recipe.anatomy);
    this.rig = rig;

    // Careful anatomical renderOrder guarantees zero harsh transparency sorting glitches:
    // Tentacles (10) -> Oral Curtains (15) -> Gonad Core (20) -> Subumbrella (25) -> Outer Mesoglea Bell (30)
    this.tentacleMeshes = rig.tentacleRuntimes.map((rt) => {
      const mesh = new THREE.Mesh(rt.geometry, this.tentacleMat);
      mesh.renderOrder = 10;
      mesh.frustumCulled = false;
      this.creatureGroup.add(mesh);
      return mesh;
    });

    this.tailMeshes = rig.tailRuntimes.map((rt) => {
      const mesh = new THREE.Mesh(rt.geometry, this.tailMat);
      mesh.renderOrder = 12;
      mesh.frustumCulled = false;
      this.creatureGroup.add(mesh);
      return mesh;
    });

    this.curtainMeshes = rig.curtainRuntimes.map((rt) => {
      const mesh = new THREE.Mesh(rt.geometry, this.curtainMat);
      mesh.renderOrder = 15;
      mesh.frustumCulled = false;
      this.creatureGroup.add(mesh);
      return mesh;
    });

    this.gonadMesh = new THREE.Mesh(rig.gonadGeometry, this.gonadMat);
    this.gonadMesh.renderOrder = 20;
    this.gonadMesh.frustumCulled = false;
    this.creatureGroup.add(this.gonadMesh);

    this.subMesh = new THREE.Mesh(rig.subumbrellaGeometry, this.subMat);
    this.subMesh.renderOrder = 25;
    this.subMesh.frustumCulled = false;
    this.creatureGroup.add(this.subMesh);

    this.bellMesh = new THREE.Mesh(rig.bellGeometry, this.bellMatHandle.material);
    this.bellMesh.renderOrder = 30;
    this.bellMesh.frustumCulled = false;
    this.creatureGroup.add(this.bellMesh);

    this.xrayLines = new THREE.LineSegments(rig.xrayLineGeometry, this.xrayMat);
    this.xrayLines.renderOrder = 40;
    this.xrayLines.visible = recipe.hydrodynamics.showPhysicsXray;
    this.xrayLines.frustumCulled = false;
    this.creatureGroup.add(this.xrayLines);

    this.frameCreature(immediateCamera);
  }

  /** Instant 60fps TSL uniform sync (ZERO geometry or shader rebuild!) */
  public syncUniforms(recipe: SpecimenRecipe): void {
    this.currentRecipe = recipe;
    const { optics, surface, hydrodynamics } = recipe;

    this.uniforms.uClarity.value = optics.clarity;
    this.uniforms.uRefractionStrength.value = optics.refractionStrength;
    this.uniforms.uDispersion.value = optics.chromaticDispersion;
    this.uniforms.uClearcoat.value = optics.clearcoat;
    this.uniforms.uIridescence.value = optics.iridescence;
    this.uniforms.uSubsurface.value = optics.subsurfaceGlow;
    this.uniforms.uCanalDepth.value = optics.canalDepth;

    this.uniforms.uPatternMode.value = PATTERN_MODE_INDEX[surface.patternMode];
    this.uniforms.uPatternIntensity.value = surface.patternIntensity;
    this.uniforms.uPatternScale.value = surface.patternScale;
    this.uniforms.uBiolumeMode.value = BIOLUME_MODE_INDEX[surface.biolumeMode];
    this.uniforms.uBiolumeIntensity.value = surface.biolumeIntensity;

    this.uniforms.uCoreColor.value.set(surface.coreColor);
    this.uniforms.uMesogleaColor.value.set(surface.mesogleaColor);
    this.uniforms.uCanalAccentColor.value.set(surface.canalAccentColor);
    this.uniforms.uMarginTipColor.value.set(surface.marginTipColor);

    if (!this.isInitialized || this.isDisposed) return;

    if (this.bloomNode?.strength) {
      this.bloomNode.strength.value = optics.bloomStrength;
    }

    // Water zone atmosphere & lighting
    const zone = WATER_ZONE_CONFIG[hydrodynamics.waterZone];
    if (this.backdropHandle) {
      this.backdropHandle.uTopColor.value.set(zone.topColor);
      this.backdropHandle.uBottomColor.value.set(zone.bottomColor);
      this.backdropHandle.uShaftIntensity.value = zone.shaftIntensity;
    }
    if (this.scene.fog instanceof THREE.FogExp2) {
      this.scene.fog.color.set(zone.fogColor);
    }
    if (this.keyLight) {
      this.keyLight.color.set(zone.keyColor);
      this.keyLight.intensity = zone.keyIntensity;
    }
    if (this.rimLight) {
      this.rimLight.color.set(zone.rimColor);
      this.rimLight.intensity = zone.rimIntensity;
    }
    if (this.snowHandle) {
      this.snowHandle.uColor.value.set(surface.canalAccentColor).lerp(new THREE.Color('#d8eeff'), 0.65);
    }

    if (this.controls) {
      this.controls.autoRotate = !this.isSoftwareGl && hydrodynamics.autoOrbit;
    }
    if (this.xrayLines) {
      this.xrayLines.visible = hydrodynamics.showPhysicsXray;
    }
  }

  /** Trigger a living bioluminescent excitation wave radiating from any 3D point on the organism */
  public triggerBiolumePulse(worldOrigin?: THREE.Vector3): void {
    if (!this.isInitialized || this.isDisposed) return;
    if (worldOrigin) {
      this.uniforms.uTouchOrigin.value.copy(worldOrigin);
    } else {
      const bellY = (this.rig?.pinRestY.mid ?? 18) + (this.rig?.surgeY ?? 0) + 4;
      this.uniforms.uTouchOrigin.value.set(0, bellY, this.currentRecipe.anatomy.bellRadius * 0.7);
    }
    this.touchAge = 0;
    this.touchStrength = 1.15;
    this.uniforms.uTouchAge.value = 0;
    this.uniforms.uTouchStrength.value = 1.15;
  }

  public resetCamera(): void {
    if (!this.isInitialized || this.isDisposed) return;
    this.frameCreature(false);
  }

  private frameCreature(immediate: boolean): void {
    if (!this.rig || !this.camera || !this.controls) return;
    this._box.makeEmpty();
    const pos = this.rig.system.positions;
    for (let i = 0; i < pos.length; i += 3) {
      const x = pos[i];
      const y = pos[i + 1];
      const z = pos[i + 2];
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        this._v1.set(x, y, z);
        this._box.expandByPoint(this._v1);
      }
    }
    if (this._box.isEmpty()) return;

    this._box.getSize(this._v1);
    this._box.getCenter(this._v2);
    // Focus gracefully slightly above geometric center so the glass bell & glowing gonads command the frame
    const bellTopY = this._box.max.y;
    const targetY = THREE.MathUtils.lerp(this._v2.y, bellTopY - 18, 0.42);
    this.creatureCenter.set(0, targetY, 0);

    const maxSpan = Math.max(this._v1.x * 1.15, this._v1.y * 0.78, 52);
    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const fitDist = Math.max(92, Math.min(205, (maxSpan * 0.6) / Math.tan(fovRad * 0.5)));

    if (immediate) {
      this.controls.target.copy(this.creatureCenter);
      this.camera.position.set(0, targetY + 10, fitDist);
      this.controls.update();
      this.targetDistance = null;
    } else {
      this.targetDistance = fitDist;
    }
  }

  private bindEvents(): void {
    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.host);
    window.addEventListener('resize', this.handleResize);
    this.canvas.addEventListener('pointerdown', this.handlePointerDown);
    this.canvas.addEventListener('pointermove', this.handlePointerMove);
    this.canvas.addEventListener('pointerup', this.handlePointerUp);
    this.canvas.addEventListener('pointerleave', this.handlePointerLeave);
  }

  private handleControlsStart = (): void => {
    this.targetDistance = null;
    if (!this.hasInteracted) {
      this.hasInteracted = true;
      this.callbacks.onFirstInteract?.();
    }
  };

  private handlePointerDown = (e: PointerEvent): void => {
    this.isPointerDragging = true;
    this.pointerDownPos.set(e.clientX, e.clientY);
  };

  private handlePointerMove = (e: PointerEvent): void => {
    if (!this.rig || !this.camera) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    this.pointerNdc.set(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );

    // Only inject hydrodynamic water wake when sweeping gently over the canvas (never fight OrbitControls drag!)
    if (this.isPointerDragging) {
      this.hasLastCursor = false;
      return;
    }

    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    // Project onto camera-facing plane passing through creature center
    this.camera.getWorldDirection(this._v1).negate();
    this.interactionPlane.setFromNormalAndCoplanarPoint(this._v1, this.creatureCenter);
    if (this.raycaster.ray.intersectPlane(this.interactionPlane, this._v2)) {
      if (this.hasLastCursor) {
        this._v3.copy(this._v2).sub(this.lastCursorWorld);
        // Clamp velocity to avoid extreme force spikes on fast mouse flicks
        const speed = this._v3.length();
        if (speed > 8) this._v3.multiplyScalar(8 / speed);
        this.rig.vortexForce.cursorPos.copy(this._v2);
        this.rig.vortexForce.cursorVel.lerp(this._v3, 0.5);
        this.rig.vortexForce.cursorActive = true;
        this.cursorDecay = 1.0;
      }
      this.lastCursorWorld.copy(this._v2);
      this.hasLastCursor = true;
    }
  };

  private handlePointerUp = (e: PointerEvent): void => {
    this.isPointerDragging = false;
    const moveDist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
    // Clean click (< 6px drag) triggers a real 3D bioluminescent wave from the exact hit point!
    if (moveDist < 6 && this.bellMesh && this.camera) {
      const rect = this.canvas.getBoundingClientRect();
      this.pointerNdc.set(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1,
      );
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      const hits = this.raycaster.intersectObject(this.bellMesh, false);
      if (hits.length > 0) {
        this.triggerBiolumePulse(hits[0].point);
      } else {
        this.triggerBiolumePulse();
      }
      if (!this.hasInteracted) {
        this.hasInteracted = true;
        this.callbacks.onFirstInteract?.();
      }
    }
  };

  private handlePointerLeave = (): void => {
    this.isPointerDragging = false;
    this.hasLastCursor = false;
  };

  private handleResize = (): void => {
    if (!this.isInitialized || this.isDisposed || !this.renderer) return;
    const width = Math.max(1, this.host.clientWidth || window.innerWidth);
    const height = Math.max(1, this.host.clientHeight || window.innerHeight);

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);

    if (this.refractionTarget) {
      const rtScale = this.isSoftwareGl ? 0.5 : 0.75;
      this.refractionTarget.setSize(
        Math.max(64, Math.floor(width * rtScale)),
        Math.max(64, Math.floor(height * rtScale)),
      );
    }
  };

  private start(): void {
    if (this.isRunning || this.isDisposed) return;
    this.isRunning = true;
    this.lastTimeMs = performance.now();
    this.tick();
  }

  private scheduleNextFrame(): void {
    if (!this.isRunning || this.isDisposed) return;
    if (this.isSoftwareGl) {
      // Pace cleanly on software WebGL/WebGPU fallback so browser UI stays responsive
      const gl = this.canvas.getContext('webgl2');
      if (gl && typeof gl.fenceSync === 'function') {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        const poll = () => {
          if (!this.isRunning || this.isDisposed) return;
          const state = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
          if (state === gl.UNSIGNALED) {
            this.frameId = window.setTimeout(poll, 8);
          } else {
            if (sync) gl.deleteSync(sync);
            this.frameId = window.setTimeout(() => this.tick(), 65);
          }
        };
        this.frameId = window.setTimeout(poll, 8);
      } else {
        this.frameId = window.setTimeout(() => this.tick(), 75);
      }
    } else {
      this.frameId = requestAnimationFrame(() => this.tick());
    }
  }

  private tick(): void {
    if (!this.isRunning || this.isDisposed || !this.renderer) return;

    const now = performance.now();
    const dtMs = Math.min(80, Math.max(1, now - this.lastTimeMs));
    this.lastTimeMs = now;
    const dtSec = dtMs * 0.001;

    // Decay cursor hydrodynamic impulse smoothly
    if (this.rig) {
      if (this.cursorDecay > 0.01) {
        this.cursorDecay *= Math.exp(-dtSec * 4.5);
        this.rig.vortexForce.cursorVel.multiplyScalar(0.88);
      } else {
        this.rig.vortexForce.cursorActive = false;
      }
    }

    // Advance interactive bioluminescent touch wave
    if (this.touchStrength > 0.005) {
      this.touchAge += dtSec;
      this.touchStrength *= Math.exp(-dtSec * 0.55);
      this.uniforms.uTouchAge.value = this.touchAge;
      this.uniforms.uTouchStrength.value = this.touchStrength;
    }

    // Step unified Particulate.js hydrostatic physics at fixed 30Hz + GPU sub-frame interpolation
    const hydro = this.currentRecipe.hydrodynamics;
    if (hydro.playing && this.rig) {
      const scaledMs = dtMs * (0.45 + hydro.pulseTempo * 1.15);
      this.simTime += scaledMs * 0.001;
      this.physicsAccumulator += scaledMs;

      let subSteps = 0;
      while (this.physicsAccumulator >= this.fixedPhysicsMs && subSteps < 3) {
        stepHydrostaticRig(
          this.rig,
          this.simTime,
          this.fixedPhysicsMs * 0.001,
          hydro.strokePower,
          hydro.vortexStrength,
        );
        this.physicsAccumulator -= this.fixedPhysicsMs;
        subSteps++;
      }

      const stepProgress = Math.max(0, Math.min(1, this.physicsAccumulator / this.fixedPhysicsMs));
      this.uniforms.uStepProgress.value = stepProgress;
      this.uniforms.uTime.value = this.simTime;
      this.uniforms.uContractWave.value = this.rig.contractPulse;
      // Sub-frame interpolated propulsion distance keeps downward plankton stream silky smooth at 60fps+
      this.uniforms.uSwimDistance.value =
        this.rig.swimDistance + this.rig.swimVelocity * (this.physicsAccumulator * 0.001);
    }

    // Relaxed camera tracking lets the organism's upward jet lunge & coasting glide read clearly in frame
    const surgeY = this.rig?.surgeY ?? 0;
    this._v1.set(this.creatureCenter.x, this.creatureCenter.y + surgeY * 0.12, this.creatureCenter.z);
    this.controls.target.lerp(this._v1, 1 - Math.exp(-2.6 * dtSec));

    if (this.targetDistance !== null) {
      this._v2.copy(this.camera.position).sub(this.controls.target);
      const curD = this._v2.length();
      if (curD > 1e-3) {
        const nextD = THREE.MathUtils.damp(curD, this.targetDistance, 4.5, dtSec);
        this._v2.multiplyScalar(nextD / curD);
        this.camera.position.copy(this.controls.target).add(this._v2);
        if (Math.abs(nextD - this.targetDistance) < 0.35) {
          this.targetDistance = null;
        }
      }
    }
    this.controls.update();

    // ── PASS 1: TRUE INTERNAL-ORGAN REFRACTION CAPTURE ──
    // Hide ONLY the outer mesoglea bell shell so the refraction target captures the pelagic
    // water column, overhead light shafts, glowing 4-fold gonads, ruffled silk oral curtains,
    // and trailing beaded tentacles — then Pass 2 bends & disperses them through the bell!
    if (this.refractionTarget && this.bellMesh && this.currentRecipe.optics.refractionStrength > 0.02) {
      const prevVis = this.bellMesh.visible;
      const prevXray = this.xrayLines?.visible ?? false;
      this.bellMesh.visible = false;
      if (this.xrayLines) this.xrayLines.visible = false;

      this.renderer.setRenderTarget(this.refractionTarget);
      this.renderer.render(this.scene, this.camera);
      this.renderer.setRenderTarget(null);

      this.bellMesh.visible = prevVis;
      if (this.xrayLines) this.xrayLines.visible = prevXray;
      this.bellMatHandle.setRefractionTexture(this.refractionTarget.texture);
    }

    // ── PASS 2 & 3: FULL SCENE + TSL RENDERPIPELINE BLOOM & VIGNETTE ──
    if (this.renderPipeline) {
      try {
        this.renderPipeline.render();
      } catch {
        this.renderPipeline = null;
        this.renderer.render(this.scene, this.camera);
      }
    } else {
      this.renderer.render(this.scene, this.camera);
    }

    this.scheduleNextFrame();
  }

  private disposeRigMeshes(): void {
    const removeMesh = (m: THREE.Object3D | null) => {
      if (m) this.creatureGroup.remove(m);
    };
    removeMesh(this.bellMesh);
    removeMesh(this.subMesh);
    removeMesh(this.gonadMesh);
    removeMesh(this.xrayLines);
    for (const m of this.curtainMeshes) removeMesh(m);
    for (const m of this.tailMeshes) removeMesh(m);
    for (const m of this.tentacleMeshes) removeMesh(m);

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
    this.isDisposed = true;
    this.isRunning = false;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);

    this.resizeObserver?.disconnect();
    window.removeEventListener('resize', this.handleResize);
    this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
    this.canvas.removeEventListener('pointermove', this.handlePointerMove);
    this.canvas.removeEventListener('pointerup', this.handlePointerUp);
    this.canvas.removeEventListener('pointerleave', this.handlePointerLeave);

    this.controls?.removeEventListener('start', this.handleControlsStart);
    this.controls?.dispose();

    this.disposeRigMeshes();

    this.backdropMesh?.geometry.dispose();
    this.backdropHandle?.material.dispose();
    this.snowHandle?.sprite.geometry.dispose();
    this.snowHandle?.material.dispose();

    this.bellMatHandle?.material.dispose();
    this.subMat?.dispose();
    this.gonadMat?.dispose();
    this.curtainMat?.dispose();
    this.tailMat?.dispose();
    this.tentacleMat?.dispose();
    this.xrayMat?.dispose();

    this.refractionTarget?.dispose();
    this.envRenderTarget?.dispose();
    this.placeholderTex.dispose();

    if (this.bloomNode && typeof this.bloomNode.dispose === 'function') {
      this.bloomNode.dispose();
    }
    this.renderer?.dispose();
    this.canvas.remove();
  }
}
