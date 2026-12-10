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
import {
  createDefaultSandboxColliders,
  createDefaultSandboxControls,
  type IJellyfishSolver,
  type SandboxColliderState,
  type SandboxControlsState,
  type SolverMaterialSet,
  type SolverMetrics,
} from '../solvers/JellyfishSolver';
import { ParticulateSolver } from '../solvers/ParticulateSolver';
import { NeDOSolver } from '../solvers/NeDOSolver';

export interface SamudraEngineCallbacks {
  onFirstInteract?: () => void;
  onBackendReady?: (backendLabel: string) => void;
  onMetrics?: (metrics: SolverMetrics) => void;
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
 * SamudraEngine — 100% Three.js WebGPU + TSL Soft-Body Optical Engine
 * with hot-swappable `ParticulateSolver` (CPU Verlet) and `NeDOSolver` (WebGPU neural deformable)
 * plus a standalone interactive analytic collider sandbox mode (`?mode=nedo-test`).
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

  // Swappable solver & creature group
  private creatureGroup = new THREE.Group();
  private solver: IJellyfishSolver | null = null;
  private solverSwapSeq = 0;

  // Standalone Sandbox Analytic Colliders (Floor plane y=0, Raised Ledge Box, Draggable Sphere)
  private sandboxGroup = new THREE.Group();
  private sandboxColliders: SandboxColliderState = createDefaultSandboxColliders();
  private sandboxControls: SandboxControlsState = createDefaultSandboxControls(false);
  private floorMesh: THREE.Mesh | null = null;
  private floorGrid: THREE.GridHelper | null = null;
  private ledgeMesh: THREE.Mesh | null = null;
  private ledgeWire: THREE.LineSegments | null = null;
  private sphereColliderMesh: THREE.Mesh | null = null;
  private sphereColliderWire: THREE.Mesh | null = null;
  private sphereWireMat: THREE.MeshBasicMaterial | null = null;

  // Simulation timing & telemetry
  private currentRecipe!: SpecimenRecipe;
  private lastTimeMs = 0;
  private simTime = 0;
  private touchAge = 10;
  private touchStrength = 0;
  private lastSurgeY = 0;
  private fpsAccum = 0;
  private fpsFrames = 0;
  private currentFps = 60;
  private lastMetricsEmitMs = 0;
  private smoothAdvanceMs = 0;

  // Smooth camera framing state
  private creatureCenter = new THREE.Vector3(0, 0, 0);
  private targetDistance: number | null = null;
  private hasInteracted = false;

  // Pointer hydrodynamic fluid current, tap-to-pulse & sphere collider dragging
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();
  private pointerDownPos = new THREE.Vector2();
  private isPointerDragging = false;
  private isDraggingSphere = false;
  private isHoveringSphere = false;
  private sphereDragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
  private sphereDragOffset = new THREE.Vector3();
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

  public async init(
    initialRecipe: SpecimenRecipe,
    initialSandbox: SandboxControlsState = createDefaultSandboxControls(false),
  ): Promise<void> {
    if (this.isDisposed) return;
    this.currentRecipe = initialRecipe;
    this.sandboxControls = { ...initialSandbox };
    this.sandboxColliders.enabled = initialSandbox.sandboxMode;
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

      if (backend?.device?.lost) {
        backend.device.lost.then((info: { reason?: string }) => {
          if (!this.isDisposed && info?.reason !== 'destroyed') {
            this.callbacks.onError?.('WebGPU device was lost. Reloading the viewport restores rendering.');
          }
        });
      }

      this.setupScene(width, height);
      this.setupMaterials();
      this.setupSandboxColliders();
      this.setupPostProcessing(renderer);
      this.isInitialized = true;

      const latestRecipe = this.currentRecipe ?? initialRecipe;
      await this.rebuildAnatomy(latestRecipe, true);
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

    this.hemiLight = new THREE.HemisphereLight('#6cc8ff', '#051020', 1.25);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight('#bce8ff', 2.8);
    this.keyLight.position.set(42, 130, 50);
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight('#6ee2ff', 2.6);
    this.rimLight.position.set(-55, -35, -70);
    this.scene.add(this.rimLight);

    this.backdropHandle = createPelagicBackdropMaterial(this.uniforms.uTime, this.uniforms.uSwimDistance);
    const domeGeo = new THREE.SphereGeometry(620, 32, 24);
    this.backdropMesh = new THREE.Mesh(domeGeo, this.backdropHandle.material);
    this.backdropMesh.renderOrder = -10;
    this.backdropMesh.frustumCulled = false;
    this.scene.add(this.backdropMesh);

    this.snowHandle = createMarineSnowSystem(
      this.uniforms.uTime,
      this.uniforms.uSwimDistance,
      this.isSoftwareGl ? 650 : 1400,
    );
    this.snowHandle.sprite.renderOrder = 0;
    this.scene.add(this.snowHandle.sprite);

    this.scene.add(this.sandboxGroup);
    this.scene.add(this.creatureGroup);

    this.camera = new THREE.PerspectiveCamera(34, width / height, 2, 1600);
    this.camera.position.set(0, 6, 134);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.055;
    this.controls.enablePan = true;
    this.controls.minDistance = 44;
    this.controls.maxDistance = 320;
    this.controls.autoRotate = !this.isSoftwareGl;
    this.controls.autoRotateSpeed = 0.38;
    this.controls.target.set(0, -2, 0);
    this.controls.addEventListener('start', this.handleControlsStart);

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

  /**
   * Build translucent grey + wireframe visuals for the 3 analytic colliders in NeDO Sandbox Mode:
   * 1. Floor plane (y = 0 m in NeDO <=> y = SANDBOX_FLOOR_Y)
   * 2. Raised ledge box
   * 3. Mouse-draggable sphere collider
   */
  private setupSandboxColliders(): void {
    const c = this.sandboxColliders;

    // 1. Floor plane + crisp subtle architectural grid
    const floorGeo = new THREE.PlaneGeometry(180, 180);
    floorGeo.rotateX(-Math.PI / 2);
    const floorMat = new THREE.MeshStandardMaterial({
      color: '#1b2735',
      roughness: 0.85,
      metalness: 0.08,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    this.floorMesh = new THREE.Mesh(floorGeo, floorMat);
    this.floorMesh.position.set(0, c.floorY, 0);
    this.floorMesh.renderOrder = 2;
    this.sandboxGroup.add(this.floorMesh);

    this.floorGrid = new THREE.GridHelper(160, 20, '#5a7d9c', '#293e54');
    this.floorGrid.position.set(0, c.floorY + 0.06, 0);
    const gridMat = this.floorGrid.material as THREE.Material;
    gridMat.transparent = true;
    gridMat.opacity = 0.42;
    this.sandboxGroup.add(this.floorGrid);

    // 2. Raised Ledge Box (translucent slate grey + wireframe edge cage)
    const ledgeGeo = new THREE.BoxGeometry(
      c.ledgeHalfExtents[0] * 2,
      c.ledgeHalfExtents[1] * 2,
      c.ledgeHalfExtents[2] * 2,
    );
    const ledgeMat = new THREE.MeshStandardMaterial({
      color: '#6b7d90',
      roughness: 0.55,
      metalness: 0.12,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    });
    this.ledgeMesh = new THREE.Mesh(ledgeGeo, ledgeMat);
    this.ledgeMesh.position.set(c.ledgeCenter[0], c.ledgeCenter[1], c.ledgeCenter[2]);
    this.ledgeMesh.renderOrder = 4;
    this.sandboxGroup.add(this.ledgeMesh);

    const ledgeEdges = new THREE.EdgesGeometry(ledgeGeo);
    const ledgeWireMat = new THREE.LineBasicMaterial({
      color: '#9db4ca',
      transparent: true,
      opacity: 0.6,
    });
    this.ledgeWire = new THREE.LineSegments(ledgeEdges, ledgeWireMat);
    this.ledgeWire.position.copy(this.ledgeMesh.position);
    this.ledgeWire.renderOrder = 5;
    this.sandboxGroup.add(this.ledgeWire);

    // 3. Mouse-Draggable Sphere Collider (translucent grey + crisp wireframe overlay)
    const sphereGeo = new THREE.SphereGeometry(c.sphereRadius, 24, 18);
    const sphereMat = new THREE.MeshStandardMaterial({
      color: '#7c90a4',
      roughness: 0.42,
      metalness: 0.15,
      transparent: true,
      opacity: 0.26,
      depthWrite: false,
    });
    this.sphereColliderMesh = new THREE.Mesh(sphereGeo, sphereMat);
    this.sphereColliderMesh.position.set(c.sphereCenter[0], c.sphereCenter[1], c.sphereCenter[2]);
    this.sphereColliderMesh.renderOrder = 5;
    this.sandboxGroup.add(this.sphereColliderMesh);

    const sphereWireGeo = new THREE.SphereGeometry(c.sphereRadius * 1.004, 18, 12);
    this.sphereWireMat = new THREE.MeshBasicMaterial({
      color: '#b4cce0',
      wireframe: true,
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    });
    this.sphereColliderWire = new THREE.Mesh(sphereWireGeo, this.sphereWireMat);
    this.sphereColliderWire.position.copy(this.sphereColliderMesh.position);
    this.sphereColliderWire.renderOrder = 6;
    this.sandboxGroup.add(this.sphereColliderWire);

    this.sandboxGroup.visible = this.sandboxControls.sandboxMode;
  }

  private getMaterialSet(): SolverMaterialSet {
    return {
      bellMat: this.bellMatHandle.material,
      subMat: this.subMat,
      gonadMat: this.gonadMat,
      curtainMat: this.curtainMat,
      tailMat: this.tailMat,
      tentacleMat: this.tentacleMat,
      xrayMat: this.xrayMat,
    };
  }

  private setupPostProcessing(renderer: THREE.WebGPURenderer): void {
    if (this.isSoftwareGl) return;
    try {
      const pipeline = new THREE.RenderPipeline(renderer);
      const scenePass = pass(this.scene, this.camera);
      const sceneColor = scenePass.getTextureNode('output');

      const bloomPass = bloom(sceneColor as any, 0.42, 0.48, 0.62);
      this.bloomNode = bloomPass;

      const dist = screenUV.sub(0.5).length();
      const vig = float(1.0).sub(dist.mul(0.58)).clamp(0.45, 1.0);
      pipeline.outputNode = sceneColor.add(bloomPass).mul(vig);

      this.renderPipeline = pipeline;
    } catch (err) {
      console.warn('[SamudraEngine] RenderPipeline bloom skipped, using direct WebGPURenderer:', err);
      this.renderPipeline = null;
    }
  }

  public async rebuildAnatomy(recipe: SpecimenRecipe, immediateCamera: boolean = false): Promise<void> {
    this.currentRecipe = recipe;
    if (!this.isInitialized || this.isDisposed || !this.renderer) return;

    const seq = ++this.solverSwapSeq;
    const desiredKind = this.sandboxControls.sandboxMode ? this.sandboxControls.solverKind : 'particulate';

    const nextSolver: IJellyfishSolver =
      desiredKind === 'nedo' ? new NeDOSolver(this.renderer) : new ParticulateSolver();

    try {
      await nextSolver.init(
        recipe.anatomy,
        this.getMaterialSet(),
        this.sandboxControls,
        this.sandboxColliders,
      );
    } catch (err) {
      console.error('[SamudraEngine] Solver init failed, falling back to ParticulateSolver:', err);
      nextSolver.dispose();
      const fallback = new ParticulateSolver();
      await fallback.init(
        recipe.anatomy,
        this.getMaterialSet(),
        this.sandboxControls,
        this.sandboxColliders,
      );
      if (seq !== this.solverSwapSeq || this.isDisposed) {
        fallback.dispose();
        return;
      }
      this.mountSolver(fallback, recipe, immediateCamera);
      return;
    }

    if (seq !== this.solverSwapSeq || this.isDisposed) {
      nextSolver.dispose();
      return;
    }

    this.mountSolver(nextSolver, recipe, immediateCamera);
  }

  private mountSolver(
    nextSolver: IJellyfishSolver,
    recipe: SpecimenRecipe,
    immediateCamera: boolean,
  ): void {
    if (this.solver) {
      this.creatureGroup.remove(this.solver.rootGroup);
      this.solver.dispose();
    }
    this.solver = nextSolver;
    this.creatureGroup.add(nextSolver.rootGroup);

    if (nextSolver.xrayLines) {
      nextSolver.xrayLines.visible = recipe.hydrodynamics.showPhysicsXray;
    }

    this.emitMetricsNow();
    this.frameCreature(immediateCamera);
  }

  public async setSandboxState(next: SandboxControlsState): Promise<void> {
    const prev = this.sandboxControls;
    const prevEffectiveKind = prev.sandboxMode ? prev.solverKind : 'particulate';
    const nextEffectiveKind = next.sandboxMode ? next.solverKind : 'particulate';
    const modeChanged = prev.sandboxMode !== next.sandboxMode;

    this.sandboxControls = { ...next };
    this.sandboxColliders.enabled = next.sandboxMode;
    this.sandboxGroup.visible = next.sandboxMode;

    if (!this.isInitialized || this.isDisposed) return;

    // Disable autoRotate in sandbox mode so dragging the sphere obstacle feels rock-steady
    if (this.controls) {
      this.controls.autoRotate =
        !this.isSoftwareGl && !next.sandboxMode && this.currentRecipe.hydrodynamics.autoOrbit;
    }

    if (prevEffectiveKind !== nextEffectiveKind) {
      await this.rebuildAnatomy(this.currentRecipe, false);
    } else if (this.solver) {
      this.solver.updateColliders(this.sandboxColliders);
      this.solver.applySandboxConfig(this.sandboxControls);
      if (modeChanged) {
        this.frameCreature(false);
      }
      this.emitMetricsNow();
    }
  }

  public resetSandboxDrop(): void {
    if (!this.isInitialized || this.isDisposed || !this.solver) return;
    this.solver.resetDrop(this.sandboxColliders, this.sandboxControls);
    this.emitMetricsNow();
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
      this.controls.autoRotate =
        !this.isSoftwareGl && !this.sandboxControls.sandboxMode && hydrodynamics.autoOrbit;
    }
    if (this.solver?.xrayLines) {
      this.solver.xrayLines.visible = hydrodynamics.showPhysicsXray;
    }
  }

  public triggerBiolumePulse(worldOrigin?: THREE.Vector3): void {
    if (!this.isInitialized || this.isDisposed) return;
    if (worldOrigin) {
      this.uniforms.uTouchOrigin.value.copy(worldOrigin);
    } else {
      this.uniforms.uTouchOrigin.value.set(
        0,
        this.creatureCenter.y + 12 + this.lastSurgeY * 0.4,
        this.currentRecipe.anatomy.bellRadius * 0.7,
      );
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
    if (!this.solver || !this.camera || !this.controls) return;
    if (!this.solver.getFramingBox(this._box)) return;

    this._box.getSize(this._v1);
    this._box.getCenter(this._v2);

    if (this.sandboxControls.sandboxMode) {
      // Frame the entire collider arena (floor plane, raised ledge, draggable sphere, AND jellyfish!)
      this.creatureCenter.set(4, this.sandboxColliders.floorY + 34, 0);
      const fitDist = 178;
      if (immediate) {
        this.controls.target.copy(this.creatureCenter);
        this.camera.position.set(16, this.sandboxColliders.floorY + 56, fitDist);
        this.controls.update();
        this.targetDistance = null;
      } else {
        this.targetDistance = fitDist;
      }
      return;
    }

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

  private updatePointerNdc(e: PointerEvent): boolean {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    this.pointerNdc.set(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );
    return true;
  }

  private handlePointerDown = (e: PointerEvent): void => {
    this.isPointerDragging = true;
    this.pointerDownPos.set(e.clientX, e.clientY);

    // In Sandbox Mode, raycast the mouse-draggable sphere collider first!
    if (
      this.sandboxControls.sandboxMode &&
      this.sphereColliderMesh &&
      this.camera &&
      this.updatePointerNdc(e)
    ) {
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      const hits = this.raycaster.intersectObject(this.sphereColliderMesh, false);
      if (hits.length > 0) {
        this.isDraggingSphere = true;
        this.controls.enabled = false;
        this.camera.getWorldDirection(this._v1).negate();
        this.sphereDragPlane.setFromNormalAndCoplanarPoint(
          this._v1,
          this.sphereColliderMesh.position,
        );
        if (this.raycaster.ray.intersectPlane(this.sphereDragPlane, this._v2)) {
          this.sphereDragOffset.copy(this.sphereColliderMesh.position).sub(this._v2);
        } else {
          this.sphereDragOffset.set(0, 0, 0);
        }
        if (this.sphereWireMat) {
          this.sphereWireMat.color.set('#7ce8ff');
          this.sphereWireMat.opacity = 0.85;
        }
        this.canvas.setPointerCapture?.(e.pointerId);
        if (!this.hasInteracted) {
          this.hasInteracted = true;
          this.callbacks.onFirstInteract?.();
        }
      }
    }
  };

  private handlePointerMove = (e: PointerEvent): void => {
    if (!this.camera || !this.updatePointerNdc(e)) return;

    // 1. Live dragging of the analytic sphere collider directly into JELLY!
    if (this.isDraggingSphere && this.sphereColliderMesh && this.sphereColliderWire) {
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      if (this.raycaster.ray.intersectPlane(this.sphereDragPlane, this._v2)) {
        this._v2.add(this.sphereDragOffset);
        const minY = this.sandboxColliders.floorY + this.sandboxColliders.sphereRadius;
        const maxY = this.sandboxColliders.floorY + 95;
        const clampedX = Math.max(-60, Math.min(60, this._v2.x));
        const clampedY = Math.max(minY, Math.min(maxY, this._v2.y));
        const clampedZ = Math.max(-55, Math.min(55, this._v2.z));

        this.sandboxColliders.sphereCenter = [clampedX, clampedY, clampedZ];
        this.sphereColliderMesh.position.set(clampedX, clampedY, clampedZ);
        this.sphereColliderWire.position.set(clampedX, clampedY, clampedZ);
        this.solver?.updateColliders(this.sandboxColliders);
      }
      return;
    }

    // 2. Hover highlight on the draggable sphere collider in Sandbox Mode
    if (this.sandboxControls.sandboxMode && !this.isPointerDragging && this.sphereColliderMesh) {
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      const hitSphere = this.raycaster.intersectObject(this.sphereColliderMesh, false).length > 0;
      if (hitSphere !== this.isHoveringSphere) {
        this.isHoveringSphere = hitSphere;
        if (this.sphereWireMat) {
          this.sphereWireMat.color.set(hitSphere ? '#7ce8ff' : '#b4cce0');
          this.sphereWireMat.opacity = hitSphere ? 0.72 : 0.48;
        }
      }
    }

    if (this.isPointerDragging || !this.solver) {
      this.hasLastCursor = false;
      return;
    }

    // 3. Hydrodynamic water sweep wake
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    this.camera.getWorldDirection(this._v1).negate();
    this.interactionPlane.setFromNormalAndCoplanarPoint(this._v1, this.creatureCenter);
    if (this.raycaster.ray.intersectPlane(this.interactionPlane, this._v2)) {
      if (this.hasLastCursor) {
        this._v3.copy(this._v2).sub(this.lastCursorWorld);
        const speed = this._v3.length();
        if (speed > 8) this._v3.multiplyScalar(8 / speed);
        this.solver.applyCursorWake(this._v2, this._v3, true);
        this.cursorDecay = 1.0;
      }
      this.lastCursorWorld.copy(this._v2);
      this.hasLastCursor = true;
    }
  };

  private handlePointerUp = (e: PointerEvent): void => {
    const wasDraggingSphere = this.isDraggingSphere;
    this.isPointerDragging = false;
    this.isDraggingSphere = false;
    if (wasDraggingSphere) {
      this.controls.enabled = true;
      if (this.sphereWireMat) {
        this.sphereWireMat.color.set(this.isHoveringSphere ? '#7ce8ff' : '#b4cce0');
        this.sphereWireMat.opacity = this.isHoveringSphere ? 0.72 : 0.48;
      }
      try {
        this.canvas.releasePointerCapture?.(e.pointerId);
      } catch {
        // Ignore if not captured
      }
      return;
    }

    const moveDist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
    const bellMesh = this.solver?.bellMesh;
    if (moveDist < 6 && bellMesh && this.camera && this.updatePointerNdc(e)) {
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      const hits = this.raycaster.intersectObject(bellMesh, false);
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
    if (this.isDraggingSphere) {
      this.isDraggingSphere = false;
      this.controls.enabled = true;
    }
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

  private emitMetricsNow(): void {
    if (!this.solver || !this.callbacks.onMetrics) return;
    const base = this.solver.getMetrics();
    this.callbacks.onMetrics({
      ...base,
      fps: Math.round(this.currentFps),
      advanceMs: Number(this.smoothAdvanceMs.toFixed(2)),
    });
  }

  private start(): void {
    if (this.isRunning || this.isDisposed) return;
    this.isRunning = true;
    this.lastTimeMs = performance.now();
    this.tick();
  }

  private scheduleNextFrame(): void {
    if (!this.isRunning || this.isDisposed) return;
    if (this.isSoftwareGl) {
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

    // Live smoothed FPS counter
    this.fpsAccum += dtMs;
    this.fpsFrames++;
    if (this.fpsAccum >= 250) {
      this.currentFps = (this.fpsFrames * 1000) / this.fpsAccum;
      this.fpsAccum = 0;
      this.fpsFrames = 0;
    }

    // Decay cursor hydrodynamic impulse smoothly
    if (this.solver) {
      if (this.cursorDecay > 0.01) {
        this.cursorDecay *= Math.exp(-dtSec * 4.5);
      } else {
        this.solver.applyCursorWake(this._v1, this._v2, false);
      }
    }

    // Advance interactive bioluminescent touch wave
    if (this.touchStrength > 0.005) {
      this.touchAge += dtSec;
      this.touchStrength *= Math.exp(-dtSec * 0.55);
      this.uniforms.uTouchAge.value = this.touchAge;
      this.uniforms.uTouchStrength.value = this.touchStrength;
    }

    // Step active solver (Particulate CPU or NeDO WebGPU)
    if (this.solver) {
      const hydro = this.currentRecipe.hydrodynamics;
      if (hydro.playing) {
        this.simTime += dtSec * (0.45 + hydro.pulseTempo * 1.15);
      }
      const res = this.solver.step(
        dtSec,
        this.simTime,
        this.currentRecipe,
        this.sandboxControls,
        this.sandboxColliders,
      );
      this.uniforms.uStepProgress.value = res.stepProgress;
      this.uniforms.uTime.value = this.simTime;
      this.uniforms.uContractWave.value = res.contractPulse;
      this.uniforms.uSwimDistance.value = res.swimDistance;
      this.uniforms.uLocalPosScale.value = res.localPosScale;
      this.uniforms.uBellCenterY.value = res.bellCenterY;
      this.lastSurgeY = res.surgeY;
      this.smoothAdvanceMs =
        this.smoothAdvanceMs === 0 ? res.advanceMs : this.smoothAdvanceMs * 0.85 + res.advanceMs * 0.15;

      if (now - this.lastMetricsEmitMs > 240) {
        this.lastMetricsEmitMs = now;
        this.emitMetricsNow();
      }
    }

    // Relaxed camera tracking
    const trackSurge = this.sandboxControls.sandboxMode ? 0 : this.lastSurgeY * 0.12;
    this._v1.set(this.creatureCenter.x, this.creatureCenter.y + trackSurge, this.creatureCenter.z);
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
    const bellMesh = this.solver?.bellMesh ?? null;
    const xrayLines = this.solver?.xrayLines ?? null;
    if (this.refractionTarget && bellMesh && this.currentRecipe.optics.refractionStrength > 0.02) {
      const prevVis = bellMesh.visible;
      const prevXray = xrayLines?.visible ?? false;
      bellMesh.visible = false;
      if (xrayLines) xrayLines.visible = false;

      this.renderer.setRenderTarget(this.refractionTarget);
      this.renderer.render(this.scene, this.camera);
      this.renderer.setRenderTarget(null);

      bellMesh.visible = prevVis;
      if (xrayLines) xrayLines.visible = prevXray;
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

    if (this.solver) {
      this.creatureGroup.remove(this.solver.rootGroup);
      this.solver.dispose();
      this.solver = null;
    }

    const disposeObj = (m: THREE.Mesh | THREE.LineSegments | null) => {
      if (!m) return;
      m.geometry.dispose();
      if (Array.isArray(m.material)) m.material.forEach((mat) => mat.dispose());
      else m.material.dispose();
    };
    disposeObj(this.floorMesh);
    disposeObj(this.ledgeMesh);
    disposeObj(this.ledgeWire);
    disposeObj(this.sphereColliderMesh);
    disposeObj(this.sphereColliderWire);
    if (this.floorGrid) {
      this.floorGrid.geometry.dispose();
      (this.floorGrid.material as THREE.Material).dispose();
    }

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
