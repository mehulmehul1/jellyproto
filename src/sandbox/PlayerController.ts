import * as THREE from 'three/webgpu';
import type RAPIER from '@dimforge/rapier3d-compat';
import type { GrindRailSpec } from './PlaygroundBuilder';

export type LocomotionMode = 'foot' | 'skateboard';
export type CameraViewMode = 'thirdPerson' | 'firstPerson';

export interface JellyPhysicsModifiers {
  parachuteActive: boolean;
  armorActive: boolean;
}

export interface PlayerTelemetry {
  mode: LocomotionMode;
  cameraView: CameraViewMode;
  position: THREE.Vector3; // feet world position
  eyePosition: THREE.Vector3;
  velocity: THREE.Vector3;
  forward: THREE.Vector3;
  right: THREE.Vector3;
  speedMs: number;
  speedKmh: number;
  grounded: boolean;
  heightAboveGround: number;
  slopeDegrees: number;
  onSlope: boolean;
  crouching: boolean;
  sprinting: boolean;
  pointerLocked: boolean;

  // Skate 3 tactile telemetry
  ollieCharge: number; // 0..1 while holding Space on board
  pumping: boolean;
  powersliding: boolean;
  grinding: boolean;
  grindRailLabel: string;
  grindBalance: number; // -1..1 while grinding
  wheelContactCount: number; // 0..4 from 4-wheel raycast suspension
  bailing: boolean;
  bailTimer: number;
  lastLandingGForce: number;
  lastLandingAbsorbed: boolean;
  landingAbsorbTimer: number;
  yaw: number;
  pitch: number;
}

const CAPSULE_HALF_HEIGHT = 0.5;
const CAPSULE_RADIUS = 0.34;
const CAPSULE_CENTER_OFFSET = CAPSULE_HALF_HEIGHT + CAPSULE_RADIUS; // 0.84m

// 4-wheel raycast truck corner offsets (local board frame: +X right, -Z nose forward)
const WHEEL_CORNERS: ReadonlyArray<[number, number]> = [
  [-0.13, -0.3], // FL
  [0.13, -0.3],  // FR
  [-0.13, 0.3],  // RL
  [0.13, 0.3],   // RR
];

/**
 * Third-Person (default) + First-Person (`V`) Character & Skate 3 Physics Controller:
 * 1. 4-Wheel Independent Raycast Suspension (FL, FR, RL, RR) with spring-damper board pitch/roll
 * 2. Rhythmic Kick-Push (`W` tap cadence) + Downhill Ramp Pumping (`C`/`Shift`)
 * 3. Truck Lean-to-Carve (speed-sensitive arc) + High-Friction Powerslide (`S + A/D`)
 * 4. Crouch-Charge Ollie Pop (hold `Space` to load, release `Space` to snap with slope momentum)
 * 5. Automatic Rail / Curb Grind Snapping + `A/D` balance lean + clean pop-off
 * 6. Bail / Impact G-Force Threshold -> Direct Hook for JELLY Viscoelastic Armor (`firmGel`)
 */
export class PlayerController {
  public readonly camera: THREE.PerspectiveCamera;
  public readonly state: PlayerTelemetry;

  private rapier: typeof RAPIER;
  private world: RAPIER.World;
  private controller: RAPIER.KinematicCharacterController;
  private body: RAPIER.RigidBody;
  private collider: RAPIER.Collider;
  private canvas: HTMLCanvasElement;
  private scene: THREE.Scene;
  private grindRails: GrindRailSpec[];

  private keys = new Set<string>();
  private yaw = 0;
  private pitch = -0.14;
  private mode: LocomotionMode = 'skateboard'; // Start ready to roll or toggle Foot via Tab!
  private cameraView: CameraViewMode = 'thirdPerson';
  private pointerLocked = false;

  // Core kinematics
  private feetPos = new THREE.Vector3(0, 0.05, 16);
  private vel = new THREE.Vector3();
  private grounded = true;
  private wasGrounded = true;
  private heightAboveGround = 0;
  private groundNormal = new THREE.Vector3(0, 1, 0);
  private slopeDegrees = 0;

  // 1. 4-Wheel Independent Raycast Suspension state
  private wheelCompression = new Float32Array(4);
  private wheelCompressionVel = new Float32Array(4);
  private wheelContactHeights = new Float32Array(4);
  private wheelContactCount = 4;
  private suspPitch = 0;
  private suspRoll = 0;
  private suspBounceY = 0;

  // 2. Rhythmic Kick-Push & Pump state
  private kickCooldown = 0;
  private holdPushTimer = 0;
  private kickAnimTimer = 0;
  private headCadenceBob = 0;
  private pumping = false;

  // 3. Truck Lean-to-Carve & Powerslide state
  private truckLean = 0;
  private powersliding = false;
  private powerslideSign = 0;
  private powerslideAngle = 0;
  private airYawDrift = 0; // tracks crookedness if player spins/twists mid-air

  // 4. Crouch-Charge Ollie Pop state
  private spaceWasHeld = false;
  private ollieCharging = false;
  private ollieCharge = 0;
  private olliePopAnim = 0;
  private ollieBoardPitch = 0;

  // 5. Rail / Curb Grind state
  private grinding = false;
  private activeRail: GrindRailSpec | null = null;
  private grindT = 0;
  private grindDirSign = 1; // +1 toward end, -1 toward start
  private grindSpeed = 0;
  private grindBalance = 0;
  private grindBalanceVel = 0;
  private grindRegrabCooldown = 0;
  private grindBoardYawOffset = 0;

  // 6. Bail / Impact Threshold -> JELLY Armor hook
  private bailTimer = 0;
  private landingDip = 0;
  private landingDipVel = 0;
  private cameraShake = 0;
  private lastLandingGForce = 0;
  private lastLandingAbsorbed = false;
  private landingAbsorbTimer = 0;

  // Smooth third-person / first-person camera state
  private smoothCamPos = new THREE.Vector3(0.4, 2.2, 19.4);
  private smoothLookAt = new THREE.Vector3(0.3, 1.4, 15.0);
  private currentEyeHeight = 1.68;
  private currentFov = 72;
  private cameraRoll = 0;
  private wheelSpin = 0;
  private walkStridePhase = 0;

  // Articulated 3D Mehul Character + Skateboard + Armor Knee/Board Cushions + Grind/Slide Sparks
  private actorRoot = new THREE.Group();
  private charPivot = new THREE.Group();
  private torsoGroup = new THREE.Group();
  private headGroup = new THREE.Group();
  private leftLegPivot = new THREE.Group();
  private rightLegPivot = new THREE.Group();
  private leftKneePivot = new THREE.Group();
  private rightKneePivot = new THREE.Group();
  private leftArmPivot = new THREE.Group();
  private rightArmPivot = new THREE.Group();
  private kneeArmorPods: THREE.Mesh[] = [];

  private boardGroup = new THREE.Group();
  private boardVisualPivot = new THREE.Group();
  private boardWheels: THREE.Mesh[] = [];
  private boardArmorCushions: THREE.Mesh[] = [];
  private armorCushionMat: THREE.MeshPhysicalMaterial;
  private sparkGroup = new THREE.Group();
  private sparkMeshes: THREE.Mesh[] = [];
  private sparkMat: THREE.MeshBasicMaterial;
  private ownedGeos: THREE.BufferGeometry[] = [];
  private ownedMats: THREE.Material[] = [];

  // Reusable scratch vectors (zero per-frame GC)
  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _wish = new THREE.Vector3();
  private readonly _slopeDown = new THREE.Vector3();
  private readonly _railVec = new THREE.Vector3();
  private readonly _railDir = new THREE.Vector3();
  private readonly _tmpA = new THREE.Vector3();
  private readonly _tmpB = new THREE.Vector3();
  private readonly _desiredCamPos = new THREE.Vector3();
  private readonly _desiredLook = new THREE.Vector3();
  private readonly _euler = new THREE.Euler(0, 0, 0, 'YXZ');

  private onModeToggle?: (mode: LocomotionMode) => void;
  private onPointerLockChangeCb?: (locked: boolean) => void;
  private onActionKey?: (key: string) => void;

  constructor(
    rapier: typeof RAPIER,
    world: RAPIER.World,
    camera: THREE.PerspectiveCamera,
    canvas: HTMLCanvasElement,
    scene: THREE.Scene,
    spawnPos: THREE.Vector3,
    spawnYaw: number,
    grindRails: GrindRailSpec[],
    callbacks: {
      onModeToggle?: (mode: LocomotionMode) => void;
      onPointerLockChange?: (locked: boolean) => void;
      onActionKey?: (key: string) => void;
    } = {},
  ) {
    this.rapier = rapier;
    this.world = world;
    this.camera = camera;
    this.canvas = canvas;
    this.scene = scene;
    this.grindRails = grindRails;
    this.onModeToggle = callbacks.onModeToggle;
    this.onPointerLockChangeCb = callbacks.onPointerLockChange;
    this.onActionKey = callbacks.onActionKey;

    this.feetPos.copy(spawnPos);
    this.yaw = spawnYaw;

    // Rapier kinematic capsule collider
    const bodyDesc = rapier.RigidBodyDesc.kinematicPositionBased().setTranslation(
      spawnPos.x,
      spawnPos.y + CAPSULE_CENTER_OFFSET,
      spawnPos.z,
    );
    this.body = world.createRigidBody(bodyDesc);
    const colDesc = rapier.ColliderDesc.capsule(CAPSULE_HALF_HEIGHT, CAPSULE_RADIUS);
    this.collider = world.createCollider(colDesc, this.body);

    this.controller = world.createCharacterController(0.025);
    this.controller.setUp({ x: 0, y: 1, z: 0 });
    this.controller.setSlideEnabled(true);
    this.controller.setMaxSlopeClimbAngle((54 * Math.PI) / 180);
    this.controller.setMinSlopeSlideAngle((60 * Math.PI) / 180);
    this.controller.enableAutostep(0.44, 0.24, false);
    this.controller.enableSnapToGround(0.38);

    this.armorCushionMat = new THREE.MeshPhysicalMaterial({
      color: '#6af2ff',
      emissive: '#22caff',
      emissiveIntensity: 1.5,
      transparent: true,
      opacity: 0.0,
      roughness: 0.12,
      clearcoat: 1.0,
      depthWrite: false,
    });
    this.sparkMat = new THREE.MeshBasicMaterial({
      color: '#ffd17a',
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.ownedMats.push(this.armorCushionMat, this.sparkMat);

    this.buildCharacterMesh();
    this.buildSkateboardMesh();
    this.buildGrindSparks();

    this.actorRoot.add(this.charPivot);
    this.scene.add(this.actorRoot);
    this.scene.add(this.boardGroup);
    this.scene.add(this.sparkGroup);

    this.state = {
      mode: this.mode,
      cameraView: this.cameraView,
      position: this.feetPos.clone(),
      eyePosition: this.feetPos.clone().add(new THREE.Vector3(0, 1.68, 0)),
      velocity: this.vel.clone(),
      forward: new THREE.Vector3(0, 0, -1),
      right: new THREE.Vector3(1, 0, 0),
      speedMs: 0,
      speedKmh: 0,
      grounded: true,
      heightAboveGround: 0,
      slopeDegrees: 0,
      onSlope: false,
      crouching: false,
      sprinting: false,
      pointerLocked: false,
      ollieCharge: 0,
      pumping: false,
      powersliding: false,
      grinding: false,
      grindRailLabel: '',
      grindBalance: 0,
      wheelContactCount: 4,
      bailing: false,
      bailTimer: 0,
      lastLandingGForce: 0,
      lastLandingAbsorbed: false,
      landingAbsorbTimer: 0,
      yaw: this.yaw,
      pitch: this.pitch,
    };

    this.smoothCamPos.set(spawnPos.x + 0.4, spawnPos.y + 2.1, spawnPos.z + 3.6);
    this.smoothLookAt.set(spawnPos.x + 0.3, spawnPos.y + 1.35, spawnPos.z - 0.5);

    this.attachEvents();
    this.syncCameraAndVisuals(0.016, false, false);
  }

  private trackG<T extends THREE.BufferGeometry>(g: T): T {
    this.ownedGeos.push(g);
    return g;
  }

  /**
   * Articulated 12-part procedural street-skater character (Mehul) with moody architectural silhouette,
   * limb pivots for kick-push / pump / carve / grind / parachute-hang / bail, and JELLY Armor knee wraps!
   */
  private buildCharacterMesh(): void {
    const jacketMat = new THREE.MeshStandardMaterial({ color: '#1c2430', roughness: 0.72, metalness: 0.08 });
    const collarMat = new THREE.MeshStandardMaterial({ color: '#2b3647', roughness: 0.65, metalness: 0.12 });
    const pantsMat = new THREE.MeshStandardMaterial({ color: '#141921', roughness: 0.84, metalness: 0.04 });
    const shoeMat = new THREE.MeshStandardMaterial({ color: '#dce4ee', roughness: 0.55, metalness: 0.05 });
    const skinMat = new THREE.MeshStandardMaterial({ color: '#a87b5c', roughness: 0.62, metalness: 0.02 });
    const hairMat = new THREE.MeshStandardMaterial({ color: '#111419', roughness: 0.88, metalness: 0.04 });
    const packMat = new THREE.MeshStandardMaterial({ color: '#2e3846', roughness: 0.52, metalness: 0.22 });
    const accentTrimMat = new THREE.MeshStandardMaterial({
      color: '#63dcff',
      emissive: '#1ca6d6',
      emissiveIntensity: 0.75,
      roughness: 0.3,
    });
    this.ownedMats.push(jacketMat, collarMat, pantsMat, shoeMat, skinMat, hairMat, packMat, accentTrimMat);

    // Torso pivot positioned at hips (y = 0.88m)
    this.torsoGroup.position.set(0, 0.88, 0);
    this.charPivot.add(this.torsoGroup);

    // Parka torso + collar + compact tech sling pack on back
    const torsoMesh = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.4, 0.56, 0.24)), jacketMat);
    torsoMesh.position.set(0, 0.28, 0);
    torsoMesh.castShadow = true;
    this.torsoGroup.add(torsoMesh);

    const collar = new THREE.Mesh(this.trackG(new THREE.CylinderGeometry(0.11, 0.14, 0.1, 10)), collarMat);
    collar.position.set(0, 0.58, 0);
    this.torsoGroup.add(collar);

    const slingPack = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.28, 0.38, 0.12)), packMat);
    slingPack.position.set(0, 0.3, 0.16);
    slingPack.castShadow = true;
    this.torsoGroup.add(slingPack);

    const packTrim = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.22, 0.03, 0.02)), accentTrimMat);
    packTrim.position.set(0, 0.42, 0.225);
    this.torsoGroup.add(packTrim);

    // Head + hair cap
    this.headGroup.position.set(0, 0.68, 0);
    this.torsoGroup.add(this.headGroup);
    const headMesh = new THREE.Mesh(this.trackG(new THREE.SphereGeometry(0.115, 16, 12)), skinMat);
    headMesh.castShadow = true;
    this.headGroup.add(headMesh);
    const hairMesh = new THREE.Mesh(
      this.trackG(new THREE.SphereGeometry(0.122, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.58)),
      hairMat,
    );
    hairMesh.position.set(0, 0.015, 0.015);
    hairMesh.rotation.x = 0.22;
    this.headGroup.add(hairMesh);

    // Articulated Arms
    const armGeo = this.trackG(new THREE.CapsuleGeometry(0.052, 0.44, 6, 10));
    const handGeo = this.trackG(new THREE.SphereGeometry(0.048, 10, 8));

    this.leftArmPivot.position.set(-0.26, 0.5, 0);
    const lArm = new THREE.Mesh(armGeo, jacketMat);
    lArm.position.set(0, -0.24, 0);
    lArm.castShadow = true;
    const lHand = new THREE.Mesh(handGeo, skinMat);
    lHand.position.set(0, -0.5, 0);
    this.leftArmPivot.add(lArm, lHand);
    this.torsoGroup.add(this.leftArmPivot);

    this.rightArmPivot.position.set(0.26, 0.5, 0);
    const rArm = new THREE.Mesh(armGeo, jacketMat);
    rArm.position.set(0, -0.24, 0);
    rArm.castShadow = true;
    const rHand = new THREE.Mesh(handGeo, skinMat);
    rHand.position.set(0, -0.5, 0);
    this.rightArmPivot.add(rArm, rHand);
    this.torsoGroup.add(this.rightArmPivot);

    // Articulated Legs + Knees + Sneakers + JELLY Viscoelastic Knee Armor Cushions!
    const thighGeo = this.trackG(new THREE.CapsuleGeometry(0.072, 0.34, 6, 10));
    const shinGeo = this.trackG(new THREE.CapsuleGeometry(0.06, 0.34, 6, 10));
    const shoeGeo = this.trackG(new THREE.BoxGeometry(0.12, 0.09, 0.26));
    const kneeArmorGeo = this.trackG(new THREE.SphereGeometry(0.115, 14, 10));

    const buildLeg = (hipPivot: THREE.Group, kneePivot: THREE.Group, xOff: number) => {
      hipPivot.position.set(xOff, 0.88, 0);
      this.charPivot.add(hipPivot);

      const thigh = new THREE.Mesh(thighGeo, pantsMat);
      thigh.position.set(0, -0.21, 0);
      thigh.castShadow = true;
      hipPivot.add(thigh);

      kneePivot.position.set(0, -0.43, 0);
      hipPivot.add(kneePivot);

      const shin = new THREE.Mesh(shinGeo, pantsMat);
      shin.position.set(0, -0.21, 0);
      shin.castShadow = true;
      kneePivot.add(shin);

      const shoe = new THREE.Mesh(shoeGeo, shoeMat);
      shoe.position.set(0, -0.41, -0.04);
      shoe.castShadow = true;
      kneePivot.add(shoe);

      // Glowing JELLY Viscoelastic Knee Wrap pod (visible when Skate Armor wraps knees!)
      const kneeArmor = new THREE.Mesh(kneeArmorGeo, this.armorCushionMat);
      kneeArmor.position.set(0, -0.04, -0.02);
      kneeArmor.scale.set(1.05, 1.45, 1.1);
      kneeArmor.renderOrder = 24;
      kneeArmor.visible = false;
      kneePivot.add(kneeArmor);
      this.kneeArmorPods.push(kneeArmor);
    };

    buildLeg(this.leftLegPivot, this.leftKneePivot, -0.115);
    buildLeg(this.rightLegPivot, this.rightKneePivot, 0.115);
  }

  /**
   * Multi-part 3D Skateboard with concave maple ply, griptape, directional stripe, kicktails,
   * metallic trucks, 4 spinning urethane wheels, and JELLY Armor deck cushions.
   */
  private buildSkateboardMesh(): void {
    const deckMat = new THREE.MeshStandardMaterial({ color: '#181c24', roughness: 0.88, metalness: 0.05 });
    const plyMat = new THREE.MeshStandardMaterial({ color: '#a8744b', roughness: 0.54, metalness: 0.08 });
    const truckMat = new THREE.MeshStandardMaterial({ color: '#b8c2d0', roughness: 0.24, metalness: 0.9 });
    const wheelMat = new THREE.MeshStandardMaterial({ color: '#e8a44c', roughness: 0.36, metalness: 0.06 });
    const stripeMat = new THREE.MeshStandardMaterial({
      color: '#4cd8ff',
      emissive: '#1fa2d4',
      emissiveIntensity: 0.85,
      roughness: 0.3,
    });
    this.ownedMats.push(deckMat, plyMat, truckMat, wheelMat, stripeMat);

    const deckWood = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.24, 0.022, 0.72)), plyMat);
    deckWood.position.set(0, 0.082, 0);
    deckWood.castShadow = true;
    this.boardVisualPivot.add(deckWood);

    const gripTop = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.232, 0.008, 0.7)), deckMat);
    gripTop.position.set(0, 0.095, 0);
    this.boardVisualPivot.add(gripTop);

    const noseStripe = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.18, 0.006, 0.04)), stripeMat);
    noseStripe.position.set(0, 0.101, -0.26);
    this.boardVisualPivot.add(noseStripe);

    const nose = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.22, 0.02, 0.16)), deckMat);
    nose.position.set(0, 0.102, -0.41);
    nose.rotation.x = 0.24;
    this.boardVisualPivot.add(nose);

    const tail = new THREE.Mesh(this.trackG(new THREE.BoxGeometry(0.22, 0.02, 0.16)), deckMat);
    tail.position.set(0, 0.102, 0.41);
    tail.rotation.x = -0.24;
    this.boardVisualPivot.add(tail);

    const wheelGeo = this.trackG(new THREE.CylinderGeometry(0.036, 0.036, 0.04, 12));
    wheelGeo.rotateZ(Math.PI / 2);
    const axleGeo = this.trackG(new THREE.CylinderGeometry(0.012, 0.012, 0.25, 8));
    axleGeo.rotateZ(Math.PI / 2);

    for (const tz of [-0.25, 0.25]) {
      const axle = new THREE.Mesh(axleGeo, truckMat);
      axle.position.set(0, 0.044, tz);
      this.boardVisualPivot.add(axle);

      for (const tx of [-0.12, 0.12]) {
        const w = new THREE.Mesh(wheelGeo, wheelMat);
        w.position.set(tx, 0.038, tz);
        this.boardVisualPivot.add(w);
        this.boardWheels.push(w);
      }
    }

    // 4 Glowing Translucent Downhill Skate Armor Cushion Pods wrapping the trucks & deck
    const cushionGeo = this.trackG(new THREE.SphereGeometry(0.11, 14, 10));
    const cushionOffsets: Array<[number, number, number, [number, number, number]]> = [
      [-0.2, 0.11, -0.28, [0.95, 0.65, 1.35]],
      [0.2, 0.11, -0.28, [0.95, 0.65, 1.35]],
      [-0.2, 0.11, 0.28, [0.95, 0.65, 1.35]],
      [0.2, 0.11, 0.28, [0.95, 0.65, 1.35]],
    ];
    for (const [cx, cy, cz, sc] of cushionOffsets) {
      const pod = new THREE.Mesh(cushionGeo, this.armorCushionMat);
      pod.position.set(cx, cy, cz);
      pod.scale.set(sc[0], sc[1], sc[2]);
      pod.renderOrder = 22;
      pod.visible = false;
      this.boardVisualPivot.add(pod);
      this.boardArmorCushions.push(pod);
    }

    this.boardGroup.add(this.boardVisualPivot);
    this.boardGroup.visible = this.mode === 'skateboard';
  }

  private buildGrindSparks(): void {
    const sparkGeo = this.trackG(new THREE.BoxGeometry(0.018, 0.018, 0.28));
    for (let i = 0; i < 8; i++) {
      const m = new THREE.Mesh(sparkGeo, this.sparkMat);
      m.visible = false;
      this.sparkGroup.add(m);
      this.sparkMeshes.push(m);
    }
  }

  public requestPointerLock(): void {
    try {
      this.canvas.requestPointerLock();
    } catch {
      // Ignore browser pointer-lock rejections
    }
  }

  public setMode(mode: LocomotionMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    this.grinding = false;
    this.activeRail = null;
    this.ollieCharging = false;
    this.ollieCharge = 0;
    this.powersliding = false;
    this.boardGroup.visible = mode === 'skateboard';
    if (mode === 'skateboard') {
      const horizSpeed = Math.hypot(this.vel.x, this.vel.z);
      if (horizSpeed < 2.2) {
        this._fwd.set(-Math.sin(this.yaw), 0, -Math.cos(this.yaw));
        this.vel.x = this._fwd.x * 2.6;
        this.vel.z = this._fwd.z * 2.6;
      }
    }
    this.onModeToggle?.(mode);
  }

  public toggleCameraView(): void {
    this.cameraView = this.cameraView === 'thirdPerson' ? 'firstPerson' : 'thirdPerson';
    this.state.cameraView = this.cameraView;
    this.charPivot.visible = this.cameraView === 'thirdPerson';
  }

  public getCameraView(): CameraViewMode {
    return this.cameraView;
  }

  public teleport(pos: THREE.Vector3, yaw: number): void {
    this.feetPos.copy(pos);
    this.yaw = yaw;
    this.pitch = this.cameraView === 'thirdPerson' ? -0.18 : -0.1;
    this.vel.set(0, 0, 0);
    this.grinding = false;
    this.activeRail = null;
    this.ollieCharging = false;
    this.ollieCharge = 0;
    this.powersliding = false;
    this.bailTimer = 0;
    this.landingDip = 0;
    this.landingDipVel = 0;
    this.body.setNextKinematicTranslation({
      x: pos.x,
      y: pos.y + CAPSULE_CENTER_OFFSET,
      z: pos.z,
    });
    this.world.step();
    this._fwd.set(-Math.sin(yaw), 0, -Math.cos(yaw));
    this.smoothCamPos.set(
      pos.x - this._fwd.x * 3.4,
      pos.y + 2.1,
      pos.z - this._fwd.z * 3.4,
    );
  }

  /** Trigger a Skate 3 rhythmic foot-push impulse */
  private triggerKickPush(): void {
    if (this.mode !== 'skateboard' || !this.grounded || this.grinding || this.bailTimer > 0) return;
    if (this.kickCooldown > 0) return;

    this._fwd.set(-Math.sin(this.yaw), 0, -Math.cos(this.yaw)).normalize();
    const curFwd = this.vel.x * this._fwd.x + this.vel.z * this._fwd.z;
    const maxPushSpeed = 13.2;
    if (curFwd < maxPushSpeed) {
      const gain = THREE.MathUtils.clamp((maxPushSpeed - curFwd) * 0.42, 1.35, 3.6);
      this.vel.x += this._fwd.x * gain;
      this.vel.z += this._fwd.z * gain;
    }
    this.kickCooldown = 0.36;
    this.kickAnimTimer = 0.38;
    this.headCadenceBob = 1.0;
  }

  private onKeyDown = (e: KeyboardEvent) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    const code = e.code;
    if (code === 'Tab') {
      e.preventDefault();
      this.setMode(this.mode === 'foot' ? 'skateboard' : 'foot');
      return;
    }
    if (code === 'Space') {
      e.preventDefault();
    }

    if (!e.repeat) {
      if (code === 'KeyW' || code === 'ArrowUp') {
        // Ingredient 2: Tapping W delivers a crisp rhythmic foot-push impulse!
        this.triggerKickPush();
        this.holdPushTimer = 0.85;
      } else if (code === 'KeyV') {
        this.toggleCameraView();
        this.onActionKey?.(code);
      } else if (
        code === 'Digit1' ||
        code === 'Digit2' ||
        code === 'KeyE' ||
        code === 'KeyQ' ||
        code === 'KeyR' ||
        code === 'KeyT'
      ) {
        this.onActionKey?.(code);
      }
    }
    this.keys.add(code);
  };

  private onKeyUp = (e: KeyboardEvent) => {
    this.keys.delete(e.code);
  };

  private onMouseMove = (e: MouseEvent) => {
    if (!this.pointerLocked) return;
    const sens = 0.0021;
    this.yaw -= e.movementX * sens;
    const minPitch = this.cameraView === 'thirdPerson' ? -0.95 : -1.45;
    const maxPitch = this.cameraView === 'thirdPerson' ? 0.55 : 1.45;
    this.pitch = Math.max(minPitch, Math.min(maxPitch, this.pitch - e.movementY * sens));
  };

  private onPointerLockChange = () => {
    this.pointerLocked = document.pointerLockElement === this.canvas;
    if (!this.pointerLocked) {
      this.keys.clear();
    }
    this.onPointerLockChangeCb?.(this.pointerLocked);
  };

  private onWindowBlur = () => {
    this.keys.clear();
  };

  private attachEvents(): void {
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('mousemove', this.onMouseMove);
    window.addEventListener('blur', this.onWindowBlur);
    document.addEventListener('pointerlockchange', this.onPointerLockChange);
  }

  /**
   * Ingredient 1: 4-Wheel Independent Raycast Suspension (FL, FR, RL, RR)
   * Casts 4 Rapier rays at the actual truck wheel corners with spring-damper compression,
   * deriving natural board pitch, roll, suspension bounce, and smooth transition normal.
   */
  private updateFourWheelSuspension(dt: number): void {
    const restLen = 0.28;
    const probeOriginH = 0.52;
    const maxRay = probeOriginH + restLen + 0.35;
    const kSpring = 64;
    const cDamp = 11.0;

    let contacts = 0;
    let avgNx = 0;
    let avgNy = 0;
    let avgNz = 0;
    let avgComp = 0;

    for (let i = 0; i < 4; i++) {
      const [lx, lz] = WHEEL_CORNERS[i];
      const wx = this.feetPos.x + this._right.x * lx - this._fwd.x * lz;
      const wz = this.feetPos.z + this._right.z * lx - this._fwd.z * lz;
      const wy = this.feetPos.y + probeOriginH;

      const hit = this.world.castRayAndGetNormal(
        new this.rapier.Ray({ x: wx, y: wy, z: wz }, { x: 0, y: -1, z: 0 }),
        maxRay,
        true,
        undefined,
        undefined,
        this.collider,
      );

      let targetComp = 0;
      if (hit && hit.timeOfImpact <= probeOriginH + restLen) {
        const hitY = wy - hit.timeOfImpact;
        this.wheelContactHeights[i] = hitY;
        const distFromFeet = hitY - this.feetPos.y;
        targetComp = THREE.MathUtils.clamp((distFromFeet + restLen * 0.5) / restLen, 0, 1);
        contacts++;
        let nx = hit.normal.x;
        let ny = hit.normal.y;
        let nz = hit.normal.z;
        if (ny < 0) {
          nx = -nx;
          ny = -ny;
          nz = -nz;
        }
        avgNx += nx;
        avgNy += ny;
        avgNz += nz;
      } else {
        this.wheelContactHeights[i] = this.feetPos.y - 0.14;
      }

      // Spring-damper per wheel
      const force = (targetComp - this.wheelCompression[i]) * kSpring - this.wheelCompressionVel[i] * cDamp;
      this.wheelCompressionVel[i] += force * dt;
      this.wheelCompression[i] = THREE.MathUtils.clamp(
        this.wheelCompression[i] + this.wheelCompressionVel[i] * dt,
        0,
        1.25,
      );
      avgComp += this.wheelCompression[i];
    }

    this.wheelContactCount = contacts;
    if (contacts > 0) {
      const inv = 1 / contacts;
      this.groundNormal.set(avgNx * inv, avgNy * inv, avgNz * inv).normalize();
      this.slopeDegrees = THREE.MathUtils.radToDeg(
        Math.acos(THREE.MathUtils.clamp(this.groundNormal.y, -1, 1)),
      );
      const frontY = (this.wheelContactHeights[0] + this.wheelContactHeights[1]) * 0.5;
      const rearY = (this.wheelContactHeights[2] + this.wheelContactHeights[3]) * 0.5;
      const leftY = (this.wheelContactHeights[0] + this.wheelContactHeights[2]) * 0.5;
      const rightY = (this.wheelContactHeights[1] + this.wheelContactHeights[3]) * 0.5;
      const targetPitch = THREE.MathUtils.clamp(Math.atan2(frontY - rearY, 0.6), -0.68, 0.68);
      const targetRoll = THREE.MathUtils.clamp(Math.atan2(rightY - leftY, 0.26), -0.45, 0.45);
      this.suspPitch = THREE.MathUtils.damp(this.suspPitch, targetPitch, 16, dt);
      this.suspRoll = THREE.MathUtils.damp(this.suspRoll, targetRoll, 16, dt);
      this.suspBounceY = THREE.MathUtils.damp(this.suspBounceY, (avgComp * 0.25 - 0.5) * 0.055, 14, dt);
    } else {
      this.suspPitch = THREE.MathUtils.damp(this.suspPitch, 0, 6, dt);
      this.suspRoll = THREE.MathUtils.damp(this.suspRoll, 0, 6, dt);
      this.suspBounceY = THREE.MathUtils.damp(this.suspBounceY, 0, 8, dt);
    }
  }

  /**
   * Ingredient 5: Automatic Rail / Curb Grind Detection & Lock-On
   */
  private trySnapToGrindRail(): boolean {
    if (this.mode !== 'skateboard' || this.grinding || this.grindRegrabCooldown > 0) return false;
    if (this.vel.y > 2.2) return false; // only snap near apex or descending onto rail

    const speed = Math.hypot(this.vel.x, this.vel.z);
    if (speed < 1.8) return false;

    for (let i = 0; i < this.grindRails.length; i++) {
      const rail = this.grindRails[i];
      this._railVec.subVectors(rail.end, rail.start);
      const railLenSq = this._railVec.lengthSq();
      if (railLenSq < 0.01) continue;
      const railLen = Math.sqrt(railLenSq);

      this._tmpA.subVectors(this.feetPos, rail.start);
      const t = THREE.MathUtils.clamp(this._tmpA.dot(this._railVec) / railLenSq, 0.02, 0.98);
      this._tmpB.copy(rail.start).addScaledVector(this._railVec, t);

      const horizDist = Math.hypot(this.feetPos.x - this._tmpB.x, this.feetPos.z - this._tmpB.z);
      const vertDist = this.feetPos.y - this._tmpB.y;

      if (horizDist < rail.radius + 0.52 && vertDist > -0.45 && vertDist < 0.58) {
        this._railDir.copy(this._railVec).divideScalar(railLen);
        const dotVel = this.vel.x * this._railDir.x + this.vel.z * this._railDir.z;
        const dotFwd = this._fwd.x * this._railDir.x + this._fwd.z * this._railDir.z;
        this.grindDirSign = (Math.abs(dotVel) > 0.3 ? dotVel : dotFwd) >= 0 ? 1 : -1;
        this.activeRail = rail;
        this.grinding = true;
        this.grindT = t;
        this.grindSpeed = Math.max(4.8, Math.hypot(this.vel.x, this.vel.y, this.vel.z) * 0.96);
        this.grindBalance = THREE.MathUtils.clamp((Math.random() - 0.5) * 0.16, -0.15, 0.15);
        this.grindBalanceVel = 0;
        // Pick 50-50 (0 rad) if aligned or stylish Boardslide (±1.15 rad) if approaching diagonally!
        const approachCos = Math.abs(dotFwd);
        this.grindBoardYawOffset = approachCos < 0.65 ? (dotFwd >= 0 ? 1.15 : -1.15) : 0;
        this.feetPos.copy(this._tmpB);
        this.vel.set(
          this._railDir.x * this.grindDirSign * this.grindSpeed,
          this._railDir.y * this.grindDirSign * this.grindSpeed,
          this._railDir.z * this.grindDirSign * this.grindSpeed,
        );
        this.ollieCharging = false;
        this.ollieCharge = 0;
        return true;
      }
    }
    return false;
  }

  public update(dtSec: number, jelly: JellyPhysicsModifiers): PlayerTelemetry {
    const dt = Math.min(0.05, Math.max(0.001, dtSec));

    if (this.kickCooldown > 0) this.kickCooldown = Math.max(0, this.kickCooldown - dt);
    if (this.kickAnimTimer > 0) this.kickAnimTimer = Math.max(0, this.kickAnimTimer - dt);
    if (this.grindRegrabCooldown > 0) this.grindRegrabCooldown = Math.max(0, this.grindRegrabCooldown - dt);
    if (this.bailTimer > 0) this.bailTimer = Math.max(0, this.bailTimer - dt);
    if (this.landingAbsorbTimer > 0) this.landingAbsorbTimer = Math.max(0, this.landingAbsorbTimer - dt);
    this.headCadenceBob = THREE.MathUtils.damp(this.headCadenceBob, 0, 10, dt);
    this.cameraShake = THREE.MathUtils.damp(this.cameraShake, 0, 9, dt);

    this._fwd.set(-Math.sin(this.yaw), 0, -Math.cos(this.yaw)).normalize();
    this._right.set(Math.cos(this.yaw), 0, -Math.sin(this.yaw)).normalize();

    // Inputs
    const wHeld = this.keys.has('KeyW') || this.keys.has('ArrowUp');
    const sHeld = this.keys.has('KeyS') || this.keys.has('ArrowDown');
    const forwardIn = (wHeld ? 1 : 0) - (sHeld ? 1 : 0);
    const strafeIn =
      (this.keys.has('KeyD') || this.keys.has('ArrowRight') ? 1 : 0) -
      (this.keys.has('KeyA') || this.keys.has('ArrowLeft') ? 1 : 0);
    const spaceHeld = this.keys.has('Space');
    const spaceJustPressed = spaceHeld && !this.spaceWasHeld;
    const spaceJustReleased = !spaceHeld && this.spaceWasHeld;
    this.spaceWasHeld = spaceHeld;

    const sprintHeld = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    const crouchHeld = this.keys.has('KeyC') || this.keys.has('ControlLeft');
    const pumpHeld = crouchHeld || sprintHeld;

    // ── 1. GROUND DISTANCE & 4-WHEEL RAYCAST SUSPENSION ──
    const centerRayHit = this.world.castRayAndGetNormal(
      new this.rapier.Ray({ x: this.feetPos.x, y: this.feetPos.y + 0.55, z: this.feetPos.z }, { x: 0, y: -1, z: 0 }),
      40.0,
      true,
      undefined,
      undefined,
      this.collider,
    );
    if (centerRayHit) {
      this.heightAboveGround = Math.max(0, centerRayHit.timeOfImpact - 0.55);
      if (this.mode === 'foot') {
        this.groundNormal.set(centerRayHit.normal.x, centerRayHit.normal.y, centerRayHit.normal.z).normalize();
        if (this.groundNormal.y < 0) this.groundNormal.negate();
        this.slopeDegrees = THREE.MathUtils.radToDeg(
          Math.acos(THREE.MathUtils.clamp(this.groundNormal.y, -1, 1)),
        );
      }
    } else {
      this.heightAboveGround = 40;
      this.groundNormal.set(0, 1, 0);
      this.slopeDegrees = 0;
    }

    if (this.mode === 'skateboard') {
      this.updateFourWheelSuspension(dt);
    }

    // ── 2. ACTIVE RAIL / CURB GRINDING STATE MACHINE (INGREDIENT 5) ──
    let targetRoll = 0;
    this.pumping = false;
    this.powersliding = false;

    if (this.grinding && this.activeRail) {
      this._railVec.subVectors(this.activeRail.end, this.activeRail.start);
      const railLen = Math.max(0.01, this._railVec.length());
      this._railDir.copy(this._railVec).divideScalar(railLen);

      // Gravity along tilted rails (downhill ramp coping & stair handrail accelerate naturally!)
      const railSlopeAccel = -this._railDir.y * this.grindDirSign * 14.5;
      this.grindSpeed = THREE.MathUtils.clamp(
        this.grindSpeed + (railSlopeAccel - 0.55) * dt,
        2.2,
        28.0,
      );

      // Subtle A/D balance meter (forgiving drift + counter-lean)
      const drift = (Math.sin(performance.now() * 0.0038) * 0.55 + this.grindBalance * 0.85) * (jelly.armorActive ? 0.45 : 1.0);
      this.grindBalanceVel += (drift + strafeIn * 2.4 - this.grindBalanceVel * 3.8) * dt;
      this.grindBalance += this.grindBalanceVel * dt;
      targetRoll = this.grindBalance * 0.1;

      // Advance along rail segment
      this.grindT += (this.grindSpeed * this.grindDirSign * dt) / railLen;
      this._tmpB.copy(this.activeRail.start).addScaledVector(this._railVec, THREE.MathUtils.clamp(this.grindT, 0, 1));
      this.feetPos.copy(this._tmpB);
      this.vel.set(
        this._railDir.x * this.grindDirSign * this.grindSpeed,
        this._railDir.y * this.grindDirSign * this.grindSpeed,
        this._railDir.z * this.grindDirSign * this.grindSpeed,
      );

      // Sync Rapier collider cleanly to rail position
      this.body.setNextKinematicTranslation({
        x: this.feetPos.x,
        y: this.feetPos.y + CAPSULE_CENTER_OFFSET,
        z: this.feetPos.z,
      });
      this.world.step();

      this.grounded = false;
      this.wasGrounded = false;

      // Pop off rail cleanly on Space press, or exit when reaching rail end / tipping balance
      const poppedOff = spaceJustPressed || spaceJustReleased;
      const reachedEnd = this.grindT <= 0.01 || this.grindT >= 0.99;
      const lostBalance = Math.abs(this.grindBalance) > 1.08;

      if (poppedOff || reachedEnd || lostBalance) {
        this.grinding = false;
        this.activeRail = null;
        this.grindRegrabCooldown = 0.28;
        if (poppedOff) {
          this.vel.y = Math.max(this.vel.y, 0) + 6.8;
          this.vel.x += this._right.x * strafeIn * 2.2;
          this.vel.z += this._right.z * strafeIn * 2.2;
          this.olliePopAnim = 1.0;
          this.ollieBoardPitch = 0.35;
        } else if (lostBalance) {
          this.vel.x += this._right.x * Math.sign(this.grindBalance) * 2.6;
          this.vel.z += this._right.z * Math.sign(this.grindBalance) * 2.6;
          this.vel.y = 2.0;
        }
      }
    } else {
      // ── 3. STANDARD ON-FOOT OR SKATE 3 LOCOMOTION ──
      const onSlope = this.grounded && this.slopeDegrees > 4.5 && this.slopeDegrees < 52;
      const gravity = jelly.parachuteActive && this.vel.y < 0 ? -4.2 : -21.5;
      const bailScale = this.bailTimer > 0 ? 0.32 : 1.0;

      if (this.mode === 'foot') {
        this._wish.set(0, 0, 0);
        this._wish.addScaledVector(this._fwd, forwardIn);
        this._wish.addScaledVector(this._right, strafeIn);
        if (this._wish.lengthSq() > 1e-4) this._wish.normalize();

        const maxSpeed = (crouchHeld ? 3.0 : sprintHeld ? 9.6 : 5.8) * bailScale;
        const accel = this.grounded ? 14.0 : jelly.parachuteActive ? 6.8 : 3.4;
        const blend = 1 - Math.exp(-accel * dt);
        this.vel.x += (this._wish.x * maxSpeed - this.vel.x) * blend;
        this.vel.z += (this._wish.z * maxSpeed - this.vel.z) * blend;

        if (this.grounded && spaceJustPressed) {
          this.vel.y = 7.9;
          this.grounded = false;
        }
        targetRoll = -strafeIn * 0.016;
      } else {
        // ═══════════════════════════════════════════════════════════════════
        // SKATE 3 PHYSICS ENGINE
        // ═══════════════════════════════════════════════════════════════════
        const horizSpeed = Math.hypot(this.vel.x, this.vel.z);

        // Ingredient 2: Gentle relaxed cruise push if holding W (still rewards rhythmic W taps!)
        if (wHeld && this.grounded && this.bailTimer <= 0) {
          this.holdPushTimer -= dt;
          if (this.holdPushTimer <= 0 && horizSpeed < 10.2) {
            this.triggerKickPush();
            this.holdPushTimer = 0.88;
          }
        }

        // Ingredient 3: Truck Lean-to-Carve (tight at low speed, wide sweeping arc at high speed!)
        this.truckLean = THREE.MathUtils.damp(this.truckLean, strafeIn, 11.0, dt);
        const speedT = THREE.MathUtils.clamp(horizSpeed / 22.0, 0, 1);
        // Tight 2.25 rad/s at slow speed -> sweeping 0.92 rad/s at downhill speed
        const baseTurnRate = THREE.MathUtils.lerp(2.25, 0.92, speedT) * (jelly.armorActive ? 1.15 : 1.0);
        const canPowerslide = this.grounded && sHeld && Math.abs(strafeIn) > 0.1 && horizSpeed > 4.2 && this.bailTimer <= 0;
        this.powersliding = canPowerslide;

        if (this.powersliding) {
          this.powerslideSign = Math.sign(strafeIn);
          this.powerslideAngle = THREE.MathUtils.damp(this.powerslideAngle, this.powerslideSign * 0.92, 11.0, dt);
          // Slight carve into the powerslide while bleeding speed sharply via lateral urethane friction!
          this.yaw -= strafeIn * baseTurnRate * 0.85 * dt;
        } else {
          this.powerslideAngle = THREE.MathUtils.damp(this.powerslideAngle, 0, 12.0, dt);
          if (Math.abs(this.truckLean) > 0.01) {
            if (this.grounded) {
              const carveFactor = 0.35 + Math.min(1, horizSpeed / 5.0) * 0.65;
              this.yaw -= this.truckLean * baseTurnRate * carveFactor * dt;
            } else {
              // Mid-air rotation can make you land crooked if you spin without squaring up!
              const airSpin = this.truckLean * 1.65 * dt;
              this.yaw -= airSpin;
              this.airYawDrift += Math.abs(airSpin);
            }
          }
        }

        this._fwd.set(-Math.sin(this.yaw), 0, -Math.cos(this.yaw)).normalize();
        this._right.set(Math.cos(this.yaw), 0, -Math.sin(this.yaw)).normalize();

        const forwardSpeed = this.vel.x * this._fwd.x + this.vel.z * this._fwd.z;
        const lateralSpeed = this.vel.x * this._right.x + this.vel.z * this._right.z;

        // Wheel grip vs Powerslide high-friction bleed
        const lateralGrip = this.grounded
          ? this.powersliding
            ? 2.2
            : jelly.armorActive
              ? 12.5
              : 7.4
          : 0.4;
        const dampedLateral = lateralSpeed * Math.exp(-lateralGrip * dt);

        let nextForward = forwardSpeed;

        // S foot-brake (or high-friction powerslide bleed!)
        if (this.grounded && sHeld) {
          if (this.powersliding) {
            // Heavy sideways urethane scrub rapidly bleeds speed around tight corners!
            nextForward = Math.max(0, nextForward - 11.5 * dt);
          } else if (nextForward > 0.35) {
            nextForward = Math.max(0, nextForward - 11.0 * dt);
          } else {
            nextForward = Math.max(-2.8, nextForward - 4.2 * dt);
          }
        }

        // Smooth ultra-low bearing coasting drag on concrete; deeper drag through pond water
        const inPondWater = this.feetPos.y < -0.22;
        const bearingDrag = this.grounded ? (inPondWater ? 1.75 : 0.16) : 0.05;
        nextForward *= Math.exp(-bearingDrag * dt);

        this.vel.x = this._fwd.x * nextForward + this._right.x * dampedLateral;
        this.vel.z = this._fwd.z * nextForward + this._right.z * dampedLateral;

        // Downhill slope gravity + Ingredient 2: Crouched Ramp Pumping (C / Shift)!
        if (onSlope) {
          this._slopeDown.set(this.groundNormal.x, 0, this.groundNormal.z);
          const sh = this._slopeDown.length();
          if (sh > 0.01) {
            this._slopeDown.divideScalar(sh);
            const sinTheta = Math.sin(THREE.MathUtils.degToRad(this.slopeDegrees));
            const goingDownhill = this.vel.x * this._slopeDown.x + this.vel.z * this._slopeDown.z > -1.0;
            this.pumping = pumpHeld && goingDownhill && !this.ollieCharging;
            const pumpBonus = this.pumping ? 9.5 : 0;
            const slopeAccel = (23.5 * sinTheta + pumpBonus) * (jelly.armorActive ? 1.1 : 1.0);
            this.vel.x += this._slopeDown.x * slopeAccel * dt;
            this.vel.z += this._slopeDown.z * slopeAccel * dt;
          }
        }

        // Gentle terminal speed cap
        const newHoriz = Math.hypot(this.vel.x, this.vel.z);
        if (newHoriz > 31.0) {
          const sc = 31.0 / newHoriz;
          this.vel.x *= sc;
          this.vel.z *= sc;
        }

        // Ingredient 4: Crouch-Charge Ollie Pop (Hold Space to load, Release Space to snap off lip!)
        if (this.grounded && this.bailTimer <= 0) {
          if (spaceHeld) {
            this.ollieCharging = true;
            this.ollieCharge = Math.min(1.0, this.ollieCharge + dt * 2.5);
          } else if (this.ollieCharging && spaceJustReleased) {
            const charge = Math.max(0.18, this.ollieCharge);
            const popVy = THREE.MathUtils.lerp(5.8, 9.6, charge);
            // Carry true slope momentum off lips & stairs!
            const slopeLift = onSlope ? Math.max(0, -this.vel.y * 0.25) : 0;
            this.vel.y = popVy + slopeLift;
            this.vel.x += this._fwd.x * (0.9 + charge * 1.4);
            this.vel.z += this._fwd.z * (0.9 + charge * 1.4);
            this.grounded = false;
            this.ollieCharging = false;
            this.ollieCharge = 0;
            this.olliePopAnim = 1.0;
            this.ollieBoardPitch = 0.42 + charge * 0.22;
            this.airYawDrift = 0;
          }
        } else if (!this.grounded) {
          this.ollieCharging = false;
          this.ollieCharge = THREE.MathUtils.damp(this.ollieCharge, 0, 12, dt);
        }

        const speedNorm = Math.min(1, newHoriz / 17.0);
        targetRoll =
          -this.truckLean * (0.035 + speedNorm * 0.085) * (jelly.armorActive ? 0.72 : 1.0) +
          this.powerslideAngle * 0.06;
        this.wheelSpin += nextForward * dt * 26.0;
      }

      // Vertical gravity + Parachute Dome glide cap
      const preStepVy = this.vel.y;
      this.vel.y += gravity * dt;
      if (jelly.parachuteActive && this.vel.y < -2.85) {
        this.vel.y = THREE.MathUtils.damp(this.vel.y, -2.85, 8.5, dt);
      } else if (this.vel.y < -34) {
        this.vel.y = -34;
      }

      if (this.grounded && this.vel.y <= 0.1) {
        this.controller.enableSnapToGround(this.mode === 'skateboard' ? 0.56 : 0.38);
      } else {
        this.controller.disableSnapToGround();
      }

      // Step Rapier KinematicCharacterController
      const desiredDelta = { x: this.vel.x * dt, y: this.vel.y * dt, z: this.vel.z * dt };
      this.controller.computeColliderMovement(this.collider, desiredDelta);
      const moved = this.controller.computedMovement();
      this.wasGrounded = this.grounded;
      this.grounded = this.controller.computedGrounded();

      this.feetPos.x += moved.x;
      this.feetPos.y += moved.y;
      this.feetPos.z += moved.z;

      if (this.feetPos.y < -6) {
        this.feetPos.set(0, 0.2, 16);
        this.vel.set(0, 0, 0);
      }

      this.body.setNextKinematicTranslation({
        x: this.feetPos.x,
        y: this.feetPos.y + CAPSULE_CENTER_OFFSET,
        z: this.feetPos.z,
      });
      this.world.step();

      // Try automatic rail/curb grind snapping while airborne on skateboard!
      if (!this.grounded && this.mode === 'skateboard') {
        this.trySnapToGrindRail();
      }

      // ── 4. INGREDIENT 6: BAIL / IMPACT THRESHOLD -> DIRECT HOOK FOR JELLY ARMOR ──
      if (this.grounded && !this.wasGrounded) {
        const impactSpeed = -preStepVy;
        // Measure crooked landing angle between board heading & travel velocity
        const hSpeed = Math.hypot(this.vel.x, this.vel.z);
        let crookedPenalty = 0;
        if (this.mode === 'skateboard' && hSpeed > 3.0) {
          const alignCos = (this.vel.x * this._fwd.x + this.vel.z * this._fwd.z) / hSpeed;
          const misalignRad = Math.acos(THREE.MathUtils.clamp(Math.abs(alignCos), 0, 1));
          if (misalignRad > 0.52) {
            crookedPenalty = (misalignRad - 0.52) * 7.5;
          }
        }
        const effectiveImpact = impactSpeed + crookedPenalty;
        const gForce = Number((1.0 + effectiveImpact * 0.14).toFixed(1));
        this.airYawDrift = 0;

        if (effectiveImpact > 6.8) {
          this.lastLandingGForce = gForce;
          if (jelly.armorActive) {
            // JELLY Viscoelastic Armor (firmGel) wraps knees & board -> absorbs full G-force & straightens landing!
            this.landingDipVel = -0.32;
            this.lastLandingAbsorbed = true;
            this.landingAbsorbTimer = 1.85;
            if (this.mode === 'skateboard' && hSpeed > 2.5) {
              // Straighten crooked board smoothly into travel direction!
              this.vel.x = this._fwd.x * hSpeed;
              this.vel.z = this._fwd.z * hSpeed;
            }
          } else if (effectiveImpact > 8.4) {
            // Unarmored big drop or crooked landing triggers real Bail / Stumble!
            this.bailTimer = 1.15;
            this.landingDipVel = -Math.min(6.2, effectiveImpact * 0.42);
            this.cameraShake = Math.min(1.0, effectiveImpact * 0.08);
            this.lastLandingAbsorbed = false;
            this.vel.x *= 0.28;
            this.vel.z *= 0.28;
          } else {
            this.landingDipVel = -Math.min(3.5, impactSpeed * 0.24);
            this.lastLandingAbsorbed = false;
          }
        }
        this.vel.y = -0.6;
      } else if (this.grounded) {
        this.vel.y = Math.max(-2.5, Math.min(0, this.vel.y));
      } else if (moved.y < desiredDelta.y - 0.005 && this.vel.y > 0) {
        this.vel.y = 0;
      }
    }

    // Spring-damper for landing dip & ollie board snap
    this.landingDipVel += (-88 * this.landingDip - 13 * this.landingDipVel) * dt;
    this.landingDip += this.landingDipVel * dt;
    this.olliePopAnim = THREE.MathUtils.damp(this.olliePopAnim, 0, 8.5, dt);
    this.ollieBoardPitch = THREE.MathUtils.damp(this.ollieBoardPitch, 0, 9.0, dt);

    const speedMs = Math.hypot(this.vel.x, this.vel.z);
    if (this.mode === 'foot' && this.grounded && speedMs > 0.4) {
      this.walkStridePhase += speedMs * dt * 2.1;
    }

    // Smooth eye height & FOV
    const crouchDrop = this.ollieCharging
      ? this.ollieCharge * 0.36
      : this.pumping
        ? 0.28
        : crouchHeld && this.mode === 'foot'
          ? 0.6
          : this.bailTimer > 0
            ? 0.42
            : 0;
    const targetEye = (this.mode === 'skateboard' ? 1.74 : 1.68) - crouchDrop;
    this.currentEyeHeight = THREE.MathUtils.damp(this.currentEyeHeight, targetEye, 12.0, dt);
    this.cameraRoll = THREE.MathUtils.damp(this.cameraRoll, targetRoll, 9.5, dt);

    const targetFov =
      this.mode === 'skateboard'
        ? THREE.MathUtils.clamp(72 + speedMs * 0.8 + (this.pumping ? 3.5 : 0), 72, 93)
        : sprintHeld && speedMs > 6.5
          ? 78
          : 72;
    this.currentFov = THREE.MathUtils.damp(this.currentFov, targetFov, 6.5, dt);
    if (Math.abs(this.camera.fov - this.currentFov) > 0.02) {
      this.camera.fov = this.currentFov;
      this.camera.updateProjectionMatrix();
    }

    this.syncCameraAndVisuals(dt, jelly.armorActive, jelly.parachuteActive);

    // Populate live telemetry
    this.state.mode = this.mode;
    this.state.cameraView = this.cameraView;
    this.state.position.copy(this.feetPos);
    this.state.eyePosition.set(this.feetPos.x, this.feetPos.y + this.currentEyeHeight, this.feetPos.z);
    this.state.velocity.copy(this.vel);
    this.state.forward.copy(this._fwd);
    this.state.right.copy(this._right);
    this.state.speedMs = speedMs;
    this.state.speedKmh = speedMs * 3.6;
    this.state.grounded = this.grounded;
    this.state.heightAboveGround = this.heightAboveGround;
    this.state.slopeDegrees = this.slopeDegrees;
    this.state.onSlope = this.grounded && this.slopeDegrees > 4.5 && this.slopeDegrees < 52;
    this.state.crouching = crouchHeld || this.pumping || this.ollieCharging;
    this.state.sprinting = sprintHeld && this.mode === 'foot' && speedMs > 6.5;
    this.state.pointerLocked = this.pointerLocked;
    this.state.ollieCharge = this.ollieCharge;
    this.state.pumping = this.pumping;
    this.state.powersliding = this.powersliding;
    this.state.grinding = this.grinding;
    this.state.grindRailLabel = this.activeRail?.label ?? '';
    this.state.grindBalance = this.grindBalance;
    this.state.wheelContactCount = this.wheelContactCount;
    this.state.bailing = this.bailTimer > 0;
    this.state.bailTimer = this.bailTimer;
    this.state.lastLandingGForce = this.lastLandingGForce;
    this.state.lastLandingAbsorbed = this.lastLandingAbsorbed;
    this.state.landingAbsorbTimer = this.landingAbsorbTimer;
    this.state.yaw = this.yaw;
    this.state.pitch = this.pitch;

    return this.state;
  }

  private syncCameraAndVisuals(dt: number, armorActive: boolean, parachuteActive: boolean): void {
    const speedMs = Math.hypot(this.vel.x, this.vel.z);
    const onBoard = this.mode === 'skateboard';

    // ── 1. UPDATE ARTICULATED 3D MEHUL CHARACTER (Visible in Third-Person!) ──
    this.charPivot.visible = this.cameraView === 'thirdPerson';
    this.actorRoot.position.set(
      this.feetPos.x,
      this.feetPos.y + (onBoard ? 0.1 + this.suspBounceY + this.olliePopAnim * 0.14 : 0),
      this.feetPos.z,
    );

    // Sideways skater stance vs forward walking stance + powerslide hip twist / grind angle
    const targetStanceYaw = onBoard
      ? this.yaw + Math.PI * 0.44 + this.powerslideAngle * 0.85 + (this.grinding ? this.grindBoardYawOffset * 0.65 : 0)
      : this.yaw;
    this.actorRoot.rotation.y = targetStanceYaw;

    // Procedural crouch, kick-push, pump, grind-balance, parachute-hang & bail pose!
    const crouchAmt =
      this.bailTimer > 0
        ? 0.58
        : this.ollieCharging
          ? 0.2 + this.ollieCharge * 0.55
          : this.pumping
            ? 0.45
            : !this.grounded && !parachuteActive
              ? 0.35
              : 0.08;

    this.charPivot.position.y = -crouchAmt * 0.36;
    this.torsoGroup.rotation.x = this.bailTimer > 0 ? 0.62 : crouchAmt * 0.42 + (this.powersliding ? -0.22 : 0);
    this.torsoGroup.rotation.z = onBoard
      ? -this.truckLean * 0.28 + (this.grinding ? this.grindBalance * 0.32 : 0)
      : -this.cameraRoll * 2.5;

    if (parachuteActive) {
      // Arms raised slightly holding beneath JELLY's overhead parachute canopy, legs gently dangling!
      this.leftArmPivot.rotation.set(-2.35, 0, -0.35);
      this.rightArmPivot.rotation.set(-2.35, 0, 0.35);
      const sway = Math.sin(performance.now() * 0.004) * 0.14;
      this.leftLegPivot.rotation.set(0.18 + sway, 0, 0);
      this.rightLegPivot.rotation.set(0.24 - sway, 0, 0);
      this.leftKneePivot.rotation.set(0.25, 0, 0);
      this.rightKneePivot.rotation.set(0.32, 0, 0);
    } else if (onBoard) {
      // Skate stance: knees bent for crouch/ollie/pump; back leg swings cleanly on rhythmic kick-push!
      const kneeBend = 0.24 + crouchAmt * 1.15;
      const kickSwing = this.kickAnimTimer > 0 ? Math.sin((this.kickAnimTimer / 0.38) * Math.PI) : 0;

      this.leftLegPivot.rotation.set(-kneeBend * 0.55, 0, -0.16);
      this.leftKneePivot.rotation.set(kneeBend, 0, 0);

      this.rightLegPivot.rotation.set(-kneeBend * 0.55 + kickSwing * 0.85, 0, 0.16);
      this.rightKneePivot.rotation.set(kneeBend + kickSwing * 0.35, 0, 0);

      // Arms out for balance on grinds / ollies / carves
      const armSpread = this.grinding ? 1.15 : !this.grounded ? 0.95 : 0.34 + Math.abs(this.truckLean) * 0.45;
      this.leftArmPivot.rotation.set(0.25 - kickSwing * 0.4, 0, -armSpread - (this.grinding ? this.grindBalance * 0.3 : 0));
      this.rightArmPivot.rotation.set(-0.2 + kickSwing * 0.5, 0, armSpread - (this.grinding ? this.grindBalance * 0.3 : 0));
    } else {
      // Walking / sprinting stride cycle
      const strideAmp = this.grounded ? Math.min(0.85, speedMs * 0.1) : 0.3;
      const s = Math.sin(this.walkStridePhase);
      this.leftLegPivot.rotation.set(s * strideAmp, 0, 0);
      this.rightLegPivot.rotation.set(-s * strideAmp, 0, 0);
      this.leftKneePivot.rotation.set(Math.max(0, -s * strideAmp * 0.8) + crouchAmt * 0.8, 0, 0);
      this.rightKneePivot.rotation.set(Math.max(0, s * strideAmp * 0.8) + crouchAmt * 0.8, 0, 0);
      this.leftArmPivot.rotation.set(-s * strideAmp * 0.75, 0, -0.12);
      this.rightArmPivot.rotation.set(s * strideAmp * 0.75, 0, 0.12);
    }

    // ── 2. UPDATE 4-WHEEL SUSPENDED 3D SKATEBOARD ──
    this.boardGroup.visible = onBoard;
    if (onBoard) {
      this.boardGroup.position.set(
        this.feetPos.x,
        this.feetPos.y + 0.02 + this.suspBounceY,
        this.feetPos.z,
      );
      this.boardGroup.rotation.set(
        0,
        this.yaw + this.powerslideAngle + (this.grinding ? this.grindBoardYawOffset : 0),
        0,
      );

      const boardPitch = this.grinding && this.activeRail
        ? Math.atan2(this._railDir.y * this.grindDirSign, Math.hypot(this._railDir.x, this._railDir.z))
        : this.grounded
          ? this.suspPitch
          : this.ollieBoardPitch;
      const boardRoll = this.grinding
        ? this.grindBalance * 0.25
        : this.grounded
          ? this.suspRoll + this.truckLean * 0.22
          : this.truckLean * 0.18;

      this.boardVisualPivot.rotation.x = THREE.MathUtils.damp(this.boardVisualPivot.rotation.x, boardPitch, 18, dt);
      this.boardVisualPivot.rotation.z = THREE.MathUtils.damp(this.boardVisualPivot.rotation.z, boardRoll, 16, dt);
      this.boardVisualPivot.position.y = this.olliePopAnim * 0.14 - this.ollieCharge * 0.03;

      for (let i = 0; i < this.boardWheels.length; i++) {
        this.boardWheels[i].rotation.x = this.wheelSpin;
      }
    }

    // ── 3. JELLY VISCOELASTIC ARMOR KNEE & BOARD CUSHIONS ──
    const targetArmorAlpha = armorActive ? 0.66 : 0.0;
    this.armorCushionMat.opacity = THREE.MathUtils.damp(this.armorCushionMat.opacity, targetArmorAlpha, 11, dt);
    const showArmor = this.armorCushionMat.opacity > 0.02;
    for (let i = 0; i < this.boardArmorCushions.length; i++) {
      this.boardArmorCushions[i].visible = showArmor && onBoard;
    }
    for (let i = 0; i < this.kneeArmorPods.length; i++) {
      this.kneeArmorPods[i].visible = showArmor && this.cameraView === 'thirdPerson';
    }

    // ── 4. GRIND & POWERSLIDE SPARK STREAKS ──
    const emitSparks = this.grinding || this.powersliding;
    this.sparkMat.opacity = THREE.MathUtils.damp(this.sparkMat.opacity, emitSparks ? 0.85 : 0.0, 14, dt);
    const showSparks = this.sparkMat.opacity > 0.04;
    if (showSparks) {
      this.sparkGroup.position.set(this.feetPos.x, this.feetPos.y + 0.06, this.feetPos.z);
      this.sparkGroup.rotation.y = this.yaw;
      const now = performance.now() * 0.02;
      for (let i = 0; i < this.sparkMeshes.length; i++) {
        const m = this.sparkMeshes[i];
        m.visible = true;
        const p = (now + i * 1.37) % 1.0;
        const spread = ((i % 4) - 1.5) * 0.16;
        m.position.set(spread * p, p * 0.22 * (1 - p), p * 0.85);
        m.scale.set(1, 1, 0.6 + p * 0.9);
      }
    } else {
      for (let i = 0; i < this.sparkMeshes.length; i++) {
        this.sparkMeshes[i].visible = false;
      }
    }

    // ── 5. CAMERA: THIRD-PERSON SKATE CHASE CAM (DEFAULT) vs FIRST-PERSON (`V`) ──
    const shakeX = this.cameraShake > 0.01 ? (Math.random() - 0.5) * this.cameraShake * 0.16 : 0;
    const shakeY = this.cameraShake > 0.01 ? (Math.random() - 0.5) * this.cameraShake * 0.16 : 0;

    if (this.cameraView === 'firstPerson') {
      const eyeY =
        this.feetPos.y +
        this.currentEyeHeight +
        this.landingDip +
        this.headCadenceBob * 0.065 +
        shakeY;
      this.camera.position.set(this.feetPos.x + shakeX, eyeY, this.feetPos.z);
      this._euler.set(this.pitch, this.yaw, this.cameraRoll, 'YXZ');
      this.camera.quaternion.setFromEuler(this._euler);
    } else {
      // Skate 3 Over-the-Shoulder Chase Cam:
      // Shifts camera slightly right (+0.48m) and back (~3.4m) so Mehul sits slightly left-of-center
      // and JELLY floats clearly unobstructed beside Mehul in the right half of the frame!
      const cosP = Math.cos(this.pitch);
      const sinP = Math.sin(this.pitch);
      const backDist = parachuteActive ? 4.35 : onBoard ? 3.25 + Math.min(0.65, speedMs * 0.03) : 3.1;
      const shoulderOffsetRight = parachuteActive ? 0.25 : 0.45;
      const pivotHeight = this.feetPos.y + (parachuteActive ? 1.75 : 1.38) + this.landingDip * 0.5;

      // Orbit direction behind player from yaw & pitch
      const dirBackX = Math.sin(this.yaw) * cosP;
      const dirBackY = -sinP;
      const dirBackZ = Math.cos(this.yaw) * cosP;

      this._desiredLook.set(
        this.feetPos.x + this._right.x * shoulderOffsetRight + this._fwd.x * 0.55,
        pivotHeight + (parachuteActive ? 0.55 : 0.08),
        this.feetPos.z + this._right.z * shoulderOffsetRight + this._fwd.z * 0.55,
      );

      this._desiredCamPos.set(
        this._desiredLook.x + dirBackX * backDist,
        Math.max(this.feetPos.y + 0.45, this._desiredLook.y + dirBackY * backDist + 0.45),
        this._desiredLook.z + dirBackZ * backDist,
      );

      // Wall-collision pullback raycast so camera NEVER clips behind greybox walls/ramps!
      this._tmpA.subVectors(this._desiredCamPos, this._desiredLook);
      const camDist = this._tmpA.length();
      if (camDist > 0.1) {
        this._tmpB.copy(this._tmpA).divideScalar(camDist);
        const wallHit = this.world.castRayAndGetNormal(
          new this.rapier.Ray(
            { x: this._desiredLook.x, y: this._desiredLook.y, z: this._desiredLook.z },
            { x: this._tmpB.x, y: this._tmpB.y, z: this._tmpB.z },
          ),
          camDist,
          true,
          undefined,
          undefined,
          this.collider,
        );
        if (wallHit && wallHit.timeOfImpact < camDist) {
          const safeDist = Math.max(0.95, wallHit.timeOfImpact - 0.25);
          this._desiredCamPos.copy(this._desiredLook).addScaledVector(this._tmpB, safeDist);
        }
      }

      const camLambda = 14.0;
      this.smoothCamPos.lerp(this._desiredCamPos, 1 - Math.exp(-camLambda * dt));
      this.smoothLookAt.lerp(this._desiredLook, 1 - Math.exp(-18.0 * dt));

      this.camera.position.set(
        this.smoothCamPos.x + shakeX,
        this.smoothCamPos.y + shakeY,
        this.smoothCamPos.z,
      );
      this.camera.lookAt(this.smoothLookAt);
      // Apply subtle dynamic Skate 3 carve camera roll around view Z axis!
      this.camera.rotateZ(this.cameraRoll * 0.8);
    }
  }

  public dispose(): void {
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('mousemove', this.onMouseMove);
    window.removeEventListener('blur', this.onWindowBlur);
    document.removeEventListener('pointerlockchange', this.onPointerLockChange);
    if (document.pointerLockElement === this.canvas) {
      document.exitPointerLock?.();
    }
    this.scene.remove(this.actorRoot);
    this.scene.remove(this.boardGroup);
    this.scene.remove(this.sparkGroup);
    for (const g of this.ownedGeos) g.dispose();
    for (const m of this.ownedMats) m.dispose();
    this.controller.free();
  }
}
