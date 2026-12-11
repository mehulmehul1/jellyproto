import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export interface HumanoidPoseInput {
  mode: 'foot' | 'skateboard';
  speedMs: number;
  grounded: boolean;
  crouching: boolean;
  sprinting: boolean;
  ollieCharging: boolean;
  ollieCharge: number; // 0..1
  olliePopAnim: number; // 0..1
  pumping: boolean;
  powersliding: boolean;
  grinding: boolean;
  grindBalance: number; // -1..1
  truckLean: number; // -1..1
  kickAnimProgress: number; // 0..1 sine wave during rhythmic W kick-push
  bailing: boolean;
  parachuteActive: boolean;
  armorActive: boolean;
  armorOpacity: number;
  visible: boolean;
}

/**
 * Real skeletal rigged 3D human character built on Three.js's official `Xbot.glb`
 * Mixamo humanoid skeleton with `AnimationMixer` base/additive skinning blending
 * (identical architecture to `webgl_animation_skinning_additive_blending`) plus
 * anatomically aligned post-mixer bone overlays for Skate 3 stances, kick-push,
 * grind balance, parachute harness hang, and bone-attached JELLY Knee Armor.
 */
export class HumanoidRig {
  public readonly root = new THREE.Group();

  private modelPivot = new THREE.Group();
  private model: THREE.Group | null = null;
  private mixer: THREE.AnimationMixer | null = null;
  private loaded = false;
  private disposed = false;

  // Base looping actions (NormalAnimationBlendMode)
  private idleAction: THREE.AnimationAction | null = null;
  private walkAction: THREE.AnimationAction | null = null;
  private runAction: THREE.AnimationAction | null = null;

  // Official Three.js Additive Pose actions (AdditiveAnimationBlendMode)
  private sneakAdditive: THREE.AnimationAction | null = null;
  private sadAdditive: THREE.AnimationAction | null = null;

  // Smoothly damped blend weights
  private wIdle = 1;
  private wWalk = 0;
  private wRun = 0;
  private wSneak = 0;
  private wSad = 0;

  // Smoothly damped procedural skate/parachute blend factors
  private skateBlend = 0;
  private parachuteBlend = 0;
  private grindBlend = 0;
  private airBlend = 0;
  private smoothLean = 0;
  private smoothKick = 0;
  private smoothCrouch = 0;
  private smoothGrindBal = 0;

  // Cached Mixamo skeleton bones
  private bones: {
    hips?: THREE.Bone;
    spine?: THREE.Bone;
    spine1?: THREE.Bone;
    spine2?: THREE.Bone;
    neck?: THREE.Bone;
    head?: THREE.Bone;
    leftShoulder?: THREE.Bone;
    leftArm?: THREE.Bone;
    leftForeArm?: THREE.Bone;
    rightShoulder?: THREE.Bone;
    rightArm?: THREE.Bone;
    rightForeArm?: THREE.Bone;
    leftUpLeg?: THREE.Bone;
    leftLeg?: THREE.Bone;
    leftFoot?: THREE.Bone;
    rightUpLeg?: THREE.Bone;
    rightLeg?: THREE.Bone;
    rightFoot?: THREE.Bone;
  } = {};

  // Bone-attached JELLY Viscoelastic Knee Armor meshes
  private kneeArmorPods: THREE.Mesh[] = [];
  private armorMat: THREE.MeshPhysicalMaterial;
  private ownedGeos: THREE.BufferGeometry[] = [];
  private ownedMats: THREE.Material[] = [];

  // Reusable math helpers (zero per-frame allocations)
  private readonly _qDelta = new THREE.Quaternion();
  private readonly _euler = new THREE.Euler(0, 0, 0, 'XYZ');

  constructor(armorMaterial: THREE.MeshPhysicalMaterial) {
    this.armorMat = armorMaterial;
    // Xbot faces +Z in Mixamo bind space; our PlayerController forward is -Z
    this.modelPivot.rotation.y = Math.PI;
    this.root.add(this.modelPivot);
  }

  public async load(url = '/models/Xbot.glb'): Promise<void> {
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(url);
    if (this.disposed) return;

    const model = gltf.scene;
    this.model = model;

    // Configure skinned meshes for clean WebGPU lighting, shadows, and no frustum pop
    model.traverse((obj) => {
      const anyObj = obj as THREE.Object3D & {
        isMesh?: boolean;
        isSkinnedMesh?: boolean;
        isBone?: boolean;
        material?: THREE.Material | THREE.Material[];
      };

      if (anyObj.isMesh) {
        anyObj.castShadow = true;
        anyObj.receiveShadow = true;
        anyObj.frustumCulled = false;

        const mats = Array.isArray(anyObj.material) ? anyObj.material : [anyObj.material];
        for (const m of mats) {
          if (m && (m as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
            const std = m as THREE.MeshStandardMaterial;
            // Refine Xbot finish for dusk urban lighting so silhouette & JELLY cyan bounce pop
            if (/Joints/i.test(std.name)) {
              std.color.set('#222c3c');
              std.roughness = 0.42;
              std.metalness = 0.55;
            } else {
              std.color.set('#c7d5e4');
              std.roughness = 0.48;
              std.metalness = 0.18;
            }
            std.envMapIntensity = 0.95;
          }
        }
      }

      if (anyObj.isBone) {
        const clean = obj.name.replace(/:/g, '').replace(/^mixamorig/, '');
        switch (clean) {
          case 'Hips': this.bones.hips = obj as THREE.Bone; break;
          case 'Spine': this.bones.spine = obj as THREE.Bone; break;
          case 'Spine1': this.bones.spine1 = obj as THREE.Bone; break;
          case 'Spine2': this.bones.spine2 = obj as THREE.Bone; break;
          case 'Neck': this.bones.neck = obj as THREE.Bone; break;
          case 'Head': this.bones.head = obj as THREE.Bone; break;
          case 'LeftShoulder': this.bones.leftShoulder = obj as THREE.Bone; break;
          case 'LeftArm': this.bones.leftArm = obj as THREE.Bone; break;
          case 'LeftForeArm': this.bones.leftForeArm = obj as THREE.Bone; break;
          case 'RightShoulder': this.bones.rightShoulder = obj as THREE.Bone; break;
          case 'RightArm': this.bones.rightArm = obj as THREE.Bone; break;
          case 'RightForeArm': this.bones.rightForeArm = obj as THREE.Bone; break;
          case 'LeftUpLeg': this.bones.leftUpLeg = obj as THREE.Bone; break;
          case 'LeftLeg': this.bones.leftLeg = obj as THREE.Bone; break;
          case 'LeftFoot': this.bones.leftFoot = obj as THREE.Bone; break;
          case 'RightUpLeg': this.bones.rightUpLeg = obj as THREE.Bone; break;
          case 'RightLeg': this.bones.rightLeg = obj as THREE.Bone; break;
          case 'RightFoot': this.bones.rightFoot = obj as THREE.Bone; break;
        }
      }
    });

    // Attach glowing JELLY Viscoelastic Knee Armor pods directly onto real LeftLeg & RightLeg knee bones!
    // (Xbot Armature root scale is 0.01, so bone-local coordinates are in centimeters!)
    const kneeArmorGeo = new THREE.SphereGeometry(10.8, 16, 12);
    this.ownedGeos.push(kneeArmorGeo);

    const attachKneePod = (bone?: THREE.Bone) => {
      if (!bone) return;
      const pod = new THREE.Mesh(kneeArmorGeo, this.armorMat);
      pod.position.set(0, 2.5, 4.5); // Centered right over patella/upper shin in cm
      pod.scale.set(1.05, 1.48, 1.12);
      pod.renderOrder = 24;
      pod.visible = false;
      pod.frustumCulled = false;
      bone.add(pod);
      this.kneeArmorPods.push(pod);
    };
    attachKneePod(this.bones.leftLeg);
    attachKneePod(this.bones.rightLeg);

    // Setup Three.js AnimationMixer with Base + Additive Skinning Blending
    const mixer = new THREE.AnimationMixer(model);
    this.mixer = mixer;

    const findClip = (name: string) => THREE.AnimationClip.findByName(gltf.animations, name);

    const idleClip = findClip('idle');
    const walkClip = findClip('walk');
    const runClip = findClip('run');
    const sneakClip = findClip('sneak_pose');
    const sadClip = findClip('sad_pose');

    if (idleClip) {
      this.idleAction = mixer.clipAction(idleClip);
      this.idleAction.enabled = true;
      this.idleAction.setEffectiveWeight(1);
      this.idleAction.play();
    }
    if (walkClip) {
      this.walkAction = mixer.clipAction(walkClip);
      this.walkAction.enabled = true;
      this.walkAction.setEffectiveWeight(0);
      this.walkAction.play();
    }
    if (runClip) {
      this.runAction = mixer.clipAction(runClip);
      this.runAction.enabled = true;
      this.runAction.setEffectiveWeight(0);
      this.runAction.play();
    }

    // Official webgl_animation_skinning_additive_blending pattern:
    // Convert static pose clips to single-frame subclips and make them additive!
    if (sneakClip) {
      const sub = THREE.AnimationUtils.subclip(sneakClip.clone(), 'sneak_pose_add', 2, 3, 30);
      THREE.AnimationUtils.makeClipAdditive(sub);
      this.sneakAdditive = mixer.clipAction(sub);
      this.sneakAdditive.blendMode = THREE.AdditiveAnimationBlendMode;
      this.sneakAdditive.enabled = true;
      this.sneakAdditive.setEffectiveWeight(0);
      this.sneakAdditive.play();
    }
    if (sadClip) {
      const sub = THREE.AnimationUtils.subclip(sadClip.clone(), 'sad_pose_add', 2, 3, 30);
      THREE.AnimationUtils.makeClipAdditive(sub);
      this.sadAdditive = mixer.clipAction(sub);
      this.sadAdditive.blendMode = THREE.AdditiveAnimationBlendMode;
      this.sadAdditive.enabled = true;
      this.sadAdditive.setEffectiveWeight(0);
      this.sadAdditive.play();
    }

    // Warm up skeleton bind matrices at t = 0
    mixer.update(0.016);
    this.modelPivot.add(model);
    this.loaded = true;
  }

  public isLoaded(): boolean {
    return this.loaded;
  }

  public setVisible(visible: boolean): void {
    this.root.visible = visible;
  }

  private applyBoneOffset(bone: THREE.Bone | undefined, rx: number, ry: number, rz: number): void {
    if (!bone) return;
    if (Math.abs(rx) < 1e-4 && Math.abs(ry) < 1e-4 && Math.abs(rz) < 1e-4) return;
    this._euler.set(rx, ry, rz, 'XYZ');
    this._qDelta.setFromEuler(this._euler);
    bone.quaternion.multiply(this._qDelta);
  }

  public update(dt: number, input: HumanoidPoseInput): void {
    this.root.visible = input.visible;
    if (!this.loaded || !this.mixer || !this.model) return;

    const onBoard = input.mode === 'skateboard';

    // ── 1. SMOOTH BASE ACTION WEIGHTS (idle / walk / run) ──
    let targetIdle = 1;
    let targetWalk = 0;
    let targetRun = 0;

    if (onBoard || input.parachuteActive || !input.grounded) {
      // Base idle skeleton gives clean breathing/posture underneath skate & parachute overlays
      targetIdle = 1;
      targetWalk = 0;
      targetRun = 0;
    } else {
      // On-foot locomotion smoothly crossfades idle -> walk -> run matched to ground speed!
      if (input.speedMs < 0.25) {
        targetIdle = 1;
      } else if (input.speedMs < 5.6) {
        const t = THREE.MathUtils.clamp((input.speedMs - 0.25) / 5.35, 0, 1);
        targetIdle = 1 - t;
        targetWalk = t;
      } else {
        const t = THREE.MathUtils.clamp((input.speedMs - 5.6) / 3.4, 0, 1);
        targetWalk = 1 - t;
        targetRun = t;
      }
    }

    this.wIdle = THREE.MathUtils.damp(this.wIdle, targetIdle, 10, dt);
    this.wWalk = THREE.MathUtils.damp(this.wWalk, targetWalk, 10, dt);
    this.wRun = THREE.MathUtils.damp(this.wRun, targetRun, 10, dt);

    const wSum = Math.max(0.0001, this.wIdle + this.wWalk + this.wRun);
    if (this.idleAction) {
      this.idleAction.setEffectiveWeight(this.wIdle / wSum);
      this.idleAction.setEffectiveTimeScale(onBoard ? 0.75 : 1.0);
    }
    if (this.walkAction) {
      this.walkAction.setEffectiveWeight(this.wWalk / wSum);
      this.walkAction.setEffectiveTimeScale(THREE.MathUtils.clamp(input.speedMs / 3.2, 0.7, 1.75));
    }
    if (this.runAction) {
      this.runAction.setEffectiveWeight(this.wRun / wSum);
      this.runAction.setEffectiveTimeScale(THREE.MathUtils.clamp(input.speedMs / 6.8, 0.85, 1.65));
    }

    // ── 2. OFFICIAL ADDITIVE POSE WEIGHTS (sneak_pose & sad_pose) ──
    const targetSneak = input.parachuteActive
      ? 0.0
      : onBoard
        ? THREE.MathUtils.clamp(
            0.34 +
              (input.ollieCharging ? input.ollieCharge * 0.65 : 0) +
              (input.pumping ? 0.48 : 0) +
              (input.powersliding ? 0.35 : 0) +
              (!input.grounded ? 0.38 : 0),
            0,
            1.0,
          )
        : input.crouching
          ? 0.85
          : 0.0;

    const targetSad = input.bailing ? 0.92 : 0.0;

    this.wSneak = THREE.MathUtils.damp(this.wSneak, targetSneak, 12, dt);
    this.wSad = THREE.MathUtils.damp(this.wSad, targetSad, 10, dt);

    if (this.sneakAdditive) {
      this.sneakAdditive.setEffectiveWeight(this.wSneak);
    }
    if (this.sadAdditive) {
      this.sadAdditive.setEffectiveWeight(this.wSad);
    }

    // Advance AnimationMixer first so skeletal keyframes write fresh bone transforms every frame
    this.mixer.update(dt);

    // ── 3. POST-MIXER ANATOMICAL BONE OVERLAYS (Skate Stance / Kick-Push / Grind / Parachute) ──
    this.skateBlend = THREE.MathUtils.damp(this.skateBlend, onBoard && !input.parachuteActive ? 1 : 0, 11, dt);
    this.parachuteBlend = THREE.MathUtils.damp(this.parachuteBlend, input.parachuteActive ? 1 : 0, 9, dt);
    this.grindBlend = THREE.MathUtils.damp(this.grindBlend, input.grinding ? 1 : 0, 12, dt);
    this.airBlend = THREE.MathUtils.damp(this.airBlend, !input.grounded && !input.parachuteActive ? 1 : 0, 10, dt);
    this.smoothLean = THREE.MathUtils.damp(this.smoothLean, input.truckLean, 12, dt);
    this.smoothKick = THREE.MathUtils.damp(this.smoothKick, input.kickAnimProgress, 18, dt);
    this.smoothGrindBal = THREE.MathUtils.damp(this.smoothGrindBal, input.grindBalance, 14, dt);

    const crouchTarget = input.ollieCharging
      ? 0.25 + input.ollieCharge * 0.55
      : input.pumping
        ? 0.48
        : input.bailing
          ? 0.52
          : !input.grounded && !input.parachuteActive
            ? 0.35
            : 0.14;
    this.smoothCrouch = THREE.MathUtils.damp(this.smoothCrouch, crouchTarget, 12, dt);

    // Subtle hip drop into knees during deep ollie charge / ramp pump (keeps feet planted on deck!)
    if (this.bones.hips && this.skateBlend > 0.01) {
      const extraDropCm = (this.smoothCrouch - 0.14) * 20.0 * this.skateBlend;
      this.bones.hips.position.y -= Math.max(0, extraDropCm);
    }

    // Skateboard stance bone layering (verified against Xbot Mixamo local bone axes!)
    if (this.skateBlend > 0.01) {
      const sb = this.skateBlend;
      const kneeExtra = (0.14 + this.smoothCrouch * 0.65) * sb;
      const kick = this.smoothKick * sb;

      // Turn upper chest & head smoothly right so skater looks straight forward down the hill!
      this.applyBoneOffset(this.bones.spine1, 0.12 * sb + this.smoothCrouch * 0.22 * sb, -0.32 * sb, -this.smoothLean * 0.2 * sb + this.smoothGrindBal * 0.28 * this.grindBlend);
      this.applyBoneOffset(this.bones.spine2, 0.06 * sb, -0.24 * sb, 0);
      this.applyBoneOffset(this.bones.neck, 0, -0.22 * sb, 0);
      this.applyBoneOffset(this.bones.head, -0.08 * sb, -0.52 * sb, 0);

      // Wide athletic stance on skateboard deck (+Z spreads LeftUpLeg outward, -Z spreads RightUpLeg outward)
      // Hip flex forward = -X; anatomical knee bend back = +X; back-leg kick-push sweeps +X!
      this.applyBoneOffset(this.bones.leftUpLeg, -kneeExtra * 0.55, 0, 0.16 * sb);
      this.applyBoneOffset(this.bones.leftLeg, kneeExtra * 0.95, 0, -0.08 * sb);
      this.applyBoneOffset(this.bones.leftFoot, -kneeExtra * 0.35, 0, -0.06 * sb);

      this.applyBoneOffset(this.bones.rightUpLeg, -kneeExtra * 0.55 + kick * 0.78, 0, -0.16 * sb);
      this.applyBoneOffset(this.bones.rightLeg, kneeExtra * 0.95 + kick * 0.32, 0, 0.08 * sb);
      this.applyBoneOffset(this.bones.rightFoot, -kneeExtra * 0.35 - kick * 0.25, 0, 0.06 * sb);

      // Arms out for carve / ollie / rail-grind balance (+Z raises LeftArm, -Z raises RightArm!)
      const armLift = (0.28 + Math.abs(this.smoothLean) * 0.32 + this.airBlend * 0.45 + this.grindBlend * 0.62) * sb;
      const grindTilt = this.smoothGrindBal * 0.28 * this.grindBlend;
      this.applyBoneOffset(this.bones.leftArm, 0.12 * sb - kick * 0.35, 0.15 * sb, armLift + grindTilt);
      this.applyBoneOffset(this.bones.leftForeArm, 0, 0.25 * sb, 0.15 * sb);

      this.applyBoneOffset(this.bones.rightArm, -0.1 * sb + kick * 0.42, -0.15 * sb, -armLift + grindTilt);
      this.applyBoneOffset(this.bones.rightForeArm, 0, -0.25 * sb, -0.15 * sb);
    }

    // Parachute Dome overhead harness hold (arms raised cleanly beneath JELLY canopy, legs gently dangling!)
    if (this.parachuteBlend > 0.01) {
      const pb = this.parachuteBlend;
      const sway = Math.sin(performance.now() * 0.0042) * 0.12 * pb;

      this.applyBoneOffset(this.bones.spine1, -0.1 * pb, 0, 0);
      this.applyBoneOffset(this.bones.head, -0.18 * pb, 0, 0);

      // Raise both arms overhead to grip beneath JELLY's parachute dome
      this.applyBoneOffset(this.bones.leftArm, -0.35 * pb, 0.35 * pb, 1.45 * pb);
      this.applyBoneOffset(this.bones.leftForeArm, 0, 0.42 * pb, 0.28 * pb);
      this.applyBoneOffset(this.bones.rightArm, -0.35 * pb, -0.35 * pb, -1.45 * pb);
      this.applyBoneOffset(this.bones.rightForeArm, 0, -0.42 * pb, -0.28 * pb);

      // Relaxed dangling legs during glide
      this.applyBoneOffset(this.bones.leftUpLeg, -0.18 * pb + sway, 0, 0.06 * pb);
      this.applyBoneOffset(this.bones.leftLeg, 0.34 * pb, 0, 0);
      this.applyBoneOffset(this.bones.rightUpLeg, -0.22 * pb - sway, 0, -0.06 * pb);
      this.applyBoneOffset(this.bones.rightLeg, 0.42 * pb, 0, 0);
    }

    // ── 4. BONE-LOCKED JELLY VISCOELASTIC KNEE ARMOR VISIBILITY ──
    const showKneeArmor = input.armorOpacity > 0.02 && input.visible;
    for (let i = 0; i < this.kneeArmorPods.length; i++) {
      this.kneeArmorPods[i].visible = showKneeArmor;
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.mixer?.stopAllAction();
    this.mixer = null;
    if (this.model) {
      this.model.traverse((obj) => {
        const m = obj as THREE.Mesh;
        if (m.isMesh) {
          m.geometry?.dispose();
          const mats = Array.isArray(m.material) ? m.material : [m.material];
          for (const mat of mats) {
            if (mat && mat !== this.armorMat) {
              mat.dispose();
            }
          }
        }
      });
      this.modelPivot.remove(this.model);
      this.model = null;
    }
    for (const g of this.ownedGeos) g.dispose();
    for (const m of this.ownedMats) m.dispose();
    this.ownedGeos = [];
    this.ownedMats = [];
    this.kneeArmorPods = [];
  }
}
