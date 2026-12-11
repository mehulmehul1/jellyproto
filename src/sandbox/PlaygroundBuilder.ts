import * as THREE from 'three/webgpu';
import {
  Fn,
  float,
  vec3,
  uniform,
  uv,
  positionWorld,
  normalWorld,
  cameraPosition,
  sin,
  cos,
  abs,
  dot,
  pow,
  clamp,
  mix,
  normalize,
} from 'three/tsl';
import type RAPIER from '@dimforge/rapier3d-compat';

export type NedoStaticColliderSpec =
  | {
      kind: 'plane';
      normal: [number, number, number];
      offset: number;
      friction: number;
      label: string;
    }
  | {
      kind: 'box';
      center: [number, number, number];
      halfExtents: [number, number, number];
      rotation?: [number, number, number, number];
      friction: number;
      label: string;
    };

export interface PlaygroundZoneMarker {
  id: string;
  label: string;
  center: THREE.Vector3;
  radius: number;
}

export interface GrindRailSpec {
  id: string;
  label: string;
  start: THREE.Vector3;
  end: THREE.Vector3;
  radius: number;
}

export interface PlaygroundBuildResult {
  group: THREE.Group;
  nedoColliders: NedoStaticColliderSpec[];
  grindRails: GrindRailSpec[];
  zones: PlaygroundZoneMarker[];
  spawnPosition: THREE.Vector3;
  spawnYaw: number;
  rooftopPosition: THREE.Vector3;
  rooftopYaw: number;
  update: (dt: number, elapsed: number, jellyWorldPos: THREE.Vector3) => void;
  getZoneNameAt: (pos: THREE.Vector3) => string;
  dispose: () => void;
}

/**
 * Procedural crisp architectural greybox grid texture (zero external file dependencies).
 * Produces clean 1m minor / 4m major architectural lines with subtle concrete micro-grain.
 */
function createArchitecturalGridTexture(
  baseHex: string,
  minorHex: string,
  majorHex: string,
  accentHex?: string,
): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  // Subtle architectural concrete speckle
  ctx.fillStyle = 'rgba(255,255,255,0.024)';
  for (let i = 0; i < 900; i++) {
    const x = (i * 197 + 31) % size;
    const y = (i * 353 + 17) % size;
    ctx.fillRect(x, y, 2, 2);
  }

  // 4x4 minor grid (1m tiles when repeated at 0.25/m)
  const step = size / 4;
  ctx.strokeStyle = minorHex;
  ctx.lineWidth = 2;
  for (let i = 1; i < 4; i++) {
    const p = i * step;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, p);
    ctx.lineTo(size, p);
    ctx.stroke();
  }

  // Major 4m seam border
  ctx.strokeStyle = majorHex;
  ctx.lineWidth = 4;
  ctx.strokeRect(2, 2, size - 4, size - 4);

  // Optional subtle registration crosshairs at tile corners
  if (accentHex) {
    ctx.fillStyle = accentHex;
    ctx.fillRect(10, 10, 14, 3);
    ctx.fillRect(10, 10, 3, 14);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 8;
  return tex;
}

/**
 * Pure TSL reflective dark dusk water material for the Flooded Dark Pond Basin.
 * Reacts subtly to JELLY's overhead bioluminescent glow!
 */
function createDarkPondMaterial(): {
  material: THREE.MeshPhysicalNodeMaterial;
  uTime: any;
  uJellyPos: any;
} {
  const uTime: any = uniform(0);
  const uJellyPos: any = uniform(new THREE.Vector3(0, 3, 6));

  const mat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
  });

  const viewDir: any = cameraPosition.sub(positionWorld).normalize();
  const nDotV: any = abs(dot(viewDir, normalize(normalWorld)));
  const fresnel: any = pow(clamp(float(1.0).sub(nDotV), float(0.0), float(1.0)), float(3.0));

  const wp: any = positionWorld;
  const rippleA: any = sin(wp.x.mul(1.8).add(uTime.mul(1.4))).mul(cos(wp.z.mul(1.5).sub(uTime.mul(1.1))));
  const rippleB: any = sin(wp.x.mul(3.4).sub(wp.z.mul(2.9)).add(uTime.mul(2.1))).mul(0.5);
  const ripple: any = rippleA.add(rippleB).mul(0.5).add(0.5);

  // Subtle caustic shimmer under JELLY when gliding over the pond
  const dx: any = wp.x.sub(uJellyPos.x);
  const dz: any = wp.z.sub(uJellyPos.z);
  const distSq: any = dx.mul(dx).add(dz.mul(dz));
  const jellyGlow: any = float(1.0).div(distSq.mul(0.09).add(1.0));

  mat.metalnessNode = float(0.15);
  mat.roughnessNode = clamp(float(0.06).add(ripple.mul(0.06)), float(0.04), float(0.16));
  mat.clearcoatNode = float(1.0);
  mat.clearcoatRoughnessNode = float(0.04);

  mat.colorNode = mix(vec3(0.02, 0.05, 0.09), vec3(0.06, 0.14, 0.22), fresnel);
  mat.emissiveNode = Fn(() => {
    const duskReflect: any = vec3(0.08, 0.15, 0.24).mul(fresnel.mul(0.55).add(ripple.mul(0.08)));
    const bioBounce: any = vec3(0.24, 0.72, 0.92).mul(jellyGlow.mul(0.42));
    return duskReflect.add(bioBounce);
  })();
  mat.opacityNode = clamp(float(0.76).add(fresnel.mul(0.2)), float(0.72), float(0.95));

  return { material: mat, uTime, uJellyPos };
}

/**
 * Pure TSL dusk sky dome with deep indigo zenith and cool slate horizon.
 */
function createDuskSkyDome(): THREE.Mesh {
  const geo = new THREE.SphereGeometry(180, 32, 20);
  const mat = new THREE.MeshBasicNodeMaterial({
    side: THREE.BackSide,
    depthWrite: false,
  });

  mat.colorNode = Fn(() => {
    const dir: any = normalize(positionWorld);
    const h: any = clamp(dir.y.mul(0.5).add(0.5), float(0.0), float(1.0));
    const horizon: any = vec3(0.09, 0.12, 0.18);
    const midSky: any = vec3(0.04, 0.065, 0.115);
    const zenith: any = vec3(0.015, 0.025, 0.05);
    const band: any = mix(horizon, midSky, clamp(h.sub(0.45).mul(3.2), float(0.0), float(1.0)));
    return mix(band, zenith, clamp(h.sub(0.62).mul(2.6), float(0.0), float(1.0)));
  })();

  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = -10;
  return mesh;
}

/**
 * Builds the entire interconnected 7-zone architectural greybox test park in 1:1 SI meters,
 * registering synchronized static colliders in BOTH Rapier3D and `nedo-web-sim`.
 */
export function buildPlayground(
  rapier: typeof RAPIER,
  rapierWorld: RAPIER.World,
  scene: THREE.Scene,
): PlaygroundBuildResult {
  const group = new THREE.Group();
  const nedoColliders: NedoStaticColliderSpec[] = [];
  const grindRails: GrindRailSpec[] = [];
  const disposableGeos: THREE.BufferGeometry[] = [];
  const disposableMats: THREE.Material[] = [];
  const disposableTex: THREE.Texture[] = [];

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    disposableGeos.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    disposableMats.push(m);
    return m;
  };
  const trackTex = <T extends THREE.Texture>(t: T): T => {
    disposableTex.push(t);
    return t;
  };

  // ── SHARED PROCEDURAL ARCHITECTURAL MATERIALS ──
  const floorTex = trackTex(createArchitecturalGridTexture('#2a303a', '#353d4a', '#495465', '#67778f'));
  const rampTex = trackTex(createArchitecturalGridTexture('#323946', '#40495a', '#5b687e', '#e5a34d'));
  const wallTex = trackTex(createArchitecturalGridTexture('#232831', '#2d3440', '#3d4656'));
  const wetWallTex = trackTex(createArchitecturalGridTexture('#1c222b', '#262f3b', '#344152', '#4da9c9'));

  const makeBoxMat = (
    baseTex: THREE.CanvasTexture,
    rx: number,
    ry: number,
    roughness: number,
    metalness = 0.08,
  ) => {
    const t = trackTex(baseTex.clone());
    t.needsUpdate = true;
    t.repeat.set(Math.max(1, rx / 4), Math.max(1, ry / 4));
    return trackMat(
      new THREE.MeshStandardMaterial({
        map: t,
        roughness,
        metalness,
      }),
    );
  };

  const hazardAmberMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#d99138',
      roughness: 0.42,
      metalness: 0.15,
      emissive: '#381e06',
    }),
  );
  const darkSteelMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#202630',
      roughness: 0.36,
      metalness: 0.82,
    }),
  );
  const brightSteelMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#6b7788',
      roughness: 0.28,
      metalness: 0.88,
    }),
  );
  const concreteCapMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#465060',
      roughness: 0.72,
      metalness: 0.06,
    }),
  );
  const wetConcreteMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: wetWallTex,
      roughness: 0.22,
      metalness: 0.14,
    }),
  );
  const glassPaneMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#9fd8ee',
      roughness: 0.08,
      metalness: 0.05,
      transparent: true,
      opacity: 0.34,
      clearcoat: 1.0,
      side: THREE.DoubleSide,
    }),
  );
  const redEmissiveMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#ff3b4f',
      emissive: '#ff243c',
      emissiveIntensity: 2.2,
      roughness: 0.2,
    }),
  );
  const cyanEmissiveMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#6ce8ff',
      emissive: '#32c8ff',
      emissiveIntensity: 1.8,
      roughness: 0.2,
    }),
  );

  // Helper: add a synced visual box + Rapier static cuboid + optional NeDO static box collider
  const addSolidBox = (
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    options: {
      material?: THREE.Material;
      tex?: THREE.CanvasTexture;
      roughness?: number;
      rotEuler?: [number, number, number];
      registerNedo?: boolean;
      friction?: number;
      label?: string;
      castShadow?: boolean;
    } = {},
  ): THREE.Mesh => {
    const geo = trackGeo(new THREE.BoxGeometry(sx, sy, sz));
    const mat =
      options.material ??
      makeBoxMat(
        options.tex ?? floorTex,
        Math.max(sx, sz),
        Math.max(sy, Math.min(sx, sz)),
        options.roughness ?? 0.78,
      );
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(cx, cy, cz);
    const quat = new THREE.Quaternion();
    if (options.rotEuler) {
      mesh.rotation.set(options.rotEuler[0], options.rotEuler[1], options.rotEuler[2]);
      quat.setFromEuler(mesh.rotation);
    }
    mesh.receiveShadow = true;
    mesh.castShadow = options.castShadow ?? false;
    group.add(mesh);

    const desc = rapier.ColliderDesc.cuboid(sx * 0.5, sy * 0.5, sz * 0.5)
      .setTranslation(cx, cy, cz)
      .setRotation({ x: quat.x, y: quat.y, z: quat.z, w: quat.w })
      .setFriction(options.friction ?? 0.7);
    rapierWorld.createCollider(desc);

    if (options.registerNedo !== false) {
      nedoColliders.push({
        kind: 'box',
        center: [cx, cy, cz],
        halfExtents: [sx * 0.5, sy * 0.5, sz * 0.5],
        rotation: options.rotEuler ? [quat.x, quat.y, quat.z, quat.w] : undefined,
        friction: options.friction ?? 0.55,
        label: options.label ?? 'park-box',
      });
    }
    return mesh;
  };

  // Helper: add an inclined ramp slab connecting (x, yStart, zStart) -> (x, yEnd, zEnd)
  const addRampSlab = (
    cx: number,
    width: number,
    yStart: number,
    zStart: number,
    yEnd: number,
    zEnd: number,
    thickness: number,
    label: string,
    tex = rampTex,
  ) => {
    const dy = yEnd - yStart;
    const dz = zEnd - zStart;
    const len = Math.hypot(dy, dz);
    const pitchX = -Math.atan2(dy, dz); // positive Z is forward; downward slope toward +Z has positive pitch around X
    const midY = (yStart + yEnd) * 0.5;
    const midZ = (zStart + zEnd) * 0.5;
    // Offset slab center downward along its normal so top surface hits (yStart, zStart) -> (yEnd, zEnd) cleanly!
    const ny = Math.cos(pitchX);
    const nz = Math.sin(pitchX);
    const centerY = midY - ny * (thickness * 0.5);
    const centerZ = midZ - nz * (thickness * 0.5);

    return addSolidBox(cx, centerY, centerZ, width, thickness, len, {
      tex,
      roughness: 0.62,
      rotEuler: [pitchX, 0, 0],
      friction: 0.45,
      label,
      castShadow: true,
    });
  };

  // ── DUSK SKY & ATMOSPHERE ──
  group.add(createDuskSkyDome());
  scene.fog = new THREE.FogExp2('#0d1320', 0.0115);

  const hemiLight = new THREE.HemisphereLight('#6f95c9', '#191f2a', 0.72);
  group.add(hemiLight);

  const moonKeyLight = new THREE.DirectionalLight('#b9d4ff', 1.35);
  moonKeyLight.position.set(28, 42, 18);
  moonKeyLight.castShadow = true;
  moonKeyLight.shadow.mapSize.set(2048, 2048);
  moonKeyLight.shadow.camera.near = 5;
  moonKeyLight.shadow.camera.far = 115;
  const d = 44;
  moonKeyLight.shadow.camera.left = -d;
  moonKeyLight.shadow.camera.right = d;
  moonKeyLight.shadow.camera.top = d;
  moonKeyLight.shadow.camera.bottom = -d;
  moonKeyLight.shadow.bias = -0.0005;
  moonKeyLight.shadow.normalBias = 0.03;
  group.add(moonKeyLight);

  const warmRimLight = new THREE.DirectionalLight('#ffb978', 0.48);
  warmRimLight.position.set(-32, 18, -28);
  group.add(warmRimLight);

  // ── MAIN COURTYARD FLOOR (Surrounding the sunken pond basin at y = 0) ──
  // Register infinite NeDO floor plane at y = -0.85 (pond floor) and courtyard slabs at y = 0
  nedoColliders.push({
    kind: 'plane',
    normal: [0, 1, 0],
    offset: -0.85,
    friction: 0.55,
    label: 'basin-datum-plane',
  });

  // Ground slabs leaving a cutout for Zone 3 Pond Basin: x in [-9, 13], z in [2, 11]
  // North ground (under terrace & ramps)
  addSolidBox(0, -0.5, -24, 96, 1.0, 52, { tex: floorTex, label: 'ground-north' });
  // South courtyard (spawn & Wet Lab Corner)
  addSolidBox(0, -0.5, 23.5, 96, 1.0, 25, { tex: floorTex, label: 'ground-south' });
  // West courtyard beside pond (Zone 5 Gate & Zone 6 Wet Wall)
  addSolidBox(-28.5, -0.5, 6.5, 39, 1.0, 9, { tex: floorTex, label: 'ground-west' });
  // East courtyard beside pond (Zone 4 Watcher's Alley)
  addSolidBox(30.5, -0.5, 6.5, 35, 1.0, 9, { tex: floorTex, label: 'ground-east' });

  // Outer perimeter low concrete retaining curbs + dark twilight silhouettes (keeps horizon open!)
  const perimeterWalls: Array<[number, number, number, number, number, number]> = [
    [0, 1.5, -48, 96, 3, 1.2],
    [0, 1.5, 35, 96, 3, 1.2],
    [-47, 1.5, -6.5, 1.2, 3, 84],
    [47, 1.5, -6.5, 1.2, 3, 84],
  ];
  for (let i = 0; i < perimeterWalls.length; i++) {
    const [x, y, z, sx, sy, sz] = perimeterWalls[i];
    addSolidBox(x, y, z, sx, sy, sz, {
      tex: wallTex,
      roughness: 0.86,
      registerNedo: false,
      label: `perimeter-${i}`,
    });
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // ZONE 1: 12m ROOFTOP TERRACE (x in [-11, 13], z in [-36, -18], top y = 12.0)
  // ═══════════════════════════════════════════════════════════════════════════
  addSolidBox(1, 6.0, -27, 24, 12.0, 18, {
    tex: wallTex,
    roughness: 0.78,
    label: 'rooftop-terrace-block',
    castShadow: true,
  });
  // Crisp rooftop surface deck inlay + amber drop-off hazard strip along z = -18
  addSolidBox(1, 12.04, -27, 23.6, 0.08, 17.6, {
    tex: floorTex,
    roughness: 0.72,
    registerNedo: false,
    label: 'rooftop-deck-inlay',
  });
  // Drop-off edge curb (low enough to walk/skate straight off or grind along for 12m Parachute Drop!)
  const dropCurb = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(10.5, 0.14, 0.45)), hazardAmberMat);
  dropCurb.position.set(-5.7, 12.11, -18.22);
  group.add(dropCurb);
  grindRails.push({
    id: 'rooftop-drop-ledge',
    label: '12m Rooftop Ledge',
    start: new THREE.Vector3(-10.8, 12.18, -18.22),
    end: new THREE.Vector3(-0.5, 12.18, -18.22),
    radius: 0.24,
  });

  // Rooftop safety side parapets (back & east side, leaving drop-off + ramp + stairs open!)
  addSolidBox(1, 12.6, -35.75, 24, 1.2, 0.5, { tex: wallTex, label: 'rooftop-parapet-back' });
  addSolidBox(12.75, 12.6, -27, 0.5, 1.2, 18, { tex: wallTex, label: 'rooftop-parapet-east' });
  addSolidBox(-10.75, 12.6, -23.5, 0.5, 1.2, 11, { tex: wallTex, label: 'rooftop-parapet-west' });

  // Wrap-around climbable/skateable Ascent Ramp up to the 12m Rooftop (West side of Terrace!)
  // Segment A: y=0 (z=+2) -> y=6 (z=-20) along x=-13.8
  addRampSlab(-13.8, 4.8, 0.0, 2.0, 6.0, -20.0, 0.5, 'ascent-ramp-lower', rampTex);
  // Mid-level landing at y=6.0 (x in [-16.2, -11.4], z in [-25, -20])
  addSolidBox(-13.8, 3.0, -22.5, 4.8, 6.0, 5.0, { tex: wallTex, label: 'ascent-mid-landing' });
  // Segment B: y=6.0 (z=-25) -> y=12.0 (z=-42) turning right onto terrace back-west bridge
  addRampSlab(-13.8, 4.8, 6.0, -25.0, 12.0, -42.0, 0.5, 'ascent-ramp-upper', rampTex);
  // Upper bridge landing at y=12.0 connecting ramp top into Rooftop Terrace (x in [-16.2, -11.0], z in [-45, -30])
  addSolidBox(-13.6, 11.75, -38.5, 5.2, 0.5, 13.0, { tex: floorTex, label: 'ascent-top-bridge' });
  addSolidBox(-11.2, 11.75, -33.0, 3.6, 0.5, 5.5, { tex: floorTex, label: 'ascent-terrace-entry' });

  // Warm architectural rooftop beacon lamp so the 12m drop reads vividly from spawn
  const roofLight = new THREE.PointLight('#ffbe78', 18, 26, 1.6);
  roofLight.position.set(-4, 15.2, -20);
  group.add(roofLight);

  const roofPole = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.08, 0.1, 3.4, 10)), darkSteelMat);
  roofPole.position.set(-10.2, 13.7, -18.6);
  group.add(roofPole);
  const roofFixture = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.9, 0.14, 0.36)), hazardAmberMat);
  roofFixture.position.set(-9.8, 15.35, -18.6);
  group.add(roofFixture);

  // ═══════════════════════════════════════════════════════════════════════════
  // ZONE 2: STEEP DOWNHILL SKATE RAMP + PARALLEL STAIR SET (z in [-18, +2])
  // ═══════════════════════════════════════════════════════════════════════════
  // Main Steep Downhill Skate Ramp (x in [-3.5, +6.5], width=10m, y=12.0 at z=-18 -> y=0.2 at z=+1.5)
  addRampSlab(1.5, 10.0, 12.0, -18.0, 0.18, 1.5, 0.65, 'downhill-skate-ramp', rampTex);
  // Smooth run-out transition apron into pond edge
  addRampSlab(1.5, 10.0, 0.18, 1.5, -0.35, 4.0, 0.4, 'downhill-apron', rampTex);

  // Under-ramp solid concrete plinth tucked strictly below the upper ramp deck (z in [-18, -12], ramp y >= 8.3m)
  addSolidBox(1.5, 3.0, -15.0, 9.6, 6.0, 6.0, {
    tex: wallTex,
    registerNedo: false,
    label: 'ramp-support-core',
  });

  // Grindable steel coping rails flanking the downhill skate ramp
  const addRampCoping = (xPos: number, id: string, label: string) => {
    const dy = -11.82;
    const dz = 19.5;
    const len = Math.hypot(dy, dz);
    const pitchX = -Math.atan2(dy, dz);
    const rail = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.24, 0.28, len)), brightSteelMat);
    rail.position.set(xPos, 6.24, -8.25);
    rail.rotation.x = pitchX;
    group.add(rail);
    grindRails.push({
      id,
      label,
      start: new THREE.Vector3(xPos, 12.32, -18.0),
      end: new THREE.Vector3(xPos, 0.5, 1.5),
      radius: 0.16,
    });
  };
  addRampCoping(-3.55, 'ramp-coping-west', 'Downhill West Coping');
  addRampCoping(6.55, 'ramp-coping-east', 'Downhill East Coping');

  // Parallel Stair-Set Steel Handrail (x = +12.15, grindable all the way down the 40-step stairs!)
  {
    const dy = -12.0;
    const dz = 20.0;
    const len = Math.hypot(dy, dz);
    const pitchX = -Math.atan2(dy, dz);
    const stairRailBar = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.045, 0.045, len, 10)),
      brightSteelMat,
    );
    stairRailBar.rotation.x = Math.PI / 2 + pitchX;
    stairRailBar.position.set(12.15, 6.72, -8.0);
    group.add(stairRailBar);
    for (let p = 0; p < 5; p++) {
      const t = p / 4;
      const py = 12.0 * (1 - t);
      const pz = -17.6 + t * 19.2;
      const post = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.035, 0.035, 0.74, 8)), darkSteelMat);
      post.position.set(12.15, py + 0.37, pz);
      group.add(post);
    }
    grindRails.push({
      id: 'stair-handrail',
      label: 'Stair Set Handrail',
      start: new THREE.Vector3(12.15, 12.72, -18.0),
      end: new THREE.Vector3(12.15, 0.72, 2.0),
      radius: 0.12,
    });
  }

  // Courtyard Warm-Up Flatbar Rail & Concrete Ledge right ahead of Spawn (z = 12.4)
  {
    const flatRail = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.045, 0.045, 7.6, 12)), brightSteelMat);
    flatRail.rotation.z = Math.PI / 2;
    flatRail.position.set(3.2, 0.56, 12.6);
    group.add(flatRail);
    for (const px of [-0.2, 3.2, 6.6]) {
      const leg = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.08, 0.56, 0.08)), darkSteelMat);
      leg.position.set(px, 0.28, 12.6);
      group.add(leg);
      const foot = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.32, 0.04, 0.32)), darkSteelMat);
      foot.position.set(px, 0.02, 12.6);
      group.add(foot);
    }
    // Thin Rapier collider under the rail bar so it feels solid
    rapierWorld.createCollider(rapier.ColliderDesc.cuboid(3.8, 0.06, 0.06).setTranslation(3.2, 0.54, 12.6));
    grindRails.push({
      id: 'courtyard-flatbar',
      label: 'Courtyard Flatbar',
      start: new THREE.Vector3(-0.6, 0.58, 12.6),
      end: new THREE.Vector3(7.0, 0.58, 12.6),
      radius: 0.12,
    });

    // Concrete Street Skate Ledge with steel coping edge beside spawn (x in [8.5, 14.5], z = 14.2)
    addSolidBox(11.5, 0.28, 14.2, 6.0, 0.56, 1.35, {
      tex: floorTex,
      roughness: 0.68,
      label: 'courtyard-skate-ledge',
    });
    const coping = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(6.02, 0.06, 0.08)), hazardAmberMat);
    coping.position.set(11.5, 0.57, 13.55);
    group.add(coping);
    grindRails.push({
      id: 'courtyard-ledge',
      label: 'Courtyard Curb Ledge',
      start: new THREE.Vector3(8.5, 0.59, 13.55),
      end: new THREE.Vector3(14.5, 0.59, 13.55),
      radius: 0.16,
    });
  }

  // Parallel Architectural Stair Set (x in [+7.0, +12.5], 40 crisp steps from y=0 to y=12)
  const stepCount = 40;
  const stepRise = 12.0 / stepCount; // 0.30m (smoothly climbable with Rapier autostepMaxHeight=0.45)
  const stepTread = 20.0 / stepCount; // 0.50m
  const stairStepGeo = trackGeo(new THREE.BoxGeometry(5.2, stepRise, stepTread + 0.04));
  const stairInst = new THREE.InstancedMesh(stairStepGeo, concreteCapMat, stepCount);
  stairInst.receiveShadow = true;
  stairInst.castShadow = true;
  const dummy = new THREE.Object3D();
  for (let i = 0; i < stepCount; i++) {
    const topY = 12.0 - i * stepRise;
    const zCenter = -18.0 + (i + 0.5) * stepTread;
    const yCenter = topY - stepRise * 0.5;
    dummy.position.set(9.6, yCenter, zCenter);
    dummy.updateMatrix();
    stairInst.setMatrixAt(i, dummy.matrix);

    // Individual Rapier step collider for authentic stair-stepping & skateboard bump feel!
    const stepDesc = rapier.ColliderDesc.cuboid(2.6, stepRise * 0.5, stepTread * 0.52)
      .setTranslation(9.6, yCenter, zCenter)
      .setFriction(0.65);
    rapierWorld.createCollider(stepDesc);
  }
  stairInst.instanceMatrix.needsUpdate = true;
  group.add(stairInst);

  // Smooth sloped collision proxy in NeDO for the stair set so JELLY glides cleanly over stairs
  nedoColliders.push({
    kind: 'box',
    center: [9.6, 5.75, -8.0],
    halfExtents: [2.6, 0.4, Math.hypot(12, 20) * 0.5],
    rotation: (() => {
      const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.atan2(12, 20), 0, 0));
      return [q.x, q.y, q.z, q.w] as [number, number, number, number];
    })(),
    friction: 0.55,
    label: 'stair-set-proxy',
  });

  // Solid concrete flank under stair set
  addSolidBox(9.6, 3.0, -11.5, 5.1, 6.0, 12.0, {
    tex: wallTex,
    registerNedo: false,
    label: 'stair-support-core',
  });

  // ═══════════════════════════════════════════════════════════════════════════
  // ZONE 3: FLOODED DARK POND BASIN (x in [-9, +13], z in [+2, +11])
  // ═══════════════════════════════════════════════════════════════════════════
  // Basin floor at y = -0.85m
  addSolidBox(2, -1.15, 6.5, 22, 0.6, 9, {
    tex: wetWallTex,
    roughness: 0.32,
    registerNedo: false,
    label: 'pond-basin-floor',
  });
  // Gentle skate-out ramp on the south & east edges of the pond basin so you roll smoothly out!
  addRampSlab(2, 22, -0.85, 8.8, 0.0, 11.2, 0.35, 'pond-exit-south', wetWallTex);
  addRampSlab(2, 22, 0.0, 1.8, -0.85, 4.2, 0.35, 'pond-entry-north', wetWallTex);

  // Reflective TSL dark water surface at y = -0.18m
  const pondWater = createDarkPondMaterial();
  const pondMesh = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(21.8, 8.8, 1, 1)), pondWater.material);
  pondMesh.rotation.x = -Math.PI / 2;
  pondMesh.position.set(2, -0.18, 6.5);
  pondMesh.renderOrder = 4;
  group.add(pondMesh);
  disposableMats.push(pondWater.material);

  const pondLight = new THREE.PointLight('#42a8e8', 12, 20, 1.7);
  pondLight.position.set(2, 2.2, 6.5);
  group.add(pondLight);

  // ═══════════════════════════════════════════════════════════════════════════
  // ZONE 4: WATCHER'S ALLEY (x in [+16, +26], z in [-24, +10])
  // Narrow corridor + sweeping volumetric spotlight cone + rotating CCTV + armed guard capsule
  // ═══════════════════════════════════════════════════════════════════════════
  // West & East alley walls (leaving open north/south entrances!)
  addSolidBox(16.2, 4.0, -7.0, 0.7, 8.0, 32.0, { tex: wallTex, label: 'alley-wall-west' });
  addSolidBox(25.2, 4.0, -7.0, 0.7, 8.0, 32.0, { tex: wallTex, label: 'alley-wall-east' });
  // Overhead steel gantry cross-beams
  for (const bz of [-16, -4, 4]) {
    const beam = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(9.4, 0.45, 0.5)), darkSteelMat);
    beam.position.set(20.7, 7.6, bz);
    group.add(beam);
  }

  // 4A. Sweeping Volumetric Spotlight Rig
  const spotRig = new THREE.Group();
  spotRig.position.set(20.7, 7.3, -4.0);
  group.add(spotRig);

  const spotHousing = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.24, 0.34, 0.55, 14)), darkSteelMat);
  spotHousing.position.set(0, -0.2, 0);
  spotRig.add(spotHousing);

  const spotConeGeo = trackGeo(new THREE.ConeGeometry(2.8, 8.2, 28, 1, true));
  spotConeGeo.translate(0, -4.1, 0);
  const spotConeMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: '#ffdf9e',
      transparent: true,
      opacity: 0.13,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    }),
  );
  const spotConeMesh = new THREE.Mesh(spotConeGeo, spotConeMat);
  spotRig.add(spotConeMesh);

  const alleySpot = new THREE.SpotLight('#ffe0a6', 45, 22, Math.PI * 0.2, 0.55, 1.5);
  alleySpot.position.set(0, -0.1, 0);
  const alleySpotTarget = new THREE.Object3D();
  alleySpotTarget.position.set(0, -7.3, 0);
  spotRig.add(alleySpotTarget);
  alleySpot.target = alleySpotTarget;
  spotRig.add(alleySpot);

  // 4B. Rotating CCTV Camera + Scanning Frustum
  const cctvPivot = new THREE.Group();
  cctvPivot.position.set(16.75, 5.2, 3.8);
  group.add(cctvPivot);

  const cctvArm = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.55, 0.12, 0.12)), brightSteelMat);
  cctvArm.position.set(0.22, 0, 0);
  cctvPivot.add(cctvArm);

  const cctvHead = new THREE.Group();
  cctvHead.position.set(0.52, -0.05, 0);
  cctvPivot.add(cctvHead);

  const cctvBody = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.26, 0.2, 0.48)), darkSteelMat);
  cctvHead.add(cctvBody);
  const cctvLens = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.06, 0.07, 0.12, 12)), brightSteelMat);
  cctvLens.rotation.x = Math.PI / 2;
  cctvLens.position.set(0, 0, -0.26);
  cctvHead.add(cctvLens);
  const cctvLed = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.035, 8, 8)), redEmissiveMat);
  cctvLed.position.set(0.08, 0.06, -0.24);
  cctvHead.add(cctvLed);

  // Translucent CCTV scan frustum cone
  const frustumGeo = trackGeo(new THREE.ConeGeometry(2.1, 6.8, 4, 1, true));
  frustumGeo.rotateX(Math.PI / 2);
  frustumGeo.translate(0, 0, -3.65);
  const frustumMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: '#ff6452',
      transparent: true,
      opacity: 0.08,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
  );
  const frustumWire = new THREE.LineSegments(
    trackGeo(new THREE.EdgesGeometry(frustumGeo)),
    trackMat(new THREE.LineBasicMaterial({ color: '#ff6d59', transparent: true, opacity: 0.42 })),
  );
  cctvHead.add(new THREE.Mesh(frustumGeo, frustumMat));
  cctvHead.add(frustumWire);

  // 4C. Static "Armed Guard" Multi-Part Capsule + Red Laser Sight (Step 3 placeholder)
  const guardGroup = new THREE.Group();
  guardGroup.position.set(22.4, 0, -14.5);
  guardGroup.rotation.y = -0.35;
  group.add(guardGroup);

  const guardArmorMat = trackMat(new THREE.MeshStandardMaterial({ color: '#2b323e', roughness: 0.55, metalness: 0.35 }));
  const guardTorso = new THREE.Mesh(trackGeo(new THREE.CapsuleGeometry(0.32, 0.9, 8, 16)), guardArmorMat);
  guardTorso.position.set(0, 0.92, 0);
  guardGroup.add(guardTorso);
  const guardHelm = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.22, 16, 12)), darkSteelMat);
  guardHelm.position.set(0, 1.62, 0);
  guardGroup.add(guardHelm);
  const guardVisor = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.28, 0.09, 0.14)), redEmissiveMat);
  guardVisor.position.set(0, 1.63, 0.16);
  guardGroup.add(guardVisor);
  const guardRifle = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.08, 0.12, 0.95)), darkSteelMat);
  guardRifle.position.set(0.28, 1.24, 0.42);
  guardGroup.add(guardRifle);

  // Crisp red laser sight beam
  const laserLen = 8.4;
  const laserBeam = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.008, 0.008, laserLen, 6)),
    redEmissiveMat,
  );
  laserBeam.rotation.x = Math.PI / 2;
  laserBeam.position.set(0.28, 1.24, 0.9 + laserLen * 0.5);
  guardGroup.add(laserBeam);

  // Sync guard collision cylinder in Rapier
  rapierWorld.createCollider(
    rapier.ColliderDesc.capsule(0.5, 0.36).setTranslation(22.4, 0.9, -14.5),
  );

  // ═══════════════════════════════════════════════════════════════════════════
  // ZONE 5: LOCKED LAB GATE + JUNCTION BOX + ACOUSTIC GLASS PANE (x in [-25, -15], z ~ +3)
  // ═══════════════════════════════════════════════════════════════════════════
  // Flanking concrete piers
  addSolidBox(-16.2, 2.2, 2.5, 1.2, 4.4, 1.0, { tex: wallTex, label: 'lab-gate-pier-east' });
  addSolidBox(-24.8, 2.2, 2.5, 1.2, 4.4, 1.0, { tex: wallTex, label: 'lab-gate-pier-west' });
  addSolidBox(-20.5, 4.0, 2.5, 9.8, 0.8, 1.0, { tex: wallTex, label: 'lab-gate-lintel' });

  // Locked Steel Slatted Lab Gate (x in [-21.2, -17.0])
  addSolidBox(-19.1, 1.8, 2.5, 4.2, 3.6, 0.18, {
    material: darkSteelMat,
    label: 'locked-lab-gate',
  });
  for (let i = 0; i < 6; i++) {
    const bar = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.1, 3.4, 0.24)), brightSteelMat);
    bar.position.set(-20.8 + i * 0.68, 1.8, 2.5);
    group.add(bar);
  }
  const lockLed = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.24, 0.34, 0.12)), redEmissiveMat);
  lockLed.position.set(-16.85, 1.48, 3.02);
  group.add(lockLed);

  // Wall-Mounted Electrical Junction Box (Step 3 circuit placeholder)
  const jBox = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.62, 0.82, 0.28)), darkSteelMat);
  jBox.position.set(-15.75, 1.55, 3.12);
  group.add(jBox);
  const jIndicator = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.36, 0.08, 0.04)), hazardAmberMat);
  jIndicator.position.set(-15.75, 1.78, 3.27);
  group.add(jIndicator);
  const jConduit = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.035, 0.035, 2.6, 8)), brightSteelMat);
  jConduit.position.set(-15.9, 2.9, 3.06);
  group.add(jConduit);

  // Reinforced Glass Pane beside the gate (x in [-24.2, -21.2], Step 3 acoustic test placeholder)
  addSolidBox(-22.7, 1.8, 2.5, 2.9, 3.5, 0.1, {
    material: glassPaneMat,
    label: 'lab-acoustic-glass',
  });
  const gateLight = new THREE.PointLight('#ff9860', 8, 14, 1.7);
  gateLight.position.set(-19.5, 3.4, 4.4);
  group.add(gateLight);

  // ═══════════════════════════════════════════════════════════════════════════
  // ZONE 6: WET CONCRETE WALL + LOOPING PATROL DUMMY ON HIDDEN SIDE (x ~ -21, z in [-22, -7])
  // ═══════════════════════════════════════════════════════════════════════════
  addSolidBox(-21.0, 2.3, -14.5, 0.55, 4.6, 15.0, {
    material: wetConcreteMat,
    label: 'wet-concrete-wall',
    castShadow: true,
  });
  // Base wet puddle strip along the wall foot
  const wetStrip = new THREE.Mesh(
    trackGeo(new THREE.PlaneGeometry(2.6, 14.6)),
    trackMat(
      new THREE.MeshPhysicalMaterial({
        color: '#172330',
        roughness: 0.08,
        metalness: 0.15,
        clearcoat: 1.0,
      }),
    ),
  );
  wetStrip.rotation.x = -Math.PI / 2;
  wetStrip.position.set(-19.6, 0.02, -14.5);
  group.add(wetStrip);

  // Looping Patrol Dummy walking on the hidden west side (x = -23.4, z oscillating [-20.5 .. -8.5])
  const patrolGroup = new THREE.Group();
  patrolGroup.position.set(-23.4, 0, -14.5);
  group.add(patrolGroup);

  const patrolBody = new THREE.Mesh(trackGeo(new THREE.CapsuleGeometry(0.28, 0.88, 8, 14)), guardArmorMat);
  patrolBody.position.set(0, 0.88, 0);
  patrolGroup.add(patrolBody);
  const patrolHead = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.2, 14, 10)), brightSteelMat);
  patrolHead.position.set(0, 1.56, 0);
  patrolGroup.add(patrolHead);
  const patrolBeacon = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.18, 0.08, 0.24)), hazardAmberMat);
  patrolBeacon.position.set(0, 1.32, 0.24);
  patrolGroup.add(patrolBeacon);

  // ═══════════════════════════════════════════════════════════════════════════
  // ZONE 7: WET LAB CORNER (Table + Bioluminescent Glass Tank near Spawn)
  // ═══════════════════════════════════════════════════════════════════════════
  // Workbench tabletop + 4 legs at (-6.8, y, 13.0)
  addSolidBox(-6.8, 0.92, 13.0, 3.2, 0.1, 1.35, {
    material: brightSteelMat,
    label: 'wet-lab-table-top',
  });
  for (const [lx, lz] of [
    [-8.2, 12.45],
    [-5.4, 12.45],
    [-8.2, 13.55],
    [-5.4, 13.55],
  ]) {
    const leg = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.1, 0.9, 0.1)), darkSteelMat);
    leg.position.set(lx, 0.45, lz);
    group.add(leg);
  }

  // Specimen Glass Tank on table (-7.3, 1.55, 13.0)
  addSolidBox(-7.3, 1.55, 13.0, 1.45, 1.12, 0.92, {
    material: glassPaneMat,
    label: 'wet-lab-glass-tank',
  });
  // Tank frame rims
  const tankBase = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.5, 0.08, 0.96)), darkSteelMat);
  tankBase.position.set(-7.3, 1.0, 13.0);
  group.add(tankBase);
  const tankTop = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.5, 0.06, 0.96)), darkSteelMat);
  tankTop.position.set(-7.3, 2.12, 13.0);
  group.add(tankTop);

  // Subtle glowing water fill inside tank
  const tankLiquid = new THREE.Mesh(
    trackGeo(new THREE.BoxGeometry(1.36, 0.88, 0.84)),
    trackMat(
      new THREE.MeshStandardMaterial({
        color: '#1b6d8f',
        emissive: '#145a7d',
        emissiveIntensity: 0.75,
        transparent: true,
        opacity: 0.42,
        roughness: 0.15,
      }),
    ),
  );
  tankLiquid.position.set(-7.3, 1.48, 13.0);
  group.add(tankLiquid);

  // Lab instruments (monitor + flask cylinder) on the right side of the bench
  const monitor = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.7, 0.44, 0.06)), darkSteelMat);
  monitor.position.set(-5.8, 1.24, 12.75);
  monitor.rotation.y = -0.25;
  group.add(monitor);
  const screenGlow = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.62, 0.36)), cyanEmissiveMat);
  screenGlow.position.set(-5.79, 1.24, 12.79);
  screenGlow.rotation.y = -0.25;
  group.add(screenGlow);

  const labLight = new THREE.PointLight('#64d8ff', 10, 14, 1.6);
  labLight.position.set(-7.1, 2.5, 13.2);
  group.add(labLight);

  scene.add(group);

  // ── NAMED ZONE PROBES (for clean HUD location context) ──
  const zones: PlaygroundZoneMarker[] = [
    { id: 'rooftop', label: '12m Rooftop Terrace', center: new THREE.Vector3(1, 12, -27), radius: 14 },
    { id: 'ramp', label: 'Downhill Skate Ramp', center: new THREE.Vector3(4, 6, -8), radius: 12 },
    { id: 'pond', label: 'Flooded Pond Basin', center: new THREE.Vector3(2, 0, 6.5), radius: 10 },
    { id: 'alley', label: "Watcher's Alley", center: new THREE.Vector3(20.7, 1, -6), radius: 14 },
    { id: 'gate', label: 'Locked Lab Gate', center: new THREE.Vector3(-19.5, 1, 3), radius: 7.5 },
    { id: 'wetwall', label: 'Wet Concrete Wall', center: new THREE.Vector3(-20, 1, -14.5), radius: 9 },
    { id: 'wetlab', label: 'Wet Lab Corner', center: new THREE.Vector3(-6.8, 1, 13.5), radius: 7 },
  ];

  const getZoneNameAt = (pos: THREE.Vector3): string => {
    if (pos.y > 9.5 && pos.z < -15) return '12m Rooftop Terrace';
    let best = 'Central Courtyard';
    let bestScore = Infinity;
    for (const z of zones) {
      const dx = pos.x - z.center.x;
      const dz = pos.z - z.center.z;
      const dy = (pos.y - z.center.y) * 1.6;
      const d = Math.hypot(dx, dy, dz);
      if (d < z.radius && d < bestScore) {
        bestScore = d;
        best = z.label;
      }
    }
    return best;
  };

  const update = (_dt: number, elapsed: number, jellyWorldPos: THREE.Vector3) => {
    // 1. Dark Pond ripples + live overhead JELLY bioluminescent reflection
    pondWater.uTime.value = elapsed;
    pondWater.uJellyPos.value.copy(jellyWorldPos);

    // 2. Watcher's Alley sweeping volumetric spotlight
    spotRig.rotation.z = Math.sin(elapsed * 0.72) * 0.42;
    spotRig.rotation.x = Math.cos(elapsed * 0.48) * 0.16;

    // 3. Rotating CCTV camera frustum
    cctvHead.rotation.y = -Math.PI * 0.38 + Math.sin(elapsed * 0.62) * 0.68;
    cctvHead.rotation.x = -0.34;

    // 4. Looping patrol dummy pacing along the hidden side of the Wet Concrete Wall
    const patrolPhase = (elapsed * 0.32) % 2;
    const pingPong = patrolPhase < 1 ? patrolPhase : 2 - patrolPhase;
    const pz = -20.5 + pingPong * 12.0;
    patrolGroup.position.z = pz;
    patrolGroup.rotation.y = patrolPhase < 1 ? 0 : Math.PI;
    patrolGroup.position.y = Math.abs(Math.sin(elapsed * 5.2)) * 0.045;
  };

  const dispose = () => {
    scene.remove(group);
    for (const g of disposableGeos) g.dispose();
    for (const m of disposableMats) m.dispose();
    for (const t of disposableTex) t.dispose();
  };

  return {
    group,
    nedoColliders,
    grindRails,
    zones,
    spawnPosition: new THREE.Vector3(0, 0.05, 16.0),
    spawnYaw: 0, // Facing -Z straight toward Pond, Downhill Ramp & 12m Rooftop Terrace!
    rooftopPosition: new THREE.Vector3(-2.5, 12.15, -22.5),
    rooftopYaw: Math.PI, // Facing +Z right down the Downhill Ramp & 12m Drop-Off Ledge!
    update,
    getZoneNameAt,
    dispose,
  };
}
