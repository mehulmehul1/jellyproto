export type ModularPartCategory = 'bell' | 'innerBell' | 'oralArms' | 'tail' | 'tentacles';

export type BellVariant =
  | 'scallopedCrystal'
  | 'lotusCalyx'
  | 'orchidCrown'
  | 'opalMantle'
  | 'flutedUmbrella'
  | 'starCrown'
  | 'atollaCrown'
  | 'crystalSaucer'
  | 'flutedCathedral'
  | 'ruffledParasol';

export type InnerBellVariant =
  | 'horseshoeClover'
  | 'gastricFlower'
  | 'concentricFrill'
  | 'velvetCollar'
  | 'emeraldVeils'
  | 'crystallineCore';

export type OralArmsVariant =
  | 'silkCurtains'
  | 'helicalSpirals'
  | 'kelpFronds'
  | 'cauliflowerClusters'
  | 'petalCalyx'
  | 'frilledLace'
  | 'none';

export type TailVariant =
  | 'cometVeil'
  | 'siphonPlume'
  | 'spiralFilament'
  | 'ribbonTassels'
  | 'lanternChain'
  | 'none';

export type TentacleVariant =
  | 'beadedFilaments'
  | 'crystalTendrils'
  | 'bulbAnchors'
  | 'curtainVeil'
  | 'ribbonWhiskers'
  | 'articulatedSpines'
  | 'none';

export type PatternMode =
  | 'radialCanals'
  | 'dermalPapules'
  | 'lagoonSpots'
  | 'combCilia'
  | 'abyssalCorona';

export type BiolumeMode =
  | 'contractileWave'
  | 'atollaAlarm'
  | 'combRainbow'
  | 'steadyHearth';

export type WaterZone = 'midnightAbyss' | 'twilightPelagic' | 'sunlitReef';

export interface VariantOption<T extends string> {
  id: T;
  label: string;
  note: string;
}

export const BELL_VARIANTS: VariantOption<BellVariant>[] = [
  { id: 'scallopedCrystal', label: 'Crystal Crown', note: '12-lobe scalloped crystal rim dome' },
  { id: 'lotusCalyx', label: 'Lotus Calyx', note: 'Wide upturned 6-petal flower canopy' },
  { id: 'orchidCrown', label: 'Orchid Crown', note: '5-petal sculpted calyx with dorsal spurs' },
  { id: 'opalMantle', label: 'Opal Mantle', note: 'Sleek pelagic torpedo body with dorsal wing fins' },
  { id: 'flutedUmbrella', label: 'Fluted Nettle', note: '16-ribbed radial dome with sculpted channels' },
  { id: 'starCrown', label: 'Star Crown', note: '5-fold twisted Gielis superformula star dome' },
  { id: 'atollaCrown', label: 'Atolla Crown', note: 'Deep coronal groove with flared helmet lappets' },
  { id: 'crystalSaucer', label: 'Crystal Saucer', note: 'Broad convex optical-glass lens umbrella' },
  { id: 'flutedCathedral', label: 'Comb Cathedral', note: 'Tall ovoid ctenophore dome with 8 ridges' },
  { id: 'ruffledParasol', label: 'Ruffled Parasol', note: 'Wide undulating double-wave baroque canopy' },
];

export const INNER_BELL_VARIANTS: VariantOption<InnerBellVariant>[] = [
  { id: 'horseshoeClover', label: 'Horseshoe Clover', note: '4-fold pleated gonad pouches & deep vault' },
  { id: 'gastricFlower', label: 'Gastric Blossom', note: '8-petal rosette organ inside fluted collar' },
  { id: 'concentricFrill', label: 'Concentric Frill', note: 'Rippled concentric subumbrella diaphragm' },
  { id: 'velvetCollar', label: 'Velvet Collar', note: 'Deep tucked velarium around lantern hearth' },
  { id: 'emeraldVeils', label: 'Layered Veils', note: 'Scalloped hanging subumbrella veil folds' },
  { id: 'crystallineCore', label: 'Crystal Lantern', note: 'Sheer vault revealing 6-ribbed core spire' },
];

export const ORAL_ARMS_VARIANTS: VariantOption<OralArmsVariant>[] = [
  { id: 'silkCurtains', label: 'Hyperbolic Silk', note: 'Billowing U-channeled curtains with lace' },
  { id: 'helicalSpirals', label: 'Helical Spirals', note: 'Corkscrewing double-helix ribbon fronds' },
  { id: 'kelpFronds', label: 'Abyssal Kelp', note: 'Broad leaf-like undulating botanical blades' },
  { id: 'cauliflowerClusters', label: 'Cauliflower Buds', note: 'Dense pleated rhizostome bouquet clusters' },
  { id: 'petalCalyx', label: 'Petal Calyx', note: 'Cupped translucent tulip-shaped oral petals' },
  { id: 'frilledLace', label: 'Gossamer Lace', note: 'Extra-wide bridal veils with fine ruffles' },
  { id: 'none', label: 'None', note: 'Open subumbrella cavity' },
];

export const TAIL_VARIANTS: VariantOption<TailVariant>[] = [
  { id: 'cometVeil', label: 'Comet Veil', note: 'Long bifurcated axial silk streamer train' },
  { id: 'siphonPlume', label: 'Siphon Plume', note: 'Feathered bilateral bract plume along spine' },
  { id: 'spiralFilament', label: 'Whip Helix', note: 'Single luminous coiled trailing flagellum' },
  { id: 'ribbonTassels', label: 'Tri-Ribbon', note: 'Three braided translucent streamer tails' },
  { id: 'lanternChain', label: 'Lantern Chain', note: 'Axial beaded photophore bulb chain' },
  { id: 'none', label: 'None', note: 'Classic scyphozoan silhouette' },
];

export const TENTACLE_VARIANTS: VariantOption<TentacleVariant>[] = [
  { id: 'beadedFilaments', label: 'Beaded Filaments', note: 'Pedalia bulbs with nematocyst pearls' },
  { id: 'crystalTendrils', label: 'Crystal Tendrils', note: 'Hair-fine filaments with spiral curled tips' },
  { id: 'bulbAnchors', label: 'Bulbous Pedalia', note: 'Heavy tear-drop anchors with luminous tips' },
  { id: 'curtainVeil', label: 'Stippled Veil', note: 'Dense shimmering marginal fringe curtain' },
  { id: 'ribbonWhiskers', label: 'Flat Ribbons', note: 'Twisting flat light-catching silk strands' },
  { id: 'articulatedSpines', label: 'Articulated Nodes', note: 'Segmented rhythmic photophore collars' },
  { id: 'none', label: 'None', note: 'No marginal tentacles' },
];

export interface ColorwayPreset {
  id: string;
  label: string;
  coreColor: string;
  mesogleaColor: string;
  canalAccentColor: string;
  marginTipColor: string;
}

export const COLORWAY_PRESETS: ColorwayPreset[] = [
  {
    id: 'pelagicAmber',
    label: 'Pelagic Amber',
    coreColor: '#ffbe6b',
    mesogleaColor: '#48c8ff',
    canalAccentColor: '#7cf2ff',
    marginTipColor: '#ff7d52',
  },
  {
    id: 'atollaCrimson',
    label: 'Abyssal Crimson',
    coreColor: '#ff3b5c',
    mesogleaColor: '#691032',
    canalAccentColor: '#36c9ff',
    marginTipColor: '#86e8ff',
  },
  {
    id: 'aequoreaJade',
    label: 'Phosphor Jade',
    coreColor: '#b7fff0',
    mesogleaColor: '#2bc4ff',
    canalAccentColor: '#42ffb8',
    marginTipColor: '#76fff3',
  },
  {
    id: 'sakuraOpal',
    label: 'Moon Orchid',
    coreColor: '#ff96dc',
    mesogleaColor: '#8ba8ff',
    canalAccentColor: '#d9b5ff',
    marginTipColor: '#a6e5ff',
  },
  {
    id: 'prismaticOpal',
    label: 'Prismatic Opal',
    coreColor: '#ffd4a3',
    mesogleaColor: '#4ce3ff',
    canalAccentColor: '#ff70e0',
    marginTipColor: '#76ffe8',
  },
  {
    id: 'citrineAbyss',
    label: 'Indigo Citrine',
    coreColor: '#e8ff6b',
    mesogleaColor: '#3658ff',
    canalAccentColor: '#69f0ff',
    marginTipColor: '#c4ff57',
  },
];

export interface AnatomyConfig {
  // 1. Outer Bell
  bellVariant: BellVariant;
  bellRadius: number;
  bellHeight: number;
  lappetCount: number;
  lappetDepth: number;

  // 2. Inner Bell & Gonad Core
  innerBellVariant: InnerBellVariant;
  velariumTuck: number;
  gonadFullness: number;

  // 3. Oral Arms
  oralArmsVariant: OralArmsVariant;
  oralArmCount: number;
  oralArmLength: number;
  oralRuffleDepth: number;

  // 4. Central Tail
  tailVariant: TailVariant;
  tailLength: number;
  tailScale: number;

  // 5. Marginal Tentacles
  tentacleVariant: TentacleVariant;
  tentacleCount: number;
  tentacleLength: number;
  pedaliaSize: number;
  nematocystBeads: number;
}

export interface OpticsConfig {
  clarity: number;
  refractionStrength: number;
  chromaticDispersion: number;
  clearcoat: number;
  iridescence: number;
  subsurfaceGlow: number;
  canalDepth: number;
  bloomStrength: number;
}

export interface SurfaceConfig {
  patternMode: PatternMode;
  patternIntensity: number;
  patternScale: number;
  biolumeMode: BiolumeMode;
  biolumeIntensity: number;
  coreColor: string;
  mesogleaColor: string;
  canalAccentColor: string;
  marginTipColor: string;
}

export interface HydrodynamicsConfig {
  playing: boolean;
  pulseTempo: number;
  strokePower: number;
  vortexStrength: number;
  waterZone: WaterZone;
  autoOrbit: boolean;
  showPhysicsXray: boolean;
}

export interface SpecimenRecipe {
  speciesId: string;
  name: string;
  latinName: string;
  depthLabel: string;
  anatomy: AnatomyConfig;
  optics: OpticsConfig;
  surface: SurfaceConfig;
  hydrodynamics: HydrodynamicsConfig;
}

export interface SpeciesPreset {
  id: string;
  name: string;
  latinName: string;
  depthLabel: string;
  summary: string;
  recipe: SpecimenRecipe;
}

export const PATTERN_MODE_INDEX: Record<PatternMode, number> = {
  radialCanals: 0,
  dermalPapules: 1,
  lagoonSpots: 2,
  combCilia: 3,
  abyssalCorona: 4,
};

export const BIOLUME_MODE_INDEX: Record<BiolumeMode, number> = {
  contractileWave: 0,
  atollaAlarm: 1,
  combRainbow: 2,
  steadyHearth: 3,
};

export const WATER_ZONE_CONFIG: Record<
  WaterZone,
  {
    label: string;
    depthText: string;
    topColor: string;
    bottomColor: string;
    fogColor: string;
    shaftIntensity: number;
    keyColor: string;
    keyIntensity: number;
    rimColor: string;
    rimIntensity: number;
  }
> = {
  midnightAbyss: {
    label: 'Midnight Abyss',
    depthText: '1,400 m Bathypelagic',
    topColor: '#061529',
    bottomColor: '#01040a',
    fogColor: '#020710',
    shaftIntensity: 0.22,
    keyColor: '#90d8ff',
    keyIntensity: 2.2,
    rimColor: '#48c8ff',
    rimIntensity: 2.8,
  },
  twilightPelagic: {
    label: 'Twilight Pelagic',
    depthText: '380 m Mesopelagic',
    topColor: '#0c2c4c',
    bottomColor: '#020916',
    fogColor: '#041222',
    shaftIntensity: 0.56,
    keyColor: '#bce8ff',
    keyIntensity: 2.9,
    rimColor: '#7be4ff',
    rimIntensity: 2.4,
  },
  sunlitReef: {
    label: 'Sunlit Epipelagic',
    depthText: '28 m Epipelagic',
    topColor: '#125072',
    bottomColor: '#04182b',
    fogColor: '#07243b',
    shaftIntensity: 0.92,
    keyColor: '#fff0d6',
    keyIntensity: 3.5,
    rimColor: '#98f0ff',
    rimIntensity: 2.2,
  },
};

export const SPECIES_PRESETS: SpeciesPreset[] = [
  {
    id: 'sea-nettle',
    name: 'Crystal Crown',
    latinName: 'Chrysaora crystallina',
    depthLabel: '380 m Mesopelagic',
    summary: 'Scalloped crystal dome with amber horseshoe gonads, hyperbolic silk curtains, and comet train.',
    recipe: {
      speciesId: 'sea-nettle',
      name: 'Crystal Crown',
      latinName: 'Chrysaora crystallina',
      depthLabel: '380 m Mesopelagic',
      anatomy: {
        bellVariant: 'scallopedCrystal',
        bellRadius: 21.5,
        bellHeight: 16.5,
        lappetCount: 12,
        lappetDepth: 0.14,
        innerBellVariant: 'horseshoeClover',
        velariumTuck: 0.22,
        gonadFullness: 1.0,
        oralArmsVariant: 'silkCurtains',
        oralArmCount: 4,
        oralArmLength: 54,
        oralRuffleDepth: 1.0,
        tailVariant: 'cometVeil',
        tailLength: 68,
        tailScale: 0.95,
        tentacleVariant: 'beadedFilaments',
        tentacleCount: 28,
        tentacleLength: 66,
        pedaliaSize: 1.0,
        nematocystBeads: 0.85,
      },
      optics: {
        clarity: 0.82,
        refractionStrength: 1.0,
        chromaticDispersion: 0.72,
        clearcoat: 0.95,
        iridescence: 0.42,
        subsurfaceGlow: 0.88,
        canalDepth: 0.85,
        bloomStrength: 0.42,
      },
      surface: {
        patternMode: 'radialCanals',
        patternIntensity: 0.85,
        patternScale: 1.0,
        biolumeMode: 'contractileWave',
        biolumeIntensity: 0.92,
        coreColor: '#ffbe6b',
        mesogleaColor: '#48c8ff',
        canalAccentColor: '#7cf2ff',
        marginTipColor: '#ff7d52',
      },
      hydrodynamics: {
        playing: true,
        pulseTempo: 0.62,
        strokePower: 0.82,
        vortexStrength: 0.9,
        waterZone: 'twilightPelagic',
        autoOrbit: true,
        showPhysicsXray: false,
      },
    },
  },
  {
    id: 'lotus-calyx',
    name: 'Starlight Lotus',
    latinName: 'Chrysaora calycia',
    depthLabel: '520 m Mesopelagic',
    summary: 'Wide upturned 6-petal flower canopy, gastric blossom core, kelp fronds, and siphonophore plume.',
    recipe: {
      speciesId: 'lotus-calyx',
      name: 'Starlight Lotus',
      latinName: 'Chrysaora calycia',
      depthLabel: '520 m Mesopelagic',
      anatomy: {
        bellVariant: 'lotusCalyx',
        bellRadius: 21,
        bellHeight: 15,
        lappetCount: 12,
        lappetDepth: 0.16,
        innerBellVariant: 'gastricFlower',
        velariumTuck: 0.24,
        gonadFullness: 1.15,
        oralArmsVariant: 'kelpFronds',
        oralArmCount: 6,
        oralArmLength: 50,
        oralRuffleDepth: 1.12,
        tailVariant: 'siphonPlume',
        tailLength: 70,
        tailScale: 1.15,
        tentacleVariant: 'ribbonWhiskers',
        tentacleCount: 24,
        tentacleLength: 62,
        pedaliaSize: 0.9,
        nematocystBeads: 0.65,
      },
      optics: {
        clarity: 0.86,
        refractionStrength: 1.12,
        chromaticDispersion: 0.86,
        clearcoat: 1.0,
        iridescence: 0.68,
        subsurfaceGlow: 0.92,
        canalDepth: 0.95,
        bloomStrength: 0.46,
      },
      surface: {
        patternMode: 'radialCanals',
        patternIntensity: 0.96,
        patternScale: 1.15,
        biolumeMode: 'contractileWave',
        biolumeIntensity: 1.02,
        coreColor: '#b7fff0',
        mesogleaColor: '#2bc4ff',
        canalAccentColor: '#42ffb8',
        marginTipColor: '#76fff3',
      },
      hydrodynamics: {
        playing: true,
        pulseTempo: 0.56,
        strokePower: 0.78,
        vortexStrength: 0.86,
        waterZone: 'midnightAbyss',
        autoOrbit: true,
        showPhysicsXray: false,
      },
    },
  },
  {
    id: 'celestial-orchid',
    name: 'Celestial Orchid',
    latinName: 'Orchidomedusa venusta',
    depthLabel: '28 m Epipelagic',
    summary: '5-petal dorsal-spurred orchid calyx with layered veils, frilled lace arms, and tri-ribbon train.',
    recipe: {
      speciesId: 'celestial-orchid',
      name: 'Celestial Orchid',
      latinName: 'Orchidomedusa venusta',
      depthLabel: '28 m Epipelagic',
      anatomy: {
        bellVariant: 'orchidCrown',
        bellRadius: 20.5,
        bellHeight: 16,
        lappetCount: 10,
        lappetDepth: 0.18,
        innerBellVariant: 'emeraldVeils',
        velariumTuck: 0.28,
        gonadFullness: 1.2,
        oralArmsVariant: 'frilledLace',
        oralArmCount: 4,
        oralArmLength: 50,
        oralRuffleDepth: 1.28,
        tailVariant: 'ribbonTassels',
        tailLength: 66,
        tailScale: 1.0,
        tentacleVariant: 'crystalTendrils',
        tentacleCount: 28,
        tentacleLength: 58,
        pedaliaSize: 0.82,
        nematocystBeads: 0.55,
      },
      optics: {
        clarity: 0.78,
        refractionStrength: 0.96,
        chromaticDispersion: 0.72,
        clearcoat: 0.92,
        iridescence: 0.62,
        subsurfaceGlow: 0.98,
        canalDepth: 0.82,
        bloomStrength: 0.4,
      },
      surface: {
        patternMode: 'dermalPapules',
        patternIntensity: 0.76,
        patternScale: 1.05,
        biolumeMode: 'steadyHearth',
        biolumeIntensity: 0.86,
        coreColor: '#ff96dc',
        mesogleaColor: '#8ba8ff',
        canalAccentColor: '#d9b5ff',
        marginTipColor: '#a6e5ff',
      },
      hydrodynamics: {
        playing: true,
        pulseTempo: 0.54,
        strokePower: 0.75,
        vortexStrength: 0.84,
        waterZone: 'sunlitReef',
        autoOrbit: true,
        showPhysicsXray: false,
      },
    },
  },
  {
    id: 'opal-mantle',
    name: 'Opal Mantle',
    latinName: 'Vampyroteuthis opalis',
    depthLabel: '620 m Mesopelagic',
    summary: 'Sleek torpedo mantle crowned with sculptural lateral dorsal fins, crystal lantern, and lantern chain.',
    recipe: {
      speciesId: 'opal-mantle',
      name: 'Opal Mantle',
      latinName: 'Vampyroteuthis opalis',
      depthLabel: '620 m Mesopelagic',
      anatomy: {
        bellVariant: 'opalMantle',
        bellRadius: 18,
        bellHeight: 24,
        lappetCount: 8,
        lappetDepth: 0.1,
        innerBellVariant: 'crystallineCore',
        velariumTuck: 0.28,
        gonadFullness: 0.92,
        oralArmsVariant: 'helicalSpirals',
        oralArmCount: 4,
        oralArmLength: 52,
        oralRuffleDepth: 0.88,
        tailVariant: 'lanternChain',
        tailLength: 74,
        tailScale: 1.1,
        tentacleVariant: 'articulatedSpines',
        tentacleCount: 18,
        tentacleLength: 64,
        pedaliaSize: 0.95,
        nematocystBeads: 1.15,
      },
      optics: {
        clarity: 0.92,
        refractionStrength: 1.18,
        chromaticDispersion: 1.0,
        clearcoat: 1.0,
        iridescence: 1.0,
        subsurfaceGlow: 0.86,
        canalDepth: 0.9,
        bloomStrength: 0.5,
      },
      surface: {
        patternMode: 'combCilia',
        patternIntensity: 1.0,
        patternScale: 1.0,
        biolumeMode: 'combRainbow',
        biolumeIntensity: 1.12,
        coreColor: '#ffd4a3',
        mesogleaColor: '#4ce3ff',
        canalAccentColor: '#ff70e0',
        marginTipColor: '#76ffe8',
      },
      hydrodynamics: {
        playing: true,
        pulseTempo: 0.6,
        strokePower: 0.8,
        vortexStrength: 0.92,
        waterZone: 'midnightAbyss',
        autoOrbit: true,
        showPhysicsXray: false,
      },
    },
  },
  {
    id: 'atolla-crown',
    name: 'Abyssal Atolla',
    latinName: 'Atolla wyvillei',
    depthLabel: '1,400 m Bathypelagic',
    summary: 'Crimson coronal-grooved crown with rotating electric alarm ring, whip helix tail, and bulbous pedalia.',
    recipe: {
      speciesId: 'atolla-crown',
      name: 'Abyssal Atolla',
      latinName: 'Atolla wyvillei',
      depthLabel: '1,400 m Bathypelagic',
      anatomy: {
        bellVariant: 'atollaCrown',
        bellRadius: 22.5,
        bellHeight: 13.5,
        lappetCount: 20,
        lappetDepth: 0.19,
        innerBellVariant: 'velvetCollar',
        velariumTuck: 0.3,
        gonadFullness: 0.95,
        oralArmsVariant: 'petalCalyx',
        oralArmCount: 4,
        oralArmLength: 36,
        oralRuffleDepth: 0.78,
        tailVariant: 'spiralFilament',
        tailLength: 74,
        tailScale: 1.05,
        tentacleVariant: 'bulbAnchors',
        tentacleCount: 22,
        tentacleLength: 60,
        pedaliaSize: 1.38,
        nematocystBeads: 1.0,
      },
      optics: {
        clarity: 0.66,
        refractionStrength: 0.9,
        chromaticDispersion: 0.58,
        clearcoat: 1.0,
        iridescence: 0.34,
        subsurfaceGlow: 1.05,
        canalDepth: 0.92,
        bloomStrength: 0.54,
      },
      surface: {
        patternMode: 'abyssalCorona',
        patternIntensity: 0.96,
        patternScale: 1.08,
        biolumeMode: 'atollaAlarm',
        biolumeIntensity: 1.16,
        coreColor: '#ff3b5c',
        mesogleaColor: '#691032',
        canalAccentColor: '#36c9ff',
        marginTipColor: '#86e8ff',
      },
      hydrodynamics: {
        playing: true,
        pulseTempo: 0.68,
        strokePower: 0.86,
        vortexStrength: 0.95,
        waterZone: 'midnightAbyss',
        autoOrbit: true,
        showPhysicsXray: false,
      },
    },
  },
];

function pickRandom<T>(arr: readonly T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

/** Generate a fresh coherent modular hybrid by mixing distinct 3D body parts, pattern, and colorway */
export function createMutatedRecipe(base: SpecimenRecipe): SpecimenRecipe {
  const bell = pickRandom(BELL_VARIANTS).id;
  const innerBell = pickRandom(INNER_BELL_VARIANTS).id;
  const oralPool = ORAL_ARMS_VARIANTS.filter((v) => v.id !== 'none');
  const oralArms = pickRandom(oralPool).id;
  const tailPool = TAIL_VARIANTS.filter((v) => v.id !== 'none');
  const tail = pickRandom(tailPool).id;
  const tentPool = TENTACLE_VARIANTS.filter((v) => v.id !== 'none');
  const tentacles = pickRandom(tentPool).id;
  const colorway = pickRandom(COLORWAY_PRESETS);
  const pattern = pickRandom(Object.keys(PATTERN_MODE_INDEX) as PatternMode[]);
  const biolume = pickRandom(Object.keys(BIOLUME_MODE_INDEX) as BiolumeMode[]);

  const bellLabel = BELL_VARIANTS.find((b) => b.id === bell)?.label ?? 'Medusa';
  const tailLabel = TAIL_VARIANTS.find((t) => t.id === tail)?.label ?? 'Hybrid';

  return {
    ...cloneRecipe(base),
    speciesId: 'custom-hybrid',
    name: `${bellLabel} × ${tailLabel}`,
    latinName: 'Samudra hybrida',
    anatomy: {
      ...base.anatomy,
      bellVariant: bell,
      bellRadius: Number((18 + Math.random() * 6).toFixed(1)),
      bellHeight: Number((bell === 'opalMantle' || bell === 'flutedCathedral' ? 20 + Math.random() * 6 : 12 + Math.random() * 7).toFixed(1)),
      lappetCount: pickRandom([8, 12, 16, 20]),
      lappetDepth: Number((0.08 + Math.random() * 0.14).toFixed(2)),
      innerBellVariant: innerBell,
      velariumTuck: Number((0.16 + Math.random() * 0.18).toFixed(2)),
      gonadFullness: Number((0.8 + Math.random() * 0.45).toFixed(2)),
      oralArmsVariant: oralArms,
      oralArmCount: oralArms === 'cauliflowerClusters' ? 6 : pickRandom([4, 6]),
      oralArmLength: Math.round(40 + Math.random() * 22),
      oralRuffleDepth: Number((0.75 + Math.random() * 0.55).toFixed(2)),
      tailVariant: tail,
      tailLength: Math.round(54 + Math.random() * 26),
      tailScale: Number((0.85 + Math.random() * 0.4).toFixed(2)),
      tentacleVariant: tentacles,
      tentacleCount: tentacles === 'curtainVeil' ? 38 : pickRandom([18, 24, 30]),
      tentacleLength: Math.round(50 + Math.random() * 26),
      pedaliaSize: Number((0.75 + Math.random() * 0.65).toFixed(2)),
      nematocystBeads: Number((0.5 + Math.random() * 0.7).toFixed(2)),
    },
    surface: {
      ...base.surface,
      patternMode: pattern,
      biolumeMode: biolume,
      coreColor: colorway.coreColor,
      mesogleaColor: colorway.mesogleaColor,
      canalAccentColor: colorway.canalAccentColor,
      marginTipColor: colorway.marginTipColor,
    },
  };
}

export function cloneRecipe(recipe: SpecimenRecipe): SpecimenRecipe {
  return {
    ...recipe,
    anatomy: { ...recipe.anatomy },
    optics: { ...recipe.optics },
    surface: { ...recipe.surface },
    hydrodynamics: { ...recipe.hydrodynamics },
  };
}

export function getAnatomyKey(anatomy: AnatomyConfig): string {
  return JSON.stringify(anatomy);
}
