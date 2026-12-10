import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Grid2x2,
  Pause,
  Play,
  RotateCcw,
  Shuffle,
  Sparkles,
} from 'lucide-react';
import {
  BELL_VARIANTS,
  COLORWAY_PRESETS,
  INNER_BELL_VARIANTS,
  ORAL_ARMS_VARIANTS,
  SPECIES_PRESETS,
  TAIL_VARIANTS,
  TENTACLE_VARIANTS,
  WATER_ZONE_CONFIG,
  type BiolumeMode,
  type ModularPartCategory,
  type PatternMode,
  type SpecimenRecipe,
  type WaterZone,
} from '../samudra/types';

export type StudioTab = 'anatomy' | 'optics' | 'surface' | 'hydrodynamics';

interface StudioDockProps {
  recipe: SpecimenRecipe;
  activeTab: StudioTab;
  dockOpen: boolean;
  onSelectSpecies: (speciesId: string) => void;
  onMutateHybrid: () => void;
  onChangeTab: (tab: StudioTab) => void;
  onToggleDock: () => void;
  onUpdateRecipe: (updater: (prev: SpecimenRecipe) => SpecimenRecipe) => void;
  onTriggerPulse: () => void;
  onResetCamera: () => void;
}

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  display?: string;
  onChange: (val: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({
  label,
  value,
  min,
  max,
  step,
  display,
  onChange,
}) => (
  <label className="flex flex-col gap-1.5 min-w-[125px] flex-1">
    <div className="flex items-center justify-between gap-2 text-[11px] leading-none">
      <span className="text-[#8EA7BE] font-medium whitespace-nowrap">{label}</span>
      <span className="font-mono-tabular text-[11px] text-[#E6F1FA]">
        {display ?? value.toFixed(step < 1 ? 2 : 0)}
      </span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="samudra-range w-full"
    />
  </label>
);

const TABS: Array<{ id: StudioTab; label: string }> = [
  { id: 'anatomy', label: 'Modular Anatomy' },
  { id: 'optics', label: 'Optics' },
  { id: 'surface', label: 'Surface & Biolume' },
  { id: 'hydrodynamics', label: 'Hydrodynamics' },
];

const PART_CATEGORIES: Array<{ id: ModularPartCategory; label: string }> = [
  { id: 'bell', label: 'Bell' },
  { id: 'innerBell', label: 'Inner Bell' },
  { id: 'oralArms', label: 'Oral Arms' },
  { id: 'tail', label: 'Tail' },
  { id: 'tentacles', label: 'Tentacles' },
];

const PATTERN_MODES: Array<{ id: PatternMode; label: string }> = [
  { id: 'radialCanals', label: 'Radial Canals' },
  { id: 'dermalPapules', label: 'Dermal Papules' },
  { id: 'lagoonSpots', label: 'Lagoon Spots' },
  { id: 'combCilia', label: 'Comb Cilia' },
  { id: 'abyssalCorona', label: 'Abyssal Corona' },
];

const BIOLUME_MODES: Array<{ id: BiolumeMode; label: string }> = [
  { id: 'contractileWave', label: 'Contractile Wave' },
  { id: 'atollaAlarm', label: 'Atolla Alarm' },
  { id: 'combRainbow', label: 'Comb Diffraction' },
  { id: 'steadyHearth', label: 'Steady Hearth' },
];

const WATER_ZONES: WaterZone[] = ['midnightAbyss', 'twilightPelagic', 'sunlitReef'];

export const StudioDock: React.FC<StudioDockProps> = ({
  recipe,
  activeTab,
  dockOpen,
  onSelectSpecies,
  onMutateHybrid,
  onChangeTab,
  onToggleDock,
  onUpdateRecipe,
  onTriggerPulse,
  onResetCamera,
}) => {
  const [activePart, setActivePart] = useState<ModularPartCategory>('bell');
  const { anatomy, optics, surface, hydrodynamics } = recipe;

  const activePartMeta = (() => {
    switch (activePart) {
      case 'bell':
        return BELL_VARIANTS.find((v) => v.id === anatomy.bellVariant);
      case 'innerBell':
        return INNER_BELL_VARIANTS.find((v) => v.id === anatomy.innerBellVariant);
      case 'oralArms':
        return ORAL_ARMS_VARIANTS.find((v) => v.id === anatomy.oralArmsVariant);
      case 'tail':
        return TAIL_VARIANTS.find((v) => v.id === anatomy.tailVariant);
      case 'tentacles':
        return TENTACLE_VARIANTS.find((v) => v.id === anatomy.tentacleVariant);
    }
  })();

  const getPartCurrentLabel = (cat: ModularPartCategory): string => {
    switch (cat) {
      case 'bell':
        return BELL_VARIANTS.find((v) => v.id === anatomy.bellVariant)?.label ?? '';
      case 'innerBell':
        return INNER_BELL_VARIANTS.find((v) => v.id === anatomy.innerBellVariant)?.label ?? '';
      case 'oralArms':
        return ORAL_ARMS_VARIANTS.find((v) => v.id === anatomy.oralArmsVariant)?.label ?? '';
      case 'tail':
        return TAIL_VARIANTS.find((v) => v.id === anatomy.tailVariant)?.label ?? '';
      case 'tentacles':
        return TENTACLE_VARIANTS.find((v) => v.id === anatomy.tentacleVariant)?.label ?? '';
    }
  };

  return (
    <div
      className="fixed bottom-4 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center pointer-events-none"
      style={{ width: 'min(960px, 95vw)' }}
    >
      {/* Compact Zen / Collapse handle attached cleanly to top edge of dock */}
      <button
        type="button"
        onClick={onToggleDock}
        aria-expanded={dockOpen}
        className="pointer-events-auto mb-1.5 inline-flex items-center gap-1.5 px-3 py-1 text-[11px] font-medium text-[#B8D0E4] bg-[#060D18]/90 hover:bg-[#0B1729] border border-[#94C5EB]/20 rounded-md transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#7CE8FF]/50"
      >
        {dockOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
        <span>{dockOpen ? 'Hide Controls' : 'Show Studio Dock'}</span>
      </button>

      {/* Collapsible Unified Studio Dock (zero backdrop-filter over WebGPU for silky frame pacing) */}
      <div
        className="pointer-events-auto w-full rounded-xl bg-[#060D18]/94 border border-[#94C5EB]/15 shadow-[0_18px_50px_rgba(0,0,0,0.68)] transition-all duration-200 ease-out overflow-hidden"
        style={{
          transform: dockOpen ? 'translateY(0)' : 'translateY(calc(100% + 28px))',
          opacity: dockOpen ? 1 : 0,
          pointerEvents: dockOpen ? 'auto' : 'none',
          maxHeight: dockOpen ? '370px' : '0px',
        }}
      >
        {/* Row 1: Curated Deep-Sea Species Presets + Mix & Quick Studio Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b border-[#94C5EB]/12">
          <div className="flex items-center gap-1 overflow-x-auto no-scrollbar">
            {SPECIES_PRESETS.map((preset) => {
              const active = preset.id === recipe.speciesId;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onSelectSpecies(preset.id)}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#7CE8FF]/50 ${
                    active
                      ? 'bg-[#7CE8FF]/18 text-[#E6F9FF] border border-[#7CE8FF]/40'
                      : 'text-[#8EA7BE] hover:text-[#E6F1FA] hover:bg-white/5 border border-transparent'
                  }`}
                >
                  {preset.name}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={onMutateHybrid}
              title="Mix random modular body parts, surface pattern, and bioluminescence"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#FFF0DF] bg-[#FFB46E]/16 hover:bg-[#FFB46E]/26 border border-[#FFB46E]/35 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Shuffle className="w-3.5 h-3.5 text-[#FFB46E]" />
              <span>Mix Parts</span>
            </button>

            <button
              type="button"
              onClick={onTriggerPulse}
              title="Trigger bioluminescent wave"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#E6F9FF] bg-[#7CE8FF]/15 hover:bg-[#7CE8FF]/25 border border-[#7CE8FF]/35 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Sparkles className="w-3.5 h-3.5 text-[#7CE8FF]" />
              <span>Pulse</span>
            </button>

            <button
              type="button"
              onClick={() =>
                onUpdateRecipe((prev) => ({
                  ...prev,
                  hydrodynamics: { ...prev.hydrodynamics, playing: !prev.hydrodynamics.playing },
                }))
              }
              aria-label={hydrodynamics.playing ? 'Pause simulation' : 'Play simulation'}
              title={hydrodynamics.playing ? 'Pause propulsion' : 'Resume propulsion'}
              className="p-1.5 text-[#B8D0E4] hover:text-white hover:bg-white/8 rounded-md transition-colors border border-[#94C5EB]/15"
            >
              {hydrodynamics.playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            </button>

            <button
              type="button"
              onClick={() =>
                onUpdateRecipe((prev) => ({
                  ...prev,
                  hydrodynamics: {
                    ...prev.hydrodynamics,
                    showPhysicsXray: !prev.hydrodynamics.showPhysicsXray,
                  },
                }))
              }
              aria-pressed={hydrodynamics.showPhysicsXray}
              title="Toggle Particulate.js constraint X-ray"
              className={`p-1.5 rounded-md transition-colors border ${
                hydrodynamics.showPhysicsXray
                  ? 'text-[#7CE8FF] bg-[#7CE8FF]/18 border-[#7CE8FF]/45'
                  : 'text-[#8EA7BE] hover:text-white hover:bg-white/8 border-[#94C5EB]/15'
              }`}
            >
              <Grid2x2 className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={onResetCamera}
              title="Reset camera framing"
              aria-label="Reset camera framing"
              className="p-1.5 text-[#8EA7BE] hover:text-white hover:bg-white/8 rounded-md transition-colors border border-[#94C5EB]/15"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Row 2: Parameter Dimension Tabs */}
        <div className="flex items-center justify-between gap-4 px-4 pt-2 border-b border-[#94C5EB]/10">
          <div className="flex items-center gap-6">
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => onChangeTab(tab.id)}
                  className={`pb-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 -mb-px ${
                    active
                      ? 'text-[#E6F9FF] border-[#7CE8FF]'
                      : 'text-[#8EA7BE] hover:text-[#D5E6F5] border-transparent'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          {activeTab === 'anatomy' && activePartMeta && (
            <span className="hidden md:inline text-[11px] text-[#7D9BB5] pb-2 truncate">
              {activePartMeta.note}
            </span>
          )}
        </div>

        {/* Row 3: Active Parameter Controls */}
        <div className="px-4 py-3">
          {activeTab === 'anatomy' && (
            <div className="flex flex-col gap-3">
              {/* 5-Part Modular Assembly Selector */}
              <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
                {PART_CATEGORIES.map((cat) => {
                  const selected = activePart === cat.id;
                  return (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => setActivePart(cat.id)}
                      className={`px-2.5 py-1.5 text-left rounded-md transition-colors whitespace-nowrap shrink-0 border ${
                        selected
                          ? 'bg-[#7CE8FF]/14 text-[#E6F9FF] border-[#7CE8FF]/40'
                          : 'bg-white/3 text-[#8EA7BE] hover:text-[#E6F1FA] hover:bg-white/6 border-[#94C5EB]/10'
                      }`}
                    >
                      <span className="text-[11px] font-semibold tracking-wide">{cat.label}</span>
                      <span className="mx-1.5 text-[#58748D]" aria-hidden="true">
                        ·
                      </span>
                      <span className="text-[11px] text-[#A4C6DF]">{getPartCurrentLabel(cat.id)}</span>
                    </button>
                  );
                })}
              </div>

              {/* Distinct 3D Topology Variants for Active Body Part */}
              {activePart === 'bell' && (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {BELL_VARIANTS.map((v) => (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() =>
                          onUpdateRecipe((p) => ({
                            ...p,
                            speciesId: 'custom-hybrid',
                            anatomy: { ...p.anatomy, bellVariant: v.id },
                          }))
                        }
                        className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                          anatomy.bellVariant === v.id
                            ? 'bg-[#7CE8FF]/20 text-[#E6F9FF] border border-[#7CE8FF]/40'
                            : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                        }`}
                      >
                        {v.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5">
                    <SliderRow
                      label="Bell Width"
                      value={anatomy.bellRadius}
                      min={14}
                      max={28}
                      step={0.5}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, bellRadius: val } }))
                      }
                    />
                    <SliderRow
                      label="Bell Height"
                      value={anatomy.bellHeight}
                      min={9}
                      max={26}
                      step={0.5}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, bellHeight: val } }))
                      }
                    />
                    <SliderRow
                      label="Margin Lappets"
                      value={anatomy.lappetCount}
                      min={4}
                      max={24}
                      step={2}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, lappetCount: val } }))
                      }
                    />
                    <SliderRow
                      label="Scallop Depth"
                      value={anatomy.lappetDepth}
                      min={0.02}
                      max={0.28}
                      step={0.01}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, lappetDepth: val } }))
                      }
                    />
                  </div>
                </>
              )}

              {activePart === 'innerBell' && (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {INNER_BELL_VARIANTS.map((v) => (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() =>
                          onUpdateRecipe((p) => ({
                            ...p,
                            speciesId: 'custom-hybrid',
                            anatomy: { ...p.anatomy, innerBellVariant: v.id },
                          }))
                        }
                        className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                          anatomy.innerBellVariant === v.id
                            ? 'bg-[#7CE8FF]/20 text-[#E6F9FF] border border-[#7CE8FF]/40'
                            : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                        }`}
                      >
                        {v.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3.5 max-w-2xl">
                    <SliderRow
                      label="Velarium Tuck"
                      value={anatomy.velariumTuck}
                      min={0.05}
                      max={0.42}
                      step={0.01}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, velariumTuck: val } }))
                      }
                    />
                    <SliderRow
                      label="Organ Fullness"
                      value={anatomy.gonadFullness}
                      min={0.5}
                      max={1.45}
                      step={0.05}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, gonadFullness: val } }))
                      }
                    />
                    <SliderRow
                      label="Core Glow"
                      value={optics.subsurfaceGlow}
                      min={0.25}
                      max={1.5}
                      step={0.04}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, subsurfaceGlow: val } }))
                      }
                    />
                  </div>
                </>
              )}

              {activePart === 'oralArms' && (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {ORAL_ARMS_VARIANTS.map((v) => (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() =>
                          onUpdateRecipe((p) => ({
                            ...p,
                            speciesId: 'custom-hybrid',
                            anatomy: { ...p.anatomy, oralArmsVariant: v.id },
                          }))
                        }
                        className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                          anatomy.oralArmsVariant === v.id
                            ? 'bg-[#7CE8FF]/20 text-[#E6F9FF] border border-[#7CE8FF]/40'
                            : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                        }`}
                      >
                        {v.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-3 gap-3.5 max-w-2xl">
                    <SliderRow
                      label="Arm Count"
                      value={anatomy.oralArmCount}
                      min={2}
                      max={8}
                      step={1}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, oralArmCount: val } }))
                      }
                    />
                    <SliderRow
                      label="Arm Length"
                      value={anatomy.oralArmLength}
                      min={24}
                      max={78}
                      step={2}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, oralArmLength: val } }))
                      }
                    />
                    <SliderRow
                      label="Ruffle Frill"
                      value={anatomy.oralRuffleDepth}
                      min={0.2}
                      max={1.6}
                      step={0.05}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, oralRuffleDepth: val } }))
                      }
                    />
                  </div>
                </>
              )}

              {activePart === 'tail' && (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {TAIL_VARIANTS.map((v) => (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() =>
                          onUpdateRecipe((p) => ({
                            ...p,
                            speciesId: 'custom-hybrid',
                            anatomy: { ...p.anatomy, tailVariant: v.id },
                          }))
                        }
                        className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                          anatomy.tailVariant === v.id
                            ? 'bg-[#7CE8FF]/20 text-[#E6F9FF] border border-[#7CE8FF]/40'
                            : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                        }`}
                      >
                        {v.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-3.5 max-w-md">
                    <SliderRow
                      label="Tail Length"
                      value={anatomy.tailLength}
                      min={28}
                      max={96}
                      step={2}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, tailLength: val } }))
                      }
                    />
                    <SliderRow
                      label="Tail Fullness"
                      value={anatomy.tailScale}
                      min={0.5}
                      max={1.65}
                      step={0.05}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, tailScale: val } }))
                      }
                    />
                  </div>
                </>
              )}

              {activePart === 'tentacles' && (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {TENTACLE_VARIANTS.map((v) => (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() =>
                          onUpdateRecipe((p) => ({
                            ...p,
                            speciesId: 'custom-hybrid',
                            anatomy: { ...p.anatomy, tentacleVariant: v.id },
                          }))
                        }
                        className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                          anatomy.tentacleVariant === v.id
                            ? 'bg-[#7CE8FF]/20 text-[#E6F9FF] border border-[#7CE8FF]/40'
                            : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                        }`}
                      >
                        {v.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5">
                    <SliderRow
                      label="Strand Count"
                      value={anatomy.tentacleCount}
                      min={8}
                      max={44}
                      step={2}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, tentacleCount: val } }))
                      }
                    />
                    <SliderRow
                      label="Strand Length"
                      value={anatomy.tentacleLength}
                      min={26}
                      max={88}
                      step={2}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, tentacleLength: val } }))
                      }
                    />
                    <SliderRow
                      label="Pedalia Bulbs"
                      value={anatomy.pedaliaSize}
                      min={0.4}
                      max={1.6}
                      step={0.05}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, pedaliaSize: val } }))
                      }
                    />
                    <SliderRow
                      label="Beads / Nodes"
                      value={anatomy.nematocystBeads}
                      min={0.0}
                      max={1.35}
                      step={0.05}
                      onChange={(val) =>
                        onUpdateRecipe((p) => ({ ...p, anatomy: { ...p.anatomy, nematocystBeads: val } }))
                      }
                    />
                  </div>
                </>
              )}
            </div>
          )}

          {activeTab === 'optics' && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5">
              <SliderRow
                label="Mesoglea Clarity"
                value={optics.clarity}
                min={0.25}
                max={1.0}
                step={0.02}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, clarity: v } }))
                }
              />
              <SliderRow
                label="Organ Refraction"
                value={optics.refractionStrength}
                min={0.0}
                max={1.6}
                step={0.04}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, refractionStrength: v } }))
                }
              />
              <SliderRow
                label="RGB Dispersion"
                value={optics.chromaticDispersion}
                min={0.0}
                max={1.5}
                step={0.04}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({
                    ...p,
                    optics: { ...p.optics, chromaticDispersion: v },
                  }))
                }
              />
              <SliderRow
                label="Wet Clearcoat"
                value={optics.clearcoat}
                min={0.0}
                max={1.0}
                step={0.02}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, clearcoat: v } }))
                }
              />
              <SliderRow
                label="Thin-Film Irid."
                value={optics.iridescence}
                min={0.0}
                max={1.0}
                step={0.02}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, iridescence: v } }))
                }
              />
              <SliderRow
                label="Subsurface Glow"
                value={optics.subsurfaceGlow}
                min={0.2}
                max={1.5}
                step={0.04}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, subsurfaceGlow: v } }))
                }
              />
              <SliderRow
                label="Canal Parallax"
                value={optics.canalDepth}
                min={0.0}
                max={1.5}
                step={0.05}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, canalDepth: v } }))
                }
              />
              <SliderRow
                label="HDR Bloom"
                value={optics.bloomStrength}
                min={0.0}
                max={0.95}
                step={0.02}
                onChange={(v) =>
                  onUpdateRecipe((p) => ({ ...p, optics: { ...p.optics, bloomStrength: v } }))
                }
              />
            </div>
          )}

          {activeTab === 'surface' && (
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 overflow-x-auto">
                  <span className="text-[11px] text-[#8EA7BE] mr-1 whitespace-nowrap">Tissue</span>
                  {PATTERN_MODES.map((pm) => (
                    <button
                      key={pm.id}
                      type="button"
                      onClick={() =>
                        onUpdateRecipe((p) => ({
                          ...p,
                          surface: { ...p.surface, patternMode: pm.id },
                        }))
                      }
                      className={`px-2 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        surface.patternMode === pm.id
                          ? 'bg-[#7CE8FF]/18 text-[#E6F9FF] border border-[#7CE8FF]/35'
                          : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                      }`}
                    >
                      {pm.label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-1.5 overflow-x-auto">
                  <span className="text-[11px] text-[#8EA7BE] mr-1 whitespace-nowrap">Wave</span>
                  {BIOLUME_MODES.map((bm) => (
                    <button
                      key={bm.id}
                      type="button"
                      onClick={() =>
                        onUpdateRecipe((p) => ({
                          ...p,
                          surface: { ...p.surface, biolumeMode: bm.id },
                        }))
                      }
                      className={`px-2 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        surface.biolumeMode === bm.id
                          ? 'bg-[#FFB46E]/20 text-[#FFF0DF] border border-[#FFB46E]/40'
                          : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                      }`}
                    >
                      {bm.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] text-[#8EA7BE] mr-1 whitespace-nowrap">Palette</span>
                {COLORWAY_PRESETS.map((cw) => (
                  <button
                    key={cw.id}
                    type="button"
                    onClick={() =>
                      onUpdateRecipe((p) => ({
                        ...p,
                        surface: {
                          ...p.surface,
                          coreColor: cw.coreColor,
                          mesogleaColor: cw.mesogleaColor,
                          canalAccentColor: cw.canalAccentColor,
                          marginTipColor: cw.marginTipColor,
                        },
                      }))
                    }
                    className="inline-flex items-center gap-1.5 px-2 py-1 text-[11px] text-[#B8D0E4] hover:text-white bg-white/4 hover:bg-white/8 border border-white/8 rounded-md transition-colors whitespace-nowrap shrink-0"
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-sm"
                      style={{
                        background: `linear-gradient(135deg, ${cw.coreColor}, ${cw.mesogleaColor})`,
                      }}
                    />
                    <span>{cw.label}</span>
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-end gap-4">
                <div className="grid grid-cols-3 gap-3 flex-1 min-w-[300px]">
                  <SliderRow
                    label="Pattern Depth"
                    value={surface.patternIntensity}
                    min={0.0}
                    max={1.4}
                    step={0.04}
                    onChange={(v) =>
                      onUpdateRecipe((p) => ({
                        ...p,
                        surface: { ...p.surface, patternIntensity: v },
                      }))
                    }
                  />
                  <SliderRow
                    label="Pattern Scale"
                    value={surface.patternScale}
                    min={0.5}
                    max={1.8}
                    step={0.05}
                    onChange={(v) =>
                      onUpdateRecipe((p) => ({
                        ...p,
                        surface: { ...p.surface, patternScale: v },
                      }))
                    }
                  />
                  <SliderRow
                    label="Biolume Energy"
                    value={surface.biolumeIntensity}
                    min={0.2}
                    max={1.6}
                    step={0.04}
                    onChange={(v) =>
                      onUpdateRecipe((p) => ({
                        ...p,
                        surface: { ...p.surface, biolumeIntensity: v },
                      }))
                    }
                  />
                </div>

                <div className="flex items-center gap-2.5 shrink-0">
                  {(
                    [
                      ['Core', 'coreColor'],
                      ['Jelly', 'mesogleaColor'],
                      ['Canals', 'canalAccentColor'],
                      ['Margin', 'marginTipColor'],
                    ] as const
                  ).map(([lbl, key]) => (
                    <label key={key} className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="color"
                        value={surface[key]}
                        onChange={(e) =>
                          onUpdateRecipe((p) => ({
                            ...p,
                            surface: { ...p.surface, [key]: e.target.value },
                          }))
                        }
                        className="w-5 h-5 rounded border border-white/20 bg-transparent cursor-pointer"
                      />
                      <span className="text-[11px] text-[#8EA7BE]">{lbl}</span>
                    </label>
                  ))}
                </div>
              </div>
            </div>
          )}

          {activeTab === 'hydrodynamics' && (
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="grid grid-cols-3 gap-3.5 flex-1 min-w-[340px]">
                <SliderRow
                  label="Stroke Tempo"
                  value={hydrodynamics.pulseTempo}
                  min={0.15}
                  max={1.3}
                  step={0.02}
                  onChange={(v) =>
                    onUpdateRecipe((p) => ({
                      ...p,
                      hydrodynamics: { ...p.hydrodynamics, pulseTempo: v },
                    }))
                  }
                />
                <SliderRow
                  label="Stroke Power"
                  value={hydrodynamics.strokePower}
                  min={0.2}
                  max={1.2}
                  step={0.02}
                  onChange={(v) =>
                    onUpdateRecipe((p) => ({
                      ...p,
                      hydrodynamics: { ...p.hydrodynamics, strokePower: v },
                    }))
                  }
                />
                <SliderRow
                  label="Vortex Wake"
                  value={hydrodynamics.vortexStrength}
                  min={0.0}
                  max={1.4}
                  step={0.04}
                  onChange={(v) =>
                    onUpdateRecipe((p) => ({
                      ...p,
                      hydrodynamics: { ...p.hydrodynamics, vortexStrength: v },
                    }))
                  }
                />
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <span className="text-[11px] text-[#8EA7BE] mr-1 whitespace-nowrap">Zone</span>
                {WATER_ZONES.map((zoneKey) => (
                  <button
                    key={zoneKey}
                    type="button"
                    onClick={() =>
                      onUpdateRecipe((p) => ({
                        ...p,
                        depthLabel: WATER_ZONE_CONFIG[zoneKey].depthText,
                        hydrodynamics: { ...p.hydrodynamics, waterZone: zoneKey },
                      }))
                    }
                    className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      hydrodynamics.waterZone === zoneKey
                        ? 'bg-[#7CE8FF]/18 text-[#E6F9FF] border border-[#7CE8FF]/35'
                        : 'text-[#8EA7BE] hover:text-white bg-white/4 border border-transparent'
                    }`}
                  >
                    {WATER_ZONE_CONFIG[zoneKey].label}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
