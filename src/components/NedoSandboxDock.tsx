import React from 'react';
import {
  ArrowDownToLine,
  ChevronDown,
  ChevronUp,
  Cpu,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Zap,
} from 'lucide-react';
import type {
  GravityMode,
  SandboxControlsState,
  SolverKind,
  SolverMetrics,
  StiffnessPreset,
} from '../samudra/solvers/JellyfishSolver';
import { BELL_VARIANTS, type BellVariant, type SpecimenRecipe } from '../samudra/types';

interface NedoSandboxDockProps {
  sandbox: SandboxControlsState;
  metrics: SolverMetrics | null;
  recipe: SpecimenRecipe;
  dockOpen: boolean;
  onToggleDock: () => void;
  onUpdateSandbox: (updater: (prev: SandboxControlsState) => SandboxControlsState) => void;
  onSelectBellVariant: (variant: BellVariant) => void;
  onTogglePlaying: () => void;
  onResetDrop: () => void;
  onTriggerPulse: () => void;
  onResetCamera: () => void;
}

const STIFFNESS_OPTIONS: Array<{ id: StiffnessPreset; label: string; hint: string }> = [
  { id: 'silk', label: 'Silk', hint: 'Ultra-soft membrane' },
  { id: 'jelly', label: 'Jelly', hint: 'Soft gelatinous dome' },
  { id: 'firmGel', label: 'Firm Gel', hint: 'Elastic springy gel' },
  { id: 'canvas', label: 'Canvas', hint: 'Rigid armor shell' },
];

const GRAVITY_OPTIONS: Array<{ id: GravityMode; label: string }> = [
  { id: 'underwater', label: 'Underwater [0, 0, 0]' },
  { id: 'airDrop', label: 'Air Drop [0, -9.81, 0]' },
];

const SOLVER_OPTIONS: Array<{ id: SolverKind; label: string }> = [
  { id: 'particulate', label: 'Particulate (CPU)' },
  { id: 'nedo', label: 'NeDO (WebGPU)' },
];

export const NedoSandboxDock: React.FC<NedoSandboxDockProps> = ({
  sandbox,
  metrics,
  recipe,
  dockOpen,
  onToggleDock,
  onUpdateSandbox,
  onSelectBellVariant,
  onTogglePlaying,
  onResetDrop,
  onTriggerPulse,
  onResetCamera,
}) => {
  return (
    <div
      className="fixed bottom-4 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center pointer-events-none"
      style={{ width: 'min(960px, 95vw)' }}
    >
      <button
        type="button"
        onClick={onToggleDock}
        aria-expanded={dockOpen}
        className="pointer-events-auto mb-1.5 inline-flex items-center gap-1.5 px-3 py-1 text-[11px] font-medium text-[#B8D0E4] bg-[#060D18]/92 hover:bg-[#0B1729] border border-[#94C5EB]/20 rounded-md transition-colors whitespace-nowrap shrink-0"
      >
        {dockOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
        <span>{dockOpen ? 'Hide Sandbox Controls' : 'Show Sandbox Controls'}</span>
      </button>

      <div
        className="pointer-events-auto w-full rounded-xl bg-[#060D18]/95 border border-[#94C5EB]/18 shadow-[0_18px_50px_rgba(0,0,0,0.72)] transition-all duration-200 ease-out overflow-hidden"
        style={{
          transform: dockOpen ? 'translateY(0)' : 'translateY(calc(100% + 28px))',
          opacity: dockOpen ? 1 : 0,
          pointerEvents: dockOpen ? 'auto' : 'none',
          maxHeight: dockOpen ? '420px' : '0px',
        }}
      >
        {/* Row 1: Live Solver Toggle + Live FPS / advance(dt) Readout + Drop / Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 px-4 py-2.5 border-b border-[#94C5EB]/12">
          <div className="flex items-center gap-1.5">
            {SOLVER_OPTIONS.map((opt) => {
              const active = sandbox.solverKind === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onUpdateSandbox((prev) => ({ ...prev, solverKind: opt.id }))}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 border ${
                    active
                      ? 'bg-[#7CE8FF]/18 text-[#E6F9FF] border-[#7CE8FF]/45'
                      : 'text-[#8EA7BE] hover:text-[#E6F1FA] bg-white/4 border-transparent'
                  }`}
                >
                  {opt.id === 'nedo' ? (
                    <Zap className="w-3.5 h-3.5 text-[#7CE8FF]" />
                  ) : (
                    <Cpu className="w-3.5 h-3.5 text-[#9CC5E0]" />
                  )}
                  <span>{opt.label}</span>
                </button>
              );
            })}
          </div>

          {/* Live FPS & world.advance(dt) Timing Telemetry */}
          <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono-tabular text-[#A8C6DE]">
            <span>
              <strong className="text-[#EDF7FF]">{metrics?.fps ?? 60}</strong> FPS
            </span>
            <span className="text-[#4B6780]" aria-hidden="true">
              |
            </span>
            <span>
              advance:{' '}
              <strong className="text-[#7CE8FF]">
                {(metrics?.advanceMs ?? 0).toFixed(2)} ms
              </strong>
            </span>
            {metrics && (
              <>
                <span className="hidden md:inline text-[#4B6780]" aria-hidden="true">
                  |
                </span>
                <span className="hidden md:inline text-[#8EA7BE]">
                  {metrics.bindingMode} · {metrics.validationSummary}
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={onResetDrop}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#FFF0DF] bg-[#FFB46E]/18 hover:bg-[#FFB46E]/28 border border-[#FFB46E]/40 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <ArrowDownToLine className="w-3.5 h-3.5 text-[#FFB46E]" />
              <span>Reset / Drop From Height</span>
            </button>

            <button
              type="button"
              onClick={onTriggerPulse}
              title="Trigger bioluminescent pulse"
              className="p-1.5 text-[#7CE8FF] hover:bg-[#7CE8FF]/18 rounded-md transition-colors border border-[#7CE8FF]/30"
            >
              <Sparkles className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={onTogglePlaying}
              title={recipe.hydrodynamics.playing ? 'Pause physics' : 'Resume physics'}
              className="p-1.5 text-[#B8D0E4] hover:text-white hover:bg-white/8 rounded-md transition-colors border border-[#94C5EB]/15"
            >
              {recipe.hydrodynamics.playing ? (
                <Pause className="w-3.5 h-3.5" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
            </button>

            <button
              type="button"
              onClick={onResetCamera}
              title="Reset camera view"
              className="p-1.5 text-[#8EA7BE] hover:text-white hover:bg-white/8 rounded-md transition-colors border border-[#94C5EB]/15"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Row 2: Gravity Mode + Stiffness Presets */}
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 border-b border-[#94C5EB]/10">
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-[#8EA7BE] mr-1 whitespace-nowrap">Gravity</span>
            {GRAVITY_OPTIONS.map((g) => {
              const active = sandbox.gravityMode === g.id;
              return (
                <button
                  key={g.id}
                  type="button"
                  onClick={() => onUpdateSandbox((prev) => ({ ...prev, gravityMode: g.id }))}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 border ${
                    active
                      ? 'bg-[#7CE8FF]/18 text-[#E6F9FF] border-[#7CE8FF]/40'
                      : 'text-[#8EA7BE] hover:text-white bg-white/4 border-transparent'
                  }`}
                >
                  {g.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-[#8EA7BE] mr-1 whitespace-nowrap">Stiffness</span>
            {STIFFNESS_OPTIONS.map((st) => {
              const active = sandbox.stiffnessPreset === st.id;
              return (
                <button
                  key={st.id}
                  type="button"
                  title={st.hint}
                  onClick={() => onUpdateSandbox((prev) => ({ ...prev, stiffnessPreset: st.id }))}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 border ${
                    active
                      ? 'bg-[#FFB46E]/20 text-[#FFF0DF] border-[#FFB46E]/42'
                      : 'text-[#8EA7BE] hover:text-white bg-white/4 border-transparent'
                  }`}
                >
                  {st.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Row 3: Parachute Dome Expansion / Air Drag + Pulse Strength + Bell Form Selector */}
        <div className="px-4 py-3 flex flex-col gap-3">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-[11px] leading-none">
                <span className="text-[#8EA7BE] font-medium">
                  Bell Expansion / Air Drag (Parachute Dome)
                </span>
                <span className="font-mono-tabular text-[#E6F1FA]">
                  {sandbox.bellExpansion.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.02}
                value={sandbox.bellExpansion}
                onChange={(e) =>
                  onUpdateSandbox((prev) => ({
                    ...prev,
                    bellExpansion: parseFloat(e.target.value),
                  }))
                }
                className="samudra-range w-full"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-[11px] leading-none">
                <span className="text-[#8EA7BE] font-medium">Pulse Strength (Swimming Force)</span>
                <span className="font-mono-tabular text-[#E6F1FA]">
                  {sandbox.pulseStrength.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.02}
                value={sandbox.pulseStrength}
                onChange={(e) =>
                  onUpdateSandbox((prev) => ({
                    ...prev,
                    pulseStrength: parseFloat(e.target.value),
                  }))
                }
                className="samudra-range w-full"
              />
            </label>
          </div>

          <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
            <span className="text-[11px] text-[#8EA7BE] mr-1 whitespace-nowrap shrink-0">
              Bell Form
            </span>
            {BELL_VARIANTS.map((v) => (
              <button
                key={v.id}
                type="button"
                onClick={() => onSelectBellVariant(v.id)}
                className={`px-2 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 border ${
                  recipe.anatomy.bellVariant === v.id
                    ? 'bg-[#7CE8FF]/18 text-[#E6F9FF] border-[#7CE8FF]/40'
                    : 'text-[#8EA7BE] hover:text-white bg-white/4 border-transparent'
                }`}
              >
                {v.label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
