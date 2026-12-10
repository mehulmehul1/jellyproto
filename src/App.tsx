import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Box, Layers } from 'lucide-react';
import { StudioDock, type StudioTab } from './components/StudioDock';
import { NedoSandboxDock } from './components/NedoSandboxDock';
import { SamudraEngine } from './samudra/engine/SamudraEngine';
import {
  createDefaultSandboxControls,
  type SandboxControlsState,
  type SolverMetrics,
} from './samudra/solvers/JellyfishSolver';
import {
  SPECIES_PRESETS,
  WATER_ZONE_CONFIG,
  cloneRecipe,
  createMutatedRecipe,
  getAnatomyKey,
  type BellVariant,
  type SpecimenRecipe,
} from './samudra/types';

function readInitialSandboxMode(): boolean {
  try {
    const params = new URLSearchParams(window.location.search);
    return params.get('mode') === 'nedo-test';
  } catch {
    return false;
  }
}

export default function App() {
  const stageHostRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<SamudraEngine | null>(null);
  const lastAnatomyKeyRef = useRef<string>('');

  const [recipe, setRecipe] = useState<SpecimenRecipe>(() =>
    cloneRecipe(SPECIES_PRESETS[0].recipe),
  );
  const [sandbox, setSandbox] = useState<SandboxControlsState>(() =>
    createDefaultSandboxControls(readInitialSandboxMode()),
  );
  const [metrics, setMetrics] = useState<SolverMetrics | null>(null);
  const [activeTab, setActiveTab] = useState<StudioTab>('anatomy');
  const [dockOpen, setDockOpen] = useState<boolean>(true);
  const [hasInteracted, setHasInteracted] = useState<boolean>(false);
  const [backendLabel, setBackendLabel] = useState<string>('WebGPU · TSL');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Mount isolated Three.js WebGPU + TSL engine once per lifecycle
  useEffect(() => {
    const host = stageHostRef.current;
    if (!host) return;

    const initial = cloneRecipe(SPECIES_PRESETS[0].recipe);
    const initialSandbox = createDefaultSandboxControls(readInitialSandboxMode());
    lastAnatomyKeyRef.current = getAnatomyKey(initial.anatomy);

    const engine = new SamudraEngine(host, {
      onFirstInteract: () => setHasInteracted(true),
      onBackendReady: (label) => setBackendLabel(label),
      onMetrics: (m) => setMetrics(m),
      onError: (msg) => setErrorMessage(msg),
    });
    engineRef.current = engine;
    void engine.init(initial, initialSandbox);

    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const anatomyKey = useMemo(() => getAnatomyKey(recipe.anatomy), [recipe.anatomy]);

  // Synchronize structural anatomy rebuilds vs instant 60fps TSL uniform updates
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (anatomyKey !== lastAnatomyKeyRef.current) {
      lastAnatomyKeyRef.current = anatomyKey;
      void engine.rebuildAnatomy(recipe, false);
    }
    engine.syncUniforms(recipe);
  }, [recipe, anatomyKey]);

  // Synchronize sandbox mode, swappable solver, gravity, stiffness, and forces
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    void engine.setSandboxState(sandbox);
  }, [sandbox]);

  // Keyboard shortcuts: H toggles Zen Mode dock, Space pauses/resumes propulsion
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'h' || e.key === 'H') {
        setDockOpen((prev) => !prev);
      } else if (e.key === ' ') {
        e.preventDefault();
        setRecipe((prev) => ({
          ...prev,
          hydrodynamics: {
            ...prev.hydrodynamics,
            playing: !prev.hydrodynamics.playing,
          },
        }));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleToggleSandboxMode = useCallback(() => {
    setSandbox((prev) => {
      const nextMode = !prev.sandboxMode;
      try {
        const url = new URL(window.location.href);
        if (nextMode) url.searchParams.set('mode', 'nedo-test');
        else url.searchParams.delete('mode');
        window.history.replaceState({}, '', url.toString());
      } catch {
        // Ignore history restrictions in sandboxed iframes
      }
      return {
        ...prev,
        sandboxMode: nextMode,
        solverKind: nextMode ? 'nedo' : prev.solverKind,
      };
    });
  }, []);

  const handleSelectSpecies = useCallback((speciesId: string) => {
    const found = SPECIES_PRESETS.find((s) => s.id === speciesId);
    if (!found) return;
    setRecipe((prev) => {
      const next = cloneRecipe(found.recipe);
      next.hydrodynamics.showPhysicsXray = prev.hydrodynamics.showPhysicsXray;
      return next;
    });
  }, []);

  const handleSelectBellVariant = useCallback((variant: BellVariant) => {
    setRecipe((prev) => ({
      ...prev,
      speciesId: 'custom-hybrid',
      anatomy: { ...prev.anatomy, bellVariant: variant },
    }));
  }, []);

  const handleMutateHybrid = useCallback(() => {
    setRecipe((prev) => createMutatedRecipe(prev));
  }, []);

  const handleUpdateRecipe = useCallback(
    (updater: (prev: SpecimenRecipe) => SpecimenRecipe) => {
      setRecipe((prev) => updater(prev));
    },
    [],
  );

  const handleUpdateSandbox = useCallback(
    (updater: (prev: SandboxControlsState) => SandboxControlsState) => {
      setSandbox((prev) => updater(prev));
    },
    [],
  );

  const handleResetDrop = useCallback(() => {
    // Automatically engage Air Drop if the user clicks Reset / Drop From Height so JELLY drops onto the sphere/ledge!
    setSandbox((prev) => {
      const next = prev.gravityMode === 'airDrop' ? prev : { ...prev, gravityMode: 'airDrop' as const };
      // Ensure engine receives updated state before dropping
      setTimeout(() => engineRef.current?.resetSandboxDrop(), 0);
      return next;
    });
  }, []);

  const handleTriggerPulse = useCallback(() => {
    engineRef.current?.triggerBiolumePulse();
  }, []);

  const handleResetCamera = useCallback(() => {
    engineRef.current?.resetCamera();
  }, []);

  const handleTogglePlaying = useCallback(() => {
    setRecipe((prev) => ({
      ...prev,
      hydrodynamics: {
        ...prev.hydrodynamics,
        playing: !prev.hydrodynamics.playing,
      },
    }));
  }, []);

  const waterZoneLabel = WATER_ZONE_CONFIG[recipe.hydrodynamics.waterZone].depthText;
  const activeSolverLabel = sandbox.sandboxMode
    ? (metrics?.backendTag ?? (sandbox.solverKind === 'nedo' ? 'NeDO (WebGPU)' : 'Particulate (CPU)'))
    : backendLabel;

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#020710] select-none">
      {/* Isolated Full-Viewport WebGPU / TSL Stage */}
      <div ref={stageHostRef} className="absolute inset-0 w-full h-full" />

      {/* Quiet Editorial Top-Left Specimen Lockup (Zero pills, zero pulsing dots) */}
      <header className="fixed top-5 left-6 z-10 pointer-events-none max-w-lg">
        <div className="flex items-baseline gap-3">
          <h1 className="font-display text-2xl sm:text-3xl font-medium tracking-tight text-[#EDF7FF] leading-none">
            Samudra
          </h1>
          <span className="font-display italic text-base sm:text-lg text-[#9CC5E0]">
            {sandbox.sandboxMode ? 'NeDO Collider Sandbox' : recipe.latinName}
          </span>
        </div>
        <div className="mt-1.5 flex items-center gap-2 text-[11px] text-[#7D9BB5] tracking-wide">
          <span>{sandbox.sandboxMode ? '?mode=nedo-test' : recipe.name}</span>
          <span aria-hidden="true">·</span>
          <span>{sandbox.sandboxMode ? 'Floor + Ledge + Draggable Sphere' : waterZoneLabel}</span>
          <span aria-hidden="true">·</span>
          <span className="font-mono-tabular text-[#A4C8E2]">{activeSolverLabel}</span>
        </div>
      </header>

      {/* Top-Right Sandbox Mode Switcher + Subtle Interaction Cue */}
      <div className="fixed top-5 right-6 z-20 flex flex-col items-end gap-1.5">
        <button
          type="button"
          onClick={handleToggleSandboxMode}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
            sandbox.sandboxMode
              ? 'bg-[#7CE8FF]/18 text-[#E6F9FF] border-[#7CE8FF]/45 hover:bg-[#7CE8FF]/26'
              : 'bg-[#060D18]/90 text-[#B8D0E4] border-[#94C5EB]/22 hover:text-white hover:bg-[#0B1729]'
          }`}
        >
          {sandbox.sandboxMode ? (
            <>
              <Layers className="w-3.5 h-3.5 text-[#7CE8FF]" />
              <span>Exit NeDO Sandbox</span>
            </>
          ) : (
            <>
              <Box className="w-3.5 h-3.5 text-[#7CE8FF]" />
              <span>NeDO Collider Test</span>
            </>
          )}
        </button>

        <div
          className={`pointer-events-none text-[11px] text-[#8EA7BE] transition-opacity duration-500 ${
            hasInteracted && !sandbox.sandboxMode ? 'opacity-0' : 'opacity-85'
          }`}
        >
          {sandbox.sandboxMode
            ? 'Drag grey sphere into JELLY · Orbit anywhere · Click bell to pulse'
            : 'Drag to orbit · Sweep water for currents · Click bell to pulse · H for Zen'}
        </div>
      </div>

      {/* Graceful Error Fallback */}
      {errorMessage && (
        <div className="fixed inset-0 z-30 flex items-center justify-center bg-[#020710]/92 px-6">
          <div className="max-w-md rounded-xl border border-[#94C5EB]/20 bg-[#071120] p-6 text-center">
            <h2 className="font-display text-2xl text-[#EDF7FF]">Renderer Unavailable</h2>
            <p className="mt-2 text-sm text-[#8EA7BE] leading-relaxed">{errorMessage}</p>
          </div>
        </div>
      )}

      {/* Collapsible Bottom Controls: Standalone NeDO Sandbox Dock vs Modular Studio Dock */}
      {sandbox.sandboxMode ? (
        <NedoSandboxDock
          sandbox={sandbox}
          metrics={metrics}
          recipe={recipe}
          dockOpen={dockOpen}
          onToggleDock={() => setDockOpen((v) => !v)}
          onUpdateSandbox={handleUpdateSandbox}
          onSelectBellVariant={handleSelectBellVariant}
          onTogglePlaying={handleTogglePlaying}
          onResetDrop={handleResetDrop}
          onTriggerPulse={handleTriggerPulse}
          onResetCamera={handleResetCamera}
        />
      ) : (
        <StudioDock
          recipe={recipe}
          activeTab={activeTab}
          dockOpen={dockOpen}
          onSelectSpecies={handleSelectSpecies}
          onMutateHybrid={handleMutateHybrid}
          onChangeTab={setActiveTab}
          onToggleDock={() => setDockOpen((v) => !v)}
          onUpdateRecipe={handleUpdateRecipe}
          onTriggerPulse={handleTriggerPulse}
          onResetCamera={handleResetCamera}
        />
      )}
    </main>
  );
}
