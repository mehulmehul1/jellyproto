import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { StudioDock, type StudioTab } from './components/StudioDock';
import { SamudraEngine } from './samudra/engine/SamudraEngine';
import {
  SPECIES_PRESETS,
  WATER_ZONE_CONFIG,
  cloneRecipe,
  createMutatedRecipe,
  getAnatomyKey,
  type SpecimenRecipe,
} from './samudra/types';

export default function App() {
  const stageHostRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<SamudraEngine | null>(null);
  const lastAnatomyKeyRef = useRef<string>('');

  const [recipe, setRecipe] = useState<SpecimenRecipe>(() =>
    cloneRecipe(SPECIES_PRESETS[0].recipe),
  );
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
    lastAnatomyKeyRef.current = getAnatomyKey(initial.anatomy);

    const engine = new SamudraEngine(host, {
      onFirstInteract: () => setHasInteracted(true),
      onBackendReady: (label) => setBackendLabel(label),
      onError: (msg) => setErrorMessage(msg),
    });
    engineRef.current = engine;
    void engine.init(initial);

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
      engine.rebuildAnatomy(recipe, false);
    }
    engine.syncUniforms(recipe);
  }, [recipe, anatomyKey]);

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

  const handleSelectSpecies = useCallback((speciesId: string) => {
    const found = SPECIES_PRESETS.find((s) => s.id === speciesId);
    if (!found) return;
    setRecipe((prev) => {
      const next = cloneRecipe(found.recipe);
      next.hydrodynamics.showPhysicsXray = prev.hydrodynamics.showPhysicsXray;
      return next;
    });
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

  const handleTriggerPulse = useCallback(() => {
    engineRef.current?.triggerBiolumePulse();
  }, []);

  const handleResetCamera = useCallback(() => {
    engineRef.current?.resetCamera();
  }, []);

  const waterZoneLabel = WATER_ZONE_CONFIG[recipe.hydrodynamics.waterZone].depthText;

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#020710] select-none">
      {/* Isolated Full-Viewport WebGPU / TSL Stage */}
      <div ref={stageHostRef} className="absolute inset-0 w-full h-full" />

      {/* Quiet Editorial Top-Left Specimen Lockup (Zero pills, zero pulsing dots) */}
      <header className="fixed top-5 left-6 z-10 pointer-events-none max-w-md">
        <div className="flex items-baseline gap-3">
          <h1 className="font-display text-2xl sm:text-3xl font-medium tracking-tight text-[#EDF7FF] leading-none">
            Samudra
          </h1>
          <span className="font-display italic text-base sm:text-lg text-[#9CC5E0]">
            {recipe.latinName}
          </span>
        </div>
        <div className="mt-1.5 flex items-center gap-2 text-[11px] text-[#7D9BB5] tracking-wide">
          <span>{recipe.name}</span>
          <span aria-hidden="true">·</span>
          <span>{waterZoneLabel}</span>
          <span aria-hidden="true">·</span>
          <span className="font-mono-tabular">{backendLabel}</span>
        </div>
      </header>

      {/* Subtle First-Interaction Cue (fades out cleanly once user interacts) */}
      <div
        className={`fixed top-6 right-6 z-10 pointer-events-none text-[11px] text-[#8EA7BE] transition-opacity duration-500 ${
          hasInteracted ? 'opacity-0' : 'opacity-85'
        }`}
      >
        Drag to orbit · Sweep water for currents · Click bell to pulse · H for Zen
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

      {/* Unified Collapsible Bottom Studio Dock */}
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
    </main>
  );
}
