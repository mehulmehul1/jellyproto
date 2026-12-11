import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Camera, Layers, Play } from 'lucide-react';
import { SandboxApp, type SandboxHudState } from '../sandbox/SandboxApp';

interface SandboxPlaygroundViewProps {
  onExitToStudio: () => void;
  onSwitchToNedoTest: () => void;
}

const INITIAL_HUD: SandboxHudState = {
  ready: false,
  pointerLocked: false,
  mode: 'skateboard',
  cameraView: 'thirdPerson',
  speedKmh: 0,
  altitudeM: 0,
  heightAboveGroundM: 0,
  zoneName: 'Loading Playground...',
  autonomy: 'reflex',
  jellyState: 'companion',
  jellyStateLabel: 'Initializing NeDO...',
  stiffnessLabel: 'jelly',
  parachuteActive: false,
  armorActive: false,
  impactAbsorbedFlash: false,
  ollieCharge: 0,
  pumping: false,
  powersliding: false,
  grinding: false,
  grindRailLabel: '',
  grindBalance: 0,
  wheelContactCount: 4,
  bailing: false,
  lastLandingGForce: 0,
  fps: 0,
  nedoAdvanceMs: 0,
  backendLabel: 'WebGPU · Rapier3D · NeDO',
  errorMessage: null,
};

export function SandboxPlaygroundView({
  onExitToStudio,
  onSwitchToNedoTest,
}: SandboxPlaygroundViewProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const appRef = useRef<SandboxApp | null>(null);
  const [hud, setHud] = useState<SandboxHudState>(INITIAL_HUD);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const app = new SandboxApp(host, {
      onHudUpdate: (next) => setHud(next),
    });
    appRef.current = app;
    void app.init();

    return () => {
      app.dispose();
      appRef.current = null;
    };
  }, []);

  const jellyAccentClass = hud.parachuteActive
    ? 'text-[#FFCA78]'
    : hud.armorActive
      ? 'text-[#66F0FF]'
      : 'text-[#8AD8FF]';

  // Priority transient feedback banner (zero clutter during normal cruising)
  let statusBanner: { text: string; tone: 'cyan' | 'amber' | 'danger' } | null = null;
  if (hud.impactAbsorbedFlash) {
    statusBanner = {
      text: `JELLY Armor absorbed ${Math.max(1.2, hud.lastLandingGForce).toFixed(1)}G landing impact`,
      tone: 'cyan',
    };
  } else if (hud.bailing) {
    statusBanner = {
      text: `Hard bail (${Math.max(1.2, hud.lastLandingGForce).toFixed(1)}G) — engage JELLY Armor (Q) or Reflex (2)`,
      tone: 'danger',
    };
  } else if (hud.powersliding) {
    statusBanner = { text: 'Powerslide', tone: 'amber' };
  } else if (hud.pumping) {
    statusBanner = { text: 'Ramp Pump', tone: 'cyan' };
  }

  const bannerClasses =
    statusBanner?.tone === 'danger'
      ? 'text-[#FFB4A2] bg-[#1E0E12]/94 border-[#FF7A63]/40'
      : statusBanner?.tone === 'amber'
        ? 'text-[#FFD58A] bg-[#171209]/94 border-[#FFB864]/40'
        : 'text-[#66F0FF] bg-[#081524]/94 border-[#66F0FF]/35';

  const grindMarkerPct = Math.max(4, Math.min(96, 50 + hud.grindBalance * 46));

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#0a0f18] select-none">
      {/* Isolated Full-Viewport WebGPU + Rapier3D + NeDO Stage */}
      <div ref={hostRef} className="absolute inset-0 w-full h-full" />

      {/* Center Crosshair — only shown in First-Person PointerLock view */}
      {hud.pointerLocked && hud.cameraView === 'firstPerson' && (
        <div className="pointer-events-none fixed inset-0 z-10 flex items-center justify-center">
          <div className="w-1.5 h-1.5 rounded-full bg-white/70 ring-1 ring-black/60" />
        </div>
      )}

      {/* Minimal Top-Left Zone & Telemetry Line (Zero pills, zero pulsing dots) */}
      <header className="fixed top-4 left-5 z-10 pointer-events-none">
        <div className="flex items-baseline gap-2.5">
          <h1 className="font-display text-xl sm:text-2xl font-medium tracking-tight text-[#EDF7FF] leading-none">
            {hud.zoneName}
          </h1>
          <span className="text-xs text-[#7E9AB4] font-mono-tabular">
            Alt {hud.altitudeM.toFixed(1)}m
          </span>
        </div>
        <div className="mt-1 flex items-center gap-2 text-[11px] text-[#7D9BB5] font-mono-tabular">
          <span>{hud.backendLabel}</span>
          <span aria-hidden="true">·</span>
          <span>{hud.fps} FPS</span>
          <span aria-hidden="true">·</span>
          <span>NeDO {hud.nedoAdvanceMs.toFixed(2)}ms</span>
        </div>
      </header>

      {/* Top-Right Compact Mode Navigation (Interactive when unlocked) */}
      <div className="fixed top-4 right-5 z-20 flex items-center gap-2">
        {!hud.pointerLocked && (
          <>
            <button
              type="button"
              onClick={() => appRef.current?.toggleCameraView()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border bg-[#0E1726]/92 text-[#C8E9FF] border-[#78C7F0]/30 hover:bg-[#162338] transition-colors whitespace-nowrap"
            >
              <Camera className="w-3.5 h-3.5 text-[#7CE8FF]" />
              <span>{hud.cameraView === 'thirdPerson' ? '3rd Person (V)' : '1st Person (V)'}</span>
            </button>
            <button
              type="button"
              onClick={() => appRef.current?.warpToRooftop()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border bg-[#0E1726]/92 text-[#FFD394] border-[#FFB864]/35 hover:bg-[#162338] transition-colors whitespace-nowrap"
            >
              <ArrowUpRight className="w-3.5 h-3.5" />
              <span>12m Rooftop (R)</span>
            </button>
            <button
              type="button"
              onClick={onSwitchToNedoTest}
              className="px-3 py-1.5 text-xs font-medium rounded-md border bg-[#0A121F]/92 text-[#B8D0E4] border-[#94C5EB]/22 hover:text-white hover:bg-[#111E33] transition-colors whitespace-nowrap"
            >
              NeDO Collider Test
            </button>
            <button
              type="button"
              onClick={onExitToStudio}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border bg-[#0A121F]/92 text-[#B8D0E4] border-[#94C5EB]/22 hover:text-white hover:bg-[#111E33] transition-colors whitespace-nowrap"
            >
              <Layers className="w-3.5 h-3.5 text-[#7CE8FF]" />
              <span>Studio</span>
            </button>
          </>
        )}
      </div>

      {/* Contextual Status Cue (Impact Absorbed / Hard Bail / Powerslide / Ramp Pump) */}
      {statusBanner && (
        <div
          className={`pointer-events-none fixed top-16 left-1/2 -translate-x-1/2 z-20 text-xs font-medium tracking-wide border px-3.5 py-1.5 rounded-md font-mono-tabular ${bannerClasses}`}
        >
          {statusBanner.text}
        </div>
      )}

      {/* Contextual Grind Balance Meter (only visible while grinding a rail or curb) */}
      {hud.grinding && (
        <div className="pointer-events-none fixed bottom-24 left-1/2 -translate-x-1/2 z-20 w-56 rounded-md border border-[#FFB864]/35 bg-[#09111E]/92 px-3 py-2">
          <div className="flex items-center justify-between text-[11px] font-mono-tabular">
            <span className="text-[#FFD58A] font-medium truncate">
              {hud.grindRailLabel || 'Rail Grind'}
            </span>
            <span className="text-[#8DA8C2] ml-2">A / D</span>
          </div>
          <div className="relative mt-1.5 h-1.5 w-full rounded-sm bg-[#1A293D]">
            <div className="absolute left-1/2 top-0 bottom-0 w-px bg-[#8EBCE0]/45" />
            <div
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-sm bg-[#FFD58A]"
              style={{ left: `${grindMarkerPct}%` }}
            />
          </div>
        </div>
      )}

      {/* Contextual Crouch-Charge Ollie Bar (only visible while preloading Space on board) */}
      {hud.ollieCharge > 0.04 && !hud.grinding && (
        <div className="pointer-events-none fixed bottom-20 left-1/2 -translate-x-1/2 z-20 w-44 rounded-md border border-[#66F0FF]/30 bg-[#081220]/92 px-2.5 py-1.5">
          <div className="flex items-center justify-between text-[10px] font-mono-tabular text-[#8ED8F2]">
            <span>Ollie Pop</span>
            <span>{Math.round(hud.ollieCharge * 100)}%</span>
          </div>
          <div className="mt-1 h-1 w-full rounded-sm bg-[#152538] overflow-hidden">
            <div
              className="h-full bg-[#66F0FF]"
              style={{ width: `${Math.round(hud.ollieCharge * 100)}%` }}
            />
          </div>
        </div>
      )}

      {/* PointerLock Entry Card (Unobtrusive solid dark surface, disappears instantly on click) */}
      {hud.ready && !hud.pointerLocked && !hud.errorMessage && (
        <div className="fixed inset-0 z-10 flex items-center justify-center pointer-events-none">
          <div className="pointer-events-auto max-w-lg w-[92vw] rounded-xl border border-[#8EBCE0]/22 bg-[#09111E]/95 p-6 text-center shadow-2xl">
            <h2 className="font-display text-2xl font-medium text-[#EFF8FF]">
              Greybox Playground
            </h2>
            <p className="mt-2 text-xs text-[#91AEC7] leading-relaxed">
              Third-person Skate 3 physics with your live volumetric NeDO jellyfish companion right beside you. Drop off the 12m Rooftop (R) or hit the courtyard flatbar, curbs, and stair handrail.
            </p>
            <button
              type="button"
              onClick={() => appRef.current?.requestPointerLock()}
              className="mt-5 inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium rounded-lg bg-[#69DCFF] text-[#05111E] hover:bg-[#8CE6FF] transition-colors"
            >
              <Play className="w-4 h-4 fill-current" />
              <span>Click to Play</span>
            </button>
            <div className="mt-4 text-[11px] text-[#7D9BB5] leading-relaxed">
              Tap W kick-push · A/D carve · S+A/D powerslide · C pump ramp · Hold/Release Space ollie · Snap rails · V 3rd/1st view · Tab foot/board · E parachute · Q armor · 1/2 autonomy · R rooftop · ESC unlock
            </div>
          </div>
        </div>
      )}

      {/* Graceful Error State */}
      {hud.errorMessage && (
        <div className="fixed inset-0 z-30 flex items-center justify-center bg-[#060B14]/95 px-6">
          <div className="max-w-md rounded-xl border border-[#94C5EB]/22 bg-[#0B1526] p-6 text-center">
            <h2 className="font-display text-xl text-[#EDF7FF]">Sandbox Unavailable</h2>
            <p className="mt-2 text-xs text-[#91AEC7] leading-relaxed">{hud.errorMessage}</p>
            <button
              type="button"
              onClick={onExitToStudio}
              className="mt-4 px-4 py-2 text-xs font-medium rounded-md bg-[#69DCFF] text-[#05111E]"
            >
              Return to Studio
            </button>
          </div>
        </div>
      )}

      {/* Minimal Non-Intrusive Bottom Telemetry & Controls Strip */}
      <footer className="fixed bottom-4 left-1/2 -translate-x-1/2 z-10 pointer-events-none w-[min(1000px,95vw)]">
        <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2 rounded-lg border border-[#8EBCE0]/18 bg-[#08101C]/90 px-4 py-2.5 text-xs">
          {/* Locomotion Mode + Camera View + Live Speed */}
          <div className="flex items-center gap-3.5">
            <div>
              <span className="text-[#7693AE] mr-1.5">Mode</span>
              <span className="font-medium text-[#EFF8FF]">
                {hud.mode === 'skateboard' ? 'Skateboard' : 'On Foot'}
              </span>
            </div>
            <span className="text-[#3A4D62]" aria-hidden="true">|</span>
            <div className="font-mono-tabular">
              <span className="text-base font-semibold text-[#EFF8FF]">{hud.speedKmh}</span>
              <span className="ml-1 text-[11px] text-[#7D9BB5]">km/h</span>
            </div>
            <span className="text-[#3A4D62]" aria-hidden="true">|</span>
            <span className="text-[#9AC0DC] font-mono-tabular">
              {hud.cameraView === 'thirdPerson' ? '3rd' : '1st'}
            </span>
          </div>

          {/* Autonomy Mode + Live JELLY Physical State */}
          <div className="flex items-center gap-3.5">
            <div>
              <span className="text-[#7693AE] mr-1.5">Autonomy</span>
              <span className="font-medium text-[#D8EEFF]">
                {hud.autonomy === 'manual' ? '1 Manual' : '2 Reflex'}
              </span>
            </div>
            <span className="text-[#3A4D62]" aria-hidden="true">|</span>
            <div>
              <span className="text-[#7693AE] mr-1.5">JELLY</span>
              <span className={`font-medium ${jellyAccentClass}`}>
                {hud.jellyStateLabel}
              </span>
            </div>
          </div>

          {/* Compact Key Hints */}
          <div className="hidden xl:flex items-center gap-2 text-[11px] text-[#7D9BB5] whitespace-nowrap">
            <span>Tap W Push</span>
            <span aria-hidden="true">·</span>
            <span>C Pump</span>
            <span aria-hidden="true">·</span>
            <span>Hold Space Ollie</span>
            <span aria-hidden="true">·</span>
            <span>S+A/D Slide</span>
            <span aria-hidden="true">·</span>
            <span>V View</span>
            <span aria-hidden="true">·</span>
            <span>R Rooftop</span>
          </div>
        </div>
      </footer>
    </main>
  );
}
