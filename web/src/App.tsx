import { useEffect, useMemo, useRef, useState } from "react";
import { ConjunctionInspector } from "./components/ConjunctionInspector";
import {
  Sidebar,
  type CatalogFilter,
  type ConjFilter,
  type SidebarTab,
} from "./components/Sidebar";
import { OrbitalGlobe } from "./scene/OrbitalGlobe";
import type {
  CatalogObject,
  ConjunctionCandidate,
  ConjunctionReportBundle,
  LiveTelemetry,
  WebBundleMeta,
  WebCatalogBundle,
} from "./types";

const WARP_SPEEDS = [1, 5, 15, 60, 300] as const;

function formatUtc(date: Date): string {
  return date.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

export function App() {
  const [catalog, setCatalog] = useState<WebCatalogBundle | null>(null);
  const [conjReport, setConjReport] = useState<ConjunctionReportBundle | null>(null);
  const [meta, setMeta] = useState<WebBundleMeta | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("conjunctions");
  const [conjFilter, setConjFilter] = useState<ConjFilter>("all");
  const [catalogFilter, setCatalogFilter] = useState<CatalogFilter>("all");
  const [searchQuery, setSearchQuery] = useState("");

  const [selectedSat, setSelectedSat] = useState<CatalogObject | null>(null);
  const [selectedConj, setSelectedConj] = useState<ConjunctionCandidate | null>(null);
  const [telemetry, setTelemetry] = useState<LiveTelemetry | null>(null);
  const [flyNonce, setFlyNonce] = useState(0);

  const [isPlaying, setIsPlaying] = useState(true);
  const [warp, setWarp] = useState<number>(60);
  const [displayTime, setDisplayTime] = useState<Date>(() => new Date());

  const simTimeRef = useRef<Date>(new Date());
  const isPlayingRef = useRef(isPlaying);
  const warpRef = useRef(warp);
  isPlayingRef.current = isPlaying;
  warpRef.current = warp;

  useEffect(() => {
    let cancelled = false;
    async function loadBundle() {
      try {
        const [catRes, conjRes, metaRes] = await Promise.all([
          fetch("./data/catalog.json"),
          fetch("./data/conjunctions.json"),
          fetch("./data/meta.json"),
        ]);
        if (!catRes.ok) {
          throw new Error(`Could not load catalog.json (HTTP ${catRes.status})`);
        }
        const catData = (await catRes.json()) as WebCatalogBundle;
        const conjData = conjRes.ok ? ((await conjRes.json()) as ConjunctionReportBundle) : null;
        const metaData = metaRes.ok ? ((await metaRes.json()) as WebBundleMeta) : null;
        if (cancelled) return;

        setCatalog(catData);
        setConjReport(conjData);
        setMeta(metaData);

        const initialDate = metaData?.window_start_utc
          ? new Date(metaData.window_start_utc)
          : new Date();
        const now = new Date();
        const useNow = Math.abs(now.getTime() - initialDate.getTime()) < 24 * 3600 * 1000;
        const startAt = useNow ? now : initialDate;
        simTimeRef.current = startAt;
        setDisplayTime(startAt);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load OrbitGuard data bundle.");
        }
      }
    }
    void loadBundle();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let lastFrame = performance.now();
    let lastUiSync = lastFrame;
    let rafId = 0;

    const tick = (now: number) => {
      rafId = window.requestAnimationFrame(tick);
      const dtMs = Math.min(now - lastFrame, 250);
      lastFrame = now;
      if (isPlayingRef.current) {
        simTimeRef.current = new Date(simTimeRef.current.getTime() + dtMs * warpRef.current);
      }
      if (now - lastUiSync > 120) {
        lastUiSync = now;
        setDisplayTime(new Date(simTimeRef.current.getTime()));
      }
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const objectsById = useMemo(() => {
    const map = new Map<string, CatalogObject>();
    for (const obj of catalog?.objects ?? []) {
      map.set(obj.NORAD_CAT_ID_STR, obj);
    }
    return map;
  }, [catalog]);

  const filteredConjunctions = useMemo(() => {
    const list = conjReport?.CANDIDATES ?? [];
    return list.filter((c) => {
      if (conjFilter === "close") return c.MISS_DISTANCE_KM < 1.0;
      if (conjFilter === "fast") return c.RELATIVE_SPEED_KMS > 12.0;
      if (conjFilter === "stale") return c.OBJECT1.STALE_WARNING || c.OBJECT2.STALE_WARNING;
      return true;
    });
  }, [conjReport, conjFilter]);

  const filteredCatalog = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return (catalog?.objects ?? []).filter((obj) => {
      if (q) {
        const hitName = obj.OBJECT_NAME.toLowerCase().includes(q);
        const hitId = obj.NORAD_CAT_ID_STR.includes(q);
        if (!hitName && !hitId) return false;
      }
      if (catalogFilter === "stations") {
        return (
          obj.GROUPS.includes("stations") ||
          obj.OBJECT_NAME.toUpperCase().includes("ISS") ||
          obj.OBJECT_NAME.toUpperCase().includes("CSS")
        );
      }
      if (catalogFilter === "recent") return obj.GROUPS.includes("last-30-days");
      if (catalogFilter === "leo") return obj.REGIME === "LEO";
      if (catalogFilter === "high") return obj.REGIME !== "LEO";
      if (catalogFilter === "stale") return obj.STALE_WARNING;
      return true;
    });
  }, [catalog, searchQuery, catalogFilter]);

  const visibleIds = useMemo(() => {
    if (sidebarTab !== "catalog" || (catalogFilter === "all" && searchQuery.trim() === "")) {
      return null;
    }
    return new Set(filteredCatalog.map((o) => o.NORAD_CAT_ID_STR));
  }, [sidebarTab, catalogFilter, searchQuery, filteredCatalog]);

  const jumpClock = (targetDate: Date) => {
    simTimeRef.current = targetDate;
    setDisplayTime(targetDate);
  };

  const handleSelectConjunction = (c: ConjunctionCandidate) => {
    setSelectedConj(c);
    setSelectedSat(null);
    const replayStart = new Date(new Date(c.TCA).getTime() - 45_000);
    jumpClock(replayStart);
    setWarp(5);
    setIsPlaying(true);
    setFlyNonce((n) => n + 1);
  };

  const handleSelectSatellite = (obj: CatalogObject | null) => {
    setSelectedSat(obj);
    if (obj) {
      setSelectedConj(null);
      setFlyNonce((n) => n + 1);
    }
  };

  const handleJumpNow = () => {
    const target = meta?.window_start_utc
      ? Math.abs(Date.now() - new Date(meta.window_start_utc).getTime()) < 24 * 3600 * 1000
        ? new Date()
        : new Date(meta.window_start_utc)
      : new Date();
    jumpClock(target);
  };

  return (
    <div className="app-shell">
      <OrbitalGlobe
        objects={catalog?.objects ?? []}
        visibleIds={visibleIds}
        simTimeRef={simTimeRef}
        selectedId={selectedSat?.NORAD_CAT_ID_STR ?? null}
        selectedConjunction={selectedConj}
        flyNonce={flyNonce}
        onSelectObject={handleSelectSatellite}
        onTelemetryUpdate={setTelemetry}
      />

      {/* Top-left identity */}
      <header className="hud-panel hud-top-left">
        <div className="brand-row">
          <h1 className="brand-title">OrbitGuard</h1>
          <span className="status-pill">Non-operational screening</span>
        </div>
        <p className="brand-meta">
          {catalog ? (
            <>
              <span className="mono">{catalog.record_count}</span> tracked objects &bull;{" "}
              <span className="mono">{conjReport?.CANDIDATES.length ?? 0}</span> close approaches
            </>
          ) : error ? (
            <span className="error-text">{error}</span>
          ) : (
            "Loading orbital catalog..."
          )}
        </p>
        {meta ? (
          <p className="brand-sub">
            Updated <span className="mono">{formatUtc(new Date(meta.last_updated_utc))}</span>
          </p>
        ) : null}
      </header>

      {/* Left collapsible conjunction & catalog sidebar */}
      <Sidebar
        isOpen={sidebarOpen}
        onToggleOpen={() => setSidebarOpen((o) => !o)}
        tab={sidebarTab}
        onTabChange={setSidebarTab}
        conjunctions={filteredConjunctions}
        conjFilter={conjFilter}
        onConjFilterChange={setConjFilter}
        selectedConjunction={selectedConj}
        onSelectConjunction={handleSelectConjunction}
        catalogObjects={filteredCatalog}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        catalogFilter={catalogFilter}
        onCatalogFilterChange={setCatalogFilter}
        selectedSatId={selectedSat?.NORAD_CAT_ID_STR ?? null}
        onSelectSatellite={handleSelectSatellite}
      />

      {/* Right inspector: Conjunction detail OR single satellite detail */}
      {selectedConj ? (
        <ConjunctionInspector
          candidate={selectedConj}
          objectsById={objectsById}
          simTime={displayTime}
          onReplay={() => {
            jumpClock(new Date(new Date(selectedConj.TCA).getTime() - 45_000));
            setWarp(5);
            setIsPlaying(true);
            setFlyNonce((n) => n + 1);
          }}
          onJumpToTca={() => {
            jumpClock(new Date(selectedConj.TCA));
            setIsPlaying(false);
            setFlyNonce((n) => n + 1);
          }}
          onScrubDt={(dtSeconds) => {
            jumpClock(new Date(new Date(selectedConj.TCA).getTime() + dtSeconds * 1000));
            setIsPlaying(false);
          }}
          onClose={() => setSelectedConj(null)}
        />
      ) : selectedSat ? (
        <aside className="hud-panel hud-top-right" aria-label="Selected satellite details">
          <div className="inspector-header">
            <div>
              <h2 className="inspector-title">{selectedSat.OBJECT_NAME}</h2>
              <p className="inspector-id mono">
                NORAD {selectedSat.NORAD_CAT_ID_STR} &bull; {selectedSat.REGIME}
              </p>
            </div>
            <button
              type="button"
              className="ghost-btn compact-btn"
              onClick={() => setSelectedSat(null)}
            >
              Clear
            </button>
          </div>

          <dl className="telemetry-grid">
            <div>
              <dt>Altitude</dt>
              <dd className="mono">
                {telemetry
                  ? `${telemetry.altitudeKm.toFixed(1)} km`
                  : `${selectedSat.PERIGEE_KM.toFixed(0)} km`}
              </dd>
            </div>
            <div>
              <dt>Speed</dt>
              <dd className="mono">{telemetry ? `${telemetry.speedKms.toFixed(2)} km/s` : "—"}</dd>
            </div>
            <div>
              <dt>Orbit band</dt>
              <dd className="mono">
                {selectedSat.PERIGEE_KM.toFixed(0)}–{selectedSat.APOGEE_KM.toFixed(0)} km
              </dd>
            </div>
            <div>
              <dt>Element age</dt>
              <dd className={selectedSat.STALE_WARNING ? "mono warn-text" : "mono"}>
                {Math.abs(selectedSat.ELEMENT_AGE_DAYS).toFixed(2)} d
                {selectedSat.STALE_WARNING ? " (stale)" : ""}
              </dd>
            </div>
          </dl>
        </aside>
      ) : (
        <div className="hud-hint">Select a pass or click any satellite</div>
      )}

      {/* Bottom-center timeline dock */}
      <footer className="hud-panel hud-bottom-dock" aria-label="Simulation time controls">
        <button
          type="button"
          className="primary-btn"
          onClick={() => setIsPlaying((prev) => !prev)}
        >
          {isPlaying ? "Pause" : "Play"}
        </button>

        <div className="clock-readout mono" aria-live="off">
          {formatUtc(displayTime)}
        </div>

        <div className="warp-group" role="group" aria-label="Time warp speed">
          {WARP_SPEEDS.map((speed) => (
            <button
              key={speed}
              type="button"
              className={warp === speed ? "warp-btn active" : "warp-btn"}
              onClick={() => setWarp(speed)}
            >
              {speed}x
            </button>
          ))}
        </div>

        <button type="button" className="ghost-btn" onClick={handleJumpNow}>
          Reset clock
        </button>
      </footer>
    </div>
  );
}
