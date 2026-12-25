import {
  lazy,
  Suspense,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { CdmInspectorModal } from "./components/CdmInspectorModal";
import { ConjunctionInspector } from "./components/ConjunctionInspector";
import {
  IconChevron,
  IconClose,
  IconCopy,
  IconCrosshair,
  IconExternal,
  IconFocus,
  IconPin,
  IconResetView,
  IconSidebar,
} from "./components/Icons";
import { OemOverlayModal } from "./components/OemOverlayModal";
import { PassPredictorModal } from "./components/PassPredictorModal";
import { ReplayHud } from "./components/ReplayHud";
import { SatelliteDossier } from "./components/SatelliteDossier";
import { SceneErrorBoundary } from "./components/SceneErrorBoundary";
import { ScreenTleModal } from "./components/ScreenTleModal";
import {
  Sidebar,
  type CatalogFilter,
  type ConjFilter,
  type ConjSort,
  type SidebarTab,
} from "./components/Sidebar";
import { TimeDock } from "./components/TimeDock";
import { WatchlistModal } from "./components/WatchlistModal";
import type { ParsedCdm } from "./lib/cdmParser";
import { SimClockStore } from "./lib/clockStore";
import { computeHorizonHalfAngleRad, EARTH_RADIUS_KM } from "./lib/orbitMath";
import { unpackColumnarShard } from "./lib/shardLoader";
import { CITY_PRESETS } from "./lib/passUtils";
import {
  classifyAltitudeBand,
  isReentryWatchObject,
  type AltitudeBandId,
} from "./lib/skyAnalytics";
import type {
  CatalogObject,
  ColumnarShardPayload,
  ConjunctionCandidate,
  ConjunctionReportBundle,
  GroundStation,
  HoveredSatInfo,
  LiveTelemetry,
  OemDivergenceTelemetry,
  OemOverlayState,
  OrbitFrame,
  PassPrediction,
  WebBundleMeta,
  WebCatalogBundle,
} from "./types";

const OrbitalGlobe = lazy(() => import("./scene/OrbitalGlobe"));
const RicEncounterView = lazy(() => import("./scene/RicEncounterView"));

function formatSyncShort(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const month = d.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  const day = d.getUTCDate();
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mm = String(d.getUTCMinutes()).padStart(2, "0");
  return `${month} ${day}, ${hh}:${mm} UTC`;
}

function formatLatLon(lat: number, lon: number): string {
  const ns = lat >= 0 ? "N" : "S";
  const ew = lon >= 0 ? "E" : "W";
  return `${Math.abs(lat).toFixed(2)}° ${ns}, ${Math.abs(lon).toFixed(2)}° ${ew}`;
}

function encodePassParam(c: ConjunctionCandidate): string {
  return `${c.OBJECT1.OBJECT_DESIGNATOR}-${c.OBJECT2.OBJECT_DESIGNATOR}-${c.TCA.slice(0, 19)}`;
}

export function App() {
  const [catalog, setCatalog] = useState<WebCatalogBundle | null>(null);
  const [priorityCount, setPriorityCount] = useState<number>(0);
  const [shardsLoading, setShardsLoading] = useState(false);
  const [conjReport, setConjReport] = useState<ConjunctionReportBundle | null>(null);
  const [meta, setMeta] = useState<WebBundleMeta | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth > 960 : true,
  );
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("conjunctions");
  const [conjFilter, setConjFilter] = useState<ConjFilter>("all");
  const [conjSort, setConjSort] = useState<ConjSort>("miss");
  const [hideDocked, setHideDocked] = useState(true);
  const [catalogFilter, setCatalogFilter] = useState<CatalogFilter>("all");
  const [altitudeBand, setAltitudeBand] = useState<AltitudeBandId | null>(null);
  const [hideMegaConstellations, setHideMegaConstellations] = useState(false);
  const [maxDisplayed, setMaxDisplayed] = useState<number | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const deferredSearch = useDeferredValue(searchQuery);

  const [statusInfoOpen, setStatusInfoOpen] = useState(false);
  const [toolsMenuOpen, setToolsMenuOpen] = useState(false);
  const [legendOpen, setLegendOpen] = useState(true);
  const [screenTleOpen, setScreenTleOpen] = useState(false);
  const [oemModalOpen, setOemModalOpen] = useState(false);
  const [oemOverlay, setOemOverlay] = useState<OemOverlayState | null>(null);
  const [oemDivergence, setOemDivergence] = useState<OemDivergenceTelemetry | null>(null);
  const [passModalOpen, setPassModalOpen] = useState(false);
  const [cdmModalOpen, setCdmModalOpen] = useState(false);
  const [activeCdm, setActiveCdm] = useState<ParsedCdm | null>(null);
  const [watchlistModalOpen, setWatchlistModalOpen] = useState(false);
  const [watchlistIds, setWatchlistIds] = useState<string[]>(() => {
    try {
      const raw = window.localStorage.getItem("orbitguard.watchlist.v1");
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
    } catch {
      return [];
    }
  });
  const [groundStation, setGroundStation] = useState<GroundStation | null>(null);
  const [pickingGroundStation, setPickingGroundStation] = useState(false);
  const [ricViewOpen, setRicViewOpen] = useState(false);
  const [satCopied, setSatCopied] = useState(false);

  const [frame, setFrame] = useState<OrbitFrame>("ecef");
  const [followFocus, setFollowFocus] = useState(false);
  const [selectedSat, setSelectedSat] = useState<CatalogObject | null>(null);
  const [selectedConj, setSelectedConj] = useState<ConjunctionCandidate | null>(null);
  const [hoveredSat, setHoveredSat] = useState<HoveredSatInfo | null>(null);
  const [telemetry, setTelemetry] = useState<LiveTelemetry | null>(null);
  const [flyNonce, setFlyNonce] = useState(0);
  const [resetViewNonce, setResetViewNonce] = useState(0);

  const [isPlaying, setIsPlaying] = useState(() => {
    if (typeof window === "undefined") return true;
    return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });
  const [warp, setWarp] = useState<number>(60);

  // Isolated simulation clock store: zero root App re-renders during 60 FPS playback
  const clockStore = useMemo(() => new SimClockStore(new Date()), []);
  const simTimeRef = useRef<Date>(clockStore.current);
  const isPlayingRef = useRef(isPlaying);
  const warpRef = useRef(warp);
  const lastTriggerRef = useRef<HTMLElement | null>(null);
  const satInspectorRef = useRef<HTMLElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  isPlayingRef.current = isPlaying;
  warpRef.current = warp;

  const jumpClock = (targetDate: Date) => {
    simTimeRef.current = targetDate;
    clockStore.set(targetDate, true);
  };

  useEffect(() => {
    let cancelled = false;
    async function loadBundle() {
      try {
        const rawApiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() ?? "";
        const apiBase = rawApiBase.replace(/\/+$/, "");
        const metaUrl = apiBase ? `${apiBase}/api/v1/meta` : "./data/meta.json";
        const metaRes = await fetch(metaUrl, { cache: "no-cache" });
        const metaData = metaRes.ok ? ((await metaRes.json()) as WebBundleMeta) : null;
        const ver = metaData?.catalog_sha256 ? `?v=${metaData.catalog_sha256.slice(0, 10)}` : "";
        const catUrl = apiBase ? `${apiBase}/api/v1/catalog${ver}` : `./data/catalog.json${ver}`;
        const conjUrl = apiBase
          ? `${apiBase}/api/v1/conjunctions${ver}`
          : `./data/conjunctions.json${ver}`;
        const [catRes, conjRes] = await Promise.all([fetch(catUrl), fetch(conjUrl)]);
        if (!catRes.ok) {
          throw new Error(`Could not load catalog.json (HTTP ${catRes.status})`);
        }
        const catData = (await catRes.json()) as WebCatalogBundle;
        const conjData = conjRes.ok ? ((await conjRes.json()) as ConjunctionReportBundle) : null;
        if (cancelled) return;

        setCatalog(catData);
        setPriorityCount(catData.objects.length);
        setConjReport(conjData);
        setMeta(metaData);

        const initialDate = metaData?.window_start_utc
          ? new Date(metaData.window_start_utc)
          : new Date();
        const now = new Date();
        const useNow = Math.abs(now.getTime() - initialDate.getTime()) < 24 * 3600 * 1000;
        const startAt = useNow ? now : initialDate;
        simTimeRef.current = startAt;
        clockStore.set(startAt, true);

        // Restore shareable deep link (?pass=... or ?sat=...)
        const params = new URLSearchParams(window.location.search);
        const passParam = params.get("pass");
        const satParam = params.get("sat");
        let satMatchedInPriority = false;
        if (passParam && conjData) {
          const matched = conjData.CANDIDATES.find((c) => encodePassParam(c) === passParam);
          if (matched) {
            setSelectedConj(matched);
            const preTca = new Date(new Date(matched.TCA).getTime() - 45_000);
            simTimeRef.current = preTca;
            clockStore.set(preTca, true);
            setWarp(5);
            setFlyNonce((n) => n + 1);
          }
        } else if (satParam) {
          const matchedSat = catData.objects.find((o) => o.NORAD_CAT_ID_STR === satParam);
          if (matchedSat) {
            satMatchedInPriority = true;
            setSelectedSat(matchedSat);
            setFlyNonce((n) => n + 1);
          }
        }

        // Stream background columnar regime shards (MEO, GEO, HEO, LEO) after first paint
        const shardList = metaData?.shards ?? [];
        if (shardList.length > 0 && !cancelled) {
          setShardsLoading(true);
          void (async () => {
            try {
              const results = await Promise.allSettled(
                shardList.map(async (entry) => {
                  const shardVer = entry.sha256 ? `?v=${entry.sha256.slice(0, 10)}` : ver;
                  const shardUrl = apiBase
                    ? `${apiBase}/api/v1/shards/${entry.regime.toLowerCase()}${shardVer}`
                    : `./data/${entry.path}${shardVer}`;
                  const res = await fetch(shardUrl);
                  if (!res.ok) return [] as CatalogObject[];
                  const payload = (await res.json()) as ColumnarShardPayload;
                  return unpackColumnarShard(payload);
                }),
              );
              if (cancelled) return;
              const seen = new Set(catData.objects.map((o) => o.NORAD_CAT_ID_STR));
              const merged = [...catData.objects];
              for (const r of results) {
                if (r.status === "fulfilled") {
                  for (const obj of r.value) {
                    if (!seen.has(obj.NORAD_CAT_ID_STR)) {
                      seen.add(obj.NORAD_CAT_ID_STR);
                      merged.push(obj);
                    }
                  }
                }
              }
              setCatalog((prev) =>
                prev
                  ? {
                      ...prev,
                      record_count: merged.length,
                      objects: merged,
                    }
                  : prev,
              );
              if (satParam && !satMatchedInPriority) {
                const lateSat = merged.find((o) => o.NORAD_CAT_ID_STR === satParam);
                if (lateSat) {
                  setSelectedSat(lateSat);
                  setFlyNonce((n) => n + 1);
                }
              }
            } finally {
              if (!cancelled) setShardsLoading(false);
            }
          })();
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load OrbitGuard data bundle.");
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }
    void loadBundle();
    return () => {
      cancelled = true;
    };
  }, [clockStore]);

  // Sync URL query params with current selection for instant shareability
  useEffect(() => {
    if (isLoading) return;
    const url = new URL(window.location.href);
    if (selectedConj) {
      url.searchParams.set("pass", encodePassParam(selectedConj));
      url.searchParams.delete("sat");
    } else if (selectedSat) {
      url.searchParams.set("sat", selectedSat.NORAD_CAT_ID_STR);
      url.searchParams.delete("pass");
    } else {
      url.searchParams.delete("pass");
      url.searchParams.delete("sat");
    }
    window.history.replaceState(null, "", url.toString());
  }, [selectedConj, selectedSat, isLoading]);

  // Isolated animation clock loop (notifies only subscribed clock widgets, never root App)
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
        clockStore.set(simTimeRef.current, true);
      }
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [clockStore]);

  useEffect(() => {
    if (selectedSat) {
      satInspectorRef.current?.focus();
      setSatCopied(false);
    }
  }, [selectedSat]);

  const closeInspector = () => {
    setSelectedConj(null);
    setSelectedSat(null);
    setFollowFocus(false);
    const trigger = lastTriggerRef.current;
    lastTriggerRef.current = null;
    if (trigger && document.contains(trigger)) {
      window.requestAnimationFrame(() => trigger.focus());
    }
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isEditable =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);

      if (e.key === "Escape") {
        if (pickingGroundStation) {
          setPickingGroundStation(false);
          setPassModalOpen(true);
          return;
        }
        if (cdmModalOpen) {
          setCdmModalOpen(false);
          return;
        }
        if (passModalOpen) {
          setPassModalOpen(false);
          return;
        }
        if (toolsMenuOpen) {
          setToolsMenuOpen(false);
          return;
        }
        if (screenTleOpen) {
          setScreenTleOpen(false);
          return;
        }
        if (statusInfoOpen) {
          setStatusInfoOpen(false);
          return;
        }
        if (selectedConj || selectedSat) {
          closeInspector();
          return;
        }
        if (typeof window !== "undefined" && window.innerWidth <= 960 && sidebarOpen) {
          setSidebarOpen(false);
        }
        return;
      }

      if (isEditable) return;

      if (e.key === " ") {
        const isInteractive = Boolean(
          target?.closest(
            "button, a, [role='button'], [role='checkbox'], [role='tab'], [role='slider']",
          ),
        );
        if (isInteractive) return;
        e.preventDefault();
        setIsPlaying((prev) => !prev);
      } else if (e.key === "/") {
        e.preventDefault();
        setSidebarOpen(true);
        setSidebarTab("catalog");
        window.requestAnimationFrame(() => searchInputRef.current?.focus());
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    selectedConj,
    selectedSat,
    sidebarOpen,
    statusInfoOpen,
    toolsMenuOpen,
    screenTleOpen,
    passModalOpen,
    cdmModalOpen,
    pickingGroundStation,
  ]);

  useEffect(() => {
    try {
      window.localStorage.setItem("orbitguard.watchlist.v1", JSON.stringify(watchlistIds));
    } catch {
      // Ignore storage quota / private mode errors
    }
  }, [watchlistIds]);

  const watchlistSet = useMemo(() => new Set(watchlistIds), [watchlistIds]);

  const objectsById = useMemo(() => {
    const map = new Map<string, CatalogObject>();
    for (const obj of catalog?.objects ?? []) {
      map.set(obj.NORAD_CAT_ID_STR, obj);
    }
    return map;
  }, [catalog]);

  const filteredConjunctions = useMemo(() => {
    const list = conjReport?.CANDIDATES ?? [];
    const filtered = list.filter((c) => {
      if (hideDocked && c.RELATIVE_SPEED_KMS < 0.05) return false;
      if (conjFilter === "close") return c.MISS_DISTANCE_KM < 1.0;
      if (conjFilter === "fast") return c.RELATIVE_SPEED_KMS > 12.0;
      if (conjFilter === "stale") return c.OBJECT1.STALE_WARNING || c.OBJECT2.STALE_WARNING;
      return true;
    });
    return [...filtered].sort((a, b) => {
      if (conjSort === "tca") return Date.parse(a.TCA) - Date.parse(b.TCA);
      if (conjSort === "speed") return b.RELATIVE_SPEED_KMS - a.RELATIVE_SPEED_KMS;
      return a.MISS_DISTANCE_KM - b.MISS_DISTANCE_KM;
    });
  }, [conjReport, conjFilter, conjSort, hideDocked]);

  const filteredCatalog = useMemo(() => {
    const q = deferredSearch.trim().toLowerCase();
    return (catalog?.objects ?? []).filter((obj) => {
      const upperName = obj.OBJECT_NAME.toUpperCase();
      if (
        hideMegaConstellations &&
        (upperName.includes("STARLINK") || upperName.includes("ONEWEB"))
      ) {
        return false;
      }
      if (q) {
        const hitName = obj.OBJECT_NAME.toLowerCase().includes(q);
        const hitId = obj.NORAD_CAT_ID_STR.includes(q);
        if (!hitName && !hitId) return false;
      }
      if (altitudeBand !== null && classifyAltitudeBand(obj) !== altitudeBand) {
        return false;
      }
      if (catalogFilter === "priority") {
        return (
          obj.GROUPS.includes("stations") ||
          obj.GROUPS.includes("visual") ||
          obj.GROUPS.includes("last-30-days")
        );
      }
      if (catalogFilter === "fleet") return watchlistSet.has(obj.NORAD_CAT_ID_STR);
      if (catalogFilter === "stations") {
        return (
          obj.GROUPS.includes("stations") ||
          upperName.includes("ISS") ||
          upperName.includes("CSS") ||
          upperName.includes("TIANGONG")
        );
      }
      if (catalogFilter === "recent") return obj.GROUPS.includes("last-30-days");
      if (catalogFilter === "reentry") return isReentryWatchObject(obj);
      if (catalogFilter === "leo") return obj.REGIME === "LEO";
      if (catalogFilter === "meo") return obj.REGIME === "MEO";
      if (catalogFilter === "geo") return obj.REGIME === "GEO";
      if (catalogFilter === "heo") return obj.REGIME === "HEO";
      if (catalogFilter === "starlink") return upperName.includes("STARLINK");
      if (catalogFilter === "oneweb") return upperName.includes("ONEWEB");
      if (catalogFilter === "debris") {
        return (
          upperName.includes("DEB") ||
          upperName.includes("R/B") ||
          upperName.includes("ROCKET")
        );
      }
      if (catalogFilter === "stale") return obj.STALE_WARNING;
      return true;
    });
  }, [catalog, deferredSearch, catalogFilter, altitudeBand, hideMegaConstellations, watchlistSet]);

  const displayedCatalogCount =
    maxDisplayed === null
      ? filteredCatalog.length
      : Math.min(maxDisplayed, filteredCatalog.length);

  const visibleIds = useMemo(() => {
    const hasFilter =
      catalogFilter !== "all" ||
      altitudeBand !== null ||
      deferredSearch.trim() !== "" ||
      hideMegaConstellations ||
      maxDisplayed !== null;
    if (!hasFilter) {
      return null;
    }
    const cap = maxDisplayed === null ? filteredCatalog.length : maxDisplayed;
    const subset = filteredCatalog.slice(0, cap);
    return new Set(subset.map((o) => o.NORAD_CAT_ID_STR));
  }, [
    catalogFilter,
    altitudeBand,
    deferredSearch,
    hideMegaConstellations,
    maxDisplayed,
    filteredCatalog,
  ]);

  const handleSelectConjunction = (c: ConjunctionCandidate, triggerEl?: HTMLElement | null) => {
    if (triggerEl) lastTriggerRef.current = triggerEl;
    setSelectedConj(c);
    setSelectedSat(null);
    if (typeof window !== "undefined" && window.innerWidth <= 960) {
      setSidebarOpen(false);
    }
    jumpClock(new Date(new Date(c.TCA).getTime() - 45_000));
    setWarp(5);
    setIsPlaying(true);
    setFlyNonce((n) => n + 1);
  };

  const handleSelectSatellite = (obj: CatalogObject | null, triggerEl?: HTMLElement | null) => {
    if (obj === null) {
      setSelectedSat(null);
      setSelectedConj(null);
      setFollowFocus(false);
      return;
    }
    if (triggerEl) lastTriggerRef.current = triggerEl;
    setSelectedSat(obj);
    setSelectedConj(null);
    if (typeof window !== "undefined" && window.innerWidth <= 960) {
      setSidebarOpen(false);
    }
    setFlyNonce((n) => n + 1);
  };

  const handleJumpNow = () => {
    const target = meta?.window_start_utc
      ? Math.abs(Date.now() - new Date(meta.window_start_utc).getTime()) < 24 * 3600 * 1000
        ? new Date()
        : new Date(meta.window_start_utc)
      : new Date();
    jumpClock(target);
  };

  const copyCurrentUrl = () => {
    void navigator.clipboard?.writeText(window.location.href);
  };

  const hasRightInspector = selectedConj !== null || selectedSat !== null;
  const hasMobileOverlay = sidebarOpen || hasRightInspector;

  return (
    <div className="console-shell">
      <header className="topbar">
        <div className="topbar-left">
          <button
            type="button"
            className="icon-btn"
            aria-expanded={sidebarOpen}
            onClick={() => setSidebarOpen((o) => !o)}
            aria-label={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
            title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
          >
            <IconSidebar />
          </button>
          <h1 className="brand-wordmark">OrbitGuard</h1>
          <div className="status-popover-wrap">
            <button
              type="button"
              className="status-pill"
              aria-expanded={statusInfoOpen}
              onClick={() => setStatusInfoOpen((v) => !v)}
            >
              <span className="status-dot" aria-hidden="true" />
              <span>SGP4 screening</span>
            </button>
            {statusInfoOpen ? (
              <div className="status-popover" role="dialog" aria-label="Screening provenance">
                <strong>Non-operational SGP4 screening</strong>
                <p>
                  Uses public CelesTrak GP orbital elements without covariance matrices. Typical
                  in-track SGP4 drift is 1–3 km/day. Not for flight-safety decisions.
                </p>
                {meta ? (
                  <div className="provenance-block mono">
                    <div>Engine: v{meta.orbitguard_version}</div>
                    <div>Threshold: {meta.threshold_km} km (step {meta.coarse_step_s}s)</div>
                    <div>Catalog SHA: {meta.catalog_sha256.slice(0, 12)}…</div>
                    <div>Config SHA: {meta.config_sha256.slice(0, 12)}…</div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>

        <div className="topbar-summary">
          <span className="summary-item">
            <strong className="mono">
              {isLoading ? "…" : (catalog?.record_count ?? "—").toLocaleString()}
            </strong>{" "}
            {shardsLoading ? "loading fleet…" : "tracked"}
          </span>
          <span className="summary-divider" aria-hidden="true" />
          <span className="summary-item">
            <strong className="mono">{isLoading ? "…" : filteredConjunctions.length}</strong> close
            passes
          </span>
          {meta ? (
            <>
              <span className="summary-divider" aria-hidden="true" />
              <span className="summary-item muted">
                Updated {formatSyncShort(meta.last_updated_utc)}
              </span>
            </>
          ) : null}
        </div>

        <div className="topbar-right">
          <div className="tools-menu-wrap">
            <button
              type="button"
              className={
                groundStation || oemOverlay || toolsMenuOpen
                  ? "btn-ghost has-icon-right active-toggle"
                  : "btn-ghost has-icon-right"
              }
              aria-expanded={toolsMenuOpen}
              aria-haspopup="menu"
              onClick={() => setToolsMenuOpen((v) => !v)}
              disabled={isLoading || !catalog}
            >
              {groundStation || oemOverlay ? (
                <span className="tool-active-dot" aria-hidden="true" />
              ) : null}
              <span>Tools</span>
              <IconChevron size={12} />
            </button>
            {toolsMenuOpen ? (
              <div className="tools-menu" role="menu" aria-label="Orbital analysis tools">
                <button
                  type="button"
                  role="menuitem"
                  className="tools-menu-item"
                  onClick={() => {
                    setToolsMenuOpen(false);
                    if (!groundStation) setGroundStation(CITY_PRESETS[0]);
                    setPassModalOpen(true);
                  }}
                >
                  <IconPin />
                  <div>
                    <div className="tools-item-title">
                      Pass Predictor
                      {groundStation ? <span className="tools-item-tag">Active</span> : null}
                    </div>
                    <div className="field-sub">City AOS/MAX/LOS, visibility &amp; Doppler</div>
                  </div>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="tools-menu-item"
                  onClick={() => {
                    setToolsMenuOpen(false);
                    setScreenTleOpen(true);
                  }}
                >
                  <IconCrosshair />
                  <div>
                    <div className="tools-item-title">Screen Custom TLE</div>
                    <div className="field-sub">1-vs-catalog SGP4 screening in browser</div>
                  </div>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="tools-menu-item"
                  onClick={() => {
                    setToolsMenuOpen(false);
                    setOemModalOpen(true);
                  }}
                >
                  <IconFocus />
                  <div>
                    <div className="tools-item-title">
                      GP vs. OEM Overlay
                      {oemOverlay ? <span className="tools-item-tag">Active</span> : null}
                    </div>
                    <div className="field-sub">Compare GP against CCSDS OEM ephemeris</div>
                  </div>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="tools-menu-item"
                  onClick={() => {
                    setToolsMenuOpen(false);
                    setCdmModalOpen(true);
                  }}
                >
                  <IconCrosshair />
                  <div>
                    <div className="tools-item-title">
                      Inspect CCSDS CDM
                      {activeCdm ? <span className="tools-item-tag">Loaded</span> : null}
                    </div>
                    <div className="field-sub">Local 6&times;6 covariance &amp; Pc sensitivity</div>
                  </div>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="tools-menu-item"
                  onClick={() => {
                    setToolsMenuOpen(false);
                    setWatchlistModalOpen(true);
                  }}
                >
                  <IconFocus />
                  <div>
                    <div className="tools-item-title">
                      Fleet Watchlist
                      {watchlistIds.length > 0 ? (
                        <span className="tools-item-tag">{watchlistIds.length}</span>
                      ) : null}
                    </div>
                    <div className="field-sub">Custom NORAD list &amp; 1-to-many screening</div>
                  </div>
                </button>
              </div>
            ) : null}
          </div>
          <button
            type="button"
            className="btn-ghost has-icon-left"
            aria-label="Reset camera view"
            onClick={() => {
              setFollowFocus(false);
              setResetViewNonce((n) => n + 1);
            }}
          >
            <IconResetView />
            <span>Reset view</span>
          </button>
          <a
            className="btn-ghost has-icon-right link-btn"
            href="https://github.com/ackerman23/OrbitGuard"
            target="_blank"
            rel="noreferrer"
          >
            <span>GitHub</span>
            <IconExternal />
          </a>
        </div>
      </header>

      {error ? (
        <div className="error-banner" role="alert">
          {error}
        </div>
      ) : null}

      <div
        className="workspace"
        data-left={sidebarOpen ? "open" : "closed"}
        data-right={hasRightInspector ? "open" : "closed"}
      >
        {hasMobileOverlay ? (
          <div
            className="mobile-scrim"
            aria-hidden="true"
            onClick={() => {
              setSidebarOpen(false);
              closeInspector();
            }}
          />
        ) : null}

        {sidebarOpen ? (
          <Sidebar
            isLoading={isLoading}
            shardsLoading={shardsLoading}
            tab={sidebarTab}
            onTabChange={setSidebarTab}
            conjunctions={filteredConjunctions}
            conjFilter={conjFilter}
            onConjFilterChange={setConjFilter}
            conjSort={conjSort}
            onConjSortChange={setConjSort}
            hideDocked={hideDocked}
            onToggleHideDocked={() => setHideDocked((v) => !v)}
            selectedConjunction={selectedConj}
            onSelectConjunction={handleSelectConjunction}
            catalogObjects={filteredCatalog}
            allCatalogObjects={catalog?.objects ?? []}
            totalCatalogCount={catalog?.objects.length ?? 0}
            priorityCount={priorityCount}
            displayedCount={displayedCatalogCount}
            maxDisplayed={maxDisplayed}
            onMaxDisplayedChange={setMaxDisplayed}
            hideMegaConstellations={hideMegaConstellations}
            onToggleHideMegaConstellations={() => setHideMegaConstellations((v) => !v)}
            activeAltitudeBand={altitudeBand}
            onSelectAltitudeBand={setAltitudeBand}
            onShowRecentLaunches={() => {
              setAltitudeBand(null);
              setCatalogFilter("recent");
              setSidebarTab("catalog");
            }}
            watchlistCount={watchlistIds.length}
            searchQuery={searchQuery}
            onSearchChange={setSearchQuery}
            searchInputRef={searchInputRef}
            catalogFilter={catalogFilter}
            onCatalogFilterChange={setCatalogFilter}
            selectedSatId={selectedSat?.NORAD_CAT_ID_STR ?? null}
            onSelectSatellite={handleSelectSatellite}
          />
        ) : null}

        <main className="viewport-stage">
          <SceneErrorBoundary>
            <Suspense
              fallback={
                <div className="scene-fallback" aria-label="Loading 3D view">
                  Loading 3D orbital view…
                </div>
              }
            >
              {ricViewOpen && selectedConj && (
                <RicEncounterView
                  candidate={selectedConj}
                  objectsById={objectsById}
                  simTimeRef={simTimeRef}
                  cdmOverride={activeCdm}
                  onBackToGlobe={() => setRicViewOpen(false)}
                />
              )}
              <div
                style={{
                  display: ricViewOpen && selectedConj ? "none" : "contents",
                }}
              >
                <OrbitalGlobe
                  objects={catalog?.objects ?? []}
                  visibleIds={visibleIds}
                  simTimeRef={simTimeRef}
                  frame={frame}
                  followFocus={followFocus}
                  selectedId={selectedSat?.NORAD_CAT_ID_STR ?? null}
                  selectedConjunction={selectedConj}
                  oemOverlay={oemOverlay}
                  groundStation={groundStation}
                  pickingGroundStation={pickingGroundStation}
                  flyNonce={flyNonce}
                  resetViewNonce={resetViewNonce}
                  paused={Boolean(ricViewOpen && selectedConj)}
                  onSelectObject={(obj) => handleSelectSatellite(obj)}
                  onHoverObject={setHoveredSat}
                  onPickGroundStation={(latDeg, lonDeg) => {
                    setPickingGroundStation(false);
                    setGroundStation({
                      id: "globe-pin",
                      name: `${Math.abs(latDeg).toFixed(2)}°${latDeg >= 0 ? "N" : "S"}, ${Math.abs(lonDeg).toFixed(2)}°${lonDeg >= 0 ? "E" : "W"}`,
                      latDeg: Number(latDeg.toFixed(4)),
                      lonDeg: Number(lonDeg.toFixed(4)),
                      altM: 0,
                    });
                    setPassModalOpen(true);
                  }}
                  onTelemetryUpdate={setTelemetry}
                  onOemDivergenceUpdate={setOemDivergence}
                />
              </div>
            </Suspense>
          </SceneErrorBoundary>

          {pickingGroundStation ? (
            <div className="pick-banner" role="status">
              <IconPin />
              <span>Click anywhere on Earth to drop your ground-station pin</span>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  setPickingGroundStation(false);
                  setPassModalOpen(true);
                }}
              >
                Cancel
              </button>
            </div>
          ) : null}

          {!ricViewOpen && oemOverlay ? (
            <div className="oem-hud" role="status" aria-label="GP vs OEM divergence">
              <div className="oem-hud-head">
                <span className="oem-dot" aria-hidden="true" />
                <span className="oem-hud-title">
                  GP vs. OEM &middot; {oemOverlay.matchedSatName}
                </span>
                <button
                  type="button"
                  className="icon-btn"
                  style={{ width: 22, height: 22 }}
                  onClick={() => {
                    setOemOverlay(null);
                    setOemDivergence(null);
                  }}
                  aria-label="Clear OEM overlay"
                  title="Clear OEM overlay"
                >
                  <IconClose size={11} />
                </button>
              </div>
              {oemDivergence && oemDivergence.inWindow ? (
                <div className="oem-hud-metrics mono">
                  <span className="oem-total">
                    &Delta;r {oemDivergence.totalKm.toFixed(3)} km
                  </span>
                  <span className="oem-ric">
                    R {oemDivergence.radialKm >= 0 ? "+" : ""}
                    {oemDivergence.radialKm.toFixed(2)} &middot; I{" "}
                    {oemDivergence.inTrackKm >= 0 ? "+" : ""}
                    {oemDivergence.inTrackKm.toFixed(2)} &middot; C{" "}
                    {oemDivergence.crossTrackKm >= 0 ? "+" : ""}
                    {oemDivergence.crossTrackKm.toFixed(2)} km
                  </span>
                </div>
              ) : (
                <div className="oem-hud-metrics field-sub">
                  Clock outside OEM span &mdash;{" "}
                  <button
                    type="button"
                    className="link-inline"
                    onClick={() => jumpClock(new Date(oemOverlay.oem.startTimeMs))}
                  >
                    jump to OEM start
                  </button>
                </div>
              )}
            </div>
          ) : null}

          {selectedConj ? (
            <ReplayHud
              candidate={selectedConj}
              objectsById={objectsById}
              clockStore={clockStore}
            />
          ) : null}

          {hoveredSat ? (
            <div
              className="globe-tooltip"
              style={{
                left: `${hoveredSat.screenX + 14}px`,
                top: `${hoveredSat.screenY - 12}px`,
              }}
              aria-hidden="true"
            >
              <div className="tooltip-name">{hoveredSat.obj.OBJECT_NAME}</div>
              <div className="tooltip-meta mono">
                #{hoveredSat.obj.NORAD_CAT_ID_STR} &middot; {hoveredSat.altitudeKm.toFixed(0)} km
                &middot; {hoveredSat.obj.REGIME}
              </div>
            </div>
          ) : null}

          <div className="legend-wrap">
            {legendOpen ? (
              <div className="legend-pill" aria-label="Orbital marker legend">
                <span className="legend-item">
                  <svg width="11" height="11" viewBox="0 0 16 16" aria-hidden="true">
                    <path
                      d="M8 2L14 8L8 14L2 8Z"
                      fill="none"
                      stroke="#7dd3fc"
                      strokeWidth="1.8"
                    />
                    <circle cx="8" cy="8" r="1.8" fill="#7dd3fc" />
                  </svg>
                  Payload
                </span>
                <span className="legend-item">
                  <svg width="11" height="11" viewBox="0 0 16 16" aria-hidden="true">
                    <path d="M4 4L12 12M12 4L4 12" stroke="#d6a56e" strokeWidth="1.8" />
                  </svg>
                  Debris / R/B
                </span>
                <span className="legend-item">
                  <svg width="11" height="11" viewBox="0 0 16 16" aria-hidden="true">
                    <circle cx="8" cy="8" r="4.5" fill="none" stroke="#f8fafc" strokeWidth="1.5" />
                    <circle cx="8" cy="8" r="1.5" fill="#f8fafc" />
                  </svg>
                  Station
                </span>
                <span className="legend-item">
                  <span className="legend-stale-dot" aria-hidden="true" />
                  Stale GP
                </span>
                <button
                  type="button"
                  className="legend-toggle"
                  onClick={() => setLegendOpen(false)}
                  aria-label="Hide legend"
                >
                  <IconClose size={11} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="legend-collapsed-btn"
                onClick={() => setLegendOpen(true)}
              >
                Legend
              </button>
            )}
          </div>

          <TimeDock
            clockStore={clockStore}
            isPlaying={isPlaying}
            onTogglePlay={() => setIsPlaying((prev) => !prev)}
            warp={warp}
            onWarpChange={setWarp}
            frame={frame}
            onFrameChange={setFrame}
            onJumpNow={handleJumpNow}
          />
        </main>

        {selectedConj ? (
          <ConjunctionInspector
            candidate={selectedConj}
            objectsById={objectsById}
            clockStore={clockStore}
            followFocus={followFocus}
            ricViewOpen={ricViewOpen}
            onToggleRicView={() => setRicViewOpen((v) => !v)}
            onToggleFollow={() => {
              setFollowFocus((f) => !f);
              setFlyNonce((n) => n + 1);
            }}
            onCopyLink={copyCurrentUrl}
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
            onClose={() => {
              setRicViewOpen(false);
              closeInspector();
            }}
          />
        ) : selectedSat ? (
          <aside
            ref={satInspectorRef}
            tabIndex={-1}
            className="dock-right"
            aria-label="Selected satellite details"
          >
            <div className="insp-section insp-head">
              <div className="insp-head-top">
                <span className="regime-badge mono">{selectedSat.REGIME}</span>
                <div className="insp-head-actions">
                  <button
                    type="button"
                    className={followFocus ? "icon-btn active-toggle" : "icon-btn"}
                    aria-pressed={followFocus}
                    onClick={() => {
                      setFollowFocus((f) => !f);
                      setFlyNonce((n) => n + 1);
                    }}
                    aria-label={followFocus ? "Return to Earth view" : "Follow spacecraft"}
                    title={followFocus ? "Return to Earth view" : "Follow spacecraft"}
                  >
                    <IconFocus />
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => {
                      copyCurrentUrl();
                      setSatCopied(true);
                      window.setTimeout(() => setSatCopied(false), 1800);
                    }}
                    aria-label="Copy shareable link"
                    title={satCopied ? "Link copied" : "Copy shareable link"}
                  >
                    <IconCopy />
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={closeInspector}
                    aria-label="Close inspector"
                    title="Close inspector (Esc)"
                  >
                    <IconClose />
                  </button>
                </div>
              </div>
              <h2 className="sat-heading">{selectedSat.OBJECT_NAME}</h2>
              <div className="field-sub mono">
                NORAD #{selectedSat.NORAD_CAT_ID_STR} &nbsp;/&nbsp; {selectedSat.OBJECT_ID}
              </div>
              {satCopied ? (
                <div className="copied-hint">Shareable link copied to clipboard</div>
              ) : null}
            </div>

            <div className="insp-section">
              <div className="kpi-two-col">
                <div>
                  <div className="field-label">Geodetic altitude</div>
                  <div className="kpi-num mono">
                    {telemetry
                      ? `${telemetry.altitudeKm.toFixed(1)} km`
                      : `${selectedSat.PERIGEE_KM.toFixed(0)} km`}
                  </div>
                </div>
                <div>
                  <div className="field-label">Inertial speed (TEME)</div>
                  <div className="kpi-num mono">
                    {telemetry ? `${telemetry.speedKms.toFixed(2)} km/s` : "—"}
                  </div>
                </div>
              </div>
              {telemetry ? (
                <div className="tca-strip">
                  <span className="field-label">Sub-satellite position (WGS-84)</span>
                  <span className="mono tca-time">
                    {formatLatLon(telemetry.latitudeDeg, telemetry.longitudeDeg)}
                  </span>
                </div>
              ) : null}
            </div>

            <div className="insp-section">
              <dl className="kv-list">
                <div>
                  <dt>Perigee / Apogee</dt>
                  <dd className="mono">
                    {selectedSat.PERIGEE_KM.toFixed(1)} / {selectedSat.APOGEE_KM.toFixed(1)} km
                  </dd>
                </div>
                <div>
                  <dt>Inclination</dt>
                  <dd className="mono">{selectedSat.INCLINATION.toFixed(2)}&deg;</dd>
                </div>
                {telemetry ? (
                  <div>
                    <dt>Horizon radius</dt>
                    <dd className="mono">
                      {Math.round(
                        EARTH_RADIUS_KM * computeHorizonHalfAngleRad(telemetry.altitudeKm),
                      ).toLocaleString()}{" "}
                      km
                    </dd>
                  </div>
                ) : null}
                <div>
                  <dt>Element age</dt>
                  <dd className={selectedSat.STALE_WARNING ? "mono warn-inline" : "mono"}>
                    {Math.abs(selectedSat.ELEMENT_AGE_DAYS).toFixed(2)} d
                    {selectedSat.STALE_WARNING ? " (stale)" : ""}
                  </dd>
                </div>
                <div>
                  <dt>Groups</dt>
                  <dd className="mono">{selectedSat.GROUPS.join(", ")}</dd>
                </div>
              </dl>
              <button
                type="button"
                className="btn-ghost has-icon-left"
                style={{ width: "100%", marginTop: 12, justifyContent: "center" }}
                onClick={() => {
                  if (!groundStation) setGroundStation(CITY_PRESETS[0]);
                  setPassModalOpen(true);
                }}
              >
                <IconPin />
                <span>Predict passes over city</span>
              </button>
              <button
                type="button"
                className={
                  watchlistSet.has(selectedSat.NORAD_CAT_ID_STR)
                    ? "btn-ghost active-toggle"
                    : "btn-ghost"
                }
                style={{ width: "100%", marginTop: 8, justifyContent: "center" }}
                onClick={() => {
                  const nid = selectedSat.NORAD_CAT_ID_STR;
                  setWatchlistIds((prev) =>
                    prev.includes(nid) ? prev.filter((x) => x !== nid) : [...prev, nid],
                  );
                }}
              >
                {watchlistSet.has(selectedSat.NORAD_CAT_ID_STR)
                  ? "In My Fleet (remove)"
                  : "Add to My Fleet"}
              </button>
            </div>

            <SatelliteDossier sat={selectedSat} satcatSha={meta?.satcat_meta?.sha256} />
          </aside>
        ) : null}
      </div>

      {screenTleOpen && catalog ? (
        <ScreenTleModal
          objects={catalog.objects}
          onClose={() => setScreenTleOpen(false)}
          onSelectResult={(c) => handleSelectConjunction(c)}
        />
      ) : null}

      {oemModalOpen && catalog ? (
        <OemOverlayModal
          objects={catalog.objects}
          activeOverlay={oemOverlay}
          simTime={simTimeRef.current}
          onApplyOverlay={(overlay, jumpDate) => {
            setOemOverlay(overlay);
            setRicViewOpen(false);
            const matched = objectsById.get(overlay.matchedSatId) ?? null;
            if (matched) {
              setSelectedConj(null);
              setSelectedSat(matched);
            }
            jumpClock(jumpDate);
            setFlyNonce((n) => n + 1);
          }}
          onClearOverlay={() => {
            setOemOverlay(null);
            setOemDivergence(null);
          }}
          onClose={() => setOemModalOpen(false)}
        />
      ) : null}

      {passModalOpen && catalog ? (
        <PassPredictorModal
          objects={catalog.objects}
          selectedSat={selectedSat}
          station={groundStation ?? CITY_PRESETS[0]}
          simTime={simTimeRef.current}
          onStationChange={(st) => setGroundStation(st)}
          onClearStation={() => setGroundStation(null)}
          onRequestPickOnGlobe={() => {
            setPassModalOpen(false);
            setRicViewOpen(false);
            setPickingGroundStation(true);
          }}
          onJumpToPass={(pass: PassPrediction, st: GroundStation) => {
            setGroundStation(st);
            setPassModalOpen(false);
            setRicViewOpen(false);
            const matched = objectsById.get(pass.satId) ?? null;
            if (matched) {
              setSelectedConj(null);
              setSelectedSat(matched);
            }
            jumpClock(new Date(pass.maxElMs));
            setWarp(5);
            setIsPlaying(true);
            setFlyNonce((n) => n + 1);
          }}
          onClose={() => setPassModalOpen(false)}
        />
      ) : null}

      {cdmModalOpen ? (
        <CdmInspectorModal
          onOpenRicBPlane={(parsedCdm) => {
            setActiveCdm(parsedCdm);
            setCdmModalOpen(false);
            const syntheticConj: ConjunctionCandidate = {
              SCHEMA_VERSION: "ccsds-cdm-508.0-B-1",
              OPERATIONAL_STATUS: "CCSDS_CDM_CLIENT_LOCAL",
              CREATION_DATE: parsedCdm.creationDate || new Date().toISOString(),
              TCA: parsedCdm.tca,
              MISS_DISTANCE_KM: parsedCdm.missDistanceM / 1000,
              RELATIVE_SPEED_KMS: parsedCdm.relativeSpeedMs / 1000,
              REF_FRAME: "RTN",
              RELATIVE_POSITION_RIC_KM: [
                parsedCdm.relPosRtnM[0] / 1000,
                parsedCdm.relPosRtnM[1] / 1000,
                parsedCdm.relPosRtnM[2] / 1000,
              ],
              RELATIVE_VELOCITY_RIC_KMS: [
                parsedCdm.relVelRtnMs[0] / 1000,
                parsedCdm.relVelRtnMs[1] / 1000,
                parsedCdm.relVelRtnMs[2] / 1000,
              ],
              OBJECT1: {
                OBJECT_DESIGNATOR: parsedCdm.object1.designator,
                OBJECT_NAME: parsedCdm.object1.name,
                INTERNATIONAL_DESIGNATOR: parsedCdm.object1.intlDesignator,
                EPOCH: parsedCdm.creationDate || parsedCdm.tca,
                ELEMENT_AGE_DAYS: 0,
                STALE_WARNING: false,
              },
              OBJECT2: {
                OBJECT_DESIGNATOR: parsedCdm.object2.designator,
                OBJECT_NAME: parsedCdm.object2.name,
                INTERNATIONAL_DESIGNATOR: parsedCdm.object2.intlDesignator,
                EPOCH: parsedCdm.creationDate || parsedCdm.tca,
                ELEMENT_AGE_DAYS: 0,
                STALE_WARNING: false,
              },
              PROPAGATOR: "CCSDS CDM 6x6 RTN Covariance",
              SCREENING_THRESHOLD_KM: Math.max(1.0, (parsedCdm.missDistanceM / 1000) * 2.5),
              INPUT_CATALOG_SHA256: "client-local-cdm",
              CONFIG_SHA256: parsedCdm.messageId,
              COVARIANCE_SOURCE: "CCSDS_CDM_6X6",
            };
            setSelectedSat(null);
            setSelectedConj(syntheticConj);
            setRicViewOpen(true);
            const tcaDate = new Date(parsedCdm.tca);
            if (!Number.isNaN(tcaDate.getTime())) {
              jumpClock(tcaDate);
              setIsPlaying(false);
            }
          }}
          onClose={() => setCdmModalOpen(false)}
        />
      ) : null}

      {watchlistModalOpen && catalog ? (
        <WatchlistModal
          objects={catalog.objects}
          watchlistIds={watchlistIds}
          onWatchlistChange={setWatchlistIds}
          onHighlightFleet={() => {
            setAltitudeBand(null);
            setCatalogFilter("fleet");
            setSidebarTab("catalog");
            setWatchlistModalOpen(false);
          }}
          onSelectResult={(c) => handleSelectConjunction(c)}
          onClose={() => setWatchlistModalOpen(false)}
        />
      ) : null}
    </div>
  );
}
