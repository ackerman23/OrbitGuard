import { useEffect, useRef, useState, type RefObject } from "react";
import type { CatalogObject, ConjunctionCandidate } from "../types";
import type { AltitudeBandId } from "../lib/skyAnalytics";
import { IconCheck, IconSearch } from "./Icons";
import { SkyAnalyticsPanel } from "./SkyAnalyticsPanel";

export type SidebarTab = "conjunctions" | "catalog" | "sky";
export type ConjFilter = "all" | "close" | "fast" | "stale";
export type ConjSort = "miss" | "tca" | "speed";
export type CatalogFilter =
  | "all"
  | "priority"
  | "fleet"
  | "stations"
  | "recent"
  | "reentry"
  | "leo"
  | "meo"
  | "geo"
  | "heo"
  | "starlink"
  | "oneweb"
  | "debris"
  | "stale";

interface SidebarProps {
  isLoading: boolean;
  shardsLoading: boolean;
  tab: SidebarTab;
  onTabChange: (tab: SidebarTab) => void;
  conjunctions: ConjunctionCandidate[];
  conjFilter: ConjFilter;
  onConjFilterChange: (f: ConjFilter) => void;
  conjSort: ConjSort;
  onConjSortChange: (s: ConjSort) => void;
  hideDocked: boolean;
  onToggleHideDocked: () => void;
  selectedConjunction: ConjunctionCandidate | null;
  onSelectConjunction: (c: ConjunctionCandidate, triggerEl?: HTMLElement | null) => void;
  catalogObjects: CatalogObject[];
  allCatalogObjects: CatalogObject[];
  totalCatalogCount: number;
  priorityCount: number;
  displayedCount: number;
  maxDisplayed: number | null;
  onMaxDisplayedChange: (limit: number | null) => void;
  hideMegaConstellations: boolean;
  onToggleHideMegaConstellations: () => void;
  activeAltitudeBand: AltitudeBandId | null;
  onSelectAltitudeBand: (band: AltitudeBandId | null) => void;
  onShowRecentLaunches: () => void;
  watchlistCount: number;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  searchInputRef: RefObject<HTMLInputElement | null>;
  catalogFilter: CatalogFilter;
  onCatalogFilterChange: (f: CatalogFilter) => void;
  selectedSatId: string | null;
  onSelectSatellite: (obj: CatalogObject, triggerEl?: HTMLElement | null) => void;
}

const CONJ_ROW_H = 82;
const CAT_ROW_H = 62;
const OVERSCAN = 8;

function formatReadableTca(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.replace("T", " ").slice(5, 19);
  const month = d.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  const day = d.getUTCDate();
  const time = d.toISOString().slice(11, 19);
  return `${month} ${day}, ${time} UTC`;
}

export function Sidebar({
  isLoading,
  shardsLoading,
  tab,
  onTabChange,
  conjunctions,
  conjFilter,
  onConjFilterChange,
  conjSort,
  onConjSortChange,
  hideDocked,
  onToggleHideDocked,
  selectedConjunction,
  onSelectConjunction,
  catalogObjects,
  allCatalogObjects,
  totalCatalogCount,
  priorityCount,
  displayedCount,
  maxDisplayed,
  onMaxDisplayedChange,
  hideMegaConstellations,
  onToggleHideMegaConstellations,
  activeAltitudeBand,
  onSelectAltitudeBand,
  onShowRecentLaunches,
  watchlistCount,
  searchQuery,
  onSearchChange,
  searchInputRef,
  catalogFilter,
  onCatalogFilterChange,
  selectedSatId,
  onSelectSatellite,
}: SidebarProps) {
  const [conjScrollTop, setConjScrollTop] = useState(0);
  const [catScrollTop, setCatScrollTop] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(720);
  const conjListRef = useRef<HTMLDivElement | null>(null);
  const catListRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = tab === "conjunctions" ? conjListRef.current : catListRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const h = entries[0]?.contentRect.height;
      if (h && h > 100) setViewportHeight(h);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [tab]);

  useEffect(() => {
    if (catListRef.current) {
      catListRef.current.scrollTop = 0;
    }
    setCatScrollTop(0);
  }, [catalogFilter, searchQuery, hideMegaConstellations]);

  const conjStart = Math.max(0, Math.floor(conjScrollTop / CONJ_ROW_H) - OVERSCAN);
  const conjEnd = Math.min(
    conjunctions.length,
    Math.ceil((conjScrollTop + viewportHeight) / CONJ_ROW_H) + OVERSCAN,
  );

  const catStart = Math.max(0, Math.floor(catScrollTop / CAT_ROW_H) - OVERSCAN);
  const catEnd = Math.min(
    catalogObjects.length,
    Math.ceil((catScrollTop + viewportHeight) / CAT_ROW_H) + OVERSCAN,
  );

  return (
    <aside className="dock-left" aria-label="Close passes and satellite catalog">
      <div className="sidebar-top">
        <div className="seg-control" role="tablist" aria-label="Explorer views">
          <button
            type="button"
            role="tab"
            id="tab-conjunctions"
            aria-controls="panel-conjunctions"
            aria-selected={tab === "conjunctions"}
            className={tab === "conjunctions" ? "seg-tab active" : "seg-tab"}
            onClick={() => onTabChange("conjunctions")}
          >
            <span>Close passes</span>
            <span className="mono tab-count">{isLoading ? "…" : conjunctions.length}</span>
          </button>
          <button
            type="button"
            role="tab"
            id="tab-catalog"
            aria-controls="panel-catalog"
            aria-selected={tab === "catalog"}
            className={tab === "catalog" ? "seg-tab active" : "seg-tab"}
            onClick={() => onTabChange("catalog")}
          >
            <span>Catalog</span>
            <span className="mono tab-count">{isLoading ? "…" : catalogObjects.length}</span>
          </button>
          <button
            type="button"
            role="tab"
            id="tab-sky"
            aria-controls="panel-sky"
            aria-selected={tab === "sky"}
            className={tab === "sky" ? "seg-tab active" : "seg-tab"}
            onClick={() => onTabChange("sky")}
          >
            <span>Sky</span>
            {activeAltitudeBand ? <span className="tab-dot" aria-hidden="true" /> : null}
          </button>
        </div>
      </div>

      {tab === "conjunctions" ? (
        <div
          id="panel-conjunctions"
          role="tabpanel"
          aria-labelledby="tab-conjunctions"
          className="tabpanel-body"
        >
          <div className="panel-controls">
            <div className="chip-row" role="group" aria-label="Filter close passes">
              {(
                [
                  ["all", "All"],
                  ["close", "< 1 km"],
                  ["fast", "> 12 km/s"],
                  ["stale", "Stale"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={conjFilter === key}
                  className={conjFilter === key ? "chip active" : "chip"}
                  onClick={() => onConjFilterChange(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="controls-subrow">
              <button
                type="button"
                role="checkbox"
                aria-checked={hideDocked}
                className="custom-check-row"
                title="Excludes docked vehicles, formation flyers, and newly deployed satellite trains moving within 50 m/s of each other"
                onClick={onToggleHideDocked}
              >
                <span className={hideDocked ? "check-box checked" : "check-box"} aria-hidden="true">
                  {hideDocked ? <IconCheck /> : null}
                </span>
                <span>Hide docked / co-orbiting</span>
              </button>

              <label className="sort-select-wrap">
                <span className="sr-only">Sort close passes</span>
                <select
                  className="sort-select"
                  value={conjSort}
                  onChange={(e) => onConjSortChange(e.target.value as ConjSort)}
                >
                  <option value="miss">Closest</option>
                  <option value="tca">Soonest</option>
                  <option value="speed">Fastest</option>
                </select>
              </label>
            </div>
          </div>

          <div
            ref={conjListRef}
            className="scroll-list"
            onScroll={(e) => setConjScrollTop(e.currentTarget.scrollTop)}
          >
            {isLoading ? (
              <div className="skeleton-list" aria-label="Loading close passes">
                {Array.from({ length: 6 }).map((_, i) => (
                  <div key={i} className="skeleton-row">
                    <div className="skeleton-line w-45" />
                    <div className="skeleton-line w-85" />
                    <div className="skeleton-line w-60" />
                  </div>
                ))}
              </div>
            ) : conjunctions.length === 0 ? (
              <p className="empty-state">No close approaches match this filter.</p>
            ) : (
              <div
                style={{
                  height: `${conjunctions.length * CONJ_ROW_H}px`,
                  position: "relative",
                }}
              >
                <div
                  style={{
                    transform: `translateY(${conjStart * CONJ_ROW_H}px)`,
                  }}
                >
                  {conjunctions.slice(conjStart, conjEnd).map((c, offset) => {
                    const idx = conjStart + offset;
                    const isSelected =
                      selectedConjunction?.TCA === c.TCA &&
                      selectedConjunction.OBJECT1.OBJECT_DESIGNATOR ===
                        c.OBJECT1.OBJECT_DESIGNATOR &&
                      selectedConjunction.OBJECT2.OBJECT_DESIGNATOR ===
                        c.OBJECT2.OBJECT_DESIGNATOR;
                    const anyStale = c.OBJECT1.STALE_WARNING || c.OBJECT2.STALE_WARNING;
                    const severity =
                      c.MISS_DISTANCE_KM < 1.0
                        ? "sev-high"
                        : c.MISS_DISTANCE_KM < 3.0
                          ? "sev-med"
                          : "sev-low";

                    return (
                      <button
                        key={`${c.OBJECT1.OBJECT_DESIGNATOR}-${c.OBJECT2.OBJECT_DESIGNATOR}-${c.TCA}-${idx}`}
                        type="button"
                        aria-current={isSelected ? "true" : undefined}
                        className={`pass-row virt-conj ${severity}${isSelected ? " active" : ""}`}
                        onClick={(e) => onSelectConjunction(c, e.currentTarget)}
                      >
                        <div className="row-top">
                          <span className="miss-group">
                            <span className={`sev-dot ${severity}`} aria-hidden="true" />
                            <span className="row-miss mono">{c.MISS_DISTANCE_KM.toFixed(3)} km</span>
                          </span>
                          <span className="row-speed mono">
                            {c.RELATIVE_SPEED_KMS.toFixed(2)} km/s
                          </span>
                        </div>
                        <div className="row-pair">
                          <span>{c.OBJECT1.OBJECT_NAME}</span>
                          <span className="pair-slash" aria-hidden="true">
                            /
                          </span>
                          <span>{c.OBJECT2.OBJECT_NAME}</span>
                        </div>
                        <div className="row-meta">
                          <span className="mono">{formatReadableTca(c.TCA)}</span>
                          {anyStale ? <span className="stale-tag">Stale GP</span> : null}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      ) : tab === "sky" ? (
        <div
          id="panel-sky"
          role="tabpanel"
          aria-labelledby="tab-sky"
          className="tabpanel-body sky-scroll"
        >
          <SkyAnalyticsPanel
            objects={allCatalogObjects}
            activeAltitudeBand={activeAltitudeBand}
            onSelectAltitudeBand={onSelectAltitudeBand}
            onShowRecentLaunches={onShowRecentLaunches}
            onSelectSatellite={onSelectSatellite}
          />
        </div>
      ) : (
        <div
          id="panel-catalog"
          role="tabpanel"
          aria-labelledby="tab-catalog"
          className="tabpanel-body"
        >
          <div className="panel-controls">
            <div className="search-wrap">
              <IconSearch className="search-icon" />
              <input
                ref={searchInputRef}
                type="search"
                className="search-field"
                placeholder="Search by name or NORAD ID (/)"
                value={searchQuery}
                onChange={(e) => onSearchChange(e.target.value)}
                aria-label="Search satellite catalog"
              />
            </div>
            <div className="chip-row" role="group" aria-label="Filter catalog by orbit">
              {(
                [
                  ["all", "All"],
                  ["priority", "Priority"],
                  ...(watchlistCount > 0 ? ([["fleet", `My Fleet (${watchlistCount})`]] as const) : []),
                  ["stations", "Stations"],
                  ["leo", "LEO"],
                  ["meo", "MEO / GNSS"],
                  ["geo", "GEO"],
                  ["heo", "HEO"],
                  ["starlink", "Starlink"],
                  ["oneweb", "OneWeb"],
                  ["debris", "Debris"],
                  ["recent", "Just launched"],
                  ["reentry", "Re-entry"],
                  ["stale", "Stale"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={catalogFilter === key}
                  className={catalogFilter === key ? "chip active" : "chip"}
                  onClick={() => onCatalogFilterChange(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            <button
              type="button"
              role="checkbox"
              aria-checked={hideMegaConstellations}
              className={
                hideMegaConstellations ? "custom-check-row checked" : "custom-check-row"
              }
              onClick={onToggleHideMegaConstellations}
            >
              <span className="check-box" aria-hidden="true">
                {hideMegaConstellations ? <IconCheck size={11} /> : null}
              </span>
              <span>Hide mega-constellations (Starlink / OneWeb)</span>
            </button>

            {totalCatalogCount > 0 ? (
              <div className="density-box">
                <div className="density-head">
                  <span className="field-label">Globe density</span>
                  <span className="mono density-count">
                    {displayedCount.toLocaleString()} / {catalogObjects.length.toLocaleString()}
                    {shardsLoading ? " (loading…)" : ""}
                  </span>
                </div>
                <input
                  type="range"
                  className="density-slider"
                  aria-label="Maximum satellites displayed on globe"
                  min={Math.min(100, Math.max(1, catalogObjects.length))}
                  max={Math.max(1, catalogObjects.length)}
                  step={catalogObjects.length > 1000 ? 100 : 10}
                  value={
                    maxDisplayed === null
                      ? catalogObjects.length
                      : Math.min(maxDisplayed, catalogObjects.length)
                  }
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    onMaxDisplayedChange(v >= catalogObjects.length ? null : v);
                  }}
                />
                <div className="density-presets" role="group" aria-label="Satellite density presets">
                  {priorityCount > 0 && priorityCount < catalogObjects.length ? (
                    <button
                      type="button"
                      className={maxDisplayed === priorityCount ? "chip active" : "chip"}
                      onClick={() => onMaxDisplayedChange(priorityCount)}
                    >
                      Priority ({priorityCount})
                    </button>
                  ) : null}
                  {catalogObjects.length > 2500 ? (
                    <button
                      type="button"
                      className={maxDisplayed === 2500 ? "chip active" : "chip"}
                      onClick={() => onMaxDisplayedChange(2500)}
                    >
                      2.5k
                    </button>
                  ) : null}
                  {catalogObjects.length > 5000 ? (
                    <button
                      type="button"
                      className={maxDisplayed === 5000 ? "chip active" : "chip"}
                      onClick={() => onMaxDisplayedChange(5000)}
                    >
                      5k
                    </button>
                  ) : null}
                  <button
                    type="button"
                    className={maxDisplayed === null ? "chip active" : "chip"}
                    onClick={() => onMaxDisplayedChange(null)}
                  >
                    All ({catalogObjects.length.toLocaleString()})
                  </button>
                </div>
              </div>
            ) : null}
          </div>

          <div
            ref={catListRef}
            className="scroll-list"
            onScroll={(e) => setCatScrollTop(e.currentTarget.scrollTop)}
          >
            {isLoading ? (
              <div className="skeleton-list" aria-label="Loading satellite catalog">
                {Array.from({ length: 6 }).map((_, i) => (
                  <div key={i} className="skeleton-row">
                    <div className="skeleton-line w-70" />
                    <div className="skeleton-line w-50" />
                  </div>
                ))}
              </div>
            ) : catalogObjects.length === 0 ? (
              <p className="empty-state">No satellites match your search.</p>
            ) : (
              <div
                style={{
                  height: `${catalogObjects.length * CAT_ROW_H}px`,
                  position: "relative",
                }}
              >
                <div
                  style={{
                    transform: `translateY(${catStart * CAT_ROW_H}px)`,
                  }}
                >
                  {catalogObjects.slice(catStart, catEnd).map((obj) => {
                    const isSelected = selectedSatId === obj.NORAD_CAT_ID_STR;
                    return (
                      <button
                        key={obj.NORAD_CAT_ID_STR}
                        type="button"
                        aria-current={isSelected ? "true" : undefined}
                        className={`pass-row virt-cat sev-neutral${isSelected ? " active" : ""}`}
                        onClick={(e) => onSelectSatellite(obj, e.currentTarget)}
                      >
                        <div className="row-top">
                          <span className="cat-name">{obj.OBJECT_NAME}</span>
                          <span className="regime-badge mono">{obj.REGIME}</span>
                        </div>
                        <div className="row-meta">
                          <span className="mono">
                            #{obj.NORAD_CAT_ID_STR} &nbsp;{obj.PERIGEE_KM.toFixed(0)}–
                            {obj.APOGEE_KM.toFixed(0)} km
                          </span>
                          {obj.STALE_WARNING ? <span className="stale-tag">Stale</span> : null}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </aside>
  );
}
