import type { CatalogObject, ConjunctionCandidate } from "../types";
import { IconCheck, IconSearch } from "./Icons";

export type SidebarTab = "conjunctions" | "catalog";
export type ConjFilter = "all" | "close" | "fast" | "stale";
export type CatalogFilter = "all" | "stations" | "recent" | "leo" | "high" | "stale";

interface SidebarProps {
  tab: SidebarTab;
  onTabChange: (tab: SidebarTab) => void;
  conjunctions: ConjunctionCandidate[];
  conjFilter: ConjFilter;
  onConjFilterChange: (f: ConjFilter) => void;
  hideDocked: boolean;
  onToggleHideDocked: () => void;
  selectedConjunction: ConjunctionCandidate | null;
  onSelectConjunction: (c: ConjunctionCandidate) => void;
  catalogObjects: CatalogObject[];
  searchQuery: string;
  onSearchChange: (q: string) => void;
  catalogFilter: CatalogFilter;
  onCatalogFilterChange: (f: CatalogFilter) => void;
  selectedSatId: string | null;
  onSelectSatellite: (obj: CatalogObject) => void;
}

function formatReadableTca(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.replace("T", " ").slice(5, 19);
  const month = d.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  const day = d.getUTCDate();
  const time = d.toISOString().slice(11, 19);
  return `${month} ${day}, ${time} UTC`;
}

export function Sidebar({
  tab,
  onTabChange,
  conjunctions,
  conjFilter,
  onConjFilterChange,
  hideDocked,
  onToggleHideDocked,
  selectedConjunction,
  onSelectConjunction,
  catalogObjects,
  searchQuery,
  onSearchChange,
  catalogFilter,
  onCatalogFilterChange,
  selectedSatId,
  onSelectSatellite,
}: SidebarProps) {
  return (
    <aside className="dock-left" aria-label="Close passes and satellite catalog">
      <div className="sidebar-top">
        <div className="seg-control" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "conjunctions"}
            className={tab === "conjunctions" ? "seg-tab active" : "seg-tab"}
            onClick={() => onTabChange("conjunctions")}
          >
            <span>Close passes</span>
            <span className="mono tab-count">{conjunctions.length}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "catalog"}
            className={tab === "catalog" ? "seg-tab active" : "seg-tab"}
            onClick={() => onTabChange("catalog")}
          >
            <span>Catalog</span>
            <span className="mono tab-count">{catalogObjects.length}</span>
          </button>
        </div>
      </div>

      {tab === "conjunctions" ? (
        <>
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
                  className={conjFilter === key ? "chip active" : "chip"}
                  onClick={() => onConjFilterChange(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            <button
              type="button"
              role="checkbox"
              aria-checked={hideDocked}
              className="custom-check-row"
              onClick={onToggleHideDocked}
            >
              <span className={hideDocked ? "check-box checked" : "check-box"} aria-hidden="true">
                {hideDocked ? <IconCheck /> : null}
              </span>
              <span>Hide docked pairs (&lt; 0.05 km/s)</span>
            </button>
          </div>

          <div className="scroll-list">
            {conjunctions.length === 0 ? (
              <p className="empty-state">No close approaches match this filter.</p>
            ) : (
              conjunctions.map((c, idx) => {
                const isSelected =
                  selectedConjunction?.TCA === c.TCA &&
                  selectedConjunction.OBJECT1.OBJECT_DESIGNATOR === c.OBJECT1.OBJECT_DESIGNATOR &&
                  selectedConjunction.OBJECT2.OBJECT_DESIGNATOR === c.OBJECT2.OBJECT_DESIGNATOR;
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
                    className={`pass-row ${severity}${isSelected ? " active" : ""}`}
                    onClick={() => onSelectConjunction(c)}
                  >
                    <div className="row-top">
                      <span className="miss-group">
                        <span className={`sev-dot ${severity}`} aria-hidden="true" />
                        <span className="row-miss mono">{c.MISS_DISTANCE_KM.toFixed(3)} km</span>
                      </span>
                      <span className="row-speed mono">{c.RELATIVE_SPEED_KMS.toFixed(2)} km/s</span>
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
              })
            )}
          </div>
        </>
      ) : (
        <>
          <div className="panel-controls">
            <div className="search-wrap">
              <IconSearch className="search-icon" />
              <input
                type="search"
                className="search-field"
                placeholder="Search by name or NORAD ID"
                value={searchQuery}
                onChange={(e) => onSearchChange(e.target.value)}
                aria-label="Search satellite catalog"
              />
            </div>
            <div className="chip-row" role="group" aria-label="Filter catalog by orbit">
              {(
                [
                  ["all", "All"],
                  ["stations", "Stations"],
                  ["recent", "Recent"],
                  ["leo", "LEO"],
                  ["high", "MEO/GEO"],
                  ["stale", "Stale"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={catalogFilter === key ? "chip active" : "chip"}
                  onClick={() => onCatalogFilterChange(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="scroll-list">
            {catalogObjects.length === 0 ? (
              <p className="empty-state">No satellites match your search.</p>
            ) : (
              catalogObjects.slice(0, 180).map((obj) => {
                const isSelected = selectedSatId === obj.NORAD_CAT_ID_STR;
                return (
                  <button
                    key={obj.NORAD_CAT_ID_STR}
                    type="button"
                    className={`pass-row sev-neutral${isSelected ? " active" : ""}`}
                    onClick={() => onSelectSatellite(obj)}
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
              })
            )}
          </div>
        </>
      )}
    </aside>
  );
}
