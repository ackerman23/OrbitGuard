import type { CatalogObject, ConjunctionCandidate } from "../types";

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

function formatShortTca(iso: string): string {
  return iso.replace("T", " ").slice(5, 19);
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
    <aside className="dock-left" aria-label="Conjunctions and catalog explorer">
      <div className="panel-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "conjunctions"}
          className={tab === "conjunctions" ? "seg-tab active" : "seg-tab"}
          onClick={() => onTabChange("conjunctions")}
        >
          Conjunctions <span className="mono tab-count">{conjunctions.length}</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "catalog"}
          className={tab === "catalog" ? "seg-tab active" : "seg-tab"}
          onClick={() => onTabChange("catalog")}
        >
          Catalog <span className="mono tab-count">{catalogObjects.length}</span>
        </button>
      </div>

      {tab === "conjunctions" ? (
        <>
          <div className="panel-controls">
            <div className="chip-row">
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
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={hideDocked}
                onChange={onToggleHideDocked}
              />
              <span>Hide docked / co-flying (&lt; 0.05 km/s)</span>
            </label>
          </div>

          <div className="table-header mono">
            <span>Miss / Pair</span>
            <span>Speed</span>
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
                    className={`data-row ${severity}${isSelected ? " active" : ""}`}
                    onClick={() => onSelectConjunction(c)}
                  >
                    <div className="row-top">
                      <span className="row-miss mono">{c.MISS_DISTANCE_KM.toFixed(3)} km</span>
                      <span className="row-speed mono">{c.RELATIVE_SPEED_KMS.toFixed(2)} km/s</span>
                    </div>
                    <div className="row-pair">
                      {c.OBJECT1.OBJECT_NAME} <span className="muted">/</span> {c.OBJECT2.OBJECT_NAME}
                    </div>
                    <div className="row-meta mono">
                      {formatShortTca(c.TCA)} UTC
                      {anyStale ? <span className="warn-inline"> &middot; stale</span> : null}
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
            <input
              type="search"
              className="search-field"
              placeholder="Filter by satellite name or NORAD ID"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              aria-label="Filter satellite catalog"
            />
            <div className="chip-row">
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

          <div className="table-header mono">
            <span>Object</span>
            <span>Regime</span>
          </div>

          <div className="scroll-list">
            {catalogObjects.length === 0 ? (
              <p className="empty-state">No satellites match your query.</p>
            ) : (
              catalogObjects.slice(0, 180).map((obj) => {
                const isSelected = selectedSatId === obj.NORAD_CAT_ID_STR;
                return (
                  <button
                    key={obj.NORAD_CAT_ID_STR}
                    type="button"
                    className={`data-row sev-neutral${isSelected ? " active" : ""}`}
                    onClick={() => onSelectSatellite(obj)}
                  >
                    <div className="row-top">
                      <span className="row-pair">{obj.OBJECT_NAME}</span>
                      <span className="regime-badge mono">{obj.REGIME}</span>
                    </div>
                    <div className="row-meta mono">
                      #{obj.NORAD_CAT_ID_STR} &middot; {obj.PERIGEE_KM.toFixed(0)}–
                      {obj.APOGEE_KM.toFixed(0)} km
                      {obj.STALE_WARNING ? <span className="warn-inline"> &middot; stale</span> : null}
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
