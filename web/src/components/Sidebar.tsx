import type { CatalogObject, ConjunctionCandidate } from "../types";

export type SidebarTab = "conjunctions" | "catalog";
export type ConjFilter = "all" | "close" | "fast" | "stale";
export type CatalogFilter = "all" | "stations" | "recent" | "leo" | "high" | "stale";

interface SidebarProps {
  isOpen: boolean;
  onToggleOpen: () => void;
  tab: SidebarTab;
  onTabChange: (tab: SidebarTab) => void;
  conjunctions: ConjunctionCandidate[];
  conjFilter: ConjFilter;
  onConjFilterChange: (f: ConjFilter) => void;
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
  return iso.replace("T", " ").slice(5, 19) + " UTC";
}

export function Sidebar({
  isOpen,
  onToggleOpen,
  tab,
  onTabChange,
  conjunctions,
  conjFilter,
  onConjFilterChange,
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
  if (!isOpen) {
    return (
      <button
        type="button"
        className="hud-panel sidebar-reopen-btn"
        onClick={onToggleOpen}
      >
        Explore ({conjunctions.length} passes)
      </button>
    );
  }

  return (
    <aside className="hud-panel sidebar" aria-label="Conjunctions and catalog explorer">
      <div className="sidebar-top">
        <div className="tab-row" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "conjunctions"}
            className={tab === "conjunctions" ? "tab-btn active" : "tab-btn"}
            onClick={() => onTabChange("conjunctions")}
          >
            Passes <span className="mono count-chip">{conjunctions.length}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "catalog"}
            className={tab === "catalog" ? "tab-btn active" : "tab-btn"}
            onClick={() => onTabChange("catalog")}
          >
            Catalog <span className="mono count-chip">{catalogObjects.length}</span>
          </button>
        </div>
        <button
          type="button"
          className="ghost-btn compact-btn"
          onClick={onToggleOpen}
          aria-label="Collapse sidebar"
        >
          Hide
        </button>
      </div>

      {tab === "conjunctions" ? (
        <>
          <div className="filter-pills">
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
                className={conjFilter === key ? "pill-btn active" : "pill-btn"}
                onClick={() => onConjFilterChange(key)}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="sidebar-list">
            {conjunctions.length === 0 ? (
              <p className="empty-state">No close approaches match this filter.</p>
            ) : (
              conjunctions.map((c, idx) => {
                const isSelected =
                  selectedConjunction?.TCA === c.TCA &&
                  selectedConjunction.OBJECT1.OBJECT_DESIGNATOR === c.OBJECT1.OBJECT_DESIGNATOR &&
                  selectedConjunction.OBJECT2.OBJECT_DESIGNATOR === c.OBJECT2.OBJECT_DESIGNATOR;
                const anyStale = c.OBJECT1.STALE_WARNING || c.OBJECT2.STALE_WARNING;

                return (
                  <button
                    key={`${c.OBJECT1.OBJECT_DESIGNATOR}-${c.OBJECT2.OBJECT_DESIGNATOR}-${c.TCA}-${idx}`}
                    type="button"
                    className={isSelected ? "list-item active" : "list-item"}
                    onClick={() => onSelectConjunction(c)}
                  >
                    <div className="item-top-row">
                      <span className={c.MISS_DISTANCE_KM < 1.0 ? "miss-tag hot mono" : "miss-tag mono"}>
                        {c.MISS_DISTANCE_KM.toFixed(3)} km
                      </span>
                      <span className="speed-tag mono">{c.RELATIVE_SPEED_KMS.toFixed(1)} km/s</span>
                    </div>
                    <div className="item-names">
                      {c.OBJECT1.OBJECT_NAME} <span className="vs-sep">vs</span> {c.OBJECT2.OBJECT_NAME}
                    </div>
                    <div className="item-sub mono">
                      {formatShortTca(c.TCA)}
                      {anyStale ? <span className="warn-inline"> &bull; stale</span> : null}
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </>
      ) : (
        <>
          <input
            type="search"
            className="search-input"
            placeholder="Search name or NORAD ID..."
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            aria-label="Search satellite catalog"
          />
          <div className="filter-pills">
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
                className={catalogFilter === key ? "pill-btn active" : "pill-btn"}
                onClick={() => onCatalogFilterChange(key)}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="sidebar-list">
            {catalogObjects.length === 0 ? (
              <p className="empty-state">No satellites match your search.</p>
            ) : (
              catalogObjects.slice(0, 150).map((obj) => {
                const isSelected = selectedSatId === obj.NORAD_CAT_ID_STR;
                return (
                  <button
                    key={obj.NORAD_CAT_ID_STR}
                    type="button"
                    className={isSelected ? "list-item active" : "list-item"}
                    onClick={() => onSelectSatellite(obj)}
                  >
                    <div className="item-top-row">
                      <span className="item-names">{obj.OBJECT_NAME}</span>
                      <span className="regime-tag mono">{obj.REGIME}</span>
                    </div>
                    <div className="item-sub mono">
                      NORAD {obj.NORAD_CAT_ID_STR} &bull; {obj.PERIGEE_KM.toFixed(0)}–
                      {obj.APOGEE_KM.toFixed(0)} km
                      {obj.STALE_WARNING ? <span className="warn-inline"> &bull; stale</span> : null}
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
