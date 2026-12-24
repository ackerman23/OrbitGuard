import { useMemo } from "react";
import type { CatalogObject } from "../types";
import {
  computeAltitudeHistogram,
  computeRecentLaunchClusters,
  computeReentryWatchlist,
  type AltitudeBandId,
} from "../lib/skyAnalytics";

interface SkyAnalyticsPanelProps {
  objects: CatalogObject[];
  activeAltitudeBand: AltitudeBandId | null;
  onSelectAltitudeBand: (band: AltitudeBandId | null) => void;
  onShowRecentLaunches: () => void;
  onSelectSatellite: (obj: CatalogObject, triggerEl?: HTMLElement | null) => void;
}

export function SkyAnalyticsPanel({
  objects,
  activeAltitudeBand,
  onSelectAltitudeBand,
  onShowRecentLaunches,
  onSelectSatellite,
}: SkyAnalyticsPanelProps) {
  const bins = useMemo(() => computeAltitudeHistogram(objects), [objects]);
  const recent = useMemo(() => computeRecentLaunchClusters(objects), [objects]);
  const reentry = useMemo(() => computeReentryWatchlist(objects, 30), [objects]);

  const maxLog = useMemo(() => {
    let m = 1;
    for (const b of bins) {
      const l = Math.log10(b.count + 1);
      if (l > m) m = l;
    }
    return m;
  }, [bins]);

  return (
    <div className="sky-panel">
      <section className="sky-card" aria-label="Altitude congestion histogram">
        <div className="sky-card-head">
          <div>
            <div className="field-label">Altitude congestion</div>
            <div className="field-sub">Click any orbital shell to isolate it on the globe</div>
          </div>
          {activeAltitudeBand ? (
            <button
              type="button"
              className="chip active"
              onClick={() => onSelectAltitudeBand(null)}
            >
              Clear shell
            </button>
          ) : null}
        </div>

        <div className="hist-list">
          {bins.map(({ band, count, percent }) => {
            const isActive = activeAltitudeBand === band.id;
            const barPct = count === 0 ? 0 : Math.max(6, (Math.log10(count + 1) / maxLog) * 100);
            return (
              <button
                key={band.id}
                type="button"
                aria-pressed={isActive}
                className={isActive ? "hist-row active" : "hist-row"}
                onClick={() => onSelectAltitudeBand(isActive ? null : band.id)}
                title={`${band.label} (${band.rangeLabel}) — ${band.shellHint}`}
              >
                <div className="hist-row-top">
                  <span className="hist-label">
                    {band.label} <span className="hist-range mono">{band.rangeLabel}</span>
                  </span>
                  <span className="hist-count mono">
                    {count.toLocaleString()} <span className="hist-pct">({percent.toFixed(1)}%)</span>
                  </span>
                </div>
                <div className="hist-bar-track">
                  <div className="hist-bar-fill" style={{ width: `${barPct}%` }} />
                </div>
                <div className="hist-hint">{band.shellHint}</div>
              </button>
            );
          })}
        </div>
      </section>

      <section className="sky-card" aria-label="What just launched">
        <div className="sky-card-head">
          <div>
            <div className="field-label">What just launched</div>
            <div className="field-sub mono">
              {recent.totalRecent.toLocaleString()} objects in last 30 days
            </div>
          </div>
          <button type="button" className="chip" onClick={onShowRecentLaunches}>
            Show all on globe
          </button>
        </div>

        {recent.clusters.length === 0 ? (
          <p className="field-sub">No recent-launch records in current bundle.</p>
        ) : (
          <div className="sky-mini-list">
            {recent.clusters.slice(0, 8).map((c) => (
              <button
                key={c.launchDesignator}
                type="button"
                className="sky-mini-row"
                onClick={(e) => onSelectSatellite(c.objects[0], e.currentTarget)}
              >
                <div className="sky-mini-main">
                  <span className="sky-mini-name">{c.sampleName}</span>
                  <span className="field-sub mono">Launch {c.launchDesignator}</span>
                </div>
                <span className="regime-badge mono">
                  {c.count} obj{c.count === 1 ? "" : "s"}
                </span>
              </button>
            ))}
          </div>
        )}
      </section>

      <section className="sky-card" aria-label="Re-entry and decay watchlist">
        <div className="sky-card-head">
          <div>
            <div className="field-label">Re-entry watchlist</div>
            <div className="field-sub">Perigee &lt; 350 km &middot; elevated atmospheric drag</div>
          </div>
          <span className="regime-badge mono">{reentry.length}</span>
        </div>

        {reentry.length === 0 ? (
          <p className="field-sub">No tracked objects currently below 350 km perigee.</p>
        ) : (
          <div className="sky-mini-list">
            {reentry.slice(0, 14).map((item) => (
              <button
                key={item.obj.NORAD_CAT_ID_STR}
                type="button"
                className="sky-mini-row"
                onClick={(e) => onSelectSatellite(item.obj, e.currentTarget)}
              >
                <div className="sky-mini-main">
                  <span className="sky-mini-name">{item.obj.OBJECT_NAME}</span>
                  <span className="field-sub mono">
                    Perigee {item.perigeeKm.toFixed(0)} km
                    {item.estDropKmPerDay !== null
                      ? ` · ~-${item.estDropKmPerDay.toFixed(1)} km/d`
                      : ` · B* ${item.bstar.toExponential(1)}`}
                  </span>
                </div>
                {item.highDrag ? <span className="stale-tag">High drag</span> : null}
              </button>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
