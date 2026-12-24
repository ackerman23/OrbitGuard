import { useEffect, useMemo, useState } from "react";
import type { CatalogObject, SatcatRecord } from "../types";
import { buildSatelliteDossier, loadSatcatMeta } from "../lib/dossier";
import { IconExternal } from "./Icons";

interface SatelliteDossierProps {
  sat: CatalogObject;
  satcatSha?: string;
}

export function SatelliteDossier({ sat, satcatSha }: SatelliteDossierProps) {
  const [satcatMap, setSatcatMap] = useState<Record<string, SatcatRecord> | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    void loadSatcatMeta(satcatSha).then((records) => {
      if (!cancelled) {
        setSatcatMap(records);
        setLoading(false);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [satcatSha]);

  const satcatRow = satcatMap ? (satcatMap[sat.NORAD_CAT_ID_STR] ?? null) : null;
  const dossier = useMemo(() => buildSatelliteDossier(sat, satcatRow), [sat, satcatRow]);

  return (
    <div className="insp-section dossier-section">
      <div className="dossier-head">
        <span className="field-label">Mission Dossier</span>
        <span className={`dossier-status tone-${dossier.statusTone}`}>
          {loading && !satcatMap ? "Loading…" : dossier.statusLabel}
        </span>
      </div>

      <div className="dossier-category">{dossier.category}</div>
      <p className="dossier-summary">{dossier.missionSummary}</p>

      <dl className="kv-list">
        <div>
          <dt>Owner / Country</dt>
          <dd>{dossier.ownerLabel}</dd>
        </div>
        <div>
          <dt>Object type</dt>
          <dd>{dossier.objectTypeLabel}</dd>
        </div>
        {dossier.launchDate ? (
          <div>
            <dt>Launched</dt>
            <dd className="mono">
              {dossier.launchDate}
              {dossier.ageYears !== null ? ` (${dossier.ageYears.toFixed(1)} yr)` : ""}
            </dd>
          </div>
        ) : null}
        {dossier.launchSiteLabel ? (
          <div>
            <dt>Launch site</dt>
            <dd>{dossier.launchSiteLabel}</dd>
          </div>
        ) : null}
        {dossier.decayDate ? (
          <div>
            <dt>Decayed</dt>
            <dd className="mono warn-inline">{dossier.decayDate}</dd>
          </div>
        ) : dossier.designLifeLabel ? (
          <div>
            <dt>Expected life</dt>
            <dd>{dossier.designLifeLabel}</dd>
          </div>
        ) : null}
        {dossier.rcsM2 !== null ? (
          <div>
            <dt>Radar cross-section</dt>
            <dd className="mono">{dossier.rcsM2.toFixed(2)} m&sup2;</dd>
          </div>
        ) : null}
      </dl>

      {!dossier.decayDate ? (
        <p className="dossier-note">
          Natural re-entry timing depends heavily on solar flux (F10.7) and upper-atmosphere drag,
          so exact end-of-life dates cannot be predicted months ahead from GP elements alone.
        </p>
      ) : null}

      <div className="dossier-links">
        <a
          className="chip dossier-link"
          href={dossier.links.celestrak}
          target="_blank"
          rel="noopener noreferrer"
        >
          <span>CelesTrak</span>
          <IconExternal size={11} />
        </a>
        <a
          className="chip dossier-link"
          href={dossier.links.n2yo}
          target="_blank"
          rel="noopener noreferrer"
        >
          <span>N2YO</span>
          <IconExternal size={11} />
        </a>
        <a
          className="chip dossier-link"
          href={dossier.links.wikipedia}
          target="_blank"
          rel="noopener noreferrer"
        >
          <span>Wikipedia</span>
          <IconExternal size={11} />
        </a>
      </div>
    </div>
  );
}
