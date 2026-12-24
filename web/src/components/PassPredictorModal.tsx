import { useEffect, useMemo, useRef, useState } from "react";
import type { CatalogObject, GroundStation, PassPrediction } from "../types";
import type { AnalysisWorkerRequest, AnalysisWorkerResponse } from "../workers/analysisWorker";
import {
  azimuthToCompass,
  CITY_PRESETS,
  downloadTextFile,
  exportPassesToCsv,
  exportPassesToIcs,
} from "../lib/passUtils";
import { IconCalendar, IconCheck, IconClose, IconDownload, IconPin } from "./Icons";

type TargetScope = "selected" | "stations" | "priority";

interface PassPredictorModalProps {
  objects: CatalogObject[];
  selectedSat: CatalogObject | null;
  station: GroundStation;
  simTime: Date;
  onStationChange: (station: GroundStation) => void;
  onClearStation: () => void;
  onRequestPickOnGlobe: () => void;
  onJumpToPass: (pass: PassPrediction, station: GroundStation) => void;
  onClose: () => void;
}

function formatPassTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(5, 19);
  const mon = d.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  const day = d.getUTCDate();
  const hms = d.toISOString().slice(11, 19);
  return `${mon} ${day}, ${hms} UTC`;
}

function formatDuration(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m > 0 ? `${m}m ${String(rem).padStart(2, "0")}s` : `${rem}s`;
}

export function PassPredictorModal({
  objects,
  selectedSat,
  station,
  simTime,
  onStationChange,
  onClearStation,
  onRequestPickOnGlobe,
  onJumpToPass,
  onClose,
}: PassPredictorModalProps) {
  const [name, setName] = useState(station.name);
  const [latStr, setLatStr] = useState(station.latDeg.toFixed(4));
  const [lonStr, setLonStr] = useState(station.lonDeg.toFixed(4));
  const [altStr, setAltStr] = useState(String(Math.round(station.altM)));

  const [scope, setScope] = useState<TargetScope>(selectedSat ? "selected" : "stations");
  const [durationHours, setDurationHours] = useState<number>(48);
  const [minElDeg, setMinElDeg] = useState<number>(10);
  const [onlyVisible, setOnlyVisible] = useState<boolean>(false);

  const [passes, setPasses] = useState<PassPrediction[]>([]);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [geoStatus, setGeoStatus] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const jobIdRef = useRef<number>(0);

  useEffect(() => {
    setName(station.name);
    setLatStr(station.latDeg.toFixed(4));
    setLonStr(station.lonDeg.toFixed(4));
    setAltStr(String(Math.round(station.altM)));
  }, [station]);

  const targetObjects = useMemo(() => {
    if (scope === "selected" && selectedSat) {
      return [selectedSat];
    }
    if (scope === "stations") {
      const stations = objects.filter((o) => {
        const up = o.OBJECT_NAME.toUpperCase();
        return (
          o.GROUPS.includes("stations") ||
          up.includes("ISS (ZARYA)") ||
          up.includes("CSS (TIANHE)") ||
          up.includes("TIANGONG")
        );
      });
      return stations.length > 0 ? stations : objects.slice(0, 20);
    }
    const priority = objects.filter(
      (o) =>
        o.GROUPS.includes("stations") ||
        o.GROUPS.includes("visual") ||
        o.GROUPS.includes("last-30-days"),
    );
    return priority.length > 0 ? priority.slice(0, 180) : objects.slice(0, 150);
  }, [objects, scope, selectedSat]);

  useEffect(() => {
    const worker = new Worker(new URL("../workers/analysisWorker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent<AnalysisWorkerResponse>) => {
      const msg = e.data;
      if (msg.jobId !== jobIdRef.current) return;
      if (msg.type === "passes_progress") {
        setProgress({ done: msg.done, total: msg.total });
      } else if (msg.type === "passes_result") {
        setPasses(msg.passes);
        setElapsedMs(msg.elapsedMs);
        setIsRunning(false);
        setProgress(null);
      } else if (msg.type === "passes_error") {
        setError(msg.error);
        setIsRunning(false);
        setProgress(null);
      }
    };

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  const buildCurrentStation = (): GroundStation | null => {
    const latDeg = Number(latStr);
    const lonDeg = Number(lonStr);
    const altM = Number(altStr);
    if (!Number.isFinite(latDeg) || latDeg < -90 || latDeg > 90) {
      setError("Latitude must be between -90° and +90°.");
      return null;
    }
    if (!Number.isFinite(lonDeg) || lonDeg < -180 || lonDeg > 180) {
      setError("Longitude must be between -180° and +180°.");
      return null;
    }
    if (!Number.isFinite(altM) || altM < -500 || altM > 10000) {
      setError("Altitude must be between -500 m and 10,000 m.");
      return null;
    }
    return {
      id: station.id,
      name: name.trim() || `${latDeg.toFixed(2)}°, ${lonDeg.toFixed(2)}°`,
      latDeg,
      lonDeg,
      altM,
    };
  };

  const runPrediction = (overrideStation?: GroundStation) => {
    const activeStation = overrideStation ?? buildCurrentStation();
    if (!activeStation || !workerRef.current) return;
    setError(null);
    onStationChange(activeStation);
    const nextJobId = jobIdRef.current + 1;
    jobIdRef.current = nextJobId;
    setIsRunning(true);
    setProgress({ done: 0, total: targetObjects.length });

    const req: AnalysisWorkerRequest = {
      type: "predict_passes",
      jobId: nextJobId,
      objects: targetObjects,
      station: activeStation,
      startMs: simTime.getTime(),
      durationHours,
      minElevationDeg: minElDeg,
      onlyVisible,
      maxPasses: 300,
    };
    workerRef.current.postMessage(req);
  };

  // Auto-run once on open or when station/scope/filters change cleanly
  useEffect(() => {
    runPrediction(station);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [station.latDeg, station.lonDeg, station.altM, scope, durationHours, minElDeg, onlyVisible]);

  const handleUseMyLocation = () => {
    if (typeof navigator === "undefined" || !navigator.geolocation) {
      setGeoStatus("Geolocation is not supported in this browser.");
      return;
    }
    setGeoStatus("Requesting browser location…");
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setGeoStatus(null);
        const next: GroundStation = {
          id: "my-location",
          name: "My Location",
          latDeg: Number(pos.coords.latitude.toFixed(4)),
          lonDeg: Number(pos.coords.longitude.toFixed(4)),
          altM: Math.round(pos.coords.altitude ?? 0),
        };
        onStationChange(next);
      },
      (err) => {
        setGeoStatus(err.message || "Location permission denied.");
      },
      { enableHighAccuracy: false, timeout: 8000 },
    );
  };

  const handlePresetChange = (presetId: string) => {
    const found = CITY_PRESETS.find((c) => c.id === presetId);
    if (found) {
      onStationChange(found);
    }
  };

  const handleExportCsv = () => {
    const active = buildCurrentStation();
    if (!active || passes.length === 0) return;
    const slug = active.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    downloadTextFile(
      `orbitguard-passes-${slug || "station"}.csv`,
      exportPassesToCsv(passes, active),
      "text/csv;charset=utf-8",
    );
  };

  const handleExportIcs = () => {
    const active = buildCurrentStation();
    if (!active || passes.length === 0) return;
    const slug = active.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    downloadTextFile(
      `orbitguard-passes-${slug || "station"}.ics`,
      exportPassesToIcs(passes, active),
      "text/calendar;charset=utf-8",
    );
  };

  const visibleCount = useMemo(
    () => passes.filter((p) => p.isVisibleNakedEye).length,
    [passes],
  );

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="City and ground-station pass predictor"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card modal-wide">
        <div className="modal-head">
          <div>
            <h2>Ground-Station Pass Predictor</h2>
            <p className="field-sub">
              Predict AOS / MAX EL / LOS, naked-eye twilight visibility, and Doppler shift off-thread
              via SGP4.
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close pass predictor"
          >
            <IconClose />
          </button>
        </div>

        <div className="modal-body">
          <div className="pass-grid">
            <div className="modal-field">
              <label className="field-label" htmlFor="pass-city-preset">
                City / Ground Station
              </label>
              <select
                id="pass-city-preset"
                className="modal-select"
                value={CITY_PRESETS.some((c) => c.id === station.id) ? station.id : "custom"}
                onChange={(e) => handlePresetChange(e.target.value)}
              >
                {CITY_PRESETS.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
                {!CITY_PRESETS.some((c) => c.id === station.id) ? (
                  <option value="custom">Custom ({station.name})</option>
                ) : null}
              </select>
            </div>

            <div className="modal-field">
              <label className="field-label" htmlFor="pass-station-name">
                Station Label
              </label>
              <input
                id="pass-station-name"
                type="text"
                className="search-field"
                style={{ paddingLeft: 10 }}
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>
          </div>

          <div className="pass-coords-row">
            <label className="modal-field">
              <span className="field-label">Lat (&deg;N)</span>
              <input
                type="number"
                step="0.001"
                className="search-field mono"
                style={{ paddingLeft: 10 }}
                value={latStr}
                onChange={(e) => setLatStr(e.target.value)}
              />
            </label>
            <label className="modal-field">
              <span className="field-label">Lon (&deg;E)</span>
              <input
                type="number"
                step="0.001"
                className="search-field mono"
                style={{ paddingLeft: 10 }}
                value={lonStr}
                onChange={(e) => setLonStr(e.target.value)}
              />
            </label>
            <label className="modal-field">
              <span className="field-label">Alt (m)</span>
              <input
                type="number"
                step="10"
                className="search-field mono"
                style={{ paddingLeft: 10 }}
                value={altStr}
                onChange={(e) => setAltStr(e.target.value)}
              />
            </label>
            <div className="pass-loc-actions">
              <button
                type="button"
                className="btn-ghost has-icon-left"
                onClick={onRequestPickOnGlobe}
                title="Click anywhere on the 3D globe to place your station pin"
              >
                <IconPin />
                <span>Pick on globe</span>
              </button>
              <button
                type="button"
                className="btn-ghost"
                onClick={handleUseMyLocation}
                title="Use browser geolocation"
              >
                Use my location
              </button>
            </div>
          </div>

          {geoStatus ? <p className="field-sub">{geoStatus}</p> : null}

          <div className="pass-controls-bar">
            <div className="chip-row" role="group" aria-label="Target satellites">
              {selectedSat ? (
                <button
                  type="button"
                  className={scope === "selected" ? "chip active" : "chip"}
                  onClick={() => setScope("selected")}
                >
                  {selectedSat.OBJECT_NAME}
                </button>
              ) : null}
              <button
                type="button"
                className={scope === "stations" ? "chip active" : "chip"}
                onClick={() => setScope("stations")}
              >
                Stations &amp; ISS
              </button>
              <button
                type="button"
                className={scope === "priority" ? "chip active" : "chip"}
                onClick={() => setScope("priority")}
              >
                Bright / Priority
              </button>
            </div>

            <div className="pass-selects">
              <label className="sort-select-wrap">
                <span className="sr-only">Prediction window</span>
                <select
                  className="sort-select"
                  value={durationHours}
                  onChange={(e) => setDurationHours(Number(e.target.value))}
                >
                  <option value={24}>Next 24 h</option>
                  <option value={48}>Next 48 h</option>
                  <option value={72}>Next 72 h</option>
                  <option value={168}>Next 7 days</option>
                </select>
              </label>

              <label className="sort-select-wrap">
                <span className="sr-only">Minimum elevation mask</span>
                <select
                  className="sort-select"
                  value={minElDeg}
                  onChange={(e) => setMinElDeg(Number(e.target.value))}
                >
                  <option value={5}>El &ge; 5&deg;</option>
                  <option value={10}>El &ge; 10&deg;</option>
                  <option value={20}>El &ge; 20&deg;</option>
                  <option value={30}>El &ge; 30&deg;</option>
                </select>
              </label>

              <button
                type="button"
                className="btn-primary"
                onClick={() => runPrediction()}
                disabled={isRunning}
              >
                {isRunning ? "Computing…" : "Recompute"}
              </button>
            </div>
          </div>

          <div className="pass-subbar">
            <button
              type="button"
              role="checkbox"
              aria-checked={onlyVisible}
              className={onlyVisible ? "custom-check-row checked" : "custom-check-row"}
              onClick={() => setOnlyVisible((v) => !v)}
            >
              <span className="check-box" aria-hidden="true">
                {onlyVisible ? <IconCheck size={11} /> : null}
              </span>
              <span>Naked-eye visible only (observer in twilight, satellite sunlit)</span>
            </button>

            <div className="pass-export-actions">
              <button
                type="button"
                className="btn-ghost has-icon-left"
                onClick={handleExportCsv}
                disabled={passes.length === 0}
              >
                <IconDownload />
                <span>CSV</span>
              </button>
              <button
                type="button"
                className="btn-ghost has-icon-left"
                onClick={handleExportIcs}
                disabled={passes.length === 0}
              >
                <IconCalendar />
                <span>iCal (.ics)</span>
              </button>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  onClearStation();
                  onClose();
                }}
              >
                Clear pin
              </button>
            </div>
          </div>

          {error ? <div className="modal-error">{error}</div> : null}

          <div className="pass-summary-line mono">
            {isRunning && progress ? (
              <span>
                Scanning {progress.done} / {progress.total} satellites…
              </span>
            ) : (
              <span>
                {passes.length} pass{passes.length === 1 ? "" : "es"} found ({visibleCount}{" "}
                naked-eye visible)
                {elapsedMs !== null ? ` · ${elapsedMs} ms` : ""}
              </span>
            )}
          </div>

          <div className="pass-list">
            {!isRunning && passes.length === 0 ? (
              <p className="empty-state">
                No passes above {minElDeg}&deg; in the next {durationHours} h
                {onlyVisible ? " with naked-eye twilight visibility" : ""}.
              </p>
            ) : (
              passes.map((p) => {
                const doppler437Khz = ((p.maxDopplerPpm * 437.0) / 1000.0).toFixed(1);
                return (
                  <button
                    key={p.id}
                    type="button"
                    className="pass-result-row"
                    onClick={() => {
                      const active = buildCurrentStation() ?? station;
                      onJumpToPass(p, active);
                    }}
                  >
                    <div className="pass-row-main">
                      <div className="pass-row-title">
                        <strong>{p.satName}</strong>
                        <span className="regime-badge mono">{p.regime}</span>
                        {p.isVisibleNakedEye ? (
                          <span className="vis-pill">Visible</span>
                        ) : null}
                      </div>
                      <div className="pass-row-times mono">
                        AOS {formatPassTime(p.aosUtc)} &middot; {formatDuration(p.durationSec)}
                      </div>
                    </div>
                    <div className="pass-row-metrics mono">
                      <span className="pass-el-kpi">
                        {p.maxElevationDeg.toFixed(1)}&deg; max
                      </span>
                      <span className="field-sub">
                        {azimuthToCompass(p.aosAzimuthDeg)} &rarr;{" "}
                        {azimuthToCompass(p.losAzimuthDeg)} &middot; {p.minRangeKm.toFixed(0)} km
                        &middot; &plusmn;{doppler437Khz} kHz @ 437 MHz
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
