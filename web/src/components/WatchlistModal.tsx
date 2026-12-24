import { useEffect, useMemo, useRef, useState } from "react";
import type { CatalogObject, ConjunctionCandidate } from "../types";
import { IconClose } from "./Icons";

interface WatchlistModalProps {
  objects: CatalogObject[];
  watchlistIds: string[];
  onWatchlistChange: (ids: string[]) => void;
  onHighlightFleet: () => void;
  onSelectResult: (c: ConjunctionCandidate) => void;
  onClose: () => void;
}

const DEMO_FLEET_IDS = ["25544", "48274", "20580"]; // ISS, Tiangong (CSS), Hubble

export function WatchlistModal({
  objects,
  watchlistIds,
  onWatchlistChange,
  onHighlightFleet,
  onSelectResult,
  onClose,
}: WatchlistModalProps) {
  const [inputText, setInputText] = useState("");
  const [hours, setHours] = useState(24);
  const [thresholdKm, setThresholdKm] = useState(10);
  const [isRunning, setIsRunning] = useState(false);
  const [results, setResults] = useState<ConjunctionCandidate[] | null>(null);
  const [pairsScreened, setPairsScreened] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const workerRef = useRef<Worker | null>(null);

  const byId = useMemo(() => {
    const m = new Map<string, CatalogObject>();
    for (const o of objects) m.set(o.NORAD_CAT_ID_STR, o);
    return m;
  }, [objects]);

  useEffect(() => {
    return () => {
      workerRef.current?.terminate();
      workerRef.current = null;
    };
  }, []);

  const handleAddIds = () => {
    const tokens = inputText
      .split(/[\s,;]+/)
      .map((t) => t.trim().replace(/^0+/, "") || "")
      .filter((t) => /^\d+$/.test(t));
    if (tokens.length === 0) return;
    const merged = Array.from(new Set([...watchlistIds, ...tokens])).slice(0, 25);
    onWatchlistChange(merged);
    setInputText("");
  };

  const handleRunScreening = () => {
    if (watchlistIds.length === 0) {
      setError("Add at least one NORAD ID to your fleet watchlist first.");
      return;
    }
    setError(null);
    setIsRunning(true);
    setResults(null);

    workerRef.current?.terminate();
    const worker = new Worker(new URL("../workers/sgp4Worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent) => {
      const msg = e.data;
      if (msg.type === "ready") {
        worker.postMessage({
          type: "screen_watchlist",
          primaryIds: watchlistIds,
          startMs: Date.now(),
          durationHours: hours,
          thresholdKm,
        });
      } else if (msg.type === "screen_watchlist_result") {
        setResults(msg.candidates as ConjunctionCandidate[]);
        setPairsScreened(msg.pairsScreened as number);
        setIsRunning(false);
        worker.terminate();
        workerRef.current = null;
      } else if (msg.type === "screen_watchlist_error") {
        setError(String(msg.error));
        setIsRunning(false);
        worker.terminate();
        workerRef.current = null;
      }
    };
    worker.postMessage({ type: "init", objects });
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Custom fleet watchlist and 1-to-many screening"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card modal-wide">
        <div className="modal-head">
          <div>
            <h2>Fleet Watchlist &amp; 1-to-Many Screening</h2>
            <p className="field-sub">
              Saved locally in your browser &middot; screens your NORAD IDs against all{" "}
              {objects.length.toLocaleString()} loaded satellites.
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close fleet watchlist"
          >
            <IconClose />
          </button>
        </div>

        <div className="modal-body">
          <div className="modal-toolbar">
            <input
              type="text"
              className="search-field mono"
              style={{ flex: 1, paddingLeft: 10 }}
              placeholder="Add NORAD IDs (e.g. 25544, 48274, 20580)"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") handleAddIds();
              }}
            />
            <button type="button" className="btn-primary" onClick={handleAddIds}>
              Add
            </button>
            <button
              type="button"
              className="btn-ghost"
              onClick={() =>
                onWatchlistChange(Array.from(new Set([...watchlistIds, ...DEMO_FLEET_IDS])))
              }
            >
              Demo fleet
            </button>
            {watchlistIds.length > 0 ? (
              <button type="button" className="btn-ghost" onClick={onHighlightFleet}>
                Isolate on globe
              </button>
            ) : null}
          </div>

          <div className="chip-row" style={{ marginBottom: 12 }}>
            {watchlistIds.length === 0 ? (
              <span className="field-sub">No satellites in your fleet yet.</span>
            ) : (
              watchlistIds.map((id) => {
                const sat = byId.get(id);
                return (
                  <button
                    key={id}
                    type="button"
                    className="chip active mono"
                    onClick={() => onWatchlistChange(watchlistIds.filter((x) => x !== id))}
                    title="Click to remove from watchlist"
                  >
                    #{id} {sat ? sat.OBJECT_NAME : "(not in catalog)"} &times;
                  </button>
                );
              })
            )}
          </div>

          <div className="pass-controls-bar">
            <div className="pass-selects">
              <label className="sort-select-wrap">
                <span className="sr-only">Screening window</span>
                <select
                  className="sort-select"
                  value={hours}
                  onChange={(e) => setHours(Number(e.target.value))}
                >
                  <option value={12}>Next 12 h</option>
                  <option value={24}>Next 24 h</option>
                  <option value={48}>Next 48 h</option>
                </select>
              </label>
              <label className="sort-select-wrap">
                <span className="sr-only">Threshold km</span>
                <select
                  className="sort-select"
                  value={thresholdKm}
                  onChange={(e) => setThresholdKm(Number(e.target.value))}
                >
                  <option value={5}>Threshold 5 km</option>
                  <option value={10}>Threshold 10 km</option>
                  <option value={25}>Threshold 25 km</option>
                </select>
              </label>
            </div>
            <button
              type="button"
              className="btn-primary"
              onClick={handleRunScreening}
              disabled={isRunning || watchlistIds.length === 0}
            >
              {isRunning ? "Screening fleet…" : "Screen Fleet vs. Catalog"}
            </button>
          </div>

          {error ? <div className="modal-error">{error}</div> : null}

          {results !== null ? (
            <div style={{ marginTop: 12 }}>
              <div className="pass-summary-line mono">
                Screened {pairsScreened.toLocaleString()} Hoots-eligible pairs &middot;{" "}
                {results.length} close approach{results.length === 1 ? "" : "es"} &le;{" "}
                {thresholdKm} km
              </div>
              <div className="pass-list">
                {results.length === 0 ? (
                  <p className="empty-state">
                    No close approaches below {thresholdKm} km in the next {hours} h.
                  </p>
                ) : (
                  results.slice(0, 60).map((c, idx) => (
                    <button
                      key={`${c.OBJECT1.OBJECT_DESIGNATOR}-${c.OBJECT2.OBJECT_DESIGNATOR}-${idx}`}
                      type="button"
                      className="pass-result-row"
                      onClick={() => {
                        onSelectResult(c);
                        onClose();
                      }}
                    >
                      <div className="pass-row-main">
                        <div className="pass-row-title">
                          <strong>
                            {c.OBJECT1.OBJECT_NAME} / {c.OBJECT2.OBJECT_NAME}
                          </strong>
                        </div>
                        <div className="pass-row-times mono">
                          TCA {c.TCA.replace("T", " ").slice(0, 19)} UTC
                        </div>
                      </div>
                      <div className="pass-row-metrics mono">
                        <span className="pass-el-kpi">{c.MISS_DISTANCE_KM.toFixed(3)} km</span>
                        <span className="field-sub">
                          {c.RELATIVE_SPEED_KMS.toFixed(2)} km/s
                        </span>
                      </div>
                    </button>
                  ))
                )}
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
