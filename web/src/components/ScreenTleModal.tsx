import { useEffect, useRef, useState } from "react";
import type { CatalogObject, ConjunctionCandidate } from "../types";
import { IconClose } from "./Icons";

interface ScreenTleModalProps {
  objects: CatalogObject[];
  onClose: () => void;
  onSelectResult: (candidate: ConjunctionCandidate) => void;
}

const SAMPLE_TLE = `ISS (ZARYA)
1 25544U 98067A   25001.50000000  .00016717  00000-0  10270-3 0  9001
2 25544  51.6400 247.4627 0006703 130.5360 325.0288 15.72125391563537`;

export function ScreenTleModal({ objects, onClose, onSelectResult }: ScreenTleModalProps) {
  const [tleText, setTleText] = useState("");
  const [thresholdKm, setThresholdKm] = useState(10);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<ConjunctionCandidate[] | null>(null);
  const [screenedCount, setScreenedCount] = useState<number>(0);
  const workerRef = useRef<Worker | null>(null);

  useEffect(() => {
    return () => {
      workerRef.current?.terminate();
      workerRef.current = null;
    };
  }, []);

  const handleRun = () => {
    setError(null);
    const lines = tleText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);

    let name = "CUSTOM OBJECT";
    let line1 = "";
    let line2 = "";
    if (lines.length >= 3 && lines[1].startsWith("1 ") && lines[2].startsWith("2 ")) {
      name = lines[0];
      line1 = lines[1];
      line2 = lines[2];
    } else if (lines.length >= 2 && lines[0].startsWith("1 ") && lines[1].startsWith("2 ")) {
      line1 = lines[0];
      line2 = lines[1];
    } else {
      setError("Paste a valid 2-line or 3-line TLE (lines starting with '1 ' and '2 ').");
      return;
    }

    setRunning(true);
    setResults(null);

    workerRef.current?.terminate();
    const worker = new Worker(new URL("../workers/sgp4Worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent) => {
      const data = e.data;
      if (data.type === "ready") {
        worker.postMessage({
          type: "screen_tle",
          name,
          line1,
          line2,
          startMs: Date.now(),
          durationHours: 24,
          thresholdKm,
        });
      } else if (data.type === "screen_tle_result") {
        setResults(data.candidates as ConjunctionCandidate[]);
        setScreenedCount(data.screenedCount as number);
        setRunning(false);
        worker.terminate();
        workerRef.current = null;
      } else if (data.type === "screen_tle_error") {
        setError(String(data.error));
        setRunning(false);
        worker.terminate();
        workerRef.current = null;
      }
    };

    worker.onerror = () => {
      setError("Screening failed in the browser. Check the TLE format and try again.");
      setRunning(false);
      worker.terminate();
      workerRef.current = null;
    };

    worker.postMessage({ type: "init", objects });
  };

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="screen-tle-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div>
            <h2 id="screen-tle-title" className="modal-title">
              Screen a TLE
            </h2>
            <p className="modal-sub">
              Checks your TLE against the {objects.length} loaded objects over the next 24 hours.
              Runs locally in your browser.
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close TLE screening modal"
          >
            <IconClose />
          </button>
        </div>

        <div className="modal-body">
          <div className="modal-toolbar">
            <label htmlFor="tle-textarea" className="field-label">
              Paste 2-line or 3-line TLE
            </label>
            <button
              type="button"
              className="btn-ghost"
              onClick={() => setTleText(SAMPLE_TLE)}
            >
              Load ISS sample
            </button>
          </div>

          <textarea
            id="tle-textarea"
            className="tle-textarea mono"
            rows={4}
            placeholder={"MY CUBESAT\n1 99999U ...\n2 99999  ..."}
            value={tleText}
            onChange={(e) => setTleText(e.target.value)}
          />

          <div className="modal-actions">
            <label className="threshold-select">
              <span className="field-label">Threshold</span>
              <select
                className="sort-select"
                value={thresholdKm}
                onChange={(e) => setThresholdKm(Number(e.target.value))}
              >
                <option value={5}>5 km</option>
                <option value={10}>10 km</option>
                <option value={25}>25 km</option>
                <option value={50}>50 km</option>
              </select>
            </label>

            <button
              type="button"
              className="btn-primary"
              disabled={running}
              onClick={handleRun}
            >
              {running ? "Screening 24h…" : "Screen against catalog"}
            </button>
          </div>

          {error ? (
            <p className="modal-error" role="alert">
              {error}
            </p>
          ) : null}

          {results !== null ? (
            <div className="modal-results">
              <div className="section-title">
                {results.length} close {results.length === 1 ? "pass" : "passes"} ({screenedCount}{" "}
                objects in overlapping altitude shells)
              </div>
              {results.length === 0 ? (
                <p className="field-sub">
                  No approaches within {thresholdKm} km in the next 24 hours. Try increasing the
                  threshold to 25 km or 50 km.
                </p>
              ) : (
                <div className="modal-result-list">
                  {results.slice(0, 20).map((c, i) => {
                    const sevClass =
                      c.MISS_DISTANCE_KM < 1.0
                        ? "sev-high"
                        : c.MISS_DISTANCE_KM < 2.5
                          ? "sev-med"
                          : "sev-low";
                    return (
                      <button
                        key={`${c.OBJECT2.OBJECT_DESIGNATOR}-${c.TCA}-${i}`}
                        type="button"
                        className={`pass-row ${sevClass}`}
                        onClick={() => {
                          onSelectResult(c);
                          onClose();
                        }}
                      >
                      <div className="row-top">
                        <span className="row-miss mono">{c.MISS_DISTANCE_KM.toFixed(3)} km</span>
                        <span className="row-speed mono">
                          {c.RELATIVE_SPEED_KMS.toFixed(2)} km/s
                        </span>
                      </div>
                      <div className="row-pair">
                        {c.OBJECT1.OBJECT_NAME} / {c.OBJECT2.OBJECT_NAME}
                      </div>
                      <div className="row-meta mono">{c.TCA.replace("T", " ").slice(0, 19)} UTC</div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
