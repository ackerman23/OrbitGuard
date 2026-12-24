import { useMemo, useState } from "react";
import type { CatalogObject, OemOverlayState } from "../types";
import { buildDemoOemForObject, parseCcsdsOem } from "../lib/oemParser";
import { IconClose } from "./Icons";

interface OemOverlayModalProps {
  objects: CatalogObject[];
  activeOverlay: OemOverlayState | null;
  simTime: Date;
  onApplyOverlay: (overlay: OemOverlayState, jumpToStart: Date) => void;
  onClearOverlay: () => void;
  onClose: () => void;
}

export function OemOverlayModal({
  objects,
  activeOverlay,
  simTime,
  onApplyOverlay,
  onClearOverlay,
  onClose,
}: OemOverlayModalProps) {
  const [oemText, setOemText] = useState("");
  const [selectedSatId, setSelectedSatId] = useState<string>(
    activeOverlay?.matchedSatId ?? "",
  );
  const [error, setError] = useState<string | null>(null);

  const sortedObjects = useMemo(
    () => [...objects].sort((a, b) => a.OBJECT_NAME.localeCompare(b.OBJECT_NAME)),
    [objects],
  );

  const findBestMatch = (objectName: string, objectId: string): CatalogObject | null => {
    const cleanId = objectId.trim().toUpperCase();
    const cleanName = objectName.trim().toUpperCase();
    if (cleanId) {
      const byId = objects.find((o) => o.OBJECT_ID.toUpperCase() === cleanId);
      if (byId) return byId;
    }
    if (cleanName) {
      const exact = objects.find((o) => o.OBJECT_NAME.toUpperCase() === cleanName);
      if (exact) return exact;
      const partial = objects.find(
        (o) =>
          o.OBJECT_NAME.toUpperCase().includes(cleanName) ||
          cleanName.includes(o.OBJECT_NAME.toUpperCase()),
      );
      if (partial) return partial;
    }
    return objects[0] ?? null;
  };

  const handleLoadSample = () => {
    setError(null);
    const iss =
      objects.find((o) => o.NORAD_CAT_ID === 25544) ??
      objects.find((o) => o.OBJECT_NAME.toUpperCase().includes("ISS")) ??
      objects[0];
    if (!iss) {
      setError("No catalog objects loaded yet.");
      return;
    }
    try {
      const sample = buildDemoOemForObject(iss, simTime);
      setOemText(sample);
      setSelectedSatId(iss.NORAD_CAT_ID_STR);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === "string" ? reader.result : "";
      setOemText(text);
      try {
        const parsed = parseCcsdsOem(text);
        const match = findBestMatch(parsed.objectName, parsed.objectId);
        if (match) setSelectedSatId(match.NORAD_CAT_ID_STR);
      } catch {
        // Defer validation error until Apply
      }
    };
    reader.readAsText(file);
  };

  const handleApply = () => {
    setError(null);
    try {
      const parsed = parseCcsdsOem(oemText);
      const matched =
        objects.find((o) => o.NORAD_CAT_ID_STR === selectedSatId) ??
        findBestMatch(parsed.objectName, parsed.objectId);
      if (!matched) {
        setError("Select a catalog satellite to compare against this OEM.");
        return;
      }
      const inSpan =
        simTime.getTime() >= parsed.startTimeMs && simTime.getTime() <= parsed.stopTimeMs;
      const targetTime = inSpan ? simTime : new Date(parsed.startTimeMs);
      onApplyOverlay(
        {
          oem: parsed,
          matchedSatId: matched.NORAD_CAT_ID_STR,
          matchedSatName: matched.OBJECT_NAME,
        },
        targetTime,
      );
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="oem-overlay-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div>
            <h2 id="oem-overlay-title" className="modal-title">
              GP vs. OEM Ephemeris Overlay
            </h2>
            <p className="modal-sub">
              Load a CCSDS OEM 2.0 ephemeris (e.g. NASA JSC ISS or SpaceX) to visualize its live
              position divergence against CelesTrak SGP4 GP on the 3D globe.
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close OEM overlay modal"
          >
            <IconClose />
          </button>
        </div>

        <div className="modal-body">
          <div className="modal-toolbar">
            <label className="btn-subtle file-upload-btn">
              <span>Upload .oem file</span>
              <input
                type="file"
                accept=".oem,.txt,.kvn"
                onChange={handleFileChange}
                style={{ display: "none" }}
              />
            </label>
            <button type="button" className="btn-subtle" onClick={handleLoadSample}>
              Load ISS demo OEM
            </button>
            {activeOverlay ? (
              <button
                type="button"
                className="btn-subtle"
                onClick={() => {
                  onClearOverlay();
                  onClose();
                }}
              >
                Clear active overlay
              </button>
            ) : null}
          </div>

          <label className="modal-field">
            <span className="field-label">Compare against catalog GP object</span>
            <select
              className="modal-select"
              value={selectedSatId}
              onChange={(e) => setSelectedSatId(e.target.value)}
            >
              <option value="">Auto-match from OEM metadata</option>
              {sortedObjects.map((o) => (
                <option key={o.NORAD_CAT_ID_STR} value={o.NORAD_CAT_ID_STR}>
                  {o.OBJECT_NAME} (#{o.NORAD_CAT_ID_STR})
                </option>
              ))}
            </select>
          </label>

          <label className="modal-field">
            <span className="field-label">CCSDS OEM 2.0 KVN text</span>
            <textarea
              className="tle-textarea mono"
              rows={8}
              placeholder="Paste CCSDS OEM 2.0 KVN content here, upload a .oem file, or click Load ISS demo OEM..."
              value={oemText}
              onChange={(e) => setOemText(e.target.value)}
            />
          </label>

          {error ? <div className="modal-error">{error}</div> : null}

          <div className="modal-actions">
            <button type="button" className="btn-subtle" onClick={onClose}>
              Cancel
            </button>
            <button
              type="button"
              className="btn-primary"
              onClick={handleApply}
              disabled={!oemText.trim()}
            >
              Show divergence on globe
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
