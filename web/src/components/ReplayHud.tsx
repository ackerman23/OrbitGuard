import { useMemo } from "react";
import * as satjs from "satellite.js";
import { useSimClock, type SimClockStore } from "../lib/clockStore";
import { initSatrec } from "../lib/orbitMath";
import type { CatalogObject, ConjunctionCandidate } from "../types";

interface ReplayHudProps {
  candidate: ConjunctionCandidate;
  objectsById: Map<string, CatalogObject>;
  clockStore: SimClockStore;
}

function formatCountdown(dtSeconds: number): string {
  const sign = dtSeconds < 0 ? "-" : "+";
  const abs = Math.abs(dtSeconds);
  const mins = Math.floor(abs / 60);
  const secs = abs - mins * 60;
  if (mins >= 60) {
    const hrs = Math.floor(mins / 60);
    const remM = mins % 60;
    return `T${sign}${String(hrs).padStart(2, "0")}:${String(remM).padStart(2, "0")}:${String(Math.floor(secs)).padStart(2, "0")}`;
  }
  return `T${sign}${String(mins).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
}

export function ReplayHud({ candidate, objectsById, clockStore }: ReplayHudProps) {
  const simTime = useSimClock(clockStore);

  const satPair = useMemo(() => {
    const objA = objectsById.get(candidate.OBJECT1.OBJECT_DESIGNATOR);
    const objB = objectsById.get(candidate.OBJECT2.OBJECT_DESIGNATOR);
    return {
      satA: objA ? initSatrec(objA) : null,
      satB: objB ? initSatrec(objB) : null,
    };
  }, [candidate, objectsById]);

  const dtSec = (simTime.getTime() - new Date(candidate.TCA).getTime()) / 1000;

  let liveDistKm: number | null = null;
  if (satPair.satA && satPair.satB) {
    const pvA = satjs.propagate(satPair.satA, simTime);
    const pvB = satjs.propagate(satPair.satB, simTime);
    if (
      pvA &&
      pvB &&
      typeof pvA.position !== "boolean" &&
      typeof pvB.position !== "boolean"
    ) {
      const dx = pvB.position.x - pvA.position.x;
      const dy = pvB.position.y - pvA.position.y;
      const dz = pvB.position.z - pvA.position.z;
      const d = Math.hypot(dx, dy, dz);
      if (Number.isFinite(d)) liveDistKm = d;
    }
  }
  if (liveDistKm === null) {
    liveDistKm = Math.hypot(candidate.MISS_DISTANCE_KM, candidate.RELATIVE_SPEED_KMS * dtSec);
  }

  const isClose = liveDistKm <= candidate.SCREENING_THRESHOLD_KM;

  return (
    <div className="replay-hud-wrap" aria-live="off">
      <div className="replay-hud">
        <span className="replay-t mono">{formatCountdown(dtSec)}</span>
        <span className="dock-sep" aria-hidden="true" />
        <span className={isClose ? "replay-dist hot mono" : "replay-dist mono"}>
          {liveDistKm < 100 ? `${liveDistKm.toFixed(2)} km` : `${Math.round(liveDistKm)} km`}
        </span>
        <span className="replay-label">separation</span>
      </div>
    </div>
  );
}
