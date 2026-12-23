import { useSimClock, type SimClockStore } from "../lib/clockStore";
import type { OrbitFrame } from "../types";
import { IconPause, IconPlay } from "./Icons";

const WARP_SPEEDS = [1, 5, 15, 60, 300] as const;

interface TimeDockProps {
  clockStore: SimClockStore;
  isPlaying: boolean;
  onTogglePlay: () => void;
  warp: number;
  onWarpChange: (speed: number) => void;
  frame: OrbitFrame;
  onFrameChange: (frame: OrbitFrame) => void;
  onJumpNow: () => void;
}

function formatUtcClock(date: Date): string {
  return date.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

export function TimeDock({
  clockStore,
  isPlaying,
  onTogglePlay,
  warp,
  onWarpChange,
  frame,
  onFrameChange,
  onJumpNow,
}: TimeDockProps) {
  const displayTime = useSimClock(clockStore);

  const cycleWarp = () => {
    const idx = WARP_SPEEDS.indexOf(warp as (typeof WARP_SPEEDS)[number]);
    onWarpChange(WARP_SPEEDS[(idx + 1) % WARP_SPEEDS.length]);
  };

  return (
    <div className="time-dock-wrap">
      <div className="time-dock" role="region" aria-label="Simulation time and frame controls">
        <button
          type="button"
          className="dock-play-btn"
          onClick={onTogglePlay}
          aria-label={isPlaying ? "Pause simulation" : "Play simulation"}
          title={isPlaying ? "Pause simulation (Space)" : "Play simulation (Space)"}
        >
          {isPlaying ? <IconPause /> : <IconPlay />}
        </button>

        <span className="dock-clock mono" aria-live="off">
          {formatUtcClock(displayTime)}
        </span>

        <span className="dock-sep desktop-only-sep" aria-hidden="true" />

        <div className="warp-strip" role="group" aria-label="Time warp speed">
          {WARP_SPEEDS.map((speed) => (
            <button
              key={speed}
              type="button"
              aria-pressed={warp === speed}
              className={warp === speed ? "warp-item active" : "warp-item"}
              onClick={() => onWarpChange(speed)}
            >
              {speed}&times;
            </button>
          ))}
        </div>

        <button
          type="button"
          className="mobile-warp-btn mono"
          onClick={cycleWarp}
          aria-label={`Simulation speed ${warp}x. Tap to change`}
        >
          {warp}&times;
        </button>

        <span className="dock-sep desktop-only-sep" aria-hidden="true" />

        <div className="frame-strip" role="group" aria-label="Coordinate frame">
          <button
            type="button"
            aria-pressed={frame === "ecef"}
            className={frame === "ecef" ? "warp-item active" : "warp-item"}
            title="Earth-Centered Earth-Fixed (ground tracks)"
            onClick={() => onFrameChange("ecef")}
          >
            ECEF
          </button>
          <button
            type="button"
            aria-pressed={frame === "eci"}
            className={frame === "eci" ? "warp-item active" : "warp-item"}
            title="Earth-Centered Inertial / TEME (Keplerian ellipses)"
            onClick={() => onFrameChange("eci")}
          >
            ECI
          </button>
        </div>

        <span className="dock-sep" aria-hidden="true" />

        <button type="button" className="dock-now-btn" onClick={onJumpNow}>
          Now
        </button>
      </div>
    </div>
  );
}
