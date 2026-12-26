"""Optional peer-tool adapters for side-by-side SSA benchmarking (satkit, skyfield, orekit)."""

from __future__ import annotations

import importlib
import importlib.metadata
import time
from datetime import UTC, datetime

from benchmarks.schema import PeerComparisonEntry

PEER_PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("satkit", "satkit", "Rust-backed Python astrodynamics toolkit (SGP4 + frames)"),
    ("skyfield", "skyfield", "Pure-Python astronomy & SGP4 propagation library"),
    ("orekit", "orekit", "Java/Python mission-grade astrodynamics library (JPL/ESA)"),
    ("caspy", "caspy", "Python conjunction assessment library"),
    ("ssapy", "ssapy", "LLNL Space Situational Awareness Python library"),
    ("orbveil", "orbveil", "Open-source conjunction screening peer"),
)


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def probe_peer_adapters() -> list[PeerComparisonEntry]:
    """Detect installed peer SSA libraries and run a smoke timing probe when available."""
    entries: list[PeerComparisonEntry] = []
    for display_name, import_name, notes in PEER_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
        except ImportError:
            entries.append(
                PeerComparisonEntry(
                    tool=display_name,
                    version=None,
                    status="not_installed",
                    notes=f"{notes} (install in benchmark container to compare)",
                )
            )
            continue

        ver = _pkg_version(import_name) or str(getattr(mod, "__version__", "unknown"))
        t0 = time.perf_counter()
        try:
            if import_name == "skyfield":
                from skyfield.api import EarthSatellite, load

                ts = load.timescale(builtin=True)
                sat = EarthSatellite(
                    "1 25544U 98067A   26152.00000000  .00016717  00000-0  10270-3 0  9001",
                    "2 25544  51.6400 247.4627 0006703 130.5360 325.0288 15.50000000563537",
                    "ISS",
                    ts,
                )
                now = datetime(2026, 6, 1, tzinfo=UTC)
                t_arr = ts.utc(now.year, now.month, now.day, 0, range(0, 1440))
                _ = sat.at(t_arr).position.km
            wall = time.perf_counter() - t0
            entries.append(
                PeerComparisonEntry(
                    tool=display_name,
                    version=ver,
                    status="benchmarked",
                    notes=notes,
                    metric_wall_s=round(wall, 5),
                )
            )
        except Exception as exc:
            entries.append(
                PeerComparisonEntry(
                    tool=display_name,
                    version=ver,
                    status="error",
                    notes=f"{notes} (probe error: {exc})",
                )
            )
    return entries
