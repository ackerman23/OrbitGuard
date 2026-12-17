"""End-to-end offline 2-real-satellite OMM snapshot -> SGP4 -> screening smoke test (OG-09)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from orbitguard.catalog import load_snapshot
from orbitguard.models import ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.screening import screen_pair

SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "omm_2sat_snapshot"


def test_real_2sat_omm_snapshot_to_sgp4_and_screening_smoke() -> None:
    """Verify catalog -> SGP4Propagator -> screen_pair works end-to-end offline."""
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    loaded = load_snapshot(SNAPSHOT_DIR, ref_time=t0, verify_checksum=True)

    assert len(loaded.records) == 2
    assert loaded.rejected_count == 0
    assert loaded.stale_count == 0
    assert loaded.manifest is not None
    assert loaded.raw_sha256 == loaded.manifest.sha256
    assert [r.NORAD_CAT_ID for r in loaded.records] == ["25544", "48274"]

    prop = SGP4Propagator.from_omm_records(loaded.records)
    assert prop.num_objects == 2

    offsets = np.arange(0.0, 7201.0, 30.0, dtype=np.float64)
    grid = prop.propagate_grid(t0, offsets)
    assert grid.r.shape == (2, len(offsets), 3)
    assert np.all(grid.errors == 0)

    radii = np.linalg.norm(grid.r, axis=2)
    speeds = np.linalg.norm(grid.v, axis=2)
    assert np.all((radii > 6600.0) & (radii < 7000.0))
    assert np.all((speeds > 7.4) & (speeds < 7.9))

    # Standard 5 km screening window runs cleanly with zero false positives.
    cfg_tight = ScreeningConfig(
        t_start=t0,
        t_end=t0 + timedelta(hours=2),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    assert screen_pair(prop, 0, 1, cfg_tight) == []

    # Wide threshold captures the pair's true closest approach and verifies RIC geometry.
    cfg_wide = ScreeningConfig(
        t_start=t0,
        t_end=t0 + timedelta(hours=2),
        coarse_step_s=30.0,
        threshold_km=7000.0,
    )
    hits = screen_pair(prop, 0, 1, cfg_wide)
    assert len(hits) >= 1
    for hit in hits:
        assert cfg_wide.t_start <= hit.tca_utc <= cfg_wide.t_end
        assert 0.0 <= hit.miss_distance_km <= cfg_wide.threshold_km
        assert hit.relative_speed_kms > 0.0
        assert np.linalg.norm(hit.rel_pos_ric_km) == pytest.approx(hit.miss_distance_km, abs=1e-9)
