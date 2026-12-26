"""Cross-backend parity tests (Rust PyO3 _orbitguard_core vs pure-Python reference)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from orbitguard._native import (
    active_backend,
    rust_alfano_pc_max,
    rust_available,
    rust_pc_2d_serra_principal,
    rust_propagate_sgp4_batch,
    rust_screen_chunk_broadphase,
)
from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.risk import compute_alfano_pc_max, compute_pc_2d_serra
from orbitguard.screening import screen_catalog

T0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)


def test_backend_env_override_falls_back_to_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORBITGUARD_BACKEND", "python")
    assert active_backend() == "python"
    assert rust_pc_2d_serra_principal(0.1, 0.05, 0.25, 0.05, 0.02) is None
    assert rust_alfano_pc_max(0.1, 0.02) is None


@pytest.mark.skipif(not rust_available(), reason="_orbitguard_core native extension not built")
def test_rust_vs_python_serra_and_alfano_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        (0.1, 0.05, 0.25, 0.05, 0.02),
        (0.5, 0.02, 1.0, 0.02, 0.015),
        (1.5, 0.1, 0.35, 0.025, 0.01),
        (2.0, 0.5, 10.0, 2.0, 0.025),
    ]
    for xm, ym, sx, sy, hbr in cases:
        monkeypatch.setenv("ORBITGUARD_BACKEND", "python")
        py_pc = compute_pc_2d_serra(xm, ym, sx, sy, hbr)
        py_max = compute_alfano_pc_max(float(np.hypot(xm, ym)), hbr).pc_max

        monkeypatch.setenv("ORBITGUARD_BACKEND", "rust")
        rs_pc = compute_pc_2d_serra(xm, ym, sx, sy, hbr)
        rs_max = rust_alfano_pc_max(float(np.hypot(xm, ym)), hbr)
        assert rs_max is not None
        assert abs(rs_pc - py_pc) / max(py_pc, 1e-15) < 1e-12
        assert abs(rs_max - py_max) / max(py_max, 1e-15) < 1e-12


@pytest.mark.skipif(not rust_available(), reason="_orbitguard_core native extension not built")
def test_rust_vs_python_sgp4_and_screening_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(99)
    n = 40
    recs = [
        OMMRecord(
            OBJECT_NAME=f"P-{i}",
            OBJECT_ID="",
            NORAD_CAT_ID=str(70000 + i),
            EPOCH=T0,
            MEAN_MOTION=15.5 if i < 2 else float(rng.uniform(14.5, 15.8)),
            ECCENTRICITY=0.0005 if i < 2 else float(rng.uniform(0.0, 0.01)),
            INCLINATION=51.6 if i == 0 else (98.0 if i == 1 else float(rng.uniform(30.0, 100.0))),
            RA_OF_ASC_NODE=0.0 if i < 2 else float(rng.uniform(0.0, 360.0)),
            ARG_OF_PERICENTER=0.0 if i < 2 else float(rng.uniform(0.0, 360.0)),
            MEAN_ANOMALY=0.0 if i < 2 else float(rng.uniform(0.0, 360.0)),
        )
        for i in range(n)
    ]
    prop = SGP4Propagator.from_omm_records(recs)
    offsets = np.arange(0.0, 3600.0, 60.0, dtype=np.float64)

    monkeypatch.setenv("ORBITGUARD_BACKEND", "python")
    g_py = prop.propagate_grid(T0, offsets)
    monkeypatch.setenv("ORBITGUARD_BACKEND", "rust")
    g_rs = prop.propagate_grid(T0, offsets)

    assert np.array_equal(g_py.errors, g_rs.errors)
    # WGS-72 SGP4 parity well under 1e-6 km (1 mm)
    assert float(np.max(np.abs(g_py.r - g_rs.r))) < 1e-5
    assert rust_propagate_sgp4_batch is not None
    assert rust_screen_chunk_broadphase is not None

    cfg = ScreeningConfig(t_start=T0, t_end=T0 + timedelta(hours=3), threshold_km=15.0)
    monkeypatch.setenv("ORBITGUARD_BACKEND", "python")
    res_py = screen_catalog(prop, cfg, records=recs)
    monkeypatch.setenv("ORBITGUARD_BACKEND", "rust")
    res_rs = screen_catalog(prop, cfg, records=recs)

    py_keys = {(e.idx_a, e.idx_b, round(e.tca_offset_s, 3)) for e in res_py.encounters}
    rs_keys = {(e.idx_a, e.idx_b, round(e.tca_offset_s, 3)) for e in res_rs.encounters}
    assert py_keys == rs_keys
