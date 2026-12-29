"""ML CDM Evolution Forecasting & OD / UCT / Breakup / Launch Corridor Bridge (OG-55 / #95).

Strictly pluggable Phase-3 intelligence & SSA bridge with zero heavy mandatory dependencies:
- REQ-41: `CdmForecaster` protocol, `LogLinearCdmForecaster` statistical baseline,
  `extract_kelvins_features()`, and lazy-imported `PyTorchCdmForecaster` hook.
- REQ-42: `batch_wls_od()` Gauss-Newton weighted least-squares OD backed by `NumericalPropagator`
  variational STM (`#93`), `associate_uct_tracks()` Mahalanobis UCT associator,
  `generate_breakup_cloud()` NASA Standard Breakup Model (Johnson et al. 2001) fragment generator,
  and `screen_launch_corridor()` launch-ascent collision-avoidance (COLA) screener.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

from orbitguard.events import ConjunctionEvent
from orbitguard.numerical import (
    ForceModelConfig,
    NumericalPropagator,
    NumericalStateInput,
    SpacecraftProperties,
)
from orbitguard.propagator import Propagator

FloatArray = NDArray[np.float64]


def _norm_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


# ---------------------------------------------------------------------------
# REQ-41: ML CDM Evolution Forecasting (Baseline + Pluggable PyTorch Hook)
# ---------------------------------------------------------------------------


class CdmForecast(BaseModel):
    """Predicted final-TCA collision risk distribution from a multi-CDM sequence."""

    model_config = ConfigDict(allow_inf_nan=False)

    CONJUNCTION_EVENT_ID: str
    MODEL_NAME: str
    SNAPSHOTS_USED: int = Field(ge=1)
    LATEST_TIME_TO_TCA_HOURS: float
    PREDICTED_FINAL_PC_P50: float = Field(ge=0.0, le=1.0)
    PREDICTED_FINAL_PC_P95: float = Field(ge=0.0, le=1.0)
    PREDICTED_FINAL_MISS_M: float = Field(ge=0.0)
    PROB_EXCEED_RED: float = Field(ge=0.0, le=1.0)


class CdmForecaster(Protocol):
    """Protocol for pluggable multi-CDM evolution forecasters."""

    def forecast(self, event: ConjunctionEvent) -> CdmForecast: ...


def extract_kelvins_features(event: ConjunctionEvent) -> FloatArray:
    """Export an ESA Kelvins-style (seq_len, 6) feature matrix for a ConjunctionEvent.

    Columns: [time_to_tca_h, log10_pc, log10_miss_m, log10_sig_r, log10_sig_i, log10_sig_c].
    """
    rows: list[list[float]] = []
    for snap in event.SNAPSHOTS:
        pc = max(snap.COLLISION_PROBABILITY or 1e-12, 1e-12)
        miss = max(snap.MISS_DISTANCE_M, 1.0)
        sig = snap.RTN_SIGMA_M or (100.0, 300.0, 100.0)
        rows.append(
            [
                snap.TIME_TO_TCA_HOURS,
                math.log10(pc),
                math.log10(miss),
                math.log10(max(sig[0], 1.0)),
                math.log10(max(sig[1], 1.0)),
                math.log10(max(sig[2], 1.0)),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class LogLinearCdmForecaster:
    """Zero-dependency weighted log-linear baseline forecaster for multi-CDM sequences."""

    def __init__(self, *, red_pc_threshold: float = 1e-4) -> None:
        self.red_pc_threshold = float(red_pc_threshold)

    def forecast(self, event: ConjunctionEvent) -> CdmForecast:
        feats = extract_kelvins_features(event)
        n = feats.shape[0]
        latest_t_h = float(feats[-1, 0])
        latest_log_pc = float(feats[-1, 1])
        latest_log_miss = float(feats[-1, 2])

        if n < 2 or abs(float(feats[-1, 0] - feats[0, 0])) < 1e-6:
            pred_log_pc = latest_log_pc
            pred_log_miss = latest_log_miss
            sigma_log_pc = 0.75
        else:
            t_vals = feats[:, 0]
            log_pcs = feats[:, 1]
            log_misses = feats[:, 2]
            # Weight more recent CDMs higher
            weights = np.linspace(0.5, 1.5, n, dtype=np.float64)
            w_sum = float(np.sum(weights))
            t_bar = float(np.sum(weights * t_vals)) / w_sum
            denom = float(np.sum(weights * (t_vals - t_bar) ** 2))
            if denom < 1e-9:
                slope_pc = 0.0
                slope_miss = 0.0
            else:
                slope_pc = (
                    float(np.sum(weights * (t_vals - t_bar) * (log_pcs - np.mean(log_pcs)))) / denom
                )
                slope_miss = (
                    float(np.sum(weights * (t_vals - t_bar) * (log_misses - np.mean(log_misses))))
                    / denom
                )
            # Clamp extrapolation slope to avoid unphysical blowup on noisy 2-point pairs
            slope_pc = max(-0.15, min(0.15, slope_pc))
            slope_miss = max(-0.08, min(0.08, slope_miss))
            dt_rem = max(0.0, latest_t_h)
            pred_log_pc = max(-12.0, min(0.0, latest_log_pc - slope_pc * dt_rem))
            pred_log_miss = max(0.0, min(7.0, latest_log_miss - slope_miss * dt_rem))
            residuals = log_pcs - (latest_log_pc + slope_pc * (t_vals - latest_t_h))
            sigma_log_pc = max(
                0.25, min(1.5, float(np.std(residuals)) + 0.15 * math.sqrt(dt_rem / 24.0))
            )

        p50 = min(1.0, max(0.0, 10.0**pred_log_pc))
        p95 = min(1.0, max(p50, 10.0 ** min(0.0, pred_log_pc + 1.645 * sigma_log_pc)))
        miss_m = max(0.0, 10.0**pred_log_miss)
        z_red = (math.log10(self.red_pc_threshold) - pred_log_pc) / max(sigma_log_pc, 1e-6)
        prob_red = 0.5 * math.erfc(z_red / math.sqrt(2.0))

        return CdmForecast(
            CONJUNCTION_EVENT_ID=event.CONJUNCTION_EVENT_ID,
            MODEL_NAME="orbitguard-loglinear-v1",
            SNAPSHOTS_USED=n,
            LATEST_TIME_TO_TCA_HOURS=latest_t_h,
            PREDICTED_FINAL_PC_P50=p50,
            PREDICTED_FINAL_PC_P95=p95,
            PREDICTED_FINAL_MISS_M=miss_m,
            PROB_EXCEED_RED=max(0.0, min(1.0, prob_red)),
        )


class PyTorchCdmForecaster:
    """Pluggable PyTorch sequence-forecasting hook (lazy `torch` import, zero-torch core).

    Wraps any user-provided PyTorch `nn.Module` accepting `(1, seq_len, 6)` float32 tensors
    from `extract_kelvins_features()` and returning `[log10_p50, log10_p95, log10_miss, logit_red]`.
    """

    def __init__(self, model: Any, *, model_name: str = "pytorch-cdm-forecaster") -> None:
        self._model = model
        self.model_name = model_name

    def forecast(self, event: ConjunctionEvent) -> CdmForecast:
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            msg = (
                "PyTorchCdmForecaster requires PyTorch (pip install torch). "
                "Use LogLinearCdmForecaster for zero-dependency forecasting."
            )
            raise RuntimeError(msg) from exc

        feats = extract_kelvins_features(event)
        tensor = torch.tensor(feats, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out = self._model(tensor).squeeze(0).cpu().numpy()
        p50 = min(1.0, max(0.0, float(10.0 ** float(out[0]))))
        p95 = min(1.0, max(p50, float(10.0 ** float(out[1]))))
        miss_m = max(0.0, float(10.0 ** float(out[2])))
        prob_red = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(out[3])))))
        return CdmForecast(
            CONJUNCTION_EVENT_ID=event.CONJUNCTION_EVENT_ID,
            MODEL_NAME=self.model_name,
            SNAPSHOTS_USED=feats.shape[0],
            LATEST_TIME_TO_TCA_HOURS=float(feats[-1, 0]),
            PREDICTED_FINAL_PC_P50=p50,
            PREDICTED_FINAL_PC_P95=p95,
            PREDICTED_FINAL_MISS_M=miss_m,
            PROB_EXCEED_RED=prob_red,
        )


# ---------------------------------------------------------------------------
# REQ-42: Batch WLS Orbit Determination, UCT Association, Breakup Cloud & COLA
# ---------------------------------------------------------------------------


class PositionObservation(BaseModel):
    """Single inertial position observation for batch WLS Orbit Determination."""

    model_config = ConfigDict(allow_inf_nan=False)

    epoch_utc: datetime
    position_km: tuple[float, float, float]
    sigma_km: float = Field(default=0.05, gt=0.0)

    @field_validator("epoch_utc", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


class BatchOdResult(BaseModel):
    """Output of Gauss-Newton batch weighted least-squares Orbit Determination."""

    model_config = ConfigDict(allow_inf_nan=False)

    epoch_utc: datetime
    position_km: tuple[float, float, float]
    velocity_kms: tuple[float, float, float]
    cov_6x6_km: list[list[float]]
    rms_residual_km: float = Field(ge=0.0)
    iterations: int = Field(ge=1)
    converged: bool


def batch_wls_od(
    initial_state: NumericalStateInput,
    observations: Sequence[PositionObservation],
    *,
    force_model: ForceModelConfig | None = None,
    max_iterations: int = 8,
    tol_km: float = 1e-5,
) -> BatchOdResult:
    """Refine an initial 6D state via Gauss-Newton batch WLS using variational STM (`#93`)."""
    if len(observations) < 3:
        msg = "batch_wls_od requires at least 3 position observations"
        raise ValueError(msg)

    fm = force_model or ForceModelConfig(
        gravity_degree=2,
        include_drag=False,
        include_srp=False,
        include_third_body=False,
    )
    x_est = np.array([*initial_state.position_km, *initial_state.velocity_kms], dtype=np.float64)
    converged = False
    rms_km = float("inf")
    cov_post = np.eye(6, dtype=np.float64)
    iters = 0

    for step_idx in range(1, max_iterations + 1):
        iters = step_idx
        st = initial_state.model_copy(
            update={
                "position_km": (float(x_est[0]), float(x_est[1]), float(x_est[2])),
                "velocity_kms": (float(x_est[3]), float(x_est[4]), float(x_est[5])),
            }
        )
        prop = NumericalPropagator([st], force_model=fm)
        ht_w_h = np.zeros((6, 6), dtype=np.float64)
        ht_w_y = np.zeros(6, dtype=np.float64)
        sq_res = 0.0

        for obs in observations:
            res = prop.propagate_state_and_covariance(0, obs.epoch_utc)
            assert res.stm_6x6 is not None
            phi = np.asarray(res.stm_6x6, dtype=np.float64)
            h_i = phi[0:3, :]  # dr(t_i) / dx(t_0)
            y_i = np.asarray(obs.position_km, dtype=np.float64) - np.asarray(
                res.position_km, dtype=np.float64
            )
            w = 1.0 / (obs.sigma_km**2)
            ht_w_h += w * (h_i.T @ h_i)
            ht_w_y += w * (h_i.T @ y_i)
            sq_res += float(np.dot(y_i, y_i))

        rms_km = math.sqrt(sq_res / len(observations))
        cov_post = np.linalg.pinv(ht_w_h)
        dx = cov_post @ ht_w_y
        x_est = x_est + dx
        if float(np.linalg.norm(dx[:3])) < tol_km:
            converged = True
            break

    cov_post = 0.5 * (cov_post + cov_post.T)
    return BatchOdResult(
        epoch_utc=initial_state.epoch_utc,
        position_km=(float(x_est[0]), float(x_est[1]), float(x_est[2])),
        velocity_kms=(float(x_est[3]), float(x_est[4]), float(x_est[5])),
        cov_6x6_km=cov_post.tolist(),
        rms_residual_km=rms_km,
        iterations=iters,
        converged=converged,
    )


class UctAssociation(BaseModel):
    """Result of correlating an Uncorrelated Track (UCT) against catalog states."""

    model_config = ConfigDict(allow_inf_nan=False)

    track_id: str
    matched_object_id: str | None
    mahalanobis_distance: float | None = None
    status: Literal["CORRELATED", "UNCORRELATED"]


def associate_uct_tracks(
    track_states: Sequence[tuple[str, Sequence[float], Sequence[Sequence[float]]]],
    catalog_states: Sequence[tuple[str, Sequence[float]]],
    *,
    gate_sigma: float = 5.0,
) -> list[UctAssociation]:
    """Correlate UCT states (id, state_6d, cov_6x6) against catalog states via Mahalanobis gate."""
    results: list[UctAssociation] = []
    for tid, state, cov in track_states:
        x = np.asarray(state, dtype=np.float64).reshape(-1)
        p = np.asarray(cov, dtype=np.float64)
        p_inv = np.linalg.pinv(0.5 * (p + p.T))
        best_id: str | None = None
        best_d = float("inf")
        for cid, cstate in catalog_states:
            diff = x - np.asarray(cstate, dtype=np.float64).reshape(-1)
            d = math.sqrt(max(0.0, float(diff @ p_inv @ diff)))
            if d < best_d:
                best_d = d
                best_id = cid
        if best_id is not None and best_d <= gate_sigma:
            results.append(
                UctAssociation(
                    track_id=tid,
                    matched_object_id=best_id,
                    mahalanobis_distance=best_d,
                    status="CORRELATED",
                )
            )
        else:
            results.append(
                UctAssociation(
                    track_id=tid,
                    matched_object_id=None,
                    mahalanobis_distance=best_d if math.isfinite(best_d) else None,
                    status="UNCORRELATED",
                )
            )
    return results


def generate_breakup_cloud(
    parent_state: NumericalStateInput,
    *,
    event_type: Literal["collision", "explosion"] = "collision",
    ejecta_mass_kg: float = 500.0,
    min_lc_m: float = 0.1,
    max_fragments: int = 100,
    seed: int = 42,
) -> list[NumericalStateInput]:
    """Generate a NASA Standard Breakup Model (Johnson et al. 2001) debris fragment cloud.

    Returns `list[NumericalStateInput]` ready to screen with `NumericalPropagator`.
    """
    rng = np.random.default_rng(seed)
    if event_type == "collision":
        n_est = round(0.1 * (max(ejecta_mass_kg, 1.0) ** 0.75) * (min_lc_m**-1.71))
    else:
        n_est = round(6.0 * (min_lc_m**-1.6))
    n_frags = max(1, min(max_fragments, n_est))

    r0 = np.asarray(parent_state.position_km, dtype=np.float64)
    v0 = np.asarray(parent_state.velocity_kms, dtype=np.float64)
    alpha = 1.71 if event_type == "collision" else 1.60

    fragments: list[NumericalStateInput] = []
    for i in range(n_frags):
        # Power-law characteristic length L_c >= min_lc_m
        u = max(1e-6, float(rng.random()))
        lc_m = min(2.0, min_lc_m * (u ** (-1.0 / alpha)))
        # Approximate area-to-mass ratio A/M (m^2/kg) and isotropic delta-v (m/s)
        am_ratio = max(0.005, min(5.0, 0.55 * (lc_m**-0.6) * float(np.exp(rng.normal(0.0, 0.35)))))
        chi = math.log10(am_ratio)
        mu_dv = (0.9 * chi + 2.90) if event_type == "collision" else (0.2 * chi + 1.85)
        dv_ms = min(2500.0, max(1.0, 10.0 ** float(rng.normal(mu_dv, 0.4))))
        direction = rng.normal(0.0, 1.0, size=3)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        v_frag = v0 + (dv_ms * 1e-3) * direction

        area_m2 = 0.54 * (lc_m**2.06)
        mass_kg = max(0.01, area_m2 / am_ratio)
        fragments.append(
            NumericalStateInput(
                object_id=f"{parent_state.object_id}-DEB-{i + 1:04d}",
                epoch_utc=parent_state.epoch_utc,
                position_km=(float(r0[0]), float(r0[1]), float(r0[2])),
                velocity_kms=(float(v_frag[0]), float(v_frag[1]), float(v_frag[2])),
                spacecraft=SpacecraftProperties(
                    mass_kg=mass_kg,
                    drag_area_m2=area_m2,
                    cd=2.2,
                    srp_area_m2=area_m2,
                    cr=1.3,
                ),
            )
        )
    return fragments


class LaunchCorridorHit(BaseModel):
    """Catalog object violating the launch-ascent keep-out radius."""

    model_config = ConfigDict(allow_inf_nan=False)

    catalog_index: int
    epoch_utc: datetime
    miss_distance_km: float = Field(ge=0.0)


def screen_launch_corridor(
    ascent_epochs: Sequence[datetime],
    ascent_positions_km: Sequence[tuple[float, float, float]],
    catalog_propagator: Propagator,
    *,
    threshold_km: float = 5.0,
) -> list[LaunchCorridorHit]:
    """Screen a launch-ascent trajectory against a catalog propagator (COLA check)."""
    if len(ascent_epochs) != len(ascent_positions_km) or not ascent_epochs:
        msg = "ascent_epochs and ascent_positions_km must be non-empty and equal length"
        raise ValueError(msg)

    epochs_u = [_norm_utc(t) for t in ascent_epochs]
    t0 = epochs_u[0]
    offsets = np.array([(t - t0).total_seconds() for t in epochs_u], dtype=np.float64)
    grid = catalog_propagator.propagate_grid(t0, offsets)
    r_launch = np.asarray(ascent_positions_km, dtype=np.float64)  # (T, 3)

    hits: list[LaunchCorridorHit] = []
    for j, ep in enumerate(epochs_u):
        diff = grid.r[:, j, :] - r_launch[j]
        dists = np.linalg.norm(diff, axis=1)
        bad = np.flatnonzero((grid.errors[:, j] == 0) & (dists <= threshold_km))
        for idx in bad:
            hits.append(
                LaunchCorridorHit(
                    catalog_index=int(idx),
                    epoch_utc=ep,
                    miss_distance_km=float(dists[idx]),
                )
            )
    hits.sort(key=lambda h: (h.miss_distance_km, h.epoch_utc))
    return hits
