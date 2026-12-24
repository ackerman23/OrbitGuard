"""Standalone interactive Plotly HTML encounter visualizations (d(t) curve and 3D TEME/RIC)."""

from __future__ import annotations

import html
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import plotly.graph_objects as go

from orbitguard.models import ConjunctionCandidate, OMMRecord
from orbitguard.propagator import FloatArray, Propagator, SGP4Propagator
from orbitguard.reporting import ScreeningReport
from orbitguard.screening import compute_ric

logger = logging.getLogger(__name__)

PlotFrame = Literal["ric", "teme"]
TrajectorySource = Literal["SGP4_PROPAGATED", "LINEARIZED_FROM_TCA"]
PlotlyJsMode = bool | Literal["cdn", "directory", "require"]


@dataclass(frozen=True, slots=True)
class EncounterTrajectory:
    """Time-sampled relative encounter trajectory centered on TCA."""

    offsets_s: FloatArray
    distances_km: FloatArray
    rel_speeds_kms: FloatArray
    rel_pos_teme_km: FloatArray
    rel_pos_ric_km: FloatArray
    r1_teme_km: FloatArray | None
    r2_teme_km: FloatArray | None
    source: TrajectorySource


def select_candidate(
    report: ScreeningReport,
    *,
    index: int | None = None,
    pair: tuple[str, str] | None = None,
) -> ConjunctionCandidate:
    """Select a single conjunction candidate from a ScreeningReport by index or NORAD pair."""
    candidates = report.CANDIDATES
    if not candidates:
        msg = "Screening report contains 0 conjunction candidates to plot."
        raise ValueError(msg)

    if pair is not None:
        id_a, id_b = pair[0].strip(), pair[1].strip()
        target_pair = {id_a, id_b}
        for cand in candidates:
            cand_pair = {
                cand.OBJECT1.OBJECT_DESIGNATOR.strip(),
                cand.OBJECT2.OBJECT_DESIGNATOR.strip(),
            }
            if cand_pair == target_pair:
                return cand
        msg = f"No conjunction candidate found matching pair ({id_a}, {id_b})."
        raise ValueError(msg)

    resolved_idx = 0 if index is None else index
    if resolved_idx < 0 or resolved_idx >= len(candidates):
        msg = (
            f"Candidate index {resolved_idx} out of range for report with "
            f"{len(candidates)} candidate(s)."
        )
        raise ValueError(msg)
    return candidates[resolved_idx]


def _make_centered_offsets(window_s: float, num_samples: int) -> FloatArray:
    """Build a sorted offset array spanning [-window_s, +window_s] guaranteed to contain 0.0."""
    if window_s <= 0.0:
        msg = f"window_s must be strictly positive, got {window_s}"
        raise ValueError(msg)
    if num_samples < 3:
        msg = f"num_samples must be >= 3, got {num_samples}"
        raise ValueError(msg)
    count = num_samples if num_samples % 2 == 1 else num_samples + 1
    return np.linspace(-window_s, window_s, count, dtype=np.float64)


def _find_record_index(records: Sequence[OMMRecord], designator: str) -> int | None:
    target = designator.strip()
    for idx, rec in enumerate(records):
        if str(rec.NORAD_CAT_ID) == target:
            return idx
    return None


def sample_encounter_trajectory(
    candidate: ConjunctionCandidate,
    *,
    window_s: float = 300.0,
    num_samples: int = 241,
    propagator: Propagator | None = None,
    pair_indices: tuple[int, int] | None = None,
    records: Sequence[OMMRecord] | None = None,
) -> EncounterTrajectory:
    """Sample separation d(t) and 3D TEME/RIC geometry around TCA.

    Uses exact SGP4 propagation when ``records`` or (``propagator`` + ``pair_indices``)
    are supplied, falling back to constant-velocity TEME/RIC linearization anchored at
    the candidate's exact TCA state otherwise.
    """
    offsets_s = _make_centered_offsets(window_s, num_samples)

    active_prop = propagator
    active_pair = pair_indices
    if active_prop is None and records is not None:
        idx_1 = _find_record_index(records, candidate.OBJECT1.OBJECT_DESIGNATOR)
        idx_2 = _find_record_index(records, candidate.OBJECT2.OBJECT_DESIGNATOR)
        if idx_1 is not None and idx_2 is not None:
            active_prop = SGP4Propagator.from_omm_records([records[idx_1], records[idx_2]])
            active_pair = (0, 1)
        else:
            logger.warning(
                "Could not match candidate pair (%s, %s) in provided catalog; "
                "falling back to TCA-linearized trajectory.",
                candidate.OBJECT1.OBJECT_DESIGNATOR,
                candidate.OBJECT2.OBJECT_DESIGNATOR,
            )

    if active_prop is not None and active_pair is not None:
        idx_a, idx_b = active_pair
        t_start = candidate.TCA - timedelta(seconds=window_s)
        grid_offsets = offsets_s + window_s
        grid = active_prop.propagate_grid(t_start, grid_offsets)

        r1 = grid.r[idx_a]
        v1 = grid.v[idx_a]
        r2 = grid.r[idx_b]
        v2 = grid.v[idx_b]
        valid = (grid.errors[idx_a] == 0) & (grid.errors[idx_b] == 0)

        if np.all(valid):
            r_rel = r2 - r1
            v_rel = v2 - v1
            distances = np.linalg.norm(r_rel, axis=1)
            rel_speeds = np.linalg.norm(v_rel, axis=1)
            rel_ric = np.empty_like(r_rel)
            for k in range(len(offsets_s)):
                rel_ric[k] = compute_ric(r1[k], v1[k], r_rel[k])
            return EncounterTrajectory(
                offsets_s=offsets_s,
                distances_km=distances.astype(np.float64),
                rel_speeds_kms=rel_speeds.astype(np.float64),
                rel_pos_teme_km=r_rel.astype(np.float64),
                rel_pos_ric_km=rel_ric.astype(np.float64),
                r1_teme_km=r1.astype(np.float64),
                r2_teme_km=r2.astype(np.float64),
                source="SGP4_PROPAGATED",
            )
        logger.warning(
            "SGP4 propagation reported errors in TCA window; "
            "falling back to TCA-linearized trajectory."
        )

    # Linearized fallback anchored at exact TCA state
    r_rel_0 = np.asarray(candidate.RELATIVE_POSITION_TEME_KM, dtype=np.float64)
    v_rel_0 = np.asarray(candidate.RELATIVE_VELOCITY_TEME_KMS, dtype=np.float64)
    r_rel_t = r_rel_0[None, :] + offsets_s[:, None] * v_rel_0[None, :]
    distances = np.linalg.norm(r_rel_t, axis=1).astype(np.float64)
    rel_speeds = np.full(len(offsets_s), float(np.linalg.norm(v_rel_0)), dtype=np.float64)

    # Orthonormal RIC-aligned local approximation anchored at candidate's TCA RIC state
    ric_0 = np.asarray(candidate.RELATIVE_POSITION_RIC_KM, dtype=np.float64)
    # Build an orthogonal velocity direction in RIC that preserves ||r_ric(t)|| == d(t)
    v_mag = float(np.linalg.norm(v_rel_0))
    ric_norm = float(np.linalg.norm(ric_0))
    if ric_norm > 1e-12:
        u_miss = ric_0 / ric_norm
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(u_miss, ref))) > 0.9:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_vel = np.cross(u_miss, ref)
        u_vel = u_vel / float(np.linalg.norm(u_vel))
    else:
        u_vel = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rel_ric = (ric_0[None, :] + (offsets_s[:, None] * v_mag) * u_vel[None, :]).astype(np.float64)

    return EncounterTrajectory(
        offsets_s=offsets_s,
        distances_km=distances,
        rel_speeds_kms=rel_speeds,
        rel_pos_teme_km=r_rel_t.astype(np.float64),
        rel_pos_ric_km=rel_ric,
        r1_teme_km=None,
        r2_teme_km=None,
        source="LINEARIZED_FROM_TCA",
    )


def build_distance_figure(
    candidate: ConjunctionCandidate,
    trajectory: EncounterTrajectory,
) -> go.Figure:
    """Build an interactive Plotly d(t) separation profile around TCA."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=trajectory.offsets_s,
            y=trajectory.distances_km,
            mode="lines",
            name="Separation d(t)",
            line={"color": "#38bdf8", "width": 2.5},
            customdata=trajectory.rel_speeds_kms,
            hovertemplate=(
                "<b>Δt from TCA:</b> %{x:+.1f} s<br>"
                "<b>Separation:</b> %{y:.4f} km<br>"
                "<b>Relative Speed:</b> %{customdata:.3f} km/s"
                "<extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=candidate.SCREENING_THRESHOLD_KM,
        line_dash="dash",
        line_color="#f59e0b",
        line_width=1.5,
        annotation_text=f"Threshold ({candidate.SCREENING_THRESHOLD_KM:g} km)",
        annotation_position="top right",
        annotation_font_color="#fbbf24",
    )

    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[candidate.MISS_DISTANCE_KM],
            mode="markers+text",
            name="TCA",
            marker={"color": "#f43f5e", "size": 11, "symbol": "diamond"},
            text=[f"TCA: {candidate.MISS_DISTANCE_KM:.3f} km"],
            textposition="top center",
            textfont={"color": "#fda4af", "size": 12},
            hovertemplate=(
                f"<b>TCA:</b> {candidate.TCA.isoformat()}<br>"
                f"<b>Miss Distance:</b> {candidate.MISS_DISTANCE_KM:.6f} km<br>"
                f"<b>Relative Speed:</b> {candidate.RELATIVE_SPEED_KMS:.4f} km/s"
                "<extra></extra>"
            ),
        )
    )

    name1_safe = html.escape(candidate.OBJECT1.OBJECT_NAME, quote=True)
    name2_safe = html.escape(candidate.OBJECT2.OBJECT_NAME, quote=True)
    fig.update_layout(
        title={
            "text": f"Miss-Distance Profile d(t) — {name1_safe} vs {name2_safe}",
            "font": {"size": 15, "color": "#f8fafc"},
        },
        xaxis_title="Time Relative to TCA (seconds)",
        yaxis_title="Separation Distance (km)",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        margin={"l": 60, "r": 25, "t": 55, "b": 50},
        autosize=True,
        height=440,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        hovermode="x unified",
    )
    return fig


def build_geometry_3d_figure(
    candidate: ConjunctionCandidate,
    trajectory: EncounterTrajectory,
    *,
    frame: PlotFrame = "ric",
) -> go.Figure:
    """Build an interactive 3D Plotly encounter geometry plot in RIC or TEME coordinates."""
    fig = go.Figure()
    tca_idx = int(np.argmin(np.abs(trajectory.offsets_s)))
    name1_safe = html.escape(candidate.OBJECT1.OBJECT_NAME, quote=True)
    name2_safe = html.escape(candidate.OBJECT2.OBJECT_NAME, quote=True)

    if frame == "teme" and trajectory.r1_teme_km is not None and trajectory.r2_teme_km is not None:
        r1 = trajectory.r1_teme_km
        r2 = trajectory.r2_teme_km
        fig.add_trace(
            go.Scatter3d(
                x=r1[:, 0],
                y=r1[:, 1],
                z=r1[:, 2],
                mode="lines",
                name=f"Primary: {name1_safe}",
                line={"color": "#38bdf8", "width": 4},
                customdata=trajectory.offsets_s,
                hovertemplate="<b>Primary TEME</b><br>Δt: %{customdata:+.1f} s<br>"
                "X: %{x:.2f} km<br>Y: %{y:.2f} km<br>Z: %{z:.2f} km<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=r2[:, 0],
                y=r2[:, 1],
                z=r2[:, 2],
                mode="lines",
                name=f"Secondary: {name2_safe}",
                line={"color": "#a855f7", "width": 4},
                customdata=trajectory.offsets_s,
                hovertemplate="<b>Secondary TEME</b><br>Δt: %{customdata:+.1f} s<br>"
                "X: %{x:.2f} km<br>Y: %{y:.2f} km<br>Z: %{z:.2f} km<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[r1[tca_idx, 0], r2[tca_idx, 0]],
                y=[r1[tca_idx, 1], r2[tca_idx, 1]],
                z=[r1[tca_idx, 2], r2[tca_idx, 2]],
                mode="lines+markers",
                name=f"TCA Miss ({candidate.MISS_DISTANCE_KM:.3f} km)",
                line={"color": "#f43f5e", "width": 5, "dash": "dash"},
                marker={"size": 6, "color": "#f43f5e"},
            )
        )
        scene_axes = {
            "xaxis_title": "TEME X (km)",
            "yaxis_title": "TEME Y (km)",
            "zaxis_title": "TEME Z (km)",
        }
        title_text = "3D Encounter Geometry — Inertial TEME Frame (km)"
    else:
        rel_pts = trajectory.rel_pos_ric_km if frame == "ric" else trajectory.rel_pos_teme_km
        tca_pt = (
            candidate.RELATIVE_POSITION_RIC_KM
            if frame == "ric"
            else candidate.RELATIVE_POSITION_TEME_KM
        )
        axis_labels = (
            ("Radial R (km)", "In-Track I (km)", "Cross-Track C (km)")
            if frame == "ric"
            else ("ΔTEME X (km)", "ΔTEME Y (km)", "ΔTEME Z (km)")
        )
        title_text = (
            "3D Encounter Geometry — Primary-Centered RIC Frame (km)"
            if frame == "ric"
            else "3D Encounter Geometry — Relative TEME Frame (km)"
        )

        fig.add_trace(
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="markers",
                name=f"Primary ({name1_safe})",
                marker={"size": 7, "color": "#38bdf8", "symbol": "circle"},
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=rel_pts[:, 0],
                y=rel_pts[:, 1],
                z=rel_pts[:, 2],
                mode="lines",
                name=f"Secondary Relative Path ({name2_safe})",
                line={
                    "color": trajectory.offsets_s,
                    "colorscale": "Viridis",
                    "width": 5,
                },
                customdata=np.column_stack([trajectory.offsets_s, trajectory.distances_km]),
                hovertemplate=(
                    "<b>Δt:</b> %{customdata[0]:+.1f} s<br>"
                    "<b>Separation:</b> %{customdata[1]:.4f} km<br>"
                    f"{axis_labels[0]}: %{{x:.3f}}<br>"
                    f"{axis_labels[1]}: %{{y:.3f}}<br>"
                    f"{axis_labels[2]}: %{{z:.3f}}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[0.0, tca_pt[0]],
                y=[0.0, tca_pt[1]],
                z=[0.0, tca_pt[2]],
                mode="lines+markers",
                name=f"TCA Miss Vector ({candidate.MISS_DISTANCE_KM:.3f} km)",
                line={"color": "#f43f5e", "width": 5, "dash": "dash"},
                marker={"size": [4, 7], "color": "#f43f5e"},
            )
        )
        scene_axes = {
            "xaxis_title": axis_labels[0],
            "yaxis_title": axis_labels[1],
            "zaxis_title": axis_labels[2],
        }

    fig.update_layout(
        title={"text": title_text, "font": {"size": 15, "color": "#f8fafc"}},
        scene={**scene_axes, "aspectmode": "cube"},
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        autosize=True,
        height=440,
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 0.01, "xanchor": "left", "x": 0.01},
    )
    return fig


def _freshness_badge(tier: str | None, is_stale: bool) -> str:
    if is_stale or tier == "STALE":
        return '<span class="badge badge-warn">STALE ELEMENT</span>'
    if tier == "AGING":
        return '<span class="badge badge-warn">AGING (3-7d)</span>'
    if tier == "MODERATE":
        return '<span class="badge badge-ok">MODERATE (12h-3d)</span>'
    return '<span class="badge badge-ok">FRESH (&lt;12h)</span>'


def _format_drift_band(band: tuple[float, float] | None) -> str:
    if band is None:
        return "-"
    return f"{band[0]:.1f}-{band[1]:.1f} km"


def render_encounter_html(
    candidate: ConjunctionCandidate,
    trajectory: EncounterTrajectory,
    *,
    frame: PlotFrame = "ric",
    include_plotlyjs: PlotlyJsMode = True,
) -> str:
    """Render a self-contained, zero-server interactive HTML encounter report."""
    dist_fig = build_distance_figure(candidate, trajectory)
    geom_fig = build_geometry_3d_figure(candidate, trajectory, frame=frame)

    dist_div = dist_fig.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        default_width="100%",
        config={"responsive": True},
    )
    geom_div = geom_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        default_width="100%",
        config={"responsive": True},
    )

    obj1 = candidate.OBJECT1
    obj2 = candidate.OBJECT2
    ric_r, ric_i, ric_c = candidate.RELATIVE_POSITION_RIC_KM
    title = html.escape(
        f"OrbitGuard Encounter — {obj1.OBJECT_NAME} ({obj1.OBJECT_DESIGNATOR}) "
        f"vs {obj2.OBJECT_NAME} ({obj2.OBJECT_DESIGNATOR})"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    :root {{
      --bg: #020617;
      --surface: #0f172a;
      --border: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --danger: #f43f5e;
      --warn-bg: #451a03;
      --warn-text: #fbbf24;
      --ok-bg: #052e16;
      --ok-text: #4ade80;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 1.5rem;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.45;
    }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    .banner {{
      background: #450a0a;
      border: 1px solid #991b1b;
      color: #fecaca;
      padding: 0.75rem 1rem;
      border-radius: 8px;
      font-size: 0.88rem;
      font-weight: 600;
      margin-bottom: 1.25rem;
    }}
    h1 {{ margin: 0 0 0.35rem 0; font-size: 1.45rem; }}
    .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 1.25rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 0.85rem;
      margin-bottom: 1.25rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.95rem 1.1rem;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
    .kpi-value {{ font-size: 1.2rem; font-weight: 700; margin-top: 0.2rem; }}
    .plots-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 480px), 1fr));
      gap: 1rem;
      margin-bottom: 1.25rem;
    }}
    .plots-grid > .card {{
      min-width: 0;
      overflow: hidden;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      text-align: left;
      padding: 0.55rem 0.75rem;
      border-bottom: 1px solid var(--border);
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    .badge {{
      display: inline-block;
      padding: 0.15rem 0.5rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-text); }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-text); }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="banner">
      {html.escape(candidate.OPERATIONAL_STATUS)} — For research, education, and screening
      analysis only. Not for operational collision avoidance or flight safety decisions.
    </div>
    <h1>{title}</h1>
    <div class="subtitle">
      TCA: <span class="mono">{html.escape(candidate.TCA.isoformat())}</span> &middot;
      Propagator: <span class="mono">{html.escape(candidate.PROPAGATOR)}</span> &middot;
      Trajectory: <span class="mono">{html.escape(trajectory.source)}</span> &middot;
      Frame: <span class="mono">{html.escape(frame.upper())}</span>
    </div>

    <div class="kpi-grid">
      <div class="card">
        <div class="kpi-label">Miss Distance</div>
        <div class="kpi-value" style="color: var(--danger);">
          {candidate.MISS_DISTANCE_KM:.4f} km
        </div>
      </div>
      <div class="card">
        <div class="kpi-label">Relative Speed</div>
        <div class="kpi-value">{candidate.RELATIVE_SPEED_KMS:.3f} km/s</div>
      </div>
      <div class="card">
        <div class="kpi-label">Screening Threshold</div>
        <div class="kpi-value">{candidate.SCREENING_THRESHOLD_KM:g} km</div>
      </div>
      <div class="card">
        <div class="kpi-label">RIC Breakdown (R, I, C)</div>
        <div class="kpi-value mono">{ric_r:+.3f}, {ric_i:+.3f}, {ric_c:+.3f} km</div>
      </div>
      {
        (
            f'<div class="card">'
            f'<div class="kpi-label">Collision Probability (Pc)</div>'
            f'<div class="kpi-value mono">{candidate.COLLISION_PROBABILITY:.3e}</div>'
            f"</div>"
            if candidate.COLLISION_PROBABILITY is not None
            else (
                f'<div class="card">'
                f'<div class="kpi-label">Alfano Upper Bound (Pc,max)</div>'
                f'<div class="kpi-value mono">&le; {candidate.PC_MAX:.3e}</div>'
                f"</div>"
                if candidate.PC_MAX is not None
                else ""
            )
        )
    }
    </div>
    {
        (
            '<div class="banner" style="margin-bottom: 1rem;">'
            "MANEUVER WARNING: One or both objects showed an orbital-element jump "
            "between consecutive snapshots."
            "</div>"
            if candidate.MANEUVER_WARNING
            else ""
        )
    }

    <div class="plots-grid">
      <div class="card">{dist_div}</div>
      <div class="card">{geom_div}</div>
    </div>

    <div class="card" style="margin-bottom: 1rem;">
      <h2 style="margin-top: 0; font-size: 1.05rem;">Object Metadata</h2>
      <table>
        <thead>
          <tr>
            <th>Role</th>
            <th>Object Name</th>
            <th>NORAD ID</th>
            <th>Intl Designator</th>
            <th>Element Epoch (UTC)</th>
            <th>Age (days)</th>
            <th>Est. Drift</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Primary (OBJECT1)</td>
            <td>{html.escape(obj1.OBJECT_NAME)}</td>
            <td class="mono">{html.escape(obj1.OBJECT_DESIGNATOR)}</td>
            <td class="mono">{html.escape(obj1.INTERNATIONAL_DESIGNATOR)}</td>
            <td class="mono">{html.escape(obj1.EPOCH.isoformat())}</td>
            <td>{obj1.ELEMENT_AGE_DAYS:.2f}</td>
            <td class="mono">{_format_drift_band(obj1.ESTIMATED_INTRACK_DRIFT_KM)}</td>
            <td>{_freshness_badge(obj1.FRESHNESS_TIER, obj1.STALE_WARNING)}</td>
          </tr>
          <tr>
            <td>Secondary (OBJECT2)</td>
            <td>{html.escape(obj2.OBJECT_NAME)}</td>
            <td class="mono">{html.escape(obj2.OBJECT_DESIGNATOR)}</td>
            <td class="mono">{html.escape(obj2.INTERNATIONAL_DESIGNATOR)}</td>
            <td class="mono">{html.escape(obj2.EPOCH.isoformat())}</td>
            <td>{obj2.ELEMENT_AGE_DAYS:.2f}</td>
            <td class="mono">{_format_drift_band(obj2.ESTIMATED_INTRACK_DRIFT_KM)}</td>
            <td>{_freshness_badge(obj2.FRESHNESS_TIER, obj2.STALE_WARNING)}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2 style="margin-top: 0; font-size: 1.05rem;">Provenance</h2>
      <table>
        <tbody>
          <tr>
            <th>SCHEMA_VERSION</th>
            <td class="mono">{html.escape(candidate.SCHEMA_VERSION)}</td>
          </tr>
          <tr>
            <th>INPUT_CATALOG_SHA256</th>
            <td class="mono">{html.escape(candidate.INPUT_CATALOG_SHA256)}</td>
          </tr>
          <tr>
            <th>CONFIG_SHA256</th>
            <td class="mono">{html.escape(candidate.CONFIG_SHA256)}</td>
          </tr>
          <tr>
            <th>CREATION_DATE</th>
            <td class="mono">{html.escape(candidate.CREATION_DATE.isoformat())}</td>
          </tr>
          {
        (
            f'<tr><th>HBR_KM</th><td class="mono">{candidate.HBR_KM:.4f} km</td></tr>'
            if candidate.HBR_KM is not None
            else ""
        )
    }
          {
        (
            f"<tr><th>COVARIANCE_SOURCE</th>"
            f'<td class="mono">{html.escape(candidate.COVARIANCE_SOURCE)}</td></tr>'
            if candidate.COVARIANCE_SOURCE is not None
            else ""
        )
    }
        </tbody>
      </table>
    </div>
  </div>
  <script>
    window.addEventListener("load", function () {{
      if (window.Plotly) {{
        document.querySelectorAll(".plotly-graph-div").forEach(function (el) {{
          window.Plotly.Plots.resize(el);
        }});
      }}
    }});
  </script>
</body>
</html>
"""


def write_encounter_html(
    candidate: ConjunctionCandidate,
    trajectory: EncounterTrajectory,
    output_path: Path | str,
    *,
    frame: PlotFrame = "ric",
    include_plotlyjs: PlotlyJsMode = True,
) -> Path:
    """Write a standalone interactive Plotly HTML encounter report to disk."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_content = render_encounter_html(
        candidate,
        trajectory,
        frame=frame,
        include_plotlyjs=include_plotlyjs,
    )
    out_path.write_text(html_content, encoding="utf-8")
    logger.info("Wrote Plotly HTML encounter report to %s", out_path)
    return out_path
