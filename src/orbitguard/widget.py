"""Optional Jupyter `anywidget` embedding an interactive 3D RIC B-plane (OG-52 / #92).

Works cleanly in two modes:
- With `anywidget` installed (`pip install orbitguard[notebook]`): returns a live
  `anywidget.AnyWidget` subclass rendering an interactive drag-to-rotate 3D RIC B-plane
  (primary/secondary markers, 3-sigma uncertainty ellipsoid wireframe, HBR sphere, miss vector).
- Without `anywidget`: returns `RicBPlaneWidgetSpec` with `.to_state_dict()` and `.to_html()`
  so offline tests, scripts, and HTML exports work with zero extra dependencies.
"""

from __future__ import annotations

import html
import importlib
import json
import math
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

RIC_BPLANE_CSS = """
.og-ric-widget {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  background: #0b1120;
  color: #e2e8f0;
  border: 1px solid rgba(148, 163, 184, 0.25);
  border-radius: 10px;
  padding: 12px;
  max-width: 560px;
}
.og-ric-head {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  margin-bottom: 8px;
  color: #94a3b8;
}
.og-ric-canvas {
  width: 100%;
  height: 320px;
  display: block;
  cursor: grab;
  border-radius: 6px;
  background: radial-gradient(circle at center, #111c36 0%, #070b14 100%);
}
"""

RIC_BPLANE_ESM = """
export function render({ model, el }) {
  const wrap = document.createElement("div");
  wrap.className = "og-ric-widget";
  const head = document.createElement("div");
  head.className = "og-ric-head";
  const canvas = document.createElement("canvas");
  canvas.className = "og-ric-canvas";
  canvas.width = 520;
  canvas.height = 320;
  wrap.appendChild(head);
  wrap.appendChild(canvas);
  el.appendChild(wrap);

  let yaw = 0.65;
  let pitch = 0.35;
  let dragging = false;
  let lastX = 0;
  let lastY = 0;

  const project = (p, scale) => {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = cy * p[0] - sy * p[1];
    const y1 = sy * p[0] + cy * p[1];
    const z1 = p[2];
    const y2 = cp * y1 - sp * z1;
    const z2 = sp * y1 + cp * z1;
    return [canvas.width / 2 + x1 * scale, canvas.height / 2 - z2 * scale, y2];
  };

  const draw = () => {
    const ctx = canvas.getContext("2d");
    const rel = model.get("rel_pos_ric_m") || [0, 0, 0];
    const sig = model.get("sigma_rtn_m") || [100, 300, 100];
    const hbr = model.get("hbr_m") || 20;
    const title = model.get("title") || "OrbitGuard 3D RIC B-Plane";
    const pc = model.get("pc");
    const pcStr = pc != null ? pc.toExponential(2) : "N/A";
    head.textContent = `${title} | miss=${Math.hypot(...rel).toFixed(1)}m | Pc=${pcStr}`;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const maxExtent = Math.max(
      100,
      Math.hypot(...rel) * 1.4,
      Math.max(...sig) * 3.2,
      hbr * 4
    );
    const scale = 125 / maxExtent;

    // RIC axes
    const axes = [
      [[maxExtent, 0, 0], "#f87171", "R"],
      [[0, maxExtent, 0], "#34d399", "I"],
      [[0, 0, maxExtent], "#38bdf8", "C"],
    ];
    const o = project([0, 0, 0], scale);
    for (const [vec, col, lbl] of axes) {
      const tip = project(vec, scale);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(o[0], o[1]);
      ctx.lineTo(tip[0], tip[1]);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillText(lbl, tip[0] + 4, tip[1]);
    }

    // 3-sigma ellipsoid rings around secondary relative position
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1;
    const rings = [
      (t) => [rel[0] + 3 * sig[0] * Math.cos(t), rel[1] + 3 * sig[1] * Math.sin(t), rel[2]],
      (t) => [rel[0] + 3 * sig[0] * Math.cos(t), rel[1], rel[2] + 3 * sig[2] * Math.sin(t)],
      (t) => [rel[0], rel[1] + 3 * sig[1] * Math.cos(t), rel[2] + 3 * sig[2] * Math.sin(t)],
    ];
    for (const ringFn of rings) {
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) {
        const pt = project(ringFn((i / 48) * Math.PI * 2), scale);
        if (i === 0) ctx.moveTo(pt[0], pt[1]);
        else ctx.lineTo(pt[0], pt[1]);
      }
      ctx.stroke();
    }

    // Miss vector & HBR disk at primary origin
    const sec = project(rel, scale);
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(o[0], o[1]);
    ctx.lineTo(sec[0], sec[1]);
    ctx.stroke();

    ctx.fillStyle = "rgba(251, 113, 133, 0.35)";
    ctx.strokeStyle = "#fb7185";
    ctx.beginPath();
    ctx.arc(o[0], o[1], Math.max(4, hbr * scale), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(sec[0], sec[1], 4, 0, Math.PI * 2);
    ctx.fill();
  };

  const onPointerDown = (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
  };
  const onPointerUp = () => { dragging = false; };
  const onPointerMove = (e) => {
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.01;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY) * 0.01));
    lastX = e.clientX;
    lastY = e.clientY;
    draw();
  };

  canvas.addEventListener("pointerdown", onPointerDown);
  window.addEventListener("pointerup", onPointerUp);
  window.addEventListener("pointermove", onPointerMove);

  model.on("change", draw);
  draw();

  return () => {
    canvas.removeEventListener("pointerdown", onPointerDown);
    window.removeEventListener("pointerup", onPointerUp);
    window.removeEventListener("pointermove", onPointerMove);
    if (typeof model.off === "function") {
      model.off("change", draw);
    }
  };
}
export default { render };
"""

_STANDALONE_RIC_SCRIPT = """
(function () {
  var scriptEl = document.currentScript;
  if (!scriptEl) return;
  var wrap = scriptEl.previousElementSibling;
  if (!wrap || !wrap.dataset || !wrap.dataset.state) return;
  var state = JSON.parse(wrap.dataset.state);
  var canvas = wrap.querySelector(".og-ric-canvas");
  if (!canvas) return;
  var ctx = canvas.getContext("2d");
  if (!ctx) return;

  var rel = state.rel_pos_ric_m || [0, 0, 0];
  var sig = state.sigma_rtn_m || [100, 300, 100];
  var hbr = state.hbr_m || 20;
  var yaw = 0.65;
  var pitch = 0.35;
  var dragging = false;
  var lastX = 0;
  var lastY = 0;

  function project(p, scale) {
    var cy = Math.cos(yaw), sy = Math.sin(yaw);
    var cp = Math.cos(pitch), sp = Math.sin(pitch);
    var x1 = cy * p[0] - sy * p[1];
    var y1 = sy * p[0] + cy * p[1];
    var z1 = p[2];
    var y2 = cp * y1 - sp * z1;
    var z2 = sp * y1 + cp * z1;
    return [canvas.width / 2 + x1 * scale, canvas.height / 2 - z2 * scale, y2];
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    var maxExtent = Math.max(
      100,
      Math.hypot(rel[0], rel[1], rel[2]) * 1.4,
      Math.max(sig[0], sig[1], sig[2]) * 3.2,
      hbr * 4
    );
    var scale = 125 / maxExtent;
    var o = project([0, 0, 0], scale);
    var axes = [
      [[maxExtent, 0, 0], "#f87171", "R"],
      [[0, maxExtent, 0], "#34d399", "I"],
      [[0, 0, maxExtent], "#38bdf8", "C"]
    ];
    for (var a = 0; a < axes.length; a++) {
      var tip = project(axes[a][0], scale);
      ctx.strokeStyle = axes[a][1];
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(o[0], o[1]);
      ctx.lineTo(tip[0], tip[1]);
      ctx.stroke();
      ctx.fillStyle = axes[a][1];
      ctx.fillText(axes[a][2], tip[0] + 4, tip[1]);
    }
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1;
    var rings = [
      function (t) {
        return [rel[0] + 3 * sig[0] * Math.cos(t), rel[1] + 3 * sig[1] * Math.sin(t), rel[2]];
      },
      function (t) {
        return [rel[0] + 3 * sig[0] * Math.cos(t), rel[1], rel[2] + 3 * sig[2] * Math.sin(t)];
      },
      function (t) {
        return [rel[0], rel[1] + 3 * sig[1] * Math.cos(t), rel[2] + 3 * sig[2] * Math.sin(t)];
      }
    ];
    for (var r = 0; r < rings.length; r++) {
      ctx.beginPath();
      for (var i = 0; i <= 48; i++) {
        var pt = project(rings[r]((i / 48) * Math.PI * 2), scale);
        if (i === 0) ctx.moveTo(pt[0], pt[1]);
        else ctx.lineTo(pt[0], pt[1]);
      }
      ctx.stroke();
    }
    var sec = project(rel, scale);
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(o[0], o[1]);
    ctx.lineTo(sec[0], sec[1]);
    ctx.stroke();
    ctx.fillStyle = "rgba(251, 113, 133, 0.35)";
    ctx.strokeStyle = "#fb7185";
    ctx.beginPath();
    ctx.arc(o[0], o[1], Math.max(4, hbr * scale), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(sec[0], sec[1], 4, 0, Math.PI * 2);
    ctx.fill();
  }

  canvas.addEventListener("pointerdown", function (e) {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
  });
  window.addEventListener("pointerup", function () { dragging = false; });
  window.addEventListener("pointermove", function (e) {
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.01;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY) * 0.01));
    lastX = e.clientX;
    lastY = e.clientY;
    draw();
  });
  draw();
})();
"""


class RicBPlaneWidgetSpec(BaseModel):
    """Serializable state & HTML fallback for the OrbitGuard Jupyter RIC B-plane widget."""

    model_config = ConfigDict(allow_inf_nan=False)

    title: str = "OrbitGuard 3D RIC B-Plane"
    rel_pos_ric_m: tuple[float, float, float]
    sigma_rtn_m: tuple[float, float, float]
    hbr_m: float = Field(default=20.0, gt=0.0)
    pc: float | None = Field(default=None, ge=0.0, le=1.0)

    def to_state_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_html(self) -> str:
        """Return a standalone HTML snippet embedding the interactive 3D RIC B-plane canvas."""
        state_json = html.escape(json.dumps(self.to_state_dict()), quote=True)
        safe_title = html.escape(self.title)
        miss_m = math.hypot(*self.rel_pos_ric_m)
        pc_txt = f"{self.pc:.2e}" if self.pc is not None else "N/A"
        return (
            f"<style>{RIC_BPLANE_CSS}</style>"
            f'<div class="og-ric-widget" data-state="{state_json}">'
            f'<div class="og-ric-head">{safe_title} | miss={miss_m:.1f}m | Pc={pc_txt}</div>'
            f'<canvas class="og-ric-canvas" width="520" height="320"></canvas>'
            f"</div>"
            f"<script>{_STANDALONE_RIC_SCRIPT}</script>"
        )

    def _repr_html_(self) -> str:
        """Jupyter notebook rich HTML display fallback."""
        return self.to_html()


def create_ric_bplane_widget(
    rel_pos_ric_m: Sequence[float],
    sigma_rtn_m: Sequence[float],
    *,
    hbr_m: float = 20.0,
    pc: float | None = None,
    title: str = "OrbitGuard 3D RIC B-Plane",
    require_anywidget: bool = False,
) -> Any:
    """Create a live `anywidget.AnyWidget` in JupyterLab, or a `RicBPlaneWidgetSpec` fallback."""
    rp = (float(rel_pos_ric_m[0]), float(rel_pos_ric_m[1]), float(rel_pos_ric_m[2]))
    sg = (float(sigma_rtn_m[0]), float(sigma_rtn_m[1]), float(sigma_rtn_m[2]))
    spec = RicBPlaneWidgetSpec(
        title=title,
        rel_pos_ric_m=rp,
        sigma_rtn_m=sg,
        hbr_m=hbr_m,
        pc=pc,
    )
    try:
        anywidget_mod = importlib.import_module("anywidget")
        traitlets_mod = importlib.import_module("traitlets")
    except ImportError as exc:
        if require_anywidget:
            msg = "create_ric_bplane_widget() requires anywidget: pip install orbitguard[notebook]"
            raise RuntimeError(msg) from exc
        return spec

    widget_cls = type(
        "_OrbitGuardRicWidget",
        (anywidget_mod.AnyWidget,),
        {
            "_esm": RIC_BPLANE_ESM,
            "_css": RIC_BPLANE_CSS,
            "title": traitlets_mod.Unicode(spec.title).tag(sync=True),
            "rel_pos_ric_m": traitlets_mod.List(list(spec.rel_pos_ric_m)).tag(sync=True),
            "sigma_rtn_m": traitlets_mod.List(list(spec.sigma_rtn_m)).tag(sync=True),
            "hbr_m": traitlets_mod.Float(spec.hbr_m).tag(sync=True),
            "pc": traitlets_mod.Float(spec.pc, allow_none=True).tag(sync=True),
        },
    )
    return widget_cls()
