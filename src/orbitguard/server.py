"""Optional FastAPI REST + SSE server (`pip install orbitguard[server]`)."""

from __future__ import annotations

import asyncio
import importlib
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from orbitguard import __version__
from orbitguard.api import pc, screen
from orbitguard.models import OMMRecord
from orbitguard.risk import PcMethod


def create_app(*, data_dir: Path = Path("web/public/data")) -> Any:
    """Build and return the OrbitGuard FastAPI application.

    Requires ``orbitguard[server]`` (``fastapi`` + ``uvicorn``). Serves static bundle
    endpoints compatible with the 3D Web UI (``VITE_API_BASE_URL``), live on-demand
    ``POST /api/v1/screen`` and ``POST /api/v1/pc``, and an SSE status stream.
    """
    try:
        fastapi_mod = importlib.import_module("fastapi")
        cors_mod = importlib.import_module("fastapi.middleware.cors")
        responses_mod = importlib.import_module("fastapi.responses")
    except ImportError as exc:
        msg = "OrbitGuard server requires optional extra: pip install orbitguard[server]"
        raise RuntimeError(msg) from exc

    FastAPI = fastapi_mod.FastAPI
    HTTPException = fastapi_mod.HTTPException
    CORSMiddleware = cors_mod.CORSMiddleware
    StreamingResponse = responses_mod.StreamingResponse

    app = FastAPI(
        title="OrbitGuard Conjunction Screening API",
        version=__version__,
        description="Self-hostable REST + SSE API for OrbitGuard conjunction screening.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _read_bundle_json(rel_path: str) -> Any:
        target = (data_dir / rel_path).resolve()
        if not str(target).startswith(str(data_dir.resolve())) or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Bundle file not found: {rel_path}")
        return json.loads(target.read_text(encoding="utf-8"))

    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "utc": datetime.now(UTC).isoformat(),
        }

    def get_meta() -> Any:
        return _read_bundle_json("meta.json")

    def get_catalog() -> Any:
        return _read_bundle_json("catalog.json")

    def get_conjunctions() -> Any:
        return _read_bundle_json("conjunctions.json")

    def get_shard(regime: str) -> Any:
        cleaned = regime.strip().lower()
        if cleaned not in {"leo", "meo", "geo", "heo"}:
            raise HTTPException(status_code=400, detail=f"Unknown regime shard: {regime!r}")
        return _read_bundle_json(f"shards/{cleaned}.json")

    def post_screen(payload: dict[str, Any]) -> Any:
        raw_records = payload.get("records")
        if not isinstance(raw_records, list) or not raw_records:
            raise HTTPException(status_code=422, detail="'records' must be a non-empty OMM list")
        records = [OMMRecord.model_validate(item) for item in raw_records]
        hours = float(payload.get("hours", 24.0))
        threshold_km = float(payload.get("threshold_km", 5.0))
        coarse_step_s = float(payload.get("coarse_step_s", 30.0))
        hbr_km = float(payload.get("hbr_km", 0.02))
        primary_ids = payload.get("primary_ids")
        run = screen(
            records,
            hours=hours,
            threshold_km=threshold_km,
            coarse_step_s=coarse_step_s,
            hbr_km=hbr_km,
            primary_ids=primary_ids,
        )
        return run.report.model_dump(mode="json")

    def post_pc(payload: dict[str, Any]) -> dict[str, object]:
        method_raw = str(payload.get("method", "foster")).lower()
        method_map: dict[str, PcMethod] = {
            "foster": "foster",
            "chan": "chan",
            "elrod": "elrod",
            "hall": "hall",
            "serra": "serra",
        }
        method: PcMethod = method_map.get(method_raw, "foster")
        res = pc(
            payload["rel_pos_km"],
            payload["rel_vel_kms"],
            payload["cov_km2"],
            hbr_km=float(payload.get("hbr_km", 0.02)),
            method=method,
        )
        return {
            "pc": res.pc,
            "miss_distance_km": res.miss_distance_km,
            "hbr_km": res.hbr_km,
            "method": method,
        }

    async def sse_stream() -> Any:
        async def _events() -> AsyncIterator[str]:
            payload = {
                "event": "heartbeat",
                "version": __version__,
                "utc": datetime.now(UTC).isoformat(),
            }
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0.01)

        return StreamingResponse(_events(), media_type="text/event-stream")

    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/api/v1/meta", get_meta, methods=["GET"])
    app.add_api_route("/api/v1/catalog", get_catalog, methods=["GET"])
    app.add_api_route("/api/v1/conjunctions", get_conjunctions, methods=["GET"])
    app.add_api_route("/api/v1/shards/{regime}", get_shard, methods=["GET"])
    app.add_api_route("/api/v1/screen", post_screen, methods=["POST"])
    app.add_api_route("/api/v1/pc", post_pc, methods=["POST"])
    app.add_api_route("/api/v1/stream", sse_stream, methods=["GET"])

    return app


def main() -> None:
    """Run the OrbitGuard FastAPI server with uvicorn."""
    try:
        uvicorn = importlib.import_module("uvicorn")
    except ImportError as exc:
        msg = "Running the server requires uvicorn: pip install orbitguard[server]"
        raise RuntimeError(msg) from exc
    uvicorn.run(create_app(), host="0.0.0.0", port=8000)
