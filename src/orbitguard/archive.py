"""Zero-server Parquet/DuckDB archive & optional Postgres/TimescaleDB sink (OG-52 / #92).

Uses lazy optional imports (`pyarrow`, `duckdb`, `psycopg`) so core `pip install orbitguard`
stays lean while `pip install orbitguard[archive]` enables partitioned Parquet & DuckDB SQL.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from orbitguard.ccsds import CDMMessage
from orbitguard.models import ConjunctionCandidate, OMMRecord

_OMM_SCHEMA_FIELDS: tuple[tuple[str, str], ...] = (
    ("run_utc", "string"),
    ("norad_cat_id", "string"),
    ("object_name", "string"),
    ("object_id", "string"),
    ("epoch_utc", "string"),
    ("mean_motion", "float64"),
    ("eccentricity", "float64"),
    ("inclination_deg", "float64"),
    ("raan_deg", "float64"),
    ("arg_pericenter_deg", "float64"),
    ("mean_anomaly_deg", "float64"),
    ("bstar", "float64"),
)

_CANDIDATE_SCHEMA_FIELDS: tuple[tuple[str, str], ...] = (
    ("run_utc", "string"),
    ("conjunction_event_id", "string"),
    ("tca_utc", "string"),
    ("object1_id", "string"),
    ("object1_name", "string"),
    ("object2_id", "string"),
    ("object2_name", "string"),
    ("miss_distance_km", "float64"),
    ("relative_speed_kms", "float64"),
    ("ric_r_km", "float64"),
    ("ric_i_km", "float64"),
    ("ric_c_km", "float64"),
    ("collision_probability", "float64"),
    ("pc_max", "float64"),
    ("covariance_source", "string"),
    ("catalog_sha256", "string"),
    ("config_sha256", "string"),
)

_CDM_SCHEMA_FIELDS: tuple[tuple[str, str], ...] = (
    ("conjunction_event_id", "string"),
    ("message_id", "string"),
    ("originator", "string"),
    ("creation_date_utc", "string"),
    ("tca_utc", "string"),
    ("object1_id", "string"),
    ("object1_name", "string"),
    ("object2_id", "string"),
    ("object2_name", "string"),
    ("miss_distance_m", "float64"),
    ("relative_speed_ms", "float64"),
    ("collision_probability", "float64"),
)


def _norm_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def omm_to_archive_row(rec: OMMRecord, *, run_utc: datetime) -> dict[str, object]:
    """Flatten an OMMRecord into a columnar archive row."""
    return {
        "run_utc": _norm_utc(run_utc).isoformat(),
        "norad_cat_id": rec.NORAD_CAT_ID,
        "object_name": rec.OBJECT_NAME,
        "object_id": rec.OBJECT_ID,
        "epoch_utc": _norm_utc(rec.EPOCH).isoformat(),
        "mean_motion": rec.MEAN_MOTION,
        "eccentricity": rec.ECCENTRICITY,
        "inclination_deg": rec.INCLINATION,
        "raan_deg": rec.RA_OF_ASC_NODE,
        "arg_pericenter_deg": rec.ARG_OF_PERICENTER,
        "mean_anomaly_deg": rec.MEAN_ANOMALY,
        "bstar": rec.BSTAR,
    }


def candidate_to_archive_row(
    cand: ConjunctionCandidate,
    *,
    run_utc: datetime,
    event_id: str | None = None,
) -> dict[str, object]:
    """Flatten a ConjunctionCandidate into a columnar archive row."""
    return {
        "run_utc": _norm_utc(run_utc).isoformat(),
        "conjunction_event_id": event_id or "",
        "tca_utc": _norm_utc(cand.TCA).isoformat(),
        "object1_id": cand.OBJECT1.OBJECT_DESIGNATOR,
        "object1_name": cand.OBJECT1.OBJECT_NAME,
        "object2_id": cand.OBJECT2.OBJECT_DESIGNATOR,
        "object2_name": cand.OBJECT2.OBJECT_NAME,
        "miss_distance_km": cand.MISS_DISTANCE_KM,
        "relative_speed_kms": cand.RELATIVE_SPEED_KMS,
        "ric_r_km": cand.RELATIVE_POSITION_RIC_KM[0],
        "ric_i_km": cand.RELATIVE_POSITION_RIC_KM[1],
        "ric_c_km": cand.RELATIVE_POSITION_RIC_KM[2],
        "collision_probability": cand.COLLISION_PROBABILITY,
        "pc_max": cand.PC_MAX,
        "covariance_source": cand.COVARIANCE_SOURCE,
        "catalog_sha256": cand.INPUT_CATALOG_SHA256,
        "config_sha256": cand.CONFIG_SHA256,
    }


def cdm_to_archive_row(
    cdm: CDMMessage,
    *,
    event_id: str | None = None,
) -> dict[str, object]:
    """Flatten a CCSDS CDMMessage into a columnar archive row."""
    return {
        "conjunction_event_id": event_id or "",
        "message_id": cdm.MESSAGE_ID,
        "originator": cdm.ORIGINATOR,
        "creation_date_utc": _norm_utc(cdm.CREATION_DATE).isoformat(),
        "tca_utc": _norm_utc(cdm.TCA).isoformat(),
        "object1_id": cdm.OBJECT1.OBJECT_DESIGNATOR,
        "object1_name": cdm.OBJECT1.OBJECT_NAME,
        "object2_id": cdm.OBJECT2.OBJECT_DESIGNATOR,
        "object2_name": cdm.OBJECT2.OBJECT_NAME,
        "miss_distance_m": cdm.MISS_DISTANCE_M,
        "relative_speed_ms": cdm.RELATIVE_SPEED_MS,
        "collision_probability": cdm.COLLISION_PROBABILITY,
    }


def _write_rows_parquet_or_jsonl(
    rows: Sequence[dict[str, object]],
    target_parquet: Path,
    *,
    allow_jsonl_fallback: bool = False,
    schema_fields: Sequence[tuple[str, str]] | None = None,
) -> Path:
    target_parquet.parent.mkdir(parents=True, exist_ok=True)
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        if not allow_jsonl_fallback:
            msg = "Writing Parquet archives requires pyarrow: pip install orbitguard[archive]"
            raise RuntimeError(msg) from exc
        jsonl_path = target_parquet.with_suffix(".jsonl")
        lines = [json.dumps(r, sort_keys=True) for r in rows]
        jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return jsonl_path

    if rows:
        table = pa.Table.from_pylist(list(rows))
    elif schema_fields:
        schema = pa.schema(
            [
                (col, pa.string() if dtype == "string" else pa.float64())
                for col, dtype in schema_fields
            ]
        )
        table = pa.Table.from_pylist([], schema=schema)
    else:
        return target_parquet
    pq.write_table(table, target_parquet)
    return target_parquet


class ParquetArchive:
    """Date-partitioned Parquet archive (`dt=YYYY-MM-DD/<name>_<utc>.parquet`)."""

    def __init__(self, root_dir: Path | str, *, allow_jsonl_fallback: bool = False) -> None:
        self.root_dir = Path(root_dir)
        self.allow_jsonl_fallback = allow_jsonl_fallback

    def _partition_dir(self, run_utc: datetime) -> Path:
        dt_str = _norm_utc(run_utc).strftime("%Y-%m-%d")
        return self.root_dir / f"dt={dt_str}"

    def _target_path(self, run_utc: datetime, name: str, *, overwrite: bool) -> Path:
        if overwrite:
            return self._partition_dir(run_utc) / f"{name}.parquet"
        stamp = _norm_utc(run_utc).strftime("%Y%m%dT%H%M%SZ")
        return self._partition_dir(run_utc) / f"{name}_{stamp}.parquet"

    def write_catalog(
        self,
        records: Sequence[OMMRecord],
        *,
        run_utc: datetime | None = None,
        overwrite: bool = False,
    ) -> Path:
        ts = _norm_utc(run_utc) if run_utc is not None else datetime.now(UTC)
        rows = [omm_to_archive_row(r, run_utc=ts) for r in records]
        return _write_rows_parquet_or_jsonl(
            rows,
            self._target_path(ts, "catalog", overwrite=overwrite),
            allow_jsonl_fallback=self.allow_jsonl_fallback,
            schema_fields=_OMM_SCHEMA_FIELDS,
        )

    def write_candidates(
        self,
        candidates: Sequence[ConjunctionCandidate],
        *,
        run_utc: datetime | None = None,
        event_ids: Sequence[str | None] | None = None,
        overwrite: bool = False,
    ) -> Path:
        ts = _norm_utc(run_utc) if run_utc is not None else datetime.now(UTC)
        ev_list = list(event_ids) if event_ids is not None else [None] * len(candidates)
        rows = [
            candidate_to_archive_row(c, run_utc=ts, event_id=ev_id)
            for c, ev_id in zip(candidates, ev_list, strict=True)
        ]
        return _write_rows_parquet_or_jsonl(
            rows,
            self._target_path(ts, "candidates", overwrite=overwrite),
            allow_jsonl_fallback=self.allow_jsonl_fallback,
            schema_fields=_CANDIDATE_SCHEMA_FIELDS,
        )

    def write_cdms(
        self,
        cdms: Sequence[CDMMessage],
        *,
        run_utc: datetime | None = None,
        event_ids: Sequence[str | None] | None = None,
        overwrite: bool = False,
    ) -> Path:
        ts = _norm_utc(run_utc) if run_utc is not None else datetime.now(UTC)
        ev_list = list(event_ids) if event_ids is not None else [None] * len(cdms)
        rows = [
            cdm_to_archive_row(cdm, event_id=ev_id)
            for cdm, ev_id in zip(cdms, ev_list, strict=True)
        ]
        return _write_rows_parquet_or_jsonl(
            rows,
            self._target_path(ts, "cdms", overwrite=overwrite),
            allow_jsonl_fallback=self.allow_jsonl_fallback,
            schema_fields=_CDM_SCHEMA_FIELDS,
        )


def query_archive_duckdb(archive_dir: Path | str, sql: str) -> list[dict[str, Any]]:
    """Run an ad-hoc DuckDB SQL query with tables `catalog`, `candidates`, and `cdms` loaded."""
    try:
        duckdb = importlib.import_module("duckdb")
    except ImportError as exc:
        msg = "query_archive_duckdb() requires duckdb: pip install orbitguard[archive]"
        raise RuntimeError(msg) from exc

    root = Path(archive_dir).resolve()
    con = duckdb.connect(":memory:")
    try:
        for name in ("catalog", "candidates", "cdms"):
            parquet_matches = list(root.glob(f"dt=*/{name}*.parquet"))
            if parquet_matches:
                glob_str = str(root / "dt=*" / f"{name}*.parquet").replace("'", "''")
                con.execute(
                    f"CREATE TABLE {name} AS SELECT * FROM "
                    f"read_parquet('{glob_str}', hive_partitioning=true)"
                )
                continue
            jsonl_matches = list(root.glob(f"dt=*/{name}*.jsonl"))
            if jsonl_matches:
                glob_str = str(root / "dt=*" / f"{name}*.jsonl").replace("'", "''")
                con.execute(
                    f"CREATE TABLE {name} AS SELECT * FROM "
                    f"read_json_auto('{glob_str}', hive_partitioning=true)"
                )
        con.execute("SET enable_external_access = false")
        con.execute("SET allow_community_extensions = false")
        cursor = con.execute(sql)
        cols = [d[0] for d in (cursor.description or ())]
        return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]
    finally:
        con.close()


class PostgresTimescaleSink:
    """Optional Postgres / TimescaleDB DDL & batch writer (lazy `psycopg` import)."""

    CANDIDATE_COLUMNS: ClassVar[frozenset[str]] = frozenset(
        col for col, _ in _CANDIDATE_SCHEMA_FIELDS
    )

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS orbitguard_candidates (
            run_utc TIMESTAMPTZ NOT NULL,
            conjunction_event_id TEXT NOT NULL,
            tca_utc TIMESTAMPTZ NOT NULL,
            object1_id TEXT NOT NULL,
            object1_name TEXT NOT NULL,
            object2_id TEXT NOT NULL,
            object2_name TEXT NOT NULL,
            miss_distance_km DOUBLE PRECISION NOT NULL,
            relative_speed_kms DOUBLE PRECISION NOT NULL,
            ric_r_km DOUBLE PRECISION NOT NULL,
            ric_i_km DOUBLE PRECISION NOT NULL,
            ric_c_km DOUBLE PRECISION NOT NULL,
            collision_probability DOUBLE PRECISION,
            pc_max DOUBLE PRECISION,
            covariance_source TEXT NOT NULL,
            catalog_sha256 TEXT NOT NULL,
            config_sha256 TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS orbitguard_cdms (
            conjunction_event_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            originator TEXT NOT NULL,
            creation_date_utc TIMESTAMPTZ NOT NULL,
            tca_utc TIMESTAMPTZ NOT NULL,
            object1_id TEXT NOT NULL,
            object1_name TEXT NOT NULL,
            object2_id TEXT NOT NULL,
            object2_name TEXT NOT NULL,
            miss_distance_m DOUBLE PRECISION NOT NULL,
            relative_speed_ms DOUBLE PRECISION NOT NULL,
            collision_probability DOUBLE PRECISION
        );
        """,
    )

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def build_ddl(self, *, enable_timescale: bool = False) -> list[str]:
        stmts = [s.strip() for s in self.DDL_STATEMENTS]
        if enable_timescale:
            stmts.append(
                "SELECT create_hypertable("
                "'orbitguard_candidates', 'tca_utc', if_not_exists => TRUE);"
            )
            stmts.append(
                "SELECT create_hypertable("
                "'orbitguard_cdms', 'creation_date_utc', if_not_exists => TRUE);"
            )
        return stmts

    def ensure_schema(self, *, enable_timescale: bool = False) -> None:
        """Create tables (and optionally TimescaleDB hypertables) explicitly."""
        try:
            psycopg = importlib.import_module("psycopg")
        except ImportError as exc:
            msg = "PostgresTimescaleSink requires psycopg: pip install psycopg[binary]"
            raise RuntimeError(msg) from exc

        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            for ddl in self.build_ddl(enable_timescale=enable_timescale):
                cur.execute(ddl)
            conn.commit()

    def write_candidates(
        self,
        candidates: Sequence[ConjunctionCandidate],
        *,
        run_utc: datetime | None = None,
        event_ids: Sequence[str | None] | None = None,
        ensure_schema: bool = False,
        enable_timescale: bool = False,
    ) -> int:
        try:
            psycopg = importlib.import_module("psycopg")
        except ImportError as exc:
            msg = "PostgresTimescaleSink requires psycopg: pip install psycopg[binary]"
            raise RuntimeError(msg) from exc

        ts = _norm_utc(run_utc) if run_utc is not None else datetime.now(UTC)
        ev_list = list(event_ids) if event_ids is not None else [None] * len(candidates)
        rows = [
            candidate_to_archive_row(c, run_utc=ts, event_id=ev_id)
            for c, ev_id in zip(candidates, ev_list, strict=True)
        ]
        if not rows:
            return 0
        cols = list(rows[0].keys())
        invalid = set(cols) - self.CANDIDATE_COLUMNS
        if invalid:
            msg = f"Unexpected column name(s) for orbitguard_candidates: {sorted(invalid)}"
            raise ValueError(msg)
        placeholders = ", ".join(f"%({c})s" for c in cols)
        sql = f"INSERT INTO orbitguard_candidates ({', '.join(cols)}) VALUES ({placeholders})"
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            if ensure_schema:
                for ddl in self.build_ddl(enable_timescale=enable_timescale):
                    cur.execute(ddl)
            cur.executemany(sql, rows)
            conn.commit()
        return len(rows)
