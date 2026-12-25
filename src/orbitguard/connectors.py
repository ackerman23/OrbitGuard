"""Hexagonal CatalogSource protocol and BYO-credential connectors (Space-Track, TraCSS, EU SST).

All authenticated connectors read credentials strictly from local environment variables or
explicit caller arguments and NEVER persist, log, or redistribute Space-Track/TraCSS/EU SST
data (respecting 10 U.S.C. § 2274 and provider terms of service).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

from orbitguard.catalog import CatalogFetchError, fetch_snapshot, load_snapshot, parse_omm_bytes
from orbitguard.models import OMMRecord

logger = logging.getLogger(__name__)

SPACETRACK_BASE_URL = "https://www.space-track.org"
TRACSS_DEFAULT_BASE_URL = "https://api.tracss.space.commerce.gov/v1"
EUSST_DEFAULT_BASE_URL = "https://sst.euspa.europa.eu/api/v1"


class ConnectorAuthError(RuntimeError):
    """Raised when required local credentials for a BYO connector are missing or rejected."""


class _HTTPResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def content(self) -> bytes: ...

    @property
    def headers(self) -> Mapping[str, str]: ...


class _HTTPSession(Protocol):
    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> _HTTPResponse: ...

    def post(
        self,
        url: str,
        *,
        data: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> _HTTPResponse: ...


@runtime_checkable
class CatalogSource(Protocol):
    """Minimal hexagonal port for acquiring OMMRecord catalogs from any provider."""

    @property
    def name(self) -> str:
        """Human-readable identifier for this catalog source."""
        ...

    def fetch_omm(self) -> list[OMMRecord]:
        """Acquire and return validated OMMRecord objects."""
        ...


class LocalFileSource:
    """100% offline CatalogSource backed by a local OMM JSON/CSV file or snapshot directory."""

    def __init__(self, path: Path | str, *, verify_checksum: bool = True) -> None:
        self._path = Path(path)
        self._verify_checksum = verify_checksum

    @property
    def name(self) -> str:
        return f"local:{self._path.name}"

    def fetch_omm(self) -> list[OMMRecord]:
        return load_snapshot(self._path, verify_checksum=self._verify_checksum).records


class CelesTrakSource:
    """Public CelesTrak GP CatalogSource using 2-hour SQLite caching and immutable snapshots."""

    def __init__(
        self,
        group: str = "stations",
        *,
        snapshot_root: Path = Path("data/snapshots"),
        cache_path: Path = Path("data/cache/celestrak"),
    ) -> None:
        self._group = group
        self._snapshot_root = snapshot_root
        self._cache_path = cache_path

    @property
    def name(self) -> str:
        return f"celestrak:{self._group}"

    def fetch_omm(self) -> list[OMMRecord]:
        snap_dir, _ = fetch_snapshot(
            group=self._group,
            snapshot_root=self._snapshot_root,
            cache_path=self._cache_path,
        )
        return load_snapshot(snap_dir).records


def _create_requests_session() -> _HTTPSession:
    try:
        import requests
    except ImportError as exc:
        msg = "HTTP connectors require the 'fetch' extra: pip install orbitguard[fetch]"
        raise RuntimeError(msg) from exc
    return requests.Session()


class SpaceTrackSource:
    """BYO-credential Space-Track.org GP connector (strictly local, zero redistribution).

    Reads ``SPACETRACK_IDENTITY`` and ``SPACETRACK_PASSWORD`` from the local environment
    unless passed explicitly. Per 10 U.S.C. § 2274 and Space-Track's user agreement,
    fetched catalogs are for local operator use only and must not be redistributed.
    """

    def __init__(
        self,
        *,
        identity: str | None = None,
        password: str | None = None,
        query_path: str = (
            "/basicspacedata/query/class/gp/decay_date/null-val/"
            "epoch/%3Enow-30/orderby/norad_cat_id/format/json"
        ),
        base_url: str = SPACETRACK_BASE_URL,
        timeout_s: float = 30.0,
        session: _HTTPSession | None = None,
    ) -> None:
        self._identity = identity or os.environ.get("SPACETRACK_IDENTITY", "")
        self._password = password or os.environ.get("SPACETRACK_PASSWORD", "")
        self._query_path = query_path
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._session = session

    @property
    def name(self) -> str:
        return "space-track"

    def fetch_omm(self) -> list[OMMRecord]:
        if not self._identity or not self._password:
            msg = (
                "Space-Track credentials missing. Set SPACETRACK_IDENTITY and "
                "SPACETRACK_PASSWORD locally (never commit or redistribute Space-Track data)."
            )
            raise ConnectorAuthError(msg)

        sess = self._session if self._session is not None else _create_requests_session()
        login_url = f"{self._base_url}/ajaxauth/login"
        resp = sess.post(
            login_url,
            data={"identity": self._identity, "password": self._password},
            timeout=self._timeout_s,
        )
        if resp.status_code != 200:
            msg = f"Space-Track login failed with HTTP {resp.status_code}"
            raise ConnectorAuthError(msg)

        query_url = f"{self._base_url}{self._query_path}"
        data_resp = sess.get(query_url, timeout=self._timeout_s)
        if data_resp.status_code != 200:
            msg = f"Space-Track GP query failed with HTTP {data_resp.status_code}"
            raise CatalogFetchError(msg, url=query_url, status_code=data_resp.status_code)

        return parse_omm_bytes(data_resp.content, fmt="json").records


class TraCSSSource:
    """BYO-credential NOAA Office of Space Commerce TraCSS connector (local env API key)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str = "/catalog/gp?format=json",
        base_url: str = TRACSS_DEFAULT_BASE_URL,
        timeout_s: float = 30.0,
        session: _HTTPSession | None = None,
    ) -> None:
        self._api_key = api_key or os.environ.get("TRACSS_API_KEY", "")
        self._endpoint = endpoint
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._session = session

    @property
    def name(self) -> str:
        return "noaa-tracss"

    def fetch_omm(self) -> list[OMMRecord]:
        if not self._api_key:
            msg = "NOAA TraCSS API key missing. Set TRACSS_API_KEY in your local environment."
            raise ConnectorAuthError(msg)

        sess = self._session if self._session is not None else _create_requests_session()
        url = f"{self._base_url}{self._endpoint}"
        resp = sess.get(
            url,
            headers={"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"},
            timeout=self._timeout_s,
        )
        if resp.status_code in (401, 403):
            msg = f"NOAA TraCSS authentication failed with HTTP {resp.status_code}"
            raise ConnectorAuthError(msg)
        if resp.status_code != 200:
            msg = f"NOAA TraCSS query failed with HTTP {resp.status_code}"
            raise CatalogFetchError(msg, url=url, status_code=resp.status_code)

        return parse_omm_bytes(resp.content, fmt="json").records


class EUSSTSource:
    """BYO-credential EU Space Surveillance and Tracking (EU SST) connector."""

    def __init__(
        self,
        *,
        token: str | None = None,
        endpoint: str = "/catalog/omm?format=json",
        base_url: str = EUSST_DEFAULT_BASE_URL,
        timeout_s: float = 30.0,
        session: _HTTPSession | None = None,
    ) -> None:
        self._token = token or os.environ.get("EUSST_API_TOKEN", "")
        self._endpoint = endpoint
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._session = session

    @property
    def name(self) -> str:
        return "eu-sst"

    def fetch_omm(self) -> list[OMMRecord]:
        if not self._token:
            msg = "EU SST bearer token missing. Set EUSST_API_TOKEN in your local environment."
            raise ConnectorAuthError(msg)

        sess = self._session if self._session is not None else _create_requests_session()
        url = f"{self._base_url}{self._endpoint}"
        resp = sess.get(
            url,
            headers={"Authorization": f"Bearer {self._token}", "Accept": "application/json"},
            timeout=self._timeout_s,
        )
        if resp.status_code in (401, 403):
            msg = f"EU SST authentication failed with HTTP {resp.status_code}"
            raise ConnectorAuthError(msg)
        if resp.status_code != 200:
            msg = f"EU SST query failed with HTTP {resp.status_code}"
            raise CatalogFetchError(msg, url=url, status_code=resp.status_code)

        return parse_omm_bytes(resp.content, fmt="json").records
