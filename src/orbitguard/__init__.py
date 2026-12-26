"""ORBITGUARD: Benchmark-validated Python satellite conjunction screening engine."""

__version__ = "1.1.0"

from orbitguard.api import ScreeningRun, load_catalog, pc, pc_max, screen
from orbitguard.ccsds import (
    candidate_to_cdm,
    parse_cdm_text,
    parse_ephemeris_any,
    parse_omm_text,
    parse_opm_text,
    write_cdm_kvn,
    write_cdm_xml,
)
from orbitguard.connectors import (
    CatalogSource,
    CelesTrakSource,
    EUSSTSource,
    LocalFileSource,
    SpaceTrackSource,
    TraCSSSource,
)
from orbitguard.events import (
    AlertPolicy,
    AlertStateStore,
    ConjunctionEvent,
    EventTracker,
    conjunction_event_id,
    dispatch_alerts,
)
from orbitguard.models import ConjunctionCandidate, OMMRecord, ScreeningConfig

__all__ = [
    "AlertPolicy",
    "AlertStateStore",
    "CatalogSource",
    "CelesTrakSource",
    "ConjunctionCandidate",
    "ConjunctionEvent",
    "EUSSTSource",
    "EventTracker",
    "LocalFileSource",
    "OMMRecord",
    "ScreeningConfig",
    "ScreeningRun",
    "SpaceTrackSource",
    "TraCSSSource",
    "__version__",
    "candidate_to_cdm",
    "conjunction_event_id",
    "dispatch_alerts",
    "load_catalog",
    "parse_cdm_text",
    "parse_ephemeris_any",
    "parse_omm_text",
    "parse_opm_text",
    "pc",
    "pc_max",
    "screen",
    "write_cdm_kvn",
    "write_cdm_xml",
]
