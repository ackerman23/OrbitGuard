"""ORBITGUARD: Benchmark-validated Python satellite conjunction screening engine."""

__version__ = "1.1.0"

from orbitguard.api import ScreeningRun, load_catalog, pc, pc_max, screen
from orbitguard.archive import ParquetArchive, PostgresTimescaleSink, query_archive_duckdb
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
from orbitguard.maneuver import (
    BurnCommand,
    CamConstraints,
    CamDecisionBriefing,
    GatesModel,
    GroundPassWindow,
    compute_cam_pareto,
    evaluate_impulsive_burn,
    evaluate_should_i_burn,
    optimize_cam,
    rescreen_post_burn_catalog,
    yamanaka_ankersen_stm,
)
from orbitguard.mcp_server import create_mcp_server, invoke_mcp_tool, list_mcp_tools
from orbitguard.models import ConjunctionCandidate, OMMRecord, ScreeningConfig
from orbitguard.numerical import (
    ForceModelConfig,
    NumericalPropagator,
    NumericalStateInput,
    OrekitPropagator,
    SpacecraftProperties,
    SpaceWeather,
    parse_space_weather_csv,
)
from orbitguard.widget import RicBPlaneWidgetSpec, create_ric_bplane_widget

__all__ = [
    "AlertPolicy",
    "AlertStateStore",
    "BurnCommand",
    "CamConstraints",
    "CamDecisionBriefing",
    "CatalogSource",
    "CelesTrakSource",
    "ConjunctionCandidate",
    "ConjunctionEvent",
    "EUSSTSource",
    "EventTracker",
    "ForceModelConfig",
    "GatesModel",
    "GroundPassWindow",
    "LocalFileSource",
    "NumericalPropagator",
    "NumericalStateInput",
    "OMMRecord",
    "OrekitPropagator",
    "ParquetArchive",
    "PostgresTimescaleSink",
    "RicBPlaneWidgetSpec",
    "ScreeningConfig",
    "ScreeningRun",
    "SpaceTrackSource",
    "SpaceWeather",
    "SpacecraftProperties",
    "TraCSSSource",
    "__version__",
    "candidate_to_cdm",
    "compute_cam_pareto",
    "conjunction_event_id",
    "create_mcp_server",
    "create_ric_bplane_widget",
    "dispatch_alerts",
    "evaluate_impulsive_burn",
    "evaluate_should_i_burn",
    "invoke_mcp_tool",
    "list_mcp_tools",
    "load_catalog",
    "optimize_cam",
    "parse_cdm_text",
    "parse_ephemeris_any",
    "parse_omm_text",
    "parse_opm_text",
    "parse_space_weather_csv",
    "pc",
    "pc_max",
    "query_archive_duckdb",
    "rescreen_post_burn_catalog",
    "screen",
    "write_cdm_kvn",
    "write_cdm_xml",
    "yamanaka_ankersen_stm",
]
