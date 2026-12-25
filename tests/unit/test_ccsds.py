"""Offline round-trip, SANA XML validation & negative-corpus tests for CCSDS CDM/ODM (OG-42)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from orbitguard.ccsds import (
    CCSDSParseError,
    CCSDSValidationError,
    CDMMessage,
    CDMObject,
    OPMMessage,
    candidate_to_cdm,
    parse_cdm_kvn,
    parse_cdm_text,
    parse_ephemeris_any,
    parse_ocm_xml,
    parse_oem_xml,
    parse_omm_text,
    parse_opm_text,
    validate_ccsds_xml,
    write_cdm_kvn,
    write_cdm_xml,
    write_ocm_kvn,
    write_ocm_xml,
    write_oem_kvn,
    write_oem_xml,
    write_omm_kvn,
    write_omm_xml,
    write_opm_kvn,
    write_opm_xml,
)
from orbitguard.ephemeris import parse_ocm_text, parse_oem_text
from orbitguard.models import (
    ConjunctionCandidate,
    CovarianceMatrix,
    EphemerisSegment,
    EphemerisState,
    ObjectSummary,
    OMMRecord,
)
from orbitguard.propagator import EphemerisPropagator

T0 = datetime(2026, 12, 24, 12, 34, 56, 123456, tzinfo=UTC)


def _diag_cov6(vals: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
    m = [[0.0] * 6 for _ in range(6)]
    for i, v in enumerate(vals):
        m[i][i] = v
    return tuple(tuple(row) for row in m)


def _sample_cdm() -> CDMMessage:
    cov1 = _diag_cov6((14400.0, 160000.0, 22500.0, 0.042, 0.12, 0.015))
    cov2 = _diag_cov6((48400.0, 490000.0, 62500.0, 0.185, 0.35, 0.09))
    return CDMMessage(
        CREATION_DATE=T0,
        ORIGINATOR="ORBITGUARD-TEST",
        MESSAGE_ID="OG-CDM-2026-001",
        TCA=T0 + timedelta(hours=3, microseconds=500),
        MISS_DISTANCE_M=412.6123456789,
        RELATIVE_SPEED_MS=14280.4123456789,
        RELATIVE_POSITION_RTN_M=(-94.2, 188.5, 354.7),
        RELATIVE_VELOCITY_RTN_MS=(112.4, -13910.2, 3228.6),
        COLLISION_PROBABILITY=2.456789012345e-4,
        COLLISION_PROBABILITY_METHOD="FOSTER-1992",
        OBJECT1=CDMObject(
            OBJECT="OBJECT1",
            OBJECT_DESIGNATOR="25544",
            OBJECT_NAME="ISS (ZARYA)",
            INTERNATIONAL_DESIGNATOR="1998-067A",
            REF_FRAME="EME2000",
            POSITION_KM=(4120.145123456789, -3912.620987654321, 3741.882555555555),
            VELOCITY_KMS=(4.912411111111, 5.421822222222, 2.011233333333),
            COVARIANCE_RTN_M2=cov1,  # type: ignore[arg-type]
        ),
        OBJECT2=CDMObject(
            OBJECT="OBJECT2",
            OBJECT_DESIGNATOR="49863",
            OBJECT_NAME="COSMOS 1408 DEB",
            INTERNATIONAL_DESIGNATOR="1982-092AN",
            OBJECT_TYPE="DEBRIS",
            REF_FRAME="EME2000",
            POSITION_KM=(4120.239123456789, -3912.808987654321, 3742.237555555555),
            VELOCITY_KMS=(-5.810411111111, -4.210222222222, 4.901233333333),
            COVARIANCE_RTN_M2=cov2,  # type: ignore[arg-type]
        ),
    )


def test_cdm_kvn_and_xml_roundtrip_fidelity_and_sana_validation() -> None:
    cdm = _sample_cdm()

    kvn = write_cdm_kvn(cdm)
    xml = write_cdm_xml(cdm)
    assert validate_ccsds_xml(xml, expected_root="cdm") == "cdm"

    for parsed in (parse_cdm_text(kvn), parse_cdm_text(xml)):
        assert abs((parsed.TCA - cdm.TCA).total_seconds()) <= 1e-6
        assert abs((parsed.CREATION_DATE - cdm.CREATION_DATE).total_seconds()) <= 1e-6
        assert pytest.approx(cdm.MISS_DISTANCE_M, rel=1e-12) == parsed.MISS_DISTANCE_M
        assert pytest.approx(cdm.COLLISION_PROBABILITY, rel=1e-12) == parsed.COLLISION_PROBABILITY
        np.testing.assert_allclose(parsed.OBJECT1.POSITION_KM, cdm.OBJECT1.POSITION_KM, rtol=1e-12)
        np.testing.assert_allclose(
            parsed.OBJECT2.COVARIANCE_RTN_M2, cdm.OBJECT2.COVARIANCE_RTN_M2, rtol=1e-12
        )


def test_opm_and_omm_kvn_xml_roundtrip_and_sana_validation() -> None:
    cov = CovarianceMatrix(
        EPOCH=T0,
        COV_REF_FRAME="RTN",
        MATRIX_6X6=_diag_cov6((0.04, 0.25, 0.09, 1e-6, 2e-6, 1e-6)),  # type: ignore[arg-type]
    )
    opm = OPMMessage(
        CREATION_DATE=T0,
        ORIGINATOR="ORBITGUARD",
        OBJECT_NAME="SENTINEL-2A",
        OBJECT_ID="2015-028A",
        REF_FRAME="GCRF",
        EPOCH=T0,
        POSITION_KM=(7160.123456789012, -120.555555555555, 80.222222222222),
        VELOCITY_KMS=(0.123456789012, 7.456789012345, 0.987654321098),
        MASS_KG=1140.0,
        SOLAR_RAD_AREA_M2=14.2,
        DRAG_AREA_M2=12.5,
        COVARIANCE=cov,
    )
    opm_kvn = write_opm_kvn(opm)
    opm_xml = write_opm_xml(opm)
    assert validate_ccsds_xml(opm_xml, expected_root="opm") == "opm"
    for parsed_opm in (parse_opm_text(opm_kvn), parse_opm_text(opm_xml)):
        assert abs((parsed_opm.EPOCH - opm.EPOCH).total_seconds()) <= 1e-6
        np.testing.assert_allclose(parsed_opm.POSITION_KM, opm.POSITION_KM, rtol=1e-12)
        assert parsed_opm.COVARIANCE is not None
        np.testing.assert_allclose(parsed_opm.COVARIANCE.MATRIX_6X6, cov.MATRIX_6X6, rtol=1e-12)

    omm = OMMRecord(
        OBJECT_NAME="ISS (ZARYA)",
        OBJECT_ID="1998-067A",
        NORAD_CAT_ID="25544",
        EPOCH=T0,
        MEAN_MOTION=15.49560532,
        ECCENTRICITY=0.0006703,
        INCLINATION=51.6416,
        RA_OF_ASC_NODE=247.4627,
        ARG_OF_PERICENTER=130.5360,
        MEAN_ANOMALY=325.0288,
        BSTAR=0.0001234,
    )
    omm_kvn = write_omm_kvn(omm, creation_date=T0)
    omm_xml = write_omm_xml(omm, creation_date=T0)
    assert validate_ccsds_xml(omm_xml, expected_root="omm") == "omm"
    for parsed_omm in (parse_omm_text(omm_kvn), parse_omm_text(omm_xml)):
        assert parsed_omm.NORAD_CAT_ID == "25544"
        assert abs((parsed_omm.EPOCH - omm.EPOCH).total_seconds()) <= 1e-6
        assert pytest.approx(omm.MEAN_MOTION, rel=1e-12) == parsed_omm.MEAN_MOTION


def test_oem_ocm_kvn_xml_roundtrip_position_only_linear_and_ocm_blocks() -> None:
    cov = CovarianceMatrix(
        EPOCH=T0,
        COV_REF_FRAME="EME2000",
        MATRIX_6X6=_diag_cov6((0.09, 0.36, 0.04, 1e-6, 4e-6, 1e-6)),  # type: ignore[arg-type]
    )
    seg = EphemerisSegment(
        FORMAT="OEM",
        OBJECT_NAME="TEST-SAT",
        OBJECT_ID="2026-001A",
        REF_FRAME="EME2000",
        START_TIME=T0,
        STOP_TIME=T0 + timedelta(minutes=2),
        INTERPOLATION="HERMITE",
        INTERPOLATION_DEGREE=3,
        STATES=[
            EphemerisState(EPOCH=T0, POSITION_KM=(7000.0, 0.0, 0.0), VELOCITY_KMS=(0.0, 7.5, 0.0)),
            EphemerisState(
                EPOCH=T0 + timedelta(minutes=1),
                POSITION_KM=(6990.0, 450.0, 0.0),
                VELOCITY_KMS=(-0.3, 7.49, 0.0),
            ),
            EphemerisState(
                EPOCH=T0 + timedelta(minutes=2),
                POSITION_KM=(6960.0, 899.0, 0.0),
                VELOCITY_KMS=(-0.6, 7.47, 0.0),
            ),
        ],
        COVARIANCES=[cov],
        PHYSICAL_PROPERTIES={"MASS": 420.5, "DRAG_AREA": 3.2},
    )

    oem_kvn = write_oem_kvn([seg], creation_date=T0)
    oem_xml = write_oem_xml([seg], creation_date=T0)
    assert validate_ccsds_xml(oem_xml, expected_root="oem") == "oem"
    for parsed_segs in (
        parse_oem_text(oem_kvn),
        parse_oem_xml(oem_xml),
        parse_ephemeris_any(oem_xml),
    ):
        assert len(parsed_segs) == 1
        assert abs((parsed_segs[0].STATES[1].EPOCH - seg.STATES[1].EPOCH).total_seconds()) <= 1e-6
        np.testing.assert_allclose(
            parsed_segs[0].STATES[1].POSITION_KM, seg.STATES[1].POSITION_KM, rtol=1e-12
        )
        np.testing.assert_allclose(
            parsed_segs[0].COVARIANCES[0].MATRIX_6X6, cov.MATRIX_6X6, rtol=1e-12
        )

    ocm_kvn = write_ocm_kvn([seg], creation_date=T0)
    ocm_xml = write_ocm_xml([seg], creation_date=T0)
    assert validate_ccsds_xml(ocm_xml, expected_root="ocm") == "ocm"
    for parsed_ocm in (
        parse_ocm_text(ocm_kvn),
        parse_ocm_xml(ocm_xml),
        parse_ephemeris_any(ocm_xml),
    ):
        assert len(parsed_ocm) == 1
        assert parsed_ocm[0].PHYSICAL_PROPERTIES["MASS"] == pytest.approx(420.5)
        np.testing.assert_allclose(
            parsed_ocm[0].COVARIANCES[0].MATRIX_6X6, cov.MATRIX_6X6, rtol=1e-12
        )

    # Position-only OEM with LINEAR interpolation propagates cleanly
    pos_only_oem = "\n".join(
        [
            "CCSDS_OEM_VERS = 3.0",
            "META_START",
            "OBJECT_NAME = POS-ONLY",
            "OBJECT_ID = 2026-002A",
            "REF_FRAME = TEME",
            "TIME_SYSTEM = UTC",
            f"START_TIME = {T0.strftime('%Y-%m-%dT%H:%M:%S.%f')}",
            f"STOP_TIME = {(T0 + timedelta(seconds=100)).strftime('%Y-%m-%dT%H:%M:%S.%f')}",
            "INTERPOLATION = LINEAR",
            "INTERPOLATION_DEGREE = 1",
            "META_STOP",
            f"{T0.strftime('%Y-%m-%dT%H:%M:%S.%f')} 7000.0 0.0 0.0",
            f"{(T0 + timedelta(seconds=100)).strftime('%Y-%m-%dT%H:%M:%S.%f')} 7000.0 750.0 0.0",
        ]
    )
    pos_segs = parse_oem_text(pos_only_oem)
    assert pos_segs[0].STATES[0].VELOCITY_KMS is None
    prop = EphemerisPropagator(pos_segs, target_frame="TEME")
    grid = prop.propagate_grid(T0, np.array([50.0], dtype=np.float64))
    np.testing.assert_allclose(grid.r[0, 0], [7000.0, 375.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(grid.v[0, 0], [0.0, 7.5, 0.0], atol=1e-9)

    # OCM with MAN block before TRAJ and PHYS after COV
    ocm_reordered = "\n".join(
        [
            "CCSDS_OCM_VERS = 3.0",
            "META_START",
            "OBJECT_NAME = OCM-ORDER",
            "TIME_SYSTEM = UTC",
            f"EPOCH_TZERO = {T0.strftime('%Y-%m-%dT%H:%M:%S.%f')}",
            "META_STOP",
            "MAN_START",
            "MAN_ID = BURN_1",
            "0.0 0.0 0.001 0.0",
            "MAN_STOP",
            "TRAJ_START",
            "TRAJ_ID = T1",
            "TRAJ_REF_FRAME = TEME",
            "0.0 7000.0 0.0 0.0 0.0 7.5 0.0",
            "60.0 6990.0 450.0 0.0 -0.3 7.49 0.0",
            "TRAJ_STOP",
            "PHYS_START",
            "MASS = 500.0 [kg]",
            "PHYS_STOP",
        ]
    )
    reordered = parse_ocm_text(ocm_reordered)
    assert len(reordered[0].MANEUVERS) == 1
    assert reordered[0].PHYSICAL_PROPERTIES["MASS"] == pytest.approx(500.0)


def test_candidate_to_cdm_and_negative_malformed_corpus() -> None:
    cand = ConjunctionCandidate(
        CREATION_DATE=T0,
        SCREENING_THRESHOLD_KM=5.0,
        INPUT_CATALOG_SHA256="a" * 64,
        CONFIG_SHA256="b" * 64,
        TCA=T0 + timedelta(hours=1),
        MISS_DISTANCE_KM=0.5,
        RELATIVE_SPEED_KMS=14.0,
        RELATIVE_POSITION_TEME_KM=(0.0, 0.5, 0.0),
        RELATIVE_VELOCITY_TEME_KMS=(14.0, 0.0, 0.0),
        RELATIVE_POSITION_RIC_KM=(0.1, 0.4, 0.2),
        COLLISION_PROBABILITY=1e-4,
        OBJECT1=ObjectSummary(
            OBJECT_DESIGNATOR="25544",
            OBJECT_NAME="ISS",
            EPOCH=T0,
            ELEMENT_AGE_DAYS=0.2,
            STALE_WARNING=False,
        ),
        OBJECT2=ObjectSummary(
            OBJECT_DESIGNATOR="49863",
            OBJECT_NAME="DEB",
            EPOCH=T0,
            ELEMENT_AGE_DAYS=0.3,
            STALE_WARNING=False,
        ),
    )
    cdm_from_cand = candidate_to_cdm(cand)
    assert validate_ccsds_xml(write_cdm_xml(cdm_from_cand), expected_root="cdm") == "cdm"

    # Negative corpus: XXE / DOCTYPE rejected loudly
    xxe = '<?xml version="1.0"?><!DOCTYPE cdm [<!ENTITY x "boom">]><cdm/>'
    with pytest.raises(CCSDSValidationError, match="DOCTYPE/ENTITY"):
        validate_ccsds_xml(xxe)

    # Wrong namespace rejected
    with pytest.raises(CCSDSValidationError, match="namespace"):
        validate_ccsds_xml('<cdm id="CCSDS_CDM_VERS" version="1.0"><header/><body/></cdm>')

    # Non-PSD covariance in CDM KVN rejected loudly
    bad_cdm_kvn = write_cdm_kvn(_sample_cdm()).replace("CR_R = 14400", "CR_R = -50000")
    with pytest.raises(CCSDSParseError, match="positive semi-definite"):
        parse_cdm_kvn(bad_cdm_kvn)

    # Unknown REF_FRAME rejected loudly
    bad_frame_kvn = write_cdm_kvn(_sample_cdm()).replace("REF_FRAME = EME2000", "REF_FRAME = MARS")
    with pytest.raises(CCSDSParseError, match="Unsupported ephemeris reference frame"):
        parse_cdm_kvn(bad_frame_kvn)

    # Missing required CDM header rejected loudly
    with pytest.raises(CCSDSParseError, match="CCSDS_CDM_VERS"):
        parse_cdm_kvn("ORIGINATOR = TEST\n")
