"""Unit tests for Numerical SP propagator, variational STM covariance, and Orekit bridge (#93)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from orbitguard.models import ScreeningConfig
from orbitguard.numerical import (
    J2_EARTH,
    MU_EARTH_KM3_S2,
    R_EARTH_KM,
    ForceModelConfig,
    NumericalPropagator,
    NumericalStateInput,
    OrekitPropagator,
    SpacecraftProperties,
    SpaceWeather,
    parse_space_weather_csv,
)
from orbitguard.screening import screen_catalog


def test_two_body_energy_and_stm_variational_accuracy() -> None:
    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    a_km = 6800.0
    v_circ = math.sqrt(MU_EARTH_KM3_S2 / a_km)
    period_s = 2.0 * math.pi * math.sqrt(a_km**3 / MU_EARTH_KM3_S2)

    st = NumericalStateInput(
        object_id="TEST-2B",
        epoch_utc=t0,
        position_km=(a_km, 0.0, 0.0),
        velocity_kms=(0.0, v_circ, 0.0),
    )
    fm = ForceModelConfig(
        gravity_degree=0,
        include_drag=False,
        include_srp=False,
        include_third_body=False,
    )
    prop = NumericalPropagator([st], force_model=fm)

    p0 = np.diag([0.05**2, 0.1**2, 0.05**2, 1e-4**2, 1e-4**2, 1e-4**2])
    res = prop.propagate_state_and_covariance(
        0,
        t0 + timedelta(seconds=period_s),
        initial_cov_6x6_km=p0,
        process_noise_acc_kms2=(1e-8, 1e-8, 1e-8),
    )
    # After exactly 1 two-body orbit, satellite returns to initial position to sub-millimeter
    assert math.hypot(res.position_km[0] - a_km, res.position_km[1], res.position_km[2]) < 1e-6
    assert res.stm_det is not None
    assert abs(res.stm_det - 1.0) < 1e-6
    assert res.cov_6x6_km is not None
    cov_arr = np.asarray(res.cov_6x6_km, dtype=np.float64)
    assert np.allclose(cov_arr, cov_arr.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(cov_arr))) > 0.0

    # Cross-check STM against nonlinear finite-difference perturbation over quarter orbit
    dt_q = 0.25 * period_s
    res_q = prop.propagate_state_and_covariance(0, t0 + timedelta(seconds=dt_q))
    assert res_q.stm_6x6 is not None
    phi = np.asarray(res_q.stm_6x6, dtype=np.float64)
    dx0 = np.array([0.01, -0.005, 0.002, 1e-5, -2e-5, 1e-5], dtype=np.float64)
    st_pert = NumericalStateInput(
        object_id="TEST-PERT",
        epoch_utc=t0,
        position_km=(a_km + dx0[0], dx0[1], dx0[2]),
        velocity_kms=(dx0[3], v_circ + dx0[4], dx0[5]),
    )
    prop_pert = NumericalPropagator([st_pert], force_model=fm)
    res_p = prop_pert.propagate_state_and_covariance(0, t0 + timedelta(seconds=dt_q))
    dx_nl = np.array([*res_p.position_km, *res_p.velocity_kms], dtype=np.float64) - np.array(
        [*res_q.position_km, *res_q.velocity_kms], dtype=np.float64
    )
    dx_lin = phi @ dx0
    assert np.allclose(dx_lin, dx_nl, rtol=1e-3, atol=1e-6)


def test_j2_nodal_precession_and_full_sp_drag_decay() -> None:
    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    a_km = 6778.0  # ~400 km LEO
    inc = math.radians(51.64)
    v_circ = math.sqrt(MU_EARTH_KM3_S2 / a_km)
    st = NumericalStateInput(
        object_id="ISS-SP",
        epoch_utc=t0,
        position_km=(a_km, 0.0, 0.0),
        velocity_kms=(0.0, v_circ * math.cos(inc), v_circ * math.sin(inc)),
        spacecraft=SpacecraftProperties(mass_kg=400.0, drag_area_m2=10.0, cd=2.2),
    )

    # Full force model (J2..J4 + drag + conical SRP + Sun/Moon) over 6 hours
    fm_full = ForceModelConfig(
        gravity_degree=4,
        include_drag=True,
        include_srp=True,
        include_third_body=True,
        space_weather=SpaceWeather(f107=180.0, ap=25.0),
    )
    prop = NumericalPropagator([st], force_model=fm_full)
    res = prop.propagate_state_and_covariance(0, t0 + timedelta(hours=6))

    # Verify J2 westward RAAN precession & drag energy loss
    r_vec = np.asarray(res.position_km)
    v_vec = np.asarray(res.velocity_kms)
    h_vec = np.cross(r_vec, v_vec)
    raan_end = math.atan2(float(h_vec[0]), -float(h_vec[1]))
    n = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    expected_draan = -1.5 * n * J2_EARTH * (R_EARTH_KM / a_km) ** 2 * math.cos(inc) * 6 * 3600.0
    assert abs(raan_end - expected_draan) / abs(expected_draan) < 0.05

    e0 = 0.5 * v_circ**2 - MU_EARTH_KM3_S2 / a_km
    e1 = 0.5 * float(np.dot(v_vec, v_vec)) - MU_EARTH_KM3_S2 / float(np.linalg.norm(r_vec))
    assert e1 < e0  # Drag dissipates mechanical energy


def test_numerical_propagator_plugs_into_screen_catalog_and_orekit_bridge() -> None:
    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    a_km = 6800.0
    v_circ = math.sqrt(MU_EARTH_KM3_S2 / a_km)

    # Two orthogonal circular orbits crossing at (a_km, 0, 0) at t0 + 1 orbit (with 1 km offset)
    s1 = NumericalStateInput(
        object_id="SAT-A",
        epoch_utc=t0,
        position_km=(a_km, 0.0, 0.0),
        velocity_kms=(0.0, v_circ, 0.0),
    )
    s2 = NumericalStateInput(
        object_id="SAT-B",
        epoch_utc=t0,
        position_km=(a_km + 1.0, 0.0, 0.0),
        velocity_kms=(0.0, 0.0, v_circ),
    )
    fm = ForceModelConfig(
        gravity_degree=2,
        include_drag=False,
        include_srp=False,
        include_third_body=False,
    )
    prop = NumericalPropagator([s1, s2], force_model=fm)
    cfg = ScreeningConfig(
        t_start=t0 - timedelta(minutes=2),
        t_end=t0 + timedelta(minutes=2),
        coarse_step_s=15.0,
        threshold_km=5.0,
    )
    res = screen_catalog(prop, cfg)
    assert len(res.encounters) >= 1
    assert res.encounters[0].miss_distance_km < 2.0

    # Orekit bridge manifest & zero-JVM error check
    orekit_prop = OrekitPropagator([s1], force_model=ForceModelConfig(gravity_degree=20))
    manifest = orekit_prop.force_model_manifest()
    assert manifest["backend"] == "orekit-jpype"
    assert manifest["status"] == "live_orekit_jpype_bindings"
    assert manifest["effective_gravity"] == "HOLMES_FEATHERSTONE_20x0"
    with pytest.raises(RuntimeError, match="orekit-jpype"):
        orekit_prop.propagate_grid(t0, np.array([0.0]))

    # Space weather CSV parser
    sw_csv = "DATE,AP_AVG,F10.7_OBS,F10.7_OBS_CENTER81\n2026-12-25,18,162.4,158.0\n"
    parsed_sw = parse_space_weather_csv(sw_csv)
    assert "2026-12-25" in parsed_sw
    assert abs(parsed_sw["2026-12-25"].f107 - 162.4) < 1e-6


def test_numerical_propagator_warnings_backward_snc_and_dense_cache() -> None:
    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    a_km = 6800.0
    v_circ = math.sqrt(MU_EARTH_KM3_S2 / a_km)
    st = NumericalStateInput(
        object_id="WARN-SAT",
        epoch_utc=t0,
        position_km=(a_km, 0.0, 0.0),
        velocity_kms=(0.0, v_circ, 0.0),
    )

    # Warning emitted when unsupported gravity degree/order or solid tides requested
    with pytest.warns(UserWarning, match="zonal harmonics J2-J4"):
        NumericalPropagator([st], force_model=ForceModelConfig(gravity_degree=8))
    with pytest.warns(UserWarning, match="zonal harmonics J2-J4"):
        NumericalPropagator([st], force_model=ForceModelConfig(include_solid_tides=True))

    # Backward SNC must preserve negative dt_s sign on P_rv cross-term and remain PSD
    fm_2b = ForceModelConfig(
        gravity_degree=0,
        include_drag=False,
        include_srp=False,
        include_third_body=False,
    )
    prop = NumericalPropagator([st], force_model=fm_2b)
    p0 = np.zeros((6, 6), dtype=np.float64)
    res_back = prop.propagate_state_and_covariance(
        0,
        t0 - timedelta(seconds=120.0),
        initial_cov_6x6_km=p0,
        process_noise_acc_kms2=(1e-6, 1e-6, 1e-6),
    )
    assert res_back.cov_6x6_km is not None
    cov_b = np.asarray(res_back.cov_6x6_km, dtype=np.float64)
    assert cov_b[0, 3] < 0.0
    assert cov_b[3, 0] == pytest.approx(cov_b[0, 3])
    assert float(np.min(np.linalg.eigvalsh(cov_b))) > 0.0

    # Dense-output cache populated by propagate_grid matches direct integration in propagate_pair
    st2 = NumericalStateInput(
        object_id="WARN-SAT-2",
        epoch_utc=t0,
        position_km=(a_km + 2.0, 0.0, 0.0),
        velocity_kms=(0.0, 0.0, v_circ),
    )
    prop_pair = NumericalPropagator([st, st2], force_model=fm_2b)
    prop_pair.propagate_grid(t0, np.array([-60.0, 0.0, 60.0]))
    ps_cached = prop_pair.propagate_pair(0, 1, t0, 23.5)
    prop_fresh = NumericalPropagator([st, st2], force_model=fm_2b)
    ps_fresh = prop_fresh.propagate_pair(0, 1, t0, 23.5)
    assert np.allclose(ps_cached.r_a, ps_fresh.r_a, rtol=1e-10, atol=1e-9)
    assert np.allclose(ps_cached.v_b, ps_fresh.v_b, rtol=1e-10, atol=1e-9)


def test_orekit_propagator_live_bindings_with_mock_jvm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise all Orekit 12.x Java bindings (force models, ephemeris cache, STM harvester)."""
    import sys
    import types

    calls: dict[str, list[str]] = {"forces": [], "providers": [], "vm": []}

    class _Vec3D:
        def __init__(self, x: float, y: float, z: float) -> None:
            self._v = (x, y, z)

        def getX(self) -> float:
            return self._v[0]

        def getY(self) -> float:
            return self._v[1]

        def getZ(self) -> float:
            return self._v[2]

    class _PV:
        def __init__(self, p: _Vec3D, v: _Vec3D) -> None:
            self._p, self._v = p, v

        def getPosition(self) -> _Vec3D:
            return self._p

        def getVelocity(self) -> _Vec3D:
            return self._v

    class _State:
        def __init__(self, pv: _PV) -> None:
            self._pv = pv

        def getPVCoordinates(self, _frame: object) -> _PV:
            return self._pv

    class _RealMatrix:
        def getEntry(self, r: int, c: int) -> float:
            return 1.0 if r == c else (0.5 if (r == 0 and c == 3) else 0.0)

    class _Harvester:
        def getStateTransitionMatrix(self, _state: object) -> _RealMatrix:
            return _RealMatrix()

    class _Ephem:
        def __init__(self, init_state: _State) -> None:
            self._st = init_state
            self.hits = 0

        def propagate(self, _ad: object) -> _State:
            self.hits += 1
            return self._st

    class _EphemGen:
        def __init__(self, ephem: _Ephem) -> None:
            self._ephem = ephem

        def getGeneratedEphemeris(self) -> _Ephem:
            return self._ephem

    class _NumProp:
        def __init__(self, _integrator: object) -> None:
            self._init: _State | None = None
            self._ephem: _Ephem | None = None

        @staticmethod
        def tolerances(
            _pos_tol: float, _orbit: object, _otype: object
        ) -> tuple[list[float], list[float]]:
            return ([1e-3] * 6, [1e-6] * 6)

        def setOrbitType(self, _otype: object) -> None:
            return None

        def setInitialState(self, st: _State) -> None:
            self._init = st

        def addForceModel(self, fm: object) -> None:
            calls["forces"].append(type(fm).__name__)

        def getEphemerisGenerator(self) -> _EphemGen:
            assert self._init is not None
            self._ephem = _Ephem(self._init)
            return _EphemGen(self._ephem)

        def setupMatricesComputation(self, _name: str, _a: object, _b: object) -> _Harvester:
            return _Harvester()

        def propagate(self, _t1: object, _t2: object = None) -> _State:
            assert self._init is not None
            return self._init

    def _mod(name: str, **attrs: object) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    class _GravProvider:
        def getAe(self) -> float:
            return 6378136.3

        def getMu(self) -> float:
            return 3.986004415e14

        def getTideSystem(self) -> str:
            return "TIDE_FREE"

    class _DataMgr:
        def addProvider(self, p: object) -> None:
            calls["providers"].append(type(p).__name__)

    class _DataCtx:
        @staticmethod
        def getDefault() -> object:
            return types.SimpleNamespace(getDataProvidersManager=lambda: _DataMgr())

    class _MSAFE:
        DEFAULT_SUPPORTED_NAMES = "msafe"
        StrengthLevel = types.SimpleNamespace(AVERAGE="AVG")

        def __init__(self, *_a: object) -> None:
            pass

    class HolmesFeatherstoneAttractionModel:
        def __init__(self, *_a: object) -> None:
            pass

    class DragForce:
        def __init__(self, *_a: object) -> None:
            pass

    class SolarRadiationPressure:
        def __init__(self, *_a: object) -> None:
            pass

    class ThirdBodyAttraction:
        def __init__(self, *_a: object) -> None:
            pass

    class SolidTides:
        def __init__(self, *_a: object) -> None:
            pass

    fake_modules = {
        "orekit_jpype": _mod("orekit_jpype", initVM=lambda: calls["vm"].append("initVM")),
        "java.io": _mod("java.io", File=lambda p: p),
        "org.hipparchus.geometry.euclidean.threed": _mod(
            "org.hipparchus.geometry.euclidean.threed", Vector3D=_Vec3D
        ),
        "org.hipparchus.ode.nonstiff": _mod(
            "org.hipparchus.ode.nonstiff", DormandPrince853Integrator=lambda *_a: "DP853"
        ),
        "org.orekit.bodies": _mod(
            "org.orekit.bodies",
            OneAxisEllipsoid=lambda *_a: "EARTH",
            CelestialBodyFactory=types.SimpleNamespace(
                getSun=lambda: "SUN", getMoon=lambda: "MOON"
            ),
        ),
        "org.orekit.data": _mod(
            "org.orekit.data",
            DataContext=_DataCtx,
            ZipJarCrawler=type("ZipJarCrawler", (), {"__init__": lambda self, *_a: None}),
            DirectoryCrawler=type("DirectoryCrawler", (), {"__init__": lambda self, *_a: None}),
        ),
        "org.orekit.forces.drag": _mod(
            "org.orekit.forces.drag", IsotropicDrag=lambda *_a: "DRAG_S", DragForce=DragForce
        ),
        "org.orekit.forces.gravity": _mod(
            "org.orekit.forces.gravity",
            HolmesFeatherstoneAttractionModel=HolmesFeatherstoneAttractionModel,
            ThirdBodyAttraction=ThirdBodyAttraction,
            SolidTides=SolidTides,
        ),
        "org.orekit.forces.gravity.potential": _mod(
            "org.orekit.forces.gravity.potential",
            GravityFieldFactory=types.SimpleNamespace(
                getNormalizedProvider=lambda _d, _o: _GravProvider()
            ),
        ),
        "org.orekit.forces.radiation": _mod(
            "org.orekit.forces.radiation",
            IsotropicRadiationSingleCoefficient=lambda *_a: "SRP_S",
            SolarRadiationPressure=SolarRadiationPressure,
        ),
        "org.orekit.frames": _mod(
            "org.orekit.frames",
            FramesFactory=types.SimpleNamespace(
                getEME2000=lambda: "EME2000", getITRF=lambda *_a: "ITRF"
            ),
        ),
        "org.orekit.models.earth.atmosphere": _mod(
            "org.orekit.models.earth.atmosphere", NRLMSISE00=lambda *_a: "NRLMSISE00"
        ),
        "org.orekit.models.earth.atmosphere.data": _mod(
            "org.orekit.models.earth.atmosphere.data",
            MarshallSolarActivityFutureEstimation=_MSAFE,
        ),
        "org.orekit.orbits": _mod(
            "org.orekit.orbits",
            CartesianOrbit=lambda pv, *_a: pv,
            OrbitType=types.SimpleNamespace(CARTESIAN="CARTESIAN"),
        ),
        "org.orekit.propagation": _mod(
            "org.orekit.propagation", SpacecraftState=lambda orbit, _m: _State(orbit)
        ),
        "org.orekit.propagation.numerical": _mod(
            "org.orekit.propagation.numerical", NumericalPropagator=_NumProp
        ),
        "org.orekit.time": _mod(
            "org.orekit.time",
            TimeScalesFactory=types.SimpleNamespace(getUTC=lambda: "UTC", getUT1=lambda *_a: "UT1"),
            AbsoluteDate=lambda *a: a,
        ),
        "org.orekit.utils": _mod(
            "org.orekit.utils",
            IERSConventions=types.SimpleNamespace(IERS_2010="IERS_2010"),
            Constants=types.SimpleNamespace(
                WGS84_EARTH_EQUATORIAL_RADIUS=6378137.0,
                WGS84_EARTH_FLATTENING=1.0 / 298.257223563,
                EIGEN5C_EARTH_MU=3.986004415e14,
            ),
            PVCoordinates=_PV,
        ),
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    st = NumericalStateInput(
        object_id="OREKIT-SAT",
        epoch_utc=t0,
        position_km=(6800.0, 10.0, -5.0),
        velocity_kms=(0.0, 7.66, 0.1),
    )
    fm = ForceModelConfig(
        gravity_degree=20,
        gravity_order=20,
        include_drag=True,
        include_srp=True,
        include_third_body=True,
        include_solid_tides=True,
    )
    prop = OrekitPropagator([st], force_model=fm, orekit_data_path="orekit-data.zip")
    grid = prop.propagate_grid(t0, np.array([0.0, 60.0]))
    assert calls["vm"] == ["initVM"]
    assert calls["providers"] == ["ZipJarCrawler"]
    assert "HolmesFeatherstoneAttractionModel" in calls["forces"]
    assert "DragForce" in calls["forces"]
    assert "SolarRadiationPressure" in calls["forces"]
    assert calls["forces"].count("ThirdBodyAttraction") == 2
    assert "SolidTides" in calls["forces"]
    assert np.allclose(grid.r[0, 0], [6800.0, 10.0, -5.0])

    # Cached BoundedPropagator hit in propagate_pair
    ps = prop.propagate_pair(0, 0, t0, 30.0)
    assert np.allclose(ps.r_a, [6800.0, 10.0, -5.0])

    # MatricesHarvester STM + SNC covariance
    res = prop.propagate_state_and_covariance(
        0,
        t0 + timedelta(seconds=60.0),
        initial_cov_6x6_km=np.eye(6, dtype=np.float64) * 0.01,
        process_noise_acc_kms2=(1e-7, 1e-7, 1e-7),
    )
    assert res.stm_6x6 is not None
    assert abs(res.stm_6x6[0][3] - 0.5) < 1e-12
    assert res.cov_6x6_km is not None
