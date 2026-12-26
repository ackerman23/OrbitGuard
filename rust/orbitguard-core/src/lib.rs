//! OrbitGuard single-source-of-truth Rust astrodynamics core (PyO3 + wasm32).

pub mod pc;
pub mod sgp4_batch;
pub mod spatial;

#[cfg(feature = "python")]
mod py_bindings {
    use numpy::{
        IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
        PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
    };
    use pyo3::prelude::*;

    use crate::{pc, sgp4_batch, spatial};

    #[pyfunction]
    fn pc_2d_serra_principal(x_m: f64, y_m: f64, sigma_x: f64, sigma_y: f64, hbr: f64) -> f64 {
        pc::compute_pc_2d_serra_principal(x_m, y_m, sigma_x, sigma_y, hbr)
    }

    #[pyfunction]
    fn alfano_pc_max(miss_km: f64, hbr_km: f64) -> f64 {
        pc::compute_alfano_pc_max(miss_km, hbr_km)
    }

    #[pyfunction]
    #[pyo3(signature = (r, v, errors, offsets_s, r_coarse_km, hoots_rp=None, hoots_ra=None, hoots_margin=50.0))]
    #[allow(clippy::too_many_arguments)]
    fn screen_chunk_broadphase<'py>(
        py: Python<'py>,
        r: PyReadonlyArray3<'py, f64>,
        v: PyReadonlyArray3<'py, f64>,
        errors: PyReadonlyArray2<'py, i32>,
        offsets_s: PyReadonlyArray1<'py, f64>,
        r_coarse_km: f64,
        hoots_rp: Option<PyReadonlyArray1<'py, f64>>,
        hoots_ra: Option<PyReadonlyArray1<'py, f64>>,
        hoots_margin: f64,
    ) -> PyResult<(Vec<(usize, usize, usize)>, Vec<(usize, usize)>, Vec<(usize, usize)>)> {
        let shape = r.shape();
        let n_obj = shape[0];
        let n_times = shape[1];
        let r_slice = r.as_slice()?;
        let v_slice = v.as_slice()?;
        let e_slice = errors.as_slice()?;
        let t_slice = offsets_s.as_slice()?;
        let rp_opt = hoots_rp.as_ref().map(|a| a.as_slice()).transpose()?;
        let ra_opt = hoots_ra.as_ref().map(|a| a.as_slice()).transpose()?;

        let res = py.allow_threads(|| {
            spatial::screen_chunk_broadphase(
                r_slice,
                v_slice,
                e_slice,
                t_slice,
                n_obj,
                n_times,
                r_coarse_km,
                rp_opt,
                ra_opt,
                hoots_margin,
            )
        });
        Ok(res)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn propagate_sgp4_batch<'py>(
        py: Python<'py>,
        epoch_jd: PyReadonlyArray1<'py, f64>,
        epoch_fr: PyReadonlyArray1<'py, f64>,
        mean_motion_rev_day: PyReadonlyArray1<'py, f64>,
        eccentricity: PyReadonlyArray1<'py, f64>,
        inclination_deg: PyReadonlyArray1<'py, f64>,
        raan_deg: PyReadonlyArray1<'py, f64>,
        argp_deg: PyReadonlyArray1<'py, f64>,
        mean_anomaly_deg: PyReadonlyArray1<'py, f64>,
        bstar: PyReadonlyArray1<'py, f64>,
        jd: PyReadonlyArray1<'py, f64>,
        fr: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>, Bound<'py, PyArray2<i32>>)> {
        let n = mean_motion_rev_day.len();
        let t = jd.len();
        let ep_jd = epoch_jd.as_slice()?;
        let ep_fr = epoch_fr.as_slice()?;
        let mm = mean_motion_rev_day.as_slice()?;
        let ecc = eccentricity.as_slice()?;
        let inc = inclination_deg.as_slice()?;
        let raan = raan_deg.as_slice()?;
        let argp = argp_deg.as_slice()?;
        let ma = mean_anomaly_deg.as_slice()?;
        let bs = bstar.as_slice()?;
        let jd_s = jd.as_slice()?;
        let fr_s = fr.as_slice()?;

        let (r_vec, v_vec, e_vec) = py.allow_threads(|| {
            sgp4_batch::propagate_sgp4_batch(
                ep_jd, ep_fr, mm, ecc, inc, raan, argp, ma, bs, jd_s, fr_s,
            )
        });

        let r_arr = r_vec.into_pyarray(py).reshape([n, t, 3])?;
        let v_arr = v_vec.into_pyarray(py).reshape([n, t, 3])?;
        let e_arr = e_vec.into_pyarray(py).reshape([n, t])?;
        Ok((r_arr, v_arr, e_arr))
    }

    #[pyfunction]
    fn spatial_hash_pairs<'py>(
        py: Python<'py>,
        positions: PyReadonlyArray2<'py, f64>,
        r_coarse_km: f64,
    ) -> PyResult<(Bound<'py, PyArray1<usize>>, Bound<'py, PyArray1<usize>>)> {
        let shape = positions.shape();
        let n = shape[0];
        let slice = positions.as_slice()?;
        let valid: Vec<usize> = (0..n).collect();
        let pairs = py.allow_threads(|| spatial::spatial_hash_pairs(slice, &valid, r_coarse_km));
        let mut a = Vec::with_capacity(pairs.len());
        let mut b = Vec::with_capacity(pairs.len());
        for (ia, ib) in pairs {
            a.push(ia);
            b.push(ib);
        }
        Ok((a.into_pyarray(py), b.into_pyarray(py)))
    }

    #[pymodule]
    fn _orbitguard_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(pc_2d_serra_principal, m)?)?;
        m.add_function(wrap_pyfunction!(alfano_pc_max, m)?)?;
        m.add_function(wrap_pyfunction!(screen_chunk_broadphase, m)?)?;
        m.add_function(wrap_pyfunction!(propagate_sgp4_batch, m)?)?;
        m.add_function(wrap_pyfunction!(spatial_hash_pairs, m)?)?;
        Ok(())
    }
}

#[cfg(feature = "wasm")]
mod wasm_bindings {
    use wasm_bindgen::prelude::*;

    use crate::{pc, sgp4_batch};

    #[wasm_bindgen]
    pub fn pc_2d_serra_principal(x_m: f64, y_m: f64, sigma_x: f64, sigma_y: f64, hbr: f64) -> f64 {
        pc::compute_pc_2d_serra_principal(x_m, y_m, sigma_x, sigma_y, hbr)
    }

    #[wasm_bindgen]
    pub fn alfano_pc_max(miss_km: f64, hbr_km: f64) -> f64 {
        pc::compute_alfano_pc_max(miss_km, hbr_km)
    }

    #[wasm_bindgen]
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_scene_f32(
        epoch_jd: &[f64],
        epoch_fr: &[f64],
        mean_motion_rev_day: &[f64],
        eccentricity: &[f64],
        inclination_deg: &[f64],
        raan_deg: &[f64],
        argp_deg: &[f64],
        mean_anomaly_deg: &[f64],
        bstar: &[f64],
        jd: f64,
        fr: f64,
        gmst: f64,
        is_eci: bool,
    ) -> Vec<f32> {
        sgp4_batch::propagate_scene_f32(
            epoch_jd,
            epoch_fr,
            mean_motion_rev_day,
            eccentricity,
            inclination_deg,
            raan_deg,
            argp_deg,
            mean_anomaly_deg,
            bstar,
            jd,
            fr,
            gmst,
            is_eci,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serra_cara_parity() {
        // Exact CARA reference values from Python risk.py (Foster)
        let cases: [(f64, f64, f64, f64, f64, f64); 4] = [
            (0.1, 0.05, 0.25, 0.05, 0.02, 8.950032334769e-3),
            (0.5, 0.02, 1.0, 0.02, 0.015, 3.001737292043e-3),
            (1.5, 0.1, 0.35, 0.025, 0.01, 2.607207711616e-10),
            (2.0, 0.5, 10.0, 2.0, 0.025, 1.484410972784e-5),
        ];
        for (xm, ym, sx, sy, hbr, expected) in cases {
            let got = pc::compute_pc_2d_serra_principal(xm, ym, sx, sy, hbr);
            let rel = (got - expected).abs() / expected.max(1e-15);
            assert!(rel < 1e-10, "got={got}, expected={expected}, rel={rel}");
        }
    }

    #[test]
    fn test_spatial_hash_exact() {
        let pts = vec![
            0.0, 0.0, 0.0,
            10.0, 0.0, 0.0,
            500.0, 500.0, 500.0,
            505.0, 500.0, 500.0,
        ];
        let pairs = spatial::spatial_hash_pairs(&pts, &[0, 1, 2, 3], 15.0);
        assert_eq!(pairs, vec![(0, 1), (2, 3)]);
    }
}
