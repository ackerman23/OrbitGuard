//! Rayon-parallel WGS-72 SGP4 batch propagator (native Python + browser wasm32).

#[cfg(feature = "python")]
use rayon::prelude::*;

const WGS72_EARTH_RADIUS_KM: f64 = 6378.135;

fn build_wgs72_constants(
    ep_jd: f64,
    ep_fr: f64,
    mm_rev_day: f64,
    ecc: f64,
    inc_deg: f64,
    raan_deg: f64,
    argp_deg: f64,
    ma_deg: f64,
    bstar: f64,
) -> Option<sgp4::Constants> {
    let deg2rad = std::f64::consts::PI / 180.0;
    let rev_day_to_rad_min = std::f64::consts::PI / 720.0;
    let epoch_years_j2000 = ((ep_jd - 2451545.0) + ep_fr) / 365.25;
    let orbit = sgp4::Orbit::from_kozai_elements(
        &sgp4::WGS72,
        inc_deg * deg2rad,
        raan_deg * deg2rad,
        ecc,
        argp_deg * deg2rad,
        ma_deg * deg2rad,
        mm_rev_day * rev_day_to_rad_min,
    )
    .ok()?;
    sgp4::Constants::new(
        sgp4::WGS72,
        sgp4::afspc_epoch_to_sidereal_time,
        epoch_years_j2000,
        bstar,
        orbit,
    )
    .ok()
}

/// Propagate N satellites (specified by OMM orbital elements) across T split-JD epochs
/// using WGS-72 SGP4 (AFSPC compatibility mode matching Vallado AIAA 2006-6753).
///
/// Returns flat arrays `(r_flat, v_flat, err_flat)` of lengths `(N*T*3, N*T*3, N*T)`.
#[allow(clippy::too_many_arguments)]
pub fn propagate_sgp4_batch(
    epoch_jd: &[f64],
    epoch_fr: &[f64],
    mean_motion_rev_day: &[f64],
    eccentricity: &[f64],
    inclination_deg: &[f64],
    raan_deg: &[f64],
    argp_deg: &[f64],
    mean_anomaly_deg: &[f64],
    bstar: &[f64],
    jd: &[f64],
    fr: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<i32>) {
    let n = mean_motion_rev_day.len();
    let t = jd.len();
    let mut r_out = vec![f64::NAN; n * t * 3];
    let mut v_out = vec![f64::NAN; n * t * 3];
    let mut err_out = vec![1_i32; n * t];

    let propagate_one = |i: usize, r_slice: &mut [f64], v_slice: &mut [f64], e_slice: &mut [i32]| {
        let Some(consts) = build_wgs72_constants(
            epoch_jd[i],
            epoch_fr[i],
            mean_motion_rev_day[i],
            eccentricity[i],
            inclination_deg[i],
            raan_deg[i],
            argp_deg[i],
            mean_anomaly_deg[i],
            bstar[i],
        ) else {
            return;
        };
        let ep_jd = epoch_jd[i];
        let ep_fr = epoch_fr[i];
        for k in 0..t {
            let tsince_min = ((jd[k] - ep_jd) + (fr[k] - ep_fr)) * 1440.0;
            match consts.propagate(sgp4::MinutesSinceEpoch(tsince_min)) {
                Ok(pred) => {
                    let b = k * 3;
                    r_slice[b] = pred.position[0];
                    r_slice[b + 1] = pred.position[1];
                    r_slice[b + 2] = pred.position[2];
                    v_slice[b] = pred.velocity[0];
                    v_slice[b + 1] = pred.velocity[1];
                    v_slice[b + 2] = pred.velocity[2];
                    e_slice[k] = 0;
                }
                Err(_) => {
                    e_slice[k] = 6;
                }
            }
        }
    };

    #[cfg(feature = "python")]
    {
        r_out
            .par_chunks_mut(t * 3)
            .zip(v_out.par_chunks_mut(t * 3))
            .zip(err_out.par_chunks_mut(t))
            .enumerate()
            .for_each(|(i, ((rs, vs), es))| propagate_one(i, rs, vs, es));
    }
    #[cfg(not(feature = "python"))]
    {
        for i in 0..n {
            let r_slice = &mut r_out[i * t * 3..(i + 1) * t * 3];
            let v_slice = &mut v_out[i * t * 3..(i + 1) * t * 3];
            let e_slice = &mut err_out[i * t..(i + 1) * t];
            propagate_one(i, r_slice, v_slice, e_slice);
        }
    }

    (r_out, v_out, err_out)
}

/// Zero-GC single-epoch propagator for browser wasm32: writes normalized Three.js coords
/// (Earth radius = 1.0, Y-up) into a flat `f32` buffer (1e6 sentinel on error/masked).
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
    let n = mean_motion_rev_day.len();
    let mut out = vec![1e6_f32; n * 3];
    let cos_g = gmst.cos();
    let sin_g = gmst.sin();
    let inv_re = 1.0 / WGS72_EARTH_RADIUS_KM;

    for i in 0..n {
        let Some(consts) = build_wgs72_constants(
            epoch_jd[i],
            epoch_fr[i],
            mean_motion_rev_day[i],
            eccentricity[i],
            inclination_deg[i],
            raan_deg[i],
            argp_deg[i],
            mean_anomaly_deg[i],
            bstar[i],
        ) else {
            continue;
        };
        let tsince = ((jd - epoch_jd[i]) + (fr - epoch_fr[i])) * 1440.0;
        let Ok(pred) = consts.propagate(sgp4::MinutesSinceEpoch(tsince)) else {
            continue;
        };
        let (x, y, z) = if is_eci {
            (pred.position[0], pred.position[1], pred.position[2])
        } else {
            (
                pred.position[0] * cos_g + pred.position[1] * sin_g,
                -pred.position[0] * sin_g + pred.position[1] * cos_g,
                pred.position[2],
            )
        };
        if x.is_finite() && y.is_finite() && z.is_finite() {
            out[i * 3] = (x * inv_re) as f32;
            out[i * 3 + 1] = (z * inv_re) as f32;
            out[i * 3 + 2] = (-y * inv_re) as f32;
        }
    }
    out
}
