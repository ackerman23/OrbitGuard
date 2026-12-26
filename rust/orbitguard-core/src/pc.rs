//! Cancellation-free 2D B-plane collision probability (Serra et al. 2016) & Alfano Pc_max.

use libm::erfc;

/// Exact 2D encounter-plane collision probability via Serra et al. (2016) 3-term non-negative
/// Laplace recurrence in principal-axis coordinates (x_m, y_m, sigma_x >= sigma_y > 0, hbr > 0).
/// Returns `-1.0` if z > 500 or exponent underflows so the caller can fall back to quadrature.
pub fn compute_pc_2d_serra_principal(
    x_m: f64,
    y_m: f64,
    sigma_x: f64,
    sigma_y: f64,
    hbr: f64,
) -> f64 {
    if hbr <= 0.0 || sigma_x <= 0.0 || sigma_y <= 0.0 {
        return 0.0;
    }
    let (a_m, b_m, sig_max, sig_min) = if sigma_x >= sigma_y {
        (x_m, y_m, sigma_x, sigma_y)
    } else {
        (y_m, x_m, sigma_y, sigma_x)
    };

    let p = 0.5 / (sig_min * sig_min);
    let z = p * hbr * hbr;
    let exponent_0 = -0.5 * ((a_m / sig_max).powi(2) + (b_m / sig_min).powi(2)) - z;
    if z > 500.0 || exponent_0 < -700.0 {
        return -1.0;
    }

    let ux = 1.0 - (sig_min * sig_min) / (sig_max * sig_max);
    let wx = (a_m * a_m) / (4.0 * p * sig_max.powi(4));
    let wy = (b_m * b_m) / (4.0 * p * sig_min.powi(4));
    let scale = (sig_min / sig_max) * exponent_0.exp();

    let mut c_m2 = 0.0_f64;
    let mut c_m1 = 0.0_f64;
    let mut c_k = 1.0_f64;
    let mut c_cum = 1.0_f64;
    let mut z_pow_over_fact = z;
    let mut series_sum = c_cum * z_pow_over_fact;

    for k in 0..2000_usize {
        let kf = k as f64;
        let c_next = ((2.0 * kf * ux + 0.5 * ux + wx + wy) * c_k
            - ux * ((kf - 1.0) * ux + 0.5 * ux + 2.0 * wy) * c_m1
            + (ux * ux * wy) * c_m2)
            / (kf + 1.0);
        c_cum += c_next;
        z_pow_over_fact *= z / (kf + 2.0);
        let term = c_cum * z_pow_over_fact;
        if !term.is_finite() {
            return -1.0;
        }
        series_sum += term;
        if k >= 4 && term.abs() <= 1e-14 * series_sum.abs().max(1e-300) {
            break;
        }
        c_m2 = c_m1;
        c_m1 = c_k;
        c_k = c_next;
    }

    (scale * series_sum).clamp(0.0, 1.0)
}

/// Unbounded closed-form Alfano (2005) maximum collision probability Pc_max.
pub fn compute_alfano_pc_max(miss_km: f64, hbr_km: f64) -> f64 {
    if hbr_km <= 0.0 {
        return 0.0;
    }
    if miss_km <= hbr_km {
        return 1.0;
    }
    let ratio = (miss_km + hbr_km) / (miss_km - hbr_km);
    let sigma_star = ((2.0 * miss_km * hbr_km) / ratio.ln()).sqrt();
    let inv_sqrt2_s = 1.0 / (std::f64::consts::SQRT_2 * sigma_star);
    let pc = 0.5
        * (erfc((miss_km - hbr_km) * inv_sqrt2_s) - erfc((miss_km + hbr_km) * inv_sqrt2_s));
    pc.clamp(0.0, 1.0)
}
