//! Exact 3D spatial-hash broad-phase & multi-epoch chunk screening (zero GIL, Rayon-parallel).

use std::collections::HashSet;

#[cfg(feature = "python")]
use rayon::prelude::*;

const HASH_BIAS: i64 = 1 << 20;
const HASH_STRIDE_Y: i64 = 1 << 21;
const HASH_STRIDE_X: i64 = 1 << 42;

const FORWARD_DELTAS: [i64; 13] = [
    1,
    HASH_STRIDE_Y - 1,
    HASH_STRIDE_Y,
    HASH_STRIDE_Y + 1,
    HASH_STRIDE_X - HASH_STRIDE_Y - 1,
    HASH_STRIDE_X - HASH_STRIDE_Y,
    HASH_STRIDE_X - HASH_STRIDE_Y + 1,
    HASH_STRIDE_X - 1,
    HASH_STRIDE_X,
    HASH_STRIDE_X + 1,
    HASH_STRIDE_X + HASH_STRIDE_Y - 1,
    HASH_STRIDE_X + HASH_STRIDE_Y,
    HASH_STRIDE_X + HASH_STRIDE_Y + 1,
];

/// Exact 3D spatial-hash broad-phase returning unordered (lo, hi) pairs with ||r_i - r_j|| <= r.
pub fn spatial_hash_pairs(positions_flat: &[f64], valid_indices: &[usize], r_coarse: f64) -> Vec<(usize, usize)> {
    let m = valid_indices.len();
    if m < 2 {
        return Vec::new();
    }
    let r2 = r_coarse * r_coarse;
    let inv_cell = 1.0 / r_coarse.max(1e-6);

    let mut keyed: Vec<(i64, usize)> = Vec::with_capacity(m);
    for &idx in valid_indices {
        let base = idx * 3;
        let cx = (positions_flat[base] * inv_cell).floor() as i64;
        let cy = (positions_flat[base + 1] * inv_cell).floor() as i64;
        let cz = (positions_flat[base + 2] * inv_cell).floor() as i64;
        let key = (cx + HASH_BIAS) * HASH_STRIDE_X
            + (cy + HASH_BIAS) * HASH_STRIDE_Y
            + (cz + HASH_BIAS);
        keyed.push((key, idx));
    }
    keyed.sort_unstable_by_key(|&(k, _)| k);

    // Build cell spans (key, start, end)
    let mut cells: Vec<(i64, usize, usize)> = Vec::with_capacity(m);
    let mut i = 0;
    while i < m {
        let k = keyed[i].0;
        let start = i;
        i += 1;
        while i < m && keyed[i].0 == k {
            i += 1;
        }
        cells.push((k, start, i));
    }

    let mut out: Vec<(usize, usize)> = Vec::new();
    let n_cells = cells.len();

    for c_idx in 0..n_cells {
        let (ckey, s1, e1) = cells[c_idx];
        // Intra-cell pairs
        for p in s1..e1 {
            let ia = keyed[p].1;
            let ba = ia * 3;
            let ax = positions_flat[ba];
            let ay = positions_flat[ba + 1];
            let az = positions_flat[ba + 2];
            for q in (p + 1)..e1 {
                let ib = keyed[q].1;
                let bb = ib * 3;
                let dx = positions_flat[bb] - ax;
                let dy = positions_flat[bb + 1] - ay;
                let dz = positions_flat[bb + 2] - az;
                if dx * dx + dy * dy + dz * dz <= r2 {
                    out.push(if ia < ib { (ia, ib) } else { (ib, ia) });
                }
            }
        }
        // Forward 13 neighbor cells
        for &delta in &FORWARD_DELTAS {
            let target = ckey + delta;
            if let Ok(dst_c) = cells.binary_search_by_key(&target, |&(k, _, _)| k) {
                let (_, s2, e2) = cells[dst_c];
                for p in s1..e1 {
                    let ia = keyed[p].1;
                    let ba = ia * 3;
                    let ax = positions_flat[ba];
                    let ay = positions_flat[ba + 1];
                    let az = positions_flat[ba + 2];
                    for q in s2..e2 {
                        let ib = keyed[q].1;
                        let bb = ib * 3;
                        let dx = positions_flat[bb] - ax;
                        let dy = positions_flat[bb + 1] - ay;
                        let dz = positions_flat[bb + 2] - az;
                        if dx * dx + dy * dy + dz * dz <= r2 {
                            out.push(if ia < ib { (ia, ib) } else { (ib, ia) });
                        }
                    }
                }
            }
        }
    }
    out
}

/// Screen a full `(N, T, 3)` chunk across all epochs in parallel (spatial-hash + Hoots + range-rate).
/// Returns `(surviving_intervals, pairs_first_epoch, pairs_last_epoch)` where each interval is
/// `(idx_a, idx_b, epoch_k)` that already passed the endpoint range-rate sign-change filter.
#[allow(clippy::too_many_arguments)]
pub fn screen_chunk_broadphase(
    r_flat: &[f64],
    v_flat: &[f64],
    errors_flat: &[i32],
    offsets_s: &[f64],
    n_obj: usize,
    n_times: usize,
    r_coarse: f64,
    hoots_rp: Option<&[f64]>,
    hoots_ra: Option<&[f64]>,
    hoots_margin: f64,
) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let query_epoch = |k: usize| -> Vec<(usize, usize)> {
        let mut pos_k = vec![0.0_f64; n_obj * 3];
        let mut valid_idx = Vec::with_capacity(n_obj);
        for obj in 0..n_obj {
            if errors_flat[obj * n_times + k] == 0 {
                let src = (obj * n_times + k) * 3;
                let dst = obj * 3;
                pos_k[dst] = r_flat[src];
                pos_k[dst + 1] = r_flat[src + 1];
                pos_k[dst + 2] = r_flat[src + 2];
                valid_idx.push(obj);
            }
        }
        let mut pairs = spatial_hash_pairs(&pos_k, &valid_idx, r_coarse);
        if let (Some(rp), Some(ra)) = (hoots_rp, hoots_ra) {
            pairs.retain(|&(a, b)| rp[a].max(rp[b]) - ra[a].min(ra[b]) <= hoots_margin);
        }
        pairs
    };

    #[cfg(feature = "python")]
    let per_epoch_pairs: Vec<Vec<(usize, usize)>> =
        (0..n_times).into_par_iter().map(query_epoch).collect();
    #[cfg(not(feature = "python"))]
    let per_epoch_pairs: Vec<Vec<(usize, usize)>> = (0..n_times).map(query_epoch).collect();

    let pairs_first = per_epoch_pairs.first().cloned().unwrap_or_default();
    let pairs_last = per_epoch_pairs.last().cloned().unwrap_or_default();

    let mut flagged: HashSet<(usize, usize, usize)> = HashSet::new();
    for (k, pairs_k) in per_epoch_pairs.iter().enumerate() {
        for &(a, b) in pairs_k {
            if k > 0
                && errors_flat[a * n_times + (k - 1)] == 0
                && errors_flat[b * n_times + (k - 1)] == 0
            {
                flagged.insert((a, b, k - 1));
            }
            if k + 1 < n_times
                && errors_flat[a * n_times + (k + 1)] == 0
                && errors_flat[b * n_times + (k + 1)] == 0
            {
                flagged.insert((a, b, k));
            }
        }
    }

    // Filter flagged intervals by endpoint range-rate f(t) = r_rel . v_rel
    let mut surviving: Vec<(usize, usize, usize)> = Vec::with_capacity(flagged.len());
    for (a, b, k) in flagged {
        let dt = offsets_s[k + 1] - offsets_s[k];
        if dt <= 300.0 {
            let off_al = (a * n_times + k) * 3;
            let off_bl = (b * n_times + k) * 3;
            let f_l = (r_flat[off_bl] - r_flat[off_al]) * (v_flat[off_bl] - v_flat[off_al])
                + (r_flat[off_bl + 1] - r_flat[off_al + 1])
                    * (v_flat[off_bl + 1] - v_flat[off_al + 1])
                + (r_flat[off_bl + 2] - r_flat[off_al + 2])
                    * (v_flat[off_bl + 2] - v_flat[off_al + 2]);

            let off_ar = (a * n_times + k + 1) * 3;
            let off_br = (b * n_times + k + 1) * 3;
            let f_r = (r_flat[off_br] - r_flat[off_ar]) * (v_flat[off_br] - v_flat[off_ar])
                + (r_flat[off_br + 1] - r_flat[off_ar + 1])
                    * (v_flat[off_br + 1] - v_flat[off_ar + 1])
                + (r_flat[off_br + 2] - r_flat[off_ar + 2])
                    * (v_flat[off_br + 2] - v_flat[off_ar + 2]);

            if (f_l < -1e-8 && f_r < -1e-8)
                || (f_l > 1e-8 && f_r > 1e-8)
                || (f_l > 1e-8 && f_r < -1e-8)
            {
                continue;
            }
        }
        surviving.push((a, b, k));
    }
    surviving.sort_unstable();
    (surviving, pairs_first, pairs_last)
}
