# Calculations & Mathematical Reference

This is the math behind ORBITGUARD (Current Architecture): every physical constant, screening bound, root-finder, ephemeris interpolator, collision-probability integral, and 3D globe geometry formula I implemented, along with the papers and standards each formula comes from.

**Unit conventions used throughout:**
- Length / position: kilometres ($\text{km}$)
- Velocity / speed: kilometres per second ($\text{km/s}$)
- Time / step size: seconds ($\text{s}$), unless explicitly noted as days or minutes
- Angles: radians ($\text{rad}$) in equations; degrees ($\text{deg}$) only where CCSDS OMM fields specify them

---

## 1. Reference Frame (TEME) & Geometric Invariance

`python-sgp4` outputs Cartesian position $\mathbf{r}(t) \in \mathbb{R}^3$ ($\text{km}$) and velocity $\mathbf{v}(t) \in \mathbb{R}^3$ ($\text{km/s}$) in the **True Equator Mean Equinox (TEME)** frame.

For two objects $A$ (primary) and $B$ (secondary) evaluated at a **common epoch** $t$:

$$\mathbf{r}_{\text{rel}}(t) = \mathbf{r}_B(t) - \mathbf{r}_A(t), \qquad \mathbf{v}_{\text{rel}}(t) = \mathbf{v}_B(t) - \mathbf{v}_A(t)$$

$$d(t) = \|\mathbf{r}_{\text{rel}}(t)\|_2, \qquad v_{\text{rel}}(t) = \|\mathbf{v}_{\text{rel}}(t)\|_2$$

### Why I kept SGP4 screening in TEME without converting to GCRS
1. **Euclidean invariance:** At any fixed instant $t$, TEME is an orthogonal Cartesian frame. Rotating both vectors into GCRS/J2000 applies the same proper rotation matrix $Q(t) \in SO(3)$ to both objects, which leaves norms and dot products unchanged:

   $$\|Q(t)\mathbf{r}_B(t) - Q(t)\mathbf{r}_A(t)\|_2 = \|\mathbf{r}_B(t) - \mathbf{r}_A(t)\|_2$$

2. **Negligible frame rotation rate:** TEME precesses slowly with Earth's equator ($\approx 50.29\text{ arcsec/yr}$). Moving velocity into a strictly inertial frame adds a transport term $\boldsymbol{\omega}_{\text{TEME}} \times \mathbf{r}_{\text{rel}}$:

   $$\omega_{\text{TEME}} \approx \frac{50.29 \times \pi / (180 \times 3600)}{365.25 \times 86400} \approx 7.73 \times 10^{-12}\text{ rad/s}$$

   At a $10\text{ km}$ separation, $\|\boldsymbol{\omega}_{\text{TEME}} \times \mathbf{r}_{\text{rel}}\| \le 7.7 \times 10^{-11}\text{ km/s}$, which is eleven orders of magnitude below LEO orbital speeds ($\sim 7.6\text{ km/s}$).

> **Rule:** Never subtract TEME vectors evaluated at different epochs ($t_1 \neq t_2$), and never mix TEME states with `EME2000`/`J2000` OEM ephemerides without rotating them into a common frame first (see Section 8).

*Reference:* Vallado et al. (2006), [AIAA 2006-6753](https://celestrak.org/publications/AIAA/2006-6753/).

---

## 2. SGP4 Constants, Time Precision & Error Budget

### 2.1 Gravity Model: WGS-72 vs. WGS-84
NORAD General Perturbations (GP / OMM) element sets are fitted using **WGS-72** constants. I locked `WGS72` explicitly in `SGP4Propagator` because mixing WGS-84 constants with WGS-72 GP elements introduces hundreds of metres of secular $J_2$ drift over multi-day windows and breaks Vallado's $10^{-6}\text{ km}$ ($1\text{ mm}$) verification check.

| Parameter | WGS-72 (**Locked in ORBITGUARD**) | WGS-84 (Do not mix with NORAD GP) |
|---|---:|---:|
| Gravitational parameter $\mu$ | $398600.8\text{ km}^3/\text{s}^2$ | $398600.5\text{ km}^3/\text{s}^2$ |
| Earth equatorial radius $R_E$ | $6378.135\text{ km}$ | $6378.137\text{ km}$ |
| Zonal harmonic $J_2$ | $1.082616 \times 10^{-3}$ | $1.08262998905 \times 10^{-3}$ |

### 2.2 Split Julian Date `(jd, fr)` Precision Floor
`python-sgp4` takes split Julian Dates `(jd, fr)`. Around 2026, $\text{JD} \approx 2.46 \times 10^6$ consumes ~21 bits of an IEEE 754 `float64` 53-bit significand, leaving an internal time resolution floor of **$\approx 20.1\text{ }\mu\text{s}$**.
- At $v_{\text{rel}} = 15\text{ km/s}$, a $20.1\text{ }\mu\text{s}$ time step shifts relative position by $\approx 0.30\text{ m}$ along the velocity vector.
- At TCA, $\mathbf{r}_{\text{rel}} \perp \mathbf{v}_{\text{rel}}$, so miss-distance error is second-order in $\delta t$:

  $$d(t^* + \delta t) = \sqrt{d_{\min}^2 + v_{\text{rel}}^2 (\delta t)^2} \approx d_{\min} + \frac{v_{\text{rel}}^2 (\delta t)^2}{2\,d_{\min}}$$

  With `xtol = 1e-4` s ($0.1\text{ ms}$, safely $5\times$ above the $20.1\text{ }\mu\text{s}$ floor so `brentq` never chatters), a $1.0\text{ km}$ miss at $15\text{ km/s}$ has $\Delta d_{\min} \approx 1.1\text{ mm}$.

### 2.3 SGP4 Error Codes (`e != 0`)
`SatrecArray.sgp4(jd, fr)` returns an integer error code per satellite-epoch (`0` = OK, `1`–`5` = invalid/sub-orbital elements, `6` = decayed). Whenever `e != 0`, `propagator.py` masks out the state so `NaN` values never reach the spatial-hash broad-phase or `brentq`.

*References:* Vallado et al. (2006), [AIAA 2006-6753](https://celestrak.org/publications/AIAA/2006-6753/); [`python-sgp4` docs](https://pypi.org/project/sgp4/).

---

## 3. Stage 0 — Full Hoots (1984) 3-Filter Pre-Screening

Before building any spatial index, I filter out pairs that cannot possibly get within the screening threshold using the full three-stage Hoots, Crawford & Roehrich (1984) cascade:

1. **Filter 1 (Perigee-Apogee Shell):** From each OMM record's `MEAN_MOTION` $n_{\text{rev}}$ ($\text{rev/day}$) and `ECCENTRICITY` $e$:

   $$n = n_{\text{rev}} \cdot \frac{2\pi}{86400}\quad [\text{rad/s}], \qquad a = \left(\frac{\mu_{\text{WGS72}}}{n^2}\right)^{1/3}\quad [\text{km}], \qquad r_p = a(1 - e), \quad r_a = a(1 + e)$$

   A pair $(A, B)$ is pruned if $\max(r_{p,A}, r_{p,B}) - \min(r_{a,A}, r_{a,B}) > D_{\text{thresh}} + \Delta r_{\text{regime}}$, where $\Delta r_{\text{regime}}$ adapts to the orbital regime (`LEO`: 50 km, `MEO`: 120 km, `GEO`: 150 km, `HEO`: 250 km). In `screening.py`, `count_hoots_surviving_pairs` counts surviving pairs in $O(N \log N)$ without allocating an $O(N^2)$ mask, and in 1-vs-all / M-vs-all mode (`primary_indices`), non-overlapping objects are pruned *before* SGP4 propagation (`propagate_subset_grid`).

2. **Filter 2 (Geometric Line-of-Nodes Distance, `hoots_geometric_distance_km`):** For non-coplanar orbits with plane normals $\hat{\mathbf{h}}_A, \hat{\mathbf{h}}_B$ and mutual line of nodes $\hat{\mathbf{K}} = (\hat{\mathbf{h}}_A \times \hat{\mathbf{h}}_B)/\sin I_R$, any close approach must occur near $\pm\hat{\mathbf{K}}$. To keep 0% false negatives over 7-day spans, I bound secular $J_2$ nodal and apsidal precession ($\dot{\Omega}, \dot{\omega}$) across the window and check the worst-case radial gap across the J2-swept true-anomaly intervals.

3. **Filter 3 (Node-Passage Time Filter, `hoots_time_filter_overlap`):** Computes the angular crossing half-width $\Delta u_k = \arcsin\left(\frac{D_{\text{eff}}}{r_{\min,k}\sin I_{R,\text{eff}}}\right)$ (padded for J2/drag drift), converts node crossings to time windows via Kepler's equation, and prunes pairs whose crossing windows never overlap in $[t_{\text{start}}, t_{\text{end}}]$.

*Reference:* Hoots, F. R., Crawford, L. L., & Roehrich, R. L. (1984), *"An Analytic Method to Determine Future Close Approaches Between Satellites,"* Celestial Mechanics 33(2), 143–158 ([DOI: 10.1007/BF01234152](https://doi.org/10.1007/BF01234152)).

---

## 4. Stage 1 — Non-Skipping Coarse Radius $R_{\text{coarse}}$

Two circular LEO satellites at $500\text{ km}$ move at $v = \sqrt{\mu_{\text{WGS72}}/r} \approx 7.61\text{ km/s}$. Head-on, $v_{\text{rel}} \approx 15.2\text{ km/s}$, so they cross a $5\text{ km}$ sphere ($10\text{ km}$ chord) in **$0.66\text{ s}$** while moving **$912\text{ km}$** in a $60\text{ s}$ step. Naive fixed-step checks miss over 98% of fast passes.

### Curvature Sagitta Bound
Any true TCA $t^* \in [t_k, t_{k+1}]$ is within $\Delta t / 2$ of at least one grid endpoint. Near close approach, differential gravity is bounded by the tidal gradient $a_{\text{rel}} \approx (2\mu / r^3)\,d$. For LEO ($r = 6878\text{ km}$, $d = 450\text{ km}$), $a_{\text{rel}} \approx 1.10 \times 10^{-3}\text{ km/s}^2$, giving a maximum straight-line deviation (sagitta) of:

$$\delta_{\text{sag}} = \frac{1}{8}\,a_{\text{rel}}\,\Delta t^2 \approx 0.12\text{ km}\;(\Delta t = 30\text{ s}), \qquad 0.50\text{ km}\;(\Delta t = 60\text{ s})$$

### Spatial-Hash Broad-Phase & Anisotropic Screening Volumes
Instead of rebuilding a `cKDTree` at every epoch, `screening.py` uses an exact 3D integer spatial hash (`_spatial_hash_pairs`, cell size $h = R_{\text{coarse}}$, probing the 13 forward half-space neighbor cells) for all-vs-all screening, and a chunk-wide vectorized NumPy distance pass for 1-vs-all / M-vs-all (`primary_indices`, $M \le 64$).

For screening volumes (`evaluate_screening_volume`), `ScreeningConfig` supports:
- **Spherical** (default): $\|\mathbf{r}_{\text{rel}}\|_2 \le D_{\text{thresh}}$
- **Anisotropic RIC keep-out box** (`ric_box_km = (R, I, C)`): $|\Delta R| \le R \land |\Delta I| \le I \land |\Delta C| \le C$
- **Ellipsoidal RIC volume** (`ric_ellipsoid_km = (a, b, c)`): $(\Delta R/a)^2 + (\Delta I/b)^2 + (\Delta C/c)^2 \le 1$
- **Mahalanobis $k\sigma$ volume** (`mahalanobis_sigma`): $\sqrt{\mathbf{r}_{\text{rel}}^\top P^{-1} \mathbf{r}_{\text{rel}}} \le k$

The coarse query radius automatically expands to enclose whichever volume is active:

$$R_{\text{coarse}} = D_{\text{eff}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$$

With $D_{\text{thresh}} = 5\text{ km}$ and $\delta_{\text{curv}} = 15\text{ km}$ ($30\times$ larger than the $0.50\text{ km}$ sagitta):

| Regime | $v_{\text{rel,max}}$ ($\text{km/s}$) | $R_{\text{coarse}}$ at $\Delta t = 30\text{ s}$ | $R_{\text{coarse}}$ at $\Delta t = 60\text{ s}$ |
|---|---:|---:|---:|
| **LEO** (default) | $16.0$ | **$260\text{ km}$** | **$500\text{ km}$** |
| **Eccentric / GTO** | $22.0$ | **$350\text{ km}$** | **$680\text{ km}$** |

---

## 5. Stage 2 — Range-Rate Root-Finding (`brentq`) & Deduplication

Differentiating squared separation $D(t) = \mathbf{r}_{\text{rel}}(t) \cdot \mathbf{r}_{\text{rel}}(t)$ gives:

$$\frac{dD}{dt} = 2\,\mathbf{r}_{\text{rel}}(t) \cdot \mathbf{v}_{\text{rel}}(t)$$

Defining the range-rate numerator $f(t) = \mathbf{r}_{\text{rel}}(t) \cdot \mathbf{v}_{\text{rel}}(t)$, a local minimum on $(t_k, t_{k+1})$ occurs where $f(t^*) = 0$ with $f(t_k) < 0$ (closing) and $f(t_{k+1}) > 0$ (opening).

**Why I solve $f(t) = 0$ instead of minimizing $d(t)$:**
1. $d(t) = \sqrt{D(t)}$ has a non-differentiable cusp at $d = 0$, while $f(t)$ passes smoothly through zero.
2. Near a smooth minimum, $d(t)$ flattens out (limiting scalar minimization to $\sim\sqrt{\epsilon_{\text{mach}}}$), whereas $f'(t^*) \approx v_{\text{rel}}^2 > 0$ lets `scipy.optimize.brentq` converge to `xtol = 1e-4` s in ~6–10 live `propagate_pair` calls.
3. If an interval has no sign change, I fall back to bounded `minimize_scalar` on $D(t)$. Window boundaries ($t_0$, $t_{T-1}$) are checked explicitly, and duplicate hits on adjacent coarse intervals within $10^{-2}\text{ s}$ are merged without collapsing separate orbits.

---

## 6. Primary-Frame RIC Decomposition

At TCA, I project $\mathbf{r}_{\text{rel}} = \mathbf{r}_B - \mathbf{r}_A$ into Object 1's local orbital **RIC** (Radial, In-track, Cross-track; also called RTN or RSW) frame:

$$\hat{\mathbf{R}} = \frac{\mathbf{r}_A}{\|\mathbf{r}_A\|_2}, \qquad \hat{\mathbf{C}} = \frac{\mathbf{r}_A \times \mathbf{v}_A}{\|\mathbf{r}_A \times \mathbf{v}_A\|_2}, \qquad \hat{\mathbf{I}} = \hat{\mathbf{C}} \times \hat{\mathbf{R}}$$

$$Q_{\text{TEME}\to\text{RIC}} = \begin{bmatrix} \hat{\mathbf{R}}^\top \\ \hat{\mathbf{I}}^\top \\ \hat{\mathbf{C}}^\top \end{bmatrix}, \qquad \mathbf{r}_{\text{rel,RIC}} = Q_{\text{TEME}\to\text{RIC}}\,\mathbf{r}_{\text{rel,TEME}}$$

Because $Q$ is orthogonal, $\|\mathbf{r}_{\text{rel,RIC}}\|_2 = \|\mathbf{r}_{\text{rel,TEME}}\|_2$. In LEO SGP4 propagation, drag uncertainty grows primarily along-track, so an in-track miss is far more sensitive to element age than a purely radial miss of the same magnitude.

*Reference:* CCSDS 508.0-B-1 (2013), [Conjunction Data Message Blue Book](https://public.ccsds.org/Pubs/508x0b1e2c2.pdf).

---

## 7. GP Freshness Tiers, Drift Bands & Maneuver-Jump Detection (`v1.5`)

Public GP elements have no covariance and drift roughly **1–3 km/day** in-track in benign LEO (Kelso, 2007). In `models.py` and `catalog.py`:

1. **Freshness tiers** based on $|\Delta t_{\text{age}}| = |\text{TCA} - \text{EPOCH}|$:
   - `FRESH`: $< 0.5\text{ d}$ ($< 12\text{ h}$)
   - `MODERATE`: $0.5\text{–}3.0\text{ d}$
   - `AGING`: $3.0\text{–}7.0\text{ d}$
   - `STALE`: $> 7.0\text{ d}$ (`STALE_WARNING = true`)
2. **Empirical in-track drift band** per object and combined pair (root-sum-square):

   $$\Delta I_{\text{low},k} = 1.0\,|\Delta t_{\text{age},k}|,\qquad \Delta I_{\text{high},k} = 3.0\,|\Delta t_{\text{age},k}|\quad [\text{km}]$$

   $$\Delta I_{\text{pair}} = \left[\sqrt{\Delta I_{\text{low},1}^2 + \Delta I_{\text{low},2}^2},\; \sqrt{\Delta I_{\text{high},1}^2 + \Delta I_{\text{high},2}^2}\right]$$

3. **Snapshot-to-snapshot maneuver-jump detector (`--previous-snapshot`):** Compares semi-major axis $a$ and mean motion $n_{\text{rev}}$ between two catalog snapshots for the same NORAD ID and flags a potential burn when $|\Delta a| \ge 0.5\text{ km}$ or $|\Delta n_{\text{rev}}| \ge 0.001\text{ rev/day}$ (configurable via CLI).

*Reference:* Kelso, T. S. (2007), *"Validation of SGP4 and IS-GPS-200D Against GPS Precision Ephemerides,"* [AAS 07-127](https://celestrak.org/publications/AAS/07-127/).

---

## 8. CCSDS OEM/OCM Ephemeris Interpolation & Frame Alignment (`v1.5`)

To screen operator Special Perturbations ephemerides (`EphemerisPropagator` and `CompositePropagator` in `propagator.py`, plus `web/src/lib/oemParser.ts` in the browser):

- **State interpolation:** High-order Newton divided-difference Hermite interpolation (using both tabulated position $\mathbf{r}_k$ and velocity $\mathbf{v}_k$ across the stencil) or barycentric Lagrange interpolation (`Berrut & Trefethen, 2004`) with analytical derivatives—avoiding ill-conditioned monomial Vandermonde solves. For any timestamp outside $[t_{\text{start}}, t_{\text{stop}}]$, the propagator returns error code `101` and `NaN` rather than extrapolating.
- **Frame alignment & time scales (`src/orbitguard/frames.py`):** Powered by `pyerfa` (official IAU SOFA/ERFA C library) with an offline-safe IERS Bulletin A/B EOP table (`EOPTable`, supporting `finals2000A.all` and CSV snapshots). Supports `UTC`, `TAI`, `TT`, `TDB`, `GPS`, and `UT1` time scales (with full leap-second table), `GCRF`, `EME2000`/`J2000`, `MOD`, `TOD`, `TEME`, `ITRF`/`ECEF`, and local orbital frames (`RTN`/`RSW`/`RIC`/`UVW`, `NTW`, `TNW`, `VNC`). Celestial-to-terrestrial transforms use the full IAU-2006/2000A CIO chain (`xy06`, `s06`, `c2ixys`, `era00`, `pom00`), `GCRF -> TEME` removes `GMST82` from TIRS, and rotating-frame `ITRF` velocities include the exact $\boldsymbol{\omega}_E \times \mathbf{r}$ Coriolis term with optional IERS LOD correction.

*References:* CCSDS 502.0-B-3 (2023), [Orbit Data Messages Blue Book](https://public.ccsds.org/Pubs/502x0b3e2tc11.pdf); Vallado (2013), *Fundamentals of Astrodynamics and Applications*, 4th ed., Ch. 3.

---

## 9. 2D Short-Term Encounter B-Plane & Collision Probability $P_c$ (`v2.0`)

Implemented in the strictly isolated module `src/orbitguard/risk.py` (zero `sgp4`, HTTP, or UI imports) and interactively in `web/src/scene/RicEncounterView.tsx`.

### 9.1 B-Plane Projection
Under the standard short-term high-speed encounter assumptions (rectilinear relative motion during the brief passage, constant combined covariance $C = C_1 + C_2$), the 3D collision integral reduces to a 2D integral in the **encounter B-plane** perpendicular to $\mathbf{v}_{\text{rel}}$:

$$\hat{\mathbf{k}} = \frac{\mathbf{v}_{\text{rel}}}{\|\mathbf{v}_{\text{rel}}\|_2}, \qquad \hat{\mathbf{e}}_1 = \frac{\mathbf{r}_{\text{rel}} - (\mathbf{r}_{\text{rel}}\cdot\hat{\mathbf{k}})\hat{\mathbf{k}}}{\|\mathbf{r}_{\text{rel}} - (\mathbf{r}_{\text{rel}}\cdot\hat{\mathbf{k}})\hat{\mathbf{k}}\|_2}, \qquad \hat{\mathbf{e}}_2 = \hat{\mathbf{k}} \times \hat{\mathbf{e}}_1$$

With projection matrix $P = [\hat{\mathbf{e}}_1,\;\hat{\mathbf{e}}_2]^\top \in \mathbb{R}^{2\times 3}$:

$$\mathbf{b} = P\,\mathbf{r}_{\text{rel}} \in \mathbb{R}^2, \qquad C_B = P\,(C_1 + C_2)\,P^\top \in \mathbb{R}^{2\times 2}$$

### 9.2 Cancellation-Free 2D Foster / Alfano Integral
Diagonalizing $C_B = U\,\text{diag}(\sigma_a^2, \sigma_b^2)\,U^\top$ with $\sigma_a \ge \sigma_b$ rotates the miss vector into principal axes $(a_m, b_m) = U^\top \mathbf{b}$. Integrating the 2D Gaussian over the circular Hard-Body Radius (HBR) disk $a^2 + b^2 \le R_{\text{HBR}}^2$ reduces analytically along the **wider** principal axis $a$ via `erfc` and numerically along the narrower axis $b$:

$$P_c = \frac{1}{\sqrt{2\pi}\,\sigma_b} \int_{-R_{\text{HBR}}}^{R_{\text{HBR}}} \exp\!\left(-\frac{(b - b_m)^2}{2\sigma_b^2}\right) \cdot P\!\left(|A| \le \sqrt{R_{\text{HBR}}^2 - b^2}\right) db$$

where $A \sim \mathcal{N}(a_m, \sigma_a^2)$ is evaluated via tail-safe `erfc` differences before passing the smooth 1D integrand to `scipy.integrate.quad` in Python (`risk.py`) or split 32-point Gauss-Legendre quadrature in the browser (`web/src/lib/bplanePc.ts`).

### 9.3 Full 2D $P_c$ Method Suite, Covariance Frame Rotation & Casali Cross-Correlation
`src/orbitguard/risk.py` now supports all five standard 2D encounter-plane methods behind `compute_pc_2d(..., method=...)`:
- **`foster`** (default): analytical `erfc` along the wider axis + `scipy.integrate.quad` along the narrower axis.
- **`elrod`** (Elrod 2019): closed-form radial Gaussian integral along each ray $\theta \in [0, 2\pi]$ + smooth 1D azimuthal quadrature.
- **`hall`** (`Pc2D_Hall` / Patera): Green's-theorem contour integral around the whitened HBR ellipse, using the tail-safe exterior form when the origin lies outside the disk.
- **`serra`** (Serra et al. 2016): exact D-finite Laplace power series using the 3-term non-negative recurrence with shift $p = \frac{1}{2\sigma_{\min}^2}$ (zero quadrature, zero alternating-sign cancellation).
- **`chan`** (Chan 2008): equivalent-circle Rician series (exact for isotropic covariances and small $R_{\text{HBR}} / \sigma_{\min}$).

On all eight NASA CARA regimes (`cara_01`–`cara_08`, including 200:1 aspect ratio and $10^{-10}$ deep tail), `foster`, `elrod`, `hall`, and `serra` agree to better than $10^{-11}$ relative error.

For covariance preprocessing and uncertainty sensitivity:
- **Higham (1988) nearest-PSD repair (`ensure_psd_covariance`):** projects slight numerical asymmetry or tiny negative roundoff eigenvalues onto the Frobenius-norm nearest symmetric PSD matrix while rejecting genuinely indefinite covariances.
- **Frame rotation (`rotate_covariance_to_inertial`):** rotates 3×3 position covariances from `TEME`, `EME2000`/`J2000`/`GCRF`/`ICRF`, `RTN`/`RSW`/`RIC`/`UVW`, `TNW`/`VNC`, or `ITRF`/`ECEF` into the inertial target frame.
- **Casali (2018) cross-correlation (`combine_covariances_casali`):** combines correlated covariances via either scalar correlation $\rho \in (-1, 1)$ ($C_{\text{comb}} = C_1 + C_2 - \rho(C_1^{1/2} C_2^{1/2} + C_2^{1/2} C_1^{1/2})$) or CCSDS CDM Density Consider Parameter (DCP) sensitivity vectors ($C_{\text{comb}} = C_1 + C_2 - \sigma_{\text{dcp}}^2 (\mathbf{g}_1 \mathbf{g}_2^\top + \mathbf{g}_2 \mathbf{g}_1^\top)$).
- **Dilution curve (`compute_pc_dilution_curve`):** sweeps $P_c(k \cdot \sigma)$ across covariance scale factors $k$ and flags when an encounter is in the probability-dilution regime.

### 9.4 3D Boundary-Flux $P_c$/$N_c$ (`Pc3D_Hall` / Coppola), Importance-Sampled MC & Covariance Realism
When relative speed is low ($v_{\text{rel}} \le 100\text{ m/s}$), velocity uncertainty is non-negligible ($\sigma_v / v_{\text{rel}} > 5\%$), or the encounter spans a meaningful fraction of an orbit (GEO drift, co-orbital formation flight, HEO apogee), the 2D rectilinear B-plane assumption breaks down:
- **Automatic validity gate (`assess_rectilinear_validity`):** `compute_pc_2d` automatically checks these criteria and attaches `rectilinear_warning = "2D_RECTILINEAR_INVALID"` so OrbitGuard never silently returns an invalid 2D $P_c$.
- **3D boundary-flux $N_c$ & $P_{c,3D}$ (`compute_pc_3d_hall`):** Integrates Coppola (2012) / Hall (2019) inward probability flux across the HBR sphere over $[-T, +T]$ with full 6×6 position-velocity covariances and optional curvilinear Clohessy-Wiltshire STM dynamics:

  $$N_c = \int_{-T}^{T} \iint_{\|\hat{\mathbf{n}}\|=1} R_{\text{HBR}}^2 \, p_{\mathbf{r}}(R_{\text{HBR}}\hat{\mathbf{n}}; t)\, \mathbb{E}\!\left[\max(0, -\mathbf{v}\cdot\hat{\mathbf{n}}) \mid \mathbf{r} = R_{\text{HBR}}\hat{\mathbf{n}}\right] d\Omega\,dt, \qquad P_{c,3D} = 1 - e^{-N_c}$$

- **Importance-sampled 3D Monte Carlo (`compute_pc_monte_carlo`):** Shifts the 3D position proposal mean to the collision-sphere origin with exact target/proposal likelihood-ratio weights, resolving rare $10^{-10}$ deep-tail events (`cara_07`) with reproducible seeds and 95% confidence intervals.
- **Covariance realism suite (`assess_covariance_realism`, `calibrate_covariance_scale`):** Tests observed Mahalanobis $d_M^2 = \mathbf{e}^\top P^{-1} \mathbf{e}$ against $\chi^2_d$ using Kolmogorov-Smirnov (KS) and Cramér-von Mises (CvM) goodness-of-fit tests and computes the empirical scale calibration factor $k = \sqrt{\frac{1}{Nd}\sum d_{M,i}^2}$.

### 9.4.1 Impulsive CAM Optimization, Yamanaka-Ankersen STM & Gates Dispersion
Implemented in `src/orbitguard/maneuver.py` to upgrade circular CW trade curves into an operational "Should I Burn?" decision workflow:
- **Yamanaka-Ankersen (2002) Eccentric STM (`yamanaka_ankersen_stm`):** Maps impulsive RIC velocity changes $\Delta \mathbf{v}_b$ applied at true anomaly $\nu_b$ across any elliptical orbit ($0 \le e < 1$, smoothly reducing to exact CW as $e \to 0$) to post-burn position and velocity shifts $[\Delta \mathbf{r}, \Delta \mathbf{v}]^\top = \Phi_{\text{YA}}(\nu_b \to \nu_{\text{TCA}})[0, \Delta\mathbf{v}_b]^\top$.
- **Re-solved post-burn TCA & Gates (1963) dispersion (`evaluate_impulsive_burn`):** Re-solves the shifted closest-approach time $\Delta t_{\text{TCA}} = -(\mathbf{r}_{\text{rel},0} \cdot \mathbf{v}_{\text{rel}}') / \|\mathbf{v}_{\text{rel}}'\|^2$, updates $\mathbf{v}_{\text{rel}}'$, and adds Gates thruster execution covariance propagated through $\Phi_{rv}$:

  $$C_{\Delta v} = \left(\sigma_{\text{mag,f}}^2 + (\sigma_{\text{mag,p}}\|\Delta \mathbf{v}\|)^2\right)\hat{\mathbf{u}}\hat{\mathbf{u}}^\top + \left(\sigma_{\text{pnt,f}}^2 + (\sigma_{\text{pnt,p}}\|\Delta \mathbf{v}\|)^2\right)(I_3 - \hat{\mathbf{u}}\hat{\mathbf{u}}^\top), \qquad C_{\text{post}} = C_{\text{base}} + \sum_k \Phi_{rv,k} C_{\Delta v,k} \Phi_{rv,k}^\top$$

- **Minimum-$\Delta v$ SLSQP optimizer & secondary re-screen (`optimize_cam`, `rescreen_post_burn_catalog`):** Solves single-burn and multi-burn minimum-$\Delta v$ problems subject to $P_{c,\text{post}} \le P_{c,\text{req}}$ and thruster/keep-out constraints, sweeps the $(\Delta v, P_c)$ Pareto frontier, wraps the perturbed primary in `BurnPerturbedPropagator` to catch any newly created `< 5 km` secondary encounters across the remaining window, and signs the Go/No-Go ground-pass briefing with SHA-256.

*References:* Yamanaka, K., & Ankersen, F. (2002), *"New State Transition Matrix for Relative Motion on an Arbitrary Elliptical Orbit,"* JGCD 25(1), 60–66; Gates, C. R. (1963), *"A Simplified Model of Midcourse Maneuver Execution Errors,"* JPL TR 32-504.

### 9.4.2 High-Fidelity Numerical (SP) Propagator & Variational STM Covariance
Implemented in `src/orbitguard/numerical.py` behind OrbitGuard's `Propagator` protocol while keeping core `pip install orbitguard` 100% zero-JVM:
- **Special Perturbations Force Model (`NumericalPropagator`, `DOP853`):** Integrates $\ddot{\mathbf{r}} = \mathbf{a}_{\text{2B}} + \mathbf{a}_{J_2..J_4} + \mathbf{a}_{\text{drag}}(F_{10.7}, A_p) + \mathbf{a}_{\text{SRP}}(\nu_{\text{conical}}) + \mathbf{a}_{\odot} + \mathbf{a}_{\text{Moon}}$ using 8th-order Dormand-Prince (`rtol=1e-11`, `atol=1e-13`).
- **42-State Variational STM & SNC Process Noise (`propagate_state_and_covariance`):** Jointly integrates $\dot{\Phi}(t, t_0) = A(t)\,\Phi(t, t_0)$ with $[\mathbf{r}, \mathbf{v}]$ and propagates 6×6 covariance via $P(t) = \Phi P_0 \Phi^\top + Q_{\text{SNC}}(\Delta t, Q_{\text{acc}})$.
- **Optional Orekit 12.x JVM Bridge (`OrekitPropagator`):** Lazy-imported `orekit-jpype` propagator binding directly to `DormandPrince853Integrator`, `HolmesFeatherstoneAttractionModel` (EGM2008 spherical harmonics), `NRLMSISE00` + `DragForce`, conical `SolarRadiationPressure`, `ThirdBodyAttraction` (Sun/Moon), `SolidTides`, `EphemerisGenerator` caching, and `MatricesHarvester` 6×6 STM when `orekit-jpype` + a JVM + `orekit-data` are installed (core remains zero-JVM).

### 9.5 Alfano Maximum Collision Probability ($P_{c,\max}$)
When no covariance is available (such as public CelesTrak GP elements), **never fabricate a fake covariance**. Instead, ORBITGUARD computes the exact unbounded Alfano upper bound across all 2D positive-definite covariance ellipses (the 1D degenerate-ellipse limit along the miss vector):

$$\sigma^* = \sqrt{\frac{2\,d_{\min}\,R_{\text{HBR}}}{\ln\!\left(\frac{d_{\min} + R_{\text{HBR}}}{d_{\min} - R_{\text{HBR}}}\right)}}, \qquad P_{c,\max} = \frac{1}{2}\!\left[\operatorname{erfc}\!\left(\frac{d_{\min} - R_{\text{HBR}}}{\sqrt{2}\,\sigma^*}\right) - \operatorname{erfc}\!\left(\frac{d_{\min} + R_{\text{HBR}}}{\sqrt{2}\,\sigma^*}\right)\right]$$

which approaches $\sqrt{\frac{2}{\pi e}}\,\frac{R_{\text{HBR}}}{d_{\min}} \approx 0.4839\,\frac{R_{\text{HBR}}}{d_{\min}}$ for $R_{\text{HBR}} \ll d_{\min}$ (and supports fixed finite aspect ratios `aspect_ratio >= 1.0`, whose isotropic `AR = 1` thin-HBR limit is $\frac{R_{\text{HBR}}^2}{e\,d_{\min}^2}$).

*References:*
- Foster, J. L., & Estes, H. S. (1992), *"A Parametric Analysis of Orbital Debris Collision Probability and Maneuver Rate for Space Vehicles,"* NASA/JSC-25898.
- Alfano, S. (2005), *"Relating Position Uncertainty to Maximum Conjunction Probability,"* J. Astronautical Sciences 53(2), 193–205.
- Chan, F. K. (2008), *Spacecraft Collision Probability*, Aerospace Press.
- Serra, R., Arzelier, D., Joldes, M., Lasserre, J.-B., Rondepierre, A., & Salvy, B. (2016), *"Fast and Accurate Computation of Orbital Collision Probability for Short-Term Encounters,"* JGCD 39(5).
- Casali, S. J., Hall, D. T., Snow, D. E., Hejduk, M. D., Johnson, L. C., Skrehart, B. B., & Baars, L. G. (2018), *"Effect of Cross-Correlation of Orbital Error on Probability of Collision Determination,"* JGCD 41(6).
- Elrod, C. (2019), *"A Fast, Exact Method for Calculating Conjunction Probability,"* AAS 19-403.
- Higham, N. J. (1988), *"Computing a Nearest Symmetric Positive Semidefinite Matrix,"* Linear Algebra and its Applications 103, 103–118.
- NASA CARA Analysis Tools, [github.com/nasa/CARA_Analysis_Tools](https://github.com/nasa/CARA_Analysis_Tools) (Tier-4 validation regimes in `tests/validation/test_cara_pc.py`).

---

## 10. 3D Observatory Geometry (`v2.1`)

In the browser (`web/src/lib/orbitMath.ts` and `web/src/scene/OrbitalGlobe.tsx`):
- **Horizon visibility footprint:** A satellite at geodetic altitude $h$ sees Earth's surface out to a geometric 0°-elevation central half-angle:

  $$\lambda = \arccos\!\left(\frac{R_E}{R_E + h}\right), \qquad d_{\text{horizon}} = R_E\,\lambda$$

  The footprint cap is tessellated as a 12-ring geodesic spherical cap ($r = 1.0032$) so it hugs Earth's curvature cleanly from LEO ($h \approx 400\text{ km}$, $\lambda \approx 20^\circ$) to GEO ($h \approx 35{,}786\text{ km}$, $\lambda \approx 81.3^\circ$).
- **Solar terminator night lights:** The Black Marble texture shell (`r = 1.0012`) evaluates $\hat{\mathbf{n}}_{\text{world}} \cdot \hat{\mathbf{s}}_{\text{UTC}}$ per fragment and blends warm city-light emission smoothly across twilight using `smoothstep(0.12, -0.24, sunDot)`.

---

## 11. Ground-Station Pass Prediction, Doppler Shift & Visibility (`v2.2`)

The browser pass predictor (`web/src/workers/analysisWorker.ts`) runs in a dedicated off-main-thread Web Worker so heavy multi-day pass searches never stall the 60 FPS globe:

1. **Topocentric look angles (SEZ frame):** For a ground station at geodetic $(\phi, \lambda, h_{\text{obs}})$, each propagated ECI state is rotated into ECEF via GMST (`eciToEcf`) and transformed to topocentric azimuth $\text{Az}$, elevation $\text{El}$, and slant range $\rho$ (`ecfToLookAngles`).
2. **AOS / MAX EL / LOS refinement:** After a coarse scan (30 s for 24–72 h, 45 s for 7-day multi-satellite schedules), each crossing of the elevation mask $\text{El}_{\min}$ (default $10^\circ$) is refined with 10-step bisection (~0.03 s precision) for AOS and LOS, and peak elevation inside $[t_{\text{AOS}}, t_{\text{LOS}}]$ is refined with 14-step golden-section search.
3. **Range-rate & RF Doppler shift:** Slant range rate is estimated by central finite differences around AOS and LOS:

   $$\dot{\rho}(t) \approx \frac{\rho(t + 1\text{ s}) - \rho(t - 1\text{ s})}{2}, \qquad \frac{\Delta f}{f_0} = -\frac{\dot{\rho}}{c}$$

   where $c = 299{,}792.458\text{ km/s}$. At 437 MHz (UHF CubeSat band), a typical LEO pass produces roughly $\pm 9\text{–}11\text{ kHz}$ of peak Doppler shift.
4. **Naked-eye twilight visibility:** At $t_{\text{MAX}}$, I compute the low-precision Meeus Solar ECI unit vector $\hat{\mathbf{s}}$ (accurate to $< 0.01^\circ$). A pass is flagged as naked-eye visible when:
   - The observer is in civil twilight or darkness: $\text{El}_\odot = \arcsin(\hat{\mathbf{u}}_{\text{obs,ECI}} \cdot \hat{\mathbf{s}}) < -6^\circ$, **and**
   - The satellite is sunlit outside Earth's cylindrical shadow cone: either $\mathbf{r}_{\text{sat}} \cdot \hat{\mathbf{s}} > 0$ (dayside) or the perpendicular distance to the shadow axis satisfies $\sqrt{\|\mathbf{r}_{\text{sat}}\|^2 - (\mathbf{r}_{\text{sat}} \cdot \hat{\mathbf{s}})^2} > R_E$.

*References:*
- Vallado, D. A. (2013), *Fundamentals of Astrodynamics and Applications*, 4th ed., Ch. 4 (Topocentric Horizon Coordinates) & Ch. 5 (Eclipse / Cylindrical Shadow).
- Meeus, J. (1998), *Astronomical Algorithms*, 2nd ed., Ch. 25 (Low-Precision Solar Coordinates).

---

## 12. Memory & Runtime Scaling

Storing propagated `float64` (`8 B`) state arrays `R, V` of shape `(N, T, 3)` takes:

$$\text{RAM}_{R,V} = 2 \times N \times T \times 3 \times 8 = 48\,N\,T\text{ bytes}$$

- For $N = 200$ over 7 days ($\Delta t = 30\text{ s}$, $T = 20{,}161$): `R, V` is **$193.5\text{ MB}$**.
- A naive 4D broadcast `R[:, None, :, :] - R[None, :, :, :]` would allocate **$19.35\text{ GB}$**, which is why ORBITGUARD queries a 3D spatial hash per epoch instead.
- For $N = 1{,}000+$ over 7 days, `--chunk-hours 24` splits the propagation horizon into 1-day chunks, keeping peak RSS under $410\text{ MiB}$. Measured numbers are in [Validation & Benchmark Report](validation_report.md).
