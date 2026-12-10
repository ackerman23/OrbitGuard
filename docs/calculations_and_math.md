# ORBITGUARD v1.0 — Calculations & Mathematical Reference

This document specifies every mathematical model, physical constant, numerical algorithm, and scaling calculation used in ORBITGUARD v1.0. It is aligned with [description.md](../description.md).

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

### Why TEME Subtraction Is Valid Without Frame Conversion
1. **Euclidean invariance:** At any fixed instant $t$, TEME is an orthogonal Cartesian frame. Transforming to an inertial frame such as GCRS/J2000 applies a proper rotation matrix $Q(t) \in SO(3)$ identically to both objects, which preserves vector norms and dot products:

   $$\|Q(t)\mathbf{r}_B(t) - Q(t)\mathbf{r}_A(t)\|_2 = \|\mathbf{r}_B(t) - \mathbf{r}_A(t)\|_2$$

2. **Negligible frame rotation rate:** Because TEME slowly precesses with the Earth's equator ($\approx 50.29\text{ arcsec/yr}$), transforming velocity to a strictly inertial frame adds a transport term $\boldsymbol{\omega}_{\text{TEME}} \times \mathbf{r}_{\text{rel}}$. Evaluating its magnitude:

   $$\omega_{\text{TEME}} \approx \frac{50.29 \times \pi / (180 \times 3600)}{365.25 \times 86400} \approx 7.73 \times 10^{-12}\text{ rad/s}$$

   For a $10\text{ km}$ separation:

   $$\|\boldsymbol{\omega}_{\text{TEME}} \times \mathbf{r}_{\text{rel}}\| \le 7.73 \times 10^{-12} \times 10 \approx 7.7 \times 10^{-11}\text{ km/s} \sim 10^{-10}\text{ km/s}$$

   This is eleven orders of magnitude below LEO orbital speeds ($\sim 7.6\text{ km/s}$) and completely negligible.

> **Constraint:** Never subtract TEME vectors evaluated at *different* epochs ($t_1 \neq t_2$), and never mix TEME states with GCRS/ITRF ephemerides without an explicit frame transformation.

---

## 2. SGP4 Constants, Time Precision & Error Budget

### 2.1 Gravity Model: WGS-72 vs. WGS-84
NORAD General Perturbations (GP / OMM) element sets are fitted using **WGS-72** constants (Vallado et al., AIAA 2006-6753). ORBITGUARD v1.0 locks `WGS72` explicitly in `SGP4Propagator`:

| Parameter | WGS-72 (**Locked in v1.0**) | WGS-84 (Do not mix with NORAD GP) |
|---|---:|---:|
| Gravitational parameter $\mu$ | $398600.8\text{ km}^3/\text{s}^2$ | $398600.5\text{ km}^3/\text{s}^2$ |
| Earth equatorial radius $R_E$ | $6378.135\text{ km}$ | $6378.137\text{ km}$ |
| Zonal harmonic $J_2$ | $1.082616 \times 10^{-3}$ | $1.08262998905 \times 10^{-3}$ |

Mixing WGS-84 constants with WGS-72 GP elements introduces hundreds of metres of secular $J_2$ drift over multi-day windows and fails Vallado's $10^{-6}\text{ km}$ ($1\text{ mm}$) Tier-1 verification criterion.

### 2.2 Split Julian Date `(jd, fr)` Precision Floor
`python-sgp4` accepts target epochs as a split Julian Date `(jd, fr)` in UTC-aligned chronological time (converted at boundaries via `sgp4.conveniences.jday_datetime`, and stepped inside inner loops via `fr0 + dt / 86400.0`).

Because Julian Date values around 2026 are $\approx 2.46 \times 10^6$ (~21 bits of an IEEE 754 `float64` 53-bit significand), combined `(jd, fr)` arithmetic inside SGP4 has a time resolution floor of **$\approx 20.1\text{ }\mu\text{s}$**:
- At $v_{\text{rel}} = 15\text{ km/s}$, a $20.1\text{ }\mu\text{s}$ time quantum shifts relative position by $15\text{ km/s} \times 20.1 \times 10^{-6}\text{ s} \approx 0.30\text{ m}$ along the relative velocity vector.
- At TCA, $\mathbf{r}_{\text{rel}} \perp \mathbf{v}_{\text{rel}}$, so the resulting error in **miss distance** $d_{\min}$ is second-order in $\delta t$:

  $$d(t^* + \delta t) = \sqrt{d_{\min}^2 + v_{\text{rel}}^2 (\delta t)^2} \approx d_{\min} + \frac{v_{\text{rel}}^2 (\delta t)^2}{2\,d_{\min}}$$

  For $d_{\min} = 1.0\text{ km}$, $v_{\text{rel}} = 15\text{ km/s}$, and the solver tolerance **`xtol = 1e-4` s** ($0.1\text{ ms}$, safely $5\times$ above the $20.1\text{ }\mu\text{s}$ floor to prevent root-finder chatter):

  $$\Delta d_{\min} \approx \frac{15^2 \times (10^{-4})^2}{2 \times 1.0} = 1.125 \times 10^{-6}\text{ km} \approx 1.1\text{ mm}$$

### 2.3 SGP4 Error Codes (`e != 0`)
Every call to `SatrecArray.sgp4(jd, fr)` returns an integer error array `e`:

| Code | Meaning in Vallado SGP4 | ORBITGUARD Handling |
|---:|---|---|
| `0` | Normal propagation | Retain state |
| `1` | Mean elements invalid ($e \ge 1.0$ or $e < -0.001$ or $a < 0.95\text{ }R_E$) | Log warning, exclude state |
| `2` | Mean motion $n < 0$ | Log warning, exclude state |
| `3` | Perturbed elements invalid ($e < 0$ or $e > 1$) | Log warning, exclude state |
| `4` | Semi-latus rectum $p < 0$ | Log warning, exclude state |
| `5` | Epoch elements are sub-orbital | Log warning, exclude state |
| `6` | Satellite has decayed ($r < R_E$) | Log warning, exclude affected epochs |

Non-zero error codes produce `NaN` positions/velocities in `python-sgp4`; `propagator.py` inspects `e != 0` on every propagation call so `NaN` values never enter `cKDTree` or `brentq`.

### 2.4 SGP4 Physical Error Budget (Why v1.0 Is Non-Operational)
Public GP elements propagated with SGP4 exhibit:
- **~1 km** baseline position error at epoch,
- **~1–3 km/day** error growth in benign LEO/MEO regimes, predominantly in-track (Vallado et al. 2006; Kelso 2007, AAS 07-127), and
- **Several to tens of km/day** in low LEO ($< 500\text{ km}$) during geomagnetic storms due to unmodelled atmospheric drag.

Because GP records carry no covariance matrix, a $5\text{ km}$ screening threshold is a **coarse candidate filter** (matching CelesTrak SOCRATES), not a collision-risk boundary. Records with $|\text{TCA} - \text{EPOCH}| > 7\text{ days}$ are flagged with `STALE_WARNING = true`.

---

## 3. Stage 0 — Hoots Apogee/Perigee Shell Filter

Before spatial screening, pairs whose altitude shells cannot intersect are eliminated in $O(N^2)$ scalar arithmetic (Hoots, Crawford & Roehrich, 1984).

From each OMM record's `MEAN_MOTION` $n_{\text{rev}}$ ($\text{rev/day}$) and `ECCENTRICITY` $e$:

$$n = n_{\text{rev}} \cdot \frac{2\pi}{86400}\quad [\text{rad/s}]$$

$$a = \left(\frac{\mu_{\text{WGS72}}}{n^2}\right)^{1/3}\quad [\text{km}]$$

$$r_p = a(1 - e), \qquad r_a = a(1 + e)\quad [\text{km}]$$

A pair $(A, B)$ is **pruned** if their radial bands are separated by more than the screening threshold plus a conservative perturbation margin:

$$\max(r_{p,A},\, r_{p,B}) - \min(r_{a,A},\, r_{a,B}) > D_{\text{thresh}} + \Delta r_{\text{pert}}$$

where $\Delta r_{\text{pert}} = \mathbf{50\text{ km}}$ conservatively bounds 7-day $J_2$ short-period and secular radius oscillations ($J_2$ radial excursions in LEO are typically $\sim 10\text{–}25\text{ km}$).

### Worked Numerical Check
- **Object A (ISS-like):** $n_{\text{rev}} = 15.50\text{ rev/day}$, $e = 0.0005$
  - $n = 15.50 \times 2\pi / 86400 = 1.12720 \times 10^{-3}\text{ rad/s}$
  - $a = (398600.8 / (1.12720 \times 10^{-3})^2)^{1/3} = 6794.82\text{ km}$ (altitude $\approx 416.7\text{ km}$)
  - $r_{p,A} = 6791.42\text{ km}$, $r_{a,A} = 6798.22\text{ km}$
- **Object B (600 km circular):** $r_{p,B} = r_{a,B} = 6978.14\text{ km}$
- **Filter test** ($D_{\text{thresh}} = 5\text{ km}$, $\Delta r_{\text{pert}} = 50\text{ km}$):

  $$\max(6791.42, 6978.14) - \min(6798.22, 6978.14) = 6978.14 - 6798.22 = 179.92\text{ km} > 55\text{ km} \implies \text{pruned}$$

---

## 4. Stage 1 — Non-Skipping Coarse Radius $R_{\text{coarse}}$

All $N$ satellites are propagated once onto a common coarse time grid $t_0, t_1, \dots, t_{T-1}$ with uniform step $\Delta t$ (default $\Delta t = 30\text{ s}$).

### 4.1 Why Fixed-Threshold Sampling Misses >98% of Fast Encounters
Consider two circular LEO satellites at $500\text{ km}$ altitude ($r = 6378.135 + 500 = 6878.135\text{ km}$):
- Orbital speed:

  $$v = \sqrt{\frac{\mu_{\text{WGS72}}}{r}} = \sqrt{\frac{398600.8}{6878.135}} \approx \mathbf{7.61\text{ km/s}}$$

- Head-on crossing (e.g., opposing sun-synchronous orbits):

  $$v_{\text{rel}} \approx 2v \approx \mathbf{15.2\text{ km/s}}$$

- Maximum dwell time inside a $5\text{ km}$ sphere ($10\text{ km}$ diameter chord):

  $$t_{\text{dwell}} = \frac{10\text{ km}}{15.2\text{ km/s}} \approx \mathbf{0.66\text{ s}}$$
- Relative displacement during a single coarse step:
  - At $\Delta t = 60\text{ s}$: $15.2 \times 60 = \mathbf{912\text{ km}}$ (half-step $= 456\text{ km}$)
  - At $\Delta t = 30\text{ s}$: $15.2 \times 30 = \mathbf{456\text{ km}}$ (half-step $= 228\text{ km}$)

Testing $d(t_k) \le 5\text{ km}$ at $60\text{ s}$ samples only covers $0.66 / 60 \approx 1.1\%$ of the interval, missing $>98\%$ of fast encounters.

### 4.2 Curvature Sagitta Bound
Any true TCA $t^* \in [t_k, t_{k+1}]$ is within $\Delta t / 2$ of at least one endpoint ($t_k$ or $t_{k+1}$). Near close approach, both satellites experience nearly identical Earth gravity; the *differential* gravitational acceleration at separation $d$ is bounded by the tidal gradient:

$$a_{\text{rel}} \approx \frac{2\mu}{r^3}\,d$$

For LEO ($r = 6878.135\text{ km}$) at the half-step separation $d = 450\text{ km}$:

$$a_{\text{rel}} \approx \frac{2 \times 398600.8}{6878.135^3} \times 450 \approx 2.45 \times 10^{-6} \times 450 \approx 1.10 \times 10^{-3}\text{ km/s}^2$$

The maximum quadratic deviation (sagitta) from straight-line relative motion over $\Delta t$ is:

$$\delta_{\text{sag}} = \frac{1}{8}\,a_{\text{rel}}\,\Delta t^2$$

- At $\Delta t = 30\text{ s}$: $\delta_{\text{sag}} = \frac{1}{8}(1.10 \times 10^{-3})(30^2) \approx \mathbf{0.12\text{ km}}$
- At $\Delta t = 60\text{ s}$: $\delta_{\text{sag}} = \frac{1}{8}(1.10 \times 10^{-3})(60^2) \approx \mathbf{0.50\text{ km}}$

### 4.3 Non-Skipping `cKDTree` Query Radius
At each epoch $t_k$, `screening.py` builds `scipy.spatial.cKDTree(R[:, k, :])` and runs `query_pairs(r=R_coarse, output_type="ndarray")` using:

$$R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$$

Using $D_{\text{thresh}} = 5\text{ km}$ and a conservative curvature/perturbation buffer $\delta_{\text{curv}} = 15\text{ km}$ (30× larger than the $0.50\text{ km}$ sagitta):

| Orbital Regime | $v_{\text{rel,max}}$ ($\text{km/s}$) | $R_{\text{coarse}}$ at $\Delta t = 30\text{ s}$ | $R_{\text{coarse}}$ at $\Delta t = 60\text{ s}$ |
|---|---:|---:|---:|
| **LEO** (default) | $16.0$ | **$260\text{ km}$** | **$500\text{ km}$** |
| **Eccentric / GTO** | $22.0$ | **$350\text{ km}$** | **$680\text{ km}$** |

Because every $t^* \in [t_k, t_{k+1}]$ satisfies $\min(|t^* - t_k|, |t^* - t_{k+1}|) \le \Delta t / 2$, any pair passing within $D_{\text{thresh}}$ during $[t_k, t_{k+1}]$ is mathematically guaranteed to be within $R_{\text{coarse}}$ at $t_k$, $t_{k+1}$, or both. Pairs already pruned in Stage 0 are discarded immediately.

---

## 5. Stage 2 — TCA Root-Finding, Fallback, Boundaries & Deduplication

### 5.1 Range-Rate Root Formulation
Consider the squared separation $D(t) = \|\mathbf{r}_{\text{rel}}(t)\|_2^2 = \mathbf{r}_{\text{rel}}(t) \cdot \mathbf{r}_{\text{rel}}(t)$. Differentiating with respect to time:

$$\frac{dD}{dt} = 2\,\mathbf{r}_{\text{rel}}(t) \cdot \mathbf{v}_{\text{rel}}(t)$$

Define the range-rate numerator:

$$f(t) = \mathbf{r}_{\text{rel}}(t) \cdot \mathbf{v}_{\text{rel}}(t)\quad [\text{km}^2/\text{s}]$$

An interior local minimum of $d(t)$ on $(t_k, t_{k+1})$ occurs where $f(t^*) = 0$ with $f$ transitioning from negative (closing) to positive (opening):

$$f(t_k) < 0 \quad \text{and} \quad f(t_{k+1}) > 0$$

### 5.2 Why `brentq` on $f(t) = 0$ Beats Minimizing $d(t)$ Directly
1. **No cusp at $d = 0$:** For an exact collision ($d(t^*) = 0$, common in synthetic tests), $d(t) = \sqrt{D(t)}$ has a non-differentiable V-shaped kink, whereas $f(t) = \mathbf{r}_{\text{rel}} \cdot \mathbf{v}_{\text{rel}}$ is smooth through zero.
2. **Full time precision:** Near a smooth minimum, $d(t) \approx d_{\min} + \frac{1}{2} d''(t^*)(t - t^*)^2$ flattens out, limiting scalar minimization to $|t - t^*| \sim \sqrt{\epsilon_{\text{mach}}} \approx 10^{-8}$ of the bracket width. Root-finding $f(t) = 0$ has non-zero slope $f'(t^*) \approx v_{\text{rel}}^2 > 0$, converging superlinearly to `xtol = 1e-4` s in ~6–10 live `propagate_pair` calls.
3. **Zero extra cost:** SGP4 already computes $\mathbf{v}_A(t)$ and $\mathbf{v}_B(t)$ alongside positions.

### 5.3 Fallback, Boundary Checks & Multi-Encounter Deduplication
1. **Bounded $d^2(t)$ fallback:** If a flagged interval $[t_k, t_{k+1}]$ does not show $f(t_k) < 0 < f(t_{k+1})$ (e.g., multiple extrema within an unusually wide step or numerical sign ambiguity) while $\min(d(t_k), d(t_{k+1})) \le R_{\text{coarse}}$, refine $D(t) = \mathbf{r}_{\text{rel}}(t)\cdot\mathbf{r}_{\text{rel}}(t)$ using `scipy.optimize.minimize_scalar(..., bounds=(t_k, t_{k+1}), method="bounded", options={"xatol": 1e-4})`.
2. **Window boundary checks:**
   - At $t_{\text{start}} = t_0$: if $f(t_0) > 0$ (already receding) and $d(t_0) \le D_{\text{thresh}}$, record $t_0$ as a boundary candidate.
   - At $t_{\text{end}} = t_{T-1}$: if $f(t_{T-1}) < 0$ (still approaching) and $d(t_{T-1}) \le D_{\text{thresh}}$, record $t_{T-1}$ as a boundary candidate.
3. **Deduplication:** Two objects in co-altitude orbits can experience up to ~30 distinct encounters per day (twice per $\sim 95\text{ min}$ orbit). Adjacent coarse intervals can both produce the same TCA if $t^*$ lands directly on a grid point $t_k$. Merge candidates for the same pair $(i, j)$ when $|\text{TCA}_1 - \text{TCA}_2| \le \mathbf{10^{-2}\text{ s}}$ (retaining the smaller $d_{\min}$), preserving all distinct multi-orbit encounters.
4. **Threshold filter:** Retain only refined candidates with $d(\text{TCA}) \le D_{\text{thresh}}$.

---

## 6. Primary-Frame RIC (Radial / In-Track / Cross-Track) Decomposition

At TCA, ORBITGUARD expresses $\mathbf{r}_{\text{rel}}(\text{TCA}) = \mathbf{r}_B - \mathbf{r}_A$ in the primary object's ($A$'s) local orbital **RIC** (also called RTN or RSW) frame:

$$\hat{\mathbf{R}} = \frac{\mathbf{r}_A}{\|\mathbf{r}_A\|_2}, \qquad \hat{\mathbf{C}} = \frac{\mathbf{r}_A \times \mathbf{v}_A}{\|\mathbf{r}_A \times \mathbf{v}_A\|_2}, \qquad \hat{\mathbf{I}} = \hat{\mathbf{C}} \times \hat{\mathbf{R}}$$

The right-handed orthonormal triad $\{\hat{\mathbf{R}}, \hat{\mathbf{I}}, \hat{\mathbf{C}}\}$ defines the rotation matrix:

$$Q_{\text{TEME}\to\text{RIC}} = \begin{bmatrix} \hat{\mathbf{R}}^\top \\ \hat{\mathbf{I}}^\top \\ \hat{\mathbf{C}}^\top \end{bmatrix}, \qquad \mathbf{r}_{\text{rel,RIC}} = \begin{bmatrix} r_R \\ r_I \\ r_C \end{bmatrix} = Q_{\text{TEME}\to\text{RIC}}\,\mathbf{r}_{\text{rel,TEME}}$$

### Norm-Preservation & Worked Check (from `description.md` Sec. 6)
Because $Q_{\text{TEME}\to\text{RIC}}$ is orthogonal, $\|\mathbf{r}_{\text{rel,RIC}}\|_2 = \|\mathbf{r}_{\text{rel,TEME}}\|_2$ identically:
- TEME vector $[0.912,\,-1.420,\,0.735]\text{ km}$:

  $$\sqrt{0.912^2 + (-1.420)^2 + 0.735^2} = \sqrt{3.3884} = 1.841\text{ km}$$

- RIC vector $[0.104,\,1.812,\,-0.314]\text{ km}$:

  $$\sqrt{0.104^2 + 1.812^2 + (-0.314)^2} = \sqrt{3.3928} = 1.842\text{ km}$$

### Physical Interpretation
In SGP4 propagation of LEO objects, unmodelled atmospheric drag and mean-motion errors accumulate quadratically in along-track phase, making **in-track ($I$) uncertainty roughly $10\times$ larger than radial ($R$) or cross-track ($C$) uncertainty**. In the example above, $98\%$ of the $1.842\text{ km}$ miss distance is in-track ($I = 1.812\text{ km}$) while radial separation is only $0.104\text{ km}$—indicating a far greater sensitivity to timing/drag drift than a $1.842\text{ km}$ purely radial separation.

---

## 7. Computational & Memory Scaling Arithmetic

### 7.1 Pair Counts
Unique unordered pairs for $N$ catalog objects:

$$N_{\text{pairs}} = \frac{N(N - 1)}{2}$$

| $N$ (objects) | $2$ | $25$ | $50$ | $100$ | $200$ | $1{,}000$ | $5{,}000$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $N_{\text{pairs}}$ | $1$ | $300$ | $1{,}225$ | $4{,}950$ | $19{,}900$ | $499{,}500$ | $12{,}497{,}500$ |

### 7.2 Memory Footprint & Avoiding the 4D Broadcast Trap
Storing propagated `float64` (`8 B`) position and velocity arrays `R, V` of shape `(N, T, 3)` requires:

$$\text{RAM}_{R,V} = 2 \times N \times T \times 3 \times 8 = 48\,N\,T\text{ bytes}$$

For the v1.0 benchmark ($N = 200$, 7 days $= 604{,}800\text{ s}$, $\Delta t = 30\text{ s} \implies T = 20{,}161$):
- **State arrays `R, V`:** $48 \times 200 \times 20{,}161 = 193{,}545{,}600\text{ B} \approx \mathbf{193.5\text{ MB}}$ (well below the $512\text{ MB}$ NFR-03 budget).
- **Naive 4D NumPy broadcast trap (`R[:, None, :, :] - R[None, :, :, :]`):** Allocates shape `(N, N, T, 3)` in `float64`:

  $$24\,N^2\,T = 24 \times 200^2 \times 20{,}161 = 19{,}354{,}560{,}000\text{ B} \approx \mathbf{19.35\text{ GB}}$$

  (plus another $\approx 6.45\text{ GB}$ for Euclidean norms). This is **forbidden** in ORBITGUARD. Iterating over $t_k$ with `cKDTree` keeps screening working memory under $\sim 10\text{ MB}$. *(For $N > 1{,}000$ over 7 days, chunking the time horizon into 1-day blocks keeps peak RAM under $512\text{ MB}$.)*

### 7.3 Single-Core Runtime Estimate (Laptop CPU, e.g. Apple M2 Pro)
Propagation scales as $O(N \cdot T)$ (not $O(N^2 \cdot T)$) using compiled C++ `SatrecArray.sgp4` ($\approx 0.5\text{–}1.5\text{ }\mu\text{s}$ per satellite-epoch):

| Workload | $N \times T$ propagations | `SatrecArray` time | Per-step `cKDTree` | `brentq` refinement | Peak `R, V` RAM | Total Wall-Clock |
|---|---:|---:|---:|---:|---:|---:|
| $N=200$, 24 h, $\Delta t=60\text{ s}$ ($T=1{,}441$) | $288{,}200$ | $0.15\text{–}0.45\text{ s}$ | $0.1\text{–}0.2\text{ s}$ | $<0.05\text{ s}$ | **$13.8\text{ MB}$** | **$< 1\text{ s}$** |
| $N=200$, 7 d, $\Delta t=30\text{ s}$ ($T=20{,}161$) | $4{,}032{,}200$ | $2\text{–}6\text{ s}$ | $1\text{–}3\text{ s}$ | $<0.2\text{ s}$ | **$193.5\text{ MB}$** | **$3\text{–}10\text{ s}$** |
| $N=1{,}000$, 7 d, $\Delta t=30\text{ s}$ ($T=20{,}161$) | $20{,}161{,}000$ | $10\text{–}30\text{ s}$ | $5\text{–}15\text{ s}$ | $<1\text{ s}$ | **$967.7\text{ MB}$** *(chunked: $<200\text{ MB}$)* | **$15\text{–}45\text{ s}$** |

All v1.0 workloads comfortably satisfy **NFR-03** ($\le 15\text{ s}$ for $N=200$ over 7 days, $\le 2\text{ s}$ for 24 h, $< 512\text{ MB}$ peak RAM).
