# Documentation Index

All the engineering docs for ORBITGUARD, organized so you can jump straight to the math, validation numbers, architecture, or roadmap.

## Current Documentation (Start Here)

| Document | What It Covers |
|---|---|
| [`calculations_and_math.md`](calculations_and_math.md) | **Math & Formulas Reference:** TEME invariance, WGS-72 constants, split-JD precision floor, Hoots filter, non-skipping $R_{\text{coarse}}$, `brentq` TCA root-finding, RIC frame, drift bands, OEM/OCM interpolation, B-plane Foster/Alfano $P_c$ & $P_{c,\max}$, and 3D horizon footprint math. |
| [`validation_report.md`](validation_report.md) | **Validation & Benchmarks:** Measured results across all 4 offline tiers (Vallado SGP4, synthetic/Hypothesis, CelesTrak SOCRATES Plus, NASA CARA 2D $P_c$) plus laptop-scale runtime and RAM benchmarks. |
| [`engineering_and_stack.md`](engineering_and_stack.md) | **Architecture & Stack:** The 9-module Python DAG, `Propagator` protocol, isolated `risk.py`, offline testing rules, and the static Three.js + Web Worker `web/` observatory. |
| [`sources_and_references.md`](sources_and_references.md) | **Sources, Oracles & Papers:** CelesTrak GP/SOCRATES, Vallado, Hoots, Kelso, Foster, Alfano, Chan, NASA CARA, CCSDS 502.0-B-3 / 508.0-B-1, and NASA Black Marble references. |
| [`roadmap.md`](roadmap.md) | **Roadmap:** Shipped releases (`v1.0`–`v2.0` + `OG-30`/`OG-31`) and remaining milestones (`OG-32` 10k+ web scale, `OG-33` PyPI publishing). |
| [`debugging_and_profiling.md`](debugging_and_profiling.md) | **Debugging & Profiling:** CLI logging flags, offline fixture workflow, VS Code `launch.json`, and `cProfile`/`tracemalloc` tips. |
| [`orbitguard_diagrams.md`](../orbitguard_diagrams.md) | **Architecture Diagrams:** Mermaid diagrams of the module DAG, 3-stage screening pipeline, and validation tiers. |

---

## Original Spec & Early Planning Archive

These files capture the original `v1.0` specification and milestone planning history before `v1.5`/`v2.0`/`v2.1` were built:

- [`description.md`](../description.md) — Original `v1.0` master specification, requirements, and Definition of Done.
- [`waterfall_plan.md`](waterfall_plan.md) — Early 5-phase Waterfall plan and pitfall checklist.
- [`docs/plan/`](plan/00_scope_and_roadmap.md) — Original `M0`–`M6` iteration breakdown (`00` through `05`).

---

## Core Invariants I Keep Strict

- **Non-operational positioning:** All outputs carry `NON_OPERATIONAL_SCREENING_CANDIDATE` and explicit `_KM` / `_KMS` unit suffixes.
- **One-way 9-module DAG:** `models.py` $\leftarrow$ `{catalog.py, ephemeris.py, propagator.py, risk.py}` $\leftarrow$ `screening.py` $\leftarrow$ `reporting.py` $\leftarrow$ `plotting.py` $\leftarrow$ `cli.py`.
- **100% offline test suite:** Every test runs under `pytest --disable-socket` across all 4 validation tiers.
