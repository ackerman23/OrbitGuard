# ORBITGUARD v1.0 — Documentation Index

This directory contains the engineering documentation for **ORBITGUARD v1.0**, an open-source, benchmark-validated Python engine for deterministic satellite conjunction screening over public CelesTrak GP (OMM) catalogs.

## Document Map & Suggested Reading Order

| Order | Document | What It Covers |
|---:|---|---|
| 1 | [`description.md`](../description.md) | **Master Specification:** Honest non-operational positioning, standout differentiators, prior-art table, measurable FRs/NFRs, output schema, 3-tier validation, and 7-point Definition of Done. |
| 2 | [`orbitguard_diagrams.md`](../orbitguard_diagrams.md) | **Visual Architecture & Flows:** Mermaid diagrams of the 7-module one-way DAG, 3-stage screening pipeline, validation tiers, and staged MVP flow. |
| 3 | [`waterfall_plan.md`](waterfall_plan.md) | **Waterfall Development Plan:** 5 strict Waterfall phases with entry/exit gates, 4 sequential Phase-3 implementation iterations (2-sat synthetic MVP $\to$ 2-sat real $\to$ 25–50 $\to$ 200+ scale), and a phase-by-phase *"What to Watch Out For"* pitfall guide. |
| 4 | [`engineering_and_stack.md`](engineering_and_stack.md) | **Stack Wrapping & Engineering Standards:** How `python-sgp4`, `requests-cache`, `pydantic` v2, `scipy`, `pandas`, `plotly`, and `typer` are isolated behind thin module interfaces (`Propagator` protocol), plus packaging, `ruff`/`mypy --strict`, offline `pytest --disable-socket`, CI, and SHA-256 provenance rules. |
| 5 | [`calculations_and_math.md`](calculations_and_math.md) | **Calculations & Mathematical Reference:** TEME invariance, WGS-72 constants, ~20.1 µs split-JD floor, SGP4 error codes, Stage 0 Hoots shell filter, Stage 1 non-skipping $R_{\text{coarse}}$, Stage 2 `brentq` TCA root-finding + RIC decomposition, and memory/runtime scaling arithmetic. |
| 6 | [`sources_and_references.md`](sources_and_references.md) | **Data Sources, Oracles & Future Plans:** CelesTrak GP API rules (including July 11, 2026 5-digit NORAD exhaustion), Vallado `SGP4-VER.TLE` & SOCRATES Plus oracles, prior-art comparison, full academic/CCSDS citations, grounded post-v1.0 extensions (v1.1 Live 3D Web UI, v1.5/v2.0/v2.5), and permanent non-goals. |
| 7 | [`debugging_and_profiling.md`](debugging_and_profiling.md) | **Debugging & Profiling Guide:** Logging conventions (`--verbose`/`--debug`), offline fixture workflow, `.vscode/launch.json`, and `cProfile`/`tracemalloc` usage. |
| 8 | [`validation_report.md`](validation_report.md) | **Validation & Benchmark Report:** Recorded Tier-1 Vallado, Tier-2 synthetic/Hypothesis, Tier-3 SOCRATES Plus reconciliation, and `OG-16` laptop-scale runtime/RSS results. |
| 9 | [`roadmap.md`](roadmap.md) | **Roadmap & Future Plans:** Shipped `v1.0`/`v1.1` milestones, open `M7` (`v1.5` CCSDS OEM/OCM) & `M8` (`v2.0` $P_c$ risk) issues, 10k+ web observatory scale upgrades, and PyPI packaging plan. |

## Adaptable Iteration Plan & GitHub Backlog (`docs/plan/`)

| Order | Document | What It Covers |
|---:|---|---|
| 0 | [`plan/00_scope_and_roadmap.md`](plan/00_scope_and_roadmap.md) | **Scope, Roadmap & Stack:** In/out of scope, Milestones `M0`–`M5` (`v1.0`) + `M6` (`v1.1` Live 3D Globe Web UI), and fixed vs. swappable stack choices. |
| 1 | [`plan/01_ground_floor_setup_and_cicd.md`](plan/01_ground_floor_setup_and_cicd.md) | **M0 — Ground Floor & CI/CD:** Repo skeleton, `pyproject.toml`, GitHub Actions (`ci.yml` + `release.yml`), logging, offline debugging, VS Code `launch.json`, and `cProfile`/`tracemalloc`. |
| 2 | [`plan/02_iterations_1_and_2.md`](plan/02_iterations_1_and_2.md) | **M1 & M2:** Synthetic 2-sat MVP (`AnalyticalPropagator` + `brentq` + RIC + Tier-2 tests) and real CelesTrak OMM + `SGP4Propagator` + Tier-1 Vallado verification. |
| 3 | [`plan/03_iterations_3_and_4.md`](plan/03_iterations_3_and_4.md) | **M3, M4, M5 & M6:** Multi-satellite screening & CLI, standalone Plotly HTML encounter UI, `validate-socrates` Tier-3 benchmark, `v1.0.0` release, and post-v1.0 `M6` (`v1.1` Live 3D Globe Web UI on GitHub Pages). |
| 4 | [`plan/04_issue_backlog_and_milestones.md`](plan/04_issue_backlog_and_milestones.md) | **GitHub Issue Backlog:** 22 ordered, right-sized issues (`OG-01`–`OG-22`) grouped by `M0`–`M6` with labels, dependencies, and chunk-by-chunk workflow. |
| 5 | [`plan/05_supervision_report.md`](plan/05_supervision_report.md) | **Supervision & Anti-Larp Audit:** Verification of consistency, adaptability, and readiness for GitHub issue creation. |

---

## Quick Reference: Key v1.0 Invariants

- **Non-operational:** All outputs are tagged `NON_OPERATIONAL_SCREENING_CANDIDATE` with explicit `_KM` / `_KMS` unit suffixes (strict CCSDS 508.0-B-1 uses `m` and `m/s`).
- **One-way module DAG:** `models.py` $\leftarrow$ `{catalog.py, propagator.py}` $\leftarrow$ `screening.py` $\leftarrow$ `{reporting.py, plotting.py}` $\leftarrow$ `cli.py` (no `astropy`, no `Skyfield`).
- **Validation gates:** Tier 1 Vallado ($\le 10^{-6}\text{ km}$ pos, $\le 10^{-9}\text{ km/s}$ vel), Tier 2 Analytic Synthetic ($|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$, 0% FN/FP), Tier 3 CelesTrak SOCRATES Plus ($\ge 95\%$ recall on epoch-matched pairs), Performance ($N=200$, 7 d, $\Delta t=30\text{ s}$ in $\le 15\text{ s}$ and $< 512\text{ MB}$ RAM).
