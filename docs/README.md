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
| 6 | [`sources_and_references.md`](sources_and_references.md) | **Data Sources, Oracles & Future Plans:** CelesTrak GP API rules (including July 11, 2026 5-digit NORAD exhaustion), Vallado `SGP4-VER.TLE` & SOCRATES Plus oracles, prior-art comparison, full academic/CCSDS citations, grounded post-v1.0 extensions (v1.5/v2.0/v2.5), and permanent non-goals. |

---

## Quick Reference: Key v1.0 Invariants

- **Non-operational:** All outputs are tagged `NON_OPERATIONAL_SCREENING_CANDIDATE` with explicit `_KM` / `_KMS` unit suffixes (strict CCSDS 508.0-B-1 uses `m` and `m/s`).
- **One-way module DAG:** `models.py` $\leftarrow$ `{catalog.py, propagator.py}` $\leftarrow$ `screening.py` $\leftarrow$ `{reporting.py, plotting.py}` $\leftarrow$ `cli.py` (no `astropy`, no `Skyfield`).
- **Validation gates:** Tier 1 Vallado ($\le 10^{-6}\text{ km}$ pos, $\le 10^{-9}\text{ km/s}$ vel), Tier 2 Analytic Synthetic ($|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$, 0% FN/FP), Tier 3 CelesTrak SOCRATES Plus ($\ge 95\%$ recall on epoch-matched pairs), Performance ($N=200$, 7 d, $\Delta t=30\text{ s}$ in $\le 15\text{ s}$ and $< 512\text{ MB}$ RAM).
