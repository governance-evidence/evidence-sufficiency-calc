"""Blind-period simulator sensitivity study for the IEEE-CIS calibration.

Companion to ``ieee_cis_demo.py``. Recomputes that demo's simulator
checkpoints under one-at-a-time variations of lambda_freshness
{0.01, 0.02, 0.04} and tau_r {0.10, 0.15, 0.20}, with drift specifications
and calibration otherwise unchanged, to show which conclusions are
threshold-relative. Part of the predefined robustness grid reported in the
accompanying manuscript (preprint arXiv:2604.15740).

Run from the repository root::

    .venv/bin/python examples/ieee_cis_simulator_sensitivity.py
"""

from __future__ import annotations

import json
from pathlib import Path

from sufficiency import BlindPeriodSimulator, DriftSpec, DriftType
from sufficiency._dimensions import COMPLETENESS, FRESHNESS, RELIABILITY, REPRESENTATIVENESS
from sufficiency.types import GovernanceConfig, SufficiencyThresholds

RESULTS_PATH = Path("results/ieee_cis_simulator_sensitivity.json")

# Calibration from the IEEE-CIS demo reference window.
# Reliability is the unrounded out-of-sample reference F1 from the stored base
# signal table, results/ieee_cis_robustness/signals_base_30d_logreg_s42.json in
# governance-drift-toolkit v0.5.2, where it is byte-identical to the table
# v0.5.0 produced. The simulator therefore starts from an estimate of how
# reliable the reference pipeline actually is rather than from its performance
# on its own training records; C=1.000, P=1.000 as in the demo.
# The value is pipeline-level cross-fitted; it moved from 0.1261443347996671 in
# v0.4.0, which cross-fitted only the classifier.
INITIAL = {
    "completeness": 1.000,
    "reliability": 0.1256905256905257,
    "representativeness": 1.000,
}

CHECKPOINTS = [30, 60, 90, 180]

DRIFT_SCENARIOS = {
    "no_drift": [],
    "covariate": [DriftSpec(DriftType.COVARIATE, magnitude=0.6, onset_day=15)],
    "concept_prior": [DriftSpec(DriftType.REAL_CONCEPT, magnitude=0.8, onset_day=10)],
    "mixed": [
        DriftSpec(DriftType.COVARIATE, magnitude=0.4, onset_day=15),
        DriftSpec(DriftType.REAL_CONCEPT, magnitude=0.5, onset_day=20),
    ],
}

BASE = {"lambda_freshness": 0.02, "tau_r": 0.15}


def _config(lambda_freshness: float, tau_r: float) -> GovernanceConfig:
    return GovernanceConfig(
        weights={
            COMPLETENESS: 0.20,
            FRESHNESS: 0.30,
            RELIABILITY: 0.30,
            REPRESENTATIVENESS: 0.20,
        },
        tau_c=0.6,
        tau_r=tau_r,
        lambda_freshness=lambda_freshness,
        ks_cap=0.30,
        thresholds=SufficiencyThresholds(sufficient=0.8, degraded=0.5),
    )


def _run(lambda_freshness: float, tau_r: float) -> dict:
    out: dict = {}
    for name, specs in DRIFT_SCENARIOS.items():
        sim = BlindPeriodSimulator(
            initial_completeness=INITIAL["completeness"],
            initial_reliability=INITIAL["reliability"],
            initial_representativeness=INITIAL["representativeness"],
            config=_config(lambda_freshness, tau_r),
            drift_specs=specs,
        )
        rows = []
        for r in sim.simulate(CHECKPOINTS):
            days = (r.timestamp - sim.start_time).days
            rows.append(
                {
                    "day": days,
                    "S": round(r.composite, 3),
                    "A": round(r.gate, 3),
                    "status": r.status.value,
                }
            )
        out[name] = rows
    return out


def main() -> None:
    variants: dict = {}
    variants["base_lambda0.02_taur0.15"] = _run(**BASE)
    for lam in (0.01, 0.04):
        variants[f"lambda_{lam}"] = _run(lambda_freshness=lam, tau_r=BASE["tau_r"])
    for tau in (0.10, 0.20):
        variants[f"tau_r_{tau}"] = _run(lambda_freshness=BASE["lambda_freshness"], tau_r=tau)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"initial": INITIAL, "variants": variants}, indent=1), encoding="utf-8"
    )

    for vname, scenarios in variants.items():
        print(f"\n== {vname}")
        for sname, rows in scenarios.items():
            vals = "  ".join(f"d{r['day']}={r['S']:.3f}" for r in rows)
            print(f"  {sname:14s} {vals}")
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
