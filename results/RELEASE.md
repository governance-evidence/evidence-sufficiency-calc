# Release identity and reproduction

Results published from a tagged release of this repository. Use the
identity below when citing or re-running them.

| Field | Value |
|---|---|
| Repository | evidence-sufficiency-calc |
| Release tag | v0.4.1 |
| Concept DOI | [10.5281/zenodo.19233930](https://doi.org/10.5281/zenodo.19233930) (always resolves to the latest release) |
| Version DOI | [10.5281/zenodo.21762901](https://doi.org/10.5281/zenodo.21762901) |
| Entry points | `examples/ieee_cis_demo.py`, `examples/ieee_cis_simulator_sensitivity.py` |
| Companion repository | governance-drift-toolkit v0.5.2 (`results/ieee_cis_robustness/`). The seed below was produced at v0.5.0 and is byte-identical through v0.5.2; cite v0.5.2, which is the first of the three installable from PyPI. |

## Environment

Python 3.14.5, numpy 2.4.3, sufficiency 0.1.0 (this package at the parent
release). `ieee_cis_demo.py` additionally needs pandas, scikit-learn, and
scipy, and reads the IEEE-CIS dataset prepared in the sibling
governance-drift-toolkit checkout.

## Commands

```bash
pip install -e ".[demo]"
python examples/ieee_cis_simulator_sensitivity.py
```

The sensitivity study is analytic and takes seconds: it needs no dataset,
only the reference-window calibration constants recorded at the top of the
script. Re-running reproduces the output file byte for byte.

## Files

| File | Contents |
|---|---|
| `ieee_cis_simulator_sensitivity.json` | Blind-period simulator checkpoints (days 30, 60, 90, 180) for four drift scenarios under one-at-a-time variation of the freshness decay constant and the reliability gate threshold |

The base variant reproduces the checkpoint values of `ieee_cis_demo.py`
exactly; the remaining variants show which conclusions are stable and which
are threshold-relative.
