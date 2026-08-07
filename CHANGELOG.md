# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.2] - 2026-08-07

Zenodo release: [10.5281/zenodo.21835933](https://doi.org/10.5281/zenodo.21835933).

### Added

- The release workflow refuses a tag whose version is not recorded in
  `CITATION.cff` and `results/RELEASE.md`. The distribution version comes from
  the tag and cannot disagree with it; these two records are written by hand
  and had drifted for two releases before anyone noticed.

### Fixed

- Citation metadata names the release being cut. `version` had frozen at 0.3.0
  while 0.4.0 and 0.4.1 shipped, so both archives claim to be a release from
  July. The root `doi` now carries the concept DOI rather than the previous
  release's version DOI: it resolves to the latest release, it is correct at
  the moment the tag is cut, and it needs no follow-up edit once Zenodo mints
  the archive. Per-release version DOIs stay in `results/RELEASE.md`, where
  they identify a specific set of published numbers.

- Companion-release references name governance-drift-toolkit v0.5.2 and state
  that the seed they describe was produced at v0.5.0 and is byte-identical
  through v0.5.2. Both statements are needed: v0.5.0 is where the numbers came
  from, v0.5.2 is the release the accompanying manuscript cites and the first
  of the three installable from PyPI.

- Docstrings cite the accompanying manuscript's current table numbers. The
  drift-impact coefficients correspond to its Table 1, not Table 4.
- The prior-shift completeness coefficient carries a comment recording that it
  diverges from that table, which records completeness as unchanged under prior
  shift unless label arrival is class-conditional. No reported run instantiates
  `PRIOR_PROBABILITY`; the manuscript discloses the divergence.

## [0.4.1] - 2026-08-02

Zenodo release: [10.5281/zenodo.21762901](https://doi.org/10.5281/zenodo.21762901).

### Fixed

- Re-seed the blind-period simulator from governance-drift-toolkit v0.5.0. The
  seed is the unrounded out-of-sample reference F1 of the base configuration,
  and it moved from 0.1261443347996671 to 0.1256905256905257 when that
  repository began cross-fitting the whole reference pipeline instead of the
  classifier alone. Both values round to 0.126, so the discrepancy was invisible
  at the precision the accompanying manuscript reports and the simulator was
  running on a superseded calibration.

### Notes

- Published checkpoints move in the third decimal. The no-drift day-60 value
  goes from 0.394 to 0.392 and the real-concept value from 0.229 to 0.228; the
  no-drift crossing of 0.5 moves from day 26 to day 25. Orderings are unchanged.
- Results produced against 0.4.0 no longer reproduce.

## [0.4.0] - 2026-07-31

Zenodo release: [10.5281/zenodo.21718533](https://doi.org/10.5281/zenodo.21718533).

### Changed

- Fit median imputation statistics on the reference window and apply them forward in
  `examples/ieee_cis_demo.py`. They were previously fitted on the full 182-day span before the
  temporal split.
- Estimate reference reliability by five-fold cross-fitting within the reference window instead of
  scoring the fitted model on its own training records.
- Seed the blind-period simulator with the cross-fitted reference F1, 0.126, replacing the
  resubstitution value 0.133.
- Renamed `results/ieee_cis_simulator_sensitivity_v32.json` to
  `results/ieee_cis_simulator_sensitivity.json`. The filename no longer encodes a manuscript
  revision; release identity is carried by `results/RELEASE.md` and the Zenodo version DOI.

### Notes

- Published checkpoints changed; results produced against 0.3.0 no longer reproduce. The no-drift
  day-60 checkpoint moves from 0.418 to 0.394, the real-concept checkpoint from 0.242 to 0.229, and
  the no-drift crossing of 0.5 from day 32 to day 26.
- `examples/ieee_cis_demo.py` and `examples/ieee_cis_simulator_sensitivity.py` now report the same
  reference reliability and identical checkpoints.

## [0.3.0] - 2026-07-23

Zenodo release: [10.5281/zenodo.21502099](https://doi.org/10.5281/zenodo.21502099).

### Added

- `examples/ieee_cis_simulator_sensitivity.py`: one-at-a-time sensitivity study over the
  blind-period simulator used by the IEEE-CIS demo, varying the freshness decay constant
  {0.01, 0.02, 0.04} and the reliability gate threshold {0.10, 0.15, 0.20} with drift
  specifications and calibration otherwise unchanged. Separates the conclusions that hold across
  calibrations from those that are threshold-relative.
- `results/`: the published sensitivity output plus a `RELEASE.md` recording release identity,
  environment, and reproduction commands for the results shipped with this tag.

### Changed

- Re-vendored the bundled decision-event schema at v0.3.1 (dereferenceable
  GitHub Pages `$id` and a shared `$defs/boundary_contract`); validation
  semantics and accepted event shapes are unchanged, and the schema
  hash pin is updated to the new bytes.
- Raised the mypy type-checking target to Python 3.12. numpy 2.5 ships stubs
  written with PEP 695 `type` statements, which mypy refuses to parse at an
  older target. Runtime support is unchanged (`requires-python >= 3.11`), and
  3.11 stays covered by the ruff target version and the CI test matrix.

## [0.2.1] - 2026-06-13

Zenodo release: [10.5281/zenodo.20673686](https://doi.org/10.5281/zenodo.20673686).

### Added

- Dependabot configuration for pip dependencies and GitHub Actions.
- Release workflow publishing to PyPI via trusted publishing on tag push.
- Hash-pin test for the bundled decision-event schema so a re-sync from the
  decision-event-schema repository is always an intentional, reviewed change.

## [0.2.0] - 2026-04-09

Zenodo release: [10.5281/zenodo.19479120](https://doi.org/10.5281/zenodo.19479120).

Detailed change notes pending; see GitHub release notes for the interim summary.

## [0.1.2] - 2026-03-28

Zenodo release: [10.5281/zenodo.19270499](https://doi.org/10.5281/zenodo.19270499).

Detailed change notes pending; see GitHub release notes for the interim summary.

## [0.1.1] - 2026-03-27

Zenodo release: [10.5281/zenodo.19245277](https://doi.org/10.5281/zenodo.19245277).

Detailed change notes pending; see GitHub release notes for the interim summary.

## [0.1.0] - 2026-03-26

Initial public release. Zenodo: [10.5281/zenodo.19233931](https://doi.org/10.5281/zenodo.19233931).

### Added

- Core sufficiency scoring: completeness, freshness, reliability, representativeness
- Decision-readiness gate A(t) with configurable thresholds
- Weighted composite score S(t) computation
- Blind period simulator for temporal degradation modeling
- Threshold monitor for sequential alerting
- E-value accumulator (experimental) for sequential hypothesis testing
- DES adapter (`sufficiency.adapters.des`) with JSON Schema validation
- Packaged DES schema resource for wheel distribution
- Domain-specific config factories: `default_config`, `fraud_detection_config`, `credit_scoring_config`
- Benchmark harness with regression comparison (`benchmarks/`)
- 100% test coverage enforcement (208 tests, branch coverage)
- Pre-commit hooks: ruff, mypy strict, markdownlint, yamllint, toml-sort, typos, detect-secrets
- CI pipeline: quality gate, Python 3.11-3.14 matrix, wheel smoke test
- Apache-2.0 license
- CITATION.cff for academic citation
