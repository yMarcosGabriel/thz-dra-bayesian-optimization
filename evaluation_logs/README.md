# Supplementary evaluation records

The complete evaluation archive is distributed separately as `OQE_evaluation_logs_verified.zip` alongside the manuscript submission. This directory documents its scope; it does not contain the raw HFSS histories.

## Contents of the companion archive

- Six primary Bayesian-optimization campaigns, one for each combination of 10/11 THz and relative permittivity 8/9/10.
- Sixty baseline runs: BO, random search and differential evolution, with ten seeds per method for each of two targets (10 THz, εr = 9; 11 THz, εr = 9).
- Aggregate convergence histories and descriptive statistics for the ten-seed baseline experiments.
- Per-campaign parameter JSON files, software environment records, solver settings and execution logs.
- A SHA-256 manifest for integrity checks.

## Primary campaign evaluation counts

| Target | Relative permittivity | Recorded evaluations |
|---|---:|---:|
| 10 THz | 8 | 88 |
| 10 THz | 9 | 79 |
| 10 THz | 10 | 71 |
| 11 THz | 8 | 75 |
| 11 THz | 9 | 72 |
| 11 THz | 10 | 77 |

The raw histories include rejected evaluations. These totals are not the common evaluation horizon used in the separate baseline comparison.

## Baseline comparison

For each target, the archive contains ten runs per method. Random-search and differential-evolution histories have 72 evaluations per seed. BO histories vary between 45–51 evaluations at 10 THz and 45–50 at 11 THz. The common-horizon comparison is a separate analysis; raw histories have not been artificially truncated.

## Reproducibility

The archive excludes proprietary HFSS `.aedt` projects and binary solver result directories. Re-running the electromagnetic evaluations requires a compatible project, Ansys Electronics Desktop/HFSS installation and valid license. The public implementation and execution instructions are available in the repository root.
