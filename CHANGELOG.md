# Changelog

All notable changes to `EcologicalSensitivity.jl` are documented in this file.

## [0.1.2] - 2026-12-08

### Added
- **Law-of-Total-Variance support for Rao–Blackwellised stochastic models (`within_variances`):**
  - `sobol_indices` (both matrix/vector and callable overloads) now accepts an optional
    `within_variances` keyword (`nothing`, non-negative scalar, length-`N` / length-`2N`
    vector, `(vA, vB)` tuple, or callable `v(x) -> Real`) representing eliminated conditional
    variance `Var(Y | X)`. Computes the exact unconditional denominator
    `Var(Y) = Var(E[Y | X]) + E[Var(Y | X)]` while keeping Jansen / Saltelli conditional-mean
    numerators intact (and resampling `within_variances` inside bootstrap CIs).
  - `vuc_decomposition` (both 3D array and callable overloads) now accepts `within_variances`
    (`nothing`, non-negative scalar, `(n_v, n_u, n_c)` array, or callable `(v, u, c) -> Real`),
    adding the weighted expectation `E[Var(Y | V, U, C)]` back into the aleatory `V` axis via
    the Law of Total Variance (including when `n_v == 1`).
  - `mc2d_sensitivity` (`ExpertElicitation` extension) now accepts `within_variances`
    (non-negative scalar, `(nsv, nsu)` matrix, length-`nsu` vector, compatible `MCNode`, or
    node `Symbol` on `MCModel`) and restores `E[Var(Y | V, U)]` into `total_variance` and
    `v_variance_share`.
  - Documented across all three docstrings why passing raw Rao–Blackwellised conditional
    expectations without `within_variances` shifts the estimand from `Var(Y)` to
    `Var(E[Y | X])`.

## [0.1.1] - 2026-12-05

- Added three-axis `(V, U, C)` functional ANOVA / 3-player Shapley decomposition
  (`vuc_decomposition`, `vuc_table`) and `decision_flip_attribution`.

## [0.1.0] - 2026-12-04

- Initial release: global sensitivity (Sobol/Saltelli/Jansen, Morris, PRCC, Borgonovo),
  Shapley effects, 2D-MC sensitivity, and sensitivity-vs-VOI diagnostics.
