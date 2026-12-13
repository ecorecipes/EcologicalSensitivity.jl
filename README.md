# EcologicalSensitivity.jl

[![CI](https://github.com/ecorecipes/EcologicalSensitivity.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/EcologicalSensitivity.jl/actions/workflows/CI.yml)
[![Docs](https://github.com/ecorecipes/EcologicalSensitivity.jl/actions/workflows/Documentation.yml/badge.svg)](https://ecorecipes.github.io/EcologicalSensitivity.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure-Julia, MIT-licensed global sensitivity analysis for ecological modelling and environmental decision support in Julia 1.13, designed for the `ecorecipes` ecosystem and cross-validated to machine precision against CRAN R (`sensitivity`, `sensobol`) and Python (`SALib`, `scipy.stats`).

## Capabilities

- **Quasi-Monte Carlo Sobol / Saltelli / Jansen Variance Decomposition** (`sobol_sequence`, `saltelli_matrices`, `sobol_indices`):
  - Pure-Julia Gray-code Sobol low-discrepancy sequence using Joe & Kuo (2010) direction numbers up to 64 dimensions (supporting QMC Saltelli designs up to 32 parameters).
  - First-order ($S_i$), total-order ($S_{Ti}$), and second-order ($S_{ij}$) estimators with percentile bootstrap confidence intervals matching `sensobol` (`:jansen`), `SALib.analyze.sobol` (`:saltelli`), and `sensitivity::soboljansen` (`:soboljansen`).
  - Built-in analytical benchmarks (`ishigami`, `ishigami_exact`, `sobol_g`, `sobol_g_exact`).
- **Screening, Rank & Moment-Independent Sensitivity**:
  - **Morris Elementary Effects** (`morris_trajectories`, `morris_screening`): one-at-a-time trajectories with Campolongo et al. (2007) max-spread trajectory selection ($\mu_i, \mu_i^*, \sigma_i, \sigma_i / \mu_i^*$).
  - **Partial Rank Correlation Coefficients** (`prcc`): exact Spearman rank partial correlation via precision-matrix inversion with column-pivoted QR fallback, exact Student-$t$ $p$-values ($\text{df} = n - d - 1$), and optional bootstrap CIs.
  - **Borgonovo $\delta$ Moment-Independent Sensitivity** (`borgonovo_delta`): Plischke et al. (2013) equal-frequency binning with Silverman Gaussian KDE.
  - Tie-adjusted rank correlations (`spearman_cor`, `kendall_tau`).
- **Shapley Effects for Correlated Inputs**:
  - Closed-form analytical correlated Gaussian Shapley effects (`linear_gaussian_shapley`), exact and random permutation Monte Carlo (`shapley_effects`, `gaussian_conditional_sampler`), and sample-based nonparametric $k$-NN / Gaussian estimators (`shapley_effects_from_samples`).
  - Satisfies the exact efficiency identity $\sum_{i=1}^d \mathrm{Sh}_i = 1$ under arbitrary input correlation.
- **Three-Axis $(V, U, C)$ Variance and Shapley Decomposition**:
  - Exact weighted 3-way functional ANOVA and 3-player Shapley decomposition (`vuc_decomposition`, `ThreeAxisDecompositionResult`, `vuc_table`) separating aleatory variability ($V$), epistemic/technical uncertainty ($U$), and normative/conceptual contestation ($C$) per Newman & Peres-Neto (2026, *Ecological Monographs*, `10.1002/ecm.70098`).
  - Satisfies exact orthogonality $V_{\mathrm{tot}} = V_V + V_U + V_C + V_{VU} + V_{VC} + V_{UC} + V_{VUC}$, Shapley efficiency $\phi_V + \phi_U + \phi_C = 1$, and $0 \le S_i \le \phi_i \le S_{Ti} \le 1$.
- **Optional Weak-Dependency Extensions**:
  - `ExpertElicitation.jl`: `mc2d_sensitivity` separating aleatory variability ($V$) and epistemic uncertainty ($U$) sensitivity alongside the exact Law of Total Variance partition.
  - `DecisionAnalysis.jl`: `compare_sensitivity_vs_voi` pairing `|Spearman r|`, `PRCC`, and `Shapley` with continuous epistemic `EVPPI`, `EVPPI % of EVPI`, Kendall's $\tau_b$, and explicit `PriorityInversion` detection; and `decision_flip_attribution` attributing Gini–Simpson optimal-action disagreement across a `ConceptionSet` between empirical state uncertainty and normative conceptualisation via exact 2-player Shapley decomposition.
  - `ModelProvenance.jl`: `provenance_bounds` and `provenance_sensitivity_audit` flagging high-sensitivity non-empirical parameters.
  - `ResilienceCore.jl`: `resilience_sensitivity` and `record_sensitivity!` for dynamical-resilience operators and derivation ledgers.

## Quick Start

```julia
using EcologicalSensitivity

bounds = (; x1 = (-pi, pi), x2 = (-pi, pi), x3 = (-pi, pi))
res = sobol_indices(ishigami, bounds; N = 4096, estimator = :jansen, second_order = true)
mor = morris_screening(ishigami, bounds; n_trajectories = 30, n_levels = 6)

# Exact correlated Gaussian Shapley effects (sum identically to 1.0)
Sigma = [1.0 0.0 0.0; 0.0 1.0 0.85; 0.0 0.85 1.0]
sh = linear_gaussian_shapley([1.0, 1.2, 0.8], Sigma; names = [:habitat, :temp, :oxygen])
```

## Cross-Language Parity Verification

`validation/parity_salib_r.jl` and `validation/parity_vuc_python.jl` execute live parity checks on identical sample matrices and tensors against Python `SALib 1.6.0` + `scipy 1.18.1` + `numpy` and CRAN R `sensitivity 1.31.0` + `sensobol 1.2.0`:

| Check | Reference | Max $|\Delta|$ |
|:--|:--|--:|
| `sobol_sequence` (64D, `skip=0` & `skip=15`) | `scipy.stats.qmc.Sobol` | `0.0` |
| `sobol_indices(:saltelli)` ($S_1, S_T, S_2$) | `SALib.analyze.sobol` | `< 7e-16` |
| `sobol_indices(:jansen)` ($S_1, S_T$) | R `sensobol::sobol_indices` | `< 1.2e-15` |
| `sobol_indices(:soboljansen)` ($S_1, S_T$) | R `sensitivity::soboljansen` | `< 1.4e-16` |
| `morris_screening` (`:unit_delta` & `:exact_step`) | `SALib.analyze.morris` & R `sensitivity::morris` | `< 6e-16` |
| `prcc` | R `sensitivity::pcc(..., rank=TRUE)` | `< 6e-16` |
| `borgonovo_delta` | `SALib.analyze.delta.calc_delta` | `< 6e-17` |
| `shapley_effects` ($Sh, S_1, S_T$) | R `sensitivity::shapleyPermEx` | `< 4e-16` |
| `linear_gaussian_shapley` (3D, $\rho = 0.85$) | Analytical Owen & Prieur (2017) / Iooss & Prieur (2019) | `< 1.2e-16` |
| `vuc_decomposition` ($V_{\mathrm{tot}}, S_1, S_T, \phi$, interactions) | Python `numpy` (`3!` perms) & `scipy` Gauss–Hermite | `< 9e-16` |
| `decision_flip_attribution` (Gini–Simpson & 2-player Shapley) | Python `numpy` cooperative game | `< 1.2e-16` |

## Tutorials

1. [Global Variance-Based Sensitivity, Morris Screening, and Shapley Effects Under Correlated Ecological Inputs](vignettes/01_sobol_morris_and_correlated_shapley/01_sobol_morris_and_correlated_shapley.md)
2. [Second-Order (V-vs-U) Sensitivity Decomposition](vignettes/02_second_order_v_vs_u_sensitivity/02_second_order_v_vs_u_sensitivity.md)
3. [Why Sensitivity Analysis Is Not Research Prioritisation](vignettes/03_sensitivity_is_not_research_priority/03_sensitivity_is_not_research_priority.md)

## Licence

MIT Licence — see [LICENSE](LICENSE).
