# EcologicalSensitivity.jl

Pure-Julia, MIT-licensed global sensitivity analysis for ecological modelling and
environmental decision analysis in Julia 1.13, designed for the `ecorecipes` ecosystem.

## Overview

`EcologicalSensitivity.jl` brings together five complementary sensitivity paradigms under a
unified, `Tables.jl`-compatible API cross-validated to machine precision against CRAN R
(`sensitivity`, `sensobol`) and Python (`SALib`, `scipy.stats`):

- **Quasi-Monte Carlo Sobol / Saltelli / Jansen variance decomposition**: pure-Julia
  Gray-code [`sobol_sequence`](@ref) (Joe & Kuo 2010 direction numbers up to 64 dimensions),
  [`saltelli_matrices`](@ref), and [`sobol_indices`](@ref) for first-, total-, and
  second-order indices with bootstrap confidence intervals.
- **Screening, rank, and moment-independent methods**: [`morris_trajectories`](@ref) and
  [`morris_screening`](@ref) with Campolongo et al. (2007) max-spread selection, exact
  [`prcc`](@ref) with Student-$t$ $p$-values and bootstrap CIs, [`borgonovo_delta`](@ref)
  via Silverman KDE, and tie-adjusted [`spearman_cor`](@ref) / [`kendall_tau`](@ref).
- **Correlated-input Shapley effects**: exact closed-form [`linear_gaussian_shapley`](@ref),
  permutation Monte Carlo [`shapley_effects`](@ref), and sample-based
  [`shapley_effects_from_samples`](@ref), preserving $\sum_i \mathrm{Sh}_i = 1$ under
  arbitrary input correlations.
- **Second-order ($V$-vs-$U$) decomposition**: [`mc2d_sensitivity`](@ref) via the optional
  `ExpertElicitation.jl` extension.
- **Sensitivity vs Value-of-Information diagnostics**: [`compare_sensitivity_vs_voi`](@ref)
  via the optional `DecisionAnalysis.jl` extension, explicitly flagging
  [`PriorityInversion`](@ref) pairs, plus provenance audits
  ([`provenance_sensitivity_audit`](@ref)) and resilience-operator sensitivity
  ([`resilience_sensitivity`](@ref), [`record_sensitivity!`](@ref)).
