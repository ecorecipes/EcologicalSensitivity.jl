# User Guide

## Choosing a Sensitivity Method

| Ecological Modelling Context | Recommended Function | Key Output |
|:--|:--|:--|
| Many parameters ($d = 10\text{--}50$), expensive simulator | [`morris_screening`](@ref) | $\mu_i, \mu_i^*, \sigma_i, \sigma_i / \mu_i^*$ |
| Independent parameters, nonlinear interactions | [`sobol_indices`](@ref) | $S_i, S_{Ti}, S_{ij}$ + bootstrap CIs |
| Fixed Monte Carlo sample, monotonic signed trends | [`prcc`](@ref) | Partial rank correlation + exact $p$-value |
| Skewed / multimodal outcomes, tail shifts | [`borgonovo_delta`](@ref) | Moment-independent density shift $\delta_i$ |
| Strongly correlated inputs (trade-offs, climate) | [`shapley_effects`](@ref), [`linear_gaussian_shapley`](@ref), [`shapley_effects_from_samples`](@ref) | Additive shares $\sum_i \mathrm{Sh}_i = 1$ |
| Separate aleatory variability ($V$) vs epistemic uncertainty ($U$) | [`mc2d_sensitivity`](@ref) (`ExpertElicitation`) | Law of Total Variance + $V$/$U$ PRCC or Shapley |
| Research prioritisation for management decisions | [`compare_sensitivity_vs_voi`](@ref) (`DecisionAnalysis`) | Sensitivity vs EVPPI, Kendall $\tau_b$, priority inversions |
| Evidence-grade auditing of sensitive assumptions | [`provenance_bounds`](@ref), [`provenance_sensitivity_audit`](@ref) (`ModelProvenance`) | Flagged non-empirical high-sensitivity parameters |
| Dynamical stability operators | [`resilience_sensitivity`](@ref), [`record_sensitivity!`](@ref) (`ResilienceCore`) | Sobol / Morris of stability metrics + ledger events |

## Estimator Conventions and Cross-Language Parity

[`sobol_indices`](@ref) explicitly distinguishes three finite-sample conventions:

- `estimator = :jansen` (default): pooled sample variance (`2N - 1` denominator) and
  `1 / (2N)` squared differences, matching CRAN `sensobol::sobol_indices(first="jansen", total="jansen")`.
- `estimator = :saltelli`: Sobol et al. (2007) grand-mean centering with pooled population
  variance (`2N` denominator), matching Python `SALib.analyze.sobol`.
- `estimator = :soboljansen`: unpooled `var(yA)` and `1 / (2N - 1)` squared differences,
  matching CRAN `sensitivity::soboljansen`.

Similarly, [`morris_screening`](@ref) supports both `:unit_delta` (matching
`SALib.analyze.morris(..., scaled=False)`) and `:exact_step` (matching
`sensitivity::morris(..., scale=FALSE)`).

## Tables.jl Integration

[`SobolResult`](@ref), [`MorrisResult`](@ref), [`PRCCResult`](@ref),
[`BorgonovoResult`](@ref), [`ShapleyResult`](@ref), [`MC2DSensitivityResult`](@ref),
[`SensitivityVOIComparison`](@ref), and [`ProvenanceSensitivityAudit`](@ref) all implement
the `Tables.jl` row and column interfaces (`Tables.rows`, `Tables.columns`, `Tables.schema`).
