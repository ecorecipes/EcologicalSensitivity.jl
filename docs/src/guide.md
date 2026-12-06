# User Guide

## Choosing a Sensitivity Method

| Ecological Modelling Context | Recommended Function | Key Output |
|:--|:--|:--|
| Many parameters ($d = 10\text{--}50$), expensive simulator | [`morris_screening`](@ref) | $\mu_i, \mu_i^*, \sigma_i, \sigma_i / \mu_i^*$ |
| Independent parameters, nonlinear interactions | [`sobol_indices`](@ref) | $S_i, S_{Ti}, S_{ij}$ + bootstrap CIs |
| Fixed Monte Carlo sample, monotonic signed trends | [`prcc`](@ref) | Partial rank correlation + exact $p$-value |
| Skewed / multimodal outcomes, tail shifts | [`borgonovo_delta`](@ref) | Moment-independent density shift $\delta_i$ |
| Strongly correlated inputs (trade-offs, climate) | [`shapley_effects`](@ref), [`linear_gaussian_shapley`](@ref), [`shapley_effects_from_samples`](@ref) | Additive shares $\sum_i \mathrm{Sh}_i = 1$ |
| Separate aleatory ($V$), epistemic ($U$), and normative/conceptual ($C$) variance | [`vuc_decomposition`](@ref), [`vuc_table`](@ref) | Exact 3-way functional ANOVA + 3-player Shapley $(\phi_V, \phi_U, \phi_C)$ |
| Separate aleatory variability ($V$) vs epistemic uncertainty ($U$) in 2D-MC | [`mc2d_sensitivity`](@ref) (`ExpertElicitation`) | Law of Total Variance + $V$/$U$ PRCC or Shapley |
| Research prioritisation for management decisions | [`compare_sensitivity_vs_voi`](@ref) (`DecisionAnalysis`) | Sensitivity vs EVPPI, Kendall $\tau_b$, priority inversions |
| Attribute optimal-action flips across rival conceptions | [`decision_flip_attribution`](@ref) (`DecisionAnalysis`) | Gini–Simpson disagreement + epistemic vs normative Shapley shares |
| Evidence-grade auditing of sensitive assumptions | [`provenance_bounds`](@ref), [`provenance_sensitivity_audit`](@ref) (`ModelProvenance`) | Flagged non-empirical high-sensitivity parameters |
| Dynamical stability operators | [`resilience_sensitivity`](@ref), [`record_sensitivity!`](@ref) (`ResilienceCore`) | Sobol / Morris of stability metrics + ledger events |

## Three-Axis $(V, U, C)$ Decomposition and Decision-Flip Attribution

Classical ecological sensitivity analysis treats uncertainty along a single axis, or at
most separates aleatory variability ($V$) from epistemic uncertainty ($U$). Following
Newman & Peres-Neto (2026, *Ecological Monographs*, `10.1002/ecm.70098`), ecological
assessments also depend on a third axis—normative/conceptual contestation ($C$) across
rival value frames, diversity metrics, or representational transforms:

- [`vuc_decomposition`](@ref) performs an exact weighted 3-way functional ANOVA on a full
  $(n_v, n_u, n_c)$ factorial outcome tensor (or via a callable `f(v, u, c)`), partitioning
  total variance without Monte Carlo resampling noise into all seven orthogonal components
  $V_V, V_U, V_C, V_{VU}, V_{VC}, V_{UC}, V_{VUC}$ and exact 3-player Shapley shares
  $\phi_V + \phi_U + \phi_C = 1$. In contrast to a one-sided Law of Total Variance split
  (which absorbs $V_{VU}$ into $\mathbb{E}_U[\mathrm{Var}_V(Y \mid U)]$), the Shapley
  partition allocates every two-way and three-way interaction symmetrically across its
  participating axes, directly separating `aleatory_share` ($\phi_V$),
  `data_reducible_share` ($\phi_U$), and `normative_share` ($\phi_C$).
- [`decision_flip_attribution`](@ref) extends this separation from scalar outcome variance
  to discrete management decisions over a `DecisionAnalysis.ConceptionSet`, decomposing the
  Gini–Simpson optimal-action disagreement $1 - \sum_a P(a^*(\theta, c) = a)^2$ via exact
  2-player Shapley attribution into `epistemic_flip_share` and `normative_flip_share`
  alongside `post_info_consensus_prob` and `contestation_regime` from
  `DecisionAnalysis.conception_audit`.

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
[`BorgonovoResult`](@ref), [`ShapleyResult`](@ref), [`ThreeAxisDecompositionResult`](@ref)
(via [`vuc_table`](@ref)), [`MC2DSensitivityResult`](@ref),
[`SensitivityVOIComparison`](@ref), [`DecisionFlipAttribution`](@ref), and
[`ProvenanceSensitivityAudit`](@ref) all implement the `Tables.jl` row and column
interfaces (`Tables.rows`, `Tables.columns`, `Tables.schema`).
