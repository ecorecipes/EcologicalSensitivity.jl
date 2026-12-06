"""
    EcologicalSensitivity

Pure-Julia, MIT-licensed global sensitivity analysis for ecological and environmental
decision models in Julia 1.13, designed for the `ecorecipes` ecosystem and cross-validated
against CRAN R (`sensitivity`, `sensobol`) and Python (`SALib`, `scipy.stats`).

Provides:
- **Quasi-Monte Carlo Sobol / Saltelli / Jansen Global Sensitivity**: Gray-code Joe & Kuo
  (2010) low-discrepancy Sobol generator ([`sobol_sequence`](@ref)), Saltelli sampling
  matrices ([`SaltelliDesign`](@ref), [`saltelli_matrices`](@ref)), first-, total-, and
  second-order variance-based indices with bootstrap confidence intervals
  ([`SobolResult`](@ref), [`sobol_indices`](@ref)), and analytical benchmarks
  ([`ishigami`](@ref), [`ishigami_exact`](@ref), [`sobol_g`](@ref),
  [`sobol_g_exact`](@ref)).
- **Screening, Rank & Moment-Independent Sensitivity**: Morris elementary effects with
  Campolongo et al. (2007) max-spread trajectory selection ([`MorrisDesign`](@ref),
  [`morris_trajectories`](@ref), [`MorrisResult`](@ref), [`morris_screening`](@ref)),
  Partial Rank Correlation Coefficients with exact Student-`t` p-values and bootstrap CIs
  ([`PRCCResult`](@ref), [`prcc`](@ref)), Borgonovo ``\\delta`` moment-independent
  density-shift sensitivity ([`BorgonovoResult`](@ref), [`borgonovo_delta`](@ref)), and
  tie-adjusted rank correlations ([`spearman_cor`](@ref), [`kendall_tau`](@ref)).
- **Shapley Effects for Correlated Inputs**: exact and random permutation Shapley effects
  ([`ShapleyResult`](@ref), [`shapley_effects`](@ref)), closed-form analytical correlated
  Gaussian Shapley effects ([`linear_gaussian_shapley`](@ref)), conditional Gaussian
  sampling ([`gaussian_conditional_sampler`](@ref)), and sample-based `k`-NN / Gaussian
  Shapley attribution ([`shapley_effects_from_samples`](@ref)).
- **Three-Axis ``(V, U, C)`` Variance & Shapley Decomposition**: exact weighted 3-way
  functional ANOVA and 3-player Shapley attribution separating aleatory variability (`V`),
  epistemic uncertainty (`U`), and normative/conceptual contestation (`C`)
  ([`ThreeAxisDecompositionResult`](@ref), [`vuc_decomposition`](@ref),
  [`vuc_table`](@ref); Newman & Peres-Neto 2026).
- **Optional Weak-Dependency Extensions**:
  - `ExpertElicitation`: second-order (`V`-vs-`U`) sensitivity decomposition
    ([`MC2DSensitivityResult`](@ref), [`mc2d_sensitivity`](@ref)).
  - `DecisionAnalysis`: side-by-side sensitivity-vs-VOI diagnostics and priority-inversion
    detection ([`PriorityInversion`](@ref), [`SensitivityVOIRow`](@ref),
    [`SensitivityVOIComparison`](@ref), [`compare_sensitivity_vs_voi`](@ref)), and exact
    epistemic-vs-normative decision-flip attribution over `ConceptionSet`s
    ([`DecisionFlipAttribution`](@ref), [`decision_flip_attribution`](@ref)).
  - `ModelProvenance`: provenance-driven sensitivity bounds and non-empirical sensitivity
    audits ([`ProvenanceSensitivityRow`](@ref), [`ProvenanceSensitivityAudit`](@ref),
    [`provenance_bounds`](@ref), [`provenance_sensitivity_audit`](@ref)).
  - `ResilienceCore`: global sensitivity of dynamical-resilience operators and derivation
    ledger logging ([`resilience_sensitivity`](@ref), [`record_sensitivity!`](@ref)).
"""
module EcologicalSensitivity

using Distributions: Distributions
using EcologicalInterfaces: EcologicalInterfaces
using LinearAlgebra: LinearAlgebra, Symmetric
using Random: Random, AbstractRNG, Xoshiro
using Statistics: Statistics
using Tables: Tables

# Exceptions
export EcologicalSensitivityError, SensitivityValidationError,
    MissingSensitivityExtensionError

# Quasi-Monte Carlo Sobol, Saltelli / Jansen indices & analytical benchmarks
export sobol_sequence, SaltelliDesign, saltelli_matrices, SobolResult, sobol_indices
export ishigami, ishigami_exact, sobol_g, sobol_g_exact

# Screening, rank, and moment-independent sensitivity
export spearman_cor, kendall_tau
export MorrisDesign, morris_trajectories, MorrisResult, morris_screening
export PRCCResult, prcc
export BorgonovoResult, borgonovo_delta

# Correlated-input Shapley effects
export ShapleyResult, linear_gaussian_shapley, gaussian_conditional_sampler,
    shapley_effects, shapley_effects_from_samples

# Three-axis (V, U, C) functional ANOVA and Shapley decomposition
export ThreeAxisDecompositionResult, vuc_decomposition, vuc_table

# Weak-dependency extension result types and entry points
export MC2DSensitivityResult, mc2d_sensitivity
export PriorityInversion, SensitivityVOIRow, SensitivityVOIComparison,
    compare_sensitivity_vs_voi, DecisionFlipAttribution, decision_flip_attribution
export ProvenanceSensitivityRow, ProvenanceSensitivityAudit,
    provenance_bounds, provenance_sensitivity_audit
export resilience_sensitivity, record_sensitivity!

include("errors.jl")
include("sobol.jl")
include("screening_and_rank.jl")
include("shapley.jl")
include("vuc.jl")
include("extensions.jl")

end # module EcologicalSensitivity
