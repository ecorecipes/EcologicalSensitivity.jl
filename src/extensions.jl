# Shared result types and zero-overwrite weak-dependency extension stubs for:
# - ExpertElicitation.jl: second-order (V-vs-U) sensitivity decomposition
# - DecisionAnalysis.jl: side-by-side sensitivity-vs-VOI priority-inversion diagnostics
# - ModelProvenance.jl: provenance-linked sensitivity bounds and evidence-grade audits
# - ResilienceCore.jl: resilience-operator sensitivity and derivation ledger recording

# ==============================================================================
# 1. Second-Order (V-vs-U) Sensitivity Result (`ExpertElicitation` extension)
# ==============================================================================

"""
    MC2DSensitivityResult

Two-dimensional (second-order) Monte Carlo sensitivity decomposition separating aleatory
variability (`:V`) drivers from epistemic uncertainty (`:U`) drivers, returned by
[`mc2d_sensitivity`](@ref). Implements the `Tables.jl` row and column interfaces.

# Fields
- `method::Symbol`: `:prcc`, `:spearman`, or `:shapley`.
- `v_names::Vector{Symbol}`: aleatory variability (`:V` / `:VU`) input names.
- `u_names::Vector{Symbol}`: epistemic uncertainty (`:U` / `:VU`) input names.
- `v_scores::Vector{Float64}`: median variability-axis sensitivity across `U` replicates.
- `v_lower::Vector{Float64}`, `v_upper::Vector{Float64}`: `lim` epistemic uncertainty
  interval of each variability-axis sensitivity score across `U` replicates.
- `u_scores::Vector{Float64}`: epistemic-axis sensitivity scores against the `V`-collapsed
  output summary statistic.
- `v_variance_share::Float64`: Law of Total Variance aleatory share
  ``\\mathbb{E}_U[\\mathrm{Var}_V(Y \\mid U)] / \\mathrm{Var}(Y)``.
- `u_variance_share::Float64`: Law of Total Variance epistemic share
  ``\\mathrm{Var}_U(\\mathbb{E}_V[Y \\mid U]) / \\mathrm{Var}(Y)``.
- `total_variance::Float64`: total variance across all `(v, u)` cells.
- `u_result::Union{Nothing, PRCCResult, ShapleyResult}`: full epistemic-axis sensitivity
  result object (when `method` is `:prcc` or `:shapley`).
- `stat::Symbol`: `V`-collapse statistic used for the epistemic axis (`:mean`, `:median`,
  or `:quantile`).
- `lim::Tuple{Float64, Float64}`: credible interval bounds for `V`-axis scores across `U`.
"""
struct MC2DSensitivityResult
    method::Symbol
    v_names::Vector{Symbol}
    u_names::Vector{Symbol}
    v_scores::Vector{Float64}
    v_lower::Vector{Float64}
    v_upper::Vector{Float64}
    u_scores::Vector{Float64}
    v_variance_share::Float64
    u_variance_share::Float64
    total_variance::Float64
    u_result::Union{Nothing, PRCCResult, ShapleyResult}
    stat::Symbol
    lim::Tuple{Float64, Float64}
end

Base.length(r::MC2DSensitivityResult) = length(r.v_names) + length(r.u_names)

function Base.show(io::IO, r::MC2DSensitivityResult)
    print(
        io, "MC2DSensitivityResult(method=:", r.method,
        ", n_v=", length(r.v_names), ", n_u=", length(r.u_names),
        ", V_share=", round(100.0 * r.v_variance_share; digits = 1), "%",
        ", U_share=", round(100.0 * r.u_variance_share; digits = 1), "%)"
    )
    return nothing
end

const _MC2D_COLS = (
    :parameter, :dimension, :score, :abs_score, :lower, :upper, :axis_variance_share,
)
const _MC2D_TYPES = (
    Symbol, Symbol, Float64, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{MC2DSensitivityResult}) = true
Tables.rowaccess(::Type{MC2DSensitivityResult}) = true
Tables.columnaccess(::Type{MC2DSensitivityResult}) = true
Tables.schema(::MC2DSensitivityResult) = Tables.Schema(_MC2D_COLS, _MC2D_TYPES)

function Tables.columns(r::MC2DSensitivityResult)
    nv = length(r.v_names)
    nu = length(r.u_names)
    n = nv + nu
    params = Vector{Symbol}(undef, n)
    dims = Vector{Symbol}(undef, n)
    scores = Vector{Float64}(undef, n)
    abs_scores = Vector{Float64}(undef, n)
    lowers = Vector{Float64}(undef, n)
    uppers = Vector{Float64}(undef, n)
    shares = Vector{Float64}(undef, n)
    for i in 1:nv
        params[i] = r.v_names[i]
        dims[i] = :V
        scores[i] = r.v_scores[i]
        abs_scores[i] = abs(r.v_scores[i])
        lowers[i] = r.v_lower[i]
        uppers[i] = r.v_upper[i]
        shares[i] = r.v_variance_share
    end
    for j in 1:nu
        idx = nv + j
        params[idx] = r.u_names[j]
        dims[idx] = :U
        scores[idx] = r.u_scores[j]
        abs_scores[idx] = abs(r.u_scores[j])
        lowers[idx] = r.u_scores[j]
        uppers[idx] = r.u_scores[j]
        shares[idx] = r.u_variance_share
    end
    return NamedTuple{_MC2D_COLS}((params, dims, scores, abs_scores, lowers, uppers, shares))
end

function Tables.rows(r::MC2DSensitivityResult)
    cols = Tables.columns(r)
    n = length(r)
    out = Vector{NamedTuple{_MC2D_COLS, Tuple{_MC2D_TYPES...}}}(undef, n)
    @inbounds for i in 1:n
        out[i] = NamedTuple{_MC2D_COLS}(
            (
                cols.parameter[i], cols.dimension[i], cols.score[i], cols.abs_score[i],
                cols.lower[i], cols.upper[i], cols.axis_variance_share[i],
            )
        )
    end
    return out
end

# ==============================================================================
# 2. Sensitivity-vs-VOI Diagnostic Types (`DecisionAnalysis` extension)
# ==============================================================================

"""
    PriorityInversion

Explicit record of a sensitivity-versus-VOI priority inversion detected by
[`compare_sensitivity_vs_voi`](@ref), where parameter `higher_sensitivity` has strictly
larger sensitivity than `higher_voi` while `higher_voi` has strictly larger Expected Value
of Partial Perfect Information (EVPPI).

# Fields
- `higher_sensitivity::Symbol`: parameter ranked higher by sensitivity analysis.
- `higher_voi::Symbol`: parameter ranked higher by epistemic EVPPI.
- `sens_metric::Symbol`: sensitivity metric compared (`:abs_spearman`, `:abs_prcc`, or
  `:shapley`).
- `sens_diff::Float64`: positive sensitivity difference (`sens(higher_sensitivity) - sens(higher_voi)`).
- `evppi_diff::Float64`: positive EVPPI difference (`evppi(higher_voi) - evppi(higher_sensitivity)`).
- `kind::Symbol`: `:aleatory_vs_epistemic` (irreducible variability vs reducible
  uncertainty), `:high_sens_zero_voi` (high-sensitivity epistemic parameter with zero VOI),
  or `:epistemic_rank_reversal` (two positive-VOI epistemic parameters with reversed order).
"""
struct PriorityInversion
    higher_sensitivity::Symbol
    higher_voi::Symbol
    sens_metric::Symbol
    sens_diff::Float64
    evppi_diff::Float64
    kind::Symbol
end

function Base.show(io::IO, inv::PriorityInversion)
    print(
        io, "PriorityInversion(:", inv.higher_sensitivity, " [higher ", inv.sens_metric,
        "] vs :", inv.higher_voi, " [higher EVPPI], kind=:", inv.kind,
        ", Δsens=", round(inv.sens_diff; digits = 3),
        ", ΔEVPPI=", round(inv.evppi_diff; sigdigits = 4), ")"
    )
    return nothing
end

"""
    SensitivityVOIRow

Single-parameter diagnostic row inside [`SensitivityVOIComparison`](@ref), pairing global
sensitivity metrics (`abs_spearman`, `spearman`, `prcc`, `shapley`) with continuous
epistemic `evppi`, `evppi_se`, `evppi_pct_of_evpi`, and explicit ranking comparison
(`sensitivity_rank`, `voi_rank`, `rank_shift = sensitivity_rank - voi_rank`).
"""
struct SensitivityVOIRow
    parameter::Symbol
    dimension::Symbol
    abs_spearman::Float64
    spearman::Float64
    prcc::Float64
    shapley::Float64
    evppi::Float64
    evppi_se::Float64
    evppi_pct_of_evpi::Float64
    sensitivity_rank::Int
    voi_rank::Int
    rank_shift::Int
end

"""
    SensitivityVOIComparison

Side-by-side comparison of global sensitivity metrics (`|Spearman r|`, `PRCC`, `Shapley`)
against continuous epistemic Expected Value of Partial Perfect Information (`EVPPI`) and
`EVPPI % of EVPI`, returned by [`compare_sensitivity_vs_voi`](@ref). Implements the
`Tables.jl` row and column interfaces over `rows`.

# Fields
- `evpi::Float64`, `evpi_se::Float64`: overall epistemic EVPI and its Monte Carlo SE.
- `voi_method::Symbol`: `DecisionAnalysis.jl` EVPPI estimator name.
- `sensitivity_metric::Symbol`: sensitivity metric used to define `sensitivity_rank` and
  `priority_inversions` (`:abs_spearman`, `:abs_prcc`, or `:shapley`).
- `kendall_tau::Float64`: Kendall ``\\tau_b`` rank correlation between the primary
  sensitivity metric and `EVPPI`.
- `kendall_tau_spearman::Float64`: Kendall ``\\tau_b`` between `|Spearman r|` and `EVPPI`.
- `kendall_tau_prcc::Float64`: Kendall ``\\tau_b`` between `|PRCC|` and `EVPPI`.
- `kendall_tau_shapley::Float64`: Kendall ``\\tau_b`` between `Shapley` and `EVPPI`.
- `rows::Vector{SensitivityVOIRow}`: per-parameter diagnostic rows sorted by `voi_rank`.
- `priority_inversions::Vector{PriorityInversion}`: all detected priority-inversion pairs.
- `has_priority_inversion::Bool`: `true` iff `!isempty(priority_inversions)`.
"""
struct SensitivityVOIComparison
    evpi::Float64
    evpi_se::Float64
    voi_method::Symbol
    sensitivity_metric::Symbol
    kendall_tau::Float64
    kendall_tau_spearman::Float64
    kendall_tau_prcc::Float64
    kendall_tau_shapley::Float64
    rows::Vector{SensitivityVOIRow}
    priority_inversions::Vector{PriorityInversion}
    has_priority_inversion::Bool
end

Base.length(c::SensitivityVOIComparison) = length(c.rows)

function Base.show(io::IO, c::SensitivityVOIComparison)
    print(
        io, "SensitivityVOIComparison(n=", length(c.rows),
        ", EVPI=", round(c.evpi; sigdigits = 4),
        ", τ(", c.sensitivity_metric, ", EVPPI)=", round(c.kendall_tau; digits = 3),
        ", inversions=", length(c.priority_inversions), ")"
    )
    return nothing
end

const _SENS_VOI_COLS = (
    :parameter, :dimension, :abs_spearman, :spearman, :prcc, :shapley,
    :evppi, :evppi_se, :evppi_pct_of_evpi, :sensitivity_rank, :voi_rank, :rank_shift,
)
const _SENS_VOI_TYPES = (
    Symbol, Symbol, Float64, Float64, Float64, Float64,
    Float64, Float64, Float64, Int, Int, Int,
)

Tables.istable(::Type{SensitivityVOIComparison}) = true
Tables.rowaccess(::Type{SensitivityVOIComparison}) = true
Tables.columnaccess(::Type{SensitivityVOIComparison}) = true
Tables.schema(::SensitivityVOIComparison) = Tables.Schema(_SENS_VOI_COLS, _SENS_VOI_TYPES)

function Tables.columns(c::SensitivityVOIComparison)
    n = length(c.rows)
    params = Vector{Symbol}(undef, n)
    dims = Vector{Symbol}(undef, n)
    abs_sp = Vector{Float64}(undef, n)
    sp = Vector{Float64}(undef, n)
    pr = Vector{Float64}(undef, n)
    sh = Vector{Float64}(undef, n)
    ev = Vector{Float64}(undef, n)
    ev_se = Vector{Float64}(undef, n)
    ev_pct = Vector{Float64}(undef, n)
    sr = Vector{Int}(undef, n)
    vr = Vector{Int}(undef, n)
    rs = Vector{Int}(undef, n)
    @inbounds for (i, r) in enumerate(c.rows)
        params[i] = r.parameter
        dims[i] = r.dimension
        abs_sp[i] = r.abs_spearman
        sp[i] = r.spearman
        pr[i] = r.prcc
        sh[i] = r.shapley
        ev[i] = r.evppi
        ev_se[i] = r.evppi_se
        ev_pct[i] = r.evppi_pct_of_evpi
        sr[i] = r.sensitivity_rank
        vr[i] = r.voi_rank
        rs[i] = r.rank_shift
    end
    return NamedTuple{_SENS_VOI_COLS}(
        (params, dims, abs_sp, sp, pr, sh, ev, ev_se, ev_pct, sr, vr, rs)
    )
end

function Tables.rows(c::SensitivityVOIComparison)
    n = length(c.rows)
    out = Vector{NamedTuple{_SENS_VOI_COLS, Tuple{_SENS_VOI_TYPES...}}}(undef, n)
    @inbounds for (i, r) in enumerate(c.rows)
        out[i] = NamedTuple{_SENS_VOI_COLS}(
            (
                r.parameter, r.dimension, r.abs_spearman, r.spearman, r.prcc, r.shapley,
                r.evppi, r.evppi_se, r.evppi_pct_of_evpi,
                r.sensitivity_rank, r.voi_rank, r.rank_shift,
            )
        )
    end
    return out
end

"""
    DecisionFlipAttribution

Exact categorical-variance and 2-player Shapley attribution of optimal-action disagreement
across empirical state uncertainty (``\\theta``) and conceptual/normative pluralism
(``c \\in \\mathcal{C}``), returned by [`decision_flip_attribution`](@ref). Implements the
`Tables.jl` row and column interfaces.

Viewing the optimal action map ``a^*(\\theta, c)`` via one-hot action indicators on the
product space ``\\Theta \\times \\mathcal{C}`` with distribution ``p \\otimes w``, the
total categorical variance equals the Gini–Simpson disagreement probability that two
independently drawn ``(\\theta, c)`` pairs select different optimal actions:

```math
V_{\\mathrm{tot}} = 1 - \\sum_{a \\in \\mathcal{A}} P\\bigl(a^*(\\theta, c) = a\\bigr)^2
= V_\\theta + V_c + V_{\\theta c}.
```

Exact 2-player Shapley effects split the ``\\theta \\times c`` interaction variance
symmetrically, yielding `epistemic_flip_share + normative_flip_share == 1.0` whenever
`total_disagreement > 0.0`.

# Fields
- `total_disagreement::Float64`: Gini–Simpson diversity
  ``1 - \\sum_a P(a^*(\\theta, c) = a)^2`` of the optimal action map.
- `epistemic_flip_share::Float64`: exact 2-player Shapley share of optimal-action
  disagreement driven by empirical state uncertainty ``\\theta``.
- `normative_flip_share::Float64`: exact 2-player Shapley share of optimal-action
  disagreement driven by conceptual/normative choice ``c \\in \\mathcal{C}``.
- `post_info_consensus_prob::Float64`: probability that learning ``\\theta`` perfectly
  yields a consensus optimal action across all conceptions (from
  `DecisionAnalysis.conception_audit`).
- `contestation_regime::Symbol`: four-way diagnostic regime (`:consensus_now`,
  `:empirically_resolvable`, `:normatively_locked`, or `:coupled_epistemic_normative`)
  from `DecisionAnalysis.conception_audit`.
- `action_frequencies::Vector{Pair{Symbol, Float64}}`: marginal probability of each action
  being optimal across ``\\Theta \\times \\mathcal{C}``.
- `conception_names::Vector{Symbol}`: conception names from the audited
  `DecisionAnalysis.ConceptionSet`.
"""
struct DecisionFlipAttribution
    total_disagreement::Float64
    epistemic_flip_share::Float64
    normative_flip_share::Float64
    post_info_consensus_prob::Float64
    contestation_regime::Symbol
    action_frequencies::Vector{Pair{Symbol, Float64}}
    conception_names::Vector{Symbol}
end

Base.length(::DecisionFlipAttribution) = 2

function Base.show(io::IO, d::DecisionFlipAttribution)
    print(
        io, "DecisionFlipAttribution(regime=:", d.contestation_regime,
        ", disagreement=", round(d.total_disagreement; digits = 4),
        ", epistemic=", round(100.0 * d.epistemic_flip_share; digits = 1), "%",
        ", normative=", round(100.0 * d.normative_flip_share; digits = 1), "%",
        ", P_consensus=", round(d.post_info_consensus_prob; digits = 4), ")"
    )
    return nothing
end

const _FLIP_ATTR_COLS = (
    :axis, :flip_share, :total_disagreement, :post_info_consensus_prob, :contestation_regime,
)
const _FLIP_ATTR_TYPES = (
    Symbol, Float64, Float64, Float64, Symbol,
)

Tables.istable(::Type{DecisionFlipAttribution}) = true
Tables.rowaccess(::Type{DecisionFlipAttribution}) = true
Tables.columnaccess(::Type{DecisionFlipAttribution}) = true
Tables.schema(::DecisionFlipAttribution) = Tables.Schema(_FLIP_ATTR_COLS, _FLIP_ATTR_TYPES)

function Tables.columns(d::DecisionFlipAttribution)
    return NamedTuple{_FLIP_ATTR_COLS}(
        (
            Symbol[:epistemic, :normative],
            Float64[d.epistemic_flip_share, d.normative_flip_share],
            Float64[d.total_disagreement, d.total_disagreement],
            Float64[d.post_info_consensus_prob, d.post_info_consensus_prob],
            Symbol[d.contestation_regime, d.contestation_regime],
        )
    )
end

function Tables.rows(d::DecisionFlipAttribution)
    return NamedTuple{_FLIP_ATTR_COLS, Tuple{_FLIP_ATTR_TYPES...}}[
        NamedTuple{_FLIP_ATTR_COLS}(
            (
                :epistemic, d.epistemic_flip_share, d.total_disagreement,
                d.post_info_consensus_prob, d.contestation_regime,
            )
        ),
        NamedTuple{_FLIP_ATTR_COLS}(
            (
                :normative, d.normative_flip_share, d.total_disagreement,
                d.post_info_consensus_prob, d.contestation_regime,
            )
        ),
    ]
end

# ==============================================================================
# 3. Provenance-Linked Sensitivity Audit Types (`ModelProvenance` extension)
# ==============================================================================

"""
    ProvenanceSensitivityRow

Single-parameter record inside [`ProvenanceSensitivityAudit`](@ref) joining a parameter's
global sensitivity score and rank with its `ModelProvenance` evidence grade, uncertainty
reducibility axis, and knowledge-gap status.
"""
struct ProvenanceSensitivityRow
    parameter::Symbol
    grade::Symbol
    uncertainty_axis::Symbol
    non_empirical::Bool
    has_knowledge_gap::Bool
    sensitivity_score::Float64
    sensitivity_rank::Int
    flagged::Bool
end

"""
    ProvenanceSensitivityAudit

Structured audit returned by [`provenance_sensitivity_audit`](@ref) joining a global
sensitivity result (`SobolResult`, `MorrisResult`, `PRCCResult`, `BorgonovoResult`,
`ShapleyResult`, or `SensitivityVOIComparison`) with a `ModelProvenance.EvidenceLedger`.
Implements the `Tables.jl` row and column interfaces.

Flags parameters that are simultaneously high-sensitivity (above `threshold`) and
non-empirical (`:proxy_taxon`, `:expert_elicitation`, or `:knowledge_gap`).
"""
struct ProvenanceSensitivityAudit
    ledger_id::Symbol
    metric::Symbol
    threshold::Float64
    rows::Vector{ProvenanceSensitivityRow}
    n_flagged::Int
    non_empirical_sensitivity_share::Float64
end

Base.length(a::ProvenanceSensitivityAudit) = length(a.rows)

function Base.show(io::IO, a::ProvenanceSensitivityAudit)
    print(
        io, "ProvenanceSensitivityAudit(:", a.ledger_id, ", metric=:", a.metric,
        ", n=", length(a.rows), ", flagged=", a.n_flagged,
        ", non_empirical_share=", round(100.0 * a.non_empirical_sensitivity_share; digits = 1),
        "%)"
    )
    return nothing
end

const _PROV_SENS_COLS = (
    :parameter, :grade, :uncertainty_axis, :non_empirical, :has_knowledge_gap,
    :sensitivity_score, :sensitivity_rank, :flagged,
)
const _PROV_SENS_TYPES = (
    Symbol, Symbol, Symbol, Bool, Bool, Float64, Int, Bool,
)

Tables.istable(::Type{ProvenanceSensitivityAudit}) = true
Tables.rowaccess(::Type{ProvenanceSensitivityAudit}) = true
Tables.columnaccess(::Type{ProvenanceSensitivityAudit}) = true
Tables.schema(::ProvenanceSensitivityAudit) = Tables.Schema(_PROV_SENS_COLS, _PROV_SENS_TYPES)

function Tables.columns(a::ProvenanceSensitivityAudit)
    n = length(a.rows)
    params = Vector{Symbol}(undef, n)
    grades = Vector{Symbol}(undef, n)
    axes = Vector{Symbol}(undef, n)
    nonemp = Vector{Bool}(undef, n)
    gaps = Vector{Bool}(undef, n)
    scores = Vector{Float64}(undef, n)
    ranks = Vector{Int}(undef, n)
    flags = Vector{Bool}(undef, n)
    @inbounds for (i, r) in enumerate(a.rows)
        params[i] = r.parameter
        grades[i] = r.grade
        axes[i] = r.uncertainty_axis
        nonemp[i] = r.non_empirical
        gaps[i] = r.has_knowledge_gap
        scores[i] = r.sensitivity_score
        ranks[i] = r.sensitivity_rank
        flags[i] = r.flagged
    end
    return NamedTuple{_PROV_SENS_COLS}(
        (params, grades, axes, nonemp, gaps, scores, ranks, flags)
    )
end

function Tables.rows(a::ProvenanceSensitivityAudit)
    n = length(a.rows)
    out = Vector{NamedTuple{_PROV_SENS_COLS, Tuple{_PROV_SENS_TYPES...}}}(undef, n)
    @inbounds for (i, r) in enumerate(a.rows)
        out[i] = NamedTuple{_PROV_SENS_COLS}(
            (
                r.parameter, r.grade, r.uncertainty_axis, r.non_empirical,
                r.has_knowledge_gap, r.sensitivity_score, r.sensitivity_rank, r.flagged,
            )
        )
    end
    return out
end

# ==============================================================================
# 4. Zero-Overwrite Weak-Dependency Extension Stubs (`Base.get_extension`)
# ==============================================================================

"""
    mc2d_sensitivity(mc_out, v_nodes, u_nodes; method = :prcc, stat = :mean,
                     prob = nothing, lim = (0.025, 0.975), variate = 1,
                     within_variances = nothing, rng = Xoshiro(1)) -> MC2DSensitivityResult
    mc2d_sensitivity(model::ExpertElicitation.MCModel, output::Symbol;
                     v_inputs = nothing, u_inputs = nothing,
                     within_variances = nothing, kwargs...) -> MC2DSensitivityResult

Decompose global sensitivity separately across the aleatory variability dimension (`V`)
and the epistemic uncertainty dimension (`U`) of a two-dimensional Monte Carlo output
`mc_out::ExpertElicitation.MCNode`, alongside the exact Law of Total Variance partition
between aleatory and epistemic variance shares.

When `mc_out` holds Rao–Blackwellised conditional expectations ``\\mathbb{E}[Y \\mid V, U]``
rather than raw stochastic draws, omitting `within_variances` evaluates the variance of
``\\mathbb{E}[Y \\mid V, U]`` instead of ``\\mathrm{Var}(Y)``, understating the aleatory
variance share. Pass `within_variances` (a non-negative scalar, `(nsv, nsu)` matrix,
length-`nsu` vector, compatible `MCNode`, or node `Symbol` in the `MCModel` overload)
representing ``\\mathrm{Var}(Y \\mid V, U)`` to restore
``\\mathrm{Var}(Y) = \\mathrm{Var}(\\mathbb{E}[Y \\mid V, U]) + \\mathbb{E}[\\mathrm{Var}(Y \\mid V, U)]``
and attribute ``\\mathbb{E}[\\mathrm{Var}(Y \\mid V, U)]`` back to `v_variance_share`.

Supports `method = :prcc` (default, Partial Rank Correlation Coefficients), `:spearman`
(marginal rank correlations), or `:shapley` (sample-based Shapley effects).

Requires `using ExpertElicitation` (extension `EcologicalSensitivityExpertElicitationExt`).
"""
function mc2d_sensitivity(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalSensitivity, :EcologicalSensitivityExpertElicitationExt
    )
    ext === nothing &&
        throw(MissingSensitivityExtensionError(:mc2d_sensitivity, :ExpertElicitation))
    return ext._mc2d_sensitivity(args...; kwargs...)
end

"""
    compare_sensitivity_vs_voi(problem, u_samples, y_focal;
                               v_samples = nothing, voi_method = nothing,
                               names = nothing, rank_by = :abs_spearman,
                               shapley_method = :knn,
                               rng = Xoshiro(1)) -> SensitivityVOIComparison

Produce a side-by-side diagnostic comparing global sensitivity rankings (`|Spearman r|`,
`PRCC`, and `Shapley`) on a focal ecological outcome `y_focal` against continuous epistemic
Expected Value of Partial Perfect Information (`EVPPI`) and `EVPPI % of EVPI` from a
`DecisionAnalysis.DecisionProblem`.

Returns a `Tables.jl`-compatible [`SensitivityVOIComparison`](@ref) reporting Kendall's
``\\tau_b`` rank correlation between sensitivity and VOI rankings and explicitly enumerating
all [`PriorityInversion`](@ref) pairs (both aleatory-vs-epistemic inversions when
`v_samples` is supplied and high-sensitivity/low-VOI epistemic reversals).

Requires `using DecisionAnalysis` (extension `EcologicalSensitivityDecisionAnalysisExt`).
"""
function compare_sensitivity_vs_voi(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalSensitivity, :EcologicalSensitivityDecisionAnalysisExt
    )
    ext === nothing &&
        throw(MissingSensitivityExtensionError(:compare_sensitivity_vs_voi, :DecisionAnalysis))
    return ext._compare_sensitivity_vs_voi(args...; kwargs...)
end

"""
    decision_flip_attribution(cs::DecisionAnalysis.ConceptionSet, belief;
                              conception_weights = nothing,
                              atol = nothing) -> DecisionFlipAttribution

Attribute optimal-action switches across the `(state θ, conception c)` matrix of a
`DecisionAnalysis.ConceptionSet` between empirical state uncertainty (`epistemic_flip_share`)
and conceptual/normative contestation (`normative_flip_share`) via exact categorical-variance
(Gini–Simpson diversity) 2-player Shapley decomposition, cross-checked against
`DecisionAnalysis.conception_audit`.

`conception_weights` defaults to uniform weights across conceptions and may be supplied as a
non-negative `AbstractVector{<:Real}`, `NamedTuple`, `AbstractDict`, or vector of
`name => weight` pairs.

Satisfies `epistemic_flip_share + normative_flip_share == 1.0` whenever
`total_disagreement > 0.0` (and both equal `0.0` under complete consensus).

Requires `using DecisionAnalysis` (extension `EcologicalSensitivityDecisionAnalysisExt`).
"""
function decision_flip_attribution(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalSensitivity, :EcologicalSensitivityDecisionAnalysisExt
    )
    ext === nothing &&
        throw(MissingSensitivityExtensionError(:decision_flip_attribution, :DecisionAnalysis))
    return ext._decision_flip_attribution(args...; kwargs...)
end

"""
    provenance_bounds(ledger; include_axes = (:epistemic, :mixed),
                      grades = nothing, as_distributions = false) -> NamedTuple

Extract a `NamedTuple` of `(lower, upper)` bounds (or `Uniform(lower, upper)`
distributions when `as_distributions = true`) for every uncertain parameter (`lower < upper`)
in a `ModelProvenance.EvidenceLedger`, filtered by `uncertainty_axis` and optional `grades`,
ready to pass directly into [`sobol_indices`](@ref) or [`morris_screening`](@ref).

Requires `using ModelProvenance` (extension `EcologicalSensitivityModelProvenanceExt`).
"""
function provenance_bounds(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalSensitivity, :EcologicalSensitivityModelProvenanceExt
    )
    ext === nothing &&
        throw(MissingSensitivityExtensionError(:provenance_bounds, :ModelProvenance))
    return ext._provenance_bounds(args...; kwargs...)
end

"""
    provenance_sensitivity_audit(ledger, result; metric = :auto,
                                 threshold = 0.1) -> ProvenanceSensitivityAudit

Join a `ModelProvenance.EvidenceLedger` with any sensitivity result (`SobolResult`,
`MorrisResult`, `PRCCResult`, `BorgonovoResult`, `ShapleyResult`, or
`SensitivityVOIComparison`), flagging non-empirical parameters (`:proxy_taxon`,
`:expert_elicitation`, `:knowledge_gap`) whose sensitivity score exceeds `threshold`.

Requires `using ModelProvenance` (extension `EcologicalSensitivityModelProvenanceExt`).
"""
function provenance_sensitivity_audit(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalSensitivity, :EcologicalSensitivityModelProvenanceExt
    )
    ext === nothing &&
        throw(
        MissingSensitivityExtensionError(:provenance_sensitivity_audit, :ModelProvenance)
    )
    return ext._provenance_sensitivity_audit(args...; kwargs...)
end

"""
    resilience_sensitivity(builder, dists_or_bounds; metric = :resilience,
                           method = :sobol, kwargs...)

Evaluate global sensitivity (`method = :sobol` or `:morris`) of a `ResilienceCore.jl`
dynamical-stability metric (`:resilience`, `:reactivity`, `:growth_rate`,
`:max_amplification`, `:stochastic_invariability`, or a custom callable `metric(op)`) for
an operator constructor `builder(x::AbstractVector)` returning a `ResilienceCore` operator.

Requires `using ResilienceCore` (extension `EcologicalSensitivityResilienceCoreExt`).
"""
function resilience_sensitivity(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalSensitivity, :EcologicalSensitivityResilienceCoreExt
    )
    ext === nothing &&
        throw(MissingSensitivityExtensionError(:resilience_sensitivity, :ResilienceCore))
    return ext._resilience_sensitivity(args...; kwargs...)
end

"""
    record_sensitivity!(model_ledger, result; target = :sensitivity_analysis) -> ResilienceCore.ModelLedger

Append an immutable `:sensitivity` `ResilienceCore.DerivationEvent` summarizing `result`
(`SobolResult`, `MorrisResult`, `PRCCResult`, `BorgonovoResult`, `ShapleyResult`,
`MC2DSensitivityResult`, or `SensitivityVOIComparison`) into `model_ledger` in place and
return `model_ledger`.

Requires `using ResilienceCore` (extension `EcologicalSensitivityResilienceCoreExt`).
"""
function record_sensitivity!(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalSensitivity, :EcologicalSensitivityResilienceCoreExt
    )
    ext === nothing &&
        throw(MissingSensitivityExtensionError(:record_sensitivity!, :ResilienceCore))
    return ext._record_sensitivity!(args...; kwargs...)
end
