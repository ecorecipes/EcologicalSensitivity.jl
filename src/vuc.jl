# Three-axis (V, U, C) functional ANOVA and exact 3-player Shapley decomposition
# separating aleatory variability (V), epistemic/technical uncertainty (U), and
# normative/conceptual contestation (C) (Newman & Peres-Neto 2026, Ecological Monographs,
# 10.1002/ecm.70098; Owen 2014, SIAM/ASA J. Uncertainty Quantification).

"""
    ThreeAxisDecompositionResult

Exact three-axis ``(V, U, C)`` variance and Shapley decomposition returned by
[`vuc_decomposition`](@ref), separating aleatory variability (`:V`), epistemic/technical
uncertainty (`:U`), and normative/conceptual contestation (`:C`) across a balanced
``V \\times U \\times C`` factorial outcome tensor. Implements the `Tables.jl` row and
column interfaces; see also [`vuc_table`](@ref).

Under the product probability measure ``w_V \\otimes w_U \\otimes w_C``, the Hoeffding /
functional ANOVA decomposition is exactly orthogonal:

```math
V_{\\mathrm{tot}} = V_V + V_U + V_C + V_{VU} + V_{VC} + V_{UC} + V_{VUC},
```

and the exact 3-player Shapley effects split every interaction variance symmetrically among
its participating axes, guaranteeing ``\\phi_V + \\phi_U + \\phi_C = 1`` whenever
``V_{\\mathrm{tot}} > 0`` and ``S_i \\le \\phi_i \\le S_{Ti}`` for every axis
``i \\in \\{V, U, C\\}``.

# Fields
- `total_variance::Float64`: exact weighted total outcome variance ``V_{\\mathrm{tot}}``.
- `first_order::NamedTuple{(:V, :U, :C), Tuple{Float64, Float64, Float64}}`: exact Sobol
  first-order indices ``(S_V, S_U, S_C)``.
- `total_effect::NamedTuple{(:V, :U, :C), Tuple{Float64, Float64, Float64}}`: exact Sobol
  total-effect indices ``(S_{TV}, S_{TU}, S_{TC})``.
- `shapley::NamedTuple{(:V, :U, :C), Tuple{Float64, Float64, Float64}}`: exact 3-player
  Shapley shares ``(\\phi_V, \\phi_U, \\phi_C)`` summing to `1.0` when `total_variance > 0`.
- `interaction_variance::NamedTuple{(:VU, :VC, :UC, :VUC), Tuple{Float64, Float64, Float64, Float64}}`:
  exact non-negative two-way and three-way interaction variance components
  ``(V_{VU}, V_{VC}, V_{UC}, V_{VUC})``.
- `dominant_axis::Symbol`: axis with the largest Shapley share (`:V`, `:U`, or `:C`).
- `data_reducible_share::Float64`: epistemic Shapley share ``\\phi_U`` (variance reducible
  by empirical data collection).
- `normative_share::Float64`: conceptual/normative Shapley share ``\\phi_C`` (variance
  driven by rival value frames or representational choices).
- `aleatory_share::Float64`: aleatory Shapley share ``\\phi_V`` (irreducible ecological
  variability).
- `n_v::Int`, `n_u::Int`, `n_c::Int`: tensor dimensions along `V`, `U`, and `C`.
- `conception_names::Vector{Symbol}`: conception labels along the third (`C`) axis.
"""
struct ThreeAxisDecompositionResult
    total_variance::Float64
    first_order::NamedTuple{(:V, :U, :C), Tuple{Float64, Float64, Float64}}
    total_effect::NamedTuple{(:V, :U, :C), Tuple{Float64, Float64, Float64}}
    shapley::NamedTuple{(:V, :U, :C), Tuple{Float64, Float64, Float64}}
    interaction_variance::NamedTuple{
        (:VU, :VC, :UC, :VUC), Tuple{Float64, Float64, Float64, Float64},
    }
    dominant_axis::Symbol
    data_reducible_share::Float64
    normative_share::Float64
    aleatory_share::Float64
    n_v::Int
    n_u::Int
    n_c::Int
    conception_names::Vector{Symbol}
end

Base.length(::ThreeAxisDecompositionResult) = 3

function Base.show(io::IO, r::ThreeAxisDecompositionResult)
    print(
        io, "ThreeAxisDecompositionResult(dominant=:", r.dominant_axis,
        ", V=", round(100.0 * r.aleatory_share; digits = 1), "%",
        ", U=", round(100.0 * r.data_reducible_share; digits = 1), "%",
        ", C=", round(100.0 * r.normative_share; digits = 1), "%",
        ", var=", round(r.total_variance; sigdigits = 4),
        ", dims=(", r.n_v, ", ", r.n_u, ", ", r.n_c, "))"
    )
    return nothing
end

const _VUC_COLS = (
    :axis, :role, :first_order, :total_effect, :shapley,
    :main_variance, :total_effect_variance, :is_dominant,
)
const _VUC_TYPES = (
    Symbol, Symbol, Float64, Float64, Float64, Float64, Float64, Bool,
)

Tables.istable(::Type{ThreeAxisDecompositionResult}) = true
Tables.rowaccess(::Type{ThreeAxisDecompositionResult}) = true
Tables.columnaccess(::Type{ThreeAxisDecompositionResult}) = true
Tables.schema(::ThreeAxisDecompositionResult) = Tables.Schema(_VUC_COLS, _VUC_TYPES)

function Tables.columns(r::ThreeAxisDecompositionResult)
    vt = r.total_variance
    axes_col = Symbol[:V, :U, :C]
    roles_col = Symbol[:aleatory, :epistemic, :normative]
    s1_col = Float64[r.first_order.V, r.first_order.U, r.first_order.C]
    st_col = Float64[r.total_effect.V, r.total_effect.U, r.total_effect.C]
    sh_col = Float64[r.shapley.V, r.shapley.U, r.shapley.C]
    mv_col = Float64[
        r.first_order.V * vt, r.first_order.U * vt, r.first_order.C * vt,
    ]
    tv_col = Float64[
        r.total_effect.V * vt, r.total_effect.U * vt, r.total_effect.C * vt,
    ]
    dom_col = Bool[
        r.dominant_axis === :V, r.dominant_axis === :U, r.dominant_axis === :C,
    ]
    return NamedTuple{_VUC_COLS}(
        (axes_col, roles_col, s1_col, st_col, sh_col, mv_col, tv_col, dom_col)
    )
end

function Tables.rows(r::ThreeAxisDecompositionResult)
    cols = Tables.columns(r)
    out = Vector{NamedTuple{_VUC_COLS, Tuple{_VUC_TYPES...}}}(undef, 3)
    @inbounds for i in 1:3
        out[i] = NamedTuple{_VUC_COLS}(
            (
                cols.axis[i], cols.role[i], cols.first_order[i], cols.total_effect[i],
                cols.shapley[i], cols.main_variance[i], cols.total_effect_variance[i],
                cols.is_dominant[i],
            )
        )
    end
    return out
end

"""
    vuc_table(res::ThreeAxisDecompositionResult) -> Vector{NamedTuple}

Return a `Tables.jl`-compatible 3-row summary table for `res` (one row per axis `:V`,
`:U`, and `:C`) reporting `axis`, `role`, `first_order`, `total_effect`, `shapley`,
`main_variance`, `total_effect_variance`, and `is_dominant`.
"""
vuc_table(res::ThreeAxisDecompositionResult) = Tables.rows(res)

# ==============================================================================
# Validation and Weight Resolution Helpers
# ==============================================================================

function _normalize_axis_weights(
        w, n::Int, label::AbstractString
    )::Vector{Float64}
    if w === nothing
        return fill(1.0 / Float64(n), n)
    end
    w isa AbstractVector{<:Real} ||
        throw(
        SensitivityValidationError(
            "$label must be nothing or an AbstractVector{<:Real}, got $(typeof(w))"
        )
    )
    length(w) == n ||
        throw(
        SensitivityValidationError(
            "$label length ($(length(w))) must equal axis size ($n)"
        )
    )
    out = Vector{Float64}(undef, n)
    total = 0.0
    @inbounds for i in 1:n
        v = Float64(w[i])
        (isfinite(v) && v >= 0.0) ||
            throw(
            SensitivityValidationError(
                "$label[$i] must be finite and non-negative, got $(w[i])"
            )
        )
        out[i] = v
        total += v
    end
    total > 0.0 ||
        throw(SensitivityValidationError("$label must have strictly positive total weight"))
    inv_total = 1.0 / total
    @inbounds for i in 1:n
        out[i] *= inv_total
    end
    return out
end

function _resolve_conception_weights(
        weights, c_names::Vector{Symbol}
    )::Vector{Float64}
    n_c = length(c_names)
    weights === nothing && return fill(1.0 / Float64(n_c), n_c)
    if weights isa AbstractVector{<:Real}
        return _normalize_axis_weights(weights, n_c, "conception_weights")
    end
    lookup = Dict{Symbol, Float64}()
    if weights isa NamedTuple
        for (k, v) in pairs(weights)
            v isa Real ||
                throw(
                SensitivityValidationError(
                    "conception_weights[:$k] must be Real, got $(typeof(v))"
                )
            )
            lookup[Symbol(k)] = Float64(v)
        end
    elseif weights isa AbstractDict
        for (k, v) in pairs(weights)
            v isa Real ||
                throw(
                SensitivityValidationError(
                    "conception_weights[:$k] must be Real, got $(typeof(v))"
                )
            )
            lookup[Symbol(k)] = Float64(v)
        end
    elseif weights isa AbstractVector{<:Pair}
        for p in weights
            k = Symbol(first(p))
            v = last(p)
            v isa Real ||
                throw(
                SensitivityValidationError(
                    "conception_weights[:$k] must be Real, got $(typeof(v))"
                )
            )
            haskey(lookup, k) &&
                throw(
                SensitivityValidationError(
                    "duplicate conception weight for :$k"
                )
            )
            lookup[k] = Float64(v)
        end
    else
        throw(
            SensitivityValidationError(
                "conception_weights must be nothing, an AbstractVector{<:Real}, " *
                    "NamedTuple, AbstractDict, or Vector{Pair}; got $(typeof(weights))"
            )
        )
    end
    known = Set(c_names)
    for k in keys(lookup)
        k in known ||
            throw(
            SensitivityValidationError(
                "conception_weights contains unknown conception :$k (known: $c_names)"
            )
        )
    end
    raw = Vector{Float64}(undef, n_c)
    for (i, nm) in enumerate(c_names)
        haskey(lookup, nm) ||
            throw(
            SensitivityValidationError(
                "conception_weights is missing weight for conception :$nm"
            )
        )
        raw[i] = lookup[nm]
    end
    return _normalize_axis_weights(raw, n_c, "conception_weights")
end

function _resolve_conception_names(
        n_c::Int, conception_names::Union{Nothing, AbstractVector}
    )::Vector{Symbol}
    if conception_names === nothing
        return Symbol[Symbol(:c, k) for k in 1:n_c]
    end
    length(conception_names) == n_c ||
        throw(
        SensitivityValidationError(
            "conception_names length ($(length(conception_names))) must equal size(Y, 3) ($n_c)"
        )
    )
    syms = Symbol[Symbol(nm) for nm in conception_names]
    allunique(syms) ||
        throw(
        SensitivityValidationError(
            "conception_names must be distinct, got $syms"
        )
    )
    return syms
end

function _extract_axis_draws(draws, label::AbstractString)
    if draws isa AbstractVector
        isempty(draws) &&
            throw(SensitivityValidationError("$label must be non-empty"))
        return draws
    elseif draws isa AbstractMatrix
        n = size(draws, 1)
        n >= 1 || throw(SensitivityValidationError("$label must have at least 1 row"))
        return [collect(@view draws[i, :]) for i in 1:n]
    elseif draws isa Tuple
        isempty(draws) &&
            throw(SensitivityValidationError("$label must be non-empty"))
        return collect(draws)
    elseif draws isa NamedTuple
        ks = keys(draws)
        isempty(ks) &&
            throw(SensitivityValidationError("$label NamedTuple must be non-empty"))
        cols = values(draws)
        for (k, c) in zip(ks, cols)
            c isa AbstractVector ||
                throw(
                SensitivityValidationError(
                    "$label.$k must be an AbstractVector, got $(typeof(c))"
                )
            )
        end
        n = length(first(cols))
        n >= 1 || throw(SensitivityValidationError("$label vectors must be non-empty"))
        for (k, c) in zip(ks, cols)
            length(c) == n ||
                throw(
                SensitivityValidationError(
                    "$label.$k has length $(length(c)), expected $n"
                )
            )
        end
        return [NamedTuple{ks}(Tuple(c[i] for c in cols)) for i in 1:n]
    end
    throw(
        SensitivityValidationError(
            "$label must be an AbstractVector, AbstractMatrix, Tuple, or NamedTuple of " *
                "equal-length vectors; got $(typeof(draws))"
        )
    )
end

function _extract_conceptions(conceptions)
    if conceptions isa NamedTuple
        ks = collect(Symbol, keys(conceptions))
        isempty(ks) &&
            throw(SensitivityValidationError("conceptions must be non-empty"))
        return collect(Any, values(conceptions)), ks
    elseif conceptions isa AbstractVector{<:Pair}
        isempty(conceptions) &&
            throw(SensitivityValidationError("conceptions must be non-empty"))
        ks = Symbol[Symbol(first(p)) for p in conceptions]
        allunique(ks) ||
            throw(SensitivityValidationError("conception names must be distinct, got $ks"))
        vals = Any[last(p) for p in conceptions]
        return vals, ks
    elseif conceptions isa AbstractDict
        isempty(conceptions) &&
            throw(SensitivityValidationError("conceptions must be non-empty"))
        ks = Symbol[Symbol(k) for k in keys(conceptions)]
        vals = Any[v for v in values(conceptions)]
        return vals, ks
    elseif conceptions isa AbstractVector || conceptions isa Tuple
        vals = collect(conceptions)
        isempty(vals) &&
            throw(SensitivityValidationError("conceptions must be non-empty"))
        n_c = length(vals)
        is_named = all(c -> c isa Union{Symbol, AbstractString}, vals)
        default_names = if is_named
            cand = Symbol[Symbol(c) for c in vals]
            allunique(cand) ? cand : Symbol[Symbol(:c, k) for k in 1:n_c]
        else
            Symbol[Symbol(:c, k) for k in 1:n_c]
        end
        return vals, default_names
    end
    throw(
        SensitivityValidationError(
            "conceptions must be an AbstractVector, Tuple, NamedTuple, AbstractDict, or " *
                "Vector{Pair}; got $(typeof(conceptions))"
        )
    )
end

function _resolve_vuc_within_variance(
        within_variances,
        wv::Vector{Float64},
        wu::Vector{Float64},
        wc::Vector{Float64},
        n_v::Int,
        n_u::Int,
        n_c::Int
    )::Float64
    if within_variances === nothing
        return 0.0
    elseif within_variances isa Real
        vf = Float64(within_variances)
        (isfinite(vf) && vf >= 0.0) || throw(
            SensitivityValidationError(
                "within_variances must be finite and non-negative, got $within_variances"
            )
        )
        return vf
    elseif within_variances isa AbstractArray{<:Real, 3}
        size(within_variances) == (n_v, n_u, n_c) || throw(
            SensitivityValidationError(
                "size(within_variances) ($(size(within_variances))) must match size(Y) (($n_v, $n_u, $n_c))"
            )
        )
        total = 0.0
        @inbounds for k in 1:n_c
            wk = wc[k]
            acc_k = 0.0
            for j in 1:n_u
                wj = wu[j]
                acc_j = 0.0
                for i in 1:n_v
                    val = Float64(within_variances[i, j, k])
                    (isfinite(val) && val >= 0.0) || throw(
                        SensitivityValidationError(
                            "within_variances contains invalid value $(within_variances[i, j, k]) at ($i, $j, $k); expected finite and non-negative"
                        )
                    )
                    acc_j += wv[i] * val
                end
                acc_k += wj * acc_j
            end
            total += wk * acc_k
        end
        return total
    end
    throw(
        SensitivityValidationError(
            "within_variances must be nothing, a non-negative Real, or an (n_v, n_u, n_c) " *
                "array of non-negative reals; got $(typeof(within_variances))"
        )
    )
end

# ==============================================================================
# Core Exact Weighted 3-Way Functional ANOVA & 3-Player Shapley Decomposition
# ==============================================================================

"""
    vuc_decomposition(Y::AbstractArray{<:Real, 3};
                      v_weights = nothing,
                      u_weights = nothing,
                      conception_weights = nothing,
                      conception_names = nothing,
                      within_variances = nothing) -> ThreeAxisDecompositionResult
    vuc_decomposition(f, v_draws, u_draws, conceptions;
                      v_weights = nothing,
                      u_weights = nothing,
                      conception_weights = nothing,
                      conception_names = nothing,
                      within_variances = nothing) -> ThreeAxisDecompositionResult

Perform an exact closed-form three-axis ``(V, U, C)`` variance and 3-player Shapley
decomposition on an `(n_v, n_u, n_c)` factorial outcome tensor `Y` (or by evaluating
`f(v, u, c)` over all `(v, u, c)` triples), partitioning total outcome variance into:

- **Aleatory variability (`:V`)**: irreducible ecological/environmental stochasticity;
- **Epistemic uncertainty (`:U`)**: data-reducible parameter or state uncertainty;
- **Normative/conceptual contestation (`:C`)**: variation across rival value frames,
  metrics, or representational choices (Newman & Peres-Neto 2026, *Ecological Monographs*,
  `10.1002/ecm.70098`).

Supports arbitrary non-negative probability weights along all three axes via `v_weights`,
`u_weights`, and `conception_weights` (defaulting to uniform weights along each axis;
`conception_weights` may be passed as a vector, `NamedTuple`, `AbstractDict`, or vector of
`name => weight` pairs). Because the decomposition is evaluated directly on the full
``V \\times U \\times C`` product tensor without Monte Carlo resampling, all seven
orthogonal functional ANOVA variance components are exact and non-negative, satisfying:

- ``V_{\\mathrm{tot}} = V_V + V_U + V_C + V_{VU} + V_{VC} + V_{UC} + V_{VUC}``;
- ``\\phi_V + \\phi_U + \\phi_C = 1`` whenever ``V_{\\mathrm{tot}} > 0``;
- ``0 \\le S_i \\le \\phi_i \\le S_{Ti} \\le 1`` for every ``i \\in \\{V, U, C\\}``.

# Rao–Blackwellised Stochastic Models (`within_variances`)
When `Y` (or `f(v, u, c)`) supplies Rao–Blackwellised conditional expectations
``\\mathbb{E}[Y \\mid V, U, C]`` rather than raw stochastic draws, omitting
`within_variances` silently changes the estimand from the variance of ``Y`` to the variance
of ``\\mathbb{E}[Y \\mid V, U, C]``, deleting demographic or process stochasticity that was
integrated out inside the simulator.

Pass `within_variances` (a non-negative scalar, an `(n_v, n_u, n_c)` array of non-negative
conditional variances ``\\mathrm{Var}(Y \\mid V = v_i, U = u_j, C = c_k)``, or—in the
callable overload—a function `(v, u, c) -> Real`) to add the exact weighted residual
aleatory variance ``V_{\\text{within}} = \\mathbb{E}[\\mathrm{Var}(Y \\mid V, U, C)]`` back
into the aleatory axis `V` via the Law of Total Variance:

```math
\\mathrm{Var}(Y) = \\mathrm{Var}(\\mathbb{E}[Y \\mid V, U, C]) + \\mathbb{E}[\\mathrm{Var}(Y \\mid V, U, C)].
```

This recovers the exact unconditional total variance ``\\mathrm{Var}(Y)``, exact
``(S_U, S_C, V_{UC})``, exact total aleatory share
``S_{TV} = \\mathbb{E}_{U, C}[\\mathrm{Var}(Y \\mid U, C)] / \\mathrm{Var}(Y)``, and exact
3-player Shapley shares for additive residual aleatory noise—even when `n_v == 1` (all
aleatory stochasticity integrated out analytically).

In the callable overload `vuc_decomposition(f, v_draws, u_draws, conceptions; ...)`,
`v_draws` and `u_draws` may each be an `AbstractVector` of draw values, an `AbstractMatrix`
(rows as draws), a `Tuple`, or a `NamedTuple` of equal-length draw vectors; `conceptions`
may be an `AbstractVector`, `Tuple`, `NamedTuple`, `AbstractDict`, or vector of
`name => conception` pairs.
"""
function vuc_decomposition(
        Y::AbstractArray{<:Real, 3};
        v_weights = nothing,
        u_weights = nothing,
        conception_weights = nothing,
        conception_names::Union{Nothing, AbstractVector} = nothing,
        within_variances = nothing
    )::ThreeAxisDecompositionResult
    n_v, n_u, n_c = size(Y)
    (n_v >= 1 && n_u >= 1 && n_c >= 1) ||
        throw(
        SensitivityValidationError(
            "Y must be a non-empty 3D array with positive dimensions, got $(size(Y))"
        )
    )

    c_names = _resolve_conception_names(n_c, conception_names)
    wv = _normalize_axis_weights(v_weights, n_v, "v_weights")
    wu = _normalize_axis_weights(u_weights, n_u, "u_weights")
    wc = _resolve_conception_weights(conception_weights, c_names)
    v_within = _resolve_vuc_within_variance(within_variances, wv, wu, wc, n_v, n_u, n_c)

    Yf = Array{Float64, 3}(undef, n_v, n_u, n_c)
    @inbounds for k in 1:n_c, j in 1:n_u, i in 1:n_v
        val = Float64(Y[i, j, k])
        isfinite(val) ||
            throw(
            SensitivityValidationError(
                "Y contains non-finite value $(Y[i, j, k]) at ($i, $j, $k)"
            )
        )
        Yf[i, j, k] = val
    end

    # Two-pass weighted grand-mean centering avoids catastrophic cancellation on
    # tensors with large constant offsets.
    mu1 = 0.0
    @inbounds for k in 1:n_c
        wk = wc[k]
        acc_k = 0.0
        for j in 1:n_u
            wj = wu[j]
            acc_j = 0.0
            for i in 1:n_v
                acc_j += wv[i] * Yf[i, j, k]
            end
            acc_k += wj * acc_j
        end
        mu1 += wk * acc_k
    end

    @inbounds for k in 1:n_c, j in 1:n_u, i in 1:n_v
        Yf[i, j, k] -= mu1
    end

    mu2 = 0.0
    @inbounds for k in 1:n_c
        wk = wc[k]
        acc_k = 0.0
        for j in 1:n_u
            wj = wu[j]
            acc_j = 0.0
            for i in 1:n_v
                acc_j += wv[i] * Yf[i, j, k]
            end
            acc_k += wj * acc_j
        end
        mu2 += wk * acc_k
    end

    @inbounds for k in 1:n_c, j in 1:n_u, i in 1:n_v
        Yf[i, j, k] -= mu2
    end

    # Exact weighted 2-way conditional expectations of centered Yf
    m_vu = zeros(Float64, n_v, n_u)
    m_vc = zeros(Float64, n_v, n_c)
    m_uc = zeros(Float64, n_u, n_c)
    @inbounds for k in 1:n_c
        wk = wc[k]
        for j in 1:n_u
            wj = wu[j]
            acc_uc = 0.0
            for i in 1:n_v
                yijk = Yf[i, j, k]
                m_vu[i, j] += wk * yijk
                m_vc[i, k] += wj * yijk
                acc_uc += wv[i] * yijk
            end
            m_uc[j, k] = acc_uc
        end
    end

    # Exact weighted 1-way main effects (centered, so grand mean is 0)
    f_v = zeros(Float64, n_v)
    f_u = zeros(Float64, n_u)
    f_c = zeros(Float64, n_c)
    @inbounds for j in 1:n_u
        wj = wu[j]
        acc_u = 0.0
        for i in 1:n_v
            v = m_vu[i, j]
            f_v[i] += wj * v
            acc_u += wv[i] * v
        end
        f_u[j] = acc_u
    end
    @inbounds for k in 1:n_c
        acc_c = 0.0
        for i in 1:n_v
            acc_c += wv[i] * m_vc[i, k]
        end
        f_c[k] = acc_c
    end

    # Exact non-negative orthogonal functional ANOVA variance components.
    # An axis with a single positive weight is deterministic and contributes exact 0.0
    # to its main effect and all interaction components containing it.
    has_v = count(>(0.0), wv) > 1
    has_u = count(>(0.0), wu) > 1
    has_c = count(>(0.0), wc) > 1

    v_v = 0.0
    if has_v
        @inbounds for i in 1:n_v
            d = f_v[i]
            v_v += wv[i] * d * d
        end
    end

    v_u = 0.0
    if has_u
        @inbounds for j in 1:n_u
            d = f_u[j]
            v_u += wu[j] * d * d
        end
    end

    v_c = 0.0
    if has_c
        @inbounds for k in 1:n_c
            d = f_c[k]
            v_c += wc[k] * d * d
        end
    end

    v_vu = 0.0
    if has_v && has_u
        @inbounds for j in 1:n_u
            wj = wu[j]
            uj = f_u[j]
            acc = 0.0
            for i in 1:n_v
                d = m_vu[i, j] - f_v[i] - uj
                acc += wv[i] * d * d
            end
            v_vu += wj * acc
        end
    end

    v_vc = 0.0
    if has_v && has_c
        @inbounds for k in 1:n_c
            wk = wc[k]
            ck = f_c[k]
            acc = 0.0
            for i in 1:n_v
                d = m_vc[i, k] - f_v[i] - ck
                acc += wv[i] * d * d
            end
            v_vc += wk * acc
        end
    end

    v_uc = 0.0
    if has_u && has_c
        @inbounds for k in 1:n_c
            wk = wc[k]
            ck = f_c[k]
            acc = 0.0
            for j in 1:n_u
                d = m_uc[j, k] - f_u[j] - ck
                acc += wu[j] * d * d
            end
            v_uc += wk * acc
        end
    end

    v_vuc = 0.0
    if has_v && has_u && has_c
        @inbounds for k in 1:n_c
            wk = wc[k]
            ck = f_c[k]
            acc_k = 0.0
            for j in 1:n_u
                wj = wu[j]
                uj = f_u[j]
                uc_jk = m_uc[j, k]
                acc_j = 0.0
                for i in 1:n_v
                    d = Yf[i, j, k] - m_vu[i, j] - m_vc[i, k] - uc_jk + f_v[i] + uj + ck
                    acc_j += wv[i] * d * d
                end
                acc_k += wj * acc_j
            end
            v_vuc += wk * acc_k
        end
    end

    v_v += v_within
    v_tot = v_v + v_u + v_c + v_vu + v_vc + v_uc + v_vuc
    zero_thresh = 1.0e-30 * max(1.0, mu1 * mu1)

    if !(v_tot > zero_thresh)
        z3 = (V = 0.0, U = 0.0, C = 0.0)
        z4 = (VU = 0.0, VC = 0.0, UC = 0.0, VUC = 0.0)
        return ThreeAxisDecompositionResult(
            0.0, z3, z3, z3, z4, :V, 0.0, 0.0, 0.0, n_v, n_u, n_c, c_names
        )
    end

    inv_vt = 1.0 / v_tot
    s1 = (V = v_v * inv_vt, U = v_u * inv_vt, C = v_c * inv_vt)
    st = (
        V = (v_v + v_vu + v_vc + v_vuc) * inv_vt,
        U = (v_u + v_vu + v_uc + v_vuc) * inv_vt,
        C = (v_c + v_vc + v_uc + v_vuc) * inv_vt,
    )
    third_vuc = v_vuc / 3.0
    phi_v = (v_v + 0.5 * v_vu + 0.5 * v_vc + third_vuc) * inv_vt
    phi_u = (v_u + 0.5 * v_vu + 0.5 * v_uc + third_vuc) * inv_vt
    phi_c = (v_c + 0.5 * v_vc + 0.5 * v_uc + third_vuc) * inv_vt
    sh = (V = phi_v, U = phi_u, C = phi_c)
    iv = (VU = v_vu, VC = v_vc, UC = v_uc, VUC = v_vuc)

    dom = if phi_v >= phi_u && phi_v >= phi_c
        :V
    elseif phi_u >= phi_c
        :U
    else
        :C
    end

    return ThreeAxisDecompositionResult(
        v_tot, s1, st, sh, iv, dom, phi_u, phi_c, phi_v, n_v, n_u, n_c, c_names
    )
end

function vuc_decomposition(
        f,
        v_draws,
        u_draws,
        conceptions;
        v_weights = nothing,
        u_weights = nothing,
        conception_weights = nothing,
        conception_names::Union{Nothing, AbstractVector} = nothing,
        within_variances = nothing
    )::ThreeAxisDecompositionResult
    v_vec = _extract_axis_draws(v_draws, "v_draws")
    u_vec = _extract_axis_draws(u_draws, "u_draws")
    c_vals, c_names_default = _extract_conceptions(conceptions)

    n_v = length(v_vec)
    n_u = length(u_vec)
    n_c = length(c_vals)
    c_names = conception_names === nothing ? c_names_default :
        _resolve_conception_names(n_c, conception_names)

    Y = Array{Float64, 3}(undef, n_v, n_u, n_c)
    for k in 1:n_c
        ck = c_vals[k]
        for j in 1:n_u
            uj = u_vec[j]
            for i in 1:n_v
                val = f(v_vec[i], uj, ck)
                val isa Real ||
                    throw(
                    SensitivityValidationError(
                        "f(v, u, c) must return a Real scalar, got $(typeof(val)) at ($i, $j, $k)"
                    )
                )
                vf = Float64(val)
                isfinite(vf) ||
                    throw(
                    SensitivityValidationError(
                        "f(v, u, c) returned non-finite value $val at ($i, $j, $k)"
                    )
                )
                Y[i, j, k] = vf
            end
        end
    end

    wv_arg = if within_variances === nothing || within_variances isa Real ||
            within_variances isa AbstractArray{<:Real, 3}
        within_variances
    else
        V_arr = Array{Float64, 3}(undef, n_v, n_u, n_c)
        for k in 1:n_c
            ck = c_vals[k]
            for j in 1:n_u
                uj = u_vec[j]
                for i in 1:n_v
                    val = within_variances(v_vec[i], uj, ck)
                    val isa Real || throw(
                        SensitivityValidationError(
                            "within_variances(v, u, c) must return a Real scalar, got $(typeof(val)) at ($i, $j, $k)"
                        )
                    )
                    vf = Float64(val)
                    (isfinite(vf) && vf >= 0.0) || throw(
                        SensitivityValidationError(
                            "within_variances(v, u, c) returned invalid value $val at ($i, $j, $k); expected finite and non-negative"
                        )
                    )
                    V_arr[i, j, k] = vf
                end
            end
        end
        V_arr
    end

    return vuc_decomposition(
        Y;
        v_weights = v_weights,
        u_weights = u_weights,
        conception_weights = conception_weights,
        conception_names = c_names,
        within_variances = wv_arg
    )
end
