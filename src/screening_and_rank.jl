# Screening, rank-based, and moment-independent global sensitivity methods:
# - Morris (1991) Elementary Effects with Campolongo et al. (2007) max-spread selection
# - Partial Rank Correlation Coefficients (PRCC) with exact t-test & bootstrap CIs
# - Borgonovo (2007) / Plischke et al. (2013) moment-independent delta via Silverman KDE
# - Exact tie-adjusted Spearman rank correlation and Kendall tau-b

# ==============================================================================
# 1. Tie-Adjusted Ranks, Spearman Correlation, and Kendall tau-b
# ==============================================================================

function _average_ranks(x::AbstractVector{Float64})::Vector{Float64}
    n = length(x)
    perm = sortperm(x)
    ranks = Vector{Float64}(undef, n)
    i = 1
    @inbounds while i <= n
        j = i
        while j < n && x[perm[j + 1]] == x[perm[i]]
            j += 1
        end
        avg_r = 0.5 * (i + j)
        for k in i:j
            ranks[perm[k]] = avg_r
        end
        i = j + 1
    end
    return ranks
end

function _ordinal_ranks(x::AbstractVector{Float64})::Vector{Int}
    n = length(x)
    perm = sortperm(x)
    ranks = Vector{Int}(undef, n)
    @inbounds for r in 1:n
        ranks[perm[r]] = r
    end
    return ranks
end

function _pearson_cor(x::AbstractVector{Float64}, y::AbstractVector{Float64})::Float64
    n = length(x)
    n >= 2 || return 0.0
    mx = Statistics.mean(x)
    my = Statistics.mean(y)
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    @inbounds for i in 1:n
        dx = x[i] - mx
        dy = y[i] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    end
    (sxx > 0.0 && syy > 0.0) || return 0.0
    return clamp(sxy / sqrt(sxx * syy), -1.0, 1.0)
end

"""
    spearman_cor(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) -> Float64

Compute the tie-adjusted Spearman rank correlation coefficient between equal-length real
vectors `x` and `y` using mid-ranks (matching R `cor(x, y, method = "spearman")` and
`scipy.stats.spearmanr`). Returns `0.0` if either vector is constant.
"""
function spearman_cor(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})::Float64
    length(x) == length(y) ||
        throw(
        SensitivityValidationError(
            "x and y must have the same length ($(length(x)) vs $(length(y)))"
        )
    )
    length(x) >= 2 ||
        throw(SensitivityValidationError("spearman_cor requires at least 2 observations"))
    xf = Float64.(collect(x))
    yf = Float64.(collect(y))
    return _pearson_cor(_average_ranks(xf), _average_ranks(yf))
end

"""
    kendall_tau(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) -> Float64

Compute the tie-adjusted Kendall ``\\tau_b`` rank correlation coefficient between
equal-length real vectors `x` and `y` (matching R `cor(x, y, method = "kendall")` and
`scipy.stats.kendalltau`). Returns `0.0` if either vector has no untied pairs.
"""
function kendall_tau(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})::Float64
    n = length(x)
    n == length(y) ||
        throw(
        SensitivityValidationError(
            "x and y must have the same length ($n vs $(length(y)))"
        )
    )
    n >= 2 || throw(SensitivityValidationError("kendall_tau requires at least 2 observations"))
    xf = Float64.(collect(x))
    yf = Float64.(collect(y))
    conc = 0
    disc = 0
    ties_x = 0
    ties_y = 0
    ties_xy = 0
    @inbounds for i in 1:(n - 1)
        xi = xf[i]
        yi = yf[i]
        for j in (i + 1):n
            dx = xi - xf[j]
            dy = yi - yf[j]
            if dx == 0.0 && dy == 0.0
                ties_xy += 1
            elseif dx == 0.0
                ties_x += 1
            elseif dy == 0.0
                ties_y += 1
            elseif (dx > 0.0) == (dy > 0.0)
                conc += 1
            else
                disc += 1
            end
        end
    end
    n0 = div(n * (n - 1), 2)
    denom_x = n0 - ties_x - ties_xy
    denom_y = n0 - ties_y - ties_xy
    (denom_x > 0 && denom_y > 0) || return 0.0
    return clamp((conc - disc) / sqrt(Float64(denom_x) * Float64(denom_y)), -1.0, 1.0)
end

# ==============================================================================
# 2. Morris Elementary Effects with Campolongo et al. (2007) Max-Spread Design
# ==============================================================================

"""
    MorrisDesign

One-at-a-time (OAT) Morris (1991) trajectory design selected by Campolongo et al. (2007)
max-spread optimization, returned by [`morris_trajectories`](@ref).

# Fields
- `X::Matrix{Float64}`: `(n_trajectories * (d + 1)) × d` design matrix mapped to the
  physical input domain / distributions.
- `U::Matrix{Float64}`: `(n_trajectories * (d + 1)) × d` unit-cube `[0, 1]^d` trajectory
  coordinates on the `n_levels` grid.
- `names::Vector{Symbol}`: input parameter names.
- `n_trajectories::Int`: number of selected OAT trajectories `r`.
- `n_levels::Int`: number of grid levels `p` (even integer `>= 2`).
- `delta::Float64`: unit-cube step size `p / (2 * (p - 1))`.
- `d::Int`: number of input parameters.
"""
struct MorrisDesign
    X::Matrix{Float64}
    U::Matrix{Float64}
    names::Vector{Symbol}
    n_trajectories::Int
    n_levels::Int
    delta::Float64
    d::Int
end

function Base.show(io::IO, m::MorrisDesign)
    print(
        io, "MorrisDesign(r=", m.n_trajectories, ", d=", m.d,
        ", p=", m.n_levels, ", delta=", round(m.delta; digits = 4),
        ", evals=", size(m.X, 1), ")"
    )
    return nothing
end

function EcologicalInterfaces.parameter_draws(design::MorrisDesign)
    cols = Tuple(copy(design.X[:, j]) for j in 1:(design.d))
    return NamedTuple{Tuple(design.names)}(cols)
end

function _random_morris_trajectory(
        d::Int, p::Int, delta::Float64, rng::AbstractRNG
    )::Matrix{Float64}
    # Start point x* on the grid {0, 1/(p-1), ..., (p/2 - 1)/(p-1)} so x* + delta <= 1,
    # then flip randomly per coordinate (exact Morris 1991 orientation matrix D*).
    half_levels = div(p, 2)
    step = 1.0 / (p - 1)
    x0 = Vector{Float64}(undef, d)
    dir = Vector{Float64}(undef, d)
    @inbounds for j in 1:d
        base_idx = rand(rng, 0:(half_levels - 1))
        if rand(rng, Bool)
            x0[j] = base_idx * step
            dir[j] = 1.0
        else
            x0[j] = base_idx * step + delta
            dir[j] = -1.0
        end
    end
    order = Random.randperm(rng, d)
    T = Matrix{Float64}(undef, d + 1, d)
    @inbounds for j in 1:d
        T[1, j] = x0[j]
    end
    @inbounds for step_k in 1:d
        for j in 1:d
            T[step_k + 1, j] = T[step_k, j]
        end
        col = order[step_k]
        T[step_k + 1, col] = clamp(T[step_k, col] + dir[col] * delta, 0.0, 1.0)
    end
    return T
end

function _trajectory_distance_sq(A::Matrix{Float64}, B::Matrix{Float64})::Float64
    m, d = size(A)
    dist_sum = 0.0
    @inbounds for i in 1:m, l in 1:m
        sq = 0.0
        for j in 1:d
            diff = A[i, j] - B[l, j]
            sq += diff * diff
        end
        dist_sum += sqrt(sq)
    end
    return dist_sum * dist_sum
end

function _campolongo_select(cands::Vector{Matrix{Float64}}, r::Int)::Vector{Int}
    M = length(cands)
    r >= M && return collect(1:M)
    r == 1 && return Int[1]

    D2 = zeros(Float64, M, M)
    best_i = 1
    best_j = 2
    best_d2 = -1.0
    @inbounds for i in 1:(M - 1)
        for j in (i + 1):M
            d2 = _trajectory_distance_sq(cands[i], cands[j])
            D2[i, j] = d2
            D2[j, i] = d2
            if d2 > best_d2
                best_d2 = d2
                best_i = i
                best_j = j
            end
        end
    end

    selected = Int[best_i, best_j]
    in_sel = falses(M)
    in_sel[best_i] = true
    in_sel[best_j] = true

    # Greedy addition maximizing sum of squared pairwise trajectory distances
    while length(selected) < r
        best_c = 0
        best_gain = -1.0
        @inbounds for c in 1:M
            in_sel[c] && continue
            gain = 0.0
            for s in selected
                gain += D2[c, s]
            end
            if gain > best_gain
                best_gain = gain
                best_c = c
            end
        end
        push!(selected, best_c)
        in_sel[best_c] = true
    end

    # 1-swap local search refinement (Campolongo et al. 2007)
    for _ in 1:20
        improved = false
        for pos in 1:r
            s_out = selected[pos]
            curr_contrib = 0.0
            @inbounds for k in 1:r
                k == pos && continue
                curr_contrib += D2[s_out, selected[k]]
            end
            best_c = 0
            best_new = curr_contrib
            @inbounds for c in 1:M
                in_sel[c] && continue
                cand_contrib = 0.0
                for k in 1:r
                    k == pos && continue
                    cand_contrib += D2[c, selected[k]]
                end
                if cand_contrib > best_new + 1.0e-12
                    best_new = cand_contrib
                    best_c = c
                end
            end
            if best_c > 0
                in_sel[s_out] = false
                in_sel[best_c] = true
                selected[pos] = best_c
                improved = true
            end
        end
        improved || break
    end

    sort!(selected)
    return selected
end

"""
    morris_trajectories(dists_or_bounds; n_trajectories = 20, n_levels = 4,
                        n_candidates = max(5 * n_trajectories, 100),
                        names = nothing, rng = Xoshiro(1)) -> MorrisDesign

Generate `n_trajectories` one-at-a-time Morris (1991) screening trajectories on an
`n_levels`-grid (even integer `p >= 2`, step `Δ = p / (2 * (p - 1))`) using Campolongo
et al. (2007) max-spread subset selection from `n_candidates` candidate trajectories.
"""
function morris_trajectories(
        dists_or_bounds;
        n_trajectories::Integer = 20,
        n_levels::Integer = 4,
        n_candidates::Integer = max(5 * Int(n_trajectories), 100),
        names::Union{Nothing, AbstractVector} = nothing,
        rng::AbstractRNG = Xoshiro(1)
    )::MorrisDesign
    r = Int(n_trajectories)
    p = Int(n_levels)
    M = Int(n_candidates)
    r >= 2 || throw(SensitivityValidationError("n_trajectories must be >= 2, got $n_trajectories"))
    (p >= 2 && iseven(p)) ||
        throw(SensitivityValidationError("n_levels must be an even integer >= 2, got $n_levels"))
    M >= r ||
        throw(SensitivityValidationError("n_candidates ($M) must be >= n_trajectories ($r)"))

    spec = _parse_input_spec(dists_or_bounds; names)
    d = length(spec.dists)
    delta = p / (2.0 * (p - 1))

    cands = Vector{Matrix{Float64}}(undef, M)
    for m in 1:M
        cands[m] = _random_morris_trajectory(d, p, delta, rng)
    end
    chosen = _campolongo_select(cands, r)

    U = Matrix{Float64}(undef, r * (d + 1), d)
    @inbounds for (t, idx) in enumerate(chosen)
        row0 = (t - 1) * (d + 1)
        T = cands[idx]
        for k in 1:(d + 1), j in 1:d
            U[row0 + k, j] = T[k, j]
        end
    end
    X = _map_unit_matrix(U, spec.dists)
    return MorrisDesign(X, U, spec.names, r, p, delta, d)
end

"""
    MorrisResult

Result of Morris (1991) / Campolongo et al. (2007) elementary-effects screening returned
by [`morris_screening`](@ref). Implements the `Tables.jl` row and column interfaces.

# Fields
- `names::Vector{Symbol}`: input parameter names.
- `mu::Vector{Float64}`: mean signed elementary effect ``\\mu_i``.
- `mu_star::Vector{Float64}`: mean absolute elementary effect ``\\mu_i^*``.
- `sigma::Vector{Float64}`: sample standard deviation of elementary effects ``\\sigma_i``.
- `sigma_over_mu_star::Vector{Float64}`: nonlinearity/interaction ratio ``\\sigma_i / \\mu_i^*``.
- `elementary_effects::Matrix{Float64}`: `n_trajectories × d` matrix of elementary effects.
- `mu_star_ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}`: optional percentile
  bootstrap confidence intervals for ``\\mu_i^*``.
- `n_trajectories::Int`: number of OAT trajectories `r`.
- `n_levels::Int`: number of grid levels `p` (`0` if inferred from arbitrary `X`).
- `delta::Float64`: unit-cube step size (`NaN` when using exact physical step mode).
- `level::Float64`: confidence interval coverage level.
"""
struct MorrisResult
    names::Vector{Symbol}
    mu::Vector{Float64}
    mu_star::Vector{Float64}
    sigma::Vector{Float64}
    sigma_over_mu_star::Vector{Float64}
    elementary_effects::Matrix{Float64}
    mu_star_ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}
    n_trajectories::Int
    n_levels::Int
    delta::Float64
    level::Float64
end

Base.length(r::MorrisResult) = length(r.names)

function Base.show(io::IO, r::MorrisResult)
    print(
        io, "MorrisResult(d=", length(r.names), ", r=", r.n_trajectories,
        ", max_mu_star=", round(maximum(r.mu_star); sigdigits = 4), ")"
    )
    return nothing
end

const _MORRIS_COLS = (
    :parameter, :mu, :mu_star, :mu_star_lower, :mu_star_upper,
    :sigma, :sigma_over_mu_star,
)
const _MORRIS_TYPES = (
    Symbol, Float64, Float64, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{MorrisResult}) = true
Tables.rowaccess(::Type{MorrisResult}) = true
Tables.columnaccess(::Type{MorrisResult}) = true
Tables.schema(::MorrisResult) = Tables.Schema(_MORRIS_COLS, _MORRIS_TYPES)

function Tables.columns(r::MorrisResult)
    d = length(r.names)
    lo = r.mu_star_ci === nothing ? fill(NaN, d) : Float64[ci[1] for ci in r.mu_star_ci]
    hi = r.mu_star_ci === nothing ? fill(NaN, d) : Float64[ci[2] for ci in r.mu_star_ci]
    return NamedTuple{_MORRIS_COLS}(
        (
            copy(r.names), copy(r.mu), copy(r.mu_star), lo, hi,
            copy(r.sigma), copy(r.sigma_over_mu_star),
        )
    )
end

function Tables.rows(r::MorrisResult)
    cols = Tables.columns(r)
    d = length(r.names)
    out = Vector{NamedTuple{_MORRIS_COLS, Tuple{_MORRIS_TYPES...}}}(undef, d)
    @inbounds for i in 1:d
        out[i] = NamedTuple{_MORRIS_COLS}(
            (
                cols.parameter[i], cols.mu[i], cols.mu_star[i], cols.mu_star_lower[i],
                cols.mu_star_upper[i], cols.sigma[i], cols.sigma_over_mu_star[i],
            )
        )
    end
    return out
end

function _morris_from_ee(
        ee::Matrix{Float64},
        pnames::Vector{Symbol},
        n_levels::Int,
        delta::Float64,
        n_boot::Int,
        level::Float64,
        rng::AbstractRNG
    )::MorrisResult
    r, d = size(ee)
    mu = Vector{Float64}(undef, d)
    mu_star = Vector{Float64}(undef, d)
    sigma = Vector{Float64}(undef, d)
    ratio = Vector{Float64}(undef, d)
    @inbounds for j in 1:d
        col = @view ee[:, j]
        mu[j] = Statistics.mean(col)
        ms = 0.0
        for t in 1:r
            ms += abs(col[t])
        end
        ms /= r
        mu_star[j] = ms
        sigma[j] = r > 1 ? Statistics.std(col; corrected = true) : 0.0
        ratio[j] = ms > 0.0 ? sigma[j] / ms : NaN
    end

    ci = if n_boot > 0
        alpha = 0.5 * (1.0 - level)
        boot_ms = Matrix{Float64}(undef, n_boot, d)
        for b in 1:n_boot
            for j in 1:d
                acc = 0.0
                @inbounds for _ in 1:r
                    acc += abs(ee[rand(rng, 1:r), j])
                end
                boot_ms[b, j] = acc / r
            end
        end
        Tuple{Float64, Float64}[
            (
                Float64(Statistics.quantile(@view(boot_ms[:, j]), alpha)),
                Float64(Statistics.quantile(@view(boot_ms[:, j]), 1.0 - alpha)),
            ) for j in 1:d
        ]
    else
        nothing
    end

    return MorrisResult(pnames, mu, mu_star, sigma, ratio, ee, ci, r, n_levels, delta, level)
end

"""
    morris_screening(f, dists_or_bounds; n_trajectories = 20, n_levels = 4,
                     n_candidates = max(5 * n_trajectories, 100), n_boot = 200,
                     level = 0.95, names = nothing, scale_mode = :unit_delta,
                     rng = Xoshiro(1)) -> MorrisResult
    morris_screening(design::MorrisDesign, y; n_boot = 0, level = 0.95,
                     scale_mode = :unit_delta, rng = Xoshiro(1)) -> MorrisResult
    morris_screening(X::AbstractMatrix, y; delta = nothing, n_levels = 4,
                     n_boot = 0, level = 0.95, names = nothing,
                     scale_mode = (delta === nothing ? :exact_step : :unit_delta),
                     rng = Xoshiro(1)) -> MorrisResult

Perform Morris (1991) / Campolongo et al. (2007) elementary-effects screening, returning
``\\mu_i``, ``\\mu_i^*``, ``\\sigma_i``, and the nonlinearity/interaction ratio
``\\sigma_i / \\mu_i^*``.

# Step-size scaling modes
- `:unit_delta` (default when `design` or `delta` is supplied): divides the signed output
  increment by the dimensionless unit-cube step `Δ = p / (2 * (p - 1))`, matching Python
  `SALib.analyze.morris(..., scaled=False)` and CRAN `sensitivity::morris(..., scale=TRUE)`
  to machine precision.
- `:exact_step`: divides each output increment `y[k+1] - y[k]` by the exact physical input
  step `X[k+1, j] - X[k, j]`, matching CRAN `sensitivity::morris(..., scale=FALSE)` to
  machine precision.
"""
function morris_screening(
        X::AbstractMatrix{<:Real},
        y::AbstractVector{<:Real};
        delta::Union{Nothing, Real} = nothing,
        n_levels::Integer = 4,
        n_boot::Integer = 0,
        level::Real = 0.95,
        names::Union{Nothing, AbstractVector} = nothing,
        scale_mode::Symbol = (delta === nothing ? :exact_step : :unit_delta),
        rng::AbstractRNG = Xoshiro(1)
    )::MorrisResult
    scale_mode in (:unit_delta, :exact_step) ||
        throw(SensitivityValidationError("scale_mode must be :unit_delta or :exact_step, got :$scale_mode"))
    n, d = size(X)
    d >= 1 || throw(SensitivityValidationError("X must have at least 1 column"))
    length(y) == n ||
        throw(SensitivityValidationError("length(y) ($(length(y))) must equal size(X, 1) ($n)"))
    n % (d + 1) == 0 ||
        throw(
        SensitivityValidationError(
            "number of rows ($n) must be a multiple of d + 1 ($(d + 1))"
        )
    )
    r = div(n, d + 1)
    r >= 1 || throw(SensitivityValidationError("at least 1 trajectory is required"))
    nb = Int(n_boot)
    nb >= 0 || throw(SensitivityValidationError("n_boot must be nonnegative, got $n_boot"))
    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) ||
        throw(SensitivityValidationError("level must lie strictly in (0, 1), got $level"))

    p = Int(n_levels)
    delta_val = if scale_mode === :unit_delta
        dv = delta === nothing ? p / (2.0 * (p - 1)) : Float64(delta)
        (isfinite(dv) && dv > 0.0) ||
            throw(SensitivityValidationError("delta must be positive and finite, got $dv"))
        dv
    else
        delta === nothing ? NaN : Float64(delta)
    end

    Xf = Float64.(Matrix(X))
    yf = Float64.(collect(y))
    (all(isfinite, Xf) && all(isfinite, yf)) ||
        throw(SensitivityValidationError("X and y must contain finite values"))

    ee = Matrix{Float64}(undef, r, d)
    seen = falses(d)
    @inbounds for t in 1:r
        row0 = (t - 1) * (d + 1)
        fill!(seen, false)
        for step_k in 1:d
            r1 = row0 + step_k
            r2 = r1 + 1
            changed_col = 0
            dx_max = 0.0
            n_changed = 0
            for j in 1:d
                dx = Xf[r2, j] - Xf[r1, j]
                if abs(dx) > 1.0e-12
                    n_changed += 1
                    changed_col = j
                    dx_max = dx
                end
            end
            n_changed == 1 ||
                throw(
                SensitivityValidationError(
                    "trajectory $t step $step_k changed $n_changed coordinates (expected exactly 1 for OAT Morris trajectory)"
                )
            )
            seen[changed_col] &&
                throw(
                SensitivityValidationError(
                    "trajectory $t moved coordinate $changed_col more than once"
                )
            )
            seen[changed_col] = true
            dy = yf[r2] - yf[r1]
            if scale_mode === :unit_delta
                ee[t, changed_col] = (dx_max > 0.0 ? dy : -dy) / delta_val
            else
                ee[t, changed_col] = dy / dx_max
            end
        end
    end

    pnames = _default_names(d, names)
    return _morris_from_ee(ee, pnames, p, delta_val, nb, lvl, rng)
end

function morris_screening(
        design::MorrisDesign,
        y::AbstractVector{<:Real};
        n_boot::Integer = 0,
        level::Real = 0.95,
        scale_mode::Symbol = :unit_delta,
        rng::AbstractRNG = Xoshiro(1)
    )::MorrisResult
    X_ref = scale_mode === :unit_delta ? design.U : design.X
    return morris_screening(
        X_ref, y;
        delta = design.delta,
        n_levels = design.n_levels,
        n_boot,
        level,
        names = design.names,
        scale_mode,
        rng
    )
end

function morris_screening(
        f,
        dists_or_bounds;
        n_trajectories::Integer = 20,
        n_levels::Integer = 4,
        n_candidates::Integer = max(5 * Int(n_trajectories), 100),
        n_boot::Integer = 200,
        level::Real = 0.95,
        names::Union{Nothing, AbstractVector} = nothing,
        scale_mode::Symbol = :unit_delta,
        rng::AbstractRNG = Xoshiro(1)
    )::MorrisResult
    design = morris_trajectories(
        dists_or_bounds; n_trajectories, n_levels, n_candidates, names, rng
    )
    y = _eval_rows(f, design.X)
    return morris_screening(design, y; n_boot, level, scale_mode, rng)
end

# ==============================================================================
# 3. Partial Rank Correlation Coefficients (PRCC)
# ==============================================================================

"""
    PRCCResult

Partial Rank Correlation Coefficient (PRCC) sensitivity analysis result returned by
[`prcc`](@ref), providing exact Spearman rank partial correlations controlling linearly for
all other ranked inputs, marginal Spearman correlations, exact two-sided Student-`t`
p-values (`df = n - d - 1`), and optional percentile bootstrap confidence intervals.
Implements the `Tables.jl` row and column interfaces.

# Fields
- `names::Vector{Symbol}`: input parameter names.
- `prcc::Vector{Float64}`: partial rank correlation coefficients in `[-1, 1]`.
- `spearman::Vector{Float64}`: marginal Spearman rank correlation coefficients.
- `t_statistic::Vector{Float64}`: Student-`t` test statistics.
- `p_value::Vector{Float64}`: exact two-sided `p`-values with `df = n_samples - d - 1`.
- `ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}`: optional bootstrap CIs.
- `n_samples::Int`: number of observations `n`.
- `df::Int`: degrees of freedom `n - d - 1`.
- `n_boot::Int`: number of bootstrap resamples (`0` if CIs disabled).
- `level::Float64`: confidence interval coverage level.
"""
struct PRCCResult
    names::Vector{Symbol}
    prcc::Vector{Float64}
    spearman::Vector{Float64}
    t_statistic::Vector{Float64}
    p_value::Vector{Float64}
    ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}
    n_samples::Int
    df::Int
    n_boot::Int
    level::Float64
end

Base.length(r::PRCCResult) = length(r.names)

function Base.show(io::IO, r::PRCCResult)
    print(
        io, "PRCCResult(d=", length(r.names), ", n=", r.n_samples,
        ", df=", r.df, ", max_abs_prcc=", round(maximum(abs, r.prcc); digits = 3), ")"
    )
    return nothing
end

const _PRCC_COLS = (
    :parameter, :prcc, :ci_lower, :ci_upper, :spearman, :t_statistic, :p_value,
)
const _PRCC_TYPES = (
    Symbol, Float64, Float64, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{PRCCResult}) = true
Tables.rowaccess(::Type{PRCCResult}) = true
Tables.columnaccess(::Type{PRCCResult}) = true
Tables.schema(::PRCCResult) = Tables.Schema(_PRCC_COLS, _PRCC_TYPES)

function Tables.columns(r::PRCCResult)
    d = length(r.names)
    lo = r.ci === nothing ? fill(NaN, d) : Float64[c[1] for c in r.ci]
    hi = r.ci === nothing ? fill(NaN, d) : Float64[c[2] for c in r.ci]
    return NamedTuple{_PRCC_COLS}(
        (
            copy(r.names), copy(r.prcc), lo, hi,
            copy(r.spearman), copy(r.t_statistic), copy(r.p_value),
        )
    )
end

function Tables.rows(r::PRCCResult)
    cols = Tables.columns(r)
    d = length(r.names)
    out = Vector{NamedTuple{_PRCC_COLS, Tuple{_PRCC_TYPES...}}}(undef, d)
    @inbounds for i in 1:d
        out[i] = NamedTuple{_PRCC_COLS}(
            (
                cols.parameter[i], cols.prcc[i], cols.ci_lower[i], cols.ci_upper[i],
                cols.spearman[i], cols.t_statistic[i], cols.p_value[i],
            )
        )
    end
    return out
end

function _prcc_point_estimates(
        X::AbstractMatrix{Float64}, y::AbstractVector{Float64}
    )::Tuple{Vector{Float64}, Vector{Float64}}
    n, d = size(X)
    # Rank-transform X and y
    R = Matrix{Float64}(undef, n, d + 1)
    for j in 1:d
        R[:, j] .= _average_ranks(collect(@view X[:, j]))
    end
    R[:, d + 1] .= _average_ranks(y)

    # Standardize columns to form correlation matrix C
    sds = Vector{Float64}(undef, d + 1)
    Z = Matrix{Float64}(undef, n, d + 1)
    for j in 1:(d + 1)
        col = @view R[:, j]
        m = Statistics.mean(col)
        s = Statistics.std(col; corrected = true)
        sds[j] = s
        if s > 0.0
            @inbounds for i in 1:n
                Z[i, j] = (col[i] - m) / s
            end
        else
            @inbounds for i in 1:n
                Z[i, j] = 0.0
            end
        end
    end

    C = (Z' * Z) ./ (n - 1)
    spear = Float64[clamp(C[j, d + 1], -1.0, 1.0) for j in 1:d]

    if sds[d + 1] == 0.0
        return zeros(Float64, d), spear
    end

    active = Int[j for j in 1:d if sds[j] > 0.0]
    isempty(active) && return zeros(Float64, d), spear
    if length(active) == 1
        out = zeros(Float64, d)
        out[active[1]] = spear[active[1]]
        return out, spear
    end

    # Fast exact precision-matrix inversion when active submatrix is positive definite
    idx_sub = vcat(active, Int[d + 1])
    C_sub = Symmetric(C[idx_sub, idx_sub])
    F = LinearAlgebra.cholesky(C_sub; check = false)
    if LinearAlgebra.issuccess(F)
        P = inv(F)
        k = length(idx_sub)
        p_yy = P[k, k]
        out = zeros(Float64, d)
        @inbounds for (pos, j) in enumerate(active)
            denom = sqrt(max(P[pos, pos] * p_yy, 0.0))
            out[j] = denom > 0.0 ? clamp(-P[pos, k] / denom, -1.0, 1.0) : 0.0
        end
        return out, spear
    end

    # Rank-deficient fallback: exact residual correlation via QR (matching sensitivity::pcc)
    out = zeros(Float64, d)
    ry = R[:, d + 1]
    for j in active
        others = Int[c for c in active if c != j]
        A = hcat(ones(Float64, n), R[:, others])
        qrA = LinearAlgebra.qr(A, LinearAlgebra.ColumnNorm())
        res_y = ry .- A * (qrA \ ry)
        rj = R[:, j]
        res_j = rj .- A * (qrA \ rj)
        out[j] = _pearson_cor(res_j, res_y)
    end
    return out, spear
end

"""
    prcc(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
         names = nothing, n_boot = 0, level = 0.95, rng = Xoshiro(1)) -> PRCCResult

Compute exact Partial Rank Correlation Coefficients (PRCC) between each column of `X`
(`n × d`) and model output `y` (length `n`), matching CRAN `sensitivity::pcc(X, y, rank=TRUE)`
to machine precision.

Uses precision-matrix inversion of the Spearman rank correlation matrix (with automatic
column-pivoted QR residual regression fallback for collinear inputs), exact two-sided
Student-`t` p-values with `df = n - d - 1`, and optional percentile bootstrap confidence
intervals (`n_boot > 0`).
"""
function prcc(
        X::AbstractMatrix{<:Real},
        y::AbstractVector{<:Real};
        names::Union{Nothing, AbstractVector} = nothing,
        n_boot::Integer = 0,
        level::Real = 0.95,
        rng::AbstractRNG = Xoshiro(1)
    )::PRCCResult
    n, d = size(X)
    d >= 1 || throw(SensitivityValidationError("X must have at least 1 column"))
    length(y) == n ||
        throw(SensitivityValidationError("length(y) ($(length(y))) must equal size(X, 1) ($n)"))
    n > d + 1 ||
        throw(
        SensitivityValidationError(
            "prcc requires n > d + 1 observations (got n=$n, d=$d)"
        )
    )
    nb = Int(n_boot)
    nb >= 0 || throw(SensitivityValidationError("n_boot must be nonnegative, got $n_boot"))
    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) ||
        throw(SensitivityValidationError("level must lie strictly in (0, 1), got $level"))

    Xf = Float64.(Matrix(X))
    yf = Float64.(collect(y))
    (all(isfinite, Xf) && all(isfinite, yf)) ||
        throw(SensitivityValidationError("X and y must contain finite values"))

    pnames = _default_names(d, names)
    vals, spear = _prcc_point_estimates(Xf, yf)
    df = n - d - 1
    tdist = Distributions.TDist(df)
    t_stats = Vector{Float64}(undef, d)
    p_vals = Vector{Float64}(undef, d)
    @inbounds for j in 1:d
        r = vals[j]
        if abs(r) >= 1.0 - 1.0e-15
            t_stats[j] = r >= 0.0 ? Inf : -Inf
            p_vals[j] = 0.0
        else
            t = r * sqrt(df / (1.0 - r * r))
            t_stats[j] = t
            p_vals[j] = 2.0 * Float64(Distributions.ccdf(tdist, abs(t)))
        end
    end

    ci = if nb > 0
        alpha = 0.5 * (1.0 - lvl)
        boot_mat = Matrix{Float64}(undef, nb, d)
        X_b = Matrix{Float64}(undef, n, d)
        y_b = Vector{Float64}(undef, n)
        for b in 1:nb
            @inbounds for i in 1:n
                ik = rand(rng, 1:n)
                y_b[i] = yf[ik]
                for j in 1:d
                    X_b[i, j] = Xf[ik, j]
                end
            end
            bv, _ = _prcc_point_estimates(X_b, y_b)
            @inbounds for j in 1:d
                boot_mat[b, j] = bv[j]
            end
        end
        Tuple{Float64, Float64}[
            (
                Float64(Statistics.quantile(@view(boot_mat[:, j]), alpha)),
                Float64(Statistics.quantile(@view(boot_mat[:, j]), 1.0 - alpha)),
            ) for j in 1:d
        ]
    else
        nothing
    end

    return PRCCResult(pnames, vals, spear, t_stats, p_vals, ci, n, df, nb, lvl)
end

# ==============================================================================
# 4. Borgonovo (2007) / Plischke et al. (2013) Moment-Independent Delta Index
# ==============================================================================

"""
    BorgonovoResult

Borgonovo (2007) / Plischke et al. (2013) moment-independent ``\\delta`` density-shift
sensitivity analysis result returned by [`borgonovo_delta`](@ref). Implements the
`Tables.jl` row and column interfaces.

# Fields
- `names::Vector{Symbol}`: input parameter names.
- `delta::Vector{Float64}`: moment-independent ``\\delta_i \\in [0, 1]`` indices
  (bias-corrected if `bias_correct = true` and `n_boot > 0`, otherwise equal to `delta_raw`).
- `delta_raw::Vector{Float64}`: plug-in Silverman-KDE ``\\hat{\\delta}_i`` (matching
  `SALib.analyze.delta.calc_delta`).
- `ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}`: optional percentile bootstrap CIs.
- `n_bins::Int`: number of equal-frequency conditional bins `M`.
- `n_samples::Int`: sample size `N`.
- `n_boot::Int`: number of bootstrap resamples.
- `level::Float64`: confidence interval coverage level.
"""
struct BorgonovoResult
    names::Vector{Symbol}
    delta::Vector{Float64}
    delta_raw::Vector{Float64}
    ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}
    n_bins::Int
    n_samples::Int
    n_boot::Int
    level::Float64
end

Base.length(r::BorgonovoResult) = length(r.names)

function Base.show(io::IO, r::BorgonovoResult)
    print(
        io, "BorgonovoResult(d=", length(r.names), ", n=", r.n_samples,
        ", bins=", r.n_bins, ", max_delta=", round(maximum(r.delta); digits = 3), ")"
    )
    return nothing
end

const _BORGONOVO_COLS = (
    :parameter, :delta, :delta_raw, :ci_lower, :ci_upper,
)
const _BORGONOVO_TYPES = (
    Symbol, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{BorgonovoResult}) = true
Tables.rowaccess(::Type{BorgonovoResult}) = true
Tables.columnaccess(::Type{BorgonovoResult}) = true
Tables.schema(::BorgonovoResult) = Tables.Schema(_BORGONOVO_COLS, _BORGONOVO_TYPES)

function Tables.columns(r::BorgonovoResult)
    d = length(r.names)
    lo = r.ci === nothing ? fill(NaN, d) : Float64[c[1] for c in r.ci]
    hi = r.ci === nothing ? fill(NaN, d) : Float64[c[2] for c in r.ci]
    return NamedTuple{_BORGONOVO_COLS}(
        (copy(r.names), copy(r.delta), copy(r.delta_raw), lo, hi)
    )
end

function Tables.rows(r::BorgonovoResult)
    cols = Tables.columns(r)
    d = length(r.names)
    out = Vector{NamedTuple{_BORGONOVO_COLS, Tuple{_BORGONOVO_TYPES...}}}(undef, d)
    @inbounds for i in 1:d
        out[i] = NamedTuple{_BORGONOVO_COLS}(
            (cols.parameter[i], cols.delta[i], cols.delta_raw[i], cols.ci_lower[i], cols.ci_upper[i])
        )
    end
    return out
end

function _silverman_kde(y::AbstractVector{Float64}, grid::AbstractVector{Float64})::Vector{Float64}
    n = length(y)
    ng = length(grid)
    out = zeros(Float64, ng)
    n >= 2 || return out
    s = Statistics.std(y; corrected = true)
    s > 0.0 || return out
    # Exact scipy.stats.gaussian_kde(y, bw_method="silverman") bandwidth
    bw = (0.75 * n)^(-0.2) * s
    inv_bw = 1.0 / bw
    norm_const = inv_bw / (n * sqrt(2.0 * Float64(pi)))
    @inbounds for g in 1:ng
        xg = grid[g]
        acc = 0.0
        for i in 1:n
            z = (xg - y[i]) * inv_bw
            acc += exp(-0.5 * z * z)
        end
        out[g] = norm_const * acc
    end
    return out
end

function _trapezoid(f::AbstractVector{Float64}, x::AbstractVector{Float64})::Float64
    acc = 0.0
    @inbounds for i in 1:(length(x) - 1)
        acc += 0.5 * (f[i] + f[i + 1]) * (x[i + 1] - x[i])
    end
    return acc
end

function _calc_borgonovo_column(
        y::AbstractVector{Float64},
        fy::AbstractVector{Float64},
        ygrid::AbstractVector{Float64},
        x::AbstractVector{Float64},
        m_edges::AbstractVector{Float64}
    )::Float64
    N = length(y)
    xr = _ordinal_ranks(x)
    n_bins = length(m_edges) - 1
    d_hat = 0.0
    y_sub = Float64[]
    sizehint!(y_sub, div(N, n_bins) + 2)
    diff_buf = Vector{Float64}(undef, length(ygrid))
    for b in 1:n_bins
        lo = m_edges[b]
        hi = m_edges[b + 1]
        empty!(y_sub)
        @inbounds for i in 1:N
            if xr[i] > lo && xr[i] <= hi
                push!(y_sub, y[i])
            end
        end
        nm = length(y_sub)
        nm < 2 && continue
        ymin, ymax = extrema(y_sub)
        ymax > ymin || continue
        fyc = _silverman_kde(y_sub, ygrid)
        @inbounds for g in eachindex(ygrid)
            diff_buf[g] = abs(fy[g] - fyc[g])
        end
        d_hat += (nm / (2.0 * N)) * _trapezoid(diff_buf, ygrid)
    end
    return clamp(d_hat, 0.0, 1.0)
end

function _borgonovo_all_cols(
        X::AbstractMatrix{Float64},
        y::AbstractVector{Float64},
        M::Int,
        n_grid::Int
    )::Vector{Float64}
    N, d = size(X)
    ymin, ymax = extrema(y)
    ymax > ymin || return zeros(Float64, d)
    ygrid = collect(range(ymin, ymax; length = n_grid))
    fy = _silverman_kde(y, ygrid)
    m_edges = collect(range(0.0, Float64(N); length = M + 1))
    deltas = Vector{Float64}(undef, d)
    for j in 1:d
        deltas[j] = _calc_borgonovo_column(y, fy, ygrid, collect(@view X[:, j]), m_edges)
    end
    return deltas
end

"""
    borgonovo_delta(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                    n_bins = 10, n_grid = 100, bias_correct = false,
                    names = nothing, n_boot = 0, level = 0.95,
                    rng = Xoshiro(1)) -> BorgonovoResult

Estimate the Borgonovo (2007) moment-independent density-shift sensitivity index

```math
\\delta_i = \\frac{1}{2} \\mathbb{E}_{X_i}\\!\\left[
    \\int |f_Y(y) - f_{Y \\mid X_i}(y)|\\,dy
\\right] \\in [0, 1]
```

using Plischke et al. (2013) equal-frequency quantile binning and Silverman Gaussian
kernel density estimation, matching `SALib.analyze.delta.calc_delta` to machine precision
on identical inputs and bin partitions (`n_grid = 100`). Pass `n_bins = nothing` to use
the Plischke / SALib adaptive bin-count rule.
"""
function borgonovo_delta(
        X::AbstractMatrix{<:Real},
        y::AbstractVector{<:Real};
        n_bins::Union{Nothing, Integer} = 10,
        n_grid::Integer = 100,
        bias_correct::Bool = false,
        names::Union{Nothing, AbstractVector} = nothing,
        n_boot::Integer = 0,
        level::Real = 0.95,
        rng::AbstractRNG = Xoshiro(1)
    )::BorgonovoResult
    N, d = size(X)
    d >= 1 || throw(SensitivityValidationError("X must have at least 1 column"))
    length(y) == N ||
        throw(SensitivityValidationError("length(y) ($(length(y))) must equal size(X, 1) ($N)"))
    N >= 10 || throw(SensitivityValidationError("borgonovo_delta requires at least 10 samples, got $N"))
    ng = Int(n_grid)
    ng >= 10 || throw(SensitivityValidationError("n_grid must be >= 10, got $n_grid"))
    M = if n_bins === nothing
        expo = 2.0 / (7.0 + tanh((1500.0 - N) / 500.0))
        max(2, round(Int, min(ceil(Int, N^expo), 48)))
    else
        mi = Int(n_bins)
        (2 <= mi <= div(N, 2)) ||
            throw(
            SensitivityValidationError(
                "n_bins must lie in 2:$(div(N, 2)) for N=$N, got $n_bins"
            )
        )
        mi
    end
    nb = Int(n_boot)
    nb >= 0 || throw(SensitivityValidationError("n_boot must be nonnegative, got $n_boot"))
    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) ||
        throw(SensitivityValidationError("level must lie strictly in (0, 1), got $level"))

    Xf = Float64.(Matrix(X))
    yf = Float64.(collect(y))
    (all(isfinite, Xf) && all(isfinite, yf)) ||
        throw(SensitivityValidationError("X and y must contain finite values"))

    pnames = _default_names(d, names)
    raw = _borgonovo_all_cols(Xf, yf, M, ng)
    final_delta = copy(raw)

    ci = if nb > 0
        alpha = 0.5 * (1.0 - lvl)
        boot_mat = Matrix{Float64}(undef, nb, d)
        X_b = Matrix{Float64}(undef, N, d)
        y_b = Vector{Float64}(undef, N)
        for b in 1:nb
            @inbounds for i in 1:N
                ik = rand(rng, 1:N)
                y_b[i] = yf[ik]
                for j in 1:d
                    X_b[i, j] = Xf[ik, j]
                end
            end
            bd = _borgonovo_all_cols(X_b, y_b, M, ng)
            @inbounds for j in 1:d
                boot_mat[b, j] = bd[j]
            end
        end
        if bias_correct
            for j in 1:d
                final_delta[j] = clamp(
                    2.0 * raw[j] - Statistics.mean(@view(boot_mat[:, j])), 0.0, 1.0
                )
            end
        end
        Tuple{Float64, Float64}[
            (
                Float64(Statistics.quantile(@view(boot_mat[:, j]), alpha)),
                Float64(Statistics.quantile(@view(boot_mat[:, j]), 1.0 - alpha)),
            ) for j in 1:d
        ]
    else
        nothing
    end

    return BorgonovoResult(pnames, final_delta, raw, ci, M, N, nb, lvl)
end
