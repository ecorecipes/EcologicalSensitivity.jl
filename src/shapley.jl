# Shapley effects for correlated and interacting inputs (Owen 2014; Song, Nelson & Staum
# 2016; Broto, Bachoc & Depecker 2020; CRAN sensitivity::shapleyPermEx / shapleyPermRand):
# - Closed-form analytical `linear_gaussian_shapley(beta, Sigma)`
# - Exact and random permutation `shapley_effects(f, sampler_cond, d; ...)`
# - Evaluation-vector `shapley_effects_from_evals` for bit-exact parity with R sensitivity
# - Sample-based nearest-neighbour (`:knn`) and conditional-Gaussian (`:gaussian`)
#   `shapley_effects_from_samples(X, y; ...)`

"""
    ShapleyResult

Shapley variance-attribution sensitivity result returned by [`shapley_effects`](@ref),
[`linear_gaussian_shapley`](@ref), or [`shapley_effects_from_samples`](@ref). Implements
the `Tables.jl` row and column interfaces.

Even under arbitrarily strong input correlations (where classical Sobol indices fail and
lose additivity), Shapley effects satisfy the exact efficiency identity
``\\sum_{i=1}^d \\mathrm{Sh}_i = 1``.

# Fields
- `names::Vector{Symbol}`: input parameter names.
- `shapley::Vector{Float64}`: Shapley effects ``\\mathrm{Sh}_i`` summing to `1.0`.
- `std_error::Vector{Float64}`: Monte Carlo standard errors (`0.0` for analytical or
  deterministic sample estimators).
- `ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}`: optional confidence intervals.
- `first_order::Union{Nothing, Vector{Float64}}`: optional first-order variance shares
  ``\\mathrm{Var}(\\mathbb{E}[Y \\mid X_i]) / \\mathrm{Var}(Y)``.
- `total_order::Union{Nothing, Vector{Float64}}`: optional total variance shares
  ``\\mathbb{E}[\\mathrm{Var}(Y \\mid X_{-i})] / \\mathrm{Var}(Y)``.
- `variance::Float64`: total output variance ``\\mathrm{Var}(Y)``.
- `mode::Symbol`: estimation mode (`:exact_perm`, `:random_perm`, `:linear_gaussian`,
  `:sample_knn`, or `:sample_gaussian`).
- `n_perms::Int`: number of permutations used (`0` for subset-exact analytical methods).
- `level::Float64`: confidence interval coverage level.
"""
struct ShapleyResult
    names::Vector{Symbol}
    shapley::Vector{Float64}
    std_error::Vector{Float64}
    ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}
    first_order::Union{Nothing, Vector{Float64}}
    total_order::Union{Nothing, Vector{Float64}}
    variance::Float64
    mode::Symbol
    n_perms::Int
    level::Float64
end

Base.length(r::ShapleyResult) = length(r.names)

function Base.show(io::IO, r::ShapleyResult)
    print(
        io, "ShapleyResult(mode=:", r.mode, ", d=", length(r.names),
        ", sum_Sh=", round(sum(r.shapley); digits = 4),
        ", V=", round(r.variance; sigdigits = 4), ")"
    )
    return nothing
end

const _SHAPLEY_COLS = (
    :parameter, :shapley, :std_error, :ci_lower, :ci_upper, :first_order, :total_order,
)
const _SHAPLEY_TYPES = (
    Symbol, Float64, Float64, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{ShapleyResult}) = true
Tables.rowaccess(::Type{ShapleyResult}) = true
Tables.columnaccess(::Type{ShapleyResult}) = true
Tables.schema(::ShapleyResult) = Tables.Schema(_SHAPLEY_COLS, _SHAPLEY_TYPES)

function Tables.columns(r::ShapleyResult)
    d = length(r.names)
    lo = r.ci === nothing ? fill(NaN, d) : Float64[c[1] for c in r.ci]
    hi = r.ci === nothing ? fill(NaN, d) : Float64[c[2] for c in r.ci]
    s1 = r.first_order === nothing ? fill(NaN, d) : copy(r.first_order)
    st = r.total_order === nothing ? fill(NaN, d) : copy(r.total_order)
    return NamedTuple{_SHAPLEY_COLS}(
        (copy(r.names), copy(r.shapley), copy(r.std_error), lo, hi, s1, st)
    )
end

function Tables.rows(r::ShapleyResult)
    cols = Tables.columns(r)
    d = length(r.names)
    out = Vector{NamedTuple{_SHAPLEY_COLS, Tuple{_SHAPLEY_TYPES...}}}(undef, d)
    @inbounds for i in 1:d
        out[i] = NamedTuple{_SHAPLEY_COLS}(
            (
                cols.parameter[i], cols.shapley[i], cols.std_error[i],
                cols.ci_lower[i], cols.ci_upper[i], cols.first_order[i], cols.total_order[i],
            )
        )
    end
    return out
end

# ==============================================================================
# 1. Exact Closed-Form Correlated Linear Gaussian Shapley Effects
# ==============================================================================

function _validate_psd_covariance(Sigma::AbstractMatrix{<:Real})::Matrix{Float64}
    d1, d2 = size(Sigma)
    d1 == d2 && d1 >= 1 ||
        throw(SensitivityValidationError("Sigma must be a non-empty square matrix, got $(size(Sigma))"))
    S = Float64.(Matrix(Sigma))
    all(isfinite, S) || throw(SensitivityValidationError("Sigma must contain finite values"))
    isapprox(S, S'; atol = 1.0e-10, rtol = 1.0e-8) ||
        throw(SensitivityValidationError("Sigma must be symmetric"))
    S = 0.5 .* (S .+ S')
    eig = LinearAlgebra.eigen(LinearAlgebra.Symmetric(S))
    minimum(eig.values) >= -1.0e-10 * max(1.0, maximum(abs, eig.values)) ||
        throw(SensitivityValidationError("Sigma must be positive semidefinite"))
    return S
end

function _conditional_variance_linear(
        beta::Vector{Float64},
        S::Matrix{Float64},
        given_idx::Vector{Int},
        free_idx::Vector{Int}
    )::Float64
    isempty(free_idx) && return 0.0
    bf = beta[free_idx]
    S_ff = S[free_idx, free_idx]
    if isempty(given_idx)
        return max(0.0, LinearAlgebra.dot(bf, S_ff * bf))
    end
    S_gg = S[given_idx, given_idx]
    S_fg = S[free_idx, given_idx]
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S_gg); check = false)
    S_cond = if LinearAlgebra.issuccess(F)
        S_ff .- S_fg * (F \ S_fg')
    else
        # Ridge-free Moore-Penrose pseudoinverse fallback for rank-deficient Sigma
        S_ff .- S_fg * (LinearAlgebra.pinv(S_gg) * S_fg')
    end
    return max(0.0, LinearAlgebra.dot(bf, S_cond * bf))
end

"""
    linear_gaussian_shapley(beta::AbstractVector{<:Real},
                            Sigma::AbstractMatrix{<:Real};
                            names = nothing) -> ShapleyResult

Compute exact analytical Shapley effects (Owen & Prieur 2017; Iooss & Prieur 2019;
general framework: Owen 2014; Song, Nelson & Staum 2016) for a
linear model ``Y = \\beta_0 + \\beta^\\top X`` with correlated Gaussian inputs
``X \\sim \\mathcal{N}(\\mu, \\Sigma)``.

For every subset ``u \\subseteq \\{1, \\dots, d\\}``, the exact conditional variance is

```math
\\mathrm{Var}(Y \\mid X_u) = \\beta_{-u}^\\top \\Sigma_{-u \\mid u} \\beta_{-u},
\\qquad
\\Sigma_{-u \\mid u} = \\Sigma_{-u,-u} - \\Sigma_{-u,u} \\Sigma_{u,u}^{-1} \\Sigma_{u,-u},
```

and the exact Shapley effect is evaluated over all ``2^d`` subsets (for `d <= 16`).
Satisfies ``\\sum_{i=1}^d \\mathrm{Sh}_i = 1`` to machine precision and also returns exact
dependent first-order (`first_order`) and total-order (`total_order`) variance shares.
"""
function linear_gaussian_shapley(
        beta::AbstractVector{<:Real},
        Sigma::AbstractMatrix{<:Real};
        names::Union{Nothing, AbstractVector} = nothing
    )::ShapleyResult
    S = _validate_psd_covariance(Sigma)
    d = size(S, 1)
    length(beta) == d ||
        throw(
        SensitivityValidationError(
            "length(beta) ($(length(beta))) must match size(Sigma, 1) ($d)"
        )
    )
    d <= 16 ||
        throw(
        SensitivityValidationError(
            "exact subset enumeration in linear_gaussian_shapley supports d <= 16 (got d=$d); use shapley_effects with mode=:random_perm for higher dimensions"
        )
    )
    b = Float64.(collect(beta))
    all(isfinite, b) || throw(SensitivityValidationError("beta must contain finite values"))
    pnames = _default_names(d, names)

    V = LinearAlgebra.dot(b, S * b)
    if !(V > 1.0e-30)
        return ShapleyResult(
            pnames, zeros(Float64, d), zeros(Float64, d), nothing,
            zeros(Float64, d), zeros(Float64, d), max(0.0, V), :linear_gaussian, 0, 0.95
        )
    end

    # Precompute val(u) = Var(E[Y | X_u]) = V - Var(Y | X_u) for every subset bitmask u
    n_masks = 1 << d
    val = Vector{Float64}(undef, n_masks)
    val[1] = 0.0
    val[n_masks] = V
    given_idx = Int[]
    free_idx = Int[]
    sizehint!(given_idx, d)
    sizehint!(free_idx, d)
    for mask in 1:(n_masks - 2)
        empty!(given_idx)
        empty!(free_idx)
        for j in 1:d
            if ((mask >> (j - 1)) & 1) == 1
                push!(given_idx, j)
            else
                push!(free_idx, j)
            end
        end
        val[mask + 1] = V - _conditional_variance_linear(b, S, given_idx, free_idx)
    end

    # Precompute Shapley weights w(k) = 1 / (d * binomial(d - 1, k)) for k = 0..(d - 1)
    weights = Float64[1.0 / (d * Float64(binomial(d - 1, k))) for k in 0:(d - 1)]
    Sh = zeros(Float64, d)
    for i in 1:d
        bit = 1 << (i - 1)
        acc = 0.0
        @inbounds for mask in 0:(n_masks - 1)
            (mask & bit) == 0 || continue
            k = count_ones(mask)
            acc += weights[k + 1] * (val[(mask | bit) + 1] - val[mask + 1])
        end
        Sh[i] = acc / V
    end

    full_mask = n_masks - 1
    S1 = Float64[val[(1 << (i - 1)) + 1] / V for i in 1:d]
    ST = Float64[(V - val[(full_mask ⊻ (1 << (i - 1))) + 1]) / V for i in 1:d]

    return ShapleyResult(
        pnames, Sh, zeros(Float64, d), nothing, S1, ST, V, :linear_gaussian, 0, 0.95
    )
end

# ==============================================================================
# 2. Gaussian Conditional Sampler Helper for Correlated Inputs
# ==============================================================================

"""
    gaussian_conditional_sampler(mu::AbstractVector{<:Real},
                                 Sigma::AbstractMatrix{<:Real}) -> Function

Return a conditional sampler closure `sampler(rng, n, S, Sc, x_Sc) -> Matrix{Float64}`
compatible with [`shapley_effects`](@ref) that draws `n` samples of `X[S]` conditioned on
`X[Sc] = x_Sc` from the multivariate normal distribution ``\\mathcal{N}(\\mu, \\Sigma)``
(or from the marginal distribution of `X[S]` when `Sc` is empty or `nothing`).
"""
function gaussian_conditional_sampler(
        mu::AbstractVector{<:Real}, Sigma::AbstractMatrix{<:Real}
    )
    S_mat = _validate_psd_covariance(Sigma)
    d = size(S_mat, 1)
    length(mu) == d ||
        throw(SensitivityValidationError("length(mu) ($(length(mu))) must match size(Sigma, 1) ($d)"))
    mu_vec = Float64.(collect(mu))
    all(isfinite, mu_vec) || throw(SensitivityValidationError("mu must contain finite values"))

    return function _mvn_cond_sample(
            rng::AbstractRNG,
            n::Int,
            S_idx::AbstractVector{Int},
            Sc_idx::Union{Nothing, AbstractVector{Int}},
            x_Sc::Union{Nothing, AbstractVector{Float64}}
        )::Matrix{Float64}
        k = length(S_idx)
        mu_S = mu_vec[S_idx]
        Sig_SS = S_mat[S_idx, S_idx]
        if Sc_idx === nothing || isempty(Sc_idx)
            mu_cond = mu_S
            Sig_cond = Sig_SS
        else
            Sig_CC = S_mat[Sc_idx, Sc_idx]
            Sig_SC = S_mat[S_idx, Sc_idx]
            F_cc = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Sig_CC); check = false)
            gain = LinearAlgebra.issuccess(F_cc) ? (Sig_SC / F_cc) :
                (Sig_SC * LinearAlgebra.pinv(Sig_CC))
            mu_cond = mu_S .+ gain * (x_Sc .- mu_vec[Sc_idx])
            Sig_cond = 0.5 .* ((Sig_SS .- gain * Sig_SC') .+ (Sig_SS .- gain * Sig_SC')')
        end
        # Stable PSD square-root factorization for sampling
        F_cond = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Sig_cond); check = false)
        Z = Random.randn(rng, n, k)
        out = Matrix{Float64}(undef, n, k)
        if LinearAlgebra.issuccess(F_cond)
            L = F_cond.L
            @inbounds for i in 1:n
                for r in 1:k
                    acc = mu_cond[r]
                    for c in 1:r
                        acc += L[r, c] * Z[i, c]
                    end
                    out[i, r] = acc
                end
            end
        else
            eig = LinearAlgebra.eigen(LinearAlgebra.Symmetric(Sig_cond))
            roots = Float64[v > 0.0 ? sqrt(v) : 0.0 for v in eig.values]
            A = eig.vectors * LinearAlgebra.Diagonal(roots)
            @inbounds for i in 1:n
                for r in 1:k
                    acc = mu_cond[r]
                    for c in 1:k
                        acc += A[r, c] * Z[i, c]
                    end
                    out[i, r] = acc
                end
            end
        end
        return out
    end
end

# ==============================================================================
# 3. Permutation-Based Shapley Effects (Song, Nelson & Staum 2016; R sensitivity)
# ==============================================================================

function _all_permutations(d::Int)::Matrix{Int}
    n_p = factorial(d)
    perms = Matrix{Int}(undef, n_p, d)
    cur = collect(1:d)
    row = 1
    @inbounds for j in 1:d
        perms[row, j] = cur[j]
    end
    # Lexicographic next-permutation loop (matches gtools::permutations order)
    while row < n_p
        i = d - 1
        while i >= 1 && cur[i] >= cur[i + 1]
            i -= 1
        end
        j = d
        while cur[j] <= cur[i]
            j -= 1
        end
        cur[i], cur[j] = cur[j], cur[i]
        lo = i + 1
        hi = d
        while lo < hi
            cur[lo], cur[hi] = cur[hi], cur[lo]
            lo += 1
            hi -= 1
        end
        row += 1
        @inbounds for col in 1:d
            perms[row, col] = cur[col]
        end
    end
    return perms
end

function _shapley_from_evals(
        y::AbstractVector{Float64},
        perms::AbstractMatrix{Int},
        n_v::Int,
        n_outer::Int,
        n_inner::Int,
        pnames::Vector{Symbol},
        mode::Symbol,
        level::Float64
    )::ShapleyResult
    m, d = size(perms)
    expected_len = n_v + m * (d - 1) * n_outer * n_inner
    length(y) == expected_len ||
        throw(
        SensitivityValidationError(
            "expected evaluation vector of length $expected_len (n_v + m*(d-1)*n_outer*n_inner), got $(length(y))"
        )
    )
    VarY = Statistics.var(@view(y[1:n_v]); corrected = true)
    if !(VarY > 1.0e-30)
        return ShapleyResult(
            pnames, zeros(Float64, d), zeros(Float64, d), nothing,
            zeros(Float64, d), zeros(Float64, d), max(0.0, VarY), mode, m, level
        )
    end

    Sh = zeros(Float64, d)
    Sh2 = zeros(Float64, d)
    Vsob = zeros(Float64, d)
    Tsob = zeros(Float64, d)
    cVar = Vector{Float64}(undef, n_outer)
    t_counts = zeros(Int, d)
    v_counts = zeros(Int, d)

    pos = n_v
    for p in 1:m
        prevC = 0.0
        last_var_c = 0.0
        for j in 1:d
            idx_var = perms[p, j]
            if j == d
                Chat = VarY
                del = Chat - prevC
                del2 = last_var_c
                Vsob[idx_var] += prevC
                v_counts[idx_var] += 1
            else
                for l in 1:n_outer
                    slice = @view y[(pos + 1):(pos + n_inner)]
                    pos += n_inner
                    cVar[l] = Statistics.var(slice; corrected = true)
                end
                Chat = Statistics.mean(cVar)
                del = Chat - prevC
                # Variance of (cVar - prevC) across outer draws
                acc2 = 0.0
                @inbounds for l in 1:n_outer
                    diff = cVar[l] - Chat
                    acc2 += diff * diff
                end
                del2 = acc2 / n_outer
                last_var_c = del2
            end
            Sh[idx_var] += del
            Sh2[idx_var] += del2
            prevC = Chat
            if j == 1
                Tsob[idx_var] += Chat
                t_counts[idx_var] += 1
            end
        end
    end

    Sh ./= (m * VarY)
    Sh2 ./= (m * VarY * VarY)
    ShSE = Float64[sqrt(max(Sh2[j], 0.0) / n_outer) for j in 1:d]

    S1 = Vector{Float64}(undef, d)
    ST = Vector{Float64}(undef, d)
    for j in 1:d
        S1[j] = v_counts[j] > 0 ? 1.0 - (Vsob[j] / v_counts[j]) / VarY : NaN
        ST[j] = t_counts[j] > 0 ? (Tsob[j] / t_counts[j]) / VarY : NaN
    end

    z = Float64(Distributions.quantile(Distributions.Normal(), 0.5 * (1.0 + level)))
    ci = Tuple{Float64, Float64}[(Sh[j] - z * ShSE[j], Sh[j] + z * ShSE[j]) for j in 1:d]

    return ShapleyResult(pnames, Sh, ShSE, ci, S1, ST, VarY, mode, m, level)
end

"""
    shapley_effects(f, sampler_cond, d::Integer; mode = :exact_perm, n_perms = 200,
                    n_v = 2000, n_outer = 100, n_inner = 20, names = nothing,
                    level = 0.95, rng = Xoshiro(1)) -> ShapleyResult

Estimate Shapley effects (Song, Nelson & Staum 2016) for arbitrary correlated and
non-additive models using exact permutation enumeration (`mode = :exact_perm`, all `d!`
permutations, matching CRAN `sensitivity::shapleyPermEx`) or random permutation sampling
(`mode = :random_perm`, `n_perms` random permutations, matching `sensitivity::shapleyPermRand`).

`sampler_cond(rng, n, S, Sc, x_Sc)` must return an `n × length(S)` matrix of draws of
coordinates `S` conditioned on `X[Sc] = x_Sc` (and marginal draws of `X[S]` when `Sc` is
`nothing` or empty). See [`gaussian_conditional_sampler`](@ref) for a ready-made
multivariate normal conditional sampler.

By telescoping cancellation along every permutation, the estimated Shapley effects satisfy
the exact efficiency identity ``\\sum_{i=1}^d \\mathrm{Sh}_i = 1`` regardless of input
correlation strength.
"""
function shapley_effects(
        f,
        sampler_cond,
        d::Integer;
        mode::Symbol = :exact_perm,
        n_perms::Integer = 200,
        n_v::Integer = 2000,
        n_outer::Integer = 100,
        n_inner::Integer = 20,
        names::Union{Nothing, AbstractVector} = nothing,
        level::Real = 0.95,
        rng::AbstractRNG = Xoshiro(1)
    )::ShapleyResult
    di = Int(d)
    di >= 2 || throw(SensitivityValidationError("shapley_effects requires d >= 2, got $d"))
    mode in (:exact_perm, :random_perm) ||
        throw(SensitivityValidationError("mode must be :exact_perm or :random_perm, got :$mode"))
    nv = Int(n_v)
    no = Int(n_outer)
    ni = Int(n_inner)
    nv >= 2 || throw(SensitivityValidationError("n_v must be >= 2, got $n_v"))
    no >= 2 || throw(SensitivityValidationError("n_outer must be >= 2, got $n_outer"))
    ni >= 2 || throw(SensitivityValidationError("n_inner must be >= 2, got $n_inner"))
    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) ||
        throw(SensitivityValidationError("level must lie strictly in (0, 1), got $level"))

    perms = if mode === :exact_perm
        di <= 7 ||
            throw(
            SensitivityValidationError(
                "mode = :exact_perm enumerates all d! permutations and is capped at d <= 7 (got d=$di); pass mode = :random_perm for higher dimensions"
            )
        )
        _all_permutations(di)
    else
        mp = Int(n_perms)
        mp >= 1 || throw(SensitivityValidationError("n_perms must be >= 1, got $n_perms"))
        P = Matrix{Int}(undef, mp, di)
        for p in 1:mp
            P[p, :] .= Random.randperm(rng, di)
        end
        P
    end

    m = size(perms, 1)
    pnames = _default_names(di, names)
    all_idx = collect(1:di)

    # Total evaluations: n_v unconditional + m * (d - 1) * n_outer * n_inner conditional
    total_n = nv + m * (di - 1) * no * ni
    y_all = Vector{Float64}(undef, total_n)

    X_v = Float64.(Matrix(sampler_cond(rng, nv, all_idx, nothing, nothing)))
    size(X_v) == (nv, di) ||
        throw(
        SensitivityValidationError(
            "sampler_cond(rng, n_v, 1:d, nothing, nothing) must return ($nv, $di) matrix, got $(size(X_v))"
        )
    )
    y_all[1:nv] .= _eval_rows(f, X_v)

    pos = nv
    x_buf = Vector{Float64}(undef, di)
    for p in 1:m
        pi_vec = collect(@view perms[p, :])
        for j in 1:(di - 1)
            Sj = pi_vec[1:j]
            Sjc = pi_vec[(j + 1):di]
            X_jc = Float64.(Matrix(sampler_cond(rng, no, Sjc, nothing, nothing)))
            for l in 1:no
                xjc = collect(@view X_jc[l, :])
                X_j = Float64.(Matrix(sampler_cond(rng, ni, Sj, Sjc, xjc)))
                @inbounds for r in 1:ni
                    for (c, idx_c) in enumerate(Sjc)
                        x_buf[idx_c] = xjc[c]
                    end
                    for (c, idx_c) in enumerate(Sj)
                        x_buf[idx_c] = X_j[r, c]
                    end
                    pos += 1
                    y_all[pos] = Float64(f(x_buf))
                end
            end
        end
    end

    return _shapley_from_evals(y_all, perms, nv, no, ni, pnames, mode, lvl)
end

# ==============================================================================
# 4. Sample-Based Shapley Effects (Broto et al. 2020 k-NN & Conditional Gaussian)
# ==============================================================================

function _knn_expected_cond_var(
        Z::Matrix{Float64},
        y::Vector{Float64},
        subset_cols::Vector{Int},
        query_idx::Vector{Int},
        k::Int
    )::Float64
    n = size(Z, 1)
    m = length(subset_cols)
    m == 0 && return Statistics.var(y; corrected = true)

    dists = Vector{Float64}(undef, n)
    order = Vector{Int}(undef, n)
    acc_var = 0.0
    nq = length(query_idx)

    for q_pos in 1:nq
        qi = query_idx[q_pos]
        @inbounds for i in 1:n
            sq = 0.0
            for c in 1:m
                col = subset_cols[c]
                diff = Z[i, col] - Z[qi, col]
                sq += diff * diff
            end
            dists[i] = sq
            order[i] = i
        end
        partialsortperm!(order, dists, 1:k; initialized = true)
        # Compute sample variance of y over the k nearest neighbours
        mean_y = 0.0
        @inbounds for r in 1:k
            mean_y += y[order[r]]
        end
        mean_y /= k
        ss = 0.0
        @inbounds for r in 1:k
            dy = y[order[r]] - mean_y
            ss += dy * dy
        end
        acc_var += ss / (k - 1)
    end
    return acc_var / nq
end

"""
    shapley_effects_from_samples(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                                 method = :knn, k = nothing, n_perms = nothing,
                                 max_queries = 400, names = nothing, level = 0.95,
                                 rng = Xoshiro(1)) -> ShapleyResult

Estimate Shapley effects directly from a fixed input-output sample `(X, y)` without
requiring additional model evaluations or known conditional samplers:

- `method = :knn` (default): nonparametric `k`-nearest-neighbour conditional-variance
  estimator of Broto, Bachoc & Depecker (2020), capturing both input correlations and
  nonlinear interactions. Uses exact subset summation when `d <= 8` and `n_perms === nothing`,
  otherwise averages over `n_perms` random permutations.
- `method = :gaussian`: fits a linear projection `y ≈ β₀ + X β` by OLS and evaluates
  [`linear_gaussian_shapley`](@ref) using the empirical covariance `cov(X)`.

Both methods satisfy the exact efficiency identity ``\\sum_{i=1}^d \\mathrm{Sh}_i = 1``.
"""
function shapley_effects_from_samples(
        X::AbstractMatrix{<:Real},
        y::AbstractVector{<:Real};
        method::Symbol = :knn,
        k::Union{Nothing, Integer} = nothing,
        n_perms::Union{Nothing, Integer} = nothing,
        max_queries::Integer = 400,
        names::Union{Nothing, AbstractVector} = nothing,
        level::Real = 0.95,
        rng::AbstractRNG = Xoshiro(1)
    )::ShapleyResult
    method in (:knn, :gaussian) ||
        throw(SensitivityValidationError("method must be :knn or :gaussian, got :$method"))
    n, d = size(X)
    d >= 1 || throw(SensitivityValidationError("X must have at least 1 column"))
    length(y) == n ||
        throw(SensitivityValidationError("length(y) ($(length(y))) must equal size(X, 1) ($n)"))
    n >= 6 || throw(SensitivityValidationError("shapley_effects_from_samples requires at least 6 samples, got $n"))
    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) ||
        throw(SensitivityValidationError("level must lie strictly in (0, 1), got $level"))

    Xf = Float64.(Matrix(X))
    yf = Float64.(collect(y))
    (all(isfinite, Xf) && all(isfinite, yf)) ||
        throw(SensitivityValidationError("X and y must contain finite values"))
    pnames = _default_names(d, names)

    V = Statistics.var(yf; corrected = true)
    if !(V > 1.0e-30)
        mode_sym = method === :knn ? :sample_knn : :sample_gaussian
        return ShapleyResult(
            pnames, zeros(Float64, d), zeros(Float64, d), nothing,
            zeros(Float64, d), zeros(Float64, d), max(0.0, V), mode_sym, 0, lvl
        )
    end
    if d == 1
        mode_sym = method === :knn ? :sample_knn : :sample_gaussian
        return ShapleyResult(
            pnames, Float64[1.0], Float64[0.0], nothing,
            Float64[1.0], Float64[1.0], V, mode_sym, 0, lvl
        )
    end

    if method === :gaussian
        A = hcat(ones(Float64, n), Xf)
        coef = LinearAlgebra.qr(A, LinearAlgebra.ColumnNorm()) \ yf
        beta = coef[2:(d + 1)]
        Sigma = Statistics.cov(Xf; corrected = true)
        res = linear_gaussian_shapley(beta, Sigma; names = pnames)
        return ShapleyResult(
            res.names, res.shapley, res.std_error, res.ci,
            res.first_order, res.total_order, V, :sample_gaussian, 0, lvl
        )
    end

    # Standardize columns of X for scale-invariant k-NN distances
    Z = Matrix{Float64}(undef, n, d)
    for j in 1:d
        col = @view Xf[:, j]
        m = Statistics.mean(col)
        s = Statistics.std(col; corrected = true)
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

    k_eff = k === nothing ? clamp(round(Int, sqrt(Float64(n)) / 2.0), 3, max(3, div(n, 4))) :
        Int(k)
    (2 <= k_eff < n) ||
        throw(SensitivityValidationError("k must lie in 2:$(n - 1), got $k_eff"))
    mq = Int(max_queries)
    mq >= 2 || throw(SensitivityValidationError("max_queries must be >= 2, got $max_queries"))
    query_idx = if n <= mq
        collect(1:n)
    else
        sort!(Random.randperm(rng, n)[1:mq])
    end

    if n_perms === nothing && d <= 8
        # Exact subset summation over all 2^d subsets of X
        n_masks = 1 << d
        cost = Vector{Float64}(undef, n_masks)
        cost[1] = 0.0       # c(∅) = E[Var(Y | X_{1..d})] ≈ 0 (enforced so Σ Sh = 1)
        cost[n_masks] = V   # c({1..d}) = Var(Y)
        comp_cols = Int[]
        sizehint!(comp_cols, d)
        for mask in 1:(n_masks - 2)
            # c(u) = E[Var(Y | X_{-u})]
            empty!(comp_cols)
            for j in 1:d
                if ((mask >> (j - 1)) & 1) == 0
                    push!(comp_cols, j)
                end
            end
            cost[mask + 1] = min(V, _knn_expected_cond_var(Z, yf, comp_cols, query_idx, k_eff))
        end

        weights = Float64[1.0 / (d * Float64(binomial(d - 1, sz))) for sz in 0:(d - 1)]
        Sh = zeros(Float64, d)
        for i in 1:d
            bit = 1 << (i - 1)
            acc = 0.0
            @inbounds for mask in 0:(n_masks - 1)
                (mask & bit) == 0 || continue
                sz = count_ones(mask)
                acc += weights[sz + 1] * (cost[(mask | bit) + 1] - cost[mask + 1])
            end
            Sh[i] = acc / V
        end

        full_mask = n_masks - 1
        S1 = Float64[(V - cost[(full_mask ⊻ (1 << (i - 1))) + 1]) / V for i in 1:d]
        ST = Float64[cost[(1 << (i - 1)) + 1] / V for i in 1:d]
        return ShapleyResult(
            pnames, Sh, zeros(Float64, d), nothing, S1, ST, V, :sample_knn, 0, lvl
        )
    end

    # Random permutation estimation with memoized subset conditional-variance cache
    mp = n_perms === nothing ? 100 : Int(n_perms)
    mp >= 1 || throw(SensitivityValidationError("n_perms must be >= 1, got $mp"))
    cache = Dict{Vector{Int}, Float64}()
    Sh = zeros(Float64, d)
    Sh_sq = zeros(Float64, d)
    for _ in 1:mp
        perm = Random.randperm(rng, d)
        prev_c = 0.0
        for j in 1:d
            idx_var = perm[j]
            cur_c = if j == d
                V
            else
                comp = sort(perm[(j + 1):d])
                if haskey(cache, comp)
                    cache[comp]
                else
                    cv = min(V, _knn_expected_cond_var(Z, yf, comp, query_idx, k_eff))
                    cache[comp] = cv
                    cv
                end
            end
            del = (cur_c - prev_c) / V
            Sh[idx_var] += del
            Sh_sq[idx_var] += del * del
            prev_c = cur_c
        end
    end
    Sh ./= mp
    se = Float64[
        mp > 1 ? sqrt(max(0.0, (Sh_sq[j] - mp * Sh[j]^2) / (mp * (mp - 1)))) : 0.0
            for j in 1:d
    ]
    return ShapleyResult(
        pnames, Sh, se, nothing, nothing, nothing, V, :sample_knn, mp, lvl
    )
end
