# Pure-Julia Joe & Kuo (2010) Gray-code Sobol quasi-Monte Carlo sequence, Saltelli
# sampling matrices, Jansen (1999) / Saltelli (2010) / CRAN sensitivity::soboljansen
# variance-based sensitivity indices, bootstrap CIs, and analytical benchmark functions.

# ==============================================================================
# 1. Joe & Kuo (2010) Direction Numbers (d = 1..64, supporting Saltelli up to 32D)
# ==============================================================================

const _SOBOL_MAX_DIM = 64
const _SOBOL_BITS = 52
const _SOBOL_INV_SCALE = ldexp(1.0, -_SOBOL_BITS)

# Published primitive polynomials over F_2 and initial odd direction numbers m_1..m_s
# from Joe & Kuo (2008, 2010), SIAM J. Sci. Comput. 30(5):2635-2654 (new-joe-kuo-6.21201).
const _JOE_KUO_POLY = Int[
    1, 3, 7, 11, 13, 19, 25, 37,
    41, 47, 55, 59, 61, 67, 91, 97,
    103, 109, 115, 131, 137, 143, 145, 157,
    167, 171, 185, 191, 193, 203, 211, 213,
    229, 239, 241, 247, 253, 285, 299, 301,
    333, 351, 355, 357, 361, 369, 391, 397,
    425, 451, 463, 487, 501, 529, 539, 545,
    557, 563, 601, 607, 617, 623, 631, 637,
]

const _JOE_KUO_VINIT = Vector{Int}[
    [1],
    [1],
    [1, 3],
    [1, 3, 1],
    [1, 1, 1],
    [1, 1, 3, 3],
    [1, 3, 5, 13],
    [1, 1, 5, 5, 17],
    [1, 1, 5, 5, 5],
    [1, 1, 7, 11, 19],
    [1, 1, 5, 1, 1],
    [1, 1, 1, 3, 11],
    [1, 3, 5, 5, 31],
    [1, 3, 3, 9, 7, 49],
    [1, 1, 1, 15, 21, 21],
    [1, 3, 1, 13, 27, 49],
    [1, 1, 1, 15, 7, 5],
    [1, 3, 1, 15, 13, 25],
    [1, 1, 5, 5, 19, 61],
    [1, 3, 7, 11, 23, 15, 103],
    [1, 3, 7, 13, 13, 15, 69],
    [1, 1, 3, 13, 7, 35, 63],
    [1, 3, 5, 9, 1, 25, 53],
    [1, 3, 1, 13, 9, 35, 107],
    [1, 3, 1, 5, 27, 61, 31],
    [1, 1, 5, 11, 19, 41, 61],
    [1, 3, 5, 3, 3, 13, 69],
    [1, 1, 7, 13, 1, 19, 1],
    [1, 3, 7, 5, 13, 19, 59],
    [1, 1, 3, 9, 25, 29, 41],
    [1, 3, 5, 13, 23, 1, 55],
    [1, 3, 7, 3, 13, 59, 17],
    [1, 3, 1, 3, 5, 53, 69],
    [1, 1, 5, 5, 23, 33, 13],
    [1, 1, 7, 7, 1, 61, 123],
    [1, 1, 7, 9, 13, 61, 49],
    [1, 3, 3, 5, 3, 55, 33],
    [1, 3, 1, 15, 31, 13, 49, 245],
    [1, 3, 5, 15, 31, 59, 63, 97],
    [1, 3, 1, 11, 11, 11, 77, 249],
    [1, 3, 1, 11, 27, 43, 71, 9],
    [1, 1, 7, 15, 21, 11, 81, 45],
    [1, 3, 7, 3, 25, 31, 65, 79],
    [1, 3, 1, 1, 19, 11, 3, 205],
    [1, 1, 5, 9, 19, 21, 29, 157],
    [1, 3, 7, 11, 1, 33, 89, 185],
    [1, 3, 3, 3, 15, 9, 79, 71],
    [1, 3, 7, 11, 15, 39, 119, 27],
    [1, 1, 3, 1, 11, 31, 97, 225],
    [1, 1, 1, 3, 23, 43, 57, 177],
    [1, 3, 7, 7, 17, 17, 37, 71],
    [1, 3, 1, 5, 27, 63, 123, 213],
    [1, 1, 3, 5, 11, 43, 53, 133],
    [1, 3, 5, 5, 29, 17, 47, 173, 479],
    [1, 3, 3, 11, 3, 1, 109, 9, 69],
    [1, 1, 1, 5, 17, 39, 23, 5, 343],
    [1, 3, 1, 5, 25, 15, 31, 103, 499],
    [1, 1, 1, 11, 11, 17, 63, 105, 183],
    [1, 1, 5, 11, 9, 29, 97, 231, 363],
    [1, 1, 5, 15, 19, 45, 41, 7, 383],
    [1, 3, 7, 7, 31, 19, 83, 137, 221],
    [1, 1, 1, 3, 23, 15, 111, 223, 83],
    [1, 1, 5, 13, 31, 15, 55, 25, 161],
    [1, 1, 3, 13, 25, 47, 39, 87, 257],
]

function _sobol_direction_vectors(d::Int)::Matrix{UInt64}
    V = zeros(UInt64, _SOBOL_BITS, d)
    # Dimension 1: all m_k = 1
    @inbounds for k in 1:_SOBOL_BITS
        V[k, 1] = UInt64(1) << (_SOBOL_BITS - k)
    end
    @inbounds for j in 2:d
        pj = _JOE_KUO_POLY[j]
        s = 63 - leading_zeros(UInt64(pj))
        vinit = _JOE_KUO_VINIT[j]
        for k in 1:s
            V[k, j] = UInt64(vinit[k]) << (_SOBOL_BITS - k)
        end
        for k in (s + 1):_SOBOL_BITS
            v = V[k - s, j] ⊻ (V[k - s, j] >> s)
            for i in 1:(s - 1)
                if ((pj >> (s - i)) & 1) == 1
                    v ⊻= V[k - i, j]
                end
            end
            V[k, j] = v
        end
    end
    return V
end

"""
    sobol_sequence(n::Integer, d::Integer; skip::Integer = 0) -> Matrix{Float64}

Generate `n` points of the `d`-dimensional low-discrepancy Sobol sequence in `[0, 1)^d`
using Gray-code enumeration and Joe & Kuo (2010) direction numbers (`new-joe-kuo-6.21201`),
supporting up to `d = 64` dimensions (allowing quasi-Monte Carlo Saltelli designs up to
32 parameters).

The point at index `0` (`skip = 0`) is the origin `[0.0, ..., 0.0]`, matching
`scipy.stats.qmc.Sobol(d, scramble=False)` bit-for-bit. Pass `skip = 1` (the default in
[`saltelli_matrices`](@ref)) to skip the origin when transforming through unbounded
quantile functions.
"""
function sobol_sequence(n::Integer, d::Integer; skip::Integer = 0)::Matrix{Float64}
    ni = Int(n)
    di = Int(d)
    sk = Int(skip)
    ni >= 0 || throw(SensitivityValidationError("n must be nonnegative, got $n"))
    1 <= di <= _SOBOL_MAX_DIM ||
        throw(
        SensitivityValidationError(
            "Sobol dimension d must lie in 1:$_SOBOL_MAX_DIM, got $d"
        )
    )
    sk >= 0 || throw(SensitivityValidationError("skip must be nonnegative, got $skip"))
    U = Matrix{Float64}(undef, ni, di)
    ni == 0 && return U

    V = _sobol_direction_vectors(di)
    state = zeros(UInt64, di)

    # Jump directly to index `sk` using Gray code g(sk) = sk ⊻ (sk >> 1)
    if sk > 0
        g = UInt64(sk) ⊻ (UInt64(sk) >> 1)
        bit = 1
        while g != 0 && bit <= _SOBOL_BITS
            if (g & UInt64(1)) == UInt64(1)
                @inbounds for j in 1:di
                    state[j] ⊻= V[bit, j]
                end
            end
            g >>= 1
            bit += 1
        end
    end

    @inbounds for row in 1:ni
        for j in 1:di
            U[row, j] = Float64(state[j]) * _SOBOL_INV_SCALE
        end
        if row < ni
            idx = UInt64(sk + row)
            c = trailing_zeros(idx) + 1
            if c <= _SOBOL_BITS
                for j in 1:di
                    state[j] ⊻= V[c, j]
                end
            end
        end
    end
    return U
end

# ==============================================================================
# 2. Input Domain / Distribution Normalisation Helpers
# ==============================================================================

struct _InputSpec
    names::Vector{Symbol}
    dists::Vector{Distributions.UnivariateDistribution}
end

function _to_univariate_dist(x, label::Symbol)::Distributions.UnivariateDistribution
    if x isa Distributions.UnivariateDistribution
        return x
    elseif x isa Tuple{Real, Real} || (x isa AbstractVector{<:Real} && length(x) == 2)
        lo = Float64(x[1])
        hi = Float64(x[2])
        (isfinite(lo) && isfinite(hi) && lo < hi) ||
            throw(
            SensitivityValidationError(
                "bounds for :$label must be finite with lower < upper, got ($lo, $hi)"
            )
        )
        return Distributions.Uniform(lo, hi)
    end
    throw(
        SensitivityValidationError(
            "input :$label must be a Distributions.UnivariateDistribution or (lo, hi) bound pair, got $(typeof(x))"
        )
    )
end

function _parse_input_spec(
        dists_or_bounds; names::Union{Nothing, AbstractVector} = nothing
    )::_InputSpec
    raw_names = Symbol[]
    raw_items = Any[]
    if dists_or_bounds isa NamedTuple
        for (k, v) in pairs(dists_or_bounds)
            push!(raw_names, Symbol(k))
            push!(raw_items, v)
        end
    elseif dists_or_bounds isa AbstractVector{<:Pair}
        for p in dists_or_bounds
            push!(raw_names, Symbol(first(p)))
            push!(raw_items, last(p))
        end
    elseif dists_or_bounds isa AbstractVector || dists_or_bounds isa Tuple
        for (i, v) in enumerate(dists_or_bounds)
            push!(raw_names, Symbol(:x, i))
            push!(raw_items, v)
        end
    else
        throw(
            SensitivityValidationError(
                "dists_or_bounds must be a vector/tuple of distributions or bounds, a NamedTuple, or a vector of Pairs; got $(typeof(dists_or_bounds))"
            )
        )
    end
    d = length(raw_items)
    d >= 1 || throw(SensitivityValidationError("at least one input parameter is required"))
    final_names = if names === nothing
        raw_names
    else
        length(names) == d ||
            throw(
            SensitivityValidationError(
                "names length ($(length(names))) must match number of inputs ($d)"
            )
        )
        Symbol[Symbol(nm) for nm in names]
    end
    allunique(final_names) ||
        throw(SensitivityValidationError("input parameter names must be unique"))
    dists = Distributions.UnivariateDistribution[
        _to_univariate_dist(raw_items[i], final_names[i]) for i in 1:d
    ]
    return _InputSpec(final_names, dists)
end

@inline function _map_unit_to_dist(d::Distributions.UnivariateDistribution, u::Float64)::Float64
    uc = clamp(u, 0.0, 1.0)
    val = Float64(Distributions.quantile(d, uc))
    if !isfinite(val)
        val = Float64(Distributions.quantile(d, clamp(u, 1.0e-12, 1.0 - 1.0e-12)))
    end
    return val
end

function _map_unit_matrix(
        U::AbstractMatrix{Float64}, dists::Vector{Distributions.UnivariateDistribution}
    )::Matrix{Float64}
    n, d = size(U)
    X = Matrix{Float64}(undef, n, d)
    @inbounds for j in 1:d
        dj = dists[j]
        for i in 1:n
            X[i, j] = _map_unit_to_dist(dj, U[i, j])
        end
    end
    return X
end

function _default_names(d::Int, names::Union{Nothing, AbstractVector})::Vector{Symbol}
    if names === nothing
        return Symbol[Symbol(:x, i) for i in 1:d]
    end
    length(names) == d ||
        throw(
        SensitivityValidationError(
            "names length ($(length(names))) must match dimension $d"
        )
    )
    ns = Symbol[Symbol(nm) for nm in names]
    allunique(ns) || throw(SensitivityValidationError("parameter names must be unique"))
    return ns
end

# ==============================================================================
# 3. Saltelli Sampling Matrices
# ==============================================================================

"""
    SaltelliDesign

Saltelli (2002, 2010) quasi-Monte Carlo or pseudo-random sampling design for variance-based
Sobol global sensitivity analysis, returned by [`saltelli_matrices`](@ref).

# Fields
- `A::Matrix{Float64}`: `N × d` base sample matrix.
- `B::Matrix{Float64}`: `N × d` independent resample matrix.
- `AB::Vector{Matrix{Float64}}`: length-`d` vector where `AB[i]` equals `A` with column `i`
  replaced by column `i` of `B`.
- `BA::Union{Nothing, Vector{Matrix{Float64}}}`: when `second_order = true`, length-`d`
  vector where `BA[i]` equals `B` with column `i` replaced by column `i` of `A`.
- `names::Vector{Symbol}`: input parameter names.
- `N::Int`: base sample size per block.
- `d::Int`: number of input parameters.
- `qmc::Bool`: whether a Sobol quasi-Monte Carlo sequence was used.
- `second_order::Bool`: whether `BA` blocks for second-order indices `S_ij` were built.
"""
struct SaltelliDesign
    A::Matrix{Float64}
    B::Matrix{Float64}
    AB::Vector{Matrix{Float64}}
    BA::Union{Nothing, Vector{Matrix{Float64}}}
    names::Vector{Symbol}
    N::Int
    d::Int
    qmc::Bool
    second_order::Bool
end

function Base.show(io::IO, d::SaltelliDesign)
    n_eval = d.N * (d.second_order ? 2 * d.d + 2 : d.d + 2)
    print(
        io, "SaltelliDesign(N=", d.N, ", d=", d.d, ", qmc=", d.qmc,
        ", second_order=", d.second_order, ", total_evals=", n_eval, ")"
    )
    return nothing
end

function EcologicalInterfaces.parameter_draws(design::SaltelliDesign)
    cols = Tuple(copy(design.A[:, j]) for j in 1:(design.d))
    return NamedTuple{Tuple(design.names)}(cols)
end

"""
    saltelli_matrices(dists_or_bounds, N::Integer; qmc = true, second_order = false,
                      names = nothing, skip = 1, rng = Xoshiro(1)) -> SaltelliDesign

Construct Saltelli (2002, 2010) sample matrices `(A, B, AB[, BA])` of base size `N` for
the marginal distributions or `(lower, upper)` bounds in `dists_or_bounds` (accepted as a
`NamedTuple`, `Vector{Pair}`, or vector/tuple of distributions or bound pairs).

When `qmc = true`, draws a `2d`-dimensional Sobol sequence via [`sobol_sequence`](@ref)
(supporting up to `d = 32` parameters; columns `1:d` form `A` and `(d+1):2d` form `B`),
transforming each column through its marginal inverse CDF. When `qmc = false`, draws
independent pseudo-random uniforms from `rng`.
"""
function saltelli_matrices(
        dists_or_bounds,
        N::Integer;
        qmc::Bool = true,
        second_order::Bool = false,
        names::Union{Nothing, AbstractVector} = nothing,
        skip::Integer = 1,
        rng::AbstractRNG = Xoshiro(1)
    )::SaltelliDesign
    Ni = Int(N)
    Ni >= 2 || throw(SensitivityValidationError("N must be at least 2, got $N"))
    spec = _parse_input_spec(dists_or_bounds; names)
    d = length(spec.dists)
    U = if qmc
        2 * d <= _SOBOL_MAX_DIM ||
            throw(
            SensitivityValidationError(
                "QMC Saltelli design supports at most $(div(_SOBOL_MAX_DIM, 2)) parameters (2d <= $_SOBOL_MAX_DIM); got d=$d. Pass qmc=false for higher dimensions."
            )
        )
        sobol_sequence(Ni, 2 * d; skip)
    else
        rand(rng, Ni, 2 * d)
    end
    A = _map_unit_matrix(U[:, 1:d], spec.dists)
    B = _map_unit_matrix(U[:, (d + 1):(2 * d)], spec.dists)
    AB = Vector{Matrix{Float64}}(undef, d)
    for i in 1:d
        M = copy(A)
        @views M[:, i] .= B[:, i]
        AB[i] = M
    end
    BA = if second_order
        ba_vec = Vector{Matrix{Float64}}(undef, d)
        for i in 1:d
            M = copy(B)
            @views M[:, i] .= A[:, i]
            ba_vec[i] = M
        end
        ba_vec
    else
        nothing
    end
    return SaltelliDesign(A, B, AB, BA, spec.names, Ni, d, qmc, second_order)
end

# ==============================================================================
# 4. Sobol Global Sensitivity Indices (Jansen, Saltelli, soboljansen)
# ==============================================================================

const _VALID_SOBOL_ESTIMATORS = (:jansen, :saltelli, :soboljansen)

"""
    SobolResult

Global variance-based Sobol sensitivity analysis result returned by [`sobol_indices`](@ref).
Implements the `Tables.jl` row and column interfaces over first-order (`first_order`) and
total-order (`total_order`) indices.

# Fields
- `names::Vector{Symbol}`: input parameter names.
- `first_order::Vector{Float64}`: first-order main-effect indices `S_i`.
- `total_order::Vector{Float64}`: total-effect indices `S_{Ti}`.
- `second_order::Union{Nothing, Matrix{Float64}}`: symmetric `d × d` matrix of
  second-order interaction indices `S_{ij}` (`0.0` on diagonal), or `nothing` when not
  requested.
- `first_order_ci`, `total_order_ci`: optional percentile bootstrap confidence intervals.
- `second_order_ci`: optional symmetric matrix of second-order bootstrap CIs.
- `estimator::Symbol`: `:jansen` (matching CRAN `sensobol`), `:saltelli` (matching Python
  `SALib.analyze.sobol`), or `:soboljansen` (matching CRAN `sensitivity::soboljansen`).
- `variance::Float64`: estimated total output variance `V(Y)`. When `within_variances` is
  supplied to [`sobol_indices`](@ref) for a Rao–Blackwellised stochastic model, equals the
  unconditional Law-of-Total-Variance denominator `Var(E[Y | X]) + E[Var(Y | X)]`.
- `n_samples::Int`: base sample size `N`.
- `n_evaluations::Int`: total number of model evaluations.
- `n_boot::Int`: number of bootstrap resamples (`0` if CIs disabled).
- `level::Float64`: confidence interval coverage level.
"""
struct SobolResult
    names::Vector{Symbol}
    first_order::Vector{Float64}
    total_order::Vector{Float64}
    second_order::Union{Nothing, Matrix{Float64}}
    first_order_ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}
    total_order_ci::Union{Nothing, Vector{Tuple{Float64, Float64}}}
    second_order_ci::Union{Nothing, Matrix{Tuple{Float64, Float64}}}
    estimator::Symbol
    variance::Float64
    n_samples::Int
    n_evaluations::Int
    n_boot::Int
    level::Float64
end

Base.length(r::SobolResult) = length(r.names)

function Base.show(io::IO, r::SobolResult)
    print(
        io, "SobolResult(estimator=:", r.estimator, ", d=", length(r.names),
        ", N=", r.n_samples, ", V=", round(r.variance; sigdigits = 4),
        ", sum_S1=", round(sum(r.first_order); digits = 3),
        ", sum_ST=", round(sum(r.total_order); digits = 3), ")"
    )
    return nothing
end

const _SOBOL_COLS = (
    :parameter, :first_order, :first_order_lower, :first_order_upper,
    :total_order, :total_order_lower, :total_order_upper,
)
const _SOBOL_TYPES = (
    Symbol, Float64, Float64, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{SobolResult}) = true
Tables.rowaccess(::Type{SobolResult}) = true
Tables.columnaccess(::Type{SobolResult}) = true
Tables.schema(::SobolResult) = Tables.Schema(_SOBOL_COLS, _SOBOL_TYPES)

function Tables.columns(r::SobolResult)
    d = length(r.names)
    s1_lo = r.first_order_ci === nothing ? fill(NaN, d) :
        Float64[ci[1] for ci in r.first_order_ci]
    s1_hi = r.first_order_ci === nothing ? fill(NaN, d) :
        Float64[ci[2] for ci in r.first_order_ci]
    st_lo = r.total_order_ci === nothing ? fill(NaN, d) :
        Float64[ci[1] for ci in r.total_order_ci]
    st_hi = r.total_order_ci === nothing ? fill(NaN, d) :
        Float64[ci[2] for ci in r.total_order_ci]
    return NamedTuple{_SOBOL_COLS}(
        (copy(r.names), copy(r.first_order), s1_lo, s1_hi, copy(r.total_order), st_lo, st_hi)
    )
end

function Tables.rows(r::SobolResult)
    cols = Tables.columns(r)
    d = length(r.names)
    out = Vector{NamedTuple{_SOBOL_COLS, Tuple{_SOBOL_TYPES...}}}(undef, d)
    @inbounds for i in 1:d
        out[i] = NamedTuple{_SOBOL_COLS}(
            (
                cols.parameter[i], cols.first_order[i], cols.first_order_lower[i],
                cols.first_order_upper[i], cols.total_order[i], cols.total_order_lower[i],
                cols.total_order_upper[i],
            )
        )
    end
    return out
end

function _validate_within_var_vector(
        v::AbstractVector{<:Real}, expected_len::Int, label::AbstractString
    )::Vector{Float64}
    length(v) == expected_len || throw(
        SensitivityValidationError(
            "$label length ($(length(v))) must equal $expected_len"
        )
    )
    out = Vector{Float64}(undef, expected_len)
    @inbounds for k in 1:expected_len
        vk = Float64(v[k])
        (isfinite(vk) && vk >= 0.0) || throw(
            SensitivityValidationError(
                "$label[$k] must be finite and non-negative, got $(v[k])"
            )
        )
        out[k] = vk
    end
    return out
end

function _resolve_sobol_within_variances(within_variances, N::Int)
    if within_variances === nothing
        return false, 0.0, nothing, nothing
    elseif within_variances isa Real
        vf = Float64(within_variances)
        (isfinite(vf) && vf >= 0.0) || throw(
            SensitivityValidationError(
                "within_variances must be finite and non-negative, got $within_variances"
            )
        )
        return true, vf, nothing, nothing
    elseif within_variances isa AbstractVector{<:Real}
        len = length(within_variances)
        if len == N
            vA = _validate_within_var_vector(within_variances, N, "within_variances")
            return true, 0.0, vA, nothing
        elseif len == 2 * N
            v_all = _validate_within_var_vector(within_variances, 2 * N, "within_variances")
            return true, 0.0, v_all[1:N], v_all[(N + 1):(2 * N)]
        else
            throw(
                SensitivityValidationError(
                    "within_variances vector length ($len) must equal N ($N) or 2N ($(2 * N))"
                )
            )
        end
    elseif within_variances isa Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}}
        vA = _validate_within_var_vector(within_variances[1], N, "within_variances[1]")
        vB = _validate_within_var_vector(within_variances[2], N, "within_variances[2]")
        return true, 0.0, vA, vB
    end
    throw(
        SensitivityValidationError(
            "within_variances must be nothing, a non-negative Real, a vector of length N or 2N, " *
                "or a 2-tuple (vA, vB) of length-N vectors; got $(typeof(within_variances))"
        )
    )
end

function _sobol_point_estimates(
        yA::AbstractVector{Float64},
        yB::AbstractVector{Float64},
        yAB::AbstractMatrix{Float64},
        yBA::Union{Nothing, AbstractMatrix{Float64}},
        estimator::Symbol,
        V_within::Float64 = 0.0
    )
    N = length(yA)
    d = size(yAB, 2)
    S1 = zeros(Float64, d)
    ST = zeros(Float64, d)
    S2 = yBA === nothing ? nothing : zeros(Float64, d, d)

    # Conditional-mean variance Var(E[Y | X]) matching each estimator's finite-sample convention
    V_mu = if estimator === :saltelli
        # Matches Python SALib.analyze.sobol: np.var(np.r_[A, B], ddof=0)
        f0 = (sum(yA) + sum(yB)) / (2 * N)
        acc = 0.0
        @inbounds for k in 1:N
            da = yA[k] - f0
            db = yB[k] - f0
            acc += da * da + db * db
        end
        acc / (2 * N)
    elseif estimator === :jansen
        # Matches CRAN sensobol::sobol_indices(first="jansen", total="jansen")
        f0 = (sum(yA) + sum(yB)) / (2 * N)
        acc = 0.0
        @inbounds for k in 1:N
            da = yA[k] - f0
            db = yB[k] - f0
            acc += da * da + db * db
        end
        acc / (2 * N - 1)
    else
        # :soboljansen — matches CRAN sensitivity::soboljansen exactly (var(yA), ddof=1)
        Statistics.var(yA; corrected = true)
    end

    # Law of Total Variance: Var(Y) = Var(E[Y | X]) + E[Var(Y | X)]
    V = V_mu + V_within

    if !(V > eps(Float64))
        return S1, ST, S2, V
    end

    if estimator === :saltelli
        # Sobol et al. (2007) / SALib centering across all evaluated blocks removes
        # non-zero-mean bias in Saltelli (2010) S1 and Saltelli (2002) S2.
        total_sum = sum(yA) + sum(yB) + sum(yAB)
        total_cnt = 2 * N + N * d
        if yBA !== nothing
            total_sum += sum(yBA)
            total_cnt += N * d
        end
        mu_all = total_sum / total_cnt
        @inbounds for i in 1:d
            acc1 = 0.0
            accT = 0.0
            for k in 1:N
                ya = yA[k] - mu_all
                yb = yB[k] - mu_all
                yab = yAB[k, i] - mu_all
                acc1 += yb * (yab - ya)
                diffA = ya - yab
                accT += diffA * diffA
            end
            S1[i] = (acc1 / N) / V
            ST[i] = (0.5 * (accT / N)) / V
        end
        if yBA !== nothing && S2 !== nothing
            @inbounds for i in 1:(d - 1)
                for j in (i + 1):d
                    acc2 = 0.0
                    for k in 1:N
                        ya = yA[k] - mu_all
                        yb = yB[k] - mu_all
                        yba_i = yBA[k, i] - mu_all
                        yab_j = yAB[k, j] - mu_all
                        acc2 += yba_i * yab_j - ya * yb
                    end
                    sij = (acc2 / N) / V - S1[i] - S1[j]
                    S2[i, j] = sij
                    S2[j, i] = sij
                end
            end
        end
    elseif estimator === :jansen
        inv_2N = 1.0 / (2 * N)
        @inbounds for i in 1:d
            acc1 = 0.0
            accT = 0.0
            for k in 1:N
                yab = yAB[k, i]
                diffB = yB[k] - yab
                diffA = yA[k] - yab
                acc1 += diffB * diffB
                accT += diffA * diffA
            end
            S1[i] = (V_mu - acc1 * inv_2N) / V
            ST[i] = (accT * inv_2N) / V
        end
        if yBA !== nothing && S2 !== nothing
            @inbounds for i in 1:(d - 1)
                for j in (i + 1):d
                    acc2 = 0.0
                    for k in 1:N
                        d1 = yBA[k, i] - yAB[k, j]
                        d2 = yBA[k, j] - yAB[k, i]
                        acc2 += 0.5 * (d1 * d1 + d2 * d2)
                    end
                    v_closed = V_mu - acc2 * inv_2N
                    sij = v_closed / V - S1[i] - S1[j]
                    S2[i, j] = sij
                    S2[j, i] = sij
                end
            end
        end
    else
        # :soboljansen — exact CRAN sensitivity::soboljansen divisor (2N - 1)
        inv_denom = 1.0 / (2 * N - 1)
        @inbounds for i in 1:d
            acc1 = 0.0
            accT = 0.0
            for k in 1:N
                yab = yAB[k, i]
                diffB = yB[k] - yab
                diffA = yA[k] - yab
                acc1 += diffB * diffB
                accT += diffA * diffA
            end
            S1[i] = (V_mu - acc1 * inv_denom) / V
            ST[i] = (accT * inv_denom) / V
        end
        if yBA !== nothing && S2 !== nothing
            @inbounds for i in 1:(d - 1)
                for j in (i + 1):d
                    acc2 = 0.0
                    for k in 1:N
                        d1 = yBA[k, i] - yAB[k, j]
                        d2 = yBA[k, j] - yAB[k, i]
                        acc2 += 0.5 * (d1 * d1 + d2 * d2)
                    end
                    v_closed = V_mu - acc2 * inv_denom
                    sij = v_closed / V - S1[i] - S1[j]
                    S2[i, j] = sij
                    S2[j, i] = sij
                end
            end
        end
    end

    return S1, ST, S2, V
end

"""
    sobol_indices(yA, yB, yAB; yBA = nothing, within_variances = nothing,
                  estimator = :jansen, n_boot = 0, level = 0.95, names = nothing,
                  rng = Xoshiro(1)) -> SobolResult
    sobol_indices(f, dists_or_bounds; N = 2048, estimator = :jansen, second_order = false,
                  qmc = true, n_boot = 200, level = 0.95, names = nothing, skip = 1,
                  within_variances = nothing, rng = Xoshiro(1)) -> SobolResult

Estimate first-order (`S_i`), total-order (`S_{Ti}`), and optional second-order (`S_{ij}`)
Sobol variance-based global sensitivity indices with percentile bootstrap confidence
intervals.

# Estimators
- `:jansen` (default): Jansen (1999) estimator with pooled sample variance `var([yA; yB])`
  and `1 / (2N)` sums of squared differences, matching CRAN
  `sensobol::sobol_indices(..., first="jansen", total="jansen")` to machine precision.
- `:saltelli`: Saltelli (2010) first-order / Jansen total-order / Saltelli (2002)
  second-order estimator with pooled population variance (`ddof = 0`), matching Python
  `SALib.analyze.sobol` to machine precision.
- `:soboljansen`: Jansen (1999) estimator using `var(yA)` and `(2N - 1)` denominator,
  matching CRAN `sensitivity::soboljansen` to machine precision.

# Rao–Blackwellised Stochastic Models (`within_variances`)
When evaluating a stochastic ecological simulator via its Rao–Blackwellised conditional
expectation ``\\mu(X) = \\mathbb{E}[Y \\mid X]``, feeding raw conditional expectations into
`sobol_indices` without `within_variances` silently changes the estimand from the variance
of the stochastic outcome ``Y`` to the variance of the conditional expectation
``\\mathbb{E}[Y \\mid X]``, artificially shrinking the denominator from
``\\mathrm{Var}(Y)`` to ``\\mathrm{Var}(\\mathbb{E}[Y \\mid X])`` and inflating every index.

Supply `within_variances` representing the eliminated conditional variance
``\\sigma^2(X) = \\mathrm{Var}(Y \\mid X) \\ge 0`` to restore the exact unconditional
Law-of-Total-Variance denominator:

```math
\\mathrm{Var}(Y) = \\mathrm{Var}(\\mathbb{E}[Y \\mid X]) + \\mathbb{E}[\\mathrm{Var}(Y \\mid X)].
```

By the tower property, first-order (`V_i(Y) = V_i(\\mu)`) and second-order
(`V_{ij}(Y) = V_{ij}(\\mu)`) numerators are preserved identically (and `V_{Ti}(Y) = V_{Ti}(\\mu)`
holds exactly for additive/homoscedastic residual stochasticity). `within_variances` may be
a non-negative scalar, a length-`N` vector on block `A`, a length-`2N` vector on `[A; B]`,
a `(vA, vB)` tuple of length-`N` vectors, or—in the callable overload—a function
`v(x) -> Real` returning ``\\mathrm{Var}(Y \\mid X = x)``.

In the matrix-input overload, `yA` and `yB` are length-`N` vectors of model outputs on
blocks `A` and `B`, `yAB` is an `N × d` matrix whose column `i` is `f(AB_i)` (`A` with
column `i` from `B`), and optional `yBA` is an `N × d` matrix whose column `i` is
`f(BA_i)` (`B` with column `i` from `A`).
"""
function sobol_indices(
        yA::AbstractVector{<:Real},
        yB::AbstractVector{<:Real},
        yAB::AbstractMatrix{<:Real};
        yBA::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        within_variances = nothing,
        estimator::Symbol = :jansen,
        n_boot::Integer = 0,
        level::Real = 0.95,
        names::Union{Nothing, AbstractVector} = nothing,
        rng::AbstractRNG = Xoshiro(1)
    )::SobolResult
    estimator in _VALID_SOBOL_ESTIMATORS ||
        throw(
        SensitivityValidationError(
            "estimator must be one of $_VALID_SOBOL_ESTIMATORS, got :$estimator"
        )
    )
    N = length(yA)
    N >= 2 || throw(SensitivityValidationError("sample size N must be >= 2, got $N"))
    length(yB) == N ||
        throw(SensitivityValidationError("length(yB) ($(length(yB))) must equal length(yA) ($N)"))
    size(yAB, 1) == N ||
        throw(SensitivityValidationError("size(yAB, 1) ($(size(yAB, 1))) must equal N ($N)"))
    d = size(yAB, 2)
    d >= 1 || throw(SensitivityValidationError("yAB must have at least 1 column"))
    if yBA !== nothing && size(yBA) != (N, d)
        throw(
            SensitivityValidationError(
                "size(yBA) ($(size(yBA))) must match size(yAB) ($(size(yAB)))"
            )
        )
    end
    nb = Int(n_boot)
    nb >= 0 || throw(SensitivityValidationError("n_boot must be nonnegative, got $n_boot"))
    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) ||
        throw(SensitivityValidationError("level must lie strictly in (0, 1), got $level"))

    yAf = Float64.(collect(yA))
    yBf = Float64.(collect(yB))
    yABf = Float64.(Matrix(yAB))
    yBAf = yBA === nothing ? nothing : Float64.(Matrix(yBA))
    (all(isfinite, yAf) && all(isfinite, yBf) && all(isfinite, yABf)) ||
        throw(SensitivityValidationError("model outputs yA, yB, yAB must be finite"))
    if yBAf !== nothing && !all(isfinite, yBAf)
        throw(SensitivityValidationError("model output yBA must be finite"))
    end

    has_within, within_scalar, vAf, vBf = _resolve_sobol_within_variances(within_variances, N)
    V_within = if !has_within
        0.0
    elseif vAf === nothing
        within_scalar
    elseif vBf === nothing
        Statistics.mean(vAf)
    else
        0.5 * (Statistics.mean(vAf) + Statistics.mean(vBf))
    end

    pnames = _default_names(d, names)
    S1, ST, S2, V = _sobol_point_estimates(yAf, yBf, yABf, yBAf, estimator, V_within)

    s1_ci = nothing
    st_ci = nothing
    s2_ci = nothing
    if nb > 0
        alpha = 0.5 * (1.0 - lvl)
        boot_S1 = Matrix{Float64}(undef, nb, d)
        boot_ST = Matrix{Float64}(undef, nb, d)
        boot_S2 = yBAf === nothing ? nothing : Array{Float64, 3}(undef, nb, d, d)

        idx = Vector{Int}(undef, N)
        yA_b = Vector{Float64}(undef, N)
        yB_b = Vector{Float64}(undef, N)
        yAB_b = Matrix{Float64}(undef, N, d)
        yBA_b = yBAf === nothing ? nothing : Matrix{Float64}(undef, N, d)

        for b in 1:nb
            @inbounds for k in 1:N
                ik = rand(rng, 1:N)
                idx[k] = ik
                yA_b[k] = yAf[ik]
                yB_b[k] = yBf[ik]
            end
            @inbounds for j in 1:d, k in 1:N
                yAB_b[k, j] = yABf[idx[k], j]
            end
            if yBAf !== nothing && yBA_b !== nothing
                @inbounds for j in 1:d, k in 1:N
                    yBA_b[k, j] = yBAf[idx[k], j]
                end
            end
            v_within_b = if !has_within
                0.0
            elseif vAf === nothing
                within_scalar
            elseif vBf === nothing
                acc_v = 0.0
                @inbounds for k in 1:N
                    acc_v += vAf[idx[k]]
                end
                acc_v / N
            else
                acc_v = 0.0
                @inbounds for k in 1:N
                    ik = idx[k]
                    acc_v += vAf[ik] + vBf[ik]
                end
                acc_v / (2 * N)
            end
            bs1, bst, bs2, _ = _sobol_point_estimates(
                yA_b, yB_b, yAB_b, yBA_b, estimator, v_within_b
            )
            @inbounds for j in 1:d
                boot_S1[b, j] = bs1[j]
                boot_ST[b, j] = bst[j]
            end
            if boot_S2 !== nothing && bs2 !== nothing
                @inbounds for j in 1:d, i in 1:d
                    boot_S2[b, i, j] = bs2[i, j]
                end
            end
        end

        s1_ci = Tuple{Float64, Float64}[
            (
                Float64(Statistics.quantile(@view(boot_S1[:, j]), alpha)),
                Float64(Statistics.quantile(@view(boot_S1[:, j]), 1.0 - alpha)),
            ) for j in 1:d
        ]
        st_ci = Tuple{Float64, Float64}[
            (
                Float64(Statistics.quantile(@view(boot_ST[:, j]), alpha)),
                Float64(Statistics.quantile(@view(boot_ST[:, j]), 1.0 - alpha)),
            ) for j in 1:d
        ]
        if boot_S2 !== nothing
            s2_mat = fill((0.0, 0.0), d, d)
            for i in 1:(d - 1), j in (i + 1):d
                lo = Float64(Statistics.quantile(@view(boot_S2[:, i, j]), alpha))
                hi = Float64(Statistics.quantile(@view(boot_S2[:, i, j]), 1.0 - alpha))
                s2_mat[i, j] = (lo, hi)
                s2_mat[j, i] = (lo, hi)
            end
            s2_ci = s2_mat
        end
    end

    n_evals = N * (yBAf === nothing ? d + 2 : 2 * d + 2)
    return SobolResult(
        pnames, S1, ST, S2, s1_ci, st_ci, s2_ci, estimator, V, N, n_evals, nb, lvl
    )
end

function _eval_rows(f, X::Matrix{Float64})::Vector{Float64}
    n, d = size(X)
    y = Vector{Float64}(undef, n)
    buf = Vector{Float64}(undef, d)
    @inbounds for i in 1:n
        for j in 1:d
            buf[j] = X[i, j]
        end
        y[i] = Float64(f(buf))
    end
    return y
end

function sobol_indices(
        f,
        dists_or_bounds;
        N::Integer = 2048,
        estimator::Symbol = :jansen,
        second_order::Bool = false,
        qmc::Bool = true,
        n_boot::Integer = 200,
        level::Real = 0.95,
        names::Union{Nothing, AbstractVector} = nothing,
        skip::Integer = 1,
        within_variances = nothing,
        rng::AbstractRNG = Xoshiro(1)
    )::SobolResult
    design = saltelli_matrices(
        dists_or_bounds, N; qmc, second_order, names, skip, rng
    )
    yA = _eval_rows(f, design.A)
    yB = _eval_rows(f, design.B)
    yAB = Matrix{Float64}(undef, design.N, design.d)
    for j in 1:(design.d)
        yAB[:, j] .= _eval_rows(f, design.AB[j])
    end
    yBA = if design.BA !== nothing
        mat = Matrix{Float64}(undef, design.N, design.d)
        for j in 1:(design.d)
            mat[:, j] .= _eval_rows(f, design.BA[j])
        end
        mat
    else
        nothing
    end
    wv_arg = if within_variances === nothing || within_variances isa Real ||
            within_variances isa AbstractVector || within_variances isa Tuple
        within_variances
    else
        vA = _eval_rows(within_variances, design.A)
        vB = _eval_rows(within_variances, design.B)
        (vA, vB)
    end
    return sobol_indices(
        yA, yB, yAB;
        yBA, within_variances = wv_arg, estimator, n_boot, level,
        names = design.names, rng
    )
end

# ==============================================================================
# 5. Built-In Analytical Benchmark Functions (Ishigami & Sobol G-Function)
# ==============================================================================

"""
    ishigami(x::AbstractVector{<:Real}; a = 7.0, b = 0.1) -> Float64

Evaluate the non-monotonic, strongly interactive Ishigami (1990) benchmark function on
`[-π, π]^3`:

```math
f(x_1, x_2, x_3) = \\sin(x_1) + a \\sin^2(x_2) + b x_3^4 \\sin(x_1).
```

See [`ishigami_exact`](@ref) for the closed-form Sobol variance decomposition.
"""
function ishigami(x::AbstractVector{<:Real}; a::Real = 7.0, b::Real = 0.1)::Float64
    length(x) == 3 ||
        throw(SensitivityValidationError("ishigami expects a 3-element vector, got length $(length(x))"))
    x1 = Float64(x[1])
    x2 = Float64(x[2])
    x3 = Float64(x[3])
    s1 = sin(x1)
    s2 = sin(x2)
    return s1 + Float64(a) * s2 * s2 + Float64(b) * (x3^4) * s1
end

"""
    ishigami_exact(; a = 7.0, b = 0.1) -> NamedTuple

Closed-form analytical moments and Sobol sensitivity indices of [`ishigami`](@ref) for
`X_i ~ Uniform(-π, π)` independently. Returns
`(; first_order, total_order, second_order, variance, mean)`.
"""
function ishigami_exact(; a::Real = 7.0, b::Real = 0.1)
    af = Float64(a)
    bf = Float64(b)
    pi4 = Float64(pi)^4
    pi8 = pi4 * pi4
    V = af * af / 8.0 + bf * pi4 / 5.0 + bf * bf * pi8 / 18.0 + 0.5
    V1 = 0.5 * (1.0 + bf * pi4 / 5.0)^2
    V2 = af * af / 8.0
    V3 = 0.0
    V13 = 8.0 * bf * bf * pi8 / 225.0
    S1 = Float64[V1 / V, V2 / V, V3 / V]
    ST = Float64[(V1 + V13) / V, V2 / V, V13 / V]
    S2 = zeros(Float64, 3, 3)
    S2[1, 3] = V13 / V
    S2[3, 1] = V13 / V
    return (;
        first_order = S1,
        total_order = ST,
        second_order = S2,
        variance = V,
        mean = 0.5 * af,
    )
end

const _DEFAULT_SOBOL_G_A = Float64[0.0, 1.0, 4.5, 9.0, 99.0, 99.0, 99.0, 99.0]

"""
    sobol_g(x::AbstractVector{<:Real}; a = [0.0, 1.0, 4.5, 9.0, 99.0, 99.0, 99.0, 99.0]) -> Float64

Evaluate the `d`-dimensional Sobol G-function on `[0, 1]^d`:

```math
g(x) = \\prod_{i=1}^d \\frac{|4 x_i - 2| + a_i}{1 + a_i}.
```

Smaller `a_i >= 0` produces greater sensitivity; `a_i = 99` makes parameter `i` virtually
non-influential. See [`sobol_g_exact`](@ref) for the closed-form Sobol indices.
"""
function sobol_g(
        x::AbstractVector{<:Real};
        a::AbstractVector{<:Real} = _DEFAULT_SOBOL_G_A
    )::Float64
    d = length(x)
    length(a) == d ||
        throw(
        SensitivityValidationError(
            "length(x) ($d) must match length(a) ($(length(a))) in sobol_g"
        )
    )
    prod_val = 1.0
    @inbounds for i in 1:d
        ai = Float64(a[i])
        ai >= 0.0 || throw(SensitivityValidationError("sobol_g coefficients a_i must be >= 0"))
        prod_val *= (abs(4.0 * Float64(x[i]) - 2.0) + ai) / (1.0 + ai)
    end
    return prod_val
end

"""
    sobol_g_exact(a = [0.0, 1.0, 4.5, 9.0, 99.0, 99.0, 99.0, 99.0]) -> NamedTuple

Closed-form analytical moments and Sobol sensitivity indices of [`sobol_g`](@ref) for
`X_i ~ Uniform(0, 1)` independently. Returns
`(; first_order, total_order, second_order, variance, mean)`.
"""
function sobol_g_exact(a::AbstractVector{<:Real} = _DEFAULT_SOBOL_G_A)
    d = length(a)
    d >= 1 || throw(SensitivityValidationError("a must be non-empty"))
    Vi = Vector{Float64}(undef, d)
    @inbounds for i in 1:d
        ai = Float64(a[i])
        ai >= 0.0 || throw(SensitivityValidationError("sobol_g coefficients a_i must be >= 0"))
        Vi[i] = 1.0 / (3.0 * (1.0 + ai)^2)
    end
    total_prod = 1.0
    @inbounds for i in 1:d
        total_prod *= 1.0 + Vi[i]
    end
    V = total_prod - 1.0
    S1 = Float64[Vi[i] / V for i in 1:d]
    ST = Vector{Float64}(undef, d)
    @inbounds for i in 1:d
        ST[i] = (Vi[i] * (total_prod / (1.0 + Vi[i]))) / V
    end
    S2 = zeros(Float64, d, d)
    @inbounds for i in 1:(d - 1), j in (i + 1):d
        sij = (Vi[i] * Vi[j]) / V
        S2[i, j] = sij
        S2[j, i] = sij
    end
    return (;
        first_order = S1,
        total_order = ST,
        second_order = S2,
        variance = V,
        mean = 1.0,
    )
end
