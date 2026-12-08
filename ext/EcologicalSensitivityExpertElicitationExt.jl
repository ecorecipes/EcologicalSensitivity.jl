module EcologicalSensitivityExpertElicitationExt

using EcologicalSensitivity: EcologicalSensitivity, MC2DSensitivityResult, PRCCResult,
    SensitivityValidationError, ShapleyResult, prcc, shapley_effects_from_samples,
    spearman_cor
using ExpertElicitation: ExpertElicitation, MCModel, MCNode, ndunc, ndvar, nvariates
using Random: AbstractRNG, Xoshiro
using Statistics: Statistics

function _extract_named_nodes(obj, label::AbstractString)::Tuple{Vector{Symbol}, Vector{MCNode}}
    names = Symbol[]
    nodes = MCNode[]
    if obj isa NamedTuple
        for (k, v) in pairs(obj)
            v isa MCNode ||
                throw(SensitivityValidationError("$label.$k must be an MCNode, got $(typeof(v))"))
            push!(names, Symbol(k))
            push!(nodes, v)
        end
    elseif obj isa AbstractVector{<:Pair}
        for p in obj
            v = last(p)
            v isa MCNode ||
                throw(
                SensitivityValidationError(
                    "$label[:$(first(p))] must be an MCNode, got $(typeof(v))"
                )
            )
            push!(names, Symbol(first(p)))
            push!(nodes, v)
        end
    elseif obj isa AbstractDict
        for (k, v) in pairs(obj)
            v isa MCNode ||
                throw(SensitivityValidationError("$label[:$k] must be an MCNode, got $(typeof(v))"))
            push!(names, Symbol(k))
            push!(nodes, v)
        end
    else
        throw(
            SensitivityValidationError(
                "$label must be a NamedTuple, Vector{Pair}, or Dict of MCNodes; got $(typeof(obj))"
            )
        )
    end
    allunique(names) || throw(SensitivityValidationError("$label parameter names must be unique"))
    return names, nodes
end

function _collapse_v_column(
        node::MCNode, u::Int, vi::Int, stat::Symbol, prob::Union{Nothing, Float64}
    )::Float64
    sv = ndvar(node)
    su = ndunc(node)
    ju = su == 1 ? 1 : u
    sv == 1 && return Float64(node.data[1, ju, vi])
    col = Float64[Float64(node.data[i, ju, vi]) for i in 1:sv]
    if prob !== nothing
        return Float64(Statistics.quantile(col, prob))
    elseif stat === :mean
        return Statistics.mean(col)
    elseif stat === :median
        return Statistics.median(col)
    elseif stat === :sd
        return Statistics.std(col)
    end
    throw(SensitivityValidationError("stat must be :mean, :median, or :sd, got :$stat"))
end

function _resolve_mc2d_within_variance(
        within_variances, nsv::Int, nsu::Int, vi::Int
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
    elseif within_variances isa AbstractMatrix{<:Real}
        size(within_variances) == (nsv, nsu) || throw(
            SensitivityValidationError(
                "size(within_variances) ($(size(within_variances))) must match (nsv, nsu) (($nsv, $nsu))"
            )
        )
        acc = 0.0
        @inbounds for u in 1:nsu, v in 1:nsv
            val = Float64(within_variances[v, u])
            (isfinite(val) && val >= 0.0) || throw(
                SensitivityValidationError(
                    "within_variances[$v, $u] must be finite and non-negative, got $(within_variances[v, u])"
                )
            )
            acc += val
        end
        return acc / (nsv * nsu)
    elseif within_variances isa AbstractVector{<:Real}
        length(within_variances) == nsu || throw(
            SensitivityValidationError(
                "within_variances vector length ($(length(within_variances))) must match nsu ($nsu)"
            )
        )
        acc = 0.0
        @inbounds for u in 1:nsu
            val = Float64(within_variances[u])
            (isfinite(val) && val >= 0.0) || throw(
                SensitivityValidationError(
                    "within_variances[$u] must be finite and non-negative, got $(within_variances[u])"
                )
            )
            acc += val
        end
        return acc / nsu
    elseif within_variances isa MCNode
        sv = ndvar(within_variances)
        su = ndunc(within_variances)
        (sv == 1 || sv == nsv) || throw(
            SensitivityValidationError(
                "within_variances MCNode ndvar ($sv) incompatible with mc_out ndvar ($nsv)"
            )
        )
        (su == 1 || su == nsu) || throw(
            SensitivityValidationError(
                "within_variances MCNode ndunc ($su) incompatible with mc_out ndunc ($nsu)"
            )
        )
        (1 <= vi <= nvariates(within_variances)) || throw(
            SensitivityValidationError(
                "variate $vi out of bounds for within_variances MCNode"
            )
        )
        acc = 0.0
        @inbounds for u in 1:nsu
            ju = su == 1 ? 1 : u
            for v in 1:nsv
                jv = sv == 1 ? 1 : v
                val = Float64(within_variances.data[jv, ju, vi])
                (isfinite(val) && val >= 0.0) || throw(
                    SensitivityValidationError(
                        "within_variances MCNode contains invalid value $(within_variances.data[jv, ju, vi])"
                    )
                )
                acc += val
            end
        end
        return acc / (nsv * nsu)
    end
    throw(
        SensitivityValidationError(
            "within_variances must be nothing, a non-negative Real, an (nsv, nsu) matrix, " *
                "a length-nsu vector, or a compatible MCNode; got $(typeof(within_variances))"
        )
    )
end

function _mc2d_sensitivity(
        mc_out::MCNode,
        v_nodes,
        u_nodes;
        method::Symbol = :prcc,
        stat::Symbol = :mean,
        prob::Union{Nothing, Real} = nothing,
        lim = (0.025, 0.975),
        variate::Integer = 1,
        shapley_method::Symbol = :knn,
        within_variances = nothing,
        rng::AbstractRNG = Xoshiro(1)
    )::MC2DSensitivityResult
    method in (:prcc, :spearman, :shapley) ||
        throw(
        SensitivityValidationError(
            "method must be :prcc, :spearman, or :shapley, got :$method"
        )
    )
    stat in (:mean, :median, :sd) ||
        throw(SensitivityValidationError("stat must be :mean, :median, or :sd, got :$stat"))
    p_val = if prob === nothing
        nothing
    else
        pf = Float64(prob)
        (isfinite(pf) && 0.0 <= pf <= 1.0) ||
            throw(SensitivityValidationError("prob must lie in [0, 1], got $prob"))
        pf
    end
    length(lim) == 2 || throw(SensitivityValidationError("lim must have length 2"))
    lim_t = (Float64(lim[1]), Float64(lim[2]))
    (0.0 <= lim_t[1] < lim_t[2] <= 1.0) ||
        throw(SensitivityValidationError("lim must satisfy 0 <= lim[1] < lim[2] <= 1"))

    vi = Int(variate)
    (1 <= vi <= nvariates(mc_out)) ||
        throw(SensitivityValidationError("variate $vi out of bounds 1:$(nvariates(mc_out))"))

    v_names, v_vec = _extract_named_nodes(v_nodes, "v_nodes")
    u_names, u_vec = _extract_named_nodes(u_nodes, "u_nodes")
    (!isempty(v_names) || !isempty(u_names)) ||
        throw(SensitivityValidationError("at least one V or U input node must be provided"))

    nsv = ndvar(mc_out)
    nsu = ndunc(mc_out)
    for (nm, nd) in zip(v_names, v_vec)
        (nd.type === :V || nd.type === :VU) ||
            throw(SensitivityValidationError("v_nodes.$nm must be :V or :VU, got :$(nd.type)"))
        (ndvar(nd) == nsv) ||
            throw(SensitivityValidationError("v_nodes.$nm ndvar ($(ndvar(nd))) != mc_out ndvar ($nsv)"))
        (ndunc(nd) == 1 || ndunc(nd) == nsu) ||
            throw(SensitivityValidationError("v_nodes.$nm ndunc ($(ndunc(nd))) incompatible with mc_out ndunc ($nsu)"))
        (1 <= vi <= nvariates(nd)) ||
            throw(SensitivityValidationError("variate $vi out of bounds for v_nodes.$nm"))
    end
    for (nm, nd) in zip(u_names, u_vec)
        (nd.type === :U || nd.type === :VU) ||
            throw(SensitivityValidationError("u_nodes.$nm must be :U or :VU, got :$(nd.type)"))
        (ndunc(nd) == nsu) ||
            throw(SensitivityValidationError("u_nodes.$nm ndunc ($(ndunc(nd))) != mc_out ndunc ($nsu)"))
        (ndvar(nd) == 1 || ndvar(nd) == nsv) ||
            throw(SensitivityValidationError("u_nodes.$nm ndvar ($(ndvar(nd))) incompatible with mc_out ndvar ($nsv)"))
        (1 <= vi <= nvariates(nd)) ||
            throw(SensitivityValidationError("variate $vi out of bounds for u_nodes.$nm"))
    end

    # Exact Law of Total Variance decomposition on the balanced (nsv × nsu) matrix:
    # Var(Y) = E_U[Var_V(Y | U)] + Var_U(E_V[Y | U])
    Y = Matrix{Float64}(undef, nsv, nsu)
    @inbounds for u in 1:nsu, v in 1:nsv
        Y[v, u] = Float64(mc_out.data[v, u, vi])
    end
    u_means = Vector{Float64}(undef, nsu)
    u_vars = Vector{Float64}(undef, nsu)
    grand_mean = 0.0
    @inbounds for u in 1:nsu
        m = 0.0
        for v in 1:nsv
            m += Y[v, u]
        end
        m /= nsv
        u_means[u] = m
        grand_mean += m
        ss = 0.0
        for v in 1:nsv
            d = Y[v, u] - m
            ss += d * d
        end
        u_vars[u] = ss / nsv
    end
    grand_mean /= nsu
    v_within = _resolve_mc2d_within_variance(within_variances, nsv, nsu, vi)
    v_var = Statistics.mean(u_vars) + v_within
    u_var = 0.0
    @inbounds for u in 1:nsu
        d = u_means[u] - grand_mean
        u_var += d * d
    end
    u_var /= nsu
    tot_var = v_var + u_var
    v_share = tot_var > 0.0 ? v_var / tot_var : 0.0
    u_share = tot_var > 0.0 ? u_var / tot_var : 0.0

    # Variability-axis sensitivity across U replicates
    nv = length(v_names)
    v_scores = Float64[]
    v_lower = Float64[]
    v_upper = Float64[]
    if nv > 0
        nsv > nv + 1 ||
            throw(
            SensitivityValidationError(
                "variability dimension nsv=$nsv must exceed length(v_nodes) + 1 ($(nv + 1))"
            )
        )
        v_mat = Matrix{Float64}(undef, nv, nsu)
        X_v = Matrix{Float64}(undef, nsv, nv)
        y_v = Vector{Float64}(undef, nsv)
        for u in 1:nsu
            @inbounds for v in 1:nsv
                y_v[v] = Y[v, u]
            end
            for j in 1:nv
                nd = v_vec[j]
                ju = ndunc(nd) == 1 ? 1 : u
                @inbounds for v in 1:nsv
                    X_v[v, j] = Float64(nd.data[v, ju, vi])
                end
            end
            if method === :prcc
                res_v = prcc(X_v, y_v; names = v_names)
                @inbounds for j in 1:nv
                    v_mat[j, u] = res_v.prcc[j]
                end
            elseif method === :spearman
                for j in 1:nv
                    v_mat[j, u] = spearman_cor(@view(X_v[:, j]), y_v)
                end
            else
                res_v = shapley_effects_from_samples(
                    X_v, y_v; method = shapley_method, names = v_names, rng
                )
                @inbounds for j in 1:nv
                    v_mat[j, u] = res_v.shapley[j]
                end
            end
        end
        v_scores = Vector{Float64}(undef, nv)
        v_lower = Vector{Float64}(undef, nv)
        v_upper = Vector{Float64}(undef, nv)
        for j in 1:nv
            row = collect(@view v_mat[j, :])
            v_scores[j] = Statistics.median(row)
            v_lower[j] = nsu == 1 ? row[1] : Float64(Statistics.quantile(row, lim_t[1]))
            v_upper[j] = nsu == 1 ? row[1] : Float64(Statistics.quantile(row, lim_t[2]))
        end
    end

    # Epistemic-axis sensitivity on V-collapsed output statistic
    nu = length(u_names)
    u_scores = Float64[]
    u_result::Union{Nothing, PRCCResult, ShapleyResult} = nothing
    if nu > 0
        nsu > nu + 1 ||
            throw(
            SensitivityValidationError(
                "uncertainty dimension nsu=$nsu must exceed length(u_nodes) + 1 ($(nu + 1))"
            )
        )
        y_u = Float64[_collapse_v_column(mc_out, u, vi, stat, p_val) for u in 1:nsu]
        X_u = Matrix{Float64}(undef, nsu, nu)
        for j in 1:nu
            nd = u_vec[j]
            for u in 1:nsu
                X_u[u, j] = _collapse_v_column(nd, u, vi, :mean, nothing)
            end
        end
        if method === :prcc
            ru = prcc(X_u, y_u; names = u_names)
            u_scores = copy(ru.prcc)
            u_result = ru
        elseif method === :spearman
            u_scores = Float64[spearman_cor(@view(X_u[:, j]), y_u) for j in 1:nu]
        else
            ru = shapley_effects_from_samples(
                X_u, y_u; method = shapley_method, names = u_names, rng
            )
            u_scores = copy(ru.shapley)
            u_result = ru
        end
    end

    stat_label = p_val === nothing ? stat : :quantile
    return MC2DSensitivityResult(
        method, v_names, u_names, v_scores, v_lower, v_upper, u_scores,
        v_share, u_share, tot_var, u_result, stat_label, lim_t
    )
end

function _mc2d_sensitivity(
        model::MCModel,
        output::Symbol;
        v_inputs::Union{Nothing, AbstractVector{Symbol}} = nothing,
        u_inputs::Union{Nothing, AbstractVector{Symbol}} = nothing,
        within_variances = nothing,
        kwargs...
    )::MC2DSensitivityResult
    haskey(model, output) || throw(KeyError(output))
    out_nd = model[output]
    wv_resolved = within_variances isa Symbol ? model[within_variances] : within_variances
    skip_key = within_variances isa Symbol ? within_variances : nothing
    v_keys = if v_inputs === nothing
        Symbol[
            n for n in keys(model)
                if n !== output && n !== skip_key && model[n].type === :V
        ]
    else
        collect(Symbol, v_inputs)
    end
    u_keys = if u_inputs === nothing
        Symbol[
            n for n in keys(model)
                if n !== output && n !== skip_key &&
                (model[n].type === :U || model[n].type === :VU)
        ]
    else
        collect(Symbol, u_inputs)
    end
    v_pairs = Pair{Symbol, MCNode}[k => model[k] for k in v_keys]
    u_pairs = Pair{Symbol, MCNode}[k => model[k] for k in u_keys]
    return _mc2d_sensitivity(
        out_nd, v_pairs, u_pairs; within_variances = wv_resolved, kwargs...
    )
end

end # module EcologicalSensitivityExpertElicitationExt
