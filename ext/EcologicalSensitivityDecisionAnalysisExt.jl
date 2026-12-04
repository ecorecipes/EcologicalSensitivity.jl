module EcologicalSensitivityDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, DecisionProblem, FiniteBelief, PayoffTable,
    SampleAverage, SampleBelief, evpi, evppi, probabilities, state_labels
using EcologicalInterfaces: parameter_draws
using EcologicalSensitivity: EcologicalSensitivity, PriorityInversion,
    SensitivityVOIComparison, SensitivityVOIRow, SensitivityValidationError,
    kendall_tau, prcc, shapley_effects_from_samples, spearman_cor
using Random: AbstractRNG, Xoshiro

function _samples_to_matrix(
        samples, default_prefix::Symbol, expected_n::Int
    )::Tuple{Matrix{Float64}, Vector{Symbol}, Bool}
    if samples isa SampleBelief
        return _samples_to_matrix(parameter_draws(samples), default_prefix, expected_n)
    elseif samples isa NamedTuple
        ks = collect(Symbol, keys(samples))
        isempty(ks) && throw(SensitivityValidationError("sample NamedTuple must be non-empty"))
        d = length(ks)
        X = Matrix{Float64}(undef, expected_n, d)
        for (j, k) in enumerate(ks)
            col = getproperty(samples, k)
            length(col) == expected_n ||
                throw(
                SensitivityValidationError(
                    "sample column :$k has length $(length(col)), expected $expected_n"
                )
            )
            @inbounds for i in 1:expected_n
                X[i, j] = Float64(col[i])
            end
        end
        return X, ks, true
    elseif samples isa AbstractMatrix{<:Real}
        size(samples, 1) == expected_n ||
            throw(
            SensitivityValidationError(
                "sample matrix has $(size(samples, 1)) rows, expected $expected_n"
            )
        )
        d = size(samples, 2)
        d >= 1 || throw(SensitivityValidationError("sample matrix must have at least 1 column"))
        ks = Symbol[Symbol(default_prefix, j) for j in 1:d]
        return Float64.(Matrix(samples)), ks, false
    end
    throw(
        SensitivityValidationError(
            "samples must be a Matrix{<:Real}, NamedTuple of vectors, or SampleBelief; got $(typeof(samples))"
        )
    )
end

function _compare_sensitivity_vs_voi(
        problem::DecisionProblem,
        u_samples,
        y_focal::AbstractVector{<:Real};
        v_samples = nothing,
        voi_method = nothing,
        names::Union{Nothing, AbstractVector} = nothing,
        rank_by::Symbol = :abs_spearman,
        shapley_method::Symbol = :knn,
        rng::AbstractRNG = Xoshiro(1)
    )::SensitivityVOIComparison
    rank_by in (:abs_spearman, :abs_prcc, :shapley) ||
        throw(
        SensitivityValidationError(
            "rank_by must be :abs_spearman, :abs_prcc, or :shapley, got :$rank_by"
        )
    )
    n = length(y_focal)
    n >= 6 || throw(SensitivityValidationError("y_focal must have at least 6 samples, got $n"))
    yf = Float64.(collect(y_focal))
    all(isfinite, yf) || throw(SensitivityValidationError("y_focal must contain finite values"))

    Xu, u_names_raw, u_named = _samples_to_matrix(u_samples, :u, n)
    du = size(Xu, 2)

    Xv = nothing
    v_names_raw = Symbol[]
    v_named = false
    if v_samples !== nothing
        Xv_mat, v_names_raw, v_named = _samples_to_matrix(v_samples, :v, n)
        Xv = Xv_mat
    end
    dv = length(v_names_raw)
    d_tot = du + dv

    # Resolve parameter names cleanly from `names`, `u_samples`/`v_samples`, or `problem.belief`
    u_names = copy(u_names_raw)
    v_names = copy(v_names_raw)
    if names !== nothing
        if length(names) == d_tot
            u_names = Symbol[Symbol(names[i]) for i in 1:du]
            v_names = Symbol[Symbol(names[du + i]) for i in 1:dv]
        elseif length(names) == du && dv == 0
            u_names = Symbol[Symbol(names[i]) for i in 1:du]
        elseif length(names) == du && v_named
            u_names = Symbol[Symbol(names[i]) for i in 1:du]
        else
            throw(
                SensitivityValidationError(
                    "names length ($(length(names))) must equal total parameters ($d_tot) or epistemic parameters ($du)"
                )
            )
        end
    elseif !u_named && problem.belief isa SampleBelief
        bkeys = collect(Symbol, keys(problem.belief.draws))
        if length(bkeys) == du
            u_names = bkeys
        end
    end

    all_names = vcat(u_names, v_names)
    allunique(all_names) ||
        throw(SensitivityValidationError("parameter names across U and V must be unique"))

    # Ensure we have a SampleBelief DecisionProblem aligned with u_names
    dp_sample = if problem.belief isa SampleBelief &&
            size(problem.payoff, 2) == n &&
            all(uk -> hasproperty(problem.belief.draws, uk), u_names)
        problem
    else
        size(problem.payoff, 2) == n ||
            throw(
            SensitivityValidationError(
                "problem payoff table has $(size(problem.payoff, 2)) states, expected $n to match y_focal"
            )
        )
        u_cols = Tuple(copy(Xu[:, j]) for j in 1:du)
        u_nt = NamedTuple{Tuple(u_names)}(u_cols)
        sb = if problem.belief isa FiniteBelief
            SampleBelief(u_nt; weights = Float64.(probabilities(problem.belief)))
        elseif problem.belief isa SampleBelief
            SampleBelief(u_nt; weights = Float64.(problem.belief.weights))
        else
            SampleBelief(u_nt)
        end
        pt = PayoffTable(problem.payoff.actions, state_labels(sb), Float64.(problem.payoff.Q))
        DecisionProblem(pt, sb)
    end

    evpi_est = evpi(dp_sample, SampleAverage())
    evpi_val = max(0.0, Float64(evpi_est.value))
    evpi_se = Float64(evpi_est.standard_error)

    # Combined sensitivity metrics on X_all = [Xu Xv] vs y_focal
    X_all = Xv === nothing ? Xu : hcat(Xu, Xv)
    prcc_res = prcc(X_all, yf; names = all_names)
    shap_res = shapley_effects_from_samples(
        X_all, yf; method = shapley_method, names = all_names, rng
    )

    dims = vcat(fill(:U, du), fill(:V, dv))
    spear_vals = copy(prcc_res.spearman)
    abs_spear = Float64[abs(s) for s in spear_vals]
    prcc_vals = copy(prcc_res.prcc)
    abs_prcc = Float64[abs(p) for p in prcc_vals]
    shap_vals = copy(shap_res.shapley)

    evppi_vals = zeros(Float64, d_tot)
    evppi_ses = zeros(Float64, d_tot)
    evppi_pcts = zeros(Float64, d_tot)
    used_method = :auto

    for j in 1:du
        uk = u_names[j]
        est = voi_method === nothing ? evppi(dp_sample, uk) : evppi(dp_sample, uk, voi_method)
        used_method = est.method
        v_j = max(0.0, Float64(est.value))
        evppi_vals[j] = v_j
        evppi_ses[j] = Float64(est.standard_error)
        evppi_pcts[j] = evpi_val > 0.0 ? 100.0 * v_j / evpi_val : 0.0
    end

    primary_sens = if rank_by === :abs_spearman
        abs_spear
    elseif rank_by === :abs_prcc
        abs_prcc
    else
        shap_vals
    end

    tau_spear = d_tot >= 2 ? kendall_tau(abs_spear, evppi_vals) : 0.0
    tau_prcc = d_tot >= 2 ? kendall_tau(abs_prcc, evppi_vals) : 0.0
    tau_shap = d_tot >= 2 ? kendall_tau(shap_vals, evppi_vals) : 0.0
    tau_primary = if rank_by === :abs_spearman
        tau_spear
    elseif rank_by === :abs_prcc
        tau_prcc
    else
        tau_shap
    end

    sens_ord = sortperm(1:d_tot; by = i -> (-primary_sens[i], -evppi_vals[i], all_names[i]))
    voi_ord = sortperm(1:d_tot; by = i -> (-evppi_vals[i], -primary_sens[i], all_names[i]))

    sens_rank = Vector{Int}(undef, d_tot)
    voi_rank = Vector{Int}(undef, d_tot)
    @inbounds for rk in 1:d_tot
        sens_rank[sens_ord[rk]] = rk
        voi_rank[voi_ord[rk]] = rk
    end

    rows = Vector{SensitivityVOIRow}(undef, d_tot)
    for (idx, i) in enumerate(voi_ord)
        rows[idx] = SensitivityVOIRow(
            all_names[i], dims[i], abs_spear[i], spear_vals[i], prcc_vals[i],
            shap_vals[i], evppi_vals[i], evppi_ses[i], evppi_pcts[i],
            sens_rank[i], voi_rank[i], sens_rank[i] - voi_rank[i]
        )
    end

    # Explicit detection of priority inversions (high-sensitivity / low-VOI reversals)
    inversions = PriorityInversion[]
    sens_tol = 1.0e-12
    evppi_tol = max(1.0e-12, 1.0e-6 * max(evpi_val, 1.0))
    for i in 1:d_tot, j in 1:d_tot
        i == j && continue
        ri = rows[i]
        rj = rows[j]
        si = rank_by === :abs_spearman ? ri.abs_spearman :
            (rank_by === :abs_prcc ? abs(ri.prcc) : ri.shapley)
        sj = rank_by === :abs_spearman ? rj.abs_spearman :
            (rank_by === :abs_prcc ? abs(rj.prcc) : rj.shapley)
        if si > sj + sens_tol && rj.evppi > ri.evppi + evppi_tol
            kind = if ri.dimension === :V && rj.dimension === :U
                :aleatory_vs_epistemic
            elseif ri.evppi <= evppi_tol ||
                    (ri.evppi_pct_of_evpi < 2.0 && ri.evppi <= 2.0 * ri.evppi_se)
                :high_sens_zero_voi
            else
                :epistemic_rank_reversal
            end
            push!(
                inversions,
                PriorityInversion(
                    ri.parameter, rj.parameter, rank_by,
                    si - sj, rj.evppi - ri.evppi, kind
                )
            )
        end
    end

    return SensitivityVOIComparison(
        evpi_val, evpi_se, used_method, rank_by,
        tau_primary, tau_spear, tau_prcc, tau_shap,
        rows, inversions, !isempty(inversions)
    )
end

end # module EcologicalSensitivityDecisionAnalysisExt
