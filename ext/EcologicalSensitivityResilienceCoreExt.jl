module EcologicalSensitivityResilienceCoreExt

using EcologicalSensitivity: EcologicalSensitivity, BorgonovoResult, MC2DSensitivityResult,
    MorrisResult, PRCCResult, SensitivityVOIComparison, SensitivityValidationError,
    ShapleyResult, SobolResult, morris_screening, sobol_indices
using ResilienceCore: ResilienceCore, DerivationEvent, ModelLedger

function _eval_resilience_metric(op, metric)::Float64
    if metric isa Symbol
        if metric === :resilience
            return Float64(ResilienceCore.resilience(op))
        elseif metric === :reactivity
            return Float64(ResilienceCore.reactivity(op))
        elseif metric === :growth_rate
            return Float64(ResilienceCore.growth_rate(op))
        elseif metric === :max_amplification
            return Float64(ResilienceCore.max_amplification(op))
        elseif metric === :stochastic_invariability
            return Float64(ResilienceCore.stochastic_invariability(op))
        end
        throw(
            SensitivityValidationError(
                "unsupported ResilienceCore metric :$metric; pass :resilience, :reactivity, :growth_rate, :max_amplification, :stochastic_invariability, or a callable"
            )
        )
    end
    return Float64(metric(op))
end

function _resilience_sensitivity(
        builder,
        dists_or_bounds;
        metric = :resilience,
        method::Symbol = :sobol,
        kwargs...
    )
    method in (:sobol, :morris) ||
        throw(SensitivityValidationError("method must be :sobol or :morris, got :$method"))
    scalar_f = let builder = builder, metric = metric
        x -> _eval_resilience_metric(builder(x), metric)
    end
    if method === :sobol
        return sobol_indices(scalar_f, dists_or_bounds; kwargs...)
    else
        return morris_screening(scalar_f, dists_or_bounds; kwargs...)
    end
end

function _sensitivity_event(result, target::Symbol)::DerivationEvent
    if result isa SobolResult
        witness = Dict{Symbol, Any}(
            :method => :sobol,
            :estimator => result.estimator,
            :n_samples => result.n_samples,
            :n_evaluations => result.n_evaluations,
            :variance => result.variance,
            :first_order => Dict(zip(result.names, result.first_order)),
            :total_order => Dict(zip(result.names, result.total_order)),
        )
        note = "Sobol ($(result.estimator), N=$(result.n_samples), d=$(length(result.names)), sum_S1=$(round(sum(result.first_order); digits = 3)), sum_ST=$(round(sum(result.total_order); digits = 3)))"
        return DerivationEvent(
            :sensitivity, target;
            inputs = copy(result.names), witness, verification = :checked_runtime, note
        )
    elseif result isa MorrisResult
        witness = Dict{Symbol, Any}(
            :method => :morris,
            :n_trajectories => result.n_trajectories,
            :n_levels => result.n_levels,
            :mu => Dict(zip(result.names, result.mu)),
            :mu_star => Dict(zip(result.names, result.mu_star)),
            :sigma => Dict(zip(result.names, result.sigma)),
        )
        note = "Morris screening (r=$(result.n_trajectories), p=$(result.n_levels), d=$(length(result.names)))"
        return DerivationEvent(
            :sensitivity, target;
            inputs = copy(result.names), witness, verification = :checked_runtime, note
        )
    elseif result isa PRCCResult
        witness = Dict{Symbol, Any}(
            :method => :prcc,
            :n_samples => result.n_samples,
            :prcc => Dict(zip(result.names, result.prcc)),
            :p_value => Dict(zip(result.names, result.p_value)),
        )
        note = "PRCC (n=$(result.n_samples), d=$(length(result.names)), max_|prcc|=$(round(maximum(abs, result.prcc); digits = 3)))"
        return DerivationEvent(
            :sensitivity, target;
            inputs = copy(result.names), witness, verification = :checked_runtime, note
        )
    elseif result isa BorgonovoResult
        witness = Dict{Symbol, Any}(
            :method => :borgonovo_delta,
            :n_samples => result.n_samples,
            :n_bins => result.n_bins,
            :delta => Dict(zip(result.names, result.delta)),
        )
        note = "Borgonovo delta (n=$(result.n_samples), bins=$(result.n_bins), d=$(length(result.names)))"
        return DerivationEvent(
            :sensitivity, target;
            inputs = copy(result.names), witness, verification = :checked_runtime, note
        )
    elseif result isa ShapleyResult
        witness = Dict{Symbol, Any}(
            :method => :shapley,
            :mode => result.mode,
            :variance => result.variance,
            :shapley => Dict(zip(result.names, result.shapley)),
        )
        note = "Shapley effects (mode=:$(result.mode), d=$(length(result.names)), sum=$(round(sum(result.shapley); digits = 4)))"
        return DerivationEvent(
            :sensitivity, target;
            inputs = copy(result.names), witness, verification = :checked_runtime, note
        )
    elseif result isa MC2DSensitivityResult
        all_ns = vcat(result.v_names, result.u_names)
        witness = Dict{Symbol, Any}(
            :method => :mc2d_sensitivity,
            :inner_method => result.method,
            :v_variance_share => result.v_variance_share,
            :u_variance_share => result.u_variance_share,
            :v_scores => Dict(zip(result.v_names, result.v_scores)),
            :u_scores => Dict(zip(result.u_names, result.u_scores)),
        )
        note = "2D-MC sensitivity ($(result.method), V_share=$(round(100.0 * result.v_variance_share; digits = 1))%, U_share=$(round(100.0 * result.u_variance_share; digits = 1))%)"
        return DerivationEvent(
            :sensitivity, target;
            inputs = all_ns, witness, verification = :checked_runtime, note
        )
    elseif result isa SensitivityVOIComparison
        all_ns = Symbol[r.parameter for r in result.rows]
        witness = Dict{Symbol, Any}(
            :method => :sensitivity_vs_voi,
            :evpi => result.evpi,
            :kendall_tau => result.kendall_tau,
            :n_inversions => length(result.priority_inversions),
            :has_priority_inversion => result.has_priority_inversion,
        )
        note = "Sensitivity vs VOI (EVPI=$(round(result.evpi; sigdigits = 4)), tau=$(round(result.kendall_tau; digits = 3)), inversions=$(length(result.priority_inversions)))"
        return DerivationEvent(
            :sensitivity, target;
            inputs = all_ns, witness, verification = :checked_runtime, note
        )
    end
    throw(
        SensitivityValidationError(
            "unsupported sensitivity result type $(typeof(result)) for record_sensitivity!"
        )
    )
end

function _record_sensitivity!(
        model_ledger::ModelLedger,
        result;
        target::Symbol = :sensitivity_analysis
    )::ModelLedger
    ev = _sensitivity_event(result, target)
    push!(model_ledger.events, ev)
    model_ledger.metadata[:last_sensitivity_method] = ev.witness[:method]
    model_ledger.metadata[:n_sensitivity_events] =
        get(model_ledger.metadata, :n_sensitivity_events, 0) + 1
    return model_ledger
end

end # module EcologicalSensitivityResilienceCoreExt
