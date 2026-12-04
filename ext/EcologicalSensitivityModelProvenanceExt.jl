module EcologicalSensitivityModelProvenanceExt

using Distributions: Uniform
using EcologicalSensitivity: EcologicalSensitivity, BorgonovoResult, MorrisResult,
    PRCCResult, ProvenanceSensitivityAudit, ProvenanceSensitivityRow,
    SensitivityVOIComparison, SensitivityValidationError, ShapleyResult, SobolResult
using ModelProvenance: ModelProvenance, EvidenceLedger, VALID_EVIDENCE_GRADES,
    VALID_UNCERTAINTY_AXES, knowledge_gaps_for

const _NON_EMPIRICAL_GRADES = (:proxy_taxon, :expert_elicitation, :knowledge_gap)

function _provenance_bounds(
        ledger::EvidenceLedger;
        include_axes = (:epistemic, :mixed),
        grades = nothing,
        as_distributions::Bool = false
    )
    ax_set = Set{Symbol}(Symbol(a) for a in include_axes)
    for a in ax_set
        a in VALID_UNCERTAINTY_AXES ||
            throw(
            SensitivityValidationError(
                "invalid uncertainty axis :$a; expected subset of $VALID_UNCERTAINTY_AXES"
            )
        )
    end
    grade_set = if grades === nothing
        nothing
    else
        gs = Set{Symbol}(Symbol(g) for g in grades)
        for g in gs
            g in VALID_EVIDENCE_GRADES ||
                throw(
                SensitivityValidationError(
                    "invalid evidence grade :$g; expected subset of $VALID_EVIDENCE_GRADES"
                )
            )
        end
        gs
    end

    ks = Symbol[]
    vals = Any[]
    for p in ledger.parameters
        p.uncertainty_axis in ax_set || continue
        if grade_set !== nothing && !(p.grade in grade_set)
            continue
        end
        p.upper > p.lower || continue
        push!(ks, p.name)
        push!(vals, as_distributions ? Uniform(p.lower, p.upper) : (p.lower, p.upper))
    end
    isempty(ks) &&
        throw(
        SensitivityValidationError(
            "no uncertain parameters (lower < upper) in ledger :$(ledger.id) matched include_axes/grades"
        )
    )
    return NamedTuple{Tuple(ks)}(Tuple(vals))
end

function _extract_scores(result, metric::Symbol)::Tuple{Vector{Symbol}, Vector{Float64}, Symbol}
    if result isa SobolResult
        m = metric === :auto ? :total_order : metric
        if m === :total_order
            return copy(result.names), Float64[max(0.0, v) for v in result.total_order], m
        elseif m === :first_order
            return copy(result.names), Float64[max(0.0, v) for v in result.first_order], m
        end
        throw(SensitivityValidationError("unsupported metric :$m for SobolResult (use :total_order or :first_order)"))
    elseif result isa MorrisResult
        m = metric === :auto ? :mu_star : metric
        if m === :mu_star
            return copy(result.names), copy(result.mu_star), m
        elseif m === :sigma
            return copy(result.names), copy(result.sigma), m
        end
        throw(SensitivityValidationError("unsupported metric :$m for MorrisResult (use :mu_star or :sigma)"))
    elseif result isa PRCCResult
        m = metric === :auto ? :abs_prcc : metric
        if m === :abs_prcc
            return copy(result.names), Float64[abs(v) for v in result.prcc], m
        elseif m === :abs_spearman
            return copy(result.names), Float64[abs(v) for v in result.spearman], m
        end
        throw(SensitivityValidationError("unsupported metric :$m for PRCCResult (use :abs_prcc or :abs_spearman)"))
    elseif result isa BorgonovoResult
        m = metric === :auto ? :delta : metric
        m === :delta ||
            throw(SensitivityValidationError("unsupported metric :$m for BorgonovoResult (use :delta)"))
        return copy(result.names), copy(result.delta), m
    elseif result isa ShapleyResult
        m = metric === :auto ? :shapley : metric
        m === :shapley ||
            throw(SensitivityValidationError("unsupported metric :$m for ShapleyResult (use :shapley)"))
        return copy(result.names), Float64[max(0.0, v) for v in result.shapley], m
    elseif result isa SensitivityVOIComparison
        m = metric === :auto ? :shapley : metric
        ns = Symbol[r.parameter for r in result.rows]
        sc = if m === :shapley
            Float64[max(0.0, r.shapley) for r in result.rows]
        elseif m === :abs_spearman
            Float64[r.abs_spearman for r in result.rows]
        elseif m === :abs_prcc
            Float64[abs(r.prcc) for r in result.rows]
        elseif m === :evppi
            Float64[r.evppi for r in result.rows]
        else
            throw(SensitivityValidationError("unsupported metric :$m for SensitivityVOIComparison"))
        end
        return ns, sc, m
    end
    throw(
        SensitivityValidationError(
            "unsupported sensitivity result type $(typeof(result)) for provenance_sensitivity_audit"
        )
    )
end

function _provenance_sensitivity_audit(
        ledger::EvidenceLedger,
        result;
        metric::Symbol = :auto,
        threshold::Real = 0.1
    )::ProvenanceSensitivityAudit
    thr = Float64(threshold)
    (isfinite(thr) && thr >= 0.0) ||
        throw(SensitivityValidationError("threshold must be finite and nonnegative, got $threshold"))

    pnames, scores, used_metric = _extract_scores(result, metric)
    param_map = Dict{Symbol, Any}()
    for p in ledger.parameters
        param_map[p.name] = p
    end
    gap_params = Set{Symbol}(Symbol(g.parameter) for g in knowledge_gaps_for(ledger))

    ord = sortperm(1:length(pnames); by = i -> (-scores[i], pnames[i]))
    rows = Vector{ProvenanceSensitivityRow}(undef, length(pnames))
    n_flagged = 0
    tot_score = 0.0
    nonemp_score = 0.0

    for (rk, i) in enumerate(ord)
        nm = pnames[i]
        sc = scores[i]
        tot_score += sc
        if haskey(param_map, nm)
            p = param_map[nm]
            grade = p.grade
            axis = p.uncertainty_axis
            nonemp = grade in _NON_EMPIRICAL_GRADES
            has_gap = nm in gap_params
        else
            grade = :untracked
            axis = :epistemic
            nonemp = true
            has_gap = nm in gap_params
        end
        nonemp && (nonemp_score += sc)
        flagged = nonemp && sc >= thr
        flagged && (n_flagged += 1)
        rows[rk] = ProvenanceSensitivityRow(
            nm, grade, axis, nonemp, has_gap, sc, rk, flagged
        )
    end

    share = tot_score > 0.0 ? nonemp_score / tot_score : 0.0
    return ProvenanceSensitivityAudit(
        ledger.id, used_metric, thr, rows, n_flagged, share
    )
end

end # module EcologicalSensitivityModelProvenanceExt
