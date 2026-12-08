@testset "Weak-dependency extensions" begin
    # --------------------------------------------------------------------------
    # 1. ExpertElicitation extension: mc2d_sensitivity (V-vs-U decomposition)
    # --------------------------------------------------------------------------
    @testset "ExpertElicitation: mc2d_sensitivity" begin
        rng = Xoshiro(2026)
        nsv, nsu = 200, 120
        weather_v = ExpertElicitation.mc_stoc(Normal(0.0, 2.0), :V; nsv, rng)
        micro_v = ExpertElicitation.mc_stoc(Normal(0.0, 0.5), :V; nsv, rng)
        growth_u = ExpertElicitation.mc_stoc(Normal(1.0, 0.8), :U; nsu, rng)
        carry_u = ExpertElicitation.mc_stoc(Normal(0.0, 0.2), :U; nsu, rng)
        out_vu = 3.0 * weather_v + 0.4 * micro_v + 2.5 * growth_u - 0.8 * carry_u

        res_prcc = mc2d_sensitivity(
            out_vu,
            (; weather = weather_v, micro = micro_v),
            (; growth = growth_u, carry = carry_u);
            method = :prcc
        )
        @test res_prcc isa MC2DSensitivityResult
        @test length(res_prcc) == 4
        @test isapprox(res_prcc.v_variance_share + res_prcc.u_variance_share, 1.0; atol = 1.0e-13)
        # Aleatory weather variance is 36, micro is 0.04; epistemic growth is 4, carry is 0.0256
        @test res_prcc.v_variance_share > 0.8
        @test res_prcc.v_scores[1] > 0.95
        @test res_prcc.u_scores[1] > 0.95
        @test res_prcc.u_scores[2] < -0.5
        @test res_prcc.u_result isa PRCCResult
        @test occursin("MC2DSensitivityResult", sprint(show, res_prcc))
        @test Tables.istable(MC2DSensitivityResult)
        @test length(Tables.rows(res_prcc)) == 4

        # Spearman and Shapley modes + MCModel overload
        res_sp = mc2d_sensitivity(
            out_vu, (; weather = weather_v), (; growth = growth_u, carry = carry_u);
            method = :spearman
        )
        @test res_sp.u_scores[1] > 0.9
        res_sh = mc2d_sensitivity(
            out_vu, (; weather = weather_v, micro = micro_v),
            (; growth = growth_u, carry = carry_u);
            method = :shapley, shapley_method = :gaussian
        )
        @test isapprox(sum(res_sh.u_scores), 1.0; atol = 1.0e-12)
        @test res_sh.u_scores[1] > 0.9

        mdl = ExpertElicitation.MCModel(;
            weather = weather_v, growth = growth_u, carry = carry_u, biomass = out_vu
        )
        res_mdl = mc2d_sensitivity(mdl, :biomass; method = :prcc)
        @test res_mdl.v_names == [:weather]
        @test res_mdl.u_names == [:growth, :carry]

        # Law of Total Variance support for Rao-Blackwellised mc2d_sensitivity outputs
        v_extra = 25.0
        res_rb_s = mc2d_sensitivity(
            out_vu,
            (; weather = weather_v, micro = micro_v),
            (; growth = growth_u, carry = carry_u);
            method = :prcc, within_variances = v_extra
        )
        res_rb_mat = mc2d_sensitivity(
            out_vu,
            (; weather = weather_v, micro = micro_v),
            (; growth = growth_u, carry = carry_u);
            method = :prcc, within_variances = fill(v_extra, nsv, nsu)
        )
        res_rb_vec = mc2d_sensitivity(
            out_vu,
            (; weather = weather_v, micro = micro_v),
            (; growth = growth_u, carry = carry_u);
            method = :prcc, within_variances = fill(v_extra, nsu)
        )
        v_raw_comp = res_prcc.v_variance_share * res_prcc.total_variance
        u_raw_comp = res_prcc.u_variance_share * res_prcc.total_variance
        tot_rb_ex = res_prcc.total_variance + v_extra
        for rr in (res_rb_s, res_rb_mat, res_rb_vec)
            @test isapprox(rr.total_variance, tot_rb_ex; rtol = 1.0e-13)
            @test isapprox(rr.v_variance_share, (v_raw_comp + v_extra) / tot_rb_ex; atol = 1.0e-13)
            @test isapprox(rr.u_variance_share, u_raw_comp / tot_rb_ex; atol = 1.0e-13)
            @test isapprox(rr.v_variance_share + rr.u_variance_share, 1.0; atol = 1.0e-14)
        end
        @test_throws SensitivityValidationError mc2d_sensitivity(
            out_vu, (; weather = weather_v), (; growth = growth_u);
            within_variances = -1.0
        )
    end

    # --------------------------------------------------------------------------
    # 2. DecisionAnalysis extension: compare_sensitivity_vs_voi
    # --------------------------------------------------------------------------
    @testset "DecisionAnalysis: compare_sensitivity_vs_voi" begin
        rng = Xoshiro(77)
        n = 800
        # Classic priority inversion:
        # - weather_v (aleatory V): huge effect on focal outcome, zero VOI!
        # - baseline_u (epistemic U): huge additive effect on ALL actions equally -> high
        #   sensitivity on focal outcome, ZERO EVPPI!
        # - switch_u (epistemic U): modest effect on focal outcome, but flips which action
        #   is optimal -> moderate sensitivity, HIGH EVPPI!
        weather_v = randn(rng, n) .* 5.0
        baseline_u = randn(rng, n) .* 4.0
        switch_u = randn(rng, n) .* 1.0

        # Action 1 payoff = 10 + baseline_u + 0.5 * switch_u
        # Action 2 payoff = 10 + baseline_u - 1.5 * switch_u
        # Notice baseline_u shifts both actions identically -> EVPPI(baseline_u) ≈ 0!
        # Focal ecological observation includes aleatory weather_v as well.
        q1 = 10.0 .+ baseline_u .+ 0.5 .* switch_u
        q2 = 10.0 .+ baseline_u .- 1.5 .* switch_u
        y_focal = q1 .+ weather_v

        belief = DecisionAnalysis.SampleBelief((; baseline = baseline_u, switch = switch_u))
        payoff = DecisionAnalysis.PayoffTable(
            [:conserve, :intervene],
            DecisionAnalysis.state_labels(belief),
            vcat(q1', q2')
        )
        prob = DecisionAnalysis.DecisionProblem(payoff, belief)

        cmp = compare_sensitivity_vs_voi(
            prob, (; baseline = baseline_u, switch = switch_u), y_focal;
            v_samples = (; weather = weather_v),
            rank_by = :abs_spearman,
            shapley_method = :gaussian,
            rng = Xoshiro(77)
        )
        @test cmp isa SensitivityVOIComparison
        @test length(cmp) == 3
        @test cmp.evpi > 0.5
        @test cmp.has_priority_inversion
        @test !isempty(cmp.priority_inversions)
        @test cmp.kendall_tau < 0.0   # negative rank correlation between sensitivity & VOI!

        # Row 1 (sorted by VOI rank) must be :switch
        @test cmp.rows[1].parameter === :switch
        @test cmp.rows[1].evppi_pct_of_evpi > 80.0
        # :baseline and :weather must have higher sensitivity than :switch but ~0 EVPPI
        kinds = Set(inv.kind for inv in cmp.priority_inversions)
        @test :aleatory_vs_epistemic in kinds
        @test :high_sens_zero_voi in kinds
        @test occursin("SensitivityVOIComparison", sprint(show, cmp))
        @test occursin("PriorityInversion", sprint(show, first(cmp.priority_inversions)))

        # Tables.jl interface
        @test Tables.istable(SensitivityVOIComparison)
        @test length(Tables.rows(cmp)) == 3
        cols = Tables.columns(cmp)
        @test cols.parameter[1] === :switch

        # Matrix + FiniteBelief overload works seamlessly
        fb = DecisionAnalysis.FiniteBelief(
            [Symbol(:s, i) for i in 1:n], fill(1.0 / n, n)
        )
        prob_fb = DecisionAnalysis.DecisionProblem(
            DecisionAnalysis.PayoffTable([:conserve, :intervene], fb.states, vcat(q1', q2')),
            fb
        )
        cmp_mat = compare_sensitivity_vs_voi(
            prob_fb, hcat(baseline_u, switch_u), y_focal;
            names = [:baseline, :switch], rank_by = :shapley, shapley_method = :gaussian
        )
        @test cmp_mat.rows[1].parameter === :switch
        @test cmp_mat.has_priority_inversion
    end

    # --------------------------------------------------------------------------
    # 3. ModelProvenance extension: provenance_bounds & provenance_sensitivity_audit
    # --------------------------------------------------------------------------
    @testset "ModelProvenance: bounds and sensitivity audit" begin
        p_emp = ModelProvenance.LiteratureParameter(
            :r, "Growth rate", 0.4, 0.2, 0.6, "yr^-1",
            :empirical, ["Field2022"], "Focal marsh", "Measured directly."
        )
        p_proxy = ModelProvenance.LiteratureParameter(
            :m, "Proxy mortality", 0.2, 0.05, 0.45, "yr^-1",
            :proxy_taxon, ["Proxy2019"], "Sister species", "Transferred rate."
        )
        p_alea = ModelProvenance.LiteratureParameter(
            :rain, "Rainfall anomaly", 0.0, -1.0, 1.0, "sd",
            :empirical, ["Met2020"], "Regional met", "Interannual climate.",
            uncertainty_axis = :aleatory
        )
        g_m = ModelProvenance.KnowledgeGap(
            :gap_m, :m, "Focal mortality unmeasured", "Drives collapse risk",
            "Uniform sensitivity bound", "Mark-recapture study", :high
        )
        ledger = ModelProvenance.EvidenceLedger(
            :marsh_demo, "Marsh Demo", "Salt marsh",
            [p_emp, p_proxy, p_alea], [g_m], ["Field2022", "Proxy2019", "Met2020"]
        )

        bnds = provenance_bounds(ledger)
        @test keys(bnds) == (:r, :m)
        @test bnds.r == (0.2, 0.6)
        @test bnds.m == (0.05, 0.45)

        dists = provenance_bounds(ledger; as_distributions = true)
        @test dists.r == Uniform(0.2, 0.6)

        # Output strongly depends on proxy parameter :m
        res = sobol_indices(x -> 0.2 * x[1] - 3.0 * x[2], bnds; N = 512, n_boot = 0)
        audit = provenance_sensitivity_audit(ledger, res; threshold = 0.2)
        @test audit isa ProvenanceSensitivityAudit
        @test audit.n_flagged == 1
        @test audit.rows[1].parameter === :m
        @test audit.rows[1].flagged
        @test audit.rows[1].non_empirical
        @test audit.rows[1].has_knowledge_gap
        @test audit.non_empirical_sensitivity_share > 0.9
        @test occursin("ProvenanceSensitivityAudit", sprint(show, audit))
        @test Tables.istable(ProvenanceSensitivityAudit)
        @test length(Tables.rows(audit)) == 2
    end

    # --------------------------------------------------------------------------
    # 4. ResilienceCore extension: resilience_sensitivity & record_sensitivity!
    # --------------------------------------------------------------------------
    @testset "ResilienceCore: resilience_sensitivity and record_sensitivity!" begin
        # 2-species stable community Jacobian J(x) = [-x[1] 0.1; -0.1 -x[2]]
        builder(x) = ResilienceCore.ContinuousJacobian([-x[1] 0.1; -0.1 -x[2]])
        bnds = (; d1 = (0.5, 2.0), d2 = (1.5, 3.0))
        res_sobol = resilience_sensitivity(
            builder, bnds; metric = :resilience, method = :sobol, N = 512, n_boot = 0
        )
        @test res_sobol isa SobolResult
        # d1 is smaller (closer to 0), so it dominates asymptotic resilience -Re(λ_max)!
        @test res_sobol.first_order[1] > 0.85

        res_morris = resilience_sensitivity(
            builder, bnds; metric = :reactivity, method = :morris,
            n_trajectories = 16, n_boot = 0
        )
        @test res_morris isa MorrisResult
        @test length(res_morris) == 2

        ml = ResilienceCore.ModelLedger(:foodweb_demo)
        record_sensitivity!(ml, res_sobol; target = :asymptotic_resilience)
        record_sensitivity!(ml, res_morris; target = :transient_reactivity)
        @test length(ml.events) == 2
        @test ml.events[1].kind === :sensitivity
        @test ml.events[1].target === :asymptotic_resilience
        @test ml.metadata[:n_sensitivity_events] == 2
    end
end
