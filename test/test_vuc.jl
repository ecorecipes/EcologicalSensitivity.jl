@testset "Three-axis (V, U, C) variance decomposition and decision-flip attribution" begin
    # --------------------------------------------------------------------------
    # 1. Exact analytical 3-way Gaussian / weighted functional ANOVA benchmark
    # --------------------------------------------------------------------------
    @testset "Exact analytical 3-way functional ANOVA and 3-player Shapley" begin
        # 3-point Gauss-Hermite nodes/weights integrate polynomials of degree <= 5
        # against N(0, 1) identically, so E[X] = 0, Var(X) = 1 exactly on the grid.
        gh_nodes = Float64[-sqrt(3.0), 0.0, sqrt(3.0)]
        gh_weights = Float64[1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0]

        mu0 = 10.0
        a_v, a_u, a_c = 1.5, -2.2, 0.9
        a_vu, a_vc, a_uc = 0.7, -0.5, 1.1
        a_vuc = 0.6

        f_gauss(v, u, c) =
            mu0 + a_v * v + a_u * u + a_c * c +
            a_vu * v * u + a_vc * v * c + a_uc * u * c + a_vuc * v * u * c

        res = vuc_decomposition(
            f_gauss, gh_nodes, gh_nodes, gh_nodes;
            v_weights = gh_weights,
            u_weights = gh_weights,
            conception_weights = gh_weights,
            conception_names = [:richness, :shannon, :phylogenetic]
        )
        @test res isa ThreeAxisDecompositionResult
        @test length(res) == 3
        @test res.n_v == 3 && res.n_u == 3 && res.n_c == 3
        @test res.conception_names == [:richness, :shannon, :phylogenetic]

        vv_ex = a_v^2
        vu_ex = a_u^2
        vc_ex = a_c^2
        vvu_ex = a_vu^2
        vvc_ex = a_vc^2
        vuc_ex = a_uc^2
        vvuc_ex = a_vuc^2
        vtot_ex = vv_ex + vu_ex + vc_ex + vvu_ex + vvc_ex + vuc_ex + vvuc_ex

        @test isapprox(res.total_variance, vtot_ex; rtol = 1.0e-13, atol = 1.0e-13)
        @test isapprox(res.first_order.V, vv_ex / vtot_ex; atol = 1.0e-13)
        @test isapprox(res.first_order.U, vu_ex / vtot_ex; atol = 1.0e-13)
        @test isapprox(res.first_order.C, vc_ex / vtot_ex; atol = 1.0e-13)

        @test isapprox(res.interaction_variance.VU, vvu_ex; atol = 1.0e-13)
        @test isapprox(res.interaction_variance.VC, vvc_ex; atol = 1.0e-13)
        @test isapprox(res.interaction_variance.UC, vuc_ex; atol = 1.0e-13)
        @test isapprox(res.interaction_variance.VUC, vvuc_ex; atol = 1.0e-13)

        # Exact ANOVA additivity: sum of 7 orthogonal variance components == total_variance
        v_sum = res.total_variance * (
            res.first_order.V + res.first_order.U + res.first_order.C
        ) + res.interaction_variance.VU + res.interaction_variance.VC +
            res.interaction_variance.UC + res.interaction_variance.VUC
        @test isapprox(v_sum, res.total_variance; rtol = 1.0e-14, atol = 1.0e-14)

        # Exact Sobol total-effect indices
        @test isapprox(
            res.total_effect.V, (vv_ex + vvu_ex + vvc_ex + vvuc_ex) / vtot_ex;
            atol = 1.0e-13
        )
        @test isapprox(
            res.total_effect.U, (vu_ex + vvu_ex + vuc_ex + vvuc_ex) / vtot_ex;
            atol = 1.0e-13
        )
        @test isapprox(
            res.total_effect.C, (vc_ex + vvc_ex + vuc_ex + vvuc_ex) / vtot_ex;
            atol = 1.0e-13
        )

        # Exact 3-player Shapley effects and aliases
        phi_v_ex = (vv_ex + 0.5 * vvu_ex + 0.5 * vvc_ex + vvuc_ex / 3.0) / vtot_ex
        phi_u_ex = (vu_ex + 0.5 * vvu_ex + 0.5 * vuc_ex + vvuc_ex / 3.0) / vtot_ex
        phi_c_ex = (vc_ex + 0.5 * vvc_ex + 0.5 * vuc_ex + vvuc_ex / 3.0) / vtot_ex
        @test isapprox(res.shapley.V, phi_v_ex; atol = 1.0e-13)
        @test isapprox(res.shapley.U, phi_u_ex; atol = 1.0e-13)
        @test isapprox(res.shapley.C, phi_c_ex; atol = 1.0e-13)
        @test isapprox(res.shapley.V + res.shapley.U + res.shapley.C, 1.0; atol = 1.0e-14)
        @test res.aleatory_share == res.shapley.V
        @test res.data_reducible_share == res.shapley.U
        @test res.normative_share == res.shapley.C
        @test res.dominant_axis === :U

        # Fundamental Sobol-Shapley sandwich inequalities: 0 <= S_i <= phi_i <= S_Ti <= 1
        for ax in (:V, :U, :C)
            @test 0.0 <= getfield(res.first_order, ax) <= getfield(res.shapley, ax) <=
                getfield(res.total_effect, ax) <= 1.0 + 1.0e-15
        end

        # Arbitrary non-uniform random weighted grid matches exact weighted closed-form
        rng = Xoshiro(202604)
        nv, nu, nc = 11, 9, 4
        wv = rand(rng, nv)
        wv ./= sum(wv)
        wu = rand(rng, nu)
        wu ./= sum(wu)
        wc = rand(rng, nc)
        wc ./= sum(wc)
        v_raw = randn(rng, nv)
        u_raw = randn(rng, nu)
        c_raw = randn(rng, nc)
        v_z = v_raw .- sum(wv .* v_raw)
        u_z = u_raw .- sum(wu .* u_raw)
        c_z = c_raw .- sum(wc .* c_raw)
        sv2 = sum(wv .* (v_z .^ 2))
        su2 = sum(wu .* (u_z .^ 2))
        sc2 = sum(wc .* (c_z .^ 2))

        Y = [f_gauss(v_z[i], u_z[j], c_z[k]) for i in 1:nv, j in 1:nu, k in 1:nc]
        rw = vuc_decomposition(
            Y; v_weights = wv, u_weights = wu, conception_weights = wc
        )
        v_ex_map = (
            V = a_v^2 * sv2, U = a_u^2 * su2, C = a_c^2 * sc2,
            VU = a_vu^2 * sv2 * su2, VC = a_vc^2 * sv2 * sc2,
            UC = a_uc^2 * su2 * sc2, VUC = a_vuc^2 * sv2 * su2 * sc2,
        )
        vt_w = sum(values(v_ex_map))
        @test isapprox(rw.total_variance, vt_w; rtol = 1.0e-13)
        @test isapprox(rw.first_order.V, v_ex_map.V / vt_w; atol = 1.0e-13)
        @test isapprox(rw.first_order.U, v_ex_map.U / vt_w; atol = 1.0e-13)
        @test isapprox(rw.first_order.C, v_ex_map.C / vt_w; atol = 1.0e-13)
        @test isapprox(rw.interaction_variance.VU, v_ex_map.VU; rtol = 1.0e-13)
        @test isapprox(rw.interaction_variance.VC, v_ex_map.VC; rtol = 1.0e-13)
        @test isapprox(rw.interaction_variance.UC, v_ex_map.UC; rtol = 1.0e-13)
        @test isapprox(rw.interaction_variance.VUC, v_ex_map.VUC; rtol = 1.0e-13)
        @test isapprox(rw.shapley.V + rw.shapley.U + rw.shapley.C, 1.0; atol = 1.0e-14)

        # Large constant offset (1e7): two-pass centering stays accurate to ~Float64 input ULP
        Y_shifted = Y .+ 1.0e7
        r_shift = vuc_decomposition(
            Y_shifted; v_weights = wv, u_weights = wu, conception_weights = wc
        )
        @test isapprox(r_shift.total_variance, rw.total_variance; rtol = 1.0e-8)
        @test isapprox(r_shift.shapley.V, rw.shapley.V; atol = 1.0e-8)
        @test isapprox(r_shift.shapley.U, rw.shapley.U; atol = 1.0e-8)
        @test isapprox(r_shift.shapley.C, rw.shapley.C; atol = 1.0e-8)

        # Law of Total Variance support for Rao-Blackwellised conditional expectations
        sig2 = 3.5
        vtot_rb = vtot_ex + sig2
        r_rb_scalar = vuc_decomposition(
            f_gauss, gh_nodes, gh_nodes, gh_nodes;
            v_weights = gh_weights, u_weights = gh_weights, conception_weights = gh_weights,
            within_variances = sig2
        )
        r_rb_fn = vuc_decomposition(
            f_gauss, gh_nodes, gh_nodes, gh_nodes;
            v_weights = gh_weights, u_weights = gh_weights, conception_weights = gh_weights,
            within_variances = (v, u, c) -> sig2
        )
        Y_gh = [f_gauss(vi, ui, ci) for vi in gh_nodes, ui in gh_nodes, ci in gh_nodes]
        r_rb_arr = vuc_decomposition(
            Y_gh;
            v_weights = gh_weights, u_weights = gh_weights, conception_weights = gh_weights,
            within_variances = fill(sig2, 3, 3, 3)
        )
        for r_rb in (r_rb_scalar, r_rb_fn, r_rb_arr)
            @test isapprox(r_rb.total_variance, vtot_rb; rtol = 1.0e-13)
            @test isapprox(r_rb.first_order.V, (vv_ex + sig2) / vtot_rb; atol = 1.0e-13)
            @test isapprox(r_rb.first_order.U, vu_ex / vtot_rb; atol = 1.0e-13)
            @test isapprox(r_rb.first_order.C, vc_ex / vtot_rb; atol = 1.0e-13)
            @test isapprox(
                r_rb.total_effect.V,
                (vv_ex + sig2 + vvu_ex + vvc_ex + vvuc_ex) / vtot_rb;
                atol = 1.0e-13
            )
            @test isapprox(
                r_rb.shapley.V,
                (vv_ex + sig2 + 0.5 * vvu_ex + 0.5 * vvc_ex + vvuc_ex / 3.0) / vtot_rb;
                atol = 1.0e-13
            )
            @test isapprox(
                r_rb.shapley.V + r_rb.shapley.U + r_rb.shapley.C, 1.0; atol = 1.0e-14
            )
            for ax in (:V, :U, :C)
                @test 0.0 <= getfield(r_rb.first_order, ax) <=
                    getfield(r_rb.shapley, ax) <=
                    getfield(r_rb.total_effect, ax) <= 1.0 + 1.0e-15
            end
        end

        # Heteroscedastic conditional variance: E[1 + 0.5*V^2 + 0.25*U^2 + 0.25*C^2] = 2.0
        r_het = vuc_decomposition(
            f_gauss, gh_nodes, gh_nodes, gh_nodes;
            v_weights = gh_weights, u_weights = gh_weights, conception_weights = gh_weights,
            within_variances = (v, u, c) -> 1.0 + 0.5 * v^2 + 0.25 * u^2 + 0.25 * c^2
        )
        vtot_het = vtot_ex + 2.0
        @test isapprox(r_het.total_variance, vtot_het; rtol = 1.0e-13)
        @test isapprox(r_het.first_order.U, vu_ex / vtot_het; atol = 1.0e-13)
        @test isapprox(r_het.first_order.C, vc_ex / vtot_het; atol = 1.0e-13)
        @test isapprox(
            r_het.total_effect.V,
            (vv_ex + 2.0 + vvu_ex + vvc_ex + vvuc_ex) / vtot_het;
            atol = 1.0e-13
        )

        # Fully Rao-Blackwellised V axis (n_v == 1): recovers exact aleatory share!
        Y_nv1 = [a_u * ui + a_c * ci for _ in 1:1, ui in gh_nodes, ci in gh_nodes]
        r_nv1_no_wv = vuc_decomposition(
            Y_nv1; u_weights = gh_weights, conception_weights = gh_weights
        )
        @test r_nv1_no_wv.aleatory_share == 0.0
        r_nv1_rb = vuc_decomposition(
            Y_nv1;
            u_weights = gh_weights, conception_weights = gh_weights,
            within_variances = 4.0
        )
        vt_nv1 = a_u^2 + a_c^2 + 4.0
        @test isapprox(r_nv1_rb.total_variance, vt_nv1; rtol = 1.0e-13)
        @test isapprox(r_nv1_rb.aleatory_share, 4.0 / vt_nv1; atol = 1.0e-13)
        @test isapprox(r_nv1_rb.first_order.V, 4.0 / vt_nv1; atol = 1.0e-13)
        @test isapprox(r_nv1_rb.total_effect.V, 4.0 / vt_nv1; atol = 1.0e-13)
        @test isapprox(r_nv1_rb.first_order.U, a_u^2 / vt_nv1; atol = 1.0e-13)
        @test isapprox(r_nv1_rb.first_order.C, a_c^2 / vt_nv1; atol = 1.0e-13)

        # Validation errors on invalid within_variances
        @test_throws SensitivityValidationError vuc_decomposition(Y_gh; within_variances = -0.5)
        @test_throws SensitivityValidationError vuc_decomposition(
            Y_gh; within_variances = fill(1.0, 2, 3, 3)
        )
        @test_throws SensitivityValidationError vuc_decomposition(
            f_gauss, gh_nodes, gh_nodes, gh_nodes;
            within_variances = (v, u, c) -> -1.0
        )
    end

    # --------------------------------------------------------------------------
    # 2. Pure-axis, pure-interaction, single-conception, and degenerate cases
    # --------------------------------------------------------------------------
    @testset "Pure-axis, pure-interaction, single-conception, and constant tensors" begin
        v = [-2.0, -1.0, 1.0, 2.0]
        u = [-1.5, 0.0, 1.5]
        c = [-1.0, 1.0]

        # Pure V
        rv = vuc_decomposition((vi, ui, ci) -> 3.0 * vi + 4.0, v, u, c)
        @test rv.dominant_axis === :V
        @test isapprox(rv.first_order.V, 1.0; atol = 1.0e-14)
        @test isapprox(rv.shapley.V, 1.0; atol = 1.0e-14)
        @test rv.first_order.U == 0.0 && rv.first_order.C == 0.0
        @test rv.data_reducible_share == 0.0 && rv.normative_share == 0.0

        # Pure U
        ru = vuc_decomposition((vi, ui, ci) -> -2.0 * ui, v, u, c)
        @test ru.dominant_axis === :U
        @test isapprox(ru.first_order.U, 1.0; atol = 1.0e-14)
        @test isapprox(ru.data_reducible_share, 1.0; atol = 1.0e-14)
        @test ru.aleatory_share == 0.0 && ru.normative_share == 0.0

        # Pure C
        rc = vuc_decomposition((vi, ui, ci) -> 5.0 * ci, v, u, c)
        @test rc.dominant_axis === :C
        @test isapprox(rc.first_order.C, 1.0; atol = 1.0e-14)
        @test isapprox(rc.normative_share, 1.0; atol = 1.0e-14)
        @test rc.aleatory_share == 0.0 && rc.data_reducible_share == 0.0

        # Pure pairwise interactions
        rvu = vuc_decomposition((vi, ui, ci) -> vi * ui, v, u, c)
        @test isapprox(rvu.first_order.V, 0.0; atol = 1.0e-14)
        @test isapprox(rvu.first_order.U, 0.0; atol = 1.0e-14)
        @test isapprox(rvu.first_order.C, 0.0; atol = 1.0e-14)
        @test isapprox(rvu.total_effect.V, 1.0; atol = 1.0e-14)
        @test isapprox(rvu.total_effect.U, 1.0; atol = 1.0e-14)
        @test isapprox(rvu.total_effect.C, 0.0; atol = 1.0e-14)
        @test isapprox(rvu.shapley.V, 0.5; atol = 1.0e-14)
        @test isapprox(rvu.shapley.U, 0.5; atol = 1.0e-14)
        @test isapprox(rvu.shapley.C, 0.0; atol = 1.0e-14)

        rvc = vuc_decomposition((vi, ui, ci) -> vi * ci, v, u, c)
        @test isapprox(rvc.shapley.V, 0.5; atol = 1.0e-14)
        @test isapprox(rvc.shapley.U, 0.0; atol = 1.0e-14)
        @test isapprox(rvc.shapley.C, 0.5; atol = 1.0e-14)

        ruc = vuc_decomposition((vi, ui, ci) -> ui * ci, v, u, c)
        @test isapprox(ruc.shapley.V, 0.0; atol = 1.0e-14)
        @test isapprox(ruc.shapley.U, 0.5; atol = 1.0e-14)
        @test isapprox(ruc.shapley.C, 0.5; atol = 1.0e-14)

        # Pure 3-way interaction -> equal 1/3 Shapley split across V, U, C
        rvuc = vuc_decomposition((vi, ui, ci) -> vi * ui * ci, v, u, c)
        @test isapprox(rvuc.first_order.V, 0.0; atol = 1.0e-14)
        @test isapprox(rvuc.first_order.U, 0.0; atol = 1.0e-14)
        @test isapprox(rvuc.first_order.C, 0.0; atol = 1.0e-14)
        @test isapprox(rvuc.total_effect.V, 1.0; atol = 1.0e-14)
        @test isapprox(rvuc.total_effect.U, 1.0; atol = 1.0e-14)
        @test isapprox(rvuc.total_effect.C, 1.0; atol = 1.0e-14)
        @test isapprox(rvuc.shapley.V, 1.0 / 3.0; atol = 1.0e-14)
        @test isapprox(rvuc.shapley.U, 1.0 / 3.0; atol = 1.0e-14)
        @test isapprox(rvuc.shapley.C, 1.0 / 3.0; atol = 1.0e-14)

        # Single conception (n_c == 1): exact 2D Law of Total Variance correspondence
        rng = Xoshiro(99)
        Y2 = randn(rng, 25, 18, 1)
        r1 = vuc_decomposition(Y2; conception_names = [:biomass])
        @test r1.first_order.C == 0.0
        @test r1.total_effect.C == 0.0
        @test r1.shapley.C == 0.0
        @test isapprox(r1.shapley.V + r1.shapley.U, 1.0; atol = 1.0e-14)
        M = Y2[:, :, 1]
        u_means = vec(mean(M; dims = 1))
        var_tot = mean((M .- mean(M)) .^ 2)
        var_u_ltv = mean((u_means .- mean(u_means)) .^ 2)
        exp_var_v_ltv = mean(mean((M .- reshape(u_means, 1, :)) .^ 2; dims = 1))
        @test isapprox(r1.total_variance, var_tot; rtol = 1.0e-13)
        @test isapprox(r1.first_order.U, var_u_ltv / var_tot; atol = 1.0e-13)
        @test isapprox(r1.total_effect.V, exp_var_v_ltv / var_tot; atol = 1.0e-13)

        # Constant tensors (including fractional & large offset)
        for val in (0.0, 1.0 / 3.0, 1.0e8)
            rcst = vuc_decomposition(fill(val, 4, 5, 3))
            @test rcst.total_variance == 0.0
            @test rcst.shapley == (V = 0.0, U = 0.0, C = 0.0)
            @test rcst.first_order == (V = 0.0, U = 0.0, C = 0.0)
            @test rcst.total_effect == (V = 0.0, U = 0.0, C = 0.0)
            @test rcst.interaction_variance == (VU = 0.0, VC = 0.0, UC = 0.0, VUC = 0.0)
            @test rcst.dominant_axis in (:V, :U, :C)
        end
    end

    # --------------------------------------------------------------------------
    # 3. Weighted conceptions, callable overloads, Tables.jl, and validation
    # --------------------------------------------------------------------------
    @testset "Weighted conceptions, callable inputs, Tables.jl, and validation" begin
        rng = Xoshiro(123)
        Y = randn(rng, 10, 8, 3)
        cnames = [:shannon, :hill, :pd]

        # Equivalent weight specifications (vector, unnormalised, NamedTuple, Dict, Pair vector)
        r_vec = vuc_decomposition(
            Y; conception_weights = [0.5, 0.3, 0.2], conception_names = cnames
        )
        r_unnorm = vuc_decomposition(
            Y; conception_weights = [5.0, 3.0, 2.0], conception_names = cnames
        )
        r_nt = vuc_decomposition(
            Y; conception_weights = (; shannon = 0.5, hill = 0.3, pd = 0.2),
            conception_names = cnames
        )
        r_dict = vuc_decomposition(
            Y; conception_weights = Dict(:pd => 2, :shannon => 5, :hill => 3),
            conception_names = cnames
        )
        r_pairs = vuc_decomposition(
            Y; conception_weights = [:hill => 0.3, :pd => 0.2, :shannon => 0.5],
            conception_names = cnames
        )
        for ro in (r_unnorm, r_nt, r_dict, r_pairs)
            @test isapprox(ro.total_variance, r_vec.total_variance; rtol = 1.0e-14)
            @test isapprox(ro.shapley.V, r_vec.shapley.V; atol = 1.0e-14)
            @test isapprox(ro.shapley.U, r_vec.shapley.U; atol = 1.0e-14)
            @test isapprox(ro.shapley.C, r_vec.shapley.C; atol = 1.0e-14)
        end

        # Zero weight on a conception collapses its influence completely
        r_z = vuc_decomposition(
            Y; conception_weights = [1.0, 0.0, 0.0], conception_names = cnames
        )
        @test r_z.first_order.C == 0.0 && r_z.total_effect.C == 0.0 && r_z.shapley.C == 0.0

        # Callable overloads: Matrix draws, NamedTuple draws, NamedTuple/Pair/Symbol conceptions
        V_mat = randn(rng, 6, 2)
        U_nt = (; r = rand(rng, 5), K = rand(rng, 5))
        concs_nt = (; linear = x -> x, square = x -> x^2)
        rcall = vuc_decomposition(
            (v_row, u_row, fn) -> fn(v_row[1] + 0.5 * v_row[2] + u_row.r * u_row.K),
            V_mat, U_nt, concs_nt
        )
        @test rcall.conception_names == [:linear, :square]
        @test rcall.n_v == 6 && rcall.n_u == 5 && rcall.n_c == 2
        @test isapprox(rcall.shapley.V + rcall.shapley.U + rcall.shapley.C, 1.0; atol = 1.0e-14)

        rcall_sym = vuc_decomposition(
            (v, u, c) -> c === :alpha ? v + u : 2.0 * v - u,
            [1.0, 2.0, 3.0], (0.5, 1.5), [:alpha, :beta]
        )
        @test rcall_sym.conception_names == [:alpha, :beta]

        rcall_pair = vuc_decomposition(
            (v, u, mult) -> mult * (v + u),
            [1.0, 2.0], [3.0, 4.0], [:low => 1.0, :high => 3.0]
        )
        @test rcall_pair.conception_names == [:low, :high]

        # Tables.jl interface, vuc_table, and Base.show
        @test Tables.istable(ThreeAxisDecompositionResult)
        @test Tables.rowaccess(ThreeAxisDecompositionResult)
        @test Tables.columnaccess(ThreeAxisDecompositionResult)
        tbl = vuc_table(r_vec)
        @test Tables.istable(tbl)
        @test length(tbl) == 3
        @test [row.axis for row in tbl] == [:V, :U, :C]
        @test [row.role for row in tbl] == [:aleatory, :epistemic, :normative]
        @test sum(row.is_dominant for row in tbl) == 1
        @test isapprox(sum(row.shapley for row in tbl), 1.0; atol = 1.0e-14)
        cols = Tables.columns(r_vec)
        @test cols.axis == [:V, :U, :C]
        @test isapprox(cols.shapley[2], r_vec.data_reducible_share; atol = 1.0e-15)
        @test occursin("ThreeAxisDecompositionResult", sprint(show, r_vec))

        # Validation errors
        @test_throws SensitivityValidationError vuc_decomposition(zeros(0, 2, 2))
        @test_throws SensitivityValidationError vuc_decomposition(fill(NaN, 2, 2, 2))
        @test_throws SensitivityValidationError vuc_decomposition(
            Y; conception_weights = [-0.1, 0.5, 0.6]
        )
        @test_throws SensitivityValidationError vuc_decomposition(
            Y; conception_weights = [0.0, 0.0, 0.0]
        )
        @test_throws SensitivityValidationError vuc_decomposition(
            Y; conception_weights = [0.5, 0.5]
        )
        @test_throws SensitivityValidationError vuc_decomposition(
            Y; conception_names = [:a, :a, :b]
        )
        @test_throws SensitivityValidationError vuc_decomposition(
            Y; conception_weights = (; shannon = 0.5, bogus = 0.5),
            conception_names = cnames
        )
    end

    # --------------------------------------------------------------------------
    # 4. DecisionAnalysis extension: decision_flip_attribution across 4 regimes
    # --------------------------------------------------------------------------
    @testset "DecisionAnalysis: decision_flip_attribution (all 4 contestation regimes)" begin
        actions = [:protect, :harvest]
        states = [:dry, :wet]

        # Regime 1: :consensus_now (protect dominates in every state and conception)
        q1_cons = DecisionAnalysis.PayoffTable(actions, states, [10 12; 4 5])
        q2_cons = DecisionAnalysis.PayoffTable(actions, states, [8 9; 2 3])
        cs_cons = DecisionAnalysis.ConceptionSet((; yield = q1_cons, diversity = q2_cons))
        aud_cons = DecisionAnalysis.conception_audit(cs_cons, [1 // 2, 1 // 2])
        dfa_cons = decision_flip_attribution(cs_cons, [1 // 2, 1 // 2])
        @test dfa_cons isa DecisionFlipAttribution
        @test dfa_cons.contestation_regime === :consensus_now
        @test dfa_cons.contestation_regime === aud_cons.contestation_regime
        @test dfa_cons.post_info_consensus_prob == Float64(aud_cons.post_info_consensus_prob)
        @test dfa_cons.post_info_consensus_prob == 1.0
        @test dfa_cons.total_disagreement == 0.0
        @test dfa_cons.epistemic_flip_share == 0.0
        @test dfa_cons.normative_flip_share == 0.0
        @test dfa_cons.conception_names == [:yield, :diversity]
        @test Dict(dfa_cons.action_frequencies)[:protect] == 1.0
        @test Dict(dfa_cons.action_frequencies)[:harvest] == 0.0

        # Regime 2: :empirically_resolvable (both conceptions agree per state, flip across states)
        # In :dry both prefer :protect; in :wet both prefer :harvest
        q1_emp = DecisionAnalysis.PayoffTable(actions, states, [10 2; 4 9])
        q2_emp = DecisionAnalysis.PayoffTable(actions, states, [8 1; 3 7])
        cs_emp = DecisionAnalysis.ConceptionSet((; yield = q1_emp, diversity = q2_emp))
        bel_emp = DecisionAnalysis.FiniteBelief(states, [2 // 5, 3 // 5])
        aud_emp = DecisionAnalysis.conception_audit(cs_emp, bel_emp)
        dfa_emp = decision_flip_attribution(cs_emp, bel_emp)
        @test dfa_emp.contestation_regime === :empirically_resolvable
        @test dfa_emp.contestation_regime === aud_emp.contestation_regime
        @test isapprox(
            dfa_emp.post_info_consensus_prob, Float64(aud_emp.post_info_consensus_prob);
            atol = 1.0e-15
        )
        @test dfa_emp.post_info_consensus_prob == 1.0
        # Gini-Simpson: 1 - (0.4^2 + 0.6^2) = 0.48
        @test isapprox(dfa_emp.total_disagreement, 0.48; atol = 1.0e-14)
        @test isapprox(dfa_emp.epistemic_flip_share, 1.0; atol = 1.0e-14)
        @test isapprox(dfa_emp.normative_flip_share, 0.0; atol = 1.0e-14)

        # Regime 3: :normatively_locked (each conception has constant optimal action across states)
        # :yield always prefers :harvest; :diversity always prefers :protect
        q1_norm = DecisionAnalysis.PayoffTable(actions, states, [2 3; 9 8])
        q2_norm = DecisionAnalysis.PayoffTable(actions, states, [9 10; 2 1])
        cs_norm = DecisionAnalysis.ConceptionSet((; yield = q1_norm, diversity = q2_norm))
        aud_norm = DecisionAnalysis.conception_audit(cs_norm, [0.3, 0.7])
        dfa_norm = decision_flip_attribution(
            cs_norm, [0.3, 0.7]; conception_weights = (; yield = 0.25, diversity = 0.75)
        )
        @test dfa_norm.contestation_regime === :normatively_locked
        @test dfa_norm.contestation_regime === aud_norm.contestation_regime
        @test dfa_norm.post_info_consensus_prob == 0.0
        # Gini-Simpson: 1 - (0.75^2 + 0.25^2) = 0.375
        @test isapprox(dfa_norm.total_disagreement, 0.375; atol = 1.0e-14)
        @test isapprox(dfa_norm.epistemic_flip_share, 0.0; atol = 1.0e-14)
        @test isapprox(dfa_norm.normative_flip_share, 1.0; atol = 1.0e-14)

        # Regime 4a: :coupled_epistemic_normative (asymmetric: consensus in :dry, conflict in :wet)
        # yield: :protect in :dry, :harvest in :wet
        # diversity: :protect in both :dry and :wet
        q1_coup = DecisionAnalysis.PayoffTable(actions, states, [10 2; 4 9])
        q2_coup = DecisionAnalysis.PayoffTable(actions, states, [9 8; 2 3])
        cs_coup = DecisionAnalysis.ConceptionSet((; yield = q1_coup, diversity = q2_coup))
        aud_coup = DecisionAnalysis.conception_audit(cs_coup, [1 // 2, 1 // 2])
        dfa_coup = decision_flip_attribution(cs_coup, [1 // 2, 1 // 2])
        @test dfa_coup.contestation_regime === :coupled_epistemic_normative
        @test dfa_coup.contestation_regime === aud_coup.contestation_regime
        @test isapprox(dfa_coup.post_info_consensus_prob, 0.5; atol = 1.0e-14)
        # Exact analytical values for uniform p=[0.5, 0.5], w=[0.5, 0.5]:
        # p_bar = [3/4, 1/4], V_tot = 3/8, V_theta = 1/8, V_c = 1/8, V_tc = 1/8 -> 0.5 / 0.5
        @test isapprox(dfa_coup.total_disagreement, 3.0 / 8.0; atol = 1.0e-14)
        @test isapprox(dfa_coup.epistemic_flip_share, 0.5; atol = 1.0e-14)
        @test isapprox(dfa_coup.normative_flip_share, 0.5; atol = 1.0e-14)

        # Asymmetric weights break symmetry cleanly to exact closed form:
        # p = [0.2, 0.8], w = [0.7, 0.3]:
        # Z_harvest = [0 0; 1 0], so p_harvest = 0.8 * 0.7 = 0.56, p_protect = 0.44
        # V_tot = 2 * 0.56 * 0.44 = 0.4928
        # m_theta_h = [0.0, 0.7] -> V_theta = 2 * (0.2*(0 - 0.56)^2 + 0.8*(0.7 - 0.56)^2) = 0.1568
        # m_c_h = [0.8, 0.0] -> V_c = 2 * (0.7*(0.8 - 0.56)^2 + 0.3*(0 - 0.56)^2) = 0.2688
        # V_tc = 0.4928 - 0.1568 - 0.2688 = 0.0672
        # phi_theta = (0.1568 + 0.0336) / 0.4928 = 0.1904 / 0.4928
        # phi_c     = (0.2688 + 0.0336) / 0.4928 = 0.3024 / 0.4928
        dfa_asym = decision_flip_attribution(
            cs_coup, [0.2, 0.8]; conception_weights = [0.7, 0.3]
        )
        @test isapprox(dfa_asym.total_disagreement, 0.4928; atol = 1.0e-14)
        @test isapprox(dfa_asym.epistemic_flip_share, 0.1904 / 0.4928; atol = 1.0e-14)
        @test isapprox(dfa_asym.normative_flip_share, 0.3024 / 0.4928; atol = 1.0e-14)
        @test isapprox(
            dfa_asym.epistemic_flip_share + dfa_asym.normative_flip_share, 1.0;
            atol = 1.0e-14
        )
        @test isapprox(dfa_asym.post_info_consensus_prob, 0.2; atol = 1.0e-14)

        # Regime 4b: Pure XOR interaction (both main effects = 0, Shapley splits 50/50!)
        # yield: :protect in :dry, :harvest in :wet
        # diversity: :harvest in :dry, :protect in :wet
        q1_xor = DecisionAnalysis.PayoffTable(actions, states, [10 1; 2 9])
        q2_xor = DecisionAnalysis.PayoffTable(actions, states, [1 10; 9 2])
        cs_xor = DecisionAnalysis.ConceptionSet((; yield = q1_xor, diversity = q2_xor))
        dfa_xor = decision_flip_attribution(cs_xor, [0.5, 0.5])
        @test dfa_xor.contestation_regime === :coupled_epistemic_normative
        @test dfa_xor.post_info_consensus_prob == 0.0
        @test isapprox(dfa_xor.total_disagreement, 0.5; atol = 1.0e-14)
        @test isapprox(dfa_xor.epistemic_flip_share, 0.5; atol = 1.0e-14)
        @test isapprox(dfa_xor.normative_flip_share, 0.5; atol = 1.0e-14)

        # PointBelief and SampleBelief support + ties & atol handling
        pb = DecisionAnalysis.PointBelief(:wet)
        dfa_pt = decision_flip_attribution(cs_coup, pb)
        @test isapprox(dfa_pt.total_disagreement, 0.5; atol = 1.0e-14)
        @test isapprox(dfa_pt.epistemic_flip_share, 0.0; atol = 1.0e-14)
        @test isapprox(dfa_pt.normative_flip_share, 1.0; atol = 1.0e-14)

        sb = DecisionAnalysis.SampleBelief((; rain = [0.1, 0.2, 0.8, 0.9]))
        q_sb1 = DecisionAnalysis.PayoffTable(
            actions, DecisionAnalysis.state_labels(sb), [10.0 9.0 2.0 1.0; 2.0 3.0 8.0 9.0]
        )
        q_sb2 = DecisionAnalysis.PayoffTable(
            actions, DecisionAnalysis.state_labels(sb), [9.0 8.0 7.0 6.0; 1.0 2.0 3.0 4.0]
        )
        cs_sb = DecisionAnalysis.ConceptionSet((; yield = q_sb1, diversity = q_sb2))
        dfa_sb = decision_flip_attribution(cs_sb, sb)
        @test isapprox(
            dfa_sb.epistemic_flip_share + dfa_sb.normative_flip_share, 1.0;
            atol = 1.0e-14
        )
        @test isapprox(
            dfa_sb.total_disagreement,
            1.0 - sum(x -> last(x)^2, dfa_sb.action_frequencies);
            atol = 1.0e-14
        )

        # Ties with atol: conception 2 nearly ties :protect and :harvest in :wet ->
        # within atol=0.5, state consensus holds everywhere!
        q_t1 = DecisionAnalysis.PayoffTable(actions, states, [10.0 2.0; 4.0 9.0])
        q_t2 = DecisionAnalysis.PayoffTable(actions, states, [8.0 5.2; 3.0 5.0])
        cs_tie = DecisionAnalysis.ConceptionSet((; a = q_t1, b = q_t2))
        dfa_tie = decision_flip_attribution(cs_tie, [0.5, 0.5]; atol = 0.5)
        @test dfa_tie.post_info_consensus_prob == 1.0
        @test isapprox(dfa_tie.normative_flip_share, 0.0; atol = 1.0e-14)
        @test isapprox(dfa_tie.epistemic_flip_share, 1.0; atol = 1.0e-14)

        # Tables.jl interface and Base.show on DecisionFlipAttribution
        @test Tables.istable(DecisionFlipAttribution)
        @test length(dfa_coup) == 2
        @test length(Tables.rows(dfa_coup)) == 2
        fcols = Tables.columns(dfa_coup)
        @test fcols.axis == [:epistemic, :normative]
        @test isapprox(sum(fcols.flip_share), 1.0; atol = 1.0e-14)
        @test occursin("DecisionFlipAttribution", sprint(show, dfa_coup))

        # Validation error on invalid conception_weights
        @test_throws SensitivityValidationError decision_flip_attribution(
            cs_coup, [0.5, 0.5]; conception_weights = [-1.0, 2.0]
        )

        # Verify zero Core.Box in EcologicalSensitivityDecisionAnalysisExt as well
        ext = Base.get_extension(
            EcologicalSensitivity, :EcologicalSensitivityDecisionAnalysisExt
        )
        @test ext !== nothing
        ext_boxed = String[]
        for name in names(ext; all = true)
            isdefined(ext, name) || continue
            fn = getfield(ext, name)
            fn isa Function || continue
            for method in methods(fn)
                method.module === ext || continue
                code = try
                    Base.uncompressed_ir(method)
                catch
                    continue
                end
                for stmt in code.code
                    stmt isa Expr && stmt.head === :(=) || continue
                    tgt = stmt.args[1]
                    tgt isa Core.SlotNumber || continue
                    occursin("Core.Box", string(stmt.args[2])) || continue
                    push!(ext_boxed, string(method.name, ": ", code.slotnames[tgt.id]))
                end
            end
        end
        @test isempty(unique(ext_boxed))
    end
end
