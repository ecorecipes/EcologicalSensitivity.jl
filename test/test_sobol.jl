@testset "Sobol QMC, Saltelli matrices, and Sobol indices" begin
    # 1. Pure-Julia Gray-code Sobol sequence up to 64 dimensions
    U8 = sobol_sequence(8, 8; skip = 0)
    @test size(U8) == (8, 8)
    @test all(==(0.0), U8[1, :])
    @test all(==(0.5), U8[2, :])
    @test U8[3, :] == [0.75, 0.25, 0.25, 0.25, 0.75, 0.75, 0.25, 0.75]
    @test U8[5, :] == [0.375, 0.375, 0.625, 0.875, 0.375, 0.125, 0.375, 0.875]

    # Skip consistency: sobol_sequence(n, d; skip=k) == sobol_sequence(n+k, d)[k+1:end, :]
    U_full = sobol_sequence(40, 32; skip = 0)
    U_skip = sobol_sequence(25, 32; skip = 15)
    @test U_skip == U_full[16:40, :]

    # Full 64-dimensional Sobol sequence works and stays well-distributed in [0, 1)
    U64 = sobol_sequence(256, 64; skip = 1)
    @test size(U64) == (256, 64)
    @test all(x -> 0.0 <= x < 1.0, U64)
    @test all(j -> abs(mean(U64[:, j]) - 0.5) < 0.02, 1:64)
    @test size(sobol_sequence(0, 4)) == (0, 4)

    # Validation errors
    @test_throws SensitivityValidationError sobol_sequence(-1, 3)
    @test_throws SensitivityValidationError sobol_sequence(10, 0)
    @test_throws SensitivityValidationError sobol_sequence(10, 65)
    @test_throws SensitivityValidationError sobol_sequence(10, 3; skip = -1)

    # 2. Saltelli matrices up to 32 dimensions with QMC, plus Distributions.jl & NamedTuple
    d32 = saltelli_matrices([(0.0, 1.0) for _ in 1:32], 16; qmc = true)
    @test d32.d == 32
    @test d32.N == 16
    @test length(d32.AB) == 32
    @test d32.BA === nothing
    @test occursin("SaltelliDesign", sprint(show, d32))

    # EcologicalInterfaces.parameter_draws adapter
    draws_nt = parameter_draws(d32)
    @test draws_nt isa NamedTuple
    @test length(draws_nt) == 32
    @test draws_nt.x1 == d32.A[:, 1]

    # Unbounded distributions (Normal, LogNormal) produce strictly finite samples
    d_dist = saltelli_matrices(
        (; r = Normal(0.3, 0.05), K = LogNormal(5.0, 0.2), h = Uniform(0.0, 0.4)),
        64; qmc = true, second_order = true
    )
    @test d_dist.names == [:r, :K, :h]
    @test all(isfinite, d_dist.A)
    @test all(isfinite, d_dist.B)
    @test d_dist.BA !== nothing
    @test length(d_dist.BA) == 3
    @test d_dist.AB[2][:, 2] == d_dist.B[:, 2]
    @test d_dist.AB[2][:, 1] == d_dist.A[:, 1]
    @test d_dist.BA[2][:, 2] == d_dist.A[:, 2]
    @test d_dist.BA[2][:, 1] == d_dist.B[:, 1]

    # 3. Ishigami benchmark convergence (< 1e-2 at N = 4096) for Jansen & Saltelli + 2nd order
    ex_ish = ishigami_exact()
    @test isapprox(ex_ish.first_order[1], 0.31390519114781146; atol = 1.0e-12)
    @test isapprox(ex_ish.first_order[2], 0.4424111447900409; atol = 1.0e-12)
    @test ex_ish.first_order[3] == 0.0
    @test isapprox(ex_ish.total_order[1], 0.5575888552099591; atol = 1.0e-12)
    @test isapprox(ex_ish.total_order[2], 0.4424111447900409; atol = 1.0e-12)
    @test isapprox(ex_ish.total_order[3], 0.2436836640621477; atol = 1.0e-12)
    @test isapprox(ex_ish.second_order[1, 3], 0.2436836640621477; atol = 1.0e-12)

    bounds_ish = (; x1 = (-pi, pi), x2 = (-pi, pi), x3 = (-pi, pi))
    res_j = sobol_indices(
        ishigami, bounds_ish;
        N = 4096, estimator = :jansen, second_order = true, n_boot = 100, rng = Xoshiro(11)
    )
    @test res_j isa SobolResult
    @test length(res_j) == 3
    @test res_j.names == [:x1, :x2, :x3]
    @test maximum(abs.(res_j.first_order .- ex_ish.first_order)) < 0.01
    @test maximum(abs.(res_j.total_order .- ex_ish.total_order)) < 0.01
    @test res_j.second_order !== nothing
    @test abs(res_j.second_order[1, 3] - ex_ish.second_order[1, 3]) < 0.015
    @test abs(res_j.second_order[1, 2]) < 0.015
    @test res_j.first_order_ci !== nothing
    @test res_j.total_order_ci !== nothing
    @test res_j.second_order_ci !== nothing
    for j in 1:3
        @test res_j.first_order_ci[j][1] <= res_j.first_order_ci[j][2]
        @test res_j.total_order_ci[j][1] <= res_j.total_order_ci[j][2]
    end
    @test occursin("SobolResult", sprint(show, res_j))

    res_s = sobol_indices(
        ishigami, bounds_ish;
        N = 4096, estimator = :saltelli, second_order = true, n_boot = 0
    )
    @test maximum(abs.(res_s.first_order .- ex_ish.first_order)) < 0.01
    @test maximum(abs.(res_s.total_order .- ex_ish.total_order)) < 0.01
    @test abs(res_s.second_order[1, 3] - ex_ish.second_order[1, 3]) < 0.015

    res_sj = sobol_indices(
        ishigami, bounds_ish;
        N = 4096, estimator = :soboljansen, second_order = false, n_boot = 0
    )
    @test maximum(abs.(res_sj.first_order .- ex_ish.first_order)) < 0.01
    @test maximum(abs.(res_sj.total_order .- ex_ish.total_order)) < 0.01

    # 4. Sobol G-function (8D) convergence (< 1e-2 at N = 4096)
    ex_g = sobol_g_exact()
    bounds_g = [(0.0, 1.0) for _ in 1:8]
    res_g = sobol_indices(sobol_g, bounds_g; N = 4096, estimator = :jansen, n_boot = 0)
    @test maximum(abs.(res_g.first_order .- ex_g.first_order)) < 0.01
    @test maximum(abs.(res_g.total_order .- ex_g.total_order)) < 0.01

    # 5. Tables.jl interface on SobolResult
    @test Tables.istable(SobolResult)
    @test Tables.rowaccess(SobolResult)
    @test Tables.columnaccess(SobolResult)
    cols = Tables.columns(res_j)
    rows = Tables.rows(res_j)
    @test length(rows) == 3
    @test cols.parameter == [:x1, :x2, :x3]
    @test rows[1].first_order == res_j.first_order[1]
    @test Tables.schema(res_j).names == (
        :parameter, :first_order, :first_order_lower, :first_order_upper,
        :total_order, :total_order_lower, :total_order_upper,
    )

    # 6. Constant output & invalid estimator checks
    res_const = sobol_indices(ones(32), ones(32), ones(32, 3); estimator = :jansen)
    @test all(==(0.0), res_const.first_order)
    @test all(==(0.0), res_const.total_order)
    @test_throws SensitivityValidationError sobol_indices(
        ones(16), ones(16), ones(16, 2); estimator = :bogus
    )

    # 7. Law of Total Variance support for Rao-Blackwellised outputs (`within_variances`)
    @testset "Rao-Blackwellised within_variances (Law of Total Variance)" begin
        # Exact analytical Gaussian model: Y = a1*X1 + a2*X2 + a3*X3 + eps
        # X_i ~ N(0, 1) independent, Var(eps | X) = sigma_eps^2 = 6.25
        a1, a2, a3 = 2.0, 1.5, 0.5
        sig2 = 6.25
        v_mu_ex = a1^2 + a2^2 + a3^2 # 6.5
        v_tot_ex = v_mu_ex + sig2    # 12.75
        s_ex = Float64[a1^2 / v_tot_ex, a2^2 / v_tot_ex, a3^2 / v_tot_ex]
        dists_g = (; x1 = Normal(0.0, 1.0), x2 = Normal(0.0, 1.0), x3 = Normal(0.0, 1.0))
        mu_fn(x) = a1 * x[1] + a2 * x[2] + a3 * x[3]

        des = saltelli_matrices(dists_g, 4096; qmc = true, second_order = true)
        yA = Float64[mu_fn(view(des.A, k, :)) for k in 1:(des.N)]
        yB = Float64[mu_fn(view(des.B, k, :)) for k in 1:(des.N)]
        yAB = hcat([Float64[mu_fn(view(des.AB[j], k, :)) for k in 1:(des.N)] for j in 1:3]...)
        yBA = hcat([Float64[mu_fn(view(des.BA[j], k, :)) for k in 1:(des.N)] for j in 1:3]...)

        for est in (:jansen, :saltelli, :soboljansen)
            r_raw = sobol_indices(yA, yB, yAB; yBA, estimator = est, n_boot = 0)
            r_rb = sobol_indices(
                yA, yB, yAB; yBA, within_variances = sig2, estimator = est, n_boot = 0
            )
            # Exact algebraic Law of Total Variance & S1/ST rescaling
            @test isapprox(r_rb.variance, r_raw.variance + sig2; rtol = 1.0e-13)
            ratio = r_raw.variance / r_rb.variance
            @test isapprox(r_rb.first_order, r_raw.first_order .* ratio; atol = 1.0e-13)
            @test isapprox(r_rb.total_order, r_raw.total_order .* ratio; atol = 1.0e-13)
            @test isapprox(r_rb.second_order, r_raw.second_order .* ratio; atol = 1.0e-13)
            # Analytical Gaussian agreement
            @test isapprox(r_rb.variance, v_tot_ex; rtol = 0.02)
            @test maximum(abs.(r_rb.first_order .- s_ex)) < 0.015
            @test maximum(abs.(r_rb.total_order .- s_ex)) < 0.015
        end

        # Vector (length N, length 2N), tuple (vA, vB), and callable heteroscedastic variance
        # Heteroscedastic: Var(Y | X) = 1.0 + X1^2 -> E[Var(Y | X)] = 2.0, Var(Y) = 8.5
        v_het_ex = v_mu_ex + 2.0
        s_het_ex = Float64[a1^2 / v_het_ex, a2^2 / v_het_ex, a3^2 / v_het_ex]
        r_call = sobol_indices(
            mu_fn, dists_g;
            N = 4096, estimator = :jansen, n_boot = 40,
            within_variances = x -> 1.0 + x[1]^2, rng = Xoshiro(21)
        )
        @test isapprox(r_call.variance, v_het_ex; rtol = 0.02)
        @test maximum(abs.(r_call.first_order .- s_het_ex)) < 0.015
        @test r_call.first_order_ci !== nothing
        @test all(ci -> ci[1] <= ci[2], r_call.first_order_ci)

        vA = Float64[1.0 + des.A[k, 1]^2 for k in 1:(des.N)]
        vB = Float64[1.0 + des.B[k, 1]^2 for k in 1:(des.N)]
        r_tup = sobol_indices(yA, yB, yAB; within_variances = (vA, vB), estimator = :jansen)
        r_2n = sobol_indices(
            yA, yB, yAB; within_variances = vcat(vA, vB), estimator = :jansen
        )
        r_1n = sobol_indices(yA, yB, yAB; within_variances = vA, estimator = :jansen, n_boot = 20)
        @test isapprox(r_tup.variance, r_2n.variance; atol = 1.0e-14)
        @test isapprox(r_tup.first_order, r_2n.first_order; atol = 1.0e-14)
        @test isapprox(r_1n.variance, v_het_ex; rtol = 0.025)
        @test r_1n.first_order_ci !== nothing

        # Pure stochastic noise (constant conditional mean, positive within_variances)
        r_noise = sobol_indices(
            fill(5.0, 32), fill(5.0, 32), fill(5.0, 32, 2); within_variances = 3.0
        )
        @test isapprox(r_noise.variance, 3.0; atol = 1.0e-14)
        @test all(==(0.0), r_noise.first_order)
        @test all(==(0.0), r_noise.total_order)

        # Validation errors for invalid within_variances
        @test_throws SensitivityValidationError sobol_indices(
            yA, yB, yAB; within_variances = -1.0
        )
        @test_throws SensitivityValidationError sobol_indices(
            yA, yB, yAB; within_variances = NaN
        )
        @test_throws SensitivityValidationError sobol_indices(
            yA, yB, yAB; within_variances = fill(1.0, 5)
        )
        v_bad = copy(vA)
        v_bad[1] = -0.1
        @test_throws SensitivityValidationError sobol_indices(
            yA, yB, yAB; within_variances = v_bad
        )
    end
end
