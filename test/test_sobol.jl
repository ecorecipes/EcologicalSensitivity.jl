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
end
