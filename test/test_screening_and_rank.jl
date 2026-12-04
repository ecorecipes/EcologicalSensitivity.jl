@testset "Morris screening, PRCC, Borgonovo delta, and rank correlations" begin
    # 1. Rank correlations (spearman_cor & kendall_tau)
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    @test spearman_cor(x, x) == 1.0
    @test spearman_cor(x, reverse(x)) == -1.0
    @test kendall_tau(x, x) == 1.0
    @test kendall_tau(x, reverse(x)) == -1.0
    @test spearman_cor([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0
    @test kendall_tau([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0
    # Tied values: 5 concordant, 0 discordant, 1 x-tie => 5 / sqrt(5 * 6)
    @test isapprox(kendall_tau([1.0, 2.0, 2.0, 4.0], [1.0, 3.0, 2.0, 4.0]), 5.0 / sqrt(30.0); atol = 1.0e-12)

    # 2. Morris trajectories & Campolongo max-spread selection
    bounds_lin = (; a = (0.0, 1.0), b = (0.0, 1.0), c = (0.0, 1.0), d = (0.0, 1.0))
    des = morris_trajectories(
        bounds_lin; n_trajectories = 16, n_levels = 4, n_candidates = 80, rng = Xoshiro(7)
    )
    @test des isa MorrisDesign
    @test size(des.X) == (16 * 5, 4)
    @test size(des.U) == (16 * 5, 4)
    @test des.delta == 4.0 / 6.0
    @test occursin("MorrisDesign", sprint(show, des))
    @test parameter_draws(des).a == des.X[:, 1]

    # Linear model: exact constant elementary effects -> sigma == 0, mu == weights
    f_lin(v) = 5.0 * v[1] - 2.5 * v[2] + 0.5 * v[3] + 0.0 * v[4]
    mr_lin = morris_screening(
        f_lin, bounds_lin; n_trajectories = 20, n_levels = 4, n_boot = 50, rng = Xoshiro(7)
    )
    @test mr_lin isa MorrisResult
    @test isapprox(mr_lin.mu, [5.0, -2.5, 0.5, 0.0]; atol = 1.0e-12)
    @test isapprox(mr_lin.mu_star, [5.0, 2.5, 0.5, 0.0]; atol = 1.0e-12)
    @test maximum(mr_lin.sigma) < 1.0e-12
    @test isnan(mr_lin.sigma_over_mu_star[4])
    @test mr_lin.mu_star_ci !== nothing
    @test occursin("MorrisResult", sprint(show, mr_lin))

    # Nonlinear/interactive Ishigami: x1 and x3 have large sigma/mu_star; x2 has large mu_star
    mr_ish = morris_screening(
        ishigami, (; x1 = (-pi, pi), x2 = (-pi, pi), x3 = (-pi, pi));
        n_trajectories = 30, n_levels = 6, n_boot = 50, rng = Xoshiro(21)
    )
    @test mr_ish.mu_star[1] > 1.0
    @test mr_ish.mu_star[2] > 1.0
    @test mr_ish.sigma[1] > 1.0
    @test mr_ish.sigma[3] > 1.0
    # Tables.jl on MorrisResult
    @test Tables.istable(MorrisResult)
    @test length(Tables.rows(mr_ish)) == 3
    @test Tables.columns(mr_ish).mu_star == mr_ish.mu_star

    # 3. PRCC on monotonic nonlinear model with positive/negative/null effects
    rng = Xoshiro(42)
    n = 600
    X = randn(rng, n, 4)
    # Induce correlation between X[:, 1] and X[:, 2]
    X[:, 2] .= 0.7 .* X[:, 1] .+ sqrt(1.0 - 0.7^2) .* X[:, 2]
    y = exp.(0.8 .* X[:, 1] .- 0.5 .* X[:, 2] .+ 0.2 .* X[:, 3]) .+ 0.1 .* randn(rng, n)
    pr = prcc(X, y; names = [:a, :b, :c, :null_p], n_boot = 80, rng = Xoshiro(42))
    @test pr isa PRCCResult
    @test length(pr) == 4
    @test pr.df == n - 4 - 1
    @test pr.prcc[1] > 0.7
    @test pr.prcc[2] < -0.4   # negative direct effect despite positive correlation with a!
    @test pr.prcc[3] > 0.2
    @test abs(pr.prcc[4]) < 0.15
    @test pr.p_value[1] < 1.0e-20
    @test pr.p_value[2] < 1.0e-10
    @test pr.ci !== nothing
    for j in 1:4
        @test pr.ci[j][1] <= pr.ci[j][2]
    end
    @test occursin("PRCCResult", sprint(show, pr))
    @test Tables.istable(PRCCResult)
    @test length(Tables.rows(pr)) == 4

    # Collinear / constant column fallback does not crash
    X_col = hcat(X[:, 1:2], 2.0 .* X[:, 1], ones(n))
    pr_col = prcc(X_col, y)
    @test all(isfinite, pr_col.prcc)
    @test pr_col.prcc[4] == 0.0

    # 4. Borgonovo delta moment-independent sensitivity
    rng2 = Xoshiro(99)
    n2 = 1200
    Xb = rand(rng2, n2, 3) .* (2 * pi) .- pi
    yb = Float64[ishigami(@view Xb[i, :]) for i in 1:n2]
    bd = borgonovo_delta(
        Xb, yb; n_bins = 10, names = [:x1, :x2, :x3], n_boot = 40,
        bias_correct = true, rng = Xoshiro(99)
    )
    @test bd isa BorgonovoResult
    @test length(bd) == 3
    @test all(d -> 0.0 <= d <= 1.0, bd.delta)
    @test all(d -> 0.0 <= d <= 1.0, bd.delta_raw)
    # x2 and x1 strongly shift density of Ishigami output; x3 also shifts tails via interaction
    @test bd.delta_raw[2] > 0.2
    @test bd.delta_raw[1] > 0.15
    @test bd.ci !== nothing
    @test occursin("BorgonovoResult", sprint(show, bd))
    @test Tables.istable(BorgonovoResult)
    @test length(Tables.rows(bd)) == 3

    # Adaptive n_bins = nothing works cleanly
    bd_adapt = borgonovo_delta(Xb, yb; n_bins = nothing)
    @test bd_adapt.n_bins >= 2
    @test all(d -> 0.0 <= d <= 1.0, bd_adapt.delta)

    # Validation checks
    @test_throws SensitivityValidationError morris_trajectories([(0.0, 1.0)]; n_levels = 3)
    @test_throws SensitivityValidationError prcc(randn(5, 4), randn(5))
    @test_throws SensitivityValidationError borgonovo_delta(randn(5, 2), randn(5))
end
