@testset "Shapley effects (analytical, permutation, and sample-based)" begin
    # 1. Analytical 2D correlated Gaussian benchmark (Song, Nelson & Staum 2016)
    # Y = b1*X1 + b2*X2, X ~ N(0, [1 rho; rho 1])
    # Exact: Var(Y) = b1^2 + b2^2 + 2*rho*b1*b2
    # V({1}) = (b1 + rho*b2)^2, V({2}) = (b2 + rho*b1)^2
    # Sh_1 = [V({1}) + (V - V({2}))] / (2V) = (b1^2 + rho*b1*b2 + 0.5*rho^2*(b2^2 - b1^2)) / V
    for rho in (-0.8, 0.0, 0.5, 0.9)
        b = [1.0, 2.0]
        Sigma = [1.0 rho; rho 1.0]
        res = linear_gaussian_shapley(b, Sigma; names = [:x1, :x2])
        V = b[1]^2 + b[2]^2 + 2 * rho * b[1] * b[2]
        v1 = (b[1] + rho * b[2])^2
        v2 = (b[2] + rho * b[1])^2
        sh1_exact = 0.5 * (v1 + (V - v2)) / V
        sh2_exact = 0.5 * (v2 + (V - v1)) / V
        @test isapprox(res.variance, V; atol = 1.0e-13)
        @test isapprox(res.shapley[1], sh1_exact; atol = 1.0e-13)
        @test isapprox(res.shapley[2], sh2_exact; atol = 1.0e-13)
        @test isapprox(sum(res.shapley), 1.0; atol = 1.0e-14)
        @test isapprox(res.first_order[1], v1 / V; atol = 1.0e-13)
        @test isapprox(res.total_order[1], (V - v2) / V; atol = 1.0e-13)
    end

    # 2. Song, Nelson & Staum (2016) 3D correlated Gaussian benchmark (x1=0 weight, correlated with x2!)
    # X ~ N(0, Sigma), beta = [0.0, 1.0, 1.0], corr(X1, X2) = 0.9, X3 independent.
    # Notice beta_1 = 0, yet X1 has positive Shapley effect ONLY via correlation with X2?
    # Wait: for beta = [1.0, 1.0, 1.0] with rho_23 = 0.9, X2 and X3 share variance cleanly!
    beta3 = [1.0, 1.0, 1.0]
    Sigma3 = [
        1.0 0.0 0.0;
        0.0 1.0 0.9;
        0.0 0.9 1.0
    ]
    sh3 = linear_gaussian_shapley(beta3, Sigma3; names = [:indep, :corr_a, :corr_b])
    @test sh3 isa ShapleyResult
    @test isapprox(sum(sh3.shapley), 1.0; atol = 1.0e-14)
    # By symmetry, corr_a and corr_b must have identical Shapley effects
    @test isapprox(sh3.shapley[2], sh3.shapley[3]; atol = 1.0e-14)
    # And indep has exact share 1 / (1 + 1 + 1 + 1.8) = 1 / 4.8
    @test isapprox(sh3.shapley[1], 1.0 / 4.8; atol = 1.0e-13)
    @test isapprox(sh3.shapley[2], 1.9 / 4.8; atol = 1.0e-13)
    @test occursin("ShapleyResult", sprint(show, sh3))

    # 3. Permutation-based shapley_effects (:exact_perm and :random_perm) with correlated MVN
    sampler = gaussian_conditional_sampler(zeros(3), Sigma3)
    f3(x) = beta3[1] * x[1] + beta3[2] * x[2] + beta3[3] * x[3]

    sh_ex = shapley_effects(
        f3, sampler, 3;
        mode = :exact_perm, n_v = 4000, n_outer = 150, n_inner = 20,
        names = [:indep, :corr_a, :corr_b], rng = Xoshiro(123)
    )
    @test sh_ex.mode === :exact_perm
    @test sh_ex.n_perms == 6
    @test isapprox(sum(sh_ex.shapley), 1.0; atol = 1.0e-12)
    @test maximum(abs.(sh_ex.shapley .- sh3.shapley)) < 0.04
    @test sh_ex.ci !== nothing
    @test all(se -> se >= 0.0 && isfinite(se), sh_ex.std_error)

    sh_rand = shapley_effects(
        f3, sampler, 3;
        mode = :random_perm, n_perms = 30, n_v = 2000, n_outer = 40, n_inner = 15,
        rng = Xoshiro(321)
    )
    @test sh_rand.mode === :random_perm
    @test sh_rand.n_perms == 30
    @test isapprox(sum(sh_rand.shapley), 1.0; atol = 1.0e-12)
    @test maximum(abs.(sh_rand.shapley .- sh3.shapley)) < 0.06

    # 4. Sample-based Shapley effects (:gaussian and :knn)
    rng = Xoshiro(55)
    L = cholesky(Symmetric(Sigma3)).L
    X_samp = (L * randn(rng, 3, 2500))'
    X_mat = Matrix(X_samp)
    y_samp = X_mat * beta3

    sh_sg = shapley_effects_from_samples(
        X_mat, y_samp; method = :gaussian, names = [:indep, :corr_a, :corr_b]
    )
    @test sh_sg.mode === :sample_gaussian
    @test isapprox(sum(sh_sg.shapley), 1.0; atol = 1.0e-14)
    @test maximum(abs.(sh_sg.shapley .- sh3.shapley)) < 0.04

    sh_knn = shapley_effects_from_samples(
        X_mat, y_samp; method = :knn, k = 15, max_queries = 300,
        names = [:indep, :corr_a, :corr_b], rng = Xoshiro(55)
    )
    @test sh_knn.mode === :sample_knn
    @test isapprox(sum(sh_knn.shapley), 1.0; atol = 1.0e-12)
    @test maximum(abs.(sh_knn.shapley .- sh3.shapley)) < 0.06

    # Random-permutation k-NN path also satisfies exact efficiency
    sh_knn_perm = shapley_effects_from_samples(
        X_mat, y_samp; method = :knn, k = 15, n_perms = 25, max_queries = 200,
        rng = Xoshiro(55)
    )
    @test isapprox(sum(sh_knn_perm.shapley), 1.0; atol = 1.0e-12)

    # 5. Tables.jl interface on ShapleyResult
    @test Tables.istable(ShapleyResult)
    @test length(Tables.rows(sh3)) == 3
    @test Tables.columns(sh3).shapley == sh3.shapley

    # 6. Validation errors
    @test_throws SensitivityValidationError linear_gaussian_shapley([1.0, 2.0], [1.0 2.0; 2.0 1.0])
    @test_throws SensitivityValidationError shapley_effects(f3, sampler, 1)
    @test_throws SensitivityValidationError shapley_effects_from_samples(X_mat, y_samp; method = :bad)
end
