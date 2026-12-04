# Live cross-language parity validation for EcologicalSensitivity.jl against:
#   - Python: SALib (sobol, morris, delta) and scipy.stats (qmc.Sobol, spearmanr, kendalltau)
#   - CRAN R: sensitivity (soboljansen, morris, pcc(..., rank=TRUE), shapleyPermEx)
#             and sensobol (sobol_indices)
#
# Run from an environment with EcologicalSensitivity loaded, e.g.:
#   julia +1.13 validation/parity_salib_r.jl

using EcologicalSensitivity
using LinearAlgebra
using Random
using Statistics
using Test

const DEFAULT_RLIB = "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/rlib"
const DEFAULT_PYTHON = "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/pyvenv/bin/python"

const R_LIBS_USER = get(ENV, "R_LIBS_USER", DEFAULT_RLIB)
const PYTHON_BIN = get(ENV, "PARITY_PYTHON", DEFAULT_PYTHON)

function run_r(script::String)::String
    cmd = addenv(`Rscript -e $script`, "R_LIBS_USER" => R_LIBS_USER)
    return read(cmd, String)
end

function run_py(script::String)::String
    return read(`$PYTHON_BIN -c $script`, String)
end

function parse_kv(output::String)::Dict{String, String}
    d = Dict{String, String}()
    for line in eachline(IOBuffer(output))
        startswith(line, "KV:") || continue
        parts = split(line[4:end], "="; limit = 2)
        length(parts) == 2 && (d[strip(parts[1])] = strip(parts[2]))
    end
    return d
end

parse_f(d, k) = parse(Float64, d[k])
parse_fvec(d, k) = Float64[parse(Float64, s) for s in split(d[k], ",") if !isempty(strip(s))]

function write_csv_mat(path::String, M::AbstractMatrix{<:Real})
    open(path, "w") do io
        n, d = size(M)
        for i in 1:n
            for j in 1:d
                j > 1 && print(io, ',')
                print(io, repr(Float64(M[i, j])))
            end
            println(io)
        end
    end
    return nothing
end

function write_csv_vec(path::String, v::AbstractVector{<:Real})
    open(path, "w") do io
        for x in v
            println(io, repr(Float64(x)))
        end
    end
    return nothing
end

max_errs = Pair{String, Float64}[]
record_err!(name::String, val::Float64) = push!(max_errs, name => val)

println("=== Running Live CRAN R & Python Parity Suite for EcologicalSensitivity.jl ===")

mktempdir() do tmpdir
    # --------------------------------------------------------------------------
    # Prepare shared deterministic datasets on disk for exact identical-matrix parity
    # --------------------------------------------------------------------------
    # 1. Saltelli Ishigami dataset (N = 512, d = 3, second_order = true)
    N_sob = 512
    bounds_ish = (; x1 = (-pi, pi), x2 = (-pi, pi), x3 = (-pi, pi))
    des_sob = saltelli_matrices(bounds_ish, N_sob; qmc = true, second_order = true, skip = 1)
    yA = Float64[ishigami(@view des_sob.A[i, :]) for i in 1:N_sob]
    yB = Float64[ishigami(@view des_sob.B[i, :]) for i in 1:N_sob]
    yAB = hcat([Float64[ishigami(@view des_sob.AB[j][i, :]) for i in 1:N_sob] for j in 1:3]...)
    yBA = hcat([Float64[ishigami(@view des_sob.BA[j][i, :]) for i in 1:N_sob] for j in 1:3]...)

    # SALib ordering when calc_second_order=True: for each sample i in 1:N, block of (2D + 2):
    # [A_i, AB_{1,i}, ..., AB_{D,i}, BA_{1,i}, ..., BA_{D,i}, B_i]
    y_salib = Float64[]
    for i in 1:N_sob
        push!(y_salib, yA[i])
        for j in 1:3
            push!(y_salib, yAB[i, j])
        end
        for j in 1:3
            push!(y_salib, yBA[i, j])
        end
        push!(y_salib, yB[i])
    end

    # sensobol / sensitivity::soboljansen ordering: [yA; yB; yAB[:,1]; yAB[:,2]; yAB[:,3]]
    y_r_sob = vcat(yA, yB, yAB[:, 1], yAB[:, 2], yAB[:, 3])

    write_csv_vec(joinpath(tmpdir, "y_salib.csv"), y_salib)
    write_csv_vec(joinpath(tmpdir, "y_r_sob.csv"), y_r_sob)
    write_csv_mat(joinpath(tmpdir, "X_A.csv"), des_sob.A)
    write_csv_mat(joinpath(tmpdir, "X_B.csv"), des_sob.B)

    # 2. Morris trajectory dataset (r = 25, p = 6, d = 3, Ishigami on [-pi, pi]^3)
    des_mor = morris_trajectories(
        bounds_ish; n_trajectories = 25, n_levels = 6, n_candidates = 100, rng = Xoshiro(17)
    )
    y_mor = Float64[ishigami(@view des_mor.X[i, :]) for i in 1:size(des_mor.X, 1)]
    write_csv_mat(joinpath(tmpdir, "X_mor_phys.csv"), des_mor.X)
    write_csv_mat(joinpath(tmpdir, "X_mor_unit.csv"), des_mor.U)
    write_csv_vec(joinpath(tmpdir, "y_mor.csv"), y_mor)

    # 3. PRCC & Borgonovo correlated dataset (n = 500, d = 5)
    rng = Xoshiro(2026)
    n_pcc = 500
    d_pcc = 5
    X_raw = randn(rng, n_pcc, d_pcc)
    # Induce realistic ecological correlations across predictors
    X_raw[:, 2] .= 0.65 .* X_raw[:, 1] .+ sqrt(1.0 - 0.65^2) .* X_raw[:, 2]
    X_raw[:, 4] .= -0.5 .* X_raw[:, 3] .+ sqrt(1.0 - 0.5^2) .* X_raw[:, 4]
    y_pcc = exp.(
        0.7 .* X_raw[:, 1] .- 0.45 .* X_raw[:, 2] .+ 0.35 .* X_raw[:, 3] .+
            0.25 .* X_raw[:, 4] .- 0.05 .* X_raw[:, 5]
    ) .+ 0.15 .* randn(rng, n_pcc)
    write_csv_mat(joinpath(tmpdir, "X_pcc.csv"), X_raw)
    write_csv_vec(joinpath(tmpdir, "y_pcc.csv"), y_pcc)

    # --------------------------------------------------------------------------
    # Run Python (SALib + scipy.stats)
    # --------------------------------------------------------------------------
    py_script = """
    import numpy as np
    from scipy.stats import qmc, spearmanr, kendalltau
    from SALib.analyze import sobol as salib_sobol, morris as salib_morris, delta as salib_delta

    tmpdir = $(repr(tmpdir))
    def kv(k, v):
        arr = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
        print(f"KV:{k}=" + ",".join(f"{x:.17e}" for x in arr))

    # 1. scipy.stats.qmc.Sobol(d=64, scramble=False)
    s64 = qmc.Sobol(d=64, scramble=False)
    pts0 = s64.random(16)
    kv("sobol64_skip0", pts0)
    s64_b = qmc.Sobol(d=64, scramble=False)
    s64_b.fast_forward(15)
    pts15 = s64_b.random(16)
    kv("sobol64_skip15", pts15)

    # 2. SALib.analyze.sobol (Saltelli 2010 + second order)
    y_salib = np.loadtxt(f"{tmpdir}/y_salib.csv")
    problem_ish = {"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[-np.pi, np.pi]] * 3}
    Si = salib_sobol.analyze(problem_ish, y_salib, calc_second_order=True, num_resamples=10, print_to_console=False, seed=1)
    kv("salib_S1", Si["S1"])
    kv("salib_ST", Si["ST"])
    kv("salib_S2_12_13_23", [Si["S2"][0, 1], Si["S2"][0, 2], Si["S2"][1, 2]])

    # 3. SALib.analyze.morris (unit delta on physical X)
    X_mor = np.loadtxt(f"{tmpdir}/X_mor_phys.csv", delimiter=",")
    y_mor = np.loadtxt(f"{tmpdir}/y_mor.csv")
    Mi = salib_morris.analyze(problem_ish, X_mor, y_mor, num_levels=6, num_resamples=10, print_to_console=False, seed=1)
    kv("salib_mor_mu", Mi["mu"])
    kv("salib_mor_mu_star", Mi["mu_star"])
    kv("salib_mor_sigma", Mi["sigma"])

    # 4. SALib.analyze.delta.calc_delta (exact plug-in Silverman KDE, 10 bins, 100 grid pts)
    X_pcc = np.loadtxt(f"{tmpdir}/X_pcc.csv", delimiter=",")
    y_pcc = np.loadtxt(f"{tmpdir}/y_pcc.csv")
    Ygrid = np.linspace(np.min(y_pcc), np.max(y_pcc), 100)
    m_edges = np.linspace(0, len(y_pcc), 11)
    deltas = [salib_delta.calc_delta(y_pcc, Ygrid, X_pcc[:, j], m_edges) for j in range(X_pcc.shape[1])]
    kv("salib_delta_10", deltas)

    # 5. scipy spearmanr & kendalltau (with ties)
    xt = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 5.0, 7.0])
    yt = np.array([1.0, 3.0, 2.0, 4.0, 4.0, 6.0, 5.0])
    kv("scipy_spearman_ties", [spearmanr(xt, yt).statistic])
    kv("scipy_kendall_ties", [kendalltau(xt, yt).statistic])
    """
    py_kv = parse_kv(run_py(py_script))

    # --------------------------------------------------------------------------
    # Run CRAN R (sensitivity + sensobol)
    # --------------------------------------------------------------------------
    r_script_tpl = raw"""
    suppressPackageStartupMessages({
      library(sensitivity)
      library(sensobol)
    })
    tmpdir <- __TMPDIR__
    kv <- function(k, v) {
      cat(sprintf("KV:%s=%s\n", k, paste(sprintf("%.17e", as.numeric(v)), collapse=",")))
    }

    # 1. sensobol::sobol_indices(first="jansen", total="jansen")
    y_r_sob <- scan(file.path(tmpdir, "y_r_sob.csv"), quiet=TRUE)
    sb <- sensobol::sobol_indices(Y=y_r_sob, N=__NSOB__, params=c("x1","x2","x3"),
                                  first="jansen", total="jansen", order="first", boot=FALSE)
    kv("sensobol_S1", sb$results[sensitivity == "Si", original])
    kv("sensobol_ST", sb$results[sensitivity == "Ti", original])

    # 2. sensitivity::soboljansen
    XA <- as.matrix(read.csv(file.path(tmpdir, "X_A.csv"), header=FALSE))
    XB <- as.matrix(read.csv(file.path(tmpdir, "X_B.csv"), header=FALSE))
    colnames(XA) <- colnames(XB) <- c("x1", "x2", "x3")
    sj <- sensitivity::soboljansen(model=NULL, X1=as.data.frame(XA), X2=as.data.frame(XB), nboot=0)
    tell(sj, y_r_sob)
    kv("r_soboljansen_S1", sj$S$original)
    kv("r_soboljansen_ST", sj$T$original)

    # 3. sensitivity::morris (exact physical step via ee.oat)
    X_mor_phys <- as.matrix(read.csv(file.path(tmpdir, "X_mor_phys.csv"), header=FALSE))
    y_mor <- scan(file.path(tmpdir, "y_mor.csv"), quiet=TRUE)
    ee_r <- sensitivity:::ee.oat(X_mor_phys, y_mor)
    kv("r_mor_mu", apply(ee_r, 2, mean))
    kv("r_mor_mu_star", apply(abs(ee_r), 2, mean))
    kv("r_mor_sigma", apply(ee_r, 2, sd))

    # 4. sensitivity::pcc(..., rank=TRUE)
    X_pcc <- as.data.frame(read.csv(file.path(tmpdir, "X_pcc.csv"), header=FALSE))
    y_pcc <- scan(file.path(tmpdir, "y_pcc.csv"), quiet=TRUE)
    pr_r <- sensitivity::pcc(X_pcc, y_pcc, rank=TRUE, nboot=0)
    kv("r_prcc", pr_r$PRCC$original)

    # 5. sensitivity:::tell.shapleyPermEx on correlated 3D linear Gaussian model
    # (construct exact 3! = 6 permutation design in base R without requiring optional gtools)
    set.seed(2026)
    Sigma <- matrix(c(1.0, 0.0, 0.0,
                      0.0, 1.0, 0.85,
                      0.0, 0.85, 1.0), nrow=3, byrow=TRUE)
    beta <- c(1.0, 1.2, 0.8)
    f_lin <- function(X) as.numeric(as.matrix(X) %*% beta)
    Xall_fn <- function(n) {
      L <- t(chol(Sigma))
      t(L %*% matrix(rnorm(3 * n), nrow=3))
    }
    Xset_fn <- function(n, Sj, Sjc, xjc) {
      k <- length(Sj)
      if (is.null(Sjc)) {
        Sig <- Sigma[Sj, Sj, drop=FALSE]
        L <- t(chol(Sig))
        return(t(L %*% matrix(rnorm(k * n), nrow=k)))
      } else {
        S_ss <- Sigma[Sj, Sj, drop=FALSE]
        S_cc <- Sigma[Sjc, Sjc, drop=FALSE]
        S_sc <- Sigma[Sj, Sjc, drop=FALSE]
        gain <- S_sc %*% solve(S_cc)
        mu_c <- as.numeric(gain %*% xjc)
        Sig_c <- S_ss - gain %*% t(S_sc)
        Sig_c <- 0.5 * (Sig_c + t(Sig_c))
        L <- t(chol(Sig_c))
        Z <- t(L %*% matrix(rnorm(k * n), nrow=k))
        return(sweep(Z, 2, mu_c, "+"))
      }
    }
    d_sh <- 3; Nv <- 1000; No <- 40; Ni <- 15
    perms <- matrix(c(1,2,3, 1,3,2, 2,1,3, 2,3,1, 3,1,2, 3,2,1), ncol=3, byrow=TRUE)
    m_p <- nrow(perms)
    X_sh <- matrix(NA, ncol=d_sh, nrow=Nv + m_p * (d_sh - 1) * No * Ni)
    X_sh[1:Nv, ] <- Xall_fn(Nv)
    for (p in 1:m_p) {
      pi <- perms[p, ]
      pi_s <- sort(pi, index.return=TRUE)$ix
      for (j in 1:(d_sh - 1)) {
        Sj <- pi[1:j]; Sjc <- pi[-(1:j)]
        xjcM <- matrix(Xset_fn(No, Sjc, NULL, NULL), nrow=No)
        for (l in 1:No) {
          xjc <- xjcM[l, ]
          xj <- Xset_fn(Ni, Sj, Sjc, xjc)
          xx <- cbind(xj, matrix(xjc, nrow=Ni, ncol=length(xjc), byrow=TRUE))
          idx0 <- Nv + (p - 1) * (d_sh - 1) * No * Ni + (j - 1) * No * Ni + (l - 1) * Ni
          X_sh[(idx0 + 1):(idx0 + Ni), ] <- xx[, pi_s]
        }
      }
    }
    y_sh <- f_lin(X_sh)
    sh_r <- structure(list(d=d_sh, Nv=Nv, No=No, Ni=Ni, X=X_sh, perms=perms,
                           colnames=c("x1","x2","x3")), class="shapleyPermEx")
    tell(sh_r, y_sh)
    write.table(sh_r$y, file.path(tmpdir, "y_shap_r.csv"), row.names=FALSE, col.names=FALSE)
    write.table(sh_r$perms, file.path(tmpdir, "perms_shap_r.csv"), sep=",", row.names=FALSE, col.names=FALSE)
    kv("r_shap_sh", sh_r$Shapley$original)
    kv("r_shap_S1", sh_r$SobolS$original)
    kv("r_shap_ST", sh_r$SobolT$original)
    """
    r_script = replace(r_script_tpl, "__TMPDIR__" => repr(tmpdir), "__NSOB__" => string(N_sob))
    r_kv = parse_kv(run_r(r_script))

    @testset "Live Cross-Language Parity (CRAN R & Python)" begin
        # 1. Joe & Kuo Sobol QMC vs scipy.stats.qmc.Sobol (d = 64)
        jl_pts0 = sobol_sequence(16, 64; skip = 0)
        py_pts0 = permutedims(reshape(parse_fvec(py_kv, "sobol64_skip0"), 64, 16))
        err_sob0 = maximum(abs.(jl_pts0 .- py_pts0))
        record_err!("sobol_sequence(64D, skip=0) vs scipy.qmc.Sobol", err_sob0)
        @test err_sob0 < 1.0e-15

        jl_pts15 = sobol_sequence(16, 64; skip = 15)
        py_pts15 = permutedims(reshape(parse_fvec(py_kv, "sobol64_skip15"), 64, 16))
        err_sob15 = maximum(abs.(jl_pts15 .- py_pts15))
        record_err!("sobol_sequence(64D, skip=15) vs scipy.qmc.Sobol", err_sob15)
        @test err_sob15 < 1.0e-15

        # 2. Sobol Saltelli (S1, ST, S2) vs Python SALib.analyze.sobol
        jl_salt = sobol_indices(yA, yB, yAB; yBA, estimator = :saltelli, n_boot = 0)
        err_salib_s1 = maximum(abs.(jl_salt.first_order .- parse_fvec(py_kv, "salib_S1")))
        err_salib_st = maximum(abs.(jl_salt.total_order .- parse_fvec(py_kv, "salib_ST")))
        jl_s2 = [
            jl_salt.second_order[1, 2], jl_salt.second_order[1, 3],
            jl_salt.second_order[2, 3],
        ]
        err_salib_s2 = maximum(abs.(jl_s2 .- parse_fvec(py_kv, "salib_S2_12_13_23")))
        record_err!("sobol_indices(:saltelli) S1 vs SALib", err_salib_s1)
        record_err!("sobol_indices(:saltelli) ST vs SALib", err_salib_st)
        record_err!("sobol_indices(:saltelli) S2 vs SALib", err_salib_s2)
        @test err_salib_s1 < 1.0e-12
        @test err_salib_st < 1.0e-12
        @test err_salib_s2 < 1.0e-12

        # 3. Sobol Jansen vs CRAN R sensobol
        jl_jan = sobol_indices(yA, yB, yAB; estimator = :jansen, n_boot = 0)
        err_sb_s1 = maximum(abs.(jl_jan.first_order .- parse_fvec(r_kv, "sensobol_S1")))
        err_sb_st = maximum(abs.(jl_jan.total_order .- parse_fvec(r_kv, "sensobol_ST")))
        record_err!("sobol_indices(:jansen) S1 vs R sensobol", err_sb_s1)
        record_err!("sobol_indices(:jansen) ST vs R sensobol", err_sb_st)
        @test err_sb_s1 < 1.0e-12
        @test err_sb_st < 1.0e-12

        # 4. Sobol Jansen vs CRAN R sensitivity::soboljansen
        jl_sj = sobol_indices(yA, yB, yAB; estimator = :soboljansen, n_boot = 0)
        err_rsj_s1 = maximum(abs.(jl_sj.first_order .- parse_fvec(r_kv, "r_soboljansen_S1")))
        err_rsj_st = maximum(abs.(jl_sj.total_order .- parse_fvec(r_kv, "r_soboljansen_ST")))
        record_err!("sobol_indices(:soboljansen) S1 vs R sensitivity::soboljansen", err_rsj_s1)
        record_err!("sobol_indices(:soboljansen) ST vs R sensitivity::soboljansen", err_rsj_st)
        @test err_rsj_s1 < 1.0e-12
        @test err_rsj_st < 1.0e-12

        # 5. Morris elementary effects vs Python SALib & CRAN R sensitivity::morris
        jl_mor_salib = morris_screening(des_mor, y_mor; scale_mode = :unit_delta, n_boot = 0)
        err_mor_py = max(
            maximum(abs.(jl_mor_salib.mu .- parse_fvec(py_kv, "salib_mor_mu"))),
            maximum(abs.(jl_mor_salib.mu_star .- parse_fvec(py_kv, "salib_mor_mu_star"))),
            maximum(abs.(jl_mor_salib.sigma .- parse_fvec(py_kv, "salib_mor_sigma")))
        )
        record_err!("morris_screening(:unit_delta) vs SALib.analyze.morris", err_mor_py)
        @test err_mor_py < 1.0e-12

        jl_mor_r = morris_screening(des_mor.X, y_mor; scale_mode = :exact_step, n_boot = 0)
        err_mor_r = max(
            maximum(abs.(jl_mor_r.mu .- parse_fvec(r_kv, "r_mor_mu"))),
            maximum(abs.(jl_mor_r.mu_star .- parse_fvec(r_kv, "r_mor_mu_star"))),
            maximum(abs.(jl_mor_r.sigma .- parse_fvec(r_kv, "r_mor_sigma")))
        )
        record_err!("morris_screening(:exact_step) vs R sensitivity::morris", err_mor_r)
        @test err_mor_r < 1.0e-12

        # 6. PRCC vs CRAN R sensitivity::pcc(..., rank=TRUE)
        jl_prcc = prcc(X_raw, y_pcc; n_boot = 0)
        err_prcc = maximum(abs.(jl_prcc.prcc .- parse_fvec(r_kv, "r_prcc")))
        record_err!("prcc vs R sensitivity::pcc(rank=TRUE)", err_prcc)
        @test err_prcc < 1.0e-12

        # 7. Spearman & Kendall tau-b (with ties) vs scipy.stats
        xt = [1.0, 2.0, 2.0, 4.0, 5.0, 5.0, 7.0]
        yt = [1.0, 3.0, 2.0, 4.0, 4.0, 6.0, 5.0]
        err_sp = abs(spearman_cor(xt, yt) - parse_f(py_kv, "scipy_spearman_ties"))
        err_kt = abs(kendall_tau(xt, yt) - parse_f(py_kv, "scipy_kendall_ties"))
        record_err!("spearman_cor (ties) vs scipy.stats.spearmanr", err_sp)
        record_err!("kendall_tau (ties) vs scipy.stats.kendalltau", err_kt)
        @test err_sp < 1.0e-14
        @test err_kt < 1.0e-14

        # 8. Borgonovo delta vs Python SALib.analyze.delta.calc_delta
        jl_delta = borgonovo_delta(X_raw, y_pcc; n_bins = 10, n_grid = 100, n_boot = 0)
        err_delta = maximum(abs.(jl_delta.delta_raw .- parse_fvec(py_kv, "salib_delta_10")))
        record_err!("borgonovo_delta vs SALib.analyze.delta.calc_delta", err_delta)
        @test err_delta < 1.0e-12

        # 9. Shapley effects vs CRAN R sensitivity::shapleyPermEx (exact identical evals)
        y_shap_r = parse.(Float64, readlines(joinpath(tmpdir, "y_shap_r.csv")))
        perm_lines = readlines(joinpath(tmpdir, "perms_shap_r.csv"))
        perms_r = Matrix{Int}(undef, length(perm_lines), 3)
        for (row_i, ln) in enumerate(perm_lines)
            vals = parse.(Int, split(strip(ln), ","))
            perms_r[row_i, :] .= vals
        end
        jl_shap_r = EcologicalSensitivity._shapley_from_evals(
            y_shap_r, perms_r, 1000, 40, 15, [:x1, :x2, :x3], :exact_perm, 0.95
        )
        err_sh = maximum(abs.(jl_shap_r.shapley .- parse_fvec(r_kv, "r_shap_sh")))
        err_sh_s1 = maximum(abs.(jl_shap_r.first_order .- parse_fvec(r_kv, "r_shap_S1")))
        err_sh_st = maximum(abs.(jl_shap_r.total_order .- parse_fvec(r_kv, "r_shap_ST")))
        record_err!("shapley_effects Sh vs R sensitivity::shapleyPermEx", err_sh)
        record_err!("shapley_effects S1 vs R sensitivity::shapleyPermEx", err_sh_s1)
        record_err!("shapley_effects ST vs R sensitivity::shapleyPermEx", err_sh_st)
        @test err_sh < 1.0e-13
        @test err_sh_s1 < 1.0e-13
        @test err_sh_st < 1.0e-13

        # 10. Analytical benchmarks (Ishigami, Sobol G at N=4096, and correlated Gaussian Shapley)
        ex_ish = ishigami_exact()
        conv_ish = sobol_indices(ishigami, bounds_ish; N = 4096, estimator = :jansen, n_boot = 0)
        err_conv_ish = max(
            maximum(abs.(conv_ish.first_order .- ex_ish.first_order)),
            maximum(abs.(conv_ish.total_order .- ex_ish.total_order))
        )
        record_err!("Ishigami QMC Sobol convergence (N=4096) vs exact", err_conv_ish)
        @test err_conv_ish < 1.0e-2

        ex_g = sobol_g_exact()
        conv_g = sobol_indices(sobol_g, [(0.0, 1.0) for _ in 1:8]; N = 4096, estimator = :jansen, n_boot = 0)
        err_conv_g = max(
            maximum(abs.(conv_g.first_order .- ex_g.first_order)),
            maximum(abs.(conv_g.total_order .- ex_g.total_order))
        )
        record_err!("Sobol G (8D) QMC Sobol convergence (N=4096) vs exact", err_conv_g)
        @test err_conv_g < 1.0e-2

        # Exact closed-form 3D correlated Gaussian Shapley check
        Sigma_g = [1.0 0.0 0.0; 0.0 1.0 0.85; 0.0 0.85 1.0]
        beta_g = [1.0, 1.2, 0.8]
        sh_exact = linear_gaussian_shapley(beta_g, Sigma_g)
        V_g = beta_g[1]^2 + beta_g[2]^2 + beta_g[3]^2 + 2 * 0.85 * beta_g[2] * beta_g[3]
        v1 = beta_g[1]^2
        v2 = (beta_g[2] + 0.85 * beta_g[3])^2
        v3 = (beta_g[3] + 0.85 * beta_g[2])^2
        # Since x1 is independent of (x2, x3), exact Shapley shares decouple cleanly:
        V23 = V_g - v1
        sh_formula = [
            v1 / V_g,
            0.5 * (v2 + (V23 - v3)) / V_g,
            0.5 * (v3 + (V23 - v2)) / V_g,
        ]
        err_gauss = maximum(abs.(sh_exact.shapley .- sh_formula))
        record_err!("linear_gaussian_shapley (3D corr=0.85) vs closed-form", err_gauss)
        @test err_gauss < 1.0e-14
    end
end

println("\n=== Parity Discrepancy Summary ===")
for (name, err) in max_errs
    println(rpad(name, 62), " max |Δ| = ", err)
end
