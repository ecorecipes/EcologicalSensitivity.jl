# Live Python (numpy/scipy) and analytical parity validation for three-axis (V, U, C)
# variance decomposition (`vuc_decomposition`) and decision-flip attribution
# (`decision_flip_attribution`) in EcologicalSensitivity.jl.
#
# Run from an environment with EcologicalSensitivity and DecisionAnalysis loaded, e.g.:
#   julia +1.13 validation/parity_vuc_python.jl

using DecisionAnalysis
using EcologicalSensitivity
using Random
using Test

const DEFAULT_PYTHON = "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/pyvenv/bin/python"
const PYTHON_BIN = get(ENV, "PARITY_PYTHON", DEFAULT_PYTHON)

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

function write_csv_vec(path::String, v::AbstractVector{<:Real})
    open(path, "w") do io
        for x in v
            println(io, repr(Float64(x)))
        end
    end
    return nothing
end

function write_csv_tensor3(path::String, Y::AbstractArray{<:Real, 3})
    open(path, "w") do io
        nv, nu, nc = size(Y)
        for i in 1:nv, j in 1:nu, k in 1:nc
            println(io, repr(Float64(Y[i, j, k])))
        end
    end
    return nothing
end

max_errs = Pair{String, Float64}[]
record_err!(name::String, val::Float64) = push!(max_errs, name => val)

println("=== Running Live Python (numpy/scipy) & Analytical Parity Suite for VUC ===")

mktempdir() do tmpdir
    # 1. Weighted nonlinear 3D tensor with strong main effects + 2-way + 3-way interactions
    rng = Xoshiro(20260405)
    nv, nu, nc = 14, 11, 5
    wv = rand(rng, nv)
    wv ./= sum(wv)
    wu = rand(rng, nu)
    wu ./= sum(wu)
    wc = rand(rng, nc)
    wc ./= sum(wc)

    v_vals = randn(rng, nv)
    u_vals = randn(rng, nu)
    c_vals = collect(range(-1.5, 1.5; length = nc))
    Y = Array{Float64, 3}(undef, nv, nu, nc)
    for k in 1:nc, j in 1:nu, i in 1:nv
        vi, uj, ck = v_vals[i], u_vals[j], c_vals[k]
        Y[i, j, k] = 1.0e6 + 1.7 * sin(vi) - 2.3 * uj + 1.1 * exp(0.4 * ck) +
            0.9 * vi * uj - 0.8 * vi * ck + 1.4 * uj * ck + 0.7 * vi * uj * ck
    end

    write_csv_tensor3(joinpath(tmpdir, "Y.csv"), Y)
    write_csv_vec(joinpath(tmpdir, "wv.csv"), wv)
    write_csv_vec(joinpath(tmpdir, "wu.csv"), wu)
    write_csv_vec(joinpath(tmpdir, "wc.csv"), wc)

    # 2. Decision-flip attribution matrix: 4 actions, 6 states, 4 conceptions, non-uniform weights
    na, ns, kc = 4, 6, 4
    p_states = Float64[0.1, 0.25, 0.15, 0.2, 0.18, 0.12]
    w_conc = Float64[0.35, 0.25, 0.25, 0.15]
    actions = [:protect, :restore, :adaptive, :harvest]
    states = [Symbol(:s, j) for j in 1:ns]
    cnames = [:richness, :shannon, :pd, :yield]
    Q_list = Matrix{Float64}[randn(rng, na, ns) for _ in 1:kc]
    # Make sure there are no ties
    a_star_mat = Matrix{Int}(undef, ns, kc)
    for k in 1:kc, j in 1:ns
        a_star_mat[j, k] = argmax(@view Q_list[k][:, j])
    end
    write_csv_vec(joinpath(tmpdir, "p_states.csv"), p_states)
    write_csv_vec(joinpath(tmpdir, "w_conc.csv"), w_conc)
    open(joinpath(tmpdir, "a_star.csv"), "w") do io
        for j in 1:ns
            println(io, join([string(a_star_mat[j, k] - 1) for k in 1:kc], ","))
        end
    end

    py_script = """
    import itertools
    import numpy as np
    from scipy.special import roots_hermitenorm

    nv, nu, nc = $nv, $nu, $nc
    Y = np.loadtxt(r"$tmpdir/Y.csv").reshape((nv, nu, nc))
    wv = np.loadtxt(r"$tmpdir/wv.csv")
    wu = np.loadtxt(r"$tmpdir/wu.csv")
    wc = np.loadtxt(r"$tmpdir/wc.csv")
    wv = wv / wv.sum()
    wu = wu / wu.sum()
    wc = wc / wc.sum()

    # Independent numpy weighted conditional expectation value function v(S) = Var(E[Y | X_S])
    W = np.einsum("i,j,k->ijk", wv, wu, wc)
    mu = np.sum(W * Y)
    Yc = Y - mu
    mu2 = np.sum(W * Yc)
    Yc = Yc - mu2
    v_tot = float(np.sum(W * (Yc ** 2)))

    # Conditional expectations for every subset S of {0 (V), 1 (U), 2 (C)}
    def subset_var(S):
        # Integrate out axes not in S
        axes_out = tuple(ax for ax in (0, 1, 2) if ax not in S)
        ws = [wv, wu, wc]
        arr = Yc
        for ax in sorted(axes_out, reverse=True):
            arr = np.tensordot(arr, ws[ax], axes=([ax], [0]))
        w_kept = 1.0
        for ax in S:
            w_kept = np.multiply.outer(w_kept, ws[ax]) if np.ndim(w_kept) > 0 else ws[ax]
        return float(np.sum(w_kept * (arr ** 2)))

    v_sub = {}
    for r in range(4):
        for S in itertools.combinations((0, 1, 2), r):
            v_sub[S] = 0.0 if r == 0 else subset_var(S)

    # Exact 3-player cooperative-game Shapley by explicit averaging over all 3! = 6 permutations
    phi = np.zeros(3)
    perms = list(itertools.permutations((0, 1, 2)))
    for perm in perms:
        S = []
        prev = 0.0
        for p in perm:
            S.append(p)
            cur = v_sub[tuple(sorted(S))]
            phi[p] += (cur - prev)
            prev = cur
    phi /= (len(perms) * v_tot)

    S1 = np.array([v_sub[(0,)], v_sub[(1,)], v_sub[(2,)]]) / v_tot
    ST = np.array([
        v_tot - v_sub[(1, 2)],
        v_tot - v_sub[(0, 2)],
        v_tot - v_sub[(0, 1)],
    ]) / v_tot

    V_V, V_U, V_C = v_sub[(0,)], v_sub[(1,)], v_sub[(2,)]
    V_VU = v_sub[(0, 1)] - V_V - V_U
    V_VC = v_sub[(0, 2)] - V_V - V_C
    V_UC = v_sub[(1, 2)] - V_U - V_C
    V_VUC = v_tot - (V_V + V_U + V_C + V_VU + V_VC + V_UC)

    print(f"KV:v_tot={v_tot:.17g}")
    print("KV:S1=" + ",".join(f"{x:.17g}" for x in S1))
    print("KV:ST=" + ",".join(f"{x:.17g}" for x in ST))
    print("KV:phi=" + ",".join(f"{x:.17g}" for x in phi))
    print("KV:inter=" + ",".join(f"{x:.17g}" for x in (V_VU, V_VC, V_UC, V_VUC)))

    # Exact 5-point Gauss-Hermite continuous Gaussian 3-way interactive check via scipy
    gh_x, gh_w = roots_hermitenorm(5)
    gh_w = gh_w / np.sum(gh_w)
    print("KV:gh_x=" + ",".join(f"{x:.17g}" for x in gh_x))
    print("KV:gh_w=" + ",".join(f"{x:.17g}" for x in gh_w))

    # Independent numpy Gini-Simpson 2-player cooperative-game Shapley for decision_flip_attribution
    p_st = np.loadtxt(r"$tmpdir/p_states.csv")
    w_co = np.loadtxt(r"$tmpdir/w_conc.csv")
    a_star = np.loadtxt(r"$tmpdir/a_star.csv", delimiter=",", dtype=int)
    na = $na
    Z = np.zeros((len(p_st), len(w_co), na))
    for j in range(len(p_st)):
        for k in range(len(w_co)):
            Z[j, k, a_star[j, k]] = 1.0

    W2 = np.outer(p_st, w_co)
    p_bar = np.einsum("jk,jka->a", W2, Z)
    gini_tot = float(1.0 - np.sum(p_bar ** 2))
    m_th = np.einsum("k,jka->ja", w_co, Z)
    m_co = np.einsum("j,jka->ka", p_st, Z)
    v_th = float(np.sum(p_st[:, None] * (m_th - p_bar[None, :]) ** 2))
    v_co = float(np.sum(w_co[:, None] * (m_co - p_bar[None, :]) ** 2))
    # 2-player cooperative game:
    # perm (theta, c): theta gets v_th, c gets gini_tot - v_th
    # perm (c, theta): c gets v_co, theta gets gini_tot - v_co
    phi_ep = 0.5 * (v_th + (gini_tot - v_co)) / gini_tot
    phi_no = 0.5 * (v_co + (gini_tot - v_th)) / gini_tot
    print(f"KV:gini_tot={gini_tot:.17g}")
    print(f"KV:phi_ep={phi_ep:.17g}")
    print(f"KV:phi_no={phi_no:.17g}")
    print("KV:p_bar=" + ",".join(f"{x:.17g}" for x in p_bar))
    """

    py_kv = parse_kv(run_py(py_script))

    @testset "Live Python (numpy/scipy) & analytical parity for VUC" begin
        # 1. Weighted 3D nonlinear tensor parity vs Python numpy/permutation Shapley
        res = vuc_decomposition(
            Y; v_weights = wv, u_weights = wu, conception_weights = wc
        )
        py_vtot = parse_f(py_kv, "v_tot")
        py_s1 = parse_fvec(py_kv, "S1")
        py_st = parse_fvec(py_kv, "ST")
        py_phi = parse_fvec(py_kv, "phi")
        py_inter = parse_fvec(py_kv, "inter")

        err_vtot = abs(res.total_variance - py_vtot) / py_vtot
        err_s1 = maximum(abs.([res.first_order.V, res.first_order.U, res.first_order.C] .- py_s1))
        err_st = maximum(abs.([res.total_effect.V, res.total_effect.U, res.total_effect.C] .- py_st))
        err_phi = maximum(abs.([res.shapley.V, res.shapley.U, res.shapley.C] .- py_phi))
        err_inter = maximum(
            abs.(
                [
                    res.interaction_variance.VU, res.interaction_variance.VC,
                    res.interaction_variance.UC, res.interaction_variance.VUC,
                ] .- py_inter
            )
        ) / py_vtot

        record_err!("vuc_decomposition total_variance (rel) vs numpy", err_vtot)
        record_err!("vuc_decomposition first_order (S_V, S_U, S_C) vs numpy", err_s1)
        record_err!("vuc_decomposition total_effect (S_TV, S_TU, S_TC) vs numpy", err_st)
        record_err!("vuc_decomposition 3-player Shapley vs numpy 3! perms", err_phi)
        record_err!("vuc_decomposition interaction_variance (rel) vs numpy", err_inter)

        @test err_vtot < 1.0e-13
        @test err_s1 < 1.0e-13
        @test err_st < 1.0e-13
        @test err_phi < 1.0e-13
        @test err_inter < 1.0e-13

        # 2. 5-point scipy Gauss-Hermite exact analytical Gaussian polynomial ANOVA parity
        # f(V, U, C) = 50 + 2V - 1.5U + 0.8C + 0.5(V^2 - 1) + 1.2VU - 0.6VC + 0.9UC + 0.4VUC
        # For N(0, 1)^3: Var(V^2 - 1) = 2, orthogonal to V, U, C, VU, VC, UC, VUC!
        # So V_V = 2^2 + 0.5^2 * 2 = 4.5 exactly!
        gh_x = parse_fvec(py_kv, "gh_x")
        gh_w = parse_fvec(py_kv, "gh_w")
        f_herm(v, u, c) =
            50.0 + 2.0 * v - 1.5 * u + 0.8 * c + 0.5 * (v^2 - 1.0) +
            1.2 * v * u - 0.6 * v * c + 0.9 * u * c + 0.4 * v * u * c
        r_gh = vuc_decomposition(
            f_herm, gh_x, gh_x, gh_x;
            v_weights = gh_w, u_weights = gh_w, conception_weights = gh_w
        )
        vv = 4.0 + 0.25 * 2.0
        vu = 2.25
        vc = 0.64
        vvu = 1.44
        vvc = 0.36
        vuc = 0.81
        vvuc = 0.16
        vt = vv + vu + vc + vvu + vvc + vuc + vvuc
        phi_exact = [
            (vv + 0.5 * vvu + 0.5 * vvc + vvuc / 3.0) / vt,
            (vu + 0.5 * vvu + 0.5 * vuc + vvuc / 3.0) / vt,
            (vc + 0.5 * vvc + 0.5 * vuc + vvuc / 3.0) / vt,
        ]
        err_gh = max(
            abs(r_gh.total_variance - vt) / vt,
            maximum(abs.([r_gh.shapley.V, r_gh.shapley.U, r_gh.shapley.C] .- phi_exact))
        )
        record_err!("vuc_decomposition 5pt Gauss-Hermite vs analytical N(0,1)^3", err_gh)
        @test err_gh < 1.0e-13

        # 3. decision_flip_attribution parity vs independent numpy Gini-Simpson 2-player Shapley
        pts = [DecisionAnalysis.PayoffTable(actions, states, Q_list[k]) for k in 1:kc]
        cs = DecisionAnalysis.ConceptionSet(cnames, pts)
        dfa = decision_flip_attribution(cs, p_states; conception_weights = w_conc)
        py_gini = parse_f(py_kv, "gini_tot")
        py_ep = parse_f(py_kv, "phi_ep")
        py_no = parse_f(py_kv, "phi_no")
        py_pbar = parse_fvec(py_kv, "p_bar")

        err_gini = abs(dfa.total_disagreement - py_gini)
        err_ep_no = max(
            abs(dfa.epistemic_flip_share - py_ep),
            abs(dfa.normative_flip_share - py_no)
        )
        err_pbar = maximum(abs.([last(pr) for pr in dfa.action_frequencies] .- py_pbar))
        record_err!("decision_flip_attribution total_disagreement vs numpy", err_gini)
        record_err!("decision_flip_attribution Shapley shares vs numpy", err_ep_no)
        record_err!("decision_flip_attribution action_frequencies vs numpy", err_pbar)

        @test err_gini < 1.0e-14
        @test err_ep_no < 1.0e-14
        @test err_pbar < 1.0e-14
    end
end

println("\n=== VUC Parity Discrepancy Summary ===")
for (name, err) in max_errs
    println(rpad(name, 64), " max |Δ| = ", err)
end
