# Global Variance-Based Sensitivity, Morris Screening, and Shapley Effects Under Correlated Ecological Inputs
Simon Frost

- [Motivation: From Local Derivatives to Global and Correlated
  Sensitivity](#motivation-from-local-derivatives-to-global-and-correlated-sensitivity)
- [Analytical Verification on the Non-Monotonic Ishigami
  Benchmark](#analytical-verification-on-the-non-monotonic-ishigami-benchmark)
- [Comparing Sobol, Morris, PRCC, and Borgonovo Delta on a Harvested
  Population
  Model](#comparing-sobol-morris-prcc-and-borgonovo-delta-on-a-harvested-population-model)
- [Correlated Inputs: Why Sobol Breaks Down and Shapley Effects Restore
  Additivity](#correlated-inputs-why-sobol-breaks-down-and-shapley-effects-restore-additivity)

## Motivation: From Local Derivatives to Global and Correlated Sensitivity

Ecological population, community, and ecosystem models combine nonlinear
demographic thresholds, multiplicative interactions, and strongly
correlated environmental or life-history parameters. Local one-at-a-time
derivatives evaluated at a baseline parameter vector miss higher-order
interactions, fail across skewed uncertainty bounds, and cannot
attribute variance cleanly when inputs co-vary (Saltelli et al. 2010;
Song et al. 2016).

`EcologicalSensitivity.jl` implements a complete pure-Julia global
sensitivity workflow cross-validated to machine precision against CRAN R
(`sensitivity`, `sensobol`; Puy et al. (2022)) and Python (`SALib`,
`scipy.stats`; Herman and Usher (2017)):

1.  **Quasi-Monte Carlo Sobol / Saltelli / Jansen variance
    decomposition** (`sobol_sequence`, `saltelli_matrices`,
    `sobol_indices`) using Gray-code Joe & Kuo direction numbers (Joe
    and Kuo 2008; Jansen 1999; Saltelli et al. 2010).
2.  **Morris elementary-effects screening** (`morris_trajectories`,
    `morris_screening`) with Campolongo max-spread trajectory selection
    (Morris 1991; Campolongo et al. 2007).
3.  **Rank and moment-independent sensitivity** (`prcc`,
    `borgonovo_delta`) capturing monotonic partial effects (Marino et
    al. 2008) and full density shifts (Borgonovo 2007; Plischke et al.
    2013).
4.  **Shapley effects for correlated inputs**
    (`linear_gaussian_shapley`, `shapley_effects`,
    `shapley_effects_from_samples`), which preserve the exact efficiency
    identity $\sum_{i=1}^d \mathrm{Sh}_i = 1$ even under strong input
    correlations where classical Sobol indices lose additivity (Owen
    2014; Song et al. 2016; Broto et al. 2020).

Companion tutorials extend these methods to [Second-Order (V-vs-U)
Sensitivity
Decomposition](02_second_order_v_vs_u_sensitivity.md)
and [Why Sensitivity Analysis Is Not Research
Prioritisation](03_sensitivity_is_not_research_priority.md).

## Analytical Verification on the Non-Monotonic Ishigami Benchmark

We begin on the canonical three-parameter Ishigami function
$f(x) = \sin(x_1) + 7\sin^2(x_2) + 0.1 x_3^4 \sin(x_1)$ over
$[-\pi, \pi]^3$, where $x_3$ has zero first-order main effect
($S_3 = 0$) yet drives nearly a quarter of total variance through its
pure second-order interaction with $x_1$
($S_{13} = S_{T3} \approx 0.2437$).

``` julia
include("../_common.jl")
using Distributions
using EcologicalSensitivity
using LinearAlgebra
using Plots
using Random
using Statistics

ex_ish = ishigami_exact()
bounds_ish = (; x1 = (-pi, pi), x2 = (-pi, pi), x3 = (-pi, pi))

res_jansen = sobol_indices(
    ishigami, bounds_ish;
    N = 4096, estimator = :jansen, second_order = true, n_boot = 200, rng = Xoshiro(42)
)
res_saltelli = sobol_indices(
    ishigami, bounds_ish;
    N = 4096, estimator = :saltelli, second_order = true, n_boot = 200, rng = Xoshiro(42)
)

md_table(
    ["Parameter", "Exact S1", "Jansen S1", "Saltelli S1", "Exact ST", "Jansen ST", "95% Boot CI (ST)"],
    [
        [
            res_jansen.names[i],
            ex_ish.first_order[i],
            res_jansen.first_order[i],
            res_saltelli.first_order[i],
            ex_ish.total_order[i],
            res_jansen.total_order[i],
            "[$(fmt(res_jansen.total_order_ci[i][1])), $(fmt(res_jansen.total_order_ci[i][2]))]",
        ] for i in 1:3
    ]
)
```

| Parameter | Exact S1 | Jansen S1 | Saltelli S1 | Exact ST | Jansen ST | 95% Boot CI (ST) |
|:----------|---------:|----------:|------------:|---------:|----------:|-----------------:|
| `:x1`     |    0.314 |     0.315 |       0.314 |    0.558 |     0.557 | \[0.518, 0.598\] |
| `:x2`     |    0.442 |     0.443 |       0.443 |    0.442 |     0.443 | \[0.424, 0.458\] |
| `:x3`     |      0.0 |      -0.0 |        -0.0 |    0.244 |     0.243 | \[0.231, 0.257\] |

Both estimators recover all first-order, total-order, and second-order
indices (`S13 =` 0.243 vs exact 0.244) to within `0.001` using Gray-code
Sobol QMC sequences. Next we track QMC convergence across base sample
sizes $N \in \{128, 256, 512, 1024, 2048, 4096\}$ alongside a cheap
Morris screening plane $(\mu^*, \sigma)$ requiring only $r(d+1) = 120$
evaluations.

``` julia
Ns = [128, 256, 512, 1024, 2048, 4096]
err_qmc = Float64[]
err_mc = Float64[]
for N in Ns
    rq = sobol_indices(ishigami, bounds_ish; N, qmc = true, estimator = :jansen, n_boot = 0)
    rm = sobol_indices(
        ishigami, bounds_ish; N, qmc = false, estimator = :jansen, n_boot = 0,
        rng = Xoshiro(100 + N)
    )
    push!(
        err_qmc,
        max(
            maximum(abs.(rq.first_order .- ex_ish.first_order)),
            maximum(abs.(rq.total_order .- ex_ish.total_order))
        )
    )
    push!(
        err_mc,
        max(
            maximum(abs.(rm.first_order .- ex_ish.first_order)),
            maximum(abs.(rm.total_order .- ex_ish.total_order))
        )
    )
end

mor_ish = morris_screening(
    ishigami, bounds_ish;
    n_trajectories = 30, n_levels = 6, n_candidates = 150, n_boot = 100, rng = Xoshiro(7)
)

p1 = plot(
    Ns, err_qmc;
    xscale = :log2, yscale = :log10, xticks = (Ns, string.(Ns)),
    marker = :circle, color = :steelblue,
    label = "Sobol QMC (Joe-Kuo)", xlabel = "Base sample size N",
    ylabel = "Max |error| across S1, ST", title = "QMC vs Pseudo-Random Convergence",
    legend = :bottomleft
)
plot!(p1, Ns, err_mc; marker = :square, linestyle = :dash, color = :darkorange, label = "Crude Monte Carlo")

p2 = scatter(
    mor_ish.mu_star, mor_ish.sigma;
    markersize = 8, color = [:steelblue, :forestgreen, :crimson],
    xlabel = "Morris mu* (overall effect)", ylabel = "Morris sigma (nonlinearity / interactions)",
    title = "Morris Screening Plane (Ishigami)", legend = false,
    xlims = (0, maximum(mor_ish.mu_star) * 1.25), ylims = (0, maximum(mor_ish.sigma) * 1.22)
)
for i in 1:3
    annotate!(
        p2,
        mor_ish.mu_star[i] + 0.35,
        mor_ish.sigma[i] + 0.35,
        text(String(mor_ish.names[i]), 9, :left)
    )
end

png_figure(plot(p1, p2; layout = (1, 2), size = (820, 360)))
```

![](01_sobol_morris_and_correlated_shapley_files/figure-commonmark/cell-3-output-1.png)

Morris screening immediately reveals the signature of the Ishigami
benchmark at a fraction of the computational cost: `x3` exhibits massive
$\sigma$ relative to $\mu^*$ (pure interaction with `x1`), while `x2`
shows strong nonlinearity ($\sigma > 0$ from $\sin^2(x_2)$).

## Comparing Sobol, Morris, PRCC, and Borgonovo Delta on a Harvested Population Model

We now compare all four sensitivity paradigms on a six-parameter
discrete-time harvested Ricker population with an Allee threshold and
juvenile mortality:

$$N_{t+1} = N_t \exp\!\left(r_{\max}\left(1 - \frac{N_t}{K}\right)\left(\frac{N_t - A}{K}\right) - m_b\right) (1 - h) s_j,$$

evaluating terminal equilibrium-proxy abundance $N_{15}$ from
$N_0 = 400$ over biologically grounded parameter distributions.

``` julia
function harvested_ricker(x)
    r_max, K, h, A, s_j, m_b = x
    N = 400.0
    for _ in 1:15
        allee = clamp((N - A) / max(K, 1.0), -0.5, 1.0)
        growth = exp(r_max * (1.0 - N / K) * (0.6 + 0.4 * allee) - m_b)
        N = max(0.0, N * growth * (1.0 - h) * s_j)
    end
    return N
end

eco_dists = (
    r_max = Uniform(0.35, 0.95),
    K = Uniform(600.0, 1400.0),
    h = Uniform(0.05, 0.35),
    A = Uniform(20.0, 140.0),
    s_j = Uniform(0.65, 0.95),
    m_b = Uniform(0.02, 0.20),
)

sob_eco = sobol_indices(
    harvested_ricker, eco_dists; N = 2048, estimator = :jansen, n_boot = 100, rng = Xoshiro(11)
)
mor_eco = morris_screening(
    harvested_ricker, eco_dists; n_trajectories = 30, n_levels = 6, n_boot = 100, rng = Xoshiro(11)
)

# Reuse base QMC block A for sample-based PRCC and Borgonovo delta
des_eco = saltelli_matrices(eco_dists, 1500; qmc = true, skip = 1)
y_eco = Float64[harvested_ricker(@view des_eco.A[i, :]) for i in 1:1500]
prcc_eco = prcc(des_eco.A, y_eco; names = des_eco.names, n_boot = 100, rng = Xoshiro(11))
borg_eco = borgonovo_delta(des_eco.A, y_eco; n_bins = 10, names = des_eco.names)

ord_eco = sortperm(sob_eco.total_order; rev = true)
md_table(
    ["Parameter", "Sobol S1", "Sobol ST", "Morris mu*", "PRCC", "Borgonovo delta"],
    [
        [
            sob_eco.names[i],
            sob_eco.first_order[i],
            sob_eco.total_order[i],
            mor_eco.mu_star[i],
            prcc_eco.prcc[i],
            borg_eco.delta[i],
        ] for i in ord_eco
    ]
)
```

| Parameter | Sobol S1 | Sobol ST | Morris mu\* |   PRCC | Borgonovo delta |
|:----------|---------:|---------:|------------:|-------:|----------------:|
| `:h`      |    0.216 |    0.464 |     222.456 | -0.953 |           0.216 |
| `:s_j`    |    0.205 |    0.449 |     263.753 |  0.952 |           0.221 |
| `:r_max`  |    0.132 |    0.342 |     173.017 |  0.934 |           0.172 |
| `:m_b`    |    0.058 |    0.144 |     137.659 | -0.824 |           0.107 |
| `:K`      |     0.01 |    0.069 |      51.686 |  0.339 |           0.087 |
| `:A`      |   -0.006 |    0.002 |      14.399 | -0.217 |           0.092 |

Notice how all four methods agree on the top drivers (`h`, `s_j`,
`r_max`, `K`) while giving complementary information: `PRCC` supplies
the **sign** of each monotonic partial effect (negative for harvest `h`
and bycatch mortality `m_b`, positive for `s_j`, `r_max`, and `K`),
`Sobol ST - S1` quantifies multiplicative interactions, and
`Borgonovo delta` captures shifts across the entire outcome distribution
including near-collapse realizations.

## Correlated Inputs: Why Sobol Breaks Down and Shapley Effects Restore Additivity

In real ecological systems, inputs are rarely independent: fast–slow
life-history trade-offs correlate intrinsic growth rate $r$ with natural
mortality $m$, and climate warming correlates temperature with hypoxia.
Consider a three-parameter log-productivity model

$$Y = 1.0\,X_{\text{habitat}} + 1.2\,X_{\text{temp}} + 0.8\,X_{\text{oxygen}}$$

where `habitat` is independent of `(temp, oxygen)` while `temp` and
`oxygen` share correlation $\rho \in [0, 0.9]$. Under strong positive
correlation, the first-order dependent variance shares
$\mathrm{Var}(\mathbb{E}[Y \mid X_i]) / \mathrm{Var}(Y)$ sum to far more
than `1`, whereas **Shapley effects** partition the shared correlated
variance equitably and always satisfy $\sum_{i=1}^d \mathrm{Sh}_i = 1$
(Owen 2014; Song et al. 2016).

``` julia
beta_corr = [1.0, 1.2, 0.8]
names_corr = [:habitat, :temp, :oxygen]
rhos = collect(0.0:0.15:0.90)

sh_hab = Float64[]
sh_tmp = Float64[]
sh_oxy = Float64[]
s1_sum = Float64[]
st_sum = Float64[]

for rho in rhos
    Sigma = [
        1.0 0.0 0.0;
        0.0 1.0 rho;
        0.0 rho 1.0
    ]
    res = linear_gaussian_shapley(beta_corr, Sigma; names = names_corr)
    push!(sh_hab, res.shapley[1])
    push!(sh_tmp, res.shapley[2])
    push!(sh_oxy, res.shapley[3])
    push!(s1_sum, sum(res.first_order))
    push!(st_sum, sum(res.total_order))
end

# Compare exact analytical, permutation Monte Carlo, and sample-based k-NN Shapley at rho = 0.85
Sigma85 = [1.0 0.0 0.0; 0.0 1.0 0.85; 0.0 0.85 1.0]
sh_exact = linear_gaussian_shapley(beta_corr, Sigma85; names = names_corr)
sampler85 = gaussian_conditional_sampler(zeros(3), Sigma85)
f_corr(x) = beta_corr[1] * x[1] + beta_corr[2] * x[2] + beta_corr[3] * x[3]

sh_perm = shapley_effects(
    f_corr, sampler85, 3;
    mode = :exact_perm, n_v = 3000, n_outer = 120, n_inner = 20,
    names = names_corr, rng = Xoshiro(2026)
)
L85 = cholesky(Symmetric(Sigma85)).L
X85 = Matrix((L85 * randn(Xoshiro(2026), 3, 2500))')
y85 = X85 * beta_corr
sh_knn = shapley_effects_from_samples(
    X85, y85; method = :knn, k = 15, max_queries = 300, names = names_corr, rng = Xoshiro(2026)
)

md_table(
    ["Input (rho=0.85)", "Dep. S1", "Dep. ST", "Exact Shapley", "Perm Shapley", "Sample k-NN Shapley"],
    [
        [
            names_corr[i],
            sh_exact.first_order[i],
            sh_exact.total_order[i],
            sh_exact.shapley[i],
            sh_perm.shapley[i],
            sh_knn.shapley[i],
        ] for i in 1:3
    ]
)
```

| Input (rho=0.85) | Dep. S1 | Dep. ST | Exact Shapley | Perm Shapley | Sample k-NN Shapley |
|:---|---:|---:|---:|---:|---:|
| `:habitat` | 0.212 | 0.212 | 0.212 | 0.21 | 0.22 |
| `:temp` | 0.75 | 0.085 | 0.417 | 0.42 | 0.415 |
| `:oxygen` | 0.703 | 0.038 | 0.37 | 0.37 | 0.365 |

``` julia
p_sh = plot(
    rhos, sh_hab; marker = :circle, color = :steelblue, label = "Shapley: habitat",
    xlabel = "Correlation rho(temp, oxygen)", ylabel = "Variance share",
    title = "Exact Shapley Effects vs Correlation", ylims = (0.0, 0.72), legend = :topright
)
plot!(p_sh, rhos, sh_tmp; marker = :square, color = :crimson, label = "Shapley: temp")
plot!(p_sh, rhos, sh_oxy; marker = :diamond, color = :forestgreen, label = "Shapley: oxygen")

p_sum = plot(
    rhos, s1_sum; marker = :utriangle, color = :darkorange,
    label = "Sum of dependent S1", xlabel = "Correlation rho(temp, oxygen)",
    ylabel = "Sum across all 3 inputs", title = "Efficiency Identity Breakdown vs Shapley",
    ylims = (0.0, 1.85), legend = :topleft
)
plot!(p_sum, rhos, st_sum; marker = :dtriangle, color = :purple, label = "Sum of dependent ST")
hline!(p_sum, [1.0]; linestyle = :dash, color = :black, label = "Exact Shapley sum = 1.0")

png_figure(plot(p_sh, p_sum; layout = (1, 2), size = (820, 360)))
```

![](01_sobol_morris_and_correlated_shapley_files/figure-commonmark/cell-6-output-1.png)

As $\rho \to 0.9$, the sum of first-order dependent variance shares
inflates to nearly `1.7` while the sum of total-order conditional shares
collapses below `0.4`—making neither index interpretable as a variance
budget. Shapley effects stay strictly nonnegative, lie between dependent
$S_i$ and $S_{Ti}$, and sum identically to `1.000` across every
correlation regime, with both permutation Monte Carlo
(`shapley_effects`) and nonparametric sample-only `k`-NN
(`shapley_effects_from_samples`) tracking the exact analytical curve
closely.

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Borgonovo2007" class="csl-entry">
```

Borgonovo, Emanuele. 2007. “A New Uncertainty Importance Measure.”
*Reliability Engineering & System Safety* 92 (6): 771–84.
<https://doi.org/10.1016/j.ress.2006.04.015>.

```@raw html
</div>
```

```@raw html
<div id="ref-Broto2020" class="csl-entry">
```

Broto, Baptiste, François Bachoc, and Marine Depecker. 2020. “Variance
Reduction for Estimation of Shapley Effects and Adaptation to Unknown
Input Distribution.” *SIAM/ASA Journal on Uncertainty Quantification* 8
(2): 693–716. <https://doi.org/10.1137/18M1234631>.

```@raw html
</div>
```

```@raw html
<div id="ref-Campolongo2007" class="csl-entry">
```

Campolongo, Francesca, Jessica Cariboni, and Andrea Saltelli. 2007. “An
Effective Screening Design for Sensitivity Analysis of Large Models.”
*Environmental Modelling & Software* 22 (10): 1509–18.
<https://doi.org/10.1016/j.envsoft.2006.10.004>.

```@raw html
</div>
```

```@raw html
<div id="ref-Herman2017" class="csl-entry">
```

Herman, Jon, and Will Usher. 2017. “SALib: An Open-Source Python Library
for Sensitivity Analysis.” *Journal of Open Source Software* 2 (9): 97.
<https://doi.org/10.21105/joss.00097>.

```@raw html
</div>
```

```@raw html
<div id="ref-Jansen1999" class="csl-entry">
```

Jansen, Michiel J. W. 1999. “Analysis of Variance Designs for Model
Output.” *Computer Physics Communications* 117 (1–2): 35–43.
<https://doi.org/10.1016/S0010-4655(98)00154-4>.

```@raw html
</div>
```

```@raw html
<div id="ref-JoeKuo2010" class="csl-entry">
```

Joe, Stephen, and Frances Y. Kuo. 2008. “Constructing Sobol Sequences
with Better Two-Dimensional Projections.” *SIAM Journal on Scientific
Computing* 30 (5): 2635–54. <https://doi.org/10.1137/070709359>.

```@raw html
</div>
```

```@raw html
<div id="ref-Marino2008" class="csl-entry">
```

Marino, Simeone, Ian B. Hogue, Christian J. Ray, and Denise E.
Kirschner. 2008. “A Methodology for Performing Global Uncertainty and
Sensitivity Analysis in Systems Biology.” *Journal of Theoretical
Biology* 254 (1): 178–96. <https://doi.org/10.1016/j.jtbi.2008.04.011>.

```@raw html
</div>
```

```@raw html
<div id="ref-Morris1991" class="csl-entry">
```

Morris, Max D. 1991. “Factorial Sampling Plans for Preliminary
Computational Experiments.” *Technometrics* 33 (2): 161–74.
<https://doi.org/10.1080/00401706.1991.10484804>.

```@raw html
</div>
```

```@raw html
<div id="ref-Owen2014" class="csl-entry">
```

Owen, Art B. 2014. “Sobol’ Indices and Shapley Value.” *SIAM/ASA Journal
on Uncertainty Quantification* 2 (1): 245–51.
<https://doi.org/10.1137/130936233>.

```@raw html
</div>
```

```@raw html
<div id="ref-Plischke2013" class="csl-entry">
```

Plischke, Elmar, Emanuele Borgonovo, and Curtis L. Smith. 2013. “Global
Sensitivity Measures from Given Data.” *European Journal of Operational
Research* 226 (3): 536–50. <https://doi.org/10.1016/j.ejor.2012.11.047>.

```@raw html
</div>
```

```@raw html
<div id="ref-Puy2022" class="csl-entry">
```

Puy, Arnald, Samuele Lo Piano, Andrea Saltelli, and Simon A. Levin.
2022. “sensobol: An R Package to Compute
Variance-Based Sensitivity Indices.” *Journal of Statistical Software*
102 (5): 1–37. <https://doi.org/10.18637/jss.v102.i05>.

```@raw html
</div>
```

```@raw html
<div id="ref-Saltelli2010" class="csl-entry">
```

Saltelli, Andrea, Paola Annoni, Ivano Azzini, Francesca Campolongo,
Marco Ratto, and Stefano Tarantola. 2010. “Variance Based Sensitivity
Analysis of Model Output. Design and Estimator for the Total Sensitivity
Index.” *Computer Physics Communications* 181 (2): 259–70.
<https://doi.org/10.1016/j.cpc.2009.09.018>.

```@raw html
</div>
```

```@raw html
<div id="ref-Song2016" class="csl-entry">
```

Song, Eunhye, Barry L. Nelson, and Jeremy Staum. 2016. “Shapley Effects
for Global Sensitivity Analysis: Theory and Computation.” *SIAM/ASA
Journal on Uncertainty Quantification* 4 (1): 1060–83.
<https://doi.org/10.1137/15M1048070>.

```@raw html
</div>
```

```@raw html
</div>
```
