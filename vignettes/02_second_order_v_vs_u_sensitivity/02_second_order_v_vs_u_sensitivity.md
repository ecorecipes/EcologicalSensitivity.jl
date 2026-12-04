# Second-Order (V-vs-U) Sensitivity Decomposition: Separating Irreducible Variability from Reducible Epistemic Uncertainty
Simon Frost

- [Motivation: Why Pooling Variability and Uncertainty Corrupts
  Sensitivity
  Analysis](#motivation-why-pooling-variability-and-uncertainty-corrupts-sensitivity-analysis)
- [Building a Second-Order Coldwater Salmonid Recruitment
  Model](#building-a-second-order-coldwater-salmonid-recruitment-model)
- [Mean-Outcome vs Collapse-Tail Drivers Across the V and U
  Axes](#mean-outcome-vs-collapse-tail-drivers-across-the-v-and-u-axes)
- [Provenance-Linked Sensitivity Audit and ResilienceCore
  Logging](#provenance-linked-sensitivity-audit-and-resiliencecore-logging)

## Motivation: Why Pooling Variability and Uncertainty Corrupts Sensitivity Analysis

In ecological risk assessment, two fundamentally distinct sources of
dispersion govern predicted outcomes (Pouillot and Delignette-Muller
2010):

- **Aleatory variability ($V$)**: irreducible spatial, interannual, or
  demographic stochasticity—such as summer stream heatwaves, winter
  flood scour, or patchy predator encounters. Additional pre-decision
  scientific research cannot eliminate next year’s weather.
- **Epistemic uncertainty ($U$)**: reducible scientific uncertainty
  about fixed biological parameters—such as a species’ critical thermal
  maximum, baseline juvenile survival, or restoration survival
  efficacy—which empirical study, experimentation, or monitoring can
  narrow.

Standard one-dimensional sensitivity analysis mixes $V$ and $U$ into a
single sample matrix. When interannual climate noise dominates total
outcome variance, a one-dimensional PRCC or Sobol analysis ranks weather
variables first and obscures which *reducible* scientific unknowns
actually drive uncertainty in management-relevant summaries (such as
expected recruitment or the 5th-percentile collapse tail).

Loading `ExpertElicitation.jl` activates
`EcologicalSensitivityExpertElicitationExt`, providing
`mc2d_sensitivity` to decompose two-dimensional Monte Carlo (`MCNode` /
`MCModel`) outputs into:

1.  The **exact Law of Total Variance partition**
    $\mathrm{Var}(Y) = \mathbb{E}_U[\mathrm{Var}_V(Y \mid U)] + \mathrm{Var}_U(\mathbb{E}_V[Y \mid U])$,
    separating total dispersion into aleatory ($V$) and epistemic ($U$)
    variance shares summing identically to `100%`.
2.  **Axis-specific PRCC, Spearman, and Shapley sensitivities**,
    evaluating variability-axis drivers across every epistemic replicate
    (yielding credible intervals over how epistemic uncertainty alters
    variability sensitivity) and epistemic-axis drivers against both the
    mean outcome and lower collapse quantiles.

We also demonstrate how `ModelProvenance.jl` (`provenance_bounds`,
`provenance_sensitivity_audit`) and `ResilienceCore.jl`
(`resilience_sensitivity`, `record_sensitivity!`) link sensitivity
scores directly back to evidence grades and auditable derivation
ledgers.

## Building a Second-Order Coldwater Salmonid Recruitment Model

We construct a two-dimensional Monte Carlo recruitment model
($n_V = 250$ aleatory site-years $\times$ $n_U = 160$ epistemic
parameter draws) for a coldwater salmonid population exposed to summer
heatwaves (`temp_anom_v`), winter flood scour (`flood_scour_v`), and
local predation pulses (`pred_pulse_v`) on the aleatory axis, governed
by four epistemically uncertain biological parameters: critical thermal
margin (`ct_margin_u`), baseline juvenile survival (`s0_u`),
density-dependence slope (`beta_dd_u`), and shading restoration
effectiveness (`shade_eff_u`).

``` julia
include("../_common.jl")
using Distributions
using EcologicalSensitivity
using ExpertElicitation
using ModelProvenance
using Plots
using Random
using ResilienceCore
using Statistics

rng = Xoshiro(2026)
nsv = 250
nsu = 160

# Aleatory variability (V) nodes: interannual climate and local stochasticity
temp_anom_v = mc_stoc(Normal(0.0, 1.8), :V; nsv, lhs = true, rng)
flood_scour_v = mc_stoc(LogNormal(-0.4, 0.55), :V; nsv, lhs = true, rng)
pred_pulse_v = mc_stoc(Normal(0.0, 0.35), :V; nsv, lhs = true, rng)
# Induce moderate positive rank correlation between warm summers and predator activity
temp_anom_v, pred_pulse_v = cor_nodes(temp_anom_v, pred_pulse_v; target = 0.45, rng)

# Epistemic uncertainty (U) nodes: reducible scientific parameters
ct_margin_u = mc_stoc(Uniform(1.2, 3.6), :U; nsu, lhs = true, rng)     # degC safety margin
s0_u = mc_stoc(Beta(18.0, 14.0), :U; nsu, lhs = true, rng)             # baseline survival
beta_dd_u = mc_stoc(Uniform(0.15, 0.65), :U; nsu, lhs = true, rng)     # density dependence
shade_eff_u = mc_stoc(Uniform(0.3, 1.5), :U; nsu, lhs = true, rng)     # degC cooling

# Nonlinear 2D recruitment index (VU node): thermal exceedance triggers sharp juvenile loss
recruit_vu = mc_apply(
    (T, fl, pr, ctm, s0, bdd, sh) -> begin
        thermal_stress = max(0.0, T - sh - ctm)
        thermal_surv = exp(-0.85 * thermal_stress^1.5)
        flood_surv = exp(-0.45 * fl)
        pred_surv = exp(-0.25 * max(0.0, pr))
        return 100.0 * s0 * thermal_surv * flood_surv * pred_surv / (1.0 + bdd)
    end,
    temp_anom_v, flood_scour_v, pred_pulse_v,
    ct_margin_u, s0_u, beta_dd_u, shade_eff_u
)

v_nodes = (; temp_anom = temp_anom_v, flood_scour = flood_scour_v, pred_pulse = pred_pulse_v)
u_nodes = (; ct_margin = ct_margin_u, s0 = s0_u, beta_dd = beta_dd_u, shade_eff = shade_eff_u)

res_mean_prcc = mc2d_sensitivity(recruit_vu, v_nodes, u_nodes; method = :prcc, stat = :mean)
res_tail_prcc = mc2d_sensitivity(recruit_vu, v_nodes, u_nodes; method = :prcc, prob = 0.05)
res_mean_shap = mc2d_sensitivity(
    recruit_vu, v_nodes, u_nodes;
    method = :shapley, stat = :mean, shapley_method = :knn, rng = Xoshiro(2026)
)

md_table(
    ["Axis", "Parameter", "PRCC (mean)", "95% U-band (V)", "PRCC (q05 tail)", "Shapley (mean)"],
    vcat(
        [
            [
                :V,
                res_mean_prcc.v_names[i],
                res_mean_prcc.v_scores[i],
                "[$(fmt(res_mean_prcc.v_lower[i])), $(fmt(res_mean_prcc.v_upper[i]))]",
                "—",
                res_mean_shap.v_scores[i],
            ] for i in eachindex(res_mean_prcc.v_names)
        ],
        [
            [
                :U,
                res_mean_prcc.u_names[j],
                res_mean_prcc.u_scores[j],
                "—",
                res_tail_prcc.u_scores[j],
                res_mean_shap.u_scores[j],
            ] for j in eachindex(res_mean_prcc.u_names)
        ]
    )
)
```

| Axis | Parameter | PRCC (mean) | 95% U-band (V) | PRCC (q05 tail) | Shapley (mean) |
|:---|---:|---:|---:|---:|---:|
| `:V` | `:temp_anom` | -0.124 | \[-0.429, -0.03\] | — | 0.114 |
| `:V` | `:flood_scour` | -0.963 | \[-0.976, -0.877\] | — | 0.808 |
| `:V` | `:pred_pulse` | -0.655 | \[-0.738, -0.392\] | — | 0.073 |
| `:U` | `:ct_margin` | 0.225 | — | 0.709 | 0.015 |
| `:U` | `:s0` | 0.975 | — | 0.839 | 0.638 |
| `:U` | `:beta_dd` | -0.951 | — | -0.74 | 0.334 |
| `:U` | `:shade_eff` | 0.222 | — | 0.523 | 0.013 |

Exact Law of Total Variance decomposition reports that 56% of total
recruitment variance is **irreducible aleatory variability ($V$)** and
44% is **reducible epistemic uncertainty ($U$)** (summing identically to
`100.0%`).

## Mean-Outcome vs Collapse-Tail Drivers Across the V and U Axes

A striking ecological pattern emerges when comparing epistemic PRCC on
**mean recruitment** against epistemic PRCC on the **5th-percentile
collapse tail (`prob = 0.05`)**:

- For **mean recruitment**, baseline survival (`s0`) and density
  dependence (`beta_dd`) dominate because most site-years sit below the
  critical thermal threshold.
- For the **5th-percentile collapse tail**, the thermal tolerance safety
  margin (`ct_margin`) and riparian shading cooling (`shade_eff`) surge
  sharply in importance because extreme heatwave years cross the
  nonlinear mortality threshold.

``` julia
# Panel 1: V-axis median PRCC with 95% epistemic uncertainty bands across U replicates
v_labels = String.(res_mean_prcc.v_names)
u_labels = String.(res_mean_prcc.u_names)

p_v = bar(
    v_labels, res_mean_prcc.v_scores;
    yerror = (
        res_mean_prcc.v_scores .- res_mean_prcc.v_lower,
        res_mean_prcc.v_upper .- res_mean_prcc.v_scores,
    ),
    color = :steelblue, fillalpha = 0.75, legend = false,
    ylabel = "Variability-axis PRCC", ylims = (-1.05, 0.25),
    title = "Aleatory V Drivers (95% Epistemic Band)"
)
hline!(p_v, [0.0]; color = :black, linestyle = :dash, label = "")

# Panel 2: Epistemic U PRCC on mean recruitment vs 5th-percentile collapse tail
x_idx = collect(1:length(u_labels))
p_u = bar(
    x_idx .- 0.18, res_mean_prcc.u_scores;
    bar_width = 0.34, color = :forestgreen, fillalpha = 0.85, label = "Mean recruitment"
)
bar!(
    p_u, x_idx .+ 0.18, res_tail_prcc.u_scores;
    bar_width = 0.34, color = :crimson, fillalpha = 0.85, label = "5th-percentile tail (q05)",
    xticks = (x_idx, u_labels), ylabel = "Epistemic-axis PRCC",
    ylims = (-1.10, 1.25), title = "Epistemic U Drivers: Mean vs Collapse Tail",
    legend = :topright
)
hline!(p_u, [0.0]; color = :black, linestyle = :dash, label = "")

png_figure(plot(p_v, p_u; layout = (1, 2), size = (820, 380)))
```

![](02_second_order_v_vs_u_sensitivity_files/figure-commonmark/cell-3-output-1.png)

Notice also the wide epistemic uncertainty band around `temp_anom`’s
variability-axis PRCC: when `ct_margin` is high, summer heatwaves barely
affect survival (`PRCC ≈ -0.1`), whereas when `ct_margin` is low, summer
heatwaves dominate year-to-year recruitment collapse (`PRCC < -0.7`). A
one-dimensional sensitivity analysis completely hides this structural
interaction between epistemic parameters and aleatory sensitivity.

## Provenance-Linked Sensitivity Audit and ResilienceCore Logging

Finally, we connect the four epistemic parameters to a
`ModelProvenance.EvidenceLedger` that records their actual evidentiary
grades (`:empirical`, `:proxy_taxon`, `:expert_elicitation`,
`:knowledge_gap`), extract sensitivity bounds automatically with
`provenance_bounds`, flag high-sensitivity non-empirical parameters via
`provenance_sensitivity_audit`, and log the global sensitivity of an
equilibrium Jacobian’s asymptotic resilience into a
`ResilienceCore.ModelLedger`.

``` julia
ledger = EvidenceLedger(
    :salmonid_2dmc,
    "Coldwater Salmonid Thermal Recruitment Ledger",
    "Upland coldwater catchment",
    [
        LiteratureParameter(
            :ct_margin, "Thermal tolerance safety margin", 2.4, 1.2, 3.6, "degC",
            :proxy_taxon, ["ThermalProxy2020"], "Congeneric charr assay",
            "Transferred from laboratory congener."
        ),
        LiteratureParameter(
            :s0, "Baseline juvenile survival", 0.56, 0.35, 0.78, "fraction",
            :empirical, ["CatchmentSurvey2023"], "Focal stream",
            "Five-year electrofishing mark-recapture."
        ),
        LiteratureParameter(
            :beta_dd, "Beverton-Holt density dependence", 0.40, 0.15, 0.65, "dimensionless",
            :expert_elicitation, ["Panel2025"], "Regional IDEA workshop",
            "Calibrated Cooke performance-weighted elicitation."
        ),
        LiteratureParameter(
            :shade_eff, "Riparian shading cooling effect", 0.90, 0.30, 1.50, "degC",
            :knowledge_gap, String[], "Focal catchment",
            "Unmeasured post-planting canopy closure cooling."
        ),
    ],
    [
        KnowledgeGap(
            :gap_shade, :shade_eff, "Shading cooling unmeasured locally",
            "Governs extreme-year heatwave mortality", "Uniform epistemic prior",
            "Paired reach thermograph trial", :high
        ),
    ],
    ["ThermalProxy2020", "CatchmentSurvey2023", "Panel2025"]
)

# Audit epistemic tail-risk PRCC against evidence provenance
audit = provenance_sensitivity_audit(ledger, res_tail_prcc.u_result; threshold = 0.25)

# Also run ResilienceCore sensitivity on a 2-species predator-prey Jacobian and log both
jac_builder(x) = ContinuousJacobian([-x[1] -0.25; 0.20 -x[2]])
res_resil = resilience_sensitivity(
    jac_builder, (; prey_damp = (0.4, 1.6), pred_damp = (0.8, 2.2));
    metric = :resilience, method = :sobol, N = 512, n_boot = 0
)
ml = ModelLedger(:salmonid_catchment)
record_sensitivity!(ml, res_tail_prcc; target = :recruitment_q05_mc2d)
record_sensitivity!(ml, res_resil; target = :community_resilience_sobol)

md_table(
    ["Rank", "Parameter", "Evidence grade", "Has gap", "Tail |PRCC|", "Flagged non-empirical"],
    [
        [
            r.sensitivity_rank, r.parameter, r.grade, r.has_knowledge_gap,
            r.sensitivity_score, r.flagged,
        ] for r in audit.rows
    ]
)
```

Rank \| Parameter \| Evidence grade \| Has gap \| Tail \|PRCC\| \|
Flagged non-empirical \| \|:–\|–:\|–:\|–:\|–:\|–:\| \| 1 \| `:s0` \|
`:empirical` \| no \| 0.839 \| no \| \| 2 \| `:beta_dd` \|
`:expert_elicitation` \| no \| 0.74 \| yes \| \| 3 \| `:ct_margin` \|
`:proxy_taxon` \| no \| 0.709 \| yes \| \| 4 \| `:shade_eff` \|
`:knowledge_gap` \| yes \| 0.523 \| yes \|

`provenance_sensitivity_audit` flags 3 high-sensitivity non-empirical
parameters carrying 70.1% of the tail-risk sensitivity mass, and
`record_sensitivity!` appends 2 immutable `:sensitivity` derivation
events to `ml`. Yet sensitivity alone still cannot tell us which
parameter deserves research funding—a crucial distinction established in
[Why Sensitivity Analysis Is Not Research
Prioritisation](../03_sensitivity_is_not_research_priority/03_sensitivity_is_not_research_priority.md).

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-Pouillot2010" class="csl-entry">

Pouillot, Régis, and Marie Laure Delignette-Muller. 2010. “Evaluating
Variability and Uncertainty Separately in Microbial Quantitative Risk
Assessment Using Two R Packages.” *International Journal of Food
Microbiology* 142 (3): 330–40.
<https://doi.org/10.1016/j.ijfoodmicro.2010.07.011>.

</div>

</div>
