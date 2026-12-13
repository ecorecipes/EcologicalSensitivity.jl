# Why Sensitivity Analysis Is Not Research Prioritisation: Priority Inversions Between Sensitivity and Value of Information
Simon Frost

- [Motivation: Sensitivity Measures Outcome Variance; VOI Measures
  Decision
  Switching](#motivation-sensitivity-measures-outcome-variance-voi-measures-decision-switching)
- [A Three-Action Coastal Wetland Conservation Decision
  Problem](#a-three-action-coastal-wetland-conservation-decision-problem)
- [Explicit Catalogue of Detected Priority
  Inversions](#explicit-catalogue-of-detected-priority-inversions)
- [Visualising the Mechanism: Sensitivity-vs-VOI Quadrant and Action
  Crossovers](#visualising-the-mechanism-sensitivity-vs-voi-quadrant-and-action-crossovers)
  - [Takeaway for Ecological Decision
    Support](#takeaway-for-ecological-decision-support)

## Motivation: Sensitivity Measures Outcome Variance; VOI Measures Decision Switching

Applied ecologists routinely run global sensitivity analysis—ranking
parameters by $|r_{\text{Spearman}}|$, `PRCC`, Sobol $S_{Ti}$, or
Shapley effects—and recommend funding field research on whichever
parameter ranks first. Decision theory shows that this heuristic is
systematically unreliable (Strong and Oakley 2013; Canessa et al. 2015;
Bolam et al. 2019):

- **Sensitivity analysis** asks: *how strongly does parameter $\theta$
  move the predicted ecological outcome $Y(\theta)$ of a single focal
  trajectory?* Mathematically, it tracks $\partial Y / \partial \theta$.
- **Value of Information (EVPPI)** asks: *how much expected utility do
  we gain by learning $\theta$ before committing to a management action
  $a \in \mathcal{A}$?* Mathematically, EVPPI depends exclusively on
  **payoff differences** $Q(a_1, \theta) - Q(a_2, \theta)$ and only
  accrues when learning $\theta$ can **flip the optimal action**.

Consequently, three distinct **priority inversions** arise routinely in
conservation decision models:

1.  **Aleatory-vs-epistemic inversion (`:aleatory_vs_epistemic`)**: an
    irreducible aleatory weather or storm driver dominates outcome
    variance, yet has zero pre-decision research value (`EVPPI = 0`).
2.  **High-sensitivity, zero-VOI epistemic inversion
    (`:high_sens_zero_voi`)**: an epistemic parameter strongly shifts
    total abundance or carrying capacity across *all* candidate actions
    in parallel. Because the payoff curves never cross, learning it
    cannot change the optimal action (`EVPPI ≈ 0`).
3.  **Epistemic rank reversal (`:epistemic_rank_reversal`)**: a
    parameter with modest effect on baseline abundance directly governs
    the cost-effectiveness or intervention contrast between two top
    actions, giving it the highest EVPPI despite ranking near the bottom
    of global sensitivity.

Loading `DecisionAnalysis.jl` activates
`EcologicalSensitivityDecisionAnalysisExt`, providing
`compare_sensitivity_vs_voi` to diagnose all three inversions
automatically.

## A Three-Action Coastal Wetland Conservation Decision Problem

Consider a coastal wetland manager choosing among three mutually
exclusive actions:

- `:business_as_usual` (no active intervention, zero capital cost),
- `:targeted_restoration` (hydrological reconnection of degraded marsh),
- `:intensive_translocation` (assisted translocation of stress-tolerant
  foundation stock plus hydrological reconnection).

The net conservation payoff (in equivalent surviving breeding pairs, net
of management cost) depends on four reducible epistemic parameters
(`carrying_cap`, `transloc_gain`, `restor_cost`, `bg_mortality`) and one
irreducible aleatory variability driver (`storm_surge_v`):

- `storm_surge_v` (aleatory `:V`): large zero-mean interannual storm
  impact on observed abundance; irreducible before the decision
  (`EVPPI = 0`).
- `carrying_cap` (epistemic `:U`): large shared additive effect on
  habitat capacity across **all three actions identically** (parallel
  payoff curves $\implies$ huge sensitivity, zero VOI!).
- `transloc_gain` (epistemic `:U`): incremental net survival gain unique
  to `:intensive_translocation` (crosses zero near the prior mean
  $\implies$ drives the decision switch between restoration and
  translocation!).
- `restor_cost` (epistemic `:U`): net ecological opportunity /
  implementation cost borne by both active actions relative to business
  as usual.
- `bg_mortality` (epistemic `:U`): small shared background mortality
  shift.

``` julia
include("../_common.jl")
using DecisionAnalysis
using Distributions
using EcologicalSensitivity
using Plots
using Random
using Statistics
using Tables

rng = Xoshiro(2026)
n = 1600

# Epistemic parameters (U) and irreducible aleatory variability (V)
carrying_cap = rand(rng, Normal(0.0, 28.0), n)   # huge shared shift across all actions
bg_mortality = rand(rng, Normal(0.0, 4.5), n)    # small shared shift
transloc_gain = rand(rng, Normal(0.5, 9.0), n)   # flips restoration vs translocation
restor_cost = rand(rng, Normal(5.5, 5.5), n)     # flips BAU vs active restoration
storm_surge_v = rand(rng, Normal(0.0, 32.0), n)  # huge aleatory noise, zero VOI

# Expected payoffs per epistemic draw (integrating out zero-mean aleatory storm noise)
q_bau = 100.0 .+ carrying_cap .- bg_mortality
q_rest = 100.0 .+ carrying_cap .- bg_mortality .+ 6.0 .- restor_cost
q_trans = 100.0 .+ carrying_cap .- bg_mortality .+ 6.0 .- restor_cost .+ transloc_gain

# Observed focal ecological outcome under business-as-usual includes aleatory storm noise
y_focal = q_bau .+ storm_surge_v .+ 0.25 .* transloc_gain .- 0.15 .* restor_cost

u_draws = (;
    carrying_cap = carrying_cap,
    transloc_gain = transloc_gain,
    restor_cost = restor_cost,
    bg_mortality = bg_mortality,
)
belief = SampleBelief(u_draws)
Q = vcat(q_bau', q_rest', q_trans')
payoff = PayoffTable(
    [:business_as_usual, :targeted_restoration, :intensive_translocation],
    state_labels(belief),
    Q
)
prob = DecisionProblem(payoff, belief)

cmp = compare_sensitivity_vs_voi(
    prob, u_draws, y_focal;
    v_samples = (; storm_surge_v = storm_surge_v),
    voi_method = SplineRegression(; knots = :auto),
    rank_by = :shapley,
    shapley_method = :gaussian,
    rng = Xoshiro(2026)
)

md_table(
    [
        "Parameter", "Axis", "|Spearman|", "PRCC", "Shapley",
        "EVPPI", "EVPPI % EVPI", "Sens rank", "VOI rank", "Shift",
    ],
    [
        [
            r.parameter, r.dimension, r.abs_spearman, r.prcc, r.shapley,
            r.evppi, r.evppi_pct_of_evpi, r.sensitivity_rank, r.voi_rank, r.rank_shift,
        ] for r in cmp.rows
    ]
)
```

| Parameter | Axis | \|Spearman\| | PRCC | Shapley | EVPPI | EVPPI % EVPI | Sens rank | VOI rank | Shift |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `:transloc_gain` | `:U` | 0.056 | 0.209 | 0.004 | 3.447 | 74.7 | 4 | 1 | 3 |
| `:restor_cost` | `:U` | 0.005 | -0.076 | 0.0 | 1.6 | 34.671 | 5 | 2 | 3 |
| `:storm_surge_v` | `:V` | 0.724 | 0.954 | 0.556 | 0.0 | 0.0 | 1 | 3 | -2 |
| `:carrying_cap` | `:U` | 0.614 | 0.939 | 0.43 | 0.0 | 0.0 | 2 | 4 | -2 |
| `:bg_mortality` | `:U` | 0.09 | -0.361 | 0.01 | 0.0 | 0.0 | 3 | 5 | -2 |

Look at the headline numbers:

- Overall epistemic **EVPI** = 4.615 breeding-pair equivalents ($\pm$
  0.148).
- Rank correlation between sensitivity and VOI is **strongly negative**
  across every sensitivity metric:
  - Kendall $\tau_b(\text{Shapley}, \text{EVPPI}) =$ -0.598,
  - Kendall $\tau_b(|\text{PRCC}|, \text{EVPPI}) =$ -0.598,
  - Kendall $\tau_b(|\text{Spearman}|, \text{EVPPI}) =$ -0.598.
- `compare_sensitivity_vs_voi` explicitly flags **6 priority
  inversions** (`has_priority_inversion = true`)!

## Explicit Catalogue of Detected Priority Inversions

``` julia
md_table(
    ["Higher Sensitivity", "Higher VOI", "Inversion Kind", "Delta Shapley", "Delta EVPPI"],
    [
        [
            inv.higher_sensitivity, inv.higher_voi, inv.kind,
            inv.sens_diff, inv.evppi_diff,
        ] for inv in cmp.priority_inversions
    ]
)
```

| Higher Sensitivity | Higher VOI | Inversion Kind | Delta Shapley | Delta EVPPI |
|:---|---:|---:|---:|---:|
| `:storm_surge_v` | `:transloc_gain` | `:aleatory_vs_epistemic` | 0.552 | 3.447 |
| `:storm_surge_v` | `:restor_cost` | `:aleatory_vs_epistemic` | 0.556 | 1.6 |
| `:carrying_cap` | `:transloc_gain` | `:high_sens_zero_voi` | 0.426 | 3.447 |
| `:carrying_cap` | `:restor_cost` | `:high_sens_zero_voi` | 0.429 | 1.6 |
| `:bg_mortality` | `:transloc_gain` | `:high_sens_zero_voi` | 0.006 | 3.447 |
| `:bg_mortality` | `:restor_cost` | `:high_sens_zero_voi` | 0.01 | 1.6 |

Both `storm_surge_v` (rank 1 in sensitivity, `EVPPI = 0`) and
`carrying_cap` (rank 2 in sensitivity, `EVPPI ≈ 0`) outrank
`transloc_gain` and `restor_cost` by more than 40 percentage points of
variance share—yet `transloc_gain` and `restor_cost` together account
for nearly **100% of actionable research value**.

## Visualising the Mechanism: Sensitivity-vs-VOI Quadrant and Action Crossovers

The left panel maps every parameter in the
`(Shapley sensitivity, EVPPI % of EVPI)` plane: parameters in the
**bottom-right quadrant** are high-sensitivity traps (irreducible
variability or parallel-shift epistemic parameters), whereas parameters
in the **top-left quadrant** are true high-leverage research targets.
The right panel shows *why*: varying `carrying_cap` shifts all three
action payoffs in parallel (no crossover, zero VOI), whereas varying
`transloc_gain` crosses the optimal-action boundary right through the
center of the prior!

``` julia
# Panel 1: Sensitivity (Shapley) vs Epistemic EVPPI % of EVPI quadrant plot
sh_x = [r.shapley for r in cmp.rows]
voi_y = [r.evppi_pct_of_evpi for r in cmp.rows]
cols_pt = [r.dimension === :V ? :crimson : (r.evppi_pct_of_evpi > 10.0 ? :forestgreen : :darkorange) for r in cmp.rows]

p_quad = scatter(
    sh_x, voi_y;
    markersize = 9, color = cols_pt, legend = false,
    xlabel = "Global Sensitivity (Shapley share)",
    ylabel = "Research Value (EVPPI % of EVPI)",
    title = "Sensitivity vs VOI Inversions",
    xlims = (-0.05, maximum(sh_x) + 0.15), ylims = (-8.0, 92.0)
)
vline!(p_quad, [0.15]; linestyle = :dash, color = :gray, label = "")
hline!(p_quad, [15.0]; linestyle = :dash, color = :gray, label = "")
label_offsets = Dict(
    :transloc_gain => (0.03, 2.0, :left),
    :restor_cost => (0.03, 2.0, :left),
    :bg_mortality => (0.03, 4.5, :left),
    :carrying_cap => (-0.02, 7.5, :center),
    :storm_surge_v => (0.02, 18.0, :right),
)
for r in cmp.rows
    dx, dy, align = label_offsets[r.parameter]
    if r.parameter === :storm_surge_v
        plot!(
            p_quad, [r.shapley, r.shapley - 0.02], [r.evppi_pct_of_evpi + 2.5, dy - 3.5];
            color = :crimson, linewidth = 1, label = ""
        )
    end
    annotate!(
        p_quad, r.shapley + dx, r.evppi_pct_of_evpi + dy,
        text(String(r.parameter), 8, align)
    )
end

# Panel 2: Why carrying_cap has zero VOI (parallel) vs transloc_gain (crossing)
g_cap = collect(range(-60.0, 60.0; length = 100))
p_par = plot(
    g_cap, 100.0 .+ g_cap; color = :gray, label = "BAU",
    xlabel = "carrying_cap anomaly", ylabel = "Expected payoff",
    title = "High Sens., Zero VOI (Parallel)", legend = :topleft
)
plot!(p_par, g_cap, 100.5 .+ g_cap; color = :steelblue, linestyle = :dash, label = "Restoration")
plot!(p_par, g_cap, 101.0 .+ g_cap; color = :forestgreen, label = "Translocation")

g_tr = collect(range(-18.0, 18.0; length = 100))
p_crs = plot(
    g_tr, fill(100.0, length(g_tr)); color = :gray, label = "BAU",
    xlabel = "transloc_gain contrast", ylabel = "Expected payoff",
    title = "Low Sens., High VOI (Crossover)", legend = :topleft
)
plot!(p_crs, g_tr, fill(100.5, length(g_tr)); color = :steelblue, linestyle = :dash, label = "Restoration")
plot!(p_crs, g_tr, 100.5 .+ g_tr; color = :forestgreen, label = "Translocation")
vline!(p_crs, [0.0]; color = :crimson, linestyle = :dot, label = "Switch")

png_figure(plot(p_quad, p_par, p_crs; layout = (1, 3), size = (980, 350), right_margin = 6Plots.mm))
```

![](03_sensitivity_is_not_research_priority_files/figure-commonmark/cell-4-output-1.png)

### Takeaway for Ecological Decision Support

Global sensitivity analysis (`sobol_indices`, `morris_screening`,
`prcc`, `borgonovo_delta`, `shapley_effects`, `mc2d_sensitivity`) is
indispensable for **understanding model behaviour**, verifying code,
screening inactive parameters, and auditing reliance on non-empirical
proxies. It should **never** be equated with research prioritisation
without checking `compare_sensitivity_vs_voi`: whenever priority
inversions appear, funding field work by sensitivity rank spends scarce
conservation money reducing variance that cannot improve management
decisions.

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Bolam2019" class="csl-entry">
```

Bolam, Friederike C., Matthew J. Grainger, Kerrie L. Mengersen, et al.
2019. “Using the Value of Information to Improve Conservation Decision
Making.” *Biological Reviews* 94 (2): 629–47.
<https://doi.org/10.1111/brv.12471>.

```@raw html
</div>
```

```@raw html
<div id="ref-Canessa2015" class="csl-entry">
```

Canessa, Stefano, Gurutzeta Guillera-Arroita, José J. Lahoz-Monfort, et
al. 2015. “When Do We Need More Data? A Primer on Calculating the Value
of Information for Applied Ecologists.” *Methods in Ecology and
Evolution* 6 (10): 1219–28. <https://doi.org/10.1111/2041-210X.12423>.

```@raw html
</div>
```

```@raw html
<div id="ref-Strong2013" class="csl-entry">
```

Strong, Mark, and Jeremy E. Oakley. 2013. “An Efficient Method for
Computing Single-Parameter Partial Expected Value of Perfect
Information.” *Medical Decision Making* 33 (6): 755–66.
<https://doi.org/10.1177/0272989X12465123>.

```@raw html
</div>
```

```@raw html
</div>
```
