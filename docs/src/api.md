# API Reference

```@meta
CurrentModule = EcologicalSensitivity
```

## Module Overview

```@docs
EcologicalSensitivity
```

## Exceptions

```@docs
EcologicalSensitivityError
SensitivityValidationError
MissingSensitivityExtensionError
```

## Quasi-Monte Carlo Sobol, Saltelli, and Jansen Sensitivity

```@docs
sobol_sequence
SaltelliDesign
saltelli_matrices
SobolResult
sobol_indices
ishigami
ishigami_exact
sobol_g
sobol_g_exact
```

## Screening, Rank, and Moment-Independent Sensitivity

```@docs
spearman_cor
kendall_tau
MorrisDesign
morris_trajectories
MorrisResult
morris_screening
PRCCResult
prcc
BorgonovoResult
borgonovo_delta
```

## Shapley Effects for Correlated Inputs

```@docs
ShapleyResult
linear_gaussian_shapley
gaussian_conditional_sampler
shapley_effects
shapley_effects_from_samples
```

## Three-Axis ($V, U, C$) Variance and Shapley Decomposition

```@docs
ThreeAxisDecompositionResult
vuc_decomposition
vuc_table
```

## Weak-Dependency Extensions

### ExpertElicitation.jl (Second-Order $V$-vs-$U$ Sensitivity)

```@docs
MC2DSensitivityResult
mc2d_sensitivity
```

### DecisionAnalysis.jl (Sensitivity vs Value of Information & Decision-Flip Attribution)

```@docs
PriorityInversion
SensitivityVOIRow
SensitivityVOIComparison
compare_sensitivity_vs_voi
DecisionFlipAttribution
decision_flip_attribution
```

### ModelProvenance.jl (Evidence-Graded Sensitivity Audits)

```@docs
ProvenanceSensitivityRow
ProvenanceSensitivityAudit
provenance_bounds
provenance_sensitivity_audit
```

### ResilienceCore.jl (Resilience Sensitivity and Ledger Recording)

```@docs
resilience_sensitivity
record_sensitivity!
```
