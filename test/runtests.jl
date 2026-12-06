using Distributions
using EcologicalInterfaces
using EcologicalSensitivity
using LinearAlgebra
using Random
using Statistics
using Tables
using Test

@testset "EcologicalSensitivity" begin
    # Must run BEFORE loading weak-dependency companion packages so
    # MissingSensitivityExtensionError stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using DecisionAnalysis: DecisionAnalysis
    using ExpertElicitation: ExpertElicitation
    using ModelProvenance: ModelProvenance
    using ResilienceCore: ResilienceCore

    include("test_sobol.jl")
    include("test_screening_and_rank.jl")
    include("test_shapley.jl")
    include("test_vuc.jl")
    include("test_extensions.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
