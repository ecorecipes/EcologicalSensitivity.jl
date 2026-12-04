# Exception hierarchy for EcologicalSensitivity.jl.

"""
    EcologicalSensitivityError <: Exception

Abstract supertype for all domain and configuration errors thrown by
`EcologicalSensitivity.jl`.
"""
abstract type EcologicalSensitivityError <: Exception end

"""
    SensitivityValidationError(msg::AbstractString)

Thrown when an input design, sample matrix, distribution specification, or estimator
parameter violates domain or dimensional requirements.
"""
struct SensitivityValidationError <: EcologicalSensitivityError
    msg::String
    SensitivityValidationError(msg::AbstractString) = new(String(msg))
end

function Base.showerror(io::IO, e::SensitivityValidationError)
    print(io, "SensitivityValidationError: ", e.msg)
    return nothing
end

"""
    MissingSensitivityExtensionError(fn::Symbol, pkg::Symbol)

Thrown when an optional extension entry point `fn` is invoked before its weak-dependency
companion package `pkg` has been loaded with `using`.
"""
struct MissingSensitivityExtensionError <: EcologicalSensitivityError
    fn::Symbol
    pkg::Symbol
end

function Base.showerror(io::IO, e::MissingSensitivityExtensionError)
    print(
        io,
        "MissingSensitivityExtensionError: `", e.fn,
        "` requires the optional extension for `", e.pkg,
        ".jl`. Load it first with `using ", e.pkg, "`."
    )
    return nothing
end
