using JET: JET

@testset "JET static analysis" begin
    JET.test_package(
        EcologicalSensitivity; target_modules = (EcologicalSensitivity,),
        toplevel_logger = nothing
    )
end
