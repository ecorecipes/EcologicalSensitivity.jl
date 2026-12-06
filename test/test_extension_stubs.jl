@testset "weak-dependency extension stubs (unloaded)" begin
    for (fn, pkg, thunk) in (
            (:mc2d_sensitivity, :ExpertElicitation, () -> mc2d_sensitivity(nothing, (;), (;))),
            (
                :compare_sensitivity_vs_voi, :DecisionAnalysis,
                () -> compare_sensitivity_vs_voi(nothing, zeros(10, 2), zeros(10)),
            ),
            (
                :decision_flip_attribution, :DecisionAnalysis,
                () -> decision_flip_attribution(nothing, [0.5, 0.5]),
            ),
            (:provenance_bounds, :ModelProvenance, () -> provenance_bounds(nothing)),
            (
                :provenance_sensitivity_audit, :ModelProvenance,
                () -> provenance_sensitivity_audit(nothing, nothing),
            ),
            (
                :resilience_sensitivity, :ResilienceCore,
                () -> resilience_sensitivity(x -> x, [(0.0, 1.0)]),
            ),
            (
                :record_sensitivity!, :ResilienceCore,
                () -> record_sensitivity!(nothing, nothing),
            ),
        )
        err = try
            thunk()
            nothing
        catch e
            e
        end
        @test err isa MissingSensitivityExtensionError
        @test err isa EcologicalSensitivityError
        @test err.fn === fn
        @test err.pkg === pkg
        msg = sprint(showerror, err)
        @test occursin(String(fn), msg)
        @test occursin(String(pkg), msg)
    end
end
