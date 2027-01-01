using Test, NonlinearSolveBase, SciMLBase

@testset "SafeBest objective ranking" begin
    s = 2.0f0^-40
    reltol = 2.0f0^-12
    f(x) = s * (x / s - 1 + (x / s)^2 / 256)
    u0, u1 = 0.0f0, s
    r0, r1 = f(u0), f(u1)
    prob = NonlinearProblem((u, p) -> f(u), u0)
    for norm in (abs, x -> 2abs(x))
        objective(r, u) = norm(r) / (norm(r + u) + eps(reltol))
        @test objective(r0, u0) > reltol
        @test objective(r1, u1) ≤ reltol
        mode = NonlinearSolveBase.RelNormSafeBestTerminationMode(norm)
        cache = init(prob, mode, r0, u0, r0; abstol = 0.0f0, reltol)
        for reset in (false, true)
            reset && reinit!(cache, r0, u0, r0; abstol = 0.0f0, reltol)
            @test cache(r1, u1, u0, r1)
            u, r, retcode = NonlinearSolveBase.termination_condition_result(
                cache, u1, r1, ReturnCode.Terminated
            )
            @test u == u1
            @test r == f(u)
            @test objective(r, u) ≤ reltol
            @test retcode == ReturnCode.Success
        end
        abs_mode = NonlinearSolveBase.AbsNormSafeBestTerminationMode(norm)
        abs_cache = init(prob, abs_mode, r0, u0, r0; abstol = norm(r1), reltol)
        @test abs_cache(r1, u1, u0, r1)
        @test NonlinearSolveBase.termination_condition_result(
            abs_cache, u1, r1, ReturnCode.Terminated
        ) == (u1, r1, ReturnCode.Success)
    end
end
