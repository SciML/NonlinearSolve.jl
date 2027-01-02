using NonlinearSolve
using SciMLBase
import NonlinearSolveBase

step_drive!(cache) = while NonlinearSolveBase.not_terminated(cache)
    SciMLBase.step!(cache)
end

f(u, p) = u .^ 2 .- p

@testset "step!-driven polyalgorithm cache survives reinit! ($(nameof(typeof(alg))))" for alg in (
        RobustMultiNewton(), FastShortcutNonlinearPolyalg(),
    )
    prob = NonlinearProblem(f, [1.0], 4.0)
    cache = init(prob, alg)

    step_drive!(cache)
    @test SciMLBase.successful_retcode(cache.retcode)
    @test NonlinearSolveBase.get_u(cache) ≈ [2.0] atol = 1.0e-6

    SciMLBase.reinit!(cache, [1.0]; p = 9.0)
    @test NonlinearSolveBase.not_terminated(cache)
    @test cache.retcode == SciMLBase.ReturnCode.Default
    step_drive!(cache)
    @test SciMLBase.successful_retcode(cache.retcode)
    @test NonlinearSolveBase.get_u(cache) ≈ [3.0] atol = 1.0e-6
    @test NonlinearSolveBase.get_fu(cache) ≈ [0.0] atol = 1.0e-6
end

@testset "view-initialized stepping cache accepts dense warm start" begin
    function residual!(r, u, p)
        r .= u .- p
        return nothing
    end
    f_view = NonlinearFunction{true, SciMLBase.FullSpecialize}(residual!)
    u0 = view([0.0, 1.0, 1.0, 0.0], 2:3)
    cache = init(
        NonlinearProblem(f_view, u0, 2.0), nothing;
        alias = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = false)
    )
    reinit!(cache, [2.5, 2.5]; p = 3.0)
    rc = NonlinearSolveBase.solve_cache!(cache)
    @test rc == SciMLBase.ReturnCode.Success
    @test NonlinearSolveBase.get_u(cache) ≈ [3.0, 3.0] atol = 1.0e-8
    @test NonlinearSolveBase.get_fu(cache) ≈ [0.0, 0.0] atol = 1.0e-8
end

function _measure_view_reinit_allocs(cache, warm_view, p)
    reinit!(cache, warm_view; p)
    return minimum(@allocated(reinit!(cache, warm_view; p)) for _ in 1:5)
end

@testset "view-backed warm start on DFSane ladder does not allocate (n = $n)" for n in (
        100_000, 1_000_000,
    )
    function residual!(r, u, p)
        r .= u .- p
        return nothing
    end
    f_large = NonlinearFunction{true, SciMLBase.FullSpecialize}(residual!)
    cache = init(
        NonlinearProblem(f_large, ones(n), 2.0),
        NonlinearSolvePolyAlgorithm((DFSane(),));
        alias = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = false)
    )
    saved = fill(1.5, n + 2)
    warm_view = view(saved, 2:(n + 1))
    reinit!(cache, warm_view; p = 3.0)
    sol = solve!(cache)
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test sol.u[1] ≈ 3.0 atol = 1.0e-8
    @test sol.resid[1] ≈ 0.0 atol = 1.0e-8

    allocs = _measure_view_reinit_allocs(cache, warm_view, 3.0)
    @test allocs == 0
end
