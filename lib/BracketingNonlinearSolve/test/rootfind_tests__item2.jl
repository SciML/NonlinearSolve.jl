using BracketingNonlinearSolve
include("setup_rootfindingtestsnippet.jl")

prob = IntervalNonlinearProblem(quadratic_f, (1.0, 20.0), 2.0)
ϵ = eps(Float64) # least possible tol for all methods

@testset for alg in (Alefeld(), Bisection(), Falsi(), ITP(), Muller())
    @testset for abstol in [0.1, 0.01, 0.001, 0.0001, 1.0e-5, 1.0e-6]
        sol = solve(prob, alg; abstol)
        result_tol = abs(sol.u - sqrt(2))
        @test result_tol < abstol
        # test that the solution is not calculated upto max precision
        @test result_tol > ϵ
    end
end

@testset for alg in (Brent(), Ridder(), ModAB(), nothing)
    # These solvers converge rapidly so as we lower tolerance below 0.01, it
    # converges with max precision to the solution
    @testset for abstol in [0.1]
        sol = solve(prob, alg; abstol)
        result_tol = abs(sol.u - sqrt(2))
        @test result_tol < abstol
        # test that the solution is not calculated upto max precision
        @test result_tol > ϵ
    end
end

@testset "Alefeld honors abstol (#1315)" begin
    abstol_loose = 1.0e-3
    abstol_tight = 1.0e-12
    nfe_loose = Ref(0)
    nfe_tight = Ref(0)
    f_loose = (u, p) -> (nfe_loose[] += 1; u * u - p)
    f_tight = (u, p) -> (nfe_tight[] += 1; u * u - p)

    sol_loose = solve(
        IntervalNonlinearProblem(f_loose, (1.0, 20.0), 2.0), Alefeld();
        abstol = abstol_loose
    )
    sol_tight = solve(
        IntervalNonlinearProblem(f_tight, (1.0, 20.0), 2.0), Alefeld();
        abstol = abstol_tight
    )

    half_loose = abs(sol_loose.right - sol_loose.left) / 2
    @test sol_loose.retcode == ReturnCode.Success
    @test half_loose < abstol_loose
    @test sol_loose.left ≤ sqrt(2) ≤ sol_loose.right
    @test nfe_loose[] < nfe_tight[]
end

function itp_solve_allocs(prob, alg; kwargs...)
    solve(prob, alg; kwargs...)
    return @allocated solve(prob, alg; kwargs...)
end

@testset "ITP Float32 working precision" begin
    prob32 = IntervalNonlinearProblem(quadratic_f, (0.0f0, 2.0f0), 2.0f0)
    sol = solve(prob32, ITP())
    @test sol.retcode == ReturnCode.Success
    @test sol.u isa Float32
    @test sol.resid isa Float32
    @test abs(sol.u - sqrt(prob32.p)) < 3.0f-6
    @test itp_solve_allocs(prob32, ITP()) == 0

    abstol = sqrt(eps(Float32))
    sol = solve(prob32, ITP(); abstol)
    @test sol.retcode == ReturnCode.Success
    @test sol.u isa Float32
    @test sol.resid isa Float32
    @test abs(sol.u - sqrt(prob32.p)) < abstol
    @test itp_solve_allocs(prob32, ITP(); abstol) == 0

    @test solve(prob32, ITP(; scaled_k1 = 0.2); abstol).u isa Float64
    @test solve(prob32, ITP(; k2 = 1.8); abstol).u isa Float64
    @test_throws ErrorException ITP(; scaled_k1 = -0.2f0)

    endpoint = solve(IntervalNonlinearProblem(quadratic_f, (0.0f0, 2.0f0), 0.0f0), ITP())
    @test endpoint.retcode == ReturnCode.ExactSolutionLeft
    @test endpoint.u === endpoint.resid === 0.0f0
end
