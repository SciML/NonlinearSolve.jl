using SimpleNonlinearSolve
include("setup_rootfindtestsnippet.jl")

@testset "$(nameof(typeof(alg)))" for alg in (
        SimpleBroyden(),
        SimpleKlement(),
        SimpleDFSane(),
        SimpleLimitedMemoryBroyden(),
        SimpleBroyden(; linesearch = LiFukushimaLineSearch(; nan_maxiters = nothing)),
        SimpleLimitedMemoryBroyden(;
            linesearch = LiFukushimaLineSearch(; nan_maxiters = nothing)
        ),
    )
    @testset "[OOP] u0: $(typeof(u0))" for u0 in ([1.0, 1.0], @SVector[1.0, 1.0], 1.0)
        sol = run_nlsolve_oop(quadratic_f, u0; solver = alg)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(abs, quadratic_f(sol.u, 2.0)) < 1.0e-9
    end

    @testset "[IIP] u0: $(typeof(u0))" for u0 in ([1.0, 1.0],)
        sol = run_nlsolve_iip(quadratic_f!, u0; solver = alg)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(abs, quadratic_f(sol.u, 2.0)) < 1.0e-9
    end

    @testset "Termination Condition: $(nameof(typeof(termination_condition))) u0: $(nameof(typeof(u0)))" for termination_condition in
            TERMINATION_CONDITIONS,
            u0 in (1.0, [1.0, 1.0], @SVector[1.0, 1.0])

        probN = NonlinearProblem(quadratic_f, u0, 2.0)
        @test all(solve(probN, alg; termination_condition).u .≈ sqrt(2.0))
    end
end

@testset "SimpleBroyden accepts a rational step with constant residual" begin
    resid = [0, 1 // 100]
    prob = NonlinearProblem((u, p) -> copy(resid), [1 // 1, 1 // 1])
    sol = solve(prob, SimpleBroyden(; alpha = 1 // 1); abstol = 0.1, reltol = 0.1)
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test sol.u == [1, 99 // 100]
    @test sol.resid == resid
end

@testset "SimpleBroyden real dense updates allocate nothing per iteration" begin
    prob = NonlinearProblem(quadratic_f!, ones(128), 2.0)
    for maxiters in (2, 5)
        @test solve(prob, SimpleBroyden(); maxiters).retcode == ReturnCode.MaxIters
    end
    short = @allocated solve(prob, SimpleBroyden(); maxiters = 2)
    long = @allocated solve(prob, SimpleBroyden(); maxiters = 5)
    @test long == short
end

@testset "$(nameof(typeof(alg))) default alpha with complex states" for alg in (
        SimpleBroyden(), SimpleLimitedMemoryBroyden(),
    )
    prob = NonlinearProblem(quadratic_f, ComplexF64[1 + 0.5im, 0.5 + 1im], 2im)
    sol = solve(prob, alg)
    @test sol.retcode == ReturnCode.Success
    @test maximum(abs, quadratic_f(sol.u, 2im)) < 1.0e-9
end

@testset "SimpleLimitedMemoryBroyden static asymmetric start" begin
    f(u, p) = u .* u .- p
    u0 = @SVector[0.99, 1.01, 0.98, 1.02]
    for tol in (1.0e-3, 1.0e-5, 1.0e-7, 1.0e-9, 1.0e-11)
        sol = solve(
            NonlinearProblem(f, u0, 4.0), SimpleLimitedMemoryBroyden();
            abstol = tol, reltol = tol
        )
        @test SciMLBase.successful_retcode(sol)
        @test all(isfinite, sol.u)
        @test maximum(abs, f(sol.u, 4.0)) ≤ tol
    end
end

@testset "SimpleLimitedMemoryBroyden static sine threshold=2" begin
    f(u, p) = sin.(u) .- p
    u0 = @SVector[
        1.5931459992967048, 0.5629489409468937,
        1.5867473814408304, 0.31593019059258665,
    ]
    for u in (u0, Vector(u0))
        sol = solve(
            NonlinearProblem{false}(f, u, 0.2),
            SimpleLimitedMemoryBroyden(; threshold = 2);
            abstol = 1.0e-8, maxiters = 1000
        )
        @test SciMLBase.successful_retcode(sol)
        @test all(isfinite, sol.u)
        @test maximum(abs, f(sol.u, 0.2)) ≤ 1.0e-8
    end
end
