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

@testset "SimpleLimitedMemoryBroyden static update history" begin
    u0 = @SVector[
        1.5931459992967048, 0.5629489409468937,
        1.5867473814408304, 0.31593019059258665,
    ]
    histories = Vector{Vector{Vector{Float64}}}()
    for u in (u0, Vector(u0))
        history = Vector{Float64}[]
        f(x, p) = (push!(history, Vector(x)); sin.(x) .- p)
        solve(
            NonlinearProblem{false}(f, u, 0.2),
            SimpleLimitedMemoryBroyden(; threshold = 2, alpha = 1.0);
            abstol = 1.0e-8, maxiters = 1000
        )
        push!(histories, history)
    end
    for i in 1:5
        @test histories[1][i] ≈ histories[2][i]
    end
end

@testset "SimpleLimitedMemoryBroyden static initialization inference" begin
    f(u, p) = u .* u .- p
    x = @SVector[1.0f0, 1.0f0]
    prob = convert(SciMLBase.ImmutableNonlinearProblem, NonlinearProblem{false}(f, x, 2.0f0))
    fx = f(x, 2.0f0)
    U, Vᵀ = SimpleNonlinearSolve.init_low_rank_jacobian(x, fx, Val(2))
    result = @inferred SimpleNonlinearSolve.internal_unrolled_lbroyden_initial_iterations(
        prob, x, fx, -fx, 1.0f-6, U, Vᵀ, Val(2), nothing, 1.0f0
    )
    @test result[1] isa Bool
end
