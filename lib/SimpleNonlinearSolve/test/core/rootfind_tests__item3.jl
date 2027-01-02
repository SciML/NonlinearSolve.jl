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

    @testset "verbose = $verbose, Termination Condition: $(nameof(typeof(termination_condition)))" for verbose in
            (true, false),
            termination_condition in TERMINATION_CONDITIONS

        probN = NonlinearProblem(quadratic_f, @SVector[1.0, 1.0], 2.0)
        @test all(solve(probN, alg; termination_condition, verbose).u .≈ sqrt(2.0))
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

@testset "Limited-memory Broyden rollover" begin
    f(u, p) = sin.(u) .- p
    u0 = @SVector[
        1.5931459992967048, 0.5629489409468937,
        1.5867473814408304, 0.31593019059258665,
    ]
    function rollover_reference(x)
        U = zeros(4, 2)
        V = zeros(4, 2)
        H = Matrix{Float64}(I, 4, 4)
        xs = [copy(x)]
        s = -f(x, 0.2)
        for k in 1:4
            xn = x + s
            push!(xs, copy(xn))
            y = f(xn, 0.2) - f(x, 0.2)
            slot = mod1(k, 2)
            if k > 2
                H -= U[:, slot] * V[:, slot]'
            end
            v = H' * s
            u = (s - H * y) / dot(v, y)
            U[:, slot] = u
            V[:, slot] = v
            H += u * v'
            @test H * y ≈ s
            x = xn
            s = -H * f(x, 0.2)
        end
        return xs
    end
    expected = rollover_reference(Vector(u0))
    @testset "rollover against dense Broyden" begin
        for u in (u0, Vector(u0))
            h = Vector{Float64}[]
            g(x, p) = (push!(h, Vector(x)); f(x, p))
            solve(
                NonlinearProblem{false}(g, u, 0.2),
                SimpleLimitedMemoryBroyden(; threshold = 2, alpha = 1.0);
                abstol = 1.0e-8, maxiters = 1000
            )
            for k in 1:5
                @test h[k] ≈ expected[k]
            end
            @test length(h) ≤ 1001
        end
    end
end

@testset "Limited-memory Broyden alpha and line search" begin
    f(u, p) = u .* u .- p
    f!(du, u, p) = (@. du = u * u - p)
    u0 = @SVector[0.99, 1.01, 0.98, 1.02]
    for alpha in (nothing, 0.5, 1.0, 2.0),
            linesearch in (nothing, LiFukushimaLineSearch(; nan_maxiters = nothing)),
            mode in (:static, :oop, :iip)
        u = mode == :static ? u0 : Vector(u0)
        prob = mode == :iip ? NonlinearProblem{true}(f!, u, 2.0) :
            NonlinearProblem{false}(f, u, 2.0)
        sol = solve(
            prob, SimpleLimitedMemoryBroyden(; threshold = 2, alpha, linesearch);
            abstol = 1.0e-8, maxiters = 1000
        )
        @test SciMLBase.successful_retcode(sol)
        @test all(isfinite, sol.u)
        @test maximum(abs, f(sol.u, 2.0)) ≤ 1.0e-8
    end
end

@testset "Limited-memory Broyden uses accepted line-search steps" begin
    for u in (@SVector([2.0, 3.0, 4.0, 5.0]), [2.0, 3.0, 4.0, 5.0])
        history = Vector{Float64}[]
        f(x, p) = (push!(history, Vector(x)); x .- p)
        linesearch = LiFukushimaLineSearch(;
            lambda_0 = 0.5, rho = 0.0, nan_maxiters = nothing
        )
        sol = solve(
            NonlinearProblem{false}(f, u, 1.0),
            SimpleLimitedMemoryBroyden(; threshold = 2, alpha = 1.0, linesearch);
            abstol = 1.0e-8, maxiters = 100
        )
        @test count(==([1.25, 1.5, 1.75, 2.0]), history) ≥ 2
        @test maximum(abs, sol.u .- 1.0) ≤ 1.0e-8
    end
end
