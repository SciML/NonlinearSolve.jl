using ADTypes, NonlinearSolve, SciMLBase, Test
using NonlinearSolve: NonlinearSolveBase

circle(u, p) = [u[1]^2 + u[2]^2 - 2, u[1] - u[2]]
circle_jac(u, p) = [2 * u[1] 2 * u[2]; 1.0 -1.0]
const GUESS = [1.0, 0.2]

@testset "Default initialization stays derivative-free without a Jacobian" begin
    float64_only(u::Vector{Float64}, p) = u .- 2
    initprob = NonlinearProblem(float64_only, [0.0])
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- 7; initialization_data)
    prob = NonlinearProblem(f, [0.0])

    for autodiff in (AutoForwardDiff(), AutoFiniteDiff())
        alg = NewtonRaphson(; autodiff)
        cache = init(prob, alg)
        @test cache.u ≈ [2.0]
        sol = solve(prob, alg)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [7.0]
    end

    for n in (1, 25, 26)
        alg = NonlinearSolveBase.initialization_alg(
            NonlinearProblem((u, p) -> u .- 1, zeros(n)), AutoFiniteDiff()
        )
        @test alg.start_index == 1
        @test alg.algs[3].autodiff == AutoFiniteDiff()
    end

    cplx_alg = NonlinearSolveBase.initialization_alg(
        NonlinearProblem((u, p) -> u .- 1, zeros(ComplexF64, 2)), AutoForwardDiff()
    )
    @test length(cplx_alg.algs) == 3
    @test cplx_alg.start_index == 1
end

@testset "Stationary initial guess recovers via derivative-free fallback" begin
    cubic(u, p) = [u[1]^3 - 1]
    cubic_jac(u, p) = [3 * u[1]^2;;]
    for fn in (cubic, NonlinearFunction(cubic; jac = cubic_jac))
        initprob = NonlinearProblem(fn, [0.0])
        initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
        f = NonlinearFunction((u, p) -> u .- 7; initialization_data)
        prob = NonlinearProblem(f, [0.0])

        cache = init(prob, NewtonRaphson())
        @test cache.retcode !== ReturnCode.InitialFailure
        @test cache.u ≈ [1.0]
        @test abs(only(cubic(cache.u, nothing))) < 1.0e-6

        sol = solve(prob, NewtonRaphson())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [7.0]
    end
end

@testset "Two-root circle initialization routes" begin
    @test solve(NonlinearProblem(circle, GUESS), Broyden()).u ≈ [-1.0, -1.0]
    @test solve(NonlinearProblem(circle, GUESS), NewtonRaphson()).u ≈ [1.0, 1.0]

    initprob = NonlinearProblem(circle, GUESS)
    initdata = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    prob = NonlinearProblem(NonlinearFunction((u, p) -> u .- p; initialization_data = initdata), zeros(2), [3.0, 4.0])
    @test init(prob, NewtonRaphson()).u ≈ [-1.0, -1.0]

    explicit = SciMLBase.OverrideInit(; nlsolve = NewtonRaphson())
    @test init(prob, NewtonRaphson(); initializealg = explicit).u ≈ [1.0, 1.0]
    @test solve(prob, NewtonRaphson(); initializealg = explicit).u ≈ [3.0, 4.0]

    jac_initprob = NonlinearProblem(NonlinearFunction(circle; jac = circle_jac), GUESS)
    jac_initdata = SciMLBase.OverrideInitData(jac_initprob, nothing, sol -> sol.u, nothing)
    jac_prob = NonlinearProblem(
        NonlinearFunction((u, p) -> u .- p; initialization_data = jac_initdata), zeros(2), [3.0, 4.0]
    )
    @test init(jac_prob, NewtonRaphson()).u ≈ [1.0, 1.0]
    @test solve(jac_prob, NewtonRaphson()).u ≈ [3.0, 4.0]
end
