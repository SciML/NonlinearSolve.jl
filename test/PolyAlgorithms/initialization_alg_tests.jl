using ADTypes, NonlinearSolve, SciMLBase, Test
using NonlinearSolve: NonlinearSolveBase

# The intersections of the circle u₁² + u₂² = 2 with the line u₁ = u₂ are ±(1, 1). From the
# guess (1, 0.2), Newton converges to (1, 1) and Broyden to (-1, -1).
circle(u, p) = [u[1]^2 + u[2]^2 - 2, u[1] - u[2]]
const GUESS = [1.0, 0.2]

@testset "Small initialization problems start from Newton" begin
    @test solve(NonlinearProblem(circle, GUESS), Broyden()).u ≈ [-1.0, -1.0]
    @test solve(NonlinearProblem(circle, GUESS)).u ≈ [1.0, 1.0]

    initprob = NonlinearProblem(circle, GUESS)
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- p; initialization_data)
    @test init(NonlinearProblem(f, zeros(2), [3.0, 4.0]), NewtonRaphson()).u ≈ [1.0, 1.0]
end

@testset "Large initialization problems keep the quasi-Newton start" begin
    alg(n) = NonlinearSolveBase.initialization_alg(
        NonlinearProblem((u, p) -> u .- 1, zeros(n)), AutoForwardDiff()
    )
    @test alg(25).start_index == 3
    @test alg(26).start_index == 1
end

@testset "The solver's `autodiff` reaches the initialization" begin
    float64_only(u::Vector{Float64}, p) = u .- 2
    initprob = NonlinearProblem(float64_only, [0.0])
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- 3; initialization_data)
    alg = NewtonRaphson(; autodiff = AutoFiniteDiff())
    @test init(NonlinearProblem(f, [0.0]), alg).u ≈ [2.0]
end
