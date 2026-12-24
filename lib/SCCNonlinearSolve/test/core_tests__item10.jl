using SCCNonlinearSolve
include("setup_corerootfindtesting.jl")

using StaticArrays: SA

struct ReplacingLinearSystem end
SciMLBase.get_new_A_b(::ReplacingLinearSystem, f, p, A, b; kwargs...) = (p[1] .* one.(A), p[2] .* one.(b))

@testset "$(nameof(typeof(A))), $container, $driver" for (A, b) in
        (([1.0;;], [1.0]), (SA[1.0;;], SA[1.0])),
        container in (Tuple, collect), driver in (:solve, :solve!, :step!)

    f = SciMLBase.SymbolicLinearInterface(;
        update_Ab = nothing, sys = ReplacingLinearSystem(), observed = nothing, metadata = nothing
    )
    p = [2.0, 4.0]
    block = LinearProblem{false}(A, b, p; u0 = zero(b), f)
    prob = SciMLBase.SCCNonlinearProblem(container((block,)), (Returns(nothing),), p, true)
    alg = SCCNonlinearSolve.SCCAlg(nlalg = nothing, linalg = nothing)
    sol = if driver === :solve
        solve(prob, alg)
    else
        cache = init(prob, alg)
        driver === :step! && step!(cache)
        solve!(cache)
    end
    @test sol.u ≈ [2.0]
    # `2u - 4` with the refreshed coefficients; the original ones would give `u - 1 = 1`.
    @test sol.resid ≈ [0.0] atol = 1.0e-12
end
