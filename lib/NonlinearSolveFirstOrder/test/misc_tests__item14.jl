using NonlinearSolveFirstOrder, SciMLBase, LinearAlgebra, StaticArrays, Test

@testset "$(name)" for (name, f, u0) in (
        ("singular Jacobian", (u, p) -> [u[1] + u[2] - 1, u[1] + u[2] - 2], [1.0e200, 1.0e200]),
        ("overflowing residual", (u, p) -> 1.0e200 .* u .- 1.0, [1.0e200]),
    )
    # The initial radius overflows to `Inf` together with the norm of the start
    sol = solve(NonlinearProblem(f, u0), TrustRegion())
    @test !SciMLBase.successful_retcode(sol)
end


const NFO = NonlinearSolveFirstOrder

# The public API only builds static immutable diagonals, so construct the cache directly.
@testset "immutable damping diagonal" begin
    @testset "$(nameof(typeof(diag)))" for diag in (
            range(2.0, 5.0; length = 3), range(2.0f0, 5.0f0; length = 3),
            LinRange(2.0, 5.0, 3), SVector(2.0, Inf, NaN),
        )
        T = eltype(diag)
        D = Diagonal(diag)
        f = NFO.LevenbergMarquardtDampingFunction(T(2), T(3), T(1.0e-8))
        cache = NFO.LevenbergMarquardtDampingCache(
            T(2), T(3), T(1.0e-8), T(4), T(5), D, nothing, T(5) .* D, f, T(0.5)
        )

        NFO.InternalAPI.reinit!(cache)

        @test typeof(cache.DᵀD) === typeof(D)
        @test cache.DᵀD.diag == fill(T(1.0e-8), 3)
        @test cache.J_damped == Diagonal(fill(T(0.5) * T(1.0e-8), 3))
        @test cache.λ == T(0.5)
        @test cache.λ_factor == T(2)
    end
end
