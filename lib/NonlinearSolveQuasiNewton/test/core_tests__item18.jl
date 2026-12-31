using NonlinearSolveQuasiNewton, LinearSolve, SciMLBase, StaticArrays, Test
using LinearAlgebra: Diagonal
using SparseArrays: SparseMatrixCSC, sparsevec

f(u, p) = u .* u .- p

@testset "Initial and reset steps with non-unit alpha" begin
    for (u0, rule, jacobian_type) in (
            (Float32[1, 1], Val(:good_broyden), Matrix{Float32}),
            (SA_F32[1, 1], Val(:good_broyden), SMatrix{2, 2, Float32, 4}),
            (Float32[1, 1], Val(:diagonal), Diagonal{Float32, Vector{Float32}}),
        )
        alg = Broyden(; alpha = 2.0f0, update_rule = rule)
        prob = NonlinearProblem(f, u0, 2.0f0)
        cache = init(prob, alg)
        if jacobian_type <: Union{Matrix, SMatrix}
            @test cache.linsolve_workspace isa NonlinearSolveQuasiNewton.DirectIdentityInverse
        end
        SciMLBase.step!(cache)
        @test cache.u ≈ fill(1.5f0, 2)
        @test cache.J isa jacobian_type
        old_u = copy(cache.u)
        SciMLBase.step!(cache; recompute_jacobian = true)
        @test cache.u ≈ old_u .- f(old_u, 2.0f0) ./ 2.0f0
        @test SciMLBase.successful_retcode(solve!(cache))

        reinit!(cache; u0, p = 3.0f0)
        SciMLBase.step!(cache)
        @test cache.u ≈ fill(2.0f0, 2)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ fill(sqrt(3.0f0), 2)
    end
end

@testset "Sparse state uses a dense inverse" begin
    u0 = sparsevec([1.0, 1.0])
    p = sparsevec([2.0, 3.0])
    cache = init(NonlinearProblem(f, u0, p), Broyden(; alpha = 2.0))
    SciMLBase.step!(cache)
    @test !(cache.J isa SparseMatrixCSC)
    @test cache.u ≈ u0 .- f(u0, p) ./ 2
    old_u = copy(cache.u)
    SciMLBase.step!(cache; recompute_jacobian = true)
    @test !(cache.J isa SparseMatrixCSC)
    @test cache.u ≈ old_u .- f(old_u, p) ./ 2
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ sqrt.(p)
end

@testset "Default alpha, zero alpha, and explicit inverse solver" begin
    u0 = [1.0, 1.0]
    prob = NonlinearProblem(f, u0, 2.0)
    sol = solve(prob, Broyden())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ fill(sqrt(2.0), 2)

    zero_seed = init(prob, Broyden(; alpha = 0.0))
    SciMLBase.step!(zero_seed)
    @test zero_seed.u == u0
    @test iszero(zero_seed.J)

    explicit = init(prob, Broyden(; alpha = 2.0, linsolve = LUFactorization()))
    @test explicit.linsolve_workspace.lincache.lincache.alg isa LUFactorization
    sol = solve!(explicit)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ fill(sqrt(2.0), 2)
end

@testset "Empty and nonsquare seeds" begin
    cache = init(NonlinearProblem(f, [1.0, 1.0], 2.0), Broyden())
    empty_seed = zeros(0, 0)
    workspace, seed = NonlinearSolveQuasiNewton.inverse_jacobian_workspace(
        cache.initialization_cache, empty_seed, nothing
    )
    @test NonlinearSolveQuasiNewton.invert_initialized_jacobian!(workspace, seed) === empty_seed
    @test_throws DimensionMismatch NonlinearSolveQuasiNewton.inverse_jacobian_workspace(
        cache.initialization_cache, zeros(2, 3), nothing
    )
end
