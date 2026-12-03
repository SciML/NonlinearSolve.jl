using NonlinearSolveBase
using SciMLBase
using ADTypes: AutoForwardDiff
using ArrayInterface
using ForwardDiff
using JLArrays
using LinearAlgebra: I
using Test

struct SlowScalarVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::SlowScalarVector) = size(x.data)
Base.getindex(x::SlowScalarVector, i::Int) = x.data[i]
Base.setindex!(x::SlowScalarVector, v, i::Int) = setindex!(x.data, v, i)
ArrayInterface.fast_scalar_indexing(::Type{<:SlowScalarVector}) = false

struct DenseJacobianAlgorithm <: NonlinearSolveBase.AbstractNonlinearSolveAlgorithm end
NonlinearSolveBase.concrete_jac(::DenseJacobianAlgorithm) = true

coupled(u, p) = u .^ 2 .+ sum(u) .- p
coupled!(du, u, p) = (du .= u .^ 2 .+ sum(u) .- p; nothing)

u = SlowScalarVector([1.0, 3.0])
@testset "$(nameof(f)), autodiff = $(ad)" for f in (coupled, coupled!),
        ad in (nothing, AutoForwardDiff())

    prob = NonlinearProblem(f, u, 1.0)
    backend = NonlinearSolveBase.select_jacobian_autodiff(prob, ad)
    @test backend isa AutoForwardDiff
    cache = NonlinearSolveBase.construct_jacobian_cache(
        prob, DenseJacobianAlgorithm(), prob.f, zeros(2), u;
        stats = SciMLBase.NLStats(0, 0, 0, 0, 0), autodiff = backend
    )
    @test cache(u) == [3.0 1.0; 1.0 7.0]
    @test cache(SlowScalarVector([2.0, 5.0])) == [5.0 1.0; 1.0 11.0]
end

dense_coupled(u, p) = sin.(u) .+ p .* u .+ sum(u) / length(u)
dense_coupled!(du, u, p) = (du .= dense_coupled(u, p); nothing)

function warmed_jacobian_bytes(cache, u)
    cache(u)
    return @allocated cache(u)
end

@testset "Batched dense ForwardDiff Jacobians, $(nameof(f))" for f in
    (dense_coupled, dense_coupled!)
    n, width = 1024, 7
    u = SlowScalarVector(collect(range(-0.5, 0.5; length = n)))
    prob = NonlinearProblem(f, u, 3.0)
    backend = AutoForwardDiff(; chunksize = width, tag = ForwardDiff.Tag(f, Float64))
    cache = NonlinearSolveBase.construct_jacobian_cache(
        prob, DenseJacobianAlgorithm(), prob.f, zeros(n), u;
        stats = SciMLBase.NLStats(0, 0, 0, 0, 0), autodiff = backend
    )

    expected = fill(1 / n, n, n)
    for i in 1:n
        expected[i, i] += cos(u[i]) + prob.p
    end
    J = cache(u)
    @test J ≈ expected
    @test cache.autodiff === backend
    @test Base.summarysize(cache.di_extras) < 8 * width * n * sizeof(Float64)
    @test warmed_jacobian_bytes(cache, u) < 4 * sizeof(expected)

    NonlinearSolveBase.InternalAPI.reinit!(cache; p = 5.0)
    for i in 1:n
        expected[i, i] += 2
    end
    @test cache(u) === J
    @test J ≈ expected
end

@testset "Coupled JLArray Jacobian with a partial batch" begin
    n, width = 257, 8
    u = JLArray(ones(n))
    prob = NonlinearProblem(dense_coupled, u, 3.0)
    backend = AutoForwardDiff(; chunksize = width, tag = ForwardDiff.Tag(dense_coupled, Float64))
    cache = NonlinearSolveBase.construct_jacobian_cache(
        prob, DenseJacobianAlgorithm(), prob.f, dense_coupled(u, prob.p), u;
        stats = SciMLBase.NLStats(0, 0, 0, 0, 0), autodiff = backend
    )
    J = cache(u)
    @test J isa JLArray
    @test Array(J) ≈ fill(1 / n, n, n) + (cos(1.0) + prob.p) * I
    @test cache.autodiff === backend
    @test warmed_jacobian_bytes(cache, u) < 32 * 2^20

    NonlinearSolveBase.InternalAPI.reinit!(cache; p = 5.0)
    @test cache(u) === J
    @test Array(J) ≈ fill(1 / n, n, n) + (cos(1.0) + 5.0) * I
end
