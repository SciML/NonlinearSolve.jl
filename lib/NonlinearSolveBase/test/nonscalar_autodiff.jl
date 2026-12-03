using NonlinearSolveBase
using SciMLBase
using ADTypes: AutoForwardDiff
using ArrayInterface
using ForwardDiff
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
