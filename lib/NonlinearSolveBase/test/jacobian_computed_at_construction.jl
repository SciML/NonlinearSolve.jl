using NonlinearSolveBase, SciMLBase, ADTypes, ForwardDiff, LinearSolve, LinearAlgebra, StaticArrays, Test
using NonlinearSolveBase: construct_jacobian_cache, jacobian_computed_at_construction,
    ParameterSnapshot, reused_jacobian, snapshot_construction_parameters

const N = 4
const A = [1 / (1 + abs(i - j)) for i in 1:N, j in 1:N] + 2N * I
f!(du, u, p) = (mul!(du, A, u); du .+= sin.(u) .- p; nothing)
f(u, p) = A * u .+ sin.(u) .- p
jac!(J, u, p) = (J .= A .+ Diagonal(cos.(u)); nothing)
true_jac(u) = A + Diagonal(cos.(u))

u0 = collect(range(0.1, 0.7; length = N))
stats() = SciMLBase.NLStats(0, 0, 0, 0, 0)

function jac_cache(nf; linsolve = nothing, kwargs...)
    prob = NonlinearProblem(nf, u0, 1.0)
    fu = SciMLBase.isinplace(prob) ? (du = similar(u0); f!(du, u0, 1.0); du) : f(u0, 1.0)
    return construct_jacobian_cache(
        prob, nothing, prob.f, fu; stats = stats(), autodiff = AutoForwardDiff(), linsolve,
        kwargs...
    )
end

@testset "evaluated at construction" begin
    for nf in (NonlinearFunction{true}(f!), NonlinearFunction{false}(f))
        cache = jac_cache(nf)
        @test jacobian_computed_at_construction(cache)
        @test jacobian_computed_at_construction(cache, 1.0)
        @test !jacobian_computed_at_construction(cache, 2.0)
        @test reused_jacobian(cache, u0) ≈ true_jac(u0)
    end
end

@testset "only allocated at construction" begin
    @test !jacobian_computed_at_construction(
        jac_cache(NonlinearFunction{true}(f!; jac = jac!))
    )
    @test !jacobian_computed_at_construction(
        jac_cache(NonlinearFunction{true}(f!; jac_prototype = zeros(N, N)))
    )
    @test !jacobian_computed_at_construction(
        jac_cache(
            NonlinearFunction{true}(f!); linsolve = KrylovJL_GMRES(),
            jvp_autodiff = AutoForwardDiff(), vjp_autodiff = AutoForwardDiff()
        )
    )

    scalar_prob = NonlinearProblem((u, p) -> u^2 - p, 1.5, 2.0)
    scalar_cache = construct_jacobian_cache(
        scalar_prob, nothing, scalar_prob.f, 0.25; stats = stats(),
        autodiff = AutoForwardDiff()
    )
    @test !jacobian_computed_at_construction(scalar_cache)
    @test !jacobian_computed_at_construction(scalar_cache, 2.0)

    @test !jacobian_computed_at_construction(nothing)
    @test !jacobian_computed_at_construction(nothing, 1.0)
end

@testset "parameter snapshot construction" begin
    @test @inferred(ParameterSnapshot(nothing)) === ParameterSnapshot{Nothing}(nothing)
    @test @inferred(ParameterSnapshot(1)) === ParameterSnapshot{Int}(1)
    @test @inferred(ParameterSnapshot{Float64}(1)).value === 1.0
    @test @inferred(ParameterSnapshot{Float64}(nothing)).value === nothing

    p = zeros(UInt8, NonlinearSolveBase.MAX_SNAPSHOT_BYTES)
    snapshot = @inferred snapshot_construction_parameters(p, true)
    @test snapshot isa ParameterSnapshot{typeof(p)}
    @test snapshot.value == p
    @test snapshot.value !== p
    push!(p, 0x00)
    @test (@inferred snapshot_construction_parameters(p, true)).value === nothing
    @test snapshot_construction_parameters([Ref(1)], true).value === nothing
end

@testset "static parameters are snapshotted without boxing or reflection" begin
    g(u, p) = u .* u .- p
    su0 = @SVector [1.0, 1.0]
    sp = @SVector [2.0, 3.0]
    prob = NonlinearProblem(g, su0, sp)
    build(prob) = construct_jacobian_cache(
        prob, nothing, prob.f, g(prob.u0, prob.p); stats = stats(),
        autodiff = AutoForwardDiff()
    )
    cache = @inferred build(prob)
    @test isconcretetype(fieldtype(typeof(cache), :construction_parameters))
    @test jacobian_computed_at_construction(cache, sp)
    @test !jacobian_computed_at_construction(cache, @SVector [2.0, 4.0])
    @test !jacobian_computed_at_construction(cache, [2.0, 3.0])

    matches(cache, p) = jacobian_computed_at_construction(cache, p)
    matches(cache, sp)
    @test @allocated(matches(cache, sp)) == 0

    # The value-type check must not walk `fieldtypes` at runtime on every `init`. The type
    # of the `Val` is inferred only if the result is a compile-time constant.
    is_value() = Val(NonlinearSolveBase.is_parameter_value_type(SVector{2, Float64}))
    @test @inferred(is_value()) === Val(true)
    @test !NonlinearSolveBase.is_parameter_value_type(Vector{Float64})
    @test !NonlinearSolveBase.is_parameter_value_type(Ptr{Float64})
end
