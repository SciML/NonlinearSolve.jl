using NonlinearSolveBase, SciMLBase, Test
using NonlinearSolveBase: AbsNormTerminationMode, AbsTerminationMode
using SciMLBase: NonlinearProblem, init, reinit!

# A float-backed number type that refuses construction from any other float width,
# standing in for strict number types that reject cross-precision conversions.
struct Strict{F <: AbstractFloat} <: AbstractFloat
    x::F
    Strict{F}(x::F) where {F <: AbstractFloat} = new{F}(x)
end
Strict{F}(x::Strict{F}) where {F} = x
Strict{F}(x::Integer) where {F} = Strict{F}(F(x))
function Strict{F}(x::AbstractFloat) where {F}
    throw(ArgumentError("Strict{$F} forbids $(typeof(x)) construction"))
end

Base.promote_rule(::Type{Strict{F}}, ::Type{<:Integer}) where {F} = Strict{F}
Base.abs(a::Strict{F}) where {F} = Strict{F}(abs(a.x))
Base.:-(a::Strict{F}) where {F} = Strict{F}(-a.x)
for op in (:-, :+, :*, :/)
    @eval Base.$op(a::Strict{F}, b::Strict{F}) where {F} = Strict{F}($op(a.x, b.x))
end
for op in (:<, :(<=), :(==))
    @eval Base.$op(a::Strict{F}, b::Strict{F}) where {F} = $op(a.x, b.x)
end
Base.isinf(a::Strict) = isinf(a.x)
Base.isfinite(a::Strict) = isfinite(a.x)
Base.isnan(a::Strict) = isnan(a.x)
Base.zero(::Type{Strict{F}}) where {F} = Strict{F}(zero(F))
Base.one(::Type{Strict{F}}) where {F} = Strict{F}(one(F))

is_positive_inf(x, ::Type{T}) where {T} = x isa T && isinf(x) && x > zero(T)

modes = (
    ("AbsTerminationMode", AbsTerminationMode()),
    ("AbsNormTerminationMode", AbsNormTerminationMode(Base.Fix1(maximum, abs))),
)

floats = (Float16, Float32, Float64, BigFloat)

@testset "non-safe best value is +Inf in the tolerance type: $T, $name" for T in floats,
        (name, mode) in modes

    u0 = T[1, 1]
    prob = NonlinearProblem((u, p) -> u, u0)
    tol = T(1) / T(1000)
    cache = init(prob, mode, u0, u0; abstol = tol, reltol = tol)
    @test is_positive_inf(cache.best_objective_value, T)

    cache.best_objective_value = zero(T)
    reinit!(cache, u0, u0)
    @test is_positive_inf(cache.best_objective_value, T)

    @test cache(T[0, 0], u0, u0)
    reinit!(cache, u0, u0)
    @test !cache(T[1, 1], u0, u0)
end

strict_cases = ((Strict{Float32}, Inf), (Strict{Float64}, Inf32))

@testset "strict type $T: $name" for (T, other_inf) in strict_cases, (name, mode) in modes
    @test_throws ArgumentError T(other_inf)

    u0 = [T(1), T(1)]
    prob = NonlinearProblem((u, p) -> u, u0)
    tol = T(1) / T(100)
    cache = init(prob, mode, u0, u0; abstol = tol, reltol = tol)
    @test is_positive_inf(cache.best_objective_value, T)

    cache.best_objective_value = zero(T)
    reinit!(cache, u0, u0)
    @test is_positive_inf(cache.best_objective_value, T)

    @test !cache([T(1), T(1)], u0, u0)
    reinit!(cache, u0, u0)
    @test cache([T(0), T(0)], u0, u0)
end

@testset "strict type $T, reinit! on its own: $name" for (T, _) in strict_cases,
        (name, mode) in modes

    u0 = [T(1), T(1)]
    tol = T(1) / T(100)
    # Built without `init`, so the `reinit!` reset is checked independently of it.
    direct = NonlinearSolveBase.NonlinearTerminationModeCache(
        nothing, SciMLBase.ReturnCode.Default, tol, tol, zero(T), mode,
        nothing, nothing, 0, nothing, nothing, nothing, nothing, nothing, false
    )
    reinit!(direct, u0, u0)
    @test is_positive_inf(direct.best_objective_value, T)
end
