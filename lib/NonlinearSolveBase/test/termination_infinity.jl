using NonlinearSolveBase, SciMLBase, Test
using NonlinearSolveBase: AbsNormTerminationMode, AbsTerminationMode
using SciMLBase: NonlinearProblem, init, reinit!

struct StrictNativeFloat{T <: AbstractFloat} <: AbstractFloat
    x::T
    StrictNativeFloat{T}(x::T) where {T} = new{T}(x)
end

# A Float32-backed number type that refuses construction from Float64, standing in
# for strict number types that reject precision-narrowing conversions.
const Strict32 = StrictNativeFloat{Float32}
const Strict64 = StrictNativeFloat{Float64}
Strict32(::Float64) = throw(ArgumentError("Strict32 forbids Float64 construction"))
Strict64(::Float32) = throw(ArgumentError("Strict64 forbids Float32 construction"))
StrictNativeFloat{T}(x::StrictNativeFloat{T}) where {T} = x
StrictNativeFloat{T}(x::Integer) where {T} = StrictNativeFloat{T}(T(x))

Base.abs(a::T) where {T <: StrictNativeFloat} = T(abs(a.x))
Base.:<(a::T, b::T) where {T <: StrictNativeFloat} = a.x < b.x
Base.:(<=)(a::T, b::T) where {T <: StrictNativeFloat} = a.x <= b.x
Base.signbit(a::StrictNativeFloat) = signbit(a.x)
Base.zero(::Type{StrictNativeFloat{T}}) where {T} = StrictNativeFloat{T}(zero(T))

modes = (
    ("AbsTerminationMode", AbsTerminationMode()),
    ("AbsNormTerminationMode", AbsNormTerminationMode(Base.Fix1(maximum, abs))),
)

floats = (Float16, Float32, Float64, BigFloat)

@testset "non-safe termination: $T, $name" for T in floats,
        (name, mode) in modes

    u0 = T[1, 1]
    prob = NonlinearProblem((u, p) -> u, u0)
    tol = T(1) / T(1000)
    cache = init(prob, mode, u0, u0; abstol = tol, reltol = tol)
    @test cache(T[0, 0], u0, u0)
    reinit!(cache, u0, u0)
    @test !cache(T[1, 1], u0, u0)
end

@testset "strict number types" begin
    @test_throws ArgumentError Strict32(Inf)
    @test_throws ArgumentError Strict64(Inf32)

    @testset "$T, $name" for (T, tol) in ((Strict32, Strict32(0.01f0)), (Strict64, Strict64(0.01))),
            (name, mode) in modes

        u0 = T[1, 1]
        zero_residual = T[0, 0]
        prob = NonlinearProblem((u, p) -> u, u0)

        @testset "init" begin
            cache = init(prob, mode, u0, u0; abstol = tol, reltol = tol)
            @test !cache(u0, u0, u0)
            @test cache(zero_residual, u0, u0)
        end

        @testset "reinit!" begin
            # Built without `init`, so the `reinit!` reset is checked independently of it.
            cache = NonlinearSolveBase.NonlinearTerminationModeCache(
                nothing, SciMLBase.ReturnCode.Success, tol, tol, zero(T), mode,
                nothing, nothing, 1, nothing, nothing, nothing, nothing, nothing, false
            )
            reinit!(cache, u0, u0; abstol = tol, reltol = tol)
            @test cache.retcode == SciMLBase.ReturnCode.Default
            @test cache.nsteps == 0
            @test !cache(u0, u0, u0)
            @test cache(zero_residual, u0, u0)
        end
    end
end
