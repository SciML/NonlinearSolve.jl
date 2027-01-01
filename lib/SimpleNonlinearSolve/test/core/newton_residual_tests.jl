using LinearAlgebra: I, norm
using NonlinearSolveBase: AbsNormSafeBestTerminationMode, RelNormSafeBestTerminationMode, get_tolerance
using SciMLBase: NonlinearFunction, NonlinearLeastSquaresProblem, NonlinearProblem, ReturnCode
using SimpleNonlinearSolve: SimpleNewtonRaphson, solve
using StaticArrays: SVector
using Test

polynomial(x, p) = x^2 * (2 - x) - p
residual(u, p) = polynomial.(u, p)
function residual!(out, u, p)
    out .= polynomial.(u, p)
    return nothing
end

@testset "Residual after a Newton step" begin
    @testset "Exact root ($T, $f)" for T in (Float32, Float64), f in (residual!, residual)
        # At x = 1 the residual and derivative are both one, so the first step
        # reaches x = 0, where the residual and derivative are both zero.
        prob = NonlinearProblem(f, T[1], zero(T))
        sol = solve(prob, SimpleNewtonRaphson())
        @test sol.retcode == ReturnCode.Success
        @test iszero(sol.u)
        @test iszero(sol.resid)
    end

    @testset "Nonzero residual ($T, $f)" for T in (Float32, Float64), f in (residual!, residual)
        # Subtracting 1/2 gives x = 1/2 and residual -1/8 after one step.
        prob = NonlinearProblem(f, T[1], T(1 // 2))
        termination_condition = AbsNormSafeBestTerminationMode(Base.Fix1(maximum, abs))
        for (abstol, retcode) in ((T(1 // 4), ReturnCode.Success), (T(1 // 16), ReturnCode.MaxIters))
            sol = solve(prob, SimpleNewtonRaphson(); maxiters = 1, abstol, termination_condition)
            @test sol.retcode == retcode
            @test sol.u == T[1 // 2]
            @test sol.resid == T[-1 // 8]
        end
    end
end

@testset "SafeBest Newton warm starts" begin
    s = 2.0^-30
    f(x, p) = p * (log(x) + 2)
    jac_calls = Ref(0)
    jac(x, p) = (jac_calls[] += 1; p / x)
    prob = NonlinearProblem(NonlinearFunction(f; jac), 1.0, s)
    # At x = 1 the full step would evaluate log(-1).
    @testset "Initial criterion ($(nameof(typeof(mode))))" for (mode, abstol, reltol) in (
            (AbsNormSafeBestTerminationMode(abs), 2s, 0.0),
            (RelNormSafeBestTerminationMode(abs), 0.0, 2s / (1 + 2s)),
        )
        sol = solve(
            prob, SimpleNewtonRaphson(); abstol, reltol, termination_condition = mode
        )
        @test sol.retcode == ReturnCode.Success
        @test sol.u == 1.0
        @test sol.resid == f(sol.u, s) == 2s
        @test iszero(jac_calls[])
    end
    @test_throws DomainError solve(
        prob, SimpleNewtonRaphson(); abstol = 0.0, reltol = 2s / (1 + 2s + eps(Float64)),
        termination_condition = RelNormSafeBestTerminationMode(abs)
    )

    @testset "Relative tolerance near zero" begin
        linear(x, p) = x - p
        linear!(out, x, p) = (out[1] = x[1] - p; nothing)
        jac!(J, x, p) = (J[1, 1] = one(p); nothing)
        scalar = NonlinearFunction(linear; jac = (x, p) -> one(p))
        vector = NonlinearFunction(linear!; jac = jac!)
        for root in (2.0f0^-40, 2.0f0^-32)
            for (problem, internalnorm) in (
                    (NonlinearProblem(linear, 0.0f0, root), abs),
                    (NonlinearProblem(scalar, 0.0f0, root), abs),
                    (NonlinearProblem(vector, [0.0f0], root), Base.Fix1(maximum, abs)),
                )
                sol = solve(
                    problem, SimpleNewtonRaphson(); abstol = 0.0f0, reltol = 2.0f0^-12,
                    termination_condition = RelNormSafeBestTerminationMode(internalnorm),
                    maxiters = 3
                )
                @test sol.retcode == ReturnCode.Success
                @test only(sol.u) == root
                @test iszero(sol.resid)
            end
        end

        for T in (Float32, Float64, BigFloat)
            reltol = T(2)^-12
            # At zero the scaled norm gives 2p / (2p + eps(reltol)).
            boundary = reltol * eps(reltol) / (2 * (1 - reltol))
            mode = RelNormSafeBestTerminationMode(x -> 2abs(x))
            for (p, expected) in (
                    (boundary / 2, zero(T)), (boundary, zero(T)),
                    (nextfloat(boundary), nextfloat(boundary)),
                )
                sol = solve(
                    NonlinearProblem(linear, zero(T), p), SimpleNewtonRaphson();
                    abstol = zero(T), reltol, termination_condition = mode, maxiters = 1
                )
                @test sol.retcode == ReturnCode.Success
                @test sol.u == expected
                @test sol.resid == expected - p
            end
        end
    end

    @testset "SafeBest norm evaluations" begin
        calls = Float64[]
        counted_norm(x) = (push!(calls, x); abs(x))
        linear = NonlinearProblem((x, p) -> x - p, 1.0, 1.25)
        for (mode, seed, step) in (
                (AbsNormSafeBestTerminationMode(counted_norm), [-0.25], [0.0]),
                (RelNormSafeBestTerminationMode(counted_norm), [-0.25, 0.75], [0.0, 1.25]),
            )
            for (tol, expected, inputs) in ((0.5, 1.0, seed), (0.2, 1.25, vcat(seed, step)))
                empty!(calls)
                sol = solve(
                    linear, SimpleNewtonRaphson(); abstol = tol, reltol = tol,
                    termination_condition = mode, maxiters = 1
                )
                @test sol.retcode == ReturnCode.Success
                @test sol.u == expected
                @test sol.resid == expected - 1.25
                @test calls == inputs
            end
        end
    end

    @testset "Relative tolerance with a rectangular residual" begin
        rectangular(x, _) = [zero(x[1]), x[1] - 0.5]
        problem = NonlinearLeastSquaresProblem(rectangular, [1.0])
        for internalnorm in (norm, Base.Fix1(maximum, abs))
            rect_jac_calls = Ref(0)
            jacobian(x, p) = (rect_jac_calls[] += 1; reshape([0.0, 1.0], 2, 1))
            rect = NonlinearFunction(rectangular; jac = jacobian)
            analytic = NonlinearLeastSquaresProblem(rect, [1.0])
            mode = RelNormSafeBestTerminationMode(internalnorm)
            for (tol, x, calls) in ((0.5, 1.0, 0), (0.4, 0.5, 1))
                result = solve(
                    analytic, SimpleNewtonRaphson(); reltol = tol, maxiters = 1,
                    termination_condition = mode
                )
                @test result.retcode == ReturnCode.Success
                @test result.u == [x]
                @test result.resid == [0.0, x - 0.5]
                @test rect_jac_calls[] == calls
            end
            sol = solve(
                problem, SimpleNewtonRaphson(); reltol = 0.4, maxiters = 1,
                termination_condition = mode
            )
            @test sol.retcode == ReturnCode.Success
            @test sol.u == [0.5]
            @test iszero(sol.resid)
        end
    end

    @testset "Iteration budget" begin
        g(x, p) = p * (x + 16 * (x - 1)^2)
        poly = NonlinearProblem(g, 1.0, s)
        termination_condition = AbsNormSafeBestTerminationMode(abs)
        for (maxiters, abstol, retcode, x) in (
                (0, 4s, ReturnCode.MaxIters, 1.0),
                (1, 4s, ReturnCode.Success, 1.0),
                (1, s / 2, ReturnCode.MaxIters, 0.0),
            )
            sol = solve(poly, SimpleNewtonRaphson(); maxiters, abstol, termination_condition)
            @test sol.retcode == retcode
            @test sol.u == x
            @test sol.resid == g(x, s)
        end
    end

    @testset "In-place history and rollback" begin
        f!(out, x, _) = (out[1] = 1 - x[1] + x[1]^3 / 2; nothing)
        jac!(J, x, _) = (J[1, 1] = -1 + 3x[1]^2 / 2; nothing)
        u0 = [0.0]
        prob = NonlinearProblem(NonlinearFunction(f!; jac = jac!), u0)
        norm = Base.Fix1(maximum, abs)
        impatient = AbsNormSafeBestTerminationMode(norm; patience_steps = 1)
        protective = AbsNormSafeBestTerminationMode(norm; protective_threshold = 0.75)
        # Newton visits 0, 1, 0. Only actual steps count toward patience.
        for (maxiters, abstol, mode, retcode) in (
                (1, 0.25, impatient, ReturnCode.MaxIters),
                (2, 0.01, protective, ReturnCode.Unstable),
            )
            sol = solve(
                prob, SimpleNewtonRaphson(); maxiters, abstol, termination_condition = mode
            )
            @test sol.retcode == retcode
            @test sol.u == [1.0]
            @test sol.resid == [0.5]
            @test u0 == [0.0]
        end
    end
end

struct WrappedScalar <: Number
    value::Float64
    WrappedScalar(x::Real) = new(x)
end
Base.real(x::WrappedScalar) = x.value
Base.abs(x::WrappedScalar) = abs(x.value)
Base.:+(x::WrappedScalar, y::WrappedScalar) = WrappedScalar(x.value + y.value)
Base.:-(x::WrappedScalar, y::WrappedScalar) = WrappedScalar(x.value - y.value)
Base.:\(x::Union{Bool, WrappedScalar}, y::WrappedScalar) = WrappedScalar(real(x) \ y.value)

@testset "Real SafeBest default tolerances" begin
    for (z, p) in (
            (ComplexF32(1, 2), ComplexF32(2, 3)),
            (ComplexF64(1, 2), ComplexF64(2, 3)),
            (WrappedScalar(1), WrappedScalar(2)),
        )
        for (u0, root, jac, n) in (
                (z, p, (u, p) -> one(u), abs),
                (SVector(z), SVector(p), (u, p) -> I, Base.Fix1(maximum, abs)),
            )
            T = eltype(u0)
            default = eps(real(T))^real(T)(0.8)
            @test get_tolerance(u0, nothing, T) === get_tolerance(u0, default, T) === default
            prob = NonlinearProblem(NonlinearFunction((u, p) -> u - p; jac), u0, root)
            for mode in (AbsNormSafeBestTerminationMode(n), RelNormSafeBestTerminationMode(n))
                @testset "$(typeof(u0)) $(nameof(typeof(mode))) $tols" for tols in (
                        (;), (; abstol = 1.0e-10), (; reltol = 1.0e-10),
                    )
                    sol = solve(prob, SimpleNewtonRaphson(); termination_condition = mode, tols...)
                    @test sol.retcode == ReturnCode.Success
                    @test sol.u == root
                    @test iszero(sol.resid)
                end
            end
        end
    end
end
