using NonlinearSolveBase: AbsNormSafeBestTerminationMode
using SciMLBase: NonlinearProblem, ReturnCode
using SimpleNonlinearSolve: SimpleNewtonRaphson, solve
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
