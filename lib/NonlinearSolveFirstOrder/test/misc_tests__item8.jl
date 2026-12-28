using NonlinearSolveFirstOrder
using LinearSolve: LUFactorization
using NonlinearSolveBase: AbsNormSafeBestTerminationMode, AbsNormSafeTerminationMode,
    AbsNormTerminationMode, AbsTerminationMode
using SciMLBase: NonlinearProblem, NonlinearFunction, ReturnCode, solve
using LinearAlgebra: Diagonal
using Test
import NonlinearSolveBase, SciMLBase

const linf = Base.Fix1(maximum, abs)

struct CallableOnlyTerminationMode <: NonlinearSolveBase.AbstractNonlinearTerminationMode end
NonlinearSolveBase.residual_only_termination_mode(::CallableOnlyTerminationMode) = true
function (tc::NonlinearSolveBase.NonlinearTerminationModeCache)(
        ::CallableOnlyTerminationMode, r, u, uprev, abstol, reltol, args...
    )
    maximum(abs, r) ≤ abstol || return false
    tc.retcode = ReturnCode.Success
    return true
end

@testset "Callable-only residual termination mode" begin
    for driver in (SciMLBase.solve!, NonlinearSolveBase.solve_cache!), u0 in ([1.0], [2.0])
        cache = SciMLBase.init(
            NonlinearProblem((u, p) -> u .- 1.0, u0), NewtonRaphson();
            termination_condition = CallableOnlyTerminationMode(), abstol = 1.0e-8
        )
        result = driver(cache)
        @test (driver === SciMLBase.solve! ? result.retcode : result) == ReturnCode.Success
        @test NonlinearSolveBase.get_u(cache) ≈ [1.0] atol = 1.0e-8
        @test maximum(abs, NonlinearSolveBase.get_u(cache) .- 1.0) ≤ 1.0e-8
        @test iszero(NonlinearSolveBase.get_fu(cache))
        @test cache.nsteps == 1
    end
end

# Analytic Jacobian, so every call to `f` is a residual evaluation.
sq(u, p) = u .* u .- 2.0
dsq(u, p) = 2 .* Diagonal(u)

function iterates_evaluated(alg, tc; u0 = [1.0], maxiters = 1000)
    seen = Vector{Float64}[]
    f = (u, p) -> (push!(seen, copy(u)); sq(u, p))
    prob = NonlinearProblem(NonlinearFunction(f; jac = dsq), u0)
    kw = tc === nothing ? (;) : (; termination_condition = tc)
    sol = solve(prob, alg; maxiters, kw...)
    return sol, seen
end

@testset "Initial convergence uses current state and parameters" begin
    for iip in (false, true), mode in (AbsTerminationMode(), AbsNormTerminationMode(linf)),
            poly in (false, true), driver in (SciMLBase.solve!, NonlinearSolveBase.solve_cache!),
            mutation in (:index, :set_u, :alias, :parameter_index, :parameter_alias, :reinit)
        u0, p = [0.0], [0.0]
        f = iip ? ((du, u, p) -> (du .= u .- p; nothing)) : ((u, p) -> u .- p)
        alg = poly ? NonlinearSolveBase.NonlinearSolvePolyAlgorithm((NewtonRaphson(), NewtonRaphson())) : NewtonRaphson()
        cache = SciMLBase.init(
            NonlinearProblem(f, u0, p), alg;
            alias_u0 = true, termination_condition = mode, abstol = 1.0e-6
        )
        leaf = poly ? cache.caches[cache.current] : cache
        if mutation === :index
            leaf[1] = 1.0
        elseif mutation === :set_u
            SciMLBase.set_u!(leaf, [1.0])
        elseif mutation === :alias
            u0[1] = 1.0
        elseif mutation === :parameter_index
            cache.ps[1] = 1.0
        elseif mutation === :parameter_alias
            p[1] = 1.0
        else
            SciMLBase.reinit!(cache, [0.0]; p)
            p[1] = 1.0
        end
        sol = driver(cache)
        u, fu = NonlinearSolveBase.get_u(cache), NonlinearSolveBase.get_fu(cache)
        @test (driver === SciMLBase.solve! ? sol.retcode : sol) == ReturnCode.Success
        @test u ≈ p atol = 1.0e-6
        @test maximum(abs, fu) ≤ 1.0e-6
        @test maximum(abs, u .- p) ≤ 1.0e-6
    end
end

@testset "residual is not recomputed at the terminating iterate" begin
    @testset "$(nameof(typeof(alg))) / $tcname" for (tcname, tc) in (
                ("default", nothing),
                ("AbsNormTerminationMode", AbsNormTerminationMode(linf)),
                ("AbsNormSafeTerminationMode", AbsNormSafeTerminationMode(linf)),
                ("AbsNormSafeBestTerminationMode", AbsNormSafeBestTerminationMode(linf)),
                ("AbsTerminationMode", AbsTerminationMode()),
            ),
            alg in (NewtonRaphson(), TrustRegion())

        sol, seen = iterates_evaluated(alg, tc)
        @test sol.retcode == ReturnCode.Success
        @test count(==(sol.u), seen) == 1
        @test sol.resid ≈ sq(sol.u, nothing)
    end
end

@testset "a safe-best rollback still refreshes the residual" begin
    # Stopped short of convergence, so the retained best iterate is not the last one.
    cubic(u, p) = [(u[1] - 1.0)^3 + 1.0e-3 * u[1]]
    prob = NonlinearProblem(cubic, [3.0])
    sol = solve(prob, NewtonRaphson(); maxiters = 4)
    @test sol.resid ≈ cubic(sol.u, nothing)
end

@testset "Initially converged residual with singular Jacobian" begin
    prob = NonlinearProblem((u, p) -> u .^ 2, zeros(2))
    sol = solve(
        prob, NewtonRaphson(; linsolve = LUFactorization());
        termination_condition = AbsTerminationMode()
    )
    @test sol.retcode == ReturnCode.Success
    @test sol.u == zeros(2)
    @test iszero(sol.resid)
    @test sol.stats.nsteps == sol.stats.nsolve == sol.stats.nfactors == 0
end
