using NonlinearSolveFirstOrder: NonlinearSolveFirstOrder

@testset "Rejected trust-region trial leaves the iterate and residual intact" begin
    f(u, p) = u .^ 2 .- 1
    jac(u, p) = diagm(2 .* u)
    correct(u, old, p, cache) = isnothing(cache) ? u : one.(u)
    function rejected_trial(u)
        return solve(
            NonlinearProblem(NonlinearFunction(f; jac), u),
            TrustRegion(; subproblem = Dogleg(), initial_trust_radius = 100.0f0);
            postcondition = correct, maxiters = 1,
            termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs))
        )
    end
    u = fill(0.1f0, 2)
    for sol in (rejected_trial(u), Reactant.@jit(rejected_trial(Reactant.to_rarray(u))))
        @test sol.retcode == ReturnCode.MaxIters
        @test Array(sol.u) == u
        @test Array(sol.resid) ≈ f(u, nothing)
    end
end

@testset "Compilation reports unsupported Jacobian reuse" begin
    f(u, p) = u .^ 2 .- 2
    jac(u, p) = diagm(2 .* u)
    function modified_newton(u)
        return solve(
            NonlinearProblem(NonlinearFunction(f; jac), u),
            NewtonRaphson(; jacobian_reuse = JacobianReuse(; max_age = 10, max_residual_ratio = 1));
            abstol = 0.01f0, maxiters = 2,
            termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs))
        )
    end
    u = ones(Float32, 2)
    sol = modified_newton(u)
    @test sol.retcode == ReturnCode.MaxIters
    @test sol.u == fill(1.375f0, 2)
    @test_throws ArgumentError Reactant.@compile modified_newton(Reactant.to_rarray(u))
end

@testset "Public step! advances an active Newton cache once" begin
    f(u, p) = u .^ 2 .- 2
    jac(u, p) = Diagonal(2 .* u)
    function step_newton(u, ::Val{limit}) where {limit}
        cache = init(NonlinearProblem(NonlinearFunction(f; jac), u), NewtonRaphson(); maxiters = limit)
        step!(cache)
        return cache.u, cache.fu, cache.nsteps
    end
    for (limit, iterate, residual) in ((1, 1.5f0, 0.25f0), (0, 1.0f0, -1.0f0))
        u = Float32[1]
        results = (step_newton(u, Val(limit)), Reactant.@jit(step_newton(Reactant.to_rarray(u), Val(limit))))
        for (x, fx, nsteps) in results
            @test Array(x) == [iterate]
            @test Array(fx) == [residual]
            @test Int(nsteps) == limit
        end
    end
end

@testset "Dense linear-solve failure propagates through the compiled loop" begin
    f(u, p) = u .- p
    jac(u, p) = diagm(0 => one.(u))
    function failed_linear_solve(u, p)
        cache = init(
            NonlinearProblem(NonlinearFunction(f; jac), u, p), NewtonRaphson();
            termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)),
            maxiters = 3
        )
        sol = solve!(cache)
        return sol.u, sol.resid, sol.retcode, cache.nsteps
    end
    u, p = Float32[1], Float32[NaN]
    host_u, host_resid, host_retcode, host_steps = failed_linear_solve(u, p)
    comp_u, comp_resid, comp_retcode, comp_steps = Reactant.@jit(
        failed_linear_solve(Reactant.to_rarray(u), Reactant.to_rarray(p))
    )
    @test host_retcode == ReturnCode.InternalLinearSolveFailed
    @test comp_retcode == host_retcode
    @test Int(comp_steps) == host_steps == 1
    @test Array(comp_u) == host_u
    @test all(isfinite, Array(comp_u))
    @test all(isnan, Array(comp_resid))
end

@testset "Failed initialization preserves the cache state" begin
    f(u, p) = u .- 2
    function jac(u, evaluations)
        evaluations .+= 1
        return Diagonal(one.(u))
    end
    function failed_init(u, alg)
        evaluations = zero.(u)
        cache = init(NonlinearProblem(NonlinearFunction(f; jac), u, evaluations), alg)
        cache.retcode = ReturnCode.InitialFailure
        evaluations .= 0
        sol = solve!(cache)
        nsteps = hasproperty(cache, :nsteps) ? cache.nsteps : nothing
        return sol.u, sol.resid, sol.retcode, nsteps, evaluations
    end
    @testset "$alg" for (alg, expected_steps) in (
            (NewtonRaphson(), 0),
            (SimpleNewtonRaphson(), nothing),
        )
        u = Float32[3]
        results = (failed_init(u, alg), Reactant.@jit(failed_init(Reactant.to_rarray(u), alg)))
        for (x, fx, retcode, nsteps, evaluations) in results
            @test Array(x) == Float32[3]
            @test Array(fx) == Float32[1]
            @test retcode == ReturnCode.InitialFailure
            @test (isnothing(nsteps) ? nothing : Int(nsteps)) === expected_steps
            @test Array(evaluations) == Float32[0]
        end
    end
end

struct ReturnIterate end

function NonlinearSolveBase.InternalAPI.step!(cache, ::ReturnIterate)
    NonlinearSolveBase.InternalAPI.step!(cache)
    return copy(cache.u)
end

@testset "Public step! with an iterate payload" begin
    f(u, p) = u .^ 2 .- 2
    jac(u, p) = Diagonal(2 .* u)
    function returning_step(u)
        cache = init(NonlinearProblem(NonlinearFunction(f; jac), u), NewtonRaphson())
        return step!(cache, ReturnIterate())
    end
    u = Float32[1]
    @test returning_step(u) == Float32[1.5]
    err = ArgumentError("compiled step! requires a nothing return value when termination is data-dependent")
    @test_throws err Reactant.@compile returning_step(Reactant.to_rarray(u))
end

struct AuxiliaryTarget{A}
    value::A
end

NonlinearSolveBase.initialization_alg(::NonlinearProblem{U, I, <:AuxiliaryTarget}, ad) where {U, I} = NewtonRaphson()

struct UncachedNewton <: NonlinearSolveBase.AbstractNonlinearSolveAlgorithm end

function SciMLBase.__solve(prob::NonlinearProblem, ::UncachedNewton, args...; kwargs...)
    return SciMLBase.__solve(prob, NewtonRaphson(), args...; kwargs...)
end

@testset "Scalar trust-region steps" begin
    function scalar_step(u, alg)
        f = NonlinearFunction((x, p) -> x - 4; jac = (x, p) -> one(x))
        return solve(
            NonlinearProblem(f, u), alg;
            maxiters = 1, termination_condition = AbsNormTerminationMode(abs)
        )
    end
    @testset for (alg, x, code) in (
                (TrustRegion(; subproblem = Dogleg(), initial_trust_radius = 8.0f0), 4.0f0, ReturnCode.Success),
            ), compiled in (false, true)
        sol = compiled ? Reactant.@jit(scalar_step(Reactant.ConcreteRNumber(0.0f0), alg)) : scalar_step(0.0f0, alg)
        @test Float32(sol.u) == x
        @test Float32(sol.resid) == x - 4
        @test sol.retcode == code
    end
end
