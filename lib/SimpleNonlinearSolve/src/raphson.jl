"""
    SimpleNewtonRaphson(autodiff)
    SimpleNewtonRaphson(; autodiff = nothing)

A low-overhead implementation of Newton-Raphson. This method is non-allocating on scalar
and static array problems.

!!! note

    As part of the decreased overhead, this method omits some of the higher level error
    catching of the other methods. Thus, to see better error messages, use one of the other
    methods like `NewtonRaphson`.

### Keyword Arguments

  - `autodiff`: determines the backend used for the Jacobian. Defaults to  `nothing` (i.e.
    automatic backend selection). Valid choices include jacobian backends from
    `DifferentiationInterface.jl`.
"""
@kwdef @concrete struct SimpleNewtonRaphson <: AbstractSimpleNonlinearSolveAlgorithm
    autodiff = nothing
end

"""
    SimpleGaussNewton(autodiff)
    SimpleGaussNewton(; autodiff = nothing)

Alias for [`SimpleNewtonRaphson`](@ref) used for nonlinear least-squares problems. It
uses the same low-overhead Newton implementation and Jacobian backend selection.
"""
const SimpleGaussNewton = SimpleNewtonRaphson

function configure_autodiff(prob, alg::SimpleNewtonRaphson)
    autodiff = something(alg.autodiff, AutoForwardDiff())
    autodiff = SciMLBase.has_jac(prob.f) ? autodiff :
        NonlinearSolveBase.select_jacobian_autodiff(prob, autodiff)
    @reset alg.autodiff = autodiff
    return alg
end

function maybe_autospecialize(prob, alg::SimpleNewtonRaphson)
    SciMLBase.isinplace(prob) || return prob, alg
    SciMLBase.specialization(prob.f) === SciMLBase.AutoSpecialize || return prob, alg
    prob, ad = NonlinearSolveBase.prepare_autospecialized_problem(
        prob, alg.autodiff, true; jacobian_uses_ad = !SciMLBase.has_jac(prob.f)
    )
    @reset alg.autodiff = ad
    return prob, alg
end

function SciMLBase.__solve(
        prob::Union{ImmutableNonlinearProblem, NonlinearLeastSquaresProblem},
        alg::SimpleNewtonRaphson, args...;
        abstol = nothing, reltol = nothing, maxiters = 1000,
        alias::Union{Nothing, SciMLBase.NonlinearAliasSpecifier} = nothing,
        alias_u0 = false,
        termination_condition = nothing, kwargs...
    )
    # Extract alias_u0: if alias struct provided, use it; otherwise use alias_u0 kwarg
    _alias_u0 = alias === nothing ? alias_u0 : Utils.get_alias_u0(alias, alias_u0)
    autodiff = alg.autodiff
    x = NLBUtils.maybe_unaliased(prob.u0, _alias_u0)
    fx = NLBUtils.evaluate_f(prob, x)

    iszero(fx) &&
        return SciMLBase.build_solution(prob, alg, x, fx; retcode = ReturnCode.Success)

    abstol, reltol,
        tc_cache = NonlinearSolveBase.init_termination_cache(
        prob, abstol, reltol, fx, x, termination_condition, Val(:simple)
    )

    # Check the retained seed without recording a step in the stall history.
    abs_best = termination_condition isa NonlinearSolveBase.AbsNormSafeBestTerminationMode
    rel_best = termination_condition isa NonlinearSolveBase.RelNormSafeBestTerminationMode
    if (abs_best || rel_best) && maxiters > 0
        tol = abs_best ? abstol : reltol
        internalnorm = termination_condition.internalnorm
        objective = internalnorm(fx)
        if rel_best
            objective /= Utils.relative_norm_scale(internalnorm, fx, x) + eps(reltol)
        end
        if isfinite(objective) && objective ≤ tol
            return SciMLBase.build_solution(prob, alg, x, fx; retcode = ReturnCode.Success)
        end
    end

    @bb xo = similar(x)
    fx_cache = Utils.should_cache_fx(prob, prob.f) ?
        NLBUtils.safe_similar(fx) : fx
    jac_cache = Utils.prepare_jacobian(prob, autodiff, fx_cache, x)
    J = Utils.compute_jacobian!!(nothing, prob, autodiff, fx_cache, x, jac_cache)

    for _ in 1:maxiters
        @bb copyto!(xo, x)
        δx = NLBUtils.restructure(x, J \ NLBUtils.safe_vec(fx))
        @bb x .-= δx
        fx = NLBUtils.evaluate_f!!(prob, fx, x)

        solved, retcode, fx_sol, x_sol = Utils.check_termination(tc_cache, fx, x, xo, prob)
        solved && return SciMLBase.build_solution(prob, alg, x_sol, fx_sol; retcode)

        J = Utils.compute_jacobian!!(J, prob, autodiff, fx_cache, x, jac_cache)
    end

    return SciMLBase.build_solution(prob, alg, x, fx; retcode = ReturnCode.MaxIters)
end
