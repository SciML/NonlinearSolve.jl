module Impl

    using ..BracketingNonlinearSolve: same_signs

    prevfloat_tdir(x, x0, x1) = ifelse(x1 > x0, prevfloat(x), nextfloat(x))
    nextfloat_tdir(x, x0, x1) = ifelse(x1 > x0, nextfloat(x), prevfloat(x))
    max_tdir(a, b, x0, x1) = ifelse(x1 > x0, max(a, b), min(a, b))

    @inline function bracket(a, fa, b, fb, c, fc)
        if iszero(fc)
            return a, fa, b, fb, c, fc
        elseif same_signs(fa, fc)
            return c, fc, b, fb, a, fa
        else
            return a, fa, c, fc, b, fb
        end
    end

    function bracket(f::F, a, b, c) where {F}
        fa, fb, fc = f(a), f(b), f(c)
        ā, _, b̄, _, d, _ = bracket(a, fa, b, fb, c, fc)
        return ā, b̄, d
    end

    @inline function newton_quadratic(a, fa, b, fb, d, fd, k)
        A = ((fd - fb) / (d - b) - (fb - fa) / (b - a)) / (d - a)
        B = (fb - fa) / (b - a)

        if iszero(A)
            return a - (1 / B) * fa
        elseif same_signs(A, fa)
            rᵢ₋₁ = a
        else
            rᵢ₋₁ = b
        end

        for _ in 1:k
            rᵢ = rᵢ₋₁ -
                (fa + B * (rᵢ₋₁ - a) + A * (rᵢ₋₁ - a) * (rᵢ₋₁ - b)) /
                (B + A * (2 * rᵢ₋₁ - a - b))
            rᵢ₋₁ = rᵢ
        end

        return rᵢ₋₁
    end

    function newton_quadratic(f::F, a, b, d, k) where {F}
        return newton_quadratic(a, f(a), b, f(b), d, f(d), k)
    end

    @inline function ipzero(a, fa, b, fb, c, fc, d, fd)
        Q₁₁ = (c - d) * fc / (fd - fc)
        Q₂₁ = (b - c) * fb / (fc - fb)
        Q₃₁ = (a - b) * fa / (fb - fa)
        D₂₁ = (b - c) * fc / (fc - fb)
        D₃₁ = (a - b) * fb / (fb - fa)
        Q₂₂ = (D₂₁ - Q₁₁) * fb / (fd - fb)
        Q₃₂ = (D₃₁ - Q₂₁) * fa / (fc - fa)
        D₃₂ = (D₃₁ - Q₂₁) * fc / (fc - fa)
        Q₃₃ = (D₃₂ - Q₂₂) * fa / (fd - fa)

        return a + Q₃₁ + Q₃₂ + Q₃₃
    end

    function ipzero(f::F, a, b, c, d) where {F}
        return ipzero(a, f(a), b, f(b), c, f(c), d, f(d))
    end

end

# Shared bracketing step protocol and single `SciMLBase.__solve` loop for all true
# bracketing algorithms (`Alefeld`, `Bisection`, `Brent`, `Falsi`, `ITP`, `ModAB`,
# `Ridder`, and `NewtonBracket` / `NewtonBisection`). `Muller` is non-bracketing and
# defines its own `__solve`.
@inline prepare_derivative(::AbstractBracketingAlgorithm, prob) = nothing
@inline prepare_endpoints(::AbstractBracketingAlgorithm, left, right) = (left, right)
@inline promote_bracket(::AbstractBracketingAlgorithm, left, right, fl, fr) = (left, right)

@inline init_bracketing_state(alg, left, right, fl, fr, abstol) = nothing
@inline function init_bracketing_state(alg, left, right, fl, fr, abstol, df, dfl, dfr)
    return init_bracketing_state(alg, left, right, fl, fr, abstol)
end

@inline function accept_step(alg, left, right, fl, fr, t, ft, state, meta, abstol)
    return accept_step(alg, left, right, fl, fr, t, ft, state, meta)
end

@inline function bracketing_step(alg, f::F, left, right, fl, fr, state, abstol) where {F}
    nextfloat(left) == right && return left, right, fl, fr, left, fl, state, ReturnCode.FloatingPointLimit
    t, meta = propose_step(alg, left, right, fl, fr, state, abstol)
    t = clamp_interior(t, left, right)
    ft = f(t)
    iszero(ft) && return t, t, ft, ft, t, ft, state, ReturnCode.Success
    isnan(ft) && return left, right, fl, fr, t, ft, state, ReturnCode.Failure
    left, right, fl, fr, state = accept_step(alg, left, right, fl, fr, t, ft, state, meta, abstol)
    return left, right, fl, fr, t, ft, state, ReturnCode.Default
end

@inline function on_external_step(alg, left, right, fl, fr, t, ft, state)
    left, right, fl, fr = update_bracket(left, right, fl, fr, t, ft)
    return left, right, fl, fr, state
end

@inline function pre_step_check(
        ::AbstractBracketingAlgorithm, f, left, right, fl, fr, state, abstol
    )
    return false, left, fl, ReturnCode.Default
end

@inline function post_step_check(
        ::AbstractBracketingAlgorithm, old_left, old_right, left, right, fl, fr, t, ft,
        state, abstol
    )
    if abs((old_right - old_left) / 2) < abstol
        return true, t, ft, old_left, old_right, ReturnCode.Success
    end
    return false, t, ft, left, right, ReturnCode.Default
end

@inline function final_solution(
        ::AbstractBracketingAlgorithm, left, right, fl, fr, state, abstol
    )
    return left, fl, ReturnCode.MaxIters
end

@noinline function _throw_inplace(alg)
    throw(AssertionError("`$(nameof(typeof(alg)))` only supports out-of-place problems."))
end

@noinline function _warn_non_enclosing(verbose)
    @SciMLMessage(
        "The interval is not an enclosing interval, opposite signs at the \
    boundaries are required.",
        verbose, :non_enclosing_interval
    )
    return nothing
end

@inline function bracketing_abstol(::AbstractBracketingAlgorithm, left, right, abstol)
    return NonlinearSolveBase.get_tolerance(
        left, abstol, promote_type(eltype(left), eltype(right))
    )
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::AbstractBracketingAlgorithm, args...;
        maxiters = 1000, abstol = nothing, verbose = NonlinearVerbosity(), kwargs...
    )
    SciMLBase.isinplace(prob) && _throw_inplace(alg)
    verbose = normalize_verbose(verbose)
    df = prepare_derivative(alg, prob)

    f = Base.Fix2(prob.f, prob.p)
    left, right, exact_left, exact_right = ordered_bracket_endpoints(prob.tspan)
    left, right = prepare_endpoints(alg, left, right)
    abstol = bracketing_abstol(alg, left, right, abstol)

    return _solve_bracketing(
        prob, alg, f, df, left, right, exact_left, exact_right, abstol, maxiters, verbose
    )
end

@inline function _solve_bracketing(
        prob, alg, f::F, df::DF, left, right, exact_left, exact_right, abstol, maxiters, verbose
    ) where {F, DF}

    if _is_single_pass_deriv(df)
        fl, dfl = _eval_val_and_deriv(df, f, left)
        iszero(fl) && return build_exact_solution(prob, alg, left, fl, exact_left)
        isnan(fl) && return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.Failure)

        fr, dfr = _eval_val_and_deriv(df, f, right)
        iszero(fr) && return build_exact_solution(prob, alg, right, fr, exact_right)
        isnan(fr) && return build_bracketing_solution(prob, alg, right, fr, left, right, ReturnCode.Failure)
    else
        fl = f(left)
        iszero(fl) && return build_exact_solution(prob, alg, left, fl, exact_left)
        isnan(fl) && return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.Failure)
        dfl = df === nothing ? nothing : _eval_deriv(df, f, left, fl, left, right)

        fr = f(right)
        iszero(fr) && return build_exact_solution(prob, alg, right, fr, exact_right)
        isnan(fr) && return build_bracketing_solution(prob, alg, right, fr, left, right, ReturnCode.Failure)
        dfr = df === nothing ? nothing : _eval_deriv(df, f, right, fr, left, right)
    end

    left, right = promote_bracket(alg, left, right, fl, fr)

    if same_signs(fl, fr)
        _warn_non_enclosing(verbose)
        return build_bracketing_solution(prob, alg, left, fl, left, right, ReturnCode.InitialFailure)
    end

    state = init_bracketing_state(alg, left, right, fl, fr, abstol, df, dfl, dfr)
    for _ in 1:maxiters
        done, u, fu, retcode = pre_step_check(alg, f, left, right, fl, fr, state, abstol)
        done && return build_bracketing_solution(prob, alg, u, fu, left, right, retcode)

        old_left, old_right = left, right
        left, right, fl, fr, t, ft, state, status = bracketing_step(
            alg, f, left, right, fl, fr, state, abstol
        )
        if status == ReturnCode.Success
            return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
        elseif status == ReturnCode.Failure
            return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Failure)
        elseif status == ReturnCode.FloatingPointLimit
            u, fu, _ = final_solution(alg, left, right, fl, fr, state, abstol)
            return build_bracketing_solution(prob, alg, u, fu, left, right, ReturnCode.FloatingPointLimit)
        end

        done, u, fu, b1, b2, retcode = post_step_check(
            alg, old_left, old_right, left, right, fl, fr, t, ft, state, abstol
        )
        done && return build_bracketing_solution(prob, alg, u, fu, b1, b2, retcode)
    end

    u, fu, retcode = final_solution(alg, left, right, fl, fr, state, abstol)
    return build_bracketing_solution(prob, alg, u, fu, left, right, retcode)
end
