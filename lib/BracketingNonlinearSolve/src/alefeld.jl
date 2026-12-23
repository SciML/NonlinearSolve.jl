"""
    Alefeld()

An implementation of algorithm 4.2 from [Alefeld](https://dl.acm.org/doi/10.1145/210089.210111).

The paper brought up two new algorithms. Here choose to implement algorithm 4.2 rather than
algorithm 4.1 because, in certain sense, the second algorithm(4.2) is an optimal procedure.
"""
struct Alefeld <: AbstractBracketingAlgorithm end

function init_bracketing_state(::Alefeld, left, right, fl, fr, abstol)
    return (; d = left, fd = fl, e = left, fe = fl, first_step = true)
end

function on_external_step(::Alefeld, left, right, fl, fr, t, ft, state)
    if same_signs(fl, ft)
        d_new, fd_new = left, fl
        left, fl = t, ft
    else
        d_new, fd_new = right, fr
        right, fr = t, ft
    end
    e_new, fe_new = state.first_step ? (d_new, fd_new) : (state.d, state.fd)
    return left, right, fl, fr, (; d = d_new, fd = fd_new, e = e_new, fe = fe_new, first_step = false)
end

@inline function _alefeld_trial(c, left, right)
    cT = convert(typeof(left), c)
    (isfinite(cT) && left < cT < right) || (cT = safe_midpoint(left, right))
    return clamp_interior(cT, left, right)
end

function _alefeld_interp(a, fa, b, fb, d, fd, e, fe, k)
    if fa == fb || fa == fd || fa == fe || fb == fd || fb == fe || fd == fe
        return Impl.newton_quadratic(a, fa, b, fb, d, fd, k)
    end
    c = Impl.ipzero(a, fa, b, fb, d, fd, e, fe)
    if !isfinite(c) || c <= a || c >= b
        c = Impl.newton_quadratic(a, fa, b, fb, d, fd, k)
    end
    return c
end

function bracketing_step(
        ::Alefeld, f::F, a, b, fa, fb, state, abstol; stop_width = abstol
    ) where {F}
    (; d, fd, e, fe, first_step) = state
    if nextfloat(a) == b
        return a, b, fa, fb, a, fa, state, ReturnCode.FloatingPointLimit
    end

    if first_step
        c = safe_secant(a, fa, b, fb)
        c = _alefeld_trial(c, a, b)
        fc = f(c)
        iszero(fc) && return c, c, fc, fc, c, fc, state, ReturnCode.Success
        isnan(fc) && return a, b, fa, fb, c, fc, state, ReturnCode.Failure
        a, fa, b, fb, d, fd = Impl.bracket(a, fa, b, fb, c, fc)
        new_state = (; d, fd, e = d, fe = fd, first_step = false)
        return a, b, fa, fb, c, fc, new_state, ReturnCode.Default
    end

    a0, b0 = a, b
    # The first bracketing block
    c = _alefeld_interp(a, fa, b, fb, d, fd, e, fe, 2)
    c = _alefeld_trial(c, a, b)
    fc = f(c)
    iszero(fc) && return c, c, fc, fc, c, fc, state, ReturnCode.Success
    isnan(fc) && return a, b, fa, fb, c, fc, state, ReturnCode.Failure
    e, fe = d, fd
    a, fa, b, fb, d, fd = Impl.bracket(a, fa, b, fb, c, fc)
    if b - a < stop_width || nextfloat(a) == b
        return a, b, fa, fb, c, fc, (; d, fd, e, fe, first_step = false), ReturnCode.Default
    end

    # The second bracketing block
    c = _alefeld_interp(a, fa, b, fb, d, fd, e, fe, 3)
    c = _alefeld_trial(c, a, b)
    fc = f(c)
    iszero(fc) && return c, c, fc, fc, c, fc, state, ReturnCode.Success
    isnan(fc) && return a, b, fa, fb, c, fc, state, ReturnCode.Failure
    e, fe = d, fd
    a, fa, b, fb, d, fd = Impl.bracket(a, fa, b, fb, c, fc)
    if b - a < stop_width || nextfloat(a) == b
        return a, b, fa, fb, c, fc, (; d, fd, e, fe, first_step = false), ReturnCode.Default
    end

    # The third bracketing block (double-length secant step)
    u, fu = abs(fa) < abs(fb) ? (a, fa) : (b, fb)
    c = u - 2 * (b - a) / (fb - fa) * fu
    if !isfinite(c) || abs(c - u) > (b - a) / 2
        c = safe_midpoint(a, b)
    end
    c = _alefeld_trial(c, a, b)
    fc = f(c)
    iszero(fc) && return c, c, fc, fc, c, fc, state, ReturnCode.Success
    isnan(fc) && return a, b, fa, fb, c, fc, state, ReturnCode.Failure
    ā, fā, b̄, fb̄, d̄, fd̄ = Impl.bracket(a, fa, b, fb, c, fc)
    if b̄ - ā < stop_width || nextfloat(ā) == b̄
        return ā, b̄, fā, fb̄, c, fc, (; d = d̄, fd = fd̄, e = d, fe = fd, first_step = false), ReturnCode.Default
    end

    # The fourth bracketing block (bisect if bracket didn't shrink by half)
    if b̄ - ā < (b0 - a0) / 2
        a, fa, b, fb, d, fd, e, fe = ā, fā, b̄, fb̄, d̄, fd̄, d, fd
        last_c, last_fc = c, fc
    else
        e, fe = d, fd
        c = safe_midpoint(ā, b̄)
        fc = f(c)
        iszero(fc) && return c, c, fc, fc, c, fc, state, ReturnCode.Success
        isnan(fc) && return ā, b̄, fā, fb̄, c, fc, state, ReturnCode.Failure
        a, fa, b, fb, d, fd = Impl.bracket(ā, fā, b̄, fb̄, c, fc)
        last_c, last_fc = c, fc
    end

    return a, b, fa, fb, last_c, last_fc, (; d, fd, e, fe, first_step = false), ReturnCode.Default
end

function SciMLBase.__solve(
        prob::IntervalNonlinearProblem, alg::Alefeld, args...;
        maxiters = 1000, abstol = nothing, verbose = NonlinearVerbosity(), kwargs...
    )
    @assert !SciMLBase.isinplace(prob) "`Alefeld` only supports out-of-place problems."
    verbose = normalize_verbose(verbose)

    f = Base.Fix2(prob.f, prob.p)
    left, right, exact_left, exact_right = ordered_bracket_endpoints(prob.tspan)
    fl, fr = f(left), f(right)

    abstol = NonlinearSolveBase.get_tolerance(
        left, abstol, promote_type(eltype(left), eltype(right))
    )

    init_sol = check_initial_bracket(
        prob, alg, left, right, fl, fr, verbose; exact_left, exact_right
    )
    init_sol === nothing || return init_sol

    state = init_bracketing_state(alg, left, right, fl, fr, abstol)
    stop_width = 2 * abstol
    for _ in 1:maxiters
        left, right, fl, fr, t, ft, state, status = bracketing_step(
            alg, f, left, right, fl, fr, state, abstol; stop_width
        )
        if status == ReturnCode.Success
            return build_exact_solution(prob, alg, t, ft, ReturnCode.Success)
        elseif status == ReturnCode.FloatingPointLimit
            return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.FloatingPointLimit)
        elseif status == ReturnCode.Failure
            return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Failure)
        elseif right - left < stop_width
            return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.Success)
        elseif nextfloat(left) == right
            return build_bracketing_solution(prob, alg, t, ft, left, right, ReturnCode.FloatingPointLimit)
        end
    end

    u, fu = abs(fl) <= abs(fr) ? (left, fl) : (right, fr)
    return build_bracketing_solution(prob, alg, u, fu, left, right, ReturnCode.MaxIters)
end
