module BracketingNonlinearSolveForwardDiffExt

using CommonSolve: CommonSolve
using ForwardDiff: ForwardDiff, Dual, Partials
using NonlinearSolveBase: nonlinearsolve_forwarddiff_solve, nonlinearsolve_dual_solution
using SciMLBase: SciMLBase, IntervalNonlinearProblem, IntervalNonlinearFunction, ReturnCode

using BracketingNonlinearSolve: Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB,
    NewtonBisection

const DualIntervalNonlinearProblem{
    T,
    V,
    P,
} = IntervalNonlinearProblem{
    uType, iip, <:Union{<:Dual{T, V, P}, <:AbstractArray{<:Dual{T, V, P}}},
} where {uType, iip}

for algT in (Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB)
    @eval function CommonSolve.solve(
            prob::DualIntervalNonlinearProblem{T, V, P}, alg::$(algT), args...;
            kwargs...
        ) where {T, V, P}
        sol, partials = nonlinearsolve_forwarddiff_solve(prob, alg, args...; kwargs...)
        dual_soln = nonlinearsolve_dual_solution(sol.u, partials, prob.p)
        return SciMLBase.build_solution(
            prob, alg, dual_soln, sol.resid;
            sol.retcode, sol.stats, sol.original,
            left = Dual{T, V, P}(sol.left, partials),
            right = Dual{T, V, P}(sol.right, partials)
        )
    end
end

# Disambiguate the parameter and endpoint methods when both carry duals.
const DualBothIntervalNonlinearProblem{
    T,
    V,
    P,
    W,
} = IntervalNonlinearProblem{
    iip, <:Tuple{Dual{T, W, P}, Dual{T, W, P}},
    <:Union{<:Dual{T, V, P}, <:AbstractArray{<:Dual{T, V, P}}},
} where {iip}

for algT in (Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB)
    @eval function CommonSolve.solve(
            prob::DualBothIntervalNonlinearProblem{T, V, P, V}, alg::$(algT), args...;
            kwargs...
        ) where {T, V, P}
        sol, partials = nonlinearsolve_forwarddiff_solve(prob, alg, args...; kwargs...)
        dual_soln = nonlinearsolve_dual_solution(sol.u, partials, prob.p)
        return SciMLBase.build_solution(
            prob, alg, dual_soln, sol.resid;
            sol.retcode, sol.stats, sol.original,
            left = Dual{T, V, P}(sol.left, partials),
            right = Dual{T, V, P}(sol.right, partials)
        )
    end
end

struct KnownRoot{S}
    sol::S
end
CommonSolve.solve(::IntervalNonlinearProblem, alg::KnownRoot; kwargs...) = alg.sol

# As ∂f/∂u comes from `jac`, the partials are those of the root of the residual linearized
# in the state, and `f` is only evaluated with a primal state.
for probT in (:DualIntervalNonlinearProblem, :DualBothIntervalNonlinearProblem)
    @eval function CommonSolve.solve(
            prob::$(probT){T, V, P}, alg::NewtonBisection, args...; kwargs...
        ) where {T, V, P}
        tspan, p = ForwardDiff.value.(prob.tspan), ForwardDiff.value.(prob.p)
        newprob = IntervalNonlinearProblem(prob.f, tspan, p; prob.kwargs...)
        sol = CommonSolve.solve(newprob, alg, args...; kwargs...)

        retcode = sol.retcode
        if SciMLBase.successful_retcode(retcode)
            slope = newton_bisection_slope(
                Base.Fix2(prob.f, p), Base.Fix2(prob.f.jac, p), sol.u, tspan
            )
            if isnan(slope)
                retcode = ReturnCode.Failure
                partials = nan_partials(typeof(slope), Val(P))
            else
                linearized(u, p) = slope * (u - sol.u) + prob.f(sol.u, p)
                linprob = IntervalNonlinearProblem{false}(linearized, tspan, prob.p)
                _, partials = nonlinearsolve_forwarddiff_solve(linprob, KnownRoot(sol))
            end
        else
            partials = nan_partials(float(V), Val(P))
        end
        return newton_bisection_dual_solution(prob, alg, sol, Val(T), partials, retcode)
    end
end

function newton_bisection_dual_solution(
        prob, alg, sol, ::Val{T}, partials::Partials{P, V}, retcode
    ) where {T, P, V}
    W = promote_type(typeof(sol.u), typeof(sol.left), typeof(sol.right), V)
    tangents = convert(Partials{P, W}, partials)
    return SciMLBase.build_solution(
        prob, alg, Dual{T, W, P}(convert(W, sol.u), tangents), sol.resid;
        retcode, sol.stats, sol.original,
        left = Dual{T, W, P}(convert(W, sol.left), tangents),
        right = Dual{T, W, P}(convert(W, sol.right), tangents)
    )
end

function newton_bisection_slope(f, df, u, tspan, fu = f(u))
    slope = float(df(u))
    if isfinite(slope)
        return iszero(slope) ? oftype(slope, NaN) : slope
    end
    t = newton_bisection_secant_point(u, extrema(tspan)...)
    t === nothing && return oftype(slope, NaN)
    secant = (f(t) - fu) / (t - u)
    return isfinite(secant) && !iszero(secant) ? secant : oftype(secant, NaN)
end

nan_partials(::Type{V}, n::Val{P}) where {V, P} = Partials{P, V}(ntuple(_ -> convert(V, NaN), n))

secant_offset(::Type{V}, u) where {V} = sqrt(eps(V)) * max(one(V), abs(u))

function newton_bisection_secant_point(u, lo, hi)
    x = float(u)
    below, above = x - float(lo), float(hi) - x
    offset = max(min(secant_offset(typeof(x), x), max(below, above) / 2), eps(x))
    upward = above > below
    t = upward ? x + offset : x - offset
    isfinite(t) && lo ≤ t ≤ hi && t != u && return t

    adjacent = upward ? (nextfloat(x), prevfloat(x)) : (prevfloat(x), nextfloat(x))
    for t in (adjacent..., x)
        isfinite(t) && lo ≤ t ≤ hi && t != u && return t
    end
    return nothing
end

# Handle the case where Duals are in tspan (bracket endpoints) rather than in p.
# This occurs in DiffEqBase callback root-finding where the integrator's time values
# are Dual numbers, but p is not passed to the IntervalNonlinearProblem.
#
# The derivative of the root w.r.t. the bracket position is zero (the root is where
# f=0, independent of bracket position). However, f's closure may capture Dual-valued
# state (e.g. from an ODE integrator differentiating w.r.t. parameters), making this
# a mixed case where dt*/dθ is nonzero via the implicit function theorem:
#   dt*/dθ = -(∂f/∂θ) / (∂f/∂t)
#
# We compute this by evaluating f at the root and a nearby offset point, then applying
# the secant formula in Dual arithmetic. The offset uses sqrt(ε) spacing so the secant
# slope is well-conditioned (unlike machine-precision brackets where rounding dominates).
# For NewtonBisection, ∂f/∂t at the root comes from `jac` instead.
# Using the same Dual tag T as the tspan avoids introducing a foreign tag that would
# conflict with the caller's type system (e.g. ODE interpolant buffers typed for T).

const DualTspanIntervalNonlinearProblem{
    T,
    V,
    P,
} = IntervalNonlinearProblem{
    iip, <:Tuple{Dual{T, V, P}, Dual{T, V, P}},
} where {iip}

for algT in (Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB, NewtonBisection)
    @eval function CommonSolve.solve(
            prob::DualTspanIntervalNonlinearProblem{T, V, P}, alg::$(algT), args...;
            kwargs...
        ) where {T, V, P}
        # Strip Duals from tspan and f returns (and its derivative) for the solver
        tspan = (ForwardDiff.value(prob.tspan[1]), ForwardDiff.value(prob.tspan[2]))
        f_orig = prob.f
        f_stripped(t, p) = ForwardDiff.value(f_orig(t, p))
        jac_stripped = SciMLBase.has_jac(f_orig) ?
            (t, p) -> ForwardDiff.value(f_orig.jac(t, p)) : nothing
        newf = IntervalNonlinearFunction{false}(f_stripped; jac = jac_stripped)
        newprob = IntervalNonlinearProblem{false}(newf, tspan, prob.p; prob.kwargs...)
        sol = CommonSolve.solve(newprob, alg, args...; kwargs...)

        retcode = sol.retcode
        failed_primal = alg isa NewtonBisection && !SciMLBase.successful_retcode(retcode)
        f_at_root = failed_primal ? nothing : f_orig(sol.u, prob.p)
        if failed_primal
            partials = nan_partials(float(V), Val(P))
        elseif alg isa NewtonBisection && f_at_root isa Dual{T, <:Any, P}
            slope = newton_bisection_slope(
                t -> ForwardDiff.value(T, f_orig(t, prob.p)),
                t -> ForwardDiff.value(T, f_orig.jac(t, prob.p)), sol.u, tspan,
                ForwardDiff.value(T, f_at_root)
            )
            if isnan(slope)
                retcode = ReturnCode.Failure
                partials = nan_partials(typeof(slope), Val(P))
            else
                partials = -ForwardDiff.partials(f_at_root) / slope
            end
        elseif f_at_root isa Dual{T, V, P}
            # Mixed case: apply implicit function theorem via Dual secant step.
            # Evaluate f at the root (where f ≈ 0) and a nearby offset point
            # to get an accurate secant slope for df/dt.
            delta = secant_offset(V, sol.u)
            t_hi = ForwardDiff.value(prob.tspan[2])
            t_lo = ForwardDiff.value(prob.tspan[1])
            if sol.u + delta ≤ t_hi
                t_other = sol.u + delta
            else
                t_other = sol.u - delta
            end
            f_at_other = f_orig(t_other, prob.p)

            zero_p = Partials{P, V}(ntuple(_ -> zero(V), Val(P)))
            a = Dual{T, V, P}(sol.u, zero_p)
            b = Dual{T, V, P}(t_other, zero_p)
            root_dual = a - f_at_root * (b - a) / (f_at_other - f_at_root)
            partials = ForwardDiff.partials(root_dual)
        else
            # Pure tspan-Dual case: derivative w.r.t. boundary is zero.
            partials = Partials{P, V}(ntuple(_ -> zero(V), Val(P)))
        end

        if alg isa NewtonBisection
            return newton_bisection_dual_solution(prob, alg, sol, Val(T), partials, retcode)
        end
        dual_u = Dual{T, V, P}(sol.u, partials)
        left = Dual{T, V, P}(sol.left, partials)
        right = Dual{T, V, P}(sol.right, partials)

        return SciMLBase.build_solution(
            prob, alg, dual_u, sol.resid;
            retcode, sol.stats, sol.original,
            left, right
        )
    end
end

end
