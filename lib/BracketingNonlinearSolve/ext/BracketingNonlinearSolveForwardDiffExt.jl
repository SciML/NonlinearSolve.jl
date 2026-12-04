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

struct KnownRoot{U}
    u::U
end
CommonSolve.solve(::IntervalNonlinearProblem, root::KnownRoot; kwargs...) = root

# The sensitivity is that of a step `t` from the solved point. ForwardDiff compares partials
# too, so `t` points into the bracket for `f` to see only dual states inside it.
for probT in (:DualIntervalNonlinearProblem, :DualBothIntervalNonlinearProblem)
    @eval function CommonSolve.solve(
            prob::$(probT){T, V, P}, alg::NewtonBisection, args...; kwargs...
        ) where {T, V, P}
        tspan, p = ForwardDiff.value.(prob.tspan), ForwardDiff.value.(prob.p)
        newprob = IntervalNonlinearProblem(prob.f, tspan, p; prob.kwargs...)
        sol = CommonSolve.solve(newprob, alg, args...; kwargs...)

        retcode = sol.retcode
        partials = nan_partials(V, Val(P))
        if SciMLBase.successful_retcode(retcode)
            prob.f(sol.u, p)   # `jac` may reuse the work of `f` at the same point
            slope = float(prob.f.jac(sol.u, p))
            if isfinite(slope) || has_state_derivative(prob.f.f, sol.u, tspan, p)
                inward = sol.u < maximum(tspan) ? 1 : -1
                residual(t, p) = isfinite(slope) ? slope * inward * t + prob.f(sol.u, p) :
                    prob.f(sol.u + inward * t, p)
                stepprob = IntervalNonlinearProblem{false}(residual, tspan, prob.p)
                _, step = nonlinearsolve_forwarddiff_solve(stepprob, KnownRoot(zero(sol.u)))
                partials = inward * step
            end
            if !all(isfinite, partials)
                retcode = ReturnCode.Failure
                partials = nan_partials(eltype(partials), Val(P))
            end
        end
        return newton_bisection_dual_solution(prob, alg, sol, Val(T), partials, retcode)
    end
end

function has_state_derivative(f, u, tspan, p)
    lo, hi = extrema(tspan)
    return lo < hi && applicable(f, Dual(u, one(u)), p)
end

function newton_bisection_dual_solution(
        prob, alg, sol, ::Val{T}, partials::Partials{P, V}, retcode
    ) where {T, P, V}
    W = dual_value_type(V, sol.u, sol.left, sol.right)
    tangents = convert(Partials{P, W}, partials)
    return SciMLBase.build_solution(
        prob, alg, Dual{T, W, P}(convert(W, sol.u), tangents), sol.resid;
        retcode, sol.stats, sol.original,
        left = Dual{T, W, P}(convert(W, sol.left), tangents),
        right = Dual{T, W, P}(convert(W, sol.right), tangents)
    )
end

# The primal solve only returns an exact coordinate if no working float equals it, so
# floating-point partials must not convert it.
function dual_value_type(::Type{V}, coordinates...) where {V}
    W = promote_type(V, map(typeof, coordinates)...)
    exact = any(x -> x isa Union{Integer, Rational}, coordinates)
    return exact && !(W <: Union{Integer, Rational}) ? Real : W
end

# The product also makes the partials of a nested dual `NaN`.
function nan_partials(::Type{V}, n::Val{P}) where {V, P}
    W = float(V)
    return Partials{P, W}(ntuple(_ -> convert(W, NaN) * one(W), n))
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
            partials = nan_partials(V, Val(P))
        elseif alg isa NewtonBisection && f_at_root isa Dual{T, <:Any, P}
            slope = float(ForwardDiff.value(T, f_orig.jac(sol.u, prob.p)))
            if isfinite(slope) && !iszero(slope)
                partials = -ForwardDiff.partials(f_at_root) / slope
            else
                retcode = ReturnCode.Failure
                partials = nan_partials(typeof(slope), Val(P))
            end
        elseif f_at_root isa Dual{T, V, P}
            # Mixed case: apply implicit function theorem via Dual secant step.
            # Evaluate f at the root (where f ≈ 0) and a nearby offset point
            # to get an accurate secant slope for df/dt.
            delta = sqrt(eps(V)) * max(one(V), abs(sol.u))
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
