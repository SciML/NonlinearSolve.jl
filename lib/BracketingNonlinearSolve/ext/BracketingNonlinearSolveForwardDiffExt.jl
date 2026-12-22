module BracketingNonlinearSolveForwardDiffExt

using CommonSolve: CommonSolve
using ForwardDiff: ForwardDiff, Dual, Partials
using NonlinearSolveBase: InternalAPI
using SciMLBase: SciMLBase, IntervalNonlinearProblem, IntervalNonlinearFunction

using BracketingNonlinearSolve: Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB

function _solve_dual_secant(prob, alg, ::Type{Dual{T, V, P}}, args...; kwargs...) where {T, V, P}
    # Strip Duals from tspan and f returns for the solver
    tspan = (ForwardDiff.value(prob.tspan[1]), ForwardDiff.value(prob.tspan[2]))
    f_orig = prob.f
    # `p` may hold Duals, so it is captured: passed as a parameter, it would make the
    # inner solve differentiate the root a second time.
    f_stripped(t, _) = ForwardDiff.value(f_orig(t, prob.p))
    newprob = IntervalNonlinearProblem{false}(
        IntervalNonlinearFunction{false}(f_stripped), tspan; prob.kwargs...
    )
    sol = CommonSolve.solve(newprob, alg, args...; kwargs...)

    # Check if f's closure captures Dual-valued state (mixed case).
    # Both calls use Float64 time inputs, so they pass through ODE interpolants
    # without type conflicts. The Dual return comes from the closure's state.
    f_at_root = f_orig(sol.u, prob.p)

    if f_at_root isa Dual{T, V, P}
        # Mixed case: apply implicit function theorem via Dual secant step.
        # Evaluate f at the root (where f ≈ 0) and a nearby offset point
        # to get an accurate secant slope for df/dt.
        delta = sqrt(eps(V)) * max(one(V), abs(sol.u))
        t_hi = ForwardDiff.value(prob.tspan[2])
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

    dual_u = Dual{T, V, P}(sol.u, partials)
    left = Dual{T, V, P}(sol.left, partials)
    right = Dual{T, V, P}(sol.right, partials)

    return SciMLBase.build_solution(
        prob, alg, dual_u, sol.resid;
        sol.retcode, sol.stats, sol.original,
        left, right
    )
end

# Duals in `tspan` (with or without Duals in `p`). Prefer `InternalAPI.forwarddiff_solve`
# for exact implicit derivatives and captured-Dual fallback; keep `_solve_dual_secant` as
# a defensive fallback if the hook declines.
const DualTspanIntervalNonlinearProblem{
    T,
    V,
    P,
} = IntervalNonlinearProblem{
    iip, <:Tuple{Dual{T, V, P}, Dual{T, V, P}},
} where {iip}

for algT in (Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB)
    @eval function CommonSolve.solve(
            prob::DualTspanIntervalNonlinearProblem{T, V, P}, alg::$(algT), args...;
            kwargs...
        ) where {T, V, P}
        sol = InternalAPI.forwarddiff_solve(prob, alg, args...; kwargs...)
        sol === nothing || return sol
        return _solve_dual_secant(prob, alg, Dual{T, V, P}, args...; kwargs...)
    end
end

end
