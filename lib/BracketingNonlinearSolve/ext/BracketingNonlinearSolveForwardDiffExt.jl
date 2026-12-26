module BracketingNonlinearSolveForwardDiffExt

using CommonSolve: CommonSolve
using ForwardDiff: Dual
using NonlinearSolveBase: InternalAPI
using SciMLBase: IntervalNonlinearProblem

using BracketingNonlinearSolve: Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB,
    NewtonBracket

# Route Dual-`tspan` problems (with or without Duals in `p`) through
# `InternalAPI.forwarddiff_solve` for implicit derivatives and captured-Dual fallback.
const DualTspanIntervalNonlinearProblem{
    T,
    V,
    P,
} = IntervalNonlinearProblem{
    iip, <:Tuple{Dual{T, V, P}, Dual{T, V, P}},
} where {iip}

for algT in (Bisection, Brent, Alefeld, Falsi, ITP, Ridder, ModAB, NewtonBracket)
    @eval function CommonSolve.solve(
            prob::DualTspanIntervalNonlinearProblem, alg::$(algT), args...;
            kwargs...
        )
        return InternalAPI.forwarddiff_solve(prob, alg, args...; kwargs...)
    end
end

end
