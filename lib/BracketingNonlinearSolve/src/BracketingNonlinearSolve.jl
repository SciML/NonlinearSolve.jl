"""
    BracketingNonlinearSolve

Interval root-finding algorithms for `IntervalNonlinearProblem`.

This subpackage provides scalar bracketing methods such as `Bisection`, `Brent`,
`ITP`, and `Ridder`. Use these algorithms when the root is known to lie inside an
interval and the problem can be represented as an `IntervalNonlinearProblem`.

### Example

```julia
using BracketingNonlinearSolve, SciMLBase

prob = IntervalNonlinearProblem((u, p) -> u^2 - p, (0.0, 2.0), 2.0)
sol = solve(prob, ITP())
```
"""
module BracketingNonlinearSolve

using ADTypes: AbstractADType, AutoFiniteDiff, AutoForwardDiff
using ConcreteStructs: @concrete
using DifferentiationInterface: DifferentiationInterface
using FiniteDiff: FiniteDiff
using PrecompileTools: @compile_workload, @setup_workload
using Reexport: @reexport

using CommonSolve: CommonSolve, solve
using NonlinearSolveBase: NonlinearSolveBase, AbstractNonlinearSolveAlgorithm,
    NonlinearVerbosity
using SciMLBase: SciMLBase, AbstractNonlinearProblem, IntervalNonlinearProblem, ReturnCode
using SciMLLogging: @SciMLMessage, AbstractVerbosityPreset, None

abstract type AbstractBracketingAlgorithm <: AbstractNonlinearSolveAlgorithm end

include("utils.jl")
include("common.jl")

include("alefeld.jl")
include("bisection.jl")
include("brent.jl")
include("falsi.jl")
include("itp.jl")
include("muller.jl")
include("ridder.jl")
include("modAB.jl")
include("newton_bracket.jl")
if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :NonlinearAlgSpec)
    include("alg_specs.jl")
end

# A verbosity preset becomes a `NonlinearVerbosity`; any other `verbose` passes through unchanged.
nonlinear_verbosity(verbose::NonlinearVerbosity) = verbose
nonlinear_verbosity(verbose::AbstractVerbosityPreset) = NonlinearVerbosity(verbose)
nonlinear_verbosity(verbose) = verbose

# Default Algorithm
function CommonSolve.solve(prob::IntervalNonlinearProblem; kwargs...)
    return CommonSolve.solve(prob, ModAB(); kwargs...)
end

function CommonSolve.solve(prob::IntervalNonlinearProblem, nothing, args...; kwargs...)
    return CommonSolve.solve(prob, ModAB(), args...; kwargs...)
end

function CommonSolve.solve(
        prob::IntervalNonlinearProblem,
        alg::AbstractBracketingAlgorithm, args...; sensealg = nothing, kwargs...
    )
    # IntervalNonlinearProblem kwargs are solver options (SciMLBase contract). Merge
    # here so they bind before __solve defaults (e.g. abstol = nothing). Solve kwargs
    # override problem kwargs, matching NonlinearSolveBase.solve_call.
    kwargs = isempty(prob.kwargs) ? kwargs : merge(values(prob.kwargs)::NamedTuple, kwargs)
    if haskey(kwargs, :verbose)
        kwargs = (; kwargs..., verbose = nonlinear_verbosity(kwargs[:verbose]))
    end
    return bracketingnonlinear_solve_up(
        prob::IntervalNonlinearProblem, sensealg, prob.p, alg, args...; kwargs...
    )
end

function bracketingnonlinear_solve_up(
        prob::IntervalNonlinearProblem, sensealg, p, alg, args...; kwargs...
    )
    sol = NonlinearSolveBase.InternalAPI.forwarddiff_solve(
        prob, alg, args...; primal = SciMLBase.__solve, kwargs...
    )
    sol === nothing || return sol
    return SciMLBase.__solve(prob, alg, args...; kwargs...)
end

# Without this, the generic fallback in NonlinearSolveBase calls `solve` again and
# overflows the stack.
function SciMLBase.__solve(
        prob::AbstractNonlinearProblem, alg::AbstractBracketingAlgorithm, args...; kwargs...
    )
    throw(ArgumentError("$(nameof(typeof(alg))) is a bracketing method and needs an \
                         `IntervalNonlinearProblem`, but got a `$(nameof(typeof(prob)))`. \
                         Give the bracket with `IntervalNonlinearProblem(f, (left, right), p)`."))
end

@setup_workload begin
    for T in (Float32, Float64)
        prob_brack = IntervalNonlinearProblem{false}(
            (u, p) -> u^2 - p, T.((0.0, 2.0)), T(2)
        )
        algs = (ModAB(),)

        @compile_workload begin
            @sync for alg in algs
                Threads.@spawn CommonSolve.solve(prob_brack, alg; abstol = 1.0e-6)
            end
        end
    end
end

@reexport using SciMLBase, NonlinearSolveBase

export Alefeld, Bisection, Brent, Falsi, ITP, Muller, Ridder, ModAB, NewtonBracket,
    NewtonBisection

end
