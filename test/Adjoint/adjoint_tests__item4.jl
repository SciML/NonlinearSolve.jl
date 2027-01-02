using NonlinearSolve, SciMLBase, SciMLSensitivity, Zygote, Enzyme, Test
using ChainRulesCore: ChainRulesCore, Tangent, ZeroTangent
using SciMLStructures: SciMLStructures, Tunable

# The `solve_up` reverse rule must forward the whole solution cotangent to the
# backpass. Symbolic-indexing pullbacks such as `sol[obs]` return structural
# cotangents `(u = ..., prob = (p = ...))`: `u` can be zero while `prob.p`
# carries the parameter cotangent. Stripping the tangent to `∂sol.u` silently
# dropped that channel, producing zero gradients for observed-only losses.
#
# Consuming the structural tangent also requires the SciMLSensitivity release
# carrying https://github.com/SciML/SciMLSensitivity.jl/pull/1670 — older releases
# index `Δ.u` directly and cannot handle `u === ZeroTangent()`.
if Base.pkgversion(SciMLSensitivity) > v"7.119.8"
    @testset "structural solution cotangent reaches the backpass" begin
        ff(u, p) = u .^ 2 .- p
        nlprob = NonlinearProblem{false}(ff, [1.0, 2.0], [3.0, 2.0])
        _, pb = ChainRulesCore.rrule(
            NonlinearSolveBase.solve_up, nlprob, nothing,
            nlprob.u0, nlprob.p, NewtonRaphson();
            originator = SciMLBase.ChainRulesOriginator()
        )
        # u* = sqrt(p): the state-only cotangent gives dp = [1/(2√3), 1/(2√2)];
        # a `prob.p` cotangent must accumulate on top of it.
        state_only = pb(Tangent{Any}(u = [1.0, 1.0]))[5]
        @test state_only ≈ [1 / (2 * sqrt(3.0)), 1 / (2 * sqrt(2.0))] atol = 1.0e-8
        param_only = pb(Tangent{Any}(u = ZeroTangent(), prob = (p = [0.5, 0.5],)))[5]
        @test param_only ≈ [0.5, 0.5] atol = 1.0e-8
        both = pb(Tangent{Any}(u = [1.0, 1.0], prob = (p = [0.5, 0.5],)))[5]
        @test both ≈ [0.5 + 1 / (2 * sqrt(3.0)), 0.5 + 1 / (2 * sqrt(2.0))] atol = 1.0e-8
    end
end

# The same with Enzyme, for an array and for a structure like ModelingToolkit's parameters.
struct Coefficients
    values::Vector{Float64}
end
SciMLStructures.isscimlstructure(::Coefficients) = true
SciMLStructures.ismutablescimlstructure(::Coefficients) = true
SciMLStructures.canonicalize(::Tunable, c::Coefficients) = c.values, Coefficients, true
SciMLStructures.replace(::Tunable, ::Coefficients, values) = Coefficients(values)
SciMLStructures.replace!(::Tunable, c::Coefficients, values) = (c.values .= values; nothing)

@testset "Enzyme gradient of a loss that reads `prob.p`: $(nameof(typeof(p)))" for (p, values) in (
        ([3.0, 2.0], identity), (Coefficients([3.0, 2.0]), c -> c.values),
    )
    function loss(p)
        prob = NonlinearProblem{false}((u, p) -> u .^ 2 .- values(p), [1.0, 1.0], p)
        sol = solve(prob, NewtonRaphson())
        return sum(values(sol.prob.p) .* sol.u)
    end
    # u = sqrt.(p), so the loss is sum(p .^ 1.5)
    gradient = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(loss), p)
    @test values(gradient[1]) ≈ 1.5 .* sqrt.([3.0, 2.0])
end
