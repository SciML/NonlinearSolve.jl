using SCCNonlinearSolve
include("setup_corerootfindtesting.jl")

using NonlinearSolveFirstOrder
using SCCNonlinearSolve
using FunctionWrappers: FunctionWrapper
using ADTypes: AutoFiniteDiff

# Define two nonlinear SCC subproblems with actual parameter coupling.
# Problem 1: cos(u2) - u1 = 0, sin(u1 + u2) + u2 = 0
#   (no dependencies on other components)
function f1_raw(du, u, p)
    du[1] = cos(u[2]) - u[1]
    du[2] = sin(u[1] + u[2]) + u[2]
    return nothing
end

# Problem 2: 2u2 + u1 + p[1] = 0, u3^2 + u2 = 0, u1^2 + u3 = 0
#   p[1] receives u1 from component 1's solution via explicitfun2
function f2_raw(du, u, p)
    du[1] = 2u[2] + u[1] + p[1]
    du[2] = u[3]^2 + u[2]
    du[3] = u[1]^2 + u[3]
    return nothing
end

# Wrap the residual functions with FunctionWrapper to unify their types.
FW = FunctionWrapper{Nothing, Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}}
f1_wrapped = FW(f1_raw)
f2_wrapped = FW(f2_raw)
@test typeof(f1_wrapped) === typeof(f2_wrapped)

# Create NonlinearFunctions with FullSpecialize (FunctionWrapper handles type unification)
nf1 = NonlinearFunction{true, SciMLBase.FullSpecialize}(f1_wrapped)
nf2 = NonlinearFunction{true, SciMLBase.FullSpecialize}(f2_wrapped)
@test typeof(nf1) === typeof(nf2)

# Create problems with the same p type so all problems have identical concrete type
prob1 = NonlinearProblem(nf1, zeros(2), zeros(3))
prob2 = NonlinearProblem(nf2, zeros(3), zeros(3))
@test typeof(prob1) === typeof(prob2)

# Store as Vector (not Tuple) to exercise the vector branch of iteratively_build_sols
probs = [prob1, prob2]

# Explicit transfer functions with actual parameter coupling:
# - explicitfun1: no-op (first component has no dependencies)
# - explicitfun2: transfers u[1] from component 1's solution into component 2's p[1]
explicitfun1_raw(p, sols) = nothing
function explicitfun2_raw(p, sols)
    p[1] = sols[1].u[1]
    return nothing
end

# Wrap explicitfuns with FunctionWrapper for type unification.
# The stripped solution type is deterministic — compute it from u0 type.
uType = Vector{Float64}
SSol = SciMLBase.NonlinearSolution{
    Float64, 1, uType, uType,
    NamedTuple{(:p,), Tuple{Nothing}}, Nothing, Nothing, Nothing, Nothing, Nothing,
}
SolsView = SubArray{SSol, 1, Vector{SSol}, Tuple{UnitRange{Int64}}, true}
EFW = FunctionWrapper{Nothing, Tuple{Vector{Float64}, SolsView}}
ef1_wrapped = EFW(explicitfun1_raw)
ef2_wrapped = EFW(explicitfun2_raw)

# Verify both FunctionWrapper types are identical -- the whole point of wrapping
@test typeof(ef1_wrapped) === typeof(ef2_wrapped)

# Pass wrapped explicitfuns directly as a Vector (no Void{Any} wrapping)
explicitfuns = [ef1_wrapped, ef2_wrapped]

# Create SCCNonlinearProblem with Vector inputs
sccprob = SciMLBase.SCCNonlinearProblem(probs, explicitfuns)
@test sccprob.probs isa AbstractVector

# Use AutoFiniteDiff since FunctionWrapper enforces strict Float64 signatures
# and cannot accept ForwardDiff.Dual arguments
scc_alg = SCCNonlinearSolve.SCCAlg(
    nlalg = NewtonRaphson(; autodiff = AutoFiniteDiff()), linalg = nothing
)

# First solve
scc_sol = solve(sccprob, scc_alg)
@test SciMLBase.successful_retcode(scc_sol)

# Default: original is nothing (store_original = Val(false))
@test scc_sol.original === nothing

# With store_original = Val(true): original contains sub-solutions
scc_alg_debug = SCCNonlinearSolve.SCCAlg(
    nlalg = NewtonRaphson(; autodiff = AutoFiniteDiff()),
    linalg = nothing,
    store_original = Val(true),
)
scc_sol_debug = solve(sccprob, scc_alg_debug)
@test SciMLBase.successful_retcode(scc_sol_debug)
@test scc_sol_debug.original !== nothing
@test eltype(scc_sol_debug.original) !== Any
@test isconcretetype(eltype(scc_sol_debug.original))

# Verify correctness against a reference full-system solve.
# The coupled system is:
#   du[1] = cos(u[2]) - u[1]
#   du[2] = sin(u[1] + u[2]) + u[2]
#   du[3] = 2u[4] + u[3] + u[1]   (p[1] = u[1] from component 1)
#   du[4] = u[5]^2 + u[4]
#   du[5] = u[3]^2 + u[5]
function f_full(du, u, p)
    du[1] = cos(u[2]) - u[1]
    du[2] = sin(u[1] + u[2]) + u[2]
    du[3] = 2u[4] + u[3] + u[1]
    du[4] = u[5]^2 + u[4]
    du[5] = u[3]^2 + u[5]
    return
end
ref_prob = NonlinearProblem(f_full, zeros(5))
ref_sol = solve(ref_prob, NewtonRaphson())
@test scc_sol.u ≈ ref_sol.u atol = 1.0e-10

# Second solve should not trigger recompilation (compile_time requires Julia 1.11+)
if VERSION >= v"1.11"
    stats = @timed solve(sccprob, scc_alg)
    @test stats.compile_time == 0.0
end

@testset "Forwarding to an explicit FunctionWrapper" begin
    forwarded_probs = [
        NonlinearProblem(nf1, zeros(2), zeros(3)),
        NonlinearProblem(nf2, zeros(3), zeros(3)),
    ]
    forward_calls = Ref(0)
    function forward(p, sols)
        forward_calls[] += 1
        return ef2_wrapped(p, sols)
    end
    forwarded = SciMLBase.SCCNonlinearProblem(forwarded_probs, Any[explicitfun1_raw, forward])
    sol = solve(forwarded, scc_alg_debug)
    @test SciMLBase.successful_retcode(sol)
    @test forward_calls[] == 1
    @test forwarded_probs[2].p[1] == sol.original[1].u[1]
    @test sol.u ≈ ref_sol.u atol = 1.0e-10
    @test isconcretetype(eltype(sol.original))
end

struct SCCWrappedRetcode
    code::SciMLBase.ReturnCode.T
end

Base.convert(::Type{SciMLBase.ReturnCode.T}, retcode::SCCWrappedRetcode) = retcode.code

struct SCCWrappedRetcodeAlgorithm <: SciMLBase.AbstractNonlinearAlgorithm end

function SciMLBase.solve(prob::NonlinearProblem, ::SCCWrappedRetcodeAlgorithm; kwargs...)
    sol = solve(prob, NewtonRaphson(; autodiff = AutoFiniteDiff()); kwargs...)
    retcode = length(prob.u0) == 2 ? SCCWrappedRetcode(sol.retcode) : sol.retcode
    return SciMLBase.build_solution(prob, nothing, sol.u, sol.resid; retcode)
end

@testset "Different subsolution return-code types" begin
    alg = SCCNonlinearSolve.SCCAlg(; nlalg = SCCWrappedRetcodeAlgorithm(), store_original = Val(true))
    prob = SciMLBase.SCCNonlinearProblem(probs, [explicitfun1_raw, explicitfun2_raw])
    sol = solve(prob, alg)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ ref_sol.u atol = 1.0e-10
    for (subprob, subsol) in zip(probs, sol.original)
        @test subsol.retcode === solve(subprob, alg.nlalg).retcode
    end
end

scc_native_history_read(sols) = 10.0
scc_native_history_read(sols::SubArray{<:Any, 1, <:Vector}) = only(sols[1].u)
scc_native_history_transfer(p, sols) = (p[1] = scc_native_history_read(sols); nothing)

@testset "Ordinary callbacks keep native history dispatch" begin
    f = NonlinearFunction{false}((u, p) -> u .- p; jac = (u, p) -> ones(1, 1))
    makeprob() = SciMLBase.SCCNonlinearProblem(
        [NonlinearProblem(f, [0.0], [2.0]), NonlinearProblem(f, [0.0], [0.0])],
        [Returns(nothing), scc_native_history_transfer]
    )
    alg = SCCNonlinearSolve.SCCAlg(; nlalg = NewtonRaphson())

    function check_native_history_solution(sol)
        @test sol.retcode === SciMLBase.ReturnCode.Success
        @test sol.u == [2.0, 2.0]
        @test iszero(sol.resid)
    end

    check_native_history_solution(solve(makeprob(), alg))
    check_native_history_solution(solve!(init(makeprob(), alg)))

    cache = init(makeprob(), alg)
    step!(cache)
    check_native_history_solution(solve!(cache))

    stepped = init(makeprob(), alg)
    step!(stepped)
    step!(stepped)
    check_native_history_solution(solve!(stepped))

    reinitialized = init(makeprob(), alg)
    step!(reinitialized)
    SciMLBase.reinit!(reinitialized)
    check_native_history_solution(solve!(reinitialized))
end
