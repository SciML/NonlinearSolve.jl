using SCCNonlinearSolve
include("setup_corerootfindtesting.jl")

using NonlinearSolveFirstOrder
using FunctionWrappers: FunctionWrapper

f(u, p) = u .- p
makeprobs() = [NonlinearProblem(f, [0.0], [2.0]), NonlinearProblem(f, [0.0], [0.0])]

# The concrete type of the stripped block solutions that the callbacks receive
ST = typeof(
    SciMLBase.strip_solution(
        SciMLBase.build_solution(
            makeprobs()[1], nothing, [0.0], [0.0]; retcode = ReturnCode.Success
        )
    )
)
@test isconcretetype(ST)
Hist = SubArray{ST, 1, Vector{ST}, Tuple{UnitRange{Int}}, true}

first_callback(p, sols) = nothing
function transfer(p, sols)
    isempty(sols) || (p[1] = sols[1].u[1])
    return nothing
end

wrap(g) = FunctionWrapper{Nothing, Tuple{Vector{Float64}, Hist}}(g)
decorate(w) = (p, sols) -> w(p, sols)

mutable struct MutableDecorator{F}
    const f::F
    calls::Int
end
(d::MutableDecorator)(p, sols) = (d.calls += 1; d.f(p, sols))
through_ref(r) = (p, sols) -> r[](p, sols)
through_vector(ws) = (p, sols) -> ws[1](p, sols)

@testset "callbacks typed on the concrete history view: $name" for (name, callbacks) in (
        "bare FunctionWrapper" => () -> [wrap(first_callback), wrap(transfer)],
        "closure over FunctionWrapper" =>
            () -> [decorate(wrap(first_callback)), decorate(wrap(transfer))],
        "nested closures" => () -> [first_callback, decorate(decorate(wrap(transfer)))],
        "Any-typed holder of a closure" =>
            () -> SciMLBase.Void{Any}.([first_callback, decorate(wrap(transfer))]),
        "typed wrapper after an untyped callback" => () -> Any[first_callback, wrap(transfer)],
        "mutable struct holding the wrapper" =>
            () -> [first_callback, MutableDecorator(wrap(transfer), 0)],
        "mutable struct holding a closure" =>
            () -> [first_callback, MutableDecorator(decorate(wrap(transfer)), 0)],
        "closure over a Ref of the wrapper" =>
            () -> [first_callback, through_ref(Ref(wrap(transfer)))],
        "closure over a vector of wrappers" =>
            () -> [first_callback, through_vector([wrap(transfer)])],
    )
    alg = SCCNonlinearSolve.SCCAlg(; nlalg = NewtonRaphson(), store_original = Val(true))
    makeprob() = SciMLBase.SCCNonlinearProblem(makeprobs(), callbacks())
    function check(sol)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u == [2.0, 2.0]
        return @test eltype(sol.original) === ST
    end

    check(solve(makeprob(), alg))
    check(solve!(init(makeprob(), alg)))

    cache = init(makeprob(), alg)
    step!(cache)
    check(solve!(cache))

    SciMLBase.reinit!(cache)
    step!(cache)
    step!(cache)
    check(solve!(cache))
end

@testset "each callback receives the history type it declares" begin
    ShortST = SciMLBase.NonlinearSolution{
        Float64, 1, Vector{Float64}, Vector{Float64},
        NamedTuple{(:p,), Tuple{Nothing}}, Nothing, Nothing, Nothing, Nothing, Nothing,
    }
    ShortHist = SubArray{ShortST, 1, Vector{ShortST}, Tuple{UnitRange{Int}}, true}
    short = FunctionWrapper{Nothing, Tuple{Vector{Float64}, ShortHist}}(transfer)
    prob = SciMLBase.SCCNonlinearProblem(
        [makeprobs(); NonlinearProblem(f, [0.0], [0.0])],
        Any[first_callback, wrap(transfer), short]
    )
    sol = solve(prob, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u == [2.0, 2.0, 2.0]

    # A callback holding both kinds of wrapper may call either, so it keeps the shared history
    choose(a, b) = (p, sols) -> isempty(p) ? a(p, sols) : b(p, sols)
    prob = SciMLBase.SCCNonlinearProblem(
        makeprobs(), [first_callback, choose(wrap(transfer), short)]
    )
    @test solve(prob, NewtonRaphson()).u == [2.0, 2.0]
end

@testset "callbacks holding mutable state" begin
    lk = ReentrantLock()
    locked(p, sols) = lock(() -> transfer(p, sols), lk)
    prob = SciMLBase.SCCNonlinearProblem(makeprobs(), [first_callback, locked])
    @test solve(prob, NewtonRaphson()).u == [2.0, 2.0]

    empty = Union{}[]
    holding(p, sols) = (isempty(empty); transfer(p, sols))
    prob = SciMLBase.SCCNonlinearProblem(makeprobs(), [first_callback, holding])
    @test solve(prob, NewtonRaphson()).u == [2.0, 2.0]
end
