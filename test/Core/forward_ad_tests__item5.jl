using NonlinearSolve, SimpleNonlinearSolve, BracketingNonlinearSolve
using ForwardDiff, SciMLBase, SciMLStructures, StaticArrays
using Test

const D = ForwardDiff.Dual{ForwardDiff.Tag{:inference, Float64}, Float64, 1}
dual(x) = D(x, ForwardDiff.Partials((1.0,)))

struct Structured{T}
    tunable::T
end
SciMLStructures.isscimlstructure(::Structured) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::Structured) =
    p.tunable, Structured, true
SciMLStructures.replace(::SciMLStructures.Tunable, ::Structured, vals) = Structured(vals)

# u^3 + u = 3 has du/dp = 1 / (3u^2 + 1)
const DUDP = 0.18460049422892552
value(p::Structured) = p.tunable
value(p::NamedTuple) = p.a
value(p::Tuple) = value(first(p))
value(p) = p
f(u, p) = u .^ 3 .+ u .- value(p)
f!(du, u, p) = (du .= f(u, p); nothing)

solve_cache(prob, alg) = solve!(init(prob, alg))
allocations(prob, alg) = @allocated solve(prob, alg)

containers = (
    ("flat", identity), ("NamedTuple", x -> (; a = x, b = 2)), ("Tuple", x -> (x, 1)),
    ("nested", x -> ((; a = x), :mode)), ("SciMLStructure", Structured),
)

@testset "Dual solves are inferred: $name p, $(nameof(S))" for (name, wrap) in containers,
        S in (SciMLBase.AutoSpecialize, SciMLBase.FullSpecialize)

    p = wrap(dual.([3.0, 3.0]))
    for u0 in ([1.0, 1.0], dual.([1.0, 1.0]))
        prob = NonlinearProblem(NonlinearFunction{true, S}(f!), u0, p)
        for alg in (NewtonRaphson(), Broyden(), Klement(), DFSane())
            for run in (solve, solve_cache)
                sol = @inferred run(prob, alg)
                @test sol.u isa Vector{D}
                @test ForwardDiff.partials.(sol.u, 1) ≈ [DUDP, DUDP]
            end
        end
        @test ForwardDiff.partials.((@inferred solve(prob, nothing)).u, 1) ≈ [DUDP, DUDP]
    end
end

@testset "Duals only in u0 are inferred" begin
    linear!(du, u, p) = (du .= u .- p.a; nothing)
    prob = NonlinearProblem(linear!, dual.([1.0, 1.0]), (; a = [3.0, 3.0]))
    for alg in (NewtonRaphson(), Broyden(; alpha = 1.0)), run in (solve, solve_cache)
        sol = @inferred run(prob, alg)
        @test sol.u isa Vector{D}
        @test ForwardDiff.value.(sol.u) == [3.0, 3.0]
        @test all(iszero, ForwardDiff.partials.(sol.u, 1))
    end
end

@testset "Scalar and static solves do not allocate: $name p" for (name, wrap) in (
        ("flat", identity), ("NamedTuple", x -> (; a = x)), ("SciMLStructure", Structured),
    )
    for (u0, x) in ((1.0, 3.0), (SA[1.0, 1.0], SA[3.0, 3.0])), w0 in (u0, dual.(u0))
        prob = NonlinearProblem(NonlinearFunction{false}(f), w0, wrap(dual.(x)))
        sol = @inferred solve(prob, SimpleNewtonRaphson())
        @test typeof(sol.u) === typeof(dual.(u0))
        @test all(≈(DUDP), ForwardDiff.partials.(sol.u, 1))
        allocations(prob, SimpleNewtonRaphson())
        @test allocations(prob, SimpleNewtonRaphson()) == 0
    end
end

@testset "Bracketing with Duals in tspan and structured p: $(nameof(typeof(alg)))" for alg in (
        Bisection(), ITP(), Brent(), Ridder(),
    )
    for tspan in ((0.0, 3.0), (dual(0.0), dual(3.0)))
        prob = IntervalNonlinearProblem{false}(f, tspan, (; a = dual(3.0)))
        # Julia 1.10 does not infer the residual type of `Bisection` with a Dual `tspan`,
        # whatever the type of `p`.
        sol = if VERSION < v"1.11" && alg isa Bisection && eltype(tspan) <: D
            solve(prob, alg)
        else
            @inferred solve(prob, alg)
        end
        @test ForwardDiff.partials(sol.u, 1) ≈ DUDP rtol = 1.0e-6
    end
end

@testset "Several partials and nested Duals through a NamedTuple" begin
    g(x) = solve(NonlinearProblem(f!, [1.0, 1.0], (; a = x)), NewtonRaphson()).u
    J = ForwardDiff.jacobian(g, [3.0, 3.0])
    @test J ≈ [DUDP 0; 0 DUDP]
    # d²u/dp² = -6u / (3u^2 + 1)^3
    u = only(solve(NonlinearProblem(f, [1.0], 3.0), NewtonRaphson()).u)
    h(x) = ForwardDiff.derivative(y -> first(g([y, y])), x)
    @test ForwardDiff.derivative(h, 3.0) ≈ -6u * DUDP^3
end

@testset "Differently tagged Duals in one p" begin
    g(u, p) = u .- p.x .* p.y
    inner(x, y) = only(solve(NonlinearProblem(g, [1.0], (; x, y)), NewtonRaphson()).u)
    mixed = ForwardDiff.derivative(x -> ForwardDiff.derivative(y -> inner(x, y), 5.0), 2.0)
    @test mixed ≈ 1

    gd(u, p) = u .- p[:x] .* p[:y]
    innerd(x, y) = only(
        solve(NonlinearProblem(gd, [1.0], Dict{Symbol, Real}(:x => x, :y => y)), NewtonRaphson()).u
    )
    mixedd = ForwardDiff.derivative(x -> ForwardDiff.derivative(y -> innerd(x, y), 5.0), 2.0)
    @test mixedd ≈ 1
end

@testset "Initialization that depends on p: $(nameof(typeof(alg)))" for alg in (
        NewtonRaphson(), Broyden(),
    )
    # q^3 + q = a is solved for q during initialization, and then u^2 = q.
    function rootprob(a)
        initprob = NonlinearProblem{false}((v, p) -> v .^ 3 .+ v .- p.a, [1.0], (; a))
        data = SciMLBase.OverrideInitData(
            initprob, (iprob, vp) -> remake(iprob; p = (; a = vp.p.a)), nothing,
            (vp, isol) -> (; a = vp.p.a, q = only(isol.u))
        )
        fn = NonlinearFunction{false}((u, p) -> u .^ 2 .- p.q; initialization_data = data)
        return NonlinearProblem(fn, [1.0], (; a, q = zero(a)))
    end
    q = ForwardDiff.value(only(solve(NonlinearProblem(f, [1.0], 3.0), NewtonRaphson()).u))
    for run in (solve, solve_cache)
        @test ForwardDiff.derivative(a -> only(run(rootprob(a), alg).u), 3.0) ≈ DUDP / (2 * sqrt(q))
    end
end

@testset "ForwardDiff honors initialization options: $name" for (name, alg, run) in (
        ("Newton solve", NewtonRaphson(), solve),
        ("Newton cache", NewtonRaphson(), (prob, alg; kwargs...) -> solve!(init(prob, alg; kwargs...))),
        ("simple solve", SimpleNewtonRaphson(), solve),
    )
    initprob = NonlinearProblem((u, _) -> u - 0.75, 0.0)
    data = SciMLBase.OverrideInitData(initprob, nothing, nothing, (prob, sol) -> sol.u)
    f = NonlinearFunction((u, p) -> u - p; initialization_data = data)
    prob = NonlinearProblem(f, 0.0, dual(0.25); initializealg = SciMLBase.NoInit())
    sol = run(prob, alg)
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.value(sol.u) ≈ 0.25
    @test ForwardDiff.partials(sol.u, 1) ≈ 1.0

    initialized = run(prob, alg; initializealg = SciMLBase.OverrideInit())
    @test SciMLBase.successful_retcode(initialized)
    @test initialized.u isa D
    @test ForwardDiff.value(initialized.u) ≈ 0.75
    @test iszero(ForwardDiff.partials(initialized.u, 1))
end
