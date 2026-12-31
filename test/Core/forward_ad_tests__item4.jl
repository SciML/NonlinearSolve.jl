using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, SparseArrays, StaticArrays
using Test

# Compute structured parameter sensitivities implicitly. In quasi-Newton iteration,
# the update denominators can vanish in value while their partials do not.
# SciML/NonlinearSolve.jl#1283, SciML/ModelingToolkit.jl#5125.

const NCHAIN = 4

# u_i^3 + u_i + u_{i-1} = p_i
function chain_f!(du, u, p)
    du[1] = u[1]^3 + u[1] - p[1]
    for i in 2:NCHAIN
        du[i] = u[i]^3 + u[i] + u[i - 1] - p[i]
    end
    return du
end

pvals = [1.5, 2.5, 3.5, 4.5]

function jacobian_chain(u)
    J = zeros(NCHAIN, NCHAIN)
    for i in 1:NCHAIN
        J[i, i] = 3u[i]^2 + 1
        i > 1 && (J[i, i - 1] = 1.0)
    end
    return J
end

# ∂f/∂p = -I ⇒ du/dp = J_u⁻¹
function expected_partials(pv)
    u = solve(
        NonlinearProblem(NonlinearFunction(chain_f!), ones(NCHAIN), pv),
        NewtonRaphson()
    ).u
    return inv(jacobian_chain(u))
end

const EXPECTED = expected_partials(pvals)
const PARTIAL_TOL = 1.0e-6

# Seed direction e_i: dual_j = p_j + δ_ij ε, so partials(u_k)[1] = ∂u_k/∂p_i.
duals_i(i) = ForwardDiff.Dual{:testtag}.(pvals, [j == i ? 1.0 : 0.0 for j in 1:NCHAIN])
extract(sol) = map(uᵢ -> ForwardDiff.partials(uᵢ)[1], sol.u)

@testset "Duals in NamedTuple/Tuple parameters" begin
    for (name, p_of, getp) in (
            ("NamedTuple", θ -> (; tunable = θ), p -> p.tunable),
            ("Tuple", θ -> (θ,), p -> p[1]),
        )
        @testset "$name" for alg in (Broyden(), Klement(), NewtonRaphson())
            prob = NonlinearProblem(
                NonlinearFunction((du, u, p) -> chain_f!(du, u, getp(p))),
                ones(NCHAIN), p_of(duals_i(2))
            )
            sol = solve(prob, alg)
            @test sol.retcode == ReturnCode.Success
            @test ForwardDiff.value.(sol.u) ≈
                solve(
                NonlinearProblem(NonlinearFunction(chain_f!), ones(NCHAIN), pvals), alg,
            ).u
            @test extract(sol) ≈ EXPECTED[:, 2] rtol = PARTIAL_TOL
        end
    end
end

# Minimal SciMLStructures parameter container, mirroring how ModelingToolkit's
# `MTKParameters` exposes its tunable buffer.
struct StructuredParams{T, C}
    tunable::T
    constants::C
end
SciMLStructures.isscimlstructure(::StructuredParams) = true
SciMLStructures.ismutablescimlstructure(::StructuredParams) = true
SciMLStructures.hasportion(::SciMLStructures.Tunable, ::StructuredParams) = true
SciMLStructures.hasportion(::SciMLStructures.Constants, ::StructuredParams) = true
SciMLStructures.hasportion(::SciMLStructures.AbstractPortion, ::StructuredParams) = false
function SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::StructuredParams)
    return p.tunable, vals -> StructuredParams(vals, p.constants), true
end
function SciMLStructures.canonicalize(::SciMLStructures.Constants, p::StructuredParams)
    return p.constants, vals -> StructuredParams(p.tunable, vals), true
end
# `MTKParameters` returns an empty `Union{}` buffer for a portion without values.
SciMLStructures.canonicalize(::SciMLStructures.Caches, ::StructuredParams) =
    SVector{0, Union{}}(), identity, true
SciMLStructures.replace(::SciMLStructures.Tunable, p::StructuredParams, vals) =
    StructuredParams(vals, p.constants)
SciMLStructures.replace(::SciMLStructures.Constants, p::StructuredParams, vals) =
    StructuredParams(p.tunable, vals)

@testset "Duals in SciMLStructure parameters" begin
    for (name, p_of) in (
            ("bare SciMLStructure", θ -> StructuredParams(θ, [0.0])),
            (
                "DespecializedParameters",
                θ -> SciMLBase.DespecializedParameters(StructuredParams(θ, [0.0])),
            ),
        )
        @testset "$name" for alg in (Broyden(), Klement(), NewtonRaphson())
            prob = NonlinearProblem(
                NonlinearFunction((du, u, p) -> chain_f!(du, u, p.tunable)),
                ones(NCHAIN), p_of(duals_i(3))
            )
            sol = solve(prob, alg)
            @test sol.retcode == ReturnCode.Success
            @test extract(sol) ≈ EXPECTED[:, 3] rtol = PARTIAL_TOL
        end
    end
end

@testset "Quasi-Newton partial corruption" begin
    # The root (1, 1) is independent of p[1], so all partials are zero. Iterating in Dual
    # arithmetic leaves errors of order 1e-5 in them.
    function rosen!(du, u, p)
        du[1] = p[1] * (1 - u[1])
        du[2] = 10 * (u[2] - u[1]^2)
        return du
    end
    for (name, p) in (
            ("NamedTuple", (; tunable = [ForwardDiff.Dual{:testtag}(1.0, 1.0)])),
            ("Tuple", ([ForwardDiff.Dual{:testtag}(1.0, 1.0)],)),
        )
        pfun = p isa NamedTuple ? (p -> p.tunable) : (p -> p[1])
        @testset "$name" for alg in (Broyden(), Klement())
            prob = NonlinearProblem(
                NonlinearFunction((du, u, p) -> rosen!(du, u, pfun(p))),
                [-1.2, 1.0], p
            )
            sol = solve(prob, alg; maxiters = 2000)
            @test sol.retcode == ReturnCode.Success
            @test ForwardDiff.value.(sol.u) ≈ [1.0, 1.0] atol = 1.0e-8
            for uᵢ in sol.u
                @test all(<(1.0e-10) ∘ abs, ForwardDiff.partials(uᵢ))
            end
        end
    end
end

@testset "Duals only in u0 of a linear problem" begin
    u0 = [ForwardDiff.Dual{:guess}(1.0, 1.0)]
    prob = NonlinearProblem((u, p) -> u .- p, u0, [4.0])
    for alg in (Broyden(; alpha = 1.0), NewtonRaphson())
        for sol in (solve(prob, alg), solve!(init(prob, alg)))
            @test sol.retcode == ReturnCode.Success
            @test ForwardDiff.value(only(sol.u)) == 4.0
            @test iszero(ForwardDiff.partials(only(sol.u), 1))
        end
    end
end

@testset "Residual capturing a Dual: $(nameof(typeof(alg))), $name" for alg in (
            SimpleNewtonRaphson(), NewtonRaphson(), Broyden(),
        ), (name, capture) in (
            ("scalar", identity), ("Vector{Any}", x -> Any[x]), ("Dict", x -> Dict{Symbol, Any}(:x => [x])),
        )
    captured(c) = c
    captured(c::Vector) = only(c)
    captured(c::Dict) = only(c[:x])
    solve_cache(prob, alg) = solve!(init(prob, alg))
    runs = alg isa SimpleNewtonRaphson ? (solve,) : (solve, solve_cache)
    for run in runs
        guess_only(x) = (c = capture(x); run(NonlinearProblem((u, _) -> u - captured(c), one(x)), alg).u)
        @test ForwardDiff.derivative(guess_only, 3.0) ≈ 1
        structured(x) = (c = capture(x); run(NonlinearProblem((u, p) -> u - p.a - captured(c), 1.0, (; a = x)), alg).u)
        @test ForwardDiff.derivative(structured, 3.0) ≈ 2
    end
end

@testset "In-place residual with a captured Dual and zero initial tangent" begin
    a = ForwardDiff.Dual{:captured}(0.25, 1.0)
    captured = Any[a]
    function residual!(r, u, p)
        r[1] = (1 - only(captured)) * u[1] - p.a
        return nothing
    end
    function jacobian!(J, u, p)
        J[1, 1] = 1 - only(captured)
        return nothing
    end
    prob = NonlinearProblem(NonlinearFunction(residual!; jac = jacobian!), [0.0], (; a))
    for alg in (NewtonRaphson(), Broyden()), run in (solve, (prob, alg) -> solve!(init(prob, alg)))
        sol = run(prob, alg)
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value(only(sol.u)) ≈ 1 / 3
        @test ForwardDiff.partials(only(sol.u), 1) ≈ 16 / 9
    end
end

@testset "A rank-deficient fit retains the tangent of an unconstrained initial coordinate" begin
    residual(u, _) = [u[1] - 2, 2u[1] - 4, 3u[1] - 6]
    u0 = [ForwardDiff.Dual{:guess}(1.0, 0.0), ForwardDiff.Dual{:guess}(3.0, 1.0)]
    prob = NonlinearLeastSquaresProblem(residual, u0)
    alg = GaussNewton()
    for sol in (solve(prob, alg), solve!(init(prob, alg)))
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value.(sol.u) ≈ [2.0, 3.0]
        @test ForwardDiff.partials.(sol.u, 1) == [0.0, 1.0]
    end
end

@testset "Initial-state aliasing and traces for a Dual solve" begin
    function residual!(r, u, p)
        r[1] = u[1]^2 - p.a
        return nothing
    end
    alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = true)
    for alg in (NewtonRaphson(), Broyden())
        u0 = [ForwardDiff.Dual{:guess}(1.0, 1.0)]
        prob = NonlinearProblem(residual!, u0, (; a = 4.0))
        sol = solve(prob, alg; alias, store_trace = Val(true))
        @test SciMLBase.successful_retcode(sol)
        @test sol.u === u0
        @test ForwardDiff.value(only(u0)) ≈ 2.0
        @test sol.trace !== nothing

        a = ForwardDiff.Dual{:parameters}(4.0, 1.0)
        prob = NonlinearProblem(residual!, [1.0], (; a))
        for sol in (
                solve(prob, alg; store_trace = Val(true)),
                solve!(init(prob, alg; store_trace = Val(true))),
            )
            @test SciMLBase.successful_retcode(sol)
            @test sol.trace !== nothing
        end
    end
end

@testset "Postcondition corrects the guess before evaluating a residual with erased captures" begin
    shift = Ref{Any}(0.0)
    residual(u, p) = log.(u) .- p .+ shift[]
    postcondition(u, prev, p, cache) = max.(u, 1.0)
    p = [ForwardDiff.Dual{:parameters}(log(2.0), 1.0)]
    prob = NonlinearProblem(residual, [-0.5], p)
    alg = NewtonRaphson()
    opts = (; postcondition, abstol = 1.0e-12)
    for sol in (solve(prob, alg; opts...), solve!(init(prob, alg; opts...)))
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value(only(sol.u)) ≈ 2.0
        @test ForwardDiff.partials(only(sol.u), 1) ≈ 2.0
    end
end

@testset "Step a Newton cache with structured Dual parameters" begin
    tag = ForwardDiff.Tag(identity, Float64)
    a = ForwardDiff.Dual{typeof(tag)}(4.0, 1.0)
    a9 = ForwardDiff.Dual{typeof(tag)}(9.0, 1.0)
    for (name, p_of, getp) in (
                ("NamedTuple", x -> (; a = x), p -> p.a),
                ("Tuple", x -> (x,), only),
            ), (call_name, make_prob, make_cache) in (
                (
                    "positional", (f, p) -> NonlinearProblem(f, [1.0], p),
                    prob -> init(prob, NewtonRaphson()),
                ),
                (
                    "keyword", (f, p) -> NonlinearProblem(f, [1.0], p),
                    prob -> init(prob; alg = NewtonRaphson()),
                ),
                (
                    "positional nothing keyword", (f, p) -> NonlinearProblem(f, [1.0], p),
                    prob -> init(prob, nothing; alg = NewtonRaphson()),
                ),
                (
                    "positional nothing stored",
                    (f, p) -> NonlinearProblem(f, [1.0], p; alg = NewtonRaphson()),
                    prob -> init(prob, nothing),
                ),
            )
        @testset "$name ($call_name)" begin
            residual(u, p) = u .^ 2 .- getp(p)
            prob = make_prob(residual, p_of(a))
            cache = make_cache(prob)
            SciMLBase.step!(cache)
            u = only(NonlinearSolveBase.get_u(cache))
            fu = only(NonlinearSolveBase.get_fu(cache))
            @test NonlinearSolveBase.get_nsteps(cache) == 1
            @test ForwardDiff.value(u) ≈ 2.5
            @test ForwardDiff.partials(u, 1) ≈ 0.5
            @test ForwardDiff.value(fu) ≈ 2.25
            @test ForwardDiff.partials(fu, 1) ≈ 1.5

            observed = Float64[]
            obs(u, fu, n) = push!(observed, ForwardDiff.partials(only(u), 1))
            retcode = NonlinearSolveBase.solve_cache!(cache; step_observer = obs)
            @test SciMLBase.successful_retcode(retcode)
            @test !isempty(observed)
            @test first(observed) ≈ 0.29

            sol = solve!(cache)
            @test SciMLBase.successful_retcode(sol)
            @test ForwardDiff.value(only(sol.u)) ≈ 2.0
            @test ForwardDiff.partials(only(sol.u), 1) ≈ 0.25

            SciMLBase.reinit!(cache, [1.0]; p = p_of(a9))
            sol9 = solve!(cache)
            @test SciMLBase.successful_retcode(sol9)
            @test ForwardDiff.value(only(sol9.u)) ≈ 3.0
            @test ForwardDiff.partials(only(sol9.u), 1) ≈ 1 / 6
        end
    end
end

struct VisitedParameterTable <: AbstractDict{Symbol, Float64}
    entries::Dict{Symbol, Float64}
    scans::Base.RefValue{Int}
end
Base.getindex(table::VisitedParameterTable, key) = table.entries[key]
Base.length(table::VisitedParameterTable) = length(table.entries)
Base.iterate(table::VisitedParameterTable, args...) = iterate(table.entries, args...)
function Base.values(table::VisitedParameterTable)
    table.scans[] += 1
    return values(table.entries)
end

@testset "A concrete primal parameter dictionary does not require scanning" begin
    p = VisitedParameterTable(Dict(:target => 3.0, :unused => 7.0), Ref(0))
    prob = NonlinearProblem((u, p) -> u - p[:target], 0.0, p)
    sol = solve(prob, SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u == 3.0
    @test p.scans[] == 0
end

@testset "Implicit Dual solutions preserve promoted precision" begin
    a = ForwardDiff.Dual{:parameters}(4.0f0, 1.0f0)
    for (p, parameter) in (([a], only), ((; a), p -> p.a))
        prob = NonlinearProblem((u, p) -> [only(u)^2 - parameter(p)], [1.0], p)
        alg = NewtonRaphson()
        for sol in (solve(prob, alg), solve!(init(prob, alg)))
            @test SciMLBase.successful_retcode(sol)
            @test ForwardDiff.value(only(sol.u)) ≈ 2.0
            @test ForwardDiff.partials(only(sol.u), 1) ≈ 0.25
            @test ForwardDiff.value(only(sol.u)) isa Float64
        end
    end
end

@testset "Newton stepping with a Dual initial guess" begin
    u0 = [ForwardDiff.Dual{:guess}(1.0, 1.0)]
    prob = NonlinearProblem((u, p) -> u .^ 2 .- p, u0, [4.0])
    cache = init(prob, NewtonRaphson())
    SciMLBase.step!(cache)
    u = only(NonlinearSolveBase.get_u(cache))
    @test ForwardDiff.value(u) ≈ 2.5
    @test ForwardDiff.partials(u, 1) ≈ -1.5
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.value(only(sol.u)) ≈ 2.0
    @test ForwardDiff.partials(only(sol.u), 1) ≈ 0.0 atol = 1.0e-8
end

@testset "ForwardDiff of a preconditioned least-squares fit: $name" for (name, f, weight, other) in (
        (
            "out of place", (u, p) -> [u[1] - p[1], u[1]],
            (r, u, p) -> [2 * r[1], r[2]], (r, u, p) -> [r[1], 2 * r[2]],
        ),
        (
            "in place", (r, u, p) -> (r[1] = u[1] - p[1]; r[2] = u[1]; nothing),
            (r, u, p) -> (r[1] *= 2; nothing), (r, u, p) -> (r[2] *= 2; nothing),
        ),
    )
    p = [ForwardDiff.Dual{:weighted}(3.0, 1.0)]
    fn = NonlinearFunction(f; resid_prototype = zeros(2))
    alg = LevenbergMarquardt()
    # An option given to `solve` replaces the one stored in the problem.
    for (stored, kwargs) in ((weight, (;)), (other, (; precondition = weight)))
        prob = NonlinearLeastSquaresProblem(fn, [1.0], p; precondition = stored)
        for sol in (solve(prob, alg; kwargs...), solve!(init(prob, alg; kwargs...)))
            @test SciMLBase.successful_retcode(sol)
            @test ForwardDiff.value(only(sol.u)) ≈ 2.4
            @test ForwardDiff.partials(only(sol.u), 1) ≈ 0.8
        end
    end
end

@testset "Flat AbstractArray{Dual} p regression" begin
    for alg in (Broyden(), NewtonRaphson())
        prob = NonlinearProblem(
            NonlinearFunction(chain_f!), ones(NCHAIN), duals_i(4)
        )
        sol = solve(prob, alg)
        @test sol.retcode == ReturnCode.Success
        @test extract(sol) ≈ EXPECTED[:, 4] rtol = PARTIAL_TOL
    end
end

@testset "init/solve!/reinit! with structured p" begin
    p_of(θ) = (; tunable = θ)
    prob = NonlinearProblem(
        NonlinearFunction((du, u, p) -> chain_f!(du, u, p.tunable)),
        ones(NCHAIN), p_of(duals_i(1))
    )
    cache = SciMLBase.init(prob, Broyden())
    sol = SciMLBase.solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test extract(sol) ≈ EXPECTED[:, 1] rtol = PARTIAL_TOL

    p2 = pvals .+ 1.0
    E2 = expected_partials(p2)
    SciMLBase.reinit!(
        cache;
        p = p_of(duals_i(1) .+ 1.0),
        u0 = ones(NCHAIN),
    )
    sol = SciMLBase.solve!(cache)
    @test sol.retcode == ReturnCode.Success
    @test extract(sol) ≈ E2[:, 1] rtol = PARTIAL_TOL
end

@testset "reinit! to a Dual-free p gives zero partials ($name)" for (name, p_of) in (
        ("NamedTuple", θ -> (; tunable = [θ])), ("Vector", θ -> [θ]),
    )
    f(u, p) = u .^ 3 .+ u .- (p isa NamedTuple ? p.tunable : p)
    # u^3 + u = 4: u ≈ 1.3787967, du/dp = 1/(3u²+1) ≈ 0.1491816
    u4 = 1.378796700129551
    cache = SciMLBase.init(
        NonlinearProblem(f, [1.0], p_of(ForwardDiff.Dual{:testtag}(3.0, 1.0))), Broyden()
    )
    SciMLBase.reinit!(cache, [1.0]; p = p_of(4.0))
    sol = SciMLBase.solve!(cache)
    @test sol.retcode == ReturnCode.Success
    # The solution type of a Dual cache does not depend on the values passed to `reinit!`.
    @test ForwardDiff.value(sol.u[1]) ≈ u4
    @test iszero(ForwardDiff.partials(sol.u[1])[1])
    SciMLBase.reinit!(cache, [2.0])
    sol = SciMLBase.solve!(cache)
    @test ForwardDiff.value(sol.u[1]) ≈ u4
    @test iszero(ForwardDiff.partials(sol.u[1])[1])
    SciMLBase.reinit!(cache, [1.0]; p = p_of(ForwardDiff.Dual{:testtag}(4.0, 1.0)))
    sol = SciMLBase.solve!(cache)
    @test ForwardDiff.value(sol.u[1]) ≈ u4
    @test ForwardDiff.partials(sol.u[1])[1] ≈ 1 / (3u4^2 + 1) rtol = PARTIAL_TOL
end

@testset "Duals inside arrays of containers ($name)" for (name, p, getp) in (
        ("Vector{NamedTuple}", [(; a = ForwardDiff.Dual{:testtag}(3.0, 1.0))], p -> p[1].a),
        (
            "Vector{SVector}",
            [SVector(ForwardDiff.Dual{:testtag}(3.0, 1.0), ForwardDiff.Dual{:testtag}(0.0, 0.0))],
            p -> p[1][1],
        ),
        ("Matrix{Any}", Any[ForwardDiff.Dual{:testtag}(3.0, 1.0) 1.0; 2.0 3.0], p -> p[1, 1]),
    )
    f(u, p) = u .^ 3 .+ u .- getp(p)
    @testset "$(nameof(typeof(alg)))" for alg in (Broyden(), NewtonRaphson())
        sol = solve(NonlinearProblem(f, [1.0], p), alg)
        @test sol.retcode == ReturnCode.Success
        @test ForwardDiff.value(sol.u[1]) ≈ 1.2134116627622296 rtol = 1.0e-8
        @test ForwardDiff.partials(sol.u[1])[1] ≈ 0.18460049422892552 rtol = PARTIAL_TOL
    end
end

@testset "polyalgorithm and default solve with structured p" begin
    for alg in (FastShortcutNonlinearPolyalg(), nothing)
        prob = NonlinearProblem(
            NonlinearFunction((du, u, p) -> chain_f!(du, u, p.tunable)),
            ones(NCHAIN), (; tunable = duals_i(2))
        )
        sol = solve(prob, alg)
        @test sol.retcode == ReturnCode.Success
        @test extract(sol) ≈ EXPECTED[:, 2] rtol = PARTIAL_TOL
    end
end

@testset "IntervalNonlinearProblem with structured p" begin
    # u^3 + u = p: du/dp = 1/(3u²+1) ≈ 0.18460 at p = 3
    p = (; tunable = [ForwardDiff.Dual{:testtag}(3.0, 1.0)])
    prob = IntervalNonlinearProblem(
        (u, p) -> u^3 + u - p.tunable[1], (0.0, 4.0), p
    )
    for alg in (nothing, Bisection(), ModAB())
        sol = alg === nothing ? solve(prob) : solve(prob, alg; abstol = 1.0e-10)
        # FloatingPointLimit is a converged bracketing termination: the interval
        # endpoints become adjacent Float64s before abstol is met.
        @test sol.retcode in (ReturnCode.Success, ReturnCode.FloatingPointLimit)
        @test ForwardDiff.value(sol.u) ≈ 1.2134116627622296 rtol = 1.0e-6
        @test ForwardDiff.partials(sol.u)[1] ≈ 0.18460049422892552 rtol = PARTIAL_TOL
    end
end

@testset "Simple solvers with structured p" begin
    # SimpleNonlinearSolve has its own `solve`, which calls the hook separately.
    f(u, p) = u^3 + u - p.tunable[1]
    for alg in (SimpleNewtonRaphson(), SimpleBroyden())
        prob = NonlinearProblem{false}(
            f, 1.0, (; tunable = [ForwardDiff.Dual{:testtag}(3.0, 1.0)])
        )
        sol = solve(prob, alg)
        @test sol.retcode == ReturnCode.Success
        @test ForwardDiff.value(sol.u) ≈ 1.2134116627622296 rtol = 1.0e-8
        @test ForwardDiff.partials(sol.u)[1] ≈ 0.18460049422892552 rtol = PARTIAL_TOL
    end

    g(u, p) = u^3 + u - p.k
    pbits = (; k = ForwardDiff.Dual{:testtag}(3.0, 1.0))
    @test isbits(pbits)
    for alg in (SimpleNewtonRaphson(), SimpleBroyden()),
            prob in (
                NonlinearProblem{false}(g, 1.0, pbits),
                convert(
                    SciMLBase.ImmutableNonlinearProblem,
                    NonlinearProblem{false}(g, 1.0, pbits)
                ),
            )

        sol = solve(prob, alg)
        @test sol.retcode == ReturnCode.Success
        @test ForwardDiff.value(sol.u) ≈ 1.2134116627622296 rtol = 1.0e-8
        @test ForwardDiff.partials(sol.u)[1] ≈ 0.18460049422892552 rtol = PARTIAL_TOL
    end
end

@testset "Dict parameters" begin
    # A `Dict{Symbol, Dual}` cannot hold primal values, so its value type has to change.
    d = ForwardDiff.Dual{:testtag}(3.0, 1.0)
    for (name, p) in (
            ("Dict{Symbol, Any}", Dict{Symbol, Any}(:a => d)),
            ("Dict{Symbol, Dual}", Dict{Symbol, typeof(d)}(:a => d)),
        )
        @testset "$name" for alg in (Broyden(), NewtonRaphson())
            prob = NonlinearProblem{false}(
                (u, p) -> u^3 + u - p[:a], 1.0, p
            )
            sol = solve(prob, alg)
            @test sol.retcode == ReturnCode.Success
            @test ForwardDiff.value(sol.u) ≈ 1.2134116627622296 rtol = 1.0e-8
            @test ForwardDiff.partials(sol.u)[1] ≈ 0.18460049422892552 rtol = PARTIAL_TOL
        end
    end
end

@testset "NonlinearLeastSquaresProblem with structured p" begin
    p = (; tunable = [ForwardDiff.Dual{:testtag}(3.0, 1.0)])
    fnlls(u, p) = [u[1] - p.tunable[1], u[2] - 2p.tunable[1]]
    prob = NonlinearLeastSquaresProblem(
        NonlinearFunction(fnlls, resid_prototype = zeros(2)), [1.0, 1.0], p
    )
    sol = solve(prob, GaussNewton())
    @test sol.retcode == ReturnCode.Success
    @test ForwardDiff.value.(sol.u) ≈ [3.0, 6.0] atol = 1.0e-8
    @test ForwardDiff.partials(sol.u[1])[1] ≈ 1.0 atol = 1.0e-8
    @test ForwardDiff.partials(sol.u[2])[1] ≈ 2.0 atol = 1.0e-8

    function fnlls!(r, u, p)
        r[1] = u[1] - p.tunable[1]
        r[2] = u[2] - 2p.tunable[1]
        return nothing
    end
    prob_iip = NonlinearLeastSquaresProblem(
        NonlinearFunction(fnlls!, resid_prototype = zeros(2)), [1.0, 1.0], p
    )
    for sol_iip in (solve(prob_iip, GaussNewton()), solve!(init(prob_iip, GaussNewton())))
        @test sol_iip.retcode == ReturnCode.Success
        @test ForwardDiff.value.(sol_iip.u) ≈ [3.0, 6.0] atol = 1.0e-8
        @test ForwardDiff.partials(sol_iip.u[1])[1] ≈ 1.0 atol = 1.0e-8
        @test ForwardDiff.partials(sol_iip.u[2])[1] ≈ 2.0 atol = 1.0e-8
    end
end

@testset "Union and non-concrete Dual element types in structured p" begin
    d = ForwardDiff.Dual{:testtag}(3.0, 1.0)
    opt = (; a = d, extra = Union{Nothing, Float64}[nothing, 1.0])
    prob_union = NonlinearProblem((u, p) -> u .^ 3 .+ u .- p.a, [1.0], opt)
    sol = solve(prob_union, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.value(only(sol.u)) ≈ 1.2134116627622296 rtol = 1.0e-8
    @test ForwardDiff.partials(only(sol.u), 1) ≈ 0.18460049422892552 rtol = PARTIAL_TOL

    prob_nonconcrete = NonlinearProblem(
        (u, p) -> u .^ 3 .+ u .- only(p.tunable), [1.0], (; tunable = ForwardDiff.Dual[d])
    )
    sol_nc = solve(prob_nonconcrete, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_nc)
    @test ForwardDiff.value(only(sol_nc.u)) ≈ 1.2134116627622296 rtol = 1.0e-8
    @test ForwardDiff.partials(only(sol_nc.u), 1) ≈ 0.18460049422892552 rtol = PARTIAL_TOL
end

struct InitialsParams{T}
    initials::T
end
SciMLStructures.isscimlstructure(::InitialsParams) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::InitialsParams) =
    Float64[], _ -> p, true
SciMLStructures.canonicalize(::SciMLStructures.Initials, p::InitialsParams) =
    p.initials, InitialsParams, true
SciMLStructures.replace(::SciMLStructures.Initials, ::InitialsParams, vals) =
    InitialsParams(vals)

@testset "SciMLStructures Initials portion" begin
    d = ForwardDiff.Dual{:testtag}(3.0, 1.0)
    prob = NonlinearProblem(
        (u, p) -> u .^ 3 .+ u .- p.initials, [1.0], InitialsParams([d])
    )
    sol = solve(prob, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.partials(only(sol.u), 1) ≈ 0.18460049422892552 rtol = PARTIAL_TOL
end

@testset "Shared parameter DAGs preserve sharing without exponential expansion" begin
    firstvalue(x) = x isa AbstractVector ? firstvalue(first(x)) : x
    d = ForwardDiff.Dual{typeof(ForwardDiff.Tag(firstvalue, Float64))}(2.0, 1.0)
    for (p0, make) in ((Any[d], x -> Any[x, x]), ([d], x -> [x, x]))
        p = p0
        for _ in 1:15
            p = make(p)
        end
        stripped = NonlinearSolveBase.nodual_value(p)
        @test stripped[1] === stripped[2]
        @test firstvalue(stripped) == 2.0
        alloc_strip = @allocated NonlinearSolveBase.nodual_value(p)
        @test alloc_strip < 100_000

        f(u, p) = u - firstvalue(p)
        fn = NonlinearFunction{false}(f; jac = (u, p) -> one(u))
        run(q) = solve(NonlinearProblem{false}(fn, 1.0, q), SimpleNewtonRaphson()).u
        r = run(p)
        @test ForwardDiff.value(r) ≈ 2.0
        @test ForwardDiff.partials(r, 1) ≈ 1.0
        alloc_solve = @allocated run(p)
        @test alloc_solve < 200_000
    end
end

@testset "Cyclic parameter dictionaries terminate and preserve cycles" begin
    parent_free = Dict{Symbol, Any}()
    child_free = Dict{Symbol, Any}(:parent => parent_free)
    parent_free[:child] = child_free
    d = ForwardDiff.Dual{:cyclic}(1.5, 1.0)
    p_free = (; a = d, graph = parent_free)
    stripped_free = NonlinearSolveBase.nodual_value(p_free)
    @test stripped_free.graph === parent_free
    @test parent_free[:child][:parent] === parent_free
    sol_free = solve(
        NonlinearProblem{false}((u, p) -> u - 2 * p.a, 1.0, p_free), SimpleNewtonRaphson()
    )
    @test SciMLBase.successful_retcode(sol_free)
    @test ForwardDiff.value(sol_free.u) ≈ 3.0
    @test ForwardDiff.partials(sol_free.u, 1) ≈ 2.0

    parent_dual = Dict{Symbol, Any}(:a => d)
    child_dual = Dict{Symbol, Any}(:parent => parent_dual)
    parent_dual[:child] = child_dual
    stripped_dual = NonlinearSolveBase.nodual_value(parent_dual)
    @test stripped_dual[:child][:parent] === stripped_dual
    @test stripped_dual[:a] == 1.5
    sol_dual = solve(
        NonlinearProblem{false}((u, p) -> u - 2 * p[:a], 1.0, parent_dual), SimpleNewtonRaphson()
    )
    @test SciMLBase.successful_retcode(sol_dual)
    @test ForwardDiff.value(sol_dual.u) ≈ 3.0
    @test ForwardDiff.partials(sol_dual.u, 1) ≈ 2.0
end

struct OpaqueParams{T}
    a::T
end

@testset "Duals in a parameter struct that cannot be rebuilt" begin
    nf = NonlinearFunction((u, p) -> u - p.a; jac = (u, p) -> one(u))
    mixed = NonlinearFunction((u, p) -> u - p.a - p.s.a; jac = (u, p) -> one(u))
    for (name, f, p_of, slope) in (
            ("struct", nf, OpaqueParams, 1.0),
            ("struct beside a Dual", mixed, a -> (; a, s = OpaqueParams(a)), 2.0),
        )
        @testset "$name" begin
            for alg in (SimpleNewtonRaphson(), NewtonRaphson(), Broyden())
                g = a -> solve(NonlinearProblem(f, 1.0, p_of(a)), alg).u
                @test ForwardDiff.derivative(g, 2.0) ≈ slope
            end
            g = a -> solve!(init(NonlinearProblem(f, 1.0, p_of(a)), NewtonRaphson())).u
            @test ForwardDiff.derivative(g, 2.0) ≈ slope
        end
    end

    d = ForwardDiff.Dual{:testtag}(3.0, 1.0)
    cache = init(NonlinearProblem((u, p) -> u .^ 3 .+ u .- p.a, [1.0], (; a = [d])), Broyden())
    @test_throws ArgumentError(
        "cannot strip ForwardDiff Duals from parameters of type $(OpaqueParams{typeof(d)})"
    ) SciMLBase.reinit!(cache; p = OpaqueParams(d))
    @test cache.p isa NamedTuple
end

@testset "Dual-free non-numeric p ($(repr(p)))" for p in (:mode, "label", (:mode, 1.0))
    f = (u, p) -> u .* u .- 2
    for alg in (SimpleNewtonRaphson(), NewtonRaphson(), Broyden())
        sol = solve(NonlinearProblem(f, [1.0], p), alg)
        @test sol.u ≈ [sqrt(2)]
    end
    @test solve!(init(NonlinearProblem(f, [1.0], p), NewtonRaphson())).u ≈ [sqrt(2)]
end

@testset "Duals wrapped in Complex u0" begin
    d = ForwardDiff.Dual{:testtag}(1.0, 0.0)
    prob = NonlinearProblem((u, p) -> u .* u .- p, [complex(d, d)], 2.0im)
    # ForwardDiff cannot seed a Complex state, whichever backend is the default.
    sol = solve(prob, NewtonRaphson(; autodiff = AutoFiniteDiff()))
    @test sol.retcode == ReturnCode.Success
    @test ForwardDiff.value.(real.(sol.u)) ≈ [1.0]
    @test ForwardDiff.value.(imag.(sol.u)) ≈ [1.0]
end

@testset "Rank-deficient least-squares preserves initial-state sensitivities" begin
    residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a, 3u[1] - 3p.a]
    jac(u, p) = [1.0 0.0; 2.0 0.0; 3.0 0.0]
    tag = typeof(ForwardDiff.Tag(residual, Float64))
    d(v, t) = ForwardDiff.Dual{tag}(v, t)
    prob = NonlinearLeastSquaresProblem(
        NonlinearFunction(residual; jac), [d(1.0, 0.0), d(3.0, 1.0)], (; a = d(2.0, 1.0))
    )
    for sol in (solve(prob, GaussNewton()), solve!(init(prob, GaussNewton())))
        @test sol.retcode == ReturnCode.Success
        @test ForwardDiff.value.(sol.u) ≈ [2.0, 3.0]
        @test [ForwardDiff.partials(x, 1) for x in sol.u] ≈ [1.0, 1.0]
    end
end

@testset "Typed cyclic Dict and Array parameters" begin
    d = ForwardDiff.Dual{:input}(2.0, 1.0)
    p = Dict{Symbol, Union{Float64, typeof(d), AbstractDict}}(:a => d)
    p[:self] = p
    f(u, p) = (@assert p === p[:self]; u - p[:a])
    fn = NonlinearFunction(f; jac = (u, p) -> one(u))
    sol = solve(NonlinearProblem(fn, 1.0, p), SimpleNewtonRaphson())
    @test sol.retcode == ReturnCode.Success
    @test ForwardDiff.value(sol.u) ≈ 2.0
    @test ForwardDiff.partials(sol.u, 1) ≈ 1.0

    arr = Union{Float64, typeof(d), AbstractVector}[d]
    push!(arr, arr)
    fa(u, p) = (@assert p === p[2]; u - p[1])
    fna = NonlinearFunction(fa; jac = (u, p) -> one(u))
    sol_arr = solve(NonlinearProblem(fna, 1.0, arr), SimpleNewtonRaphson())
    @test sol_arr.retcode == ReturnCode.Success
    @test ForwardDiff.value(sol_arr.u) ≈ 2.0
    @test ForwardDiff.partials(sol_arr.u, 1) ≈ 1.0
end

@testset "Unorderable unused Dual parameter tags" begin
    d = ForwardDiff.Dual{:first}(2.0, 1.0)
    ignored = ForwardDiff.Dual{:second}(0.0, 1.0)
    fn = NonlinearFunction((u, p) -> u - p.active; jac = (u, p) -> one(u))
    for alg in (SimpleNewtonRaphson(), NewtonRaphson())
        sol = solve(NonlinearProblem(fn, 1.0, (; active = d, ignored)), alg)
        @test sol.retcode == ReturnCode.Success
        @test ForwardDiff.value(sol.u) ≈ 2.0
        @test ForwardDiff.partials(sol.u, 1) ≈ 1.0
    end
end

@testset "Rank-deficient cached solve updates u0 tangents on reinit!" begin
    residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a, 3u[1] - 3p.a]
    jac(u, p) = [1.0 0.0; 2.0 0.0; 3.0 0.0]
    tag = typeof(ForwardDiff.Tag(residual, Float64))
    d(v, t) = ForwardDiff.Dual{tag}(v, t)
    prob = NonlinearLeastSquaresProblem(
        NonlinearFunction(residual; jac), [d(1.0, 0.0), d(3.0, 1.0)], (; a = d(2.0, 1.0))
    )
    cache = init(prob, GaussNewton())
    sol1 = solve!(cache)
    @test SciMLBase.successful_retcode(sol1)
    @test ForwardDiff.value.(sol1.u) ≈ [2.0, 3.0]
    @test ForwardDiff.partials.(sol1.u, 1) ≈ [1.0, 1.0]

    SciMLBase.reinit!(cache, [d(1.0, 0.0), d(5.0, 7.0)]; p = (; a = d(4.0, 2.0)))
    sol2 = solve!(cache)
    @test SciMLBase.successful_retcode(sol2)
    @test ForwardDiff.value.(sol2.u) ≈ [4.0, 5.0]
    @test ForwardDiff.partials.(sol2.u, 1) ≈ [2.0, 7.0]

    SciMLBase.reinit!(cache, [1.0, 6.0]; p = (; a = 3.0))
    sol3 = solve!(cache)
    @test SciMLBase.successful_retcode(sol3)
    @test ForwardDiff.value.(sol3.u) ≈ [3.0, 6.0]
    @test ForwardDiff.partials.(sol3.u, 1) == [0.0, 0.0]
end

@testset "Rank-deficient solve applies postcondition tangents" begin
    residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a, 3u[1] - 3p.a]
    jac(u, p) = [1.0 0.0; 2.0 0.0; 3.0 0.0]
    post(u, prev, p, cache) = [u[1], 3p.a]
    tag = typeof(ForwardDiff.Tag(residual, Float64))
    d(v, t) = ForwardDiff.Dual{tag}(v, t)
    prob = NonlinearLeastSquaresProblem(
        NonlinearFunction(residual; jac), [d(1.0, 0.0), d(0.0, 0.0)], (; a = d(2.0, 1.0))
    )
    for sol in (
            solve(prob, GaussNewton(); postcondition = post),
            solve!(init(prob, GaussNewton(); postcondition = post)),
        )
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value.(sol.u) ≈ [2.0, 6.0]
        @test ForwardDiff.partials.(sol.u, 1) ≈ [1.0, 3.0]
    end
end

@testset "Complex-state solve with analytic Jacobian and structured p" begin
    f(u, p) = [u[1] - p.a]
    jac(u, p) = reshape([one(u[1])], 1, 1)
    for u0_fn in (x -> [1.0 + 1.0im], x -> [complex(1.0 + zero(x), 1.0)]),
            run in (solve, (p, a) -> solve!(init(p, a)))
        deriv = ForwardDiff.derivative(2.0) do x
            prob = NonlinearProblem(NonlinearFunction(f; jac), u0_fn(x), (; a = x))
            return real(only(run(prob, NewtonRaphson()).u))
        end
        @test deriv == 1.0
    end
end

@testset "Early initialization honors call-time tolerances and Dual u0" begin
    initp_u0 = NonlinearProblem((v, p) -> v - 2.0, 1.0)
    data_u0 = SciMLBase.OverrideInitData(initp_u0, nothing, nothing, (vp, isol) -> vp.p)
    fn_u0 = NonlinearFunction((u, p) -> u - p.a; initialization_data = data_u0)
    d_u0 = ForwardDiff.Dual{:u0tol}(1.0, 1.0)
    d_a = ForwardDiff.Dual{:u0tol}(3.0, 1.0)
    sol_u0 = solve(NonlinearProblem(fn_u0, d_u0, (; a = d_a)), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_u0)
    @test ForwardDiff.value(sol_u0.u) ≈ 3.0
    @test ForwardDiff.partials(sol_u0.u, 1) ≈ 1.0

    ip_loose = NonlinearProblem((v, p) -> v^2 + 1.0, 0.0)
    data_loose = SciMLBase.OverrideInitData(ip_loose, nothing, nothing, (vp, isol) -> vp.p)
    fn_loose = NonlinearFunction((u, p) -> u - p.a; initialization_data = data_loose)
    prob_loose = NonlinearProblem(
        fn_loose, 0.0, (; a = ForwardDiff.Dual{:loosetol}(2.0, 1.0))
    )
    sol_tight = solve(prob_loose, NewtonRaphson(); abstol = 1.0e-8)
    @test sol_tight.retcode == ReturnCode.InitialFailure
    sol_loose = solve(prob_loose, NewtonRaphson(); abstol = 10.0)
    @test SciMLBase.successful_retcode(sol_loose)
    @test ForwardDiff.value(sol_loose.u) ≈ 2.0
end

@testset "Failed initialization runs once for solve and init" begin
    calls = Ref(0)
    initprob = NonlinearProblem((v, p) -> v^2 + 1.0, 0.0)
    mapper(isol) = (calls[] += 1; 1.0)
    data = SciMLBase.OverrideInitData(initprob, nothing, mapper, nothing)
    fn = NonlinearFunction((u, p) -> u - p.a; initialization_data = data)
    prob = NonlinearProblem(fn, 1.0, (; a = ForwardDiff.Dual{:failinit}(2.0, 1.0)))

    calls[] = 0
    sol = solve(prob, NewtonRaphson())
    @test sol.retcode == ReturnCode.InitialFailure
    @test calls[] == 1

    calls[] = 0
    cache = init(prob, NewtonRaphson())
    sol_init = solve!(cache)
    @test sol_init.retcode == ReturnCode.InitialFailure
    @test calls[] == 1
end

@testset "NamedTuple preserves shared-reference identity" begin
    a = [ForwardDiff.Dual{:ntid}(2.0, 1.0)]
    p = (; a, b = a)
    stripped = NonlinearSolveBase.nodual_value(p)
    @test stripped.a === stripped.b
    sol = solve(
        NonlinearProblem((u, p) -> (@assert p.a === p.b; u - p.a[1]), 1.0, p),
        SimpleNewtonRaphson()
    )
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.value(sol.u) ≈ 2.0
    @test ForwardDiff.partials(sol.u, 1) ≈ 1.0
end

@testset "Base.ImmutableDict Dual and primal parameters" begin
    d = ForwardDiff.Dual{:id}(2.0, 1.0)
    p_id = Base.ImmutableDict(:a => d)
    p_id2 = Base.ImmutableDict(:a => ForwardDiff.Dual{:id}(5.0, 3.0))
    prob_id = NonlinearProblem((u, p) -> u - p[:a], 1.0, p_id)
    for alg in (SimpleNewtonRaphson(), NewtonRaphson(), Broyden())
        sol = solve(prob_id, alg)
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value(sol.u) ≈ 2.0
        @test ForwardDiff.partials(sol.u, 1) ≈ 1.0
    end

    cache_id = init(prob_id, NewtonRaphson())
    sol_c = solve!(cache_id)
    @test ForwardDiff.value(sol_c.u) ≈ 2.0
    @test ForwardDiff.partials(sol_c.u, 1) ≈ 1.0
    SciMLBase.reinit!(cache_id; p = p_id2)
    sol_c2 = solve!(cache_id)
    @test ForwardDiff.value(sol_c2.u) ≈ 5.0
    @test ForwardDiff.partials(sol_c2.u, 1) ≈ 3.0

    prob_plain = NonlinearProblem((u, p) -> u - p[:a], 1.0, Base.ImmutableDict(:a => 2.0))
    sol_plain = solve(prob_plain, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_plain)
    @test sol_plain.u ≈ 2.0

    iprob = SciMLBase.ImmutableNonlinearProblem((u, p) -> u - p[:a], 1.0, p_id)
    sol_ip = solve(iprob, SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol_ip)
    @test ForwardDiff.value(sol_ip.u) ≈ 2.0
    @test ForwardDiff.partials(sol_ip.u, 1) ≈ 1.0

    nprob = NonlinearLeastSquaresProblem(
        (u, p) -> [u[1] - p[:a], 2u[1] - 2p[:a]], [1.0], p_id
    )
    sol_n = solve(nprob, GaussNewton())
    @test SciMLBase.successful_retcode(sol_n)
    @test ForwardDiff.value(only(sol_n.u)) ≈ 2.0
    @test ForwardDiff.partials(only(sol_n.u), 1) ≈ 1.0

    p_multi = Base.ImmutableDict(
        Base.ImmutableDict(:a => d), :a => ForwardDiff.Dual{:id}(7.0, 4.0)
    )
    sol_m = solve(NonlinearProblem((u, p) -> u - p[:a], 1.0, p_multi), SimpleNewtonRaphson())
    @test ForwardDiff.value(sol_m.u) ≈ 7.0
    @test ForwardDiff.partials(sol_m.u, 1) ≈ 4.0
end

@testset "Dual alias_u0 and cache trace/termination forwarders" begin
    a = ForwardDiff.Dual{:alias}(4.0, 1.0)
    u0_base = [ForwardDiff.Dual{:alias}(1.0, 0.0)]
    for kw in (
            (; alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = true)),
            (; alias_u0 = true),
        )
        u0 = copy(u0_base)
        prob = NonlinearProblem((r, u, p) -> (r[1] = u[1]^2 - p.a; nothing), u0, (; a))
        sol = solve(prob, NewtonRaphson(); kw...)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u === u0
        @test ForwardDiff.value(only(u0)) ≈ 2.0
        @test ForwardDiff.partials(only(u0), 1) ≈ 0.25
    end
    prob = NonlinearProblem((r, u, p) -> (r[1] = u[1]^2 - p.a; nothing), copy(u0_base), (; a))
    cache = init(prob, NewtonRaphson(); store_trace = Val(true))
    @test NonlinearSolveBase.get_trace(cache) !== nothing
    @test NonlinearSolveBase.get_termination_cache(cache) !== nothing
end


struct ReinitTestStructP{T}
    vals::T
end
SciMLStructures.isscimlstructure(::ReinitTestStructP) = true
SciMLStructures.ismutablescimlstructure(::ReinitTestStructP) = false
SciMLStructures.hasportion(::SciMLStructures.Tunable, ::ReinitTestStructP) = true
function SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::ReinitTestStructP)
    return (p.vals, v -> ReinitTestStructP(v), false)
end
function SciMLStructures.replace(::SciMLStructures.Tunable, p::ReinitTestStructP, v)
    return ReinitTestStructP(v)
end

@testset "reinit! on NonlinearSolveNoInitCache preserves updated u0 and p" begin
    T = typeof(ForwardDiff.Tag(identity, Float64))
    d4 = ForwardDiff.Dual{T}(4.0, 1.0)
    d9 = ForwardDiff.Dual{T}(9.0, 2.0)

    for (p1, p2, f) in (
            (d4, d9, (u, p) -> u^2 - p),
            ([d4], [d9], (u, p) -> u^2 - p[1]),
            ((; a = d4), (; a = d9), (u, p) -> u^2 - p.a),
            (Base.ImmutableDict(:a => d4), Base.ImmutableDict(:a => d9), (u, p) -> u^2 - p[:a]),
        )
        for alg in (SimpleNewtonRaphson(), SimpleBroyden())
            prob = NonlinearProblem{false}(f, 1.0, p1)
            cache = init(prob, alg)
            sol1 = solve!(cache)
            @test ForwardDiff.value(sol1.u) ≈ 2.0 atol = 1.0e-10
            @test ForwardDiff.partials(sol1.u, 1) ≈ 0.25 atol = 1.0e-10
            SciMLBase.reinit!(cache, 1.0; p = p2)
            sol2 = solve!(cache)
            @test ForwardDiff.value(sol2.u) ≈ 3.0 atol = 1.0e-10
            @test ForwardDiff.partials(sol2.u, 1) ≈ 1 / 3 atol = 1.0e-10
        end
    end
end

@testset "reinit! with primal p on ImmutableDict and SciMLStructures" begin
    d4 = ForwardDiff.Dual{:reinit_t}(4.0, 1.0)

    p1 = Base.ImmutableDict(:a => d4)
    c1 = init(NonlinearProblem((u, p) -> [u[1]^2 - p[:a]], [1.0], p1), Broyden())
    sol1 = solve!(c1)
    @test ForwardDiff.value(only(sol1.u)) ≈ 2.0
    @test ForwardDiff.partials(only(sol1.u), 1) ≈ 0.25
    SciMLBase.reinit!(c1, [1.0]; p = Base.ImmutableDict(:a => 9.0))
    sol2 = solve!(c1)
    @test ForwardDiff.value(only(sol2.u)) ≈ 3.0
    @test iszero(ForwardDiff.partials(only(sol2.u), 1))

    c2 = init(
        NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [1.0], ReinitTestStructP([d4])),
        Broyden(),
    )
    sol3 = solve!(c2)
    @test ForwardDiff.value(only(sol3.u)) ≈ 2.0
    @test ForwardDiff.partials(only(sol3.u), 1) ≈ 0.25
    SciMLBase.reinit!(c2, [1.0]; p = ReinitTestStructP([9.0]))
    sol4 = solve!(c2)
    @test ForwardDiff.value(only(sol4.u)) ≈ 3.0
    @test iszero(ForwardDiff.partials(only(sol4.u), 1))
end

@testset "Cyclic typed Dict, deep Dict chains, and empty ImmutableDict" begin
    f_cyc(u, p::Dict{Symbol, Vector{Any}}) = u^2 - p[:v][2]
    let d_cyc = Dict{Symbol, Vector{Any}}()
        d_cyc[:v] = Any[d_cyc, ForwardDiff.Dual{:cyc_typed}(4.0, 1.0)]
        @test NonlinearSolveBase.nodual_value(d_cyc) isa Dict{Symbol, Vector{Any}}
    end
    deriv = ForwardDiff.derivative(4.0) do a
        d = Dict{Symbol, Vector{Any}}()
        d[:v] = Any[d, a]
        solve(NonlinearProblem{false}(f_cyc, 1.0, d), SimpleNewtonRaphson()).u
    end
    @test deriv ≈ 0.25 atol = 1.0e-10

    d = ForwardDiff.Dual{:scale}(4.0, 1.0)
    D = typeof(d)

    any_chain = Dict{Symbol, Any}(:val => d)
    for _ in 1:200
        any_chain = Dict{Symbol, Any}(:next => any_chain)
    end
    stripped_any = NonlinearSolveBase.nodual_value(any_chain)
    @test typeof(stripped_any) === Dict{Symbol, Any}
    cur = stripped_any
    for _ in 1:200
        cur = cur[:next]
    end
    @test cur[:val] === 4.0

    typed_chain = Dict{Symbol, Union{D, Float64, Dict}}(:val => d)
    for _ in 1:50
        typed_chain = Dict{Symbol, Union{D, Float64, Dict}}(:next => typed_chain)
    end
    stripped_typed = NonlinearSolveBase.nodual_value(typed_chain)
    @test typeof(stripped_typed) === Dict{Symbol, Union{Float64, Dict}}
    cur_t = stripped_typed
    for _ in 1:50
        cur_t = cur_t[:next]
    end
    @test cur_t[:val] === 4.0

    imm_chain = Base.ImmutableDict{Symbol, Any}(:val, d)
    for _ in 1:50
        imm_chain = Base.ImmutableDict{Symbol, Any}(:next, imm_chain)
    end
    stripped_imm = NonlinearSolveBase.nodual_value(imm_chain)
    @test typeof(stripped_imm) === Base.ImmutableDict{Symbol, Any}
    cur_i = stripped_imm
    for _ in 1:50
        cur_i = cur_i[:next]
    end
    @test cur_i[:val] === 4.0

    d_immu = ForwardDiff.Dual{:immu}(1.0, 1.0)
    id_empty = Base.ImmutableDict{Symbol, typeof(d_immu)}()
    @test typeof(NonlinearSolveBase.nodual_value(id_empty)) === Base.ImmutableDict{Symbol, Float64}
    function rosenbrock_imm!(du, u, p)
        du[1] = p.tunable[1] - u[1]
        du[2] = 10.0 * (u[2] - u[1]^2)
        return nothing
    end
    p_imm = (; tunable = [d_immu], extra = id_empty)
    sol_imm = solve(
        NonlinearProblem(rosenbrock_imm!, [-1.2, 1.0], p_imm), Broyden();
        abstol = 1.0e-12, reltol = 1.0e-12,
    )
    @test ForwardDiff.partials.(sol_imm.u, 1) ≈ [1.0, 2.0] atol = 1.0e-10
end

@testset "Dual stripping preserves undef slots and immutable SVector{2, Real}" begin
    d = ForwardDiff.Dual{:cyctest}(4.0, 1.0)
    v = Vector{Union{Nothing, Vector{typeof(d)}}}(undef, 2)
    v[2] = [d]
    sv = NonlinearSolveBase.nodual_value(v)
    @test !isassigned(sv, 1)
    @test sv[2] == [4.0]
    @test eltype(sv) <: Union{Nothing, Vector{Float64}}

    s = SA{Real}[d, 2.0]
    ss = NonlinearSolveBase.nodual_value(s)
    @test ss isa SVector{2}
    @test ss isa SVector{2, Float64}
    @test ss == SA[4.0, 2.0]
end

@testset "InitialFailure via init/solve! skips IFT partials" begin
    initprob = NonlinearProblem((v, p) -> v^2 + 1.0, 0.0)
    data = SciMLBase.OverrideInitData(initprob, nothing, isol -> [1.0], nothing)
    fn = NonlinearFunction((u, p) -> [u[1] - p.a]; initialization_data = data)
    prob = NonlinearProblem(fn, [1.0], (; a = ForwardDiff.Dual{:fi_cmp}(2.0, 1.0)))

    sol_direct = solve(prob, NewtonRaphson())
    sol_cached = solve!(init(prob, NewtonRaphson()))
    @test sol_direct.retcode == SciMLBase.ReturnCode.InitialFailure
    @test sol_cached.retcode == SciMLBase.ReturnCode.InitialFailure
    @test iszero(ForwardDiff.partials(only(sol_cached.u), 1))
end

@testset "Complex u0 + flat Dual p falls back cleanly" begin
    f_c(u, p) = [u[1] - p[1]]
    jac_c(u, p) = reshape([one(u[1])], 1, 1)
    for alg in (NewtonRaphson(), Broyden(), nothing)
        prob = NonlinearProblem(
            NonlinearFunction(f_c; jac = jac_c), [1.0 + 1.0im], [ForwardDiff.Dual{:c}(2.0, 1.0)]
        )
        sol = solve(prob, alg)
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value(real(only(sol.u))) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(real(only(sol.u)), 1) ≈ 1.0 atol = 1.0e-10
        @test ForwardDiff.value(imag(only(sol.u))) ≈ 0.0 atol = 1.0e-10
        @test ForwardDiff.partials(imag(only(sol.u)), 1) ≈ 0.0 atol = 1.0e-10
    end
end

@testset "NonlinearSolveNoInitCache disables native Dual stepping" begin
    T = typeof(ForwardDiff.Tag(identity, Float64))
    d = ForwardDiff.Dual{T}(4.0, 1.0)
    c = Ref(0)
    f_cnt(u, p) = (c[] += 1; u^2 - p.a)
    prob = NonlinearProblem{false}(f_cnt, 1.0, (; a = d))
    c[] = 0
    solve(prob, SimpleNewtonRaphson())
    c_solve = c[]
    c[] = 0
    cache = init(prob, SimpleNewtonRaphson())
    sol_c = solve!(cache)
    c_cache = c[]
    @test cache.native isa Val{false}
    @test c_cache <= c_solve
    @test ForwardDiff.value(sol_c.u) ≈ 2.0
    @test ForwardDiff.partials(sol_c.u, 1) ≈ 0.25
end

@testset "Structured Dual SubArray inference" begin
    d = ForwardDiff.Dual{typeof(ForwardDiff.Tag(identity, Float64))}(3.0, 1.0)
    prob_view = NonlinearProblem{false}(
        (u, p) -> u .^ 3 .+ u .- p.a, [1.0], (; a = view([d], 1:1), b = 2)
    )
    sol = @inferred solve(prob_view, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
end


struct CanonOnlyImm{T}
    vals::T
end
SciMLStructures.isscimlstructure(::CanonOnlyImm) = true
function SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::CanonOnlyImm)
    return (p.vals, v -> CanonOnlyImm(v), false)
end

struct SelfCanonStruct{T}
    val::T
end
SciMLStructures.isscimlstructure(::SelfCanonStruct) = true
function SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::SelfCanonStruct)
    return (p, identity, true)
end

@testset "SciMLStructures without replace and self-canonicalizing" begin
    for alg in (NewtonRaphson(), Broyden())
        d_co = ForwardDiff.derivative(4.0) do x
            only(
                solve(
                    NonlinearProblem(
                        (u, p) -> [u[1]^2 - p.vals[1]], [1.0], CanonOnlyImm([x])
                    ), alg,
                ).u
            )
        end
        @test d_co ≈ 0.25 atol = 1.0e-10

        d_sc = ForwardDiff.derivative(4.0) do x
            only(
                solve(
                    NonlinearProblem(
                        (u, p) -> [u[1]^2 - p.val], [1.0], SelfCanonStruct(x)
                    ), alg,
                ).u
            )
        end
        @test d_sc ≈ 0.25 atol = 1.0e-10
    end

    d4 = ForwardDiff.Dual{:canon_reinit}(4.0, 1.0)
    c_co = init(
        NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [1.0], CanonOnlyImm([d4])),
        Broyden(),
    )
    @test ForwardDiff.partials(only(solve!(c_co).u), 1) ≈ 0.25
    SciMLBase.reinit!(c_co, [1.0]; p = CanonOnlyImm([9.0]))
    sol_co = solve!(c_co)
    @test ForwardDiff.value(only(sol_co.u)) ≈ 3.0
    @test iszero(ForwardDiff.partials(only(sol_co.u), 1))
end

@testset "OverrideInitData introducing nested or replaced Dual tag" begin
    for run in (solve, (prob, alg) -> solve!(init(prob, alg)))
        d2 = ForwardDiff.derivative(2.0) do a
            ForwardDiff.derivative(3.0) do b
                initp = NonlinearProblem((v, p) -> v - p, 1.0, b)
                data = SciMLBase.OverrideInitData(
                    initp, nothing, nothing, (vp, isol) -> (; a = vp.p.a, b = isol.u)
                )
                fn = NonlinearFunction(
                    (u, p) -> [u[1] - p.a * p.b]; initialization_data = data
                )
                prob = NonlinearProblem(fn, [1.0], (; a))
                only(run(prob, NewtonRaphson()).u)
            end
        end
        @test d2 ≈ 1.0 atol = 1.0e-10

        d_rep = ForwardDiff.derivative(3.0) do b
            initp = NonlinearProblem((v, p) -> v - p, 1.0, b)
            data = SciMLBase.OverrideInitData(
                initp, nothing, nothing, (vp, isol) -> (; val = isol.u)
            )
            fn = NonlinearFunction((u, p) -> [u[1] - 2p.val]; initialization_data = data)
            prob = NonlinearProblem(
                fn, [1.0], (; val = ForwardDiff.Dual{:other_tag}(2.0, 1.0))
            )
            only(run(prob, NewtonRaphson()).u)
        end
        @test d_rep ≈ 2.0 atol = 1.0e-10
    end
end

@testset "Deep ImmutableDict chain and Tuple/NamedTuple _strip_type" begin
    d = ForwardDiff.Dual{:imm_scale}(2.0, 1.0)
    ch = Base.ImmutableDict{Symbol, Any}(:v, d)
    for _ in 1:400
        ch = Base.ImmutableDict{Symbol, Any}(:next, ch)
    end
    stripped = NonlinearSolveBase.nodual_value(ch)
    @test typeof(stripped) === Base.ImmutableDict{Symbol, Any}
    cur = stripped
    for _ in 1:400
        cur = cur[:next]
    end
    @test cur[:v] === 2.0

    # Cyclic Dict with Tuple{D} in Union value type
    D = typeof(d)
    dc = Dict{Symbol, Union{Tuple{D}, AbstractDict}}()
    dc[:t] = (d,)
    dc[:self] = dc
    sd = NonlinearSolveBase.nodual_value(dc)
    @test sd[:t] === (2.0,)
    @test sd[:self] === sd

    # Empty NamedTuple{(:x,), Tuple{D}}[] does not break Broyden partials
    d_rb = ForwardDiff.Dual{:nt_empty}(1.0, 1.0)
    function rosenbrock_nte!(du, u, p)
        du[1] = p.tunable[1] - u[1]
        du[2] = 10.0 * (u[2] - u[1]^2)
        return nothing
    end
    p_nte = (; tunable = [d_rb], extra = NamedTuple{(:x,), Tuple{typeof(d_rb)}}[])
    sol_nte = solve(
        NonlinearProblem(rosenbrock_nte!, [-1.2, 1.0], p_nte), Broyden();
        abstol = 1.0e-12, reltol = 1.0e-12,
    )
    @test ForwardDiff.partials.(sol_nte.u, 1) ≈ [1.0, 2.0] atol = 1.0e-10
end


@testset "Dual abstol/reltol and OverrideInitData single execution with captured Dual" begin
    d_tol = ForwardDiff.derivative(4.0) do a
        prob = NonlinearProblem{false}((u, p) -> u .^ 2 .- p.a, [1.0], (; a))
        only(solve(prob, NewtonRaphson(); abstol = 1.0e-8 * one(a)).u)
    end
    @test d_tol ≈ 0.25 atol = 1.0e-10

    for run in (solve, (prob, alg; kw...) -> solve!(init(prob, alg; kw...)))
        calls = Ref(0)
        d_cap = ForwardDiff.derivative(3.0) do a
            initprob = NonlinearProblem{false}((v, p) -> v .- p.a, [1.0], (; a))
            data = SciMLBase.OverrideInitData(
                initprob, nothing,
                isol -> (calls[] += 1; isol.u),
                (vp, isol) -> (; a = only(isol.u)),
            )
            fn = NonlinearFunction{false}((u, p) -> u .- p.a .- a; initialization_data = data)
            prob = NonlinearProblem(fn, [one(a)], (; a))
            only(run(prob, NewtonRaphson(); abstol = 1.0e-8, reltol = 1.0e-8).u)
        end
        @test d_cap ≈ 2.0 atol = 1.0e-10
        @test calls[] == 1
    end

    calls2 = Ref(0)
    d_cap2 = ForwardDiff.derivative(3.0) do a
        initprob = NonlinearProblem{false}((v, p) -> v .- 2.0, [one(a)])
        data = SciMLBase.OverrideInitData(
            initprob, nothing,
            isol -> (calls2[] += 1; [one(a)]),
            (vp, isol) -> (; a = vp.p.a),
        )
        fn = NonlinearFunction{false}((u, p) -> u .- p.a .- a; initialization_data = data)
        prob = NonlinearProblem(fn, [one(a)], (; a))
        only(solve(prob, NewtonRaphson()).u)
    end
    @test d_cap2 ≈ 2.0 atol = 1.0e-10
    @test calls2[] == 1
end

@testset "Foreign u0 Dual tag and OverrideInitData moving Dual from p to u0" begin
    d_foreign = ForwardDiff.derivative(3.0) do a
        val_u2 = Ref{Any}(nothing)
        ForwardDiff.derivative(2.0) do b
            residual(u, p) = [u[1] - p.b, 2u[1] - 2p.b]
            jac(u, p) = [1.0 0.0; 2.0 0.0]
            prob = NonlinearLeastSquaresProblem(
                NonlinearFunction(residual; jac), [1.0 + zero(a), a], (; b)
            )
            sol = solve(prob, GaussNewton())
            val_u2[] = sol.u[2]
            return sol.u[1]
        end
        return ForwardDiff.value(val_u2[])
    end
    @test d_foreign ≈ 1.0 atol = 1.0e-10

    d_moved = ForwardDiff.derivative(3.0) do a
        initprob = NonlinearProblem((v, p) -> v - p, 1.0, a)
        data = SciMLBase.OverrideInitData(
            initprob, nothing,
            isol -> [1.0 + zero(isol.u), isol.u],
            (vp, isol) -> (; c = 2.0),
        )
        residual(u, p) = [u[1] - p.c, 2u[1] - 2p.c]
        jac(u, p) = [1.0 0.0; 2.0 0.0]
        fn = NonlinearFunction(residual; jac, initialization_data = data)
        prob = NonlinearLeastSquaresProblem(fn, [0.0, 0.0], (; a))
        solve(prob, GaussNewton()).u[2]
    end
    @test d_moved ≈ 1.0 atol = 1.0e-10
end

@testset "Bounded NamedTuple init, nested AD reinit!, and nested symbol tags" begin
    for alg in (NewtonRaphson(), TrustRegion())
        d_b = ForwardDiff.derivative(4.0) do x
            prob = NonlinearProblem(
                (u, p) -> u .^ 2 .- p.a, [1.0], (; a = x); lb = [0.0], ub = [10.0]
            )
            only(solve!(init(prob, alg)).u)
        end
        @test d_b ≈ 0.25 atol = 1.0e-10
    end

    d_nest_imm = ForwardDiff.derivative(4.0) do a
        ForwardDiff.derivative(1.0) do b
            prob = NonlinearProblem(
                (u, p) -> [u[1]^2 - p[:a]], [1.0], Base.ImmutableDict(:a => a + b)
            )
            cache = init(prob, Broyden())
            sol1 = solve!(cache)
            SciMLBase.reinit!(cache, [1.0]; p = Base.ImmutableDict(:a => 9.0))
            only(sol1.u) + only(solve!(cache).u)
        end
    end
    @test isapprox(d_nest_imm, -1 / (4 * 5^(3 / 2)); atol = 1.0e-8)

    d_nest_sciml = ForwardDiff.derivative(4.0) do a
        ForwardDiff.derivative(1.0) do b
            prob = NonlinearProblem(
                (u, p) -> [u[1]^2 - p.vals[1]], [1.0], ReinitTestStructP([a + b])
            )
            cache = init(prob, Broyden())
            sol1 = solve!(cache)
            SciMLBase.reinit!(cache, [1.0]; p = ReinitTestStructP([9.0]))
            only(sol1.u) + only(solve!(cache).u)
        end
    end
    @test isapprox(d_nest_sciml, -1 / (4 * 5^(3 / 2)); atol = 1.0e-8)

    D2 = ForwardDiff.Dual{:t2, Float64, 1}
    D1 = ForwardDiff.Dual{:t1, D2, 1}
    d_sym = D1(
        D2(4.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((D2(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    sol_sym = solve!(init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = d_sym)), Broyden()))
    u_sym = only(sol_sym.u)
    @test ForwardDiff.value(ForwardDiff.value(u_sym)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_sym), 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_sym, 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_sym, 1), 1) ≈ -0.03125 atol = 1.0e-10
end

@testset "Cyclic SciMLStructures containers and shared immutable DAGs" begin
    d = ForwardDiff.Dual{:t1}(4.0, 1.0)
    arr = Union{ReinitTestStructP{Vector{typeof(d)}}, AbstractVector}[ReinitTestStructP([d])]
    push!(arr, arr)
    sol_a = solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1].vals[1]], [1.0], arr), Broyden())
    @test ForwardDiff.value(only(sol_a.u)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_a.u), 1) ≈ 0.25 atol = 1.0e-10

    dct = Dict{Symbol, Union{ReinitTestStructP{Vector{typeof(d)}}, AbstractDict}}(
        :s => ReinitTestStructP([d])
    )
    dct[:self] = dct
    sd = NonlinearSolveBase.nodual_value(dct)
    @test sd[:s].vals == [4.0]
    @test sd[:self] === sd
    sol_d = solve(
        NonlinearProblem{false}((u, p) -> u^2 - p[:s].vals[1], 1.0, dct),
        SimpleNewtonRaphson(),
    )
    @test ForwardDiff.value(sol_d.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_d.u, 1) ≈ 0.25 atol = 1.0e-10

    # Shared binary immutable DAGs and deep SVector{1, Any} chain
    imm_dag = Base.ImmutableDict{Symbol, Any}(:v, d)
    for _ in 1:18
        imm_dag = Base.ImmutableDict{Symbol, Any}(
            Base.ImmutableDict{Symbol, Any}(:l, imm_dag), :r, imm_dag
        )
    end
    imm_s = NonlinearSolveBase.nodual_value(imm_dag)
    @test imm_s isa Base.ImmutableDict{Symbol, Any}

    sv_dag = SA{Any}[d, d]
    for _ in 1:18
        sv_dag = SA{Any}[sv_dag, sv_dag]
    end
    sv_s = NonlinearSolveBase.nodual_value(sv_dag)
    @test sv_s isa SVector{2, Any}

    sv_ch = SA{Any}[d]
    for _ in 1:400
        sv_ch = SA{Any}[sv_ch]
    end
    sv_cs = NonlinearSolveBase.nodual_value(sv_ch)
    @test sv_cs isa SVector{1, Any}
    cur_sv = sv_cs
    for _ in 1:400
        cur_sv = cur_sv[1]
    end
    @test cur_sv[1] === 4.0
end


struct ImmVecNoSet{T} <: AbstractVector{T}
    a::T
    b::T
end
Base.size(::ImmVecNoSet) = (2,)
Base.getindex(v::ImmVecNoSet, i::Int) = i == 1 ? v.a : v.b
NonlinearSolveBase.ArrayInterface.can_setindex(::Type{<:ImmVecNoSet}) = false
SciMLStructures.isscimlstructure(::ImmVecNoSet) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, v::ImmVecNoSet) =
    (Any[v.a, v.b], vals -> ImmVecNoSet{Any}(vals[1], vals[2]), true)
SciMLStructures.replace(::SciMLStructures.Tunable, ::ImmVecNoSet, vals) =
    ImmVecNoSet{Any}(vals[1], vals[2])

@testset "Dual-capturing postcondition falls back safely" begin
    d_oop_gn = ForwardDiff.derivative(2.0) do a
        residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a]
        jac(u, p) = [1.0 0.0; 2.0 0.0]
        post(u, prev, p, cache) = [u[1], 3 * a]
        prob = NonlinearLeastSquaresProblem(NonlinearFunction(residual; jac), [1.0, 0.0], (; a))
        solve(prob, GaussNewton(); postcondition = post).u[2]
    end
    @test d_oop_gn ≈ 3.0 atol = 1.0e-10

    d_oop_nr = ForwardDiff.derivative(2.0) do a
        residual(u, p) = [u[1] - p.a, u[2]]
        post(u, prev, p, cache) = [u[1], 3 * a]
        prob = NonlinearProblem(residual, [1.0, 0.0], (; a))
        solve(prob, NewtonRaphson(); postcondition = post).u[2]
    end
    @test d_oop_nr ≈ 3.0 atol = 1.0e-10

    d_oop_init = ForwardDiff.derivative(2.0) do a
        residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a]
        jac(u, p) = [1.0 0.0; 2.0 0.0]
        post(u, prev, p, cache) = [u[1], 3 * a]
        prob = NonlinearLeastSquaresProblem(NonlinearFunction(residual; jac), [1.0, 0.0], (; a))
        solve!(init(prob, GaussNewton(); postcondition = post)).u[2]
    end
    @test d_oop_init ≈ 3.0 atol = 1.0e-10

    d_oop_scalar = ForwardDiff.derivative(2.0) do a
        post(u, prev, p, cache) = 3 * a
        prob = NonlinearProblem{false}((u, p) -> u - p.a, 1.0, (; a))
        solve(prob, NewtonRaphson(); postcondition = post).u
    end
    @test d_oop_scalar ≈ 3.0 atol = 1.0e-10

    d_iip_gn = ForwardDiff.derivative(2.0) do a
        residual!(r, u, p) = (r[1] = u[1] - p.a; r[2] = 2u[1] - 2p.a; nothing)
        jac!(J, u, p) = (J[1, 1] = 1; J[1, 2] = 0; J[2, 1] = 2; J[2, 2] = 0; nothing)
        post!(u, prev, p, cache) = (u[2] = 3 * a; nothing)
        prob = NonlinearLeastSquaresProblem(
            NonlinearFunction(residual!; jac = jac!, resid_prototype = zeros(typeof(a), 2)),
            [one(a), zero(a)], (; a),
        )
        solve(prob, GaussNewton(); postcondition = post!).u[2]
    end
    @test d_iip_gn ≈ 3.0 atol = 1.0e-10
end

@testset "Dual bounds stripping and reinit! with Dual abstol on native=false" begin
    d_bscalar = ForwardDiff.derivative(4.0) do x
        prob = NonlinearProblem(
            (u, p) -> u^2 - p.a, one(x), (; a = x); lb = zero(x), ub = 10 * one(x)
        )
        solve(prob, NewtonRaphson()).u
    end
    @test d_bscalar ≈ 0.25 atol = 1.0e-10

    d_bvec = ForwardDiff.derivative(4.0) do x
        prob = NonlinearProblem(
            (u, p) -> u .^ 2 .- p.a, [one(x)], (; a = x); lb = [zero(x)], ub = [10 * one(x)]
        )
        only(solve(prob, NewtonRaphson()).u)
    end
    @test d_bvec ≈ 0.25 atol = 1.0e-10

    d4 = ForwardDiff.Dual{:r5}(4.0, 1.0)
    d9 = ForwardDiff.Dual{:r5}(9.0, 2.0)
    cache = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = d4)), Broyden())
    solve!(cache)
    SciMLBase.reinit!(cache, [1.0]; p = (; a = d9), abstol = 1.0e-8 * one(d9))
    sol2 = solve!(cache)
    @test ForwardDiff.value(only(sol2.u)) ≈ 3.0 atol = 1.0e-7
    @test ForwardDiff.partials(only(sol2.u), 1) ≈ 1 / 3 atol = 1.0e-7
end

@testset "Non-adjacent immutable DAGs, ImmVecNoSet, unstrippable init, and _UnorderableDual" begin
    d = ForwardDiff.Dual{:dag_c4}(4.0, 1.0)

    # Non-adjacent Base.ImmutableDict DAG (depth 18)
    imm_x = Base.ImmutableDict{Symbol, Any}(:v, d)
    imm_sep = Base.ImmutableDict{Symbol, Any}(:s, 1)
    for _ in 1:18
        imm_x = Base.ImmutableDict{Symbol, Any}(
            Base.ImmutableDict{Symbol, Any}(Base.ImmutableDict{Symbol, Any}(:l, imm_x), :m, imm_sep),
            :r, imm_x,
        )
    end
    t_imm = @elapsed imm_s = NonlinearSolveBase.nodual_value(imm_x)
    @test imm_s isa Base.ImmutableDict{Symbol, Any}
    @test t_imm < 0.5

    # Non-adjacent SVector{3, Any} DAG (depth 18)
    sv_x = SA{Any}[d, d]
    sv_sep = SA{Any}[1.0, 2.0]
    sv_warm = SA{Any}[sv_x, sv_sep, sv_x]
    NonlinearSolveBase.nodual_value(sv_warm)
    for _ in 1:18
        sv_x = SA{Any}[sv_x, sv_sep, sv_x]
    end
    t_sv = @elapsed sv_s = NonlinearSolveBase.nodual_value(sv_x)
    @test sv_s isa SVector{3, Any}
    @test t_sv < 0.5

    # Non-SArray immutable AbstractVector{Any}
    sol_ns = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], ImmVecNoSet{Any}(d, 1.0)),
        Broyden(),
    )
    @test ForwardDiff.value(only(sol_ns.u)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_ns.u), 1) ≈ 0.25 atol = 1.0e-10

    # OverrideInitData single execution on unstrippable OpaqueParams
    for run in (solve, (prob, alg; kw...) -> solve!(init(prob, alg; kw...)))
        calls = Ref(0)
        d_op = ForwardDiff.derivative(3.0) do a
            initp = NonlinearProblem((v, p) -> v - 2.0, 1.0)
            data = SciMLBase.OverrideInitData(
                initp, nothing, isol -> (calls[] += 1; [one(a)]), nothing
            )
            fn = NonlinearFunction(
                (u, p) -> [u[1] - p.a]; jac = (u, p) -> ones(1, 1), initialization_data = data
            )
            prob = NonlinearProblem(fn, [one(a)], OpaqueParams(a))
            only(run(prob, NewtonRaphson(); abstol = 1.0e-8, reltol = 1.0e-8).u)
        end
        @test d_op ≈ 1.0 atol = 1.0e-10
        @test calls[] == 1
    end

    # OverrideInitData introducing unorderable Dual tag does not crash in RetagDual
    d1 = ForwardDiff.Dual{:t1}(2.0, 1.0)
    d2 = ForwardDiff.Dual{:t2}(3.0, 1.0)
    initp_u = NonlinearProblem((v, p) -> v - 2.0, 1.0)
    data_u = SciMLBase.OverrideInitData(
        initp_u, nothing, nothing, (vp, isol) -> (; a = vp.p.a, b = d2)
    )
    fn_u = NonlinearFunction(
        (u, p) -> [u[1] - p.a]; jac = (u, p) -> ones(1, 1), initialization_data = data_u
    )
    sol_u = solve(NonlinearProblem(fn_u, [one(d1)], (; a = d1)), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_u)
    @test ForwardDiff.value(only(sol_u.u)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_u.u), 1) ≈ 1.0 atol = 1.0e-10

    # reinit! with unorderable Dual tags throws ArgumentError
    cache_u = init(NonlinearProblem((u, p) -> [u[1] - p.a], [1.0], (; a = d1)), Broyden())
    @test_throws ArgumentError SciMLBase.reinit!(cache_u; p = (; a = d1, b = d2))
end

struct FreshCanonR5
    x::Any
end
SciMLStructures.isscimlstructure(::FreshCanonR5) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::FreshCanonR5) =
    (SVector{2, Any}(s.x, 0.0), v -> FreshCanonR5(v[1]), false)
SciMLStructures.replace(::SciMLStructures.Tunable, ::FreshCanonR5, v) = FreshCanonR5(v[1])

mutable struct MutCyclicSciMLR5
    vals::Vector{Any}
    extra::Any
end
SciMLStructures.isscimlstructure(::MutCyclicSciMLR5) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::MutCyclicSciMLR5) =
    (s.vals, v -> MutCyclicSciMLR5(v, s.extra), true)
SciMLStructures.replace(::SciMLStructures.Tunable, s::MutCyclicSciMLR5, v) =
    MutCyclicSciMLR5(v, s.extra)

@testset "GC ABA rooting for immutable memoization" begin
    v_fc = [FreshCanonR5(ForwardDiff.Dual{:aba_fc}(Float64(i), 1.0)) for i in 1:100_000]
    s_fc = NonlinearSolveBase.nodual_value(v_fc)
    @test count(i -> s_fc[i].x != Float64(i), 1:100_000) == 0

    v_iv = [ImmVecNoSet{Any}(ForwardDiff.Dual{:aba_iv}(Float64(i), 1.0), 0.0) for i in 1:200_000]
    s_iv = NonlinearSolveBase.nodual_value(v_iv)
    @test count(i -> s_iv[i][1] != Float64(i), 1:200_000) == 0

    f_aba(u, p) = [u[1]^2 - sum(s -> s.x, p) / length(p)]
    x0 = 4.0
    n = 100_000
    expected_u = sqrt(x0 + (n + 1) / 2)
    expected_du = 1 / (2 * expected_u)
    local got_u = NaN
    got_du = ForwardDiff.derivative(x0) do x
        p = [FreshCanonR5(x + Float64(i)) for i in 1:n]
        sol = solve(NonlinearProblem(f_aba, [expected_u], p), Broyden())
        got_u = ForwardDiff.value(only(sol.u))
        only(sol.u)
    end
    @test got_u ≈ expected_u rtol = 1.0e-8
    @test got_du ≈ expected_du rtol = 1.0e-7
end

@testset "Bounded NLLS with Dual bounds" begin
    d_inact = ForwardDiff.derivative(4.0) do x
        prob = NonlinearLeastSquaresProblem(
            (u, p) -> [u[1]^2 - p.a, u[1]^2 - p.a], [1.0], (; a = x);
            lb = [zero(x)], ub = [10 * one(x)],
        )
        only(solve(prob, GaussNewton()).u)
    end
    @test d_inact isa Float64
    @test d_inact ≈ 0.25 atol = 1.0e-10

    d_inact_init = ForwardDiff.derivative(4.0) do x
        prob = NonlinearLeastSquaresProblem(
            (u, p) -> [u[1]^2 - p.a, u[1]^2 - p.a], [1.0], (; a = x);
            lb = [zero(x)], ub = [10 * one(x)],
        )
        only(solve!(init(prob, GaussNewton())).u)
    end
    @test d_inact_init isa Float64
    @test d_inact_init ≈ 0.25 atol = 1.0e-10

    for alg in (GaussNewton(), LevenbergMarquardt())
        d_act = ForwardDiff.derivative(2.0) do x
            prob = NonlinearLeastSquaresProblem(
                (u, p) -> [u[1] - 0.5], [3.0], (; a = x);
                lb = [x], ub = [10 * one(x)],
            )
            only(solve(prob, alg).u)
        end
        @test d_act isa Float64
        @test d_act ≈ 1.0 atol = 1.0e-8
    end

    d_mix = ForwardDiff.derivative(2.0) do x
        prob = NonlinearLeastSquaresProblem(
            (u, p) -> [u[1] - p.a, u[2] - 0.5], [1.0, 3.0], (; a = x);
            lb = [0.0 * x, x], ub = [10.0 * one(x), 10.0 * one(x)],
        )
        solve(prob, GaussNewton()).u
    end
    @test eltype(d_mix) === Float64
    @test d_mix ≈ [1.0, 1.0] atol = 1.0e-8

    d_sym = ForwardDiff.Dual{:nlls_lb}(2.0, 1.0)
    sol_sym = solve(
        NonlinearLeastSquaresProblem(
            (u, p) -> [u[1] - 0.5], [3.0], (; a = d_sym);
            lb = [d_sym], ub = [10 * one(d_sym)],
        ),
        GaussNewton(),
    )
    @test SciMLBase.successful_retcode(sol_sym)
    @test ForwardDiff.value(only(sol_sym.u)) ≈ 2.0 atol = 1.0e-8
    @test ForwardDiff.partials(only(sol_sym.u), 1) ≈ 1.0 atol = 1.0e-8

    d_nested_lb = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(1.0) do b
            prob = NonlinearLeastSquaresProblem(
                (u, p) -> [u[1] - 0.5], [4.0], (; a);
                lb = [a + b], ub = [10.0 * one(a + b)],
            )
            only(solve(prob, GaussNewton()).u)
        end
    end
    @test d_nested_lb ≈ 0.0 atol = 1.0e-8
end

@testset "Nested AD with Dual abstol/reltol on init and reinit!" begin
    d2_init = ForwardDiff.derivative(4.0) do a
        ForwardDiff.derivative(1.0) do b
            prob = NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = a + b))
            cache = init(prob, NewtonRaphson(); abstol = 1.0e-8 * one(a + b))
            only(solve!(cache).u)
        end
    end
    @test d2_init ≈ -1 / (4 * 5^(3 / 2)) atol = 1.0e-8

    d2_reinit = ForwardDiff.derivative(4.0) do a
        ForwardDiff.derivative(1.0) do b
            prob = NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = a + b))
            cache = init(prob, NewtonRaphson())
            solve!(cache)
            SciMLBase.reinit!(
                cache, [1.0]; p = (; a = 2a + b), abstol = 1.0e-8 * one(a + b),
            )
            only(solve!(cache).u)
        end
    end
    @test d2_reinit ≈ -1 / 54 atol = 1.0e-8

    d2_probkw = ForwardDiff.derivative(4.0) do a
        ForwardDiff.derivative(1.0) do b
            prob = NonlinearProblem(
                (u, p) -> [u[1]^2 - p.a], [1.0], (; a = a + b);
                abstol = 1.0e-8 * one(a + b), reltol = 1.0e-8 * one(a + b),
            )
            only(solve!(init(prob, NewtonRaphson())).u)
        end
    end
    @test d2_probkw ≈ -1 / (4 * 5^(3 / 2)) atol = 1.0e-8
end

@testset "Tuple, NamedTuple, and immutable Vector{Any} DAG scaling" begin
    d_t = ForwardDiff.Dual{:tdag}(4.0, 1.0)
    t = Tuple{Any, Any}((d_t, d_t))
    for _ in 1:14
        t = Tuple{Any, Any}((t, t))
    end
    t_el = @elapsed st = NonlinearSolveBase.nodual_value(t)
    @test t_el < 5.0
    leaf = st
    while leaf isa Tuple
        leaf = leaf[1]
    end
    @test leaf === 4.0

    d_nt = ForwardDiff.Dual{:ntdag}(4.0, 1.0)
    nt = NamedTuple{(:a, :b), Tuple{Any, Any}}((d_nt, d_nt))
    for _ in 1:18
        nt = NamedTuple{(:a, :b), Tuple{Any, Any}}((nt, nt))
    end
    nt_el = @elapsed snt = NonlinearSolveBase.nodual_value(nt)
    @test nt_el < 5.0
    @test typeof(snt) === NamedTuple{(:a, :b), Tuple{Any, Any}}
    @test snt.a === snt.b

    d_iv = ForwardDiff.Dual{:ivdag}(4.0, 1.0)
    iv = ImmVecNoSet{Any}(d_iv, d_iv)
    for _ in 1:20
        iv = ImmVecNoSet{Any}(iv, iv)
    end
    iv_el = @elapsed siv = NonlinearSolveBase.nodual_value(iv)
    @test iv_el < 5.0
    @test typeof(siv) === ImmVecNoSet{Any}
    @test siv[1] === siv[2]
end

@testset "Nested Symbol tags on IIP NonlinearProblem and NLLS" begin
    D2 = ForwardDiff.Dual{:ns2, Float64, 1}
    D1 = ForwardDiff.Dual{:ns1, D2, 1}
    d = D1(
        D2(4.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((D2(1.0, ForwardDiff.Partials((0.0,))),)),
    )

    f_iip!(du, u, p) = (du[1] = u[1]^2 - p.a; nothing)
    sol_iip = solve(NonlinearProblem(f_iip!, [1.0], (; a = d)), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_iip)
    u_iip = only(sol_iip.u)
    @test ForwardDiff.value(ForwardDiff.value(u_iip)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_iip), 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_iip, 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_iip, 1), 1) ≈ -1 / 32 atol = 1.0e-10

    sol_nlls = solve(
        NonlinearLeastSquaresProblem((u, p) -> [u[1]^2 - p.a, u[1]^2 - p.a], [1.0], (; a = d)),
        GaussNewton(),
    )
    @test SciMLBase.successful_retcode(sol_nlls)
    u_nlls = only(sol_nlls.u)
    @test ForwardDiff.value(ForwardDiff.value(u_nlls)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_nlls), 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_nlls, 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_nlls, 1), 1) ≈ -1 / 32 atol = 1.0e-10

    fnlls_iip!(r, u, p) = (r[1] = u[1]^2 - p.a; r[2] = u[1]^2 - p.a; nothing)
    sol_nlls_iip = solve(
        NonlinearLeastSquaresProblem(
            NonlinearFunction(fnlls_iip!; resid_prototype = zeros(2)), [1.0], (; a = d),
        ),
        GaussNewton(),
    )
    @test SciMLBase.successful_retcode(sol_nlls_iip)
    u_ni = only(sol_nlls_iip.u)
    @test ForwardDiff.value(ForwardDiff.value(u_ni)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_ni), 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_ni, 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_ni, 1), 1) ≈ -1 / 32 atol = 1.0e-10
end

@testset "OverrideInitData InitialFailure with unstrippable p runs once on init" begin
    for alg in (NewtonRaphson(), SimpleNewtonRaphson())
        calls = Ref(0)
        d = ForwardDiff.derivative(2.0) do a
            initp = NonlinearProblem((v, p) -> [v[1]^2 + 1.0], [1.0])
            data = SciMLBase.OverrideInitData(
                initp, (ip, vp) -> (calls[] += 1; ip), nothing, nothing,
            )
            fn = NonlinearFunction(
                (u, p) -> [u[1] - p.a]; jac = (u, p) -> ones(1, 1), initialization_data = data,
            )
            cache = init(NonlinearProblem(fn, [one(a)], OpaqueParams(a)), alg; maxiters = 2)
            sol = solve!(cache)
            @test sol.retcode == SciMLBase.ReturnCode.InitialFailure
            only(sol.u)
        end
        @test calls[] == 1
        @test d == 0.0
    end
end

@testset "Non-isbits Dual arrays with #undef slots" begin
    d_abs = ForwardDiff.derivative(4.0) do x
        v = Vector{ForwardDiff.Dual}(undef, 2)
        v[1] = x
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], v), NewtonRaphson()).u)
    end
    @test d_abs ≈ 0.25 atol = 1.0e-10

    d_big = ForwardDiff.derivative(big"4.0") do x
        v = Vector{typeof(x)}(undef, 2)
        v[1] = x
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [big"1.0"], v), NewtonRaphson()).u)
    end
    @test d_big ≈ 0.25 atol = 1.0e-10

    v_sub = Vector{ForwardDiff.Dual}(undef, 3)
    v_sub[1] = ForwardDiff.Dual{:undef_sub}(4.0, 1.0)
    sol_sub = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.a[1]], [1.0], (; a = view(v_sub, 1:2))),
        Broyden(),
    )
    @test SciMLBase.successful_retcode(sol_sub)
    @test ForwardDiff.value(only(sol_sub.u)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_sub.u), 1) ≈ 0.25 atol = 1.0e-10
end

@testset "Round 5 secondary fixes" begin
    D_c = ForwardDiff.Dual{:cplx_r5, Float64, 1}
    @test NonlinearSolveBase._primal_real_type(Complex{D_c}) === Float64

    d1 = ForwardDiff.Dual{:ru1}(2.0, 1.0)
    d2 = ForwardDiff.Dual{:ru2}(3.0, 1.0)
    cache_u0 = init(NonlinearProblem((u, p) -> [u[1] - p.a], [1.0], (; a = d1)), Broyden())
    @test_throws ArgumentError SciMLBase.reinit!(cache_u0, Any[d1, d2]; p = (; a = d1))

    d_mc = ForwardDiff.Dual{:mcs_r5}(4.0, 1.0)
    s_mc = MutCyclicSciMLR5(Any[d_mc], nothing)
    push!(s_mc.vals, s_mc)
    s_mc.extra = s_mc
    res_mc = NonlinearSolveBase.nodual_value(s_mc)
    @test res_mc.vals[1] === 4.0
    @test res_mc.vals[2] === res_mc
end

mutable struct MutNodeR6
    val::Any
    next::Any
end
SciMLStructures.isscimlstructure(::MutNodeR6) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, n::MutNodeR6) =
    (n.val, v -> MutNodeR6(v, n.next), true)
SciMLStructures.canonicalize(::SciMLStructures.Constants, n::MutNodeR6) =
    (n.next, v -> MutNodeR6(n.val, v), true)
SciMLStructures.replace(::SciMLStructures.Tunable, n::MutNodeR6, v) = MutNodeR6(v, n.next)
SciMLStructures.replace(::SciMLStructures.Constants, n::MutNodeR6, v) = MutNodeR6(n.val, v)

mutable struct MutCyclicSciML2R6
    a::Vector{Any}
    b::Vector{Any}
end
SciMLStructures.isscimlstructure(::MutCyclicSciML2R6) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::MutCyclicSciML2R6) =
    (s.a, v -> MutCyclicSciML2R6(v, s.b), true)
SciMLStructures.canonicalize(::SciMLStructures.Constants, s::MutCyclicSciML2R6) =
    (s.b, v -> MutCyclicSciML2R6(s.a, v), true)
SciMLStructures.replace(::SciMLStructures.Tunable, s::MutCyclicSciML2R6, v) =
    MutCyclicSciML2R6(v, s.b)
SciMLStructures.replace(::SciMLStructures.Constants, s::MutCyclicSciML2R6, v) =
    MutCyclicSciML2R6(s.a, v)

@testset "Unsized pointer fields alongside Any containers" begin
    sol_sym = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.data[1]], [1.0], (; mode = :fast, data = Any[4.0]),
        ),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(sol_sym)
    @test only(sol_sym.u) ≈ 2.0 atol = 1.0e-10

    sol_str = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.data[:a]], [1.0],
            (; label = "abc", data = Dict{Symbol, Any}(:a => 4.0)),
        ),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(sol_str)
    @test only(sol_str.u) ≈ 2.0 atol = 1.0e-10

    sol_sc = solve(
        NonlinearProblem{false}(
            (u, p) -> u^2 - p.vals[1], 1.0, (; mode = :fast, vals = Any[4.0]),
        ),
        SimpleNewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(sol_sc)
    @test sol_sc.u ≈ 2.0 atol = 1.0e-10

    extra_fields = Any[:fast, "abc", Core.svec(1, 2), Base]
    @static if VERSION >= v"1.11"
        mem = Memory{Float64}(undef, 1)
        mem[1] = 4.0
        push!(extra_fields, mem)
    end
    for extra_field in extra_fields
        p_mix = (; tag = extra_field, data = Any[4.0])
        sol_m = solve(NonlinearProblem((u, p) -> [u[1]^2 - p.data[1]], [1.0], p_mix), NewtonRaphson())
        @test SciMLBase.successful_retcode(sol_m)
        @test only(sol_m.u) ≈ 2.0 atol = 1.0e-10
    end

    d_unsized = ForwardDiff.Dual{:unsized}(4.0, 1.0)
    sol_d = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.x[1]], [1.0], (; mode = :fast, x = [d_unsized], extra = Any[1.0]),
        ),
        Broyden(),
    )
    @test SciMLBase.successful_retcode(sol_d)
    @test ForwardDiff.value(only(sol_d.u)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_d.u), 1) ≈ 0.25 atol = 1.0e-10
end

@testset "Nested AD tag ordering with outer u0 or lb/ub" begin
    d_flat = ForwardDiff.derivative(4.0) do a
        ForwardDiff.derivative(2.0) do b
            prob = NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [one(b)], [a])
            only(solve(prob, NewtonRaphson()).u) * b
        end
    end
    @test d_flat isa Float64
    @test d_flat ≈ 0.25 atol = 1.0e-10

    d_scalar = ForwardDiff.derivative(4.0) do a
        ForwardDiff.derivative(2.0) do b
            prob = NonlinearProblem{false}((u, p) -> u^2 - p.a, one(b), (; a))
            solve(prob, SimpleNewtonRaphson()).u * b
        end
    end
    @test d_scalar isa Float64
    @test d_scalar ≈ 0.25 atol = 1.0e-10

    d_nlls_lb = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            prob = NonlinearLeastSquaresProblem(
                (u, p) -> [u[1] - p.a, u[2] - 0.5], [1.0, 4.0], (; a);
                lb = [0.0, b], ub = [10.0, 10.0],
            )
            sol = solve(prob, GaussNewton())
            sol.u[1] * sol.u[2]
        end
    end
    @test d_nlls_lb isa Float64
    @test d_nlls_lb ≈ 1.0 atol = 1.0e-8

    d_rankdef = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a]
            jac(u, p) = [1.0 0.0; 2.0 0.0]
            prob = NonlinearLeastSquaresProblem(
                NonlinearFunction(residual; jac), [1.0 + zero(b), b], (; a),
            )
            sol = solve(prob, GaussNewton())
            sol.u[1] * sol.u[2]
        end
    end
    @test d_rankdef isa Float64
    @test d_rankdef ≈ 1.0 atol = 1.0e-8
end

@testset "Full-rank postcondition tangents on vector and scalar NonlinearProblem" begin
    d_oop = ForwardDiff.derivative(2.0) do a
        f(u, p) = [u[1] - p.a, u[2] - 1.0]
        post(u, prev, p, cache) = [u[1], 3 * p.a]
        solve(NonlinearProblem(f, [1.0, 0.0], (; a)), NewtonRaphson(); postcondition = post).u[2]
    end
    @test d_oop ≈ 3.0 atol = 1.0e-10

    d_iip = ForwardDiff.derivative(2.0) do a
        f!(du, u, p) = (du[1] = u[1] - p.a; du[2] = u[2] - 1.0; nothing)
        post!(u, prev, p, cache) = (u[2] = 3 * p.a; nothing)
        solve(NonlinearProblem(f!, [1.0, 0.0], (; a)), NewtonRaphson(); postcondition = post!).u[2]
    end
    @test d_iip ≈ 3.0 atol = 1.0e-10

    d_init = ForwardDiff.derivative(2.0) do a
        f(u, p) = [u[1] - p.a, u[2] - 1.0]
        post(u, prev, p, cache) = [u[1], 3 * p.a]
        solve!(
            init(NonlinearProblem(f, [1.0, 0.0], (; a)), NewtonRaphson(); postcondition = post),
        ).u[2]
    end
    @test d_init ≈ 3.0 atol = 1.0e-10

    d_sc = ForwardDiff.derivative(2.0) do a
        post(u, prev, p, cache) = 3 * p.a
        solve(
            NonlinearProblem{false}((u, p) -> u - p.a, 1.0, (; a)),
            NewtonRaphson(); postcondition = post,
        ).u
    end
    @test d_sc ≈ 3.0 atol = 1.0e-10
end

@testset "Bounded NonlinearProblem with active Dual bounds" begin
    d_no_p = ForwardDiff.derivative(2.0) do x
        prob = NonlinearProblem(
            (u, p) -> [u[1] - 0.5], [3.0 + zero(x)]; lb = [x], ub = [10.0 * one(x)],
        )
        only(solve(prob, TrustRegion()).u)
    end
    @test d_no_p ≈ 1.0 atol = 1.0e-8

    d_with_p = ForwardDiff.derivative(2.0) do x
        prob = NonlinearProblem(
            (u, p) -> [u[1] - 0.5], [3.0 + zero(x)], (; a = x); lb = [x], ub = [10.0 * one(x)],
        )
        only(solve(prob, TrustRegion()).u)
    end
    @test d_with_p ≈ 1.0 atol = 1.0e-8
end

@testset "Mutable cyclic SciMLStructures direct and multi-portion cycles" begin
    d = ForwardDiff.Dual{:cyc_r6}(4.0, 1.0)
    n1 = MutNodeR6(d, nothing)
    n2 = MutNodeR6(1.0, n1)
    n1.next = n2
    res_n = NonlinearSolveBase.nodual_value(n1)
    @test res_n.val === 4.0
    @test res_n.next.val === 1.0
    @test res_n.next.next === res_n

    s2 = MutCyclicSciML2R6(Any[d], Any[1.0])
    push!(s2.a, s2)
    push!(s2.b, s2)
    ss = NonlinearSolveBase.nodual_value(s2)
    @test ss.a[1] === 4.0
    @test ss.b[1] === 1.0
    @test ss.a[2] === ss
    @test ss.b[2] === ss

    @test NonlinearSolveBase._primal_real_value(
        Complex(ForwardDiff.Dual{:cplx_val_r6}(1.0e-8, 1.0), ForwardDiff.Dual{:cplx_val_r6}(0.0, 0.0)),
    ) === 1.0e-8
end


mutable struct InplaceSciMLR7
    vals::Vector{Any}
end
SciMLStructures.isscimlstructure(::InplaceSciMLR7) = true
SciMLStructures.ismutablescimlstructure(::InplaceSciMLR7) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::InplaceSciMLR7) =
    (s.vals, v -> (copyto!(s.vals, v); s), true)

struct ImmFlaggedMutSciMLR7
    vals::Vector{Any}
end
SciMLStructures.isscimlstructure(::ImmFlaggedMutSciMLR7) = true
SciMLStructures.ismutablescimlstructure(::ImmFlaggedMutSciMLR7) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::ImmFlaggedMutSciMLR7) =
    (s.vals, v -> (copyto!(s.vals, v); s), true)

mutable struct AbsentTunableCyclicR7
    c::Vector{Any}
end
SciMLStructures.isscimlstructure(::AbsentTunableCyclicR7) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, ::AbsentTunableCyclicR7) =
    (nothing, nothing, nothing)
SciMLStructures.canonicalize(::SciMLStructures.Constants, s::AbsentTunableCyclicR7) =
    (s.c, v -> AbsentTunableCyclicR7(v), true)
SciMLStructures.replace(::SciMLStructures.Constants, ::AbsentTunableCyclicR7, v) =
    AbsentTunableCyclicR7(v)

mutable struct MutParamCyclicR7{T}
    vals::T
    next::Any
end
SciMLStructures.isscimlstructure(::MutParamCyclicR7) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::MutParamCyclicR7) =
    (s.vals, v -> MutParamCyclicR7(v, s.next), true)
SciMLStructures.canonicalize(::SciMLStructures.Constants, s::MutParamCyclicR7) =
    (s.next, v -> MutParamCyclicR7(s.vals, v), true)
SciMLStructures.replace(::SciMLStructures.Tunable, s::MutParamCyclicR7, v) =
    MutParamCyclicR7(v, s.next)
SciMLStructures.replace(::SciMLStructures.Constants, s::MutParamCyclicR7, v) =
    MutParamCyclicR7(s.vals, v)

mutable struct MutParamCyclic2R7{T, U}
    vals::T
    meta::U
    next::Any
end
SciMLStructures.isscimlstructure(::MutParamCyclic2R7) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::MutParamCyclic2R7) =
    (s.vals, v -> MutParamCyclic2R7(v, s.meta, s.next), true)
SciMLStructures.canonicalize(::SciMLStructures.Constants, s::MutParamCyclic2R7) =
    (s.meta, v -> MutParamCyclic2R7(s.vals, v, s.next), true)
SciMLStructures.canonicalize(::SciMLStructures.Discrete, s::MutParamCyclic2R7) =
    (s.next, v -> MutParamCyclic2R7(s.vals, s.meta, v), true)
SciMLStructures.replace(::SciMLStructures.Tunable, s::MutParamCyclic2R7, v) =
    MutParamCyclic2R7(v, s.meta, s.next)
SciMLStructures.replace(::SciMLStructures.Constants, s::MutParamCyclic2R7, v) =
    MutParamCyclic2R7(s.vals, v, s.next)
SciMLStructures.replace(::SciMLStructures.Discrete, s::MutParamCyclic2R7, v) =
    MutParamCyclic2R7(s.vals, s.meta, v)

struct ImmBoxR7{T}
    data::Vector{T}
end
struct OuterInlineR7
    flag::Bool
    child::ImmBoxR7{Any}
end

@testset "Bounded NonlinearProblem with non-Dual bounds and structured Dual p" begin
    for alg in (NewtonRaphson(), BoundedTrustRegion(), TrustRegion())
        d_active = ForwardDiff.derivative(2.0) do x
            prob = NonlinearProblem(
                (u, p) -> [u[1] - p.a], [3.0], (; a = x); lb = [2.5], ub = [10.0],
            )
            only(solve(prob, alg).u)
        end
        @test d_active ≈ 0.0 atol = 1.0e-10

        d_inactive = ForwardDiff.derivative(2.0) do x
            prob = NonlinearProblem(
                (u, p) -> [u[1] - p.a], [3.0], (; a = x); lb = [-1.0], ub = [10.0],
            )
            only(solve(prob, alg).u)
        end
        @test d_inactive ≈ 1.0 atol = 1.0e-10
    end

    d_init = ForwardDiff.derivative(2.0) do x
        prob = NonlinearProblem(
            (u, p) -> [u[1] - p.a], [3.0], (; a = x); lb = [2.5], ub = [10.0],
        )
        cache = init(prob, NewtonRaphson())
        only(solve!(cache).u)
    end
    @test d_init ≈ 0.0 atol = 1.0e-10

    d_u0_active = ForwardDiff.derivative(2.0) do x
        prob = NonlinearProblem(
            (u, p) -> [u[1] - 0.5], [3.0 + zero(x)], (; a = 1.0); lb = [2.5], ub = [10.0],
        )
        only(solve(prob, TrustRegion()).u)
    end
    @test d_u0_active ≈ 0.0 atol = 1.0e-10
end

@testset "Rank-deficient StaticArray implicit sensitivity solve" begin
    d2 = ForwardDiff.derivative(2.0) do x
        f2(u, p) = SA[u[1] - p.a, zero(u[1])]
        prob = NonlinearProblem(f2, SA[1.0 + zero(x), 3x], (; a = x))
        solve(prob, TrustRegion()).u
    end
    @test all(isfinite, d2)
    @test d2 ≈ SA[1.0, 3.0] atol = 1.0e-8

    d3 = ForwardDiff.derivative(2.0) do x
        f3(u, p) = SA[u[1] - p.a, zero(u[1]), zero(u[1])]
        prob = NonlinearProblem(f3, SA[1.0 + zero(x), 3x, 5x], (; a = x))
        solve(prob, TrustRegion()).u
    end
    @test all(isfinite, d3)
    @test d3 ≈ SA[1.0, 3.0, 5.0] atol = 1.0e-8

    A4 = SMatrix{4, 4, Float64}(
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    )
    B4 = SVector{4, Float64}(1.0, 0.0, 0.0, 0.0)
    z4 = NonlinearSolveBase.implicit_sensitivity_solve(A4, B4)
    @test z4 isa SVector{4, Float64}
    @test all(isfinite, z4)
    @test z4 ≈ SA[1.0, 0.0, 0.0, 0.0] atol = 1.0e-8
end

@testset "Mutable SciMLStructures without replace do not mutate caller p" begin
    mutated = Ref(false)
    deriv = ForwardDiff.derivative(4.0) do x
        p = InplaceSciMLR7(Any[x])
        sol = solve(NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [1.0], p), Broyden())
        mutated[] = !(p.vals[1] isa ForwardDiff.Dual)
        only(sol.u)
    end
    @test deriv ≈ 0.25 atol = 1.0e-10
    @test !mutated[]

    mutated_init = Ref(false)
    deriv_init = ForwardDiff.derivative(4.0) do x
        p = InplaceSciMLR7(Any[x])
        cache = init(NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [1.0], p), Broyden())
        sol = solve!(cache)
        mutated_init[] = !(p.vals[1] isa ForwardDiff.Dual)
        only(sol.u)
    end
    @test deriv_init ≈ 0.25 atol = 1.0e-10
    @test !mutated_init[]

    mutated_iv = Ref(false)
    deriv_iv = ForwardDiff.derivative(4.0) do x
        p = InplaceSciMLR7(Any[x])
        sol = solve(IntervalNonlinearProblem((u, p) -> u^2 - p.vals[1], (0.0, 5.0), p), ITP())
        mutated_iv[] = !(p.vals[1] isa ForwardDiff.Dual)
        sol.u
    end
    @test deriv_iv ≈ 0.25 atol = 1.0e-10
    @test !mutated_iv[]

    mutated_flag = Ref(false)
    deriv_flag = ForwardDiff.derivative(4.0) do x
        p = ImmFlaggedMutSciMLR7(Any[x])
        sol = solve(NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [1.0], p), Broyden())
        mutated_flag[] = !(p.vals[1] isa ForwardDiff.Dual)
        only(sol.u)
    end
    @test deriv_flag ≈ 0.25 atol = 1.0e-10
    @test !mutated_flag[]
end

@testset "Cyclic and DAG immutable AbstractArray wrappers with can_setindex" begin
    d_view = ForwardDiff.derivative(4.0) do x
        a = Any[x, nothing]
        v = view(a, 1:2)
        a[2] = v
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [one(x)], v), Broyden()).u)
    end
    @test d_view ≈ 0.25 atol = 1.0e-10

    d_sized = ForwardDiff.derivative(4.0) do x
        a = Any[x, nothing]
        sv = SizedVector{2}(a)
        a[2] = sv
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [one(x)], sv), Broyden()).u)
    end
    @test d_sized ≈ 0.25 atol = 1.0e-10

    d_perm = ForwardDiff.derivative(4.0) do x
        m = Matrix{Any}(undef, 2, 2)
        fill!(m, nothing)
        m[1, 1] = x
        pm = PermutedDimsArray(m, (2, 1))
        m[1, 2] = pm
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [one(x)], pm), Broyden()).u)
    end
    @test d_perm ≈ 0.25 atol = 1.0e-10

    d_dag_view = ForwardDiff.derivative(4.0) do x
        node = Any[x, nothing]
        for _ in 1:20
            v = view(node, 1:2)
            node = Any[v, v]
        end
        p = view(node, 1:2)
        leaf(w) = w isa AbstractArray ? leaf(w[1]) : w
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - leaf(p)], [one(x)], p), Broyden()).u)
    end
    @test d_dag_view ≈ 0.25 atol = 1.0e-10

    d_dag_sized = ForwardDiff.derivative(4.0) do x
        node = Any[x, nothing]
        for _ in 1:20
            sv = SizedVector{2}(node)
            node = Any[sv, sv]
        end
        p = SizedVector{2}(node)
        leaf(w) = w isa AbstractArray ? leaf(w[1]) : w
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - leaf(p)], [one(x)], p), Broyden()).u)
    end
    @test d_dag_sized ≈ 0.25 atol = 1.0e-10
end

@testset "Nested-AD reinit! preserves inner-only Dual tags" begin
    d_inner_u0 = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a]
            jac(u, p) = [1.0 0.0; 2.0 0.0]
            prob = NonlinearLeastSquaresProblem(
                NonlinearFunction(residual; jac), [1.0 + zero(a), a], (; a = a + b),
            )
            cache = init(prob, GaussNewton())
            solve!(cache)
            SciMLBase.reinit!(cache, [1.0 + zero(a), 2a]; p = (; a = 3b + a))
            sol2 = solve!(cache)
            sol2.u[1] * sol2.u[2]
        end
    end
    @test d_inner_u0 ≈ 6.0 atol = 1.0e-10

    d_keep_u0 = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a]
            jac(u, p) = [1.0 0.0; 2.0 0.0]
            prob = NonlinearLeastSquaresProblem(
                NonlinearFunction(residual; jac), [1.0 + zero(a), 2a], (; a = a + b),
            )
            cache = init(prob, GaussNewton())
            solve!(cache)
            SciMLBase.reinit!(cache; p = (; a = 3b + a))
            sol2 = solve!(cache)
            sol2.u[1] * sol2.u[2]
        end
    end
    @test d_keep_u0 ≈ 6.0 atol = 1.0e-10

    d_inner_p = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            residual(u, p) = [u[1] - p.a, 2u[1] - 2p.a]
            jac(u, p) = [1.0 0.0; 2.0 0.0]
            prob = NonlinearLeastSquaresProblem(
                NonlinearFunction(residual; jac), [1.0 + zero(a), b], (; a = a),
            )
            cache = init(prob, GaussNewton())
            solve!(cache)
            SciMLBase.reinit!(cache, [1.0 + zero(a), 2b])
            sol2 = solve!(cache)
            sol2.u[1] * sol2.u[2]
        end
    end
    @test d_inner_p ≈ 2.0 atol = 1.0e-10
end

@testset "Cyclic SciMLStructures with absent portions and parametric structs" begin
    d_absent = ForwardDiff.derivative(4.0) do x
        s = AbsentTunableCyclicR7(Any[x])
        push!(s.c, s)
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - p.c[1]], [one(x)], s), Broyden()).u)
    end
    @test d_absent ≈ 0.25 atol = 1.0e-10

    d = ForwardDiff.Dual{:mp_r7}(4.0, 1.0)
    mc = MutParamCyclicR7([d], nothing)
    mc.next = mc
    s = NonlinearSolveBase.nodual_value(mc)
    @test s isa MutParamCyclicR7{Vector{Float64}}
    @test s.next === s
    @test s.vals[1] === 4.0
    @test !(s.next.vals[1] isa ForwardDiff.Dual)

    d_mp = ForwardDiff.derivative(4.0) do x
        p = MutParamCyclicR7([x], nothing)
        p.next = p
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [one(x)], p), Broyden()).u)
    end
    @test d_mp ≈ 0.25 atol = 1.0e-10

    mc2 = MutParamCyclic2R7([d], [d], nothing)
    mc2.next = mc2
    s2 = NonlinearSolveBase.nodual_value(mc2)
    @test s2 isa MutParamCyclic2R7{Vector{Float64}, Vector{Float64}}
    @test s2.next === s2
    @test s2.vals[1] === 4.0
    @test s2.meta[1] === 4.0
end

@testset "Mixed-size allocatedinline immutable DAG memoization" begin
    NT = NamedTuple{(:flag, :l, :r), Tuple{Bool, Any, Any}}
    leaf_nt(w) = w isa NamedTuple ? leaf_nt(w.l) : w
    function run_nt_dag(depth)
        return ForwardDiff.derivative(4.0) do x
            n = NT((true, x, x))
            for i in 1:depth
                n = NT((iseven(i), n, n))
            end
            only(solve(NonlinearProblem((u, p) -> [u[1]^2 - leaf_nt(p)], [one(x)], n), Broyden()).u)
        end
    end
    @test run_nt_dag(1) ≈ 0.25 atol = 1.0e-10
    @test run_nt_dag(12) ≈ 0.25 atol = 1.0e-10
    d_dag = ForwardDiff.Dual{ForwardDiff.Tag{:dag_strip, Float64}, Float64, 1}(4.0, ForwardDiff.Partials((1.0,)))
    n_warm = NT((true, d_dag, d_dag))
    @test leaf_nt(NonlinearSolveBase.nodual_value(n_warm)) === 4.0
    n_deep = NT((true, d_dag, d_dag))
    for i in 1:25
        n_deep = NT((iseven(i), n_deep, n_deep))
    end
    t_strip = @elapsed stripped_deep = NonlinearSolveBase.nodual_value(n_deep)
    @test leaf_nt(stripped_deep) === 4.0
    @test t_strip < 1.0

    d_outer = ForwardDiff.derivative(4.0) do x
        leaf_v = Any[x]
        node = OuterInlineR7(true, ImmBoxR7(leaf_v))
        for i in 1:16
            node = OuterInlineR7(iseven(i), ImmBoxR7(Any[node, node]))
        end
        leaf_o(w) = w isa OuterInlineR7 ? leaf_o(w.child.data[1]) : w
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - leaf_o(p)], [one(x)], node), Broyden()).u)
    end
    @test d_outer ≈ 0.25 atol = 1.0e-10
end


struct InlineTagR8{T}
    tag::Float64
    x::T
end

struct GcArrayR8{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::GcArrayR8) = size(v.data)
Base.getindex(v::GcArrayR8, i::Int) = (GC.gc(false); v.data[i])
Base.setindex!(v::GcArrayR8, x, i::Int) = (v.data[i] = x)
Base.similar(v::GcArrayR8, ::Type{S}, dims::Dims) where {S} = GcArrayR8(Vector{S}(undef, dims))

struct SReinitR8{T}
    x::T
end
SciMLStructures.isscimlstructure(::SReinitR8) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::SReinitR8) = (s.x, SReinitR8, true)
SciMLStructures.replace(::SciMLStructures.Tunable, ::SReinitR8, v) = SReinitR8(v)

@testset "Dual-free Tuple and NamedTuple holding Any/Union containers" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:r8_f1, Float64}, Float64, 1}
    for alg in (NewtonRaphson(), Broyden())
        for extra in (
                (Any[1.0],),
                (; y = Any[1.0]),
                (Dict{Symbol, Any}(:k => 1.0),),
                (Union{D, Float64}[1.0],),
                (; y = Union{D, Float64}[1.0]),
            )
            deriv = ForwardDiff.derivative(2.0) do x
                prob = NonlinearProblem{false}((u, p) -> u .- p.a, [1.0], (; a = x, b = extra))
                only(solve(prob, alg).u)
            end
            @test deriv ≈ 1.0 atol = 1.0e-10
        end

        d_id = ForwardDiff.derivative(2.0) do x
            p = Base.ImmutableDict{Symbol, Any}(:a, x)
            p = Base.ImmutableDict(p, :b => (Any[1.0],))
            prob = NonlinearProblem{false}((u, p) -> u .- p[:a], [1.0], p)
            only(solve(prob, alg).u)
        end
        @test d_id ≈ 1.0 atol = 1.0e-10
    end
end

@testset "GC ABA safety on deeply nested allocatedinline immutables" begin
    make_elem5(i, x) = (
        InlineTagR8(
            0.0,
            InlineTagR8(
                0.0,
                InlineTagR8(0.0, InlineTagR8(0.0, InlineTagR8(Float64(i), Any[i]))),
            ),
        ),
        x,
    )
    function solve_aba5(x)
        p = GcArrayR8(Any[make_elem5(i, x) for i in 1:20])
        prob = NonlinearProblem{false}(
            (u, p) -> u .- sum(e -> e[1].x.x.x.x.tag * e[2], p), [0.0], p,
        )
        return only(solve(prob, NewtonRaphson()).u)
    end
    @test solve_aba5(1.0) ≈ 210.0 atol = 1.0e-10
    @test ForwardDiff.derivative(solve_aba5, 1.0) ≈ 210.0 atol = 1.0e-10

    d = ForwardDiff.Dual{:r8_aba}(4.0, 1.0)
    arr5 = GcArrayR8(Any[make_elem5(i, d) for i in 1:200])
    stripped5 = NonlinearSolveBase.nodual_value(arr5)
    @test count(i -> stripped5[i][1].x.x.x.x.tag != Float64(i) || stripped5[i][2] !== 4.0, 1:200) == 0

    function nest_inline(i, n)
        obj = InlineTagR8(Float64(i), Any[i])
        for _ in 1:n
            obj = InlineTagR8(0.0, obj)
        end
        return obj
    end
    function get_tag(obj, n)
        for _ in 1:n
            obj = obj.x
        end
        return obj.tag
    end
    arr36 = GcArrayR8(Any[(nest_inline(i, 36), d) for i in 1:50])
    stripped36 = NonlinearSolveBase.nodual_value(arr36)
    @test count(i -> get_tag(stripped36[i][1], 36) != Float64(i) || stripped36[i][2] !== 4.0, 1:50) == 0

    missed = 0
    for _ in 1:50
        items = Any[make_elem5(i, 1.0)[1] for i in 1:50]
        push!(items, d)
        GC.gc(false)
        arr_d = GcArrayR8(items)
        NonlinearSolveBase.nodual_value(arr_d) === arr_d && (missed += 1)
    end
    @test missed == 0
end

@testset "Nested-AD reinit! with outer-loop and nested Dual u0" begin
    for alg in (NewtonRaphson(), Broyden())
        d_outer_u0 = ForwardDiff.derivative(2.0) do a
            ForwardDiff.derivative(3.0) do b
                prob = NonlinearProblem{false}((u, p) -> u .- p.a .* p.b, [1.0], (; a, b))
                cache = init(prob, alg)
                solve!(cache)
                reinit!(cache, [0.5 + zero(a)]; p = (; a = 3a, b = 2b))
                only(solve!(cache).u)
            end
        end
        @test d_outer_u0 ≈ 6.0 atol = 1.0e-10

        d_nested_u0 = ForwardDiff.derivative(2.0) do a
            ForwardDiff.derivative(3.0) do b
                prob = NonlinearProblem{false}((u, p) -> u .- p.a .* p.b, [1.0], (; a, b))
                cache = init(prob, alg)
                solve!(cache)
                reinit!(cache, [0.5 + zero(a + b)]; p = (; a = 3a, b = 2b))
                only(solve!(cache).u)
            end
        end
        @test d_nested_u0 ≈ 6.0 atol = 1.0e-10

    end

    for alg in (NewtonRaphson(), Broyden())
        d_sym_inner = ForwardDiff.derivative(2.0) do a
            ForwardDiff.derivative(3.0) do b
                prob = NonlinearProblem{false}((u, p) -> u .- p.b, [a], (; b))
                cache = init(prob, alg)
                solve!(cache)
                reinit!(cache, [0.5 + zero(b)])
                only(solve!(cache).u)
            end
        end
        @test d_sym_inner ≈ 0.0 atol = 1.0e-10

        d_sym_nested = ForwardDiff.derivative(2.0) do a
            ForwardDiff.derivative(3.0) do b
                prob = NonlinearProblem{false}((u, p) -> u .- p.b, [a], (; b))
                cache = init(prob, alg)
                solve!(cache)
                reinit!(cache, [0.5 + zero(a + b)])
                only(solve!(cache).u)
            end
        end
        @test d_sym_nested ≈ 0.0 atol = 1.0e-10

        d_sym_rk = ForwardDiff.derivative(2.0) do a
            ForwardDiff.derivative(3.0) do b
                prob = NonlinearProblem{false}((u, p) -> [u[1] - p.b, zero(u[1])], [1.0, a], (; b))
                cache = init(prob, alg)
                solve!(cache)
                reinit!(cache, [0.5 + zero(b), 2a + zero(b)])
                s = solve!(cache)
                s.u[1] * s.u[2]
            end
        end
        @test d_sym_rk ≈ 2.0 atol = 1.0e-10
    end
end

@testset "Core.SimpleVector carrying Duals alongside Dual parameters" begin
    d_sv = ForwardDiff.derivative(2.0) do x
        p = (; a = x, sv = Core.svec(x))
        prob = NonlinearProblem{false}((u, p) -> u .- (p.a + p.sv[1]), [1.0], p)
        only(solve(prob, NewtonRaphson()).u)
    end
    @test d_sv ≈ 2.0 atol = 1.0e-10

    d_sv_primal = ForwardDiff.derivative(2.0) do x
        p = (; a = x, sv = Core.svec(1, 2))
        prob = NonlinearProblem{false}((u, p) -> u .- (p.a + p.sv[1]), [1.0], p)
        only(solve(prob, Broyden()).u)
    end
    @test d_sv_primal ≈ 1.0 atol = 1.0e-10
end

@testset "_lift_to_dual_p on Dict{SciMLStructures}, SubArray, PermutedDimsArray, and Vector{SciMLStructures}" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:r8_f5, Float64}, Float64, 1}
    d = D(2.0, ForwardDiff.Partials((1.0,)))

    prob1 = NonlinearProblem{false}((u, p) -> u .- p[:s].x, [1.0], Dict(:s => SReinitR8([d])))
    cache1 = init(prob1, Broyden())
    solve!(cache1)
    reinit!(cache1; p = Dict(:s => SReinitR8([4.0])))
    sol1 = solve!(cache1)
    @test ForwardDiff.value(only(sol1.u)) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol1.u), 1) == 0.0

    prob1b = NonlinearProblem{false}(
        (u, p) -> u .- first(values(p)).x, [1.0], Dict(:s => SReinitR8([d])),
    )
    cache1b = init(prob1b, Broyden())
    solve!(cache1b)
    reinit!(cache1b; p = Dict(:other => SReinitR8([4.0])))
    sol1b = solve!(cache1b)
    @test ForwardDiff.value(only(sol1b.u)) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol1b.u), 1) == 0.0

    prob2 = NonlinearProblem{false}((u, p) -> u .- p.a[1], [1.0], (; a = view([d], 1:1)))
    cache2 = init(prob2, Broyden())
    solve!(cache2)
    reinit!(cache2; p = (; a = view([4.0], 1:1)))
    sol2 = solve!(cache2)
    @test ForwardDiff.value(only(sol2.u)) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol2.u), 1) == 0.0

    pm_d = PermutedDimsArray([d zero(d); zero(d) zero(d)], (2, 1))
    pm_p = PermutedDimsArray([4.0 0.0; 0.0 0.0], (2, 1))
    prob3 = NonlinearProblem{false}((u, p) -> u .- p.a[1, 1], [1.0], (; a = pm_d))
    cache3 = init(prob3, Broyden())
    solve!(cache3)
    reinit!(cache3; p = (; a = pm_p))
    sol3 = solve!(cache3)
    @test ForwardDiff.value(only(sol3.u)) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol3.u), 1) == 0.0

    prob4 = NonlinearProblem{false}((u, p) -> u .- p[1].x, [1.0], [SReinitR8([d])])
    cache4 = init(prob4, Broyden())
    solve!(cache4)
    reinit!(cache4; p = [SReinitR8([4.0])])
    sol4 = solve!(cache4)
    @test ForwardDiff.value(only(sol4.u)) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol4.u), 1) == 0.0
end


struct UnprimedInnerTag end
struct UnprimedOuterTag end

mutable struct ConstTunableCyclic{T}
    const tunable::T
    cyc::Vector{Any}
end
SciMLStructures.isscimlstructure(::ConstTunableCyclic) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::ConstTunableCyclic) =
    (p.tunable, v -> ConstTunableCyclic(v, p.cyc), true)
SciMLStructures.replace(::SciMLStructures.Tunable, p::ConstTunableCyclic, v) =
    ConstTunableCyclic(v, p.cyc)
SciMLStructures.canonicalize(::SciMLStructures.Discrete, p::ConstTunableCyclic) =
    (p.cyc, v -> ConstTunableCyclic(p.tunable, v), true)
SciMLStructures.replace(::SciMLStructures.Discrete, p::ConstTunableCyclic, v) =
    ConstTunableCyclic(p.tunable, v)

mutable struct ConstConstantsCyclic{T}
    cyc::Vector{Any}
    const vals::T
end
SciMLStructures.isscimlstructure(::ConstConstantsCyclic) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::ConstConstantsCyclic) =
    (p.cyc, v -> ConstConstantsCyclic(v, p.vals), true)
SciMLStructures.replace(::SciMLStructures.Tunable, p::ConstConstantsCyclic, v) =
    ConstConstantsCyclic(v, p.vals)
SciMLStructures.canonicalize(::SciMLStructures.Constants, p::ConstConstantsCyclic) =
    (p.vals, v -> ConstConstantsCyclic(p.cyc, v), true)
SciMLStructures.replace(::SciMLStructures.Constants, p::ConstConstantsCyclic, v) =
    ConstConstantsCyclic(p.cyc, v)

mutable struct MutNTCyclic{A, B}
    nt::A
    cyc::B
end
SciMLStructures.isscimlstructure(::MutNTCyclic) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::MutNTCyclic) =
    (p.nt, v -> MutNTCyclic(v, p.cyc), true)
SciMLStructures.replace(::SciMLStructures.Tunable, p::MutNTCyclic, v) = MutNTCyclic(v, p.cyc)
SciMLStructures.canonicalize(::SciMLStructures.Discrete, p::MutNTCyclic) =
    (p.cyc, v -> MutNTCyclic(p.nt, v), true)
SciMLStructures.replace(::SciMLStructures.Discrete, p::MutNTCyclic, v) = MutNTCyclic(p.nt, v)

struct FreshAllocCyclic
    v::Vector{Any}
end
SciMLStructures.isscimlstructure(::FreshAllocCyclic) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::FreshAllocCyclic) =
    (copy(p.v), FreshAllocCyclic, true)
SciMLStructures.replace(::SciMLStructures.Tunable, ::FreshAllocCyclic, v) = FreshAllocCyclic(v)

@testset "Unprimed nested ForwardDiff.Tag Duals preserve outer and mixed partials" begin
    D_in = ForwardDiff.Dual{ForwardDiff.Tag{UnprimedInnerTag, Float64}, Float64, 1}
    D_out = ForwardDiff.Dual{ForwardDiff.Tag{UnprimedOuterTag, D_in}, D_in, 1}
    d_in(v, t) = D_in(v, ForwardDiff.Partials((t,)))
    d_both(v, tin, tout) = D_out(d_in(v, tin), ForwardDiff.Partials((d_in(tout, 0.0),)))

    for alg in (NewtonRaphson(), Broyden())
        prob_nt = NonlinearProblem(
            (u, p) -> [u[1]^2 - p.a * p.b], [1.0],
            (; a = d_both(2.0, 0.0, 1.0), b = d_both(2.0, 1.0, 0.0)),
        )
        sol_nt = solve(prob_nt, alg)
        @test SciMLBase.successful_retcode(sol_nt)
        @test ForwardDiff.value(ForwardDiff.value(sol_nt.u[1])) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.value(sol_nt.u[1]), 1) ≈ 0.5 atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.partials(sol_nt.u[1], 1)) ≈ 0.5 atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.partials(sol_nt.u[1], 1), 1) ≈ 0.125 atol = 1.0e-10

        prob_vec = NonlinearProblem(
            (u, p) -> [u[1]^2 - p[1] * p[2]], [1.0],
            [d_both(2.0, 0.0, 1.0), d_both(2.0, 1.0, 0.0)],
        )
        sol_vec = solve(prob_vec, alg)
        @test SciMLBase.successful_retcode(sol_vec)
        @test ForwardDiff.value(ForwardDiff.value(sol_vec.u[1])) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.value(sol_vec.u[1]), 1) ≈ 0.5 atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.partials(sol_vec.u[1], 1)) ≈ 0.5 atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.partials(sol_vec.u[1], 1), 1) ≈ 0.125 atol = 1.0e-10
    end
end

@testset "Cyclic mutable SciMLStructures with const container fields" begin
    d = ForwardDiff.Dual{:const_cyc}(3.5, 1.0)
    p_tun = ConstTunableCyclic([d], Any[])
    push!(p_tun.cyc, p_tun)
    s_tun = NonlinearSolveBase.nodual_value(p_tun)
    @test s_tun.tunable == [3.5]
    @test s_tun.cyc[1] === s_tun

    sol_tun = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - p.tunable[1]], [1.0], p_tun), NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_tun.u[1]) ≈ 3.5 atol = 1.0e-10
    @test ForwardDiff.partials(sol_tun.u[1], 1) ≈ 1.0 atol = 1.0e-10

    p_cst = ConstConstantsCyclic(Any[], [d])
    push!(p_cst.cyc, p_cst)
    s_cst = NonlinearSolveBase.nodual_value(p_cst)
    @test s_cst.vals == [3.5]
    @test s_cst.cyc[1] === s_cst

    sol_cst = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - p.vals[1]], [1.0], p_cst), NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_cst.u[1]) ≈ 3.5 atol = 1.0e-10
    @test ForwardDiff.partials(sol_cst.u[1], 1) ≈ 1.0 atol = 1.0e-10
end

@testset "Large isbits tuple preserves Int vs Float64 sub-tuples" begin
    t_float = ntuple(_ -> 1.0, 128)
    t_int = ntuple(_ -> 1, 128)
    weights = [10.0, 20.0]

    stripped = NonlinearSolveBase.nodual_value((t_float, t_int, ForwardDiff.Dual{:lt}(3.0, 1.0)))
    @test eltype(stripped[2]) === Int

    deriv = ForwardDiff.derivative(3.0) do x
        p = (t_float, t_int, x)
        prob = NonlinearProblem{false}((u, p) -> [u[1] - weights[p[2][1]] * p[3]], [1.0], p)
        only(solve(prob, NewtonRaphson()).u)
    end
    @test deriv ≈ 10.0 atol = 1.0e-10
end

@testset "Mutable cyclic SciMLStructures with non-isbits NamedTuple portion" begin
    d = ForwardDiff.Dual{:mut_nt_cyc}(3.5, 1.0)
    p = MutNTCyclic((; a = [d]), Any[])
    push!(p.cyc, p)

    s = NonlinearSolveBase.nodual_value(p)
    @test s.nt == (; a = [3.5])
    @test s.cyc[1] === s
    @test !(s.cyc[1].nt.a[1] isa ForwardDiff.Dual)

    deriv = ForwardDiff.derivative(3.5) do x
        q = MutNTCyclic((; a = [x]), Any[])
        push!(q.cyc, q)
        only(solve(NonlinearProblem{false}((u, q) -> [u[1] - q.nt.a[1]], [1.0], q), Broyden()).u)
    end
    @test deriv ≈ 1.0 atol = 1.0e-10
end

@testset "Concrete immutable Tuple and NamedTuple DAG scaling" begin
    fd_ext = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    d = ForwardDiff.Dual{:dag_scale}(2.0, 1.0)

    function build_tup_dag(depth)
        x = Any[d]
        for _ in 1:depth
            x = (x, x)
        end
        return x
    end
    function leaf_tup(x)
        while x isa Tuple
            x = x[1]
        end
        return x[1]
    end
    p15 = build_tup_dag(15)
    NonlinearSolveBase.nodual_value(p15)
    t_tup = @elapsed s15 = NonlinearSolveBase.nodual_value(p15)
    @test leaf_tup(s15) === 2.0
    @test t_tup < 2.0

    p12 = build_tup_dag(12)
    slot = Ref{Any}(nothing)
    intern = Base.IdDict{Any, Int}()
    fd_ext._imm_key!(slot, p12, intern)
    function alloc_imm_key(s, x)
        return @allocated fd_ext._imm_key!(s, x, Base.IdDict{Any, Int}())
    end
    # `sizeof(p12) == 32_768`, so boxing across `@nospecialize` takes ~65-102 KiB (vs ~1.36 MiB without interning).
    alloc_imm_key(slot, p12)
    @test alloc_imm_key(slot, p12) < 150_000

    function build_nt_dag(depth)
        x = [d]
        for _ in 1:depth
            x = (; a = x, b = x)
        end
        return x
    end
    function leaf_nt(x)
        while x isa NamedTuple
            x = x.a
        end
        return x[1]
    end
    n12 = build_nt_dag(12)
    NonlinearSolveBase.nodual_value(n12)
    t_nt = @elapsed sn12 = NonlinearSolveBase.nodual_value(n12)
    @test leaf_nt(sn12) === 2.0
    @test t_nt < 2.0
end

@testset "Immutable cyclic SciMLStructures with fresh-allocating canonicalize" begin
    d = ForwardDiff.Dual{:fresh_cyc}(3.5, 1.0)
    v = Any[d]
    p = FreshAllocCyclic(v)
    push!(v, p)
    fd_ext = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    s = NonlinearSolveBase.nodual_value(p)
    @test s isa FreshAllocCyclic
    @test !fd_ext._is_stripped(p, s)

    deriv = ForwardDiff.derivative(3.5) do x
        vv = Any[x]
        q = FreshAllocCyclic(vv)
        push!(vv, q)
        only(
            solve(
                NonlinearProblem{false}((u, q) -> [u[1] - q.v[1]], [1.0], q), NewtonRaphson(),
            ).u
        )
    end
    @test deriv ≈ 1.0 atol = 1.0e-10
end

@testset "Heterogeneous and cyclic Dict lifting during reinit!" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:lift_het, Float64}, Float64, 1}
    d = D(3.0, ForwardDiff.Partials((1.0,)))

    tmpl_het = Dict{Symbol, Union{String, D}}(:a => d, :label => "hello")
    prob_het = NonlinearProblem{false}((u, p) -> [u[1] - p[:a]], [1.0], tmpl_het)
    cache_het = init(prob_het, Broyden())
    solve!(cache_het)
    reinit!(cache_het; p = Dict{Symbol, Union{String, Float64}}(:a => 4.0, :extra => "world"))
    sol_het = solve!(cache_het)
    @test ForwardDiff.value(sol_het.u[1]) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_het.u[1], 1) == 0.0

    tmpl_sym = Dict{Symbol, Union{String, D}}(:label => "hello", :a => d)
    prob_sym = NonlinearProblem{false}((u, p) -> [u[1] - (haskey(p, :b) ? p[:b] : p[:a])], [1.0], tmpl_sym)
    cache_sym = init(prob_sym, Broyden())
    solve!(cache_sym)
    reinit!(cache_sym; p = Dict{Symbol, Union{String, Float64}}(:label => "hi", :b => 5.0))
    sol_sym = solve!(cache_sym)
    @test ForwardDiff.value(sol_sym.u[1]) ≈ 5.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sym.u[1], 1) == 0.0

    # `SciMLBase.anyeltypedual(::AbstractDict)` has no cycle guard upstream, so test cyclic
    # Dict lifting directly through `_lift_to_dual_p` rather than `init`.
    fd_ext = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    cyc_d = Dict{Symbol, Union{Float64, D, AbstractDict}}(:a => d)
    cyc_d[:self] = cyc_d
    cyc_p = Dict{Symbol, Union{Float64, AbstractDict}}(:a => 4.0)
    cyc_p[:self] = cyc_p
    lifted_cyc = fd_ext._lift_to_dual_p(cyc_d, cyc_p)
    @test lifted_cyc isa typeof(cyc_d)
    @test ForwardDiff.value(lifted_cyc[:a]) === 4.0
    @test ForwardDiff.partials(lifted_cyc[:a], 1) === 0.0
    @test lifted_cyc[:self] === lifted_cyc
end

@testset "Flat Dual parameters fall back cleanly without legacy hijack" begin
    # Repro A: captured Dual with flat p = [x]
    for run in (
            p -> only(solve(p).u),
            p -> only(solve!(init(p)).u),
            p -> only(solve(p, FastShortcutNonlinearPolyalg()).u),
            p -> only(solve(p, NewtonRaphson()).u),
            p -> only(solve!(init(p, NewtonRaphson())).u),
            p -> only(solve(p, Broyden()).u),
            p -> only(solve(p, DFSane()).u),
            p -> only(solve(p, SimpleNewtonRaphson()).u),
        )
        d = ForwardDiff.derivative(2.0) do x
            f(u, p) = u .^ 2 .- p .- x
            prob = NonlinearProblem{false}(f, [1.0 + zero(x)], [x])
            return run(prob)
        end
        @test d ≈ 0.5 atol = 1.0e-10
    end

    # Repro B: complex state with analytic Jacobian and flat p = [x]
    f_c(u, p) = [u[1] - p[1]]
    jac_c(u, p) = reshape([one(u[1])], 1, 1)
    for run in (
            p -> real(only(solve(p).u)),
            p -> real(only(solve!(init(p)).u)),
            p -> real(only(solve(p, NewtonRaphson()).u)),
            p -> real(only(solve!(init(p, NewtonRaphson())).u)),
        )
        d = ForwardDiff.derivative(2.0) do x
            prob = NonlinearProblem(NonlinearFunction(f_c; jac = jac_c), [1.0 + 1.0im], [x])
            return run(prob)
        end
        @test d ≈ 1.0 atol = 1.0e-10
    end

    # Repro C: postcondition capturing Dual with flat p = [x]
    d_post = ForwardDiff.derivative(2.0) do x
        f(u, p) = u .- p
        post(u_new, u_old, p, cache) = u_new .+ x
        prob = NonlinearProblem{false}(f, [1.0], [x]; postcondition = post)
        return only(solve(prob).u)
    end
    @test d_post isa Float64
    @test d_post ≈ 2.0 atol = 1.0e-10
end

@testset "Postcondition sensitivities honor cache, Transformed bounds, and support" begin
    # Case 3a: cache === nothing (initial guess) vs cache !== nothing (iterate commit)
    f(u, p) = u .- p.a
    post_clamp(u_new, u_old, p, cache) =
        cache === nothing ? clamp.(u_new, 0.0, 1.0) : clamp.(u_new, 0.0, 10.0)
    for alg in (NewtonRaphson(), Broyden())
        for run in (
                prob -> only(solve(prob, alg; postcondition = post_clamp).u),
                prob -> only(solve!(init(prob, alg; postcondition = post_clamp)).u),
            )
            d = ForwardDiff.derivative(3.0) do x
                return run(NonlinearProblem{false}(f, [5.0], (; a = [x])))
            end
            @test d ≈ 1.0 atol = 1.0e-10
        end
    end

    # Verify documented cache accessors work on the postcondition sensitivity cache
    saw_cache = Ref(false)
    function post_access(u_new, u_old, p, cache)
        if cache !== nothing
            @test NonlinearSolveBase.get_u(cache) !== nothing
            @test NonlinearSolveBase.get_fu(cache) !== nothing
            @test NonlinearSolveBase.get_nsteps(cache) >= 0
            @test NonlinearSolveBase.get_abstol(cache) !== nothing
            @test NonlinearSolveBase.get_reltol(cache) !== nothing
            saw_cache[] = true
        end
        return u_new
    end
    d_acc = ForwardDiff.derivative(3.0) do x
        return only(
            solve(
                NonlinearProblem{false}(f, [1.0], (; a = [x])),
                NewtonRaphson(); postcondition = post_access,
            ).u
        )
    end
    @test saw_cache[]
    @test d_acc ≈ 1.0 atol = 1.0e-10

    # Case 3b: PostconditionSpace.Transformed with native-bounded BoundedTrustRegion()
    f_rd(u, p) = [u[1] - p.a, 0.0]
    jac_rd(u, p) = [1.0 0.0; 0.0 0.0]
    post_tr = NonlinearSolveBase.PostconditionSpecifier(
        (u_new, u_old, p, cache) -> [u_new[1], 2 * p.a];
        space = NonlinearSolveBase.PostconditionSpace.Transformed,
    )
    d_btr = ForwardDiff.derivative(3.0) do x
        prob = NonlinearProblem(
            NonlinearFunction(f_rd; jac = jac_rd), [1.0, 1.0], (; a = x);
            lb = [0.0, 0.0], ub = [10.0, 10.0],
        )
        return solve(prob, BoundedTrustRegion(); postcondition = post_tr).u[2]
    end
    @test d_btr ≈ 2.0 atol = 1.0e-10

    # Case 3c: Unsupported postcondition with Silent verbosity leaves sensitivity untouched
    post_shift(u_new, u_old, p, cache) = [u_new[1] + 5 * p.a]
    v_silent = NonlinearVerbosity(
        unsupported_postcondition = NonlinearSolveBase.SciMLLogging.Silent()
    )
    d_s = ForwardDiff.derivative(3.0) do x
        return only(
            solve(
                NonlinearProblem{false}((u, p) -> [u[1] - p.a], [1.0], (; a = x)),
                SimpleNewtonRaphson(); postcondition = post_shift, verbose = v_silent,
            ).u
        )
    end
    @test d_s ≈ 1.0 atol = 1.0e-10
end

@testset "reinit! lifts plain arrays into SubArray and PermutedDimsArray templates" begin
    d = ForwardDiff.Dual{:lift_view}(3.0, 1.0)
    for (a_tmpl, p_plain, f_view) in (
            (view([d], 1:1), (; a = [4.0]), (u, p) -> u .- p.a),
            (view([d, d], :), (; a = [4.0, 5.0]), (u, p) -> u .- p.a),
            (view([d d; d d], 1, :), (; a = [4.0, 5.0]), (u, p) -> u .- p.a),
            (PermutedDimsArray([d d], (2, 1)), (; a = reshape([4.0, 5.0], 2, 1)), (u, p) -> u .- vec(p.a)),
        )
        u0 = fill(1.0, length(a_tmpl))
        prob = NonlinearProblem{false}(f_view, u0, (; a = a_tmpl))
        cache = init(prob, Broyden())
        solve!(cache)
        reinit!(cache; p = p_plain)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test ForwardDiff.value.(sol.u) ≈ vec(p_plain.a) atol = 1.0e-10
        @test all(iszero, ForwardDiff.partials.(sol.u, 1))
        @test typeof(cache.p.a) === typeof(a_tmpl)

        reinit!(cache; p = cache.values_p)
        sol2 = solve!(cache)
        @test SciMLBase.successful_retcode(sol2)
        @test typeof(cache.p.a) === typeof(a_tmpl)
    end
end

@testset "BigFloat SVector Dual parameters preserve StaticArray type" begin
    deriv = ForwardDiff.derivative(big(2.0)) do x
        p = SVector{2}(x, 2x)
        function f_sv(u, p)
            p isa SVector || error("expected SVector, got $(typeof(p))")
            return u .- p
        end
        return solve(
            NonlinearProblem{false}(f_sv, SVector{2}(big(1.0), big(1.0)), p),
            SimpleNewtonRaphson(),
        ).u
    end
    @test deriv isa SVector{2, BigFloat}
    @test deriv ≈ SVector{2, BigFloat}(big(1.0), big(2.0)) atol = big(1.0e-30)
end

@testset "Dual u0 with untyped Symbol-tagged Dual container in p" begin
    D_u = ForwardDiff.Dual{ForwardDiff.Tag{:u0_untyped, Float64}, Float64, 1}
    d_sym = ForwardDiff.Dual{:sym_untyped}(2.0, 1.0)
    p = Any[d_sym]
    prob = NonlinearProblem{false}((u, p) -> [u[1] - p[1]], [D_u(1.0, ForwardDiff.Partials((1.0,)))], p)
    sol = solve(prob, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.value(ForwardDiff.value(sol.u[1])) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(sol.u[1], 1)) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol.u[1]), 1) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(sol.u[1], 1), 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Nested Dual u0 kernel partials preserve vanishing-primal inner derivatives" begin
    f_rd(u, p) = [u[1] - p, 0.0]
    f_rd_nt(u, p) = [u[1] - p.a, 0.0]
    jac_rd(u, p) = [1.0 0.0; 0.0 0.0]

    for (fn, wrap) in ((f_rd, identity), (f_rd_nt, x -> (; a = x)))
        for (alg, use_init) in (
                (NewtonRaphson(), false), (NewtonRaphson(), true), (Broyden(), false),
            )
            run_sol(prob) = use_init ? solve!(init(prob, alg)) : solve(prob, alg)
            g(x) = run_sol(
                NonlinearProblem(NonlinearFunction(fn; jac = jac_rd), [1.0, 0.5 * x^2], wrap(x))
            ).u[2]
            d2_single = ForwardDiff.derivative(a -> ForwardDiff.derivative(g, a), 0.0)
            @test d2_single ≈ 1.0 atol = 1.0e-10

            d2_mixed = ForwardDiff.derivative(0.0) do a
                ForwardDiff.derivative(1.0) do b
                    run_sol(
                        NonlinearProblem(NonlinearFunction(fn; jac = jac_rd), [b, a * b], wrap(b))
                    ).u[2]
                end
            end
            @test d2_mixed ≈ 1.0 atol = 1.0e-10
        end
    end
end

@testset "alias_u0 on native cache preserves initial u0 kernel partials" begin
    f_nlrd(u, p) = [u[1]^2 + u[2] - p.a, 0.0]
    jac_nlrd(u, p) = [2 * u[1] 1.0; 0.0 0.0]

    spec(v) = SciMLBase.NonlinearAliasSpecifier(alias_u0 = v)
    d_ref = ForwardDiff.derivative(0.0) do x
        u0 = [1.0 + 3.0 * x, 1.0 + 2.0 * x]
        prob = NonlinearProblem(NonlinearFunction(f_nlrd; jac = jac_nlrd), u0, (; a = 5.0 + x))
        return solve(prob, NewtonRaphson(); alias = spec(false)).u
    end
    for use_alias in (false, true)
        d_solve = ForwardDiff.derivative(0.0) do x
            u0 = [1.0 + 3.0 * x, 1.0 + 2.0 * x]
            prob = NonlinearProblem(NonlinearFunction(f_nlrd; jac = jac_nlrd), u0, (; a = 5.0 + x))
            sol = solve(prob, NewtonRaphson(); alias = spec(use_alias))
            use_alias && @test sol.u === u0
            return sol.u
        end
        d_init = ForwardDiff.derivative(0.0) do x
            u0 = [1.0 + 3.0 * x, 1.0 + 2.0 * x]
            prob = NonlinearProblem(NonlinearFunction(f_nlrd; jac = jac_nlrd), u0, (; a = 5.0 + x))
            sol = solve!(init(prob, NewtonRaphson(); alias = spec(use_alias)))
            use_alias && @test sol.u === u0
            return sol.u
        end
        @test d_solve ≈ d_ref atol = 1.0e-10
        @test d_init ≈ d_ref atol = 1.0e-10
    end
end

@testset "Postcondition cache accessors succeed when polyalgorithm hits MaxIters" begin
    function post_access(u_new, u_old, p, cache)
        if cache !== nothing
            @test NonlinearSolveBase.get_u(cache) !== nothing
            @test NonlinearSolveBase.get_fu(cache) !== nothing
            @test NonlinearSolveBase.get_nsteps(cache) >= 0
            @test NonlinearSolveBase.get_abstol(cache) !== nothing
            @test NonlinearSolveBase.get_reltol(cache) !== nothing
        end
        return clamp.(u_new, -10.0, 10.0)
    end
    prob = NonlinearProblem{false}(
        (u, p) -> u .^ 2 .+ p.a, [1.0], (; a = [ForwardDiff.Dual{:poly_post}(2.0, 1.0)])
    )
    sol_solve = solve(prob; maxiters = 2, postcondition = post_access)
    sol_init = solve!(init(prob; maxiters = 2, postcondition = post_access))
    @test sol_solve.retcode == SciMLBase.ReturnCode.MaxIters
    @test sol_init.retcode == SciMLBase.ReturnCode.MaxIters
    @test ForwardDiff.value.(sol_init.u) ≈ ForwardDiff.value.(sol_solve.u) atol = 1.0e-10
end

@testset "nonlinearsolve_forwarddiff_solve handles Interval errors and Dual-only bounds" begin
    struct UnstripIntervalParam{T}
        x::T
    end
    prob_iv = IntervalNonlinearProblem{false}(
        (t, p) -> t^2 - p.x, (0.0, 3.0), UnstripIntervalParam(ForwardDiff.Dual{:t}(2.0, 1.0))
    )
    @test_throws ArgumentError NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(prob_iv, Brent())

    prob_b = NonlinearProblem{false}(
        (u, p) -> u .- p, [1.0], [3.0]; lb = [0.0], ub = [ForwardDiff.Dual{:tb}(1.5, 1.0)]
    )
    sol, partials = NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(prob_b, BoundedTrustRegion())
    @test only(sol.u) ≈ 1.5 atol = 1.0e-10
    @test partials isa Vector{ForwardDiff.Partials{1, Float64}}
    @test partials[1][1] ≈ 1.0 atol = 1.0e-10
end

@testset "Native cache postcondition reading get_u and get_fu avoids tag mismatch" begin
    f_iip!(du, u, p) = (du[1] = u[1]^2 - p.a; nothing)
    function post_iip!(u_new, u_prev, p, cache)
        if cache !== nothing
            u_new .+= 0.0 .* NonlinearSolveBase.get_u(cache) .+
                0.0 .* NonlinearSolveBase.get_fu(cache)
        end
        return nothing
    end
    d_iip = ForwardDiff.derivative(4.0) do x
        prob = NonlinearProblem(f_iip!, [1.0], (; a = x))
        return solve!(init(prob, NewtonRaphson(); postcondition = post_iip!)).u[1]
    end
    @test d_iip isa Float64
    @test d_iip ≈ 0.25 atol = 1.0e-10

    f_oop(u, p) = [u[1]^2 - p.a]
    post_oop(u_in, u_old, p, cache) =
        cache === nothing ? u_in :
        u_in .+ 0.0 .* NonlinearSolveBase.get_u(cache) .+
        0.0 .* NonlinearSolveBase.get_fu(cache)
    d_oop_solve = ForwardDiff.derivative(4.0) do x
        return solve(NonlinearProblem{false}(f_oop, [1.0], (; a = x)), NewtonRaphson(); postcondition = post_oop).u[1]
    end
    d_oop_init = ForwardDiff.derivative(4.0) do x
        return solve!(init(NonlinearProblem{false}(f_oop, [1.0], (; a = x)), NewtonRaphson(); postcondition = post_oop)).u[1]
    end
    @test d_oop_solve isa Float64
    @test d_oop_init isa Float64
    @test d_oop_solve ≈ 0.25 atol = 1.0e-10
    @test d_oop_init ≈ 0.25 atol = 1.0e-10
end

using SparseArrays: sparse
using LinearSolve: KrylovJL_GMRES, KLUFactorization, UMFPACKFactorization

@testset "init+solve! disables native Dual stepping for custom linsolve and jac_prototype" begin

    f!(du, u, p) = (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - 2 * p.a; nothing)
    jac!(J, u, p) = (J[1, 1] = 2 * u[1]; J[2, 2] = 2 * u[2]; nothing)

    for alg in (
            NewtonRaphson(; linsolve = KrylovJL_GMRES()),
            TrustRegion(; linsolve = KrylovJL_GMRES()),
        )
        d = ForwardDiff.derivative(4.0) do x
            return solve!(init(NonlinearProblem(f!, [1.0, 1.0], (; a = x)), alg)).u[1]
        end
        @test d ≈ 0.25 atol = 1.0e-8
    end

    jproto = sparse([1.0 0.0; 0.0 1.0])
    for alg in (
            NewtonRaphson(; linsolve = KLUFactorization()),
            NewtonRaphson(; linsolve = UMFPACKFactorization()),
        )
        d = ForwardDiff.derivative(4.0) do x
            prob = NonlinearProblem(
                NonlinearFunction(f!; jac = jac!, jac_prototype = copy(jproto)),
                [1.0, 1.0], (; a = x),
            )
            return solve!(init(prob, alg)).u[1]
        end
        @test d ≈ 0.25 atol = 1.0e-10
    end

    d_dense = ForwardDiff.derivative(4.0) do x
        prob = NonlinearProblem(
            NonlinearFunction(f!; jac = jac!, jac_prototype = zeros(Float64, 2, 2)),
            [1.0, 1.0], (; a = x),
        )
        return solve!(init(prob, NewtonRaphson())).u[1]
    end
    @test d_dense ≈ 0.25 atol = 1.0e-10
end

@testset "Nested Symbol-tag postcondition reading get_u and get_fu avoids DualMismatchError" begin
    D_in = ForwardDiff.Dual{:inner_sym, Float64, 1}
    D_out = ForwardDiff.Dual{:outer_sym, D_in, 1}
    b = D_out(
        D_in(2.0, ForwardDiff.Partials((0.0,))),
        ForwardDiff.Partials((D_in(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    post_oop(u_new, u_old, p, cache) =
        cache === nothing ? u_new :
        u_new .+ 0.0 .* NonlinearSolveBase.get_u(cache) .+
        0.0 .* NonlinearSolveBase.get_fu(cache)
    function post_iip!(u_new, u_prev, p, cache)
        if cache !== nothing
            u_new .+= 0.0 .* NonlinearSolveBase.get_u(cache) .+
                0.0 .* NonlinearSolveBase.get_fu(cache)
        end
        return nothing
    end
    f_oop(u, p) = [u[1]^2 - p.b]
    f_iip!(du, u, p) = (du[1] = u[1]^2 - p.b; nothing)
    prob_oop = NonlinearProblem{false}(f_oop, [1.0], (; b))
    prob_iip = NonlinearProblem(f_iip!, [1.0], (; b))

    for (prob, post) in ((prob_oop, post_oop), (prob_iip, post_iip!))
        for run in (
                p -> solve(p, NewtonRaphson(); postcondition = post),
                p -> solve!(init(p, NewtonRaphson(); postcondition = post)),
            )
            sol = run(prob)
            @test SciMLBase.successful_retcode(sol)
            u1 = sol.u[1]
            @test ForwardDiff.value(ForwardDiff.value(u1)) ≈ sqrt(2.0) atol = 1.0e-10
            @test ForwardDiff.partials(ForwardDiff.value(u1), 1) ≈ 0.0 atol = 1.0e-10
            @test ForwardDiff.value(ForwardDiff.partials(u1, 1)) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
            @test ForwardDiff.partials(ForwardDiff.partials(u1, 1), 1) ≈ 0.0 atol = 1.0e-10
        end
    end
end

@testset "reinit! with Dual u0 on primal-u0-initialized cache" begin
    f_rd!(du, u, p) = (du[1] = u[1]^2 - p.a[1]; du[2] = zero(du[1]); nothing)
    T = typeof(ForwardDiff.Tag(identity, Float64))
    D = ForwardDiff.Dual{T, Float64, 1}
    d(x, v) = D(x, ForwardDiff.Partials((v,)))

    prob_init = NonlinearProblem(f_rd!, [1.5, 2.0], (; a = [d(4.0, 1.0)]))
    new_u0 = [d(1.5, 0.0), d(3.0, 7.0)]
    new_p = (; a = [d(9.0, 1.0)])
    primal_u0 = [1.5, 3.0]

    for alg in (NewtonRaphson(), Broyden(), Klement(), DFSane(), nothing)
        cache = init(prob_init, alg)
        solve!(cache)
        reinit!(cache, new_u0; p = new_p)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        u1_val = ForwardDiff.value(sol.u[1])
        @test abs(u1_val) ≈ 3.0 atol = 1.0e-10
        @test ForwardDiff.partials(sol.u[1], 1) ≈ 1 / (2 * u1_val) atol = 1.0e-10
        @test ForwardDiff.value(sol.u[2]) ≈ 3.0 atol = 1.0e-10
        @test ForwardDiff.partials(sol.u[2], 1) ≈ 7.0 atol = 1.0e-10

        reinit!(cache, primal_u0; p = new_p)
        sol_primal = solve!(cache)
        @test SciMLBase.successful_retcode(sol_primal)
        @test ForwardDiff.partials(sol_primal.u[2], 1) ≈ 0.0 atol = 1.0e-10
    end

    prob_sc = NonlinearProblem{false}((u, p) -> zero(u) + zero(p.a), 1.0, (; a = d(4.0, 1.0)))
    c_sc = init(prob_sc, NewtonRaphson())
    solve!(c_sc)
    reinit!(c_sc, d(2.0, 5.0); p = (; a = d(9.0, 1.0)))
    sol_sc = solve!(c_sc)
    @test SciMLBase.successful_retcode(sol_sc)
    @test ForwardDiff.value(sol_sc.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sc.u, 1) ≈ 5.0 atol = 1.0e-10
end

@testset "Complex{Dual} parameters" begin
    f_nt(u, p) = [u[1]^2 + u[2]^2 - real(p.c), u[1] - u[2] - imag(p.c)]
    f_nt!(du, u, p) = (du[1] = u[1]^2 + u[2]^2 - real(p.c); du[2] = u[1] - u[2] - imag(p.c); nothing)
    f_bare(u, p) = [u[1]^2 + u[2]^2 - real(p), u[1] - u[2] - imag(p)]
    f_ntv(u, p) = [u[1]^2 + u[2]^2 - real(p.c[1]), u[1] - u[2] - imag(p.c[1])]
    f_dict(u, p) = [u[1]^2 + u[2]^2 - real(p[:c]), u[1] - u[2] - imag(p[:c])]
    expected = [1 / 6, 1 / 6]

    for alg in (NewtonRaphson(), Broyden(), SimpleNewtonRaphson())
        g_nt = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_nt, [2.0, 1.0], (; c = Complex(x, one(x)))), alg).u
        end
        g_bare = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_bare, [2.0, 1.0], Complex(x, one(x))), alg).u
        end
        g_ntv = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_ntv, [2.0, 1.0], (; c = [Complex(x, one(x))])), alg).u
        end
        g_iip = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{true}(f_nt!, [2.0, 1.0], (; c = Complex(x, one(x)))), alg).u
        end
        g_svec = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_nt, SA[2.0, 1.0], (; c = Complex(x, one(x)))), alg).u
        end
        g_dict = ForwardDiff.derivative(5.0) do x
            solve(NonlinearProblem{false}(f_dict, [2.0, 1.0], Dict(:c => Complex(x, one(x)))), alg).u
        end
        @test g_nt ≈ expected atol = 1.0e-10
        @test g_bare ≈ expected atol = 1.0e-10
        @test g_ntv ≈ expected atol = 1.0e-10
        @test g_iip ≈ expected atol = 1.0e-10
        @test g_svec ≈ expected atol = 1.0e-10
        @test g_dict ≈ expected atol = 1.0e-10
    end

    # Dict cache reinit! with primal ComplexF64 parameter lifts cleanly
    T = typeof(ForwardDiff.Tag(identity, Float64))
    D = ForwardDiff.Dual{T, Float64, 1}
    d_x = D(5.0, ForwardDiff.Partials((1.0,)))
    c_dict = init(NonlinearProblem{false}(f_dict, [2.0, 1.0], Dict(:c => Complex(d_x, one(d_x)))), NewtonRaphson())
    sol1 = solve!(c_dict)
    @test ForwardDiff.partials.(sol1.u, 1) ≈ expected atol = 1.0e-10
    reinit!(c_dict; p = Dict(:c => Complex(5.0, 1.0)))
    sol2 = solve!(c_dict)
    @test ForwardDiff.partials.(sol2.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10

    # Nested AD through Complex{Dual}
    g_nested = ForwardDiff.derivative(5.0) do x
        ForwardDiff.derivative(1.0) do y
            solve(
                NonlinearProblem{false}(f_nt, [2.0, 1.0], (; c = Complex(x, y))),
                NewtonRaphson(),
            ).u[1]
        end
    end
    # u1 = (y + sqrt(2x - y^2))/2 => du1/dy = 1/2 - y / (2*sqrt(2x-y^2))
    # d/dx(du1/dy) = y / (2 * (2x - y^2)^(3/2))
    expected_nested = 1.0 / (2 * (2 * 5.0 - 1.0^2)^(3 / 2))
    @test g_nested ≈ expected_nested atol = 1.0e-10
end

@testset "SimpleNonlinearSolve NonlinearProblem conditioning with Dual p" begin
    H!(u_out, u, p, cache) = (u_out .= u .+ 0.0 .* p; u_out)
    f!(du, u, p) = (du .= u .^ 2 .- p; nothing)
    verb = NonlinearVerbosity(unsupported_postcondition = NonlinearSolveBase.SciMLLogging.Silent())

    d_imm = ForwardDiff.derivative(4.0) do a
        prob = SciMLBase.ImmutableNonlinearProblem{true}(f!, [1.0], [a])
        only(solve(prob, SimpleNewtonRaphson(); postcondition = H!, verbose = verb).u)
    end
    d_nl = ForwardDiff.derivative(4.0) do a
        prob = NonlinearProblem{true}(f!, [1.0], [a])
        only(solve(prob, SimpleNewtonRaphson(); postcondition = H!, verbose = verb).u)
    end
    @test d_imm ≈ 0.25 atol = 1.0e-10
    @test d_nl ≈ 0.25 atol = 1.0e-10
end

import SymbolicIndexingInterface
@testset "Symbolic Dict parameter override with Dual values" begin
    sc = SymbolicIndexingInterface.SymbolCache([:u], [:a, :b])
    fn = NonlinearFunction((u, p) -> [u[1]^2 - p[1] - p[2]]; sys = sc)
    prob = NonlinearProblem(fn, [1.0], [1.0, 2.0])
    expected = 1 / (2 * sqrt(5.0))

    for run in (
            p -> only(solve(prob, NewtonRaphson(); p).u),
            p -> only(solve!(init(prob, NewtonRaphson(); p)).u),
            p -> only(solve(prob, SimpleNewtonRaphson(); p).u),
            p -> only(solve(prob, Broyden(); p).u),
        )
        g = ForwardDiff.derivative(a -> run(Dict(:a => a)), 3.0)
        @test g ≈ expected atol = 1.0e-10
    end

    g_u0 = ForwardDiff.derivative(3.0) do a
        only(solve(prob, NewtonRaphson(); u0 = [2.0], p = Dict(:a => a)).u)
    end
    @test g_u0 ≈ expected atol = 1.0e-10

    # Non-symbolic Dict prob.p continues to replace by key
    prob_d = NonlinearProblem((u, p) -> [u[1]^2 - p[:a]], [1.0], Dict(:a => 2.0))
    g_d = ForwardDiff.derivative(4.0) do a
        only(solve(prob_d, NewtonRaphson(); p = Dict(:a => a)).u)
    end
    @test g_d ≈ 0.25 atol = 1.0e-10
end

@testset "Zero-partial Dual parameters and states" begin
    d0 = ForwardDiff.Dual{:z}(2.0)
    expected = sqrt(2.0)

    sol_sc_p = solve(NonlinearProblem((u, p) -> [u[1]^2 - p], [1.0], d0), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_sc_p)
    @test sol_sc_p.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_sc_p.u[1]) ≈ expected atol = 1.0e-10

    sol_vec_p = solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], [d0]), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_vec_p)
    @test sol_vec_p.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_vec_p.u[1]) ≈ expected atol = 1.0e-10

    sol_nt_p = solve(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = d0)), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_nt_p)
    @test sol_nt_p.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_nt_p.u[1]) ≈ expected atol = 1.0e-10

    c_z = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (; a = d0)), NewtonRaphson())
    sol_init_z = solve!(c_z)
    @test SciMLBase.successful_retcode(sol_init_z)
    @test sol_init_z.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_init_z.u[1]) ≈ expected atol = 1.0e-10

    sol_simple = solve(NonlinearProblem((u, p) -> u^2 - p, 1.0, d0), SimpleNewtonRaphson())
    @test SciMLBase.successful_retcode(sol_simple)
    @test sol_simple.u isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_simple.u) ≈ expected atol = 1.0e-10

    sol_u0_only = solve(NonlinearProblem((u, p) -> [u[1]^2 - p], [d0], 2.0), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_u0_only)
    @test sol_u0_only.u[1] isa ForwardDiff.Dual{:z, Float64, 0}
    @test ForwardDiff.value(sol_u0_only.u[1]) ≈ expected atol = 1.0e-10

    g_empty = ForwardDiff.gradient(Float64[]) do θ
        only(solve(NonlinearProblem((u, p) -> [u[1]^2 - 2.0], [1.0], θ), NewtonRaphson()).u)
    end
    @test g_empty == Float64[]
end

@testset "Symbolic u0 overrides and primal partial symbolic p overrides with Duals" begin
    sc = SymbolicIndexingInterface.SymbolCache([:x], [:a, :b])
    fn = NonlinearFunction{true}((du, u, p) -> (du[1] = u[1]^2 - p[1] - p[2]; nothing); sys = sc)
    prob = NonlinearProblem(fn, [1.0], [1.0, 1.0])
    expected_1a = 1 / (2 * sqrt(3.0))
    expected_1b = 1 / (2 * sqrt(5.0))

    # Symbolic u0 override with Dual p (solve & init)
    @test ForwardDiff.derivative(
        a -> only(solve(prob, NewtonRaphson(); u0 = [:x => 1.5], p = [a, 1.0]).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10
    @test ForwardDiff.derivative(
        a -> only(solve(prob, Broyden(); u0 = Dict(:x => 1.5), p = Dict(:a => a)).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10
    @test ForwardDiff.derivative(
        a -> only(solve!(init(prob, Broyden(); u0 = [:x => 1.5], p = [a, 1.0])).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10

    # NLLS with symbolic u0 override and Dual p
    prob_nlls = NonlinearLeastSquaresProblem(fn, [1.0], [1.0, 1.0])
    @test ForwardDiff.derivative(
        a -> only(solve(prob_nlls, GaussNewton(); u0 = [:x => 1.5], p = [a, 1.0]).u), 2.0
    ) ≈ expected_1a atol = 1.0e-10

    # Symbolic u0 override with active Dual lower bound
    g_lb = ForwardDiff.derivative(2.0) do a
        prob_lb = NonlinearProblem(
            NonlinearFunction{false}((u, p) -> [u[1] - 1.0]; sys = sc),
            [1.0], [1.0, 1.0]; lb = [a],
        )
        only(solve(prob_lb, TrustRegion(); u0 = [:x => 2.5]).u)
    end
    @test g_lb ≈ 1.0 atol = 1.0e-10

    # Primal partial symbolic p override on Dual prob.p
    for (alg, p_ov) in (
            (NewtonRaphson(), Dict(:b => 3.0)),
            (Broyden(), Dict(:b => 3.0)),
            (Broyden(), [:b => 3.0]),
            (SimpleBroyden(), Dict(:b => 3.0)),
            (SimpleKlement(), Dict(:b => 3.0)),
            (SimpleDFSane(), Dict(:b => 3.0)),
        )
        g_s = ForwardDiff.derivative(2.0) do a
            prob_d = NonlinearProblem(fn, [1.0], [a, 1.0])
            only(solve(prob_d, alg; p = p_ov).u)
        end
        @test (alg isa SimpleDFSane ? abs(g_s) : g_s) ≈ expected_1b atol = 1.0e-10
    end
    g_i = ForwardDiff.derivative(2.0) do a
        prob_d = NonlinearProblem(fn, [1.0], [a, 1.0])
        only(solve!(init(prob_d, Broyden(); p = Dict(:b => 3.0))).u)
    end
    @test g_i ≈ expected_1b atol = 1.0e-10

    # Primal symbolic override replacing the only Dual parameter drops Dual cleanly
    g_replaced = ForwardDiff.derivative(2.0) do a
        prob_d = NonlinearProblem(fn, [1.0], [a, 1.0])
        only(solve(prob_d, NewtonRaphson(); p = Dict(:a => 3.0)).u)
    end
    @test g_replaced ≈ 0.0 atol = 1.0e-10
end

@testset "Nested Dual failing OverrideInitData preserves InitialFailure" begin
    Tag1 = typeof(ForwardDiff.Tag(:nested_init_1, Float64))
    Tag2 = typeof(ForwardDiff.Tag(:nested_init_2, Float64))
    d1 = ForwardDiff.Dual{Tag1}(2.0, 1.0)
    d2 = ForwardDiff.Dual{Tag2}(d1, ForwardDiff.Dual{Tag1}(1.0, 0.0))
    expected_u = ForwardDiff.Dual{Tag2}(
        ForwardDiff.Dual{Tag1}(1.0, 0.0), ForwardDiff.Dual{Tag1}(0.0, 0.0)
    )

    initprob = NonlinearProblem{false}((v, p) -> [v[1]^2 + 1.0], [1.0], (; a = d2))
    data = SciMLBase.OverrideInitData(
        initprob, (iprob, vp) -> remake(iprob; p = (; a = vp.p.a)), nothing,
        (vp, isol) -> (; a = vp.p.a),
    )

    fn_oop = NonlinearFunction{false}((u, p) -> [u[1]^2 - p.a]; initialization_data = data)
    prob_oop = NonlinearProblem(fn_oop, [1.0], (; a = d2))
    for alg in (NewtonRaphson(), Broyden(), DFSane(), nothing)
        sol_solve = solve(prob_oop, alg)
        @test sol_solve.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_solve.u == [expected_u]
        sol_init = solve!(init(prob_oop, alg))
        @test sol_init.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_init.u == [expected_u]
    end
    # SimpleNonlinearSolve defaults initializealg to NoInit(), so pass DefaultInit explicitly.
    sol_snr = solve(
        prob_oop, SimpleNewtonRaphson();
        initializealg = NonlinearSolveBase.NonlinearSolveDefaultInit(),
    )
    @test sol_snr.retcode == SciMLBase.ReturnCode.InitialFailure
    @test sol_snr.u == [expected_u]

    fn_iip = NonlinearFunction{true}(
        (du, u, p) -> (du[1] = u[1]^2 - p.a; nothing); initialization_data = data
    )
    prob_iip = NonlinearProblem(fn_iip, [1.0], (; a = d2))
    for alg in (NewtonRaphson(), Broyden())
        sol_solve = solve(prob_iip, alg)
        @test sol_solve.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_solve.u == [expected_u]
        sol_init = solve!(init(prob_iip, alg))
        @test sol_init.retcode == SciMLBase.ReturnCode.InitialFailure
        @test sol_init.u == [expected_u]
    end
end

@testset "SteadyStateProblem explicit algorithms with Dual parameters" begin
    function rosen_ss!(du, u, p, t)
        a = p isa NamedTuple ? p.a : p[1]
        du[1] = a * (1 - u[1])
        du[2] = 10 * (u[2] - u[1]^2)
        return du
    end
    for pfn in (a -> [a], a -> (; a))
        for alg in (Broyden(), DFSane(), NewtonRaphson(), nothing)
            g = ForwardDiff.derivative(1.0) do a
                solve(SteadyStateProblem(rosen_ss!, [-1.2, 1.0], pfn(a)), alg; maxiters = 2000).u
            end
            @test g ≈ [0.0, 0.0] atol = 1.0e-10
        end
    end

    g_init = ForwardDiff.derivative(1.0) do a
        solve!(init(SteadyStateProblem(rosen_ss!, [-1.2, 1.0], (; a)), Broyden(); maxiters = 2000)).u
    end
    @test g_init ≈ [0.0, 0.0] atol = 1.0e-10

    f_ss!(du, u, p, t) = (du .= u .^ 3 .+ u .- p; nothing)
    u_star = only(solve(SteadyStateProblem(f_ss!, [1.0], [3.0]), NewtonRaphson()).u)
    expected_krylov = 1 / (3 * u_star^2 + 1)
    g_krylov = ForwardDiff.derivative(3.0) do a
        only(
            solve(
                SteadyStateProblem(f_ss!, [1.0], [a]),
                NewtonRaphson(; linsolve = KrylovJL_GMRES()),
            ).u,
        )
    end
    @test g_krylov ≈ expected_krylov atol = 1.0e-10

    sol_sym = solve(
        SteadyStateProblem(rosen_ss!, [-1.2, 1.0], [ForwardDiff.Dual{:testtag}(1.0, 1.0)]),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(sol_sym)
    @test ForwardDiff.partials.(sol_sym.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10
end

@testset "init with primal resid_prototype and structured Dual p" begin
    f!(du, u, p) = (du .= u .^ 3 .+ u .- p.a; nothing)
    u_star = only(solve(NonlinearProblem(f!, [1.0], (; a = 3.0)), NewtonRaphson()).u)
    expected = 1 / (3 * u_star^2 + 1)

    for alg in (NewtonRaphson(), TrustRegion(), DFSane(), Broyden())
        g = ForwardDiff.derivative(3.0) do a
            fn = NonlinearFunction{true}(f!; resid_prototype = zeros(Float64, 1))
            only(solve!(init(NonlinearProblem(fn, [1.0], (; a)), alg)).u)
        end
        @test g ≈ expected atol = 1.0e-10
    end
end

struct _CustomNonstandardTag end
@testset "Non-Symbol custom ForwardDiff tags in u0 and nested p" begin
    expected_d1 = 1 / (2 * sqrt(2.0))
    expected_d2 = -1 / (4 * 2.0^(3 / 2))

    # u0 carrying Val{:x} tag while differentiating p
    r = ForwardDiff.derivative(2.0) do x
        d_u0 = ForwardDiff.Dual{Val{:x}}(1.5, 1.0)
        solve(NonlinearProblem{false}((u, p) -> [u[1]^2 - p], [d_u0], x), NewtonRaphson()).u[1]
    end
    @test ForwardDiff.value(r) ≈ expected_d1 atol = 1.0e-10
    @test ForwardDiff.partials(r, 1) ≈ 0.0 atol = 1.0e-10

    # Nested Dual{ForwardDiff.Tag}(Dual{T_custom}) for Val{:x}, custom struct, and Nothing
    T_outer = typeof(ForwardDiff.Tag(identity, Float64))
    for T_inner in (Val{:x}, _CustomNonstandardTag, Nothing)
        d_inner = ForwardDiff.Dual{T_inner}(2.0, 1.0)
        d_outer = ForwardDiff.Dual{T_outer}(d_inner, ForwardDiff.Dual{T_inner}(1.0, 0.0))
        sol = solve(
            NonlinearProblem{false}((u, p) -> [u[1]^2 - p], [1.0], d_outer), NewtonRaphson()
        )
        @test SciMLBase.successful_retcode(sol)
        u1 = sol.u[1]
        @test ForwardDiff.value(ForwardDiff.value(u1)) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.value(u1), 1) ≈ expected_d1 atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.partials(u1, 1)) ≈ expected_d1 atol = 1.0e-10
        @test ForwardDiff.partials(ForwardDiff.partials(u1, 1), 1) ≈ expected_d2 atol = 1.0e-10
    end
end


mutable struct _CyclicSciMLParam{T}
    vals::Vector{T}
    self::Any
end
SciMLStructures.isscimlstructure(::_CyclicSciMLParam) = true
SciMLStructures.ismutablescimlstructure(::_CyclicSciMLParam) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_CyclicSciMLParam) =
    (p.vals, x -> _CyclicSciMLParam(x, p.self), false)
SciMLStructures.replace(::SciMLStructures.Tunable, p::_CyclicSciMLParam, x) =
    _CyclicSciMLParam(x, p.self)
SciMLStructures.canonicalize(::SciMLStructures.Constants, p::_CyclicSciMLParam) =
    (p.self, x -> _CyclicSciMLParam(p.vals, x), false)
SciMLStructures.replace(::SciMLStructures.Constants, p::_CyclicSciMLParam, x) =
    _CyclicSciMLParam(p.vals, x)

@testset "Dual resid_prototype and jac_prototype stripping" begin
    expected_d1 = 1 / (2 * sqrt(2.0))
    expected_d2 = -1 / (4 * 2.0^(3 / 2))

    # NonlinearProblem with Dual resid_prototype
    d_rp = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            resid_prototype = zeros(typeof(a), 1),
        )
        solve(NonlinearProblem(fn, [one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_rp ≈ expected_d1 atol = 1.0e-10

    # init + solve! with Broyden and Dual resid_prototype
    d_broyden = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            resid_prototype = zeros(typeof(a), 1),
        )
        c = init(NonlinearProblem(fn, [one(a)], (a = a,)), Broyden())
        solve!(c).u[1]
    end
    @test d_broyden ≈ expected_d1 atol = 1.0e-10

    # NonlinearProblem with dense Dual jac_prototype
    d_jp_dense = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            jac_prototype = zeros(typeof(a), 1, 1),
        )
        solve(NonlinearProblem(fn, [one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_jp_dense ≈ expected_d1 atol = 1.0e-10

    # NonlinearProblem with sparse Dual jac_prototype
    d_jp_sparse = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - p.a);
            jac_prototype = sparse(Matrix{typeof(a)}(I, 2, 2)),
        )
        solve(NonlinearProblem(fn, [one(a), one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_jp_sparse ≈ expected_d1 atol = 1.0e-10

    # NonlinearLeastSquaresProblem with Dual resid_prototype
    d_nlls = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[1] - sqrt(p.a));
            resid_prototype = zeros(typeof(a), 2),
        )
        solve(NonlinearLeastSquaresProblem(fn, [one(a)], (a = a,)), GaussNewton()).u[1]
    end
    @test d_nlls ≈ expected_d1 atol = 1.0e-10

    # NonlinearProblem with explicit Dual sparsity matrix
    d_sp = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - p.a);
            sparsity = sparse(Matrix{typeof(a)}(I, 2, 2)),
        )
        solve(NonlinearProblem(fn, [one(a), one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_sp ≈ expected_d1 atol = 1.0e-10

    # ImmutableNonlinearProblem with Dual resid_prototype
    d_imm = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction(
            (du, u, p) -> (du[1] = u[1]^2 - p.a);
            resid_prototype = zeros(typeof(a), 1),
        )
        solve(SciMLBase.ImmutableNonlinearProblem(fn, [one(a)], (a = a,)), NewtonRaphson()).u[1]
    end
    @test d_imm ≈ expected_d1 atol = 1.0e-10

    # Nested ForwardDiff.derivative with Dual resid_prototype
    d2_rp = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(a) do b
            fn = NonlinearFunction(
                (du, u, p) -> (du[1] = u[1]^2 - p.b);
                resid_prototype = zeros(typeof(b), 1),
            )
            solve(NonlinearProblem(fn, [one(b)], (b = b,)), NewtonRaphson()).u[1]
        end
    end
    @test d2_rp ≈ expected_d2 atol = 1.0e-10
end

@testset "Nullspace u0-only partials with postcondition and non-standard inner tags" begin
    for T_inner in (:inner, Val{:inner})
        inner = ForwardDiff.Dual{T_inner}(2.0, 1.0)
        res = ForwardDiff.derivative(1.0) do x
            T_out = typeof(x).parameters[1]
            u_nested = ForwardDiff.Dual{T_out}(inner, ForwardDiff.partials(x))
            initprob = NonlinearProblem((u, p) -> u .- 1.0, [1.0], 0.0)
            data = SciMLBase.OverrideInitData(
                initprob, nothing,
                isol -> [u_nested],
                (prob, isol) -> (a = inner,),
            )
            fn = NonlinearFunction((u, p) -> [0.0 * u[1]]; initialization_data = data)
            prob = NonlinearProblem(fn, [1.0], (a = x,))
            post(u, u_prev, p, cache) = [u[1] * p.a]
            solve(prob, NewtonRaphson(); postcondition = post).u[1]
        end
        @test res isa ForwardDiff.Dual{T_inner, Float64, 1}
        @test ForwardDiff.value(res) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(res, 1) ≈ 1.0 atol = 1.0e-10

        # Outer-tag-only u0 with non-standard inner tag carried in values_p
        res_vp = ForwardDiff.derivative(1.0) do x
            initprob = NonlinearProblem((u, p) -> u .- 1.0, [1.0], 0.0)
            data = SciMLBase.OverrideInitData(
                initprob, nothing,
                isol -> [x],
                (prob, isol) -> (a = inner,),
            )
            fn = NonlinearFunction((u, p) -> [0.0 * u[1]]; initialization_data = data)
            prob = NonlinearProblem(fn, [1.0], (a = x,))
            post(u, u_prev, p, cache) = [u[1] * p.a]
            solve(prob, NewtonRaphson(); postcondition = post).u[1]
        end
        @test res_vp isa ForwardDiff.Dual{T_inner, Float64, 1}
        @test ForwardDiff.value(res_vp) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(res_vp, 1) ≈ 1.0 atol = 1.0e-10
    end
end

@testset "Cyclic mutable parametric SciMLStructures reinit" begin
    d = ForwardDiff.Dual{:t}(2.0, 1.0)
    p_dual = _CyclicSciMLParam([d], nothing)
    p_dual.self = p_dual
    p_primal = _CyclicSciMLParam([3.0], nothing)
    p_primal.self = p_primal

    prob = NonlinearProblem((u, p) -> [u[1]^2 - p.vals[1]], [1.0], p_dual)
    c = init(prob, Broyden())
    sol1 = solve!(c)
    @test SciMLBase.successful_retcode(sol1)
    SciMLBase.reinit!(c, [1.0]; p = p_primal)
    sol2 = solve!(c)
    @test SciMLBase.successful_retcode(sol2)
    @test sol2.u[1] isa ForwardDiff.Dual{:t, Float64, 1}
    @test ForwardDiff.value(sol2.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol2.u[1], 1) ≈ 0.0 atol = 1.0e-10
    @test c.p.self === c.p
end

@testset "Unassigned leading array slots during reinit" begin
    d = ForwardDiff.Dual{:t}(2.0, 1.0)
    v_undef = Vector{Vector{typeof(d)}}(undef, 2)
    v_undef[2] = [d]
    # Wrap in a Dict to bypass SciMLBase's `should_warn_paramtype` traversal of `#undef` slots.
    prob = NonlinearProblem((u, p) -> [u[1]^2 - p[:v][2][1]], [1.0], Dict(:v => v_undef))
    c = init(prob, Broyden())
    sol1 = solve!(c)
    @test SciMLBase.successful_retcode(sol1)

    v_primal = Vector{Vector{Float64}}(undef, 2)
    v_primal[2] = [3.0]
    SciMLBase.reinit!(c, [1.0]; p = Dict(:v => v_primal))
    sol2 = solve!(c)
    @test SciMLBase.successful_retcode(sol2)
    @test sol2.u[1] isa ForwardDiff.Dual{:t, Float64, 1}
    @test ForwardDiff.value(sol2.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol2.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # All-undef template array fallback
    v_all_undef = Vector{Vector{typeof(d)}}(undef, 2)
    prob_u = NonlinearProblem((u, p) -> [u[1]^2 - 2.0], [1.0], Dict(:v => v_all_undef))
    c_u = init(prob_u, Broyden())
    SciMLBase.reinit!(c_u, [1.0]; p = Dict(:v => v_primal))
    sol_u = solve!(c_u)
    @test SciMLBase.successful_retcode(sol_u)
    @test sol_u.u[1] isa ForwardDiff.Dual{:t, Float64, 1}
    @test ForwardDiff.value(sol_u.u[1]) ≈ sqrt(2.0) atol = 1.0e-10
end

@testset "init with explicit custom AutoForwardDiff tag on structured parameters" begin
    expected_d1 = 1 / (2 * sqrt(2.0))
    r = ForwardDiff.derivative(2.0) do a
        prob = NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (a = a,))
        c = init(prob, NewtonRaphson(; autodiff = AutoForwardDiff(; tag = :mycustomtag)))
        solve!(c).u[1]
    end
    @test r ≈ expected_d1 atol = 1.0e-10
end


@testset "Mixed-precision Duals sharing one non-standard inner tag" begin
    D32 = ForwardDiff.Dual{:s, Float32, 1}
    D64 = ForwardDiff.Dual{:s, Float64, 1}
    Tout = ForwardDiff.Tag{:out, Float64}
    a = ForwardDiff.Dual{Tout}(
        D64(1.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((D64(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    lb = ForwardDiff.Dual{Tout}(
        D32(2.0f0, ForwardDiff.Partials((1.0f0,))),
        ForwardDiff.Partials((D32(1.0f0, ForwardDiff.Partials((0.0f0,))),)),
    )
    sol_b = solve(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- p.a, [2.5], (; a); lb = [lb], ub = [10.0]),
        NewtonRaphson(),
    )
    @test sol_b.retcode == SciMLBase.ReturnCode.Stalled
    @test sol_b.u isa Vector{ForwardDiff.Dual{Tout, ForwardDiff.Dual{:s, Float64, 1}, 1}}
    u_b = sol_b.u[1]
    @test ForwardDiff.value(ForwardDiff.value(u_b)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_b), 1) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_b, 1)) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_b, 1), 1) ≈ 0.0 atol = 1.0e-10

    D32_2 = ForwardDiff.Dual{:s2, Float32, 1}
    D64_2 = ForwardDiff.Dual{:s2, Float64, 1}
    Tout_2 = ForwardDiff.Tag{:out2, Float64}
    a2 = ForwardDiff.Dual{Tout_2}(
        D64_2(2.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((D64_2(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    u0_2 = ForwardDiff.Dual{Tout_2}(
        D32_2(1.0f0, ForwardDiff.Partials((1.0f0,))),
        ForwardDiff.Partials((D32_2(1.0f0, ForwardDiff.Partials((0.0f0,))),)),
    )
    sol_s = solve(
        NonlinearProblem{false}((u, p) -> [zero(u[1] + p.a)], [u0_2], (; a = a2)),
        Broyden();
        postcondition = (u, up, p, c) -> u,
    )
    @test SciMLBase.successful_retcode(sol_s)
    @test sol_s.u isa Vector{ForwardDiff.Dual{Tout_2, ForwardDiff.Dual{:s2, Float64, 1}, 1}}
    u_s = sol_s.u[1]
    @test ForwardDiff.value(ForwardDiff.value(u_s)) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_s), 1) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_s, 1)) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_s, 1), 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Constant residuals with nested non-standard inner tags" begin
    d = ForwardDiff.Dual{:sym}(2.0, 1.0)
    r_vec = ForwardDiff.derivative(
        x -> only(solve(NonlinearProblem{false}((u, p) -> u .- 1.0, [1.0], (; a = x)), NewtonRaphson()).u),
        d,
    )
    @test r_vec isa ForwardDiff.Dual{:sym, Float64, 1}
    @test ForwardDiff.value(r_vec) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.partials(r_vec, 1) ≈ 0.0 atol = 1.0e-10

    r_sc = ForwardDiff.derivative(
        x -> solve(NonlinearProblem{false}((u, p) -> u - 1.0, 1.0, (; a = x)), SimpleNewtonRaphson()).u,
        d,
    )
    @test r_sc isa ForwardDiff.Dual{:sym, Float64, 1}
    @test ForwardDiff.value(r_sc) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.partials(r_sc, 1) ≈ 0.0 atol = 1.0e-10
end

@testset "ReshapedArray parameters during reinit" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:ra, Float64}, Float64, 1}
    p_view = (; a = reshape(view([D(2.0, ForwardDiff.Partials((1.0,))), D(3.0, ForwardDiff.Partials((0.0,)))], 1:2), 2, 1))
    prob = NonlinearProblem{false}((u, p) -> u .^ 2 .- vec(p.a), [1.0, 1.0], p_view)
    cache = init(prob, Broyden())
    @test SciMLBase.successful_retcode(solve!(cache))
    reinit!(cache; p = (; a = reshape(view([4.0, 9.0], 1:2), 2, 1)))
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test ForwardDiff.value.(sol.u) ≈ [2.0, 3.0] atol = 1.0e-10
    @test ForwardDiff.partials.(sol.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10

    # Plain Matrix reinit into ReshapedArray template
    reinit!(cache; p = (; a = reshape([16.0, 25.0], 2, 1)))
    sol_mat = solve!(cache)
    @test SciMLBase.successful_retcode(sol_mat)
    @test ForwardDiff.value.(sol_mat.u) ≈ [4.0, 5.0] atol = 1.0e-10
    @test ForwardDiff.partials.(sol_mat.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10

    # reshape(transpose(...), 2, 1) variant
    p_tr = (; a = reshape(transpose([D(2.0, ForwardDiff.Partials((1.0,))) D(3.0, ForwardDiff.Partials((0.0,)))]), 2, 1))
    cache_tr = init(NonlinearProblem{false}((u, p) -> u .^ 2 .- vec(p.a), [1.0, 1.0], p_tr), Broyden())
    @test SciMLBase.successful_retcode(solve!(cache_tr))
    reinit!(cache_tr; p = (; a = reshape(transpose([4.0 9.0]), 2, 1)))
    sol_tr = solve!(cache_tr)
    @test SciMLBase.successful_retcode(sol_tr)
    @test ForwardDiff.value.(sol_tr.u) ≈ [2.0, 3.0] atol = 1.0e-10
    @test ForwardDiff.partials.(sol_tr.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10
end


struct _IdParamEq{D}
    id::Int
    val::D
end
Base.isequal(a::_IdParamEq, b::_IdParamEq) = isequal(a.id, b.id)
Base.hash(a::_IdParamEq, h::UInt) = hash(a.id, h)
SciMLStructures.isscimlstructure(::_IdParamEq) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_IdParamEq) =
    ([p.val], v -> _IdParamEq(p.id, v[1]), false)
SciMLStructures.replace(::SciMLStructures.Tunable, p::_IdParamEq, v) = _IdParamEq(p.id, v[1])

struct _IdParam5{D}
    id::Int
    a::Int
    b::Int
    c::Int
    val::D
end
Base.isequal(x::_IdParam5, y::_IdParam5) = isequal(x.id, y.id)
Base.hash(x::_IdParam5, h::UInt) = hash(x.id, h)
SciMLStructures.isscimlstructure(::_IdParam5) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_IdParam5) =
    ([p.val], v -> _IdParam5(p.id, p.a, p.b, p.c, v[1]), false)
SciMLStructures.replace(::SciMLStructures.Tunable, p::_IdParam5, v) =
    _IdParam5(p.id, p.a, p.b, p.c, v[1])

struct _U0PostTagA end
struct _U0PostTagB end

@testset "Unified non-standard tag sanitization across nesting depths" begin
    d_y = ForwardDiff.Dual{ForwardDiff.Tag{:y, Float64}}(3.0, 1.0)
    a = ForwardDiff.Dual{:sym}(d_y, one(d_y))
    b = ForwardDiff.Dual{:sym}(2.0, 1.0)
    T_u = typeof(ForwardDiff.Tag(:u_outer, typeof(a)))
    u0 = [ForwardDiff.Dual{T_u}(zero(a), zero(a)), ForwardDiff.Dual{T_u}(a, one(a))]
    prob = NonlinearProblem{false}(
        (u, p) -> [(p.a + p.b) * u[1] + u[2] - 1.0, zero(u[2])], u0, (; a, b)
    )
    sol = solve(prob, NewtonRaphson())
    @test SciMLBase.successful_retcode(sol)
    @test typeof(sol.u[2]) === ForwardDiff.Dual{T_u, typeof(a), 1}
    c = a + b
    expected_p2 = c^2 / (c^2 + 1)
    got_p2 = ForwardDiff.partials(sol.u[2], 1)
    @test typeof(got_p2) === typeof(expected_p2)
    @test ForwardDiff.value(ForwardDiff.value(got_p2)) ≈
        ForwardDiff.value(ForwardDiff.value(expected_p2)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(got_p2), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(expected_p2), 1) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(got_p2, 1)) ≈
        ForwardDiff.value(ForwardDiff.partials(expected_p2, 1)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(got_p2, 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(expected_p2, 1), 1) atol = 1.0e-10

    # _root_partials variant with depth-1 non-standard tag in lb alongside depth-2 p
    T_z = ForwardDiff.Tag{:z_depth, typeof(a)}
    a_z = ForwardDiff.Dual{T_z}(a, one(a))
    lb_d1 = ForwardDiff.Dual{T_z}(b, zero(b))
    sol_b = solve(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- p.a, [1.5], (; a = a_z); lb = [lb_d1], ub = [10.0]),
        NewtonRaphson(),
    )
    @test sol_b.retcode == SciMLBase.ReturnCode.Stalled
    @test typeof(sol_b.u[1]) === ForwardDiff.Dual{T_z, typeof(a), 1}
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(sol_b.u[1]))) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(sol_b.u[1])), 1) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(ForwardDiff.value(sol_b.u[1]), 1)) ≈ 1.0 atol = 1.0e-10
end

@testset "Nullspace u0-only partials postcondition tag ordering" begin
    # Case 2a: non-standard outer tag in u0 wrapping standard inner tag in p
    T_a = ForwardDiff.Tag{:u0_post_inner, Float64}
    d_a = ForwardDiff.Dual{T_a}(2.0, 1.0)
    u0_v = [ForwardDiff.Dual{:u_tag}(d_a, one(d_a))]
    sol_v = solve(
        NonlinearProblem{false}((u, p) -> u .- p.a, u0_v, (; a = [d_a])),
        NewtonRaphson();
        postcondition = (u, u_prev, p, c) -> clamp.(u, zero(eltype(u)), p.a),
    )
    @test sol_v.u[1] isa ForwardDiff.Dual{:u_tag, ForwardDiff.Dual{T_a, Float64, 1}, 1}
    @test ForwardDiff.value(ForwardDiff.value(sol_v.u[1])) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol_v.u[1]), 1) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(sol_v.u[1], 1)) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(sol_v.u[1], 1), 1) ≈ 0.0 atol = 1.0e-10

    # OOP scalar variant
    sol_s = solve(
        NonlinearProblem{false}((u, p) -> u - p.a, ForwardDiff.Dual{:u_tag}(d_a, one(d_a)), (; a = d_a)),
        NewtonRaphson();
        postcondition = (u, u_prev, p, c) -> clamp(u, zero(u), p.a),
    )
    @test sol_s.u isa ForwardDiff.Dual{:u_tag, ForwardDiff.Dual{T_a, Float64, 1}, 1}

    # IIP vector variant
    sol_iip = solve(
        NonlinearProblem{true}((du, u, p) -> (du .= u .- p.a; nothing), u0_v, (; a = [d_a])),
        NewtonRaphson();
        postcondition = (u, u_prev, p, c) -> (u .= clamp.(u, zero(eltype(u)), p.a); nothing),
    )
    @test sol_iip.u[1] isa ForwardDiff.Dual{:u_tag, ForwardDiff.Dual{T_a, Float64, 1}, 1}

    # Case 2b: reverse-ordered standard tags TA ≺ TB + postcondition
    TA = typeof(ForwardDiff.Tag(_U0PostTagA(), Float64))
    TB = typeof(ForwardDiff.Tag(_U0PostTagB(), Float64))
    _ = ForwardDiff.Dual{TA}(1.0, 1.0) + ForwardDiff.Dual{TB}(1.0, 1.0)
    db = ForwardDiff.Dual{TB}(2.0, 1.0)
    u0_r = [ForwardDiff.Dual{TA}(db, one(db))]
    sol_r = solve(
        NonlinearProblem{false}((u, p) -> [zero(u[1])], u0_r, (; a = [db])),
        NewtonRaphson();
        postcondition = (u, u_prev, p, c) -> u .+ p.a,
    )
    @test typeof(sol_r.u[1]) === ForwardDiff.Dual{TA, ForwardDiff.Dual{TB, Float64, 1}, 1}
    @test ForwardDiff.value(ForwardDiff.value(sol_r.u[1])) ≈ 6.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol_r.u[1]), 1) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(sol_r.u[1], 1)) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(sol_r.u[1], 1), 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Immutable DAG memoization ignores custom isequal and hash" begin
    shared = [1.0]
    T = NamedTuple{(:v, :c), Tuple{Vector{Float64}, Any}}
    f_jac(x) = solve(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - p[1].c.val, u[2] - 2 * p[2].c.val],
            [1.0, 1.0],
            (T((shared, _IdParamEq(1, x[1]))), T((shared, _IdParamEq(1, x[2])))),
        ),
        NewtonRaphson(),
    ).u
    @test f_jac([2.0, 5.0]) ≈ [2.0, 10.0] atol = 1.0e-10
    @test ForwardDiff.jacobian(f_jac, [2.0, 5.0]) ≈ [1.0 0.0; 0.0 2.0] atol = 1.0e-10

    f_jac5(x) = solve(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - p[1].c.val, u[2] - 2 * p[2].c.val],
            [1.0, 1.0],
            (T((shared, _IdParam5(1, 0, 0, 0, x[1]))), T((shared, _IdParam5(1, 0, 0, 0, x[2])))),
        ),
        NewtonRaphson(),
    ).u
    @test ForwardDiff.jacobian(f_jac5, [2.0, 5.0]) ≈ [1.0 0.0; 0.0 2.0] atol = 1.0e-10
end

@testset "SubArray with Base.OneTo indices during reinit" begin
    d = ForwardDiff.Dual{:t}(2.0, 1.0)
    prob = NonlinearProblem{false}((u, p) -> u .- sum(p), [1.0], view([d, d], Base.OneTo(2)))
    cache = init(prob, NewtonRaphson())
    @test SciMLBase.successful_retcode(solve!(cache))
    reinit!(cache; p = [3.0, 4.0])
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1] isa ForwardDiff.Dual{:t, Float64, 1}
    @test ForwardDiff.value(sol.u[1]) ≈ 7.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol.u[1], 1) ≈ 0.0 atol = 1.0e-10
end

struct _ImmShareSP{A}
    a::A
end
SciMLStructures.isscimlstructure(::_ImmShareSP) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_ImmShareSP) = p.a, _ImmShareSP, true
SciMLStructures.replace(::SciMLStructures.Tunable, ::_ImmShareSP, v) = _ImmShareSP(v)

@testset "Shared and cyclic mutable leaves inside immutable containers" begin
    f_imm(u, p) = u .^ 2 .- p.second[:k].a[1]
    d_imm = ForwardDiff.derivative(4.0) do a
        m = Any[a]
        p = (first = m, second = Base.ImmutableDict(:k => _ImmShareSP(m)))
        only(solve(NonlinearProblem{false}(f_imm, [2.0], p), NewtonRaphson()).u)
    end
    @test d_imm ≈ 0.25 atol = 1.0e-10

    f_sv(u, p) = u .^ 2 .- p.second[1].a[1]
    d_sv = ForwardDiff.derivative(4.0) do a
        m = Any[a]
        p = (first = m, second = SVector{1, Any}(_ImmShareSP(m)))
        only(solve(NonlinearProblem{false}(f_sv, [2.0], p), NewtonRaphson()).u)
    end
    @test d_sv ≈ 0.25 atol = 1.0e-10

    f_nt(u, p) = u .^ 2 .- p.second.k.a[1]
    d_nt = ForwardDiff.derivative(4.0) do a
        m = Any[a]
        p = (first = m, second = NamedTuple{(:k,), Tuple{Any}}((_ImmShareSP(m),)))
        only(solve(NonlinearProblem{false}(f_nt, [2.0], p), NewtonRaphson()).u)
    end
    @test d_nt ≈ 0.25 atol = 1.0e-10

    f_cyc(u, p) = u .^ 2 .- p[2][:k].a[1]
    d_cyc = ForwardDiff.derivative(4.0) do a
        m = Any[a, nothing]
        m[2] = Base.ImmutableDict(:k => _ImmShareSP(m))
        only(solve(NonlinearProblem{false}(f_cyc, [2.0], m), NewtonRaphson()).u)
    end
    @test d_cyc ≈ 0.25 atol = 1.0e-10

    D = ForwardDiff.Dual{ForwardDiff.Tag{:imm_share_reinit, Float64}, Float64, 1}
    d = D(4.0, ForwardDiff.Partials((1.0,)))
    p_unshared = (first = Any[d], second = Base.ImmutableDict(:k => _ImmShareSP(Any[d])))
    m_shared = Any[d]
    p_shared = (first = m_shared, second = Base.ImmutableDict(:k => _ImmShareSP(m_shared)))
    cache = init(NonlinearProblem{false}(f_imm, [1.0], p_unshared), Broyden())
    reinit!(cache; p = p_shared)
    sol = solve!(cache)
    @test ForwardDiff.value(sol.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol.u[1], 1) ≈ 0.25 atol = 1.0e-10

    fd_ext = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    T_new = ForwardDiff.Tag{:imm_share_retag, Float64}
    retagged = fd_ext._map_duals(fd_ext.RetagDual{T_new, D}(), p_shared)
    @test retagged.second[:k].a[1] isa ForwardDiff.Dual{T_new}
end

@testset "Immutable DAG scaling in sanitizer collection and reinit! lifting" begin
    D_in = ForwardDiff.Dual{:dag_san_in, Float64, 1}
    D_out = ForwardDiff.Dual{:dag_san_out, D_in, 1}
    d_n = D_out(
        D_in(4.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((D_in(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    function make_nt_dag(val, depth)
        node::Any = [val]
        for _ in 1:depth
            node = NamedTuple{(:a, :b), Tuple{Any, Any}}((node, node))
        end
        return node
    end
    leaf_nt(x::NamedTuple) = leaf_nt(x.a)
    leaf_nt(x::Vector) = x[1]

    fd_ext = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    p_san_w = make_nt_dag(d_n, 2)
    fd_ext._build_sanitizer(p_san_w)
    solve(NonlinearProblem{false}((u, p) -> u .^ 2 .- leaf_nt(p), [1.0], p_san_w), Broyden())
    p_san_24 = make_nt_dag(d_n, 24)
    # Time `_build_sanitizer` directly (`SciMLBase.should_warn_paramtype` and
    # `anyeltypedual` still walk non-concrete `NamedTuple` DAGs without memoization).
    t_san = @elapsed san_24 = fd_ext._build_sanitizer(p_san_24)
    @test san_24 isa fd_ext._SanitizeSymbolTags
    @test t_san < 0.5
    sol_san = solve(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- leaf_nt(p), [1.0], make_nt_dag(d_n, 16)),
        Broyden(),
    )
    @test ForwardDiff.value(ForwardDiff.value(sol_san.u[1])) ≈ 2.0 atol = 1.0e-10

    # P2-1: `_collect_dual_types!` on isbits `_UnorderableDual` tuple
    dtypes = Base.IdSet{Any}()
    fd_ext._collect_dual_types!(
        (ForwardDiff.Dual{:s1}(1.0, 1.0), ForwardDiff.Dual{:s2}(2.0, 1.0)),
        dtypes, Base.IdSet{Any}(), Base.IdSet{Any}(), Any[], Ref{Any}(nothing), Base.IdDict{Any, Int}(),
    )
    @test length(dtypes) == 2

    # ImmutableDict DAG sharing and O(d) scaling during `reinit!`
    D = ForwardDiff.Dual{ForwardDiff.Tag{:dag_lift, Float64}, Float64, 1}
    d = D(4.0, ForwardDiff.Partials((1.0,)))
    function make_idict_dag(val, ::Type{V}, depth) where {V}
        U = Union{Vector{V}, Base.ImmutableDict}
        node::U = V[val]
        for _ in 1:depth
            d1 = Base.ImmutableDict{Symbol, U}(:a, node)
            node = Base.ImmutableDict{Symbol, U}(d1, :b, node)
        end
        return node
    end
    leaf_id(x::Base.ImmutableDict) = leaf_id(x[:a])
    leaf_id(x::Vector) = x[1]

    c_w = init(NonlinearProblem{false}((u, p) -> u .^ 2 .- leaf_id(p), [1.0], make_idict_dag(d, D, 2)), Broyden())
    reinit!(c_w; p = make_idict_dag(9.0, Float64, 2))

    c_d = init(NonlinearProblem{false}((u, p) -> u .^ 2 .- leaf_id(p), [1.0], make_idict_dag(d, D, 18)), Broyden())
    p_0 = make_idict_dag(9.0, Float64, 18)
    t_lift = @elapsed reinit!(c_d; p = p_0)
    @test c_d.p[:a] === c_d.p[:b]
    @test t_lift < 2.0
    @test ForwardDiff.value(solve!(c_d).u[1]) ≈ 3.0 atol = 1.0e-10
end

@testset "reinit! on heterogeneous Union arrays and dicts" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:union_reinit, Float64}, Float64, 1}
    d = D(4.0, ForwardDiff.Partials((1.0,)))

    f_vec(u, p) = u .^ 2 .- (p[1] === nothing ? p[2] : p[1])
    c_vec = init(NonlinearProblem{false}(f_vec, [1.0], Union{D, Nothing}[d, nothing]), Broyden())
    reinit!(c_vec; p = Union{Float64, Nothing}[nothing, 9.0])
    sol_vec = solve!(c_vec)
    @test ForwardDiff.value(sol_vec.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_vec.u[1], 1) ≈ 0.0 atol = 1.0e-10

    f_str(u, p) = u .^ 2 .- (p[1] isa String ? p[2] : p[1])
    c_str = init(NonlinearProblem{false}(f_str, [1.0], Union{D, String}[d, "tag"]), Broyden())
    reinit!(c_str; p = Union{Float64, String}["tag", 9.0, 16.0])
    sol_str = solve!(c_str)
    @test ForwardDiff.value(sol_str.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_str.u[1], 1) ≈ 0.0 atol = 1.0e-10

    f_dict(u, p) = u .^ 2 .- (p[:a] === nothing ? p[:b] : p[:a])
    c_dict = init(
        NonlinearProblem{false}(f_dict, [1.0], Dict{Symbol, Union{D, Nothing}}(:a => d, :b => nothing)),
        Broyden(),
    )
    reinit!(c_dict; p = Dict{Symbol, Union{Float64, Nothing}}(:a => nothing, :b => 9.0))
    sol_dict = solve!(c_dict)
    @test ForwardDiff.value(sol_dict.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_dict.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # Preferred-slot match preserves non-Dual scalars in heterogeneous `Any` containers
    f_any_d(u, p) = u .^ 2 .- (p[:a] + p[:b])
    c_any_d = init(NonlinearProblem{false}(f_any_d, [1.0], Dict{Symbol, Any}(:a => d, :b => 1.0)), Broyden())
    reinit!(c_any_d; p = Dict{Symbol, Float64}(:a => 9.0, :b => 2.0))
    @test c_any_d.p[:a] === D(9.0, ForwardDiff.Partials((0.0,)))
    @test c_any_d.p[:b] === 2.0

    f_any_v(u, p) = u .^ 2 .- (p[1] + p[2])
    c_any_v = init(NonlinearProblem{false}(f_any_v, [1.0], Any[d, 1.0]), Broyden())
    reinit!(c_any_v; p = Float64[9.0, 2.0])
    @test c_any_v.p[1] === D(9.0, ForwardDiff.Partials((0.0,)))
    @test c_any_v.p[2] === 2.0
end

struct _OpaqueStructP
    data::Any
end
SciMLStructures.isscimlstructure(::_OpaqueStructP) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_OpaqueStructP) =
    p.data, _OpaqueStructP, true
SciMLStructures.replace(::SciMLStructures.Tunable, ::_OpaqueStructP, v) = _OpaqueStructP(v)

struct _FreshInitTagR21 end

@testset "Union container eltypes with absent Dual branches" begin
    d1a = ForwardDiff.derivative(3.0) do x
        ForwardDiff.derivative(2.0) do y
            p = Union{Vector{typeof(x)}, typeof(y)}[[x]]
            only(solve(NonlinearProblem((u, p) -> u .- p[1][1], [1.0], p), NewtonRaphson()).u)
        end
    end
    @test d1a ≈ 0.0 atol = 1.0e-10

    d1b = ForwardDiff.derivative(3.0) do x
        ForwardDiff.derivative(2.0) do y
            p = (a = x, b = Union{Float64, typeof(y)}[])
            only(solve(NonlinearProblem((u, p) -> u .- p.a, [1.0], p), NewtonRaphson()).u)
        end
    end
    @test d1b ≈ 0.0 atol = 1.0e-10

    d1d = ForwardDiff.derivative(3.0) do x
        ForwardDiff.derivative(2.0) do y
            p = Dict{Symbol, Union{Vector{typeof(x)}, typeof(y)}}(:a => [x])
            only(solve(NonlinearProblem((u, p) -> u .- p[:a][1], [1.0], p), NewtonRaphson()).u)
        end
    end
    @test d1d ≈ 0.0 atol = 1.0e-10

    d1e = ForwardDiff.derivative(3.0) do x
        ForwardDiff.derivative(2.0) do y
            p = (a = x, b = Base.ImmutableDict{Symbol, Union{Float64, typeof(y)}}())
            only(solve(NonlinearProblem((u, p) -> u .- p.a, [1.0], p), NewtonRaphson()).u)
        end
    end
    @test d1e ≈ 0.0 atol = 1.0e-10

    D1 = ForwardDiff.Dual{:u_branch_w1, Float64, 1}
    D2 = ForwardDiff.Dual{:u_branch_w1, Float64, 2}
    dw = D1(2.0, ForwardDiff.Partials((1.0,)))
    sol_w = solve(
        NonlinearProblem((u, p) -> u .- p.a, [1.0], (a = dw, b = Union{Float64, D2}[])),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_w.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_w.u[1], 1) ≈ 1.0 atol = 1.0e-10
end

@testset "init with opaque SciMLStructure and unprimed ForwardDiff.Tag" begin
    f_op!(du, u, p) = (du .= u .^ 2 .- p.s.data; nothing)
    d_op_s = ForwardDiff.derivative(4.0) do x
        only(solve(NonlinearProblem(f_op!, [1.0], (; s = _OpaqueStructP([x]))), NewtonRaphson()).u)
    end
    d_op_i = ForwardDiff.derivative(4.0) do x
        only(solve!(init(NonlinearProblem(f_op!, [1.0], (; s = _OpaqueStructP([x]))), NewtonRaphson())).u)
    end
    @test d_op_s ≈ 0.25 atol = 1.0e-10
    @test d_op_i ≈ 0.25 atol = 1.0e-10

    # Unprimed `ForwardDiff.Tag{F, V}` constructed by type before `init`
    D_fresh = ForwardDiff.Dual{ForwardDiff.Tag{_FreshInitTagR21, Float64}, Float64, 1}
    d_fresh = D_fresh(4.0, ForwardDiff.Partials((1.0,)))
    u0_fresh = [D_fresh(1.0, ForwardDiff.Partials((0.0,)))]
    prob_fresh = NonlinearProblem((du, u, p) -> (du .= u .^ 2 .- p.a; nothing), u0_fresh, (; a = [d_fresh]))
    sol_fresh = solve!(init(prob_fresh, NewtonRaphson()))
    @test ForwardDiff.value(sol_fresh.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_fresh.u[1], 1) ≈ 0.25 atol = 1.0e-10
end

@testset "reinit! lifting shared mutable Dict across different template types" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:lift_shared_types, Float64}, Float64, 1}
    d = D(2.0, ForwardDiff.Partials((1.0,)))
    f(u, p) = [u[1] - p.a[:k], u[2] - real(p.b[:k])]
    p0 = (
        a = Dict{Symbol, D}(:k => d),
        b = Dict{Symbol, Complex{D}}(:k => Complex(d, zero(d))),
    )
    cache = init(NonlinearProblem(f, [1.0, 1.0], p0), NewtonRaphson())
    d_shared = Dict(:k => 3.0)
    SciMLBase.reinit!(cache; p = (a = d_shared, b = d_shared))
    sol = solve!(cache)
    @test ForwardDiff.value.(sol.u) ≈ [3.0, 3.0] atol = 1.0e-10
    @test ForwardDiff.partials.(sol.u, 1) ≈ [0.0, 0.0] atol = 1.0e-10
    @test cache.p.a isa Dict{Symbol, D}
    @test cache.p.b isa Dict{Symbol, Complex{D}}
end

@testset "Cyclic SVector{1, Any} preserves StaticArray type" begin
    D = ForwardDiff.Dual{ForwardDiff.Tag{:cyc_svec_any, Float64}, Float64, 1}
    d = D(2.0, ForwardDiff.Partials((1.0,)))
    a = Any[d]
    s = SVector{1, Any}((a,))
    push!(a, s)

    @test typeof(NonlinearSolveBase.nodual_value(s)) === SVector{1, Any}
    f_sv(u, p::SVector) = u .- p[1][1]
    sol = solve(NonlinearProblem(f_sv, [1.0], s), NewtonRaphson())
    @test ForwardDiff.value(sol.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol.u[1], 1) ≈ 1.0 atol = 1.0e-10
end

@testset "Nested AD merging same-tag Dual bounds with shallower p" begin
    d_nt = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            prob = NonlinearProblem{false}(
                (u, p) -> [u[1] - p.b - 10.0], [1.0], (; b);
                lb = [0.0], ub = [a * b],
            )
            return only(solve(prob, NewtonRaphson()).u)
        end
    end
    @test d_nt ≈ 1.0 atol = 1.0e-10

    d_flat = ForwardDiff.derivative(2.0) do a
        ForwardDiff.derivative(3.0) do b
            prob = NonlinearProblem{false}(
                (u, p) -> [u[1] - p - 10.0], [1.0], b;
                lb = [0.0], ub = [a * b],
            )
            return only(solve(prob, NewtonRaphson()).u)
        end
    end
    @test d_flat ≈ 1.0 atol = 1.0e-10
end

@testset "Structured and sparse arrays with Any and Union eltypes" begin
    using SparseArrays: SparseMatrixCSC
    prob_d = NonlinearProblem{false}(
        (u, p) -> [p.diag[1] * u[1] - 1.0, p.diag[2] * u[2] - 2.0],
        [1.0, 1.0], Diagonal(Any[2.0, 3.0]),
    )
    @test solve(prob_d, SimpleNewtonRaphson()).u ≈ [0.5, 2 / 3] atol = 1.0e-10

    prob_u = NonlinearProblem{false}(
        (u, p) -> [p[1, 1] * u[1] - 1.0, p[2, 2] * u[2] - 2.0],
        [1.0, 1.0], UpperTriangular(Any[2.0 0.0; 0.0 3.0]),
    )
    @test solve(prob_u, SimpleNewtonRaphson()).u ≈ [0.5, 2 / 3] atol = 1.0e-10

    prob_s = NonlinearProblem{false}(
        (u, p) -> [p[1, 1] * u[1] - 1.0, p[2, 2] * u[2] - 2.0],
        [1.0, 1.0], SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], Any[2.0, 3.0]),
    )
    @test solve(prob_s, SimpleNewtonRaphson()).u ≈ [0.5, 2 / 3] atol = 1.0e-10

    d = ForwardDiff.Dual{:struct_union_du}(2.0, 1.0)
    U = Union{Float64, typeof(d)}
    prob_du = NonlinearProblem{false}(
        (u, p) -> [p.diag[1] * u[1] - 1.0, p.diag[2] * u[2] - 2.0],
        [1.0, 1.0], Diagonal(U[d, 2.0]),
    )
    sol_du = solve(prob_du, SimpleNewtonRaphson())
    @test ForwardDiff.value.(sol_du.u) ≈ [0.5, 1.0] atol = 1.0e-10
    @test ForwardDiff.partials.(sol_du.u, 1) ≈ [-0.25, 0.0] atol = 1.0e-10

    prob_su = NonlinearProblem{false}(
        (u, p) -> [p[1, 1] * u[1] - 1.0, p[2, 2] * u[2] - 2.0],
        [1.0, 1.0], SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], U[d, 2.0]),
    )
    sol_su = solve(prob_su, SimpleNewtonRaphson())
    @test ForwardDiff.value.(sol_su.u) ≈ [0.5, 1.0] atol = 1.0e-10
    @test ForwardDiff.partials.(sol_su.u, 1) ≈ [-0.25, 0.0] atol = 1.0e-10
end

@testset "Mixed-tag cyclic Union containers and absent deeper same-tag branch" begin
    T_in = typeof(ForwardDiff.Tag(:pin_r22, Float64))
    T_out = typeof(ForwardDiff.Tag(:pout_r22, ForwardDiff.Dual{T_in, Float64, 1}))
    d_in = ForwardDiff.Dual{T_in}(3.0, 1.0)
    d_out = ForwardDiff.Dual{T_out}(2.0, 1.0)

    cyc_d = Dict{Symbol, Union{Dict, typeof(d_out)}}()
    cyc_d[:self] = cyc_d
    cyc_d[:x] = d_out
    sol_d = solve(
        NonlinearProblem{false}((u, p) -> u .- p[1][:x] .* p[2], [1.0], (cyc_d, d_in)),
        SimpleNewtonRaphson(),
    )
    u_d = sol_d.u[1]
    @test ForwardDiff.value(ForwardDiff.value(u_d)) ≈ 6.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_d), 1) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_d, 1)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_d, 1), 1) ≈ 1.0 atol = 1.0e-10

    cyc_v = Vector{Union{Vector, typeof(d_out)}}(undef, 2)
    cyc_v[1] = d_out
    cyc_v[2] = cyc_v
    sol_v = solve(
        NonlinearProblem{false}((u, p) -> u .- p[1][1] .* p[2], [1.0], (cyc_v, d_in)),
        SimpleNewtonRaphson(),
    )
    u_v = sol_v.u[1]
    @test ForwardDiff.value(ForwardDiff.value(u_v)) ≈ 6.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_v, 1), 1) ≈ 1.0 atol = 1.0e-10

    D_in32 = ForwardDiff.Dual{T_in, Float32, 1}
    d_in32 = D_in32(3.0f0, ForwardDiff.Partials((1.0f0,)))
    cyc_f32 = Vector{Union{Vector, D_in32}}(undef, 2)
    cyc_f32[1] = d_in32
    cyc_f32[2] = cyc_f32
    sol_f32 = solve(
        NonlinearProblem{false}((u, p) -> u .- p[1][1] .* p[2], [1.0], (cyc_f32, d_out)),
        SimpleNewtonRaphson(),
    )
    u_f32 = sol_f32.u[1]
    @test ForwardDiff.value(ForwardDiff.value(u_f32)) ≈ 6.0 atol = 1.0e-6
    @test ForwardDiff.partials(ForwardDiff.value(u_f32), 1) ≈ 2.0 atol = 1.0e-6
    @test ForwardDiff.value(ForwardDiff.partials(u_f32, 1)) ≈ 3.0 atol = 1.0e-6
    @test ForwardDiff.partials(ForwardDiff.partials(u_f32, 1), 1) ≈ 1.0 atol = 1.0e-6

    D_shallow = ForwardDiff.Dual{T_out, Float64, 1}
    D_deep = ForwardDiff.Dual{T_out, ForwardDiff.Dual{T_in, Float64, 1}, 1}
    p_deep = (a = D_shallow(2.0, ForwardDiff.Partials((1.0,))), b = Union{Float64, D_deep}[])
    sol_deep = solve(NonlinearProblem{false}((u, p) -> u .- p.a, [1.0], p_deep), NewtonRaphson())
    @test !(ForwardDiff.value(sol_deep.u[1]) isa ForwardDiff.Dual{T_out})
    @test sol_deep.u[1] == D_shallow(2.0, ForwardDiff.Partials((1.0,)))
    @test ForwardDiff.value(sol_deep.u[1]) == 2.0
    @test ForwardDiff.partials(sol_deep.u[1], 1) == 1.0
end

@testset "Callbacks jac and vjp capturing Duals" begin
    r_vjp = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction{false}(
            (u, p) -> [u[1] - p.b, u[1] - 1.0];
            vjp = (v, u, p) -> [v[1] + v[2] + 0 * a],
        )
        prob = NonlinearLeastSquaresProblem(fn, [1.5 + zero(a)], (; b = a))
        return only(solve(prob, GaussNewton()).u)
    end
    @test r_vjp isa Float64

    r_iip = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction{true}(
            (du, u, p) -> (du[1] = u[1]^2 - p.b * u[1] - 1.0; nothing);
            jac = (J, u, p) -> (J[1, 1] = 2 * u[1] - a; nothing),
        )
        prob = NonlinearProblem(fn, [2.0 + zero(a)], (; b = a))
        return only(solve(prob, NewtonRaphson()).u)
    end
    @test r_iip ≈ 0.5 + 0.5 / sqrt(2.0) atol = 1.0e-10

    r_oop = ForwardDiff.derivative(2.0) do a
        fn = NonlinearFunction{false}(
            (u, p) -> [u[1]^2 - p.b * u[1] - 1.0];
            jac = (u, p) -> reshape([2 * u[1] - a], 1, 1),
        )
        prob = NonlinearProblem(fn, [2.0 + zero(a)], (; b = a))
        return only(solve(prob, NewtonRaphson()).u)
    end
    @test r_oop ≈ 0.5 + 0.5 / sqrt(2.0) atol = 1.0e-10
end

@testset "reinit! on Union{T, Dual} containers in both directions" begin
    using SparseArrays: SparseMatrixCSC

    D = ForwardDiff.Dual{ForwardDiff.Tag{:reinit_union_r23, Float64}, Float64, 1}
    d(x) = D(x, ForwardDiff.Partials((1.0,)))

    prob1 = NonlinearProblem(
        (u, p) -> [u[1]^2 - p.a[1] * p.a[2]], [1.0], (; a = Union{Float64, D}[d(2.0), 1.0]),
    )
    c1 = init(prob1, NewtonRaphson())
    solve!(c1)
    reinit!(c1; p = (; a = [4.0, 1.0]))
    sol1a = solve!(c1)
    @test ForwardDiff.value(sol1a.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol1a.u[1], 1) ≈ 0.0 atol = 1.0e-10

    reinit!(c1; p = (; a = Union{Float64, D}[4.0, 1.0]))
    sol1b = solve!(c1)
    @test ForwardDiff.value(sol1b.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol1b.u[1], 1) ≈ 0.0 atol = 1.0e-10

    prob2 = NonlinearProblem(
        (u, p) -> [u[1]^2 - p[:a] * p[:b]], [1.0],
        Dict{Symbol, Union{Float64, D}}(:a => d(2.0), :b => 1.0),
    )
    c2 = init(prob2, NewtonRaphson())
    solve!(c2)
    reinit!(c2; p = Dict{Symbol, Union{Float64, D}}(:a => 4.0, :b => 1.0))
    sol2 = solve!(c2)
    @test ForwardDiff.value(sol2.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol2.u[1], 1) ≈ 0.0 atol = 1.0e-10

    p_id = Base.ImmutableDict(
        Base.ImmutableDict{Symbol, Union{Float64, D}}(:a, d(2.0)), :b => 1.0,
    )
    p_id2 = Base.ImmutableDict(
        Base.ImmutableDict{Symbol, Union{Float64, D}}(:a, 4.0), :b => 1.0,
    )
    c_id = init(NonlinearProblem((u, p) -> [u[1]^2 - p[:a] * p[:b]], [1.0], p_id), NewtonRaphson())
    solve!(c_id)
    reinit!(c_id; p = p_id2)
    sol_id = solve!(c_id)
    @test ForwardDiff.value(sol_id.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_id.u[1], 1) ≈ 0.0 atol = 1.0e-10

    prob3 = NonlinearProblem(
        (u, p) -> [u[1]^2 - p.a - p.b[1]], [2.0],
        (; a = d(2.0), b = Union{Float64, D}[1.0, 2.0]),
    )
    c3 = init(prob3, NewtonRaphson())
    solve!(c3)
    reinit!(c3; p = (; a = 2.0, b = Union{Float64, D}[d(3.0), 2.0]))
    sol3 = solve!(c3)
    @test ForwardDiff.value(sol3.u[1]) ≈ sqrt(5.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol3.u[1], 1) ≈ 1 / (2 * sqrt(5.0)) atol = 1.0e-10

    U_c = Union{ComplexF64, Complex{D}}
    prob_c = NonlinearProblem(
        (u, p) -> [u[1]^2 - real(p.a[1])], [1.0], (; a = U_c[complex(d(2.0), 0.0)]),
    )
    c_c = init(prob_c, NewtonRaphson())
    solve!(c_c)
    reinit!(c_c; p = (; a = U_c[complex(4.0, 0.0)]))
    sol_c = solve!(c_c)
    @test ForwardDiff.value(sol_c.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_c.u[1], 1) ≈ 0.0 atol = 1.0e-10

    U = Union{Float64, D}
    c_diag = init(
        NonlinearProblem((u, p) -> [u[1]^2 - p.A[1, 1]], [1.0], (; A = Diagonal(U[d(2.0), 1.0]))),
        NewtonRaphson(),
    )
    solve!(c_diag)
    reinit!(c_diag; p = (; A = Diagonal([4.0, 1.0])))
    sol_diag = solve!(c_diag)
    @test ForwardDiff.value(sol_diag.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_diag.u[1], 1) ≈ 0.0 atol = 1.0e-10

    c_sp = init(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.A[1, 1]], [1.0],
            (; A = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], U[d(2.0), 1.0])),
        ),
        NewtonRaphson(),
    )
    solve!(c_sp)
    reinit!(c_sp; p = (; A = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], [4.0, 1.0])))
    sol_sp = solve!(c_sp)
    @test ForwardDiff.value(sol_sp.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sp.u[1], 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Structured and sparse array wrappers in _map_duals and reinit!" begin
    using SparseArrays: SparseVector

    for A in (
            Symmetric(Matrix{Real}([1.0 2.0; 2.0 3.0])),
            Hermitian(Matrix{Real}([1.0 2.0; 2.0 3.0])),
            SymTridiagonal(Real[1.0, 2.0], Real[3.0]),
        )
        r = ForwardDiff.derivative(2.0) do b
            prob = NonlinearProblem(
                (u, p) -> [u[1]^2 - p.b - 0 * p.A[1, 1]], [1.0 + zero(b)], (; A, b),
            )
            return only(solve(prob, NewtonRaphson()).u)
        end
        @test r ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
    end

    D = ForwardDiff.Dual{ForwardDiff.Tag{:struct_arr_r23, Float64}, Float64, 1}
    d(x) = D(x, ForwardDiff.Partials((1.0,)))
    U = Union{Float64, D}

    sol_sv = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.v[1]], [1.0],
            (; v = SparseVector{U, Int}(3, [1], U[d(2.0)])),
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_sv.u[1]) ≈ sqrt(2.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_sv.u[1], 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10

    sol_bi = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.A[1, 1]], [1.0],
            (; A = Bidiagonal(U[d(2.0), 1.0], U[1.0], :U)),
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_bi.u[1]) ≈ sqrt(2.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_bi.u[1], 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10

    for A in (
            Symmetric(Matrix{U}([d(2.0) 1.0; 1.0 1.0])),
            Hermitian(Matrix{U}([d(2.0) 1.0; 1.0 1.0])),
            Tridiagonal(Any[0.0], Any[d(2.0), 1.0], Any[0.0]),
        )
        sol_a = solve(
            NonlinearProblem((u, p) -> [u[1]^2 - p.A[1, 1]], [1.0], (; A)),
            NewtonRaphson(),
        )
        @test ForwardDiff.value(sol_a.u[1]) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(sol_a.u[1], 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
    end

    c_adj = init(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.A[1, 1]], [1.0],
            (; A = adjoint(Matrix{Real}([d(2.0) 1.0; 0.0 1.0]))),
        ),
        NewtonRaphson(),
    )
    solve!(c_adj)
    reinit!(c_adj; p = (; A = adjoint([4.0 1.0; 0.0 1.0])))
    sol_adj = solve!(c_adj)
    @test ForwardDiff.value(sol_adj.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_adj.u[1], 1) ≈ 0.0 atol = 1.0e-10

    c_tr = init(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.A[1, 1]], [1.0],
            (; A = transpose(Matrix{Real}([d(2.0) 1.0; 0.0 1.0]))),
        ),
        NewtonRaphson(),
    )
    solve!(c_tr)
    reinit!(c_tr; p = (; A = transpose([4.0 1.0; 0.0 1.0])))
    sol_tr = solve!(c_tr)
    @test ForwardDiff.value(sol_tr.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_tr.u[1], 1) ≈ 0.0 atol = 1.0e-10

    c_uh = init(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.A[1, 1]], [1.0],
            (; A = UpperHessenberg(Matrix{U}([d(2.0) 1.0; 0.0 1.0]))),
        ),
        NewtonRaphson(),
    )
    solve!(c_uh)
    reinit!(c_uh; p = (; A = UpperHessenberg([4.0 1.0; 0.0 1.0])))
    sol_uh = solve!(c_uh)
    @test ForwardDiff.value(sol_uh.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_uh.u[1], 1) ≈ 0.0 atol = 1.0e-10

    c_tri = init(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.A[1, 1]], [1.0],
            (; A = Tridiagonal(Any[0.0], Any[d(2.0), 1.0], Any[0.0])),
        ),
        NewtonRaphson(),
    )
    solve!(c_tri)
    reinit!(c_tri; p = (; A = Tridiagonal([0.0], [4.0, 1.0], [0.0])))
    sol_tri = solve!(c_tri)
    @test ForwardDiff.value(sol_tri.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_tri.u[1], 1) ≈ 0.0 atol = 1.0e-10
end

struct _R24BoxF{T}
    x::T
end
SciMLStructures.isscimlstructure(::_R24BoxF) = true
SciMLStructures.hasportion(::SciMLStructures.Tunable, ::_R24BoxF) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, b::_R24BoxF) = (
    [b.x], v -> v[1], false,
)

@testset "Concrete Dual and Complex{Dual} structured and sparse arrays" begin
    using SparseArrays: SparseMatrixCSC, SparseVector, nonzeros, nnz
    using SparseMatrixColorings

    # Zero-initialized sparse jac_prototype with SparseMatrixColorings
    df_smc = ForwardDiff.derivative(2.0) do x
        jp = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], zeros(typeof(x), 2))
        fn = NonlinearFunction{true}(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - 2 * p.a; nothing);
            jac_prototype = jp,
        )
        sol = solve(NonlinearProblem(fn, [1.5, 1.5], (a = x,)), NewtonRaphson())
        @test sol.retcode == SciMLBase.ReturnCode.Success
        return sum(sol.u)
    end
    @test df_smc ≈ 1 / (2 * sqrt(2.0)) + 0.5 atol = 1.0e-10

    # Zero-initialized sparse jac_prototype with analytic jac!
    df_jac = ForwardDiff.derivative(2.0) do x
        jp = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], zeros(typeof(x), 2))
        fn = NonlinearFunction{true}(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; du[2] = u[2]^2 - 2 * p.a; nothing);
            jac = (J, u, p) -> (nz = nonzeros(J); nz[1] = 2u[1]; nz[2] = 2u[2]; nothing),
            jac_prototype = jp,
        )
        return sum(solve(NonlinearProblem(fn, [1.5, 1.5], (a = x,)), NewtonRaphson()).u)
    end
    @test df_jac ≈ 1 / (2 * sqrt(2.0)) + 0.5 atol = 1.0e-10

    # SparseMatrixCSC and SparseVector with explicit stored zero Dual(0.0, 1.0)
    df_sp_zero = ForwardDiff.derivative(0.0) do x
        Sp = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], [x, 2.0 + x])
        prob = NonlinearProblem{false}((u, p) -> u .^ 2 .- (1.0 .+ nonzeros(p)), [1.5, 1.5], Sp)
        return sum(solve(prob, NewtonRaphson()).u)
    end
    @test df_sp_zero ≈ 0.5 + 1 / (2 * sqrt(3.0)) atol = 1.0e-10

    df_sv_zero = ForwardDiff.derivative(0.0) do x
        sv = SparseVector(2, [1, 2], [x, 2.0 + x])
        prob = NonlinearProblem{false}((u, p) -> u .^ 2 .- (1.0 .+ nonzeros(p)), [1.5, 1.5], sv)
        return sum(solve(prob, NewtonRaphson()).u)
    end
    @test df_sv_zero ≈ 0.5 + 1 / (2 * sqrt(3.0)) atol = 1.0e-10

    # Wrapper type preservation on concrete Dual arrays
    for (mk, f_typed) in (
            (x -> Symmetric([x 0.2x; 0.0 2x], :U), (u, p::Symmetric) -> p * u .- [1.0, 2.0]),
            (x -> Hermitian([x 0.2x; 0.0 2x], :U), (u, p::Hermitian) -> p * u .- [1.0, 2.0]),
            (x -> adjoint([x 0.2x; 0.0 2x]), (u, p::Adjoint) -> p * u .- [1.0, 2.0]),
            (x -> transpose([x 0.2x; 0.0 2x]), (u, p::Transpose) -> p * u .- [1.0, 2.0]),
            (x -> UpperHessenberg([x 0.2x; 0.1x 2x]), (u, p::UpperHessenberg) -> p * u .- [1.0, 2.0]),
            (x -> UnitUpperTriangular([x 0.2x; 0.0 2x]), (u, p::UnitUpperTriangular) -> p * u .- [1.0, 2.0]),
            (x -> UnitLowerTriangular([x 0.0; 0.2x 2x]), (u, p::UnitLowerTriangular) -> p * u .- [1.0, 2.0]),
            (x -> SymTridiagonal([x, 2x], [0.2x]), (u, p::SymTridiagonal) -> p * u .- [1.0, 2.0]),
            (
                x -> Symmetric(SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], [x, 2x]), :U),
                (u, p::Symmetric{<:Any, <:SparseMatrixCSC}) -> p * u .- [1.0, 2.0],
            ),
        )
        dr = ForwardDiff.derivative(1.5) do x
            p = mk(x)
            sol = solve(NonlinearProblem{false}(f_typed, [1.0, 1.0], p), NewtonRaphson())
            return sol.u[1]
        end
        @test isfinite(dr)
    end

    # Complex{Dual} structured wrapper preservation
    T_c = typeof(ForwardDiff.Tag(:r24_cdual, Float64))
    dc1 = ForwardDiff.Dual{T_c}(2.0, 1.0)
    dc2 = ForwardDiff.Dual{T_c}(3.0, 0.5)
    dc3 = ForwardDiff.Dual{T_c}(0.2, 0.1)
    Hc = Hermitian([complex(dc1, zero(dc1)) complex(dc3, dc3); complex(zero(dc1), zero(dc1)) complex(dc2, zero(dc2))], :U)
    Hc_val = NonlinearSolveBase.nodual_value(Hc)
    @test Hc_val isa Hermitian{ComplexF64, Matrix{ComplexF64}}

    # BigFloat Dual structured matrices and sparse non-densification
    T_bf = ForwardDiff.Tag{typeof(identity), BigFloat}
    d1 = ForwardDiff.Dual{T_bf}(BigFloat(2.0), BigFloat(1.0))
    d2 = ForwardDiff.Dual{T_bf}(BigFloat(3.0), BigFloat(0.5))
    d3 = ForwardDiff.Dual{T_bf}(BigFloat(0.2), BigFloat(0.1))

    @test NonlinearSolveBase.nodual_value(Symmetric([d1 d3; d3 d2], :U)) isa Symmetric{BigFloat, Matrix{BigFloat}}
    @test NonlinearSolveBase.nodual_value(Hermitian([d1 d3; d3 d2], :U)) isa Hermitian{BigFloat, Matrix{BigFloat}}
    @test NonlinearSolveBase.nodual_value(SymTridiagonal([d1, d2], [d3])) isa SymTridiagonal{BigFloat, Vector{BigFloat}}
    S_bf = SparseMatrixCSC(
        50, 50, vcat([1, 2], fill(3, 49)), [1, 2],
        [ForwardDiff.Dual{T_bf}(BigFloat(0.0), BigFloat(1.0)), d1],
    )
    S_bf_val = NonlinearSolveBase.nodual_value(S_bf)
    @test S_bf_val isa SparseMatrixCSC{BigFloat, Int}
    @test nnz(S_bf_val) == 2
end

@testset "reinit! uplo flip, Hermitian/Symmetric mismatch, sparse Int32, and Dict Union widening" begin
    using SparseArrays: SparseMatrixCSC

    T = ForwardDiff.Tag{typeof(identity), Float64}
    d = ForwardDiff.Dual{T}(2.0, 1.0)

    # Bidiagonal :U -> :L reinit!
    pU = Bidiagonal([d, 2d], [0.5d], :U)
    cache = init(NonlinearProblem{false}((u, p) -> p * u .- [1.0, 2.0], [1.0, 1.0], pU), NewtonRaphson())
    solve!(cache)
    pL = Bidiagonal([3.0, 4.0], [1.0], :L)
    reinit!(cache; p = pL)
    sol2 = solve!(cache)
    ref2 = solve(NonlinearProblem{false}((u, p) -> p * u .- [1.0, 2.0], [1.0, 1.0], pL), NewtonRaphson())
    @test ForwardDiff.value.(sol2.u) ≈ ref2.u atol = 1.0e-10

    # Symmetric :U -> :L reinit!
    pSymU = Symmetric([d 0.5d; 99.0 2d], :U)
    cacheS = init(NonlinearProblem{false}((u, p) -> p * u .- [1.0, 2.0], [1.0, 1.0], pSymU), NewtonRaphson())
    solve!(cacheS)
    pSymL = Symmetric([3.0 999.0; 0.5 4.0], :L)
    reinit!(cacheS; p = pSymL)
    solS2 = solve!(cacheS)
    refS2 = solve(NonlinearProblem{false}((u, p) -> p * u .- [1.0, 2.0], [1.0, 1.0], pSymL), NewtonRaphson())
    @test ForwardDiff.value.(solS2.u) ≈ refS2.u atol = 1.0e-10

    # Hermitian :U -> :L reinit!
    pHermU = Hermitian([d 0.5d; 99.0 2d], :U)
    cacheH = init(NonlinearProblem{false}((u, p) -> p * u .- [1.0, 2.0], [1.0, 1.0], pHermU), NewtonRaphson())
    solve!(cacheH)
    pHermL = Hermitian([3.0 999.0; 0.5 4.0], :L)
    reinit!(cacheH; p = pHermL)
    solH2 = solve!(cacheH)
    refH2 = solve(NonlinearProblem{false}((u, p) -> p * u .- [1.0, 2.0], [1.0, 1.0], pHermL), NewtonRaphson())
    @test ForwardDiff.value.(solH2.u) ≈ refH2.u atol = 1.0e-10

    # Symmetric <- complex Hermitian must throw MethodError instead of dropping conjugation
    p1 = Symmetric([Complex(d, zero(d)) Complex(0.5d, 0.2d); Complex(0.0, 0.0) Complex(2d, zero(d))], :U)
    cacheC = init(NonlinearProblem{false}((u, p) -> real.(p * u) .- [1.0, 2.0], [1.0, 1.0], p1), NewtonRaphson())
    solve!(cacheC)
    p2 = Hermitian([Complex(3.0, 0.0) Complex(0.5, 0.2); Complex(999.0, 999.0) Complex(4.0, 0.0)], :U)
    @test_throws MethodError reinit!(cacheC; p = p2)

    # SparseMatrixCSC{Dual, Int32} reinit! with SparseMatrixCSC{Float64, Int64}
    Sp32 = SparseMatrixCSC(2, 2, Int32[1, 2, 3], Int32[1, 2], [d, 2d])
    c_sp32 = init(NonlinearProblem{false}((u, p) -> p * u .- [1.0, 2.0], [1.0, 1.0], Sp32), NewtonRaphson())
    solve!(c_sp32)
    Sp64 = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], [4.0, 5.0])
    reinit!(c_sp32; p = Sp64)
    sol_sp32 = solve!(c_sp32)
    @test ForwardDiff.value.(sol_sp32.u) ≈ [0.25, 0.4] atol = 1.0e-10

    # Dict Union{Int, BoxF} keeps :idx as Int instead of promoting to Float64/Dual
    d_box = Dict{Symbol, Union{Int, _R24BoxF{typeof(d)}}}(:idx => 1, :val => _R24BoxF(d))
    sol_box = solve(
        NonlinearProblem{false}((u, p) -> [u[p[:idx]]^2 - p[:val]], [1.5], d_box),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_box.u[1]) ≈ sqrt(2.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_box.u[1], 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
end

@testset "BigFloat nested AD, unorderable init tags, and Integer preservation on reinit!" begin
    # 1. Nested BigFloat AD with Dual u0 (full-rank and rank-deficient)
    bf_val = ForwardDiff.derivative(big"2.0") do x
        ForwardDiff.derivative(x) do y
            prob = NonlinearProblem{false}((u, p) -> u .^ 2 .- p, SA[y, y], SA[y, y])
            return first(solve(prob, SimpleNewtonRaphson()).u)
        end
    end
    @test bf_val isa BigFloat
    @test bf_val ≈ -1 / (4 * big"2.0"^(3 // 2)) atol = big"1e-30"

    bf_rd = ForwardDiff.derivative(big"2.0") do a
        ForwardDiff.derivative(big"3.0") do b
            prob = NonlinearProblem{false}(
                (u, p) -> SA[u[1] - p.a * p.b], SA[a + 2b, a * b], (; a, b),
            )
            return solve(prob, SimpleNewtonRaphson()).u[2]
        end
    end
    @test bf_rd isa BigFloat
    @test bf_rd ≈ big"1.0" atol = big"1e-30"

    # 2. init + solve! with mutually unorderable u0 and p Dual tags
    Tag1 = typeof(ForwardDiff.Tag(:repro2_u0_r25, Float64))
    D1 = ForwardDiff.Dual{Tag1, Float64, 1}
    Dsym1 = ForwardDiff.Dual{:repro2_p_r25, Float64, 1}
    Dsym2 = ForwardDiff.Dual{:repro2_u0_sym_r25, Float64, 1}

    for (u0_t, p_t) in (
            ([D1(1.0, ForwardDiff.Partials((1.0,)))], [Dsym1(2.0, ForwardDiff.Partials((1.0,)))]),
            ([Dsym2(1.0, ForwardDiff.Partials((1.0,)))], [D1(2.0, ForwardDiff.Partials((1.0,)))]),
            ([Dsym2(1.0, ForwardDiff.Partials((1.0,)))], [Dsym1(2.0, ForwardDiff.Partials((1.0,)))]),
        )
        prob_u = NonlinearProblem((u, p) -> u .- p, u0_t, p_t)
        sol_ref = solve(prob_u, NewtonRaphson())
        cache_u = init(prob_u, NewtonRaphson())
        sol_c = solve!(cache_u)
        @test sol_c.u == sol_ref.u
    end

    # 3. Integer preservation in Dict and Vector on reinit!
    Tag3 = typeof(ForwardDiff.Tag(:repro3_r25, Float64))
    D3 = ForwardDiff.Dual{Tag3, Float64, 1}
    d3(x) = D3(x, ForwardDiff.Partials((1.0,)))

    for p0 in (
            Dict{Symbol, Union{Int, D3}}(:idx => 1, :val => d3(2.0)),
            Dict{Symbol, Any}(:idx => 1, :val => d3(2.0)),
        )
        prob_d = NonlinearProblem((u, p) -> [u[get(p, :idx2, p[:idx])]^2 - p[:val]], [1.5], p0)
        cache_d = init(prob_d, NewtonRaphson())
        solve!(cache_d)
        p1 = Dict{Symbol, Union{Int, Float64}}(:idx => 1, :idx2 => 1, :val => 4.0)
        reinit!(cache_d; p = p1)
        sol_d = solve!(cache_d)
        @test cache_d.values_p[:idx2] === 1
        @test ForwardDiff.value(sol_d.u[1]) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(sol_d.u[1], 1) ≈ 0.0 atol = 1.0e-10
    end

    prob_v = NonlinearProblem((u, p) -> [u[p[end]]^2 - p[1]], [1.5], Any[d3(2.0), 1])
    cache_v = init(prob_v, NewtonRaphson())
    solve!(cache_v)
    reinit!(cache_v; p = Union{Int, Float64}[4.0, 99.0, 1])
    sol_v = solve!(cache_v)
    @test cache_v.values_p[end] === 1
    @test ForwardDiff.value(sol_v.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_v.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # 4. Adjoint of Vector reinitialized with 1×n Matrix
    p_av = adjoint([d3(2.0), d3(3.0)])
    c_av = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], p_av), NewtonRaphson())
    solve!(c_av)
    reinit!(c_av; p = [4.0 5.0])
    sol_av = solve!(c_av)
    @test ForwardDiff.value(sol_av.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_av.u[1], 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Bounded Matrix NonlinearProblem and Matrix NLLS AD" begin
    # 1. OOP bounded NonlinearProblem with Matrix u0 (interior and active bounds)
    d_oop_int = ForwardDiff.derivative(4.0) do a
        prob = NonlinearProblem{false}(
            (u, p) -> u .^ 2 .- p, [1.5 1.5; 1.5 1.5], a;
            lb = zeros(2, 2), ub = fill(5.0, 2, 2),
        )
        return solve(prob, TrustRegion()).u
    end
    @test d_oop_int ≈ fill(0.25, 2, 2) atol = 1.0e-8

    d_oop_act = ForwardDiff.derivative(4.0) do a
        prob = NonlinearProblem{false}(
            (u, p) -> u .^ 2 .- p, [1.5 1.5; 1.5 1.5], a;
            lb = [0.0 0.0; 0.0 0.0], ub = [1.0 5.0; 5.0 5.0],
        )
        return solve(prob, TrustRegion()).u
    end
    @test d_oop_act[1, 1] ≈ 0.0 atol = 1.0e-8
    @test d_oop_act[1, 2] ≈ 0.25 atol = 1.0e-8
    @test d_oop_act[2, 1] ≈ 0.25 atol = 1.0e-8
    @test d_oop_act[2, 2] ≈ 0.25 atol = 1.0e-8

    # 2. IIP bounded NonlinearProblem with Matrix u0
    d_iip_int = ForwardDiff.derivative(4.0) do a
        prob = NonlinearProblem{true}(
            (du, u, p) -> (du .= u .^ 2 .- p; nothing), [1.5 1.5; 1.5 1.5], a;
            lb = zeros(2, 2), ub = fill(5.0, 2, 2),
        )
        return solve(prob, TrustRegion()).u
    end
    @test d_iip_int ≈ fill(0.25, 2, 2) atol = 1.0e-8

    # 3. IIP bounded NonlinearProblem with Matrix u0 and analytic jac
    d_iip_jac = ForwardDiff.derivative(4.0) do a
        nf = NonlinearFunction{true}(
            (du, u, p) -> (du .= u .^ 2 .- p; nothing);
            jac = (J, u, p) -> (J .= Diagonal(2 .* vec(u)); nothing),
        )
        prob = NonlinearProblem(
            nf, [1.5 1.5; 1.5 1.5], a;
            lb = zeros(2, 2), ub = fill(5.0, 2, 2),
        )
        return solve(prob, TrustRegion()).u
    end
    @test d_iip_jac ≈ fill(0.25, 2, 2) atol = 1.0e-8

    # 4. OOP and IIP Matrix NonlinearLeastSquaresProblem with structured Dual p
    d_nlls_oop = ForwardDiff.derivative(4.0) do a
        prob = NonlinearLeastSquaresProblem{false}(
            (u, p) -> u .^ 2 .- p.a, [1.5 1.5; 1.5 1.5], (; a),
        )
        return solve(prob, GaussNewton()).u
    end
    @test d_nlls_oop ≈ fill(0.25, 2, 2) atol = 1.0e-8

    d_nlls_iip = ForwardDiff.derivative(4.0) do a
        prob = NonlinearLeastSquaresProblem{true}(
            (du, u, p) -> (du .= u .^ 2 .- p.a; nothing), [1.5 1.5; 1.5 1.5], (; a),
        )
        return solve(prob, GaussNewton()).u
    end
    @test d_nlls_iip ≈ fill(0.25, 2, 2) atol = 1.0e-8
end

@testset "Set/Dict Dual keys, InitialFailure u0 tangents, dual_solution, and array memo" begin
    # P0-2 (a): Set([x]) inside NamedTuple p
    d_set_nt = ForwardDiff.derivative(2.0) do x
        prob = NonlinearProblem{false}(
            (u, p) -> [u[1] - p.a - sum(p.s)], [1.0], (; a = x, s = Set([x]))
        )
        return only(solve(prob, NewtonRaphson()).u)
    end
    @test d_set_nt isa Float64
    @test d_set_nt ≈ 2.0 atol = 1.0e-10

    # P0-2 (b): Set([x]) captured in closure + NamedTuple Dual p
    d_set_cl = ForwardDiff.derivative(2.0) do x
        s = Set([x])
        prob = NonlinearProblem{false}((u, p) -> [u[1] - p.a - sum(s)], [1.0], (; a = x))
        return only(solve(prob, NewtonRaphson()).u)
    end
    @test d_set_cl isa Float64
    @test d_set_cl ≈ 2.0 atol = 1.0e-10

    # P0-2 (c): Dict(x => x) and Base.ImmutableDict(x => x)
    d_dict_k = ForwardDiff.derivative(2.0) do x
        prob = NonlinearProblem{false}(
            (u, p) -> [u[1] - sum(k + v for (k, v) in p)], [1.0], Dict(x => x)
        )
        return only(solve(prob, NewtonRaphson()).u)
    end
    @test d_dict_k isa Float64
    @test d_dict_k ≈ 2.0 atol = 1.0e-10

    d_idict_k = ForwardDiff.derivative(2.0) do x
        prob = NonlinearProblem{false}(
            (u, p) -> [u[1] - sum(k + v for (k, v) in p)], [1.0], Base.ImmutableDict(x => x)
        )
        return only(solve(prob, NewtonRaphson()).u)
    end
    @test d_idict_k isa Float64
    @test d_idict_k ≈ 2.0 atol = 1.0e-10

    # P1-1: InitialFailure preserves u0 tangents across solve, init+solve!, and developer API
    D_if = ForwardDiff.Dual{ForwardDiff.Tag{:r27_initfail, Float64}, Float64, 1}
    d_if(x) = D_if(x, ForwardDiff.Partials((1.0,)))
    initprob = NonlinearProblem{false}((v, p) -> v .^ 2 .+ 1.0, [1.0], 0.0)
    data = SciMLBase.OverrideInitData(initprob, nothing, nothing, nothing)
    fn = NonlinearFunction{false}((u, p) -> u .- p.a; initialization_data = data)
    prob_if = NonlinearProblem(fn, [d_if(1.0)], (; a = d_if(2.0)))
    s1 = solve(prob_if, NewtonRaphson())
    s2 = solve!(init(prob_if, NewtonRaphson()))
    @test s1.retcode == SciMLBase.ReturnCode.InitialFailure
    @test s2.retcode == SciMLBase.ReturnCode.InitialFailure
    @test s1.u == s2.u
    @test ForwardDiff.partials(only(s1.u), 1) == 1.0
    @test ForwardDiff.partials(only(s2.u), 1) == 1.0
    sol_api, part_api = NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(
        prob_if, NewtonRaphson()
    )
    @test sol_api.retcode == SciMLBase.ReturnCode.InitialFailure
    @test only(part_api) == ForwardDiff.Partials((1.0,))

    # P2-1: nonlinearsolve_dual_solution accepts structured p
    D_ds = ForwardDiff.Dual{ForwardDiff.Tag{:r27_dualsol, Float64}, Float64, 1}
    prob_ds = NonlinearProblem{false}(
        (u, p) -> [u[1]^2 - p.a[1]], [1.5], (; a = [D_ds(4.0, ForwardDiff.Partials((1.0,)))])
    )
    sol_ds, part_ds = NonlinearSolveBase.nonlinearsolve_forwarddiff_solve(
        prob_ds, NewtonRaphson()
    )
    du_ds = NonlinearSolveBase.nonlinearsolve_dual_solution(sol_ds.u, part_ds, prob_ds.p)
    @test ForwardDiff.value(only(du_ds)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(du_ds), 1) ≈ 0.25 atol = 1.0e-10

    # P2-2: _lift_to_dual_p_body memoizes mutable numeric arrays on reinit!
    v0 = [D_ds(4.0, ForwardDiff.Partials((1.0,)))]
    prob_m = NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1][1]], [1.5], (v0, v0))
    cache_m = init(prob_m, NewtonRaphson())
    solve!(cache_m)
    v1 = [9.0]
    reinit!(cache_m; p = (v1, v1))
    @test cache_m.p[1] === cache_m.p[2]
    @test cache_m.values_p[1] === cache_m.values_p[2]
end

@testset "Mixed ArrayPartition, Complex{Dual} SimpleNewtonRaphson, and preconditioned InitialFailure" begin
    # P1-1: mixed-eltype ArrayPartition leaf map pass-through
    AP = NonlinearSolveBase.RecursiveArrayTools.ArrayPartition
    d_ap = ForwardDiff.Dual{ForwardDiff.Tag{:r28_ap, Float64}, Float64, 1}(
        2.0, ForwardDiff.Partials((1.0,))
    )
    ap = AP([d_ap], [3.0])
    ap_nodual = NonlinearSolveBase.nodual_value(ap)
    @test ap_nodual == AP([2.0], [3.0])

    d_ap_nl = ForwardDiff.derivative(2.0) do x
        p = AP([x], [3.0])
        return solve(
            NonlinearProblem((u, p) -> [u[1]^2 - p.x[1][1] - p.x[2][1]], [2.0], p),
            NewtonRaphson(),
        ).u[1]
    end
    @test d_ap_nl ≈ 1 / (2 * sqrt(5.0)) atol = 1.0e-10

    s_ap_iv = solve(
        IntervalNonlinearProblem((t, p) -> t^2 - p.x[1][1] - p.x[2][1], (0.0, 5.0), ap),
        Brent(),
    )
    @test ForwardDiff.value(s_ap_iv.u) ≈ sqrt(5.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_ap_iv.u, 1) ≈ 1 / (2 * sqrt(5.0)) atol = 1.0e-10

    dc_ap = Complex(d_ap, zero(d_ap))
    s_ap_c = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - real(p.x[1][1]) - real(p.x[2][1])],
            [2.0],
            AP([dc_ap], [3.0 + 0im]),
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(s_ap_c.u[1]) ≈ sqrt(5.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_ap_c.u[1], 1) ≈ 1 / (2 * sqrt(5.0)) atol = 1.0e-10

    ap_mix_c = AP([dc_ap], [d_ap])
    @test NonlinearSolveBase.nodual_value(ap_mix_c) == AP([2.0 + 0im], [2.0])

    # P1-3: SimpleNewtonRaphson(autodiff = AutoFiniteDiff()) with real u0 and Complex{Dual} p
    d_c = ForwardDiff.Dual{ForwardDiff.Tag{:r28_c, Float64}, Float64, 1}(
        2.0, ForwardDiff.Partials((1.0,))
    )
    dc = Complex(d_c, zero(d_c))
    prob_c = NonlinearProblem((u, p) -> u^2 - p, 1.0, dc)
    sol_c = solve(prob_c, SimpleNewtonRaphson(; autodiff = NonlinearSolveBase.ADTypes.AutoFiniteDiff()))
    @test sol_c.retcode == SciMLBase.ReturnCode.Success
    @test ForwardDiff.value(real(sol_c.u)) ≈ sqrt(2.0) atol = 1.0e-8
    @test ForwardDiff.value(imag(sol_c.u)) ≈ 0.0 atol = 1.0e-8
    @test ForwardDiff.partials(real(sol_c.u), 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-8
    @test ForwardDiff.partials(imag(sol_c.u), 1) ≈ 0.0 atol = 1.0e-8

    # P2-1: InitialFailure with precondition evaluates preconditioned residual
    initprob_p = NonlinearProblem((u, _) -> [u[1]^2 + 1.0], [1.0])
    data_p = SciMLBase.OverrideInitData(initprob_p, nothing, nothing, nothing)
    fn_p = NonlinearFunction((u, p) -> [u[1]^2 - p.a]; initialization_data = data_p)
    pre_p(fu, u, p) = 10.0 .* fu
    s_primal_p = solve(
        NonlinearProblem(fn_p, [1.0], (; a = 2.0)),
        NewtonRaphson(); precondition = pre_p, maxiters = 5,
    )
    s_dual_p = solve(
        NonlinearProblem(fn_p, [1.0], (; a = d_c)),
        NewtonRaphson(); precondition = pre_p, maxiters = 5,
    )
    @test s_primal_p.retcode == SciMLBase.ReturnCode.InitialFailure
    @test s_dual_p.retcode == SciMLBase.ReturnCode.InitialFailure
    @test s_primal_p.resid ≈ [-10.0] atol = 1.0e-10
    @test s_dual_p.resid ≈ s_primal_p.resid atol = 1.0e-10
end

@testset "Wrapped sparse/structured arrays, AbstractRange, and UniformScaling" begin
    using SparseArrays: sparsevec
    # P1-1: SubArray / ReshapedArray / PermutedDimsArray over Union{Float64, Dual} sparse/structured arrays
    d_sv = ForwardDiff.derivative(4.0) do x
        S = sparse([1], [1], Union{Float64, typeof(x)}[x], 2, 2)
        prob = NonlinearProblem{false}((u, p) -> [u[1]^2 - p.v[1]], [1.5], (; v = view(S, :, 1)))
        return solve(prob, NewtonRaphson()).u[1]
    end
    @test d_sv ≈ 0.25 atol = 1.0e-10

    d_sr = ForwardDiff.derivative(4.0) do x
        S = sparse([1], [1], Union{Float64, typeof(x)}[x], 2, 2)
        prob = NonlinearProblem{false}((u, p) -> [u[1]^2 - p.r[1]], [1.5], (; r = reshape(S, 4)))
        return solve(prob, NewtonRaphson()).u[1]
    end
    @test d_sr ≈ 0.25 atol = 1.0e-10

    d_sp = ForwardDiff.derivative(4.0) do x
        S = sparse([1], [1], Union{Float64, typeof(x)}[x], 2, 2)
        prob = NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p.p[1, 1]], [1.5], (; p = PermutedDimsArray(S, (2, 1)))
        )
        return solve(prob, NewtonRaphson()).u[1]
    end
    @test d_sp ≈ 0.25 atol = 1.0e-10

    d_dv = ForwardDiff.derivative(4.0) do x
        D = Diagonal(Union{Float64, typeof(x)}[x, 2.0])
        prob = NonlinearProblem{false}((u, p) -> [u[1]^2 - p.v[1]], [1.5], (; v = view(D, :, 1)))
        return solve(prob, NewtonRaphson()).u[1]
    end
    @test d_dv ≈ 0.25 atol = 1.0e-10

    d_uv = ForwardDiff.derivative(4.0) do x
        U = UpperTriangular(Union{Float64, typeof(x)}[x 1.0; 0.0 2.0])
        prob = NonlinearProblem{false}((u, p) -> [u[1]^2 - p.v[1]], [1.5], (; v = view(U, :, 1)))
        return solve(prob, NewtonRaphson()).u[1]
    end
    @test d_uv ≈ 0.25 atol = 1.0e-10

    d_svv = ForwardDiff.derivative(4.0) do x
        sv = sparsevec([1], Union{Float64, typeof(x)}[x], 2)
        prob = NonlinearProblem{false}((u, p) -> [u[1]^2 - p.v[1]], [1.5], (; v = view(sv, 1:2)))
        return solve(prob, NewtonRaphson()).u[1]
    end
    @test d_svv ≈ 0.25 atol = 1.0e-10

    # P1-1: concrete sparse wrappers preserve type and avoid O(m*n) allocation
    D_sp = ForwardDiff.Dual{ForwardDiff.Tag{:r29_sp, Float64}, Float64, 1}
    S_big = sparse([1], [1], [D_sp(4.0, ForwardDiff.Partials((1.0,)))], 2000, 2000)
    for w in (PermutedDimsArray(S_big, (2, 1)), reshape(S_big, :), view(S_big, :, :))
        w_out = NonlinearSolveBase.nodual_value(w)
        @test typeof(w_out) <: typeof(w).name.wrapper
        @test @allocated(NonlinearSolveBase.nodual_value(w)) < 100_000
    end

    # P1-2: AbstractRange parameters stay ranges and lift cleanly on reinit!
    for mk in (x -> range(x, x + 4.0; length = 5), x -> LinRange(x, x + 4.0, 5))
        dr = ForwardDiff.derivative(1.0) do x
            prob = NonlinearProblem{false}(
                (u, p) -> [u[1]^2 - step(p.r) - first(p.r)], [1.5], (; r = mk(x))
            )
            return solve(prob, NewtonRaphson()).u[1]
        end
        @test dr ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
    end

    T_rng = ForwardDiff.Tag{:r29_rng, Float64}
    d_rng(x, p = 1.0) = ForwardDiff.Dual{T_rng}(x, p)
    prob_ur = NonlinearProblem{false}(
        (u, p) -> [u[1]^2 - p.r[1] - p.r[end]], [2.0], (; r = d_rng(1.0):d_rng(5.0))
    )
    cache_ur = init(prob_ur, NewtonRaphson())
    solve!(cache_ur)
    reinit!(cache_ur; p = (; r = 2.0:6.0))
    sol_ur = solve!(cache_ur)
    @test ForwardDiff.value(sol_ur.u[1]) ≈ sqrt(8.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_ur.u[1], 1) ≈ 0.0 atol = 1.0e-10

    prob_sr = NonlinearProblem{false}(
        (u, p) -> [u[1]^2 - p.r[1] - p.r[end]], [2.0], (; r = d_rng(1.0):d_rng(0.5, 0.0):d_rng(5.0))
    )
    cache_sr = init(prob_sr, NewtonRaphson())
    solve!(cache_sr)
    reinit!(cache_sr; p = (; r = 2.0:0.5:6.0))
    sol_sr = solve!(cache_sr)
    @test ForwardDiff.value(sol_sr.u[1]) ≈ sqrt(8.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_sr.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # P2-2: UniformScaling{<:Dual} stripped and lifted cleanly
    d_us = ForwardDiff.derivative(4.0) do x
        prob = NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (p.M * ones(1))[1]], [1.5], (; M = x * I)
        )
        return solve(prob, Broyden()).u[1]
    end
    @test d_us ≈ 0.25 atol = 1.0e-10
end

@testset "StepRange stripping, mixed StepRangeLen, and Union container reinit!" begin
    # P0-1: StepRange with Dual endpoints/steps
    d_sr_flat = ForwardDiff.derivative(1.0) do x
        return solve(NonlinearProblem{false}((u, p) -> u .- sum(p), [1.0], 0:x:4), NewtonRaphson()).u[1]
    end
    @test d_sr_flat ≈ 10.0 atol = 1.0e-10

    d_sr_struct = ForwardDiff.derivative(1.0) do x
        return solve(
            NonlinearProblem{false}((u, p) -> u .- sum(p.r), [1.0], (; r = x:1:5)),
            NewtonRaphson(),
        ).u[1]
    end
    @test d_sr_struct ≈ 5.0 atol = 1.0e-10

    d_sr_iv = ForwardDiff.derivative(1.0) do x
        return solve(
            IntervalNonlinearProblem{false}((u, p) -> u - sum(p), (0.0, 20.0), 0:x:4),
            Brent(),
        ).u
    end
    @test d_sr_iv ≈ 10.0 atol = 1.0e-10

    # P1-1: mixed Float64/Dual StepRangeLen reinit!
    d_mix = ForwardDiff.Dual{ForwardDiff.Tag{:r30_rng, Float64}, Float64, 1}(
        1.0, ForwardDiff.Partials((1.0,))
    )
    c_m1 = init(
        NonlinearProblem{false}((u, p) -> u .- sum(p), [1.0], StepRangeLen(0.0, d_mix, 5)),
        NewtonRaphson(),
    )
    solve!(c_m1)
    reinit!(c_m1, [1.0]; p = StepRangeLen(0.0, 2.0, 5))
    s_m1 = solve!(c_m1)
    @test ForwardDiff.value(s_m1.u[1]) ≈ 20.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_m1.u[1], 1) ≈ 0.0 atol = 1.0e-10

    reinit!(c_m1, [1.0]; p = 0.0:2.0:8.0)
    s_m1b = solve!(c_m1)
    @test ForwardDiff.value(s_m1b.u[1]) ≈ 20.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_m1b.u[1], 1) ≈ 0.0 atol = 1.0e-10

    c_m2 = init(
        NonlinearProblem{false}((u, p) -> u .- sum(p), [1.0], StepRangeLen(d_mix, 0.5, 5)),
        NewtonRaphson(),
    )
    solve!(c_m2)
    reinit!(c_m2, [1.0]; p = StepRangeLen(2.0, 0.5, 5))
    s_m2 = solve!(c_m2)
    @test ForwardDiff.value(s_m2.u[1]) ≈ 15.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_m2.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # P1-2: Union-typed numeric containers on reinit!
    d_u = ForwardDiff.Dual{ForwardDiff.Tag{:r30_u, Float64}, Float64, 1}(
        2.0, ForwardDiff.Partials((1.0,))
    )
    p1 = Union{Int, typeof(d_u)}[2, d_u]
    c1 = init(NonlinearProblem{false}((u, p) -> u .- p[1] * p[2], [1.0], p1), NewtonRaphson())
    solve!(c1)
    reinit!(c1, [1.0]; p = Union{Int, Float64}[2, 4.0])
    s1 = solve!(c1)
    @test ForwardDiff.value(s1.u[1]) ≈ 8.0 atol = 1.0e-10
    @test ForwardDiff.partials(s1.u[1], 1) ≈ 0.0 atol = 1.0e-10

    Tx = typeof(ForwardDiff.Tag(:r30_tx, Float64))
    Ty = typeof(ForwardDiff.Tag(:r30_ty, ForwardDiff.Dual{Tx, Float64, 1}))
    dx = ForwardDiff.Dual{Tx}(2.0, 1.0)
    dxy = dx * ForwardDiff.Dual{Ty}(3.0, 1.0)
    c2 = init(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- p[1], [1.5], Union{Float64, typeof(dxy)}[dxy]),
        NewtonRaphson(),
    )
    solve!(c2)
    reinit!(c2, [1.5]; p = [dx + 1.0])
    s2 = solve!(c2)
    @test ForwardDiff.value(ForwardDiff.value(s2.u[1])) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(s2.u[1]), 1) ≈ 1 / (2 * sqrt(3.0)) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s2.u[1], 1)) ≈ 0.0 atol = 1.0e-10

    p3 = (; x = d_u, dict = Dict{Symbol, Union{Int, typeof(d_u)}}(:n => 1))
    c3 = init(
        NonlinearProblem{false}(
            (u, p) -> u .- p.x .- get(p.dict, :a, p.dict[:n]), [1.0], p3
        ),
        NewtonRaphson(),
    )
    solve!(c3)
    reinit!(c3, [1.0]; p = (; x = 3.0, dict = Dict{Symbol, Union{Int, Float64}}(:n => 1, :a => 2.5)))
    s3 = solve!(c3)
    @test ForwardDiff.value(s3.u[1]) ≈ 5.5 atol = 1.0e-10
    @test ForwardDiff.partials(s3.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # Empty Union-eltype Vector and ImmutableDict templates
    c4 = init(
        NonlinearProblem{false}(
            (u, p) -> u .- p.x .- (isempty(p.v) ? 0.0 : p.v[1]),
            [1.0],
            (; x = d_u, v = Union{Int, typeof(d_u)}[]),
        ),
        NewtonRaphson(),
    )
    solve!(c4)
    reinit!(c4, [1.0]; p = (; x = 3.0, v = Union{Int, Float64}[2.5]))
    s4 = solve!(c4)
    @test ForwardDiff.value(s4.u[1]) ≈ 5.5 atol = 1.0e-10
    @test ForwardDiff.partials(s4.u[1], 1) ≈ 0.0 atol = 1.0e-10
end

@testset "Range truncation, UnionAll _strip_type, and non-Number Union reinit!" begin
    # P0-1: StepRange truncation during RetagDual and reinit!
    der_nl = ForwardDiff.derivative(0.7) do x
        return solve(NonlinearProblem{false}((u, p) -> u - sum(p), 1.0, 0:x:5), NewtonRaphson()).u
    end
    der_iv = ForwardDiff.derivative(0.7) do x
        return solve(
            IntervalNonlinearProblem{false}((u, p) -> u - sum(p), (0.0, 30.0), 0:x:5), Brent()
        ).u
    end
    der_ref = ForwardDiff.derivative(x -> sum(0:x:5), 0.7)
    @test der_nl ≈ der_ref atol = 1.0e-10
    @test der_iv ≈ der_ref atol = 1.0e-10

    d_sr = ForwardDiff.Dual{ForwardDiff.Tag{:r31_sr, Float64}, Float64, 1}(
        0.5, ForwardDiff.Partials((1.0,))
    )
    c_sr = init(NonlinearProblem{false}((u, p) -> u - sum(p), 1.0, 0:d_sr:2), NewtonRaphson())
    solve!(c_sr)
    for r_new in (0.0:0.1:0.3, 1.0:0.3:1.9, 1.9:-0.3:1.0)
        reinit!(c_sr; p = r_new)
        s = solve!(c_sr)
        @test ForwardDiff.value(s.u) ≈ sum(r_new) atol = 1.0e-10
        @test ForwardDiff.partials(s.u, 1) ≈ 0.0 atol = 1.0e-10
    end
    c_sr_idx = init(NonlinearProblem{false}((u, p) -> u - p[4], 1.0, 0:d_sr:2), NewtonRaphson())
    solve!(c_sr_idx)
    reinit!(c_sr_idx; p = 1.0:0.3:1.9)
    s_idx = solve!(c_sr_idx)
    @test ForwardDiff.value(s_idx.u) ≈ 1.9 atol = 1.0e-10
    @test ForwardDiff.partials(s_idx.u, 1) ≈ 0.0 atol = 1.0e-10
    # P1-3 case 2: 1-element range with step == 0
    reinit!(c_sr; p = range(2.0, 2.0; length = 1))
    s_1el = solve!(c_sr)
    @test ForwardDiff.value(s_1el.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_1el.u, 1) ≈ 0.0 atol = 1.0e-10

    # P0-2: UnitRange truncation during StripDual, RetagDual, and reinit!
    d_ur = ForwardDiff.Dual{ForwardDiff.Tag{:r31_ur, Float64}, Float64, 1}(
        0.1, ForwardDiff.Partials((1.0,))
    )
    r_ur = UnitRange(d_ur, d_ur + 4.5)
    sol_ur = solve(NonlinearProblem{false}((u, p) -> u - sum(p), 1.0, r_ur), NewtonRaphson())
    @test ForwardDiff.value(sol_ur.u) ≈ 10.5 atol = 1.0e-10
    @test ForwardDiff.partials(sol_ur.u, 1) ≈ 5.0 atol = 1.0e-10
    der_ur = ForwardDiff.derivative(0.1) do x
        return solve(
            NonlinearProblem{false}((u, p) -> u - sum(p), 1.0, UnitRange(x, x + 4.5)),
            NewtonRaphson(),
        ).u
    end
    @test der_ur ≈ 5.0 atol = 1.0e-10
    c_ur = init(
        NonlinearProblem{false}((u, p) -> u - sum(p), 1.0, UnitRange(d_ur, d_ur + 3.0)),
        NewtonRaphson(),
    )
    solve!(c_ur)
    reinit!(c_ur; p = 0.1:4.5)
    s_ur = solve!(c_ur)
    @test ForwardDiff.value(s_ur.u) ≈ 10.5 atol = 1.0e-10
    @test ForwardDiff.partials(s_ur.u, 1) ≈ 0.0 atol = 1.0e-10
    # P1-3 case 1: UnitRange reinit! rejects non-unit step
    @test_throws ArgumentError reinit!(c_ur; p = 2.0:0.5:4.0)

    # P1-1: UnionAll container element/value types preserved by _strip_type
    d_ua = ForwardDiff.Dual{ForwardDiff.Tag{:r31_ua, Float64}, Float64, 1}(
        4.0, ForwardDiff.Partials((1.0,))
    )
    v_c = Complex[Complex(d_ua, zero(d_ua))]
    @test NonlinearSolveBase.nodual_value(v_c) isa Vector{Complex}
    s_vc = solve(
        NonlinearProblem{false}(
            (u, p::AbstractVector{<:Complex}) -> u^2 - real(p[1]), 1.0, v_c
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(s_vc.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_vc.u, 1) ≈ 0.25 atol = 1.0e-10

    dct_c = Dict{Symbol, Complex}(:a => Complex(d_ua, zero(d_ua)))
    @test NonlinearSolveBase.nodual_value(dct_c) isa Dict{Symbol, Complex}
    s_dc = solve(
        NonlinearProblem{false}(
            (u, p::AbstractDict{Symbol, Complex}) -> u^2 - real(p[:a]), 1.0, dct_c
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(s_dc.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_dc.u, 1) ≈ 0.25 atol = 1.0e-10

    v_nt = NamedTuple{(:a,)}[(; a = d_ua)]
    @test NonlinearSolveBase.nodual_value(v_nt) isa Vector{NamedTuple{(:a,)}}
    s_nt = solve(
        NonlinearProblem{false}(
            (u, p::Vector{NamedTuple{(:a,)}}) -> u^2 - p[1].a, 1.0, v_nt
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(s_nt.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_nt.u, 1) ≈ 0.25 atol = 1.0e-10

    # P1-2: Union with non-Number Dual branch on reinit!
    d_uv = ForwardDiff.Dual{ForwardDiff.Tag{:r31_uv, Float64}, Float64, 1}(
        2.0, ForwardDiff.Partials((1.0,))
    )
    p0_d = (; a = d_uv, extra = Dict{Symbol, Union{Float64, Vector{typeof(d_uv)}}}(:k => 1.0))
    c_ud = init(
        NonlinearProblem{false}(
            (u, p) -> u^2 - p.a - (haskey(p.extra, :v) ? sum(p.extra[:v]) : 0.0), 2.0, p0_d
        ),
        NewtonRaphson(),
    )
    solve!(c_ud)
    reinit!(c_ud; p = (; a = 2.0, extra = Dict{Symbol, Any}(:v => [7.0])))
    s_ud = solve!(c_ud)
    @test ForwardDiff.value(s_ud.u) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_ud.u, 1) ≈ 0.0 atol = 1.0e-10

    p0_v = (; a = d_uv, extra = Union{Float64, Vector{typeof(d_uv)}}[1.0])
    c_uv = init(
        NonlinearProblem{false}(
            (u, p) -> u^2 - p.a - (p.extra[1] isa AbstractVector ? sum(p.extra[1]) : p.extra[1]),
            2.0,
            p0_v,
        ),
        NewtonRaphson(),
    )
    solve!(c_uv)
    reinit!(c_uv; p = (; a = 2.0, extra = Any[[3.0, 4.0]]))
    s_uv = solve!(c_uv)
    @test ForwardDiff.value(s_uv.u) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_uv.u, 1) ≈ 0.0 atol = 1.0e-10
end

struct _R32MetaVec{T, M} <: AbstractVector{T}
    data::Vector{T}
    meta::M
end
Base.size(v::_R32MetaVec) = size(v.data)
Base.getindex(v::_R32MetaVec, i::Int) = v.data[i]

@testset "UnionAll Dict/Array _strip_type, Union NamedTuple/container reinit!, and custom Array meta" begin
    T1 = typeof(ForwardDiff.Tag(:r32_t1, Float64))
    D1 = ForwardDiff.Dual{T1, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))

    # P0-1: non-cyclic Dict with UnionAll valtype
    p_d = Dict{Symbol, Union{D1, Dict}}(
        :a => d1(3.0, 1.0), :sub => Dict(:b => d1(1.0, 1.0))
    )
    s_d = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[:a] - p[:sub][:b]], [2.0], p_d),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(s_d.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_d.u[1], 1) ≈ 0.5 atol = 1.0e-10

    # P1-2: UnionAll Vector{<:Dual} in cyclic container
    vc = Vector{Union{Vector{<:ForwardDiff.Dual}, Vector{Any}}}(undef, 2)
    vc[1] = [d1(4.0, 1.0)]
    vc[2] = Any[vc]
    vc_stripped = NonlinearSolveBase.nodual_value(vc)
    @test vc_stripped[1] == [4.0]
    @test vc_stripped[2][1] === vc_stripped

    # P1-3: NamedTuple with Union field types on reinit!
    NT_u = NamedTuple{(:a, :b), Tuple{Union{Nothing, D1}, D1}}
    f_nt(u, p) = [u[1]^2 - (p.a === nothing ? p.b : p.a + p.b)]
    c_nt1 = init(
        NonlinearProblem{false}(f_nt, [2.0], NT_u((d1(3.0, 1.0), d1(1.0, 0.0)))),
        NewtonRaphson(),
    )
    solve!(c_nt1)
    reinit!(c_nt1; p = (; a = nothing, b = 9.0))
    s_nt1 = solve!(c_nt1)
    @test ForwardDiff.value(s_nt1.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_nt1.u[1], 1) ≈ 0.0 atol = 1.0e-10

    c_nt2 = init(
        NonlinearProblem{false}(f_nt, [2.0], NT_u((nothing, d1(4.0, 1.0)))),
        NewtonRaphson(),
    )
    solve!(c_nt2)
    reinit!(c_nt2; p = (; a = 5.0, b = 4.0))
    s_nt2 = solve!(c_nt2)
    @test ForwardDiff.value(s_nt2.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_nt2.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # P1-4: disambiguating multiple non-Number Union branches on reinit!
    p1 = Dict{Symbol, Union{Vector{D1}, Vector{Vector{D1}}}}(:a => [d1(4.0, 1.0)])
    f1(u, p) = [u[1]^2 - (first(values(p))[1] isa AbstractVector ? first(values(p))[1][1] : first(values(p))[1])]
    c1 = init(NonlinearProblem{false}(f1, [2.0], p1), NewtonRaphson())
    solve!(c1)
    reinit!(c1; p = Dict(:b => [[9.0]]))
    s1 = solve!(c1)
    @test ForwardDiff.value(s1.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s1.u[1], 1) ≈ 0.0 atol = 1.0e-10

    p2 = Dict{Symbol, Union{D1, Vector{Int}, Vector{D1}}}(:a => d1(4.0, 1.0))
    c2 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (haskey(p, :b) ? sum(p[:b]) : p[:a])], [2.0], p2
        ),
        NewtonRaphson(),
    )
    solve!(c2)
    reinit!(c2; p = Dict(:a => 4.0, :b => [3.5, 5.5]))
    s2 = solve!(c2)
    @test ForwardDiff.value(s2.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s2.u[1], 1) ≈ 0.0 atol = 1.0e-10

    p3 = Dict{Symbol, Union{D1, Dict{Int, Float64}, Dict{Symbol, D1}}}(:a => d1(4.0, 1.0))
    c3 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (haskey(p, :b) ? p[:b][:x] : p[:a])], [2.0], p3
        ),
        NewtonRaphson(),
    )
    solve!(c3)
    reinit!(c3; p = Dict(:a => 4.0, :b => Dict(:x => 9.0)))
    s3 = solve!(c3)
    @test ForwardDiff.value(s3.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s3.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # P1-5: custom AbstractArray subtype with Dual metadata field
    d_mv = ForwardDiff.derivative(3.0) do x
        return solve(
            IntervalNonlinearProblem{false}(
                (u, p) -> u^2 - p[1] - p.meta, (0.0, 5.0), _R32MetaVec([1.0], x)
            ),
            Brent(),
        ).u
    end
    @test d_mv ≈ 0.25 atol = 1.0e-10

    d_mv2 = ForwardDiff.derivative(2.0) do x
        mv = _R32MetaVec([1.0], x)
        return only(
            solve(
                NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a - mv.meta], [1.5], (; a = x)),
                NewtonRaphson(),
            ).u,
        )
    end
    @test d_mv2 ≈ 0.5 atol = 1.0e-10
end

struct _R33SciMLVec{T, M} <: AbstractVector{T}
    data::Vector{T}
    meta::M
end
Base.size(v::_R33SciMLVec) = size(v.data)
Base.getindex(v::_R33SciMLVec, i::Int) = v.data[i]
SciMLStructures.isscimlstructure(::_R33SciMLVec) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, v::_R33SciMLVec) =
    v.data, d -> _R33SciMLVec(d, v.meta), true
SciMLStructures.replace(::SciMLStructures.Tunable, v::_R33SciMLVec, d) =
    _R33SciMLVec(d, v.meta)
SciMLStructures.canonicalize(::SciMLStructures.Constants, v::_R33SciMLVec) =
    v.meta, m -> _R33SciMLVec(v.data, m), true
SciMLStructures.replace(::SciMLStructures.Constants, v::_R33SciMLVec, m) =
    _R33SciMLVec(v.data, m)

struct _R33MetaVec{T, M} <: AbstractVector{T}
    data::Vector{T}
    meta::M
end
Base.size(v::_R33MetaVec) = size(v.data)
Base.getindex(v::_R33MetaVec, i::Int) = v.data[i]

struct _R33SciMLDict{K, V, M} <: AbstractDict{K, V}
    d::Dict{K, V}
    meta::M
end
Base.iterate(m::_R33SciMLDict, s...) = iterate(m.d, s...)
Base.length(m::_R33SciMLDict) = length(m.d)
Base.getindex(m::_R33SciMLDict, k) = m.d[k]
Base.haskey(m::_R33SciMLDict, k) = haskey(m.d, k)
Base.get(m::_R33SciMLDict, k, default) = get(m.d, k, default)
SciMLStructures.isscimlstructure(::_R33SciMLDict) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, m::_R33SciMLDict) =
    m.d, d -> _R33SciMLDict(d, m.meta), true
SciMLStructures.replace(::SciMLStructures.Tunable, m::_R33SciMLDict, d) =
    _R33SciMLDict(d, m.meta)
SciMLStructures.canonicalize(::SciMLStructures.Constants, m::_R33SciMLDict) =
    m.meta, mt -> _R33SciMLDict(m.d, mt), true
SciMLStructures.replace(::SciMLStructures.Constants, m::_R33SciMLDict, mt) =
    _R33SciMLDict(m.d, mt)

struct _R33MetaDict{K, V} <: AbstractDict{K, V}
    d::Dict{K, V}
    meta::Any
end
Base.iterate(m::_R33MetaDict, s...) = iterate(m.d, s...)
Base.length(m::_R33MetaDict) = length(m.d)
Base.getindex(m::_R33MetaDict, k) = m.d[k]
Base.haskey(m::_R33MetaDict, k) = haskey(m.d, k)
Base.get(m::_R33MetaDict, k, default) = get(m.d, k, default)

@testset "R33: UnionAll NamedTuple, custom wrappers, Memory, Union reinit, singular SMatrix" begin
    T1 = typeof(ForwardDiff.Tag(:r33, Float64))
    D1 = ForwardDiff.Dual{T1, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))

    # P0-2: UnionAll NamedTuple with TypeVar names
    v_nt = Vector{NamedTuple{K, Tuple{D1}} where {K}}([(; a = d1(4.0))])
    v_nt_s = NonlinearSolveBase.nodual_value(v_nt)
    @test v_nt_s[1].a === 4.0
    sol_nt = solve(
        NonlinearProblem{false}((u, p) -> u^2 - first(p[1]), 1.0, v_nt), NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_nt.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_nt.u, 1) ≈ 0.25 atol = 1.0e-10

    T_nt = NamedTuple{K, Tuple{D1}} where {K}
    dct_c = Dict{Symbol, Union{T_nt, Dict}}(:a => (; x = d1(4.0)))
    dct_c[:self] = dct_c
    dct_cs = NonlinearSolveBase.nodual_value(dct_c)
    @test dct_cs[:a].x === 4.0
    @test dct_cs[:self] === dct_cs

    # P0-3: Custom AbstractArray / AbstractDict wrappers (SciMLStructures and plain)
    d_sv = ForwardDiff.derivative(3.0) do x
        sv = _R33SciMLVec([x], 2x)
        return only(
            solve(
                NonlinearProblem{false}(
                    (u, p) -> [u[1]^2 - p[1] - p.meta], [2.0], sv,
                ),
                NewtonRaphson(),
            ).u,
        )
    end
    @test d_sv ≈ 0.5 atol = 1.0e-10

    c_sv = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1] - p.meta], [2.0], _R33SciMLVec([d1(3.0)], d1(6.0)),
        ),
        NewtonRaphson(),
    )
    solve!(c_sv)
    SciMLBase.reinit!(c_sv; p = _R33SciMLVec([4.0], 12.0))
    sol_sv = solve!(c_sv)
    @test ForwardDiff.value(only(sol_sv.u)) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_sv.u), 1) == 0.0

    d_mv = ForwardDiff.derivative(3.0) do x
        mv = _R33MetaVec([x], 2x)
        return only(
            solve(
                NonlinearProblem{false}(
                    (u, p) -> [u[1]^2 - p[1] - p.meta], [2.0], mv,
                ),
                NewtonRaphson(),
            ).u,
        )
    end
    @test d_mv ≈ 0.5 atol = 1.0e-10

    d_mv_c = ForwardDiff.derivative(3.0) do x
        mv = _R33MetaVec([Complex(x, zero(x))], 2x)
        return real(
            only(
                solve(
                    NonlinearProblem{false}(
                        (u, p) -> [u[1]^2 - real(p[1]) - p.meta], [2.0], mv,
                    ),
                    NewtonRaphson(),
                ).u,
            ),
        )
    end
    @test d_mv_c ≈ 0.5 atol = 1.0e-10

    d_mv_b = ForwardDiff.derivative(3.0) do x
        return solve(
            IntervalNonlinearProblem{false}(
                (u, p) -> u^2 - p[1] - p.meta, (0.0, 5.0), _R33MetaVec([x], 2x),
            ),
            Brent(),
        ).u
    end
    @test d_mv_b ≈ 0.5 atol = 1.0e-10

    d_sd = ForwardDiff.derivative(3.0) do x
        sd = _R33SciMLDict(Dict(:a => x), 2x)
        return only(
            solve(
                NonlinearProblem{false}(
                    (u, p) -> [u[1]^2 - p[:a] - p.meta], [2.0], sd,
                ),
                NewtonRaphson(),
            ).u,
        )
    end
    @test d_sd ≈ 0.5 atol = 1.0e-10

    c_sd = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[:a] - p.meta],
            [2.0],
            _R33SciMLDict(Dict(:a => d1(3.0)), d1(6.0)),
        ),
        NewtonRaphson(),
    )
    solve!(c_sd)
    SciMLBase.reinit!(c_sd; p = _R33SciMLDict(Dict(:a => 4.0), 12.0))
    sol_sd = solve!(c_sd)
    @test ForwardDiff.value(only(sol_sd.u)) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_sd.u), 1) == 0.0

    d_md = ForwardDiff.derivative(3.0) do x
        md = _R33MetaDict(Dict(:a => x), 2x)
        return only(
            solve(
                NonlinearProblem{false}(
                    (u, p) -> [u[1]^2 - p[:a] - p.meta], [2.0], md,
                ),
                NewtonRaphson(),
            ).u,
        )
    end
    @test d_md ≈ 0.5 atol = 1.0e-10

    # P0-4: GenericMemory{Any} and custom AbstractDict meta::Any
    @static if isdefined(Base, :GenericMemory)
        m = Memory{Any}(undef, 1)
        m[1] = d1(4.0)
        @test NonlinearSolveBase.nodual_value(m)[1] === 4.0
        d_mem_b = ForwardDiff.derivative(4.0) do x
            mx = Memory{Any}(undef, 1)
            mx[1] = x
            return solve(
                IntervalNonlinearProblem{false}((u, p) -> u^2 - p[1], (0.0, 5.0), mx),
                Brent(),
            ).u
        end
        @test d_mem_b ≈ 0.25 atol = 1.0e-10
        d_mem_cap = ForwardDiff.derivative(2.0) do x
            mc = Memory{Any}(undef, 1)
            mc[1] = x
            return only(
                solve(
                    NonlinearProblem{false}(
                        (u, p) -> [u[1]^2 - p.a - mc[1]], [x], (; a = x),
                    ),
                    NewtonRaphson(),
                ).u,
            )
        end
        @test d_mem_cap ≈ 0.5 atol = 1.0e-10
    end

    d_md_b = ForwardDiff.derivative(3.0) do x
        return solve(
            IntervalNonlinearProblem{false}(
                (u, p) -> u^2 - p[:a] - p.meta,
                (0.0, 5.0),
                _R33MetaDict(Dict(:a => 1.0), x),
            ),
            Brent(),
        ).u
    end
    @test d_md_b ≈ 0.25 atol = 1.0e-10

    d_md_cap = ForwardDiff.derivative(2.0) do x
        md = _R33MetaDict(Dict(:a => 1.0), x)
        return only(
            solve(
                NonlinearProblem{false}(
                    (u, p) -> [u[1]^2 - p.a - md.meta], [x], (; a = x),
                ),
                NewtonRaphson(),
            ).u,
        )
    end
    @test d_md_cap ≈ 0.5 atol = 1.0e-10

    # P1-1: Union container branches with Complex{Dual} target / nested Unions
    NT_c = NamedTuple{(:a, :b), Tuple{Union{Complex{D1}, String}, D1}}
    c_nt = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (p.a isa Number ? real(p.a) : 0.0) - p.b],
            [2.0],
            NT_c(("hi", d1(4.0))),
        ),
        NewtonRaphson(),
    )
    solve!(c_nt)
    SciMLBase.reinit!(c_nt; p = (; a = 5.0, b = 4.0))
    sol_u1 = solve!(c_nt)
    @test ForwardDiff.value(only(sol_u1.u)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_u1.u), 1) == 0.0

    p0_u2 = Dict{Symbol, Union{Complex{D1}, Vector{D1}}}(:a => [d1(4.0)])
    c_d_u2 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (haskey(p, :b) ? real(p[:b]) : p[:a][1])],
            [2.0],
            p0_u2,
        ),
        NewtonRaphson(),
    )
    solve!(c_d_u2)
    SciMLBase.reinit!(c_d_u2; p = Dict(:a => [4.0], :b => 9.0))
    sol_u2 = solve!(c_d_u2)
    @test ForwardDiff.value(only(sol_u2.u)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_u2.u), 1) == 0.0

    p1_u3 = Dict{Symbol, Union{D1, Vector{Union{D1, String}}}}(:a => d1(4.0))
    c_u3 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (haskey(p, :b) ? p[:b][1] : p[:a])], [2.0], p1_u3,
        ),
        NewtonRaphson(),
    )
    solve!(c_u3)
    SciMLBase.reinit!(c_u3; p = Dict(:a => 4.0, :b => [9.0]))
    sol_u3 = solve!(c_u3)
    @test ForwardDiff.value(only(sol_u3.u)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_u3.u), 1) == 0.0

    p2_u4 = Dict{Symbol, Union{D1, Dict{Symbol, Union{D1, String}}}}(:a => d1(4.0))
    c_u4 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (haskey(p, :b) ? p[:b][:x] : p[:a])], [2.0], p2_u4,
        ),
        NewtonRaphson(),
    )
    solve!(c_u4)
    SciMLBase.reinit!(c_u4; p = Dict(:a => 4.0, :b => Dict(:x => 9.0)))
    sol_u4 = solve!(c_u4)
    @test ForwardDiff.value(only(sol_u4.u)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_u4.u), 1) == 0.0

    p3_u5 = Dict{Symbol, Union{D1, Tuple{Union{D1, String}, D1}}}(:a => d1(4.0))
    c_u5 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (haskey(p, :b) ? p[:b][1] + p[:b][2] : p[:a])],
            [2.0],
            p3_u5,
        ),
        NewtonRaphson(),
    )
    solve!(c_u5)
    SciMLBase.reinit!(c_u5; p = Dict(:a => 4.0, :b => (5.0, 4.0)))
    sol_u5 = solve!(c_u5)
    @test ForwardDiff.value(only(sol_u5.u)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(only(sol_u5.u), 1) == 0.0

    # P2-1: Singular SMatrix{Dual} / SMatrix{BigFloat} sensitivity solve
    Ds = ForwardDiff.Dual{ForwardDiff.Tag{:r33s, Float64}, Float64, 1}
    ds = Ds(2.0, ForwardDiff.Partials((1.0,)))
    zs = NonlinearSolveBase.implicit_sensitivity_solve(SA[ds ds; ds ds], SA[one(ds); one(ds)])
    @test all(z -> isapprox(ForwardDiff.value(z), 0.25; atol = 1.0e-10), zs)
    @test all(z -> isapprox(ForwardDiff.partials(z, 1), -0.125; atol = 1.0e-10), zs)

    a_s = Ds(2.0, ForwardDiff.Partials((1.0,)))
    b_s = Ds(2.0, ForwardDiff.Partials((2.0,)))
    zs2 = NonlinearSolveBase.implicit_sensitivity_solve(
        SA[a_s b_s; a_s b_s], SA[one(a_s); one(a_s)],
    )
    @test all(z -> isapprox(ForwardDiff.value(z), 0.25; atol = 1.0e-10), zs2)
    @test ForwardDiff.partials(zs2[1], 1) ≈ -0.25 atol = 1.0e-10
    @test ForwardDiff.partials(zs2[2], 1) ≈ -0.125 atol = 1.0e-10

    db = BigFloat(2)
    zb = NonlinearSolveBase.implicit_sensitivity_solve(SA[db db; db db], SA[one(db); one(db)])
    @test all(z -> isapprox(z, BigFloat(1) / 4; atol = BigFloat("1e-60")), zb)
end

@testset "R34: VectorOfArray/DiffEqArray, ArrayPartition, SubArray, mixed/MMatrix sensitivity, lift_subarray" begin
    RAT = NonlinearSolveBase.RecursiveArrayTools
    D = ForwardDiff.Dual{typeof(ForwardDiff.Tag(:r34, Float64)), Float64, 1}
    d(x, dx = 1.0) = D(x, ForwardDiff.Partials((dx,)))

    # P0-1: 2D+ AbstractArray with default SciMLStructures fallback (VectorOfArray, DiffEqArray)
    va = RAT.VectorOfArray([[d(2.0)], [d(1.0)]])
    va_s = NonlinearSolveBase.nodual_value(va)
    @test va_s isa RAT.VectorOfArray
    @test va_s[1, 1] === 2.0
    @test va_s[1, 2] === 1.0

    u_exact = [cbrt(2.0)]
    du_va = ForwardDiff.derivative(2.0) do x
        p = RAT.VectorOfArray([[x], [1.0]])
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1]^3 - p.u[1][1]], u_exact, p), Broyden(),
        ).u[1]
    end
    @test du_va ≈ 1 / (3 * cbrt(2.0)^2) atol = 1.0e-10

    da = RAT.DiffEqArray([[d(2.0)], [d(3.0)]], [0.0, 1.0])
    da_s = NonlinearSolveBase.nodual_value(da)
    @test da_s === da

    FDExt = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    va_l = FDExt._lift_to_dual_p(va, RAT.VectorOfArray([[4.0], [5.0]]))
    @test va_l isa RAT.VectorOfArray
    @test ForwardDiff.value(va_l[1, 1]) === 4.0
    @test ForwardDiff.value(va_l[1, 2]) === 5.0
    @test ForwardDiff.partials(va_l[1, 1], 1) == 0.0

    # P0-2: ArrayPartition stripping, Broyden exact root, and mixed-eltype reinit! lifting
    ap_same = RAT.ArrayPartition([d(3.0)], [d(1.0)])
    ap_mix = RAT.ArrayPartition([d(3.0)], [1.0])
    @test NonlinearSolveBase.nodual_value(ap_same) == RAT.ArrayPartition([3.0], [1.0])
    @test NonlinearSolveBase.nodual_value(ap_mix) == RAT.ArrayPartition([3.0], [1.0])
    du_ap = ForwardDiff.derivative(2.0) do x
        return solve(
            NonlinearProblem{false}(
                (u, p) -> [u[1]^3 - p.x[1][1]], u_exact, RAT.ArrayPartition([x], [x]),
            ),
            Broyden(),
        ).u[1]
    end
    @test du_ap ≈ 1 / (3 * cbrt(2.0)^2) atol = 1.0e-10
    ap_l = FDExt._lift_to_dual_p(ap_same, RAT.ArrayPartition([4.0], [2.0]))
    @test ap_l == RAT.ArrayPartition([d(4.0, 0.0)], [d(2.0, 0.0)])
    ap_mix_l = FDExt._lift_to_dual_p(ap_mix, RAT.ArrayPartition([4.0], [2.0]))
    @test ap_mix_l isa RAT.ArrayPartition
    @test ap_mix_l.x[1] == [d(4.0, 0.0)]
    @test ap_mix_l.x[2] == [2.0] && eltype(ap_mix_l.x[2]) === Float64

    # P0-3: SubArray with Any / Union / Tuple element types and out-of-view tag mismatch
    for v in (
            view(Any[d(3.0)], 1:1),
            view(Union{Float64, D}[d(3.0)], 1:1),
            view([(d(3.0), 1.0)], 1:1),
        )
        vs = NonlinearSolveBase.nodual_value(v)
        @test vs[1] == (v[1] isa Tuple ? (3.0, 1.0) : 3.0)
    end
    du_sub = ForwardDiff.derivative(2.0) do x
        v = view(Union{Float64, typeof(x)}[x], 1:1)
        return solve(NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], u_exact, v), Broyden()).u[1]
    end
    @test du_sub ≈ 1 / (3 * cbrt(2.0)^2) atol = 1.0e-10

    D_other = ForwardDiff.Dual{typeof(ForwardDiff.Tag(:r34_other, Float64)), Float64, 1}
    v_mixed = view(Any[d(3.0), D_other(5.0, ForwardDiff.Partials((1.0,)))], 1:1)
    @test NonlinearSolveBase.nodual_value(v_mixed)[1] === 3.0

    # P1-2: mixed Float64 / BigFloat singular SMatrix and 4x4 singular MMatrix{BigFloat}
    z_mix = NonlinearSolveBase.implicit_sensitivity_solve(
        SMatrix{2, 2, Float64}(1, 2, 2, 4), SVector{2, BigFloat}(1, 2),
    )
    @test z_mix isa SVector{2, BigFloat}
    @test isapprox(z_mix, SVector{2, BigFloat}(BigFloat(1) / 5, BigFloat(2) / 5); atol = BigFloat("1e-60"))

    z_mm = NonlinearSolveBase.implicit_sensitivity_solve(
        MMatrix{4, 4, BigFloat}([1 2 0 0; 2 4 0 0; 0 0 1 0; 0 0 0 1]),
        MVector{4, BigFloat}([1, 2, 3, 4]),
    )
    @test z_mm isa MVector{4, BigFloat}
    @test isapprox(
        z_mm,
        MVector{4, BigFloat}([BigFloat(1) / 5, BigFloat(2) / 5, BigFloat(3), BigFloat(4)]);
        atol = BigFloat("1e-60"),
    )

    # P2-1: _lift_subarray when parent(template) is a larger StaticArray
    sv_sub = view(SA[d(3.0), d(4.0), d(5.0)], 1:2)
    c_sub = init(
        NonlinearProblem{false}((u, p) -> u .^ 3 .+ u .- p, [1.0, 1.0], sv_sub), Broyden(),
    )
    solve!(c_sub)
    SciMLBase.reinit!(c_sub; p = [2.0, 3.0])
    sol_sub = solve!(c_sub)
    @test sol_sub.retcode == SciMLBase.ReturnCode.Success
    @test ForwardDiff.value(sol_sub.u[1])^3 + ForwardDiff.value(sol_sub.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(sol_sub.u[2])^3 + ForwardDiff.value(sol_sub.u[2]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sub.u[1], 1) == 0.0
    @test ForwardDiff.partials(sol_sub.u[2], 1) == 0.0
end

mutable struct _R35CyclicSciMLRev{T}
    self::Any
    vals::Vector{T}
end
SciMLStructures.isscimlstructure(::_R35CyclicSciMLRev) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::_R35CyclicSciMLRev) =
    (s.self, v -> _R35CyclicSciMLRev(v, s.vals), true)
SciMLStructures.replace(::SciMLStructures.Tunable, s::_R35CyclicSciMLRev, v) =
    _R35CyclicSciMLRev(v, s.vals)
SciMLStructures.canonicalize(::SciMLStructures.Discrete, s::_R35CyclicSciMLRev) =
    (s.vals, v -> _R35CyclicSciMLRev(s.self, v), true)
SciMLStructures.replace(::SciMLStructures.Discrete, s::_R35CyclicSciMLRev, v) =
    _R35CyclicSciMLRev(s.self, v)

struct _R35CustomAnyVec <: AbstractVector{Any}
    vals::Vector{Any}
end
Base.size(v::_R35CustomAnyVec) = size(v.vals)
Base.getindex(v::_R35CustomAnyVec, i::Int) = v.vals[i]

struct _R35TwoFieldAnyVec <: AbstractVector{Any}
    x::Any
    meta::Any
end
Base.size(::_R35TwoFieldAnyVec) = (1,)
Base.getindex(v::_R35TwoFieldAnyVec, i::Int) = v.x

struct _R35PackedMetaVec{T} <: AbstractVector{T}
    store::Tuple{Vector{T}, T}
end
Base.size(v::_R35PackedMetaVec) = size(v.store[1])
Base.getindex(v::_R35PackedMetaVec, i::Int) = v.store[1][i]

@testset "R35: Cyclic SciMLStructures, SubArray Retag/nested/cyclic, lift_subarray, custom wrappers" begin
    struct _R35Tag1 end
    struct _R35Tag2 end
    DR1 = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R35Tag1(), Float64)), Float64, 1}
    DR2 = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R35Tag2(), Float64)), Float64, 1}
    dr1(x) = DR1(x, ForwardDiff.Partials((1.0,)))
    dr2(x) = DR2(x, ForwardDiff.Partials((1.0,)))

    # P0-1(b): reversed-portion cyclic SciMLStructures stripping
    p_rev = _R35CyclicSciMLRev(nothing, [dr1(2.0)])
    p_rev.self = p_rev
    p_rev_s = NonlinearSolveBase.nodual_value(p_rev)
    @test p_rev_s.self === p_rev_s
    @test p_rev_s isa _R35CyclicSciMLRev{Float64}
    @test p_rev_s.vals == [2.0]

    # P0-2(a)-(d): SubArray out-of-view tag / chunk / nested / cyclic
    u_exact = [cbrt(2.0)]
    d_exact = 1 / (3 * cbrt(2.0)^2)
    v1 = view(Any[dr1(2.0), dr2(5.0)], 1:1)
    s1 = solve(NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], u_exact, v1), Broyden())
    @test ForwardDiff.value(s1.u[1]) ≈ cbrt(2.0) atol = 1.0e-10
    @test ForwardDiff.partials(s1.u[1], 1) ≈ d_exact atol = 1.0e-10

    T1 = typeof(ForwardDiff.Tag(_R35Tag1(), Float64))
    v2 = view(
        Any[
            ForwardDiff.Dual{T1}(2.0, ForwardDiff.Partials((1.0,))),
            ForwardDiff.Dual{T1}(5.0, ForwardDiff.Partials((1.0, 2.0))),
        ],
        1:1,
    )
    s2 = solve(NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], u_exact, v2), Broyden())
    @test ForwardDiff.value(s2.u[1]) ≈ cbrt(2.0) atol = 1.0e-10
    @test ForwardDiff.partials(s2.u[1], 1) ≈ d_exact atol = 1.0e-10

    d_nested = ForwardDiff.derivative(5.0) do outer
        return ForwardDiff.derivative(2.0) do inner
            v = view(Any[inner, outer], 1:1)
            return solve(
                NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], u_exact, v), Broyden(),
            ).u[1]
        end
    end
    @test d_nested ≈ 0.0 atol = 1.0e-10

    a_cyc = Any[nothing, dr2(5.0)]
    vc = view(a_cyc, 1:1)
    a_cyc[1] = (vc, dr1(2.0))
    vc_s = NonlinearSolveBase.nodual_value(vc)
    @test vc_s[1][2] === 2.0
    @test vc_s[1][1] === vc_s

    # P1-1: _lift_subarray with shorter SubArray and Vector{Any}
    sv_sub = view(SA[dr1(3.0), dr1(4.0), dr1(5.0)], 1:2)
    c_sub = init(
        NonlinearProblem{false}((u, p) -> u .^ 3 .+ u .- p, [1.0, 1.0], sv_sub), Broyden(),
    )
    solve!(c_sub)
    SciMLBase.reinit!(c_sub; p = view([2.0, 3.0], 1:2))
    s_sub1 = solve!(c_sub)
    @test ForwardDiff.value(s_sub1.u[1])^3 + ForwardDiff.value(s_sub1.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_sub1.u[1], 1) == 0.0
    SciMLBase.reinit!(c_sub; p = Any[2.0, 3.0])
    s_sub2 = solve!(c_sub)
    @test ForwardDiff.value(s_sub2.u[1])^3 + ForwardDiff.value(s_sub2.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_sub2.u[1], 1) == 0.0

    # P1-2: custom 1-field and Any-typed AbstractVector wrappers stay intact
    d_cav = ForwardDiff.derivative(2.0) do x
        p = _R35CustomAnyVec(Any[x])
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1]^3 - p.vals[1]], [1.2], p),
            NewtonRaphson(),
        ).u[1]
    end
    @test d_cav ≈ d_exact atol = 1.0e-10

    d_tf = ForwardDiff.derivative(2.0) do x
        p = _R35TwoFieldAnyVec(x, 3x)
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1] - p.meta], [1.5], p),
            NewtonRaphson(),
        ).u[1]
    end
    @test d_tf ≈ 1 / 3 atol = 1.0e-10

    d_pmv = ForwardDiff.derivative(2.0) do x
        p = _R35PackedMetaVec(([x], 3x))
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1] - p.store[2]], [1.5], p),
            NewtonRaphson(),
        ).u[1]
    end
    @test d_pmv ≈ 1 / 3 atol = 1.0e-10

    # P2-1: reinit! with Dual p into Dual-bounds-only cache throws ArgumentError
    c_bnd = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - p[1]], [2.5], [1.0]; lb = [dr1(2.0)], ub = [10.0],
        ),
        NewtonRaphson(),
    )
    solve!(c_bnd)
    @test_throws ArgumentError SciMLBase.reinit!(c_bnd; p = [dr1(5.0)])
end

@testset "R36: SubArray shape/reinit, cyclic/StaticArray/CartesianIndex lift, empty StepRange, inner-tag reinit" begin
    struct _R36T1 end
    struct _R36T2 end
    D1 = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R36T1(), Float64)), Float64, 1}
    D2 = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R36T2(), Float64)), Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))
    d2(x, dx = 1.0) = D2(x, ForwardDiff.Partials((dx,)))
    FDExt = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P0-1: SubArray out-of-view transitions on reinit!
    v1 = view(Any[d1(2.0), d2(5.0)], 1:1)
    c1 = init(NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], [1.2], v1), Broyden())
    solve!(c1)
    for p_new in ([4.0], view([4.0], 1:1), view(Any[d1(4.0)], 1:1))
        SciMLBase.reinit!(c1; p = p_new)
        s = solve!(c1)
        @test ForwardDiff.value(s.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
        expected_dp = p_new isa AbstractArray{Any} ? 1 / (3 * cbrt(4.0)^2) : 0.0
        @test ForwardDiff.partials(s.u[1], 1) ≈ expected_dp atol = 1.0e-10
    end

    v2 = view(Any[d1(2.0)], 1:1)
    c2 = init(NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], [1.2], v2), Broyden())
    solve!(c2)
    SciMLBase.reinit!(c2; p = view(Any[d1(4.0), d2(5.0)], 1:1))
    s2 = solve!(c2)
    @test ForwardDiff.value(s2.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
    @test ForwardDiff.partials(s2.u[1], 1) ≈ 1 / (3 * cbrt(4.0)^2) atol = 1.0e-10

    M_s = Any[d1(2.0) d2(5.0); 1.0 2.0]
    c3 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], [1.2], view(M_s, 1, 1:1)),
        Broyden(),
    )
    solve!(c3)
    SciMLBase.reinit!(c3; p = [4.0])
    s3 = solve!(c3)
    @test ForwardDiff.value(s3.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
    @test ForwardDiff.partials(s3.u[1], 1) == 0.0

    # P0-2: cyclic SubArray with differing index types
    sa_t = Any[nothing]
    sv_t = view(sa_t, 1:1)
    sa_t[1] = (sv_t, d1(2.0))
    sa_p = Union{Tuple{Any, Float64}, Nothing}[nothing]
    sv_p = view(sa_p, :)
    sa_p[1] = (sv_p, 5.0)
    svl = FDExt._lift_to_dual_p(sv_t, sv_p)
    @test typeof(svl) === typeof(sv_t)
    @test svl[1][2] === d1(5.0, 0.0)
    @test svl[1][1] === svl

    # P1-3: SubArray over larger non-numeric StaticArray
    sv_tup = view(
        SVector{3, Tuple{D1, Float64}}((d1(2.0), 1.0), (d1(3.0), 2.0), (d1(4.0), 3.0)), 1:2,
    )
    ct1 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1][1], u[2]^3 - p[2][1]], [1.2, 1.5], sv_tup),
        Broyden(),
    )
    solve!(ct1)
    SciMLBase.reinit!(ct1; p = [(5.0, 1.0), (6.0, 2.0)])
    st1 = solve!(ct1)
    @test ForwardDiff.value(st1.u[1]) ≈ cbrt(5.0) atol = 1.0e-10
    @test ForwardDiff.value(st1.u[2]) ≈ cbrt(6.0) atol = 1.0e-10
    @test ForwardDiff.partials(st1.u[1], 1) == 0.0
    @test ForwardDiff.partials(st1.u[2], 1) == 0.0

    sv_any = view(
        SVector{3, Any}((d1(2.0), 1.0), (d1(3.0), 2.0), (d1(4.0), 3.0)), 1:2,
    )
    ct2 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1][1], u[2]^3 - p[2][1]], [1.2, 1.5], sv_any),
        Broyden(),
    )
    solve!(ct2)
    SciMLBase.reinit!(ct2; p = Any[(5.0, 1.0), (6.0, 2.0)])
    st2 = solve!(ct2)
    @test ForwardDiff.value(st2.u[1]) ≈ cbrt(5.0) atol = 1.0e-10
    @test ForwardDiff.value(st2.u[2]) ≈ cbrt(6.0) atol = 1.0e-10
    @test ForwardDiff.partials(st2.u[1], 1) == 0.0
    @test ForwardDiff.partials(st2.u[2], 1) == 0.0

    # P1-4: SubArray with CartesianIndex vector indices
    M_ci = [d1(2.0) d1(1.0); d1(1.0) d1(3.0)]
    sv_ci = view(M_ci, [CartesianIndex(1, 1), CartesianIndex(2, 2)])
    c_ci = init(NonlinearProblem{false}((u, p) -> u .^ 3 .- p, [1.2, 1.4], sv_ci), Broyden())
    solve!(c_ci)
    SciMLBase.reinit!(c_ci; p = [5.0, 6.0])
    s_ci = solve!(c_ci)
    @test ForwardDiff.value(s_ci.u[1]) ≈ cbrt(5.0) atol = 1.0e-10
    @test ForwardDiff.value(s_ci.u[2]) ≈ cbrt(6.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_ci.u[1], 1) == 0.0
    @test ForwardDiff.partials(s_ci.u[2], 1) == 0.0

    # P1-5: Empty zero-step range lifted into StepRange
    sr_t = StepRange{D1, D1}(d1(1.0), d1(0.5), d1(2.0))
    @test isempty(FDExt._lift_to_dual_p(sr_t, LinRange(1.0, 1.0, 0)))
    @test isempty(FDExt._lift_to_dual_p(sr_t, StepRangeLen(1.0, 0.0, 0)))

    # P1-6: reinit! outer-tag Dual p into inner-tag p / outer-tag lb cache
    struct _R36InTag end
    struct _R36OutTag end
    D_in = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R36InTag(), Float64)), Float64, 1}
    D_out = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R36OutTag(), D_in)), D_in, 1}
    d_in = D_in(1.0, ForwardDiff.Partials((1.0,)))
    d_out = D_out(
        D_in(2.0, ForwardDiff.Partials((0.0,))),
        ForwardDiff.Partials((D_in(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    prob_in = NonlinearProblem{false}(
        (u, p) -> [u[1] - p[1]], [3.0], [d_in]; lb = [d_out], ub = [10.0],
    )
    c_in = init(prob_in, BoundedTrustRegion())
    solve!(c_in)
    @test_throws ArgumentError SciMLBase.reinit!(c_in; p = [d_out])
end

@testset "R37: Interval jac, SubArray out-of-view/repeated/multidim/parent-type, nested StepRange, IdDict" begin
    FDExt = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P0-1: non-NewtonBracket bracketing solver ignores Dual-capturing jac
    let c_other = ForwardDiff.Dual{:r37_sym2}(1.0, 1.0)
        fn = IntervalNonlinearFunction{false}(
            (t, p) -> t^2 - p; jac = (t, p) -> 2t + 0 * c_other,
        )
        prob_iv = IntervalNonlinearProblem(fn, (0.0, 5.0), ForwardDiff.Dual{:r37_sym1}(2.0, 1.0))
        sol_iv = solve(prob_iv, Bisection())
        @test sol_iv.u isa ForwardDiff.Dual{:r37_sym1, Float64, 1}
        @test ForwardDiff.value(sol_iv.u) ≈ sqrt(2.0) atol = 1.0e-10
        @test ForwardDiff.partials(sol_iv.u, 1) ≈ 1 / (2 * sqrt(2.0)) atol = 1.0e-10
    end

    # P0-2: _lift_subarray ignores out-of-view parent elements
    ds1 = ForwardDiff.Dual{:r37_s1}(2.0, 1.0)
    ds2 = ForwardDiff.Dual{:r37_s2}(5.0, 1.0)
    c_a = init(
        NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], [1.2], view(Any[ds2, ds1], 2:2)),
        Broyden(),
    )
    solve!(c_a)
    SciMLBase.reinit!(c_a; p = view([4.0], 1:1))
    s_a = solve!(c_a)
    @test ForwardDiff.value(s_a.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_a.u[1], 1) == 0.0

    struct _R37T1 end
    struct _R37T2 end
    d1 = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R37T1(), Float64))}(2.0, 1.0)
    d2 = ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R37T2(), Float64))}(5.0, 1.0)
    c_b = init(
        NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], [1.2], view(Any[d2, d1], 2:2)),
        Broyden(),
    )
    solve!(c_b)
    SciMLBase.reinit!(c_b; p = view([4.0], 1:1))
    s_b = solve!(c_b)
    @test ForwardDiff.value(s_b.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_b.u[1], 1) == 0.0

    TT1 = typeof(ForwardDiff.Tag(_R37T1(), Float64))
    v_c = view(
        Any[
            ForwardDiff.Dual{TT1}(5.0, (1.0, 2.0)),
            ForwardDiff.Dual{TT1}(2.0, (1.0,)),
        ],
        2:2,
    )
    c_c = init(NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], [1.2], v_c), Broyden())
    solve!(c_c)
    SciMLBase.reinit!(c_c; p = view([4.0], 1:1))
    s_c = solve!(c_c)
    @test ForwardDiff.value(s_c.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_c.u[1], 1) == 0.0

    # P0-3: _lift_subarray larger StaticArray with repeated indices
    v_rep = view(SA[d1, d1 + 1.0, d1 + 2.0], [1, 1])
    c_rep = init(NonlinearProblem{false}((u, p) -> u .^ 3 .- p, [1.2, 1.2], v_rep), Broyden())
    solve!(c_rep)
    SciMLBase.reinit!(c_rep; p = [5.0, 6.0])
    s_rep = solve!(c_rep)
    @test ForwardDiff.value(s_rep.u[1]) ≈ cbrt(5.0) atol = 1.0e-10
    @test ForwardDiff.value(s_rep.u[2]) ≈ cbrt(6.0) atol = 1.0e-10

    # P0-4: StepRange{Dual} inside NamedTuple on reinit!
    D_sr = ForwardDiff.Dual{typeof(ForwardDiff.Tag(:r37_sr, Float64)), Float64, 1}
    d_sr(x, dx = 1.0) = D_sr(x, ForwardDiff.Partials((dx,)))
    sr = StepRange{D_sr, D_sr}(d_sr(0.0, 0.0), d_sr(0.5, 1.0), d_sr(2.0, 0.0))
    c_sr = init(
        NonlinearProblem{false}((u, p) -> [u[1] - p.r[4]], [2.0], (; r = sr)),
        NewtonRaphson(),
    )
    solve!(c_sr)
    SciMLBase.reinit!(c_sr; p = (; r = 1.0:0.3:1.9))
    s_sr = solve!(c_sr)
    @test ForwardDiff.value(s_sr.u[1]) ≈ 1.9 atol = 1.0e-10
    @test ForwardDiff.partials(s_sr.u[1], 1) == 0.0

    # P0-5: SubArray over SparseMatrixCSC{Any} with out-of-view unorderable Dual
    S_sp = SparseArrays.sparse([1, 2], [1, 1], Any[ds1, ds2], 2, 1)
    v_sp = view(S_sp, 1:1, 1)
    s_sp = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^3 + u[1] - p[1]], [0.5], v_sp), Broyden(),
    )
    @test ForwardDiff.value(s_sp.u[1]) ≈ 1.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_sp.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P1-1: multi-dimensional index arrays in _subarray_shape
    v_md1 = view([d1, d1 + 1.0], [1 2; 2 1])
    c_md1 = init(
        NonlinearProblem{false}((u, p) -> u .^ 3 .- p, [1.2 1.4; 1.4 1.2], v_md1), Broyden(),
    )
    solve!(c_md1)
    SciMLBase.reinit!(c_md1; p = [5.0 6.0; 6.0 5.0])
    s_md1 = solve!(c_md1)
    @test ForwardDiff.value.(s_md1.u) ≈ cbrt.([5.0 6.0; 6.0 5.0]) atol = 1.0e-10

    v_md2 = view(Any[ds1, ds2], [1 1; 1 1])
    s_md2 = solve(
        NonlinearProblem{false}((u, p) -> u .^ 3 .- p, [1.2 1.2; 1.2 1.2], v_md2), Broyden(),
    )
    @test ForwardDiff.value.(s_md2.u) ≈ fill(cbrt(2.0), 2, 2) atol = 1.0e-10
    @test ForwardDiff.partials.(s_md2.u, 1) ≈ fill(1 / (3 * cbrt(2.0)^2), 2, 2) atol = 1.0e-10

    M_md = [d1 d1 + 1.0; d1 + 2.0 d1 + 3.0]
    idx_md = [CartesianIndex(1, 1) CartesianIndex(1, 2); CartesianIndex(2, 1) CartesianIndex(2, 2)]
    c_md3 = init(
        NonlinearProblem{false}((u, p) -> u .^ 3 .- p, [1.2 1.4; 1.5 1.6], view(M_md, idx_md)),
        Broyden(),
    )
    solve!(c_md3)
    SciMLBase.reinit!(c_md3; p = [5.0 6.0; 7.0 8.0])
    s_md3 = solve!(c_md3)
    @test ForwardDiff.value.(s_md3.u) ≈ cbrt.([5.0 6.0; 7.0 8.0]) atol = 1.0e-10

    # P1-2: SubArray parent-type transitions (SVector <-> Vector) top-level & in NamedTuple
    v_pt0 = view(SVector{2, Any}(ds2, ds1), 2:2)
    c_pt0 = init(NonlinearProblem{false}((u, p) -> [u[1]^3 - p[1]], [1.2], v_pt0), Broyden())
    solve!(c_pt0)
    SciMLBase.reinit!(c_pt0; p = view(SVector{2, Any}(1.0, ForwardDiff.Dual{:r37_s1}(4.0, 1.0)), 2:2))
    s_pt0 = solve!(c_pt0)
    @test ForwardDiff.value(s_pt0.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_pt0.u[1], 1) ≈ 1 / (3 * cbrt(4.0)^2) atol = 1.0e-10

    v_pt1 = view(SVector{2, Any}(1.0, ds1), 2:2)
    c_pt1 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^3 - p.v[1]], [1.2], (; v = v_pt1)), Broyden(),
    )
    solve!(c_pt1)
    SciMLBase.reinit!(
        c_pt1; p = (; v = view(SVector{2, Any}(ds2, ForwardDiff.Dual{:r37_s1}(4.0, 1.0)), 2:2)),
    )
    s_pt1 = solve!(c_pt1)
    @test ForwardDiff.value(s_pt1.u[1]) ≈ cbrt(4.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_pt1.u[1], 1) ≈ 1 / (3 * cbrt(4.0)^2) atol = 1.0e-10

    # P2-1: _dual_type short-circuits Base.IdDict
    @test FDExt._dual_type(Base.IdDict{Symbol, Float64}) === Nothing
end

@testset "R38 regressions: open-scalar unions, sparse/TriSymHess views, SubArray reinit!, DAG memoization" begin
    FDExt = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D = ForwardDiff.Dual{ForwardDiff.Tag{:r38_rev, Float64}, Float64, 1}
    D2 = ForwardDiff.Dual{ForwardDiff.Tag{:r38_adv2, Float64}, Float64, 1}
    Ds1 = ForwardDiff.Dual{:r38_sym_a, Float64, 1}
    Ds2 = ForwardDiff.Dual{:r38_sym_b, Float64, 1}
    d(x, p = 1.0) = D(x, ForwardDiff.Partials((p,)))
    d2(x, p = 1.0) = D2(x, ForwardDiff.Partials((p,)))
    ds1(x, p = 1.0) = Ds1(x, ForwardDiff.Partials((p,)))
    ds2(x, p = 1.0) = Ds2(x, ForwardDiff.Partials((p,)))
    r_ref = 1.2134116627622296
    dr_ref = 1 / (3 * r_ref^2 + 1)

    # P0-1: Union{Real/Number, Dual container} must not be treated as open scalar type
    p1 = Union{Real, Vector{D}}[[d(3.0, 1.0)]]
    s1 = solve(NonlinearProblem((u, p) -> u .^ 3 .+ u .- p[1], [1.0], p1), Broyden())
    @test ForwardDiff.value(s1.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(s1.u[1], 1) ≈ dr_ref atol = 1.0e-8

    p1n = Union{Number, Vector{D}}[[d(3.0, 1.0)]]
    s1n = solve(NonlinearProblem((u, p) -> u .^ 3 .+ u .- p[1], [1.0], p1n), Broyden())
    @test ForwardDiff.value(s1n.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(s1n.u[1], 1) ≈ dr_ref atol = 1.0e-8

    p2 = Dict{Symbol, Union{Real, Vector{Union{Real, Vector{D}}}}}(:a => p1)
    s2 = solve(NonlinearProblem((u, p) -> u .^ 3 .+ u .- p[:a][1], [1.0], p2), Broyden())
    @test ForwardDiff.value(s2.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(s2.u[1], 1) ≈ dr_ref atol = 1.0e-8

    p2i = Base.ImmutableDict(:a => p1)
    s2i = solve(NonlinearProblem((u, p) -> u .^ 3 .+ u .- p[:a][1], [1.0], p2i), Broyden())
    @test ForwardDiff.value(s2i.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(s2i.u[1], 1) ≈ dr_ref atol = 1.0e-8

    A_u = Union{Real, Vector{D}, D2}[[d(3.0, 1.0)], d2(5.0, 1.0)]
    s3 = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- p[1], [1.0], view(A_u, 1:1)), Broyden(),
    )
    @test ForwardDiff.value(s3.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(s3.u[1], 1) ≈ dr_ref atol = 1.0e-8

    # P0-2: SubArray over SparseMatrixCSC indexed by CartesianIndex array
    sp_ci = SparseArrays.sparse([1], [1], Real[ds1(3.0, 1.0)], 2, 2)
    v_ci = view(sp_ci, [CartesianIndex(1, 1)])
    @test FDExt._dual_zero(v_ci) isa Ds1
    @test FDExt._has_duals(v_ci)
    s_ci1 = solve(NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1]], [1.0], v_ci), Broyden())
    @test ForwardDiff.value(s_ci1.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(s_ci1.u[1], 1) ≈ dr_ref atol = 1.0e-8

    s_ci2 = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p.v[1]], [1.0], (; v = v_ci, x = ds1(1.0, 0.0))),
        Broyden(),
    )
    @test ForwardDiff.value(s_ci2.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(s_ci2.u[1], 1) ≈ dr_ref atol = 1.0e-8

    # P0-3: Triangular/Symmetric/Hermitian/UpperHessenberg wrappers ignore inactive entries
    p_tri_primal = LinearAlgebra.UpperTriangular(Real[3.0 0.0; ds2(5.0, 1.0) 1.0])
    sol_tp = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1, 1]], [1.0], p_tri_primal), Broyden(),
    )
    @test sol_tp.u isa Vector{Float64}
    @test sol_tp.u[1] ≈ r_ref atol = 1.0e-8

    p_tri_u = LinearAlgebra.UpperTriangular(Real[ds1(3.0, 1.0) 0.0; ds2(5.0, 1.0) 1.0])
    sol_tu = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1, 1]], [1.0], p_tri_u), Broyden(),
    )
    @test ForwardDiff.value(sol_tu.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(sol_tu.u[1], 1) ≈ dr_ref atol = 1.0e-8

    p_sym_u = LinearAlgebra.Symmetric(Real[ds1(3.0, 1.0) 0.0; ds2(5.0, 1.0) 1.0], :U)
    sol_su = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1, 1]], [1.0], p_sym_u), Broyden(),
    )
    @test sol_su.u isa Vector{Ds1}
    @test ForwardDiff.value(sol_su.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(sol_su.u[1], 1) ≈ dr_ref atol = 1.0e-8

    p_sym_l = LinearAlgebra.Symmetric(Real[ds1(3.0, 1.0) ds2(5.0, 1.0); 0.0 1.0], :L)
    sol_sl = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1, 1]], [1.0], p_sym_l), Broyden(),
    )
    @test sol_sl.u isa Vector{Ds1}
    @test ForwardDiff.value(sol_sl.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(sol_sl.u[1], 1) ≈ dr_ref atol = 1.0e-8

    p_unit = LinearAlgebra.UnitUpperTriangular(
        Real[ds2(5.0, 1.0) ds1(3.0, 1.0); ds2(9.0, 1.0) ds2(7.0, 1.0)],
    )
    sol_ut = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1, 2]], [1.0], p_unit), Broyden(),
    )
    @test ForwardDiff.value(sol_ut.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(sol_ut.u[1], 1) ≈ dr_ref atol = 1.0e-8

    p_hess = LinearAlgebra.UpperHessenberg(
        Real[ds1(3.0, 1.0) 1.0 0.0; 2.0 4.0 1.0; ds2(5.0, 1.0) 3.0 5.0],
    )
    sol_h = solve(
        NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1, 1]], [1.0], p_hess), Broyden(),
    )
    @test ForwardDiff.value(sol_h.u[1]) ≈ r_ref atol = 1.0e-8
    @test ForwardDiff.partials(sol_h.u[1], 1) ≈ dr_ref atol = 1.0e-8

    # Cyclic UpperTriangular(A) with ignored foreign Dual and self-reference
    A_cyc = Matrix{Any}(undef, 2, 2)
    U_cyc = LinearAlgebra.UpperTriangular(A_cyc)
    A_cyc[1, 1] = ds1(3.0, 1.0)
    A_cyc[1, 2] = U_cyc
    A_cyc[2, 1] = ds2(5.0, 1.0)
    A_cyc[2, 2] = 1.0
    @test FDExt._dual_zero(U_cyc) isa Ds1
    U_cyc_s = FDExt._map_duals(FDExt.StripDual{Ds1}(), U_cyc)
    @test parent(U_cyc_s)[1, 1] === 3.0
    @test parent(U_cyc_s)[1, 2] === U_cyc_s
    @test parent(U_cyc_s)[2, 1] === 0.0
    @test parent(U_cyc_s)[2, 2] === 1.0

    # P0-4: SubArray reinit! & _lift_subarray over LA wrappers, StaticArrays, and SVector indices
    p0_sym = view(LinearAlgebra.Symmetric([d(3.0) d(1.0); d(1.0) d(4.0)]), 1:2, 1:2)
    c_sym = init(NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1, 1]], [1.0], p0_sym), Broyden())
    solve!(c_sym)
    SciMLBase.reinit!(c_sym; p = view(LinearAlgebra.Symmetric([5.0 1.0; 1.0 6.0]), :, :))
    sc_sym = solve!(c_sym)
    @test ForwardDiff.value(sc_sym.u[1])^3 + ForwardDiff.value(sc_sym.u[1]) ≈ 5.0 atol = 1.0e-8
    @test ForwardDiff.partials(sc_sym.u[1], 1) == 0.0

    l_sym = FDExt._lift_subarray(p0_sym, [5.0 1.0; 1.0 6.0], FDExt._LiftState())
    @test l_sym == [5.0 1.0; 1.0 6.0] && eltype(l_sym) === D

    p1_diag = view(LinearAlgebra.Diagonal([d(3.0), d(4.0)]), 1:1, 1:2)
    l_diag = FDExt._lift_subarray(p1_diag, [5.0 0.0], FDExt._LiftState())
    @test l_diag == [5.0 0.0] && eltype(l_diag) === D

    p2_rep = view(SA[d(1.0), d(2.0), d(3.0)], [1, 1, 1, 1])
    l_rep = FDExt._lift_subarray(p2_rep, [5.0, 6.0, 7.0, 8.0], FDExt._LiftState())
    @test l_rep == [5.0, 6.0, 7.0, 8.0] && eltype(l_rep) === D

    p3_sv = view([d(3.0), d(4.0)], SVector(1, 2))
    l_sv = FDExt._lift_subarray(p3_sv, [5.0, 6.0, 7.0], FDExt._LiftState())
    @test l_sv == [5.0, 6.0, 7.0] && eltype(l_sv) === D

    c_sv = init(NonlinearProblem((u, p) -> u .^ 3 .+ u .- [p[1]], [1.0], p3_sv), Broyden())
    solve!(c_sv)
    SciMLBase.reinit!(c_sv; p = [5.0, 6.0])
    s_sv = solve!(c_sv)
    @test ForwardDiff.value(s_sv.u[1])^3 + ForwardDiff.value(s_sv.u[1]) ≈ 5.0 atol = 1.0e-8

    # P1-1: Shared immutable DAG memoization (boxed depth 40 and concrete depth 14..20)
    BoxNT = NamedTuple{(:l, :r), Tuple{Any, Any}}
    b40 = BoxNT((Any[d(3.0)], Any[d(3.0)]))
    for _ in 1:39
        b40 = BoxNT((b40, b40))
    end
    b1 = BoxNT((Any[d(3.0)], Any[d(3.0)]))
    FDExt._has_step_range(b1)
    FDExt._step_range_only_zero_partials(d(0.0), b1)
    FDExt._has_subarray_in_container(b1)
    tb_sr = @elapsed rb_sr = FDExt._has_step_range(b40)
    tb_zp = @elapsed rb_zp = FDExt._step_range_only_zero_partials(d(0.0), b40)
    tb_sa = @elapsed rb_sa = FDExt._has_subarray_in_container(b40)
    @test !rb_sr && !rb_zp && !rb_sa
    @test tb_sr < 0.5 && tb_zp < 0.5 && tb_sa < 0.5

    leaf20 = Any[d(3.0)]
    t20 = (leaf20, leaf20)
    for _ in 1:19
        t20 = (t20, t20)
    end
    FDExt._has_step_range(t20)
    FDExt._step_range_only_zero_partials(d(0.0), t20)
    FDExt._has_subarray_in_container(t20)
    tc_sr = @elapsed rc_sr = FDExt._has_step_range(t20)
    tc_zp = @elapsed rc_zp = FDExt._step_range_only_zero_partials(d(0.0), t20)
    tc_sa = @elapsed rc_sa = FDExt._has_subarray_in_container(t20)
    @test !rc_sr && !rc_zp && !rc_sa
    @test tc_sr < 0.5 && tc_zp < 0.5 && tc_sa < 0.5

    # P2-1: CartesianIndex{0} and SparseVector SubArray O(nnz) scan
    v0_ci = view(Array{Any, 0}(fill(d(3.0))), [CartesianIndex()])
    pd0, ni0 = FDExt._subarray_shape(v0_ci, (1,))
    @test isempty(pd0) && ni0[1] == [CartesianIndex()]
    l0_ci = FDExt._lift_subarray(v0_ci, [5.0], FDExt._LiftState())
    @test size(l0_ci) == (1,) && l0_ci[1] == 5.0

    sv_big = SparseArrays.SparseVector(10^6, [1], Real[d(3.0, 1.0)])
    v_sv_big = view(sv_big, 1:(10^6))
    FDExt._dual_zero(v_sv_big)
    t_sv_big = @elapsed z_sv_big = FDExt._dual_zero(v_sv_big)
    @test z_sv_big isa D
    @test t_sv_big < 0.1
end

@testset "R39 regressions: shared TriSymHess wrappers, Union SubArray/reinit!, rect static solves" begin
    FDExt = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D = ForwardDiff.Dual{ForwardDiff.Tag{:r39_rev, Float64}, Float64, 1}
    Ds1 = ForwardDiff.Dual{:r39_sym_a, Float64, 1}
    Ds2 = ForwardDiff.Dual{:r39_sym_b, Float64, 1}
    d(x, dx = 1.0) = D(x, ForwardDiff.Partials((dx,)))
    ds1(x, dx = 1.0) = Ds1(x, ForwardDiff.Partials((dx,)))
    ds2(x, dx = 1.0) = Ds2(x, ForwardDiff.Partials((dx,)))

    # P0-1: Shared mutable parent across wrappers with different active regions and raw refs
    function f_sym_shared(x)
        M = Union{Float64, typeof(x)}[3.0 0.0; x 1.0]
        p = (SU = Symmetric(M, :U), SL = Symmetric(M, :L))
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1] - p.SU[1, 1] - p.SL[2, 1]], [1.0], p),
            NewtonRaphson(),
        ).u[1]
    end
    @test f_sym_shared(5.0) ≈ 8.0 atol = 1.0e-10
    @test ForwardDiff.derivative(f_sym_shared, 5.0) ≈ 1.0 atol = 1.0e-10
    s_sym_d = f_sym_shared(d(5.0, 1.0))
    @test ForwardDiff.value(s_sym_d) ≈ 8.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_sym_d, 1) ≈ 1.0 atol = 1.0e-10

    M2 = Union{Float64, D}[3.0 0.0; d(5.0, 1.0) 1.0]
    s_raw = solve(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - p.U[1, 1] - p.raw[2, 1]], [1.0],
            (U = UpperTriangular(M2), raw = M2),
        ),
        NewtonRaphson(),
    ).u[1]
    @test ForwardDiff.value(s_raw) ≈ 8.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_raw, 1) ≈ 1.0 atol = 1.0e-10

    M3 = Real[3.0 0.0; d(5.0, 1.0) 1.0]
    s_ul = solve(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - p.U[1, 1] - p.L[2, 1]], [1.0],
            (U = UpperTriangular(M3), L = LowerTriangular(M3)),
        ),
        Broyden(),
    ).u[1]
    @test ForwardDiff.value(s_ul) ≈ 8.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_ul, 1) ≈ 1.0 atol = 1.0e-10

    # P0-2: Dual-free SubArray with Union{Float64, D} eltype must strip eltype (no double tag)
    function f_sub_union(x)
        A = Union{Float64, typeof(x)}[3.0, 4.0]
        p = (v = view(A, 1:1), b = x)
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1] - p.v[1] - p.b], [1.0], p),
            NewtonRaphson(),
        ).u[1]
    end
    df_su = ForwardDiff.derivative(f_sub_union, 5.0)
    @test df_su isa Float64
    @test df_su ≈ 1.0 atol = 1.0e-10

    function f_sub_empty(x)
        A = Union{Float64, typeof(x)}[3.0]
        p = (v = view(A, 1:0), b = x)
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1] - p.b], [1.0], p),
            NewtonRaphson(),
        ).u[1]
    end
    df_se = ForwardDiff.derivative(f_sub_empty, 5.0)
    @test df_se isa Float64
    @test df_se ≈ 1.0 atol = 1.0e-10

    # P0-3: _strip_all_duals on Complex{Dual} and inactive foreign-Dual container
    M_c = Union{Ds1, Complex{Ds2}, Float64}[
        ds1(3.0, 1.0) 0.0; Complex(ds2(5.0, 1.0), ds2(1.0, 0.0)) 1.0
    ]
    sol_mc = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], UpperTriangular(M_c)),
        NewtonRaphson(),
    )
    @test sol_mc.u isa Vector{Ds1}
    @test ForwardDiff.value(sol_mc.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_mc.u[1], 1) ≈ 1 / (2 * sqrt(3.0)) atol = 1.0e-10

    M_box = Any[ds1(3.0, 1.0) 0.0; [ds2(5.0, 1.0)] 1.0]
    U_box_s = FDExt._map_duals(FDExt.StripDual{Ds1}(), UpperTriangular(M_box))
    @test parent(U_box_s)[1, 1] === 3.0
    @test parent(U_box_s)[2, 1] === 0.0

    # P0-4: SubArray over Diagonal/UpperTriangular with Union eltypes (including conflict)
    d_diag_u = ForwardDiff.derivative(4.0) do x
        Dm = Diagonal(Union{Float64, typeof(x)}[x, 2.0])
        prob = NonlinearProblem{false}((u, p) -> [u[1]^2 - p.v[1]], [1.5], (; v = view(Dm, :, 1)))
        return solve(prob, NewtonRaphson()).u[1]
    end
    @test d_diag_u ≈ 0.25 atol = 1.0e-10

    sol_dc = solve(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1]], [1.5],
            view(Diagonal(Union{Ds1, Ds2}[ds1(3.0, 1.0), ds2(5.0, 1.0)]), :, 1),
        ),
        NewtonRaphson(),
    )
    @test sol_dc.u isa Vector{Ds1}
    @test ForwardDiff.value(sol_dc.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(sol_dc.u[1], 1) ≈ 1 / (2 * sqrt(3.0)) atol = 1.0e-10

    # P0-5: reinit! lifting Real into Union{Complex{D1}, ...} primal cache.values_p
    D1_r = ForwardDiff.Dual{ForwardDiff.Tag{Symbol, Float64}, Float64, 1}
    d1_r(x, dx = 1.0) = D1_r(x, ForwardDiff.Partials((dx,)))
    NT_c = NamedTuple{(:a, :b), Tuple{Union{Complex{D1_r}, String}, D1_r}}
    c_nt_r = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - (p.a isa Number ? real(p.a) : 0.0) - p.b],
            [2.0], NT_c(("hi", d1_r(4.0))),
        ),
        NewtonRaphson(),
    )
    solve!(c_nt_r)
    SciMLBase.reinit!(c_nt_r; p = (; a = 5.0, b = 4.0))
    s_nt_r = solve!(c_nt_r)
    @test ForwardDiff.value(s_nt_r.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_nt_r.u[1], 1) == 0.0

    # P0-6: SubArray-indexed and Adjoint-indexed SubArrays in conflict solves
    v_sa_idx = view(Real[ds1(3.0, 1.0), ds2(5.0, 1.0)], view([1, 2], 1:1))
    s_sa_idx = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1]], [1.5], v_sa_idx), Broyden(),
    )
    @test ForwardDiff.value(s_sa_idx.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_sa_idx.u[1], 1) ≈ 1 / (2 * sqrt(3.0)) atol = 1.0e-10

    v_adj_idx = view(Real[ds1(3.0, 1.0), ds2(5.0, 1.0)], [1, 1]')
    s_adj_idx = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1]], [1.5], v_adj_idx), Broyden(),
    )
    @test ForwardDiff.value(s_adj_idx.u[1]) ≈ sqrt(3.0) atol = 1.0e-10
    @test ForwardDiff.partials(s_adj_idx.u[1], 1) ≈ 1 / (2 * sqrt(3.0)) atol = 1.0e-10

    # P1-2: rectangular rank-deficient SMatrix / MMatrix with BigFloat, Complex{BigFloat}, Dual
    A_bf = SMatrix{2, 3, BigFloat}(1, 2, 2, 4, 3, 6)
    B_bf = SMatrix{2, 1, BigFloat}(1, 2)
    z_bf = NonlinearSolveBase.implicit_sensitivity_solve(A_bf, B_bf)
    ref_bf = pinv(Matrix{Float64}(A_bf)) * Matrix{Float64}(B_bf)
    @test norm(Float64.(z_bf) - ref_bf) < 1.0e-12

    A_cbf = SMatrix{2, 3, Complex{BigFloat}}(1, 2, 2, 4, 3, 6)
    B_cbf = SMatrix{2, 1, Complex{BigFloat}}(1, 2)
    z_cbf = NonlinearSolveBase.implicit_sensitivity_solve(A_cbf, B_cbf)
    @test norm(ComplexF64.(z_cbf) - ComplexF64.(ref_bf)) < 1.0e-12

    z_mbf = NonlinearSolveBase.implicit_sensitivity_solve(MMatrix(A_bf), MMatrix(B_bf))
    @test norm(Float64.(z_mbf) - ref_bf) < 1.0e-12

    f_mat_r(x) = sum(
        abs2,
        NonlinearSolveBase.implicit_sensitivity_solve(
            SA[1.0 x 2 * x; 2.0 2 * x 4 * x], SA[1.0; 2.0;;],
        ),
    )
    @test ForwardDiff.derivative(f_mat_r, 2.0) ≈ -20.0 / (1 + 5 * 4.0)^2 atol = 1.0e-10

    D_s32 = ForwardDiff.Dual{ForwardDiff.Tag{:r39_s32, Float64}, Float64, 1}
    ds32(v, dv = 0.0) = D_s32(v, ForwardDiff.Partials((dv,)))
    x32 = ds32(2.0, 1.0)
    z_32 = NonlinearSolveBase.implicit_sensitivity_solve(
        SA[ds32(1.0) x32; ds32(2.0) 2 * x32; ds32(3.0) 3 * x32],
        SA[ds32(1.0); ds32(2.0); ds32(3.0);;],
    )
    @test ForwardDiff.value.(z_32) ≈ [0.2; 0.4;;] atol = 1.0e-10
    @test ForwardDiff.partials.(z_32, 1) ≈ [-0.16; -0.12;;] atol = 1.0e-10

    # P2-1: _strip_type preserves Base.IdDict concrete type
    @test FDExt._strip_type(FDExt.StripDual{D}(), Base.IdDict{Symbol, D}) ===
        Base.IdDict{Symbol, Float64}
end

@testset "R40 regressions: Union Complex _strip_type, Hermitian/multidim SubArray, sparse TriSymHess, Symmetric uplo switch, Float32 precision" begin
    FDExt = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    Ds1 = ForwardDiff.Dual{:r40_a, Float64, 1}
    Ds2 = ForwardDiff.Dual{:r40_b, Float64, 1}
    ds1(x, dx = 1.0) = Ds1(x, ForwardDiff.Partials((dx,)))
    ds2(x, dx = 1.0) = Ds2(x, ForwardDiff.Partials((dx,)))

    # P0-1: _strip_type handles Union before Dual / Complex
    function g_complex_union(x)
        return solve(
            NonlinearProblem{false}(
                (u, p) -> [u[1]^2 - real(p[1]) - real(p[2])],
                [1.5],
                Union{ComplexF64, Complex{typeof(x)}}[Complex(x, 0.0), Complex(1.0, 0.0)],
            ),
            NewtonRaphson(),
        ).u[1]
    end
    df_cu = ForwardDiff.derivative(g_complex_union, 3.0)
    @test df_cu isa Float64
    @test df_cu ≈ 0.25 atol = 1.0e-10

    # P0-2: Hermitian SubArray conflict applies conj off-diagonal and real on diagonal
    A_h = Matrix{Union{ComplexF64, Complex{Ds1}, Complex{Ds2}}}(undef, 2, 2)
    A_h[1, 1] = Complex(ds1(1.0, 1.0), ds1(5.0, 7.0))
    A_h[1, 2] = Complex(ds1(2.0, 1.0), ds1(3.0, 2.0))
    A_h[2, 2] = Complex(ds2(4.0, 1.0), ds2(0.0, 0.0))
    A_h[2, 1] = Complex(0.0, 0.0)
    v_h = view(Hermitian(A_h, :U), 1:2, 1:1)
    v_hs = FDExt._strip_duals(v_h)
    @test v_hs[2, 1] == 2.0 - 3.0im
    @test v_hs[1, 1] == 1.0 + 0.0im
    sol_h_off = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - imag(p[2, 1])], [0.0], v_h),
        NewtonRaphson(),
    )
    sol_h_diag = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - imag(p[1, 1])], [0.0], v_h),
        NewtonRaphson(),
    )
    @test sol_h_off.u isa Vector{Ds1}
    @test ForwardDiff.value(sol_h_off.u[1]) ≈ -3.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_h_off.u[1], 1) ≈ -2.0 atol = 1.0e-10
    @test sol_h_diag.u isa Vector{Ds1}
    @test ForwardDiff.value(sol_h_diag.u[1]) ≈ 0.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_h_diag.u[1], 1) ≈ 0.0 atol = 1.0e-10

    # P0-3: multi-dimensional and 2D/0D CartesianIndex indexing in _map_subarray
    A3 = Matrix{Union{Float64, Ds1, Ds2}}(undef, 3, 3)
    fill!(A3, 0.0)
    A3[1, 1] = ds1(3.0, 1.0)
    A3[1, 2] = ds1(7.0, 2.0)
    A3[2, 2] = ds1(11.0, 3.0)
    A3[3, 3] = ds2(99.0, 1.0)
    U3 = UpperTriangular(A3)

    v3a = view(U3, [1 2; 2 1], 1:2)
    sol3a = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - p[1, 2, 2]], [0.0], v3a),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol3a.u[1]) ≈ 11.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol3a.u[1], 1) ≈ 3.0 atol = 1.0e-10

    v3b = view(U3, [CartesianIndex(1, 1) CartesianIndex(1, 2)])
    sol3b = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - p[1, 2]], [0.0], v3b),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol3b.u[1]) ≈ 7.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol3b.u[1], 1) ≈ 2.0 atol = 1.0e-10

    v3c = view(U3, fill(CartesianIndex(1, 2)))
    sol3c = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - p[]], [0.0], v3c),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol3c.u[1]) ≈ 7.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol3c.u[1], 1) ≈ 2.0 atol = 1.0e-10

    # P0-4: Union-eltype SparseMatrixCSC/SparseVector in TriSymHessWrapper & conflict SubArray
    function g_sp_tri(x)
        sp = SparseMatrixCSC{Union{Float64, typeof(x)}, Int}(
            2, 2, [1, 2, 3], [1, 2], Union{Float64, typeof(x)}[x, 4.0],
        )
        return solve(
            NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], UpperTriangular(sp)),
            NewtonRaphson(),
        ).u[1]
    end
    @test ForwardDiff.derivative(g_sp_tri, 4.0) ≈ 0.25 atol = 1.0e-10

    sp_c = SparseMatrixCSC{Union{Float64, Ds1, Ds2}, Int}(
        2, 2, [1, 2, 3], [1, 2], Union{Float64, Ds1, Ds2}[ds1(4.0, 1.0), ds2(5.0, 1.0)],
    )
    sol_sp_c = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], view(sp_c, 1:2, 1:1)),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_sp_c.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sp_c.u[1], 1) ≈ 0.25 atol = 1.0e-10

    sv_c = SparseVector{Union{Float64, Ds1, Ds2}, Int}(
        3, [1, 3], Union{Float64, Ds1, Ds2}[ds1(4.0, 1.0), ds2(5.0, 1.0)],
    )
    sol_sv_c = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1]], [1.5], view(sv_c, 1:2)),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_sv_c.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sv_c.u[1], 1) ≈ 0.25 atol = 1.0e-10

    sp_ut_c = SparseMatrixCSC{Union{Float64, Ds1, Ds2}, Int}(
        2, 2, [1, 3, 4], [1, 2, 2],
        Union{Float64, Ds1, Ds2}[ds1(4.0, 1.0), ds2(9.0, 1.0), 1.0],
    )
    sol_sp_ut_c = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], UpperTriangular(sp_ut_c)),
        NewtonRaphson(),
    )
    @test sol_sp_ut_c.u isa Vector{Ds1}
    @test ForwardDiff.value(sol_sp_ut_c.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_sp_ut_c.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P0-5: Symmetric uplo switch on reinit! does not promote inactive foreign Duals
    M5 = Union{Float64, Ds1, Ds2}[ds1(4.0, 1.0) 2.0; ds2(5.0, 1.0) 4.0]
    c5a = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [2.0], Symmetric(M5, :U)),
        Broyden(),
    )
    solve!(c5a)
    SciMLBase.reinit!(
        c5a; p = Symmetric(Union{Float64, Ds1}[ds1(9.0, 1.0) 2.0; 2.0 4.0], :L),
    )
    s5a = solve!(c5a)
    @test ForwardDiff.value(s5a.u[1]) ≈ 3.0 atol = 1.0e-8
    @test ForwardDiff.partials(s5a.u[1], 1) ≈ 1 / 6 atol = 1.0e-8

    c5b = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [2.0], Symmetric(M5, :U)),
        Broyden(),
    )
    solve!(c5b)
    SciMLBase.reinit!(c5b; p = Symmetric([9.0 2.0; 2.0 4.0], :L))
    @test c5b.p[2, 1] isa Ds1 || c5b.p[2, 1] isa Float64
    SciMLBase.reinit!(c5b)
    s5b = solve!(c5b)
    @test ForwardDiff.value(s5b.u[1]) ≈ 3.0 atol = 1.0e-8
    @test ForwardDiff.partials(s5b.u[1], 1) ≈ 0.0 atol = 1.0e-8

    # P1-1: preserve Float32 precision in conflict SubArray zero/one defaults
    Ds1_32 = ForwardDiff.Dual{:r40_32a, Float32, 1}
    Ds2_32 = ForwardDiff.Dual{:r40_32b, Float32, 1}
    d1_32(x, dx = 1.0f0) = Ds1_32(x, ForwardDiff.Partials((dx,)))
    d2_32(x, dx = 1.0f0) = Ds2_32(x, ForwardDiff.Partials((dx,)))
    Dm32 = Diagonal(Union{Float32, Ds1_32, Ds2_32}[d1_32(4.0f0), d2_32(9.0f0)])
    vs_d32 = FDExt._strip_duals(view(Dm32, :, 1))
    @test eltype(vs_d32) === Float32
    @test vs_d32[2] === 0.0f0

    A32 = Matrix{Union{Float32, Ds1_32, Ds2_32}}(undef, 3, 3)
    fill!(A32, 0.0f0)
    A32[1, 2] = d1_32(3.0f0)
    A32[2, 3] = d2_32(5.0f0)
    vs_u32 = FDExt._strip_duals(view(UnitUpperTriangular(A32), 1:2, 1:2))
    @test vs_u32[1, 1] === 1.0f0
    @test vs_u32[2, 1] === 0.0f0
    @test eltype(vs_u32) === Float32
end

@testset "R41 regressions: nested Hermitian/Symmetric, Union sparse views, Symmetric/Tri lift" begin
    FDExt = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D1 = ForwardDiff.Dual{:r41_t1, Float64, 1}
    D2 = ForwardDiff.Dual{:r41_t2, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))
    d2(x, dx = 1.0) = D2(x, ForwardDiff.Partials((dx,)))

    # P0-1: nested UnitLowerTriangular(Hermitian(...)) and UnitUpperTriangular(Symmetric(...))
    M_h = Matrix{Union{ComplexF64, Complex{D1}, Complex{D2}}}(undef, 2, 2)
    M_h[1, 1] = Complex(d2(9.0), d2(0.0))
    M_h[1, 2] = Complex(d1(3.0, 1.0), d1(4.0, 2.0))
    M_h[2, 1] = Complex(0.0, 0.0)
    M_h[2, 2] = Complex(1.0, 0.0)
    ULT = UnitLowerTriangular(Hermitian(M_h, :U))
    sol_ult = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - imag(p[2, 1])], [0.0], ULT), NewtonRaphson(),
    )
    @test sol_ult.retcode == ReturnCode.Success
    @test ForwardDiff.value(sol_ult.u[1]) ≈ -4.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_ult.u[1], 1) ≈ -2.0 atol = 1.0e-10

    Mb = Matrix{AbstractMatrix}(undef, 2, 2)
    Mb[1, 1] = [d2(9.0) 0.0; 0.0 1.0]
    Mb[2, 1] = [1.0 d1(2.0, 1.0); d1(3.0, 5.0) 4.0]
    Mb[1, 2] = [0.0 0.0; 0.0 0.0]
    Mb[2, 2] = [1.0 0.0; 0.0 1.0]
    UUT = UnitUpperTriangular(Symmetric(Mb, :L))
    @test FDExt._strip_duals(UUT)[1, 2][1, 2] == 3.0

    # P0-2: Union-eltype SparseMatrixCSC/SparseVector views and nested LA/sparse wrappers
    sp = SparseMatrixCSC{Union{Float64, D1}, Int}(2, 2, [1, 2, 2], [1], Union{Float64, D1}[d1(3.0)])
    sv = SparseVector{Union{Float64, D1}, Int}(3, [1], Union{Float64, D1}[d1(3.0)])
    for p_case in (
            view(sp, 1:4),
            view(sp, [CartesianIndex(1, 1), CartesianIndex(2, 1)]),
            view(sv, [CartesianIndex(1), CartesianIndex(2)]),
            view(reshape(sp, 4), 1:2),
        )
        s_case = solve(NonlinearProblem{false}((u, p) -> [u[1] - p[1]], [1.0], p_case), NewtonRaphson())
        @test ForwardDiff.value(s_case.u[1]) ≈ 3.0 atol = 1.0e-10
        @test ForwardDiff.partials(s_case.u[1], 1) ≈ 1.0 atol = 1.0e-10
    end
    for p_case in (
            view(Symmetric(sp, :U), 1:2, 1:2),
            UpperTriangular(Symmetric(sp, :U)),
            view(transpose(sp), 1:2, 1:2),
            view(PermutedDimsArray(sp, (2, 1)), 1:2, 1:1),
        )
        s_case = solve(NonlinearProblem{false}((u, p) -> [u[1] - p[1, 1]], [1.0], p_case), NewtonRaphson())
        @test ForwardDiff.value(s_case.u[1]) ≈ 3.0 atol = 1.0e-10
        @test ForwardDiff.partials(s_case.u[1], 1) ≈ 1.0 atol = 1.0e-10
    end

    # P0-3: _lift_tri_sym_hess_parent on sparse Union Symmetric and Dual-only Union uplo switch
    sp_l = SparseMatrixCSC{Union{Float64, D1}, Int}(2, 2, [1, 2, 2], [1], Union{Float64, D1}[d1(4.0)])
    c_sp1 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], Symmetric(sp_l, :U)),
        NewtonRaphson(),
    )
    sp2 = SparseMatrixCSC{Float64, Int}(2, 2, [1, 2, 2], [1], [9.0])
    reinit!(c_sp1; p = Symmetric(sp2, :U))
    @test ForwardDiff.value(solve!(c_sp1).u[1]) ≈ 3.0 atol = 1.0e-10
    reinit!(c_sp1; p = Symmetric(sp2, :L))
    @test ForwardDiff.value(solve!(c_sp1).u[1]) ≈ 3.0 atol = 1.0e-10

    M_do = Matrix{Union{D1, D2}}(undef, 2, 2)
    M_do[1, 1] = d1(4.0)
    M_do[1, 2] = d1(1.0)
    M_do[2, 1] = d2(9.0)
    M_do[2, 2] = d1(2.0)
    c_do = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [2.0], Symmetric(M_do, :U)),
        NewtonRaphson(),
    )
    reinit!(c_do; p = Symmetric([9.0 99.0; 1.0 2.0], :L))
    @test ForwardDiff.value(solve!(c_do).u[1]) ≈ 3.0 atol = 1.0e-10

    # P2-1: UpperTriangular reinit! does not promote inactive entries to foreign Duals
    M_ut = Matrix{Union{Float64, D1, D2}}(undef, 2, 2)
    M_ut[1, 1] = d1(3.0)
    M_ut[1, 2] = 1.0
    M_ut[2, 1] = d2(99.0)
    M_ut[2, 2] = 2.0
    c_ut = init(
        NonlinearProblem{false}((u, p) -> [u[1] - p[1, 1]], [1.0], UpperTriangular(M_ut)),
        NewtonRaphson(),
    )
    reinit!(c_ut; p = UpperTriangular([4.0 1.0; 5.0 2.0]))
    @test parent(c_ut.p)[2, 1] === 5.0
    @test ForwardDiff.value(solve!(c_ut).u[1]) ≈ 4.0 atol = 1.0e-10
end

struct _R42SciML{T}
    v::T
end
SciMLStructures.isscimlstructure(::_R42SciML) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_R42SciML) = (p.v, _R42SciML, true)
SciMLStructures.replace(::SciMLStructures.Tunable, ::_R42SciML, vals) = _R42SciML(vals)

@testset "R42 regressions" begin
    using LinearAlgebra, SparseArrays, StaticArrays, SciMLStructures
    FDExt_r42 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D1 = ForwardDiff.Dual{:r42_1, Float64, 1}
    D2 = ForwardDiff.Dual{:r42_2, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))
    d2(x, dx = 1.0) = D2(x, ForwardDiff.Partials((dx,)))

    # P0-1: Concrete non-Array containers keep concrete stripped element/value types
    f_r42_sv(u, p::Vector{<:SVector{2}}) = [u[1]^2 - p[1][1]]
    @test ForwardDiff.derivative(4.0) do x
        solve(NonlinearProblem{false}(f_r42_sv, [1.5], [SVector(x, one(x))]), NewtonRaphson()).u[1]
    end ≈ 0.25 atol = 1.0e-10

    f_r42_dsv(u, p::Dict{Symbol, <:SVector{2}}) = [u[1]^2 - p[:a][1]]
    @test ForwardDiff.derivative(4.0) do x
        solve(NonlinearProblem{false}(f_r42_dsv, [1.5], Dict(:a => SVector(x, one(x)))), NewtonRaphson()).u[1]
    end ≈ 0.25 atol = 1.0e-10

    @test FDExt_r42._strip_duals(Base.ImmutableDict(:a => SVector(d1(4.0), d1(1.0)))) isa
        Base.ImmutableDict{Symbol, SVector{2, Float64}}

    f_r42_sciml(u, p::Vector{<:_R42SciML{<:Vector{<:Real}}}) = [u[1]^2 - p[1].v[1]]
    @test ForwardDiff.derivative(4.0) do x
        solve(NonlinearProblem{false}(f_r42_sciml, [1.5], [_R42SciML([x])]), NewtonRaphson()).u[1]
    end ≈ 0.25 atol = 1.0e-10

    @test FDExt_r42._strip_duals([Diagonal([d1(4.0), d1(2.0)])]) isa
        Vector{Diagonal{Float64, Vector{Float64}}}
    @test FDExt_r42._strip_duals(Dict(:a => sparsevec([1], [d1(4.0)], 2))) isa
        Dict{Symbol, SparseVector{Float64, Int}}
    @test FDExt_r42._strip_duals(Union{Int, D1}[1, d1(2.0)]) isa
        Vector{Union{Int, Float64}}
    @test FDExt_r42._strip_duals(SVector{2, D1}[]) isa Vector{AbstractArray}

    # P0-2: _lift_tri_sym_hess_parent avoids undef garbage, preserves parent wrappers,
    # safely reads Union-eltype Diagonal, and ignores inactive foreign Duals
    A_r42 = D1[d1(4.0) d1(1.0); d1(1.0) d1(2.0)]
    c_r42 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], Symmetric(A_r42, :U)),
        NewtonRaphson(),
    )
    solve!(c_r42)
    reinit!(c_r42; p = Symmetric([9.0 1.0; 1.0 2.0], :L))
    @test iszero(parent(c_r42.p)[2, 1])
    @test ForwardDiff.value(solve!(c_r42).u[1]) ≈ 3.0 atol = 1.0e-10

    Ac_r42 = Complex{D1}[
        Complex(d1(4.0), d1(0.0)) Complex(d1(1.0), d1(0.0))
        Complex(d1(1.0), d1(0.0)) Complex(d1(2.0), d1(0.0))
    ]
    cc_r42 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - real(p[1, 1])], [1.5], Hermitian(Ac_r42, :U)),
        NewtonRaphson(),
    )
    solve!(cc_r42)
    reinit!(cc_r42; p = Hermitian([9.0 + 0.0im 1.0 + 0.0im; 1.0 + 0.0im 2.0 + 0.0im], :L))
    @test iszero(parent(cc_r42.p)[2, 1])
    @test ForwardDiff.value(solve!(cc_r42).u[1]) ≈ 3.0 atol = 1.0e-10

    Ad_r42 = Diagonal(D1[d1(4.0), d1(2.0)])
    cd_r42 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], Symmetric(Ad_r42, :U)),
        NewtonRaphson(),
    )
    solve!(cd_r42)
    reinit!(cd_r42; p = Symmetric(Diagonal([9.0, 2.0]), :L))
    @test parent(cd_r42.p) isa Diagonal{D1, Vector{D1}}
    @test ForwardDiff.value(solve!(cd_r42).u[1]) ≈ 3.0 atol = 1.0e-10

    At_r42 = Matrix{Union{Float64, D1}}([d1(4.0) 1.0; 1.0 2.0])
    ct_r42 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], Symmetric(transpose(At_r42), :U)),
        NewtonRaphson(),
    )
    solve!(ct_r42)
    reinit!(ct_r42; p = Symmetric(transpose([9.0 1.0; 1.0 2.0]), :U))
    @test parent(ct_r42.p) isa Transpose{Union{Float64, D1}, Matrix{Union{Float64, D1}}}
    @test ForwardDiff.value(solve!(ct_r42).u[1]) ≈ 3.0 atol = 1.0e-10

    Av_r42 = D1[d1(4.0) d1(1.0); d1(1.0) d1(2.0)]
    cv_r42 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], Symmetric(view(Av_r42, 1:2, 1:2), :U)),
        NewtonRaphson(),
    )
    solve!(cv_r42)
    reinit!(cv_r42; p = Symmetric(view([9.0 1.0; 1.0 2.0], 1:2, 1:2), :L))
    @test parent(cv_r42.p) isa SubArray
    @test ForwardDiff.value(solve!(cv_r42).u[1]) ≈ 3.0 atol = 1.0e-10

    Au_r42 = Matrix{Union{Float64, D1}}([d1(4.0) 1.0; 0.0 2.0])
    cu_r42 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], UpperTriangular(Au_r42)),
        NewtonRaphson(),
    )
    solve!(cu_r42)
    reinit!(cu_r42; p = UpperTriangular(Diagonal(Union{Float64, D1}[9.0, 2.0])))
    @test ForwardDiff.value(solve!(cu_r42).u[1]) ≈ 3.0 atol = 1.0e-10

    Af_r42 = D1[d1(4.0) d1(1.0); d1(0.0) d1(2.0)]
    cf_r42 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], Symmetric(Af_r42, :U)),
        NewtonRaphson(),
    )
    solve!(cf_r42)
    Mp_r42 = Matrix{Union{Float64, D2}}(undef, 2, 2)
    Mp_r42[1, 1] = 9.0
    Mp_r42[1, 2] = 1.0
    Mp_r42[2, 1] = d2(99.0)
    Mp_r42[2, 2] = 2.0
    reinit!(cf_r42; p = Symmetric(Mp_r42, :U))
    @test iszero(parent(cf_r42.p)[2, 1])
    @test ForwardDiff.value(solve!(cf_r42).u[1]) ≈ 3.0 atol = 1.0e-10

    # P0-3: Nested SubArray + Union-eltype sparse/LA wrappers
    sp_r42 = SparseMatrixCSC{Union{Float64, D1}, Int}(2, 2, [1, 2, 2], [1], Union{Float64, D1}[d1(4.0)])
    sv_r42 = SparseVector{Union{Float64, D1}, Int}(3, [1], Union{Float64, D1}[d1(4.0)])
    dg_r42 = Diagonal(Union{Float64, D1}[d1(4.0), 2.0])
    bd_r42 = Bidiagonal(
        SparseVector{Union{Float64, D1}, Int}(2, [1], Union{Float64, D1}[d1(4.0)]),
        SparseVector{Union{Float64, D1}, Int}(1, Int[], Union{Float64, D1}[]),
        :U,
    )
    for M_r42 in (
            UpperTriangular(view(sp_r42, 1:2, 1:2)),
            Symmetric(view(dg_r42, 1:2, 1:2), :U),
            view(transpose(view(sp_r42, 1:2, 1:2)), 1:2, 1:2),
            view(Symmetric(view(sp_r42, 1:2, 1:2), :U), 1:2, 1:2),
            UpperTriangular(Diagonal(view(sv_r42, 1:2))),
            view(bd_r42, 1:2, 1:2),
        )
        sol_r42 = solve(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], M_r42), NewtonRaphson())
        @test ForwardDiff.value(sol_r42.u[1]) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(sol_r42.u[1], 1) ≈ 0.25 atol = 1.0e-10
    end

    # P1-1: Concrete non-isbits Tuple/NamedTuple DAGs scale without exponential blowup
    let
        v_r42 = [d1(3.0)]
        t3 = (v_r42, 1)
        for k in 1:10
            t3 = (t3, t3, k)
        end
        FDExt_r42._strip_duals(t3)
        dt_s_t3 = @elapsed s_t3 = FDExt_r42._strip_duals(t3)
        @test dt_s_t3 < 0.5
        @test s_t3[1] === s_t3[2]

        nt3 = (; a = v_r42, b = 1)
        for k in 1:10
            nt3 = (; a = nt3, b = nt3, c = k)
        end
        FDExt_r42._strip_duals(nt3)
        dt_s_nt3 = @elapsed s_nt3 = FDExt_r42._strip_duals(nt3)
        @test dt_s_nt3 < 0.5
        @test s_nt3.a === s_nt3.b

        function het_dag_r42(d)
            t = ([d1(3.0)], 0)
            for _ in 1:d
                t = ((t, 1), (t, 2))
            end
            return t
        end
        h15 = het_dag_r42(15)
        FDExt_r42._strip_duals(h15)
        dt_s_h15 = @elapsed s_h15 = FDExt_r42._strip_duals(h15)
        @test dt_s_h15 < 0.5
        @test s_h15[1][1] === s_h15[2][1]

        h17 = het_dag_r42(17)
        FDExt_r42._strip_duals(h17)
        dt_s_h17 = @elapsed s_h17 = FDExt_r42._strip_duals(h17)
        @test dt_s_h17 < 0.5
        @test s_h17[1][1] === s_h17[2][1]
    end
end

@testset "R43 regressions" begin
    using LinearAlgebra, SparseArrays
    D1 = ForwardDiff.Dual{ForwardDiff.Tag{:r43_1, Float64}, Float64, 1}
    D2 = ForwardDiff.Dual{ForwardDiff.Tag{:r43_2, Float64}, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))
    d2(x, dx = 1.0) = D2(x, ForwardDiff.Partials((dx,)))
    f_sq(u, p) = [u[1]^2 - p[1, 1]]

    # P0-1: _needs_concrete_narrow preserves abstract/UnionAll branches already in V_in
    let d_chain = Dict{Symbol, Union{D1, Float64, Dict}}(:val => d1(4.0))
        for _ in 1:10
            d_chain = Dict{Symbol, Union{D1, Float64, Dict}}(:next => d_chain)
        end
        @test typeof(NonlinearSolveBase.nodual_value(d_chain)) ===
            Dict{Symbol, Union{Float64, Dict}}
    end
    let imm_chain = Base.ImmutableDict{Symbol, Union{D1, Float64, Base.ImmutableDict}}(:val, d1(4.0))
        for _ in 1:10
            imm_chain = Base.ImmutableDict{Symbol, Union{D1, Float64, Base.ImmutableDict}}(:next, imm_chain)
        end
        @test typeof(NonlinearSolveBase.nodual_value(imm_chain)) ===
            Base.ImmutableDict{Symbol, Union{Float64, Base.ImmutableDict}}
    end
    let v_chain = Vector{Union{D1, Float64, Vector}}([d1(4.0)])
        for _ in 1:10
            v_chain = Vector{Union{D1, Float64, Vector}}([v_chain])
        end
        @test typeof(NonlinearSolveBase.nodual_value(v_chain)) ===
            Vector{Union{Float64, Vector}}
    end
    f_typed_r43(u, p::Dict{Symbol, Union{Float64, Dict}}) = [u[1]^2 - p[:val]]
    f_typed_r43(u, p::Dict{Symbol, Union{Float64, D, Dict}}) where {D <: ForwardDiff.Dual} = [u[1]^2 - p[:val]]
    sol_t = solve(
        NonlinearProblem{false}(
            f_typed_r43, [1.5], Dict{Symbol, Union{D1, Float64, Dict}}(:val => d1(4.0)),
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_t.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_t.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P0-2: _safe_stored_coords handles N-D (ndims >= 3) and 0-D backing arrays
    A3_r43 = Array{Union{Float64, D1, D2}}(undef, 2, 1, 2)
    fill!(A3_r43, 0.0)
    A3_r43[1, 1, 2] = d1(9.0)
    A3_r43[2, 1, 2] = d2(99.0)
    V_r43 = view(Diagonal(view(A3_r43, 1:2, 1, 2)), 1:1, 1:1)
    sol_3d = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - p.a - p.m[1, 1]], [1.0], (a = d1(1.0), m = V_r43)),
        NewtonRaphson(),
    )
    @test ForwardDiff.value(sol_3d.u[1]) ≈ 10.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_3d.u[1], 1) ≈ 2.0 atol = 1.0e-10

    A3_sym = Array{Union{Float64, D1}}(undef, 2, 2, 2)
    fill!(A3_sym, 0.0)
    A3_sym[1, 1, 2] = d1(9.0)
    S2_r43 = Symmetric(view(A3_sym, :, :, 2), :U)
    sol_iv = solve(
        IntervalNonlinearProblem{false}((u, p) -> u^2 - p[1, 1], (0.0, 5.0), S2_r43),
        Brent(),
    )
    @test ForwardDiff.value(sol_iv.u) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_iv.u, 1) ≈ 1.0 / 6.0 atol = 1.0e-8

    M0_r43 = Matrix{Union{Float64, D1, D2}}(undef, 2, 2)
    M0_r43[1, 1] = d1(4.0)
    M0_r43[2, 1] = d2(99.0)
    M0_r43[1, 2] = 1.0
    M0_r43[2, 2] = 2.0
    U0_r43 = UpperTriangular(reshape(view(M0_r43, 1, 1), 1, 1))
    sol_0d = solve(NonlinearProblem{false}(f_sq, [1.5], U0_r43), NewtonRaphson())
    @test ForwardDiff.value(sol_0d.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_0d.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P0-3: _rewrap_lifted_parent handles 1D Transpose/Adjoint(::AbstractVector)
    for (p_init, p_re) in (
            (Symmetric(Transpose(D1[d1(4.0)]), :U), Symmetric(Transpose([9.0]), :L)),
            (Symmetric(Adjoint(D1[d1(4.0)]), :U), Symmetric(Adjoint([9.0]), :L)),
            (Hermitian(Adjoint(D1[d1(4.0)]), :U), Hermitian(Adjoint([9.0]), :L)),
        )
        c_1d = init(NonlinearProblem{false}(f_sq, [1.5], p_init), NewtonRaphson())
        solve!(c_1d)
        reinit!(c_1d; p = p_re)
        @test ForwardDiff.value(solve!(c_1d).u[1]) ≈ 3.0 atol = 1.0e-10
    end

    # P1-1: reinit! with dense arrays on Union-eltype SparseMatrixCSC / SparseVector caches
    sp_u = SparseMatrixCSC{Union{Float64, D1}, Int}(2, 2, [1, 2, 2], [1], Union{Float64, D1}[d1(4.0)])
    c_sp = init(NonlinearProblem{false}(f_sq, [1.5], sp_u), NewtonRaphson())
    solve!(c_sp)
    reinit!(c_sp; p = [9.0 0.0; 0.0 0.0])
    @test c_sp.p isa SparseMatrixCSC{Union{Float64, D1}, Int}
    @test ForwardDiff.value(solve!(c_sp).u[1]) ≈ 3.0 atol = 1.0e-10

    c_ssp = init(NonlinearProblem{false}(f_sq, [1.5], Symmetric(sp_u, :U)), NewtonRaphson())
    solve!(c_ssp)
    reinit!(c_ssp; p = Symmetric([9.0 0.0; 0.0 0.0], :L))
    @test parent(c_ssp.p) isa SparseMatrixCSC{Union{Float64, D1}, Int}
    @test ForwardDiff.value(solve!(c_ssp).u[1]) ≈ 3.0 atol = 1.0e-10

    sv_u = SparseVector{Union{Float64, D1}, Int}(2, [1], Union{Float64, D1}[d1(4.0)])
    c_sv = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1]], [1.5], sv_u), NewtonRaphson())
    solve!(c_sv)
    reinit!(c_sv; p = [9.0, 0.0])
    @test c_sv.p isa SparseVector{Union{Float64, D1}, Int}
    @test ForwardDiff.value(solve!(c_sv).u[1]) ≈ 3.0 atol = 1.0e-10
end

@testset "R44 regressions" begin
    using LinearAlgebra, SparseArrays
    FDExt_r44 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D1 = ForwardDiff.Dual{ForwardDiff.Tag{:r44_1, Float64}, Float64, 1}
    D2 = ForwardDiff.Dual{ForwardDiff.Tag{:r44_2, Float64}, Float64, 1}
    DBad = ForwardDiff.Dual{:r44_bad, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))
    d2(x, dx = 1.0) = D2(x, ForwardDiff.Partials((dx,)))
    dbad(x, dx = 1.0) = DBad(x, ForwardDiff.Partials((dx,)))

    # P0-1: uplo switch on nested Symmetric/Hermitian over UpperTriangular/UnitUpper/Bidiagonal/Sparse
    A_ut = [d1(1.0, 1.0) d1(2.0, 1.0); d1(0.0, 0.0) d1(3.0, 1.0)]
    B_lt = [d1(1.0, 1.0) d1(0.0, 0.0); d1(5.0, 1.0) d1(3.0, 1.0)]
    f_off(u, p) = [u[1] - p[1, 2] - p[2, 1]]
    c_sut = init(NonlinearProblem(f_off, [1.0], Symmetric(UpperTriangular(A_ut), :U)), NewtonRaphson())
    @test solve!(c_sut).u ≈ [d1(4.0, 2.0)] atol = 1.0e-10
    reinit!(c_sut; p = Symmetric(LowerTriangular(B_lt), :L))
    @test solve!(c_sut).u ≈ [d1(10.0, 2.0)] atol = 1.0e-10

    c_suut = init(NonlinearProblem(f_off, [1.0], Symmetric(UnitUpperTriangular(A_ut), :U)), NewtonRaphson())
    solve!(c_suut)
    reinit!(c_suut; p = Symmetric(UnitLowerTriangular(B_lt), :L))
    @test solve!(c_suut).u ≈ [d1(10.0, 2.0)] atol = 1.0e-10

    c_sbd = init(
        NonlinearProblem(f_off, [1.0], Symmetric(Bidiagonal(D1[d1(1.0), d1(3.0)], D1[d1(2.0)], :U), :U)),
        NewtonRaphson(),
    )
    solve!(c_sbd)
    reinit!(c_sbd; p = Symmetric([1.0 0.0; 5.0 3.0], :L))
    @test ForwardDiff.value(solve!(c_sbd).u[1]) ≈ 10.0 atol = 1.0e-10

    Ac_ut = Complex{D1}[
        Complex(d1(1.0), d1(0.0)) Complex(d1(2.0), d1(1.0))
        Complex(d1(0.0), d1(0.0)) Complex(d1(3.0), d1(0.0))
    ]
    Bc_lt = Complex{D1}[
        Complex(d1(1.0), d1(0.0)) Complex(d1(0.0), d1(0.0))
        Complex(d1(5.0), d1(2.0)) Complex(d1(3.0), d1(0.0))
    ]
    c_hut = init(
        NonlinearProblem((u, p) -> [u[1] - imag(p[1, 2])], [1.0], Hermitian(UpperTriangular(Ac_ut), :U)),
        NewtonRaphson(),
    )
    solve!(c_hut)
    reinit!(c_hut; p = Hermitian(LowerTriangular(Bc_lt), :L))
    sol_hut = solve!(c_hut)
    @test ForwardDiff.value(sol_hut.u[1]) ≈ -2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_hut.u[1], 1) ≈ -1.0 atol = 1.0e-10

    sp_r44 = sparse([1, 1, 2], [1, 2, 2], D1[d1(1.0), d1(2.0), d1(3.0)], 2, 2)
    sp_r44_l = sparse([1, 2, 2], [1, 1, 2], D1[d1(1.0), d1(5.0), d1(3.0)], 2, 2)
    c_ssp44 = init(NonlinearProblem(f_off, [1.0], Symmetric(sp_r44, :U)), NewtonRaphson())
    solve!(c_ssp44)
    reinit!(c_ssp44; p = Symmetric(sp_r44_l, :L))
    @test solve!(c_ssp44).u ≈ [d1(10.0, 2.0)] atol = 1.0e-10

    # P0-3: bounds checks in _safe_stored_entry / _safe_stored_1d on different-size reinit!
    vA_r44 = view(Union{D1, Float64}[d1(1.0), 0.0, d1(2.0), d1(3.0)], 1:4)
    c_rsz = init(
        NonlinearProblem((u, p) -> [u[1] - p.M[1, 1] - p.M[end, end]], [1.0], (; M = UpperTriangular(reshape(vA_r44, 2, 2)))),
        NewtonRaphson(),
    )
    solve!(c_rsz)
    vB_r44 = view(Float64[1, 0, 0, 2, 3, 0, 4, 5, 6], 1:9)
    reinit!(c_rsz; p = (; M = UpperTriangular(reshape(vB_r44, 3, 3))))
    @test ForwardDiff.value(solve!(c_rsz).u[1]) ≈ 7.0 atol = 1.0e-10
    @test FDExt_r44._safe_stored_1d(sparsevec([1], [1.0], 2), 5) === (Int8(-1), nothing)

    # P0-4: _lift_subarray ignores incompatible out-of-view elements in parent(p)
    A_sub = [d1(1.0) d1(2.0) d1(3.0); d1(4.0) d1(5.0) d1(6.0); d1(7.0) d1(8.0) d1(9.0)]
    c_sub = init(
        NonlinearProblem((u, p) -> [u[1] - p[1, 1] - p[2, 2]], [1.0], view(A_sub, 1:2, 1:2)),
        NewtonRaphson(),
    )
    B_sub = Matrix{Any}(undef, 3, 3)
    B_sub[1:2, 1:2] .= [10.0 20.0; 30.0 40.0]
    B_sub[3, 3] = "out_of_view"
    reinit!(c_sub; p = view(B_sub, 1:2, 1:2))
    @test ForwardDiff.value(solve!(c_sub).u[1]) ≈ 50.0 atol = 1.0e-10

    Au_sub = Matrix{Union{D1, Float64}}([d1(1.0) 2.0 3.0; 4.0 d1(5.0) 6.0; 7.0 8.0 9.0])
    c_subu = init(
        NonlinearProblem((u, p) -> [u[1] - p[1, 1] - p[2, 2]], [1.0], view(Au_sub, 1:2, 1:2)),
        NewtonRaphson(),
    )
    Bu_sub = Matrix{Union{Float64, D2}}(undef, 3, 3)
    Bu_sub[1:2, 1:2] .= [10.0 20.0; 30.0 40.0]
    Bu_sub[3, 3] = d2(99.0)
    reinit!(c_subu; p = view(Bu_sub, 1:2, 1:2))
    @test ForwardDiff.value(solve!(c_subu).u[1]) ≈ 50.0 atol = 1.0e-10

    # P1-1: _rewrap_lifted_parent does not inject foreign Dual tags into inactive SubArray slots
    A_bad = Union{D1, DBad, Float64}[d1(1.0) d1(2.0); dbad(9.0) d1(4.0)]
    c_bad = init(
        NonlinearProblem(
            (u, p) -> [u[1] - p.M[1, 1] - p.M[1, 2] - p.M[2, 2]], [1.0],
            (; M = UpperTriangular(view(A_bad, 1:2, 1:2))),
        ),
        NewtonRaphson(),
    )
    reinit!(c_bad; p = (; M = UpperTriangular(view([1.0 5.0; 0.0 4.0], 1:2, 1:2))))
    @test FDExt_r44._dual_zero(parent(c_bad.p.M)) isa D1
    @test parent(c_bad.p.M)[2, 1] === 0.0

    # P1-2: _lift_permuted_dims handles #undef slots cleanly
    A_pd = Matrix{Union{D1, Float64}}(undef, 2, 2)
    A_pd[1, 1] = d1(2.0)
    A_pd[2, 2] = d1(3.0)
    c_pd = init(
        NonlinearProblem((u, p) -> [u[1] - p.M[1, 1] - p.M[2, 2]], [1.0], (; M = PermutedDimsArray(A_pd, (2, 1)))),
        NewtonRaphson(),
    )
    B_pd = Matrix{Union{Float64, String}}(undef, 2, 2)
    B_pd[1, 1] = 4.0
    B_pd[2, 2] = 5.0
    reinit!(c_pd; p = (; M = B_pd))
    @test ForwardDiff.value(solve!(c_pd).u[1]) ≈ 9.0 atol = 1.0e-10
end

@testset "R45 regressions" begin
    using LinearAlgebra, SparseArrays, StaticArrays
    FDExt_r45 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D1 = ForwardDiff.Dual{ForwardDiff.Tag{:r45_1, Float64}, Float64, 1}
    DBad = ForwardDiff.Dual{:r45_bad, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))
    dbad(x, dx = 1.0) = DBad(x, ForwardDiff.Partials((dx,)))

    # P0-1: cyclic _TriSymHessWrapper during reinit! does not StackOverflowError
    A_t = Matrix{Union{D1, Float64, UpperTriangular}}(undef, 1, 1)
    U_t = UpperTriangular(A_t)
    A_t[1, 1] = U_t
    c_cyc = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a], [1.5], (; a = d1(4.0), m = U_t)), NewtonRaphson())
    @test solve!(c_cyc).u ≈ [d1(2.0, 0.25)] atol = 1.0e-10
    A_p = Matrix{Union{Float64, UpperTriangular}}(undef, 1, 1)
    U_p = UpperTriangular(A_p)
    A_p[1, 1] = U_p
    reinit!(c_cyc; p = (; a = 9.0, m = U_p))
    @test parent(c_cyc.p.m)[1, 1] === c_cyc.p.m
    @test ForwardDiff.value(solve!(c_cyc).u[1]) ≈ 3.0 atol = 1.0e-10

    # P0-2: Adjoint/Transpose between Vector and N×1 Matrix parents
    f_at(u, p) = [u[1]^2 - p[1, 1] - p[1, 2]]
    c_a1 = init(NonlinearProblem{false}(f_at, [1.5], adjoint(D1[d1(1.0), d1(3.0)])), NewtonRaphson())
    solve!(c_a1)
    reinit!(c_a1; p = adjoint(reshape([4.0, 5.0], 2, 1)))
    @test ForwardDiff.value(solve!(c_a1).u[1]) ≈ 3.0 atol = 1.0e-10

    c_t1 = init(NonlinearProblem{false}(f_at, [1.5], transpose(D1[d1(1.0), d1(3.0)])), NewtonRaphson())
    solve!(c_t1)
    reinit!(c_t1; p = transpose(reshape([4.0, 5.0], 2, 1)))
    @test ForwardDiff.value(solve!(c_t1).u[1]) ≈ 3.0 atol = 1.0e-10

    c_a2 = init(NonlinearProblem{false}(f_at, [1.5], adjoint(reshape(D1[d1(1.0), d1(3.0)], 2, 1))), NewtonRaphson())
    solve!(c_a2)
    reinit!(c_a2; p = adjoint([4.0, 5.0]))
    @test ForwardDiff.value(solve!(c_a2).u[1]) ≈ 3.0 atol = 1.0e-10

    # P0-3: _lift_reshaped_array mismatched parent ndims and resized reinit!
    c_rs1 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1, 1] - p[2, 2]], [1.5],
            reshape(view(D1[d1(1.0), d1(0.0), d1(0.0), d1(3.0)], 1:4), 2, 2),
        ),
        NewtonRaphson(),
    )
    solve!(c_rs1)
    reinit!(c_rs1; p = reshape(view([4.0 0.0; 0.0 5.0], 1:2, 1:2), 2, 2))
    @test ForwardDiff.value(solve!(c_rs1).u[1]) ≈ 3.0 atol = 1.0e-10

    c_rs2 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1] - p[4]], [1.5],
            reshape(view(D1[d1(1.0) d1(0.0); d1(0.0) d1(3.0)], 1:2, 1:2), 4),
        ),
        NewtonRaphson(),
    )
    solve!(c_rs2)
    reinit!(c_rs2; p = [4.0, 0.0, 0.0, 5.0, 6.0])
    @test ForwardDiff.value(solve!(c_rs2).u[1]) ≈ 3.0 atol = 1.0e-10

    # P0-4: Union-eltype sparse and #undef slots in _lift_subarray / _lift_reshaped_array / _lift_permuted_dims
    f_m(u, p) = [u[1]^2 - p.m[1, 1]]
    sp_t = SparseMatrixCSC{Union{Float64, D1}, Int}(2, 2, [1, 2, 2], [1], Union{Float64, D1}[d1(4.0)])
    sp_p = SparseMatrixCSC{Union{Float32, Float64}, Int}(2, 2, [1, 2, 2], [1], Union{Float32, Float64}[9.0])

    c_sp1 = init(NonlinearProblem{false}(f_m, [1.5], (; m = view(sp_t, 1:2, 1:2))), NewtonRaphson())
    solve!(c_sp1)
    reinit!(c_sp1; p = (; m = view(sp_p, 1:2, 1:2)))
    @test ForwardDiff.value(solve!(c_sp1).u[1]) ≈ 3.0 atol = 1.0e-10

    v_t = Union{D1, Float64}[d1(4.0), 0.0, 0.0, d1(1.0)]
    c_sp2 = init(NonlinearProblem{false}(f_m, [1.5], (; m = reshape(view(v_t, 1:4), 2, 2))), NewtonRaphson())
    solve!(c_sp2)
    reinit!(c_sp2; p = (; m = sp_p))
    @test ForwardDiff.value(solve!(c_sp2).u[1]) ≈ 3.0 atol = 1.0e-10

    c_sp3 = init(NonlinearProblem{false}(f_m, [1.5], (; m = PermutedDimsArray(sp_t, (2, 1)))), NewtonRaphson())
    solve!(c_sp3)
    reinit!(c_sp3; p = (; m = sp_p))
    @test ForwardDiff.value(solve!(c_sp3).u[1]) ≈ 3.0 atol = 1.0e-10

    A_u = Matrix{Union{D1, Float64}}(undef, 2, 2)
    A_u[1, 1] = d1(4.0)
    A_u[2, 2] = d1(1.0)
    B_u = Matrix{Union{Float64, String}}(undef, 2, 2)
    B_u[1, 1] = 9.0
    B_u[2, 2] = 1.0
    c_ud1 = init(NonlinearProblem{false}(f_m, [1.5], (; m = view(UpperTriangular(A_u), 1:2, 1:2))), NewtonRaphson())
    solve!(c_ud1)
    reinit!(c_ud1; p = (; m = B_u))
    @test ForwardDiff.value(solve!(c_ud1).u[1]) ≈ 3.0 atol = 1.0e-10

    v_u = Vector{Union{D1, Float64}}(undef, 4)
    v_u[1] = d1(4.0)
    v_u[4] = d1(1.0)
    c_ud2 = init(NonlinearProblem{false}(f_m, [1.5], (; m = reshape(view(v_u, 1:4), 2, 2))), NewtonRaphson())
    solve!(c_ud2)
    reinit!(c_ud2; p = (; m = view(B_u, 1:2, 1:2)))
    @test ForwardDiff.value(solve!(c_ud2).u[1]) ≈ 3.0 atol = 1.0e-10

    # P1-1: StaticArray SubArray lifting does not leak foreign unorderable Dual into inactive slots
    S_bad = SMatrix{2, 2, Union{D1, DBad}}(d1(4.0), dbad(9.0), d1(1.0), d1(2.0))
    c_sb = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], view(S_bad, 1:1, 1:1)), NewtonRaphson())
    solve!(c_sb)
    reinit!(c_sb; p = [9.0;;])
    @test FDExt_r45._dual_zero(parent(c_sb.p)) isa D1
    @test ForwardDiff.value(solve!(c_sb).u[1]) ≈ 3.0 atol = 1.0e-10

    # Non-upper-triangular Matrix is not silently truncated when lifting a view over UpperTriangular
    B_bad = [9.0 0.0; 5.0 1.0]
    l_bad = FDExt_r45._lift_subarray(
        view(UpperTriangular(A_u), 1:2, 1:2), B_bad, FDExt_r45._LiftState()
    )
    @test l_bad[2, 1] == 5.0

    # Shared Symmetric(Transpose(...)) preserves wrapper type and sharing across reinit!
    At_sh = Matrix{Union{D1, Float64}}(undef, 2, 2)
    At_sh[1, 1] = d1(4.0)
    At_sh[1, 2] = 0.0
    At_sh[2, 1] = 0.0
    At_sh[2, 2] = d1(1.0)
    St_sh = Symmetric(Transpose(At_sh), :U)
    Ap_sh = Matrix{Union{Float64, String}}(undef, 2, 2)
    Ap_sh[1, 1] = 9.0
    Ap_sh[1, 2] = 0.0
    Ap_sh[2, 1] = 0.0
    Ap_sh[2, 2] = 1.0
    Sp_sh = Symmetric(Transpose(Ap_sh), :U)
    f_st(u, p) = [u[1]^2 - p[1][1, 1] - p[2][1, 1] + p[2][2, 2]]
    c_st = init(NonlinearProblem{false}(f_st, [1.5], (St_sh, St_sh)), NewtonRaphson())
    solve!(c_st)
    reinit!(c_st; p = (Sp_sh, Sp_sh))
    @test c_st.p[1] isa Symmetric{<:Any, <:Transpose}
    @test c_st.p[2] isa Symmetric{<:Any, <:Transpose}
    @test c_st.p[1] === c_st.p[2]
    @test ForwardDiff.value(solve!(c_st).u[1]) ≈ sqrt(17.0) atol = 1.0e-10
end

@testset "R46 regressions" begin
    using LinearAlgebra, SparseArrays, StaticArrays
    FDExt_r46 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D1 = ForwardDiff.Dual{ForwardDiff.Tag{:r46_1, Float64}, Float64, 1}
    DBad = ForwardDiff.Dual{:r46_bad, Float64, 1}
    d1(x, dx = 1.0) = D1(x, ForwardDiff.Partials((dx,)))
    dbad(x, dx = 1.0) = DBad(x, ForwardDiff.Partials((dx,)))
    f_a(u, p) = [u[1]^2 - p.a]

    # P0-2: cyclic wrapped arrays during reinit!
    nz_t = Union{D1, Float64, UpperTriangular}[d1(1.0)]
    sp_t = SparseMatrixCSC{Union{D1, Float64, UpperTriangular}, Int}(1, 1, [1, 2], [1], nz_t)
    U_t = UpperTriangular(sp_t)
    nz_t[1] = U_t
    c_p2a = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = U_t)), NewtonRaphson())
    solve!(c_p2a)
    nz_p = Union{Float64, UpperTriangular}[1.0]
    sp_p = SparseMatrixCSC{Union{Float64, UpperTriangular}, Int}(1, 1, [1, 2], [1], nz_p)
    U_p = UpperTriangular(sp_p)
    nz_p[1] = U_p
    reinit!(c_p2a; p = (; a = 9.0, m = U_p))
    @test parent(c_p2a.p.m)[1, 1] === c_p2a.p.m
    @test ForwardDiff.value(solve!(c_p2a).u[1]) ≈ 3.0 atol = 1.0e-10

    A_t2 = Matrix{Union{D1, Float64, UpperTriangular}}(undef, 1, 1)
    U2_t = UpperTriangular(view(A_t2, 1:1, 1:1))
    A_t2[1, 1] = U2_t
    c_p2b = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = U2_t)), NewtonRaphson())
    solve!(c_p2b)
    A_p2 = Matrix{Union{Float64, UpperTriangular}}(undef, 1, 1)
    U2_p = UpperTriangular(view(A_p2, 1:1, 1:1))
    A_p2[1, 1] = U2_p
    reinit!(c_p2b; p = (; a = 9.0, m = U2_p))
    @test ForwardDiff.value(solve!(c_p2b).u[1]) ≈ 3.0 atol = 1.0e-10

    A_t3 = Matrix{Union{D1, Float64, UpperTriangular}}(undef, 1, 1)
    U3_t = UpperTriangular(PermutedDimsArray(A_t3, (2, 1)))
    A_t3[1, 1] = U3_t
    c_p2c = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = U3_t)), NewtonRaphson())
    solve!(c_p2c)
    A_p3 = Matrix{Union{Float64, UpperTriangular}}(undef, 1, 1)
    U3_p = UpperTriangular(PermutedDimsArray(A_p3, (2, 1)))
    A_p3[1, 1] = U3_p
    reinit!(c_p2c; p = (; a = 9.0, m = U3_p))
    @test ForwardDiff.value(solve!(c_p2c).u[1]) ≈ 3.0 atol = 1.0e-10

    A_t4 = Matrix{Union{D1, Float64, UpperTriangular}}(undef, 1, 1)
    U4_t = UpperTriangular(reshape(A_t4, 1, 1))
    A_t4[1, 1] = U4_t
    c_p2d = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = U4_t)), NewtonRaphson())
    solve!(c_p2d)
    A_p4 = Matrix{Union{Float64, UpperTriangular}}(undef, 1, 1)
    U4_p = UpperTriangular(reshape(A_p4, 1, 1))
    A_p4[1, 1] = U4_p
    reinit!(c_p2d; p = (; a = 9.0, m = U4_p))
    @test ForwardDiff.value(solve!(c_p2d).u[1]) ≈ 3.0 atol = 1.0e-10

    v_t = Any[d1(4.0)]
    R_t = reshape(view(v_t, 1:1), 1, 1)
    v_t[1] = R_t
    c_p2e = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = R_t)), NewtonRaphson())
    solve!(c_p2e)
    M_p = Matrix{Any}(undef, 1, 1)
    M_p[1, 1] = M_p
    reinit!(c_p2e; p = (; a = 9.0, m = M_p))
    @test ForwardDiff.value(solve!(c_p2e).u[1]) ≈ 3.0 atol = 1.0e-10

    nz_s = Any[nothing]
    sp_s = SparseMatrixCSC{Any, Int}(1, 1, [1, 2], [1], nz_s)
    nz_s[1] = sp_s
    c_p2f = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = sp_s)), NewtonRaphson())
    solve!(c_p2f)
    reinit!(c_p2f; p = (; a = 9.0, m = M_p))
    @test ForwardDiff.value(solve!(c_p2f).u[1]) ≈ 3.0 atol = 1.0e-10

    sv_nz = Any[nothing]
    sv_s = SparseVector{Any, Int}(1, [1], sv_nz)
    sv_nz[1] = sv_s
    c_p2g = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = sv_s)), NewtonRaphson())
    solve!(c_p2g)
    v_cyc = Vector{Any}(undef, 1)
    v_cyc[1] = v_cyc
    reinit!(c_p2g; p = (; a = 9.0, m = v_cyc))
    @test ForwardDiff.value(solve!(c_p2g).u[1]) ≈ 3.0 atol = 1.0e-10

    # P0-3: conflict-narrowed _TriSymHessWrapper reinit with non-conflicting same-type p
    U_c1 = UpperTriangular(Union{D1, DBad}[d1(4.0) d1(0.0); dbad(9.0) d1(1.0)])
    c_p3a = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], U_c1), NewtonRaphson())
    solve!(c_p3a)
    reinit!(c_p3a; p = UpperTriangular(Union{D1, DBad}[d1(9.0) d1(0.0); d1(0.0) d1(1.0)]))
    @test ForwardDiff.value(solve!(c_p3a).u[1]) ≈ 3.0 atol = 1.0e-10

    S_c1 = Symmetric(Union{D1, DBad}[d1(4.0) d1(0.0); dbad(9.0) d1(1.0)], :U)
    c_p3b = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], S_c1), NewtonRaphson())
    solve!(c_p3b)
    reinit!(c_p3b; p = Symmetric(Union{D1, DBad}[d1(9.0) d1(0.0); d1(0.0) d1(1.0)], :U))
    @test ForwardDiff.value(solve!(c_p3b).u[1]) ≈ 3.0 atol = 1.0e-10

    Usp_c1 = UpperTriangular(sparse(Union{D1, DBad}[d1(4.0) d1(0.0); dbad(9.0) d1(1.0)]))
    c_p3c = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1]], [1.5], Usp_c1), NewtonRaphson())
    solve!(c_p3c)
    reinit!(c_p3c; p = UpperTriangular(sparse(Union{D1, DBad}[d1(9.0) d1(0.0); d1(0.0) d1(1.0)])))
    @test ForwardDiff.value(solve!(c_p3c).u[1]) ≈ 3.0 atol = 1.0e-10

    # P0-5: Hermitian complex backing matrix with nonzero diagonal imag part
    H_t = Hermitian(D1[d1(4.0) d1(0.0); d1(0.0) d1(1.0)], :U)
    c_h1 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - real(p.h[1, 1])], [1.5], (; h = H_t)),
        NewtonRaphson(),
    )
    solve!(c_h1)
    reinit!(c_h1; p = (; h = Hermitian(ComplexF64[9.0 + 5.0im 0.0; 0.0 1.0 + 7.0im], :U)))
    @test ForwardDiff.value(solve!(c_h1).u[1]) ≈ 3.0 atol = 1.0e-10

    H_st = Hermitian(sparse(D1[d1(4.0) d1(0.0); d1(0.0) d1(1.0)]), :U)
    c_h2 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - real(p.h[1, 1])], [1.5], (; h = H_st)),
        NewtonRaphson(),
    )
    solve!(c_h2)
    reinit!(c_h2; p = (; h = Hermitian(sparse(ComplexF64[9.0 + 5.0im 0.0; 0.0 1.0 + 7.0im]), :L)))
    @test ForwardDiff.value(solve!(c_h2).u[1]) ≈ 3.0 atol = 1.0e-10

    # P0-6: _safe_materialize_array for non-scalar SVector and Float32 Union sparse arrays
    v_sv = [SVector(d1(1.0), d1(2.0)), SVector(d1(3.0), d1(4.0))]
    R_sv = reshape(view(v_sv, 1:2), 2, 1)
    c_sv = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = R_sv)), NewtonRaphson())
    solve!(c_sv)
    sp_sv = SparseMatrixCSC{SVector{2, Float64}, Int}(2, 1, [1, 2], [1], [SVector(1.0, 2.0)])
    reinit!(c_sv; p = (; a = 9.0, m = sp_sv))
    @test ForwardDiff.value(solve!(c_sv).u[1]) ≈ 3.0 atol = 1.0e-10

    sp_f32 = SparseMatrixCSC{Union{Float32, Int32}, Int}(2, 2, [1, 2, 2], [1], Union{Float32, Int32}[9.0f0])
    @test FDExt_r46._safe_materialize_array(sp_f32)[2, 1] === 0.0f0

    # P0-7: Adjoint lifting non-adjointable Any elements and Transpose block rewrap
    A_adj = Matrix{Any}(undef, 2, 1)
    A_adj[1, 1] = d1(4.0)
    A_adj[2, 1] = Dict(:k => d1(1.0))
    M_adj = Matrix{Any}(undef, 1, 2)
    M_adj[1, 1] = 9.0
    M_adj[1, 2] = Dict(:k => 2.0)
    l_adj = FDExt_r46._lift_to_dual_p(Adjoint(A_adj), M_adj)
    @test l_adj isa Adjoint{Any, Matrix{Any}}
    @test parent(l_adj)[1, 1] == 9.0
    @test parent(l_adj)[2, 1] == Dict(:k => 2.0)

    B_blk = Matrix{Union{D1, Matrix{D1}}}(undef, 2, 2)
    B_blk .= Ref(fill(d1(1.0), 1, 1))
    tr_blk = Transpose(B_blk)
    out_blk = Matrix{eltype(tr_blk)}(undef, 2, 2)
    out_blk .= Ref(transpose(fill(d1(2.0), 1, 1)))
    rw_blk = FDExt_r46._rewrap_lifted_parent(tr_blk, out_blk, FDExt_r46._LiftState())
    @test rw_blk isa Transpose{<:Any, <:Matrix{Union{D1, Matrix{D1}}}}
    @test parent(rw_blk)[1, 1] isa Matrix{D1}

    # P0-8: StripDual preserves Float32 and Int precisions under mixed same-tag Duals
    Ttag = ForwardDiff.Tag{:mix_prec_r46, Float64}
    d32 = ForwardDiff.Dual{Ttag}(4.0f0, 1.0f0)
    d64 = ForwardDiff.Dual{Ttag}(5.0, 1.0)
    di = ForwardDiff.Dual{Ttag}(2, 0)
    @test eltype(NonlinearSolveBase.nodual_value((; a = [d32], b = d64)).a) === Float32
    @test typeof(NonlinearSolveBase.nodual_value((; n = di, val = d64)).n) === Int
    f_typed_r46(u, p) = begin
        @assert eltype(p.a) <: Union{Float32, ForwardDiff.Dual{<:Any, Float32}}
        [u[1]^2 - p.a[1] - p.b]
    end
    sol_mp = solve(NonlinearProblem{false}(f_typed_r46, [2.0], (; a = [d32], b = d64)), NewtonRaphson())
    @test ForwardDiff.value(sol_mp.u[1]) ≈ 3.0 atol = 1.0e-6

    # P0-9: dense-to-sparse lifting checks _lift_compatible on heterogeneous Any containers
    sp_any = SparseMatrixCSC{Any, Int}(1, 1, [1, 2], [1], Any[d1(4.0)])
    c_p9a = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = sp_any)), NewtonRaphson())
    solve!(c_p9a)
    M_str = Matrix{Any}(undef, 1, 1)
    M_str[1, 1] = "hello"
    reinit!(c_p9a; p = (; a = 9.0, m = M_str))
    @test ForwardDiff.value(solve!(c_p9a).u[1]) ≈ 3.0 atol = 1.0e-10
    @test c_p9a.p.m[1, 1] == "hello"

    sv_any = SparseVector{Any, Int}(1, [1], Any[d1(4.0)])
    c_p9b = init(NonlinearProblem{false}(f_a, [1.5], (; a = d1(4.0), m = sv_any)), NewtonRaphson())
    solve!(c_p9b)
    v_str = Vector{Any}(undef, 1)
    v_str[1] = "hello"
    reinit!(c_p9b; p = (; a = 9.0, m = v_str))
    @test ForwardDiff.value(solve!(c_p9b).u[1]) ≈ 3.0 atol = 1.0e-10
    @test c_p9b.p.m[1] == "hello"

    # P1-2: block UpperTriangular conflict path does not inject scalar Float64 into Matrix{Any}
    M_blk = Matrix{Matrix{Any}}(undef, 2, 2)
    M_blk[1, 1] = fill(Any[d1(4.0)][1], 1, 1)
    M_blk[1, 2] = fill(Any[d1(1.0)][1], 1, 1)
    M_blk[2, 1] = fill(Any[dbad(9.0)][1], 1, 1)
    M_blk[2, 2] = fill(Any[d1(2.0)][1], 1, 1)
    U_blk_s = NonlinearSolveBase.nodual_value(UpperTriangular(M_blk))
    @test eltype(parent(U_blk_s)) === Matrix{Any}
    @test !isassigned(parent(U_blk_s), 2, 1)
end
