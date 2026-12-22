using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, StaticArrays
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
            ), (call_name, make_cache) in (
                ("positional", prob -> init(prob, NewtonRaphson())),
                ("keyword", prob -> init(prob; alg = NewtonRaphson())),
            )
        @testset "$name ($call_name)" begin
            prob = NonlinearProblem((u, p) -> u .^ 2 .- getp(p), [1.0], p_of(a))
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
