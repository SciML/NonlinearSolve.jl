using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, SparseArrays, StaticArrays
using Test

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
