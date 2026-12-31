using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, SparseArrays, StaticArrays
using Test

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

    nf_act = NonlinearFunction{false}((u, p) -> u .^ 2 .- p)
    primal_act = solve(
        NonlinearLeastSquaresProblem(
            nf_act, [1.5 1.5; 1.5 1.5], 4.0;
            lb = [0.0 0.0; 0.0 0.0], ub = [1.0 5.0; 5.0 5.0],
        ),
        TrustRegion(),
    )
    @test SciMLBase.successful_retcode(primal_act)
    @test primal_act.u ≈ [1.0 2.0; 2.0 2.0] atol = 1.0e-8
    d_oop_act = ForwardDiff.derivative(4.0) do a
        prob = NonlinearLeastSquaresProblem(
            nf_act, [1.5 1.5; 1.5 1.5], a;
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
