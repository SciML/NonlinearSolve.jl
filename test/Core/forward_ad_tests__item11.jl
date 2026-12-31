using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, SparseArrays, StaticArrays
using Test

struct OpaqueParams{T}
    a::T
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

mutable struct MutCyclicSciMLR5
    vals::Vector{Any}
    extra::Any
end
SciMLStructures.isscimlstructure(::MutCyclicSciMLR5) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::MutCyclicSciMLR5) =
    (s.vals, v -> MutCyclicSciMLR5(v, s.extra), true)
SciMLStructures.replace(::SciMLStructures.Tunable, s::MutCyclicSciMLR5, v) =
    MutCyclicSciMLR5(v, s.extra)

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
