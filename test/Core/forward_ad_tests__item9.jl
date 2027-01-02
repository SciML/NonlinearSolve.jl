using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, SparseArrays, StaticArrays
using Test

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
