using NonlinearSolve, NonlinearSolveBase, SciMLBase, SciMLStructures
using ForwardDiff, LinearAlgebra, PolyesterForwardDiff, SparseArrays, StaticArrays
using Test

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
    tb_sr = @elapsed rb_sr = FDExt._has_step_range(b40)
    tb_zp = @elapsed rb_zp = FDExt._step_range_only_zero_partials(d(0.0), b40)
    @test !rb_sr && !rb_zp
    @test tb_sr < 0.5 && tb_zp < 0.5

    leaf20 = Any[d(3.0)]
    t20 = (leaf20, leaf20)
    for _ in 1:19
        t20 = (t20, t20)
    end
    FDExt._has_step_range(t20)
    FDExt._step_range_only_zero_partials(d(0.0), t20)
    tc_sr = @elapsed rc_sr = FDExt._has_step_range(t20)
    tc_zp = @elapsed rc_zp = FDExt._step_range_only_zero_partials(d(0.0), t20)
    @test !rc_sr && !rc_zp
    @test tc_sr < 0.5 && tc_zp < 0.5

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

@testset "R47 regressions" begin
    using LinearAlgebra, SparseArrays
    FDExt_r47 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P0-1: StripDual zero-partial outer Dual over inner Dual, and RetagDual N_d == 0
    T1 = typeof(ForwardDiff.Tag(exp, Float64))
    T2 = typeof(ForwardDiff.Tag(log, Float64))
    D2 = ForwardDiff.Dual{T2, Float64, 1}
    d2 = D2(3.0, ForwardDiff.Partials((1.0,)))
    d1_0 = ForwardDiff.Dual{T1}(d2, ForwardDiff.Partials{0, D2}(()))
    sol_z0 = solve(
        NonlinearProblem{false}((u, p) -> u^3 + u - p.a - p.b, 1.0, (; a = d1_0, b = d2)),
        NewtonRaphson(),
    )
    u_val = ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(sol_z0.u)))
    @test u_val^3 + u_val ≈ 6.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(sol_z0.u, 1))) ≈
        1.0 / (3 * u_val^2 + 1) atol = 1.0e-10

    # Properly ordered tags (Tag(exp) ≺ Tag(log)) accumulate both derivatives
    D2_ord = ForwardDiff.Dual{T1, Float64, 1}
    d2_ord = D2_ord(3.0, ForwardDiff.Partials((1.0,)))
    d1_0_ord = ForwardDiff.Dual{T2}(d2_ord, ForwardDiff.Partials{0, D2_ord}(()))
    sol_ord = solve(
        NonlinearProblem{false}((u, p) -> u^3 + u - p.a - p.b, 1.0, (; a = d1_0_ord, b = d2_ord)),
        NewtonRaphson(),
    )
    u_ord = ForwardDiff.value(ForwardDiff.value(sol_ord.u))
    @test u_ord^3 + u_ord ≈ 6.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol_ord.u), 1) ≈
        2.0 / (3 * u_ord^2 + 1) atol = 1.0e-10

    D0 = ForwardDiff.Dual{:r47_t0, Float64, 0}
    rt0 = FDExt_r47.RetagDual{:r47_tnew, D0}()(D0(3.0, ForwardDiff.Partials{0, Float64}(())))
    @test rt0 === ForwardDiff.Dual{:r47_tnew}(3.0, ForwardDiff.Partials{0, Float64}(()))

    # P0-2: cyclic sparse _TriSymHessWrapper conflict strip preserves wrapper type and cycle
    D1_c = ForwardDiff.Dual{ForwardDiff.Tag{:r47_sp1, Float64}, Float64, 1}
    D2_c = ForwardDiff.Dual{:r47_sp2, Float64, 1}
    for W in (UpperTriangular, LowerTriangular)
        idx_cyc = W === LowerTriangular ? 2 : 3
        nz_c = Any[
            D1_c(3.0, ForwardDiff.Partials((1.0,))),
            D2_c(99.0, ForwardDiff.Partials((1.0,))),
            D2_c(88.0, ForwardDiff.Partials((1.0,))),
            1.0,
        ]
        sp_c = SparseMatrixCSC{Any, Int}(2, 2, [1, 3, 5], [1, 2, 1, 2], nz_c)
        w_c = W(sp_c)
        sp_c.nzval[idx_cyc] = w_c
        s_c = FDExt_r47._strip_duals(w_c)
        @test s_c isa W{Any, <:SparseMatrixCSC}
        ci, cj = W === LowerTriangular ? (2, 1) : (1, 2)
        @test s_c[ci, cj] === s_c
        @test parent(s_c)[1, 1] === 3.0
    end
    for W in (UnitUpperTriangular, UpperHessenberg)
        nz_c = Any[
            D2_c(99.0, ForwardDiff.Partials((1.0,))),
            nothing,
            D1_c(3.0, ForwardDiff.Partials((1.0,))),
        ]
        sp_c = SparseMatrixCSC{Any, Int}(3, 3, [1, 2, 3, 4], [3, 1, 1], nz_c)
        w_c = W(sp_c)
        sp_c.nzval[2] = w_c
        s_c = FDExt_r47._strip_duals(w_c)
        @test s_c isa W{Any, <:SparseMatrixCSC}
        @test s_c[1, 2] === s_c
        @test parent(s_c)[1, 3] === 3.0
    end

    # P0-3: cyclic dense wrapper with non-Number Dual container in inactive slot
    A_r47 = Matrix{Any}(undef, 2, 2)
    u_r47 = UpperTriangular(A_r47)
    A_r47[1, 1] = D1_c(3.0, ForwardDiff.Partials((1.0,)))
    A_r47[1, 2] = u_r47
    A_r47[2, 2] = 1.0
    A_r47[2, 1] = [D2_c(99.0, ForwardDiff.Partials((1.0,)))]
    s_r47 = FDExt_r47._strip_duals(u_r47)
    @test s_r47[1, 1] === 3.0
    @test s_r47[1, 2] === s_r47
    @test !isassigned(parent(s_r47), 2, 1)

    # P2-2: reinit! with foreign-tag Dual u0 throws descriptive ArgumentError
    Df = ForwardDiff.Dual{ForwardDiff.Tag{typeof(sin), Float64}, Float64, 1}
    Di = ForwardDiff.Dual{ForwardDiff.Tag{typeof(identity), Float64}, Float64, 1}
    c_nr = init(
        NonlinearProblem{false}((u, p) -> u^2 - p, 1.5, Di(4.0, ForwardDiff.Partials((1.0,)))),
        NewtonRaphson(),
    )
    @test_throws ArgumentError reinit!(c_nr, Df(1.0, ForwardDiff.Partials((1.0,))))
    c_nat = init(
        NonlinearProblem{false}((u, p) -> u^2 - p, 1.5, Di(4.0, ForwardDiff.Partials((1.0,)))),
        SimpleNewtonRaphson(),
    )
    @test_throws ArgumentError reinit!(c_nat, Df(1.0, ForwardDiff.Partials((1.0,))))
end

@testset "R48 regressions" begin
    # P0-1a: same-tag nested Duals (ForwardDiff.hessian) on IIP resid_prototype & init cache
    function f_r48!(du, u, p)
        du[1] = u[1]^2 - p[1] - p[2]
        du[2] = u[2]^2 - p[2]
        return nothing
    end
    expected_h = fill(-1 / (4 * 5^(3 / 2)), 2, 2)
    g_nr(x) = solve(
        NonlinearProblem(NonlinearFunction(f_r48!; resid_prototype = zeros(2)), [1.0, 1.0], x),
        NewtonRaphson(),
    ).u[1]
    @test ForwardDiff.hessian(g_nr, [2.0, 3.0]) ≈ expected_h atol = 1.0e-8

    g_snr(x) = solve(
        NonlinearProblem(NonlinearFunction(f_r48!; resid_prototype = zeros(2)), [1.0, 1.0], x),
        SimpleNewtonRaphson(),
    ).u[1]
    @test ForwardDiff.hessian(g_snr, [2.0, 3.0]) ≈ expected_h atol = 1.0e-8

    cache_types = DataType[]
    function g_init(x)
        prob = NonlinearProblem(
            NonlinearFunction(f_r48!; resid_prototype = zeros(2)), [1.0, 1.0], x
        )
        cache = init(prob, Broyden())
        push!(cache_types, typeof(cache))
        return solve!(cache).u[1]
    end
    @test ForwardDiff.hessian(g_init, [2.0, 3.0]) ≈ expected_h atol = 1.0e-8
    @test any(T -> T <: NonlinearSolveBase.NonlinearSolveForwardDiffCache, cache_types)

    # P0-3: 1D PermutedDimsArray over sparse vector does not overflow the stack
    T_r48 = typeof(ForwardDiff.Tag(identity, Float64))
    d_r48 = ForwardDiff.Dual{T_r48}(4.0, 1.0)
    sv_r48 = sparsevec([1], Union{typeof(d_r48), Float64}[d_r48], 2)
    p_pda1 = view(PermutedDimsArray(sv_r48, (1,)), 1:1)
    sol_pda1 = solve(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], p_pda1), NewtonRaphson())
    @test SciMLBase.successful_retcode(sol_pda1)
    @test ForwardDiff.value(sol_pda1.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(sol_pda1.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P0-4: reinit! lifting SparseMatrixCSC/SparseVector/Diagonal into non-concrete Array
    # and Symmetric(Matrix{Union{...}}) from Symmetric(SparseMatrixCSC)
    p0_u = Union{typeof(d_r48), Float64}[d_r48 1.0; 0.0 2.0]
    p0_any = Any[d_r48 1.0; 0.0 2.0]
    for p0 in (p0_u, p0_any), p_new in (sparse([1], [1], [9.0], 2, 2), Diagonal([9.0, 2.0]))
        c = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [1.0], p0), Broyden())
        reinit!(c, [1.0]; p = p_new)
        s = solve!(c)
        @test SciMLBase.successful_retcode(s)
        @test ForwardDiff.value(s.u[1]) ≈ 3.0 atol = 1.0e-10
    end

    pv0_u = Union{typeof(d_r48), Float64}[d_r48, 2.0]
    pv0_any = Any[d_r48, 2.0]
    for pv0 in (pv0_u, pv0_any)
        c = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], pv0), Broyden())
        reinit!(c, [1.0]; p = sparsevec([1], [9.0], 2))
        s = solve!(c)
        @test SciMLBase.successful_retcode(s)
        @test ForwardDiff.value(s.u[1]) ≈ 3.0 atol = 1.0e-10
    end

    cs = init(
        NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [1.0], Symmetric(p0_u, :U)), Broyden()
    )
    reinit!(cs, [1.0]; p = Symmetric(sparse([1], [1], [9.0], 2, 2), :U))
    ss = solve!(cs)
    @test SciMLBase.successful_retcode(ss)
    @test ForwardDiff.value(ss.u[1]) ≈ 3.0 atol = 1.0e-10
end

@testset "R49 regressions" begin
    FDExt_r49 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P0-1: mixed-depth same-tag Symbol Duals in _SanitizeAndRetag
    D1_sm = ForwardDiff.Dual{:sym_mix, Float64, 1}
    D2_sm = ForwardDiff.Dual{:sym_mix, D1_sm, 1}
    a2_sm = D2_sm(
        D1_sm(4.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((D1_sm(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    b1_sm = D1_sm(3.0, ForwardDiff.Partials((1.0,)))
    ref_sm = sqrt(a2_sm + b1_sm)

    sol_sm = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - (p.a + p.b)], [1.0], (a = a2_sm, b = b1_sm)),
        NewtonRaphson(),
    )
    u_sm = sol_sm.u[1]
    @test ForwardDiff.value(ForwardDiff.value(u_sm)) ≈
        ForwardDiff.value(ForwardDiff.value(ref_sm)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(u_sm), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ref_sm), 1) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(u_sm, 1)) ≈
        ForwardDiff.value(ForwardDiff.partials(ref_sm, 1)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_sm, 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ref_sm, 1), 1) atol = 1.0e-10

    b0_sm = ForwardDiff.Dual{:sym_mix, Float64, 0}(3.0, ForwardDiff.Partials{0, Float64}(()))
    san_sm = FDExt_r49._build_sanitizer(a2_sm)
    sr_sm = FDExt_r49._SanitizeAndRetag{ForwardDiff.Tag{:r49_out, Float64}, D2_sm}(san_sm)
    r_b0 = sr_sm(b0_sm)
    @test ForwardDiff.value(r_b0) === 3.0
    @test ForwardDiff.partials(r_b0, 1) === 0.0

    sol_smv = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - (p.a + p.b[1])], [1.0], (a = a2_sm, b = D1_sm[b1_sm])),
        NewtonRaphson(),
    )
    u_smv = sol_smv.u[1]
    @test ForwardDiff.value(ForwardDiff.partials(u_smv, 1)) ≈
        ForwardDiff.value(ForwardDiff.partials(ref_sm, 1)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(u_smv, 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ref_sm, 1), 1) atol = 1.0e-10

    # P0-3: cyclic wrapper lifting / reinit! on Transpose, Adjoint, and SubArray(Transpose)
    D_r49 = ForwardDiff.Dual{ForwardDiff.Tag{:r49_cyc, Float64}, Float64, 1}
    d_r49 = D_r49(3.0, ForwardDiff.Partials((1.0,)))

    for wrapper_fn in (Transpose, Adjoint)
        M_d = Matrix{Union{D_r49, AbstractMatrix}}(undef, 2, 2)
        W_d = wrapper_fn(M_d)
        M_d[1, 1] = d_r49
        M_d[2, 2] = d_r49
        M_d[2, 1] = d_r49
        M_d[1, 2] = W_d

        c = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [1.0], W_d), Broyden())
        s1 = solve!(c)
        @test SciMLBase.successful_retcode(s1)
        @test ForwardDiff.value(s1.u[1]) ≈ sqrt(3.0) atol = 1.0e-10

        M_p = Matrix{Union{Float64, AbstractMatrix}}(undef, 2, 2)
        M_p[1, 1] = 9.0
        M_p[2, 2] = 4.0
        M_p[1, 2] = 4.0
        M_p[2, 1] = wrapper_fn(M_p)

        reinit!(c; p = M_p)
        s2 = solve!(c)
        @test SciMLBase.successful_retcode(s2)
        @test ForwardDiff.value(s2.u[1]) ≈ 3.0 atol = 1.0e-10

        lifted_w = FDExt_r49._lift_to_dual_p(W_d, wrapper_fn(M_p))
        @test lifted_w isa typeof(W_d)
        @test ForwardDiff.value(parent(lifted_w)[1, 1]) ≈ 9.0 atol = 1.0e-10
        M_p2 = Matrix{Union{Float64, AbstractMatrix}}(undef, 2, 2)
        W_p2 = wrapper_fn(M_p2)
        M_p2[1, 1] = 9.0
        M_p2[2, 2] = 4.0
        M_p2[2, 1] = 4.0
        M_p2[1, 2] = W_p2
        lifted_w2 = FDExt_r49._lift_to_dual_p(W_d, W_p2)
        @test lifted_w2 isa typeof(W_d)
        @test parent(lifted_w2)[1, 2] === lifted_w2
    end

    Mv_d = Matrix{Union{D_r49, AbstractMatrix}}(undef, 2, 2)
    Vv_d = view(Transpose(Mv_d), 1:2, 1:2)
    Mv_d[1, 1] = d_r49
    Mv_d[2, 2] = d_r49
    Mv_d[2, 1] = d_r49
    Mv_d[1, 2] = Vv_d
    cv = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [1.0], Vv_d), Broyden())
    @test SciMLBase.successful_retcode(solve!(cv))
    Mv_p = Matrix{Union{Float64, AbstractMatrix}}(undef, 2, 2)
    Mv_p[1, 1] = 9.0
    Mv_p[2, 2] = 4.0
    Mv_p[1, 2] = 4.0
    Mv_p[2, 1] = Transpose(Mv_p)
    reinit!(cv; p = Mv_p)
    sv2 = solve!(cv)
    @test SciMLBase.successful_retcode(sv2)
    @test ForwardDiff.value(sv2.u[1]) ≈ 3.0 atol = 1.0e-10

    lifted_v = FDExt_r49._lift_to_dual_p(Vv_d, Mv_p)
    @test lifted_v isa typeof(Vv_d)
end

@testset "R50 regressions" begin
    FDExt_r50 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    T1 = typeof(ForwardDiff.Tag(identity, Float64))
    T2 = typeof(ForwardDiff.Tag(exp, Float64))
    D1 = ForwardDiff.Dual{T1, Float64, 1}
    d1 = D1(4.0, ForwardDiff.Partials((1.0,)))

    # P0-2a: reinit! on non-concrete LA structured arrays with Matrix{Float64}
    for (p0, pnew) in (
            (Diagonal(Union{D1, Float64}[d1, 2.0]), [9.0 0.0; 0.0 4.0]),
            (Transpose(Diagonal(Union{D1, Float64}[d1, 2.0])), [9.0 0.0; 0.0 4.0]),
        )
        c = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [1.0], p0), Broyden())
        @test SciMLBase.successful_retcode(solve!(c))
        reinit!(c, [1.0]; p = pnew)
        s = solve!(c)
        @test SciMLBase.successful_retcode(s)
        @test ForwardDiff.value(s.u[1]) ≈ 3.0 atol = 1.0e-10
    end

    # UpperTriangular{Any} direct lift (SciMLBase.promote_u0 hits diagzero(Any) upstream)
    ut_any = UpperTriangular(Any[d1 1.0; 0.0 2.0])
    lifted_ut = FDExt_r50._lift_to_dual_p(ut_any, [9.0 1.0; 0.0 4.0])
    @test lifted_ut isa typeof(ut_any)
    @test ForwardDiff.value(lifted_ut[1, 1]) ≈ 9.0

    # P0-2b: reinit! on Dict{Symbol, Union{Matrix{D1}, Diagonal{Any}}} with valid Diagonal{Any}
    pd0 = Dict{Symbol, Union{Matrix{D1}, Diagonal{Any}}}(:m => D1[d1 d1; d1 d1])
    cd = init(NonlinearProblem((u, p) -> [u[1]^2 - p[:m][1, 1]], [1.0], pd0), Broyden())
    @test SciMLBase.successful_retcode(solve!(cd))
    reinit!(cd, [1.0]; p = Dict{Symbol, Diagonal{Any}}(:m => Diagonal(Any[9.0, 4.0])))
    sd = solve!(cd)
    @test SciMLBase.successful_retcode(sd)
    @test ForwardDiff.value(sd.u[1]) ≈ 3.0 atol = 1.0e-10

    # P1-1: cyclic view over SparseMatrixCSC and Diagonal
    sp = SparseMatrixCSC{Union{D1, SubArray}, Int}(
        2, 2, [1, 3, 5], [1, 2, 1, 2], Union{D1, SubArray}[d1, d1, d1, d1]
    )
    v_sp = view(sp, 1:2, 1:2)
    sp.nzval[3] = v_sp
    M_cyc = Matrix{Union{Float64, AbstractMatrix}}(undef, 2, 2)
    M_cyc[1, 1] = 9.0
    M_cyc[2, 1] = 4.0
    M_cyc[2, 2] = 4.0
    M_cyc[1, 2] = M_cyc
    lifted_sp = FDExt_r50._lift_to_dual_p(v_sp, M_cyc)
    @test lifted_sp isa typeof(v_sp)
    @test ForwardDiff.value(lifted_sp[1, 1]) ≈ 9.0
    @test lifted_sp[1, 2] === lifted_sp

    dg_d = Diagonal(Union{D1, SubArray}[d1, d1])
    v_dg = view(dg_d, 1:2, 1:2)
    dg_d.diag[1] = v_dg
    dg_p = Diagonal(Union{Float64, AbstractMatrix}[9.0, 4.0])
    dg_p.diag[1] = dg_p
    lifted_dg = FDExt_r50._lift_to_dual_p(v_dg, dg_p)
    @test lifted_dg isa typeof(v_dg)
    @test lifted_dg[1, 1] === lifted_dg

    # P1-2a: N=0 same-tag Dual p into N=1 cache
    c1 = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.0], (a = d1,)), Broyden())
    @test SciMLBase.successful_retcode(solve!(c1))
    d0 = ForwardDiff.Dual{T1, Float64, 0}(9.0, ForwardDiff.Partials{0, Float64}(()))
    reinit!(c1, [1.0]; p = (a = d0,))
    s0 = solve!(c1)
    @test SciMLBase.successful_retcode(s0)
    @test ForwardDiff.value(s0.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s0.u[1], 1) == 0.0

    # P1-2b: foreign-tag Dual p in NamedTuple, Vector{Any}, and mixed Vector{Any}
    d2 = ForwardDiff.Dual{T2, Float64, 1}(9.0, ForwardDiff.Partials((1.0,)))
    @test_throws ArgumentError reinit!(c1, [1.0]; p = (a = d2,))
    c2 = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], Any[d1]), Broyden())
    @test SciMLBase.successful_retcode(solve!(c2))
    @test_throws ArgumentError reinit!(c2, [1.0]; p = Any[d2])
    @test_throws ArgumentError reinit!(c2, [1.0]; p = Any[d1, d2])
end


@testset "R51 regressions" begin
    FDExt_r51 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    T1 = typeof(ForwardDiff.Tag(identity, Float64))
    D1 = ForwardDiff.Dual{T1, Float64, 1}
    D1_0 = ForwardDiff.Dual{T1, Float64, 0}
    D1_2 = ForwardDiff.Dual{T1, Float64, 2}
    d1 = D1(4.0, ForwardDiff.Partials((1.0,)))
    d1_0 = D1_0(9.0, ForwardDiff.Partials{0, Float64}(()))
    d1_2 = D1_2(9.0, ForwardDiff.Partials((1.0, 2.0)))

    # P0-2: N=0 same-tag Dual u0 in solve, scalar iszero(Ju), and reinit!
    s_u0_0 = solve(NonlinearProblem((u, p) -> u .^ 2 .- p, [d1_0], [d1]), Broyden())
    @test SciMLBase.successful_retcode(s_u0_0)
    @test ForwardDiff.value(s_u0_0.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_u0_0.u[1], 1) ≈ 0.25 atol = 1.0e-10

    Ds = ForwardDiff.Dual{:r51_bm_sym, Float64, 1}
    Ds0 = ForwardDiff.Dual{:r51_bm_sym, Float64, 0}
    s_sc_0 = solve(
        NonlinearProblem(
            (u, p) -> 0.0 * u + 0.0 * p,
            Ds0(1.0, ForwardDiff.Partials{0, Float64}(())),
            Ds(4.0, ForwardDiff.Partials((1.0,))),
        ),
        Broyden(),
    )
    @test ForwardDiff.value(s_sc_0.u) == 1.0
    @test ForwardDiff.partials(s_sc_0.u, 1) == 0.0

    c_u0_br = init(NonlinearProblem((u, p) -> u .^ 2 .- p, [1.0], [d1]), Broyden())
    reinit!(c_u0_br, [d1_0]; p = [d1])
    s_u0_br = solve!(c_u0_br)
    @test SciMLBase.successful_retcode(s_u0_br)
    @test ForwardDiff.value(s_u0_br.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_u0_br.u[1], 1) ≈ 0.25 atol = 1.0e-10

    c_u0_nat = init(NonlinearProblem((u, p) -> u .^ 2 .- p.a, [1.0], (; a = d1)), NewtonRaphson())
    reinit!(c_u0_nat, [d1_0]; p = (; a = d1))
    s_u0_nat = solve!(c_u0_nat)
    @test SciMLBase.successful_retcode(s_u0_nat)
    @test ForwardDiff.value(s_u0_nat.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_u0_nat.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P0-3: mismatched-N same-tag Duals in reinit! on Vector{Any} / Dict{Symbol, Any}
    c0_any = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], Any[d1_0]), Broyden())
    @test SciMLBase.successful_retcode(solve!(c0_any))
    @test_throws ArgumentError reinit!(c0_any, [1.0]; p = Any[d1])

    c1_any = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], Any[d1]), Broyden())
    @test SciMLBase.successful_retcode(solve!(c1_any))
    @test_throws ArgumentError reinit!(c1_any, [1.0]; p = Any[d1_2])
    reinit!(c1_any, [1.0]; p = Any[d1_0])
    s1_0 = solve!(c1_any)
    @test SciMLBase.successful_retcode(s1_0)
    @test ForwardDiff.value(s1_0.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s1_0.u[1], 1) == 0.0

    c0_dict = init(
        NonlinearProblem((u, p) -> [u[1]^2 - p[:a]], [1.0], Dict{Symbol, Any}(:a => d1_0)),
        Broyden(),
    )
    @test_throws ArgumentError reinit!(c0_dict, [1.0]; p = Dict{Symbol, Any}(:a => d1))

    # P1-1: N=0 -> N same-tag Dual p widening for concrete arrays and ranges
    for (p0, pnew) in (
            ([d1], [d1_0]),
            (SA[d1], SA[d1_0]),
            (Diagonal([d1]), Diagonal([d1_0])),
            (sparse([1], [1], [d1], 2, 2), sparse([1], [1], [d1_0], 2, 2)),
            (LinRange(d1, d1 + 1, 3), LinRange(d1_0, d1_0 + 1, 3)),
            (UnitRange(d1, d1 + 2), UnitRange(d1_0, d1_0 + 2)),
            (StepRangeLen(d1, one(d1), 3), StepRangeLen(d1_0, one(d1_0), 3)),
            (StepRange(d1, one(d1), d1 + 2), StepRange(d1_0, one(d1_0), d1_0 + 2)),
        )
        c_w = init(NonlinearProblem((u, p) -> [u[1]^2 - first(p)], [1.0], p0), Broyden())
        reinit!(c_w, [1.0]; p = pnew)
        s_w = solve!(c_w)
        @test SciMLBase.successful_retcode(s_w)
        @test ForwardDiff.value(s_w.u[1]) ≈ 3.0 atol = 1.0e-10
        @test ForwardDiff.partials(s_w.u[1], 1) == 0.0
    end

    # P1-3: SubArray with repeated CartesianIndex{0} over 0-D Array
    v_ci0 = view(fill(d1), [CartesianIndex(), CartesianIndex()])
    c_ci0 = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], v_ci0), Broyden())
    @test SciMLBase.successful_retcode(solve!(c_ci0))
    reinit!(c_ci0, [1.0]; p = [9.0, 9.0])
    s_ci0 = solve!(c_ci0)
    @test SciMLBase.successful_retcode(s_ci0)
    @test ForwardDiff.value(s_ci0.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_ci0.u[1], 1) == 0.0
    @test_throws ArgumentError reinit!(c_ci0, [1.0]; p = [9.0, 10.0])

    # P2-1: _fill_rewrapped_parent! structural unit into Union{Float32, D1} sparse matrix
    dst_sp = SparseMatrixCSC{Union{Float32, D1}, Int}(2, 2, [1, 1, 1], Int[], Union{Float32, D1}[])
    src_ut = UnitUpperTriangular(Float32[9.0 2.0; 0.0 9.0])
    FDExt_r51._fill_rewrapped_parent!(dst_sp, src_ut)
    @test dst_sp[1, 1] isa Union{Float32, D1}
    @test ForwardDiff.value(dst_sp[1, 1]) == 1.0
    @test dst_sp[2, 2] isa Union{Float32, D1}
    @test ForwardDiff.value(dst_sp[2, 2]) == 1.0
    @test dst_sp[1, 2] === Float32(2)
end


@testset "R52 regressions" begin
    FDExt_r52 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    d52(v) = ForwardDiff.Dual{:r52_t}(v, 1.0)

    # P0-1: repeated CartesianIndex{0} with Int-before-CI{0}, Colon-before-CI{0}, 2D CI{0}
    A52 = [d52(1.0) d52(2.0); d52(3.0) d52(4.0)]
    v52a = view(A52, 1, fill(CartesianIndex(), 2), :)
    c52a = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - (p[1, 1] + 10p[1, 2] + 100p[2, 1] + 1000p[2, 2])], [0.0], v52a
        ),
        NewtonRaphson(),
    )
    @test_throws ArgumentError reinit!(c52a; p = [1.0 1.0; 2.0 2.0])

    A52_23 = [d52(1.0) d52(2.0) d52(3.0); d52(4.0) d52(5.0) d52(6.0)]
    c52b = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - sum(p)], [0.0], view(A52_23, 1, fill(CartesianIndex(), 2), :)
        ),
        NewtonRaphson(),
    )
    reinit!(c52b; p = [10.0 20.0 30.0; 10.0 20.0 30.0])
    s52b = solve!(c52b)
    @test SciMLBase.successful_retcode(s52b)
    @test ForwardDiff.value(s52b.u[1]) ≈ 120.0 atol = 1.0e-10

    c52c = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - sum(p)], [0.0], view(A52_23, 1, :, fill(CartesianIndex(), 2))
        ),
        NewtonRaphson(),
    )
    reinit!(c52c; p = repeat([10.0, 20.0, 30.0], 1, 2))
    s52c = solve!(c52c)
    @test SciMLBase.successful_retcode(s52c)
    @test ForwardDiff.value(s52c.u[1]) ≈ 120.0 atol = 1.0e-10

    c52d = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - sum(p)], [0.0],
            view([d52(1.0), d52(2.0), d52(3.0)], :, fill(CartesianIndex(), 2, 2)),
        ),
        NewtonRaphson(),
    )
    reinit!(c52d; p = repeat([10.0, 20.0, 30.0], 1, 2, 2))
    s52d = solve!(c52d)
    @test SciMLBase.successful_retcode(s52d)
    @test ForwardDiff.value(s52d.u[1]) ≈ 240.0 atol = 1.0e-10

    # P1-1: _map_subarray conflict path with repeated CartesianIndex{0}
    A52_conf = Any[
        ForwardDiff.Dual{:r52_a}(2.0, 1.0) ForwardDiff.Dual{:r52_b}(99.0, 1.0);
        ForwardDiff.Dual{:r52_a}(3.0, 1.0) ForwardDiff.Dual{:r52_b}(88.0, 1.0)
    ]
    v52_conf = view(A52_conf, :, 1, fill(CartesianIndex(), 2))
    s52_conf = solve(
        NonlinearProblem{false}((u, p) -> [u[1] - sum(p)], [1.0], v52_conf),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s52_conf)
    @test ForwardDiff.value(s52_conf.u[1]) ≈ 10.0 atol = 1.0e-10
    @test ForwardDiff.partials(s52_conf.u[1], 1) ≈ 4.0 atol = 1.0e-10

    # P2-1(2): non-concrete StaticArray SubArray nested Complex{Dual} lift
    D52 = ForwardDiff.Dual{:r52_t, Float64, 1}
    sv_t = view(SVector{2, Union{Float64, Complex{D52}}}(Complex(d52(2.0), d52(1.0)), 3.0), 1:2)
    sv_l = FDExt_r52._lift_to_dual_p(sv_t, [Complex(5.0, 6.0), 7.0])
    @test sv_l isa typeof(sv_t)
    @test ForwardDiff.value(real(sv_l[1])) == 5.0
    @test ForwardDiff.value(imag(sv_l[1])) == 6.0

    # Empty repeated CartesianIndex{0} dim does not throw BoundsError
    v_empty_ci0 = view(A52, 1, fill(CartesianIndex(), 0), :)
    e_res = FDExt_r52._collapse_ci0_output(v_empty_ci0, Matrix{Float64}(undef, 0, 2), [1, 2])
    @test size(e_res) == (1, 2)
end


struct _R53UnstripBox{X}
    x::X
end

@testset "R53 regressions" begin
    # P0-1: same-tag nested Dual alongside shallower unstrippable struct
    f53(u, p) = u^2 - (p.a + p.box.x)
    Tstd53 = typeof(ForwardDiff.Tag(sin, Float64))
    p53 = (
        a = ForwardDiff.Dual{Tstd53}(
            ForwardDiff.Dual{Tstd53}(2.0, 1.0), ForwardDiff.Dual{Tstd53}(3.0, 0.0)
        ),
        box = _R53UnstripBox(ForwardDiff.Dual{Tstd53}(5.0, 7.0)),
    )
    ref53 = sqrt(p53.a + p53.box.x)
    sol53_nl = solve(NonlinearProblem(f53, 2.5, p53), NewtonRaphson())
    @test ForwardDiff.value(ForwardDiff.value(sol53_nl.u)) ≈
        ForwardDiff.value(ForwardDiff.value(ref53)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol53_nl.u), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ref53), 1) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(sol53_nl.u, 1)) ≈
        ForwardDiff.value(ForwardDiff.partials(ref53, 1)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(sol53_nl.u, 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ref53, 1), 1) atol = 1.0e-10

    # P0-3: repeated CI{0} SubArray over non-concrete Array rejects distinct values
    arr_any53 = Any[ForwardDiff.Dual{:r53_ci}(4.0, 1.0)]
    v_ci0_53 = view(arr_any53, 1:1, fill(CartesianIndex(), 2))
    c_ci0_53 = init(
        NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [1.5], v_ci0_53),
        NewtonRaphson(),
    )
    @test_throws ArgumentError reinit!(c_ci0_53; p = Any[4.0 9.0])
    reinit!(c_ci0_53; p = Any[9.0 9.0])
    @test ForwardDiff.value(solve!(c_ci0_53).u[1]) ≈ 3.0 atol = 1.0e-10

    # P1-1: _collapse_ci0_output handles #undef safely and symmetrically
    arr_undef53 = Vector{Any}(undef, 3)
    arr_undef53[1] = ForwardDiff.Dual{:r53_t}(4.0, 1.0)
    arr_undef53[3] = ForwardDiff.Dual{:r53_other}(99.0, 1.0)
    v_undef53 = view(arr_undef53, 1:2, fill(CartesianIndex(), 2))
    s_undef53 = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p[1, 1]], [1.5], v_undef53),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_undef53)
    @test ForwardDiff.value(s_undef53.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_undef53.u[1], 1) ≈ 0.25 atol = 1.0e-10
    FDExt_r53 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    m_mix1 = Matrix{Any}(undef, 1, 2); m_mix1[1, 1] = 3.0
    m_mix2 = Matrix{Any}(undef, 1, 2); m_mix2[1, 2] = 3.0
    v_mix53 = view(Any[1.0], 1:1, fill(CartesianIndex(), 2))
    @test_throws ArgumentError FDExt_r53._collapse_ci0_output(v_mix53, m_mix1, [1])
    @test_throws ArgumentError FDExt_r53._collapse_ci0_output(v_mix53, m_mix2, [1])
end


struct _R54HalfSciML{A, B}
    tunable::A
    hidden::B
end
SciMLStructures.isscimlstructure(::_R54HalfSciML) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_R54HalfSciML) =
    (p.tunable, v -> _R54HalfSciML(v, p.hidden), false)
SciMLStructures.replace(::SciMLStructures.Tunable, p::_R54HalfSciML, v) =
    _R54HalfSciML(v, p.hidden)

struct _R54MetaVec{T, M} <: AbstractVector{T}
    data::Vector{T}
    meta::M
end
Base.size(v::_R54MetaVec) = size(v.data)
Base.getindex(v::_R54MetaVec, i::Int) = v.data[i]
Base.map(f, v::_R54MetaVec) = _R54MetaVec(map(f, v.data), v.meta)

@testset "R54 regressions" begin
    FDExt_r54 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    D1 = ForwardDiff.Dual{ForwardDiff.Tag{:r54_p1, Float64}, Float64, 1}
    D1n = ForwardDiff.Dual{ForwardDiff.Tag{:r54_p1, Float64}, D1, 1}
    d1(x, p = 1.0) = D1(x, ForwardDiff.Partials((p,)))
    d1n(x, p1 = 1.0, p2 = 1.0, p12 = 0.0) =
        D1n(d1(x, p1), ForwardDiff.Partials((d1(p2, p12),)))

    # P0-1: shallower unstrippable same-tag Dual alongside deeper strippable Dual
    c54 = d1(1.0, 1.0) + d1n(3.0, 1.0, 1.0, 0.0)
    u_ref = solve(NonlinearProblem((u, c) -> [u[1]^3 + u[1] - c], [1.0], c54), Broyden()).u[1]
    for (p_case, f_case) in (
            (
                Dict(d1(1.0, 1.0) => d1n(3.0, 1.0, 1.0, 0.0)),
                (u, p) -> [u[1]^3 + u[1] - sum(k + v for (k, v) in p)],
            ),
            (
                Base.ImmutableDict(d1(1.0, 1.0) => d1n(3.0, 1.0, 1.0, 0.0)),
                (u, p) -> [u[1]^3 + u[1] - sum(k + v for (k, v) in p)],
            ),
            (
                _R54HalfSciML([d1n(3.0, 1.0, 1.0, 0.0)], d1(1.0, 1.0)),
                (u, p) -> [u[1]^3 + u[1] - (p.tunable[1] + p.hidden)],
            ),
            (
                _R54MetaVec([d1n(3.0, 1.0, 1.0, 0.0)], d1(1.0, 1.0)),
                (u, p) -> [u[1]^3 + u[1] - (p[1] + p.meta)],
            ),
        )
        @test !FDExt_r54._is_stripped(p_case, FDExt_r54._strip_duals(p_case))
        u_sol = solve(NonlinearProblem(f_case, [1.0], p_case), Broyden()).u[1]
        @test ForwardDiff.partials(ForwardDiff.value(u_sol), 1) ≈
            ForwardDiff.partials(ForwardDiff.value(u_ref), 1) atol = 1.0e-10
        @test ForwardDiff.value(ForwardDiff.partials(u_sol, 1)) ≈
            ForwardDiff.value(ForwardDiff.partials(u_ref, 1)) atol = 1.0e-10
    end

    # P0-2: cyclic immutable wrappers (SubArray, UpperTriangular) with nested Duals
    A54 = Vector{Any}(undef, 2)
    A54[1] = d1n(3.0)
    v54 = view(A54, 1:2)
    A54[2] = v54
    s_v54 = solve(NonlinearProblem((u, p) -> [u[1]^3 + u[1] - p[1]], [1.0], v54), Broyden())
    @test SciMLBase.successful_retcode(s_v54)

    M54 = Matrix{Any}(undef, 2, 2)
    M54[1, 1] = d1n(3.0); M54[2, 1] = 0.0; M54[2, 2] = 1.0
    U54 = UpperTriangular(M54)
    M54[1, 2] = U54
    s_u54_strip = FDExt_r54._strip_duals(U54)
    @test FDExt_r54._is_stripped(U54, s_u54_strip)

    # P1-1: immutable DAG scaling in _is_stripped (no exponential blowup)
    x_dag = [d1n(3.0)]
    for _ in 1:18
        x_dag = (x_dag, x_dag)
    end
    s_dag = FDExt_r54._strip_duals(x_dag)
    @test FDExt_r54._is_stripped(x_dag, s_dag)
    t_dag = @elapsed FDExt_r54._is_stripped(x_dag, s_dag)
    @test t_dag < 0.2

    # P1-4: nested Dual inner N=0 widening and inner N mismatch
    T_out54 = typeof(ForwardDiff.Tag(:r54_o, Float64))
    T_in54 = typeof(ForwardDiff.Tag(:r54_i, Float64))
    Din2 = ForwardDiff.Dual{T_in54, Float64, 2}
    Din0 = ForwardDiff.Dual{T_in54, Float64, 0}
    Din3 = ForwardDiff.Dual{T_in54, Float64, 3}
    D_out2 = ForwardDiff.Dual{T_out54, Din2, 1}
    D_out0 = ForwardDiff.Dual{T_out54, Din0, 1}
    D_out3 = ForwardDiff.Dual{T_out54, Din3, 1}
    p0_54 = (
        a = D_out2(
            Din2(3.0, ForwardDiff.Partials((1.0, 0.0))),
            ForwardDiff.Partials((Din2(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
        ),
    )
    p_z_54 = (
        a = D_out0(
            Din0(4.0, ForwardDiff.Partials{0, Float64}(())),
            ForwardDiff.Partials((Din0(1.0, ForwardDiff.Partials{0, Float64}(())),)),
        ),
    )
    p_bad_54 = (
        a = D_out3(
            Din3(4.0, ForwardDiff.Partials((1.0, 0.0, 0.0))),
            ForwardDiff.Partials((Din3(1.0, ForwardDiff.Partials((0.0, 0.0, 0.0))),)),
        ),
    )
    c_n54 = init(NonlinearProblem((u, p) -> [u[1]^3 + u[1] - p.a], [1.0], p0_54), Broyden())
    reinit!(c_n54; p = p_z_54)
    s_n54 = solve!(c_n54)
    @test SciMLBase.successful_retcode(s_n54)
    @test ForwardDiff.value(ForwardDiff.value(s_n54.u[1]))^3 +
        ForwardDiff.value(ForwardDiff.value(s_n54.u[1])) ≈ 4.0 atol = 1.0e-10
    @test_throws ArgumentError reinit!(c_n54; p = p_bad_54)

    # P1-6: SparseMatrixCSC{Any} / SparseVector{Any} with #undef in nzval
    nz54 = Vector{Any}(undef, 2)
    nz54[1] = d1(3.0)
    sp54 = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], nz54)
    sv54 = SparseVector(2, [1, 2], nz54)
    @test FDExt_r54._dual_zero(view(sp54, 1:2, 1:2)) isa D1
    @test FDExt_r54._dual_zero(UpperTriangular(sp54)) isa D1
    @test FDExt_r54._dual_zero(view(sv54, 1:2)) isa D1
end

struct _R55MetaMat{T, M} <: AbstractMatrix{T}
    data::Matrix{T}
    meta::M
end
Base.size(m::_R55MetaMat) = size(m.data)
Base.getindex(m::_R55MetaMat, i::Int, j::Int) = m.data[i, j]
Base.map(f, m::_R55MetaMat) = _R55MetaMat(map(f, m.data), m.meta)

struct _R55TagEarly end
struct _R55TagLate end
struct _R55UnstripBox{X}
    x::X
end

@testset "R55 regressions" begin
    FDExt_r55 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P0-1a & P0-1b: _has_unstripped_tag checks custom AbstractArray metadata under
    # SubArray and _TriSymHessWrapper (when ps !== po)
    T55 = typeof(ForwardDiff.Tag(sin, Float64))
    D1_55 = ForwardDiff.Dual{T55, Float64, 1}
    D2_55 = ForwardDiff.Dual{T55, D1_55, 1}
    d1_55 = D1_55(5.0, ForwardDiff.Partials((7.0,)))
    d2_55 = D2_55(
        D1_55(2.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((D1_55(3.0, ForwardDiff.Partials((0.0,))),)),
    )
    z2_55 = D2_55(
        D1_55(0.0, ForwardDiff.Partials((0.0,))),
        ForwardDiff.Partials((D1_55(0.0, ForwardDiff.Partials((0.0,))),)),
    )
    o2_55 = D2_55(
        D1_55(1.0, ForwardDiff.Partials((0.0,))),
        ForwardDiff.Partials((D1_55(0.0, ForwardDiff.Partials((0.0,))),)),
    )

    p_sub_55 = (a = d2_55, b = view(_R55MetaMat([1.0 2.0; 3.0 4.0], d1_55), 1:2, 1:2))
    @test !FDExt_r55._is_stripped(p_sub_55, FDExt_r55._strip_duals(p_sub_55))
    sol_sub_55 = solve(
        NonlinearProblem(
            (u, p) -> u^2 - (p.a + parent(p.b).meta + p.b[1, 1]), 2.5, p_sub_55
        ),
        NewtonRaphson(),
    )
    ref_sub_55 = sqrt(d2_55 + d1_55 + 1.0)
    @test ForwardDiff.value(ForwardDiff.value(sol_sub_55.u)) ≈
        ForwardDiff.value(ForwardDiff.value(ref_sub_55)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol_sub_55.u), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ref_sub_55), 1) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(sol_sub_55.u, 1)) ≈
        ForwardDiff.value(ForwardDiff.partials(ref_sub_55, 1)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(sol_sub_55.u, 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ref_sub_55, 1), 1) atol = 1.0e-10

    p_ut_55 = UpperTriangular(_R55MetaMat([d2_55 z2_55; z2_55 o2_55], d1_55))
    @test !FDExt_r55._is_stripped(p_ut_55, FDExt_r55._strip_duals(p_ut_55))
    sol_ut_55 = solve(
        NonlinearProblem((u, p) -> u^2 - (p[1, 1] + parent(p).meta), 2.5, p_ut_55),
        NewtonRaphson(),
    )
    ref_ut_55 = sqrt(d2_55 + d1_55)
    @test ForwardDiff.value(ForwardDiff.value(sol_ut_55.u)) ≈
        ForwardDiff.value(ForwardDiff.value(ref_ut_55)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(sol_ut_55.u), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ref_ut_55), 1) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(sol_ut_55.u, 1)) ≈
        ForwardDiff.value(ForwardDiff.partials(ref_ut_55, 1)) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(sol_ut_55.u, 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ref_ut_55, 1), 1) atol = 1.0e-10

    # P0-2: StripDual must not strip inner Td nested inside Dual{Ti, Dual{To}} (Ti ≺ To)
    Te55 = typeof(ForwardDiff.Tag(_R55TagEarly(), Float64))
    Tl55 = typeof(ForwardDiff.Tag(_R55TagLate(), Float64))
    Dp55 = promote_type(ForwardDiff.Dual{Te55, Float64, 1}, ForwardDiff.Dual{Tl55, Float64, 1})
    To55 = Dp55.parameters[1]
    Ti55 = To55 === Tl55 ? Te55 : Tl55
    Do55 = ForwardDiff.Dual{To55, Float64, 1}
    Di_o55 = ForwardDiff.Dual{Ti55, Do55, 1}
    Doo55 = ForwardDiff.Dual{To55, Do55, 1}

    a_55 = Do55(2.0, ForwardDiff.Partials((1.0,)))
    b_55 = Di_o55(
        Do55(5.0, ForwardDiff.Partials((7.0,))),
        ForwardDiff.Partials((Do55(0.0, ForwardDiff.Partials((0.0,))),)),
    )
    p_inv_55 = (a = a_55, b = b_55)
    sol_inv_55 = solve(
        NonlinearProblem((u, p) -> u^2 - (p.a + p.b), 2.5, p_inv_55), NewtonRaphson()
    )
    ref_inv_55 = sqrt(a_55 + b_55)
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(sol_inv_55.u)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(ref_inv_55)), 1) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.partials(sol_inv_55.u, 1)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ForwardDiff.partials(ref_inv_55, 1)), 1) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(sol_inv_55.u, 1))) ≈
        ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(ref_inv_55, 1))) atol = 1.0e-10

    c_inv_55 = init(
        NonlinearProblem((u, p) -> u^2 - (p.a + p.b), 2.5, p_inv_55), NewtonRaphson()
    )
    a_55b = Do55(3.0, ForwardDiff.Partials((2.0,)))
    b_55b = Di_o55(
        Do55(6.0, ForwardDiff.Partials((5.0,))),
        ForwardDiff.Partials((Do55(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    reinit!(c_inv_55; p = (a = a_55b, b = b_55b))
    sol_inv_55b = solve!(c_inv_55)
    ref_inv_55b = sqrt(a_55b + b_55b)
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(sol_inv_55b.u)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(ref_inv_55b)), 1) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.partials(sol_inv_55b.u, 1)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ForwardDiff.partials(ref_inv_55b, 1)), 1) atol = 1.0e-10

    d_oo_55 = Doo55(
        Do55(2.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((Do55(3.0, ForwardDiff.Partials((0.0,))),)),
    )
    p_box_55 = (a = d_oo_55, box = _R55UnstripBox(b_55))
    sol_box_55 = solve(
        NonlinearProblem((u, p) -> u^2 - (p.a + p.box.x), 2.5, p_box_55), NewtonRaphson()
    )
    ref_box_55 = sqrt(d_oo_55 + b_55)
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(sol_box_55.u)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(ref_box_55)), 1) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(sol_box_55.u, 1))) ≈
        ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(ref_box_55, 1))) atol = 1.0e-10

    # P0-3: _dual_zero_runtime and _collect_dual_types! inspect custom AbstractArray
    # metadata under wrapped LA arrays
    Tc55 = typeof(ForwardDiff.Tag(cos, Float64))
    Dc1_55 = ForwardDiff.Dual{Tc55, Float64, 1}
    dc1_55 = Dc1_55(5.0, ForwardDiff.Partials((7.0,)))
    mm_any_55 = _R55MetaMat{Float64, Any}([1.0 2.0; 3.0 4.0], dc1_55)
    u_t_55 = UpperTriangular(Transpose(mm_any_55))
    v_u_55 = view(UpperTriangular(mm_any_55), 1:2, 1:2)
    @test FDExt_r55._dual_zero(u_t_55) isa Dc1_55
    @test FDExt_r55._dual_zero(v_u_55) isa Dc1_55
    sol_iv_55 = solve(
        IntervalNonlinearProblem(
            (t, p) -> t^2 - (p[1, 2] + parent(parent(p)).meta), (0.5, 5.0), u_t_55
        ),
        Brent(),
    )
    ref_iv_55 = sqrt(3.0 + dc1_55)
    @test ForwardDiff.value(sol_iv_55.u) ≈ ForwardDiff.value(ref_iv_55) atol = 1.0e-10
    @test ForwardDiff.partials(sol_iv_55.u, 1) ≈
        ForwardDiff.partials(ref_iv_55, 1) atol = 1.0e-10

    p_tup_55 = (a = Dc1_55(1.0, ForwardDiff.Partials((0.0,))), b = u_t_55)
    sol_tup_55 = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - (p.a + p.b[1, 2] + parent(parent(p.b)).meta)], [2.5], p_tup_55
        ),
        NewtonRaphson(),
    )
    ref_tup_55 = sqrt(p_tup_55.a + 3.0 + dc1_55)
    @test ForwardDiff.value(sol_tup_55.u[1]) ≈ ForwardDiff.value(ref_tup_55) atol = 1.0e-10
    @test ForwardDiff.partials(sol_tup_55.u[1], 1) ≈
        ForwardDiff.partials(ref_tup_55, 1) atol = 1.0e-10
end

struct _R56TagA end
struct _R56TagB end

@testset "R56 regressions" begin
    Dp56 = promote_type(
        ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R56TagA(), Float64)), Float64, 1},
        ForwardDiff.Dual{typeof(ForwardDiff.Tag(_R56TagB(), Float64)), Float64, 1},
    )
    To56 = Dp56.parameters[1]
    Ti56 = To56 === typeof(ForwardDiff.Tag(_R56TagA(), Float64)) ?
        typeof(ForwardDiff.Tag(_R56TagB(), Float64)) :
        typeof(ForwardDiff.Tag(_R56TagA(), Float64))
    Do56 = ForwardDiff.Dual{To56, Float64, 1}
    Di2_56 = ForwardDiff.Dual{Ti56, Float64, 2}
    Di3_56 = ForwardDiff.Dual{Ti56, Float64, 3}
    Di0_56 = ForwardDiff.Dual{Ti56, Float64, 0}
    Do_i2_56 = ForwardDiff.Dual{To56, Di2_56, 1}
    Di_o_56 = ForwardDiff.Dual{Ti56, Do56, 1}

    # P0-1a: unused mismatched inner partial width must not hang
    a_56 = Do_i2_56(
        Di2_56(4.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((Di2_56(3.0, ForwardDiff.Partials((0.5, 0.25))),)),
    )
    b3_56 = Di3_56(5.0, ForwardDiff.Partials((1.0, 0.0, 0.0)))
    sol_u56 = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.a], [2.5], (a = a_56, unused = b3_56)),
        Broyden(),
    )
    ref_u56 = sqrt(a_56)
    @test ForwardDiff.value(ForwardDiff.value(sol_u56.u[1])) ≈
        ForwardDiff.value(ForwardDiff.value(ref_u56)) atol = 1.0e-10
    @test collect(ForwardDiff.partials(ForwardDiff.value(sol_u56.u[1]))) ≈
        collect(ForwardDiff.partials(ForwardDiff.value(ref_u56))) atol = 1.0e-10
    @test collect(ForwardDiff.partials(ForwardDiff.partials(sol_u56.u[1], 1))) ≈
        collect(ForwardDiff.partials(ForwardDiff.partials(ref_u56, 1))) atol = 1.0e-10

    # P0-1b: inner N=0 widening in IntervalNonlinearProblem and reinit!
    a_56b = Do_i2_56(
        Di2_56(2.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((Di2_56(3.0, ForwardDiff.Partials((0.5, 0.25))),)),
    )
    b0_56 = Di0_56(5.0, ForwardDiff.Partials{0, Float64}(()))
    sol_iv0_56 = solve(
        IntervalNonlinearProblem((t, p) -> t^2 - (p.a + p.b), (0.5, 5.0), (a = a_56b, b = b0_56)),
        Brent(),
    )
    ref_iv0_56 = sqrt(a_56b + b0_56)
    @test ForwardDiff.value(ForwardDiff.value(sol_iv0_56.u)) ≈
        ForwardDiff.value(ForwardDiff.value(ref_iv0_56)) atol = 1.0e-10
    @test collect(ForwardDiff.partials(ForwardDiff.value(sol_iv0_56.u))) ≈
        collect(ForwardDiff.partials(ForwardDiff.value(ref_iv0_56))) atol = 1.0e-10
    @test collect(ForwardDiff.partials(ForwardDiff.partials(sol_iv0_56.u, 1))) ≈
        collect(ForwardDiff.partials(ForwardDiff.partials(ref_iv0_56, 1))) atol = 1.0e-10

    c_u0_56 = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.5], (a = a_56b,)), Broyden())
    reinit!(c_u0_56, [Di0_56(2.0, ForwardDiff.Partials{0, Float64}(()))])
    @test SciMLBase.successful_retcode(solve!(c_u0_56))

    # P0-3: IntervalNonlinearProblem with inverted tag order Ti ≺ To
    b_inv_56 = Di_o_56(
        Do56(5.0, ForwardDiff.Partials((7.0,))),
        ForwardDiff.Partials((Do56(3.0, ForwardDiff.Partials((11.0,))),)),
    )
    tspan_56 = (
        Do56(0.5, ForwardDiff.Partials((1.0,))),
        Do56(5.0, ForwardDiff.Partials((1.0,))),
    )
    sol_iva_56 = solve(IntervalNonlinearProblem((t, _) -> t^2 - b_inv_56, tspan_56), Brent())
    ref_iva_56 = sqrt(b_inv_56)
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(sol_iva_56.u))) ≈
        ForwardDiff.value(ForwardDiff.value(ref_iva_56)) atol = 1.0e-8
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(sol_iva_56.u)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ref_iva_56), 1) atol = 1.0e-8
    @test ForwardDiff.value(ForwardDiff.partials(ForwardDiff.value(sol_iva_56.u), 1)) ≈
        ForwardDiff.value(ForwardDiff.partials(ref_iva_56, 1)) atol = 1.0e-8
    @test ForwardDiff.partials(ForwardDiff.partials(ForwardDiff.value(sol_iva_56.u), 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ref_iva_56, 1), 1) atol = 1.0e-8

    a_out_56 = Do56(2.0, ForwardDiff.Partials((1.0,)))
    sol_ivb_56 = solve(
        IntervalNonlinearProblem((t, p) -> t^2 - (p.a + b_inv_56), (0.5, 5.0), (a = a_out_56,)),
        Brent(),
    )
    ref_ivb_56 = sqrt(a_out_56 + b_inv_56)
    for f_o in (ForwardDiff.value, x -> ForwardDiff.partials(x, 1))
        for f_i in (ForwardDiff.value, x -> ForwardDiff.partials(x, 1))
            for f_ii in (ForwardDiff.value, x -> ForwardDiff.partials(x, 1))
                @test f_ii(f_i(f_o(sol_ivb_56.u))) ≈ f_ii(f_i(f_o(ref_ivb_56))) atol = 1.0e-8
            end
        end
    end

    # P0-4: inner-tag-only N=0, mismatched N=3, and inverted Dual in reinit!
    p0_56 = (
        a = Do_i2_56(
            Di2_56(4.0, ForwardDiff.Partials((1.0, 0.0))),
            ForwardDiff.Partials((Di2_56(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
        ),
    )
    c_p04_56 = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.5], p0_56), Broyden())
    reinit!(c_p04_56; p = (a = Di0_56(9.0, ForwardDiff.Partials{0, Float64}(())),))
    s_p04_56 = solve!(c_p04_56)
    @test SciMLBase.successful_retcode(s_p04_56)
    @test ForwardDiff.value(ForwardDiff.value(s_p04_56.u[1])) ≈ 3.0 atol = 1.0e-10
    @test_throws ArgumentError reinit!(
        c_p04_56; p = (a = Di3_56(9.0, ForwardDiff.Partials((1.0, 0.0, 0.0))),)
    )
    Di2_o_56 = ForwardDiff.Dual{Ti56, Do56, 2}
    @test_throws ArgumentError reinit!(
        c_p04_56;
        p = (
            a = Di2_o_56(
                Do56(9.0, ForwardDiff.Partials((1.0,))),
                ForwardDiff.Partials(
                    (Do56(0.0, ForwardDiff.Partials((0.0,))), Do56(0.0, ForwardDiff.Partials((0.0,))))
                ),
            ),
        ),
    )

    # P1-1: scalar N=0 Dual u0 with N=1 Dual p in init
    D0_s56 = ForwardDiff.Dual{To56, Float64, 0}
    c_sc0_56 = init(
        NonlinearProblem(
            (u, p) -> u^2 - p.a,
            D0_s56(1.5, ForwardDiff.Partials{0, Float64}(())),
            (a = Do56(4.0, ForwardDiff.Partials((1.0,))),),
        ),
        NewtonRaphson(),
    )
    s_sc0_56 = solve!(c_sc0_56)
    @test SciMLBase.successful_retcode(s_sc0_56)
    @test ForwardDiff.value(s_sc0_56.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_sc0_56.u, 1) ≈ 0.25 atol = 1.0e-10

    # P1-2: SparseMatrixCSC{Any} / SparseVector{Any} with #undef in nzval into concrete Dual
    for T_num in (Float64, BigFloat)
        DT_56 = ForwardDiff.Dual{To56, T_num, 1}
        sp_t56 = SparseMatrixCSC(
            2, 2, [1, 2, 3], [1, 2],
            [DT_56(T_num(4), ForwardDiff.Partials((T_num(1),))), DT_56(T_num(1), ForwardDiff.Partials((T_num(0),)))],
        )
        c_sp56 = init(NonlinearProblem((u, p) -> [u[1]^2 - p.nzval[1]], [T_num(2)], sp_t56), Broyden())
        nz_p56 = Vector{Any}(undef, 2)
        nz_p56[1] = 9.0
        reinit!(c_sp56; p = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], nz_p56))
        s_sp56 = solve!(c_sp56)
        @test SciMLBase.successful_retcode(s_sp56)
        @test ForwardDiff.value(s_sp56.u[1]) ≈ 3.0 atol = 1.0e-10

        sv_t56 = SparseVector(
            2, [1, 2],
            [DT_56(T_num(4), ForwardDiff.Partials((T_num(1),))), DT_56(T_num(1), ForwardDiff.Partials((T_num(0),)))],
        )
        c_sv56 = init(NonlinearProblem((u, p) -> [u[1]^2 - p.nzval[1]], [T_num(2)], sv_t56), Broyden())
        reinit!(c_sv56; p = SparseVector(2, [1, 2], nz_p56))
        s_sv56 = solve!(c_sv56)
        @test SciMLBase.successful_retcode(s_sv56)
        @test ForwardDiff.value(s_sv56.u[1]) ≈ 3.0 atol = 1.0e-10
    end
end

struct _R57ImmMat{T} <: AbstractMatrix{T}
    mat::Matrix{T}
end
Base.size(a::_R57ImmMat) = size(a.mat)
Base.getindex(a::_R57ImmMat, i::Int, j::Int) = a.mat[i, j]
Base.setindex!(a::_R57ImmMat, v, i::Int, j::Int) = (a.mat[i, j] = v)
Base.map(f, a::_R57ImmMat) = _R57ImmMat(map(f, a.mat))

mutable struct _R57MutMat{T} <: AbstractMatrix{T}
    mat::Matrix{T}
end
Base.size(a::_R57MutMat) = size(a.mat)
Base.getindex(a::_R57MutMat, i::Int, j::Int) = a.mat[i, j]
Base.setindex!(a::_R57MutMat, v, i::Int, j::Int) = (a.mat[i, j] = v)
Base.map(f, a::_R57MutMat) = _R57MutMat(map(f, a.mat))

mutable struct _R57SciMLDict{K, V} <: AbstractDict{K, V}
    d::Dict{K, V}
end
Base.iterate(x::_R57SciMLDict, s...) = iterate(x.d, s...)
Base.length(x::_R57SciMLDict) = length(x.d)
Base.getindex(x::_R57SciMLDict, k) = x.d[k]
Base.setindex!(x::_R57SciMLDict, v, k) = (x.d[k] = v)
Base.empty(::_R57SciMLDict, ::Type{K}, ::Type{V}) where {K, V} = _R57SciMLDict(Dict{K, V}())
SciMLStructures.isscimlstructure(::_R57SciMLDict) = true

struct _R57TagE end
struct _R57TagL end

@testset "R57 regressions" begin
    FDExt_r57 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P0-1: _map_sciml must not poison memo on speculative no-op fallback
    Te57 = typeof(ForwardDiff.Tag(_R57TagE(), Float64))
    Tl57 = typeof(ForwardDiff.Tag(_R57TagL(), Float64))
    Dp57 = promote_type(ForwardDiff.Dual{Te57, Float64, 1}, ForwardDiff.Dual{Tl57, Float64, 1})
    To57 = Dp57.parameters[1]
    Ti57 = To57 === Tl57 ? Te57 : Tl57
    Do1_57 = ForwardDiff.Dual{To57, Float64, 1}
    d57 = Do1_57(4.0, ForwardDiff.Partials((1.0,)))

    for (p57, f57) in (
            ((a = _R57ImmMat(fill(d57, 1, 2)), b = 1.0), (u, p) -> [u[1]^2 - p.a[1, 1]]),
            ((a = _R57MutMat(fill(d57, 1, 2)), b = 1.0), (u, p) -> [u[1]^2 - p.a[1, 1]]),
            ((a = _R57SciMLDict(Dict(:x => d57)), b = 1.0), (u, p) -> [u[1]^2 - p.a[:x]]),
        )
        @test FDExt_r57._is_stripped(p57, FDExt_r57._strip_duals(p57))
        s57 = solve(NonlinearProblem(f57, [2.0], p57), Broyden())
        @test ForwardDiff.value(s57.u[1]) ≈ 2.0 atol = 1.0e-10
        @test ForwardDiff.partials(s57.u[1], 1) ≈ 0.25 atol = 1.0e-10
    end

    # P0-3: RetagDual and _SanitizeAndRetag widen nested inner N=0 Duals
    Di2_57 = ForwardDiff.Dual{Ti57, Float64, 2}
    Di0_57 = ForwardDiff.Dual{Ti57, Float64, 0}
    Do1_i2_57 = ForwardDiff.Dual{To57, Di2_57, 1}
    Do1_i0_57 = ForwardDiff.Dual{To57, Di0_57, 1}
    a57 = Do1_i2_57(
        Di2_57(2.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((Di2_57(3.0, ForwardDiff.Partials((0.5, 0.25))),)),
    )
    b57 = Do1_i0_57(
        Di0_57(5.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials((Di0_57(7.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    s_rt57 = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.a, u[2]^2 - p.b], [2.0, 2.5], (a = a57, b = b57)),
        Broyden(),
    )
    @test SciMLBase.successful_retcode(s_rt57)
    @test ForwardDiff.value(ForwardDiff.value(s_rt57.u[1])) ≈ sqrt(2.0) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(s_rt57.u[2])) ≈ sqrt(5.0) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s_rt57.u[2], 1)) ≈ 7.0 / (2 * sqrt(5.0)) atol = 1.0e-10

    # Symbol-tag variant (_SanitizeAndRetag)
    Ds_i2_57 = ForwardDiff.Dual{:so57, ForwardDiff.Dual{:si57, Float64, 2}, 1}
    Ds_i0_57 = ForwardDiff.Dual{:so57, ForwardDiff.Dual{:si57, Float64, 0}, 1}
    as57 = Ds_i2_57(
        ForwardDiff.Dual{:si57}(2.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((ForwardDiff.Dual{:si57}(3.0, ForwardDiff.Partials((0.5, 0.25))),)),
    )
    bs57 = Ds_i0_57(
        ForwardDiff.Dual{:si57}(5.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials((ForwardDiff.Dual{:si57}(7.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    s_sym57 = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.a, u[2]^2 - p.b], [2.0, 2.5], (a = as57, b = bs57)),
        Broyden(),
    )
    @test SciMLBase.successful_retcode(s_sym57)
    @test ForwardDiff.value(ForwardDiff.value(s_sym57.u[2])) ≈ sqrt(5.0) atol = 1.0e-10

    # P0-4: sensitivity.jl safe promote and inner N=0 widening
    a0_57 = Do1_i0_57(
        Di0_57(4.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials((Di0_57(1.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    s_p04a = solve(
        NonlinearProblem(
            (u, p) -> [u[1]^2 - p.a],
            [Di2_57(2.0, ForwardDiff.Partials((1.0, 0.0)))],
            (a = a0_57,),
        ),
        Broyden(),
    )
    @test SciMLBase.successful_retcode(s_p04a)
    @test ForwardDiff.value(ForwardDiff.value(s_p04a.u[1])) ≈ 2.0 atol = 1.0e-10

    a2_57 = Do1_i2_57(
        Di2_57(4.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((Di2_57(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
    )
    u0_a57 = Do1_i0_57(
        Di0_57(2.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials((Di0_57(1.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    u0_b57 = Do1_i0_57(
        Di0_57(1.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials((Di0_57(1.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    s_p04b = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.a, zero(u[2])], [u0_a57, u0_b57], (a = a2_57,)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_p04b)
    @test ForwardDiff.value(ForwardDiff.value(s_p04b.u[1])) ≈ 2.0 atol = 1.0e-10

    # P1-1: _coerce_prob_u0 / _convert_u0_eltype #undef safety
    u_any57 = Vector{Any}(undef, 2)
    u_any57[1] = 2.0
    cu57 = FDExt_r57._coerce_prob_u0(
        [Do1_57(1.0, ForwardDiff.Partials((0.0,))), Do1_57(1.0, ForwardDiff.Partials((0.0,)))],
        u_any57,
    )
    @test ForwardDiff.value(cu57[1]) == 2.0
    cu57b = FDExt_r57._convert_u0_eltype(Do1_57, u_any57)
    @test ForwardDiff.value(cu57b[1]) == 2.0

    # Symmetric Jᵤ::Di0 + U0ₚ::Di2 singular solve
    u0_2a57 = Do1_i2_57(
        Di2_57(2.0, ForwardDiff.Partials((1.0, 0.5))),
        ForwardDiff.Partials((Di2_57(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
    )
    u0_2b57 = Do1_i2_57(
        Di2_57(1.0, ForwardDiff.Partials((0.25, 0.5))),
        ForwardDiff.Partials((Di2_57(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
    )
    s_p04c = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.a, zero(u[2])], [u0_2a57, u0_2b57], (a = a0_57,)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_p04c)
    @test ForwardDiff.value(ForwardDiff.value(s_p04c.u[1])) ≈ 2.0 atol = 1.0e-10

    # P2-2: _dual_type returns Any for non-concrete Dual value type
    @test FDExt_r57._dual_type(ForwardDiff.Dual{To57, AbstractFloat, 1}) === Any
    @test FDExt_r57._dual_type(ForwardDiff.Dual{To57, Signed, 1}) === Any
end

struct _R58TagA end
struct _R58TagB end

mutable struct _R58CyclicSciMLMismatch <: AbstractDict{Symbol, Any}
    d::Dict{Symbol, Any}
    extra::Any
end
Base.iterate(x::_R58CyclicSciMLMismatch, s...) = iterate(x.d, s...)
Base.length(x::_R58CyclicSciMLMismatch) = length(x.d)
Base.getindex(x::_R58CyclicSciMLMismatch, k) = x.d[k]
Base.get(x::_R58CyclicSciMLMismatch, k, d) = get(x.d, k, d)
Base.setindex!(x::_R58CyclicSciMLMismatch, v, k) = (x.d[k] = v)
Base.empty(::_R58CyclicSciMLMismatch, ::Type{K}, ::Type{V}) where {K, V} =
    _R58CyclicSciMLMismatch(Dict{Symbol, Any}(), 0.0)
SciMLStructures.isscimlstructure(::_R58CyclicSciMLMismatch) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, x::_R58CyclicSciMLMismatch) =
    x.d, v -> _R58CyclicSciMLMismatch(v, x.extra), true
SciMLStructures.replace(::SciMLStructures.Tunable, x::_R58CyclicSciMLMismatch, v) =
    isempty(v) ? _R58CyclicSciMLMismatch(v, x.extra) : v

mutable struct _R58PartialSciMLDict{K, V} <: AbstractDict{K, V}
    d::Dict{K, V}
end
Base.iterate(x::_R58PartialSciMLDict, s...) = iterate(x.d, s...)
Base.length(x::_R58PartialSciMLDict) = length(x.d)
Base.getindex(x::_R58PartialSciMLDict, k) = x.d[k]
Base.get(x::_R58PartialSciMLDict, k, d) = get(x.d, k, d)
Base.setindex!(x::_R58PartialSciMLDict, v, k) = (x.d[k] = v)
Base.empty(::_R58PartialSciMLDict, ::Type{K}, ::Type{V}) where {K, V} =
    _R58PartialSciMLDict(Dict{K, V}())
SciMLStructures.isscimlstructure(::_R58PartialSciMLDict) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, x::_R58PartialSciMLDict) =
    [x.d[:a]], v -> _R58PartialSciMLDict(Dict{keytype(x.d), Any}(:a => v[1], :b => x.d[:b])), false
SciMLStructures.replace(::SciMLStructures.Tunable, x::_R58PartialSciMLDict, v) =
    _R58PartialSciMLDict(Dict{keytype(x.d), Any}(:a => v[1], :b => x.d[:b]))

struct _R58DropWrapArr{T} <: AbstractVector{T}
    v::Vector{T}
end
Base.size(a::_R58DropWrapArr) = size(a.v)
Base.getindex(a::_R58DropWrapArr, i::Int) = a.v[i]
Base.setindex!(a::_R58DropWrapArr, val, i::Int) = (a.v[i] = val)
Base.map(f, a::_R58DropWrapArr) = _R58DropWrapArr(map(f, a.v))
SciMLStructures.isscimlstructure(::_R58DropWrapArr) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, a::_R58DropWrapArr) = a.v, identity, true
SciMLStructures.replace(::SciMLStructures.Tunable, ::_R58DropWrapArr, vals) = vals

struct _R58IsbitsDropArr{T} <: AbstractVector{T}
    x::T
end
Base.size(::_R58IsbitsDropArr) = (1,)
Base.getindex(a::_R58IsbitsDropArr, i::Int) = a.x
Base.map(f, a::_R58IsbitsDropArr) = _R58IsbitsDropArr(f(a.x))
SciMLStructures.isscimlstructure(::_R58IsbitsDropArr) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, a::_R58IsbitsDropArr) =
    (a.x,), t -> t[1], true
SciMLStructures.replace(::SciMLStructures.Tunable, ::_R58IsbitsDropArr, t) = [t[1]]

struct _R58NoSimMat{T} <: AbstractMatrix{T}
    mat::Matrix{T}
    meta::Int
end
Base.size(a::_R58NoSimMat) = size(a.mat)
Base.getindex(a::_R58NoSimMat, i::Int, j::Int) = a.mat[i, j]
Base.setindex!(a::_R58NoSimMat, v, i::Int, j::Int) = (a.mat[i, j] = v)
Base.map(f, a::_R58NoSimMat) = _R58NoSimMat(map(f, a.mat), a.meta)

@testset "R58 regressions" begin
    FDExt_r58 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    Ta58 = typeof(ForwardDiff.Tag(_R58TagA(), Float64))
    Tb58 = typeof(ForwardDiff.Tag(_R58TagB(), Float64))
    Dp58 = promote_type(ForwardDiff.Dual{Ta58, Float64, 1}, ForwardDiff.Dual{Tb58, Float64, 1})
    To58 = Dp58.parameters[1]
    Ti58 = To58 === Tb58 ? Ta58 : Tb58
    Do1_58 = ForwardDiff.Dual{To58, Float64, 1}
    d1_58 = Do1_58(4.0, ForwardDiff.Partials((1.0,)))

    # P0-1: _dual_zero_runtime and _collect_dual_types! handle non-concrete Dual value types
    D_af58 = ForwardDiff.Dual{To58, AbstractFloat, 1}
    D_sig58 = ForwardDiff.Dual{To58, Signed, 1}
    d_af58 = D_af58(4.0, ForwardDiff.Partials{1, AbstractFloat}((1.0,)))
    d_sig58 = D_sig58(4, ForwardDiff.Partials{1, Signed}((1,)))
    @test FDExt_r58._dual_zero(d_af58) isa ForwardDiff.Dual{To58, Float64, 1}
    @test FDExt_r58._dual_zero(d_sig58) isa ForwardDiff.Dual{To58, Int, 1}
    s_af58 = solve(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [2.0], (a = d_af58,)), Broyden())
    @test SciMLBase.successful_retcode(s_af58)
    @test ForwardDiff.value(s_af58.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_af58.u[1], 1) ≈ 0.25 atol = 1.0e-10
    s_sig58 = solve(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [2.0], (a = d_sig58,)), Broyden())
    @test SciMLBase.successful_retcode(s_sig58)
    @test ForwardDiff.value(s_sig58.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_sig58.u[1], 1) ≈ 0.25 atol = 1.0e-10
    d_af_mix58 = D_af58(4.0f0, ForwardDiff.Partials{1, AbstractFloat}((1.0,)))
    @test FDExt_r58._dual_zero(d_af_mix58) isa ForwardDiff.Dual{To58, Float64, 1}
    s_af_mix58 = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.a], [2.0], (a = d_af_mix58,)), Broyden()
    )
    @test SciMLBase.successful_retcode(s_af_mix58)
    @test ForwardDiff.value(s_af_mix58.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_af_mix58.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P0-2: speculative _map_sciml cyclic shell, top-level partial dict, and wrapper drops
    cd58 = _R58CyclicSciMLMismatch(Dict{Symbol, Any}(:a => d1_58), 1.0)
    cd58[:self] = cd58
    s_cd58_strip = FDExt_r58._strip_duals((c = cd58, x = 1.0))
    @test s_cd58_strip.c isa _R58CyclicSciMLMismatch
    @test length(s_cd58_strip.c) == 2
    @test s_cd58_strip.c[:a] == 4.0
    @test s_cd58_strip.c[:self] === s_cd58_strip.c
    @test FDExt_r58._is_stripped((c = cd58, x = 1.0), s_cd58_strip)
    s_cd58_sib = FDExt_r58._strip_duals((c = cd58, d = cd58.d))
    @test s_cd58_sib.c isa _R58CyclicSciMLMismatch
    @test s_cd58_sib.d[:self] === s_cd58_sib.c
    s_cd58 = solve(
        NonlinearProblem((u, p) -> [u[1]^2 - p.c[:a]], [2.0], (c = cd58, x = 1.0)),
        SimpleNewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_cd58)
    @test ForwardDiff.value(s_cd58.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_cd58.u[1], 1) ≈ 0.25 atol = 1.0e-10

    pd58 = _R58PartialSciMLDict(Dict(:a => d1_58, :b => d1_58))
    @test FDExt_r58._is_stripped(pd58, FDExt_r58._strip_duals(pd58))

    f_dw58(u, p::_R58DropWrapArr) = [u[1]^2 - p.v[1]]
    s_dw58 = solve(NonlinearProblem(f_dw58, [2.0], _R58DropWrapArr([d1_58])), Broyden())
    @test ForwardDiff.value(s_dw58.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_dw58.u[1], 1) ≈ 0.25 atol = 1.0e-10

    f_idw58(u, p) = [u[1]^2 - (p.a::_R58IsbitsDropArr).x]
    s_idw58 = solve(
        NonlinearProblem(f_idw58, [2.0], (a = _R58IsbitsDropArr(d1_58), b = 1.0)), Broyden()
    )
    @test ForwardDiff.value(s_idw58.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_idw58.u[1], 1) ≈ 0.25 atol = 1.0e-10

    # P0-3: _root_partials widens values_p_work before nonlinearsolve_∂f_∂u (IIP)
    Di2_58 = ForwardDiff.Dual{Ti58, Float64, 2}
    Di0_58 = ForwardDiff.Dual{Ti58, Float64, 0}
    Do1_i2_58 = ForwardDiff.Dual{To58, Di2_58, 1}
    Do1_i0_58 = ForwardDiff.Dual{To58, Di0_58, 1}
    a2_58 = Do1_i2_58(
        Di2_58(2.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((Di2_58(3.0, ForwardDiff.Partials((0.5, 0.25))),)),
    )
    b0_58 = Do1_i0_58(
        Di0_58(5.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials((Di0_58(7.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    f_iip58!(du, u, p) = (du[1] = u[1]^2 - p.a; du[2] = p.b; du[2] -= u[2]; nothing)
    s_iip58 = solve(NonlinearProblem(f_iip58!, [2.0, 5.0], (a = a2_58, b = b0_58)), Broyden())
    @test SciMLBase.successful_retcode(s_iip58)
    @test ForwardDiff.value(ForwardDiff.value(s_iip58.u[2])) ≈ 5.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s_iip58.u[2], 1)) ≈ 7.0 atol = 1.0e-10

    # Symbol-tag variant
    Ds_i2_58 = ForwardDiff.Dual{:so58, ForwardDiff.Dual{:si58, Float64, 2}, 1}
    Ds_i0_58 = ForwardDiff.Dual{:so58, ForwardDiff.Dual{:si58, Float64, 0}, 1}
    as58 = Ds_i2_58(
        ForwardDiff.Dual{:si58}(2.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((ForwardDiff.Dual{:si58}(3.0, ForwardDiff.Partials((0.5, 0.25))),)),
    )
    bs58 = Ds_i0_58(
        ForwardDiff.Dual{:si58}(5.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials((ForwardDiff.Dual{:si58}(7.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    s_siip58 = solve(NonlinearProblem(f_iip58!, [2.0, 5.0], (a = as58, b = bs58)), Broyden())
    @test SciMLBase.successful_retcode(s_siip58)
    @test ForwardDiff.value(ForwardDiff.value(s_siip58.u[2])) ≈ 5.0 atol = 1.0e-10

    # P0-4: _lift_u0_to_dual & OverrideInitData InitialFailure with Complex{Di0}
    di0_58 = Di0_58(2.0, ForwardDiff.Partials{0, Float64}(()))
    lu_58 = FDExt_r58._lift_u0_to_dual([Complex(di0_58, zero(di0_58))], a2_58)
    @test eltype(lu_58) === Complex{Do1_i2_58}
    initprob58 = NonlinearProblem((v, p) -> [v[1]^2 + 1.0], [2.0])
    ov58 = SciMLBase.OverrideInitData(
        initprob58, nothing, _ -> [Complex(di0_58, zero(di0_58))], nothing
    )
    fn58 = NonlinearFunction((u, p) -> [u[1]^2 - p.a]; initialization_data = ov58)
    s_ov58 = solve(NonlinearProblem(fn58, [2.0], (a = a2_58,)), NewtonRaphson())
    @test s_ov58.retcode == SciMLBase.ReturnCode.InitialFailure

    # P1-1: _safe_map_convert on SparseVector{Any} / SparseMatrixCSC{Any} with #undef
    nz58 = Vector{Any}(undef, 2)
    nz58[1] = 2.0
    sv_any58 = SparseVector(4, [1, 3], nz58)
    sm_any58 = SparseMatrixCSC(2, 2, [1, 2, 3], [1, 2], nz58)
    @test FDExt_r58._convert_u0_eltype(Do1_58, sv_any58) isa SparseVector{Do1_58}
    @test FDExt_r58._convert_u0_eltype(Do1_58, sm_any58) isa SparseMatrixCSC{Do1_58}
    cu_sv58 = FDExt_r58._coerce_prob_u0(SparseVector(4, [1, 3], [d1_58, d1_58]), sv_any58)
    @test cu_sv58 isa SparseVector{Do1_58} && ForwardDiff.value(cu_sv58[1]) == 2.0

    # Bounded NLLS with mismatched inner Dual widths in lb/ub and p
    nlls_b58 = NonlinearLeastSquaresProblem(
        (u, p) -> [u[1] - p.b, u[2]^2 - p.a], [5.0, 2.0], (a = a2_58, b = b0_58);
        lb = [Di2_58(0.0, ForwardDiff.Partials((0.0, 0.0))), Di2_58(0.0, ForwardDiff.Partials((0.0, 0.0)))],
        ub = [Di2_58(10.0, ForwardDiff.Partials((0.0, 0.0))), Di2_58(10.0, ForwardDiff.Partials((0.0, 0.0)))],
    )
    s_b58 = solve(nlls_b58, TrustRegion())
    @test SciMLBase.successful_retcode(s_b58)
    @test ForwardDiff.value(ForwardDiff.value(s_b58.u[1])) ≈ 5.0 atol = 1.0e-8
    @test ForwardDiff.value(ForwardDiff.partials(s_b58.u[1], 1)) ≈ 7.0 atol = 1.0e-8

    # P1-2: NoSimMat{Union{Do1, Float64}} _strip_duals
    m_u58 = _R58NoSimMat(Matrix{Union{Do1_58, Float64}}([d1_58 2.0]), 7)
    sm_u58 = FDExt_r58._strip_duals((a = m_u58, b = 1.0))
    @test FDExt_r58._is_stripped((a = m_u58, b = 1.0), sm_u58)
    @test sm_u58.a isa _R58NoSimMat && sm_u58.a.meta === 7
end


struct _R59TagA end
struct _R59TagB end
struct _R59TagC end

mutable struct _R59BadCyclicDict{K, V, E} <: AbstractDict{K, V}
    d::Dict{K, V}
    extra::E
end
Base.length(x::_R59BadCyclicDict) = length(x.d)
Base.iterate(x::_R59BadCyclicDict, s...) = iterate(x.d, s...)
Base.getindex(x::_R59BadCyclicDict, k) = x.d[k]
Base.setindex!(x::_R59BadCyclicDict, v, k) = (x.d[k] = v; x)
Base.empty(::_R59BadCyclicDict, ::Type{K}, ::Type{V}) where {K, V} =
    _R59BadCyclicDict(Dict{K, V}(), 0.0)
SciMLStructures.isscimlstructure(::_R59BadCyclicDict) = true
SciMLStructures.ismutablescimlstructure(::_R59BadCyclicDict) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, x::_R59BadCyclicDict) =
    (x.d, y -> _R59BadCyclicDict(y, x.extra), false)
SciMLStructures.replace(::SciMLStructures.Tunable, x::_R59BadCyclicDict, y) =
    _R59BadCyclicDict(y, x.extra)

mutable struct _R59BadCyclicArr{T, E} <: AbstractVector{T}
    v::Vector{T}
    extra::E
end
Base.size(x::_R59BadCyclicArr) = size(x.v)
Base.getindex(x::_R59BadCyclicArr, i::Int) = x.v[i]
Base.setindex!(x::_R59BadCyclicArr, val, i::Int) = (x.v[i] = val; x)
Base.similar(::_R59BadCyclicArr, ::Type{S}, dims::Dims) where {S} =
    _R59BadCyclicArr(Vector{S}(undef, dims), 0.0)
SciMLStructures.isscimlstructure(::_R59BadCyclicArr) = true
SciMLStructures.ismutablescimlstructure(::_R59BadCyclicArr) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, x::_R59BadCyclicArr) =
    (x.v, y -> _R59BadCyclicArr(y, x.extra), false)
SciMLStructures.replace(::SciMLStructures.Tunable, x::_R59BadCyclicArr, y::Vector) =
    _R59BadCyclicArr(y, x.extra)

struct _R59NoSimVec{T} <: AbstractVector{T}
    vec::Vector{T}
    meta::Int
end
Base.size(a::_R59NoSimVec) = size(a.vec)
Base.getindex(a::_R59NoSimVec, i::Int) = a.vec[i]
Base.setindex!(a::_R59NoSimVec, v, i::Int) = (a.vec[i] = v)
Base.map(f, a::_R59NoSimVec) = _R59NoSimVec(map(f, a.vec), a.meta)

@testset "R59 regressions" begin
    FDExt_r59 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    Ta59 = typeof(ForwardDiff.Tag(_R59TagA(), Float64))
    Tb59 = typeof(ForwardDiff.Tag(_R59TagB(), Float64))
    Tc59 = typeof(ForwardDiff.Tag(_R59TagC(), Float64))
    Dp59 = promote_type(ForwardDiff.Dual{Ta59, Float64, 1}, ForwardDiff.Dual{Tb59, Float64, 1})
    To59 = Dp59.parameters[1]
    Ti59 = To59 === Tb59 ? Ta59 : Tb59

    # P0-1a: BigFloat precision preserved in Vector{Dual{To, AbstractFloat, 1}}
    D_af59 = ForwardDiff.Dual{To59, AbstractFloat, 1}
    b4_59 = BigFloat("4.0000000000000000000000000000001")
    p_af59 = D_af59[D_af59(b4_59, ForwardDiff.Partials{1, AbstractFloat}((BigFloat(1),)))]
    s_af59 = solve(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- p[1], BigFloat[2], p_af59),
        NewtonRaphson(); abstol = BigFloat(1.0e-40), reltol = BigFloat(1.0e-40),
    )
    @test SciMLBase.successful_retcode(s_af59)
    @test abs(ForwardDiff.value(s_af59.u[1]) - sqrt(b4_59)) < BigFloat(1.0e-35)

    # P0-1b: Vector{Dual{To, Real, 1}} and Vector{Complex{Dual{To, Real, 1}}}
    D_r59 = ForwardDiff.Dual{To59, Real, 1}
    p_r59 = D_r59[D_r59(4.5, ForwardDiff.Partials{1, Real}((1.0,)))]
    s_r59 = solve(NonlinearProblem{false}((u, p) -> u .^ 2 .- p[1], [2.0], p_r59), NewtonRaphson())
    @test SciMLBase.successful_retcode(s_r59)
    @test ForwardDiff.value(s_r59.u[1]) ≈ sqrt(4.5) atol = 1.0e-10
    @test ForwardDiff.partials(s_r59.u[1], 1) ≈ 1 / (2 * sqrt(4.5)) atol = 1.0e-10

    p_cr59 = Complex{D_r59}[
        Complex(
            D_r59(4.5, ForwardDiff.Partials{1, Real}((1.0,))),
            D_r59(0.0, ForwardDiff.Partials{1, Real}((0.0,))),
        ),
    ]
    sc_r59 = FDExt_r59._strip_duals(p_cr59)
    @test !FDExt_r59._has_duals(sc_r59) && real(sc_r59[1]) == 4.5

    # P0-1c: Vector{Dual{To, Union{Float32, Float64}, 1}} and Complex variant + lift
    D_u59 = ForwardDiff.Dual{To59, Union{Float32, Float64}, 1}
    p_u59 = D_u59[D_u59(4.5f0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))]
    s_u59 = solve(NonlinearProblem{false}((u, p) -> u .^ 2 .- p[1], [2.0], p_u59), NewtonRaphson())
    @test SciMLBase.successful_retcode(s_u59)
    @test ForwardDiff.value(s_u59.u[1]) ≈ sqrt(4.5) atol = 1.0e-6
    @test ForwardDiff.partials(s_u59.u[1], 1) ≈ 1 / (2 * sqrt(4.5)) atol = 1.0e-6

    p_cu59 = Complex{D_u59}[
        Complex(
            D_u59(4.5f0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,))),
            D_u59(0.0f0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,))),
        ),
    ]
    @test !FDExt_r59._has_duals(FDExt_r59._strip_duals(p_cu59))
    lu_59 = FDExt_r59._lift_to_dual_p(p_u59, [9.0])
    @test eltype(lu_59) === D_u59 && ForwardDiff.value(lu_59[1]) == 9.0
    @test ForwardDiff.partials(lu_59[1], 1) == 0.0

    # P0-1d: cyclic Vector{Union{Dual{To, Real, 1}, Vector}} and Symbol-tag Union variant
    v_cr59 = Vector{Union{D_r59, Vector}}(undef, 2)
    v_cr59[1] = D_r59(4.5, ForwardDiff.Partials{1, Real}((1.0,)))
    v_cr59[2] = v_cr59
    s_vcr59 = solve(NonlinearProblem{false}((u, p) -> u .^ 2 .- p[1], [2.0], v_cr59), Broyden())
    @test SciMLBase.successful_retcode(s_vcr59)
    @test ForwardDiff.value(s_vcr59.u[1]) ≈ sqrt(4.5) atol = 1.0e-10
    @test ForwardDiff.partials(s_vcr59.u[1], 1) ≈ 1 / (2 * sqrt(4.5)) atol = 1.0e-10

    Ds_u59 = ForwardDiff.Dual{:sym_r59, Union{Float32, Float64}, 1}
    v_cu59 = Vector{Union{Ds_u59, Vector}}(undef, 2)
    v_cu59[1] = Ds_u59(4.5f0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))
    v_cu59[2] = v_cu59
    s_vcu59 = solve(NonlinearProblem{false}((u, p) -> u .^ 2 .- p[1], [2.0], v_cu59), Broyden())
    @test SciMLBase.successful_retcode(s_vcu59)
    @test ForwardDiff.value(s_vcu59.u[1]) ≈ sqrt(4.5) atol = 1.0e-6

    # P0-2: bounded NLLS with mismatched inner Dual widths in lb_p/ub_p/dual_p
    Di0_59 = ForwardDiff.Dual{Ti59, Float64, 0}
    Di2_59 = ForwardDiff.Dual{Ti59, Float64, 2}
    Do_i2_59 = ForwardDiff.Dual{To59, Di2_59, 1}
    nf_b59 = NonlinearFunction{false}((u, p) -> [u[1] - p[1], u[1] - p[1]])
    p1_59 = [
        Do_i2_59(
            Di2_59(2.0, ForwardDiff.Partials((1.0, 2.0))),
            ForwardDiff.Partials((Di2_59(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
        ),
    ]
    lb1_59 = [Di0_59(0.0, ForwardDiff.Partials{0, Float64}(()))]
    ub1_59 = [Di0_59(10.0, ForwardDiff.Partials{0, Float64}(()))]
    s_b1_59 = solve(
        NonlinearLeastSquaresProblem{false}(nf_b59, [1.5], p1_59; lb = lb1_59, ub = ub1_59),
        TrustRegion(),
    )
    @test SciMLBase.successful_retcode(s_b1_59)
    @test ForwardDiff.value(ForwardDiff.value(s_b1_59.u[1])) ≈ 2.0 atol = 1.0e-8
    @test ForwardDiff.value(ForwardDiff.partials(s_b1_59.u[1], 1)) ≈ 1.0 atol = 1.0e-8

    p2_59 = [Di0_59(3.0, ForwardDiff.Partials{0, Float64}(()))]
    ub2_59 = [
        Do_i2_59(
            Di2_59(2.0, ForwardDiff.Partials((1.0, 3.0))),
            ForwardDiff.Partials((Di2_59(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
        ),
    ]
    s_b2_59 = solve(
        NonlinearLeastSquaresProblem{false}(nf_b59, [1.5], p2_59; lb = nothing, ub = ub2_59),
        TrustRegion(),
    )
    @test SciMLBase.successful_retcode(s_b2_59)
    @test ForwardDiff.value(ForwardDiff.value(s_b2_59.u[1])) ≈ 2.0 atol = 1.0e-8

    # IIP Case 2
    nf_b59_iip = NonlinearFunction{true}(
        (du, u, p) -> (du[1] = u[1] - p[1]; du[2] = u[1] - p[1]; nothing);
        resid_prototype = zeros(2),
    )
    s_b2_iip59 = solve(
        NonlinearLeastSquaresProblem{true}(nf_b59_iip, [1.5], p2_59; lb = nothing, ub = ub2_59),
        TrustRegion(),
    )
    @test SciMLBase.successful_retcode(s_b2_iip59)
    @test ForwardDiff.value(ForwardDiff.value(s_b2_iip59.u[1])) ≈ 2.0 atol = 1.0e-8

    # P0-2 Symbol-tag variant
    Ds0_59 = ForwardDiff.Dual{:s59_i, Float64, 0}
    Ds2_59 = ForwardDiff.Dual{:s59_i, Float64, 2}
    Dso_59 = ForwardDiff.Dual{:s59_o, Ds2_59, 1}
    ps_59 = [
        Dso_59(
            Ds2_59(2.0, ForwardDiff.Partials((1.0, 2.0))),
            ForwardDiff.Partials((Ds2_59(1.0, ForwardDiff.Partials((0.0, 0.0))),)),
        ),
    ]
    lbs_59 = [Ds0_59(0.0, ForwardDiff.Partials{0, Float64}(()))]
    ubs_59 = [Ds0_59(10.0, ForwardDiff.Partials{0, Float64}(()))]
    s_bs59 = solve(
        NonlinearLeastSquaresProblem{false}(nf_b59, [1.5], ps_59; lb = lbs_59, ub = ubs_59),
        TrustRegion(),
    )
    @test SciMLBase.successful_retcode(s_bs59)
    @test ForwardDiff.value(ForwardDiff.value(s_bs59.u[1])) ≈ 2.0 atol = 1.0e-8

    # P0-3: top-level and 1-field cyclic SciMLStructures rollback preserves sciml_rejected
    d_c59 = ForwardDiff.Dual{Tc59}(4.0, 1.0)
    cd59 = _R59BadCyclicDict(Dict{Symbol, Any}(:a => d_c59), d_c59)
    cd59.d[:self] = cd59
    @test !FDExt_r59._has_duals(FDExt_r59._strip_duals(cd59))
    @test !FDExt_r59._has_duals(FDExt_r59._strip_duals((c = cd59,)))
    @test !FDExt_r59._has_duals(FDExt_r59._strip_duals((c = cd59, d = cd59.d)))

    ca59 = _R59BadCyclicArr(Any[d_c59, nothing], d_c59)
    ca59.v[2] = ca59
    @test !FDExt_r59._has_duals(FDExt_r59._strip_duals(ca59))
    @test !FDExt_r59._has_duals(FDExt_r59._strip_duals((c = ca59,)))
    @test !FDExt_r59._has_duals(FDExt_r59._strip_duals((c = ca59, v = ca59.v)))

    # P1-1: Dual{To, Real, 1} with non-Dual value and N=0 inner Dual partial
    Do_r59 = ForwardDiff.Dual{To59, Real, 1}
    a_p11 = Do_r59(4.0, ForwardDiff.Partials{1, Real}((Di0_59(1.0, ForwardDiff.Partials{0, Float64}(())),)))
    b_p11 = Do_i2_59(
        Di2_59(0.0, ForwardDiff.Partials((1.0, 2.0))),
        ForwardDiff.Partials((Di2_59(0.0, ForwardDiff.Partials((0.0, 0.0))),)),
    )
    s_p11 = solve(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- (p.a + p.b), [2.0], (a = a_p11, b = b_p11)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_p11)
    @test ForwardDiff.value(ForwardDiff.value(s_p11.u[1])) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s_p11.u[1], 1)) ≈ 0.25 atol = 1.0e-10
    cv_u59 = FDExt_r59._convert_dual_leaf(D_u59, 9.0)
    @test cv_u59 isa D_u59 && ForwardDiff.value(cv_u59) == 9.0 && ForwardDiff.partials(cv_u59, 1) == 0.0

    # P1-2: non-isbits custom AbstractVector without Base.similar, non-concrete eltype reinit!
    Dbf59 = ForwardDiff.Dual{To59, BigFloat, 1}
    E_bf59 = Union{Dbf59, BigFloat}
    v_ns59 = _R59NoSimVec(E_bf59[Dbf59(BigFloat(4), ForwardDiff.Partials((BigFloat(1),))), BigFloat(9)], 42)
    cache_ns59 = init(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- [p[1], p[2]], BigFloat[1.5, 2.5], v_ns59),
        NewtonRaphson(),
    )
    sol_ns59 = solve!(cache_ns59)
    @test SciMLBase.successful_retcode(sol_ns59)
    v_ns59_2 = _R59NoSimVec(BigFloat[16, 25], 42)
    reinit!(cache_ns59, BigFloat[3.5, 4.5]; p = v_ns59_2)
    sol_ns59_2 = solve!(cache_ns59)
    @test SciMLBase.successful_retcode(sol_ns59_2)
    @test ForwardDiff.value(sol_ns59_2.u[1]) ≈ BigFloat(4) atol = BigFloat(1.0e-10)
    @test ForwardDiff.value(sol_ns59_2.u[2]) ≈ BigFloat(5) atol = BigFloat(1.0e-10)
end


struct _R60TagI end
struct _R60TagO end
struct _R60TagSame end
struct _R60TagNew end
struct _R60TagRO end

mutable struct _R60CyclicSciMLArr{T} <: AbstractVector{T}
    v::Vector{T}
end
Base.size(x::_R60CyclicSciMLArr) = size(x.v)
Base.getindex(x::_R60CyclicSciMLArr, i::Int) = x.v[i]
Base.setindex!(x::_R60CyclicSciMLArr, val, i::Int) = (x.v[i] = val; x)
Base.similar(::_R60CyclicSciMLArr, ::Type{S}, dims::Dims) where {S} =
    _R60CyclicSciMLArr(Vector{S}(undef, dims))
SciMLStructures.isscimlstructure(::_R60CyclicSciMLArr) = true
SciMLStructures.ismutablescimlstructure(::_R60CyclicSciMLArr) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, x::_R60CyclicSciMLArr) =
    (x.v, _R60CyclicSciMLArr, false)

mutable struct _R60CyclicReadReplace
    v::Vector{Any}
    head::Any
end
SciMLStructures.isscimlstructure(::_R60CyclicReadReplace) = true
SciMLStructures.ismutablescimlstructure(::_R60CyclicReadReplace) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, x::_R60CyclicReadReplace) =
    (x.v, y -> _R60CyclicReadReplace(y, y[1]), false)
SciMLStructures.replace(::SciMLStructures.Tunable, ::_R60CyclicReadReplace, y) =
    _R60CyclicReadReplace(y, y[1])

struct _R60ReadOnlyNoSim{T} <: AbstractVector{T}
    vec::Vector{T}
    meta::Int
end
Base.size(a::_R60ReadOnlyNoSim) = size(a.vec)
Base.getindex(a::_R60ReadOnlyNoSim, i::Int) = a.vec[i]
NonlinearSolveBase.ArrayInterface.can_setindex(::Type{<:_R60ReadOnlyNoSim}) = false
Base.map(f, a::_R60ReadOnlyNoSim) = _R60ReadOnlyNoSim(map(f, a.vec), a.meta)

@testset "R60 regressions" begin
    FDExt_r60 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    Ta60 = typeof(ForwardDiff.Tag(_R60TagI(), Float64))
    Tb60 = typeof(ForwardDiff.Tag(_R60TagO(), Float64))
    Dp60 = promote_type(ForwardDiff.Dual{Ta60, Float64, 1}, ForwardDiff.Dual{Tb60, Float64, 1})
    To60 = Dp60.parameters[1]
    Ti60 = To60 === Tb60 ? Ta60 : Tb60
    Tnew60 = typeof(ForwardDiff.Tag(_R60TagNew(), Float64))

    # P0-1: nested non-concrete Dual{To, Dual{Ti, Union{Float32, Float64}, 1}, 1}
    Di_u60 = ForwardDiff.Dual{Ti60, Union{Float32, Float64}, 1}
    Do_u60 = ForwardDiff.Dual{To60, Di_u60, 1}
    d_u60 = Do_u60(
        Di_u60(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,))),
        ForwardDiff.Partials{1, Di_u60}(
            (Di_u60(1.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,))),),
        ),
    )
    cache_u60 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a], [2.0], (a = d_u60,)), NewtonRaphson()
    )
    sol_u60 = solve!(cache_u60)
    @test SciMLBase.successful_retcode(sol_u60)
    @test ForwardDiff.value(ForwardDiff.value(sol_u60.u[1])) ≈ 2.0 atol = 1.0e-10
    reinit!(cache_u60, [3.0]; p = (a = 9.0,))
    sol_u60_2 = solve!(cache_u60)
    @test SciMLBase.successful_retcode(sol_u60_2)
    @test ForwardDiff.value(ForwardDiff.value(sol_u60_2.u[1])) ≈ 3.0 atol = 1.0e-10
    reinit!(cache_u60, [4.0]; p = (a = ForwardDiff.Dual{To60, Float64, 0}(16.0, ForwardDiff.Partials{0, Float64}(())),))
    @test ForwardDiff.value(ForwardDiff.value(solve!(cache_u60).u[1])) ≈ 4.0 atol = 1.0e-10
    reinit!(cache_u60, [5.0]; p = (a = ForwardDiff.Dual{Ti60, Float64, 1}(25.0, ForwardDiff.Partials((1.0,))),))
    @test ForwardDiff.value(ForwardDiff.value(solve!(cache_u60).u[1])) ≈ 5.0 atol = 1.0e-10

    d_u0_60 = ForwardDiff.Dual{To60, Di_u60, 0}(
        Di_u60(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,))),
        ForwardDiff.Partials{0, Di_u60}(()),
    )
    rt_u60 = FDExt_r60.RetagDual{Tnew60, Do_u60}()(d_u0_60)
    @test rt_u60 isa ForwardDiff.Dual{Tnew60}
    @test ForwardDiff.value(ForwardDiff.value(rt_u60)) == 4.0

    # P0-2: cyclic mutable SciMLStructures whose replace reads placeholder elements
    d_c60 = ForwardDiff.Dual{:cyc60}(4.0, 1.0)
    ca60 = _R60CyclicSciMLArr(Any[d_c60, nothing])
    ca60[2] = ca60
    s_ca60 = solve(NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1]], [2.0], ca60), Broyden())
    @test SciMLBase.successful_retcode(s_ca60)
    @test ForwardDiff.value(s_ca60.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_ca60.u[1], 1) ≈ 0.25 atol = 1.0e-10

    D1_60 = typeof(d_c60)
    ca_d60 = _R60CyclicSciMLArr(Union{D1_60, _R60CyclicSciMLArr}[d_c60, d_c60])
    ca_d60[2] = ca_d60
    ca_p60 = _R60CyclicSciMLArr(Union{Float64, _R60CyclicSciMLArr}[9.0, 0.0])
    ca_p60[2] = ca_p60
    ca_l60 = FDExt_r60._lift_to_dual_p(ca_d60, ca_p60)
    @test ca_l60[2] === ca_l60
    @test ForwardDiff.value(ca_l60[1]) == 9.0

    rr60 = _R60CyclicReadReplace(Any[d_c60, nothing], d_c60)
    rr60.v[2] = rr60
    @test !FDExt_r60._has_duals(FDExt_r60._strip_duals(rr60))
    rr_p60 = _R60CyclicReadReplace(Any[9.0, nothing], 9.0)
    rr_p60.v[2] = rr_p60
    @test FDExt_r60._lift_to_dual_p(rr60, rr_p60) isa _R60CyclicReadReplace

    # P0-3: same-tag nested Dual inside non-concrete Dual{To, Real, 1}
    Ts60 = typeof(ForwardDiff.Tag(_R60TagSame(), Float64))
    Din_60 = ForwardDiff.Dual{Ts60, Float64, 1}
    Dr_60 = ForwardDiff.Dual{Ts60, Real, 1}
    d_in60 = Din_60(4.0, ForwardDiff.Partials((1.0,)))
    d_nest60 = Dr_60(d_in60, ForwardDiff.Partials{1, Real}((Din_60(1.0, ForwardDiff.Partials((0.0,))),)))
    p_nest60 = (a = d_nest60,)
    @test FDExt_r60._is_stripped(p_nest60, FDExt_r60._strip_duals(p_nest60))
    for alg in (Broyden(), NewtonRaphson())
        s_n60 = solve(NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a], [2.0], p_nest60), alg)
        @test SciMLBase.successful_retcode(s_n60)
        @test ForwardDiff.value(ForwardDiff.value(s_n60.u[1])) ≈ 2.0 atol = 1.0e-10
    end

    # P1-1: read-only custom non-isbits AbstractArray without Base.similar
    Tag_ro60 = typeof(ForwardDiff.Tag(_R60TagRO(), Float64))
    Dbf60 = ForwardDiff.Dual{Tag_ro60, BigFloat, 1}
    E_ro60 = Union{Dbf60, BigFloat}
    v_ro60 = _R60ReadOnlyNoSim(
        E_ro60[Dbf60(BigFloat(4), ForwardDiff.Partials((BigFloat(1),))), BigFloat(9)], 7
    )
    cache_ro60 = init(
        NonlinearProblem{false}(
            (u, p::_R60ReadOnlyNoSim) -> [u[1]^2 - p[1], u[2]^2 - p[2]],
            BigFloat[1.5, 2.5], v_ro60,
        ),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(solve!(cache_ro60))
    reinit!(cache_ro60, BigFloat[3.5, 4.5]; p = _R60ReadOnlyNoSim(BigFloat[16, 25], 7))
    sol_ro60_2 = solve!(cache_ro60)
    @test SciMLBase.successful_retcode(sol_ro60_2)
    @test ForwardDiff.value(sol_ro60_2.u[1]) ≈ BigFloat(4) atol = BigFloat(1.0e-10)
    @test ForwardDiff.value(sol_ro60_2.u[2]) ≈ BigFloat(5) atol = BigFloat(1.0e-10)
end


struct _R61TagIn end
struct _R61TagOut end
struct _R61Tag4 end
struct _R61Tag5 end

mutable struct _R61Cyc{T}
    a::T
    self::Any
end
SciMLStructures.isscimlstructure(::_R61Cyc) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::_R61Cyc) =
    ([s.a], y -> _R61Cyc(y[1], s.self), false)
SciMLStructures.replace(::SciMLStructures.Tunable, s::_R61Cyc, y) = _R61Cyc(y[1], s.self)
SciMLStructures.canonicalize(::SciMLStructures.Discrete, s::_R61Cyc) =
    ([s.self], y -> _R61Cyc(s.a, y[1]), false)
SciMLStructures.replace(::SciMLStructures.Discrete, s::_R61Cyc, y) = _R61Cyc(s.a, y[1])

struct _R61ROVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_R61ROVec) = size(v.data)
Base.getindex(v::_R61ROVec, i::Int) = v.data[i]
NonlinearSolveBase.ArrayInterface.can_setindex(::Type{<:_R61ROVec}) = false
Base.map(f, v::_R61ROVec) = _R61ROVec(map(f, v.data))

@testset "R61 regressions" begin
    FDExt_r61 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    R61Ti = typeof(ForwardDiff.Tag(_R61TagIn(), Float64))
    R61To = typeof(ForwardDiff.Tag(_R61TagOut(), Float64))
    _ = ForwardDiff.Dual{R61To}(1.0, 1.0) + ForwardDiff.Dual{R61Ti}(1.0, 1.0)

    # Inverted tag nesting (Ti ≺ To) matches ForwardDiff's sqrt(a + b) promotion (R47/R55)
    p1_r61 = (
        ForwardDiff.Dual{R61To}(4.0, 1.0),
        ForwardDiff.Dual{R61Ti}(
            ForwardDiff.Dual{R61To}(2.0, 1.0), ForwardDiff.Dual{R61To}(0.0, 0.0)
        ),
    )
    s_p1_r61 = solve(
        NonlinearProblem{false}((u, p) -> u^2 - (p[1] + p[2]), 2.0, p1_r61),
        NewtonRaphson(),
    )
    ref_p1_r61 = sqrt(p1_r61[1] + p1_r61[2])
    @test SciMLBase.successful_retcode(s_p1_r61)
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(s_p1_r61.u))) ≈
        ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(ref_p1_r61))) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(s_p1_r61.u, 1))) ≈
        ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(ref_p1_r61, 1))) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(s_p1_r61.u)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(ref_p1_r61)), 1) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(ForwardDiff.value(s_p1_r61.u), 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ForwardDiff.value(ref_p1_r61), 1), 1) atol = 1.0e-10

    p1_nc_r61 = (
        ForwardDiff.Dual{R61To}(4.0, 1.0),
        ForwardDiff.Dual{R61Ti, Real, 1}(
            ForwardDiff.Dual{R61To}(2.0, 1.0), ForwardDiff.Partials{1, Real}((0.0,))
        ),
    )
    s_p1_nc_r61 = solve(
        NonlinearProblem{false}((u, p) -> u^2 - (p[1] + p[2]), 2.0, p1_nc_r61),
        NewtonRaphson(),
    )
    ref_p1_nc_r61 = sqrt(p1_nc_r61[1] + p1_nc_r61[2])
    @test SciMLBase.successful_retcode(s_p1_nc_r61)
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(s_p1_nc_r61.u))) ≈
        ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(ref_p1_nc_r61))) atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(s_p1_nc_r61.u, 1))) ≈
        ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(ref_p1_nc_r61, 1))) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(s_p1_nc_r61.u)), 1) ≈
        ForwardDiff.partials(ForwardDiff.value(ForwardDiff.value(ref_p1_nc_r61)), 1) atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(ForwardDiff.value(s_p1_nc_r61.u), 1), 1) ≈
        ForwardDiff.partials(ForwardDiff.partials(ForwardDiff.value(ref_p1_nc_r61), 1), 1) atol = 1.0e-10

    # P0-2: _build_dual_solution widens u::Dual{Ti, V, 0} to match widened partials
    D_ti0_61 = ForwardDiff.Dual{R61Ti, Float64, 0}
    a_r61 = ForwardDiff.Dual{R61To, D_ti0_61, 1}(
        D_ti0_61(4.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials{1, D_ti0_61}((D_ti0_61(1.0, ForwardDiff.Partials{0, Float64}(())),)),
    )
    b_r61 = ForwardDiff.Dual{R61To, Real, 1}(
        0.0, ForwardDiff.Partials{1, Real}((ForwardDiff.Dual{R61Ti}(1.0, 2.0),))
    )
    s_sc_r61 = solve(
        NonlinearProblem{false}((u, p) -> u^2 - (p.a + p.b), 1.5, (; a = a_r61, b = b_r61)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_sc_r61)
    @test ForwardDiff.value(ForwardDiff.value(s_sc_r61.u)) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s_sc_r61.u, 1)) ≈ 0.5 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s_sc_r61.u, 1), 1) ≈ 0.5 atol = 1.0e-10

    s_vec_r61 = solve(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- (p.a + p.b), [1.5], (; a = a_r61, b = b_r61)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_vec_r61)
    @test ForwardDiff.value(ForwardDiff.value(s_vec_r61.u[1])) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s_vec_r61.u[1], 1)) ≈ 0.5 atol = 1.0e-10

    # P1-1: _make_partials promotes heterogeneous partial tuples in N >= 2 non-concrete Duals
    U61 = Union{Float32, Float64}
    D_in61 = ForwardDiff.Dual{:r61_in, U61, 2}
    D_out61 = ForwardDiff.Dual{:r61_out, D_in61, 2}
    xin61 = D_in61(4.0f0, ForwardDiff.Partials{2, U61}((1.0f0, 2.0)))
    xout61 = D_out61(
        xin61,
        ForwardDiff.Partials{2, D_in61}(
            (
                D_in61(1.0f0, ForwardDiff.Partials{2, U61}((0.0, 0.0f0))),
                D_in61(2.0, ForwardDiff.Partials{2, U61}((0.0f0, 0.0))),
            )
        ),
    )
    s_het61 = solve(NonlinearProblem{false}((u, p) -> u^2 - p, 1.5, xout61), NewtonRaphson())
    @test SciMLBase.successful_retcode(s_het61)
    @test ForwardDiff.value(ForwardDiff.value(s_het61.u)) ≈ 2.0 atol = 1.0e-6

    # P1-2: cyclic mutable SciMLStructures whose replace reads y[1]
    R4To61 = typeof(ForwardDiff.Tag(_R61Tag4(), Float64))
    sc_sym61 = _R61Cyc([ForwardDiff.Dual{:r61_sym}(4.0, 1.0)], nothing)
    sc_sym61.self = sc_sym61
    @test FDExt_r61._strip_duals(sc_sym61) isa _R61Cyc{Vector{Float64}}
    s_cyc61 = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p.self.a[1]], [1.5], sc_sym61),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_cyc61)
    @test ForwardDiff.value(s_cyc61.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_cyc61.u[1], 1) ≈ 0.25 atol = 1.0e-10

    sc_std61 = _R61Cyc([ForwardDiff.Dual{R4To61}(4.0, 1.0)], nothing)
    sc_std61.self = sc_std61
    pr_std61 = _R61Cyc([9.0], nothing)
    pr_std61.self = pr_std61
    l_std61 = FDExt_r61._lift_to_dual_p(sc_std61, pr_std61)
    @test l_std61.self === l_std61
    @test ForwardDiff.value(l_std61.a[1]) == 9.0

    c_cyc61 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p.self.a[1]], [1.5], sc_std61),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(solve!(c_cyc61))
    reinit!(c_cyc61, [2.5]; p = pr_std61)
    @test ForwardDiff.value(solve!(c_cyc61).u[1]) ≈ 3.0 atol = 1.0e-10

    Dnc61 = ForwardDiff.Dual{R4To61, Union{Float32, Float64}, 1}
    sc_nc61 = _R61Cyc(Dnc61(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,))), nothing)
    sc_nc61.self = sc_nc61
    pr_nc61 = _R61Cyc(9.0, nothing)
    pr_nc61.self = pr_nc61
    l_nc61 = FDExt_r61._lift_to_dual_p(sc_nc61, pr_nc61)
    @test l_nc61.self === l_nc61
    @test ForwardDiff.value(l_nc61.a) == 9.0

    # P1-3: read-only custom AbstractArray{Any} without Base.similar (1-arg map)
    R5To61 = typeof(ForwardDiff.Tag(_R61Tag5(), Float64))
    p5_61 = _R61ROVec{Any}(Any[ForwardDiff.Dual{R5To61}(4.0, 1.0), 1.0])
    st5_61 = FDExt_r61._strip_duals(p5_61)
    @test st5_61 isa _R61ROVec && FDExt_r61._is_stripped(p5_61, st5_61)
    c5_61 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1] * p[2]], [1.5], p5_61),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(solve!(c5_61))
    reinit!(c5_61, [2.5]; p = _R61ROVec([9.0, 1.0]))
    @test ForwardDiff.value(solve!(c5_61).u[1]) ≈ 3.0 atol = 1.0e-10

    p5_sym61 = _R61ROVec{Any}(Any[ForwardDiff.Dual{:r61_ro}(4.0, 1.0), 1.0])
    s5_sym61 = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1] * p[2]], [1.5], p5_sym61),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s5_sym61)
    @test ForwardDiff.value(s5_sym61.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s5_sym61.u[1], 1) ≈ 0.25 atol = 1.0e-10
end


struct _R62A end
struct _R62B end
struct _R62C end
struct _R62Tag3 end
struct _R62Tag4 end
struct _R62Tag5A end
struct _R62Tag5B end
struct _R62Tag6 end

mutable struct _R62Cyc{T}
    self::Any
    v::T
    head::Any
end
SciMLStructures.isscimlstructure(::_R62Cyc) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::_R62Cyc) =
    ([s.self], y -> _R62Cyc(y[1], s.v, s.head), false)
SciMLStructures.replace(::SciMLStructures.Tunable, s::_R62Cyc, y) =
    _R62Cyc(y[1], s.v, s.head)
SciMLStructures.canonicalize(::SciMLStructures.Discrete, s::_R62Cyc) =
    (s.v, y -> _R62Cyc(s.self, y, y[1]), false)
SciMLStructures.replace(::SciMLStructures.Discrete, s::_R62Cyc, y) =
    _R62Cyc(s.self, y, y[1])

struct _R62ROVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_R62ROVec) = size(v.data)
Base.getindex(v::_R62ROVec, i::Int) = v.data[i]
NonlinearSolveBase.ArrayInterface.can_setindex(::Type{<:_R62ROVec}) = false
Base.map(f, v::_R62ROVec) = _R62ROVec(map(f, v.data))

@testset "R62 regressions" begin
    FDExt_r62 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P0-1: 0-partial outer Dual wrapped with widened inner Dual (scalar, vector, interval)
    R62Ta = typeof(ForwardDiff.Tag(_R62A(), Float64))
    R62Tb = typeof(ForwardDiff.Tag(_R62B(), Float64))
    R62To = promote_type(
        ForwardDiff.Dual{R62Ta, Float64, 1}, ForwardDiff.Dual{R62Tb, Float64, 1}
    ).parameters[1]
    R62Ti = R62To === R62Tb ? R62Ta : R62Tb
    Di32_62 = ForwardDiff.Dual{R62Ti, Float32, 1}
    Do0_62 = ForwardDiff.Dual{R62To, Di32_62, 0}
    a62 = Do0_62(
        Di32_62(4.0f0, ForwardDiff.Partials((1.0f0,))),
        ForwardDiff.Partials{0, Di32_62}(()),
    )

    s_sc_62 = solve(
        NonlinearProblem{false}((u, p) -> u^2 - (p.a + p.b), 2.5, (a = a62, b = 5.0)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_sc_62)
    @test ForwardDiff.npartials(s_sc_62.u) == 0
    @test ForwardDiff.value(ForwardDiff.value(s_sc_62.u)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(s_sc_62.u), 1) ≈ 1 / 6 atol = 1.0e-10

    s_vec_62 = solve(
        NonlinearProblem{false}((u, p) -> u .^ 2 .- (p.a + p.b), [2.5], (a = a62, b = 5.0)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(s_vec_62)
    @test ForwardDiff.npartials(s_vec_62.u[1]) == 0
    @test ForwardDiff.value(ForwardDiff.value(s_vec_62.u[1])) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(s_vec_62.u[1]), 1) ≈ 1 / 6 atol = 1.0e-10

    s_int_62 = solve(
        IntervalNonlinearProblem{false}(
            (u, p) -> u^2 - (p.a + p.b), (0.0, 5.0), (a = a62, b = 5.0)
        ),
        ITP(),
    )
    @test SciMLBase.successful_retcode(s_int_62)
    @test ForwardDiff.npartials(s_int_62.u) == 0
    @test ForwardDiff.value(ForwardDiff.value(s_int_62.u)) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(s_int_62.u), 1) ≈ 1 / 6 atol = 1.0e-10

    # P0-2: _SanitizeSymbolTags, _strip_tag_type, _extract_tag_partial, _RestoreSymbolTags
    # with mismatched inner Dual arities (0 vs 1)
    Di0_sym62 = ForwardDiff.Dual{:r62_in, Float64, 0}
    Di1_sym62 = ForwardDiff.Dual{:r62_in, Float64, 1}
    Dmid_sym62 = ForwardDiff.Dual{:r62_mid, Real, 2}
    p_sym62 = ForwardDiff.Dual{:r62_out, Dmid_sym62, 1}(
        Dmid_sym62(
            Di0_sym62(4.0, ForwardDiff.Partials{0, Float64}(())),
            ForwardDiff.Partials{2, Real}((Di1_sym62(1.0, ForwardDiff.Partials((0.5,))), 0.0)),
        ),
        ForwardDiff.Partials{1, Dmid_sym62}(
            (
                Dmid_sym62(
                    Di0_sym62(1.0, ForwardDiff.Partials{0, Float64}(())),
                    ForwardDiff.Partials{2, Real}((0.0, 0.0)),
                ),
            )
        ),
    )
    s_sym62 = solve(NonlinearProblem{false}((u, p) -> u^2 - p, 1.5, p_sym62), NewtonRaphson())
    @test SciMLBase.successful_retcode(s_sym62)
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(s_sym62.u))) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.partials(s_sym62.u, 1))) ≈
        0.25 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(ForwardDiff.value(s_sym62.u), 1)) ≈
        0.25 atol = 1.0e-10
    @test ForwardDiff.partials(
        ForwardDiff.partials(ForwardDiff.value(s_sym62.u), 1), 1
    ) ≈ 0.125 atol = 1.0e-10

    R62Tc = typeof(ForwardDiff.Tag(_R62C(), Float64))
    T_lo62, T_mid62, T_hi62 = sort(
        [R62Ta, R62Tb, R62Tc];
        lt = (a, b) -> promote_type(
            ForwardDiff.Dual{a, Float64, 1}, ForwardDiff.Dual{b, Float64, 1}
        ) <: ForwardDiff.Dual{b},
    )
    Dm0_62 = ForwardDiff.Dual{T_mid62, Float64, 0}
    Dm1_62 = ForwardDiff.Dual{T_mid62, Float64, 1}
    x_mismatch62 = ForwardDiff.Dual{T_hi62, Real, 2}(
        Dm0_62(4.0, ForwardDiff.Partials{0, Float64}(())),
        ForwardDiff.Partials{2, Real}((Dm1_62(1.0, ForwardDiff.Partials((0.5,))), 0.0)),
    )
    xs_62 = FDExt_r62._strip_tag_type(Val(T_lo62), x_mismatch62)
    @test ForwardDiff.value(ForwardDiff.value(xs_62)) == 4.0
    @test ForwardDiff.partials(ForwardDiff.partials(xs_62, 1), 1) == 0.5
    xe_62 = FDExt_r62._extract_tag_partial(T_mid62, x_mismatch62, 1)
    @test ForwardDiff.value(xe_62) == 0.0
    @test ForwardDiff.partials(xe_62, 1) == 0.5
    @test ForwardDiff.partials(xe_62, 2) == 0.0
    x_rest62 = FDExt_r62._RestoreSymbolTags()(
        ForwardDiff.Dual{:r62_out, Real, 2}(
            Di0_sym62(4.0, ForwardDiff.Partials{0, Float64}(())),
            ForwardDiff.Partials{2, Real}((Di1_sym62(1.0, ForwardDiff.Partials((0.5,))), 0.0)),
        )
    )
    @test ForwardDiff.value(ForwardDiff.value(x_rest62)) == 4.0
    @test ForwardDiff.partials(ForwardDiff.partials(x_rest62, 1), 1) == 0.5

    # P0-3: _make_partials in sensitivity.jl for heterogeneous N >= 2 and N == 0 non-concrete
    R62T3 = typeof(ForwardDiff.Tag(_R62Tag3(), Float64))
    U62 = Union{Float32, Float64}
    u0_het62 = ForwardDiff.Dual{R62T3, U62, 2}(2.0f0, ForwardDiff.Partials{2, U62}((1.0f0, 2.0)))
    p_het62 = ForwardDiff.Dual{R62T3, Float32, 2}(1.0f0, ForwardDiff.Partials((0.0f0, 0.0f0)))
    s_imp62 = solve(
        NonlinearProblem{false}((u, p) -> zero(u) * p, u0_het62, p_het62),
        NewtonRaphson(),
    )
    @test ForwardDiff.partials(s_imp62.u, 1) == 1.0
    @test ForwardDiff.partials(s_imp62.u, 2) == 2.0
    d_ref62 = ForwardDiff.Dual{R62T3, Float64, 2}(0.0, ForwardDiff.Partials((0.0, 0.0)))
    ps_fail62 = FDExt_r62._u0_initial_failure_partials(2.0f0, u0_het62, d_ref62)
    @test Tuple(ps_fail62) == (1.0, 2.0)
    pr0_62 = FDExt_r62._restore_partials(
        FDExt_r62._RestoreSymbolTags(), ForwardDiff.Partials{0, U62}(())
    )
    @test pr0_62 isa ForwardDiff.Partials{0, U62}
    pr2_62 = FDExt_r62._restore_partials(
        FDExt_r62._RestoreSymbolTags(), ForwardDiff.Partials{2, U62}((1.0f0, 2.0))
    )
    @test Tuple(pr2_62) == (1.0, 2.0)
    # _u0_only_partials with rank-deficient u0 and postcondition
    s_rk62 = solve(
        NonlinearProblem{false}(
            (u, p) -> [u[1] - p, zero(u[1])],
            [u0_het62, u0_het62],
            p_het62;
            postcondition = (u, prev, p, cache) -> u,
        ),
        NewtonRaphson(),
    )
    @test ForwardDiff.partials(s_rk62.u[2], 1) ≈ 1.0 atol = 1.0e-6
    @test ForwardDiff.partials(s_rk62.u[2], 2) ≈ 2.0 atol = 1.0e-6

    # P1-1: cyclic mutable SciMLStructures with Vector{Complex{<:Dual}}
    R62T4 = typeof(ForwardDiff.Tag(_R62Tag4(), Float64))
    Dbf62 = ForwardDiff.Dual{R62T4, BigFloat, 1}
    z_bf62 = Complex(
        Dbf62(BigFloat(4), ForwardDiff.Partials((BigFloat(1),))),
        Dbf62(BigFloat(0), ForwardDiff.Partials((BigFloat(0),))),
    )
    sc_bf62 = _R62Cyc(nothing, [z_bf62], z_bf62)
    sc_bf62.self = sc_bf62
    st_bf62 = FDExt_r62._strip_duals(sc_bf62)
    @test !FDExt_r62._has_duals(st_bf62)
    @test st_bf62 !== sc_bf62
    @test st_bf62.head == Complex(BigFloat(4), BigFloat(0))

    Df62_4 = ForwardDiff.Dual{R62T4, Float64, 1}
    z_f62 = Complex(
        Df62_4(4.0, ForwardDiff.Partials((1.0,))),
        Df62_4(0.0, ForwardDiff.Partials((0.0,))),
    )
    sc_f62 = _R62Cyc(nothing, [z_f62], z_f62)
    sc_f62.self = sc_f62
    st_f62 = FDExt_r62._strip_duals(sc_f62)
    @test !FDExt_r62._has_duals(st_f62)
    @test st_f62 !== sc_f62
    @test st_f62.head == Complex(4.0, 0.0)

    # P1-2: lift concrete nested Dual into non-concrete Dual{To, Real, 1} template on reinit!
    R62T5a = typeof(ForwardDiff.Tag(_R62Tag5A(), Float64))
    R62T5b = typeof(ForwardDiff.Tag(_R62Tag5B(), Float64))
    R62T5o = promote_type(
        ForwardDiff.Dual{R62T5a, Float64, 1}, ForwardDiff.Dual{R62T5b, Float64, 1}
    ).parameters[1]
    R62T5i = R62T5o === R62T5b ? R62T5a : R62T5b
    Di5_62 = ForwardDiff.Dual{R62T5i, Float64, 1}
    DoR5_62 = ForwardDiff.Dual{R62T5o, Real, 1}
    DoC5_62 = ForwardDiff.Dual{R62T5o, Di5_62, 1}
    d_t5 = DoR5_62(
        Di5_62(4.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials{1, Real}((Di5_62(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    c5_62 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a], [1.5], (a = d_t5,)),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(solve!(c5_62))
    d_new5 = DoC5_62(
        Di5_62(9.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials((Di5_62(1.0, ForwardDiff.Partials((0.0,))),)),
    )
    reinit!(c5_62, [2.5]; p = (a = d_new5,))
    s5a_62 = solve!(c5_62)
    @test ForwardDiff.value(ForwardDiff.value(s5a_62.u[1])) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s5a_62.u[1], 1)) ≈ 1 / 6 atol = 1.0e-10
    # Inner-tag-only Dual
    reinit!(c5_62, [3.5]; p = (a = Di5_62(16.0, ForwardDiff.Partials((1.0,))),))
    s5b_62 = solve!(c5_62)
    @test ForwardDiff.value(ForwardDiff.value(s5b_62.u[1])) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(s5b_62.u[1]), 1) ≈ 1 / 8 atol = 1.0e-10
    # Template with plain 0.0 value and Dual{Ti} partial
    d_t5_zero = DoR5_62(0.0, ForwardDiff.Partials{1, Real}((Di5_62(1.0, ForwardDiff.Partials((0.0,))),)))
    l5_zero = FDExt_r62._lift_to_dual_p(d_t5_zero, d_new5)
    @test ForwardDiff.value(ForwardDiff.value(l5_zero)) == 9.0
    @test ForwardDiff.partials(ForwardDiff.value(l5_zero), 1) == 1.0
    # Negative test: Union{Float32, Float64} template still rejects nested Dual
    DoU5_62 = ForwardDiff.Dual{R62T5o, Union{Float32, Float64}, 1}
    d_t5_u = DoU5_62(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))
    @test_throws ArgumentError FDExt_r62._lift_to_dual_p(d_t5_u, d_new5)

    # P1-3: _lift_array_elem / _lift_dict_val with V === Any and non-Number elements
    R62T6 = typeof(ForwardDiff.Tag(_R62Tag6(), Float64))
    Df6_62 = ForwardDiff.Dual{R62T6, Float64, 1}
    t6_ro = _R62ROVec{Any}(Any[[1.0], [Df6_62(4.0, ForwardDiff.Partials((1.0,)))]])
    p6_ro = _R62ROVec{Any}(Any[[9.0], [16.0]])
    l6_ro = FDExt_r62._lift_to_dual_p(t6_ro, p6_ro)
    @test eltype(l6_ro[1]) === Df6_62
    @test eltype(l6_ro[2]) === Df6_62
    c6_62 = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[2][1]], [1.5], t6_ro),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(solve!(c6_62))
    reinit!(c6_62, [3.5]; p = p6_ro)
    @test ForwardDiff.value(solve!(c6_62).u[1]) ≈ 4.0 atol = 1.0e-10

    t6_d = Dict{Symbol, Any}(
        :plain => [1.0],
        :dual => [Df6_62(4.0, ForwardDiff.Partials((1.0,)))],
    )
    p6_d = Dict{Symbol, Any}(:b => [9.0])
    l6_d = FDExt_r62._lift_to_dual_p(t6_d, p6_d)
    @test eltype(l6_d[:b]) === Df6_62
    @test ForwardDiff.value(l6_d[:b][1]) == 9.0
end


struct _R63TagA end
struct _R63TagB end
struct _R63TagC end

@testset "R63 regressions" begin
    FDExt_r63 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    R63Ta = typeof(ForwardDiff.Tag(_R63TagA(), Float64))
    R63Tb = typeof(ForwardDiff.Tag(_R63TagB(), Float64))
    R63Tc = typeof(ForwardDiff.Tag(_R63TagC(), Float64))
    R63T1, R63T2, R63T3 = sort(
        [R63Ta, R63Tb, R63Tc];
        lt = (a, b) -> promote_type(
            ForwardDiff.Dual{a, Float64, 1}, ForwardDiff.Dual{b, Float64, 1}
        ) <: ForwardDiff.Dual{b},
    )

    # P0-1: _make_partials / _WidenInnerDual / _SafeDualPair on UnionAll <: Dual
    Do63 = ForwardDiff.Dual{:r63_o, Float64, 2}
    Da63 = ForwardDiff.Dual{:r63_a, Float64, 1}
    Db63 = ForwardDiff.Dual{:r63_b, Float64, 1}
    p63 = Do63(4.0, ForwardDiff.Partials((1.0, 2.0)))
    f63(u, p) = p isa ForwardDiff.Dual ?
        ForwardDiff.Dual{typeof(p).parameters[1], Real, 2}(
            u^2 - ForwardDiff.value(p),
            ForwardDiff.Partials{2, Real}(
                (
                    Da63(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),
                    Db63(-ForwardDiff.partials(p, 2), ForwardDiff.Partials((0.25,))),
                )
            ),
        ) : u^2 - p
    s63_1a = solve(NonlinearProblem{false}(f63, 1.5, p63), NewtonRaphson())
    @test SciMLBase.successful_retcode(s63_1a)
    @test ForwardDiff.value(s63_1a.u) ≈ 2.0 atol = 1.0e-10
    p63_1 = ForwardDiff.partials(s63_1a.u, 1)
    p63_2 = ForwardDiff.partials(s63_1a.u, 2)
    @test p63_1 isa Da63
    @test ForwardDiff.value(p63_1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(p63_1, 1) ≈ -0.125 atol = 1.0e-10
    @test p63_2 isa Db63
    @test ForwardDiff.value(p63_2) ≈ 0.5 atol = 1.0e-10
    @test ForwardDiff.partials(p63_2, 1) ≈ -0.0625 atol = 1.0e-10

    x63_b = ForwardDiff.Dual{R63T3, Real, 2}(
        4.0,
        ForwardDiff.Partials{2, Real}(
            (
                ForwardDiff.Dual{R63T2, Float64, 1}(1.0, ForwardDiff.Partials((0.5,))),
                ForwardDiff.Dual{R63T2, Float64, 2}(2.0, ForwardDiff.Partials((0.25, 0.75))),
            )
        ),
    )
    xs63_b = FDExt_r63._strip_tag_type(Val(R63T1), x63_b)
    @test ForwardDiff.value(xs63_b) == 4.0
    @test ForwardDiff.partials(ForwardDiff.partials(xs63_b, 1), 1) == 0.5
    @test ForwardDiff.partials(ForwardDiff.partials(xs63_b, 2), 2) == 0.75

    d63_c = ForwardDiff.Dual{:r63_out, Real, 2}(
        4.0,
        ForwardDiff.Partials{2, Real}(
            (
                ForwardDiff.Dual{:r63_in, Float64, 1}(1.0, ForwardDiff.Partials((0.5,))),
                ForwardDiff.Dual{:r63_in, Float64, 2}(2.0, ForwardDiff.Partials((0.25, 0.75))),
            )
        ),
    )
    ds63_c = FDExt_r63._build_sanitizer(d63_c)(d63_c)
    @test ForwardDiff.value(ds63_c) == 4.0
    @test ForwardDiff.partials(ForwardDiff.partials(ds63_c, 2), 1) == 0.25

    ps_ua63 = ForwardDiff.Partials{2, ForwardDiff.Dual{R63T2, Float64}}(
        (
            ForwardDiff.Dual{R63T2, Float64, 1}(1.0, ForwardDiff.Partials((0.5,))),
            ForwardDiff.Dual{R63T2, Float64, 2}(2.0, ForwardDiff.Partials((0.25, 0.75))),
        )
    )
    sd63 = FDExt_r63._SafeDualPair{R63T3}()(2.0, ps_ua63)
    @test ForwardDiff.value(sd63) == 2.0
    @test ForwardDiff.partials(ForwardDiff.partials(sd63, 1), 1) == 0.5

    # P0-2: interval.jl non-concrete Dual heterogeneous N>=2 and Union N=1 InitialFailure
    U63 = Union{Float32, Float64}
    DU2_63 = ForwardDiff.Dual{R63T1, U63, 2}
    s63_2a = let c = DU2_63(4.0, ForwardDiff.Partials{2, U63}((1.0f0, 2.0)))
        solve(
            IntervalNonlinearProblem{false}(
                (u, _) -> DU2_63(u^2 - ForwardDiff.value(c), ForwardDiff.Partials{2, U63}((-1.0f0, -2.0))),
                (0.0, 5.0),
            ),
            ITP(),
        )
    end
    @test SciMLBase.successful_retcode(s63_2a)
    @test ForwardDiff.value(s63_2a.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s63_2a.u, 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(s63_2a.u, 2) ≈ 0.5 atol = 1.0e-10

    DU1_63 = ForwardDiff.Dual{R63T1, U63, 1}
    s63_2b = let c = DU1_63(4.0, ForwardDiff.Partials{1, U63}((1.0f0,)))
        solve(
            IntervalNonlinearProblem{false}(
                (u, _) -> DU1_63(u^2 + ForwardDiff.value(c), ForwardDiff.Partials{1, U63}((1.0f0,))),
                (0.0, 5.0),
            ),
            ITP(),
        )
    end
    @test s63_2b.retcode == SciMLBase.ReturnCode.InitialFailure
    @test iszero(ForwardDiff.partials(s63_2b.u, 1))

    # P1-1: _partials_from_matrix on heterogeneous distinct Symbol-tag Duals
    da63_m = Da63(1.0, ForwardDiff.Partials((0.5,)))
    db63_m = Db63(2.0, ForwardDiff.Partials((0.25,)))
    pm63 = FDExt_r63._partials_from_matrix(Any[da63_m db63_m], Val(2))
    @test length(pm63) == 1
    @test pm63[1] isa ForwardDiff.Partials{2, Real}
    @test pm63[1][1] == -da63_m
    @test pm63[1][2] == -db63_m

    # P1-2: _lift_dict_val / _lift_array_elem with concrete containers of Any
    Df63_4 = ForwardDiff.Dual{R63T1, Float64, 1}
    t63_d = Dict{Symbol, Vector{Any}}(:a => Any[Df63_4(4.0, ForwardDiff.Partials((1.0,)))])
    c63_d = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - first(values(p))[1]], [1.5], t63_d),
        NewtonRaphson(),
    )
    @test SciMLBase.successful_retcode(solve!(c63_d))
    reinit!(c63_d, [2.5]; p = Dict{Symbol, Vector{Any}}(:b => Any[9.0]))
    @test c63_d.p[:b][1] isa Df63_4
    @test ForwardDiff.value(solve!(c63_d).u[1]) ≈ 3.0 atol = 1.0e-10

    tv63 = Vector{Any}[Any[Df63_4(4.0, ForwardDiff.Partials((1.0,)))]]
    pv63 = Vector{Any}[Any[9.0], Any[16.0]]
    lv63 = FDExt_r63._lift_to_dual_p(tv63, pv63)
    @test lv63[1][1] isa Df63_4
    @test lv63[2][1] isa Df63_4

    # P1-3: _convert_dual_leaf throws ArgumentError (not MethodError) on incompatible nested Dual
    EU63 = ForwardDiff.Dual{R63T2, U63, 1}
    Di63 = ForwardDiff.Dual{R63T1, Float64, 1}
    p0_63 = (
        a = EU63[],
        b = ForwardDiff.Dual{R63T2, Di63, 1}(
            Di63(4.0, ForwardDiff.Partials((1.0,))),
            ForwardDiff.Partials((Di63(1.0, ForwardDiff.Partials((0.0,))),)),
        ),
    )
    c63_5 = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p.b], [1.5], p0_63), NewtonRaphson())
    @test SciMLBase.successful_retcode(solve!(c63_5))
    bad0_63 = ForwardDiff.Dual{R63T2, Di63, 0}(
        Di63(9.0, ForwardDiff.Partials((1.0,))), ForwardDiff.Partials{0, Di63}(())
    )
    @test_throws ArgumentError reinit!(c63_5, [2.5]; p = (a = Any[bad0_63], b = p0_63.b))
    @test_throws ArgumentError FDExt_r63._convert_dual_leaf(EU63, bad0_63)
    @test_throws ArgumentError FDExt_r63._convert_dual_leaf(EU63, Di63(1.0, ForwardDiff.Partials((0.0,))))
end

mutable struct _SciMLAnyR64{A}
    tunable::A
end
SciMLStructures.isscimlstructure(::_SciMLAnyR64) = true
SciMLStructures.ismutablescimlstructure(::_SciMLAnyR64) = true
SciMLStructures.hasportion(::SciMLStructures.Tunable, ::_SciMLAnyR64) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::_SciMLAnyR64) = (
    s.tunable, v -> (s.tunable = v; s), false,
)
SciMLStructures.replace(::SciMLStructures.Tunable, s::_SciMLAnyR64, v) = _SciMLAnyR64(v)

@testset "R64 regressions" begin
    FDExt_r64 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    R64T1 = typeof(ForwardDiff.Tag(sin, Float64))
    R64T2 = typeof(ForwardDiff.Tag(cos, ForwardDiff.Dual{R64T1, Float64, 1}))

    # P0-1: 3+ element heterogeneous partials with unorderable or mismatched-arity Duals + non-Dual
    Da64 = ForwardDiff.Dual{:r64_a3, Float64, 1}
    Db64 = ForwardDiff.Dual{:r64_b3, Float64, 1}
    Do64 = ForwardDiff.Dual{:r64_o3, Float64, 3}
    Dc64 = ForwardDiff.Dual{:r64_c3, Float64, 1}
    D2_64 = ForwardDiff.Dual{:r64_a3, Float64, 2}
    da64 = Da64(1.0, ForwardDiff.Partials((0.5,)))
    db64 = Db64(2.0, ForwardDiff.Partials((0.25,)))
    dc64 = Dc64(3.0, ForwardDiff.Partials((0.125,)))
    d2_64 = D2_64(2.0, ForwardDiff.Partials((0.25, 0.75)))

    mp64_1 = FDExt_r64._make_partials(Float64, (da64, db64, 3.0))
    @test mp64_1 isa ForwardDiff.Partials{3, Real}
    @test mp64_1[1] == da64 && mp64_1[2] == db64 && mp64_1[3] == 3.0

    mp64_2 = FDExt_r64._make_partials(Float64, (da64, d2_64, 3.0))
    @test mp64_2 isa ForwardDiff.Partials{3, Real}
    @test mp64_2[1] == da64 && mp64_2[2] == d2_64 && mp64_2[3] == 3.0

    mp64_3 = FDExt_r64._make_partials(Float64, (da64, db64, dc64))
    @test mp64_3 isa ForwardDiff.Partials{3, Real}
    @test mp64_3[1] == da64 && mp64_3[2] == db64 && mp64_3[3] == dc64

    pm64 = FDExt_r64._partials_from_matrix(Any[da64 db64 3.0], Val(3))
    @test length(pm64) == 1 && pm64[1] isa ForwardDiff.Partials{3, Real}
    @test pm64[1][1] == -da64 && pm64[1][2] == -db64 && pm64[1][3] == -3.0

    p0_64 = Do64(4.0, ForwardDiff.Partials((1.0, 2.0, 3.0)))
    f64_3(u, p) = p isa ForwardDiff.Dual ?
        ForwardDiff.Dual{typeof(p).parameters[1], Real, 3}(
            u^2 - ForwardDiff.value(p),
            ForwardDiff.Partials{3, Real}(
                (
                    Da64(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),
                    Db64(-ForwardDiff.partials(p, 2), ForwardDiff.Partials((0.25,))),
                    -ForwardDiff.partials(p, 3),
                )
            ),
        ) : u^2 - p
    s64_1 = solve(NonlinearProblem{false}(f64_3, 1.5, p0_64), NewtonRaphson())
    @test SciMLBase.successful_retcode(s64_1)
    @test ForwardDiff.value(s64_1.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_1.u, 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s64_1.u, 1), 1) ≈ -0.125 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_1.u, 2)) ≈ 0.5 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s64_1.u, 2), 1) ≈ -0.0625 atol = 1.0e-10
    @test ForwardDiff.partials(s64_1.u, 3) ≈ 0.75 atol = 1.0e-10

    # Pass p0_64 so interval.jl intercepts (without a Dual parameter, BracketingNonlinearSolve
    # hits ForwardDiff.sub_tuples on heterogeneous Partials{3, Real}).
    f64_iv3(u, p) = p isa ForwardDiff.Dual ?
        ForwardDiff.Dual{typeof(p).parameters[1], Real, 3}(
            u^2 - ForwardDiff.value(p),
            ForwardDiff.Partials{3, Real}(
                (
                    Da64(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),
                    Db64(-ForwardDiff.partials(p, 2), ForwardDiff.Partials((0.25,))),
                    -ForwardDiff.partials(p, 3),
                )
            ),
        ) : u^2 - p
    s64_iv = solve(IntervalNonlinearProblem{false}(f64_iv3, (0.0, 5.0), p0_64), ITP())
    @test SciMLBase.successful_retcode(s64_iv)
    @test ForwardDiff.value(s64_iv.u) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_iv.u, 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_iv.u, 2)) ≈ 0.5 atol = 1.0e-10
    @test ForwardDiff.partials(s64_iv.u, 3) ≈ 0.75 atol = 1.0e-10

    # P0-2: _SafeDualPair / _strip_tag_type / _SanitizeSymbolTags with Dual value + unorderable/mismatched Dual partial
    sd64_u = FDExt_r64._SafeDualPair{:r64_outer}()(
        da64, ForwardDiff.Partials{1, Db64}((db64,))
    )
    @test sd64_u isa ForwardDiff.Dual{:r64_outer, Real, 1}
    @test ForwardDiff.value(sd64_u) == da64
    @test ForwardDiff.partials(sd64_u, 1) == db64

    sd64_m = FDExt_r64._SafeDualPair{:r64_outer}()(
        da64, ForwardDiff.Partials{1, D2_64}((d2_64,))
    )
    @test sd64_m isa ForwardDiff.Dual{:r64_outer, Real, 1}
    @test ForwardDiff.value(sd64_m) == da64
    @test ForwardDiff.partials(sd64_m, 1) == d2_64

    D1_r64 = ForwardDiff.Dual{R64T1, Float64, 1}
    d1_r64 = D1_r64(1.0, ForwardDiff.Partials((1.0,)))
    x_strip64 = ForwardDiff.Dual{R64T2, Real, 1}(da64, ForwardDiff.Partials{1, Real}((d2_64,)))
    xs64 = FDExt_r64._strip_tag_type(Val(R64T1), x_strip64)
    @test xs64 isa ForwardDiff.Dual{R64T2, Real, 1}
    @test ForwardDiff.value(xs64) == da64
    @test ForwardDiff.partials(xs64, 1) == d2_64

    x_san64 = ForwardDiff.Dual{:r64_san_o, Real, 1}(da64, ForwardDiff.Partials{1, Real}((d2_64,)))
    xsn64 = FDExt_r64._build_sanitizer(x_san64)(x_san64)
    @test ForwardDiff.value(xsn64) isa ForwardDiff.Dual
    @test ForwardDiff.partials(ForwardDiff.partials(xsn64, 1), 1) == 0.25

    # Direct check of _SafeDualPair with nested Dual{:sa1} value and Partials{1, Real} containing Dual{:sb1}
    # (in end-to-end solve, Jᵤ::Dual{_SafeTag{:sa1}} \ Dual{:sb1} hits ForwardDiff's own DualMismatchError).
    Da_s64 = ForwardDiff.Dual{:r64_sa1, Float64, 1}
    Db_s64 = ForwardDiff.Dual{:r64_sb1, Float64, 1}
    sd64_p = FDExt_r64._SafeDualPair{:r64_so1}()(
        Da_s64(4.0, ForwardDiff.Partials((1.0,))),
        ForwardDiff.Partials{1, Real}((Db_s64(1.0, ForwardDiff.Partials((-0.25,))),)),
    )
    @test sd64_p isa ForwardDiff.Dual{:r64_so1, Real, 1}
    @test ForwardDiff.value(ForwardDiff.value(sd64_p)) == 4.0
    @test ForwardDiff.partials(ForwardDiff.partials(sd64_p, 1), 1) == -0.25

    # P0-3: vector _implicit_partials with unorderable Symbol tags and mismatched-arity ForwardDiff.Tag
    Do_v64 = ForwardDiff.Dual{:r64_o2v, Float64, 2}
    Da_v64 = ForwardDiff.Dual{:r64_a2v, Float64, 1}
    Db_v64 = ForwardDiff.Dual{:r64_b2v, Float64, 1}
    p0_v64 = Do_v64(4.0, ForwardDiff.Partials((1.0, 2.0)))
    f64_vec(u, p) = p isa ForwardDiff.Dual ?
        [
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 2}(
                u[1]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{2, Real}(
                    (
                        Da_v64(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),
                        Db_v64(-ForwardDiff.partials(p, 2), ForwardDiff.Partials((0.25,))),
                    )
                ),
            ),
        ] : [u[1]^2 - p]
    s64_v1 = solve(NonlinearProblem{false}(f64_vec, [1.5], p0_v64), NewtonRaphson())
    @test SciMLBase.successful_retcode(s64_v1)
    @test ForwardDiff.value(s64_v1.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_v1.u[1], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s64_v1.u[1], 1), 1) ≈ -0.125 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_v1.u[1], 2)) ≈ 0.5 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s64_v1.u[1], 2), 1) ≈ -0.0625 atol = 1.0e-10

    Do_v64_2 = ForwardDiff.Dual{R64T2, Float64, 2}
    D2_r64 = ForwardDiff.Dual{R64T1, Float64, 2}
    p0_v64_2 = Do_v64_2(4.0, ForwardDiff.Partials((1.0, 2.0)))
    f64_vec2(u, p) = p isa ForwardDiff.Dual ?
        [
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 2}(
                u[1]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{2, Real}(
                    (
                        D1_r64(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),
                        D2_r64(-ForwardDiff.partials(p, 2), ForwardDiff.Partials((0.25, 0.75))),
                    )
                ),
            ),
        ] : [u[1]^2 - p]
    s64_v2 = solve(NonlinearProblem{false}(f64_vec2, [1.5], p0_v64_2), NewtonRaphson())
    @test SciMLBase.successful_retcode(s64_v2)
    @test ForwardDiff.value(s64_v2.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_v2.u[1], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s64_v2.u[1], 1), 1) ≈ -0.125 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s64_v2.u[1], 2)) ≈ 0.5 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s64_v2.u[1], 2), 1) ≈ -0.0625 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s64_v2.u[1], 2), 2) ≈ -0.1875 atol = 1.0e-10

    # P1-1: incompatible Dual lifts throw ArgumentError (not MethodError)
    d_ti64 = D1_r64(2.0, ForwardDiff.Partials((1.0,)))
    d_nest64 = ForwardDiff.Dual{R64T2}(d_ti64, ForwardDiff.Partials((D1_r64(1.0, ForwardDiff.Partials((0.0,))),)))
    for empty_b in (ForwardDiff.Dual{R64T2, Float64, 1}[], Float64[], Union{Float32, Float64}[])
        p_e = (; a = [d_nest64], b = empty_b)
        c_e = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a[1]], [1.5], p_e), NewtonRaphson())
        @test_throws ArgumentError reinit!(c_e; p = (; a = [d_nest64], b = [d_ti64]))
    end
    p_sc64 = (; a = d_nest64, b = ForwardDiff.Dual{R64T2}(1.0, 0.0))
    c_sc64 = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.5], p_sc64), NewtonRaphson())
    @test_throws ArgumentError reinit!(c_sc64; p = (; a = d_nest64, b = d_ti64))
    p_csc64 = (; a = d_nest64, b = Complex(ForwardDiff.Dual{R64T2}(1.0, 0.0), ForwardDiff.Dual{R64T2}(0.0, 0.0)))
    c_csc64 = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.5], p_csc64), NewtonRaphson())
    @test_throws ArgumentError reinit!(c_csc64; p = (; a = d_nest64, b = d_ti64))
    @test_throws ArgumentError FDExt_r64._convert_dual_leaf(Float64, ForwardDiff.Dual{R64T1}(1.0))
    @test_throws ArgumentError FDExt_r64._convert_dual_leaf(
        Union{Float32, Float64}, ForwardDiff.Dual{R64T1}(1.0)
    )
    @test_throws ArgumentError FDExt_r64._convert_dual_leaf(
        ForwardDiff.Dual{:r64_la, Union{Float32, Float64}, 1},
        ForwardDiff.Dual{:r64_lb}(1.0, 1.0),
    )
    # Valid same-tag Float32 -> Float64 widening still succeeds
    dw64 = FDExt_r64._convert_dual_leaf(
        ForwardDiff.Dual{R64T1, Float64, 1}, ForwardDiff.Dual{R64T1}(1.0f0, 2.0f0)
    )
    @test dw64 isa ForwardDiff.Dual{R64T1, Float64, 1}
    @test ForwardDiff.value(dw64) == 1.0 && ForwardDiff.partials(dw64, 1) == 2.0

    # P1-2: _lift_portion and _lift_dict_val preserve Duals in non-fixed Vector{Any} containers
    d_any64 = ForwardDiff.Dual{:r64_sa_any}(4.0, 1.0)
    prob_a1 = NonlinearProblem{false}((u, p) -> [u[1]^2 - p.tunable[1]], [1.5], _SciMLAnyR64(Any[d_any64]))
    c_a1 = init(prob_a1, NewtonRaphson())
    @test SciMLBase.successful_retcode(solve!(c_a1))
    reinit!(c_a1, [2.5]; p = _SciMLAnyR64(Any[9.0]))
    @test c_a1.p.tunable[1] isa typeof(d_any64)
    reinit!(c_a1, [3.5]; p = _SciMLAnyR64([ForwardDiff.Dual{:r64_sa_any}(16.0, 1.0)]))
    s_a1 = solve!(c_a1)
    @test SciMLBase.successful_retcode(s_a1)
    @test ForwardDiff.value(s_a1.u[1]) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_a1.u[1], 1) ≈ 0.125 atol = 1.0e-10

    D_u64 = ForwardDiff.Dual{:r64_du1, Float64, 1}
    p_u64 = Dict{Symbol, Union{Vector{Any}, String}}(
        :a => Any[D_u64(4.0, ForwardDiff.Partials((1.0,)))], :s => "hi"
    )
    prob_a2 = NonlinearProblem{false}(
        (u, p) -> [u[1]^2 - (haskey(p, :b) ? p[:b][1] : p[:a][1])], [1.5], p_u64
    )
    c_a2 = init(prob_a2, NewtonRaphson())
    @test SciMLBase.successful_retcode(solve!(c_a2))
    reinit!(c_a2, [2.5]; p = Dict{Symbol, Union{Vector{Any}, String}}(:b => Any[9.0]))
    @test c_a2.p[:b][1] isa D_u64
    reinit!(c_a2, [3.5]; p = Dict{Symbol, Vector{Any}}(:b => Any[D_u64(16.0, ForwardDiff.Partials((1.0,)))]))
    s_a2 = solve!(c_a2)
    @test SciMLBase.successful_retcode(s_a2)
    @test ForwardDiff.value(s_a2.u[1]) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_a2.u[1], 1) ≈ 0.125 atol = 1.0e-10
end

struct _UnstBoxR65{T}
    val::T
end

@testset "R65 regressions" begin
    FDExt_r65 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    T1 = typeof(ForwardDiff.Tag(sin, Float64))
    T2 = typeof(ForwardDiff.Tag(cos, ForwardDiff.Dual{T1, Float64, 1}))
    T3 = typeof(ForwardDiff.Tag(tan, ForwardDiff.Dual{T2, Float64, 1}))
    D1 = ForwardDiff.Dual{T1, Float64, 1}
    Da = ForwardDiff.Dual{:r65_p_a, Float64, 1}
    Db = ForwardDiff.Dual{:r65_p_b, Float64, 1}
    Dc = ForwardDiff.Dual{:r65_p_c, Float64, 1}
    da = Da(1.0, ForwardDiff.Partials((0.5,)))
    db = Db(2.0, ForwardDiff.Partials((0.25,)))
    dc = Dc(3.0, ForwardDiff.Partials((0.125,)))

    # P0-1a: single-column Vector{Real} with orderable ForwardDiff.Tag
    p0_a = ForwardDiff.Dual{T2, Float64, 1}(4.0, ForwardDiff.Partials((1.0,)))
    f65_a(u, p) = p isa ForwardDiff.Dual ? [
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 1}(
                u[1]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{1, Real}((D1(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),)),
            ),
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 1}(
                u[2]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{1, Real}((-ForwardDiff.partials(p, 1),)),
            ),
        ] : [u[1]^2 - p, u[2]^2 - p]
    s65_a = solve(NonlinearProblem{false}(f65_a, [1.5, 1.5], p0_a), NewtonRaphson())
    @test SciMLBase.successful_retcode(s65_a)
    @test ForwardDiff.value(s65_a.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s65_a.u[1], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s65_a.u[1], 1), 1) ≈ -0.125 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s65_a.u[2], 1)) ≈ 0.25 atol = 1.0e-10

    # P0-1b: single-column UnionAll <: Dual ([da, db])
    p0_b = ForwardDiff.Dual{:r65_o_1, Float64, 1}(4.0, ForwardDiff.Partials((1.0,)))
    f65_b(u, p) = p isa ForwardDiff.Dual ? [
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 1}(
                u[1]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{1, Real}((Da(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),)),
            ),
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 1}(
                u[2]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{1, Real}((Db(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.25,))),)),
            ),
        ] : [u[1]^2 - p, u[2]^2 - p]
    s65_b = solve(NonlinearProblem{false}(f65_b, [1.5, 1.5], p0_b), NewtonRaphson())
    @test SciMLBase.successful_retcode(s65_b)
    @test ForwardDiff.value(ForwardDiff.partials(s65_b.u[1], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s65_b.u[1], 1), 1) ≈ -0.125 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s65_b.u[2], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s65_b.u[2], 1), 1) ≈ -0.0625 atol = 1.0e-10

    # P0-1c: _implicit_partials_per_col with col1::Vector{Real} + col2::Vector{Db}
    p0_c = ForwardDiff.Dual{:r65_o_2, Float64, 2}(4.0, ForwardDiff.Partials((1.0, 2.0)))
    f65_c(u, p) = p isa ForwardDiff.Dual ? [
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 2}(
                u[1]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{2, Real}(
                    (
                        Da(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),
                        Db(-ForwardDiff.partials(p, 2), ForwardDiff.Partials((0.25,))),
                    )
                ),
            ),
            ForwardDiff.Dual{typeof(p).parameters[1], Real, 2}(
                u[2]^2 - ForwardDiff.value(p),
                ForwardDiff.Partials{2, Real}(
                    (
                        -ForwardDiff.partials(p, 1),
                        Db(-ForwardDiff.partials(p, 2), ForwardDiff.Partials((0.75,))),
                    )
                ),
            ),
        ] : [u[1]^2 - p, u[2]^2 - p]
    s65_c = solve(NonlinearProblem{false}(f65_c, [1.5, 1.5], p0_c), NewtonRaphson())
    @test SciMLBase.successful_retcode(s65_c)
    @test ForwardDiff.value(ForwardDiff.partials(s65_c.u[1], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s65_c.u[1], 1), 1) ≈ -0.125 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s65_c.u[1], 2)) ≈ 0.5 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s65_c.u[1], 2), 1) ≈ -0.0625 atol = 1.0e-10
    @test ForwardDiff.partials(s65_c.u[2], 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s65_c.u[2], 2), 1) ≈ -0.1875 atol = 1.0e-10

    # P0-1d: _apply_u0_kernel_partials with singular Jᵤ and Vector{Real} u0 column
    Do1_65 = ForwardDiff.Dual{T2, Real, 1}
    u0_d65 = [
        Do1_65(2.0, ForwardDiff.Partials{1, Real}((da,))),
        Do1_65(3.0, ForwardDiff.Partials{1, Real}((1.0,))),
    ]
    s65_d = solve(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p, zero(u[1] - p)], u0_d65, p0_a),
        TrustRegion(),
    )
    @test SciMLBase.successful_retcode(s65_d)
    @test ForwardDiff.value(s65_d.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.partials(s65_d.u[1], 1) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.value(s65_d.u[2]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s65_d.u[2], 1) ≈ 1.0 atol = 1.0e-10

    # P0-2a & P0-2b: _make_partials with Complex + unorderable Duals
    mp65_a = FDExt_r65._make_partials(Float64, (Complex(da, da), db, dc))
    @test mp65_a isa ForwardDiff.Partials{3, Number}
    @test mp65_a[1] == Complex(da, da) && mp65_a[2] == db && mp65_a[3] == dc
    mp65_b = FDExt_r65._make_partials(Float64, (da, db, 1.0 + 2.0im))
    @test mp65_b isa ForwardDiff.Partials{3, Number}
    @test mp65_b[1] == da && mp65_b[2] == db && mp65_b[3] == 1.0 + 2.0im

    # P0-2c: InitialFailure with resid_prototype = Any[0.0] or Number[0.0]
    for rp in (Any[0.0], Number[0.0])
        f65!(du, u, p) = (du[1] = u[1]^2 - p.a - p.w.val; nothing)
        initprob = NonlinearProblem((v, p) -> [v[1]^2 + 1.0], [1.0])
        initdata = SciMLBase.OverrideInitData(initprob, nothing, nothing, nothing)
        fn = NonlinearFunction(f65!; resid_prototype = rp, initialization_data = initdata)
        p0_if = (; a = ForwardDiff.Dual{T2}(4.0, 1.0), w = _UnstBoxR65(D1(1.0, ForwardDiff.Partials((1.0,)))))
        s_if = solve(NonlinearProblem(fn, [1.5], p0_if), NewtonRaphson())
        @test s_if.retcode == SciMLBase.ReturnCode.InitialFailure
    end

    # P0-3a & P0-3b: _SafeDualPair with Union{Float64, <:Dual} and nested non-concrete Dual Partials
    sd65_a = FDExt_r65._SafeDualPair{:r65_outer}()(
        db, ForwardDiff.Partials{1, Union{Float64, Da}}((da,))
    )
    @test sd65_a isa ForwardDiff.Dual{:r65_outer, Real, 1}
    @test ForwardDiff.value(sd65_a) == db && ForwardDiff.partials(sd65_a, 1) == da

    D1_u = ForwardDiff.Dual{T1, Union{Float32, Float64}, 1}
    d1 = D1(1.0, ForwardDiff.Partials((0.5,)))
    d1_u = D1_u(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))
    Do_u = ForwardDiff.Dual{T2, D1_u, 1}
    p_el = Do_u(d1_u, ForwardDiff.Partials{1, D1_u}((d1_u,)))
    sd65_b = FDExt_r65._SafeDualPair{T3}()(d1, ForwardDiff.Partials{1, Do_u}((p_el,)))
    @test sd65_b isa ForwardDiff.Dual{T3, Do_u, 1}
    @test ForwardDiff.value(ForwardDiff.value(ForwardDiff.value(sd65_b))) == 1.0
    sd65_b2 = FDExt_r65._SafeDualPair{T3}()(d1_u, ForwardDiff.Partials{1, Do_u}((p_el,)))
    @test sd65_b2 isa ForwardDiff.Dual{T3, Do_u, 1}

    # P1-1: non-concrete Dual{T, Union{Float32, Float64}, 1} across sensitivity.jl & lifting.jl
    z_u = D1_u(0.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,)))
    Do1_u = ForwardDiff.Dual{T2, D1_u, 1}
    u0_u = [
        Do1_u(D1_u(2.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,))), ForwardDiff.Partials{1, D1_u}((z_u,))),
        Do1_u(D1_u(3.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,))), ForwardDiff.Partials{1, D1_u}((d1_u,))),
    ]
    res_1a = FDExt_r65._apply_u0_kernel_partials(
        [4.0 0.0; 0.0 0.0], zeros(2, 1), ForwardDiff.Dual{T2, Float64, 1}(4.0, ForwardDiff.Partials((1.0,))), u0_u
    )
    @test size(res_1a) == (2, 1)
    res_1b = FDExt_r65._apply_u0_kernel_partials_mat(
        [4.0 0.0; 0.0 0.0],
        zeros(2, 2),
        ForwardDiff.Dual{T2, Float64, 2}(4.0, ForwardDiff.Partials((1.0, 2.0))),
        [2.0, 3.0],
        (D1_u[z_u, d1_u], Db[Db(0.0, ForwardDiff.Partials((0.0,))), db]),
    )
    @test size(res_1b) == (2, 2)
    @test FDExt_r65._dual_leaf_norm(D1_u[]) == 0.0
    zret = FDExt_r65._zero_retag_dual(T2, D1_u, Val(1))
    @test zret isa ForwardDiff.Dual{T2, D1_u, 1}
    mat_sp = FDExt_r65._safe_materialize_array(sparse([1], [1], D1_u[d1_u], 2, 2))
    @test size(mat_sp) == (2, 2) && mat_sp[1, 1] == d1_u
    ok_mz, mz_u = FDExt_r65._materialize_zero(D1_u)
    ok_mo, mo_u = FDExt_r65._materialize_one(D1_u)
    @test ok_mz && ForwardDiff.value(mz_u) == 0.0
    @test ok_mo && ForwardDiff.value(mo_u) == 1.0
    lsv = FDExt_r65._lift_to_dual_p(view(SVector{3, D1_u}(d1_u, d1_u, d1_u), 1:2), [9.0, 16.0])
    @test length(lsv) == 2 && ForwardDiff.value(lsv[1]) == 9.0 && ForwardDiff.value(lsv[2]) == 16.0

    # P1-2: concrete non-Dual scalar templates throw ArgumentError on incompatible Dual lifts
    d_ti = D1(2.0, ForwardDiff.Partials((1.0,)))
    d_ti0 = D1(2.0, ForwardDiff.Partials((0.0,)))
    d_nest = ForwardDiff.Dual{T2}(d_ti, ForwardDiff.Partials((D1(1.0, ForwardDiff.Partials((0.0,))),)))
    c_12a = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.5], (; a = d_nest, b = 1.0)), NewtonRaphson())
    @test_throws ArgumentError reinit!(c_12a; p = (; a = d_nest, b = d_ti))
    @test_throws ArgumentError reinit!(c_12a; p = (; a = d_nest, b = d_ti0))
    c_12c = init(NonlinearProblem((u, p) -> [u[1]^2 - p.a], [1.5], (; a = d_nest, b = 1.0 + 0.0im)), NewtonRaphson())
    @test_throws ArgumentError reinit!(c_12c; p = (; a = d_nest, b = d_ti))

    # P1-3: Dual-initialized cache survives intermediate primal reinit!
    p0_13a = Dict{Symbol, Union{Vector{Float64}, Vector{D1}}}(:a => [D1(4.0, ForwardDiff.Partials((1.0,)))])
    c_13a = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - (haskey(p, :b) ? p[:b][1] : p[:a][1])], [1.5], p0_13a), NewtonRaphson())
    reinit!(c_13a, [2.5]; p = Dict{Symbol, Union{Vector{Float64}, Vector{D1}}}(:b => [9.0]))
    reinit!(c_13a, [3.5]; p = Dict{Symbol, Vector{D1}}(:b => [D1(16.0, ForwardDiff.Partials((1.0,)))]))
    s_13a = solve!(c_13a)
    @test ForwardDiff.value(s_13a.u[1]) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_13a.u[1], 1) ≈ 0.125 atol = 1.0e-10

    p0_13b = Any[D1(4.0, ForwardDiff.Partials((1.0,)))]
    c_13b = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - (isempty(p) ? 9.0 : p[1])], [1.5], p0_13b), NewtonRaphson())
    reinit!(c_13b, [2.5]; p = Any[])
    reinit!(c_13b, [3.5]; p = [D1(16.0, ForwardDiff.Partials((1.0,)))])
    s_13b = solve!(c_13b)
    @test ForwardDiff.value(s_13b.u[1]) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_13b.u[1], 1) ≈ 0.125 atol = 1.0e-10

    p0_13c = Dict{Symbol, Any}(:a => D1(4.0, ForwardDiff.Partials((1.0,))))
    c_13c = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - (haskey(p, :a) ? p[:a] : 9.0)], [1.5], p0_13c), NewtonRaphson())
    reinit!(c_13c, [2.5]; p = Dict{Symbol, Any}(:s => "x"))
    reinit!(c_13c, [3.5]; p = Dict(:a => D1(16.0, ForwardDiff.Partials((1.0,)))))
    s_13c = solve!(c_13c)
    @test ForwardDiff.value(s_13c.u[1]) ≈ 4.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_13c.u[1], 1) ≈ 0.125 atol = 1.0e-10

    # Genuinely primal-p cache (Dual only in bounds) still rejects Dual p reinit!
    c_primal_p = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1]], [1.5], Any[4.0];
            lb = [D1(0.0, ForwardDiff.Partials((1.0,)))],
            ub = [D1(10.0, ForwardDiff.Partials((0.0,)))],
        ),
        TrustRegion(),
    )
    @test c_primal_p isa NonlinearSolveBase.NonlinearSolveForwardDiffCache
    @test !c_primal_p.p_has_dual
    @test_throws ArgumentError reinit!(c_primal_p, [2.5]; p = [D1(16.0, ForwardDiff.Partials((1.0,)))])
end

struct _ZeroBasedVecR66{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_ZeroBasedVecR66) = size(v.data)
Base.axes(v::_ZeroBasedVecR66) = (0:(length(v.data) - 1),)
Base.getindex(v::_ZeroBasedVecR66, i::Int) = v.data[i + 1]
Base.setindex!(v::_ZeroBasedVecR66, x, i::Int) = (v.data[i + 1] = x; v)
Base.IndexStyle(::Type{<:_ZeroBasedVecR66}) = IndexCartesian()
Base.map(f, v::_ZeroBasedVecR66) = _ZeroBasedVecR66(map(f, v.data))

@testset "R66 regressions" begin
    FDExt_r66 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P1-1: non-concrete Dual{T, Union{Float32, Float64}, 1} structured arrays + Complex{Union{...}}
    Dnc66 = ForwardDiff.Dual{:r66_f1_nc, Union{Float32, Float64}, 1}
    d4_66 = Dnc66(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))
    d9_66 = Dnc66(9.0f0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0f0,)))
    z0_66 = Dnc66(0.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,)))
    M0_66 = Matrix{Dnc66}(undef, 2, 2)
    M0_66[1, 1] = d4_66; M0_66[2, 2] = d4_66; M0_66[1, 2] = z0_66; M0_66[2, 1] = z0_66

    c66_1 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1, 1], u[2]^2 - p[2, 2]], [1.5, 1.5], M0_66
        ),
        NewtonRaphson(),
    )
    reinit!(c66_1; p = Diagonal(Dnc66[d9_66, d9_66]))
    s66_1 = solve!(c66_1)
    @test SciMLBase.successful_retcode(s66_1)
    @test ForwardDiff.value(s66_1.u[1]) ≈ 3.0 atol = 1.0e-6
    @test ForwardDiff.value(s66_1.u[2]) ≈ 3.0 atol = 1.0e-6
    @test ForwardDiff.partials(s66_1.u[1], 1) ≈ 1 / 6 atol = 1.0e-6
    @test ForwardDiff.partials(s66_1.u[2], 1) ≈ 1 / 6 atol = 1.0e-6

    c66_2 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1, 1], u[2]^2 - p[2, 2]], [1.5, 1.5], UpperTriangular(M0_66)
        ),
        NewtonRaphson(),
    )
    reinit!(c66_2; p = Diagonal(Dnc66[d9_66, d9_66]))
    s66_2 = solve!(c66_2)
    @test SciMLBase.successful_retcode(s66_2)
    @test ForwardDiff.value(s66_2.u[1]) ≈ 3.0 atol = 1.0e-6
    @test ForwardDiff.partials(s66_2.u[1], 1) ≈ 1 / 6 atol = 1.0e-6

    c66_3 = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p[1, 1], u[2]^2 - p[2, 2]],
            [1.5, 1.5],
            PermutedDimsArray(M0_66, (2, 1)),
        ),
        NewtonRaphson(),
    )
    reinit!(c66_3; p = PermutedDimsArray(Diagonal(Dnc66[d9_66, d9_66]), (2, 1)))
    s66_3 = solve!(c66_3)
    @test SciMLBase.successful_retcode(s66_3)
    @test ForwardDiff.value(s66_3.u[1]) ≈ 3.0 atol = 1.0e-6
    @test ForwardDiff.partials(s66_3.u[1], 1) ≈ 1 / 6 atol = 1.0e-6

    v_diag66 = view(Diagonal(Dnc66[d9_66, d9_66]), 1:2, 1:2)
    stripped_v66 = FDExt_r66._strip_duals(v_diag66)
    @test !FDExt_r66._has_duals(stripped_v66)
    @test stripped_v66[1, 1] == 9.0f0 && stripped_v66[1, 2] == 0.0

    ok_cz66, cz66 = FDExt_r66._materialize_zero(Complex{Union{Float32, Float64}})
    ok_co66, co66 = FDExt_r66._materialize_one(Complex{Union{Float32, Float64}})
    @test ok_cz66 && cz66 isa Complex{Union{Float32, Float64}} && cz66 == 0
    @test ok_co66 && co66 isa Complex{Union{Float32, Float64}} && co66 == 1

    # P1-2: in-place InitialFailure with strippable Dual p and abstract Number resid_prototype
    for proto in (Number[0.0], Real[0.0], Union{Float32, Float64}[0.0])
        initprob = NonlinearProblem((u, p) -> [u[1]^2 + 1.0], [0.0], nothing)
        initdata = SciMLBase.OverrideInitData(initprob, nothing, nothing, nothing)
        f66! = NonlinearFunction{true}(
            (du, u, p) -> (du[1] = u[1]^2 - p.a; nothing);
            resid_prototype = copy(proto), initialization_data = initdata,
        )
        prob66 = NonlinearProblem(f66!, [1.0], (; a = ForwardDiff.Dual{:r66_f2}(2.0, 1.0)))
        s66_if = solve(prob66, NewtonRaphson(); initializealg = SciMLBase.OverrideInit())
        @test s66_if.retcode == SciMLBase.ReturnCode.InitialFailure
        @test s66_if.resid[1] ≈ -1.0 atol = 1.0e-12
    end

    # P1-3: _lift_compatible checks field/value compatibility for NamedTuple, Tuple, and AbstractDict
    d2_66 = ForwardDiff.Dual{:r66_f3}(2.0, 1.0)
    d7_66 = ForwardDiff.Dual{:r66_f3}(7.0, 1.0)

    p0_nt66 = Dict{Symbol, Any}(:a => (x = d2_66,), :b => (x = 1.0,))
    c_nt66 = init(NonlinearProblem((u, p) -> [u[1]^2 - p[:a].x - p[:b].x], [1.5], p0_nt66), NewtonRaphson())
    reinit!(c_nt66; p = Dict{Symbol, Any}(:a => (x = 2.0,), :b => (x = d7_66,)))
    s_nt66 = solve!(c_nt66)
    @test SciMLBase.successful_retcode(s_nt66)
    @test ForwardDiff.value(s_nt66.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_nt66.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    p0_t66 = Any[(d2_66,), (1.0,)]
    c_t66 = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1][1] - p[2][1]], [1.5], p0_t66), NewtonRaphson())
    reinit!(c_t66; p = Any[(2.0,), (d7_66,)])
    s_t66 = solve!(c_t66)
    @test SciMLBase.successful_retcode(s_t66)
    @test ForwardDiff.value(s_t66.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_t66.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    p0_d66 = Any[Dict(:x => d2_66), Dict(:x => 1.0)]
    c_d66 = init(NonlinearProblem((u, p) -> [u[1]^2 - p[1][:x] - p[2][:x]], [1.5], p0_d66), NewtonRaphson())
    reinit!(c_d66; p = Any[Dict(:x => 2.0), Dict(:x => d7_66)])
    s_d66 = solve!(c_d66)
    @test SciMLBase.successful_retcode(s_d66)
    @test ForwardDiff.value(s_d66.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s_d66.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    # P2-1: _tighten_col on non-1-based AbstractVector
    zv66 = _ZeroBasedVecR66(Real[2.0, ForwardDiff.Dual{:r66_f4}(1.0, 1.0)])
    tc66 = FDExt_r66._tighten_col(zv66)
    @test eltype(tc66) === ForwardDiff.Dual{:r66_f4, Float64, 1}
    @test ForwardDiff.value(tc66[0]) == 2.0 && ForwardDiff.partials(tc66[0], 1) == 0.0
    @test ForwardDiff.value(tc66[1]) == 1.0 && ForwardDiff.partials(tc66[1], 1) == 1.0
end

struct _ReproSciMLPrimalR67
    x::Float64
end
SciMLStructures.isscimlstructure(::_ReproSciMLPrimalR67) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_ReproSciMLPrimalR67) = (
    [p.x], v -> _ReproSciMLPrimalR67(v[1]), false,
)
SciMLStructures.replace(::SciMLStructures.Tunable, p::_ReproSciMLPrimalR67, v) =
    _ReproSciMLPrimalR67(v[1])

struct _ReproSciMLDualR67{T}
    x::T
end
SciMLStructures.isscimlstructure(::_ReproSciMLDualR67) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::_ReproSciMLDualR67) = (
    [p.x], v -> _ReproSciMLDualR67(v[1]), false,
)
SciMLStructures.replace(::SciMLStructures.Tunable, p::_ReproSciMLDualR67, v) =
    _ReproSciMLDualR67(v[1])

mutable struct _R67CycMixed{T}
    a::T
    c::Any
    self::Any
end
SciMLStructures.isscimlstructure(::_R67CycMixed) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::_R67CycMixed) = (
    [s.a], y -> _R67CycMixed(y[1], s.c, s.self), false,
)
SciMLStructures.replace(::SciMLStructures.Tunable, s::_R67CycMixed, y) =
    _R67CycMixed(y[1], s.c, s.self)
SciMLStructures.canonicalize(::SciMLStructures.Discrete, s::_R67CycMixed) = (
    Any[s.c, s.self], y -> _R67CycMixed(s.a, y[1], y[2]), false,
)
SciMLStructures.replace(::SciMLStructures.Discrete, s::_R67CycMixed, y) =
    _R67CycMixed(s.a, y[1], y[2])

@testset "R67 regressions" begin
    FDExt_r67 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)

    # P1-1a: reinit! with concrete Float64 u0 on non-concrete Dual u0 cache
    Dnc67 = ForwardDiff.Dual{:r67_f1a, Union{Float32, Float64}, 1}
    u0_67 = Dnc67[Dnc67(1.5, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,)))]
    dp_67 = Dnc67(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))
    c67_1a = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a], u0_67, (; a = dp_67)), NewtonRaphson())
    reinit!(c67_1a, [2.5]; p = (; a = Dnc67(9.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))))
    s67_1a = solve!(c67_1a)
    @test SciMLBase.successful_retcode(s67_1a)
    @test ForwardDiff.value(s67_1a.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s67_1a.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    # P1-1b & P1-1c: reinit! lifting Float64 / Vector{Float64} into Complex{Union{Float32, Float64}}
    CU67 = Complex{Union{Float32, Float64}}
    d4_67 = ForwardDiff.Dual{:r67_f1b}(4.0, 1.0)
    c67_1b = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p.a - real(p.b)], [1.5], (; a = d4_67, b = CU67(1.0, 0.0))
        ),
        NewtonRaphson(),
    )
    reinit!(c67_1b; p = (; a = d4_67, b = 5.0))
    s67_1b = solve!(c67_1b)
    @test SciMLBase.successful_retcode(s67_1b)
    @test ForwardDiff.value(s67_1b.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s67_1b.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    c67_1c = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p.a - real(p.b[1])], [1.5], (; a = d4_67, b = CU67[CU67(1.0, 0.0)])
        ),
        NewtonRaphson(),
    )
    reinit!(c67_1c; p = (; a = d4_67, b = [5.0]))
    s67_1c = solve!(c67_1c)
    @test SciMLBase.successful_retcode(s67_1c)
    @test ForwardDiff.value(s67_1c.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s67_1c.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    c67_1d = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - p.a - (isempty(p.b) ? 0.0 : real(p.b[1]))],
            [1.5],
            (; a = d4_67, b = CU67[]),
        ),
        NewtonRaphson(),
    )
    reinit!(c67_1d; p = (; a = d4_67, b = [5.0]))
    s67_1d = solve!(c67_1d)
    @test SciMLBase.successful_retcode(s67_1d)
    @test ForwardDiff.value(s67_1d.u[1]) ≈ 3.0 atol = 1.0e-10

    # P1-2: _lift_compatible checks Dual, Complex{<:Dual}, and SciMLStructures compatibility
    D0_67 = ForwardDiff.Dual{:r67_f2a, Float64, 0}
    D1_67 = ForwardDiff.Dual{:r67_f2a, Float64, 1}
    p0_2a = Dict{Symbol, Any}(:a => D0_67(1.0), :b => D1_67(3.0, ForwardDiff.Partials((1.0,))))
    c67_2a = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[:a] - p[:b]], [1.5], p0_2a), NewtonRaphson()
    )
    reinit!(c67_2a; p = Dict{Symbol, Any}(:a => D1_67(7.0, ForwardDiff.Partials((1.0,))), :b => D0_67(2.0)))
    s67_2a = solve!(c67_2a)
    @test SciMLBase.successful_retcode(s67_2a)
    @test ForwardDiff.value(s67_2a.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s67_2a.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    Ti67 = typeof(ForwardDiff.Tag(sin, Float64))
    To67 = typeof(ForwardDiff.Tag(cos, ForwardDiff.Dual{Ti67, Float64, 1}))
    Di67 = ForwardDiff.Dual{Ti67, Float64, 1}
    Do_s67 = ForwardDiff.Dual{To67, Float64, 1}
    Do_n67 = ForwardDiff.Dual{To67, Di67, 1}
    p0_2b = Dict{Symbol, Any}(
        :a => Do_s67(1.0, ForwardDiff.Partials((1.0,))),
        :b => Do_n67(
            Di67(3.0, ForwardDiff.Partials((1.0,))),
            ForwardDiff.Partials((Di67(0.0, ForwardDiff.Partials((0.0,))),)),
        ),
    )
    c67_2b = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[:a] - p[:b]], [1.5], p0_2b), NewtonRaphson()
    )
    reinit!(
        c67_2b;
        p = Dict{Symbol, Any}(
            :a => Do_n67(
                Di67(7.0, ForwardDiff.Partials((1.0,))),
                ForwardDiff.Partials((Di67(0.0, ForwardDiff.Partials((0.0,))),)),
            ),
            :b => Do_s67(2.0, ForwardDiff.Partials((1.0,))),
        ),
    )
    s67_2b = solve!(c67_2b)
    @test SciMLBase.successful_retcode(s67_2b)
    @test ForwardDiff.value(ForwardDiff.value(s67_2b.u[1])) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.value(s67_2b.u[1]), 1) ≈ 1 / 6 atol = 1.0e-10

    D1c_67 = ForwardDiff.Dual{:r67_f2c, Float64, 1}
    p0_2c = Dict{Symbol, Any}(
        :a => _ReproSciMLDualR67(D1c_67(3.0, ForwardDiff.Partials((1.0,)))),
        :b => _ReproSciMLPrimalR67(1.0),
    )
    c67_2c = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[:a].x - p[:b].x], [1.5], p0_2c), NewtonRaphson()
    )
    reinit!(
        c67_2c;
        p = Dict{Symbol, Any}(
            :a => _ReproSciMLPrimalR67(2.0),
            :b => _ReproSciMLDualR67(D1c_67(7.0, ForwardDiff.Partials((1.0,)))),
        ),
    )
    s67_2c = solve!(c67_2c)
    @test SciMLBase.successful_retcode(s67_2c)
    @test ForwardDiff.value(s67_2c.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s67_2c.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    Dnc_t67 = ForwardDiff.Dual{Ti67, Union{Float32, Float64}, 1}
    @test FDExt_r67._lift_compatible(
        Dnc_t67(1.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,))),
        Di67(2.0, ForwardDiff.Partials((1.0,))),
    )

    # P1-3: _matvec_skip_zero & _apply_u0_kernel_partials_mat with non-1-based residual vector
    Da67 = ForwardDiff.Dual{:r67_f3_a, Float64, 1}
    Db67 = ForwardDiff.Dual{:r67_f3_b, Float64, 1}
    p0_3 = ForwardDiff.Dual{:r67_f3_o}(4.0, 1.0)
    f67_3(u, p) = p isa ForwardDiff.Dual ? _ZeroBasedVecR66(
            [
                ForwardDiff.Dual{typeof(p).parameters[1], Real, 1}(
                    u[1]^2 - ForwardDiff.value(p),
                    ForwardDiff.Partials{1, Real}((Da67(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.5,))),)),
                ),
                ForwardDiff.Dual{typeof(p).parameters[1], Real, 1}(
                    u[2]^2 - ForwardDiff.value(p),
                    ForwardDiff.Partials{1, Real}((Db67(-ForwardDiff.partials(p, 1), ForwardDiff.Partials((0.25,))),)),
                ),
            ]
        ) : [u[1]^2 - p, u[2]^2 - p]
    s67_3 = solve(NonlinearProblem{false}(f67_3, [1.5, 1.5], p0_3), NewtonRaphson())
    @test SciMLBase.successful_retcode(s67_3)
    @test ForwardDiff.value(s67_3.u[1]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(s67_3.u[2]) ≈ 2.0 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s67_3.u[1], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s67_3.u[1], 1), 1) ≈ -0.125 atol = 1.0e-10
    @test ForwardDiff.value(ForwardDiff.partials(s67_3.u[2], 1)) ≈ 0.25 atol = 1.0e-10
    @test ForwardDiff.partials(ForwardDiff.partials(s67_3.u[2], 1), 1) ≈ -0.0625 atol = 1.0e-10

    zv_u0 = _ZeroBasedVecR66(Real[Da67(1.0, ForwardDiff.Partials((0.5,))), Db67(2.0, ForwardDiff.Partials((0.25,)))])
    kp67 = FDExt_r67._apply_u0_kernel_partials_mat(
        [0.0 0.0; 0.0 0.0], zeros(2, 1), p0_3, [1.0, 1.0], (zv_u0,)
    )
    @test size(kp67) == (2, 1)
    @test kp67[1, 1] == -Da67(1.0, ForwardDiff.Partials((0.5,)))
    @test kp67[2, 1] == -Db67(2.0, ForwardDiff.Partials((0.25,)))

    # P1-4: _materialize_zero / _materialize_one on Union of non-concrete Duals
    T3_67 = typeof(ForwardDiff.Tag(tan, ForwardDiff.Dual{To67, Float64, 1}))
    D1u_67 = ForwardDiff.Dual{Ti67, Union{Float32, Float64}, 1}
    D2u_67 = ForwardDiff.Dual{To67, Union{Float32, Float64}, 1}
    U67 = Union{D1u_67, D2u_67}
    Du67 = ForwardDiff.Dual{T3_67, U67, 1}
    d1u_67 = D1u_67(4.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0,)))
    d2u_67 = D2u_67(9.0f0, ForwardDiff.Partials{1, Union{Float32, Float64}}((1.0f0,)))
    du1_67 = Du67(d1u_67, ForwardDiff.Partials{1, U67}((D1u_67(1.0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0,))),)))
    du2_67 = Du67(d2u_67, ForwardDiff.Partials{1, U67}((D2u_67(1.0f0, ForwardDiff.Partials{1, Union{Float32, Float64}}((0.0f0,))),)))
    mat67 = FDExt_r67._safe_materialize_array(Diagonal(Du67[du1_67, du2_67]))
    @test size(mat67) == (2, 2)
    @test mat67[1, 1] == du1_67 && mat67[2, 2] == du2_67
    @test mat67[1, 2] isa Du67 && iszero(ForwardDiff.value(ForwardDiff.value(mat67[1, 2])))
    @test mat67[2, 1] isa Du67 && iszero(ForwardDiff.value(ForwardDiff.value(mat67[2, 1])))
    ok_mo67, mo67 = FDExt_r67._materialize_one(Du67)
    @test ok_mo67 && mo67 isa Du67
    @test ForwardDiff.value(ForwardDiff.value(mo67)) == 1

    # Cyclic SciMLStructures with mixed Discrete buffer Any[1.0, s.self]
    cyc_t67 = _R67CycMixed(D1c_67(4.0, ForwardDiff.Partials((1.0,))), 1.0, nothing)
    cyc_t67.self = cyc_t67
    cyc_pr67 = _R67CycMixed(9.0, 2.0, nothing)
    cyc_pr67.self = cyc_pr67
    cyc_bad67 = _R67CycMixed(9.0, D1c_67(2.0, ForwardDiff.Partials((1.0,))), nothing)
    cyc_bad67.self = cyc_bad67
    @test FDExt_r67._lift_compatible(cyc_t67, cyc_pr67)
    @test !FDExt_r67._lift_compatible(cyc_t67, cyc_bad67)
end

struct _MinSciMLR68{T}
    v::T
end
SciMLStructures.isscimlstructure(::_MinSciMLR68) = true
SciMLStructures.canonicalize(::SciMLStructures.Tunable, s::_MinSciMLR68) = (
    s.v, x -> _MinSciMLR68(x), false,
)
SciMLStructures.replace(::SciMLStructures.Tunable, s::_MinSciMLR68, x) = _MinSciMLR68(x)

struct _ZeroBasedMatR68{T, M <: AbstractMatrix{T}} <: AbstractMatrix{T}
    data::M
end
Base.size(A::_ZeroBasedMatR68) = size(A.data)
Base.axes(A::_ZeroBasedMatR68) = (0:(size(A.data, 1) - 1), 0:(size(A.data, 2) - 1))
Base.IndexStyle(::Type{<:_ZeroBasedMatR68}) = IndexCartesian()
Base.getindex(A::_ZeroBasedMatR68, i::Int, j::Int) = A.data[i + 1, j + 1]
Base.setindex!(A::_ZeroBasedMatR68, v, i::Int, j::Int) = (A.data[i + 1, j + 1] = v)

@testset "R68 regressions" begin
    FDExt_r68 = Base.get_extension(NonlinearSolveBase, :NonlinearSolveBaseForwardDiffExt)
    T68 = typeof(ForwardDiff.Tag(sin, Float64))
    D1_68 = ForwardDiff.Dual{T68, Float64, 1}
    d68(x, p = 1.0) = D1_68(x, ForwardDiff.Partials((p,)))

    # P0-1: _materialize_zero / _materialize_one on UnionAll numeric types
    for EU in (Complex, ForwardDiff.Dual{T68, Float64}, ForwardDiff.Dual{T68, BigFloat}, ForwardDiff.Dual{T68})
        ok_z, zv = FDExt_r68._materialize_zero(EU)
        ok_o, ov = FDExt_r68._materialize_one(EU)
        @test ok_z && zv isa EU
        @test ok_o && ov isa EU
    end

    M0_68 = ForwardDiff.Dual{T68, Float64}[
        d68(4.0) D1_68(0.0, ForwardDiff.Partials((0.0,)));
        D1_68(0.0, ForwardDiff.Partials((0.0,))) d68(4.0)
    ]
    c68_p0a = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1] - p[1, 2], u[2]^2 - p[2, 2]], [1.5, 1.5], M0_68),
        NewtonRaphson(),
    )
    reinit!(c68_p0a; p = Diagonal(ForwardDiff.Dual{T68, Float64}[d68(9.0), d68(9.0)]))
    @test isassigned(c68_p0a.p, 1, 2)
    @test c68_p0a.values_p[1, 2] === 0.0
    s68_p0a = solve!(c68_p0a)
    @test SciMLBase.successful_retcode(s68_p0a)
    @test ForwardDiff.value(s68_p0a.u[1]) ≈ 3.0 atol = 1.0e-10
    @test ForwardDiff.partials(s68_p0a.u[1], 1) ≈ 1 / 6 atol = 1.0e-10

    Dbf68 = ForwardDiff.Dual{T68, BigFloat, 1}
    dbf68(x) = Dbf68(BigFloat(x), ForwardDiff.Partials((BigFloat(1),)))
    Mbf_68 = ForwardDiff.Dual{T68, BigFloat}[
        dbf68(4) Dbf68(BigFloat(0), ForwardDiff.Partials((BigFloat(0),)));
        Dbf68(BigFloat(0), ForwardDiff.Partials((BigFloat(0),))) dbf68(4)
    ]
    c68_p0bf = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1, 1] - p[1, 2], u[2]^2 - p[2, 2]], BigFloat[1.5, 1.5], Mbf_68),
        NewtonRaphson(),
    )
    reinit!(c68_p0bf; p = Diagonal(ForwardDiff.Dual{T68, BigFloat}[dbf68(9), dbf68(9)]))
    @test isassigned(c68_p0bf.p, 1, 2)
    @test iszero(c68_p0bf.values_p[1, 2])
    s68_p0bf = solve!(c68_p0bf)
    @test SciMLBase.successful_retcode(s68_p0bf)
    @test ForwardDiff.value(s68_p0bf.u[1]) ≈ BigFloat(3) atol = 1.0e-10

    M1_68 = Complex[
        Complex(d68(4.0), d68(0.0, 0.0)) 0.0 + 0.0im;
        0.0 + 0.0im Complex(d68(4.0), d68(0.0, 0.0))
    ]
    c68_p0b = init(
        NonlinearProblem{false}(
            (u, p) -> [u[1]^2 - real(p[1, 1]) - real(p[1, 2]), u[2]^2 - real(p[2, 2])],
            [1.5, 1.5],
            M1_68,
        ),
        NewtonRaphson(),
    )
    reinit!(c68_p0b; p = Diagonal(Complex[9.0 + 0.0im, 9.0 + 0.0im]))
    @test isassigned(c68_p0b.p, 1, 2)
    @test iszero(c68_p0b.values_p[1, 2])
    s68_p0b = solve!(c68_p0b)
    @test SciMLBase.successful_retcode(s68_p0b)
    @test ForwardDiff.value(s68_p0b.u[1]) ≈ 3.0 atol = 1.0e-10

    # P1-1: sibling scans must not promote Real to Complex
    D0_68 = ForwardDiff.Dual{T68, Float64, 0}
    p0_11a = Dict{Symbol, Any}(:a => D0_68(1.0), :b => Complex(d68(3.0, 1.0), d68(0.0, 0.0)))
    c68_11a = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[:a] - real(p[:b])], [1.5], p0_11a),
        NewtonRaphson(),
    )
    reinit!(c68_11a; p = Dict{Symbol, Any}(:a => d68(7.0, 1.0), :b => Complex(d68(2.0, 0.0), d68(0.0, 0.0))))
    @test c68_11a.p[:a] isa Real
    @test c68_11a.values_p[:a] isa Real
    s68_11a = solve!(c68_11a)
    @test SciMLBase.successful_retcode(s68_11a)
    @test ForwardDiff.value(s68_11a.u[1]) ≈ 3.0 atol = 1.0e-10

    p0_11v = Any[D0_68(1.0), Complex(d68(3.0, 1.0), d68(0.0, 0.0))]
    c68_11v = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[1] - real(p[2])], [1.5], p0_11v),
        NewtonRaphson(),
    )
    reinit!(c68_11v; p = Any[d68(7.0, 1.0), D0_68(2.0)])
    @test c68_11v.p[1] isa Real
    s68_11v = solve!(c68_11v)
    @test SciMLBase.successful_retcode(s68_11v)
    @test ForwardDiff.value(s68_11v.u[1]) ≈ 3.0 atol = 1.0e-10

    c68_11iip = init(
        NonlinearProblem{true}((du, u, p) -> (du[1] = u[1]^2 - p[:a] - real(p[:b])), [1.5], p0_11a),
        NewtonRaphson(),
    )
    reinit!(c68_11iip; p = Dict{Symbol, Any}(:a => d68(7.0, 1.0), :b => Complex(d68(2.0, 0.0), d68(0.0, 0.0))))
    @test c68_11iip.p[:a] isa Real
    @test SciMLBase.successful_retcode(solve!(c68_11iip))

    c68_11br = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p[:a] - real(p[:b])], [1.5], p0_11a),
        Broyden(),
    )
    reinit!(c68_11br; p = Dict{Symbol, Any}(:a => d68(7.0, 1.0), :b => Complex(d68(2.0, 0.0), d68(0.0, 0.0))))
    @test c68_11br.p[:a] isa Real
    @test SciMLBase.successful_retcode(solve!(c68_11br))

    p0_11f = Dict{Symbol, Any}(:a => 1.0, :b => Complex(d68(3.0, 1.0), d68(0.0, 0.0)))
    c68_11f = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - (p[:a] > 0 ? p[:a] : 0.0) - real(p[:b])], [1.5], p0_11f),
        NewtonRaphson(),
    )
    reinit!(c68_11f; p = Dict{Symbol, Any}(:a => 5.0f0, :b => Complex(d68(4.0, 1.0), d68(0.0, 0.0))))
    @test c68_11f.p[:a] isa Real
    @test SciMLBase.successful_retcode(solve!(c68_11f))

    c68_11k = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - get(p, :r, 0.0) - real(p[:z])], [1.5], Dict{Symbol, Any}(:z => Complex(d68(4.0, 1.0), d68(0.0, 0.0)))),
        NewtonRaphson(),
    )
    reinit!(c68_11k; p = Dict{Symbol, Any}(:z => Complex(d68(3.0, 1.0), d68(0.0, 0.0)), :r => 6.0))
    @test c68_11k.p[:r] isa Real && !(c68_11k.p[:r] isa Complex)
    @test SciMLBase.successful_retcode(solve!(c68_11k))

    U_11 = Union{Float64, Complex{D1_68}}
    @test FDExt_r68._find_union_dual_target(U_11, 5.0f0) === Float64
    c68_11arr = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - get(p, :r, [0.0])[1] - real(p[:b][1])], [1.5], Dict{Symbol, Any}(:a => [1.0], :b => [Complex(d68(4.0, 1.0), d68(0.0, 0.0))])),
        NewtonRaphson(),
    )
    reinit!(c68_11arr; p = Dict{Symbol, Any}(:a => [1.0], :b => [Complex(d68(3.0, 1.0), d68(0.0, 0.0))], :r => [6.0]))
    @test !(eltype(c68_11arr.p[:r]) <: Complex)
    @test SciMLBase.successful_retcode(solve!(c68_11arr))

    # P1-2: SciMLStructures nested inside Tuple, NamedTuple, Array, Dict
    d1_68 = d68(4.0, 1.0)
    for (p0, p1, f) in (
            (Dict(:a => (_MinSciMLR68([d1_68]),)), Dict(:a => (_MinSciMLR68([9.0]),)), (u, p) -> [u[1]^2 - p[:a][1].v[1]]),
            (Dict(:a => (; s = _MinSciMLR68([d1_68]))), Dict(:a => (; s = _MinSciMLR68([9.0]))), (u, p) -> [u[1]^2 - p[:a].s.v[1]]),
            (Dict(:a => [_MinSciMLR68([d1_68])]), Dict(:a => [_MinSciMLR68([9.0])]), (u, p) -> [u[1]^2 - p[:a][1].v[1]]),
            (Dict(:a => Dict(:s => _MinSciMLR68([d1_68]))), Dict(:a => Dict(:s => _MinSciMLR68([9.0]))), (u, p) -> [u[1]^2 - p[:a][:s].v[1]]),
        )
        c_s68 = init(NonlinearProblem{false}(f, [1.5], p0), NewtonRaphson())
        reinit!(c_s68; p = p1)
        s_s68 = solve!(c_s68)
        @test SciMLBase.successful_retcode(s_s68)
        @test ForwardDiff.value(s_s68.u[1]) ≈ 3.0 atol = 1.0e-10
    end
    Ti68 = typeof(ForwardDiff.Tag(sin, Float64))
    To68 = typeof(ForwardDiff.Tag(cos, ForwardDiff.Dual{Ti68, Float64, 1}))
    Di68 = ForwardDiff.Dual{Ti68, Float64, 1}
    Don68 = ForwardDiff.Dual{To68, Di68, 1}
    do_n68 = Don68(Di68(4.0, ForwardDiff.Partials((1.0,))), ForwardDiff.Partials((Di68(0.0, ForwardDiff.Partials((0.0,))),)))
    @test FDExt_r68._lift_compatible(
        Dict{Symbol, Any}(:a => (_MinSciMLR68([do_n68]),)),
        Dict{Symbol, Any}(:a => (_MinSciMLR68([Di68(9.0, ForwardDiff.Partials((1.0,)))]),)),
    )

    # P1-3: non-concrete Dual / Complex{Union{...}} on Int/Float16/Complex{Int} and empty targets
    Dnc68 = ForwardDiff.Dual{T68, Union{Float32, Float64}, 1}
    CU68 = Complex{Union{Float32, Float64}}
    dnc68(x, p) = Dnc68(x, ForwardDiff.Partials{1, Union{Float32, Float64}}((p,)))
    c68_13a = init(NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a], [1.5], (; a = dnc68(4.0, 1.0))), NewtonRaphson())
    reinit!(c68_13a; p = (; a = 9))
    @test ForwardDiff.value(c68_13a.p.a) == 9.0
    reinit!(c68_13a; p = (; a = Float16(16.0)))
    @test ForwardDiff.value(c68_13a.p.a) == 16.0
    reinit!(c68_13a; p = (; a = ForwardDiff.Dual{T68}(25, 1)))
    @test ForwardDiff.value(c68_13a.p.a) == 25.0
    reinit!(c68_13a; p = (; a = ForwardDiff.Dual{T68, Int, 0}(36)))
    @test ForwardDiff.value(c68_13a.p.a) == 36.0

    c68_13s = init(NonlinearProblem{false}((u, p) -> u^2 - p.a, dnc68(1.5, 0.0), (; a = dnc68(4.0, 1.0))), SimpleNewtonRaphson())
    reinit!(c68_13s, 2; p = (; a = 9))
    @test ForwardDiff.value(solve!(c68_13s).u) ≈ 3.0 atol = 1.0e-10

    c68_13c = init(
        NonlinearProblem{false}((u, p) -> [u[1]^2 - p.a - real(p.b)], [1.5], (; a = d68(4.0, 1.0), b = CU68(1.0, 0.0))),
        NewtonRaphson(),
    )
    reinit!(c68_13c; p = (; a = d68(4.0, 1.0), b = 5))
    @test real(c68_13c.p.b) == 5.0
    reinit!(c68_13c; p = (; a = d68(4.0, 1.0), b = Complex{Int}(5, 2)))
    @test real(c68_13c.p.b) == 5.0 && imag(c68_13c.p.b) == 2.0
    @test FDExt_r68._convert_dual_leaf(Complex{Dnc68}, Complex{Int}(5, 2)) isa Complex{Dnc68}

    r_dnc68 = FDExt_r68._coerce_prob_u0(Dnc68[], [d68(1.0, 2.0)])
    @test ForwardDiff.partials(r_dnc68[1], 1) == 2.0
    r_cdnc68 = FDExt_r68._coerce_prob_u0(Complex{Dnc68}[], [d68(1.0, 2.0)])
    @test ForwardDiff.partials(real(r_cdnc68[1]), 1) == 2.0
    r_udnc68 = FDExt_r68._coerce_prob_u0(Union{Dnc68, Float64}[], [d68(1.0, 2.0)])
    @test ForwardDiff.partials(r_udnc68[1], 1) == 2.0
    r_ua68 = FDExt_r68._coerce_prob_u0(ForwardDiff.Dual{T68, Float64}[], [d68(1.0, 2.0)])
    @test ForwardDiff.partials(r_ua68[1], 1) == 2.0

    # P1-4: _apply_u0_kernel_partials_mat exact-zero DualMismatchError & non-1-based z / J
    Da68 = ForwardDiff.Dual{:r68_p4_a, Float64, 1}
    Db68 = ForwardDiff.Dual{:r68_p4_b, Float64, 1}
    do68 = ForwardDiff.Dual{:r68_p4_o}(4.0, 1.0)
    cj68 = Real[Da68(1.0, ForwardDiff.Partials((0.5,))), Db68(2.0, ForwardDiff.Partials((0.25,)))]
    z68 = Matrix{Number}(undef, 2, 1)
    z68[1, 1] = Da68(0.0, ForwardDiff.Partials((0.0,)))
    z68[2, 1] = Da68(0.0, ForwardDiff.Partials((0.0,)))
    out68_a = FDExt_r68._apply_u0_kernel_partials_mat([0.0 0.0; 0.0 0.0], z68, do68, [1.0, 1.0], (cj68,))
    @test out68_a[1, 1] == -Da68(1.0, ForwardDiff.Partials((0.5,)))
    @test out68_a[2, 1] == -Db68(2.0, ForwardDiff.Partials((0.25,)))
    @test !FDExt_r68._is_exact_zero(Da68(0.0, ForwardDiff.Partials((1.0,))))
    @test FDExt_r68._is_exact_zero(Da68(0.0, ForwardDiff.Partials((0.0,))))

    z_off68 = _ZeroBasedMatR68(zeros(2, 1))
    cj_off68 = _ZeroBasedVecR66(cj68)
    out68_b = FDExt_r68._apply_u0_kernel_partials_mat([0.0 0.0; 0.0 0.0], z_off68, do68, [1.0, 1.0], (cj_off68,))
    @test out68_b[1, 1] == -Da68(1.0, ForwardDiff.Partials((0.5,)))
    @test out68_b[2, 1] == -Db68(2.0, ForwardDiff.Partials((0.25,)))

    J_off68 = _ZeroBasedMatR68([0.0 0.0; 0.0 0.0])
    out68_c = FDExt_r68._apply_u0_kernel_partials_mat(J_off68, z_off68, do68, [1.0, 1.0], ([1.0, 2.0],))
    @test out68_c[1, 1] == -1.0 && out68_c[2, 1] == -2.0
end
