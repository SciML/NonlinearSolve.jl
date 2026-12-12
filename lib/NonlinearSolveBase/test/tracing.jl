using LinearAlgebra, NonlinearSolveBase, SciMLBase, SciMLOperators, Test

@testset "Utils.condition_number on numbers" begin
    @test NonlinearSolveBase.Utils.condition_number(2.0) == 1.0
    @test NonlinearSolveBase.Utils.condition_number(-3.5) == 1.0
    @test NonlinearSolveBase.Utils.condition_number(0.0) == Inf
end

@testset "update_trace! handles Number, Operator, and Pinv Jacobians" begin
    fop = FunctionOperator(
        (w, v, u, p, t) -> (w .= 2.0 .* v; nothing),
        zeros(2), zeros(2); islinear = true
    )
    prob_vec = NonlinearProblem((u, p) -> 2.0 .* u .- 1.0, [1.0, 1.0])
    prob_num = NonlinearProblem((u, p) -> u^2 - 2.0, 1.0)

    for tl in (
            NonlinearSolveBase.TraceWithJacobianConditionNumber(),
            NonlinearSolveBase.TraceAll(),
        )
        tr_op = NonlinearSolveBase.init_nonlinearsolve_trace(
            prob_vec, nothing, [1.0, 1.0], [1.0, 1.0], fop, [0.0, 0.0];
            store_trace = Val(true), trace_level = tl
        )
        @test length(tr_op.history) == 1
        @test tr_op.history[1].condJ == -1
        NonlinearSolveBase.update_trace!(tr_op, 1, [0.5, 0.5], [0.0, 0.0], fop, [-0.5, -0.5])
        @test length(tr_op.history) == 2
        @test tr_op.history[2].condJ == -1

        tr_num = NonlinearSolveBase.init_nonlinearsolve_trace(
            prob_num, nothing, 1.0, -1.0, 2.0, 0.0;
            store_trace = Val(true), trace_level = tl
        )
        @test tr_num.history[1].condJ == 1.0
        NonlinearSolveBase.update_trace!(tr_num, 1, 1.5, 0.25, 2.0, 0.5)
        @test tr_num.history[2].condJ == 1.0

        Jinv_mat = inv([2.0 0.0; 0.0 4.0])
        tr_pinv = NonlinearSolveBase.init_nonlinearsolve_trace(
            prob_vec, nothing, [1.0, 1.0], [1.0, 1.0], Jinv_mat, [0.0, 0.0];
            store_trace = Val(true), trace_level = tl, uses_jac_inverse = Val(true)
        )
        @test tr_pinv.history[1].condJ ≈ 2.0
        NonlinearSolveBase.update_trace!(
            tr_pinv, 1, [0.5, 0.5], [0.0, 0.0], NonlinearSolveBase.Utils.Pinv(Jinv_mat), [-0.5, -0.5]
        )
        @test tr_pinv.history[2].condJ ≈ 2.0

        tr_pinv_num = NonlinearSolveBase.init_nonlinearsolve_trace(
            prob_num, nothing, 1.0, -1.0, 0.5, 0.0;
            store_trace = Val(true), trace_level = tl, uses_jac_inverse = Val(true)
        )
        @test tr_pinv_num.history[1].condJ == 1.0
        if tl.trace_mode isa Val{:all}
            @test tr_pinv_num.history[1].J ≈ 2.0
        end
        NonlinearSolveBase.update_trace!(
            tr_pinv_num, 1, 1.5, 0.25, NonlinearSolveBase.Utils.Pinv(0.5), 0.5
        )
        @test tr_pinv_num.history[2].condJ == 1.0
        if tl.trace_mode isa Val{:all}
            @test tr_pinv_num.history[2].J ≈ 2.0
        end
    end

    # When tracing is inactive, init_nonlinearsolve_trace does not invert an operator J
    tr_inactive = NonlinearSolveBase.init_nonlinearsolve_trace(
        prob_vec, nothing, [1.0, 1.0], [1.0, 1.0], fop, [0.0, 0.0];
        store_trace = Val(false), show_trace = Val(false),
        trace_level = NonlinearSolveBase.TraceAll(), uses_jac_inverse = Val(true)
    )
    @test tr_inactive.history === nothing
end

@testset "update_trace!(cache) falls back to cache.jac_cache.J" begin
    struct FakeJacCache{T}
        J::T
    end
    struct FakeSolverCache{U, FU, DU, JC, TR}
        u::U
        fu::FU
        du::DU
        jac_cache::JC
        trace::TR
        nsteps::Int
    end
    SciMLBase.get_du(c::FakeSolverCache) = c.du
    NonlinearSolveBase.get_u(c::FakeSolverCache) = c.u
    NonlinearSolveBase.get_fu(c::FakeSolverCache) = c.fu

    prob = NonlinearProblem((u, p) -> [u[1]^2 - 4, u[2] - 1], [1.0, 1.0])
    J = [2.0 0.0; 0.0 6.0]
    tr = NonlinearSolveBase.init_nonlinearsolve_trace(
        prob, nothing, [1.0, 1.0], [-3.0, 0.0], J, [0.0, 0.0];
        store_trace = Val(true), trace_level = NonlinearSolveBase.TraceAll()
    )
    cache = FakeSolverCache([1.5, 1.0], [-1.75, 0.0], [0.5, 0.0], FakeJacCache(J), tr, 0)
    NonlinearSolveBase.update_trace!(cache, true)
    @test length(tr.history) == 2
    @test tr.history[2].condJ ≈ 3.0
    @test tr.history[2].J == J
end
