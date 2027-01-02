using NonlinearSolveBase, LinearSolve, LinearAlgebra, StaticArrays, SciMLBase, SciMLOperators
using ForwardDiff: ForwardDiff

# `construct_linear_solver` routes to the native `\` fallback only for scalars, Diagonal,
# an explicit `linsolve = \`, and static arrays (possibly wrapped). A `Symmetric`-wrapped
# dense matrix with the default `linsolve = nothing` must go through LinearSolve so the
# factorization is cached and `reuse_A_if_factorization` works.

stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
b = rand(4)
u = rand(4)

A_dense_sym = Symmetric(rand(4, 4) + 5I)
lc = NonlinearSolveBase.construct_linear_solver(
    nothing, nothing, A_dense_sym, b, u, nothing; stats
)
@test lc isa NonlinearSolveBase.LinearSolveJLCache
res = lc(; A = A_dense_sym, b, linu = u)
@test res.u ≈ A_dense_sym \ b

# Static arrays (bare and wrapped) keep the native fallback
A_smat = SA[5.0 1.0; 1.0 5.0]
bs = SA[1.0, 2.0]
us = SA[0.0, 0.0]
lc_smat = NonlinearSolveBase.construct_linear_solver(
    nothing, nothing, A_smat, bs, us, nothing; stats
)
@test lc_smat isa NonlinearSolveBase.NativeJLLinearSolveCache

lc_smat_sym = NonlinearSolveBase.construct_linear_solver(
    nothing, nothing, Symmetric(A_smat), bs, us, nothing; stats
)
@test lc_smat_sym isa NonlinearSolveBase.NativeJLLinearSolveCache

@testset "Native static tall least squares" begin
    function tall_cache(A, b, linsolve = nothing)
        u = zero(SVector{size(A, 2), eltype(b)})
        return NonlinearSolveBase.construct_linear_solver(
            nothing, linsolve, A, b, u, nothing; stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
    end
    # Avoid boxed captures in the allocation measurement.
    function check_tall(A, b, make_cache)
        cache = make_cache(A, b)
        res = @inferred cache()
        @test res.u isa SVector{size(A, 2), eltype(A)}
        @test res.u ≈ Matrix(A) \ Vector(b)
        @test (@allocated cache()) == 0
    end

    A = SA[2.0 1.0; 0.0 2.0; 1.0 0.0]
    b = SA[1.0, 2.0, 3.0]
    check_tall(A, b, tall_cache)
    check_tall(Float32.(A), Float32.(b), tall_cache)
    bad_cache = tall_cache(A, b)
    for bad_A in (
            SA[1.0 1.0; 2.0 2.0; 3.0 3.0],
            SA[1.0 1.0; 0.0 1.0e-10; 0.0 0.0],
            SA[1.0 1.0e5; 0.0 1.0; 0.0 0.0],
        )
        @test NonlinearSolveBase.try_static_qr(bad_A, b) === nothing
        @test bad_cache(; A = bad_A).u == bad_A \ b
    end
    @test NonlinearSolveBase.try_static_qr(A, SA[1.0, Inf, 3.0]) === nothing
    @test NonlinearSolveBase.try_static_qr(A .* Inf, b) === nothing
    @test NonlinearSolveBase.use_static_qr(SMatrix{3, 0, Float64}(), b) isa Val{false}

    backslash = tall_cache(A, b, (\))
    @test backslash.static_qr isa Val{false}
    @test backslash().u == A \ b
    qr = QRFactorization()
    explicit = tall_cache(A, b, qr)
    @test explicit isa NonlinearSolveBase.LinearSolveJLCache
    @test explicit.linsolve === qr

    dual_A, dual_b = ForwardDiff.Dual.(A, 0.0), ForwardDiff.Dual.(b, 1.0)
    dual_cache = tall_cache(dual_A, dual_b)
    @test dual_cache.static_qr isa Val{false}
    @test dual_cache().u == dual_A \ dual_b
    @test NonlinearSolveBase.use_static_qr(complex.(A), complex.(b)) isa Val{false}
end

# Plain dense matrices go to LinearSolve (unchanged behavior)
lc_dense = NonlinearSolveBase.construct_linear_solver(
    nothing, nothing, rand(4, 4) + 5I, b, u, nothing; stats
)
@test lc_dense isa NonlinearSolveBase.LinearSolveJLCache

# `update_A!` must dispatch on the *resolved* algorithm (`lincache.alg`), not the
# user-passed `linsolve` object (which has no `alg` field). With the old dispatch every
# call re-set `A` — factorization algorithms refactorized on every solve even when the
# caller requested reuse via `reuse_A_if_factorization`, and `nfactors` never moved.
stats_reuse = SciMLBase.NLStats(0, 0, 0, 0, 0)
A_fact = rand(4, 4) + 5I
lc_fact = NonlinearSolveBase.construct_linear_solver(
    nothing, LUFactorization(), copy(A_fact), copy(b), copy(u), nothing;
    stats = stats_reuse
)
@test lc_fact isa NonlinearSolveBase.LinearSolveJLCache
res = lc_fact(; A = A_fact, b, linu = u, reuse_A_if_factorization = false)
@test res.u ≈ A_fact \ b
@test stats_reuse.nfactors == 1
# reuse: the factorization must not be redone and nfactors must not move
res = lc_fact(; A = A_fact, b, linu = u, reuse_A_if_factorization = true)
@test res.u ≈ A_fact \ b
@test stats_reuse.nfactors == 1
# fresh A with reuse off refactorizes exactly once more
res = lc_fact(; A = 2 .* A_fact, b, linu = u, reuse_A_if_factorization = false)
@test res.u ≈ (2 .* A_fact) \ b
@test stats_reuse.nfactors == 2

# The linear solver's retcode is carried by LinearSolveResult and DescentResult
A_sing = [1.0 1.0; 1.0 1.0]
lc_sing = NonlinearSolveBase.construct_linear_solver(
    nothing, LUFactorization(), copy(A_sing), copy(b[1:2]), copy(u[1:2]), nothing;
    stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
)
res_sing = lc_sing(; A = A_sing, b = b[1:2], linu = u[1:2], reuse_A_if_factorization = false)
@test !res_sing.success
@test res_sing.retcode === solve(LinearProblem(A_sing, b[1:2]), LUFactorization()).retcode
@test res.retcode === ReturnCode.Success

dr_pos = NonlinearSolveBase.DescentResult(zeros(2), missing, false, false, (;))
@test dr_pos.linsolve_retcode === ReturnCode.Failure
dr_kw = NonlinearSolveBase.DescentResult(;
    δu = zeros(2), success = false, linsolve_success = false,
    linsolve_retcode = ReturnCode.Infeasible
)
@test dr_kw.linsolve_retcode === ReturnCode.Infeasible

struct PresetLinearRetcode <: LinearSolve.SciMLLinearSolveAlgorithm
    retcode::ReturnCode.T
end
LinearSolve.needs_concrete_A(::PresetLinearRetcode) = true
function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::PresetLinearRetcode; kwargs...)
    return SciMLBase.build_linear_solution(alg, cache.u, nothing, nothing; alg.retcode)
end

@testset "Route linear solver return codes" begin
    A = ones(2, 2)
    b = [1.0, 2.0]
    cases = ((ReturnCode.Success, true), (ReturnCode.Failure, false))
    @static if isdefined(ReturnCode, :Singular)
        cases = (cases..., (ReturnCode.Singular, false))
    end

    for (code, expected_success) in cases
        cache = NonlinearSolveBase.construct_linear_solver(
            nothing, PresetLinearRetcode(code), copy(A), copy(b), zeros(2), nothing;
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        result = cache(; A, b)
        @test result.success === expected_success
        @test result.retcode === code
    end
end

struct ConstantDescentDamping <: NonlinearSolveBase.AbstractDampingFunction end
struct ConstantDescentDampingCache <: NonlinearSolveBase.AbstractDampingFunctionCache
    damping::Float64
end
NonlinearSolveBase.requires_normal_form_jacobian(::ConstantDescentDamping) = false
NonlinearSolveBase.requires_normal_form_rhs(::ConstantDescentDamping) = false
function NonlinearSolveBase.InternalAPI.init(
        ::NonlinearProblem, ::ConstantDescentDamping, damping, J, fu, u, ::Val;
        kwargs...
    )
    return ConstantDescentDampingCache(damping)
end
(cache::ConstantDescentDampingCache)(::Nothing) = cache.damping
function NonlinearSolveBase.InternalAPI.solve!(cache::ConstantDescentDampingCache, J, fu, ::Val)
    return cache.damping
end

@testset "Descent results preserve unsuccessful linear return codes" begin
    prob = NonlinearProblem((u, p) -> u, [1.0, 2.0])
    J = [2.0 0.0; 0.0 3.0]
    solver_failures = (ReturnCode.Failure, ReturnCode.Infeasible, ReturnCode.APosterioriSafetyFailure)
    @static if isdefined(ReturnCode, :Singular)
        solver_failures = (solver_failures..., ReturnCode.Singular)
    end

    for code in solver_failures
        linsolve = PresetLinearRetcode(code)
        for (alg, pre_inverted) in (
                (NonlinearSolveBase.NewtonDescent(; linsolve), Val(false)),
                (NonlinearSolveBase.SteepestDescent(; linsolve), Val(true)),
                (
                    NonlinearSolveBase.DampedNewtonDescent(;
                        linsolve, initial_damping = 1.0, damping_fn = ConstantDescentDamping()
                    ), Val(false),
                ),
            )
            jacobian = copy(J)
            u = copy(prob.u0)
            fu = copy(u)
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
            cache = NonlinearSolveBase.InternalAPI.init(
                prob, alg, jacobian, fu, u; stats, pre_inverted, abstol = 1.0e-8, reltol = 1.0e-8
            )
            result = NonlinearSolveBase.InternalAPI.solve!(cache, jacobian, fu, u)
            @test !result.success
            @test !result.linsolve_success
            @test result.linsolve_retcode === code
        end
    end
end

@testset "Default GMRES takes a new operator even when factorization reuse is requested" begin
    A = [4.0 1.0; 1.0 3.0]
    b = [1.0, 2.0]
    for flags in ((;), (; safetyfallback = false), (; residualsafety = true))
        linsolve = LinearSolve.DefaultLinearSolver(
            LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES; flags...
        )
        stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        first_op, second_op = MatrixOperator(copy(A)), MatrixOperator(2A)
        cache = NonlinearSolveBase.construct_linear_solver(
            nothing, linsolve, first_op, b, zeros(2), nothing; stats
        )
        result = cache(; A = first_op, b)
        @test A * result.u ≈ b
        result = cache(; A = second_op, b, reuse_A_if_factorization = true)
        @test 2A * result.u ≈ b
        @test stats.nfactors == 0
    end
end
