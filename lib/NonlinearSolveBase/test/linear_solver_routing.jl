using NonlinearSolveBase, LinearSolve, LinearAlgebra, StaticArrays, SciMLBase, SciMLOperators
import JLArrays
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
    function check_tall(A, b)
        cache = tall_cache(A, b)
        res = @inferred cache()
        @test res.u isa SVector{size(A, 2), eltype(A)}
        @test res.u ≈ Matrix(A) \ Vector(b)
        @test (@allocated cache()) == 0
    end

    A = SA[2.0 1.0; 0.0 2.0; 1.0 0.0]
    b = SA[1.0, 2.0, 3.0]
    check_tall(A, b)
    check_tall(Float32.(A), Float32.(b))
    cache = tall_cache(A, b)
    for bad_A in (
            SA[1.0 1.0; 2.0 2.0; 3.0 3.0],
            SA[1.0 1.0; 0.0 1.0e-10; 0.0 0.0],
            SA[1.0 1.0e5; 0.0 1.0; 0.0 0.0],
        )
        @test NonlinearSolveBase.try_static_qr(bad_A, b) === nothing
        @test cache(; A = bad_A).u == bad_A \ b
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

@testset "NativeJLLinearSolveCache reports singular Diagonal without throwing" begin
    expected_retcode = @static isdefined(ReturnCode, :Singular) ?
        ReturnCode.Singular : ReturnCode.Failure
    for (A, b, u) in (
            (Diagonal([0.0, 4.0]), [1.0, 2.0], zeros(2)),
            (Diagonal([2.0, 0.0]), [1.0, 2.0], zeros(2)),
            (Diagonal(Float32[0.0, 4.0]), Float32[1.0, 2.0], zeros(Float32, 2)),
            (Diagonal(ComplexF64[0.0, 4.0]), [1.0, 2.0], zeros(ComplexF64, 2)),
            (Diagonal(SA[0.0, 4.0]), SA[1.0, 2.0], SA[0.0, 0.0]),
        )
        lc = NonlinearSolveBase.construct_linear_solver(
            nothing, nothing, A, b, u, nothing; stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        @test lc isa NonlinearSolveBase.NativeJLLinearSolveCache
        res_linu = @inferred lc(; A, b, linu = u)
        @test !res_linu.success
        @test res_linu.retcode === expected_retcode
        res_nolinu = @inferred lc(; A, b)
        @test !res_nolinu.success
        @test res_nolinu.retcode === expected_retcode
        @test typeof(res_nolinu.u) == typeof(Diagonal(one.(A.diag)) \ b)
    end
    A_ok = Diagonal([2.0, 4.0])
    b_ok = [1.0, 2.0]
    u_ok = zeros(2)
    lc_ok = NonlinearSolveBase.construct_linear_solver(
        nothing, nothing, A_ok, b_ok, u_ok, nothing; stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
    )
    res_ok = @inferred lc_ok(; A = A_ok, b = b_ok, linu = u_ok)
    @test res_ok.success
    @test res_ok.retcode === ReturnCode.Success
    @test res_ok.u == [0.5, 0.5]
end

function static_diagonal_solve_allocations(cache)
    cache()
    return @allocated cache()
end

@testset "Nonsingular static diagonal solve is allocation-free" begin
    A = Diagonal(SA[2.0, 4.0])
    b = SA[1.0, 2.0]
    cache = NonlinearSolveBase.construct_linear_solver(
        nothing, nothing, A, b, zero(b), nothing; stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
    )
    result = @inferred cache()
    @test result.success
    @test result.u === SA[0.5, 0.5]
    @test static_diagonal_solve_allocations(cache) == 0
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

struct RankRevealingRHS <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(b::RankRevealingRHS) = size(b.data)
Base.getindex(b::RankRevealingRHS, i::Int) = b.data[i]
function LinearAlgebra.ldiv!(u::Vector{Float64}, A::Diagonal, b::RankRevealingRHS)
    u .= (0.0, b[2] / A[2, 2])
    return u
end
Base.:\(A::Diagonal, b::RankRevealingRHS) = [0.0, b[2] / A[2, 2]]

@testset "Native diagonal solves honor custom RHS dispatch" begin
    A = Diagonal([0.0, 2.0])
    b = RankRevealingRHS([0.0, 2.0])
    for linsolve in (nothing, \)
        cache = NonlinearSolveBase.construct_linear_solver(
            nothing, linsolve, A, b, zeros(2), nothing;
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        for u in (zeros(2), nothing)
            result = cache(; A, b, linu = u)
            @test result.success
            @test result.u == [0.0, 1.0]
        end
    end
end

struct RankRevealingElement <: Real
    value::Float64
end
Base.:\(::Diagonal{Float64, SVector{2, Float64}}, ::Vector{RankRevealingElement}) =
    [0.0, 1.0]

@testset "Static diagonal solves honor custom element dispatch" begin
    A = Diagonal(SA[0.0, 2.0])
    b = RankRevealingElement[RankRevealingElement(0.0), RankRevealingElement(2.0)]
    cache = NonlinearSolveBase.construct_linear_solver(
        nothing, nothing, A, b, zeros(2), nothing;
        stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
    )
    result = cache(; A, b)
    @test result.success
    @test result.u == [0.0, 1.0]
end

struct PresetDiagonalRHS{T} <: Real
    solution::T
end
Base.:\(::Diagonal{Float64, SVector{2, Float64}}, b::Vector{<:PresetDiagonalRHS}) =
    first(b).solution
Base.:\(::Diagonal{Float64, SVector{2, Float64}}, b::SVector{2, <:PresetDiagonalRHS}) =
    first(b).solution

@testset "Static diagonal solves preserve custom return values" begin
    A = Diagonal(SA[0.0, 2.0])
    values = RankRevealingElement.((0.0, 1.0))
    for expected in (collect(values), SVector(values), [Inf, 1.0], SA[NaN, 1.0])
        entry = PresetDiagonalRHS(expected)
        @testset "$(typeof(expected)) with $(typeof(b))" for b in ([entry, entry], SA[entry, entry])
            cache = NonlinearSolveBase.construct_linear_solver(
                nothing, nothing, A, b, zeros(2), nothing;
                stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
            )
            result = cache(; A, b)
            @test result.success
            @test result.retcode === ReturnCode.Success
            @test result.u === expected
        end
    end
end

@testset "Native static diagonal solves coexist with custom methods" begin
    expected_retcode = @static isdefined(ReturnCode, :Singular) ?
        ReturnCode.Singular : ReturnCode.Failure
    A = Diagonal(SA[0.0, 4.0])
    for b in (SA[1.0, 2.0], [1.0, 2.0])
        cache = NonlinearSolveBase.construct_linear_solver(
            nothing, nothing, A, b, zero(b), nothing;
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        result = cache(; A, b)
        @test !result.success
        @test result.retcode === expected_retcode
        @test result.u == zero(b)

        result = cache(; A = Diagonal(SA[2.0, 4.0]), b)
        @test result.success
        @test result.u == SA[0.5, 0.5]
    end
end

@testset "Native diagonal solves propagate dimension errors" begin
    for (A, b) in (
            (Diagonal([0.0, 2.0]), ones(3, 2)),
            (Diagonal(SA[0.0, 2.0]), SA[1.0, 2.0, 3.0]),
        )
        cache = NonlinearSolveBase.construct_linear_solver(
            nothing, nothing, A, b, zeros(2), nothing;
            stats = SciMLBase.NLStats(0, 0, 0, 0, 0)
        )
        @test_throws DimensionMismatch cache(; A, b)
    end
end
