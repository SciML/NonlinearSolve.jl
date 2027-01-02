module NonlinearSolveBaseLinearSolveExt

using ArrayInterface: ArrayInterface

using CommonSolve: CommonSolve, init, solve!
using LinearSolve: LinearSolve, QRFactorization, SciMLLinearSolveAlgorithm
using SciMLBase: SciMLBase, ReturnCode, LinearProblem, LinearAliasSpecifier
using SciMLLogging: @SciMLMessage
using SciMLOperators: MatrixOperator

using LinearAlgebra: ColumnNorm, Symmetric

using NonlinearSolveBase: NonlinearSolveBase, LinearSolveJLCache, LinearSolveResult, Utils, NonlinearVerbosity, InternalAPI, LinearSolveParameters

Utils.is_extension_loaded(::Val{:LinearSolve}) = true

# `ReturnCode.Singular` is missing from some SciMLBase versions in the compat range
const SINGULAR_RETCODE = @static isdefined(ReturnCode, :Singular) ? ReturnCode.Singular :
    nothing

@inline function (cache::LinearSolveJLCache)(;
        A = nothing, b = nothing, linu = nothing,
        reuse_A_if_factorization = false, kwargs...
    )
    cache.stats.nsolve += 1

    update_A!(cache, A, reuse_A_if_factorization)
    b !== nothing && setproperty!(cache.lincache, :b, b)
    linu !== nothing && NonlinearSolveBase.set_lincache_u!(cache, linu)

    linres = solve!(cache.lincache)
    retcode = linres.retcode
    success = if retcode === ReturnCode.Infeasible
        # SimpleGMRES can supply a usable partial Newton direction on a singular system.
        cache.lincache.alg isa LinearSolve.SimpleGMRES && all(isfinite, linres.u)
    else
        retcode !== ReturnCode.Failure && retcode !== SINGULAR_RETCODE &&
            retcode !== ReturnCode.APosterioriSafetyFailure
    end
    return LinearSolveResult(; linres.u, success, retcode)
end

function NonlinearSolveBase.needs_square_A(linsolve::SciMLLinearSolveAlgorithm, ::Any)
    return LinearSolve.needs_square_A(linsolve)
end

# `LUFactorization` is the only LinearSolve algorithm whose `solve!` keys on
# `cache.alias_A` for an in-place (`lu!`) refactorization path; its gate is
# "mutable dense non-GPU", which plain `Matrix` mirrors conservatively. Other dense
# LU variants (Generic/MKL/OpenBLAS/RecursiveFactorization) already factorize
# `cache.A` in place unconditionally, so they gain nothing from aliasing.
function NonlinearSolveBase.alias_A_for_refactorization(
        ::LinearSolve.LUFactorization, ::Matrix
    )
    return true
end
# `linsolve === nothing` resolves to `DefaultLinearSolver`, whose dense choices funnel
# into the same alias-gated LU `solve!` body (measured: 21,513 → 560 B per
# refactorization on a 51×51 `Matrix`). Its singular-LU → QR safety fallback stays
# intact under aliasing: `_copy_A_for_safety` keeps a private cached `A_backup`
# reused across refactorizations, so the backup does not reintroduce a per-step
# allocation. The cache is inited on an owned copy either way, so aliasing is at
# worst neutral for default choices without an in-place path.
NonlinearSolveBase.alias_A_for_refactorization(::Nothing, ::Matrix) = true
# A `MatrixOperator` hands its own matrix to the solver, so give algorithms that may write
# into it a copy. `set_lincache_A!` refreshes that copy for exactly these algorithms and
# rebinds the operator for the others, which only read it.
NonlinearSolveBase.alias_A_for_refactorization(::Nothing, ::MatrixOperator) = true
function NonlinearSolveBase.alias_A_for_refactorization(
        linsolve::SciMLLinearSolveAlgorithm, A::MatrixOperator, b
    )
    return !LinearSolve.default_alias_A(linsolve, A, b)
end
# `copy` turns a view or an adjoint into another matrix type, for which the algorithm may
# have no method. Keep the type of the caller's matrix.
function NonlinearSolveBase.copy_for_refactorization(A::MatrixOperator)
    A_copy = copy(A)
    A_copy.A isa typeof(A.A) && return A_copy
    return MatrixOperator(deepcopy(A.A); A.update_func, A.update_func!)
end
function NonlinearSolveBase.default_spd_linsolve(::Symmetric{<:Real})
    return LinearSolve.CholeskyFactorization()
end

_robust_sparse_qr() = LinearSolve.SparseColumnPivotedQRFactorization()

function NonlinearSolveBase.needs_concrete_A(linsolve::SciMLLinearSolveAlgorithm)
    return LinearSolve.needs_concrete_A(linsolve)
end

update_A!(cache::LinearSolveJLCache, ::Nothing, reuse) = cache
@inline function update_A!(cache::LinearSolveJLCache, A, reuse)
    # Dispatch on the *resolved* algorithm stored in the LinearSolve cache.
    # `cache.linsolve` is the user-passed object (e.g. `KLUFactorization()`), which has
    # no `alg` field, so the old `safe_getproperty(cache.linsolve, Val(:alg))` returned
    # `missing` and always fell through to the non-factorization method below. That
    # method re-sets `A` unconditionally, marking the LinearSolve cache fresh, so
    # factorization algorithms refactorized on every call even when the caller asked
    # for reuse via `reuse_A_if_factorization` (and `nfactors` was never incremented).
    return update_A!(cache, cache.lincache.alg, A, reuse)
end

function update_A!(cache::LinearSolveJLCache, alg, A, reuse)
    # Not a Factorization Algorithm so don't update `nfactors`
    set_lincache_A!(cache.lincache, A)
    return cache
end
function update_A!(cache::LinearSolveJLCache, ::LinearSolve.AbstractFactorization, A, reuse)
    reuse && return cache
    set_lincache_A!(cache.lincache, A)
    cache.stats.nfactors += 1
    return cache
end
@inline function update_A!(
        cache::LinearSolveJLCache, alg::LinearSolve.DefaultLinearSolver, A, reuse
    )
    if alg.alg === LinearSolve.DefaultAlgorithmChoice.KrylovJL_GMRES
        # Force a reset of the cache. This is not properly handled in LinearSolve.jl
        set_lincache_A!(cache.lincache, A)
        return cache
    end
    reuse && return cache
    set_lincache_A!(cache.lincache, A)
    cache.stats.nfactors += 1
    return cache
end

function set_lincache_A!(lincache, new_A)
    if !LinearSolve.default_alias_A(lincache.alg, new_A, lincache.b) &&
            ArrayInterface.can_setindex(lincache.A)
        copyto!(lincache.A, new_A)
        lincache.A = lincache.A # important!! triggers special code in `setproperty!`
        return
    end
    lincache.A = new_A
    return
end

function LinearSolve.update_tolerances!(cache::LinearSolveJLCache; kwargs...)
    return LinearSolve.update_tolerances!(cache.lincache; kwargs...)
end

function InternalAPI.reinit!(cache::LinearSolveJLCache, args...; u = missing, p = missing, kwargs...)
    # `u`/`p` left as `missing` mean "unchanged" — preserve the current values rather than
    # overwriting them with `missing`. Otherwise a `reinit!` that only updates `u` (the
    # usual case in a continuation loop, parameters fixed) would rebuild the parameters as
    # `LinearSolveParameters(u_fixed, missing)`, whose `Missing` p-type mismatches the
    # concretely-typed `p` (e.g. `NullParameters`) the LinearSolve cache was built with,
    # throwing a `setfield!` type error.
    cur = cache.lincache.p
    u_fixed = if u !== missing
        u_vec = Utils.safe_vec(u)
        (; A, b) = cache.lincache
        NonlinearSolveBase.fix_incompatible_linsolve_arguments(A, b, u_vec)
    else
        cur.u
    end
    p_new = p === missing ? cur.p : p
    cache.lincache.p = LinearSolveParameters(u_fixed, p_new)
    return nothing
end

end
