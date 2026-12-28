@kwdef @concrete struct LinearSolveParameters
    u
    p
end

@kwdef @concrete struct LinearSolveResult
    u
    success::Bool = true
    retcode::ReturnCode.T = success ? ReturnCode.Success : ReturnCode.Failure
end

@concrete mutable struct LinearSolveJLCache <: AbstractLinearSolverCache
    lincache
    linsolve
    stats::NLStats
end

@concrete mutable struct NativeJLLinearSolveCache <: AbstractLinearSolverCache
    A
    b
    stats::NLStats
    static_qr <: Val
end

SciMLBase.reinit!(::NativeJLLinearSolveCache; kwargs...) = nothing

"""
    construct_linear_solver(alg, linsolve, A, b, u, p; stats, kwargs...)

Construct a cache for solving linear systems of the form `A * u = b`. Following cases are
handled:

 1. `A` is Number, then we solve it with `u = b / A`
 2. With no explicit `linsolve`, static matrices use native solvers, including unpivoted
    QR for tiny, well-conditioned tall systems
 3. If `linsolve` is `\\`, then we solve it with directly using `ldiv!(u, A, b)`
 4. In all other cases, we use `alg` to solve the linear system using
    [LinearSolve.jl](https://github.com/SciML/LinearSolve.jl)

### Solving the System

```julia
(cache::LinearSolverCache)(;
    A = nothing, b = nothing, linu = nothing, reuse_A_if_factorization = false, kwargs...
)
```

Returns the solution of the system `u` and stores the updated cache in `cache.lincache`.

#### Special Handling for Rank-deficient Matrix `A`

If we detect a failure in the linear solve (mostly due to using an algorithm that doesn't
support rank-deficient matrices), we emit a warning and attempt to solve the problem using
Pivoted QR factorization. This is quite efficient if there are only a few rank-deficient
that originate in the problem. However, if these are quite frequent for the main nonlinear
system, then it is recommended to use a different linear solver that supports rank-deficient
matrices.

#### Keyword Arguments

  - `reuse_A_if_factorization`: If `true`, then the factorization of `A` is reused if
    possible. This is useful when solving the same system with different `b` values.
    If the algorithm is an iterative solver, then we reset the internal linear solve cache.

  - `alias`: A `LinearAliasSpecifier` forwarded to the LinearSolve cache construction, or
    `nothing` (the default) to let the `alias_A_for_refactorization` trait decide:
    unalias both `A` and `b` so the caller's arrays are used as caches safely, unless the
    LinearSolve extension opts the algorithm into an owned-copy refactorization buffer.
    Callers that own the passed `A`/`b` outright can pass a `LinearAliasSpecifier`
    explicitly so factorizations may work in place without any defensive copy.

One distinct feature of this compared to the cache from LinearSolve is that it respects the
aliasing arguments even after cache construction, i.e., if we passed in an `A` that `A` is
not mutated, we do this by copying over `A` to a preconstructed cache.
"""
function construct_linear_solver(
        alg, linsolve, A, b, u, p; stats, alias = nothing, kwargs...
    )
    if (A isa Number && b isa Number) || (A isa Diagonal)
        return NativeJLLinearSolveCache(A, b, stats, Val(false))
    elseif linsolve isa typeof(\)
        return NativeJLLinearSolveCache(A, b, stats, Val(false))
    elseif linsolve === nothing
        if (A isa SMatrix || A isa WrappedArray{<:Any, <:Any, <:SMatrix, <:SMatrix})
            return NativeJLLinearSolveCache(A, b, stats, use_static_qr(A, b))
        end
    end

    u_fixed = fix_incompatible_linsolve_arguments(A, b, u)
    @bb u_cache = copy(u_fixed)
    local linprob::LinearProblem
    if alias !== nothing
        # caller-forced aliasing: the caller owns A/b outright (e.g. the inverse-Jacobian
        # workspace), so no defensive copy of A is made
        linprob = LinearProblem(A, b, LinearSolveParameters(u_fixed, p); u0 = u_cache)
    elseif A isa AbstractSciMLOperator
        # A SciMLOperator `A` is externally maintained (refreshed in place by
        # `update_coefficients!`), so alias it: copying would sever those in-place updates
        # and, for some operators, change the concrete type (breaking the later `A`-rebind).
        linprob = LinearProblem(A, b, LinearSolveParameters(u_fixed, p); u0 = u_cache)
        alias = LinearAliasSpecifier(alias_A = true, alias_b = false)
    elseif alias_A_for_refactorization(linsolve, A)
        # Hand LinearSolve a NonlinearSolve-owned copy of `A` with `alias_A = true`:
        # one O(n²) copy here at init instead of one per refactorization inside
        # `solve!` (with `alias_A = true` dense LU refactorizes via the in-place
        # `lu!`; otherwise `lu` copies `A` on every refactorization). Destroying the
        # aliased buffer in place is safe because `set_lincache_A!` refreshes it in
        # full via `copyto!` before every refactorization, and copying at init (as
        # opposed to aliasing the caller's `A`) keeps the first factorization from
        # destroying the Jacobian buffer, which consumers may read after the solve.
        linprob = LinearProblem(copy(A), b, LinearSolveParameters(u_fixed, p); u0 = u_cache)
        alias = LinearAliasSpecifier(alias_A = true, alias_b = false)
    else
        linprob = LinearProblem(A, b, LinearSolveParameters(u_fixed, p); u0 = u_cache)
        # unlias here, we will later use these as caches
        alias = LinearAliasSpecifier(alias_A = false, alias_b = false)
    end
    lincache = init(linprob, linsolve; alias, kwargs...)
    return LinearSolveJLCache(lincache, linsolve, stats)
end

"""
    alias_A_for_refactorization(linsolve, A)::Bool

Whether `construct_linear_solver` should initialize the LinearSolve cache on an owned
copy of `A` with `alias_A = true` so that refactorizations can destroy `cache.A` in
place instead of copying it. Opted into by the LinearSolve extension for factorization
algorithms whose `solve!` has an in-place refactorization path on the given `A` type.
"""
alias_A_for_refactorization(linsolve, A) = false

# `ReturnCode.Singular` is missing from some SciMLBase versions in the compat range
const NATIVE_SINGULAR_RETCODE = @static isdefined(ReturnCode, :Singular) ?
    ReturnCode.Singular : ReturnCode.Failure

const StaticDiagonalInteger = Union{
    Bool, Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128, BigInt,
}
const StaticDiagonalReal = Union{
    StaticDiagonalInteger, Rational{<:StaticDiagonalInteger}, Float16, Float32, Float64, BigFloat,
}
const StaticDiagonalScalar = Union{StaticDiagonalReal, Complex{<:StaticDiagonalReal}}

has_native_static_zero_pivot(A, b) = false
function has_native_static_zero_pivot(
        A::Diagonal{<:StaticDiagonalScalar, <:SVector},
        b::Union{Array{<:StaticDiagonalScalar}, SArray{<:Tuple, <:StaticDiagonalScalar}},
    )
    # StaticArrays broadcasts scalar division for SDiagonal, so a zero pivot may not throw.
    any(iszero, diag(A)) || return false
    return nameof(parentmodule(which(\, Tuple{typeof(A), typeof(b)}))) === :StaticArrays
end

use_static_qr(A, b) = Val(false)
function use_static_qr(
        ::SMatrix{M, N, T}, ::SVector{M, T}
    ) where {M, N, T <: Union{Float32, Float64}}
    return Val(0 < N < M <= 12 && N <= 6)
end

function try_static_qr(A::SMatrix{M, N, T}, b) where {M, N, T}
    all(isfinite, A) && all(isfinite, b) || return nothing
    Q, R = LinearAlgebra.qr(A)
    all(isfinite, R) || return nothing

    # Bound ||R||∞ ||inv(R)||∞ by bounding each inverse row sum from
    # the largest bound below it. Small pivots and large off-diagonals
    # can both make the unpivoted solve unreliable.
    inverse_bound = zero(T)
    rnorm = zero(T)
    @inbounds for i in N:-1:1
        pivot = abs(R[i, i])
        pivot >= sqrt(floatmin(T)) || return nothing
        offdiag = zero(T)
        for j in (i + 1):N
            offdiag += abs(R[i, j])
        end
        rnorm = max(rnorm, pivot + offdiag)
        inverse_bound = max(inverse_bound, (one(T) + offdiag * inverse_bound) / pivot)
    end
    rnorm * inverse_bound < inv(sqrt(eps(T))) || return nothing

    x = LinearAlgebra.UpperTriangular(R) \ (transpose(Q) * b)
    return all(isfinite, x) ? x : nothing
end

function (cache::NativeJLLinearSolveCache)(;
        A = nothing, b = nothing, linu = nothing, kwargs...
    )
    cache.stats.nsolve += 1
    cache.stats.nfactors += 1

    A === nothing || (cache.A = A)
    b === nothing || (cache.b = b)

    if linu !== nothing && ArrayInterface.can_setindex(linu) &&
            applicable(ldiv!, linu, cache.A, cache.b) && applicable(ldiv!, cache.A, linu)
        try
            ldiv!(linu, cache.A, cache.b)
        catch err
            if cache.A isa Diagonal && err isa LinearAlgebra.SingularException
                return LinearSolveResult(;
                    u = linu, success = false, retcode = NATIVE_SINGULAR_RETCODE
                )
            end
            rethrow()
        end
        res = linu
    else
        try
            res = cache.static_qr isa Val{true} ? try_static_qr(cache.A, cache.b) : nothing
            res === nothing && (res = cache.A \ cache.b)
        catch err
            if cache.A isa Diagonal && err isa LinearAlgebra.SingularException
                return LinearSolveResult(;
                    u = zero(cache.b) ./ oneunit(eltype(cache.A)),
                    success = false, retcode = NATIVE_SINGULAR_RETCODE
                )
            end
            rethrow()
        end
        if has_native_static_zero_pivot(cache.A, cache.b)
            return LinearSolveResult(;
                u = zero.(res), success = false, retcode = NATIVE_SINGULAR_RETCODE
            )
        end
    end
    return LinearSolveResult(; u = res)
end

fix_incompatible_linsolve_arguments(A, b, u) = u
fix_incompatible_linsolve_arguments(::SArray, ::SArray, u::SArray) = u
function fix_incompatible_linsolve_arguments(A, b, u::SArray)
    (Core.Compiler.return_type(\, Tuple{typeof(A), typeof(b)}) <: typeof(u)) && return u
    @warn lazy"Solving Linear System A::$(typeof(A)) x::$(typeof(u)) = b::$(typeof(u)) is not \
           properly supported. Converting `x` to a mutable array. Check the return type \
           of the nonlinear function provided for optimal performance." maxlog = 1
    return MArray(u)
end

set_lincache_u!(cache, u) = setproperty!(cache.lincache, :u, u)
function set_lincache_u!(cache, u::SArray)
    cache.lincache.u isa MArray && return set_lincache_u!(cache, MArray(u))
    return cache.lincache.u = u
end

"""
    get_linear_cache(cache) -> Union{Nothing, LinearSolve.LinearCache}

Return the `LinearSolve.jl` `LinearCache` the solver holds its Jacobian (and, for a
factorization, that factorization) in, or `nothing` when there is no single reusable linear
cache.

This is a read-only accessor: it hands back the cache the solver already maintains so a
caller can reuse the current Jacobian for an auxiliary linear solve `J x = b` (for example a
smoothed error estimate) instead of building and factorizing a second copy. It does **not**
refactorize; the returned cache is in exactly the state the last `step!`/`solve!` left it, so
call it after the solve for the current point. Reuse it through the normal LinearSolve caching
interface (set `b`/`u` and `solve!`, passing no new `A`), which reuses the existing
factorization for a direct solver and re-runs the iterative solve for a Krylov cache.

Returns `nothing` for algorithms with no single descent linear solve (e.g. polyalgorithms)
and for the native `\\`/`SMatrix`/`Number`/`Diagonal` paths that hold no reusable
`LinearCache`; callers should fall back accordingly.
"""
get_linear_cache(::Any) = nothing
function get_linear_cache(cache::AbstractNonlinearSolveCache)
    return hasproperty(cache, :descent_cache) ? get_linear_cache(cache.descent_cache) :
        nothing
end
function get_linear_cache(cache::AbstractDescentCache)
    return hasproperty(cache, :lincache) ? get_linear_cache(cache.lincache) : nothing
end
get_linear_cache(cache::LinearSolveJLCache) = cache.lincache
get_linear_cache(::NativeJLLinearSolveCache) = nothing

function wrap_preconditioners(Pl, Pr, u)
    Pl = Pl === nothing ? IdentityOperator(length(u)) : Pl
    Pr = Pr === nothing ? IdentityOperator(length(u)) : Pr
    return Pl, Pr
end

"""
    needs_square_A(linsolve, u)::Bool

Return whether `linsolve` requires a square matrix for a state shaped like `u`.

NonlinearSolveBase uses this developer trait to decide whether least-squares nonlinear
problems should build normal equations before calling a linear solver. LinearSolve
extensions add methods for concrete LinearSolve algorithms.

### Arguments

  - `linsolve`: A linear solver algorithm, `nothing`, or `\\`.
  - `u`: Current nonlinear state, used to distinguish scalar and array cases.

### Examples

```julia
using NonlinearSolveBase

NonlinearSolveBase.needs_square_A(nothing, [1.0, 2.0])
```
"""
needs_square_A(::Any, ::Number) = false
needs_square_A(::Nothing, ::Number) = false
needs_square_A(::Nothing, ::Any) = false
needs_square_A(::typeof(\), ::Number) = false
needs_square_A(::typeof(\), ::Any) = false

"""
    needs_concrete_A(linsolve)::Bool

Return whether `linsolve` requires NonlinearSolveBase to materialize a concrete Jacobian.

Matrix-free Jacobian operators can be used only when this trait is `false`.

### Arguments

  - `linsolve`: A linear solver algorithm, `missing`, `nothing`, or `\\`.

### Examples

```julia
using NonlinearSolveBase

NonlinearSolveBase.needs_concrete_A(\\)
```
"""
needs_concrete_A(::Union{Nothing, Missing}) = false
needs_concrete_A(::typeof(\)) = true

"""
    default_spd_linsolve(A)

Default linear solver for a system whose matrix is symmetric positive definite by
construction (e.g. the damped `JJᵀ` system of the minimum-norm descent). Returns a
Cholesky factorization when LinearSolve is loaded and `A` is a real `Symmetric` matrix;
otherwise returns `nothing` to use the generic default.
"""
default_spd_linsolve(A) = nothing
