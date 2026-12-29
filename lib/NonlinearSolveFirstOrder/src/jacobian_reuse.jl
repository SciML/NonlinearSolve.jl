const DEFAULT_JACOBIAN_REUSE_MAX_AGE = 10
const DEFAULT_JACOBIAN_REUSE_RESIDUAL_RATIO = 0.1

"""
    JACOBIAN_REUSE_SIZE_CUTOFF

Smallest `length(u0)` for which an automatic [`JacobianReuse`](@ref) enables reuse. Below
it a Jacobian is cheap relative to an extra nonlinear iteration, so the default keeps exact
Newton steps.

Internal: not part of the public API, and the value moves with the benchmarks.
"""
const JACOBIAN_REUSE_SIZE_CUTOFF = 16

"""
    JACOBIAN_REUSE_AUTO

The `max_age` of a [`JacobianReuse`](@ref) that has not committed to a decision yet. It is
resolved against `length(u0)` when the solver cache is built, to
`DEFAULT_JACOBIAN_REUSE_MAX_AGE` ($(DEFAULT_JACOBIAN_REUSE_MAX_AGE)) at or above
`JACOBIAN_REUSE_SIZE_CUTOFF` ($(JACOBIAN_REUSE_SIZE_CUTOFF)) and to `0` below it.

Internal: not part of the public API.
"""
const JACOBIAN_REUSE_AUTO = -1

"""
    JacobianReuse(; max_age::Int = $(DEFAULT_JACOBIAN_REUSE_MAX_AGE),
        max_residual_ratio::Real = $(DEFAULT_JACOBIAN_REUSE_RESIDUAL_RATIO))

Reuse a Jacobian across accepted nonlinear iterations. This turns a first-order method into
an adaptive modified-Newton method: the current Jacobian is reused while the residual norm
keeps contracting fast enough, subject to a maximum Jacobian age. Solvers of an unchanged
concrete linear system also reuse its factorization, and an iterative linear solver keeps
its preconditioner; damped systems retain their own linear-solver update behavior.

`max_age` is the number of accepted steps a single Jacobian may serve. The Jacobian is
refreshed when any of these conditions holds:

  - it has served `max_age` accepted steps;
  - the new residual norm is not strictly less than `max_residual_ratio` times the previous
    residual norm;
  - a linear solve or globalization step fails with stale Jacobian information.

`max_age = 0` disables reuse and recovers exact Newton steps; it is how
`jacobian_reuse = false` is spelled, and `max_age = 1` means the same thing. Setting
`max_residual_ratio = Inf` selects purely periodic refreshes. `reinit!` resets the reuse
state; `reinit!(cache, u0; reuse_jacobian = true)` keeps it instead, so a sequence of
solves through one cache continues with the same Jacobian, factorization and
preconditioner. The age keeps counting, and the contraction of the first step is measured
against the new initial residual.

Pass `jacobian_reuse = JacobianReuse()` to [`NewtonRaphson`](@ref), [`TrustRegion`](@ref),
or another first-order solver to force the policy on, and `jacobian_reuse = false` to force
it off. The default, `jacobian_reuse = nothing`, decides from the problem size: reuse is
enabled when `length(u0) ≥ $(JACOBIAN_REUSE_SIZE_CUTOFF)` and disabled below it, and it
stays off for a matrix-free Jacobian operator. A matrix-free operator is bound to the
current iterate on every step, so every step remains an exact Newton step and the only
thing an explicit policy can retain is the preconditioner built by the `precs` of a
`KrylovJL` solver, which is rebuilt only on a refresh (for the Newton and Dogleg descents;
the damped descents and the Moré subproblem rebuild it every step). A matrix-free solve
without `precs` has nothing to retain and ignores the policy.
"""
struct JacobianReuse{R <: Real}
    max_age::Int
    max_residual_ratio::R

    function JacobianReuse(max_age::Int, max_residual_ratio::R) where {R <: Real}
        max_age >= JACOBIAN_REUSE_AUTO || throw(
            ArgumentError(
                "`max_age` must be nonnegative or `JACOBIAN_REUSE_AUTO`, got $max_age."
            )
        )
        max_residual_ratio >= 0 || throw(
            ArgumentError(
                "`max_residual_ratio` must be nonnegative, got $max_residual_ratio."
            )
        )
        return new{R}(max_age, max_residual_ratio)
    end
end

function JacobianReuse(;
        max_age::Int = DEFAULT_JACOBIAN_REUSE_MAX_AGE,
        max_residual_ratio::Real = DEFAULT_JACOBIAN_REUSE_RESIDUAL_RATIO
    )
    return JacobianReuse(max_age, max_residual_ratio)
end

reuses_jacobian(policy::JacobianReuse) = policy.max_age > 1
is_automatic(policy::JacobianReuse) = policy.max_age == JACOBIAN_REUSE_AUTO
function without_jacobian_reuse(policy::JacobianReuse)
    return JacobianReuse(0, policy.max_residual_ratio)
end

# Every spelling of the keyword lands on one concrete policy type, so an algorithm carries
# the same type whether reuse is on, off, or still to be decided.
normalize_jacobian_reuse(::Nothing) = JacobianReuse(
    JACOBIAN_REUSE_AUTO, DEFAULT_JACOBIAN_REUSE_RESIDUAL_RATIO
)
normalize_jacobian_reuse(reuse::JacobianReuse) = reuse
function normalize_jacobian_reuse(reuse::Bool)
    return JacobianReuse(
        reuse ? DEFAULT_JACOBIAN_REUSE_MAX_AGE : 0, DEFAULT_JACOBIAN_REUSE_RESIDUAL_RATIO
    )
end
function normalize_jacobian_reuse(reuse)
    throw(
        ArgumentError(
            "`jacobian_reuse` must be `nothing`, a `Bool`, or a `JacobianReuse`, got $(typeof(reuse))."
        )
    )
end

# Only `max_age` varies, so a runtime size check cannot destabilize the solver cache.
function resolve_jacobian_reuse(policy::JacobianReuse, u)
    is_automatic(policy) || return policy
    max_age = length(u) >= JACOBIAN_REUSE_SIZE_CUTOFF ? DEFAULT_JACOBIAN_REUSE_MAX_AGE : 0
    return JacobianReuse(max_age, policy.max_residual_ratio)
end

# A matrix-free operator is bound to the current iterate on every step, so the only thing a
# policy can retain is the preconditioner built by the linear solver's `precs`. Without
# one (or under the automatic policy) a matrix-free solve has nothing to reuse.
function builds_preconditioner(linsolve)
    if !hasproperty(linsolve, :precs)
        return false
    end
    return linsolve.precs !== nothing && linsolve.precs !== LinearSolve.DEFAULT_PRECS
end

function applicable_jacobian_reuse(policy::JacobianReuse, u, J, linsolve)
    return resolve_jacobian_reuse(policy, u)
end
function applicable_jacobian_reuse(
        policy::JacobianReuse, u, ::StatefulJacobianOperator, linsolve
    )
    if is_automatic(policy) || !builds_preconditioner(linsolve)
        return without_jacobian_reuse(policy)
    end
    return policy
end

@concrete mutable struct JacobianReuseCache
    policy <: JacobianReuse
    residual_norm
    age::Int
    internalnorm
    stale::Bool
end

function init_jacobian_reuse_cache(policy::JacobianReuse, u, J, linsolve, fu, internalnorm)
    return JacobianReuseCache(
        applicable_jacobian_reuse(policy, u, J, linsolve), internalnorm(fu), 0, internalnorm, false
    )
end

# Starts a new solve from the Jacobian the previous one ended on, if the policy reuses
# one: the age keeps counting, the first step's contraction is measured against the new
# initial residual, and the Jacobian counts as stale until it is refreshed, even at age
# zero, because it was evaluated for the previous solve's iterate and parameters.
function carry_jacobian_reuse!(cache::JacobianReuseCache, fu)
    reuses_jacobian(cache.policy) || return false
    cache.residual_norm = cache.internalnorm(fu)
    cache.stale = true
    return true
end

function reset_jacobian_reuse!(cache::JacobianReuseCache, fu)
    cache.age = 0
    cache.stale = false
    reuses_jacobian(cache.policy) && (cache.residual_norm = cache.internalnorm(fu))
    return nothing
end

function jacobian_is_stale(cache::JacobianReuseCache)
    return reuses_jacobian(cache.policy) && (cache.age > 0 || cache.stale)
end

function prepare_next_jacobian!(cache::JacobianReuseCache, fu)
    (; policy) = cache
    reuses_jacobian(policy) || return true
    residual_norm = cache.internalnorm(fu)
    cache.age += 1
    residual_improved = isfinite(residual_norm) && isfinite(cache.residual_norm) &&
        residual_norm < policy.max_residual_ratio * cache.residual_norm
    cache.residual_norm = residual_norm
    return !(residual_improved && cache.age < policy.max_age)
end
