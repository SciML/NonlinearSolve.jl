module Utils

using ArrayInterface: ArrayInterface
using DifferentiationInterface: DifferentiationInterface, Constant
using FastClosures: @closure
using LinearAlgebra: LinearAlgebra, I, diagind
using ReactantCore: ReactantCore
using NonlinearSolveBase: NonlinearSolveBase, AbstractNonlinearTerminationMode,
    AbstractSafeNonlinearTerminationMode,
    AbstractSafeBestNonlinearTerminationMode
using SciMLBase: SciMLBase, ReturnCode
using StaticArraysCore: StaticArray, SArray, SMatrix, SVector

const DI = DifferentiationInterface
const NLBUtils = NonlinearSolveBase.Utils

# GPU-compatible helper to extract alias_u0 from NonlinearAliasSpecifier
@inline function get_alias_u0(alias::SciMLBase.NonlinearAliasSpecifier, fallback::Bool)
    return something(alias.alias_u0, fallback)
end

# GPU-compatible helper to check if fx should be cached
@inline function should_cache_fx(prob::SciMLBase.AbstractNonlinearProblem, f)
    return SciMLBase.isinplace(prob) && !SciMLBase.has_jac(f)
end

function identity_jacobian(u::Number, fu::Number, α = true)
    return convert(promote_type(eltype(u), eltype(fu)), α)
end
function identity_jacobian(u, fu, α = true)
    J = NLBUtils.safe_similar(u, promote_type(eltype(u), eltype(fu)), length(fu), length(u))
    J = ArrayInterface.can_setindex(J) ? J : similar(J)
    if ReactantCore.within_compile()
        J .= ifelse.(axes(J, 1) .== axes(J, 2)', α, zero(α))
        return J
    end
    fill!(J, false)
    if ArrayInterface.fast_scalar_indexing(J)
        @simd ivdep for i in axes(J, 1)
            @inbounds J[i, i] = α
        end
    else
        J[diagind(J)] .= α
    end
    return J
end
function identity_jacobian(u::StaticArray, fu, α = true)
    return SMatrix{length(fu), length(u), promote_type(eltype(fu), eltype(u))}(I * α)
end

identity_jacobian!!(J::Number) = one(J)
function identity_jacobian!!(J::AbstractVector)
    ArrayInterface.can_setindex(J) || return one.(J)
    fill!(J, true)
    return J
end
function identity_jacobian!!(J::AbstractMatrix)
    ArrayInterface.can_setindex(J) || return convert(typeof(J), I)
    J[diagind(J)] .= true
    return J
end
identity_jacobian!!(::SMatrix{S1, S2, T}) where {S1, S2, T} = SMatrix{S1, S2, T}(I)
identity_jacobian!!(::SVector{S1, T}) where {S1, T} = ones(SVector{S1, T})

# Termination Conditions
function check_termination(cache, fx, x, xo, prob)
    return check_termination(cache, fx, x, xo, prob, cache.mode)
end

function check_termination(cache, fx, x, xo, _, ::AbstractNonlinearTerminationMode)
    solved = cache(fx, x, xo)
    return solved, ifelse(solved, cache.retcode, ReturnCode.Default), fx, x
end
function check_termination(cache, fx, x, xo, _, ::AbstractSafeNonlinearTerminationMode)
    solved = cache(fx, x, xo)
    return solved, fresh_retcode(cache.retcode), fx, x
end
function check_termination(
        cache, fx, x, xo, prob, ::AbstractSafeBestNonlinearTerminationMode
    )
    solved = cache(fx, x, xo)
    if !ReactantCore.within_compile()
        solved || return false, ReturnCode.Default, fx, x
        x = cache.u
        fx = NLBUtils.evaluate_f!!(prob, fx, x)
        return true, cache.retcode, fx, x
    end
    x_best = fresh(cache.u)
    fx_best = NLBUtils.evaluate_f(prob, x_best)
    return solved, ifelse(solved, cache.retcode, ReturnCode.Default),
        NonlinearSolveBase.select(solved, fx_best, fx),
        NonlinearSolveBase.select(solved, x_best, x)
end

abstract type AbstractJacobianMode end

struct AnalyticJacobian <: AbstractJacobianMode end
struct DIExtras{P} <: AbstractJacobianMode
    prep::P
end
struct DINoPreparation <: AbstractJacobianMode end

# While we could run prep in other cases, we don't since we need it completely
# non-allocating for running inside GPU kernels
function prepare_jacobian(prob, autodiff, _, x::Number)
    if SciMLBase.has_jac(prob.f) || SciMLBase.has_vjp(prob.f) || SciMLBase.has_jvp(prob.f)
        return AnalyticJacobian()
    end
    return DINoPreparation()
end

function prepare_jacobian(prob, autodiff, fx, x)
    SciMLBase.has_jac(prob.f) && return AnalyticJacobian()
    if SciMLBase.isinplace(prob.f)
        return DIExtras(
            DI.prepare_jacobian(
                prob.f, fx, autodiff, x, Constant(prob.p), strict = Val(false)
            )
        )
    else
        x isa SArray && return DINoPreparation()
        return DIExtras(
            DI.prepare_jacobian(
                prob.f, autodiff, x, Constant(prob.p), strict = Val(false)
            )
        )
    end
end

function compute_jacobian!!(_, prob, autodiff, fx, x::Number, ::AnalyticJacobian)
    if SciMLBase.has_jac(prob.f)
        return prob.f.jac(x, prob.p)
    elseif SciMLBase.has_vjp(prob.f)
        return prob.f.vjp(one(x), x, prob.p)
    elseif SciMLBase.has_jvp(prob.f)
        return prob.f.jvp(one(x), x, prob.p)
    end
end
function compute_jacobian!!(_, prob, autodiff, fx, x::Number, extras::DIExtras)
    return DI.derivative(prob.f, extras.prep, autodiff, x, Constant(prob.p))
end
function compute_jacobian!!(_, prob, autodiff, fx, x::Number, ::DINoPreparation)
    return DI.derivative(prob.f, autodiff, x, Constant(prob.p))
end

function compute_jacobian!!(J, prob, autodiff, fx, x, ::AnalyticJacobian)
    if J === nothing
        if SciMLBase.isinplace(prob.f)
            J = NLBUtils.safe_similar(fx, length(fx), length(x))
            prob.f.jac(J, x, prob.p)
            return J
        else
            return prob.f.jac(x, prob.p)
        end
    end
    if SciMLBase.isinplace(prob.f)
        prob.f.jac(J, x, prob.p)
        return J
    else
        return prob.f.jac(x, prob.p)
    end
end

function compute_jacobian!!(J, prob, autodiff, fx, x, extras::DIExtras)
    if J === nothing
        if SciMLBase.isinplace(prob.f)
            return DI.jacobian(prob.f, fx, extras.prep, autodiff, x, Constant(prob.p))
        else
            return DI.jacobian(prob.f, extras.prep, autodiff, x, Constant(prob.p))
        end
    end
    if SciMLBase.isinplace(prob.f)
        DI.jacobian!(prob.f, fx, J, extras.prep, autodiff, x, Constant(prob.p))
    else
        if ArrayInterface.can_setindex(J)
            DI.jacobian!(prob.f, J, extras.prep, autodiff, x, Constant(prob.p))
        else
            J = DI.jacobian(prob.f, extras.prep, autodiff, x, Constant(prob.p))
        end
    end
    return J
end
function compute_jacobian!!(J, prob, autodiff, fx, x, ::DINoPreparation)
    # Assertion removed for GPU compatibility - DINoPreparation only used for out-of-place
    # @assert !SciMLBase.isinplace(prob.f) "This shouldn't happen. Open an issue."
    J === nothing && return DI.jacobian(prob.f, autodiff, x, Constant(prob.p))
    if ArrayInterface.can_setindex(J)
        DI.jacobian!(prob.f, J, autodiff, x, Constant(prob.p))
    else
        J = DI.jacobian(prob.f, autodiff, x, Constant(prob.p))
    end
    return J
end

function compute_hvvp(prob, autodiff, _, x::Number, dir::Number)
    H = DI.second_derivative(prob.f, autodiff, x, Constant(prob.p))
    return H * dir
end

function compute_hvvp(prob, autodiff, fx, x, dir)
    jvp_fn = if SciMLBase.isinplace(prob)
        @closure (
            u,
            p,
        ) -> begin
            du = NLBUtils.safe_similar(fx, promote_type(eltype(fx), eltype(u)))
            return only(DI.pushforward(prob.f, du, autodiff, u, (dir,), Constant(p)))
        end
    else
        @closure (u, p) -> only(DI.pushforward(prob.f, autodiff, u, (dir,), Constant(p)))
    end
    if ReactantCore.within_compile()
        # An output buffer gives Enzyme an explicit return activity for the nested pushforward.
        function jvp!(out, u, p)
            copyto!(out, jvp_fn(u, p))
            return nothing
        end
        return only(DI.pushforward(jvp!, similar(fx), autodiff, x, (dir,), Constant(prob.p)))
    end
    return only(DI.pushforward(jvp_fn, autodiff, x, (dir,), Constant(prob.p)))
end

function nonlinear_solution_new_alg(sol::SciMLBase.NonlinearSolution, alg)
    return SciMLBase.NonlinearSolution(
        sol.u, sol.resid, sol.prob, alg, sol.retcode, sol.original, sol.left, sol.right,
        sol.stats, sol.trace
    )
end

"""
    init_loop_state(retcode, xs...)

Prepare the state carried by a solver loop: `retcode` and an iteration counter become
traced under Reactant, and the traced values reachable from `xs` (arrays, the termination
cache) are made distinct from every other one. Returns `(retcode, iterations, xs...)`.
"""
function init_loop_state(retcode, xs...)
    code = retcode isa ReturnCode.T ? NonlinearSolveBase.maybe_traced(retcode) : retcode
    return fresh_retcode(code), NonlinearSolveBase.maybe_traced(0),
        map(fresh, xs)...
end

# Also needed after `@bb copyto!(dst, src)`, which rebinds `dst = src` for arrays that
# cannot be indexed into (traced arrays included) and so would alias the two.
fresh(x) = NonlinearSolveBase.dealias_traced!(x)

# A traced return code is a mutable wrapper, which `fresh` would update in place.
fresh_retcode(code::ReturnCode.T) = code
fresh_retcode(code) = ifelse(NonlinearSolveBase.maybe_traced(true), code, code)

"""
    compiled_linear_solve(J, b)

`J \\ b` during a Reactant compilation. Dense Jacobians, including a constant host matrix
paired with a traced residual, are solved with the traced least-squares-capable solve that
the cached solvers use, so non-square least-squares Jacobians work as well.
"""
function compiled_linear_solve(J, b)
    J isa Number && return J \ b
    T = promote_type(eltype(J), eltype(b))
    if eltype(J) !== eltype(b)
        if !(J isa AbstractMatrix{T})
            J_traced = similar(b, T, size(J))
            J_traced .= J
            J = J_traced
        end
        eltype(b) === T || (b = T.(b))
    end
    J isa DenseMatrix || return J \ b
    return NLBUtils.traced_matrix_solve(J, b)
end

_typed_update(old, new) = ReactantCore.within_compile() ? oftype(old, new) : new

compiled_model_buffer(::Number, ::Type{T}) where {T} = zero(T)
compiled_model_buffer(x, ::Type{T}) where {T} = NLBUtils.safe_similar(x, T)

factorization_succeeded(fact) = LinearAlgebra.issuccess(fact)

"""
    simple_solution(prob, alg, x, fx, x_sol, fx_sol, retcode, solved)

Build the solution of a simple solver loop. `x_sol`/`fx_sol` are the iterate reported by
the termination check and are returned when `solved`; otherwise the last iterate `x`/`fx`
is returned with `failure_retcode`. A `retcode` still at `Default` on success means the
initial guess was already a root.
"""
function simple_solution(
        prob, alg, x, fx, x_sol, fx_sol, retcode, solved;
        failure_retcode = ReturnCode.MaxIters
    )
    if !ReactantCore.within_compile()
        if solved::Bool
            code = ifelse(retcode == ReturnCode.Default, ReturnCode.Success, retcode)::ReturnCode.T
            return SciMLBase.build_solution(prob, alg, x_sol, fx_sol; retcode = code)
        end
        return SciMLBase.build_solution(
            prob, alg, x, fx; retcode = failure_retcode::ReturnCode.T
        )
    end
    # `solved` may not infer when the Jacobian type is only known at run time; the results
    # have the types of their inputs on the traced path.
    retcode = ifelse(
        solved,
        ifelse(retcode == ReturnCode.Default, ReturnCode.Success, retcode),
        failure_retcode
    )::typeof(retcode)
    u = NonlinearSolveBase.select(solved, x_sol, x)::typeof(x)
    resid = NonlinearSolveBase.select(solved, fx_sol, fx)::typeof(fx)
    return SciMLBase.build_solution(prob, alg, u, resid; retcode)
end

end
