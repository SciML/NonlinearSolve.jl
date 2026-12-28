"""
    construct_jacobian_cache(
        prob, alg, f, fu, u = prob.u0, p = prob.p;
        autodiff = nothing, vjp_autodiff = nothing, jvp_autodiff = nothing,
        linsolve = missing
    )

Construct a cache for the Jacobian of `f` w.r.t. `u`.

### Arguments

  - `prob`: A `NonlinearProblem` or a `NonlinearLeastSquaresProblem` from SciMLBase.
  - `alg`: A [`AbstractNonlinearSolveAlgorithm`](@ref). Used to check for
    [`concrete_jac`](@ref).
  - `f`: The function to compute the Jacobian of.
  - `fu`: The evaluation of `f(u, p)` or `f(_, u, p)`. Used to determine the size of the
    result cache and Jacobian.
  - `u`: The current value of the state.
  - `p`: The current value of the parameters.

### Keyword Arguments

  - `autodiff`: Automatic Differentiation or Finite Differencing backend for computing the
    jacobian. By default, selects a backend based on sparsity parameters, type of state,
    function properties, etc.
  - `vjp_autodiff`: Automatic Differentiation or Finite Differencing backend for computing
    the vector-Jacobian product.
  - `jvp_autodiff`: Automatic Differentiation or Finite Differencing backend for computing
    the Jacobian-vector product.
  - `linsolve`: Linear Solver Algorithm used to determine if we need a concrete jacobian
    or if possible we can just use a `JacobianOperator` instead.
"""
function construct_jacobian_cache(
        prob, alg, f::NonlinearFunction, fu, u = prob.u0, p = prob.p; stats,
        autodiff = nothing, vjp_autodiff = nothing, jvp_autodiff = nothing,
        linsolve = missing
    )
    has_analytic_jac = SciMLBase.has_jac(f)
    # A SciMLOperator `jac_prototype` is used as the Jacobian directly (matrix-free `mul!`
    # for iterative solvers, lazy `convert` for factorizations) rather than being AD'd or
    # `similar`'d, so it skips the concrete/di_extras machinery below.
    op_jac = f.jac_prototype isa AbstractSciMLOperator ? f.jac_prototype : nothing
    linsolve_needs_jac = !concrete_jac(alg) && (
        linsolve === missing ||
            (linsolve === nothing || needs_concrete_A(linsolve))
    )
    needs_jac = linsolve_needs_jac || concrete_jac(alg)

    fu_cache = fu

    if op_jac === nothing && !has_analytic_jac && needs_jac
        # Array AD Jacobians under Reactant `@jit`/`@compile` are not supported yet
        # (JuliaDiff/DifferentiationInterface.jl#1067). Throw before
        # `DI.prepare_jacobian` so tracing never hangs on scalar indexing.
        if ReactantCore.within_compile()
            throw(
                ArgumentError(
                    "Compiled nonlinear solves that need an automatic-differentiation \
Jacobian require an analytic `jac`. Registered DifferentiationInterface cannot yet \
build array Jacobians under Reactant `@jit`/`@compile` (see \
JuliaDiff/DifferentiationInterface.jl#1067). Supply `NonlinearFunction(...; jac = ...)` \
or use a quasi-Newton method with identity or diagonal initialization. Krylov / \
Jacobian-operator linear solves are not supported under compile."
                )
            )
        end
        if autodiff === nothing
            throw(ArgumentError("`autodiff` argument to `construct_jacobian_cache` must be \
                                 specified and cannot be `nothing`. Use \
                                 `NonlinearSolveBase.select_jacobian_autodiff` for \
                                 automatic backend selection."))
        end
        autodiff = standardize_forwarddiff_tag(autodiff, prob)
        autodiff = construct_concrete_adtype(f, autodiff)
        # Enzyme cannot differentiate through FunctionWrappers' llvmcall, and AD-based
        # sparsity detection (DenseSparsityDetector) differentiates with a foreign tag the
        # wrapper has no entry for. In both cases unwrap AutoSpecializeCallable so DI sees
        # the raw user function.
        if is_fw_wrapped(f.f) &&
                (_uses_enzyme_ad(autodiff) || _uses_ad_sparsity_detector(autodiff))
            f = @set f.f = get_raw_f(f.f)
        end
        fu_cache = SciMLBase.isinplace(f) ? Utils.safe_similar(fu) : fu
        args = jacobian_residual_args(f, fu_cache)
        di_extras = if needs_batched_forwarddiff(autodiff, u)
            prepare_batched_jacobian(
                jacobian_batch_width(autodiff, length(u)), f, fu_cache, autodiff, u
            )
        else
            DI.prepare_jacobian(args..., autodiff, u, Constant(p); strict = Val(false))
        end
    else
        di_extras = nothing
    end

    J = if op_jac !== nothing
        # Hand the operator straight through. An iterative solver applies it matrix-free
        # via `mul!`; a factorization materializes it lazily with `convert(AbstractMatrix,
        # ·)`. Guard the latter: a genuinely matrix-free (non-convertible) operator cannot
        # be handed to a solver that needs a concrete `A`.
        if needs_jac && !isconvertible(op_jac)
            throw(ArgumentError("The supplied Jacobian operator `$(typeof(op_jac))` is \
                not convertible to a concrete matrix, but the selected linear solver \
                requires a concrete `A`. Use a matrix-free linear solver (e.g. \
                `KrylovJL_GMRES()`) or supply a convertible operator / concrete \
                `jac_prototype`."))
        end
        op_jac
    elseif !needs_jac
        # Standardize JVP/VJP autodiff tags to match FunctionWrapper signatures
        _jvp_ad = standardize_forwarddiff_tag(jvp_autodiff, prob)
        _vjp_ad = standardize_forwarddiff_tag(vjp_autodiff, prob)
        # Enzyme cannot differentiate through FunctionWrappers' llvmcall.
        # Unwrap AutoSpecializeCallable so DI sees the raw user function.
        _prob = if is_fw_wrapped(f.f) &&
                (_uses_enzyme_ad(_jvp_ad) || _uses_enzyme_ad(_vjp_ad))
            @set prob.f.f = get_raw_f(f.f)
        else
            prob
        end
        JacobianOperator(_prob, fu, u; jvp_autodiff = _jvp_ad, vjp_autodiff = _vjp_ad)
    else
        if f.jac_prototype === nothing
            # While this is technically wasteful, it gives out the type of the Jacobian
            # which is needed to create the linear solver cache
            ReactantCore.within_compile() || (stats.njacs += 1)
            if has_analytic_jac
                Utils.safe_similar(
                    fu, promote_type(eltype(fu), eltype(u)), length(fu), length(u)
                )
            elseif di_extras isa BatchedJacobianPrep
                J = similar(fu, promote_type(eltype(fu), eltype(u)), length(fu), length(u))
                batched_jacobian!(J, di_extras, u, p)
            else
                DI.jacobian(jacobian_residual_args(f, fu_cache)..., di_extras, autodiff, u, Constant(p))
            end
        else
            if eltype(f.jac_prototype) <: Bool
                Utils.safe_similar(f.jac_prototype, promote_type(eltype(fu), eltype(u)))
            else
                Utils.safe_similar(f.jac_prototype)
            end
        end
    end

    J_destination = jacobian_destination(J, autodiff)
    computed_at_construction = op_jac === nothing && needs_jac &&
        f.jac_prototype === nothing && !has_analytic_jac
    construction_parameters = snapshot_construction_parameters(p, computed_at_construction)
    return JacobianCache(
        J, J_destination, f, fu_cache, p, stats, autodiff, di_extras,
        computed_at_construction, construction_parameters
    )
end

function construct_jacobian_cache(
        prob, alg, f::NonlinearFunction, fu::Number, u::Number = prob.u0, p = prob.p; stats,
        autodiff = nothing, vjp_autodiff = nothing, jvp_autodiff = nothing,
        linsolve = missing
    )
    if SciMLBase.has_jac(f) || SciMLBase.has_vjp(f) || SciMLBase.has_jvp(f)
        return JacobianCache(fu, fu, f, fu, p, stats, autodiff, nothing, false, nothing)
    end
    if autodiff === nothing
        throw(ArgumentError("`autodiff` argument to `construct_jacobian_cache` must be \
                             specified and cannot be `nothing`. Use \
                             `NonlinearSolveBase.select_jacobian_autodiff` for \
                             automatic backend selection."))
    end
    @assert !(autodiff isa AutoSparse) "`autodiff` cannot be `AutoSparse` for scalar \
                                        nonlinear problems."
    di_extras = DI.prepare_derivative(f, autodiff, u, Constant(prob.p))
    return JacobianCache(u, u, f, fu, p, stats, autodiff, di_extras, false, nothing)
end

struct FixedShapeJacobianDestination{T, A <: Matrix{T}} <: AbstractMatrix{T}
    parent::A
end

Base.size(destination::FixedShapeJacobianDestination) = size(destination.parent)
Base.axes(destination::FixedShapeJacobianDestination) = axes(destination.parent)
Base.IndexStyle(::Type{<:FixedShapeJacobianDestination}) = IndexLinear()
@inline Base.getindex(destination::FixedShapeJacobianDestination, indices...) =
    getindex(destination.parent, indices...)
@inline Base.setindex!(destination::FixedShapeJacobianDestination, value, indices...) =
    setindex!(destination.parent, value, indices...)
function Base.reshape(destination::FixedShapeJacobianDestination, dims::Dims)
    size(destination) == dims || throw(DimensionMismatch("cannot reshape Jacobian destination"))
    return destination
end
Base.reshape(destination::FixedShapeJacobianDestination, dims::Int...) =
    reshape(destination, dims)

jacobian_destination(J::Matrix, ::AutoForwardDiff) = FixedShapeJacobianDestination(J)
jacobian_destination(J, autodiff) = J

@concrete mutable struct JacobianCache <: AbstractJacobianCache
    J
    J_destination
    f <: NonlinearFunction
    fu
    p
    stats::NLStats
    autodiff
    di_extras
    computed_at_construction::Bool
    construction_parameters
end

function InternalAPI.reinit!(cache::JacobianCache; p = cache.p, kwargs...)
    return cache.p = _prepare_reinit_parameters(p, cache.p)
end

# Deprecations
(cache::JacobianCache{<:Number})(::Nothing) = error("Please report a bug to NonlinearSolve.jl")
(cache::JacobianCache{<:JacobianOperator})(::Nothing) = error("Please report a bug to NonlinearSolve.jl")
(cache::JacobianCache{<:AbstractSciMLOperator})(::Nothing) = error("Please report a bug to NonlinearSolve.jl")
(cache::JacobianCache)(::Nothing) = error("Please report a bug to NonlinearSolve.jl")

"""
    reused_jacobian(cache, u)

Return the Jacobian object from `cache` for reuse at the current state `u`.

For concrete Jacobian caches this returns the stored matrix-like object. For matrix-free
`JacobianOperator` caches it returns a [`StatefulJacobianOperator`](@ref) bound to `u` and
the cache parameters.

### Arguments

  - `cache`: A Jacobian cache from [`construct_jacobian_cache`](@ref).
  - `u`: Current nonlinear state.

### Returns

A matrix-like Jacobian or stateful Jacobian operator suitable for descent and linear solve
initialization.
"""
reused_jacobian(cache::JacobianCache, u) = cache.J
reused_jacobian(cache::JacobianCache{<:JacobianOperator}, u) = StatefulJacobianOperator(cache.J, u, cache.p)
# A reused operator Jacobian is returned as-is (the generic `reused_jacobian` returns
# `cache.J`); no special method is needed.

"""
    jacobian_computed_at_construction(cache)
    jacobian_computed_at_construction(cache, p)

Whether constructing the Jacobian cache `cache` evaluated the Jacobian, so that
[`reused_jacobian`](@ref)`(cache, u0)` already holds the Jacobian at the `u0` and `p` it was
constructed with and a solver may use it in its first step instead of evaluating it again.

This is `false` when construction only allocated the Jacobian (an analytic `jac`, a
`jac_prototype`, a matrix-free operator Jacobian, or a scalar problem) and for any `cache`
that is not from [`construct_jacobian_cache`](@ref). It describes construction only: once
`u` or `p` change, or after `reinit!`, the solver must evaluate the Jacobian itself.

The two-argument form also requires `p` to match a parameter value snapshot taken at
construction. It returns `false` when the parameter representation does not support
such a snapshot, and for array parameters that are too large to snapshot affordably, so
the first Jacobian is recomputed instead of reused. The caller must still check the
state and cache lifecycle.
"""
jacobian_computed_at_construction(cache) = false
jacobian_computed_at_construction(cache::JacobianCache) = cache.computed_at_construction

jacobian_computed_at_construction(cache, p) = false
function jacobian_computed_at_construction(cache::JacobianCache, p)
    return construction_parameters_match(p, cache.construction_parameters)
end

# A snapshot is only worth keeping when it is small: copying a large parameter
# table at construction costs more than the first-step Jacobian reuse saves.
const MAX_SNAPSHOT_BYTES = 1024

# The snapshot type depends only on `typeof(p)`, so the `JacobianCache` type is inferable
# and reading the snapshot in the first step neither boxes nor dispatches dynamically.
struct ParameterSnapshot{P}
    value::Union{Nothing, P}
end

function snapshot_construction_parameters(p::P, computed::Bool) where {P}
    return ParameterSnapshot{P}(computed && is_parameter_value_type(P) ? p : nothing)
end
function snapshot_construction_parameters(p::P, computed::Bool) where {P <: Array}
    keep = computed && is_parameter_value_type(eltype(p)) && sizeof(p) <= MAX_SNAPSHOT_BYTES
    return ParameterSnapshot{P}(keep ? copy(p) : nothing)
end

function _is_parameter_value_type(T)
    return isbitstype(T) && !(T <: Ptr) && all(_is_parameter_value_type, fieldtypes(T))
end
# Walking `fieldtypes` at runtime costs hundreds of nanoseconds for a struct parameter such
# as an `SVector`, so the check is resolved once per type when the method is compiled.
@generated function is_parameter_value_type(::Type{T}) where {T}
    return _is_parameter_value_type(T)
end

construction_parameters_match(p, ::Nothing) = false
function construction_parameters_match(p, snapshot::ParameterSnapshot)
    original = snapshot.value
    return original !== nothing && p === original
end
function construction_parameters_match(
        p::Array{T, N}, snapshot::ParameterSnapshot{Array{T, N}}
    ) where {T, N}
    original = snapshot.value
    original === nothing && return false
    return size(p) == size(original) && all(i -> p[i] === original[i], eachindex(p))
end

# Core Computation
## Numbers
function (cache::JacobianCache{<:Number})(u)
    ReactantCore.within_compile() || (cache.stats.njacs += 1)

    (; f, J, p) = cache
    cache.J = if SciMLBase.has_jac(f)
        f.jac(u, p)
    elseif SciMLBase.has_vjp(f)
        f.vjp(one(u), u, p)
    elseif SciMLBase.has_jvp(f)
        f.jvp(one(u), u, p)
    else
        DI.derivative(f, cache.di_extras, cache.autodiff, u, Constant(p))
    end
    return cache.J
end

"""
    checked_jacobian(J_stored, J)

Convert `J` to the stored Jacobian's type (`jac_prototype`, or a dense `Matrix` when it is
`nothing`), or throw an `ArgumentError` naming the accepted types when that conversion
has no method.
"""
function checked_jacobian(J_stored, J)
    try
        return convert(typeof(J_stored), J)
    catch err
        err isa MethodError || rethrow()
        throw(
            ArgumentError(
                "`jac(u, p)` returned a `$(typeof(J))` that cannot be converted to the \
                 stored Jacobian type `$(typeof(J_stored))` (the type of `jac_prototype`, \
                 a dense `Matrix` if it is `nothing`). Pass a `jac_prototype` that is an \
                 `AbstractMatrix` or an `AbstractSciMLOperator` of the type `jac` returns."
            )
        )
    end
end

## Actually Compute the Jacobian
function (cache::JacobianCache)(u)
    ReactantCore.within_compile() || (cache.stats.njacs += 1)
    (; f, J, p) = cache
    if cache.di_extras isa BatchedJacobianPrep
        return batched_jacobian!(J, cache.di_extras, u, p)
    end
    if SciMLBase.isinplace(f)
        if SciMLBase.has_jac(f)
            f.jac(J, u, p)
        else
            DI.jacobian!(
                f, cache.fu, cache.J_destination, cache.di_extras, cache.autodiff, u,
                Constant(p)
            )
        end
        return J
    else
        if SciMLBase.has_jac(cache.f)
            cache.J = checked_jacobian(cache.J, f.jac(u, p))
        else
            cache.J = DI.jacobian(f, cache.di_extras, cache.autodiff, u, Constant(p))
        end
        return cache.J
    end
end

function (cache::JacobianCache{<:JacobianOperator})(u)
    return StatefulJacobianOperator(cache.J, u, cache.p)
end

function (cache::JacobianCache{<:AbstractSciMLOperator})(u)
    (; f, p) = cache
    if SciMLBase.has_jac(f) && f.jac !== update_coefficients!
        # A user-supplied analytic Jacobian that returns/updates an operator (e.g.
        # `jac(u, p)` returning a `MatrixOperator`). Mirror the concrete `has_jac` path.
        ReactantCore.within_compile() || (cache.stats.njacs += 1)
        if SciMLBase.isinplace(f)
            f.jac(cache.J, u, p)
        else
            cache.J = f.jac(u, p)
        end
    end
    # Otherwise the operator is used as-is, held fixed across the solve's Newton iterations
    # (as NLNewton holds `W` fixed). This covers a constant operator and the case where
    # SciMLBase auto-wired `f.jac = update_coefficients!` for an operator `jac_prototype`:
    # NonlinearSolve does not refresh it, since a `NonlinearProblem` has no time and its `p`
    # may be `NullParameters`. Its owner — e.g. the ODE integrator via `_update_nlsolvealg_W!`
    # — refreshes the operator's coefficients with the correct `t`/`gamma` between solves.
    return cache.J
end

struct BatchedJacobianPrep{D, S, P}
    directions::D
    output_workspace::S
    pushforward::P
end

jacobian_residual_args(f, fu) = SciMLBase.isinplace(f) ? (f, fu) : (f,)

needs_batched_forwarddiff(ad, u) = false
# ForwardDiff.jacobian seeds duals with scalar writes. Pushforwards seed them by broadcast.
needs_batched_forwarddiff(::Union{AutoForwardDiff, ADTypes.AutoPolyesterForwardDiff}, u) =
    !ArrayInterface.fast_scalar_indexing(u)

function jacobian_batch_width(
        ::Union{AutoForwardDiff{C}, ADTypes.AutoPolyesterForwardDiff{C}}, n
    ) where {C}
    return Val(min(C, max(1, n)))
end

function prepare_forwarddiff_batch end

function prepare_batched_jacobian(width::Val{B}, f, fu, autodiff, u) where {B}
    seeds = similar(u, eltype(u), B, B)
    seeds .= (1:B) .== transpose(1:B)
    directions = ntuple(b -> view(seeds, :, b), width)
    output_workspace = similar(fu, length(fu), B)
    pushforward = prepare_forwarddiff_batch(width, f, fu, autodiff, u)
    return BatchedJacobianPrep(directions, output_workspace, pushforward)
end

function batched_jacobian!(J, prep::BatchedJacobianPrep, u, p)
    (; directions, output_workspace, pushforward) = prep
    width = length(directions)
    n = length(u)
    m = size(J, 1)
    direct = typeof(J) === typeof(output_workspace)
    for start in 1:width:n
        cols = min(width, n - start + 1)
        columns = start:(start + cols - 1)
        if direct && cols == width
            pushforward(view(J, :, columns), u, columns, directions, p)
        else
            pushforward(output_workspace, u, columns, directions, p)
            copyto!(J, (start - 1) * m + 1, output_workspace, 1, cols * m)
        end
    end
    return J
end

# Sparse Automatic Differentiation
function construct_concrete_adtype(f::NonlinearFunction, ad::AbstractADType)
    return if f.sparsity === nothing
        if f.jac_prototype === nothing
            if SciMLBase.has_colorvec(f)
                @warn "`colorvec` is provided but `sparsity` and `jac_prototype` is not \
                       specified. `colorvec` will be ignored."
            end
            return ad # No sparse AD
        else
            if !sparse_or_structured_prototype(f.jac_prototype)
                if SciMLBase.has_colorvec(f)
                    @warn "`colorvec` is provided but `jac_prototype` is not a sparse \
                           or structured matrix. `colorvec` will be ignored."
                end
                return ad
            end
            coloring_algorithm = select_fastest_coloring_algorithm(f.jac_prototype, f, ad)
            coloring_algorithm === nothing && return ad
            return AutoSparse(
                ad;
                sparsity_detector = KnownJacobianSparsityDetector(f.jac_prototype),
                coloring_algorithm
            )
        end
    else
        if f.sparsity isa AbstractMatrix
            if f.jac_prototype !== f.sparsity
                if f.jac_prototype !== nothing &&
                        sparse_or_structured_prototype(f.jac_prototype)
                    throw(ArgumentError("`sparsity::AbstractMatrix` and a sparse or \
                                         structured `jac_prototype` cannot be both \
                                         provided. Pass only `jac_prototype`."))
                end
            end
            coloring_algorithm = select_fastest_coloring_algorithm(f.sparsity, f, ad)
            coloring_algorithm === nothing && return ad
            return AutoSparse(
                ad;
                sparsity_detector = KnownJacobianSparsityDetector(f.sparsity),
                coloring_algorithm
            )
        end

        @assert f.sparsity isa ADTypes.AbstractSparsityDetector
        sparsity_detector = f.sparsity
        if f.jac_prototype === nothing
            if SciMLBase.has_colorvec(f)
                @warn "`colorvec` is provided but `jac_prototype` is not specified. \
                       `colorvec` will be ignored."
            end
            coloring_algorithm = select_fastest_coloring_algorithm(nothing, f, ad)
            coloring_algorithm === nothing && return ad
            return AutoSparse(ad; sparsity_detector, coloring_algorithm)
        else
            if sparse_or_structured_prototype(f.jac_prototype)
                if !(sparsity_detector isa NoSparsityDetector)
                    @warn "`jac_prototype` is a sparse matrix but sparsity = $(f.sparsity) \
                           has also been specified. Ignoring sparsity field and using \
                           `jac_prototype` sparsity."
                end
                sparsity_detector = KnownJacobianSparsityDetector(f.jac_prototype)
            end
            coloring_algorithm = select_fastest_coloring_algorithm(f.jac_prototype, f, ad)
            coloring_algorithm === nothing && return ad
            return AutoSparse(ad; sparsity_detector, coloring_algorithm)
        end
    end
end

function construct_concrete_adtype(::NonlinearFunction, ad::AutoSparse)
    error(lazy"Specifying a sparse AD type for Nonlinear Problems was removed in v4. \
           Instead use the `sparsity`, `jac_prototype`, and `colorvec` to specify \
           the right sparsity pattern and coloring algorithm. Ignoring the sparsity \
           detection algorithm and coloring algorithm present in $(ad).")
end

function select_fastest_coloring_algorithm(
        prototype, f::NonlinearFunction, ad::AbstractADType
    )
    if !Utils.is_extension_loaded(Val(:SparseMatrixColorings))
        @warn "`SparseMatrixColorings` must be explicitly imported for sparse automatic \
               differentiation to work. Proceeding with Dense Automatic Differentiation."
        return nothing
    end
    return select_fastest_coloring_algorithm(Val(:SparseMatrixColorings), prototype, f, ad)
end

function sparse_or_structured_prototype(prototype::AbstractMatrix)
    return ArrayInterface.isstructured(prototype)
end
