using SciMLTesting, NonlinearSolveBase, Test
using NonlinearSolveBase: AbstractNonlinearProblem, NonlinearProblem, SciMLBase
import ForwardDiff, SparseArrays

@testset "ForwardDiff interception API" begin
    @static if VERSION >= v"1.11"
        for name in (:forwarddiff_solve, :forwarddiff_init)
            @test Base.ispublic(NonlinearSolveBase.InternalAPI, name)
        end
    end
    run_api_docs(
        NonlinearSolveBase.InternalAPI;
        docs_src = joinpath(@__DIR__, "../../../../docs/src"),
    )
end


run_qa(
    NonlinearSolveBase;
    aqua_kwargs = (;
        stale_deps = (; ignore = [:TimerOutputs]),
        piracies = (;
            treat_as_own = [
                AbstractNonlinearProblem, NonlinearProblem, SciMLBase.HomotopyProblem,
            ],
        ),
        ambiguities = (; recursive = false),
    ),
    ei_kwargs = (;
        # SciMLLogging preset names reached only through the @verbosity_specifier macro
        # expansion (None/Minimal/Standard/Detailed/All as bare constructors in
        # src/verbosity.jl + AbstractVerbositySpecifier/MessageLevel in the docstring +
        # supertype). ExplicitImports cannot see through the macro, so they look stale;
        # removing the imports would break precompile (the macro body resolves them in
        # NonlinearSolveBase's scope).
        no_stale_explicit_imports = (;
            ignore = (
                :AbstractVerbositySpecifier, :All, :MessageLevel, :Minimal, :Standard,
            ),
        ),
        # Still non-public in their owning packages (the ForwardDiff / SparseArrays
        # extensions reach those packages' internals + NonlinearSolveBase's own internal
        # API; the main module reaches Base/Core/LinearAlgebra/FunctionWrappers internals).
        # __init / __solve / has_initialization_data dropped here: now public in SciMLBase.
        #   SciMLBase: ChainRulesOriginator, DAEInitializationAlgorithm, EnzymeOriginator,
        #     NonConcreteEltypeError, NonNumberEltypeError, OverrideInitData, Void,
        #     get_root_indp, has_colorvec,
        #     isdualtype, set_mooncakeoriginator_if_mooncake, specialization
        #   ForwardDiff: AbstractConfig (skip preallocated scratch buffers in `p`),
        #     Dual, Partials, Tag, can_dual, derivative, gradient,
        #     jacobian, partials, pickchunksize, value
        #   ForwardDiff.Chunk is documented and computes the configured default batch width.
        #   Base: ReshapedArray, add_sum
        #   Core(.Compiler): Compiler, SimpleVector (`Core.svec` Dual containers), return_type
        #   LinearAlgebra: inv!
        #   FunctionWrappers: FunctionWrapper
        #   NonlinearSolveBase(.Utils/.InternalAPI): additional_incompatible_backend_check,
        #     condition_number, get_raw_f, get_u, linsolve_workspace,
        #     is_extension_loaded, make_sparse, maybe_symmetric, init_similar_array!!,
        #     implicit_sensitivity_solve, needs_bounds_transform, nlls_generate_vjp_function, nodual_value,
        #     nonlinearsolve_∂f_∂p, nonlinearsolve_∂f_∂u, reinit!, restructure,
        #     NonlinearSolveDefaultInit, NonlinearSolvePolyAlgorithmCache, run_initialization!, safe_reshape, safe_similar, sparse_or_structured_prototype, structural_sparse
        all_qualified_accesses_are_public = (;
            ignore = (
                :ChainRulesOriginator, :DAEInitializationAlgorithm, :EnzymeOriginator,
                :NonConcreteEltypeError, :NonNumberEltypeError, :OverrideInitData, :Void,
                :get_root_indp, :has_colorvec, :isdualtype,
                :set_mooncakeoriginator_if_mooncake, :specialization,
                :AbstractConfig, :Chunk, :Dual, :Partials, :Tag, :can_dual,
                :derivative, :gradient, :jacobian,
                :partials, :pickchunksize, :value, :ReshapedArray, :add_sum, :Compiler, :SimpleVector, :return_type, :inv!,
                :FunctionWrapper, :additional_incompatible_backend_check, :condition_number,
                :get_raw_f, :get_u, :linsolve_workspace, :is_extension_loaded,
                :make_sparse, :init_similar_array!!,
                :maybe_symmetric, :implicit_sensitivity_solve, :needs_bounds_transform, :nlls_generate_vjp_function,
                :nodual_value,
                Symbol("nonlinearsolve_∂f_∂p"), Symbol("nonlinearsolve_∂f_∂u"),
                :reinit!, :restructure, :safe_reshape, :safe_similar,
                :NonlinearSolveDefaultInit, :NonlinearSolvePolyAlgorithmCache, :run_initialization!,
                :sparse_or_structured_prototype, :structural_sparse,
            ),
        ),
        # Still non-public in their owning packages. AbstractODEIntegrator / __init /
        # __solve dropped here: now public in SciMLBase.
        #   SciMLBase: ImmutableNonlinearProblem, KeywordArgError, NoDefaultAlgorithmError,
        #     NonSolverError, _concrete_solve_adjoint, _concrete_solve_forward, checkkwargs,
        #     extract_alg, get_concrete_p, get_concrete_u0, get_root_indp, has_kwargs,
        #     promote_u0, wrap_sol
        #   ForwardDiff: Dual, pickchunksize;  SparseArrays: AbstractSparseMatrixCSC
        #   StaticArraysCore: StaticArray
        #   NonlinearSolveBase (own internal): NonlinearSolveForwardDiffCache,
        #     NonlinearSolveTag, Utils, is_fw_wrapped, jacobian_batch_width, prepare_forwarddiff_batch,
        #     standardize_forwarddiff_tag, wrapfun_iip
        all_explicit_imports_are_public = (;
            ignore = (
                :ImmutableNonlinearProblem, :KeywordArgError,
                :NoDefaultAlgorithmError, :NonSolverError,
                :_concrete_solve_adjoint, :_concrete_solve_forward, :checkkwargs,
                :extract_alg, :get_concrete_p, :get_concrete_u0, :get_root_indp, :has_kwargs,
                :promote_u0, :wrap_sol, :Dual, :pickchunksize,
                :AbstractSparseMatrixCSC, :StaticArray, :NonlinearSolveForwardDiffCache,
                :NonlinearSolveTag, :Utils, :is_fw_wrapped, :standardize_forwarddiff_tag,
                :jacobian_batch_width, :prepare_forwarddiff_batch, :wrapfun_iip,
            ),
        ),
    ),
)
