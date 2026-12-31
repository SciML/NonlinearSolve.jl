module NonlinearSolveBaseForwardDiffExt

using ADTypes: ADTypes, AutoForwardDiff, AutoPolyesterForwardDiff
using ArrayInterface: ArrayInterface
using CommonSolve: CommonSolve, solve, solve!, init
using DifferentiationInterface: DifferentiationInterface
using FastClosures: @closure
using ForwardDiff: ForwardDiff, Dual, pickchunksize
using FunctionWrappers: FunctionWrappers
import FunctionWrappersWrappers
using SciMLBase: SciMLBase, AbstractNonlinearProblem, IntervalNonlinearFunction,
    IntervalNonlinearProblem, NonlinearProblem, NonlinearLeastSquaresProblem,
    ImmutableNonlinearProblem, remake, extract_alg, has_kwargs
using SciMLStructures: SciMLStructures
using Accessors: @set
using StaticArraysCore: StaticArray

using LinearAlgebra: LinearAlgebra, dot, norm
using NonlinearSolveBase: NonlinearSolveBase, Utils, InternalAPI,
    NonlinearSolvePolyAlgorithm, NonlinearSolveForwardDiffCache,
    NonlinearSolveTag, is_fw_wrapped

import NonlinearSolveBase: wrapfun_iip, standardize_forwarddiff_tag, jacobian_batch_width,
    prepare_forwarddiff_batch

include("forwarddiff/dual_utils.jl")
include("forwarddiff/mapping.jl")
include("forwarddiff/sensitivity.jl")
include("forwarddiff/lifting.jl")
include("forwarddiff/interval.jl")
include("forwarddiff/solve_init.jl")

end
