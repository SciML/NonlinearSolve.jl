using NonlinearSolve
using NonlinearSolveBase
using NonlinearSolveBase: Dogleg
using DifferentiationInterface
using Enzyme
using LinearAlgebra
using Reactant
using SciMLBase
using Test

include("tutorial_newton.jl")

function dealias_predicate(u, ::Val{scalar}) where {scalar}
    predicate = scalar ? sum(u) > 0 : u .> 0
    return NonlinearSolveBase.dealias_traced!(predicate)::typeof(predicate)
end

@testset "Dealiasing preserves Boolean types" begin
    u = Reactant.to_rarray(Float32[2, -1])
    @testset for scalar in (true, false)
        result = Reactant.@jit dealias_predicate(u, Val(scalar))
        @test (scalar ? Bool(result) : Array(result)) == (scalar ? true : [true, false])
    end
end

@testset "Dealiasing a Julia buffer of traced scalars" begin
    function scalar_buffer_sum(x)
        buf = Vector{typeof(x)}(undef, 2)
        buf[1] = buf[2] = x
        values = NonlinearSolveBase.dealias_traced!(buf)::typeof(buf)
        return values[1] + values[2]
    end
    result = Reactant.@jit scalar_buffer_sum(Reactant.ConcreteRNumber(3.0f0))
    @test Float32(result) == 6.0f0
end

mutable struct FrozenParam{A}
    const value::A
end

mutable struct FrozenCycle{A}
    const value::A
    next::Ref{FrozenCycle{A}}
end

@testset "Dealiasing preserves shared and cyclic const-field objects" begin
    function copy_cycle(value)
        node = FrozenCycle(value, Ref{FrozenCycle{typeof(value)}}())
        node.next[] = node
        link, a, b = NonlinearSolveBase.dealias_traced!((node.next, node, node))
        a.value .+= 1
        return a === b, a.next === link && link[] === a, node.next[] === node, b.value, node.value
    end
    shared, cycle, original_cycle, updated, original = Reactant.@jit copy_cycle(
        Reactant.to_rarray(Float32[2])
    )
    @test Bool(shared)
    @test Bool(cycle)
    @test Bool(original_cycle)
    @test Array(updated) == Float32[3]
    @test Array(original) == Float32[2]
end

mutable struct ConstLinkCycle{A}
    const value::A
    const next::Ref{ConstLinkCycle{A}}
end

@testset "Dealiasing a cyclic mutable root" begin
    function copy_cycle_root(value, Node)
        node = Node(value, Ref{Node{typeof(value)}}())
        node.next[] = node
        copied = NonlinearSolveBase.dealias_traced!(node)
        copied.value .+= 1
        return copied.next[] === copied, node.next[] === node, copied.value, node.value
    end
    @testset for Node in (FrozenCycle, ConstLinkCycle)
        cycle, original_cycle, updated, original = Reactant.@jit copy_cycle_root(
            Reactant.to_rarray(Float32[2]), Node
        )
        @test Bool(cycle)
        @test Bool(original_cycle)
        @test Array(updated) == Float32[3]
        @test Array(original) == Float32[2]
    end
end

@testset "Compiled Newton with a const parameter field" begin
    f(u, p) = u .- p.value
    jac(u, p) = Diagonal(one.(u))
    function solve_frozen(u, p)
        return solve(NonlinearProblem(NonlinearFunction(f; jac), u, p), NewtonRaphson())
    end
    u, target = Float32[1], Float32[2]
    p = FrozenParam(Reactant.to_rarray(target))
    field = p.value
    host = solve_frozen(u, FrozenParam(target))
    compiled = Reactant.@jit solve_frozen(Reactant.to_rarray(u), p)
    @test host.retcode == compiled.retcode == ReturnCode.Success
    @test Array(compiled.u) == host.u == Float32[2]
    @test Array(compiled.resid) == host.resid == Float32[0]
    @test p.value === field
    @test Array(p.value) == Float32[2]
end

mutable struct PartialParam{A}
    const value::A
    scratch
    PartialParam{A}(value) where {A} = new{A}(value)
end
PartialParam(value::A) where {A} = PartialParam{A}(value)

mutable struct CheckedPartialParam{A}
    const value::A
    scratch
    function CheckedPartialParam{A}(value) where {A}
        value[1] > 0 || throw(ArgumentError("value must be positive"))
        return new{A}(value)
    end
end
CheckedPartialParam(value::A) where {A} = CheckedPartialParam{A}(value)

mutable struct InitializedParam{A}
    const value::A
    scratch::Float32
    InitializedParam{A}(value) where {A} = new{A}(value, 0.0f0)
end
InitializedParam(value::A) where {A} = InitializedParam{A}(value)

@testset "Compiled Newton with an initialized mutable field: $scratch" for scratch in (0.0f0, 0.5f0)
    f(u, p) = u .- p.value .+ p.scratch
    jac(u, p) = Diagonal(one.(u))
    function solve_initialized(u, p)
        return solve(NonlinearProblem(NonlinearFunction(f; jac), u, p), NewtonRaphson())
    end
    u, target = Float32[1], Float32[2]
    host_p = InitializedParam(target)
    p = InitializedParam(Reactant.to_rarray(target))
    field = p.value
    host_p.scratch = p.scratch = scratch
    host = solve_initialized(u, host_p)
    @test host.retcode == ReturnCode.Success
    compiled = Reactant.@jit solve_initialized(Reactant.to_rarray(u), p)
    @test compiled.retcode == ReturnCode.Success
    @test Array(compiled.u) == host.u == Float32[2 - scratch]
    @test Array(compiled.resid) == host.resid == Float32[0]
    @test p.scratch == host_p.scratch == scratch
    @test p.value === field
    @test Array(p.value) == target == Float32[2]
end

mutable struct MutableBox{A}
    value::A
end

@testset "Compiled Newton with an undefined field in $Param" for Param in (PartialParam, CheckedPartialParam)
    f(u, p) = u .- p.value
    jac(u, p) = Diagonal(one.(u))
    function solve_partial(u, p)
        return solve(NonlinearProblem(NonlinearFunction(f; jac), u, p), NewtonRaphson())
    end
    u, target = Float32[1], Float32[2]
    host_p = Param(target)
    p = Param(Reactant.to_rarray(target))
    field = p.value
    @test !isdefined(host_p, :scratch)
    @test !isdefined(p, :scratch)
    host = solve_partial(u, host_p)
    compiled = Reactant.@jit solve_partial(Reactant.to_rarray(u), p)
    @test host.retcode == compiled.retcode == ReturnCode.Success
    @test Array(compiled.u) == host.u == Float32[2]
    @test Array(compiled.resid) == host.resid == Float32[0]
    @test !isdefined(compiled.prob.p, :scratch)
    @test !isdefined(p, :scratch)
    @test p.value === field
    @test Array(p.value) == Float32[2]
end

@testset "Dealiasing copies shared mutable boxes" begin
    function copy_box(x)
        box = MutableBox(x)
        a, b = NonlinearSolveBase.dealias_traced!((box, box))
        a.value .+= 1
        return a === b || a.value === b.value, a.value, b.value, box.value, x
    end
    shared, updated_a, updated_b, box_value, original = Reactant.@jit copy_box(
        Reactant.to_rarray(Float32[2])
    )
    @test !Bool(shared)
    @test Array(updated_a) == Float32[3]
    @test Array(updated_b) == Float32[2]
    @test Array(box_value) == Float32[2]
    @test Array(original) == Float32[2]
end

function copy_refs(value)
    scalar = Ref(value)
    indexed = Ref([value .+ 9, value], 2)
    a, b = NonlinearSolveBase.dealias_traced!((scalar, indexed))
    a_value, b_value = a[], b[]
    a_value .+= 1
    b_value .+= 2
    same_types = typeof(a) === typeof(scalar) && typeof(b) === typeof(indexed)
    return same_types, sum(a_value), sum(b_value), sum(scalar[]), sum(indexed[])
end

@testset "Dealiasing scalar and indexed references" begin
    value = Reactant.to_rarray(Float32[2])
    same_types, a, b, scalar, indexed = Reactant.@jit copy_refs(value)
    @test Bool(same_types)
    @test Float32(a) == 3.0f0
    @test Float32(b) == 4.0f0
    @test Float32(scalar) == Float32(indexed) == 2.0f0
    @test Array(value) == Float32[2]
end

mutable struct TargetKey
    id::Int
end

@testset "Compiled Newton preserves shared host parameter identity: shared = $shared" for shared in (true, false)
    f_tag(u, p) = u .- (p.a === p.b ? p.target : p.target .+ 8.0f0)
    jac_tag(u, p) = Diagonal(one.(u))
    function tagged_solve(u, target, ::Val{is_shared}) where {is_shared}
        key = TargetKey(1)
        p = (; a = key, b = is_shared ? key : TargetKey(1), target)
        prob = NonlinearProblem(NonlinearFunction{false}(f_tag; jac = jac_tag), u, p)
        sol = solve(prob, NewtonRaphson(; jacobian_reuse = false))
        return sol.u, sol.resid, sol.retcode, f_tag(sol.u, p)
    end
    u, target = Float32[1], Float32[2]
    host_u, host_resid, host_code, host_fresh = tagged_solve(u, target, Val(shared))
    comp_u, comp_resid, comp_code, comp_fresh = Reactant.@jit tagged_solve(
        Reactant.to_rarray(u), Reactant.to_rarray(target), Val(shared)
    )
    @test host_code == comp_code == ReturnCode.Success
    @test Array(comp_u) == host_u == (shared ? Float32[2] : Float32[10])
    @test Array(comp_resid) == host_resid == Float32[0]
    @test Array(comp_fresh) == host_fresh == Float32[0]
end

const HOST_NODE_CONSTRUCTIONS = Ref(0)

mutable struct CountedHostNode
    left::Union{Nothing, CountedHostNode}
    right::Union{Nothing, CountedHostNode}
    function CountedHostNode(left, right)
        HOST_NODE_CONSTRUCTIONS[] += 1
        return new(left, right)
    end
end

@testset "Dealiasing retains shared host graphs without constructing copies" begin
    function build_host_dag(depth)
        node = CountedHostNode(nothing, nothing)
        for _ in 1:depth
            node = CountedHostNode(node, node)
        end
        return node
    end
    function copy_host_dag(node, u)
        copied_node, copied_u = NonlinearSolveBase.dealias_traced!((node, u))
        copied_u .+= 1
        return copied_node === node, copied_node.left === copied_node.right,
            HOST_NODE_CONSTRUCTIONS[], copied_u, u
    end
    dag = build_host_dag(16)
    HOST_NODE_CONSTRUCTIONS[] = 0
    same_root, same_children, constructions, updated, original = Reactant.@jit copy_host_dag(
        dag, Reactant.to_rarray(Float32[2])
    )
    @test Bool(same_root)
    @test Bool(same_children)
    @test Int(constructions) == 0
    @test Array(updated) == Float32[3]
    @test Array(original) == Float32[2]
end

mutable struct LinkNode
    next::Any
    value::Any
end

@testset "Dealiasing handles host-only and mixed cycles" begin
    function copy_host_cycle(u)
        a = LinkNode(nothing, 1)
        b = LinkNode(a, 2)
        a.next = b
        ca, cb, cu = NonlinearSolveBase.dealias_traced!((a, b, u))
        cu .+= 1
        return ca === a, cb === b, cu, u
    end
    function copy_mixed_cycle(u)
        a = LinkNode(nothing, u)
        b = LinkNode(a, nothing)
        a.next = b
        cb, ca = NonlinearSolveBase.dealias_traced!((b, a))
        ca.value .+= 1
        return cb !== b, ca !== a, cb.next === ca && ca.next === cb,
            a.next === b && b.next === a, ca.value, a.value
    end
    same_a, same_b, cu, orig_u = Reactant.@jit copy_host_cycle(Reactant.to_rarray(Float32[2]))
    @test Bool(same_a)
    @test Bool(same_b)
    @test Array(cu) == Float32[3]
    @test Array(orig_u) == Float32[2]

    diff_b, diff_a, copied_link, orig_link, updated, original = Reactant.@jit copy_mixed_cycle(
        Reactant.to_rarray(Float32[2])
    )
    @test Bool(diff_b)
    @test Bool(diff_a)
    @test Bool(copied_link)
    @test Bool(orig_link)
    @test Array(updated) == Float32[3]
    @test Array(original) == Float32[2]
end

f(u, p) = u .* u .- p
jac(u, p) = reshape(2 .* u, :, 1) .* Float32[1 0; 0 1]
nonlinear_function = NonlinearFunction(f; jac)
autodiff_nonlinear_function = NonlinearFunction(f)

function solve_simple_broyden(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p), SimpleBroyden())
end


function solve_newton(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p), NewtonRaphson())
end

function solve_trust_region(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p), TrustRegion(; subproblem = Dogleg()))
end

function solve_default(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p))
end

function solve_gauss_newton(u, p)
    return solve(
        NonlinearLeastSquaresProblem(nonlinear_function, u, p), GaussNewton()
    )
end

function solve_autodiff_newton(u, p)
    return solve(
        NonlinearProblem(autodiff_nonlinear_function, u, p), NewtonRaphson()
    )
end

function solve_autodiff_trust_region(u, p)
    return solve(
        NonlinearProblem(autodiff_nonlinear_function, u, p), TrustRegion(; subproblem = Dogleg())
    )
end

function solve_autodiff_default(u, p)
    return solve(NonlinearProblem(autodiff_nonlinear_function, u, p))
end

function solve_autodiff_gauss_newton(u, p)
    return solve(
        NonlinearLeastSquaresProblem(autodiff_nonlinear_function, u, p),
        GaussNewton()
    )
end

u0 = Reactant.to_rarray(Float32[1, 1])
p0 = Reactant.to_rarray(Float32[2])
compiled_broyden = Reactant.@compile solve_simple_broyden(u0, p0)
compiled_newton = Reactant.@compile solve_newton(u0, p0)
compiled_trust_region = Reactant.@compile solve_trust_region(u0, p0)
compiled_gauss_newton = Reactant.@compile solve_gauss_newton(u0, p0)

for (compiled, Alg) in (
        (compiled_broyden, SimpleBroyden),
    )
    sol = compiled(
        Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[2])
    )
    sol_far = compiled(
        Reactant.to_rarray(Float32[10, 10]), Reactant.to_rarray(Float32[2])
    )

    @test sol.u isa Reactant.ConcreteRArray
    @test Array(sol.u) ≈ fill(sqrt(2.0f0), 2)
    @test maximum(abs, Array(sol.resid)) ≤ 1.0f-5
    @test sol.retcode == ReturnCode.Success
    @test SciMLBase.successful_retcode(sol)
    @test sol.alg isa Alg
    @test sol.prob isa SciMLBase.AbstractNonlinearProblem
    @test sol.stats === nothing

    @test Array(sol_far.u) ≈ fill(sqrt(2.0f0), 2)
    @test sol_far.retcode == ReturnCode.Success
end

# Analytical-Jacobian compiles (no DifferentiationInterface Jacobian path).
# A polyalgorithm's members keep `autodiff = nothing`; the backend is chosen when each
# member is solved, so the choice is only visible on a directly solved algorithm.
for (compiled, name, uses_enzyme) in (
        (compiled_newton, :NewtonRaphson, false),
        (compiled_trust_region, :TrustRegion, false),
        (compiled_gauss_newton, :GaussNewton, false),
    )
    sol = compiled(
        Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[2])
    )
    @test sol.u isa Reactant.ConcreteRArray
    @test Array(sol.u) ≈ fill(sqrt(2.0f0), 2)
    @test maximum(abs, Array(sol.resid)) ≤ 1.0f-5
    @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
    @test sol.retcode == ReturnCode.Success
    @test SciMLBase.successful_retcode(sol)
    if name === nothing
        @test sol.alg isa NonlinearSolvePolyAlgorithm
    else
        @test sol.alg.name === name
    end
    @test sol.prob isa SciMLBase.AbstractNonlinearProblem
    @test sol.stats === nothing
end

sol_converged = compiled_broyden(
    Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[1])
)
@test sol_converged.retcode == ReturnCode.Success
@test Array(sol_converged.u) == Float32[1, 1]

function solve_one_step(u, p)
    return solve(
        NonlinearProblem(nonlinear_function, u, p), SimpleBroyden(); maxiters = 1
    )
end

# Autodiff array Jacobians under `@compile` require an analytic `jac`: registered
# DifferentiationInterface cannot yet build array Jacobians on traced arrays
# (JuliaDiff/DifferentiationInterface.jl#1067). Throw before DI prepare so
# `@compile` fails loudly instead of hanging on scalar indexing.
@testset "Autodiff Jacobian under compile requires analytic jac: $name" for (solve_fn, name) in (
        (solve_autodiff_newton, :NewtonRaphson),
        (solve_autodiff_trust_region, :TrustRegion),
        (solve_autodiff_gauss_newton, :GaussNewton),
    )
    err = try
        Reactant.@compile solve_fn(u0, p0)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("analytic", sprint(showerror, err))
    @test occursin("DifferentiationInterface", sprint(showerror, err))
    @test occursin("Krylov", sprint(showerror, err))
end

@testset "Broyden true_jacobian without analytic jac under compile" begin
    function solve_broyden_true_jac_no_analytic(u, p)
        return solve(
            NonlinearProblem(NonlinearFunction(f), u, p),
            Broyden(; init_jacobian = Val(:true_jacobian))
        )
    end
    err = try
        Reactant.@compile solve_broyden_true_jac_no_analytic(u0, p0)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("analytic", sprint(showerror, err))
end

# Scalar AD derivatives under Reactant compile use DI.derivative (not the array
# Jacobian path) and select AutoForwardFromPrimitive(AutoEnzyme Forward).
fs(u, p) = u * u - p
function solve_scalar_newton(u, p)
    return solve(NonlinearProblem(NonlinearFunction(fs), u, p), NewtonRaphson())
end
function solve_scalar_default(u, p)
    return solve(NonlinearProblem(NonlinearFunction(fs), u, p))
end

@testset "Scalar autodiff Newton / default under compile match host" begin
    u_host = 1.0f0
    p_host = 2.0f0
    ru = Reactant.ConcreteRNumber(u_host)
    rp = Reactant.ConcreteRNumber(p_host)
    @test_throws ArgumentError Reactant.@compile solve_scalar_default(ru, rp)
    for (solve_fn, check_backend) in (
            (solve_scalar_newton, true),
        )
        sol_host = solve_fn(u_host, p_host)
        compiled = Reactant.@compile solve_fn(ru, rp)
        sol = compiled(Reactant.ConcreteRNumber(u_host), Reactant.ConcreteRNumber(p_host))
        @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
        @test sol.retcode == ReturnCode.Success
        @test sol.retcode == sol_host.retcode
        @test Float32(sol.u) ≈ Float32(sol_host.u) rtol = 1.0f-5
        if check_backend
            @test sol.alg.autodiff isa DifferentiationInterface.AutoForwardFromPrimitive
        else
            u = Float32(sol.u)
            @test abs(u * u - p_host) < 1.0f-6
        end
    end
end


function solve_newton_one_step(u, p)
    return solve(
        NonlinearProblem(nonlinear_function, u, p), NewtonRaphson(); maxiters = 1
    )
end

sol_maxiters = Reactant.@jit solve_one_step(
    Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[2])
)
@test sol_maxiters.retcode == ReturnCode.MaxIters
@test !SciMLBase.successful_retcode(sol_maxiters)

sol_newton_maxiters = Reactant.@jit solve_newton_one_step(
    Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[2])
)
@test sol_newton_maxiters.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
@test sol_newton_maxiters.retcode == ReturnCode.MaxIters
@test !SciMLBase.successful_retcode(sol_newton_maxiters)

struct CompiledProblemSolve{P, F, A}
    problem_type::P
    f::F
    alg::A
end

function (s::CompiledProblemSolve)(u, p)
    prob = s.problem_type(s.f, u, p)
    return s.alg === nothing ? solve(prob; abstol = 1.0f-5) :
        solve(prob, s.alg; abstol = 1.0f-5)
end

# Not compiled here: the least-squares polyalgorithms (and the default least-squares solve)
# contain a member with a line search, whose initialization calls `norm(x, Inf)`, which
# Reactant's overload scalar-indexes; `RobustMultiNewton` contains trust-region schemes whose
# vector-Jacobian products need a reverse-mode pullback, which DifferentiationInterface's
# Enzyme backend does not route through Reactant.
reactant_solver_cases = (
    (:NewtonRaphson, NonlinearProblem, NewtonRaphson()),
    (:TrustRegion, NonlinearProblem, TrustRegion(; subproblem = Dogleg())),
    (
        :SmallRadiusTrustRegion,
        NonlinearProblem,
        TrustRegion(; subproblem = Dogleg(), initial_trust_radius = 0.05f0),
    ),
    (:SimpleNewtonRaphson, NonlinearProblem, SimpleNewtonRaphson()),
    (:SimpleTrustRegion, NonlinearProblem, SimpleTrustRegion()),
    (:SimpleBroyden, NonlinearProblem, SimpleBroyden()),
    (:SimpleGaussNewton, NonlinearLeastSquaresProblem, SimpleGaussNewton()),
    (:GaussNewton, NonlinearLeastSquaresProblem, GaussNewton()),
    (:LeastSquaresTrustRegion, NonlinearLeastSquaresProblem, TrustRegion(; subproblem = Dogleg())),
)

@testset "Analytical Jacobian: $name" for (name, problem_type, alg) in reactant_solver_cases
    compiled = Reactant.compile(
        CompiledProblemSolve(problem_type, nonlinear_function, alg), (u0, p0)
    )
    sol = compiled(
        Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[2])
    )
    @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
    @test sol.retcode == ReturnCode.Success
    @test Array(sol.u) ≈ fill(sqrt(2.0f0), 2)
    @test maximum(abs, Array(sol.resid)) ≤ 1.0f-5
end

@testset "SimpleTrustRegion rejects the first trial" begin
    function solve_rejected(u, p)
        f(u, p) = u .^ 2 .- p
        jac(u, p) = reshape(2 .* u, 1, 1)
        prob = NonlinearProblem(NonlinearFunction(f; jac), u, p)
        alg = SimpleTrustRegion(; initial_trust_radius = 5.0f0, max_trust_radius = 100.0f0)
        return solve(prob, alg; abstol = 1.0f-6, maxiters = 40)
    end
    sol = Reactant.@jit solve_rejected(Reactant.to_rarray(Float32[0.5]), Reactant.to_rarray(Float32[2]))
    @test sol.retcode == ReturnCode.Success
    @test only(Array(sol.u)) ≈ sqrt(2.0f0)
end

@testset "Deferred algorithms are rejected under compile: $name" for (name, alg) in (
        (:DefaultTrustRegionMore, TrustRegion()),
        (:LevenbergMarquardt, LevenbergMarquardt()),
        (:PseudoTransient, PseudoTransient()),
        (:Klement, Klement()),
        (:LimitedMemoryBroyden, LimitedMemoryBroyden(; threshold = 2)),
        (:SimpleHalley, SimpleHalley()),
        (:SimpleKlement, SimpleKlement()),
        (:SimpleLimitedMemoryBroyden, SimpleLimitedMemoryBroyden()),
        (:NonlinearSolvePolyAlgorithm, NonlinearSolvePolyAlgorithm((NewtonRaphson(),))),
        (:DefaultSolve, nothing),
    )
    solver = CompiledProblemSolve(NonlinearProblem, nonlinear_function, alg)
    @test_throws ArgumentError Reactant.@compile solver(u0, p0)
end

# Quasi-Newton families with runtime (non-constant) inputs, compared to host.
# DFSane is rejected under compile (see dedicated test below).
runtime_quasi_newton_cases = (
    (:Broyden, Broyden()),
)

@testset "Runtime inputs: $name" for (name, alg) in runtime_quasi_newton_cases
    function dosolve(u, p)
        return solve(NonlinearProblem(f, u, p), alg; maxiters = 50, abstol = 1.0f-5)
    end
    u_host = Float32[1, 1]
    p_host = Float32[2]
    sol_host = dosolve(u_host, p_host)
    sol = Reactant.@jit dosolve(Reactant.to_rarray(u_host), Reactant.to_rarray(p_host))
    @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
    @test sol.retcode == ReturnCode.Success
    @test Array(sol.u) ≈ Array(sol_host.u) rtol = 1.0f-3
    @test maximum(abs, Array(sol.resid)) ≤ 1.0f-4
end

@testset "DFSane is rejected under compile" begin
    function dosolve_dfsane(u, p)
        return solve(NonlinearProblem(f, u, p), DFSane(); maxiters = 50, abstol = 1.0f-5)
    end
    err = try
        Reactant.@jit dosolve_dfsane(
            Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[2])
        )
        nothing
    catch e
        e
    end
    @test err isa Exception
    @test occursin("DFSane", sprint(showerror, err))
    @test occursin("line search", sprint(showerror, err))
end

# Non-finite residual must not report Success (Reactant `maximum` drops NaN).
# Newton needs an analytic `jac` under compile (AD Jacobians throw; see DI#1067).
# Newton reaches the residual through a dense linear solve, which fails on the
# non-finite right-hand side on both paths; the quasi-Newton methods update directly
# and stop on the non-finite residual.
@testset "NaN residual retcode: $name" for (name, alg, nf, expected) in (
        (
            :NewtonRaphson, NewtonRaphson(), nonlinear_function,
            ReturnCode.InternalLinearSolveFailed,
        ),
        (:Broyden, Broyden(), NonlinearFunction(f), ReturnCode.Unstable),
    )
    function dosolve_nan(u, p)
        return solve(NonlinearProblem(nf, u, p), alg; maxiters = 50, abstol = 1.0f-5)
    end
    u_host = Float32[1, 1]
    p_host = Float32[NaN]
    sol_host = dosolve_nan(u_host, p_host)
    sol = Reactant.@jit dosolve_nan(Reactant.to_rarray(u_host), Reactant.to_rarray(p_host))
    @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
    @test sol.retcode == sol_host.retcode == expected
    @test Array(sol.u) == sol_host.u
    @test all(isfinite, Array(sol.u))
end

# Store-inverse Broyden inverts the initial Jacobian on the first compiled step.
# true_jacobian cases supply an analytic `jac` because AD array Jacobians under
# compile throw (JuliaDiff/DifferentiationInterface.jl#1067).
@testset "Broyden first-step inverse under compile: $pname $aname" for (
        pname, f, jac, u0, aname, alg,
    ) in (
        (
            :cube, (u, p) -> u .^ 3 .- p, (u, p) -> diagm(0 => 3 .* u .^ 2),
            Float32[3, -2], :dense, Broyden(),
        ),
        (
            :cube, (u, p) -> u .^ 3 .- p, (u, p) -> diagm(0 => 3 .* u .^ 2),
            Float32[3, -2], :diagonal, Broyden(; update_rule = Val(:diagonal)),
        ),
        (
            :cube, (u, p) -> u .^ 3 .- p, (u, p) -> diagm(0 => 3 .* u .^ 2),
            Float32[3, -2], :true_jacobian,
            Broyden(; init_jacobian = Val(:true_jacobian)),
        ),
        (
            :exp, (u, p) -> exp.(u) .- p, (u, p) -> diagm(0 => exp.(u)),
            Float32[3, 4], :dense, Broyden(),
        ),
        (
            :exp, (u, p) -> exp.(u) .- p, (u, p) -> diagm(0 => exp.(u)),
            Float32[3, 4], :diagonal, Broyden(; update_rule = Val(:diagonal)),
        ),
        (
            :exp, (u, p) -> exp.(u) .- p, (u, p) -> diagm(0 => exp.(u)),
            Float32[3, 4], :true_jacobian,
            Broyden(; init_jacobian = Val(:true_jacobian)),
        ),
    )
    nf = aname === :true_jacobian ? NonlinearFunction(f; jac) : NonlinearFunction(f)
    maxiters = aname === :diagonal ? 1 : 50
    function dosolve_broyden(u, p)
        return solve(
            NonlinearProblem(nf, u, p), alg;
            maxiters = maxiters, abstol = 1.0f-5,
            termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)),
        )
    end
    p_host = Float32[2]
    sol_host = dosolve_broyden(u0, p_host)
    sol = Reactant.@jit dosolve_broyden(Reactant.to_rarray(u0), Reactant.to_rarray(p_host))
    @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
    @test sol.retcode == sol_host.retcode
    @test Array(sol.u) ≈ Array(sol_host.u) rtol = 1.0f-3
end

# Coupled analytic Jacobian: elementwise reciprocals of J are not J⁻¹, so the first
# store-inverse Broyden step under compile has to come from a real matrix solve.
@testset "Broyden true_jacobian coupled Jacobian under compile: maxiters = $maxiters" for maxiters in (1, 50)
    A = Float32[2 1; 1 3]
    f(u, p) = A * u .+ u .^ 3 ./ 10 .- p
    jac(u, p) = A .+ diagm(0 => 3 .* u .^ 2 ./ 10)
    nf = NonlinearFunction(f; jac)
    function dosolve_coupled(u, p)
        return solve(
            NonlinearProblem(nf, u, p), Broyden(; init_jacobian = Val(:true_jacobian));
            maxiters = maxiters, abstol = 1.0f-5,
            termination_condition = AbsNormTerminationMode(Base.Fix1(maximum, abs)),
        )
    end
    u0, p = Float32[1, 1], Float32[1, 2]
    sol_host = dosolve_coupled(u0, p)
    sol = Reactant.@jit dosolve_coupled(Reactant.to_rarray(u0), Reactant.to_rarray(p))
    @test sol.retcode == sol_host.retcode
    @test Array(sol.u) ≈ Array(sol_host.u) rtol = 1.0f-3
end

@testset "Box bounds require the host transformation" begin
    function bounded_broyden(u)
        prob = NonlinearProblem((x, p) -> x .- 2, u; lb = zero.(u), ub = 4 .* one.(u))
        return solve(prob, Broyden())
    end
    u = Float32[1]
    @test bounded_broyden(u).u ≈ Float32[2]
    err = try
        Reactant.@compile bounded_broyden(Reactant.to_rarray(u))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("box-bounds transformation", sprint(showerror, err))
end

include("first_order_tests.jl")
include("linear_tests.jl")
include("diagonal_tests.jl")
include("termination_tests.jl")
include("simple_tests.jl")

@testset "Dealiasing a Julia buffer of traced arrays" begin
    function update_first(u)
        values = NonlinearSolveBase.dealias_traced!([u, u])
        values[1] .+= 1
        return values[1], values[2]
    end
    u = Float32[-0.0, 1]
    first, second = Reactant.@jit update_first(Reactant.to_rarray(u))
    @test Array(first) == u .+ 1
    @test Array(second) == u
end
