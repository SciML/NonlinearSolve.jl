using NonlinearSolve
using NonlinearSolveBase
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

f(u, p) = u .* u .- p
jac(u, p) = reshape(2 .* u, :, 1) .* Float32[1 0; 0 1]
nonlinear_function = NonlinearFunction(f; jac)
autodiff_nonlinear_function = NonlinearFunction(f)

function solve_simple_broyden(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p), SimpleBroyden())
end

function solve_simple_klement(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p), SimpleKlement())
end

function solve_newton(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p), NewtonRaphson())
end

function solve_trust_region(u, p)
    return solve(NonlinearProblem(nonlinear_function, u, p), TrustRegion())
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
        NonlinearProblem(autodiff_nonlinear_function, u, p), TrustRegion()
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
compiled_klement = Reactant.@compile solve_simple_klement(u0, p0)
compiled_newton = Reactant.@compile solve_newton(u0, p0)
compiled_trust_region = Reactant.@compile solve_trust_region(u0, p0)
compiled_default = Reactant.@compile solve_default(u0, p0)
compiled_gauss_newton = Reactant.@compile solve_gauss_newton(u0, p0)

for (compiled, Alg) in (
        (compiled_broyden, SimpleBroyden), (compiled_klement, SimpleKlement),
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
        (compiled_default, nothing, false),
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
        NonlinearProblem(nonlinear_function, u, p), SimpleKlement(); maxiters = 1
    )
end

# Autodiff array Jacobians under `@compile` require an analytic `jac`: registered
# DifferentiationInterface cannot yet build array Jacobians on traced arrays
# (JuliaDiff/DifferentiationInterface.jl#1067). Throw before DI prepare so
# `@compile` fails loudly instead of hanging on scalar indexing.
@testset "Autodiff Jacobian under compile requires analytic jac: $name" for (solve_fn, name) in (
        (solve_autodiff_newton, :NewtonRaphson),
        (solve_autodiff_trust_region, :TrustRegion),
        (solve_autodiff_default, nothing),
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
    for (solve_fn, check_backend) in (
            (solve_scalar_newton, true),
            (solve_scalar_default, false),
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
    (:TrustRegion, NonlinearProblem, TrustRegion()),
    (:SmallRadiusTrustRegion, NonlinearProblem, TrustRegion(; initial_trust_radius = 0.05f0)),
    (:LevenbergMarquardt, NonlinearProblem, LevenbergMarquardt()),
    (
        :LevenbergMarquardtWithoutGeodesic,
        NonlinearProblem,
        LevenbergMarquardt(; disable_geodesic = Val(true)),
    ),
    (:PseudoTransient, NonlinearProblem, PseudoTransient()),
    (:SimpleNewtonRaphson, NonlinearProblem, SimpleNewtonRaphson()),
    (:SimpleTrustRegion, NonlinearProblem, SimpleTrustRegion()),
    (:SimpleBroyden, NonlinearProblem, SimpleBroyden()),
    (:SimpleKlement, NonlinearProblem, SimpleKlement()),
    (:SimpleLimitedMemoryBroydenDenseFallback, NonlinearProblem, SimpleLimitedMemoryBroyden()),
    (:SimpleHalley, NonlinearProblem, SimpleHalley()),
    (
        :FastShortcutNonlinearPolyalg,
        NonlinearProblem,
        FastShortcutNonlinearPolyalg(Float32; u0_len = 2),
    ),
    (
        :NonlinearSolvePolyAlgorithm,
        NonlinearProblem,
        NonlinearSolvePolyAlgorithm((NewtonRaphson(), TrustRegion())),
    ),
    (:DefaultNonlinearSolve, NonlinearProblem, nothing),
    (:GaussNewton, NonlinearLeastSquaresProblem, GaussNewton()),
    (:LeastSquaresTrustRegion, NonlinearLeastSquaresProblem, TrustRegion()),
    (
        :LeastSquaresLevenbergMarquardt,
        NonlinearLeastSquaresProblem,
        LevenbergMarquardt(),
    ),
    (:SimpleGaussNewton, NonlinearLeastSquaresProblem, SimpleGaussNewton()),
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

@testset "Moré runtime branches" begin
    solver = CompiledProblemSolve(
        NonlinearProblem, nonlinear_function,
        TrustRegion(; initial_trust_radius = 0.05f0)
    )
    compiled = Reactant.compile(solver, (u0, p0))
    for target in (1.0f0, 2.0f0, 10.0f0)
        sol = compiled(Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[target]))
        @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
        @test sol.retcode == ReturnCode.Success
        @test maximum(abs, Array(sol.resid)) ≤ 1.0f-5
    end
end

# Quasi-Newton families with runtime (non-constant) inputs, compared to host.
# DFSane is rejected under compile (see dedicated test below).
runtime_quasi_newton_cases = (
    (:Broyden, Broyden()),
    (:Klement, Klement()),
    (:LimitedMemoryBroyden, LimitedMemoryBroyden(; threshold = 2)),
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
        (
            :LimitedMemoryBroyden, LimitedMemoryBroyden(; threshold = 2),
            NonlinearFunction(f), ReturnCode.Unstable,
        ),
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

@testset "LimitedMemoryBroyden cube retcode matches host" begin
    fcube(u, p) = u .^ 3 .- p
    function dosolve_cube(u, p)
        return solve(
            NonlinearProblem(fcube, u, p), LimitedMemoryBroyden(; threshold = 2);
            maxiters = 50, abstol = 1.0f-5
        )
    end
    u_host = Float32[3, -2]
    p_host = Float32[2]
    sol_host = dosolve_cube(u_host, p_host)
    sol = Reactant.@jit dosolve_cube(Reactant.to_rarray(u_host), Reactant.to_rarray(p_host))
    @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
    @test sol.retcode == sol_host.retcode
end

@testset "Quasi-Newton max_resets under compile: $name" for (name, f, u0, alg) in (
        (
            :LimitedMemoryBroyden,
            (u, p) -> one.(u),
            Float32[1, 1],
            LimitedMemoryBroyden(; max_resets = 1, threshold = 2, alpha = Float32(2^27)),
        ),
        (
            :Klement,
            (u, p) -> one.(u),
            zeros(Float32, 2),
            Klement(; max_resets = 1, alpha = 1.0f0),
        ),
    )
    function dosolve_reset(u, p)
        return solve(NonlinearProblem(f, u, p), alg; maxiters = 50, abstol = 1.0f-5)
    end
    p_host = Float32[2]
    sol_host = dosolve_reset(u0, p_host)
    sol = Reactant.@jit dosolve_reset(Reactant.to_rarray(u0), Reactant.to_rarray(p_host))
    @test sol.retcode isa Reactant.ConcreteEnum{ReturnCode.T}
    @test sol.retcode == sol_host.retcode
    @test sol.retcode == ReturnCode.ConvergenceFailure
    @test Array(sol.resid) == sol_host.resid == Float32[1, 1]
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

@testset "Polyalgorithm store_original under compile" begin
    function polyrun(u, p)
        return solve(
            NonlinearProblem(nonlinear_function, u, p),
            NonlinearSolvePolyAlgorithm((NewtonRaphson(),); store_original = Val(true));
            maxiters = 50,
            alias = SciMLBase.NonlinearAliasSpecifier(alias_u0 = true)
        )
    end
    sol_host = polyrun(Float32[1, 1], Float32[2])
    @test !isnothing(sol_host.original)
    sol = Reactant.@jit polyrun(
        Reactant.to_rarray(Float32[1, 1]), Reactant.to_rarray(Float32[2])
    )
    @test Array(sol.u) ≈ Array(sol_host.u) rtol = 1.0f-4
    @test !isnothing(sol.original)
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
include("polyalgorithm_tests.jl")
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
