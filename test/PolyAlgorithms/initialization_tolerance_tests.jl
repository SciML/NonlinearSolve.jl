using ForwardDiff, NonlinearSolve, NonlinearSolveBase, SciMLBase

# The auxiliary initialization problem has a residual floor of 1e-10 (a stand-in for
# round-off in a stiff algebraic constraint): it cannot meet the default tolerance, but
# it does meet the `abstol = 1e-8` passed to `solve`. Initialization must use the
# tolerances given to `solve`, whichever path runs it: a solver cache, the one-shot
# polyalgorithm `solve` (which initializes on the problem before any cache exists), the
# bounds transform, or the multistart wrapper.
floor_residual(u, p) = u .- 0.75 .+ ifelse.(u .> 0.75, 1.0e-10, -1.0e-10)

function floor_initdata(; bounded = false, u0map = sol -> sol.u)
    initprob = bounded ?
        NonlinearProblem(floor_residual, [0.5]; lb = 0.0, ub = 1.0) :
        NonlinearProblem(floor_residual, [0.5])
    return SciMLBase.OverrideInitData(initprob, nothing, u0map, (_, sol) -> sol.u[1])
end

const TOL = (; abstol = 1.0e-8, reltol = 1.0e-8)

@testset "Initialization uses the solve tolerances" begin
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = floor_initdata())
    prob = NonlinearProblem(nf, [0.1], 0.0)

    # Control: the floor is above the default tolerance.
    @test solve(prob, FastShortcutNonlinearPolyalg()).retcode == ReturnCode.InitialFailure

    algs = (
        "default" => (), "FastShortcutNonlinearPolyalg" => (FastShortcutNonlinearPolyalg(),),
        "RobustMultiNewton" => (RobustMultiNewton(),), "NewtonRaphson" => (NewtonRaphson(),),
    )
    for (name, args) in algs
        @testset "$name, cached = $cached" for cached in (false, true)
            sol = cached ? solve!(init(prob, args...; TOL...)) : solve(prob, args...; TOL...)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ [0.75]
        end
    end

    # A `SteadyStateProblem` is solved as the `NonlinearProblem` it converts to.
    ss = SteadyStateProblem(
        ODEFunction((u, p, t) -> p .- u; initialization_data = floor_initdata()), [0.1], 0.0
    )
    for alg in (FastShortcutNonlinearPolyalg(), RobustMultiNewton())
        sol = solve(ss, alg; TOL...)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.75]
    end
end

@testset "Bounded initialization uses the solve tolerances" begin
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = floor_initdata(bounded = true))
    prob = NonlinearProblem(nf, [0.1], 0.0; lb = 0.0, ub = 1.0)

    @test solve(prob, FastShortcutBoundedPolyalg()).retcode == ReturnCode.InitialFailure

    # Default (multistart over the bounded polyalgorithm) and the bounded polyalgorithm.
    algs = ("default" => (), "FastShortcutBoundedPolyalg" => (FastShortcutBoundedPolyalg(),))
    for (name, args) in algs
        @testset "$name, cached = $cached" for cached in (false, true)
            sol = cached ? solve!(init(prob, args...; TOL...)) : solve(prob, args...; TOL...)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ [0.75]
        end
    end
end

# The bounds transform (an algorithm without native bounds support) does not report an
# initialization failure, so record the return code of the initialization solve.
@testset "Bounds transform initialization, cached = $cached" for cached in (false, true)
    retcodes = ReturnCode.T[]
    initdata = floor_initdata(u0map = sol -> (push!(retcodes, sol.retcode); sol.u))
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = initdata)
    prob = NonlinearProblem(nf, [0.1], 0.0; lb = 0.0, ub = 1.0)

    alg = NewtonRaphson()
    sol = cached ? solve!(init(prob, alg; TOL...)) : solve(prob, alg; TOL...)
    @test retcodes == [ReturnCode.Success]
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [0.75]
end

@testset "Explicit `nothing` tolerances defer to the initialization algorithm" begin
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = floor_initdata())
    prob = NonlinearProblem(nf, [0.1], 0.0)
    initializealg = SciMLBase.OverrideInit(; TOL...)
    for alg in (SobolMultistart(), SimpleNewtonRaphson())
        sol = solve!(init(prob, alg; abstol = nothing, reltol = nothing, initializealg))
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.75]
    end
end

# A least-squares initialization has to end with a residual norm within `abstol`. The Float32
# floor 1.0f-7 is slightly above the Float64 value 1.0e-7, so the tolerance has to be rounded
# to the element type of the state, as in a solver cache.
@testset "Float32 initialization rounds the solve tolerances" begin
    function residual!(du, u, p)
        du[1] = u[1] - 0.75f0
        du[2] = 1.0f-7
        return nothing
    end
    initprob = NonlinearLeastSquaresProblem(
        NonlinearFunction(residual!; resid_prototype = zeros(Float32, 2)), [0.5f0]
    )
    initdata = SciMLBase.OverrideInitData(initprob, nothing, nothing, (_, sol) -> sol.u[1])
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = initdata)
    bounds = (; lb = 0.0f0, ub = 1.0f0)
    cases = (
        "default" => ((;), ()),
        "bounded default" => (bounds, ()),
        "FastShortcutBoundedPolyalg" => (bounds, (FastShortcutBoundedPolyalg(),)),
    )
    for (name, (probkw, args)) in cases, (abstol, retcode) in (
                (1.0e-7, ReturnCode.Success), (1.0e-8, ReturnCode.InitialFailure),
            )
        @testset "$name, abstol = $abstol, cached = $cached" for cached in (false, true)
            run(prob; kw...) = cached ? solve!(init(prob, args...; kw...)) : solve(prob, args...; kw...)
            in_problem = NonlinearProblem(nf, [0.1f0], 0.0f0; probkw..., abstol)
            in_call = NonlinearProblem(nf, [0.1f0], 0.0f0; probkw...)
            @test run(in_problem).retcode == retcode
            @test run(in_call; abstol).retcode == retcode
        end
    end
end

# `Float16(1.0e-8)` is zero and `Float32(1.0e-8)` is slightly below 1.0e-8, but a Float64
# initialization with a residual norm of 1.0e-8 still meets `abstol = 1.0e-8`.
@testset "Low-precision states do not tighten the solve tolerances: $T" for T in (Float16, Float32)
    initprob = NonlinearLeastSquaresProblem((u, p) -> [u[1] - 0.75, 1.0e-8], [0.5])
    initdata = SciMLBase.OverrideInitData(initprob, nothing, nothing, nothing)
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = initdata)
    prob = NonlinearProblem(nf, T[0.1], T(0))
    for alg in (FastShortcutNonlinearPolyalg(), SobolMultistart())
        @test SciMLBase.successful_retcode(solve(prob, alg; TOL...))
    end
end

# The state becomes dual with the parameters, but a dual tolerance cannot be used in a Float64
# initialization. `sol -> sol.u` keeps the duals of the state out of `SobolMultistart`.
@testset "Derivatives through a Float64 initialization: $name" for (name, alg, cached, u0map) in (
        ("cached SimpleNewtonRaphson", SimpleNewtonRaphson(), true, nothing),
        ("SobolMultistart", SobolMultistart(), false, sol -> sol.u),
    )
    initprob = NonlinearProblem((u, p) -> u .- 0.75, [0.5])
    initdata = SciMLBase.OverrideInitData(initprob, nothing, u0map, nothing)
    nf = NonlinearFunction((u, p) -> u .- p; initialization_data = initdata)
    function solution(p)
        prob = NonlinearProblem(nf, [0.1], p)
        return only((cached ? solve!(init(prob, alg; TOL...)) : solve(prob, alg; TOL...)).u)
    end
    @test ForwardDiff.derivative(solution, 0.25) ≈ 1
end
