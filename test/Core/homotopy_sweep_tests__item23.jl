using NonlinearSolve
using CommonSolve
using SciMLBase
using Test

function Hcache!(du, u, p, λ)
    du[1] = (1 - λ) * (u[1] - p[1]) + λ * (u[1]^2 - p[1])
    return nothing
end

prob = HomotopyProblem(Hcache!, [4.0], [4.0])
algs = (
    HomotopySweep(; inner = NewtonRaphson(), adaptive = false, nsteps = 10),
    KantorovichHomotopy(; inner = NewtonRaphson(), nsteps = 10, strict = false),
    HomotopySweep(; adaptive = false, nsteps = 10),
)

for alg in algs
    cache = init(prob, alg; abstol = 0.0)
    @test reinit!(cache, prob.u0; prob.p, abstol = 1.0e-10) === cache
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1] ≈ 2.0 atol = 1.0e-10

    u0 = [9.0]
    p = [9.0]
    @test reinit!(cache, u0; p, abstol = 1.0e-10) === cache
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u[1] ≈ 3.0 atol = 1.0e-10
    @test sol.prob.u0 === u0
    @test sol.prob.p === p
end

mutable struct CountingPostcondition
    init_calls::Int
    step_calls::Int
end
function (cp::CountingPostcondition)(u, uprev, p, cache)
    if cache === nothing
        cp.init_calls += 1
    else
        cp.step_calls += 1
    end
    return nothing
end

for inner in (NewtonRaphson(), nothing)
    p1 = CountingPostcondition(0, 0)
    p2 = CountingPostcondition(0, 0)
    alg = HomotopySweep(; inner, adaptive = false, nsteps = 4)
    cache = init(prob, alg; postcondition = p1)
    @test SciMLBase.successful_retcode(solve!(cache))
    @test p1.init_calls == 1
    @test p1.step_calls > 0

    p1.init_calls = 0
    p1.step_calls = 0
    reinit!(cache, [9.0]; p = [9.0], postcondition = p2)
    @test SciMLBase.successful_retcode(solve!(cache))
    @test p1.init_calls == 0
    @test p1.step_calls == 0
    @test p2.init_calls == 1
    @test p2.step_calls > 0
end
