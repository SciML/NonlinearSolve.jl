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

# Mutating aliased `p` after `init` or keyword `reinit!` must refresh the anchor's residual
# and Jacobian from live `p` rather than solving against stale cached state.
let
    f_branch(u, p, λ) = (1 - λ) .* (u .- p) .+ λ .* (u .^ 2 .- 4)
    alg_branch = HomotopySweep(;
        inner = NewtonRaphson(), nsteps = 1, adaptive = false, max_step_factor = 1.0
    )
    alias_p_only = SciMLBase.NonlinearAliasSpecifier(; alias_u0 = false, alias_p = true)

    # After keyword reinit! (with abstol update)
    p = [-1.0]
    c_kw = init(
        HomotopyProblem(f_branch, [-1.0], p), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    reinit!(c_kw, [-1.0]; p, abstol = 1.0e-9)
    p[1] = 1.0
    s_kw = solve!(c_kw)
    @test SciMLBase.successful_retcode(s_kw)
    @test s_kw.u ≈ [2.0] atol = 1.0e-8

    # After bare reinit! (without abstol update)
    p2 = [-1.0]
    c_bare = init(
        HomotopyProblem(f_branch, [-1.0], p2), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    reinit!(c_bare, [-1.0]; p = p2)
    p2[1] = 1.0
    s_bare = solve!(c_bare)
    @test SciMLBase.successful_retcode(s_bare)
    @test s_bare.u ≈ [2.0] atol = 1.0e-8

    # Directly after init (no reinit!)
    p3 = [-1.0]
    c_init = init(
        HomotopyProblem(f_branch, [-1.0], p3), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    p3[1] = 1.0
    s_init = solve!(c_init)
    @test SciMLBase.successful_retcode(s_init)
    @test s_init.u ≈ [2.0] atol = 1.0e-8

    # Zero-span (0, 0) control: residual must reflect live p, not stale anchor state.
    pz = [1.0]
    hz(u, p, λ) = u .- p .- λ
    cz = init(
        HomotopyProblem(hz, [1.0], pz; λspan = (0.0, 0.0)), alg_branch;
        abstol = 1.0e-10, alias = alias_p_only,
    )
    reinit!(cz, [1.0]; p = pz, abstol = 1.0e-9)
    pz[1] = 3.0
    sz = solve!(cz)
    @test SciMLBase.successful_retcode(sz)
    @test sz.u ≈ [3.0] atol = 1.0e-9
    @test maximum(abs, sz.resid) < 1.0e-9
end
