using SCCNonlinearSolve
include("setup_corerootfindtesting.jl")

if VERSION >= v"1.11"
    @test Base.ispublic(SCCNonlinearSolve, :SCCAlg)
end

using NonlinearSolveFirstOrder
function f(du, u, p)
    du[1] = cos(u[2]) - u[1]
    du[2] = sin(u[1] + u[2]) + u[2]
    du[3] = 2u[4] + u[3] + 1.0
    du[4] = u[5]^2 + u[4]
    du[5] = u[3]^2 + u[5]
    du[6] = u[1] + u[2] + u[3] + u[4] + u[5] + 2.0u[6] + 2.5u[7] + 1.5u[8]
    du[7] = u[1] + u[2] + u[3] + 2.0u[4] + u[5] + 4.0u[6] - 1.5u[7] + 1.5u[8]
    du[8] = u[1] + 2.0u[2] + 3.0u[3] + 5.0u[4] + 6.0u[5] + u[6] - u[7] - u[8]
    return
end
prob = NonlinearProblem(f, zeros(8))
sol = solve(prob, NewtonRaphson())

u0 = zeros(2)
p = zeros(3)

function f1(du, u, p)
    du[1] = cos(u[2]) - u[1]
    du[2] = sin(u[1] + u[2]) + u[2]
    return
end
explicitfun1(p, sols) = nothing
prob1 = NonlinearProblem(
    NonlinearFunction{true, SciMLBase.NoSpecialize}(f1), zeros(2), p
)
sol1 = solve(prob1, NewtonRaphson())

function f2(du, u, p)
    du[1] = 2u[2] + u[1] + 1.0
    du[2] = u[3]^2 + u[2]
    du[3] = u[1]^2 + u[3]
    return
end
explicitfun2(p, sols) = nothing
prob2 = NonlinearProblem(
    NonlinearFunction{true, SciMLBase.NoSpecialize}(f2), zeros(3), p
)
sol2 = solve(prob2, NewtonRaphson())

# Convert f3 to a LinearProblem since it's linear in u
# du = Au + b where A is the coefficient matrix and b is from parameters
A3 = [2.0 2.5 1.5; 4.0 -1.5 1.5; 1.0 -1.0 -1.0]
b3 = p  # b will be updated by explicitfun3
prob3 = LinearProblem(A3, b3, zeros(3))
function explicitfun3(p, sols)
    p[1] = -(sols[1][1] + sols[1][2] + sols[2][1] + sols[2][2] + sols[2][3])
    p[2] = -(sols[1][1] + sols[1][2] + sols[2][1] + 2.0sols[2][2] + sols[2][3])
    p[3] = -(sols[1][1] + 2.0sols[1][2] + 3.0sols[2][1] + 5.0sols[2][2] + 6.0sols[2][3])
    return
end
explicitfun3(p, [sol1, sol2])
sol3 = solve(prob3)  # LinearProblem uses default linear solver
manualscc = reduce(vcat, (sol1, sol2, sol3))

sccprob1 = SciMLBase.SCCNonlinearProblem(
    (prob1, prob2, prob3),
    SciMLBase.Void{Any}.([explicitfun1, explicitfun2, explicitfun3])
)
sccprob2 = SciMLBase.SCCNonlinearProblem(
    [prob1, prob2, prob3],
    SciMLBase.Void{Any}.([explicitfun1, explicitfun2, explicitfun3])
)

# Test with SCCAlg that handles both nonlinear and linear problems
using SCCNonlinearSolve
scc_alg = SCCNonlinearSolve.SCCAlg(nlalg = NewtonRaphson(), linalg = nothing)
@testset "$type" for (type, sccprob) in [("tuple-form", sccprob1), ("array-form", sccprob2)]
    scc_sol = solve(sccprob, scc_alg)
    @test sol ≈ manualscc ≈ scc_sol
    @test scc_sol.original === nothing  # default: store_original = Val(false)

    # Test store_original = Val(true) for debugging
    scc_alg_debug = SCCNonlinearSolve.SCCAlg(
        nlalg = NewtonRaphson(), linalg = nothing, store_original = Val(true),
    )
    scc_sol_debug = solve(sccprob, scc_alg_debug)
    @test sol ≈ manualscc ≈ scc_sol_debug
    @test scc_sol_debug.original !== nothing
    @test length(scc_sol_debug.original) == 3  # 3 sub-problems

    # Backwards compat of alg choice
    scc_sol = solve(sccprob, NewtonRaphson())
    @test sol ≈ manualscc ≈ scc_sol

    import NonlinearSolve # Required for Default

    # Test default interface
    scc_sol_default = solve(sccprob)
    @test sol ≈ manualscc ≈ scc_sol_default
end
