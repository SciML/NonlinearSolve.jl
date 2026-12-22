using ADTypes, NonlinearSolve, SCCNonlinearSolve, SciMLBase, Test

# The intersections of the circle u₁² + u₂² = 2 with the line u₁ = u₂ are ±(1, 1). From the
# guess (1, 0.2), Newton converges to (1, 1) and Broyden to (-1, -1).
circle(u, p) = [u[1]^2 + u[2]^2 - 2, u[1] - u[2]]
float64_only(u::Vector{Float64}, p) = u .- p

# Solves `u .- 7 = 0` after an initialization problem made of `blocks`, and returns the
# values which that initialization produced.
function initial_values(blocks, explicitfuns, autodiff)
    initprob = SCCNonlinearProblem(blocks, explicitfuns)
    n = sum(block -> length(block.u0), blocks)
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- 7; initialization_data)
    return init(NonlinearProblem(f, zeros(n)), NewtonRaphson(; autodiff)).u
end

@testset "Each block of a split initialization gets the algorithm for its own size" begin
    small() = NonlinearProblem(circle, [1.0, 0.2])
    @test solve(small(), Broyden()).u ≈ [-1.0, -1.0]

    # The large block accepts `Float64` only, so it is solved by the quasi-Newton start while
    # the small block next to it starts from Newton. Its target is the solution of the small one.
    couple!(p, sols) = (p .= 4 .+ sols[1].u[1]; nothing)
    large() = NonlinearProblem(float64_only, zeros(30), zeros(30))
    for container in (Tuple, collect)
        u = initial_values(
            container((small(), large())), (Returns(nothing), couple!), AutoForwardDiff()
        )
        @test u ≈ [1.0; 1.0; fill(5.0, 30)]
    end
end

@testset "The solver's `autodiff` reaches the blocks" begin
    block() = NonlinearProblem(float64_only, [0.0], [2.0])
    @test_throws MethodError initial_values((block(),), (Returns(nothing),), AutoForwardDiff())
    @test initial_values((block(),), (Returns(nothing),), AutoFiniteDiff()) ≈ [2.0]
end

@testset "A `HomotopyProblem` block of an initialization is continued" begin
    # At λ = 1 the roots are -2, 1 and 1.5; the simplified root 2 at λ = 0 continues to 1.5.
    actual(u) = (u + 2) * (u - 1) * (u - 1.5)
    H(u, p, λ) = [λ * actual(u[1]) + (1 - λ) * (u[1] - 2)]
    @test solve(NonlinearProblem((u, p) -> H(u, p, 1.0), [-3.0]), NewtonRaphson()).u ≈ [-2.0]
    u = initial_values(
        (SciMLBase.HomotopyProblem(H, [-3.0]),), (Returns(nothing),), AutoForwardDiff()
    )
    @test u ≈ [1.5]
end

@testset "Without NonlinearSolve, the blocks use the algorithm of the main solve" begin
    script = """
    using NonlinearSolveFirstOrder, SCCNonlinearSolve, SciMLBase
    block = NonlinearProblem((u, p) -> u .- 2, [0.0])
    initprob = SCCNonlinearProblem((block,), (Returns(nothing),))
    initialization_data = SciMLBase.OverrideInitData(initprob, nothing, sol -> sol.u, nothing)
    f = NonlinearFunction((u, p) -> u .- 7; initialization_data)
    print(init(NonlinearProblem(f, zeros(1)), NewtonRaphson()).u)
    """
    project = Base.active_project()
    @test read(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $script`, String) ==
        "[2.0]"
end
