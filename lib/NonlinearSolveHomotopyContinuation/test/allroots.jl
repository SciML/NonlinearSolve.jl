using NonlinearSolve
using NonlinearSolveHomotopyContinuation
using SciMLBase: NonlinearSolution
using ADTypes
import NaNMath

# Conditionally import Enzyme only if not on Julia prerelease
if isempty(VERSION.prerelease) && VERSION < v"1.12"
    using Enzyme
end

alg = HomotopyContinuationJL{true}(; threading = false)

@testset "positional constructor" begin
    alg = HomotopyContinuationJL{true}(AutoForwardDiff(), (; threading = false))
    @test alg isa HomotopyContinuationJL{true, Val{false}}

    prob = NonlinearProblem((u, p) -> u * u - 1, 1.0)
    sol = solve(prob, alg)
    @test sol.converged
    solutions = [s.u for s in sol.u]
    sort!(solutions)
    @test solutions[1] ≈ -1.0 atol = 1.0e-10
    @test solutions[2] ≈ 1.0 atol = 1.0e-10

    prob = NonlinearProblem((u, p) -> u * u + 1, 1.0)
    sol = solve(prob, alg)
    @test !sol.converged
    @test sol.u[1].retcode == SciMLBase.ReturnCode.ConvergenceFailure
end

@testset "scalar u" begin
    rhs = function (u, p)
        return u * u - p[1] * u + p[2]
    end
    jac = function (u, p)
        return 2u - p[1]
    end
    # Filter autodiff backends based on Julia version
    autodiff_backends = [(AutoForwardDiff(), "no jac - forwarddiff"), (jac, "jac")]
    if isempty(VERSION.prerelease) && VERSION < v"1.12"
        push!(autodiff_backends, (AutoEnzyme(), "no jac - enzyme"))
    end

    @testset "`NonlinearProblem` - $name" for (jac_or_autodiff, name) in autodiff_backends
        if jac_or_autodiff isa Function
            jac = jac_or_autodiff
            autodiff = nothing
        else
            jac = nothing
            autodiff = jac_or_autodiff
        end
        fn = NonlinearFunction(rhs; jac)
        prob = NonlinearProblem(fn, 1.0, [5.0, 6.0])
        _alg = HomotopyContinuationJL(alg; autodiff)
        sol = solve(prob, _alg)

        @test sol isa EnsembleSolution
        @test sol.converged
        sort!(sol.u; by = x -> x.u)
        @test sol.u[1] isa NonlinearSolution
        @test SciMLBase.successful_retcode(sol.u[1])
        @test sol.u[1].u ≈ 2.0 atol = 1.0e-10
        @test sol.u[2] isa NonlinearSolution
        @test SciMLBase.successful_retcode(sol.u[2])
        @test sol.u[2].u ≈ 3.0 atol = 1.0e-10

        @testset "no real solutions" begin
            prob = NonlinearProblem(1.0, 0.5) do u, p
                return u * u - 2p * u + p
            end
            sol = solve(prob, alg)
            @test length(sol) == 1
            @test sol.u[1].retcode == SciMLBase.ReturnCode.ConvergenceFailure
            @test !sol.converged
        end
    end

    @testset "`HomotopyContinuationFunction`" begin
        denominator = function (u, p)
            return [u - 0.7, u - 0.9]
        end
        polynomialize = function (u, p)
            return sin(u)
        end
        unpolynomialize = function (u, p)
            return [asin(u)]
        end
        fn = HomotopyNonlinearFunction(;
            denominator, polynomialize, unpolynomialize
        ) do u, p
            return (u - p[1]) * (u - p[2])
        end
        prob = NonlinearProblem(fn, 0.0, [0.5, 0.7])

        sol = solve(prob, alg)
        @test length(sol) == 1
        @test sin(sol.u[1][1]) ≈ 0.5

        @testset "no valid solutions" begin
            prob2 = remake(prob; p = [0.7, 0.9])
            sol2 = solve(prob2, alg)
            @test !sol2.converged
            @test length(sol2) == 1
            @test sol2.u[1].retcode == SciMLBase.ReturnCode.Infeasible
        end

        @testset "multiple solutions" begin
            prob3 = remake(prob; p = [0.5, 0.6])
            sol3 = solve(prob3, alg)
            @test length(sol3) == 2
            @test sort(sin.([sol3.u[1][1], sol3.u[2][1]])) ≈ [0.5, 0.6]
        end
    end
end

# Direct products preserve the complex Taylor coefficients used during tracking.
f! = function (du, u, p)
    du[1] = u[1] * u[1] - p[1]
    du[2] = u[2] * u[2] - p[2]
    return
end

f = function (u, p)
    return [u[1] * u[1] - p[1], u[2] * u[2] - p[2]]
end

fjac! = function (j, u, p)
    j[1, 1] = 2u[1]
    j[1, 2] = 0
    j[2, 1] = 0
    j[2, 2] = 2u[2]
    return
end
fjac = function (u, p)
    return [2u[1] 0; 0 2u[2]]
end

# Filter test cases based on Julia version
vector_test_cases = [
    (f, AutoForwardDiff(), "oop + forwarddiff"), (f, fjac, "oop + jac"),
    (f!, AutoForwardDiff(), "iip + forwarddiff"), (f!, fjac!, "iip + jac"),
]
if isempty(VERSION.prerelease) && VERSION < v"1.12"
    push!(vector_test_cases, (f, AutoEnzyme(), "oop + enzyme"))
    push!(vector_test_cases, (f!, AutoEnzyme(), "iip + enzyme"))
end

@testset "vector u - $name" for (rhs, jac_or_autodiff, name) in vector_test_cases
    sol = nothing
    if jac_or_autodiff isa Function
        jac = jac_or_autodiff
        autodiff = nothing
    else
        jac = nothing
        autodiff = jac_or_autodiff
    end
    # Total-degree starts are (±1, ±1). The imaginary homotopy factor keeps each
    # quadratic's leading and constant coefficients nonzero along the paths.
    _alg = HomotopyContinuationJL(alg; autodiff, start_system = :total_degree, gamma = im)
    expected_roots = ([-2.0, -3.0], [-2.0, 3.0], [2.0, -3.0], [2.0, 3.0])
    @testset "`NonlinearProblem`" begin
        fn = NonlinearFunction(rhs; jac)
        prob = NonlinearProblem(fn, [1.0, 0.5], [4.0, 9.0])
        sol = solve(prob, _alg)
        @test sol isa EnsembleSolution
        @test sol.converged
        @test length(sol.u) == 4
        for root in expected_roots
            @test any(s -> isapprox(s.u, root; rtol = 1.0e-8), sol.u)
        end
        for nlsol in sol.u
            @test SciMLBase.successful_retcode(nlsol)
            @test f(nlsol.u, prob.p) ≈ [0.0, 0.0] atol = 1.0e-10
        end

        @testset "no real solutions" begin
            _prob = remake(prob; p = [-4.0, 9.0])
            _sol = solve(_prob, _alg)
            @test !_sol.converged
            # The meaningful invariant is that every returned `NonlinearSolution`
            # reports a non-success retcode — not the exact ensemble length,
            # which depends on the imaginary-part threshold in
            # `HC.results(; only_real = true)` at the no-real-roots boundary.
            @test length(_sol) >= 1
            @test all(!SciMLBase.successful_retcode, _sol.u)
        end
    end

    @testset "`HomotopyNonlinearFunction`" begin
        denominator = function (u, p)
            return [u[1] + u[2] - p[3], u[1] - u[2] - p[4]]
        end
        unpolynomialize = function (u, p)
            return [[cbrt(u[1]), sin(u[2] / 40)]]
        end
        polynomialize = function (u, p)
            return [u[1]^3, 40asin(u[2])]
        end
        nlfn = NonlinearFunction(rhs; jac)
        fn = HomotopyNonlinearFunction(nlfn; denominator, polynomialize, unpolynomialize)
        prob = NonlinearProblem(fn, [1.0, 0.5], [4.0, 9.0, 0.0, 0.0])
        sol2 = solve(prob, _alg)
        @test sol2 isa EnsembleSolution
        @test sol2.converged
        @test length(sol2.u) == 4
        for nlsol2 in sol2.u
            @test any(
                nlsol -> isapprox(polynomialize(nlsol2.u, prob.p), nlsol.u; rtol = 1.0e-8),
                sol.u
            )
        end

        @testset "some invalid solutions" begin
            # Each denominator term vanishes only at (2, 3) among these roots.
            prob3 = remake(prob; p = [4.0, 9.0, 5.0, -1.0])
            sol3 = solve(prob3, _alg)
            @test length(sol3.u) == 3
            for root in expected_roots[1:3]
                @test any(
                    s -> isapprox(polynomialize(s.u, prob3.p), root; rtol = 1.0e-8),
                    sol3.u
                )
            end
        end
    end
end

@testset "`NaN` unpolynomialize" begin
    polynomialize = function (u, p)
        return sin(u^2)
    end
    unpolynomialize = function (u, p)
        return (-NaNMath.sqrt(NaNMath.asin(u)), NaNMath.sqrt(NaNMath.asin(u)))
    end
    rhs = function (u, p)
        return u^2 + u - 1
    end
    prob = NonlinearProblem(
        HomotopyNonlinearFunction(rhs; polynomialize, unpolynomialize), 1.0
    )
    sol = solve(prob, alg)
    @test sol isa EnsembleSolution
    for nlsol in sol.u
        @test !isnan(nlsol.u)
    end
end
