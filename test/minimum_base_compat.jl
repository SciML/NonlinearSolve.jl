using Pkg, TOML, Test

const BASE_PACKAGE = "NonlinearSolveBase"
const LIB_DIR = normpath(@__DIR__, "..", "lib")
const SOLVERS = ("SimpleNonlinearSolve", "NonlinearSolveFirstOrder")
project(package) = TOML.parsefile(joinpath(LIB_DIR, package, "Project.toml"))

@testset "NonlinearSolveBase 2.57.0 is outside consumer compatibility" begin
    @testset for consumer in (
            SOLVERS..., "NonlinearSolveQuasiNewton", "NonlinearSolveSpectralMethods",
        )
        metadata = project(consumer)
        Pkg.activate(; temp = true, io = devnull)
        open(Base.active_project(), "w") do io
            TOML.print(io, Dict(section => Dict(BASE_PACKAGE => metadata[section][BASE_PACKAGE]) for section in ("deps", "compat")))
        end
        @test_throws "empty intersection between NonlinearSolveBase@2.57.0 and project compatibility" Pkg.add(
            PackageSpec(; name = BASE_PACKAGE, version = v"2.57.0"); io = devnull
        )
    end
end

const MINIMUM_BASE = maximum(VersionNumber(project(consumer)["compat"][BASE_PACKAGE]) for consumer in SOLVERS)
Pkg.activate(; temp = true)
base_metadata = project(BASE_PACKAGE)
open(Base.active_project(), "w") do io
    TOML.print(
        io, Dict(
            "compat" => Dict(BASE_PACKAGE => "=$MINIMUM_BASE"),
            "deps" => Dict(
                BASE_PACKAGE => base_metadata["uuid"],
                "SciMLBase" => project(first(SOLVERS))["deps"]["SciMLBase"],
            ),
        )
    )
end

base_path = joinpath(LIB_DIR, BASE_PACKAGE)
if VersionNumber(base_metadata["version"]) != MINIMUM_BASE
    Pkg.add(PackageSpec(; name = BASE_PACKAGE, version = MINIMUM_BASE))
    base_path = Pkg.dependencies()[Base.UUID(base_metadata["uuid"])].source
end
solver_paths = [joinpath(LIB_DIR, package) for package in (SOLVERS..., "BracketingNonlinearSolve", "SciMLJacobianOperators")]
Pkg.develop([PackageSpec(; path) for path in [base_path; solver_paths]])
Pkg.instantiate()

import NonlinearSolveBase
using SciMLBase: NonlinearProblem, ReturnCode, solve
using SimpleNonlinearSolve: SimpleNewtonRaphson
using NonlinearSolveFirstOrder: NewtonRaphson

@testset "Host solves at the NonlinearSolveBase compatibility floor" begin
    @test pkgversion(NonlinearSolveBase) == MINIMUM_BASE
    residual(u, p) = u - p
    prob = NonlinearProblem(residual, 0.0, 1.0)
    @testset for alg in (SimpleNewtonRaphson(), NewtonRaphson())
        sol = solve(prob, alg)
        @test sol.retcode == ReturnCode.Success
        @test sol.u == 1.0
        @test residual(sol.u, prob.p) == 0.0
    end
end
