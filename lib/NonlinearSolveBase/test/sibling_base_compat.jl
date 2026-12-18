using Test
using TOML
import Pkg

@testset "sibling compatibility requires NonlinearSolveBase 2.57 or later" begin
    repo_lib = normpath(@__DIR__, "..", "..")
    base_version = VersionNumber(
        TOML.parsefile(joinpath(repo_lib, "NonlinearSolveBase", "Project.toml"))["version"],
    )
    for sibling in ("NonlinearSolveFirstOrder", "NonlinearSolveQuasiNewton")
        compat = TOML.parsefile(
            joinpath(repo_lib, sibling, "Project.toml"),
        )["compat"]["NonlinearSolveBase"]
        spec = Pkg.Types.semver_spec(compat)
        @test base_version in spec
        @test v"2.57.0" in spec
        @test !(v"2.56.0" in spec)
    end
end
