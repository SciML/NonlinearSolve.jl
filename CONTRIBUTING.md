  - This repository follows the [SciMLStyle](https://github.com/SciML/SciMLStyle) and the SciML [ColPrac](https://github.com/SciML/ColPrac).
  - Install JuliaFormatter in a separate Julia project. Before committing, run `julia --project=/path/to/formatter-project -e 'using JuliaFormatter; format(pwd())'` from the repository root.
  - Add tests for any new features.
  - Additional help on contributing to the numerical solvers can be found at https://docs.sciml.ai/NonlinearSolve/stable/

## Developing Locally

NonlinearSolve is a large package and thus it uses a sublibrary approach to keep down
the total number of dependencies per solver. As a consequence, it requires a bit of special
handling compared to some other Julia packages.

To test a sublibrary, start Julia from the repository root with that sublibrary's
project active. For example, to test `NonlinearSolveFirstOrder`, run
`julia --project=lib/NonlinearSolveFirstOrder` and enter the following in Julia.

```julia
using Pkg
packages = ("SciMLJacobianOperators", "NonlinearSolveBase")
Pkg.develop([Pkg.PackageSpec(; path = joinpath("lib", name)) for name in packages])
Pkg.test()
```

To run the root `NonlinearSolve` package tests, start `julia --project=.` from
the repository root and enter the following in Julia. This develops the same
local packages as the root CI workflow. The default test group includes tests
that require a functional CUDA installation.

```julia
using Pkg
packages = (
    "SciMLJacobianOperators", "BracketingNonlinearSolve", "NonlinearSolveBase",
    "SimpleNonlinearSolve", "NonlinearSolveFirstOrder", "NonlinearSolveSpectralMethods",
    "NonlinearSolveQuasiNewton"
)
Pkg.develop([Pkg.PackageSpec(; path = joinpath("lib", name)) for name in packages])
Pkg.test()
```

If you save either block as a script, keep the same working directory and
`--project` option when passing the script path to Julia.

## Dependency Structure

`NonlinearSolveBase` is a shared dependency of several solver sublibraries and
depends on `SciMLJacobianOperators`. `SimpleNonlinearSolve` also depends on
`BracketingNonlinearSolve`. `SCCNonlinearSolve` and
`NonlinearSolveHomotopyContinuation` have their own package projects.
