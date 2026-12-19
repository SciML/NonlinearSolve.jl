using Documenter, DocumenterCitations, DocumenterInterLinks

using Sundials
using NonlinearSolveBase, SciMLBase
using SimpleNonlinearSolve, BracketingNonlinearSolve
using NonlinearSolveFirstOrder, NonlinearSolveQuasiNewton, NonlinearSolveSpectralMethods
using NonlinearSolveHomotopyContinuation, NonlinearSolveSciPy
using SciMLJacobianOperators, LineSearch
using SCCNonlinearSolve
using NonlinearSolve, SteadyStateDiffEq

cp(
    joinpath(@__DIR__, "Manifest.toml"),
    joinpath(@__DIR__, "src/assets/Manifest.toml");
    force = true
)
cp(
    joinpath(@__DIR__, "Project.toml"),
    joinpath(@__DIR__, "src/assets/Project.toml");
    force = true
)

include("pages.jl")

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"))

interlinks = InterLinks(
    "ADTypes" => "https://docs.sciml.ai/ADTypes/dev/",
    "LineSearch" => "https://docs.sciml.ai/LineSearch/dev/",
)

build_docs() = makedocs(;
    sitename = "NonlinearSolve.jl",
    authors = "SciML",
    modules = [
        NonlinearSolveBase,
        SimpleNonlinearSolve, BracketingNonlinearSolve,
        NonlinearSolveFirstOrder, NonlinearSolveQuasiNewton, NonlinearSolveSpectralMethods,
        NonlinearSolveHomotopyContinuation,
        SciMLJacobianOperators, NonlinearSolveSciPy,
        SCCNonlinearSolve,
        NonlinearSolve,
    ],
    clean = true,
    doctest = true,
    linkcheck = true,
    linkcheck_timeout = 30,
    linkcheck_ignore = [
        "https://twitter.com/ChrisRackauckas/status/1544743542094020615",
        "https://link.springer.com/article/10.1007/s40096-020-00339-4",
        "https://dl.acm.org/doi/10.1145/210089.210111",
        "https://www.sciencedirect.com/science/article/abs/pii/S0045782523007156",
        "https://github.com/SciML/ColPrac/blob/master/README.md",
        "https://net-informations.com/faq/net/stack-heap.htm",  # Unreliable external site
        "https://iopscience.iop.org/article/10.1088/1757-899X/1276/1/012010/",  # IOP redirects to PerimeterX bot validator from CI
    ],
    checkdocs = :exports,
    plugins = [bib, interlinks],
    format = Documenter.HTML(
        assets = ["assets/favicon.ico", "assets/citations.css"],
        canonical = "https://docs.sciml.ai/NonlinearSolve/stable/"
    ),
    pages
)

# Resolve curl before placing the documentation wrapper on PATH. The wrapper
# supplies retries while curl still loads its usual proxy and trust settings.
system_curl = Sys.which("curl")
if Sys.iswindows() || isnothing(system_curl)
    build_docs()
else
    docs_bin = joinpath(@__DIR__, "bin")
    withenv(
        build_docs, "PATH" => "$(docs_bin):$(ENV["PATH"])",
        "NONLINEARSOLVE_DOCS_CURL" => system_curl,
    )
end

deploydocs(repo = "github.com/SciML/NonlinearSolve.jl.git"; push_preview = true)
