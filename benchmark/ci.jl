using AirspeedVelocity, Pkg, TOML

function benchmark_checkout(checkout, script, result_file)
    project = TOML.parsefile(joinpath(checkout, "Project.toml"))
    sources = get(project, "sources", Dict())
    paths = [PackageSpec(; path = checkout)]
    for (name, source) in sources
        push!(paths, PackageSpec(; name, path = joinpath(checkout, source["path"])))
    end
    mktempdir() do env
        Pkg.activate(env) do
            # Resolve the checkout and its sublibraries in the same transaction.
            Pkg.develop(paths)
            Pkg.add(["BenchmarkTools", "JSON3", "StableRNGs"])
            Pkg.precompile()
        end
        julia = `$(Base.julia_cmd()) --startup-file=no --project=$env`
        load = """
        started = time_ns()
        redirect_stdout(devnull) do
            @eval using NonlinearSolve
        end
        print(time_ns() - started)
        """
        load_times = [chomp(read(`$julia -e $load`, String)) for _ in 1:4]
        runner = """
        using BenchmarkTools, JSON3

        load_trial = run(@benchmarkable(@eval(using NonlinearSolve), samples=1, evals=1))
        include(ARGS[1])
        trials = run(SUITE; verbose=true)
        trials["time_to_load"] = load_trial

        data = JSON3.read(JSON3.write(trials), Dict{String, Any})
        append!(data["data"]["time_to_load"]["times"], parse.(Float64, ARGS[3:end]))
        open(io -> JSON3.write(io, data), ARGS[2], "w")
        """
        run(`$julia -e $runner $script $result_file $load_times`)
    end
    return
end

function benchmark_revisions(repo, revisions, output; script = nothing)
    repo, output = abspath(repo), abspath(output)
    revisions = String.(revisions)
    scratch = joinpath(repo, ".benchmark", "checkouts")
    mkpath(scratch)
    mkpath(output)
    checkouts = map(revisions) do revision
        path = mktempdir(scratch)
        run(`git clone --shared --no-checkout $repo $path`)
        run(`git -C $path checkout --detach $revision`)
        path
    end
    package = TOML.parsefile(joinpath(first(checkouts), "Project.toml"))["name"]
    script = script === nothing ? joinpath(first(checkouts), "benchmark", "benchmarks.jl") : abspath(script)
    for (revision, checkout) in zip(revisions, checkouts)
        result_file = joinpath(output, "results_$(package)@$(revision).json")
        benchmark_checkout(checkout, script, result_file)
    end
    return AirspeedVelocity.load_results(package, revisions; input_dir = output)
end

function write_benchmark_summary(io, results)
    println(io, "## Benchmark results (Julia $(VERSION))\n")
    for (label, key) in (("Time", "median"), ("Memory", "memory"))
        println(io, "### $label\n")
        println(io, AirspeedVelocity.create_table(results; add_ratio_col = true, key))
        println(io)
    end
    return
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("Usage: ci.jl BASE_SHA HEAD_SHA OUTPUT_DIR")
    results = benchmark_revisions(pwd(), ARGS[1:2], ARGS[3])
    if haskey(ENV, "GITHUB_STEP_SUMMARY")
        open(ENV["GITHUB_STEP_SUMMARY"], "a") do io
            write_benchmark_summary(io, results)
        end
    else
        write_benchmark_summary(stdout, results)
    end
end
