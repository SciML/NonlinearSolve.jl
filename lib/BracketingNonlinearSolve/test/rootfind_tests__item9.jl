using BracketingNonlinearSolve

using ForwardDiff, Unitful
import DynamicQuantities as DQ

@testset "Overflow-safe secant and midpoint" begin
    s = 1.7e308 # |f(x1)| + |f(x2)| overflows to Inf
    for (f, tspan, root) in (
            ((x, p) -> p * tanh(x - 0.3), (-3.0, 5.0), 0.3),
            ((x, p) -> p * atan(x - 0.3) * 2 / π, (-10.0, 10.0), 0.3),
        )
        sol = solve(IntervalNonlinearProblem(f, tspan, s), ModAB())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ root atol = 1.0e-12
    end

    # x1 + x2 overflows to Inf
    sol = solve(IntervalNonlinearProblem((x, p) -> x - p, (1.0e308, 1.7e308), 1.5e308), ModAB())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ 1.5e308
end

@testset "NaN residual inside the bracket" begin
    f = (x, p) -> 0.45 < x < 0.55 ? NaN : x - 0.8
    sol = solve(IntervalNonlinearProblem(f, (0.0, 1.0)), ModAB())
    @test sol.retcode == ReturnCode.Failure
end

@testset "Mixed abscissa and residual types" begin
    # Float32 bracket with Float64 parameters
    sol = solve(IntervalNonlinearProblem((x, p) -> x^2 - p, (0.0f0, 3.0f0), 2.0), ModAB())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ sqrt(2.0) atol = 1.0e-5
    @test sol.left isa typeof(sol.right)

    # Residual type depends on the branch (Int or Float64)
    f = (x, p) -> x < 1 ? -1 : x^2 - 2
    sol = solve(IntervalNonlinearProblem(f, (0.0, 3.0)), ModAB())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ sqrt(2.0)

    # ForwardDiff through a closure-captured Dual with a plain Float64 bracket
    g = θ -> solve(IntervalNonlinearProblem((x, p) -> x^2 - θ, (0.0, 3.0)), ModAB()).u
    @test ForwardDiff.derivative(g, 2.0) ≈ 1 / (2 * sqrt(2.0))

    # Tiny residual scales: the partials of 1/y^2 overflow below |y| ≈ 1e-154
    @testset "ForwardDiff with residual scale $s" for s in (1.0e-160, 1.0e-200, 1.0e-300)
        gs = θ -> solve(
            IntervalNonlinearProblem((x, p) -> s * (x^2 - θ), (0.0, 3.0)), ModAB(); abstol = 1.0e-12
        ).u
        @test ForwardDiff.derivative(gs, 2.0) ≈ 1 / (2 * sqrt(2.0)) rtol = 1.0e-8
    end
end

@testset "ForwardDiff through a closure-captured Dual with a kink at the root" begin
    # The root of `g` is `r`, so its derivative is 1. The slope jumps at the root, where the
    # partials carried through the iterations keep a path-dependent error; the returned
    # partials come from the implicit function theorem at the root instead.
    @testset "r = $r, slope ratio $s" for (r, s) in ((0.32f0, 50.0f0), (0.65f0, 20.0f0))
        @testset "$(something(alg, "default"))" for alg in (nothing, ModAB())
            root = function (r)
                g = (x, _) -> x > r ? (x - r) * s : x - r
                prob = IntervalNonlinearProblem(g, (0.0f0, 1.0f0))
                return solve(prob, alg; abstol = 1.0f-6)
            end
            sol = root(r)
            @test SciMLBase.successful_retcode(sol)
            @test abs(sol.u - r) < 1.0f-6
            @test ForwardDiff.derivative(r -> root(r).u, r) ≈ 1 atol = 1.0e-3
        end
    end

    # `f` stores `x` in a buffer typed for the caller's Dual (as ODE interpolant caches do),
    # so the sensitivity at the root must be taken with that Dual type, not a nested one
    gbuf = function (θ)
        buf = Vector{typeof(θ)}(undef, 1)
        f = (x, _) -> (buf[1] = x; buf[1]^2 - θ)
        return solve(IntervalNonlinearProblem(f, (0.0, 2.0)), ModAB(); abstol = 1.0e-12).u
    end
    @test ForwardDiff.derivative(gbuf, 2.0) ≈ 1 / (2 * sqrt(2.0)) rtol = 1.0e-10

    # Several partials, and a tag that is not a `ForwardDiff.Tag`
    gθ = θ -> solve(
        IntervalNonlinearProblem((x, _) -> x > θ[1] ? θ[2] * (x - θ[1]) : x - θ[1], (0.0, 1.0)),
        ModAB(); abstol = 1.0e-12
    ).u
    @test ForwardDiff.gradient(gθ, [0.3, 40.0]) ≈ [1.0, 0.0] atol = 1.0e-10
    θd = ForwardDiff.Dual{Nothing}(0.3, 1.0)
    fd = (x, _) -> x > θd ? 30 * (x - θd) : x - θd
    sol = solve(IntervalNonlinearProblem(fd, (0.0, 1.0)), ModAB(); abstol = 1.0e-12)
    @test ForwardDiff.partials(sol.u, 1) ≈ 1 atol = 1.0e-10

    # The root lies exactly on the kink, where ForwardDiff picks the branch by the sign of
    # the partials, so ∂f/∂x and ∂f/∂θ must come from the same side of the root
    gk = θ -> solve(
        IntervalNonlinearProblem(
            (x, _) -> (z = x - (0.25 + 0.25θ); z > 0 ? 2z : z), (0.0, 1.0)
        ); abstol = 1.0e-12
    ).u
    @test gk(0.0) == 0.25
    @test ForwardDiff.derivative(gk, 0.0) ≈ 0.25 rtol = 1.0e-10
    @test ForwardDiff.derivative(gk, 0.2) ≈ 0.25 rtol = 1.0e-10
    # ∂f/∂θ is 1e16 times ∂f/∂x: no slope from the difference of two such partials
    ga = θ -> solve(
        IntervalNonlinearProblem((x, _) -> 1.5 * (x - 0.3) - 1.0e16 * θ, (0.0, 1.0));
        abstol = 1.0e-12
    ).u
    @test ForwardDiff.derivative(ga, 0.0) ≈ 1.0e16 / 1.5 rtol = 1.0e-10
end

@testset "Falsi keeps the bracket when the residual is below abstol" begin
    # The residual is below `abstol` everywhere in the bracket, so the hand-over to
    # bisection must keep an enclosing bracket rather than the stale endpoint
    for f in ((x, p) -> 1.0e-20 * (x^2 - 2), (x, p) -> 1.0e-20 * (x^2 - 2) * u"m")
        sol = solve(IntervalNonlinearProblem(f, (0.0, 2.0)), Falsi(); abstol = 1.0e-12)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ sqrt(2.0) atol = 1.0e-11
        @test sol.left ≤ sqrt(2.0) ≤ sol.right
    end
end

@testset "Residuals and brackets with units" begin
    # Unitful residual with a plain bracket
    sol = solve(IntervalNonlinearProblem((x, p) -> (x - 0.3) * u"m", (0.0, 1.0)), ModAB())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ 0.3

    # Unitful bracket and residual with a tolerance in the units of the bracket
    f = (x, p) -> (x^2 - 2u"s^2") * u"m/s^2"
    sol = solve(IntervalNonlinearProblem(f, (0.0u"s", 2.0u"s")), ModAB(); abstol = 1.0e-12u"s")
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ sqrt(2.0) * u"s"

    # DynamicQuantities bracket with a plain zero tolerance
    tspan = (0.0 * DQ.u"s", 1.0 * DQ.u"s")
    sol = solve(IntervalNonlinearProblem((x, p) -> DQ.ustrip(x) - 0.3, tspan), ModAB(); abstol = 0.0)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ 0.3 * DQ.u"s"

    # Mixed-precision DynamicQuantities bracket: the default tolerance follows the promoted
    # type (Float64), not the Float32 left endpoint
    tspan = (DQ.Quantity(0.0f0; time = 1), 2.0 * DQ.u"s")
    f = (x, p) -> x^2 - 2.0 * DQ.u"s^2"
    for alg in (Bisection(), Falsi(), Brent(), ModAB())
        sol = solve(IntervalNonlinearProblem(f, tspan), alg)
        @test SciMLBase.successful_retcode(sol)
        @test sol.left ≤ sqrt(2.0) * DQ.u"s" ≤ sol.right
        @test sol.right - sol.left < 2 * eps(Float64)^0.8 * DQ.u"s"
    end
end

@testset "Falsi with a DynamicQuantities residual of another precision or none" begin
    # Float64 bracket and tolerance in s; the residual is a Float32 force or a plain Float64.
    # The residual test, which hands over to bisection, takes the value of `abstol` in the
    # units of the residual.
    tspan = (0.0 * DQ.u"s", 2.0 * DQ.u"s")
    abstol = 1.0e-8 * DQ.u"s"
    root = cbrt(2.0) * DQ.u"s"
    # `Float32 * DQ.u"N"` would promote to Float64, so the force is built from its dimension
    force = (x, _) -> DQ.Quantity(Float32(DQ.ustrip(x)^3 - 2), DQ.dimension(DQ.u"N"))
    plain = (x, _) -> DQ.ustrip(x)^3 - 2
    @test DQ.ustrip(force(tspan[2], nothing)) isa Float32
    for f in (force, plain)
        sol = solve(IntervalNonlinearProblem(f, tspan), Falsi(); abstol)
        @test SciMLBase.successful_retcode(sol)
        @test abs(sol.u - root) ≤ abstol
        @test sol.left ≤ root ≤ sol.right
    end
end

@testset "Falsi hands over on a DynamicQuantities residual in SI and symbolic units" begin
    # The same residual, 1e-6 (x^3 - 2) m, in SI metres and in symbolic kilometres. With
    # abstol = 1e-8 m, both hand over to bisection at the same physical residual (1e-11 km
    # for the latter, not 1e-8 km), so both take the same steps to the same bracket.
    abstol = 1.0e-8 * DQ.u"m"
    tspan = (0.0 * DQ.u"m", 2.0 * DQ.u"m")
    root = cbrt(2.0) * DQ.u"m"
    si = (x, _) -> 1.0e-6 * (DQ.ustrip(x)^3 - 2) * DQ.u"m"
    km = (x, p) -> DQ.uconvert(DQ.us"km", si(x, p))
    runs = map((si, km)) do f
        evals = Ref(0)
        counted = (x, p) -> (evals[] += 1; f(x, p))
        sol = solve(IntervalNonlinearProblem(counted, tspan), Falsi(); abstol)
        @test SciMLBase.successful_retcode(sol)
        @test sol.left ≤ root ≤ sol.right
        @test abs(sol.u - root) ≤ abstol
        (sol, evals[])
    end
    (sol_si, n_si), (sol_km, n_km) = runs
    @test n_si == n_km
    for k in (:u, :left, :right)
        @test abs(getproperty(sol_si, k) - getproperty(sol_km, k)) ≤ 2abstol
    end
end
