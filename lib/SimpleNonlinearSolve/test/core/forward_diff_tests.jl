@safetestset "ForwardDiff.jl Integration: NonlinearProblem" include("forward_diff_tests__item1.jl")
@safetestset "ForwardDiff.jl Integration NonlinearLeastSquaresProblem" include("forward_diff_tests__item2.jl")
@safetestset "SimpleTrustRegion captured duals" include("forward_diff_trust_region_tests.jl")
