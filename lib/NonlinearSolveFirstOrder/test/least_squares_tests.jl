@safetestset "General NLLS Solvers" include("least_squares_tests__item1.jl")
@safetestset "Overdetermined NLLS with StaticArrays" include("least_squares_tests__item2.jl")
@safetestset "Underdetermined NLLS" include("least_squares_tests__item3.jl")
@safetestset "NLLS with a non-finite residual does not report success" include(
    "least_squares_tests__item4.jl"
)
@safetestset "Rank-deficient overdetermined NLLS" include("least_squares_tests__item5.jl")
@safetestset "Moré trust-region subproblem on hard NLLS" include(
    "least_squares_tests__item6.jl"
)
@safetestset "Trust region shrinks away from a nonfinite residual region" include(
    "least_squares_tests__item7.jl"
)
@safetestset "Moré trust-region subproblem on underdetermined NLLS" include(
    "least_squares_tests__item8.jl"
)
@safetestset "LevenbergMarquardt step acceptance" include("least_squares_tests__item9.jl")
@safetestset "Analytic sparse Jacobian with a line search" include(
    "least_squares_tests__item10.jl"
)
