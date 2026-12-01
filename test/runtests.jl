using SafeTestsets
using SciMLTesting

groups = Dict{String, Any}(
    # GPU is left out of `all_groups`, so "All" does not run it.
    "GPU" => (;
        env = joinpath(@__DIR__, "GPU"), body = () -> begin
            @safetestset "GPU tests" include(joinpath("GPU", "gpu_all.jl"))
        end
    ),
)
all_groups = ["Core"]

# Enzyme cannot compile nested differentiation through the custom rules on Julia
# 1.12+: EnzymeAD/Enzyme.jl#3315.
if VERSION < v"1.12"
    nested_env = joinpath(@__DIR__, "enzyme_nested")
    nested_file = joinpath(nested_env, "enzyme_nested.jl")
    # A new process loads the sub-env's Enzyme even if Core already loaded another one.
    groups["EnzymeNested"] = (;
        env = nested_env,
        body = () -> run(
            `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $nested_file`
        ),
    )
    push!(all_groups, "EnzymeNested")
end

run_tests(;
    core = () -> begin
        @safetestset "Developer Interface" include("developer_interface.jl")
        @safetestset "DiffCache Dispatch" include("core_dispatch.jl")
        @safetestset "DiffCache ODE tests" include("core_odes.jl")
        @safetestset "DiffCache Resizing" include("core_resizing.jl")
        @safetestset "DiffCache Nested Duals" include("core_nesteddual.jl")
        @safetestset "DiffCache Sparsity Support" include("sparsity_support.jl")
        @safetestset "DiffCache with SparseConnectivityTracer" include("sparse_connectivity_tracer.jl")
        @safetestset "Enzyme Support" include("enzyme.jl")
        @safetestset "LazyBufferCache" include("lbc.jl")
        @safetestset "GeneralLazyBufferCache" include("general_lbc.jl")
        @safetestset "Zero, Copy, and Fill Dispatches" include("test_zero_copy.jl")
        @safetestset "Allocation Regression Tests" include("alloc_tests.jl")
    end,
    qa = (;
        env = joinpath(@__DIR__, "qa"),
        body = joinpath(@__DIR__, "qa", "qa.jl")
    ),
    groups,
    all = all_groups,
)
