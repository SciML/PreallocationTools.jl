using Test
import TOML

# Runs the real `runtests.jl` inside a throwaway package, so that dependency
# selection and group dispatch are observed from fresh processes.
const MINIMUM_STACK = [
    "Enzyme" => v"0.13.181",
    "EnzymeCore" => v"0.8.21",
    "Enzyme_jll" => v"0.0.281+0",
]

const PROBE_SETUP = """
using Pkg
Pkg.add(["Pkg", "TOML", "SafeTestsets", "SciMLTesting"])
if !isempty(ARGS)
    specs = map(ARGS) do arg
        name, version = split(arg, '=')
        Pkg.PackageSpec(; name, version = VersionNumber(version))
    end
    Pkg.add(specs)
    Pkg.rm([spec.name for spec in specs[2:end]])
end
"""

function run_isolated(env, args, vars...)
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    cmd = addenv(
        `$julia --startup-file=no --project=$env $args`,
        "JULIA_LOAD_PATH" => Sys.iswindows() ? "@;@stdlib" : "@:@stdlib",
        "JULIA_PKG_PRECOMPILE_AUTO" => "0", vars...
    )
    ok, output = mktemp() do path, io
        success(pipeline(cmd; stdout = io, stderr = io)), read(path, String)
    end
    ok || println(output)
    return ok, output
end

function write_fixture(dir)
    testdir = joinpath(dir, "test")
    mkpath(joinpath(dir, "src"))
    mkpath(joinpath(testdir, "qa"))
    write(
        joinpath(dir, "Project.toml"),
        """
        name = "RunnerSetupProbe"
        uuid = "b4f52f4d-a6a0-4f51-a44d-75b60ee62367"
        version = "0.1.0"
        """
    )
    write(joinpath(dir, "src", "RunnerSetupProbe.jl"), "module RunnerSetupProbe\nend\n")
    runtests = read(joinpath(@__DIR__, "runtests.jl"), String)
    write(joinpath(testdir, "runtests.jl"), runtests)
    for m in eachmatch(r"include\(\"([^\"]+)\"\)", runtests)
        touch(joinpath(testdir, m[1]))
    end
    write(
        joinpath(testdir, "developer_interface.jl"),
        """
        using Pkg
        for info in values(Pkg.dependencies())
            println("CORE_ENTRY ", info.name, "=", info.version)
        end
        """
    )
    write(
        joinpath(testdir, "qa", "Project.toml"),
        """
        [deps]
        SafeTestsets = "1bc83da4-3b8d-516f-aca4-4fe02f6d838f"
        Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
        """
    )
    write(
        joinpath(testdir, "qa", "qa.jl"),
        """
        enzyme = Base.PkgId(Base.UUID("7da242da-08ed-463a-9acd-ee780be4f1d9"), "Enzyme")
        println("QA_BODY Enzyme located: ", Base.locate_package(enzyme) !== nothing)
        """
    )
    return joinpath(testdir, "runtests.jl")
end

function run_probe(root, group, stack)
    env = mkpath(joinpath(root, group, "env"))
    args = ["$name=$version" for (name, version) in stack]
    ok, output = run_isolated(env, `-e $PROBE_SETUP $args`)
    ok || return ok, output
    runtests = write_fixture(joinpath(root, group, "package"))
    return run_isolated(env, `$runtests`, "GROUP" => group)
end

VERSION < v"1.11" && mktempdir() do root
    @testset "Core keeps a minimum Enzyme stack" begin
        ok, output = run_probe(root, "Core", MINIMUM_STACK)
        @test ok
        for (name, version) in MINIMUM_STACK
            @test occursin("CORE_ENTRY $name=$version\n", output)
        end
    end
    @testset "QA runs without Enzyme" begin
        ok, output = run_probe(root, "QA", [])
        @test ok
        @test occursin("QA_BODY Enzyme located: false", output)
    end
end

@testset "Core resolves Enzyme with LLVM 9" begin
    root = dirname(@__DIR__)
    project = TOML.parsefile(joinpath(root, "Project.toml"))
    mktempdir() do env
        write(
            joinpath(env, "Project.toml"),
            """
            [deps]
            Enzyme = "$(project["extras"]["Enzyme"])"
            ForwardDiff = "$(project["extras"]["ForwardDiff"])"
            GPUCompiler = "61eb1bfa-7361-4325-ad38-22787b887f55"
            LLVM = "929cbde3-209d-540e-8aea-75f648917ca0"

            [compat]
            Enzyme = "$(project["compat"]["Enzyme"])"
            ForwardDiff = "$(project["compat"]["ForwardDiff"])"
            GPUCompiler = "=2.10.1"
            LLVM = "9"
            """
        )
        probe = """
        using Pkg, Test
        Pkg.develop(path = ARGS[1])
        using Enzyme, ForwardDiff, PreallocationTools
        @testset "Resolved Enzyme stack" begin
            @test pkgversion(Enzyme) == v"0.13.218"
            include(ARGS[2])
        end
        """
        scalar_test = joinpath(@__DIR__, "enzyme_scalar_cache.jl")
        ok, _ = run_isolated(env, `-e $probe $root $scalar_test`)
        @test ok
    end
end
