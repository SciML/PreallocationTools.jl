using PreallocationTools, ForwardDiff, SparseArrays, Test
using LinearAlgebra: mul!
using SparseConnectivityTracer: TracerSparsityDetector, jacobian_sparsity

const Dual4 = ForwardDiff.Dual{Nothing, Float64, 4}

stored_pattern(A) = findnz(A)[1:2]

# Warmed allocation count of a lookup, measured inside a function so that the
# arguments are not untyped globals.
function lookup_allocations(cache, ::Type{T}) where {T}
    get_tmp(cache, T)
    return @allocated get_tmp(cache, T)
end

# The stored entry (2, 2) is an explicit zero, which must stay stored.
small_prototype() = sparse([1, 2, 3], [1, 2, 3], [1.0, 0.0, 3.0], 3, 4)

@testset "Storage is proportional to the stored entries" begin
    A = sprand(1000, 1000, 1.0e-3)
    # Compile the constructors before measuring their allocations.
    DiffCache(small_prototype(), 4)
    FixedSizeDiffCache(small_prototype(), 4)
    # A dense dual workspace with chunk size 4 has 5 * 10^6 `Float64` values
    # (40 MB).
    @test @allocated(DiffCache(A, 4)) < 10^6
    @test @allocated(FixedSizeDiffCache(A, 4)) < 10^6
    @test isempty(DiffCache(A, 4).dual_du)
    @test isempty(DiffCache(A, 4; levels = 2).dual_du)
end

@testset "Sparse dual workspaces of $(nameof(C))" for C in (DiffCache, FixedSizeDiffCache)
    proto = small_prototype()
    pattern = stored_pattern(proto)
    cache = C(proto, 4)

    @test get_tmp(cache, 1.0) === cache.du
    dual = get_tmp(cache, Dual4)
    @test dual isa SparseMatrixCSC{Dual4, Int}
    @test stored_pattern(dual) == pattern
    @test all(iszero, nonzeros(dual))
    @test get_tmp(cache, Dual4) === dual
    @test get_tmp(cache, zeros(Dual4, 3, 4)) === dual
    @test lookup_allocations(cache, Dual4) == 0
    @test stored_pattern(cache.du) == pattern

    # Element types without a dual representation get sparse workspaces, too.
    big = get_tmp(cache, BigFloat)
    @test big isa SparseMatrixCSC{BigFloat, Int}
    @test stored_pattern(big) == pattern
    @test all(iszero, nonzeros(big))
    @test get_tmp(cache, BigFloat) === big
end

@testset "Nested duals of a sparse DiffCache" begin
    cache = DiffCache(small_prototype(), 1; levels = 2)
    Inner = ForwardDiff.Dual{Nothing, Float64, 1}
    Outer = ForwardDiff.Dual{Nothing, Inner, 1}
    nested = get_tmp(cache, Outer)
    @test nested isa SparseMatrixCSC{Outer, Int}
    @test stored_pattern(nested) == stored_pattern(cache.du)
    @test get_tmp(cache, Outer) === nested
end

@testset "Sparse workspaces follow the stored pattern of du" begin
    cache = DiffCache(small_prototype(), 4)
    dual = get_tmp(cache, Dual4)

    # Writing a new entry into the dual workspace changes only its pattern; the
    # next lookup restores the pattern of `du`.
    dual[3, 1] = 1.0
    restored = get_tmp(cache, Dual4)
    @test stored_pattern(restored) == stored_pattern(cache.du)
    @test get_tmp(cache, Dual4) === restored

    # A new entry stored in `du` is stored in the next dual workspace.
    cache.du[1, 4] = 2.0
    grown = get_tmp(cache, Dual4)
    @test (1, 4) in zip(stored_pattern(grown)...)
    @test stored_pattern(grown) == stored_pattern(cache.du)
end

@testset "Jacobians through sparse caches with $(nameof(C))" for C in (DiffCache, FixedSizeDiffCache)
    cache = C(sparse([1, 2, 3], [1, 2, 3], zeros(3)), 3)
    function f!(y, x)
        J = get_tmp(cache, x)
        J[1, 1] = x[1]^2
        J[2, 2] = x[1] * x[2]
        J[3, 3] = sin(x[3])
        mul!(y, J, x)
        return y
    end
    x = [1.0, 2.0, 3.0]
    expected = [
        3x[1]^2 0 0
        x[2]^2 2x[1] * x[2] 0
        0 0 sin(x[3]) + x[3] * cos(x[3])
    ]
    @test ForwardDiff.jacobian(f!, zeros(3), x) ≈ expected
    # Repeated differentiation reuses the dual workspace.
    @test ForwardDiff.jacobian(f!, zeros(3), x) ≈ expected
end

@testset "Sparsity detection through a sparse DiffCache" begin
    cache = DiffCache(sparse([1, 2, 3], [1, 2, 3], zeros(3)))
    function f!(y, x)
        J = get_tmp(cache, x)
        J[1, 1] = x[1]
        J[2, 2] = x[2] * x[3]
        J[3, 3] = x[1]
        y .= J * ones(3)
        return nothing
    end
    S = jacobian_sparsity(f!, zeros(3), rand(3), TracerSparsityDetector())
    @test S == sparse([1, 2, 2, 3], [1, 2, 3, 1], fill(true, 4), 3, 3)
end

@testset "reshape of a sparse DiffCache" begin
    for lookup_reshape_first in (false, true)
        cache = DiffCache(small_prototype(), 4)
        reshaped = reshape(cache, 6, 2)
        lookup(c, T) = get_tmp(c, T)
        if lookup_reshape_first
            r = lookup(reshaped, BigFloat)
            o = lookup(cache, BigFloat)
        else
            o = lookup(cache, BigFloat)
            r = lookup(reshaped, BigFloat)
        end
        @test o isa SparseMatrixCSC{BigFloat, Int}
        @test stored_pattern(o) == stored_pattern(cache.du)
        @test size(r) == (6, 2)
        @test size(get_tmp(reshaped, Dual4)) == (6, 2)
        @test iszero(get_tmp(reshaped, Dual4))
        @test isempty(cache.dual_du)
        @test get_tmp(cache, Dual4) isa SparseMatrixCSC{Dual4, Int}
        # The primal workspace is shared.
        get_tmp(reshaped, 1.0)[1] = 5.0
        @test cache.du[1, 1] == 5.0
    end
end

@testset "fill!, zero, and copy of a sparse DiffCache" begin
    cache = DiffCache(small_prototype(), 4)
    get_tmp(cache, Dual4)
    fill!(cache, 0)
    @test stored_pattern(cache.du) == stored_pattern(small_prototype())
    @test stored_pattern(get_tmp(cache, Dual4)) == stored_pattern(small_prototype())
    @test iszero(cache.du)

    copied = copy(cache)
    @test copied.du == cache.du
    @test copied.du !== cache.du
    @test get_tmp(copied, Dual4) isa SparseMatrixCSC{Dual4, Int}
    @test get_tmp(copied, Dual4) !== get_tmp(cache, Dual4)

    zeroed = zero(cache)
    @test iszero(zeroed.du)
    @test stored_pattern(zeroed.du) == stored_pattern(cache.du)
    @test get_tmp(zeroed, Dual4) isa SparseMatrixCSC{Dual4, Int}
    @test stored_pattern(get_tmp(zeroed, Dual4)) == stored_pattern(cache.du)
end

@testset "Size of the dual workspace of a sparse FixedSizeDiffCache" begin
    proto = small_prototype()
    cache = FixedSizeDiffCache(proto, (12,), Val{4})
    @test cache.dual_du isa SparseMatrixCSC{Dual4, Int}
    @test size(cache.dual_du) == size(proto)
    @test stored_pattern(cache.dual_du) == stored_pattern(proto)
    @test_throws "must have its length 12, got dimensions (5,)" FixedSizeDiffCache(
        proto, (5,), Val{4}
    )
end
