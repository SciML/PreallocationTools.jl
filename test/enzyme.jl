using Enzyme
using PreallocationTools
using ForwardDiff
using LinearAlgebra: Hermitian, Symmetric
using OffsetArrays: OffsetArray
using SparseArrays
using Test

const randmat = rand(5, 3)

function claytonsample!(sto, τ, α; randmat = randmat)
    sto = get_tmp(sto, τ)
    sto .= randmat
    τ == 0 && return sto

    n = size(sto, 1)
    for i in 1:n
        v = sto[i, 2]
        u = sto[i, 1]
        sto[i, 1] = (1 - u^(-τ) + u^(-τ) * v^(-(τ / (1 + τ))))^(-1 / τ) * α
        sto[i, 2] = (1 - u^(-τ) + u^(-τ) * v^(-(τ / (1 + τ))))^(-1 / τ)
    end
    return sto
end

@testset "Forward mode, direct arguments" begin
    sto = similar(randmat)
    stod = DiffCache(sto)

    d_fwd = ForwardDiff.derivative(τ -> claytonsample!(stod, τ, 0.0), 0.3)

    d_const = only(
        Enzyme.autodiff(
            Forward, claytonsample!, Const(stod), Duplicated(0.3, 1.0), Const(0.0)
        )
    )
    @test d_const ≈ d_fwd

    d_dup = only(
        Enzyme.autodiff(
            Forward, claytonsample!,
            Duplicated(stod, Enzyme.make_zero(stod)), Duplicated(0.3, 1.0), Const(0.0)
        )
    )
    @test d_dup ≈ d_fwd

    d_α = only(
        Enzyme.autodiff(
            Forward, claytonsample!, Const(stod), Const(0.3), Duplicated(0.0, 1.0)
        )
    )
    d_α_fwd = reshape(
        ForwardDiff.jacobian(x -> claytonsample!(stod, x[1], x[2]), [0.3; 0.0])[:, 2],
        size(sto)
    )
    @test d_α ≈ d_α_fwd
end

@testset "Forward mode, cache enclosed in the function" begin
    stod = DiffCache(similar(randmat))
    clo = τ -> sum(claytonsample!(stod, τ, 0.0))
    d_enz = only(Enzyme.autodiff(Forward, Const(clo), Duplicated(0.3, 1.0)))
    @test d_enz ≈ ForwardDiff.derivative(clo, 0.3)
end

function withp(τ, p)
    tmp = get_tmp(p.cache, τ)
    copyto!(tmp, p.mat)
    @. tmp = tmp * τ^2
    return sum(abs2, tmp)
end

# Broadcasting a `Const` array into the cache buffer (`@. tmp = p.mat * τ^2`)
# trips Enzyme's static activity analysis for reasons unrelated to
# PreallocationTools (the same happens with a plain `Duplicated` buffer);
# Enzyme prescribes `set_runtime_activity` for that pattern, which the rules
# support as well.
function withp_bcast(τ, p)
    tmp = get_tmp(p.cache, τ)
    @. tmp = p.mat * τ^2
    return sum(abs2, tmp)
end

@testset "Forward mode, cache stored in p" begin
    p = (cache = DiffCache(similar(randmat)), mat = randmat)
    d_fwd = ForwardDiff.derivative(τ -> withp(τ, p), 0.3)

    d_constp = only(Enzyme.autodiff(Forward, withp, Duplicated(0.3, 1.0), Const(p)))
    @test d_constp ≈ d_fwd

    d_dupp = only(
        Enzyme.autodiff(
            Forward, withp, Duplicated(0.3, 1.0), Duplicated(p, Enzyme.make_zero(p))
        )
    )
    @test d_dupp ≈ d_fwd

    d_rta = only(
        Enzyme.autodiff(
            set_runtime_activity(Forward), withp_bcast, Duplicated(0.3, 1.0), Const(p)
        )
    )
    @test d_rta ≈ d_fwd

    d_rta_dup = only(
        Enzyme.autodiff(
            set_runtime_activity(Forward), withp_bcast, Duplicated(0.3, 1.0),
            Duplicated(p, Enzyme.make_zero(p))
        )
    )
    @test d_rta_dup ≈ d_fwd
end

@testset "Forward mode, batched" begin
    stod = DiffCache(similar(randmat))
    loss(τ, cache) = sum(abs2, claytonsample!(cache, τ, 0.0))
    d_fwd = ForwardDiff.derivative(τ -> loss(τ, stod), 0.3)

    d_batch = only(
        Enzyme.autodiff(
            Forward, loss, BatchDuplicated(0.3, (1.0, 2.0)), Const(stod)
        )
    )
    @test d_batch[1] ≈ d_fwd
    @test d_batch[2] ≈ 2 * d_fwd
end

@testset "Enzyme over ForwardDiff" begin
    stod = DiffCache(similar(randmat))
    inner(τ) = sum(claytonsample!(stod, τ, 0.0))
    fdderiv(τ) = ForwardDiff.derivative(inner, τ)

    d2_fd = ForwardDiff.derivative(fdderiv, 0.3)
    # `set_runtime_activity` is needed for `sto .= randmat` on the dual-valued
    # buffer view, an Enzyme static activity analysis limitation unrelated to
    # PreallocationTools.
    d2_enz = only(
        Enzyme.autodiff(
            set_runtime_activity(Forward), Const(fdderiv), Duplicated(0.3, 1.0)
        )
    )
    @test d2_enz ≈ d2_fd

    # The first derivative computed inside the Enzyme pass must be untouched:
    # the Enzyme shadow must not alias the ForwardDiff dual buffer.
    @test fdderiv(0.3) ≈ ForwardDiff.derivative(inner, 0.3)
end

@testset "Second order: reverse-mode Enzyme over ForwardDiff" begin
    stod = DiffCache(similar(randmat))
    fdderiv(τ, cache) = ForwardDiff.derivative(σ -> sum(claytonsample!(cache, σ, 0.0)), τ)
    d2_fd = ForwardDiff.derivative(τ -> fdderiv(τ, stod), 0.3)

    d2_enz = Enzyme.autodiff(
        set_runtime_activity(Reverse), fdderiv, Active, Active(0.3), Const(stod)
    )[1][1]
    @test d2_enz ≈ d2_fd
end

@testset "Second order: Enzyme with a scalar cache selector" begin
    function scalar_loss(x, cache)
        buffer = get_tmp(cache, x)
        buffer[1] = x^2
        return buffer[1]^2
    end
    dloss(x, cache) = only(Enzyme.autodiff(Forward, scalar_loss, Duplicated(x, 1.0), Const(cache)))
    x = -0.75
    for cache in (DiffCache(zeros(1)), FixedSizeDiffCache(zeros(1), 1))
        @test only(
            Enzyme.autodiff(
                set_runtime_activity(Forward), Const(dloss), Duplicated(x, 1.0), Const(cache)
            )
        ) == 12x^2
    end
end

@testset "Second order: Enzyme over Enzyme" begin
    stod = DiffCache(similar(randmat))
    loss(τ, cache) = sum(abs2, claytonsample!(cache, τ, 0.0))
    d2_fd = ForwardDiff.derivative(
        τ -> ForwardDiff.derivative(σ -> loss(σ, stod), τ), 0.3
    )

    dloss_f(τ, cache) = only(
        Enzyme.autodiff(Forward, loss, Duplicated(τ, 1.0), Const(cache))
    )
    dloss_r(τ, cache) = Enzyme.autodiff(Reverse, loss, Active, Active(τ), Const(cache))[1][1]

    # Forward over forward. Both nesting levels resolve a hidden shadow for
    # the same cache; the tests below rely on the registry keeping the
    # forward-rule and reverse-rule lanes disjoint so the levels never share
    # a shadow buffer in mixed-mode nesting.
    d2_ff = only(
        Enzyme.autodiff(
            set_runtime_activity(Forward), Const(dloss_f), Duplicated(0.3, 1.0), Const(stod)
        )
    )
    @test d2_ff ≈ d2_fd

    # Forward over reverse.
    d2_fr = only(
        Enzyme.autodiff(
            set_runtime_activity(Forward), Const(dloss_r), Duplicated(0.3, 1.0), Const(stod)
        )
    )
    @test d2_fr ≈ d2_fd

    # Reverse over forward.
    d2_rf = Enzyme.autodiff(
        set_runtime_activity(Reverse), dloss_f, Active, Active(0.3), Const(stod)
    )[1][1]
    @test d2_rf ≈ d2_fd
end

function twofetch(τ, cache)
    a = get_tmp(cache, τ)
    fill!(a, τ)
    b = get_tmp(cache, τ)
    return sum(b)
end

@testset "Repeated get_tmp aliases the same shadow" begin
    cache = DiffCache(zeros(4))
    d = only(Enzyme.autodiff(Forward, twofetch, Duplicated(0.5, 1.0), Const(cache)))
    @test d ≈ 4.0

    g = Enzyme.autodiff(Reverse, twofetch, Active, Active(0.5), Const(cache))
    @test g[1][1] ≈ 4.0
end

@testset "Reverse mode, scalar input" begin
    stod = DiffCache(similar(randmat))
    loss(τ, cache) = sum(abs2, claytonsample!(cache, τ, 0.0))
    d_fwd = ForwardDiff.derivative(τ -> loss(τ, stod), 0.3)

    g_const = Enzyme.autodiff(Reverse, loss, Active, Active(0.3), Const(stod))
    @test g_const[1][1] ≈ d_fwd

    g_dup = Enzyme.autodiff(
        Reverse, loss, Active, Active(0.3), Duplicated(stod, Enzyme.make_zero(stod))
    )
    @test g_dup[1][1] ≈ d_fwd
end

function fode!(du, u, p)
    tmp = get_tmp(p.cache, u)
    @. tmp = u * p.a
    @. du = tmp^2
    return nothing
end

@testset "Reverse mode, mutating ODE-style function" begin
    u = rand(4)
    du = zeros(4)
    p = (cache = DiffCache(zeros(4)), a = 2.5)

    bdu = ones(4)
    bu = zeros(4)
    Enzyme.autodiff(
        Reverse, fode!, Const, Duplicated(du, bdu), Duplicated(u, bu), Const(p)
    )
    @test bu ≈ 2 .* p.a^2 .* u
end

@testset "Forward-mode use does not poison later reverse-mode use" begin
    stod = DiffCache(similar(randmat))
    loss(τ, cache) = sum(abs2, claytonsample!(cache, τ, 0.0))
    d_fwd = ForwardDiff.derivative(τ -> loss(τ, stod), 0.3)

    only(Enzyme.autodiff(Forward, loss, Duplicated(0.3, 1.0), Const(stod)))
    g = Enzyme.autodiff(Reverse, loss, Active, Active(0.3), Const(stod))
    @test g[1][1] ≈ d_fwd
end

function lbcfun(u, lbc)
    tmp = lbc[u]
    @. tmp = 2 * u
    return sum(abs2, tmp)
end

function lbcsized(u, lbc)
    tmp = lbc[u, 2]
    tmp[1] = u[1]^2
    tmp[2] = u[2]^3
    return tmp[1] + tmp[2]
end

@testset "LazyBufferCache" begin
    lbc = LazyBufferCache()
    u = rand(4)

    d = only(Enzyme.autodiff(Forward, lbcfun, Duplicated(u, ones(4)), Const(lbc)))
    @test d ≈ sum(8 .* u)

    bu = zeros(4)
    Enzyme.autodiff(Reverse, lbcfun, Active, Duplicated(u, bu), Const(lbc))
    @test bu ≈ 8 .* u

    bu2 = zeros(4)
    Enzyme.autodiff(Reverse, lbcsized, Active, Duplicated(u, bu2), Const(lbc))
    @test bu2 ≈ [2 * u[1], 3 * u[2]^2, 0.0, 0.0]

    lbc_dup = LazyBufferCache()
    bu3 = zeros(4)
    Enzyme.autodiff(
        Reverse, lbcfun, Active, Duplicated(u, bu3),
        Duplicated(lbc_dup, Enzyme.make_zero(lbc_dup))
    )
    @test bu3 ≈ 8 .* u
end

function fscfun(u, cache)
    tmp = get_tmp(cache, u)
    @. tmp = u^2
    return sum(tmp)
end

@testset "FixedSizeDiffCache" begin
    u = rand(4)
    fsc = FixedSizeDiffCache(zeros(4))

    d = only(Enzyme.autodiff(Forward, fscfun, Duplicated(u, ones(4)), Const(fsc)))
    @test d ≈ sum(2 .* u)

    bu = zeros(4)
    Enzyme.autodiff(Reverse, fscfun, Active, Duplicated(u, bu), Const(fsc))
    @test bu ≈ 2 .* u

    d2 = only(
        Enzyme.autodiff(
            Forward, fscfun, Duplicated(u, ones(4)),
            Duplicated(fsc, Enzyme.make_zero(fsc))
        )
    )
    @test d2 ≈ sum(2 .* u)
end

# Writes only stored entries of the bidiagonal pattern below.
function sparsefun(u, cache)
    P = get_tmp(cache, u)
    for i in firstindex(u):(lastindex(u) - 1)
        P[i + 1, i] = u[i]^2
    end
    return sum(nonzeros(P))
end

@testset "Sparse prototype, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    n = 4
    proto = spdiagm(-1 => ones(n - 1), 0 => zeros(n))
    proto_pattern = findnz(proto)[1:2]
    cache = make_cache(proto)
    u = rand(n)
    expected = [2 .* u[1:(n - 1)]; 0.0]

    d = only(Enzyme.autodiff(Forward, sparsefun, Duplicated(u, ones(n)), Const(cache)))
    @test d ≈ sum(expected)

    bu = zeros(n)
    Enzyme.autodiff(Reverse, sparsefun, Active, Duplicated(u, bu), Const(cache))
    @test bu ≈ expected
    @test findnz(cache.du)[1:2] == proto_pattern
    @test findnz(proto)[1:2] == proto_pattern

    # Enzyme indexes the stored values of the hidden shadow of a `Const` cache
    # with positions computed from the primal's pattern, so the shadow must have
    # the same stored pattern.
    ext = Base.get_extension(PreallocationTools, :PreallocationToolsEnzymeCoreExt)
    @test findnz(ext.constshadow(cache, 1, false).du)[1:2] == findnz(proto)[1:2]
end

# Writes every stored value of the workspace, whatever its stored pattern.
function storedfun(u, cache)
    P = get_tmp(cache, u)
    rows, vals = rowvals(P), nonzeros(P)
    for j in axes(P, 2), k in nzrange(P, j)
        vals[k] = u[rows[k]]^2
    end
    return sum(vals)
end

storedpattern(A) = findnz(A)[1:2]

@testset "Sparse prototype with a growing stored pattern, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    ext = Base.get_extension(PreallocationTools, :PreallocationToolsEnzymeCoreExt)
    cache = make_cache(sparse([1], [1], [0.0], 3, 3))
    u = [1.0, 2.0, 3.0]

    d = only(Enzyme.autodiff(Forward, storedfun, Duplicated(u, [1.0, 0, 0]), Const(cache)))
    @test d ≈ 2

    # Entries stored in the primal workspace between differentiations must be
    # stored in the hidden shadow as well.
    cache.du[3, 3] = 1
    d = only(Enzyme.autodiff(Forward, storedfun, Duplicated(u, [0.0, 0, 1]), Const(cache)))
    @test d ≈ 6
    @test storedpattern(ext.constshadow(cache, 1, false).du) == storedpattern(cache.du)

    cache.du[2, 1] = 1
    bu = zeros(3)
    Enzyme.autodiff(Reverse, storedfun, Active, Duplicated(u, bu), Const(cache))
    @test bu ≈ [2, 4, 6]
    @test storedpattern(ext.constshadow(cache, 1, true).du) == storedpattern(cache.du)
end

@testset "Sparse dual workspace allocated before the pattern grows, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    ext = Base.get_extension(PreallocationTools, :PreallocationToolsEnzymeCoreExt)
    cache = make_cache(sparse([1], [1], [0.0], 3, 3))
    w = [1.0, 2.0, 3.0]
    inner(σ) = storedfun(σ .* w, cache)
    fdderiv(σ) = ForwardDiff.derivative(inner, σ)

    # Allocates the dual workspace with the stored pattern {(1, 1)}.
    @test fdderiv(0.5) ≈ w[1]^2
    cache.du[3, 3] = 1
    T = only(keys(cache.typed_du))

    d2 = only(
        Enzyme.autodiff(set_runtime_activity(Forward), Const(fdderiv), Duplicated(0.5, 1.0))
    )
    @test d2 ≈ 2 * w[1]^2
    # The shadow of the dual workspace has the stored pattern of the primal dual
    # workspace, not that of the grown primal workspace.
    @test storedpattern(ext.constshadow(cache, 1, false).typed_du[T]) ==
        storedpattern(cache.typed_du[T])
end

# Writes both stored diagonal entries of a 2×2 workspace.
function diagonalfun(x, cache)
    P = get_tmp(cache, x)
    P[1, 1] = x[1]^2
    P[2, 2] = x[2]^2
    return P[1, 1] + P[2, 2]
end

@testset "Wrapped sparse prototype, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    for u in (view(spdiagm(0 => zeros(3)), 1:2, 1:2), transpose(spdiagm(0 => zeros(2))))
        cache = make_cache(u)
        x = [2.0, 3.0]

        d = only(Enzyme.autodiff(Forward, diagonalfun, Duplicated(x, [1.0, 0.0]), Const(cache)))
        @test d ≈ 4

        bx = zeros(2)
        Enzyme.autodiff(Reverse, diagonalfun, Active, Duplicated(x, bx), Const(cache))
        @test bx ≈ [4, 6]
    end
end

# Writes both stored entries of a length-4 sparse vector stored at indices 1 and 3.
function sparsevecfun(x, cache)
    P = get_tmp(cache, x)
    P[1] = x[1]^2
    P[3] = x[2]^2
    return P[1] + P[3]
end

@testset "Sparse vector prototype with unassigned stored values, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    unassigned_proto() = similar(sparsevec([1, 3], [0.0, 0.0], 4), Real)
    x = [2.0, 3.0]

    proto = unassigned_proto()
    @test !any(i -> isassigned(nonzeros(proto), i), eachindex(nonzeros(proto)))
    cache = make_cache(proto)
    d = only(Enzyme.autodiff(Forward, sparsevecfun, Duplicated(x, [1.0, 0.0]), Const(cache)))
    @test d ≈ 4

    proto = unassigned_proto()
    @test !any(i -> isassigned(nonzeros(proto), i), eachindex(nonzeros(proto)))
    cache = make_cache(proto)
    bx = zeros(2)
    Enzyme.autodiff(Reverse, sparsevecfun, Active, Duplicated(x, bx), Const(cache))
    @test bx ≈ [4, 6]
end

const STALE_SHADOW = "the stored pattern of the workspace changed after the shadow was created"

@testset "Sparse shadow created before the stored pattern grows, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    u = [1.0, 2.0, 3.0]
    for make_shadow in (Enzyme.make_zero, zero)
        cache = make_cache(sparse([1], [1], [0.0], 3, 3))
        shadow = make_shadow(cache)
        d = only(Enzyme.autodiff(Forward, storedfun, Duplicated(u, [1.0, 0, 0]), Duplicated(cache, shadow)))
        @test d ≈ 2

        cache.du[3, 3] = 1
        @test_throws STALE_SHADOW Enzyme.autodiff(
            Forward, storedfun, Duplicated(u, [0.0, 0, 1]), Duplicated(cache, shadow)
        )
        bu = zeros(3)
        @test_throws STALE_SHADOW Enzyme.autodiff(
            Reverse, storedfun, Active, Duplicated(u, bu), Duplicated(cache, shadow)
        )
        # The shadow is left as it was.
        @test length(nonzeros(shadow.du)) == 1

        shadow = make_shadow(cache)
        d = only(Enzyme.autodiff(Forward, storedfun, Duplicated(u, [0.0, 0, 1]), Duplicated(cache, shadow)))
        @test d ≈ 6
        Enzyme.autodiff(Reverse, storedfun, Active, Duplicated(u, bu), Duplicated(cache, make_shadow(cache)))
        @test bu ≈ [2, 0, 6]
    end
end

storedvals(u, cache) = (storedfun(u, cache); copy(nonzeros(get_tmp(cache, u))))

@testset "Sparse shadow created before the stored pattern shrinks, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    u = [1.0, 2.0, 3.0]
    for make_shadow in (Enzyme.make_zero, zero)
        cache = make_cache(sparse([1, 3], [1, 3], [0.0, 1.0], 3, 3))
        shadow = make_shadow(cache)
        dropzeros!(cache.du)
        @test_throws STALE_SHADOW Enzyme.autodiff(
            Forward, storedvals, Duplicated(u, [0.0, 0, 1]), Duplicated(cache, shadow)
        )
        bu = zeros(3)
        @test_throws STALE_SHADOW Enzyme.autodiff(
            Reverse, storedfun, Active, Duplicated(u, bu), Duplicated(cache, shadow)
        )
        @test length(nonzeros(shadow.du)) == 2

        d = only(
            Enzyme.autodiff(
                Forward, storedvals, Duplicated(u, [0.0, 0, 1]), Duplicated(cache, make_shadow(cache))
            )
        )
        @test d == [6.0]
    end
end

@testset "Wrapped sparse shadow created before the stored pattern grows, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    # (1, 1) lies in the 2×2 view; (3, 2) lies outside of it.
    P = sparse([1, 3], [1, 2], [0.0, 5.0], 3, 2)
    cache = make_cache(view(P, 1:2, :))
    shadow = make_cache(view(copy(P), 1:2, :))
    dP = parent(shadow.du)
    nonzeros(dP) .= [0.0, 7.0]
    parent(cache.du)[2, 2] = 1
    x = [2.0, 3.0]
    @test_throws STALE_SHADOW Enzyme.autodiff(
        Reverse, diagonalfun, Active, Duplicated(x, zeros(2)), Duplicated(cache, shadow)
    )
    @test copy(dP) == sparse([1, 3], [1, 2], [0.0, 7.0], 3, 2)

    bx = zeros(2)
    Enzyme.autodiff(Reverse, diagonalfun, Active, Duplicated(x, bx), Duplicated(cache, zero(cache)))
    @test bx ≈ [4, 6]
end

@testset "Copies of wrapped sparse caches as shadows, $name" for (name, make_cache) in (
        ("DiffCache", DiffCache), ("FixedSizeDiffCache", FixedSizeDiffCache),
    )
    for u in (view(spdiagm(0 => zeros(3)), 1:2, 1:2), transpose(spdiagm(0 => zeros(2))))
        cache = make_cache(u)
        x = [2.0, 3.0]
        for shadow in (copy(cache), zero(cache))
            d = only(Enzyme.autodiff(Forward, diagonalfun, Duplicated(x, [1.0, 0.0]), Duplicated(cache, shadow)))
            @test d ≈ 4
        end
    end
end

@testset "zeroinit! of sparse-backed shadows keeps the stored pattern" begin
    ext = Base.get_extension(PreallocationTools, :PreallocationToolsEnzymeCoreExt)
    S = sparse([1, 2, 4], [1, 3, 4], [1.0, 2.0, 3.0], 4, 4)
    pattern = findnz(S)[1:2]
    for buf in (S, reshape(S, 2, 8), transpose(S), view(S, :, 2:4))
        nonzeros(S) .= 1
        @test ext.zeroinit!(buf) === buf
        @test findnz(S)[1:2] == pattern
        @test all(iszero, nonzeros(S))
    end
end

# Writes through `c1` and reads the same entry through `c2`.
function aliasfun(x, c1, c2, ::Val{reversed}) where {reversed}
    P, Q = reversed ? (get_tmp(c2, x), get_tmp(c1, x)) : (get_tmp(c1, x), get_tmp(c2, x))
    P[2] = x[1]^2
    return Q[2]
end

@testset "Reshapes of a Const $name share shadows" for (name, proto) in (
        ("sparse matrix", spdiagm(-1 => ones(1), 0 => zeros(2))),
        ("dense matrix", zeros(2, 2)), ("dense vector", zeros(4)),
    )
    # Each lookup order makes either cache the first one to get a shadow.
    for reversed in (false, true), dims in ((4,), (2, 2), (1, 4))
        cache = DiffCache(copy(proto))
        args = (Const(cache), Const(reshape(cache, dims)), Const(Val(reversed)))
        d = only(Enzyme.autodiff(Forward, aliasfun, Duplicated([3.0], [1.0]), args...))
        @test d ≈ 6
        bx = [0.0]
        Enzyme.autodiff(Reverse, aliasfun, Active, Duplicated([3.0], bx), args...)
        @test bx ≈ [6]
    end
end

# Collects garbage between two lookups of the same cache.
function gcfun(x, cache)
    P = get_tmp(cache, x)
    P[2] = x[1]^2
    GC.gc()
    return get_tmp(cache, x)[2]
end

@testset "Shadows of Const caches with immutable workspaces survive GC" begin
    for cache in (
            DiffCache(view(spdiagm(-1 => ones(2), 0 => zeros(3)), 1:2, 1:2)),
            reshape(DiffCache(spdiagm(-1 => ones(1), 0 => zeros(2))), 4),
        )
        d = only(Enzyme.autodiff(Forward, gcfun, Duplicated([3.0], [1.0]), Const(cache)))
        @test d ≈ 6
        bx = [0.0]
        Enzyme.autodiff(Reverse, gcfun, Active, Duplicated([3.0], bx), Const(cache))
        @test bx ≈ [6]
    end
end

@testset "Const caches wrapping the same $name share primal shadows" for (name, proto) in (
        ("sparse matrix", spdiagm(-1 => ones(1), 0 => zeros(2))),
        ("dense matrix", zeros(2, 2)), ("dense vector", zeros(4)),
    )
    for reversed in (false, true), dims in ((4,), (2, 2), (1, 4))
        u = copy(proto)
        c1, c2 = DiffCache(u), DiffCache(u)
        for pair in ((c1, c2), (reshape(c1, dims), c2), (reshape(c1, dims), reshape(c2, dims)))
            args = (Const.(pair)..., Const(Val(reversed)))
            d = only(Enzyme.autodiff(Forward, aliasfun, Duplicated([3.0], [1.0]), args...))
            @test d ≈ 6
            bx = [0.0]
            Enzyme.autodiff(Reverse, aliasfun, Active, Duplicated([3.0], bx), args...)
            @test bx ≈ [6]
        end
    end
end

@testset "Const caches wrapping the same array keep separate dual shadows" begin
    ext = Base.get_extension(PreallocationTools, :PreallocationToolsEnzymeCoreExt)
    u = zeros(4)
    c1, c2 = DiffCache(u, 2), DiffCache(u, 2)
    for rev in (false, true)
        s1, s2 = ext.constshadow(c1, 1, rev), ext.constshadow(c2, 1, rev)
        @test s1.du === s2.du
        @test s1.du !== u
        @test s1.dual_du !== s2.dual_du
        @test s1.typed_du !== s2.typed_du
    end
end

@testset "Repeated lookups of an unreshaped Const cache reuse its shadow" begin
    ext = Base.get_extension(PreallocationTools, :PreallocationToolsEnzymeCoreExt)
    for cache in (DiffCache(zeros(4)), DiffCache(zeros(2, 2)), FixedSizeDiffCache(zeros(4)))
        for rev in (false, true)
            @test ext.constshadow(cache, 1, rev) === ext.constshadow(cache, 1, rev)
        end
    end
end

# Writes x^2 through `c1` at index `i1` and reads it through `c2` at index `i2`.
function overlapfun(x, c1, c2, i1, i2)
    P, Q = get_tmp(c1, x), get_tmp(c2, x)
    P[i1...] = x[1]^2
    return Q[i2...]
end

function overlapderivs(c1, c2, i1, i2)
    args = (Const(c1), Const(c2), Const(i1), Const(i2))
    d = only(Enzyme.autodiff(Forward, overlapfun, Duplicated([3.0], [1.0]), args...))
    bx = [0.0]
    Enzyme.autodiff(Reverse, overlapfun, Active, Duplicated([3.0], bx), args...)
    return d, only(bx)
end

@testset "Const caches wrapping overlapping views of a $name share primal shadows" for (name, S) in (
        ("sparse matrix", spdiagm(-1 => ones(1), 0 => zeros(2))), ("dense matrix", zeros(2, 2)),
    )
    # Entry (2, 1) of `S` in each wrapper.
    for (w, i2) in ((view(S, :, 1), (2,)), (transpose(S), (1, 2)), (view(S, 2:2, 1:2), (1, 1)))
        @test all(overlapderivs(DiffCache(S), DiffCache(w), (2, 1), i2) .≈ 6)
        @test all(overlapderivs(DiffCache(w), DiffCache(S), i2, (2, 1)) .≈ 6)
    end
end

@testset "Reshapes of a Const cache with an offset workspace" begin
    cache = DiffCache(OffsetArray(zeros(2, 2), -1, -1))
    r = reshape(cache, 4)
    # Separate calls: the cache gets a shadow first, then its reshape alone.
    @test all(overlapderivs(cache, cache, (0, 1), (0, 1)) .≈ 6)
    @test all(overlapderivs(r, r, (3,), (3,)) .≈ 6)
    @test all(overlapderivs(cache, r, (0, 1), (3,)) .≈ 6)
end

@testset "Reshapes of a Const cache with an offset sparse workspace" begin
    S = sparse([2, 4], [1, 2], [0.0, 7.0], 4, 2)
    # Entry (2, 1) of `S` in each cache; each order looks up either cache first.
    for reversed in (false, true)
        cache = DiffCache(OffsetArray(copy(S), -1, -1))
        r = reshape(cache, 8)
        derivs = reversed ? overlapderivs(r, cache, (2,), (1, 0)) : overlapderivs(cache, r, (1, 0), (2,))
        @test all(derivs .≈ 6)
    end
end

# `resize!` of a vector sharing its data with a matrix is supported (and
# reallocates the vector) only on newer Julia versions.
VERSION >= v"1.12" && @testset "Const caches whose workspaces stop sharing storage" begin
    v = zeros(4)
    m = reshape(v, 2, 2)
    cv, cm = DiffCache(v), DiffCache(m)
    @test all(overlapderivs(cv, cm, (2,), (2, 1)) .≈ 6)
    resize!(cv, 1000)
    @test pointer(v) != pointer(m)
    @test all(overlapderivs(cm, cm, (2, 1), (2, 1)) .≈ 6)
    @test all(overlapderivs(cv, cv, (1000,), (1000,)) .≈ 6)
    @test all(overlapderivs(cm, cm, (2, 1), (2, 1)) .≈ 6)
end

@testset "Const caches sharing the storage of a reallocated vector share shadows" begin
    # Each order makes either cache the first one looked up after `resize!`.
    for reversed in (false, true)
        v = zeros(4)
        cv = DiffCache(v)
        @test all(overlapderivs(cv, cv, (2,), (2,)) .≈ 6)
        p = pointer(v)
        resize!(cv, 1000)
        @test pointer(v) != p
        cm = DiffCache(reshape(v, 10, 100))
        # Entry 12 of `v` is entry (2, 2) of the matrix.
        derivs = reversed ? overlapderivs(cm, cv, (2, 2), (12,)) : overlapderivs(cv, cm, (12,), (2, 2))
        @test all(derivs .≈ 6)
    end
end

# Writes entry (2, 1) of the parent of a workspace storing its lower triangle
# and reads it as entry (1, 2) of the workspace.
function lowertrianglefun(x, cache)
    W = get_tmp(cache, x)
    parent(W)[2, 1] = x[1]^2
    return W[1, 2]
end

@testset "Shadows of Const caches with $W workspaces keep the stored triangle" for W in (Symmetric, Hermitian)
    cache = DiffCache(W(zeros(2, 2), :L))
    d = only(Enzyme.autodiff(Forward, lowertrianglefun, Duplicated([3.0], [1.0]), Const(cache)))
    @test d ≈ 6
    bx = [0.0]
    Enzyme.autodiff(Reverse, lowertrianglefun, Active, Duplicated([3.0], bx), Const(cache))
    @test bx ≈ [6]
end

@noinline function differentiated_workspace()
    u = zeros(4)
    @test all(overlapderivs(DiffCache(u), DiffCache(u), (2,), (2,)) .≈ 6)
    return WeakRef(u)
end

@testset "Shadows of Const caches do not keep their workspaces alive" begin
    ref = differentiated_workspace()
    for _ in 1:3
        GC.gc()
    end
    @test ref.value === nothing
end
