module PreallocationToolsEnzymeCoreExt

using PreallocationTools: PreallocationTools, DiffCache, FixedSizeDiffCache, LazyBufferCache, get_tmp,
    _promotes_to_primal, _typed_tmp
using PreallocationTools: Adapt
using EnzymeCore: EnzymeRules, Annotation, Const, Duplicated, BatchDuplicated,
    MixedDuplicated, BatchMixedDuplicated, Active

# The buffers handed out by `get_tmp` are scratch space: the documented contract
# is that they are fully written within the function that fetches them before
# being read, and no data stored in them is relied upon across separate calls
# into the differentiated program. Under that contract, custom rules only need
# to hand Enzyme a shadow buffer with the same type, shape and aliasing
# structure as the primal buffer (and, for sparse buffers, the same stored
# pattern; see `matchshadow!`):
#
#   * If the cache itself is `Duplicated`/`BatchDuplicated` (e.g. it lives in a
#     `Duplicated` parameter struct), the shadow cache already exists and the
#     shadow buffer is simply `get_tmp(shadow_cache, u)`.
#   * If the cache is `Const` (e.g. it lives in a `Const` parameter struct or a
#     `Const` closure), a shadow buffer still has to come from somewhere. It
#     must NOT alias any memory the primal uses: in particular reusing
#     `dc.dual_du` would collide with ForwardDiff's dual buffer when Enzyme is
#     differentiating over ForwardDiff code. Instead, persistent shadows are
#     kept in a registry (weakly keyed so they are freed with the caches).
#     Persistence matters: two `get_tmp` calls on the same cache, on a cache
#     and its `reshape`, or on two caches wrapping the same array or views,
#     transposes or reshapes of it alias the same primal buffer, so their
#     shadows must alias each other as well. Conversely, caches with
#     separately allocated dual or typed workspaces must not share the shadows
#     of those workspaces.

const ScalarCache = Union{DiffCache, FixedSizeDiffCache}
const ScalarCacheRef = Ref{<:ScalarCache}
const SupportedCache = Union{ScalarCache, LazyBufferCache}

cachevalue(cache) = cache
cachevalue(cache::ScalarCacheRef) = cache[]

# Shadow roots of `root`, one per batch lane, shared by all caches whose `du`
# wraps an array sharing the storage of `root` (see `familyroot` and
# `sharesstorage`). Only families of caches refer to a `PrimalShadows`, and the
# finalizer of a family's key releases its reference, so `root` is not kept
# alive by the registry once no cache wraps it.
mutable struct PrimalShadows
    const root::Any
    const fwd::Vector{Any}
    const rev::Vector{Any}
end

# Shadow caches of a family of caches sharing their dual and typed workspaces
# (a cache and its reshapes), one per batch lane. The `du` of a shadow cache
# is the shadow of `primal.root` in the same lane.
mutable struct FamilyShadows
    const key::WeakRef
    const fwd::Vector{Any}
    const rev::Vector{Any}
    primal::Union{Nothing, PrimalShadows}
end

# Finalizer of the key of `family`: no cache of the family is reachable, so its
# shadows and its reference to the primal shadows (and thus to a primal root)
# are released. Nothing else accesses a family whose key is unreachable.
function releasefamily!(family::FamilyShadows)
    family.primal = nothing
    empty!(family.fwd)
    empty!(family.rev)
    return nothing
end

# Maps objectid(shadowkey(cache)) => FamilyShadows. Keying must be by identity
# — the key object is mutated between lookups, so anything hash/isequal based
# (e.g. WeakKeyDict) would miss — and the key must be mutable, or the WeakRef
# to it can be cleared while the cache is alive. The WeakRef guards against
# objectid reuse after the key is garbage collected; dead entries are purged
# whenever a new family is registered, and their shadows are released when
# their key is finalized.
# Forward-mode and reverse-mode rule applications use disjoint lane vectors.
# Under nested differentiation, an outer pass applies these rules to the
# `get_tmp` calls inside the (already-transformed) inner rule bodies, so the
# same cache is resolved once per differentiation level; in mixed-mode nesting
# (forward-over-reverse, reverse-over-forward) the levels use different rule
# kinds, and separating the lanes by rule kind keeps the outer level's shadow
# of the primal buffer from aliasing the inner level's shadow. Reverse-mode
# shadows must persist across the augmented/reverse sweep boundary, so that
# aliasing would corrupt derivatives.
const CONST_CACHE_SHADOWS = Dict{UInt, FamilyShadows}()
# Maps the `storagekeys` of a root => WeakRefs to the PrimalShadows of roots
# with these keys. A PrimalShadows stays alive while a family with a live key
# refers to it, and it holds its root, so neither the objectid nor the data
# pointer of a live root is reused. Lookups check `sharesstorage`, so colliding
# keys (e.g. hash collisions of immutable roots, or data pointers recorded
# before a `resize!`) only add entries to the list. A dense root not found by
# its keys is compared with all live roots (see `findprimal`).
const PRIMAL_SHADOWS = Dict{UInt, Vector{WeakRef}}()
const CONST_CACHE_SHADOWS_LOCK = ReentrantLock()

# `reshape(dc, dims)` shares `typed_du` (and `dual_du` and the storage of `du`)
# with `dc`, so `typed_du` identifies a family of caches whose dual and typed
# workspaces alias.
shadowkey(dc::Union{DiffCache, FixedSizeDiffCache}) = dc.typed_du
shadowkey(b::LazyBufferCache) = b.bufs

# The array whose storage `du` wraps, found by following `parent` through
# views, reshapes, transposes and other wrappers. Caches whose workspaces
# overlap have family roots sharing their storage, and the reshapes of a cache
# have family roots sharing the storage of its family root.
function familyroot(du)
    p = parent(du)
    return p === du ? du : familyroot(p)
end

# `rewrap(du, root, sroot)` applies the wrappers between `du` and its family
# root `root` to `sroot` instead, so that the shadow it returns aliases `sroot`
# as `du` aliases `root`. Wrappers are rebuilt with `Adapt.adapt`, which
# packages extend for their own wrapper types. The type check below cannot
# detect a wrapper rebuilt with different field values; the Adapt compat bound
# (4.6.1) ensures that `Symmetric` and `Hermitian` keep their `uplo`.
struct ReplaceRoot{R, S}
    root::R
    sroot::S
end
Adapt.adapt(to::ReplaceRoot, x) = x === to.root ? to.sroot : Adapt.adapt_structure(to, x)

function rewrap(du, root, sroot)
    du === root && return sroot
    sdu = Adapt.adapt(ReplaceRoot(root, sroot), du)
    sdu isa typeof(du) && familyroot(sdu) === sroot && return sdu
    throw(
        ArgumentError(
            "cannot construct an Enzyme shadow of a workspace of type $(typeof(du)): \
            `Adapt.adapt` does not rebuild it around another $(typeof(root)) with its \
            type unchanged. Define `Adapt.adapt_structure` for its wrapper types."
        )
    )
end

# `warn_on_resize = false`: the primal cache already warns if it is enlarged;
# a second warning from the hidden shadow cache would be confusing.
# `@inline`: under nested differentiation these run inside Enzyme-compiled
# code, and Enzyme's module type-classification cannot parse standalone
# functions returning immutable structs with mixed pointer/isbits fields on
# Julia <= 1.11 (sret+returnroots CallingConventionMismatchError); inlined
# into `constshadow` no such function exists in the module.
@inline makeshadow(dc::DiffCache, sroot) = DiffCache(
    sroot, zero(dc.dual_du), Dict{DataType, Any}(), false
)
@inline makeshadow(dc::FixedSizeDiffCache, sroot) = FixedSizeDiffCache(
    sroot, zero(dc.dual_du), Dict{DataType, Any}()
)
# The shadow of a cache whose family has the shadow `s` (built by `makeshadow`).
@inline withdu(s::DiffCache, du) = DiffCache(du, s.dual_du, s.typed_du, false)
@inline withdu(s::FixedSizeDiffCache, du) = FixedSizeDiffCache(du, s.dual_du, s.typed_du)
# Called only on shadow buffers that own their storage: registry-owned shadows,
# whose sparse roots come from `deepcopy` or `similar`, and fresh
# `LazyBufferCache` buffers. Zeroing the stored values of a sparse root costs
# O(stored entries), whereas `fill!` on a wrapper visits every index.
function zeroinit!(buf)
    return if PreallocationTools._sparse_backed(buf)
        PreallocationTools._zero_stored!(buf)
    else
        fill!(buf, zero(eltype(buf)))
    end
end
@inline makeshadow(b::LazyBufferCache) = LazyBufferCache(
    b.sizemap; initializer! = zeroinit!
)

# The weak reference tracks cache identity without carrying a derivative.
shadowref(key) = WeakRef(key)
EnzymeRules.inactive(::typeof(shadowref), ::Any) = true


function purgedeadshadows!()
    return filter!(CONST_CACHE_SHADOWS) do (_, family)
        family.key.value !== nothing
    end
end

function purgedeadprimals!()
    for refs in values(PRIMAL_SHADOWS)
        filter!(ref -> ref.value !== nothing, refs)
    end
    return filter!(PRIMAL_SHADOWS) do (_, refs)
        !isempty(refs)
    end
end

function lane!(lanes::Vector{Any}, i::Int)
    while length(lanes) < i
        push!(lanes, nothing)
    end
    return lanes[i]
end

# Rule bodies are compiled by Enzyme's pipeline; mutation of this global Dict
# from a rule body was miscompiled before Enzyme 0.13.181
# (EnzymeAD/Enzyme.jl#3310), hence the Enzyme compat lower bound.
function constshadow(cache::SupportedCache, i::Int, rev::Bool)
    key = shadowkey(cache)
    id = objectid(key)
    return lock(CONST_CACHE_SHADOWS_LOCK) do
        family = get(CONST_CACHE_SHADOWS, id, nothing)
        if family === nothing || family.key.value !== key
            purgedeadshadows!()
            family = FamilyShadows(shadowref(key), Any[], Any[], nothing)
            finalizer(_ -> releasefamily!(family), key)
            CONST_CACHE_SHADOWS[id] = family
        end
        return laneshadow!(family, i, rev, cache)
    end
end

function laneshadow!(family::FamilyShadows, i, rev, b::LazyBufferCache)
    lanes = rev ? family.rev : family.fwd
    s = lane!(lanes, i)
    if s === nothing
        s = makeshadow(b)
        lanes[i] = s
    end
    return s
end

# A cache whose `du` is `primal.root` itself gets the stored shadow cache;
# other caches get a shadow cache sharing its dual and typed workspaces.
function laneshadow!(family::FamilyShadows, i, rev, dc::Union{DiffCache, FixedSizeDiffCache})
    root = familyroot(dc.du)
    primal = familyprimal!(family, root)
    sroot = primalshadow!(primal, i, rev)
    lanes = rev ? family.rev : family.fwd
    s = lane!(lanes, i)
    if s === nothing || !hasdu(s, sroot)
        s = makeshadow(dc, sroot)
        lanes[i] = s
    end
    primary = primal.root
    dc.du === primary && return s
    sfamilyroot = root === primary ? sroot : reshape(sroot, size(root))
    return withdu(s, rewrap(dc.du, root, sfamilyroot))
end

# The shadow root of `primal.root` in a lane. A root whose size differs from
# its shadow is the same vector after `resize!`, which leaves the existing
# shadows stale, so the shadow is rebuilt.
function primalshadow!(primal::PrimalShadows, i, rev)
    lanes = rev ? primal.rev : primal.fwd
    root = primal.root
    sroot = lane!(lanes, i)
    if sroot === nothing || !samesize(sroot, root)
        sroot = PreallocationTools._zero_primal(root)
        lanes[i] = sroot
    end
    return sroot
end

# Function barriers for untyped lane entries: dynamic dispatch returning a
# `Bool` does not allocate, whereas operating on untyped values inline can box.
samesize(a, b) = size(a) == size(b)
hasdu(s, du) = s.du === du

# Whether the family roots `a` and `b` have the same elements in the same
# storage. Nonempty dense `Array`s with the same element type, length and data
# pointer are reshapes of each other, which `Base.reshape` returns unwrapped.
sharesstorage(a, b) = a === b
function sharesstorage(a::Array{T}, b::Array{T}) where {T}
    return a === b ||
        (!isempty(a) && length(a) == length(b) && pointer(a) == pointer(b))
end

storagekeys(root) = (objectid(root),)
storagekeys(root::Array) = isempty(root) ? (objectid(root),) : (objectid(root), UInt(pointer(root)))

function findprimal(root)
    for key in storagekeys(root)
        primal = findprimal(root, get(PRIMAL_SHADOWS, key, nothing))
        primal === nothing || return primal
    end
    # A registered dense root that `resize!` reallocated is keyed by its old data
    # pointer, so a root sharing its new storage is looked up among all live
    # roots and the match is keyed by the new pointer.
    root isa Array && !isempty(root) || return nothing
    for refs in values(PRIMAL_SHADOWS)
        primal = findprimal(root, refs)
        primal === nothing && continue
        push!(get!(Vector{WeakRef}, PRIMAL_SHADOWS, UInt(pointer(root))), WeakRef(primal))
        return primal
    end
    return nothing
end

findprimal(root, ::Nothing) = nothing
function findprimal(root, refs::Vector{WeakRef})
    for ref in refs
        primal = ref.value
        primal isa PrimalShadows && sharesstorage(primal.root, root) && return primal
    end
    return nothing
end

function registerprimal!(primal::PrimalShadows)
    purgedeadprimals!()
    for key in storagekeys(primal.root)
        push!(get!(Vector{WeakRef}, PRIMAL_SHADOWS, key), WeakRef(primal))
    end
    return primal
end

# The primal shadows of the family root `root` of a member of `family`. The
# family roots of a cache and its reshapes differ only for reshapes of a dense
# `Array`, which share its storage (or are empty) and get a reshape of the
# shadow of the root the family's primal shadows are built for. A root that no
# longer shares the storage of the family's primal root (e.g. after `resize!`
# reallocated one of them) is resolved again.
function familyprimal!(family::FamilyShadows, root)
    primal = family.primal
    if primal === nothing ||
            !(sharesstorage(primal.root, root) || isempty(primal.root) && isempty(root))
        primal = findprimal(root)
        if primal === nothing
            primal = registerprimal!(PrimalShadows(root, Any[], Any[]))
        end
        family.primal = primal
    end
    return primal
end

# The shadow registry lookups below manipulate only cache identity and the
# stored patterns of primal roots; they carry no derivative themselves.
# Marking them inactive keeps Enzyme's type analysis, which cannot handle
# the Union-typed registry entries, out of nested rule bodies on Julia
# versions where the outer pass would otherwise compile through them.
EnzymeRules.inactive(::typeof(findprimal), ::Any) = true
EnzymeRules.inactive(::typeof(findprimal), ::Any, ::Any) = true
EnzymeRules.inactive(::typeof(storagekeys), ::Any) = true
EnzymeRules.inactive(::typeof(sharesstorage), ::Any, ::Any) = true
EnzymeRules.inactive(::typeof(registerprimal!), ::Any) = true
EnzymeRules.inactive(::typeof(purgedeadprimals!)) = true
EnzymeRules.inactive(::typeof(familyprimal!), ::Any, ::Any) = true

shadowcache(dc::Const, i::Int, rev::Bool) = constshadow(cachevalue(dc.val), i, rev)
shadowcache(dc::Duplicated, i::Int, rev::Bool) = cachevalue(dc.dval)
shadowcache(dc::BatchDuplicated, i::Int, rev::Bool) = cachevalue(dc.dval[i])
shadowcache(dc::MixedDuplicated, i::Int, rev::Bool) = cachevalue(dc.dval[])
shadowcache(dc::BatchMixedDuplicated, i::Int, rev::Bool) = cachevalue(dc.dval[i][])

# True when the rule supplies the shadow buffer from the persistent registry
# (rather than from user-managed shadow memory).
ownsshadow(dc::Const) = true
ownsshadow(dc::Annotation) = false

# Under runtime activity, Enzyme marks dynamically-inactive duplicated data by
# passing a shadow egal to the primal; rules must propagate that marker.
runtimeinactive(dc::Const) = false
runtimeinactive(dc::Duplicated) = dc.dval === dc.val
runtimeinactive(dc::BatchDuplicated) = dc.dval[1] === dc.val
runtimeinactive(dc::MixedDuplicated) = dc.dval[] === dc.val
runtimeinactive(dc::BatchMixedDuplicated) = dc.dval[1][] === dc.val

ruleinput(::Annotation, u::Annotation) = u.val
# Loading a Float64 annotation in a nested rule can split the value into two words on x86.
ruleinput(::Annotation{<:ScalarCache}, ::Annotation{Float64}) = Float64

# A Ref keeps the cache and its roots in one argument for nested custom rules.
function scalartmp(cache_ref::ScalarCacheRef)
    cache = cache_ref[]
    return _promotes_to_primal(eltype(cache.du), Float64) ? cache.du : _typed_tmp(cache, Float64)
end

primaltmp(cache, u) = get_tmp(cache, u)
primaltmp(cache::ScalarCache, ::Type{Float64}) = scalartmp(Ref(cache))
primaltmp(b::LazyBufferCache, u, s) = get_tmp(b, u, s)

shadowtmp(scache, u) = get_tmp(scache, u)
shadowtmp(scache::ScalarCache, ::Type{Float64}) = scalartmp(Ref(scache))
function shadowtmp(scache::LazyBufferCache, u, s = scache.sizemap(size(u)))
    fresh = !haskey(scache.bufs, (typeof(u), s))
    buf = get_tmp(scache, u, s)
    # A freshly-created shadow buffer must start at zero: the tangent/adjoint
    # of whatever the user's `initializer!` writes is zero, not the
    # initializer values themselves.
    fresh && zeroinit!(buf)
    return buf
end

# Enzyme indexes the stored values of a sparse shadow with positions computed
# from the stored pattern of the primal, so the shadow buffer must have that
# pattern, which can change between calls: entries can be stored in the primal
# workspace outside of differentiation, and each typed workspace has the pattern
# of the primal workspace when it was allocated. For a wrapper, the whole sparse
# root of the shadow gets the pattern of the primal root, because Enzyme indexes
# the root's stored values. Values of a shadow buffer whose pattern changes are
# zeroed; like all `get_tmp` buffers, they are scratch space. Enzyme passes a
# user-supplied shadow to the rules with the index arrays of the primal, so only
# its stored values are its own, and a mismatch throws instead (see
# `_match_stored_pattern!`). Registry-owned shadows and typed workspaces have
# index arrays of their own.
function matchshadow!(sdu, du)
    return if PreallocationTools._sparse_backed(du)
        PreallocationTools._match_stored_pattern!(sdu, du)
    else
        sdu
    end
end

function fwdrule(config, dc, args...)
    du = primaltmp(cachevalue(dc.val), args...)
    if !EnzymeRules.needs_shadow(config)
        return EnzymeRules.needs_primal(config) ? du : nothing
    end
    W = EnzymeRules.width(config)
    shadows = if EnzymeRules.runtime_activity(config) && runtimeinactive(dc)
        ntuple(Returns(du), Val(W))
    else
        ntuple(Val(W)) do i
            matchshadow!(shadowtmp(shadowcache(dc, i, false), args...)::typeof(du), du)
        end
    end
    return if EnzymeRules.needs_primal(config)
        W == 1 ? Duplicated(du, shadows[1]) : BatchDuplicated(du, shadows)
    else
        W == 1 ? shadows[1] : shadows
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(scalartmp)},
        ::Type{<:Annotation}, dc::Annotation{<:ScalarCacheRef}
    )
    return fwdrule(config, dc, Float64)
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(get_tmp)}, ::Type{<:Annotation},
        dc::Annotation{<:SupportedCache}, u::Annotation
    )
    return fwdrule(config, dc, ruleinput(dc, u))
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig,
        ::Const{typeof(get_tmp)}, ::Type{<:Annotation},
        b::Annotation{<:LazyBufferCache}, u::Annotation, s::Annotation
    )
    return fwdrule(config, b, u.val, s.val)
end

function augrule(config, dc, args...)
    du = primaltmp(cachevalue(dc.val), args...)
    shadow = if EnzymeRules.needs_shadow(config)
        W = EnzymeRules.width(config)
        shadows = if EnzymeRules.runtime_activity(config) && runtimeinactive(dc)
            ntuple(Returns(du), Val(W))
        else
            ntuple(Val(W)) do i
                sdu = matchshadow!(shadowtmp(shadowcache(dc, i, true), args...)::typeof(du), du)
                # Registry-owned shadows may hold stale tangents from an
                # earlier forward-mode differentiation. Adjoint accumulation
                # only starts in the reverse sweep, after every augmented
                # primal has run, so zeroing here is safe.
                ownsshadow(dc) && zeroinit!(sdu)
                sdu
            end
        end
        W == 1 ? shadows[1] : shadows
    else
        nothing
    end
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? du : nothing, shadow, nothing
    )
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(scalartmp)},
        ::Type{<:Annotation}, dc::Annotation{<:ScalarCacheRef}
    )
    return augrule(config, dc, Float64)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(get_tmp)}, ::Type{<:Annotation},
        dc::Annotation{<:SupportedCache}, u::Annotation
    )
    return augrule(config, dc, ruleinput(dc, u))
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(get_tmp)}, ::Type{<:Annotation},
        b::Annotation{<:LazyBufferCache}, u::Annotation, s::Annotation
    )
    return augrule(config, b, u.val, s.val)
end

# The returned buffer does not depend on the *value* of `u` (only on its type),
# so active arguments receive a zero adjoint.
zeroadjoint(config, ::Annotation) = nothing
function zeroadjoint(config, u::Active)
    W = EnzymeRules.width(config)
    dz = zero(u.val)
    return W == 1 ? dz : ntuple(Returns(dz), Val(W))
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(scalartmp)}, dret, tape, dc::Annotation{<:ScalarCacheRef}
    )
    return (nothing,)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(get_tmp)}, dret, tape,
        dc::Annotation{<:SupportedCache}, u::Annotation
    )
    return (nothing, zeroadjoint(config, u))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig,
        ::Const{typeof(get_tmp)}, dret, tape,
        b::Annotation{<:LazyBufferCache}, u::Annotation, s::Annotation
    )
    return (nothing, zeroadjoint(config, u), zeroadjoint(config, s))
end

end
