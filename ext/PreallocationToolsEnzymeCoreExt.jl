module PreallocationToolsEnzymeCoreExt

using PreallocationTools: DiffCache, FixedSizeDiffCache, LazyBufferCache, get_tmp,
    _promotes_to_primal, _same_pattern, _typed_tmp, _zero_workspace
using EnzymeCore: EnzymeRules, Annotation, Const, Duplicated, BatchDuplicated,
    MixedDuplicated, BatchMixedDuplicated, Active

# The buffers handed out by `get_tmp` are scratch space: the documented contract
# is that they are fully written within the function that fetches them before
# being read, and no data stored in them is relied upon across separate calls
# into the differentiated program. Under that contract, custom rules only need
# to hand Enzyme a shadow buffer with the same type, shape and aliasing
# structure as the primal buffer:
#
#   * If the cache itself is `Duplicated`/`BatchDuplicated` (e.g. it lives in a
#     `Duplicated` parameter struct), the shadow cache already exists and the
#     shadow buffer is simply `get_tmp(shadow_cache, u)`.
#   * If the cache is `Const` (e.g. it lives in a `Const` parameter struct or a
#     `Const` closure), a shadow buffer still has to come from somewhere. It
#     must NOT alias any memory the primal uses: in particular reusing
#     `dc.dual_du` would collide with ForwardDiff's dual buffer when Enzyme is
#     differentiating over ForwardDiff code. Instead, a persistent shadow cache
#     is kept per primal cache (weakly keyed so it is freed with the cache).
#     Persistence matters: two `get_tmp` calls on the same cache alias the same
#     primal buffer, so their shadows must alias each other as well.

const ScalarCache = Union{DiffCache, FixedSizeDiffCache}
const ScalarCacheRef = Ref{<:ScalarCache}
const SupportedCache = Union{ScalarCache, LazyBufferCache}

cachevalue(cache) = cache
cachevalue(cache::ScalarCacheRef) = cache[]

# Maps objectid(shadowkey(cache)) => (WeakRef(shadowkey(cache)), shadow caches,
# one per batch lane). Keying must be by identity — the key object is the
# primal buffer, which is mutated between lookups, so anything hash/isequal
# based (e.g. WeakKeyDict) would miss. The WeakRef guards against objectid
# reuse after the original key is garbage collected; dead entries are purged
# whenever a new cache is registered.
# Forward-mode and reverse-mode rule applications use disjoint lane vectors.
# Under nested differentiation, an outer pass applies these rules to the
# `get_tmp` calls inside the (already-transformed) inner rule bodies, so the
# same cache is resolved once per differentiation level; in mixed-mode nesting
# (forward-over-reverse, reverse-over-forward) the levels use different rule
# kinds, and separating the lanes by rule kind keeps the outer level's shadow
# of the primal buffer from aliasing the inner level's shadow. Reverse-mode
# shadows must persist across the augmented/reverse sweep boundary, so that
# aliasing would corrupt derivatives.
const CONST_CACHE_SHADOWS = Dict{UInt, Tuple{WeakRef, Vector{Any}, Vector{Any}}}()
const CONST_CACHE_SHADOWS_LOCK = ReentrantLock()

# Key on a mutable field that is shared by everything aliasing the same
# underlying storage.
shadowkey(dc::Union{DiffCache, FixedSizeDiffCache}) = dc.du
shadowkey(b::LazyBufferCache) = b.bufs

# `warn_on_resize = false`: the primal cache already warns if it is enlarged;
# a second warning from the hidden shadow cache would be confusing.
# `@inline`: under nested differentiation these run inside Enzyme-compiled
# code, and Enzyme's module type-classification cannot parse standalone
# functions returning immutable structs with mixed pointer/isbits fields on
# Julia <= 1.11 (sret+returnroots CallingConventionMismatchError); inlined
# into `constshadow` no such function exists in the module.
# Enzyme indexes the stored values of a sparse shadow with the positions of the
# stored entries of the primal, so shadow workspaces must have the stored
# pattern of the primal ones: `_zero_workspace` keeps it, and `shadowfits`
# rejects a shadow once the pattern of the primal has changed.
@inline makeshadow(dc::DiffCache) = DiffCache(
    _zero_workspace(dc.du), _zero_workspace(dc.dual_du), Dict{DataType, Any}(), false
)
@inline makeshadow(dc::FixedSizeDiffCache) = FixedSizeDiffCache(
    _zero_workspace(dc.du), _zero_workspace(dc.dual_du), Dict{DataType, Any}()
)
zeroinit!(buf) = fill!(buf, zero(eltype(buf)))
@inline makeshadow(b::LazyBufferCache) = LazyBufferCache(
    b.sizemap; initializer! = zeroinit!
)

function shadowfits(s::DiffCache, dc::DiffCache)
    return size(s.du) == size(dc.du) && _same_pattern(s.du, dc.du)
end
function shadowfits(s::FixedSizeDiffCache, dc::FixedSizeDiffCache)
    return size(s.du) == size(dc.du) && _same_pattern(s.du, dc.du) &&
        _same_pattern(s.dual_du, dc.dual_du)
end
shadowfits(s::LazyBufferCache, b::LazyBufferCache) = true
shadowfits(s, dc) = false

# The weak reference tracks cache identity without carrying a derivative.
shadowref(key) = WeakRef(key)
EnzymeRules.inactive(::typeof(shadowref), ::Any) = true

function purgedeadshadows!()
    return filter!(CONST_CACHE_SHADOWS) do (_, entry)
        entry[1].value !== nothing
    end
end

# Rule bodies are compiled by Enzyme's pipeline; mutation of this global Dict
# from a rule body was miscompiled before Enzyme 0.13.181
# (EnzymeAD/Enzyme.jl#3310), hence the Enzyme compat lower bound.
function constshadow(cache::SupportedCache, i::Int, rev::Bool)
    key = shadowkey(cache)
    id = objectid(key)
    return lock(CONST_CACHE_SHADOWS_LOCK) do
        entry = get(CONST_CACHE_SHADOWS, id, nothing)
        if entry === nothing || entry[1].value !== key
            purgedeadshadows!()
            entry = (shadowref(key), Any[], Any[])
            CONST_CACHE_SHADOWS[id] = entry
        end
        lanes = rev ? entry[3] : entry[2]
        while length(lanes) < i
            push!(lanes, nothing)
        end
        s = lanes[i]
        if !shadowfits(s, cache)
            s = makeshadow(cache)
            lanes[i] = s
        end
        return s
    end
end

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

function fwdrule(config, dc, args...)
    du = primaltmp(cachevalue(dc.val), args...)
    if !EnzymeRules.needs_shadow(config)
        return EnzymeRules.needs_primal(config) ? du : nothing
    end
    W = EnzymeRules.width(config)
    shadows = if EnzymeRules.runtime_activity(config) && runtimeinactive(dc)
        ntuple(Returns(du), Val(W))
    else
        ntuple(i -> shadowtmp(shadowcache(dc, i, false), args...)::typeof(du), Val(W))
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
                sdu = shadowtmp(shadowcache(dc, i, true), args...)::typeof(du)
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
