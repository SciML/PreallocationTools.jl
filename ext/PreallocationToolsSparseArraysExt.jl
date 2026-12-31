module PreallocationToolsSparseArraysExt

using PreallocationTools: PreallocationTools, DiffCache, FixedSizeDiffCache
using SparseArrays: SparseMatrixCSC, nnz, nonzeros, nzrange, rowvals

PreallocationTools._uses_typed_workspaces(::SparseMatrixCSC) = true

function PreallocationTools._same_pattern(a::SparseMatrixCSC, b::SparseMatrixCSC)
    size(a) == size(b) && nnz(a) == nnz(b) || return false
    for j in axes(a, 2)
        nzrange(a, j) == nzrange(b, j) || return false
    end
    # The row index buffers may be longer than the number of stored entries.
    n = nnz(a)
    return view(rowvals(a), 1:n) == view(rowvals(b), 1:n)
end

# A `SparseMatrixCSC` with element type `T` and the stored pattern of `u`. Its
# stored entries are zero if `zero(T)` is defined and uninitialized otherwise.
function sparse_workspace(u::SparseMatrixCSC, ::Type{T}) where {T}
    buf = similar(u, T)
    if hasmethod(zero, Tuple{Type{T}})
        fill!(nonzeros(buf), zero(T))
    end
    return buf
end

PreallocationTools._zero_workspace(x::SparseMatrixCSC) = sparse_workspace(x, eltype(x))

function PreallocationTools._zero_dual_workspace(u::SparseMatrixCSC, ::Type{T}, siz) where {T}
    # The workspace has the shape of `u` and as many entries as requested.
    if prod(siz) != length(u)
        throw(
            DimensionMismatch(
                "the dual workspace of a sparse prototype must have its length $(length(u)), got dimensions $(Tuple(siz))"
            )
        )
    end
    return sparse_workspace(u, T)
end

function PreallocationTools._typed_tmp(
        dc::Union{DiffCache{<:SparseMatrixCSC}, FixedSizeDiffCache{<:SparseMatrixCSC}},
        ::Type{T}
    ) where {T}
    return sparse_typed_tmp(dc.typed_du, dc.du, T)
end

function sparse_typed_tmp(typed_du, du::SparseMatrixCSC{<:Any, Ti}, ::Type{T}) where {Ti, T}
    buf = get!(typed_du, T) do
        sparse_workspace(du, T)
    end::SparseMatrixCSC{T, Ti}
    if !PreallocationTools._same_pattern(buf, du)
        buf = typed_du[T] = sparse_workspace(du, T)
    end
    return buf
end

end
