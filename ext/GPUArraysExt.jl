module GPUArraysExt

import FiniteElementContainers as FEC
import GPUArrays
import KernelAbstractions as KA
import SparseArrays

function FEC._adjust_matrix_entries_for_constraints!(
    A::T,
    constraint_storage;
    penalty_scale = 1.e6
) where T <: Union{<:GPUArrays.AbstractGPUSparseMatrixCSR}
    @assert size(A, 1) == size(A, 2)
    @assert length(constraint_storage) == size(A, 1)

    penalty = penalty_scale * FEC._sptrace(A) / size(A, 1)
    nz      = SparseArrays.nonzeros(A)
    rowptr = FEC._rowptr(A)
    colvals = FEC._colval(A)

    FEC.fec_foraxes(A, 1) do i
        row_start = rowptr[i]
        row_end   = rowptr[i + 1] - 1
        for k in row_start:row_end
            # for (I - G) * A term
            nz[k] = (1.0 - constraint_storage[i]) * nz[k]
            # for + G term
            if colvals[k] == i
                @inbounds nz[k] = nz[k] + penalty * constraint_storage[i]
            end
        end
    end

    return nothing
end

FEC._colval(A::GPUArrays.AbstractGPUSparseMatrixCSR) = A.colVal
FEC._rowptr(A::GPUArrays.AbstractGPUSparseMatrixCSR) = A.rowPtr

function FEC.__sptrace(backend::KA.Backend, A::GPUArrays.AbstractGPUSparseMatrixCSC)
    return _compressed_trace(
        backend, SparseArrays.getcolptr(A), SparseArrays.rowvals(A), SparseArrays.nonzeros(A)
    )
end

function FEC.__sptrace(backend::KA.Backend, A::GPUArrays.AbstractGPUSparseMatrixCSR)
    return _compressed_trace(
        backend, FEC._rowptr(A), FEC._colval(A), SparseArrays.nonzeros(A)
    )
end

# the same for CSC and CSR since a matrix and its transpose have equal traces
function _compressed_trace(backend, ptr, inds, nz)
    diagA = KA.zeros(backend, eltype(nz), length(ptr) - 1)
    FEC.fec_foreach(diagA) do i
        for k in ptr[i]:ptr[i + 1] - 1
            if inds[k] == i
                diagA[i] += nz[k]
            end
        end
    end
    return reduce(+, diagA)
end

end # module
