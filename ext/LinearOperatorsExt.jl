module LinearOperatorsExt

import FiniteElementContainers as FEC
import LinearOperators: LinearOperator
import LinearAlgebra: mul!

"""
    LinearOperator(A::MatrixFreeAction; symmetric = false, hermitian = symmetric)

For combining `A` with other operators of LinearOperators.jl.
"""
function LinearOperator(A::FEC.MatrixFreeAction; symmetric::Bool = false, hermitian::Bool = symmetric)
  S = typeof(FEC.create_unknowns(A.assembler))
  prod!(y, x, α, β) = mul!(y, A, x, α, β)
  return LinearOperator(eltype(A), size(A)..., symmetric, hermitian, prod!; S = S)
end

end # module
