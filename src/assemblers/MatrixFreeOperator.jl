"""
    matrix_kernel(func)

The kernel of the matrix whose action is computed by the kernel `func`, e.g. `stiffness`
for `stiffness_action`. It is `func` itself for kernels of matrices. Add a method for your
own action kernels to use them in a [`MatrixFreeOperator`](@ref):

    FiniteElementContainers.matrix_kernel(::typeof(my_action)) = my_stiffness
"""
matrix_kernel(func::Function) = func
matrix_kernel(::typeof(mass_action)) = mass
matrix_kernel(::typeof(mass_action!)) = mass!
matrix_kernel(::typeof(stiffness_action)) = stiffness
matrix_kernel(::typeof(stiffness_action!)) = stiffness!

_is_action_kernel(func::F) where F <: Function = !(matrix_kernel(func) isa F)

"""
    has_robin_tangent(func)

Whether the tangent of the Robin conditions is part of the matrix of the kernel `func`. It is for
all kernels but those of the mass.
"""
has_robin_tangent(func::Function) = _has_robin_tangent(matrix_kernel(func))
_has_robin_tangent(::Function) = true
_has_robin_tangent(::Union{typeof(mass), typeof(mass!)}) = false

# the kernels whose values are stored at the quadrature points
const StoredTangentKernel = Union{typeof(flux_tangent), typeof(symmetric_flux_tangent)}

"""
$(TYPEDEF)
The kernels which define a matrix without storing it. A [`MatrixFreeAssembler`](@ref) is created with the
operators of its mass and stiffness, and `stiffness(asm, Uu, p)` and `mass(asm, Uu, p)` return
their [`MatrixFreeAction`](@ref)s on vectors.
"""
struct MatrixFreeOperator{F <: Function, D <: Function}
  func::F
  diagonal_func::D
end

"""
$(TYPEDSIGNATURES)
`func` is the kernel of a matrix (`stiffness`, `mass`) or, which is usually faster, of its action
(`stiffness_action`, `mass_action`). Assemblers with `use_inplace_methods = true` need an in-place action
(`stiffness_action!`, `mass_action!`). With `flux_tangent` or `symmetric_flux_tangent` the tangent is stored at the quadrature
points, which makes products independent of the cost of the constitutive model. `diagonal_func` is the kernel for `diag`.
"""
function MatrixFreeOperator(func::Function; diagonal_func::Function = matrix_kernel(func))
  return MatrixFreeOperator(func, diagonal_func)
end

Base.show(io::IO, op::MatrixFreeOperator) = print(io, "MatrixFreeOperator of ", op.func)
