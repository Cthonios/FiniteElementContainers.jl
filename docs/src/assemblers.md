```@meta
CurrentModule = FiniteElementContainers
```

# Assemblers
This section describes the assemblers that are currently available and their abstract interface.

All assemblers must possess at minimum a ```DofManager```.

The assemblers possess all the baggage to use the internal method ```sparse!``` in ```SparseArrays.jl```. This method allows for a zero allocation instantiation of a ```SparseMatrixCSC``` type on the CPU. There are also methods available to ease in the conversion of CSC types and other sparse types such as CSR. 

On the GPU, the duplicate entries are instead merged once, when the assembler is moved to the device. This gives a fixed CSC or CSR pattern with 32 bit indices, and ```stiffness``` and ```mass``` only refill its values. Dirichlet and periodic boundary conditions therefore need to be set, e.g. with ```create_parameters```, before moving the assembler. The sparse matrix types themselves come from the ```CUDA.jl``` and ```AMDGPU.jl``` package extensions.

The matrices returned by ```stiffness``` and ```mass``` can share their values with the assembler. Use ```copy``` to keep one past the next call.

NOTE: This is one of the most actively developed areas of the package. Please use caution with any method beginning with a "_" as these are internal methods that will change without notice.

## Lumped mass
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["LumpedMass.jl"]
Order = [:function]
```

## Matrix Diagonal
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Diagonal.jl"]
Order = [:function]
```

## Matrices
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Matrix.jl"]
Order = [:function]
```

## Matrix Action
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["MatrixAction.jl"]
Order = [:function]
```

## Matrix Action
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["NeumannBC.jl"]
Order = [:function]
```

## Scalar
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["QuadratureQuantity.jl"]
Order = [:function]
```

## Sources
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Source.jl"]
Order = [:function]
```

## Vector
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Vector.jl"]
Order = [:function]
```

## Weakly enforced BCs
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["WeaklyEnforcedBCs.jl"]
Order = [:function]
```

## Abstract Interface
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Assemblers.jl"]
Order = [:type, :function]
```

## Assembly methods that are safe with Enzyme.jl
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["Enzyme.jl"]
Order = [:type, :function]
```

## SparseMatrixAssembler
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["SparseMatrixAssembler.jl"]
Order = [:type, :function]
```

## SparsityPattern
```@autodocs
Modules = [FiniteElementContainers]
Pages = ["SparsityPattern.jl"]
Order = [:type, :function]
```
