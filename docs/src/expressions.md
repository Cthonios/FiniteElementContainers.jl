```@meta
CurrentModule = FiniteElementContainers
```

# Expressions

Expression functions are functions parsed from strings at run time, for example from an
input file. They are type stable, work on GPUs and in trimmed binaries, and can be
used wherever a boundary condition takes a function.

## Scalar expressions

Give the expression and the names of the variables. The last variable is the time.

```@example expressions
using FiniteElementContainers
using StaticArrays
import FiniteElementContainers.Expressions: ScalarExpressionFunction, VectorExpressionFunction

func = ScalarExpressionFunction{Float64}("5.0 * exp(-2 * t) * cos(pi * x)", ["x", "y", "t"])
x = SVector{2, Float64}(1.0, 2.0)
@assert func(x, 0.5) ≈ 5exp(-1) * cos(π) # hide
func(x, 0.5)
```

```@example expressions
bc = DirichletBC("u", func; sideset_name = "left")
nothing # hide
```

## Vector expressions

`NeumannBC`, `RobinBC` and `Source` need a vector with one expression per field:

```@example expressions
func = VectorExpressionFunction{2, Float64}(["0.0", "x * y"], ["x", "y", "t"])
@assert func(x, 0.0) ≈ [0.0, 2.0] # hide
func(x, 0.0)
```

## Syntax

- Operators: `+`, `-`, `*`, `/`, `^` and parentheses
- Functions: `cos`, `cosh`, `exp`, `log`, `sin`, `sinh`, `sqrt`, `tan`, `tanh`
- Constants: numbers and `pi`

Anything else is an error:

```jldoctest
julia> using FiniteElementContainers

julia> import FiniteElementContainers.Expressions: ScalarExpressionFunction

julia> ScalarExpressionFunction{Float64}("abs(x)", ["x", "t"])
ERROR: AssertionError: Function abs not supported internally
[...]
```

## Derivatives

`differentiate` returns the symbolic derivative with respect to one variable.

```@example expressions
func = ScalarExpressionFunction{Float64}("3 * t^2", ["x", "y", "t"])
rate = FiniteElementContainers.Expressions.differentiate(func, ["x", "y", "t"], "t")
@assert rate(x, 2.0) ≈ 12 # hide
rate(x, 2.0)
```

## API

```@autodocs
Modules = [FiniteElementContainers.Expressions]
Order = [:module, :type, :function]
```
