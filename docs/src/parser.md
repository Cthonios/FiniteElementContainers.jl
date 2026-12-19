```@meta
CurrentModule = FiniteElementContainers
```

# Input files

`InputFileParser` reads TOML and YAML files into nested dictionaries. [AppTools](@ref) is built on it. Use it directly if you want to
define your own file format.

```@example parser
using FiniteElementContainers
import FiniteElementContainers.InputFileParser

parser = InputFileParser.Parser("input.toml")
InputFileParser.get_nested_block(parser, "mesh")
```

The complete contents are in `parser.data`. YAML files need the package YAML.jl:

```julia
using YAML
parser = InputFileParser.Parser("input.yaml")
```

## API

```@autodocs
Modules = [FiniteElementContainers.InputFileParser]
Order = [:module, :type, :function]
```
