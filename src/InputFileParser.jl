module InputFileParser

using TOML

struct InputFileTypeNotSupported <: Exception
end

const TOML_INPUT = 1
const YAML_INPUT = 2

function _parse_yaml_file end

struct Parser
    data::Dict{String, Any}
    input_file::String
    input_style::Int
end

"""
    Parser(input_file)

Read a `.toml` or `.yaml` input file. The latter requires `using YAML`.
"""
function Parser(input_file::String)
    _, ext = splitext(input_file)
    if ext == ".toml"
        data = TOML.parsefile(input_file)
        input_style = TOML_INPUT
        return Parser(data, input_file, input_style)
    elseif ext == ".yaml"
        try
            data = _parse_yaml_file(input_file)::Dict{String, Any}
            input_style = YAML_INPUT
            return Parser(data, input_file, input_style)
        catch e
            if e isa MethodError
                @error "You need to load YAML to use yaml files."
                throw(e)
            else
                throw(e)
            end
        end
    end
    throw(InputFileTypeNotSupported())
end

function Base.getindex(parser::Parser, key::String)
    return parser.data[key]
end

function Base.haskey(parser::Parser, key::String)
    return haskey(parser.data, key)
end

function get_nested_block(parser::Parser, key::String)
    val = parser.data[key]::Dict{String, Any}
    return val
end

function get_dict_array(parser::Parser, block::Dict{String, Any}, key::String)
    if parser.input_style == TOML_INPUT
        temp = block[key]::Vector{Any}
        ret = Dict{String, Any}[]
        for val in temp
            push!(ret, val::Dict{String, Any})
        end
        return ret
    elseif parser.input_style == YAML_INPUT
        return block[key]::Vector{Dict{String, Any}}
    end
end

function get_dict_array(parser::Parser, key::String)
    if parser.input_style == TOML_INPUT
        temp = parser[key]::Vector{Any}
        ret = Dict{String, Any}[]
        for val in temp
            push!(ret, val::Dict{String, Any})
        end
        return ret
    elseif parser.input_style == YAML_INPUT
        return parser[key]::Vector{Dict{String, Any}}
    end
end

function get_string_array(parser::Dict, key::String, input_style::Int)::Vector{String}
    return parser[key]::Vector{String}
end

function get_string_array(parser::Parser, key::String)::Vector{String}
    return parser[key]::Vector{String}
end

# juliac unsafe but easier
function get_value(parser::Parser, key::String)
    return parser[key]
end

# juliac safe but need to know type
function get_value(parser::Parser, key::String, type::Type{T}) where T
    val = parser[key]::type
    return val
end

end # module InputFileParser
