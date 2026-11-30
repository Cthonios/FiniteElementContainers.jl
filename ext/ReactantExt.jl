module ReactantExt

import FiniteElementContainers as FEC
using KernelAbstractions
using Reactant

# function FEC.fec_dense_array(::ReactantBackend, ::Type{RT}, size...)
#     return Reactant.to_rarray(zeros(RT, size...))
# end
function create_field(
    dof::FEC.DofManager{C, IT, IDs, Var},
    float_type::Type{RT} = Float64
) where {C, IT, IDs <: Reactant.ConcretePJRTArray, Var, RT <: Number}
    # backend = KA.get_backend(dof)
    # data = fec_dense_array(backend, float_type, length(dof))
    data = Reactant.to_rarray(zeros(RT, length(dof)))
    var = dof.var
    fspace = var.fspace
    if _field_type(fspace) == H1Field
        field = H1Field{RT, typeof(data), num_fields(var)}(data)
    elseif _field_type(fspace) == HcurlField
        field = HcurlField{RT, typeof(data), num_fields(var)}(data)
    elseif _field_type(fspace) == HdivField
        field = HdivField{RT, typeof(data), num_fields(var)}(data)
    elseif _field_type(fspace) == L2Field
        field = L2Field{RT, typeof(data), num_fields(var)}(undef, block_quadrature_sizes(fspace))
        fill!(field, zero(RT))
    end
    return field
end

function FEC.create_unknowns(
    dof::FEC.DofManager{C, IT, IDs, Var},
    float_type::Type{RT} = Float64
) where {C, IT, IDs <: Reactant.ConcretePJRTArray, Var, RT <: Number}
    if C
        return Reactant.to_rarray(zeros(RT, length(dof)))
    else
        return Reactant.to_rarray(zeros(RT, length(dof.unknown_dofs)))
    end
end

Reactant.make_tracer(
    seen, @nospecialize(prev::FEC.HostVector), @nospecialize(path),
    mode::Reactant.TraceMode; kwargs...
) = prev

Reactant.traced_type_inner(
    @nospecialize(T::Type{<:FEC.HostVector}), seen,
    mode::Reactant.TraceMode, @nospecialize(track_numbers::Type), sharding, runtime
) = T

end # module
