using Tensors
const I2 = one(Tensor{2,3,Float64,9})
@inline function stress(H::Tensor{2,3,Float64,9})
    F = H + I2; Fit = inv(F)'
    return μ_*(F - Fit) + λ_*log(det(F))*Fit
end
@inline function tangent(H::Tensor{2,3,Float64,9})
    F = H + I2; G = inv(F)'; c = μ_ - λ_*log(det(F))
    return Tensor{4,3,Float64,81}((i,J,k,L) -> @inbounds μ_*(i==k)*(J==L) + λ_*G[i,J]*G[k,L] + c*G[i,L]*G[k,J])
end
