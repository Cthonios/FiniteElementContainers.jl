# julia setup.jl: creates one environment per package, and one for plot.jl, in envs/ and the meshes in meshes/
using Pkg
cd(@__DIR__)
v(name, version) = PackageSpec(; name, version)
common = [v("Krylov", "0.10.13")]
envs = [
    "fec"       => [v("Gmsh", "0.3.1"), v("Tensors", "1.17.2"), v("ReferenceFiniteElements", "0.17.0")],
    "ferrite"   => [v("Ferrite", "1.7.0"), v("FerriteGmsh", "1.5.0"), v("Tensors", "1.17.2")],
    "gridap"    => [v("Gridap", "0.20.12"), v("GridapGmsh", "0.7.4")],
    "finetools" => [v("FinEtools", "8.2.13"), v("Gmsh", "0.3.1"), v("Tensors", "1.17.2")],
    "lowlevel"  => [v("LowLevelFEM", "1.21.1"), v("ForwardDiff", "1.5.1"), v("StaticArrays", "1")],
]
for (name, specs) in envs
    Pkg.activate(joinpath("envs", name))
    name == "fec" && Pkg.develop(path = "../../..")
    Pkg.add([common; specs])
    Pkg.precompile()
end

Pkg.activate("envs/plot")
Pkg.add("CairoMakie")

Pkg.activate("envs/fec")
using Gmsh: Gmsh, gmsh
mkpath("meshes")
for n in (8, 16, 24, 32)
    write("meshes/hex$n.geo", replace(read("cube.geo", String), "N = 8;" => "N = $n;"))
    Gmsh.initialize(["-v", "0"])
    gmsh.open("meshes/hex$n.geo"); gmsh.model.mesh.generate(3); gmsh.write("meshes/hex$n.msh")
    Gmsh.finalize()
end
