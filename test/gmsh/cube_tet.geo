// Unit cube of unstructured linear tetrahedra
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 1, 1, 1};

Physical Surface("boundary") = Surface{:};
Physical Volume("cube")      = {1};

Mesh.MeshSizeMin = 0.25;
Mesh.MeshSizeMax = 0.25;
