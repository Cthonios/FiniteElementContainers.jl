// Ball of quadratic tetrahedra, with elements that follow the curved boundary
SetFactory("OpenCASCADE");
Sphere(1) = {0, 0, 0, 1};

Physical Volume("ball")      = {1};
Physical Surface("boundary") = Surface{:};

Mesh.MeshSizeMin = 0.7;
Mesh.MeshSizeMax = 0.7;
Mesh.ElementOrder = 2;
