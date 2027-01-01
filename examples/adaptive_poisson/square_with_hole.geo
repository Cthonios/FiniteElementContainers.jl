SetFactory("OpenCASCADE");

Rectangle(1) = {-1, -1, 0, 2, 2};
Disk(2) = {0, 0, 0, 0.3};
BooleanDifference(3) = { Surface{1}; Delete; }{ Surface{2}; Delete; };

hole() = Curve In BoundingBox {-0.31, -0.31, -0.1, 0.31, 0.31, 0.1};
all() = Boundary{ Surface{3}; };
all() -= {hole()};

Physical Surface("domain") = {3};
Physical Curve("outer") = {all()};
Physical Curve("hole") = {hole()};

// refinement does not make the hole rounder
Mesh.MeshSizeFromCurvature = 32;
Mesh.MeshSizeMin = 0.05;
Mesh.MeshSizeMax = 0.2;
