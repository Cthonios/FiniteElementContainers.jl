SetFactory("OpenCASCADE");

Rectangle(1) = {0, 0, 0, 1, 1};

Physical Surface("domain") = {1};
Physical Curve("bottom") = {1};
Physical Curve("right") = {2};
Physical Curve("top") = {3};
Physical Curve("left") = {4};

Mesh.MeshSizeMin = 0.25;
Mesh.MeshSizeMax = 0.25;
