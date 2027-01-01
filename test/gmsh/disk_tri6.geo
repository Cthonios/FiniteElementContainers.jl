// Quarter disk of quadratic triangles, with elements that follow the curved boundary
SetFactory("OpenCASCADE");

Point(1) = {0, 0, 0};
Point(2) = {1, 0, 0};
Point(3) = {0, 1, 0};

Line(1) = {1, 2};
Circle(2) = {2, 1, 3};
Line(3) = {3, 1};

Curve Loop(1) = {1, 2, 3};
Plane Surface(1) = {1};

Physical Surface("disk") = {1};
Physical Curve("boundary") = {1, 2, 3};
Physical Curve("arc") = {2};

Mesh.MeshSizeMin = 0.4;
Mesh.MeshSizeMax = 0.4;
Mesh.ElementOrder = 2;
