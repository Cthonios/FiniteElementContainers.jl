// Two blocks of linear triangles with a side set on the interface between them
SetFactory("OpenCASCADE");

Point(1) = {0, 0, 0};
Point(2) = {1, 0, 0};
Point(3) = {2, 0, 0};
Point(4) = {2, 1, 0};
Point(5) = {1, 1, 0};
Point(6) = {0, 1, 0};

Line(1) = {1, 2};
Line(2) = {2, 5};
Line(3) = {5, 6};
Line(4) = {6, 1};
Line(5) = {2, 3};
Line(6) = {3, 4};
Line(7) = {4, 5};

Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};
Curve Loop(2) = {5, 6, 7, -2};
Plane Surface(2) = {2};

Physical Surface("left_block") = {1};
Physical Surface("right_block") = {2};
Physical Curve("boundary") = {1, 3, 4, 5, 6, 7};
Physical Curve("interface") = {2};

Mesh.MeshSizeMin = 0.4;
Mesh.MeshSizeMax = 0.4;
