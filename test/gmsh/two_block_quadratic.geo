// Two blocks of quadratic elements, quads on the left and triangles on the right
SetFactory("OpenCASCADE");

Point(1) = {0, 0, 0};
Point(2) = {1, 0, 0};
Point(3) = {2, 0.2, 0};
Point(4) = {2, 1.2, 0};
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

Transfinite Curve{1:7} = 4;
Transfinite Surface{1};
Transfinite Surface{2};
Recombine Surface{1};

Physical Surface("quads") = {1};
Physical Surface("tris") = {2};
Physical Curve("left") = {4};
Physical Curve("right") = {6};
Physical Curve("bottom") = {1};
Physical Curve("top") = {3};

Mesh.ElementOrder = 2;
Mesh.SecondOrderIncomplete = 0;
