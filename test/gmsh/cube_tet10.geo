// Unit cube of quadratic tetrahedra
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 1, 1, 1};
Transfinite Curve{:} = 4;
Transfinite Surface{:};
Transfinite Volume{:};

e = 1e-3;
left[]  = Surface In BoundingBox{-e, -e, -e, e, 1 + e, 1 + e};
right[] = Surface In BoundingBox{1 - e, -e, -e, 1 + e, 1 + e, 1 + e};
Physical Surface("left")  = left[];
Physical Surface("right") = right[];
Physical Volume("cube")   = {1};

Mesh.ElementOrder = 2;
