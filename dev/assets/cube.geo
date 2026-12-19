// Unit cube, n hexahedra along each edge
SetFactory("OpenCASCADE");
n = 4;
Box(1) = {0, 0, 0, 1, 1, 1};

Transfinite Curve{:} = n + 1;
Transfinite Surface{:};
Recombine Surface{:};
Transfinite Volume{:};

e = 1e-3;
left[]   = Surface In BoundingBox{-e, -e, -e, e, 1 + e, 1 + e};
right[]  = Surface In BoundingBox{1 - e, -e, -e, 1 + e, 1 + e, 1 + e};
bottom[] = Surface In BoundingBox{-e, -e, -e, 1 + e, e, 1 + e};
back[]   = Surface In BoundingBox{-e, -e, -e, 1 + e, 1 + e, e};

Physical Surface("left")   = left[];
Physical Surface("right")  = right[];
Physical Surface("bottom") = bottom[];
Physical Surface("back")   = back[];
Physical Volume("cube")    = {1};
