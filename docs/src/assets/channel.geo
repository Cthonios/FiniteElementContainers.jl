// Unit cube of quadratic tetrahedra, n subdivisions along each edge
SetFactory("OpenCASCADE");
n = 8;
Box(1) = {0, 0, 0, 1, 1, 1};

Transfinite Curve{:} = n + 1;
Transfinite Surface{:};
Transfinite Volume{:};

e = 1e-3;
left[]   = Surface In BoundingBox{-e, -e, -e, e, 1 + e, 1 + e};
right[]  = Surface In BoundingBox{1 - e, -e, -e, 1 + e, 1 + e, 1 + e};
bottom[] = Surface In BoundingBox{-e, -e, -e, 1 + e, e, 1 + e};
top[]    = Surface In BoundingBox{-e, 1 - e, -e, 1 + e, 1 + e, 1 + e};
back[]   = Surface In BoundingBox{-e, -e, -e, 1 + e, 1 + e, e};
front[]  = Surface In BoundingBox{-e, -e, 1 - e, 1 + e, 1 + e, 1 + e};

Physical Surface("left")   = left[];
Physical Surface("right")  = right[];
Physical Surface("bottom") = bottom[];
Physical Surface("top")    = top[];
Physical Surface("back")   = back[];
Physical Surface("front")  = front[];
Physical Volume("fluid")   = {1};

Mesh.ElementOrder = 2;
