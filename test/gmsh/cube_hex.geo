SetFactory("OpenCASCADE");

Box(1) = {0, 0, 0, 1, 1, 1};

e = 1e-3;
left[]  = Surface In BoundingBox{-e, -e, -e, e, 1 + e, 1 + e};
right[] = Surface In BoundingBox{1 - e, -e, -e, 1 + e, 1 + e, 1 + e};

Transfinite Curve{:} = 4;
Transfinite Surface{:};
Recombine Surface{:};
Transfinite Volume{:};

Physical Surface("left")     = left[];
Physical Surface("right")    = right[];
Physical Surface("boundary") = Surface{:};
Physical Volume("domain")    = {1};
