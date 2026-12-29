// Channel with a circular inclusion of a different permeability
SetFactory("OpenCASCADE");

L = 2.0;
H = 1.0;
xc = 0.8;
yc = 0.5;
R = 0.25;
h = 0.05;

Mesh.CharacteristicLengthMin = h;
Mesh.CharacteristicLengthMax = h;

Rectangle(1) = {0, 0, 0, L, H};
Disk(2) = {xc, yc, 0, R, R};
BooleanFragments{ Surface{1}; Delete; }{ Surface{2}; Delete; }

eps = 1e-6;
inclusion[] = Surface In BoundingBox{xc - R - eps, yc - R - eps, -eps, xc + R + eps, yc + R + eps, eps};
all[] = Surface In BoundingBox{-eps, -eps, -eps, L + eps, H + eps, eps};
matrix[] = all[];
matrix[] -= inclusion[];

left[] = Curve In BoundingBox{-eps, -eps, -eps, eps, H + eps, eps};
right[] = Curve In BoundingBox{L - eps, -eps, -eps, L + eps, H + eps, eps};
bottom[] = Curve In BoundingBox{-eps, -eps, -eps, L + eps, eps, eps};
top[] = Curve In BoundingBox{-eps, H - eps, -eps, L + eps, H + eps, eps};

Physical Surface("matrix") = {matrix[]};
Physical Surface("inclusion") = {inclusion[]};
Physical Curve("inlet") = {left[]};
Physical Curve("outlet") = {right[]};
Physical Curve("walls") = {bottom[], top[]};

Mesh 2;
