// Channel with a cylinder, 2.2 x 0.41, of quadratic quadrilaterals
SetFactory("OpenCASCADE");
h = 0.1;            // element size in the channel
h_cylinder = 0.02;  // element size at the cylinder

Rectangle(1) = {0, 0, 0, 2.2, 0.41};
Disk(2) = {0.2, 0.2, 0, 0.05};
BooleanDifference(3) = { Surface{1}; Delete; }{ Surface{2}; Delete; };

e = 1e-3;
inlet[]    = Curve In BoundingBox{-e, -e, -e, e, 0.41 + e, e};
outlet[]   = Curve In BoundingBox{2.2 - e, -e, -e, 2.2 + e, 0.41 + e, e};
bottom[]   = Curve In BoundingBox{-e, -e, -e, 2.2 + e, e, e};
top[]      = Curve In BoundingBox{-e, 0.41 - e, -e, 2.2 + e, 0.41 + e, e};
cylinder[] = Curve In BoundingBox{0.15 - e, 0.15 - e, -e, 0.25 + e, 0.25 + e, e};

Physical Curve("inlet")    = inlet[];
Physical Curve("outlet")   = outlet[];
Physical Curve("bottom")   = bottom[];
Physical Curve("top")      = top[];
Physical Curve("cylinder") = cylinder[];
Physical Surface("fluid")  = {3};

// small elements at the cylinder, larger ones away from it
Field[1] = Distance;
Field[1].CurvesList = {cylinder[]};
Field[1].Sampling = 200;
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = h_cylinder;
Field[2].SizeMax = h;
Field[2].DistMin = 0.01;
Field[2].DistMax = 0.3;
Background Field = 2;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;

// every element is split into four, so the elements are half as large as set above
Mesh.Algorithm = 8;
Mesh.RecombineAll = 1;
Mesh.SubdivisionAlgorithm = 1;
Mesh.ElementOrder = 2;
