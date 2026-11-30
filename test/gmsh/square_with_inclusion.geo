SetFactory("OpenCASCADE");

// --------------------------------------------------
// Parameters
// --------------------------------------------------

L = 1.0;           // Square side length
xc = 0.5;          // Inclusion center x
yc = 0.5;          // Inclusion center y
R  = 0.2;          // Inclusion radius

h = 0.025;         // Characteristic mesh size

Mesh.CharacteristicLengthMin = h;
Mesh.CharacteristicLengthMax = h;

// --------------------------------------------------
// Geometry
// --------------------------------------------------

// Square
Rectangle(1) = {0, 0, 0, L, L};

// Circular inclusion
Disk(2) = {xc, yc, 0, R, R};

// --------------------------------------------------
// Boolean fragmentation
// --------------------------------------------------

// Split the square into matrix and inclusion regions.
// Keep both regions and ensure conformal interfaces.

BooleanFragments{
    Surface{1};
    Delete;
}{
    Surface{2};
    Delete;
}

// --------------------------------------------------
// Mesh settings
// --------------------------------------------------

// Recombine the matrix into quadrilaterals.
// Leave the circular inclusion as triangles.

Mesh.RecombineAll = 0;

// Use the Frontal-Delaunay algorithm
Mesh.Algorithm = 6;

// --------------------------------------------------
// Physical groups
// --------------------------------------------------

// Identify surfaces using their geometric locations.

matrix[] = Surface In BoundingBox{
    -1e-6, -1e-6, -1e-6,
    L+1e-6, L+1e-6, 1e-6
};

inclusion[] = Surface In BoundingBox{
    xc-R-1e-6, yc-R-1e-6, -1e-6,
    xc+R+1e-6, yc+R+1e-6, 1e-6
};

// --------------------------------------------------
// Boundary identification
// --------------------------------------------------

// Outer square boundaries
left[] = Curve In BoundingBox{
    -1e-6, -1e-6, -1e-6,
     1e-6, L+1e-6, 1e-6
};

right[] = Curve In BoundingBox{
    L-1e-6, -1e-6, -1e-6,
    L+1e-6, L+1e-6, 1e-6
};

bottom[] = Curve In BoundingBox{
    -1e-6, -1e-6, -1e-6,
    L+1e-6,  1e-6, 1e-6
};

top[] = Curve In BoundingBox{
    -1e-6, L-1e-6, -1e-6,
    L+1e-6, L+1e-6, 1e-6
};

// Circular interface
circle[] = Curve In BoundingBox{
    xc-R-1e-6, yc-R-1e-6, -1e-6,
    xc+R+1e-6, yc+R+1e-6, 1e-6
};

// --------------------------------------------------
// Physical groups
// --------------------------------------------------

Physical Curve("left")   = {left[]};
Physical Curve("right")  = {right[]};
Physical Curve("bottom") = {bottom[]};
Physical Curve("top")    = {top[]};

Physical Curve("boundary") = {
    left[], right[], bottom[], top[]
};

Physical Curve("interface") = {circle[]};

Physical Surface("matrix") = {matrix[]};
Physical Surface("inclusion") = {inclusion[]};

Physical Surface("domain") = {matrix[], inclusion[]};

// --------------------------------------------------
// Generate mesh
// --------------------------------------------------

Mesh 2;
