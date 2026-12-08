%CREATEMESHBPA  Reconstructs a triangle mesh using the Ball-Pivoting algorithm
%
%    [vertices, triangles] = cv.createMeshBPA(inputCloud, normals)
%    [vertices, triangles] = cv.createMeshBPA(inputCloud, normals, radii)
%
% ## Output
% * __vertices__ output mesh vertices (a copy of the input points).
% * __triangles__ Mx3 triangle vertex indices.
%
% See also: cv.estimateMedianSpacing, cv.orientNormalsConsistent
%
