%LOADPOINTCLOUD  Loads a point cloud from a file
%
%    [vertices, normals, rgb] = cv.loadPointCloud(filename)
%
% ## Input
% * __filename__ name of the file. Supported formats: Wavefront OBJ (`.obj`)
%   and Polygon File Format (`.ply`).
%
% ## Output
% * __vertices__ vertex coordinates, each value contains 3 floats.
% * __normals__ per-vertex normals, each value contains 3 floats.
% * __rgb__ per-vertex colors, each value contains 3 floats.
%
% See also: cv.savePointCloud, cv.loadMesh
%
