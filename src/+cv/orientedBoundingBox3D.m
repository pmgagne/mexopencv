%ORIENTEDBOUNDINGBOX3D  Computes a PCA-based oriented bounding box of a point cloud
%
%    [center, axes, halfExtents] = cv.orientedBoundingBox3D(inputCloud)
%
% ## Output
% * __center__ box center `[x,y,z]`.
% * __axes__ 3x3 matrix, each row a unit box axis.
% * __halfExtents__ half-size along each axis.
%
% See also: cv.boundingBox3D
%
