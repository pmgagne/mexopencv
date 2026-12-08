%BOUNDINGBOX3D  Computes the axis-aligned bounding box of a point cloud
%
%    [minBound, maxBound] = cv.boundingBox3D(inputCloud)
%
% ## Input
% * __inputCloud__ input point cloud (Nx3 or Nx1 CV_32FC3).
%
% ## Output
% * __minBound__ minimum corner `[x,y,z]`.
% * __maxBound__ maximum corner `[x,y,z]`.
%
% See also: cv.orientedBoundingBox3D, cv.approxEnclosingSphere3D
%
