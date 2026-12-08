%DEPTHTO3D  Converts a depth image to 3D points
%
%    points3d = cv.depthTo3d(depth, K)
%    points3d = cv.depthTo3d(depth, K, mask)
%
% ## Input
% * __depth__ depth image (CV_16U in mm, or CV_32F/CV_64F in meters).
% * __K__ camera calibration matrix.
% * __mask__ (optional) mask of points to consider.
%
% ## Output
% * __points3d__ resulting 3D points (4 channels `[x,y,z,0]`).
%
% See also: cv.depthTo3dSparse, cv.rescaleDepth
%
