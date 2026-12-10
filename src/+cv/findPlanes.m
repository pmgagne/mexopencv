%FINDPLANES  Finds the planes in a depth image
%
%    [mask, plane_coefficients] = cv.findPlanes(points3d, normals)
%    [...] = cv.findPlanes(..., 'OptionName', optionValue, ...)
%
% ## Options
% * __BlockSize__ size of blocks for a stable MSE. default 40
% * __MinSize__ minimum size of a cluster to be considered a plane. default 1600
% * __Threshold__ maximum distance of a point from a plane. default 0.01
% * __SensorErrorA__, __SensorErrorB__, __SensorErrorC__ sensor error
%   coefficients. default 0
%
% See also: cv.depthTo3d
%
