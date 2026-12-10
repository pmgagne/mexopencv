%REMOVERADIUSOUTLIERS  Removes radius outliers from a point cloud
%
%    [outputCloud, keptIndices] = cv.removeRadiusOutliers(inputCloud, radius)
%    [...] = cv.removeRadiusOutliers(..., 'OptionName', optionValue, ...)
%
% ## Input
% * __radius__ search radius.
%
% ## Options
% * __MinNeighbors__ minimum number of neighbors required to keep a point.
%   default 16
%
% See also: cv.removeStatisticalOutliers
%
