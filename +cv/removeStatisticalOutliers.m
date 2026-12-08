%REMOVESTATISTICALOUTLIERS  Removes statistical outliers from a point cloud
%
%    [outputCloud, keptIndices] = cv.removeStatisticalOutliers(inputCloud)
%    [...] = cv.removeStatisticalOutliers(inputCloud, 'OptionName', optionValue, ...)
%
% ## Options
% * __MeanK__ number of nearest neighbors used to estimate the mean distance
%   of each point. default 20
% * __StddevMulThresh__ standard-deviation multiplier for the distance
%   threshold. default 2.0
%
% See also: cv.removeRadiusOutliers
%
