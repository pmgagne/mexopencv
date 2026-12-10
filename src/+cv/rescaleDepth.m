%RESCALEDEPTH  Rescales a depth image to the desired output type
%
%    out = cv.rescaleDepth(in, type)
%    out = cv.rescaleDepth(in, type, depth_factor)
%
% ## Input
% * __in__ depth image (CV_16U in mm, or CV_32F/CV_64F in meters).
% * __type__ desired output type, e.g. `'single'` or `'double'`.
% * __depth_factor__ factor by which depth is converted to distance.
%   default 1000.0
%
% See also: cv.depthTo3d
%
