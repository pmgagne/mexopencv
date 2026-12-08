%OMNIDIRUNDISTORTIMAGE  Undistorts an omnidirectional image to a perspective image
%
%    undistorted = cv.omnidirUndistortImage(distorted, K, D, xi, flags)
%    undistorted = cv.omnidirUndistortImage(..., 'OptionName', optionValue, ...)
%
% ## Options
% * __Knew__ new camera matrix. default `[]`
% * __NewSize__ new image size. default `[]`
% * __R__ rectification rotation. default `eye(3)`
%
% See also: cv.undistort, cv.omnidirInitUndistortRectifyMap
%
