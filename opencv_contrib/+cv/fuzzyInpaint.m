%FUZZYINPAINT  Fuzzy image inpainting
%
%    output = cv.fuzzyInpaint(image, mask, radius, function, algorithm)
%
% ## Input
% * __image__ input 8-bit image.
% * __mask__ mask marking the unwanted area.
% * __radius__ radius of the basic function.
% * __function__ basic function type, `'Linear'` or `'Sinus'`.
% * __algorithm__ one of `'OneStep'`, `'MultiStep'`, `'Iterative'`.
%
% See also: cv.createKernel, cv.fuzzyFilter
%
