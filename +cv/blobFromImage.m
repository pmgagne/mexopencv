%BLOBFROMIMAGE  Creates a 4-dimensional blob from an image
%
%    blob = cv.blobFromImage(img, 'OptionName', optionValue, ...)
%
% ## Input
% * __img__ input image (with 1-, 3- or 4-channels).
%
% ## Output
% * __blob__ 4-dimensional Mat with NCHW dimensions order (single by default).
%
% ## Options
% * __ScaleFactor__ multiplier for `img` values. default 1.0
% * __Size__ spatial size for output image `[w,h]`. default `[0,0]`
% * __Mean__ scalar with mean values which are subtracted from channels.
%   Values are intended to be in `(mean-R, mean-G, mean-B)` order if `img`
%   has BGR ordering and `SwapRB` is true. default `[0,0,0]`
% * __SwapRB__ flag which indicates that swap first and last channels in
%   3-channel image is necessary. default false
% * __Crop__ flag which indicates whether image will be cropped after resize
%   or not. default false
% * __Depth__ depth of output blob, one of `'uint8'` or `'single'`.
%   default `'single'`
% * __Interpolation__ resize interpolation mode, default 'Linear'. One of:
%   'Nearest', 'Linear', 'Cubic', 'Area', 'Lanczos4', 'LinearExact'.
%
% If `Crop` is true, input image is resized so one side after resize is
% equal to corresponding dimension in `Size` and another one is equal or
% larger. Then, crop from the center is performed. If `Crop` is false, direct
% resize without cropping and preserving aspect ratio is performed.
%
% The order and usage of `ScaleFactor` and `Mean` are `(input - mean) *
% scalefactor`.
%
% See also: cv.Net.blobFromImages, cv.Net.imagesFromBlob
%
