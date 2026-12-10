%DETECTTEXTSWT  Applies the Stroke Width Transform operator for text detection
%
%    result = cv.detectTextSWT(input, dark_on_light)
%    [result, draw, chainBBs] = cv.detectTextSWT(...)
%
% ## Input
% * __input__ input 3-channel image.
% * __dark_on_light__ whether the text is darker or lighter than the background.
%
% ## Output
% * __result__ Nx4 matrix of bounding boxes likely containing text.
% * __draw__ visualization image.
% * __chainBBs__ chained bounding boxes.
%
% See also: cv.computeNMChannels
%
