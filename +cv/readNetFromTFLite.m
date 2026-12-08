function net = readNetFromTFLite(model, engine)
%READNETFROMTFLITE  Reads a network model stored in TFLite format
%
%    net = cv.readNetFromTFLite(model)
%    net = cv.readNetFromTFLite(model, engine)
%
% ## Input
% * __model__ path to the `.tflite` file with the binary flatbuffers
%   description of the network architecture.
% * __engine__ (optional) select the DNN engine to be used. Either a numeric
%   value or one of the strings `'Auto'` (default), `'OpenCV'` and `'ORT'`.
%
% ## Output
% * __net__ an instance of cv.Net. Network object ready to do forward pass,
%   throws an exception in failure cases.
%
% This is a convenience wrapper around the `cv.Net('TFLite', ...)` constructor.
%
% See also: cv.Net, cv.readNet, cv.readNetFromONNX
%
    if nargin < 2, engine = 0; end
    if ischar(engine)
        engines = {'Auto', 'OpenCV', 'ORT'};
        idx = find(strcmpi(engine, engines), 1);
        if isempty(idx)
            error('mexopencv:error', 'Unrecognized engine %s', engine);
        end
        engine = idx - 1;
    end
    net = cv.Net('TFLite', model, engine);
end
