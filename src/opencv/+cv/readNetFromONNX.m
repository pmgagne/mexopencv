function net = readNetFromONNX(onnxFile, engine)
%READNETFROMONNX  Reads a network model stored in ONNX format
%
%    net = cv.readNetFromONNX(onnxFile)
%    net = cv.readNetFromONNX(onnxFile, engine)
%
% ## Input
% * __onnxFile__ path to the `.onnx` file with the description of the network
%   architecture.
% * __engine__ (optional) select the DNN engine to be used. Either a numeric
%   value or one of the strings `'Auto'` (default), `'OpenCV'` and `'ORT'`.
%
% ## Output
% * __net__ an instance of cv.Net. Network object ready to do forward pass,
%   throws an exception in failure cases.
%
% This is a convenience wrapper around the `cv.Net('ONNX', ...)` constructor.
%
% See also: cv.Net, cv.readNet, cv.readNetFromTFLite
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
    net = cv.Net('ONNX', onnxFile, engine);
end
