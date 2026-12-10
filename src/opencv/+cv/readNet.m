function net = readNet(model, config, framework, engine)
%READNET  Read deep learning network represented in one of the supported formats
%
%    net = cv.readNet(model)
%    net = cv.readNet(model, config)
%    net = cv.readNet(model, config, framework)
%    net = cv.readNet(model, config, framework, engine)
%
% ## Input
% * __model__ binary file contains trained weights. The following file
%   extensions are expected for models from different frameworks:
%   * `*.bin` | `*.onnx` (OpenVINO)
%   * `*.onnx` (ONNX)
% * __config__ (optional) text file contains network configuration. It could
%   be a file with the `*.xml` extension (OpenVINO). Default `''`.
% * __framework__ (optional) explicit framework name tag to determine a
%   format, e.g. `'ONNX'` or `'TFLite'`. Default `''` (auto-detect).
% * __engine__ (optional) select the DNN engine to be used. Either a numeric
%   value or one of the strings `'Auto'` (default), `'OpenCV'` and `'ORT'`.
%
% ## Output
% * __net__ an instance of cv.Net. Network object ready to do forward pass,
%   throws an exception in failure cases.
%
% This function automatically detects the origin framework of the trained
% model and calls the appropriate reader (`cv.readNetFromONNX`,
% `cv.readNetFromTFLite`, `cv.readNetFromModelOptimizer`, etc.). The order of
% the `model` and `config` arguments does not matter.
%
% See also: cv.Net, cv.readNetFromONNX, cv.readNetFromTFLite,
%  cv.readNetFromModelOptimizer
%
    if nargin < 2, config = ''; end
    if nargin < 3, framework = ''; end
    if nargin < 4, engine = 0; end
    if ischar(engine)
        engines = {'Auto', 'OpenCV', 'ORT'};
        idx = find(strcmpi(engine, engines), 1);
        if isempty(idx)
            error('mexopencv:error', 'Unrecognized engine %s', engine);
        end
        engine = idx - 1;
    end
    net = cv.Net('ReadNet', model, config, framework, engine);
end
