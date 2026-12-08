function net = readNetFromModelOptimizer(xml, bin)
%READNETFROMMODELOPTIMIZER  Load a network from Intel's Model Optimizer intermediate representation
%
%    net = cv.readNetFromModelOptimizer(xml)
%    net = cv.readNetFromModelOptimizer(xml, bin)
%
% ## Input
% * __xml__ XML configuration file with network's topology.
% * __bin__ (optional) binary file with trained weights.
%
% ## Output
% * __net__ an instance of cv.Net. Networks imported from Intel's Model
%   Optimizer are launched in Intel's Inference Engine backend.
%
% This is a convenience wrapper around the `cv.Net('ModelOptimizer', ...)`
% constructor.
%
% See also: cv.Net, cv.readNet
%
    if nargin < 2, bin = ''; end
    net = cv.Net('ModelOptimizer', xml, bin);
end
