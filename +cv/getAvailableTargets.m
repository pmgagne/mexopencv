%GETAVAILABLETARGETS  Returns list of available DNN target devices for a backend
%
%    targets = cv.getAvailableTargets(backend)
%
% ## Input
% * __backend__ computation backend name. One of:
%   'Default', 'InferenceEngine', 'OpenCV', 'VKCOM', 'CUDA', 'WebNN',
%   'TIMVX', 'CANN'.
%
% ## Output
% * __targets__ cell array of target device names available for the given
%   backend. Each is one of:
%   'CPU', 'OpenCL', 'OpenCL_FP16', 'Myriad', 'Vulkan', 'FPGA', 'CUDA',
%   'CUDA_FP16', 'HDDL', 'NPU', 'CPU_FP16'.
%
% See also: cv.Net, cv.Net.setPreferableBackend
%
