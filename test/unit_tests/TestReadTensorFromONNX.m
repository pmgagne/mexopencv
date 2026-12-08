classdef TestReadTensorFromONNX
    %TestReadTensorFromONNX

    methods (Static)
        function test_1
            tensor = fullfile(mexopencv.root(), 'test', 'dnn', 'ONNX', ...
                'tensor.pb');
            if exist(tensor, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
            T = cv.readTensorFromONNX(tensor);
            validateattributes(T, {'numeric'}, {'nonempty'});
        end

        function test_error
            try
                cv.readTensorFromONNX('/no/such/tensor.pb');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
