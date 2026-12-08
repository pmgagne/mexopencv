classdef TestReadNetFromONNX
    %TestReadNetFromONNX

    methods (Static)
        function test_1
            model = get_model();
            net = cv.readNetFromONNX(model);
            assert(isa(net, 'cv.Net') && isscalar(net));
            assert(~net.empty());
        end

        function test_engine
            model = get_model();
            net = cv.readNetFromONNX(model, 'Auto');
            assert(~net.empty());
            net = cv.readNetFromONNX(model, 0);
            assert(~net.empty());
        end

        function test_error
            try
                cv.readNetFromONNX('/no/such/model.onnx');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end

        function test_error_engine
            try
                cv.readNetFromONNX('foo.onnx', 'NoSuchEngine');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end

function model = get_model()
    model = fullfile(mexopencv.root(), 'test', 'dnn', 'SqueezeNet', ...
        'squeezenet1.1-7.onnx');
    if exist(model, 'file') ~= 2
        error('mexopencv:testskip', 'missing data');
    end
end
