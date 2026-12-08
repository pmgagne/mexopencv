classdef TestReadNetFromTFLite
    %TestReadNetFromTFLite

    methods (Static)
        function test_1
            model = fullfile(mexopencv.root(), 'test', 'dnn', 'TFLite', ...
                'mobilenet.tflite');
            if exist(model, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
            net = cv.readNetFromTFLite(model);
            assert(~net.empty());
        end

        function test_error
            try
                cv.readNetFromTFLite('/no/such/model.tflite');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
