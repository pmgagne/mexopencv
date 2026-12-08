classdef TestReadNetFromModelOptimizer
    %TestReadNetFromModelOptimizer

    methods (Static)
        function test_1
            model = fullfile(mexopencv.root(), 'test', 'dnn', 'OpenVINO', ...
                'model.xml');
            bin = fullfile(mexopencv.root(), 'test', 'dnn', 'OpenVINO', ...
                'model.bin');
            if exist(model, 'file') ~= 2 || exist(bin, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
            net = cv.readNetFromModelOptimizer(model, bin);
            assert(~net.empty());
        end

        function test_error
            try
                cv.readNetFromModelOptimizer('/no/such/model.xml');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
