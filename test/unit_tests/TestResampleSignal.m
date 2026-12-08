classdef TestResampleSignal
    %TestResampleSignal

    methods (Static)
        function test_1
            x = single(sin(2*pi*50*(0:999)/1000));
            y = cv.resampleSignal(x, 1000, 2000);
            validateattributes(y, {'single'}, {'vector', 'numel',2000});
            % identity resampling
            z = cv.resampleSignal(x, 1000, 1000);
            assert(isequal(z(:), x(:)));
        end

        function test_error
            try
                cv.resampleSignal(single(ones(1,10)), 10, 20);
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
