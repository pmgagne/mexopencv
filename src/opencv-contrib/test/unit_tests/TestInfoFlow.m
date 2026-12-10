classdef TestInfoFlow
    %TestInfoFlow

    methods (Static)
        function test_1
            img = uint8(rand(32, 32, 3)*255);
            tmap = uint8(zeros(32, 32));
            tmap(8:24, 8:24) = 128;
            a = cv.infoFlow(img, tmap);
            validateattributes(a, {'uint8'}, {'size',[32 32]});
        end

        function test_error
            try
                cv.infoFlow();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
