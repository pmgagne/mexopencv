classdef TestGetAvailableTargets
    %TestGetAvailableTargets

    methods (Static)
        function test_1
            targets = cv.getAvailableTargets('OpenCV');
            assert(iscellstr(targets));
            assert(~isempty(targets));
            assert(ismember('CPU', targets));
        end

        function test_default
            targets = cv.getAvailableTargets('Default');
            assert(iscellstr(targets));
        end

        function test_error_argnum
            try
                cv.getAvailableTargets();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
