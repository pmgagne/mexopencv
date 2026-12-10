classdef TestPolymorphicContribL12
    %TestPolymorphicContribL12  Tracker/Quality polymorphic type checks

    methods (Static)
        function test_tracker_wrong_type
            t = cv.TrackerMIL();
            mask = true(8, 8);
            TestPolymorphicContribL12.assert_error(@() ...
                Tracker_(t.id, 'setInitialMask', mask));
        end

        function test_quality_wrong_type
            img = uint8(zeros(8, 8));
            q = cv.QualityMSE(img);
            TestPolymorphicContribL12.assert_error(@() ...
                Quality_(q.id, 'getMaxPixelValue'));
            TestPolymorphicContribL12.assert_error(@() ...
                Quality_(q.id, 'setMaxPixelValue', 255));
        end
    end

    methods (Static, Access = private)
        function assert_error(f)
            try
                f();
            catch e
                assert(strcmp(e.identifier, 'mexopencv:error'));
                return;
            end
            error('UnitTest:Fail', 'Expected a controlled error');
        end
    end
end