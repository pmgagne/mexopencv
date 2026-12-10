classdef TestPolymorphicL12
    %TestPolymorphicL12  Polymorphic dispatch type checks

    methods (Static)
        function test_model_wrong_type
            m = cv.Model();
            frame = single(zeros(8, 8));
            % Detection dispatch must reject a plain Model before OpenCV.
            TestPolymorphicL12.assert_error(@() ...
                Model_(m.id, 'detect', frame));
            % Classification and text methods reject the wrong subtype too.
            TestPolymorphicL12.assert_error(@() ...
                Model_(m.id, 'classify', frame));
            TestPolymorphicL12.assert_error(@() ...
                Model_(m.id, 'detectTextRectangles', frame));
            TestPolymorphicL12.assert_error(@() ...
                Model_(m.id, 'segment', frame));
            TestPolymorphicL12.assert_error(@() ...
                Model_(m.id, 'estimate', frame));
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