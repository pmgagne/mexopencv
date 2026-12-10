classdef TestSoftNMSBoxes
    %TestSoftNMSBoxes

    methods (Static)
        function test_1
            bboxes = [0 0 10 10; 0.5 0.5 10.5 10.5; 50 50 60 60];
            scores = [0.9 0.8 0.7];
            [indices, updated_scores] = cv.softNMSBoxes(bboxes, scores, 0.1, 0.5);
            validateattributes(indices, {'numeric'}, ...
                {'vector', 'integer', 'nonnegative'});
            validateattributes(updated_scores, {'numeric'}, ...
                {'vector', 'real', 'nonnegative'});
            assert(numel(updated_scores) == numel(indices));
            assert(numel(indices) <= numel(scores));
        end

        function test_linear
            bboxes = [0 0 10 10; 0.5 0.5 10.5 10.5];
            scores = [0.9 0.8];
            [indices, updated_scores] = cv.softNMSBoxes(bboxes, scores, ...
                0.1, 0.5, 'Method','Linear');
            validateattributes(indices, {'numeric'}, {'vector'});
            validateattributes(updated_scores, {'numeric'}, {'vector'});
            assert(numel(updated_scores) == numel(indices));
        end

        function test_error_argnum
            try
                cv.softNMSBoxes();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
