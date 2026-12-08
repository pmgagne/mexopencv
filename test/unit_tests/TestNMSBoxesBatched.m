classdef TestNMSBoxesBatched
    %TestNMSBoxesBatched

    methods (Static)
        function test_1
            % two duplicate boxes of class 1 (one suppressed) + one of class 2
            bboxes = [0 0 10 10; 0.5 0.5 10.5 10.5; 50 50 60 60];
            scores = [0.9 0.8 0.7];
            class_ids = [1 1 2];
            indices = cv.NMSBoxesBatched(bboxes, scores, class_ids, 0.5, 0.5);
            validateattributes(indices, {'numeric'}, ...
                {'vector', 'integer', 'nonnegative'});
            assert(isequal(sort(indices(:)'), [0 2]));
        end

        function test_topk
            bboxes = [0 0 10 10; 20 20 30 30; 40 40 50 50];
            scores = [0.9 0.8 0.7];
            class_ids = [0 0 0];
            indices = cv.NMSBoxesBatched(bboxes, scores, class_ids, 0.5, 0.5, ...
                'TopK',2);
            validateattributes(indices, {'numeric'}, ...
                {'vector', 'integer', 'nonnegative'});
            assert(numel(indices) <= 2);
        end

        function test_error_argnum
            try
                cv.NMSBoxesBatched();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
