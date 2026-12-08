classdef TestTracker
    %TestTracker

    methods (Static)
        function [f1, f2, bbox] = frames()
            f1 = 255*ones(120, 160, 3, 'uint8');
            f1(30:70, 40:80, :) = 0;
            f2 = 255*ones(120, 160, 3, 'uint8');
            f2(35:75, 45:85, :) = 0;
            bbox = [40 30 40 40];
        end
    end

    methods (Static)
        function test_mil
            [f1, f2, bbox] = TestTracker.frames();
            tracker = cv.TrackerMIL();
            assert(isa(tracker, 'cv.Tracker'));
            tracker.init(f1, bbox);
            [ok, bb] = tracker.update(f2);
            validateattributes(ok, {'logical'}, {'scalar'});
            validateattributes(bb, {'numeric'}, {'vector', 'numel',4});
        end

        function test_csrt
            [f1, f2, bbox] = TestTracker.frames();
            tracker = cv.TrackerCSRT();
            tracker.init(f1, bbox);
            [ok, bb] = tracker.update(f2);
            validateattributes(ok, {'logical'}, {'scalar'});
            validateattributes(bb, {'numeric'}, {'vector', 'numel',4});
        end

        function test_kcf
            [f1, f2, bbox] = TestTracker.frames();
            tracker = cv.TrackerKCF();
            tracker.init(f1, bbox);
            [ok, bb] = tracker.update(f2);
            validateattributes(ok, {'logical'}, {'scalar'});
            validateattributes(bb, {'numeric'}, {'vector', 'numel',4});
        end

        function test_params
            [f1, ~, bbox] = TestTracker.frames();
            p = struct('samplerInitInRadius', 3.0, 'samplerSearchWinSize', 15.0);
            tracker = cv.TrackerMIL(p);
            tracker.init(f1, bbox);
            score = tracker.getTrackingScore();
            validateattributes(score, {'numeric'}, {'scalar'});
        end

        function test_dnn_trackers_error
            % DNN-based trackers need external model files; constructing
            % them without models should raise an OpenCV error
            for t = {'TrackerDaSiamRPN', 'TrackerNano', 'TrackerVit'}
                try
                    cv.(t{1})();
                    throw('UnitTest:Fail');
                catch e
                    assert(strcmp(e.identifier,'mexopencv:error'));
                end
            end
        end

        function test_error
            try
                cv.Tracker('NoSuchTracker');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
