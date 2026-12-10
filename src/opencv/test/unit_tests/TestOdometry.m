classdef TestOdometry
    %TestOdometry

    methods (Static)
        function test_settings
            s = cv.OdometrySettings();
            assert(isa(s, 'cv.OdometrySettings'));
            s.setMinDepth(0.5);
            s.setMaxDepth(5.0);
            s.setMaxDepthDiff(0.7);
            s.setSobelSize(3);
            s.setSobelScale(0.5);
            s.setNormalWinSize(5);
            s.setAngleThreshold(30.0);
            s.setCameraMatrix(eye(3, 3, 'single'));
            assert(abs(s.getMinDepth() - 0.5) < 1e-6);
            assert(abs(s.getMaxDepth() - 5.0) < 1e-6);
            assert(s.getSobelSize() == 3);
            validateattributes(s.getCameraMatrix(), {'single'}, {'size',[3 3]});
        end

        function test_frame
            depth = single(ones(20, 20));
            image = uint8(zeros(20, 20, 3));
            f = cv.OdometryFrame(depth, image);
            assert(isa(f, 'cv.OdometryFrame'));
            validateattributes(f.getDepth(), {'single'}, {'size',[20 20]});
            D = f.getDepth();
            % Frame stores a reference/copy of the inputs
            assert(isequal(size(D), [20 20]));
        end

        function test_odometry
            s = cv.OdometrySettings();
            s.setCameraMatrix(eye(3, 3, 'single'));
            s.setMinDepth(0.0);
            s.setMaxDepth(10.0);
            o = cv.Odometry(0, s);
            assert(isa(o, 'cv.Odometry'));
            depth = single(ones(20, 20));
            Rt = o.compute(depth, depth);
            validateattributes(Rt, {'double'}, {'size',[4 4]});
        end

        function test_error
            try
                Odometry_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
