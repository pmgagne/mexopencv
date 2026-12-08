classdef TestOmnidir
    %TestOmnidir

    methods (Static)
        function K = K()
            K = [500 0 320; 0 500 240; 0 0 1];
        end
        function obj = obj()
            obj = [0 0 1; 0.1 0 1; 0 0.1 1; -0.1 -0.1 1];
        end
    end

    methods (Static)
        function test_project_undistort
            K = TestOmnidir.K();
            D = zeros(1, 4);
            xi = 1.0;
            obj = TestOmnidir.obj();
            [ip, jac] = cv.omnidirProjectPoints(obj, zeros(3,1), [0;0;0], K, xi, D);
            validateattributes(ip, {'double'}, {'size',[4 1 2]});
            validateattributes(jac, {'double'}, {'nonempty'});
            up = cv.omnidirUndistortPoints(ip, K, D, xi, eye(3));
            validateattributes(up, {'double'}, {'size',[4 1 2]});
        end

        function test_stereo_rectify
            [R1, R2] = cv.omnidirStereoRectify(eye(3), [0.1;0;0]);
            validateattributes(R1, {'double'}, {'size',[3 3]});
            validateattributes(R2, {'double'}, {'size',[3 3]});
        end

        function test_maps
            K = TestOmnidir.K();
            D = zeros(1, 4);
            [map1, map2] = cv.omnidirInitUndistortRectifyMap(K, D, 1.0, ...
                eye(3), K, [64 48], 5, 1);
            validateattributes(map1, {'numeric'}, {'size',[48 64]});
            validateattributes(map2, {'numeric'}, {'size',[48 64]});
        end

        function test_undistort_image
            K = TestOmnidir.K();
            D = zeros(1, 4);
            img = uint8(rand(48, 64, 3)*255);
            out = cv.omnidirUndistortImage(img, K, D, 1.0, 1);
            validateattributes(out, {'uint8'}, {'size',[48 64 3]});
        end

        function test_error
            try
                cv.omnidirStereoRectify();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end