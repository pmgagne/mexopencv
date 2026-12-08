classdef TestRgbdNormals
    %TestRgbdNormals

    methods (Static)
        function test_1
            rn = cv.RgbdNormals(20, 20, 5, eye(3, 3, 'single'));
            assert(isa(rn, 'cv.RgbdNormals'));
            assert(rn.getRows() == 20);
            assert(rn.getCols() == 20);
            assert(rn.getWindowSize() == 5);
            assert(rn.getDepth() == 5);
            rn.setWindowSize(7);
            assert(rn.getWindowSize() == 7);
            rn.setRows(10);
            assert(rn.getRows() == 10);
            rn.setCols(12);
            assert(rn.getCols() == 12);
            rn.setK(eye(3, 3, 'single'));
            validateattributes(rn.getK(), {'single'}, {'size',[3 3]});
            validateattributes(rn.getMethod(), {'numeric'}, {'scalar'});
        end

        function test_apply
            rn = cv.RgbdNormals(16, 16, 5, eye(3, 3, 'single'));
            % a fronto-parallel plane at z=1
            [X,Y] = meshgrid(1:16, 1:16);
            % apply expects a 4-channel point cloud (as produced by depthTo3d)
            pts = zeros(16, 16, 4, 'single');
            pts(:,:,1) = X; pts(:,:,2) = Y; pts(:,:,3) = 1;
            normals = rn.apply(pts);
            validateattributes(normals, {'single'}, {});
        end

        function test_error
            try
                RgbdNormals_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
