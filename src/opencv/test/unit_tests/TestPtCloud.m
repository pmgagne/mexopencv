classdef TestPtCloud
    %TestPtCloud

    methods (Static)
        function P = cloud()
            % a small deterministic point cloud (Nx3); avoids perturbing the
            % global RNG state that other tests rely on
            N = 60;
            t = (1:N)';
            P = single([sin(t) cos(t) t/N; sin(t)+0.5 cos(t)-0.5 t/N-0.5]);
        end
    end

    methods (Static)
        function test_boundingBox3D
            P = TestPtCloud.cloud();
            [mn, mx] = cv.boundingBox3D(P);
            validateattributes(mn, {'single'}, {'numel',3});
            validateattributes(mx, {'single'}, {'numel',3});
            assert(all(mx(:) >= mn(:)));
        end

        function test_orientedBoundingBox3D
            P = TestPtCloud.cloud();
            [center, axes, halfExtents] = cv.orientedBoundingBox3D(P);
            validateattributes(center, {'single'}, {'numel',3});
            validateattributes(axes, {'single'}, {'size',[3 3]});
            validateattributes(halfExtents, {'single'}, {'numel',3});
        end

        function test_approxEnclosingSphere3D
            P = TestPtCloud.cloud();
            [r, center] = cv.approxEnclosingSphere3D(P);
            validateattributes(r, {'double'}, {'scalar', 'nonnegative'});
            validateattributes(center, {'single'}, {'numel',3});
        end

        function test_estimateMedianSpacing
            P = single([0 0 0; 1 0 0; 0 1 0; 0 0 1]);
            d = cv.estimateMedianSpacing(P);
            validateattributes(d, {'double'}, {'scalar', 'positive'});
        end

        function test_outliers
            P = TestPtCloud.cloud();
            Q = [P; single([100 100 100; -100 -100 -100])];  % add outliers
            [R, kept] = cv.removeStatisticalOutliers(Q, 'MeanK',10, ...
                'StddevMulThresh',1.0);
            assert(size(R,1) < size(Q,1));
            validateattributes(kept, {'numeric'}, {'vector'});
            R2 = cv.removeRadiusOutliers(Q, 5.0);
            assert(size(R2,1) <= size(Q,1));
        end

        function test_pointcloud_io
            P = TestPtCloud.cloud();
            f = [tempname() '.obj'];
            c = onCleanup(@() delete(f));
            cv.savePointCloud(f, P);
            assert(exist(f, 'file') == 2);
            V = cv.loadPointCloud(f);
            assert(size(V,1) == size(P,1));
        end

        function test_mesh_io
            v = single([0 0 0; 1 0 0; 0 1 0]);
            idx = {int32([0 1 2])};
            f = [tempname() '.obj'];
            c = onCleanup(@() delete(f));
            cv.saveMesh(f, v, idx);
            assert(exist(f, 'file') == 2);
            [V, I] = cv.loadMesh(f);
            assert(numel(V) == 9);  % 3 vertices x 3 coordinates
            assert(~isempty(I));
        end

        function test_depth_and_normals
            % 3x3 depth image in mm
            depth = uint16([0 1000 2000; 1000 2000 3000; 2000 3000 4000]);
            r = cv.rescaleDepth(depth, 'single');
            validateattributes(r, {'single'}, {'size',[3 3]});
            assert(isnan(r(1)));
            % depth to 3d
            K = [1000 0 1; 0 1000 1; 0 0 1];
            d = single(ones(3,3));
            P = cv.depthTo3d(d, K);
            validateattributes(P, {'single'}, {});
        end

        function test_gaussian_splats
            names = cv.getGaussianSplatPlyPropNames();
            assert(iscellstr(names) && ~isempty(names));
        end

        function test_error_argnum
            try
                cv.boundingBox3D();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
