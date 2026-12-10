classdef TestArityL07
    %TestArityL07  Arity and secondary-handle checks for L07 wrappers

    methods (Static)
        function test_shape_transformer
            tps = cv.ShapeTransformer('AffineTransformer');
            TestArityL07.assert_error(@() ...
                ShapeTransformer_(tps.id, 'applyTransformation'));
            TestArityL07.assert_error(@() ...
                ShapeTransformer_(tps.id, 'applyTransformation', [0 0], [1 1]));
            TestArityL07.assert_error(@() ...
                ShapeTransformer_(tps.id, 'applyTransformation', 'bad'));
            TestArityL07.assert_error(@() ...
                TestArityL07.three_outputs(tps.id));
        end

        function test_hdf5
            fn = [tempname() '.h5'];
            c = onCleanup(@() TestArityL07.delete_if_exists(fn));
            h5 = cv.HDF5(fn);
            TestArityL07.assert_error(@() ...
                HDF5_(h5.id, 'dscreate', 3, 4, 'double'));
            TestArityL07.assert_error(@() ...
                HDF5_(h5.id, 'dscreate', 3, 4, 'double', '/d', 'extra'));
            h5.dscreate(3, 4, 'double', '/d');  % valid six-argument form
            assert(isequal(h5.dsgetsize('/d'), [3 4]));
            h5.close();
        end

        function test_odometry
            s = cv.OdometrySettings();
            TestArityL07.assert_error(@() ...
                Odometry_(s.id, 'getMinDepth', 1));
            TestArityL07.assert_error(@() ...
                Odometry_(s.id, 'setMinDepth'));
            TestArityL07.assert_error(@() ...
                TestArityL07.odometry_getter_no_output(s.id));
            s.setMinDepth(0.5);
            assert(abs(s.getMinDepth() - 0.5) < 1e-6);

            s.setCameraMatrix(eye(3, 3, 'single'));
            o = cv.Odometry(0, s);
            TestArityL07.assert_error(@() ...
                Odometry_(o.id, 'prepareFrame', 123456));
            TestArityL07.assert_error(@() ...
                Odometry_(o.id, 'prepareFrames', 123456, 654321));
            TestArityL07.assert_error(@() ...
                Odometry_(o.id, 'computeFrames', 123456, 654321));
        end

        function test_volume
            s = cv.VolumeSettings(0);
            TestArityL07.assert_error(@() ...
                Volume_(s.id, 'getVoxelSize', 1));
            TestArityL07.assert_error(@() ...
                Volume_(s.id, 'setVoxelSize'));
            TestArityL07.assert_error(@() ...
                TestArityL07.volume_getter_no_output(s.id));
            s.setVoxelSize(0.05);
            assert(abs(s.getVoxelSize() - 0.05) < 1e-6);

            v = cv.Volume(0, s);
            TestArityL07.assert_error(@() ...
                Volume_(v.id, 'raycastEx', eye(4), 10, 10));
            TestArityL07.assert_error(@() ...
                Volume_(v.id, 'raycastEx', eye(4), 10, 10, eye(3), 1));
            [points, normals] = v.raycastEx(eye(4), 10, 10, eye(3));
            validateattributes(points, {'numeric'}, {'size',[10 10 4]});
            validateattributes(normals, {'numeric'}, {'size',[10 10 4]});
        end

        function test_blender
            b = cv.Blender('FeatherBlender');
            mask = uint8(ones(10, 10));
            TestArityL07.assert_error(@() ...
                Blender_(b.id, 'createWeightMaps', {mask}));
            TestArityL07.assert_error(@() ...
                Blender_(b.id, 'createWeightMaps', {mask, mask}, {[0 0]}));
            [weight_maps, dst_roi] = Blender_(b.id, ...
                'createWeightMaps', {mask}, {[0 0]});
            assert(iscell(weight_maps) && numel(weight_maps) == 1);
            assert(isequal(dst_roi, [0 0 10 10]));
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

        function [a, b, c] = three_outputs(id)
            [a, b, c] = ShapeTransformer_(id, 'applyTransformation', [1 2]);
        end

        function odometry_getter_no_output(id)
            Odometry_(id, 'getMinDepth');
        end

        function volume_getter_no_output(id)
            Volume_(id, 'getVoxelSize');
        end

        function delete_if_exists(fn)
            if exist(fn, 'file') == 2
                delete(fn);
            end
        end
    end
end