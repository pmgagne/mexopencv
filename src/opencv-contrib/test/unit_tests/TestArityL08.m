classdef TestArityL08
    %TestArityL08  Constructor shape/arity checks for contrib L08 wrappers

    methods (Static)
        function test_reg_constructors
            % MapAffine: exactly default (3 args) or full (5 args)
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapAffine', eye(2)));
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapAffine', eye(2), [1;2], 1));
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapAffine', eye(3), [1;2]));
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapAffine', eye(2), [1;2;3]));
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapAffine', [], []));
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapAffine', ...
                cat(3, eye(2), eye(2)), [1;2]));
            id = Reg_(0, 'new', 'MapAffine');
            assert(id > 0);
            Reg_(id, 'delete');
            id = Reg_(0, 'new', 'MapAffine', eye(2), [1;2]);
            assert(id > 0);
            Reg_(id, 'delete');

            % MapProjec 3x3, MapShift 2-vector
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapProjec', eye(2)));
            TestArityL08.assert_error(@() ...
                Reg_(0, 'new', 'MapShift', [1;2;3]));
            id = Reg_(0, 'new', 'MapProjec', eye(3));
            assert(id > 0);
            Reg_(id, 'delete');
            id = Reg_(0, 'new', 'MapShift', [1;2]);
            assert(id > 0);
            Reg_(id, 'delete');
        end

        function test_modality_constructors
            % ColorGradient: default 3 args or full 6 args
            TestArityL08.assert_error(@() ...
                Modality_(0, 'new', 'ColorGradient', 10, 30));
            TestArityL08.assert_error(@() ...
                Modality_(0, 'new', 'ColorGradient', 10, 30, 30, 1));
            TestArityL08.assert_error(@() ...
                Modality_(0, 'new', 'ColorGradient', 10, -1, 30));
            id = Modality_(0, 'new', 'ColorGradient');
            assert(id > 0);
            Modality_(id, 'delete');
            id = Modality_(0, 'new', 'ColorGradient', 10, 30, 30);
            assert(id > 0);
            Modality_(id, 'delete');

            % DepthNormal: default 3 args or full 7 args
            TestArityL08.assert_error(@() ...
                Modality_(0, 'new', 'DepthNormal', 5, 3, 15));
            TestArityL08.assert_error(@() ...
                Modality_(0, 'new', 'DepthNormal', 5, 3, 15, 10, 1));
            TestArityL08.assert_error(@() ...
                Modality_(0, 'new', 'DepthNormal', 5, 3, -1, 10));
            id = Modality_(0, 'new', 'DepthNormal');
            assert(id > 0);
            Modality_(id, 'delete');
            id = Modality_(0, 'new', 'DepthNormal', 5, 3, 15, 10);
            assert(id > 0);
            Modality_(id, 'delete');
        end

        function test_pose3d_shapes
            p = cv.Pose3D();
            % 4x4 pose contracts
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'setPose', eye(3)));
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'setPose', []));
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'setPose', cat(3, eye(4), eye(4))));
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'updatePose', [1 2 3]));
            % 3x3 rotation + 3-vector translation contracts
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'updatePose', eye(3), [1;2]));
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'updatePose', ones(3,4), [1;2;3]));
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'updatePose', eye(3), [1 2; 3 4]));
            % quaternion needs exactly 4 elements
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'updatePoseQuat', [0 0 1], [0;0;0]));
            TestArityL08.assert_error(@() ...
                Pose3D_(p.id, 'updatePoseQuat', [0 0 0 1 0], [0;0;0]));
            % negative model index / vote count
            TestArityL08.assert_error(@() ...
                Pose3D_(0, 'new', 0.1, -1));
            TestArityL08.assert_error(@() ...
                Pose3D_(0, 'new', 0.1, 0, -1));

            % valid variants
            p.setPose(eye(4));
            p.updatePose(eye(3), [1;2;3]);
            p.updatePoseQuat([0 0 0 1], [0;0;0]);
            validateattributes(p.getPose(), {'double'}, {'size',[4 4]});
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