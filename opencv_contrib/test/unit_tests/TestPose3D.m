classdef TestPose3D
    %TestPose3D

    methods (Static)
        function test_1
            p = cv.Pose3D(0.5);
            assert(isa(p, 'cv.Pose3D'));
            assert(abs(p.getAlpha() - 0.5) < 1e-9);
            P = reshape(1:16, 4, 4)';
            p.setPose(P);
            assert(isequal(p.getPose(), P));
            validateattributes(p.getPose(), {'double'}, {'size',[4 4]});
        end

        function test_update
            p = cv.Pose3D();
            p.updatePose([1 0 0; 0 1 0; 0 0 1], [1;2;3]);
            G = p.getPose();
            assert(all(abs(G(1:3,4) - [1;2;3]) < 1e-9));
            p.updatePose(eye(4));
            validateattributes(p.getPose(), {'double'}, {'size',[4 4]});
            p.appendPose(eye(4));
            p.updatePoseQuat([0 0 0 1], [0;0;0]);
        end

        function test_props
            p = cv.Pose3D(0.1, 2, 3);
            assert(p.getModelIndex() == 2);
            assert(p.getNumVotes() == 3);
            validateattributes(p.getT(), {'double'}, {'numel',3});
            validateattributes(p.getQ(), {'double'}, {'numel',4});
        end

        function test_error
            try
                Pose3D_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end