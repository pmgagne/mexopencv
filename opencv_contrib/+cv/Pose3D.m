classdef Pose3D < handle
    %POSE3D  A 3D pose (rotation + translation) used by the PPF 3D detector
    %
    % See also: cv.PPF3DDetector
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = Pose3D(alpha, modelIndex, numVotes)
            %POSE3D  Create a Pose3D object
            %
            %     obj = cv.Pose3D()
            %     obj = cv.Pose3D(alpha)
            %     obj = cv.Pose3D(alpha, modelIndex, numVotes)
            %
            args = {};
            if nargin > 0, args{end+1} = alpha; end
            if nargin > 1, args{end+1} = modelIndex; end
            if nargin > 2, args{end+1} = numVotes; end
            this.id = Pose3D_(0, 'new', args{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Pose3D_(this.id, 'delete');
        end

        function updatePose(this, arg1, arg2)
            %UPDATEPOSE  Update the pose from a 4x4 matrix or (R, t) pair
            %
            %     obj.updatePose(poseMatrix)
            %     obj.updatePose(R, t)
            %
            if nargin < 3
                Pose3D_(this.id, 'updatePose', arg1);
            else
                Pose3D_(this.id, 'updatePose', arg1, arg2);
            end
        end

        function updatePoseQuat(this, q, t)
            %UPDATEPOSEQUAT  Update the pose from a quaternion and a translation
            Pose3D_(this.id, 'updatePoseQuat', q, t);
        end

        function appendPose(this, incPose)
            %APPENDPOSE  Append an incremental pose
            Pose3D_(this.id, 'appendPose', incPose);
        end

        function printPose(this)
            %PRINTPOSE  Print the pose
            Pose3D_(this.id, 'printPose');
        end

        function P = getPose(this), P = Pose3D_(this.id, 'getPose'); end
        function v = getAlpha(this), v = Pose3D_(this.id, 'getAlpha'); end
        function v = getResidual(this), v = Pose3D_(this.id, 'getResidual'); end
        function v = getAngle(this), v = Pose3D_(this.id, 'getAngle'); end
        function v = getModelIndex(this), v = Pose3D_(this.id, 'getModelIndex'); end
        function v = getNumVotes(this), v = Pose3D_(this.id, 'getNumVotes'); end
        function v = getT(this), v = Pose3D_(this.id, 'getT'); end
        function v = getQ(this), v = Pose3D_(this.id, 'getQ'); end
        function setPose(this, P), Pose3D_(this.id, 'setPose', P); end
    end

end