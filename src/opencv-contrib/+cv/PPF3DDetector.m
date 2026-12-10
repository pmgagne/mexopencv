classdef PPF3DDetector < handle
    %PPF3DDETECTOR  Point Pair Feature based 3D object detector
    %
    % Implements the "Model globally, match locally" (Drost et al.) PPF-based
    % 3D object detection algorithm.
    %
    % See also: cv.ICP
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = PPF3DDetector(relativeSamplingStep, relativeDistanceStep, numAngles)
            %PPF3DDETECTOR  Create a PPF 3D detector
            %
            %     detector = cv.PPF3DDetector()
            %     detector = cv.PPF3DDetector(relativeSamplingStep, relativeDistanceStep, numAngles)
            %
            % ## Input
            % * __relativeSamplingStep__ sampling distance relative to the
            %   object diameter.
            % * __relativeDistanceStep__ discretization distance relative to
            %   the object diameter. default 0.05
            % * __numAngles__ number of angles. default 30
            %
            if nargin < 1
                this.id = PPF3DDetector_(0, 'new');
            elseif nargin < 2
                this.id = PPF3DDetector_(0, 'new', relativeSamplingStep);
            elseif nargin < 3
                this.id = PPF3DDetector_(0, 'new', relativeSamplingStep, ...
                    relativeDistanceStep);
            else
                this.id = PPF3DDetector_(0, 'new', relativeSamplingStep, ...
                    relativeDistanceStep, numAngles);
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            PPF3DDetector_(this.id, 'delete');
        end

        function trainModel(this, model)
            %TRAINMODEL  Train the detector with the model point cloud
            %
            %     detector.trainModel(model)
            PPF3DDetector_(this.id, 'trainModel', model);
        end

        function results = match(this, scene, relativeSceneSampleStep, relativeSceneDistance)
            %MATCH  Match the scene against the trained model
            %
            %     results = detector.match(scene)
            %     results = detector.match(scene, relativeSceneSampleStep, relativeSceneDistance)
            %
            % ## Output
            % * __results__ struct array of detected poses, with fields:
            %   `pose` (4x4 matrix), `angle`, `residual`, `alpha`.
            %
            if nargin < 3
                results = PPF3DDetector_(this.id, 'match', scene);
            elseif nargin < 4
                results = PPF3DDetector_(this.id, 'match', scene, ...
                    relativeSceneSampleStep);
            else
                results = PPF3DDetector_(this.id, 'match', scene, ...
                    relativeSceneSampleStep, relativeSceneDistance);
            end
        end
    end

end
