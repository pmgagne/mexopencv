classdef KeypointsModel < cv.Model
    %KEYPOINTSMODEL  High-level API for keypoints models
    %
    % KeypointsModel allows to set params for preprocessing input image.
    % KeypointsModel creates a net from a file with trained weights and
    % config, sets preprocessing input, runs forward pass and returns the
    % x and y coordinates of each detected keypoint.
    %
    % See also: cv.Model, cv.ClassificationModel, cv.DetectionModel,
    %  cv.SegmentationModel
    %

    methods
        function this = KeypointsModel(varargin)
            %KEYPOINTSMODEL  Create keypoints model
            %
            %     model = cv.KeypointsModel(model)
            %     model = cv.KeypointsModel(model, config)
            %
            % ## Input
            % * __model__ binary file contains trained weights.
            % * __config__ (optional) text file contains network
            %   configuration.
            %
            this@cv.Model('__super__');
            this.id = Model_(0, 'new', 'KeypointsModel', varargin{:});
        end

        function points = estimate(this, frame, thresh)
            %ESTIMATE  Given the input frame, return the keypoints
            %
            %     points = model.estimate(frame)
            %     points = model.estimate(frame, thresh)
            %
            % ## Input
            % * __frame__ input image.
            % * __thresh__ threshold. default 0.5
            %
            % ## Output
            % * __points__ Nx2 matrix of keypoint `[x,y]` coordinates.
            %
            if nargin < 3, thresh = 0.5; end
            points = Model_(this.id, 'estimate', frame, thresh);
        end
    end

end
