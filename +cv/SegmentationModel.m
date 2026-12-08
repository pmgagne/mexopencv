classdef SegmentationModel < cv.Model
    %SEGMENTATIONMODEL  High-level API for segmentation models
    %
    % SegmentationModel allows to set params for preprocessing input image.
    % SegmentationModel creates a net from a file with trained weights and
    % config, sets preprocessing input and returns the segmentation mask.
    %
    % See also: cv.Model, cv.ClassificationModel, cv.DetectionModel,
    %  cv.KeypointsModel
    %

    methods
        function this = SegmentationModel(varargin)
            %SEGMENTATIONMODEL  Create segmentation model
            %
            %     model = cv.SegmentationModel(model)
            %     model = cv.SegmentationModel(model, config)
            %
            % ## Input
            % * __model__ binary file contains trained weights.
            % * __config__ (optional) text file contains network
            %   configuration.
            %
            this@cv.Model('__super__');
            this.id = Model_(0, 'new', 'SegmentationModel', varargin{:});
        end

        function mask = segment(this, frame)
            %SEGMENT  Given the input frame, return the segmentation mask
            %
            %     mask = model.segment(frame)
            %
            % ## Input
            % * __frame__ input image.
            %
            % ## Output
            % * __mask__ segmentation mask.
            %
            mask = Model_(this.id, 'segment', frame);
        end
    end

end
