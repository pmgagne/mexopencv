classdef DetectionModel < cv.Model
    %DETECTIONMODEL  High-level API for object detection models
    %
    % DetectionModel allows to set params for preprocessing input image.
    % DetectionModel creates a net from a file with trained weights and
    % config, sets preprocessing input, runs forward pass and returns
    % bounding boxes of detected objects.
    %
    % See also: cv.Model, cv.ClassificationModel, cv.SegmentationModel,
    %  cv.KeypointsModel
    %

    methods
        function this = DetectionModel(varargin)
            %DETECTIONMODEL  Create detection model
            %
            %     model = cv.DetectionModel(model)
            %     model = cv.DetectionModel(model, config)
            %
            % ## Input
            % * __model__ binary file contains trained weights.
            % * __config__ (optional) text file contains network
            %   configuration.
            %
            this@cv.Model('__super__');
            this.id = Model_(0, 'new', 'DetectionModel', varargin{:});
        end

        function [classIds, confidences, boxes] = detect(this, frame, confThreshold, nmsThreshold)
            %DETECT  Given the input frame, detect objects
            %
            %     [classIds, confidences, boxes] = model.detect(frame)
            %     [...] = model.detect(frame, confThreshold, nmsThreshold)
            %
            % ## Input
            % * __frame__ input image.
            % * __confThreshold__ confidence threshold. default 0.5
            % * __nmsThreshold__ non-maximum suppression threshold. default 0.0
            %
            % ## Output
            % * __classIds__ vector of predicted class ids.
            % * __confidences__ vector of predicted class confidences.
            % * __boxes__ Nx4 matrix of bounding boxes `[x,y,w,h]`.
            %
            if nargin < 3, confThreshold = 0.5; end
            if nargin < 4, nmsThreshold = 0.0; end
            [classIds, confidences, boxes] = ...
                Model_(this.id, 'detect', frame, confThreshold, nmsThreshold);
        end

        function setNmsAcrossClasses(this, value)
            %SETNMSACROSSCLASSES  Enable or disable cross-class NMS
            %
            %     model.setNmsAcrossClasses(value)
            %
            Model_(this.id, 'setNmsAcrossClasses', value);
        end

        function b = getNmsAcrossClasses(this)
            %GETNMSACROSSCLASSES  Get cross-class NMS option
            b = Model_(this.id, 'getNmsAcrossClasses');
        end
    end

end
