classdef ClassificationModel < cv.Model
    %CLASSIFICATIONMODEL  High-level API for classification models
    %
    % ClassificationModel allows to set params for preprocessing input image.
    % ClassificationModel creates a net from a file with trained weights and
    % config, sets preprocessing input, runs forward pass and returns the
    % top-1 prediction.
    %
    % See also: cv.Model, cv.DetectionModel, cv.SegmentationModel,
    %  cv.KeypointsModel
    %

    methods
        function this = ClassificationModel(varargin)
            %CLASSIFICATIONMODEL  Create classification model
            %
            %     model = cv.ClassificationModel(model)
            %     model = cv.ClassificationModel(model, config)
            %
            % ## Input
            % * __model__ binary file contains trained weights.
            % * __config__ (optional) text file contains network
            %   configuration.
            %
            this@cv.Model('__super__');
            this.id = Model_(0, 'new', 'ClassificationModel', varargin{:});
        end

        function [classId, conf] = classify(this, frame)
            %CLASSIFY  Given the input frame, return top-1 prediction
            %
            %     [classId, conf] = model.classify(frame)
            %
            % ## Input
            % * __frame__ input image.
            %
            % ## Output
            % * __classId__ predicted class id.
            % * __conf__ predicted class confidence.
            %
            if nargout > 1
                [classId, conf] = Model_(this.id, 'classify', frame);
            else
                classId = Model_(this.id, 'classify', frame);
            end
        end

        function setEnableSoftmaxPostProcessing(this, enable)
            %SETENABLESOFTMAXPOSTPROCESSING  Enable or disable softmax post processing
            %
            %     model.setEnableSoftmaxPostProcessing(enable)
            %
            Model_(this.id, 'setEnableSoftmaxPostProcessing', enable);
        end

        function b = getEnableSoftmaxPostProcessing(this)
            %GETENABLESOFTMAXPOSTPROCESSING  Get softmax post processing option
            b = Model_(this.id, 'getEnableSoftmaxPostProcessing');
        end
    end

end
