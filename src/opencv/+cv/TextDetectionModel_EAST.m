classdef TextDetectionModel_EAST < cv.Model
    %TEXTDETECTIONMODEL_EAST  High-level API for text detection (EAST)
    %
    % This class represents a high-level API for text detection DL networks
    % compatible with the EAST model.
    %
    % See also: cv.Model, cv.TextDetectionModel_DB, cv.TextRecognitionModel
    %

    methods
        function this = TextDetectionModel_EAST(varargin)
            %TEXTDETECTIONMODEL_EAST  Create EAST text detection model
            %
            %     model = cv.TextDetectionModel_EAST(model)
            %     model = cv.TextDetectionModel_EAST(model, config)
            %
            this@cv.Model('__super__');
            this.id = Model_(0, 'new', 'TextDetectionModel_EAST', varargin{:});
        end

        function [detections, confidences] = detect(this, frame)
            %DETECT  Perform text detection, return quadrangles
            %
            %     detections = model.detect(frame)
            %     [detections, confidences] = model.detect(frame)
            %
            % ## Output
            % * __detections__ cell array of 4x2 matrices, each a quadrangle
            %   (bottom-left, top-left, top-right, bottom-right).
            % * __confidences__ vector of detection confidences.
            %
            if nargout > 1
                [detections, confidences] = Model_(this.id, 'detect', frame);
            else
                detections = Model_(this.id, 'detect', frame);
            end
        end

        function [detections, confidences] = detectTextRectangles(this, frame)
            %DETECTTEXTRECTANGLES  Perform text detection, return rotated rectangles
            %
            %     detections = model.detectTextRectangles(frame)
            %     [detections, confidences] = model.detectTextRectangles(frame)
            %
            % ## Output
            % * __detections__ struct array of rotated rectangles with fields
            %   `center`, `size`, `angle`.
            % * __confidences__ vector of detection confidences.
            %
            if nargout > 1
                [detections, confidences] = ...
                    Model_(this.id, 'detectTextRectangles', frame);
            else
                detections = Model_(this.id, 'detectTextRectangles', frame);
            end
        end

        function setConfidenceThreshold(this, confThreshold)
            %SETCONFIDENCETHRESHOLD  Set the detection confidence threshold
            Model_(this.id, 'setConfidenceThreshold', confThreshold);
        end

        function t = getConfidenceThreshold(this)
            %GETCONFIDENCETHRESHOLD  Get the detection confidence threshold
            t = Model_(this.id, 'getConfidenceThreshold');
        end

        function setNMSThreshold(this, nmsThreshold)
            %SETNMSTHRESHOLD  Set the detection NMS threshold
            Model_(this.id, 'setNMSThreshold', nmsThreshold);
        end

        function t = getNMSThreshold(this)
            %GETNMSTHRESHOLD  Get the detection NMS threshold
            t = Model_(this.id, 'getNMSThreshold');
        end
    end

end
