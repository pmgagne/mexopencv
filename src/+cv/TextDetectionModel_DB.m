classdef TextDetectionModel_DB < cv.Model
    %TEXTDETECTIONMODEL_DB  High-level API for text detection (DB)
    %
    % This class represents a high-level API for text detection DL networks
    % compatible with the DB model (Liao et al., "Real-time Scene Text
    % Detection with Differentiable Binarization").
    %
    % See also: cv.Model, cv.TextDetectionModel_EAST,
    %  cv.TextRecognitionModel
    %

    methods
        function this = TextDetectionModel_DB(varargin)
            %TEXTDETECTIONMODEL_DB  Create DB text detection model
            %
            %     model = cv.TextDetectionModel_DB(model)
            %     model = cv.TextDetectionModel_DB(model, config)
            %
            this@cv.Model('__super__');
            this.id = Model_(0, 'new', 'TextDetectionModel_DB', varargin{:});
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

        function setBinaryThreshold(this, binaryThreshold)
            %SETBINARYTHRESHOLD  Set the binary map threshold
            Model_(this.id, 'setBinaryThreshold', binaryThreshold);
        end

        function t = getBinaryThreshold(this)
            %GETBINARYTHRESHOLD  Get the binary map threshold
            t = Model_(this.id, 'getBinaryThreshold');
        end

        function setPolygonThreshold(this, polygonThreshold)
            %SETPOLYGONTHRESHOLD  Set the text polygons threshold
            Model_(this.id, 'setPolygonThreshold', polygonThreshold);
        end

        function t = getPolygonThreshold(this)
            %GETPOLYGONTHRESHOLD  Get the text polygons threshold
            t = Model_(this.id, 'getPolygonThreshold');
        end

        function setUnclipRatio(this, unclipRatio)
            %SETUNCLIPRATIO  Set the unclip ratio of detected text regions
            Model_(this.id, 'setUnclipRatio', unclipRatio);
        end

        function r = getUnclipRatio(this)
            %GETUNCLIPRATIO  Get the unclip ratio of detected text regions
            r = Model_(this.id, 'getUnclipRatio');
        end

        function setMaxCandidates(this, maxCandidates)
            %SETMAXCANDIDATES  Set the max number of output results
            Model_(this.id, 'setMaxCandidates', maxCandidates);
        end

        function n = getMaxCandidates(this)
            %GETMAXCANDIDATES  Get the max number of output results
            n = Model_(this.id, 'getMaxCandidates');
        end
    end

end
