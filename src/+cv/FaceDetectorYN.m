classdef FaceDetectorYN < handle
    %FACEDETECTORYN  DNN-based face detector (YuNet)
    %
    % See also: cv.FaceRecognizerSF
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = FaceDetectorYN(model, config, input_size, varargin)
            %FACEDETECTORYN  Create a face detector
            %
            %     detector = cv.FaceDetectorYN(model, config, input_size)
            %
            % ## Input
            % * __model__ path to the ONNX model file.
            % * __config__ path to the config file (pass `[]` for YuNet).
            % * __input_size__ input image size `[w,h]`.
            % * __varargin__ optional score_threshold, nms_threshold, top_k,
            %   backend_id, target_id.
            %
            if nargin < 3
                error('mexopencv:error', ...
                    'FaceDetectorYN requires (model, config, input_size)');
            end
            if isempty(config), config = ''; end
            this.id = FaceDetectorYN_(0, 'new', model, config, input_size, varargin{:});
        end

        function delete(this)
            if isempty(this.id), return; end
            FaceDetectorYN_(this.id, 'delete');
        end

        function [faces, n] = detect(this, image)
            %DETECT  Detect faces in the input image
            %
            %     [faces, n] = detector.detect(image)
            %
            % ## Output
            % * __faces__ Nx15 matrix; each row is
            %   `[x,y,w,h, x_re,y_re, x_le,y_le, x_nt,y_nt, x_rc,y_rc, x_lc,y_lc, score]`.
            % * __n__ number of detected faces.
            %
            if nargout > 1
                [faces, n] = FaceDetectorYN_(this.id, 'detect', image);
            else
                faces = FaceDetectorYN_(this.id, 'detect', image);
            end
        end

        function setInputSize(this, v), FaceDetectorYN_(this.id, 'setInputSize', v); end
        function v = getInputSize(this), v = FaceDetectorYN_(this.id, 'getInputSize'); end
        function setScoreThreshold(this, v), FaceDetectorYN_(this.id, 'setScoreThreshold', v); end
        function v = getScoreThreshold(this), v = FaceDetectorYN_(this.id, 'getScoreThreshold'); end
        function setNMSThreshold(this, v), FaceDetectorYN_(this.id, 'setNMSThreshold', v); end
        function v = getNMSThreshold(this), v = FaceDetectorYN_(this.id, 'getNMSThreshold'); end
        function setTopK(this, v), FaceDetectorYN_(this.id, 'setTopK', v); end
        function v = getTopK(this), v = FaceDetectorYN_(this.id, 'getTopK'); end
    end

end
