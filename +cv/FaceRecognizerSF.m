classdef FaceRecognizerSF < handle
    %FACERECOGNIZERSF  DNN-based face recognizer (SFace)
    %
    % See also: cv.FaceDetectorYN
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = FaceRecognizerSF(model, config, varargin)
            %FACERECOGNIZERSF  Create a face recognizer
            %
            %     recognizer = cv.FaceRecognizerSF(model, config)
            %
            % ## Input
            % * __model__ path to the ONNX model file.
            % * __config__ path to the config file (pass `[]`).
            % * __varargin__ optional backend_id, target_id.
            %
            if nargin < 2
                error('mexopencv:error', ...
                    'FaceRecognizerSF requires (model, config)');
            end
            if isempty(config), config = ''; end
            this.id = FaceRecognizerSF_(0, 'new', model, config, varargin{:});
        end

        function delete(this)
            if isempty(this.id), return; end
            FaceRecognizerSF_(this.id, 'delete');
        end

        function aligned = alignCrop(this, src_img, face_box)
            %ALIGNCROP  Align and crop the face from the source image
            aligned = FaceRecognizerSF_(this.id, 'alignCrop', src_img, face_box);
        end

        function feat = feature(this, aligned_img)
            %FEATURE  Extract the face feature vector
            feat = FaceRecognizerSF_(this.id, 'feature', aligned_img);
        end

        function d = match(this, f1, f2, dis_type)
            %MATCH  Compute the distance between two face features
            %
            %     d = recognizer.match(f1, f2)
            %     d = recognizer.match(f1, f2, dis_type)
            %
            % ## Input
            % * __dis_type__ distance type, 0 (cosine, default) or 1 (L2).
            %
            if nargin < 4
                d = FaceRecognizerSF_(this.id, 'match', f1, f2);
            else
                d = FaceRecognizerSF_(this.id, 'match', f1, f2, dis_type);
            end
        end
    end

end
