classdef TextRecognitionModel < cv.Model
    %TEXTRECOGNITIONMODEL  High-level API for text recognition models
    %
    % TextRecognitionModel creates a net from a file with trained weights and
    % config, sets the decoding method and vocabulary, and recognizes text in
    % an input image (or in a set of text regions).
    %
    % See also: cv.Model, cv.TextDetectionModel_EAST,
    %  cv.TextDetectionModel_DB
    %

    methods
        function this = TextRecognitionModel(varargin)
            %TEXTRECOGNITIONMODEL  Create text recognition model
            %
            %     model = cv.TextRecognitionModel(model)
            %     model = cv.TextRecognitionModel(model, config)
            %
            this@cv.Model('__super__');
            this.id = Model_(0, 'new', 'TextRecognitionModel', varargin{:});
        end

        function setDecodeType(this, decodeType)
            %SETDECODETYPE  Set the decoding method
            %
            %     model.setDecodeType(decodeType)
            %
            % ## Input
            % * __decodeType__ decoding method, one of:
            %   * `'CTC-greedy'` greedy decoding for CTC-based methods.
            %   * `'CTC-prefix-beam-search'` prefix beam search decoding.
            %
            Model_(this.id, 'setDecodeType', decodeType);
        end

        function decodeType = getDecodeType(this)
            %GETDECODETYPE  Get the decoding method
            decodeType = Model_(this.id, 'getDecodeType');
        end

        function setDecodeOptsCTCPrefixBeamSearch(this, beamSize, vocPruneSize)
            %SETDECODEOPTSCTCPREFIXBEAMSEARCH  Set options for CTC prefix beam search
            %
            %     model.setDecodeOptsCTCPrefixBeamSearch(beamSize)
            %     model.setDecodeOptsCTCPrefixBeamSearch(beamSize, vocPruneSize)
            %
            if nargin < 3, vocPruneSize = 0; end
            Model_(this.id, 'setDecodeOptsCTCPrefixBeamSearch', ...
                beamSize, vocPruneSize);
        end

        function setVocabulary(this, vocabulary)
            %SETVOCABULARY  Set the vocabulary for recognition
            %
            %     model.setVocabulary(vocabulary)
            %
            Model_(this.id, 'setVocabulary', vocabulary);
        end

        function vocabulary = getVocabulary(this)
            %GETVOCABULARY  Get the vocabulary for recognition
            vocabulary = Model_(this.id, 'getVocabulary');
        end

        function varargout = recognize(this, frame, varargin)
            %RECOGNIZE  Given the input frame, return recognition result
            %
            %     result = model.recognize(frame)
            %     results = model.recognize(frame, roiRects)
            %
            % ## Input
            % * __frame__ input image.
            % * __roiRects__ list of text detection regions of interest.
            %   Either an Nx4 matrix or a cell array of `[x,y,w,h]` rectangles.
            %
            % ## Output
            % * __result__ a single recognition string (when `roiRects` is
            %   not given).
            % * __results__ a cell array of recognition strings, one per ROI.
            %
            if nargin < 3
                varargout{1} = Model_(this.id, 'recognize', frame);
            else
                varargout{1} = Model_(this.id, 'recognize', frame, varargin{1});
            end
        end
    end

end
