classdef Tokenizer < handle
    %TOKENIZER  High-level tokenizer wrapper for DNN usage
    %
    % Provides a simple API to encode and decode tokens for LLMs. Models are
    % loaded via cv.Tokenizer(model_config).
    %
    % See also: cv.Net
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = Tokenizer(varargin)
            %TOKENIZER  Create a tokenizer
            %
            %     tok = cv.Tokenizer()
            %     tok = cv.Tokenizer(model_config)
            %
            % ## Input
            % * __model_config__ (optional) model directory, or path to its
            %   `config.json`. The directory must contain `config.json` and
            %   `tokenizer.json`.
            %
            this.id = Tokenizer_(0, 'new', varargin{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Tokenizer_(this.id, 'delete');
        end

        function ids = encode(this, text)
            %ENCODE  Encode UTF-8 text to token ids
            %
            %     ids = tok.encode(text)
            %     ids = tok.encode(textChunks)
            %
            % ## Input
            % * __text__ UTF-8 input string, or a cell array of strings to
            %   encode several text chunks as one sequence.
            %
            % ## Output
            % * __ids__ vector of token ids.
            %
            ids = Tokenizer_(this.id, 'encode', text);
        end

        function text = decode(this, tokens)
            %DECODE  Decode token ids back to text
            %
            %     text = tok.decode(tokens)
            %
            % ## Input
            % * __tokens__ vector of token ids.
            %
            % ## Output
            % * __text__ decoded UTF-8 string.
            %
            text = Tokenizer_(this.id, 'decode', tokens);
        end
    end

end
