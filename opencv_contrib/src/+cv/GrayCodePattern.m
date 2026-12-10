classdef GrayCodePattern < handle
    %GRAYCODEPATTERN  Class implementing the Gray-code pattern, based on
    % "Decoding Structured Light Patterns with a Single Image" (Gupta and Nayar)
    %
    % See also: cv.SinusoidalPattern
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = GrayCodePattern(width, height)
            %GRAYCODEPATTERN  Create a GrayCodePattern
            %
            %     obj = cv.GrayCodePattern(width, height)
            %
            % ## Input
            % * __width__ projector width.
            % * __height__ projector height.
            %
            this.id = GrayCodePattern_(0, 'new', width, height);
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            GrayCodePattern_(this.id, 'delete');
        end

        function [patternImages, ok] = generate(this)
            %GENERATE  Generate the structured light patterns
            %
            %     patternImages = obj.generate()
            %     [patternImages, ok] = obj.generate()
            %
            % ## Output
            % * __patternImages__ cell array of generated pattern images.
            % * __ok__ true if successful.
            %
            if nargout > 1
                [patternImages, ok] = GrayCodePattern_(this.id, 'generate');
            else
                patternImages = GrayCodePattern_(this.id, 'generate');
            end
        end

        function n = getNumberOfPatternImages(this)
            %GETNUMBEROFPATTERNIMAGES  Return the number of pattern images needed
            n = GrayCodePattern_(this.id, 'getNumberOfPatternImages');
        end

        function setWhiteThreshold(this, value)
            %SETWHITETHRESHOLD  Set the white threshold used for decoding
            GrayCodePattern_(this.id, 'setWhiteThreshold', value);
        end

        function setBlackThreshold(this, value)
            %SETBLACKTHRESHOLD  Set the black threshold used for decoding
            GrayCodePattern_(this.id, 'setBlackThreshold', value);
        end

        function [blackImage, whiteImage] = getImagesForShadowMasks(this)
            %GETIMAGESFORSHADOWMASKS  Generate the all-black and all-white images
            [blackImage, whiteImage] = GrayCodePattern_(this.id, ...
                'getImagesForShadowMasks');
        end

        function [ok, projPix] = getProjPixel(this, patternImages, x, y)
            %GETPROJPIXEL  Return the corresponding projector pixel for a camera pixel
            %
            %     ok = obj.getProjPixel(patternImages, x, y)
            %     [ok, projPix] = obj.getProjPixel(patternImages, x, y)
            %
            if nargout > 1
                [ok, projPix] = GrayCodePattern_(this.id, 'getProjPixel', ...
                    patternImages, x, y);
            else
                ok = GrayCodePattern_(this.id, 'getProjPixel', ...
                    patternImages, x, y);
            end
        end
    end

end
