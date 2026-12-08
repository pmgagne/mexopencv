classdef FreeType2 < handle
    %FREETYPE2  Draw UTF-8 strings using a FreeType font
    %
    % See also: cv.putText
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = FreeType2()
            %FREETYPE2  Create a FreeType2 instance
            this.id = FreeType2_(0, 'new');
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            FreeType2_(this.id, 'delete');
        end

        function loadFontData(this, fontFileName, idx)
            %LOADFONTDATA  Load the font data from a file
            %
            %     obj.loadFontData(fontFileName)
            %     obj.loadFontData(fontFileName, idx)
            %
            if nargin < 3, idx = 0; end
            FreeType2_(this.id, 'loadFontData', fontFileName, idx);
        end

        function setSplitNumber(this, num)
            %SETSPLITNUMBER  Set the number of split points from bezier-curve to line
            FreeType2_(this.id, 'setSplitNumber', num);
        end

        function img = putText(this, img, text, org, fontHeight, color, thickness, lineType, bottomLeftOrigin)
            %PUTTEXT  Draw a UTF-8 text string
            %
            %     img = obj.putText(img, text, org, fontHeight, color)
            %     img = obj.putText(img, text, org, fontHeight, color, thickness, lineType, bottomLeftOrigin)
            %
            % ## Input
            % * __img__ image (8UC1/8UC3/8UC4).
            % * __text__ string to draw.
            % * __org__ bottom-left/top-left corner of the text.
            % * __fontHeight__ font size in pixels.
            % * __color__ text color.
            % * __thickness__ line thickness (negative = filled). default -1
            % * __lineType__ line type (e.g. 8 = LINE_8). default 8
            % * __bottomLeftOrigin__ image origin at bottom-left. default false
            %
            if nargin < 7, thickness = -1; end
            if nargin < 8, lineType = 8; end
            if nargin < 9, bottomLeftOrigin = false; end
            img = FreeType2_(this.id, 'putText', img, text, org, ...
                fontHeight, color, thickness, lineType, bottomLeftOrigin);
        end

        function [sz, baseLine] = getTextSize(this, text, fontHeight, thickness)
            %GETTEXTSIZE  Calculate the width and height of a text string
            %
            %     [sz, baseLine] = obj.getTextSize(text, fontHeight, thickness)
            %
            if nargin < 4, thickness = -1; end
            if nargout > 1
                [sz, baseLine] = FreeType2_(this.id, 'getTextSize', ...
                    text, fontHeight, thickness);
            else
                sz = FreeType2_(this.id, 'getTextSize', text, fontHeight, thickness);
            end
        end
    end

end