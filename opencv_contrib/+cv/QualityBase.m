classdef QualityBase < handle
    %QUALITYBASE  Base class for image quality metrics
    %
    % See also: cv.QualityMSE, cv.QualityPSNR, cv.QualitySSIM,
    %  cv.QualityGMSD, cv.QualityBRISQUE
    %

    properties (SetAccess = protected)
        % Object ID
        id
    end

    methods
        function this = QualityBase(varargin)
            %QUALITYBASE  Constructor (internal; use a subclass)
            if nargin == 1 && ischar(varargin{1}) && strcmp(varargin{1}, '__super__')
                this.id = [];
                return;
            end
            this.id = Quality_(0, 'new', varargin{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Quality_(this.id, 'delete');
        end

        function score = compute(this, img)
            %COMPUTE  Compute the quality metric of the given image(s)
            %
            %     score = obj.compute(img)
            %
            score = Quality_(this.id, 'compute', img);
        end

        function qmap = getQualityMap(this)
            %GETQUALITYMAP  Return the quality map of the last compute call
            qmap = Quality_(this.id, 'getQualityMap');
        end

        function clear(this)
            %CLEAR  Clear the internal state
            Quality_(this.id, 'clear');
        end

        function b = empty(this)
            %EMPTY  Return true if the object is empty
            b = Quality_(this.id, 'empty');
        end
    end

end
