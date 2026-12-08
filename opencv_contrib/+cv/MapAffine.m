classdef MapAffine < cv.Map
    %MAPAFFINE  Linear (affine) transformation map
    %
    % See also: cv.Map
    %

    methods
        function this = MapAffine(linTr, shift)
            %MAPAFFINE  Create a MapAffine
            %
            %     map = cv.MapAffine()
            %     map = cv.MapAffine(linTr, shift)
            %
            this@cv.Map('__super__');
            if nargin == 1 && isnumeric(linTr) && isscalar(linTr)
                this.id = linTr;  % adopt
            elseif nargin == 0
                this.id = Reg_(0, 'new', 'MapAffine');
            else
                this.id = Reg_(0, 'new', 'MapAffine', linTr, shift);
            end
        end

        function LinTr = getLinTr(this)
            %GETLINTR  Return the linear (2x2) part
            LinTr = Reg_(this.id, 'getLinTr');
        end

        function Shift = getShift(this)
            %GETSHIFT  Return the shift (2x1) part
            Shift = Reg_(this.id, 'getShift');
        end
    end

end
