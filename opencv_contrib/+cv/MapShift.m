classdef MapShift < cv.Map
    %MAPSHIFT  Pure shift transformation map
    %
    % See also: cv.Map
    %

    methods
        function this = MapShift(shift)
            %MAPSHIFT  Create a MapShift
            %
            %     map = cv.MapShift()
            %     map = cv.MapShift(shift)
            %
            this@cv.Map('__super__');
            if nargin == 1 && isnumeric(shift) && isscalar(shift)
                this.id = shift;  % adopt
            elseif nargin == 0
                this.id = Reg_(0, 'new', 'MapShift');
            else
                this.id = Reg_(0, 'new', 'MapShift', shift);
            end
        end

        function Shift = getShift(this)
            %GETSHIFT  Return the shift (2x1) part
            Shift = Reg_(this.id, 'getShift');
        end
    end

end
