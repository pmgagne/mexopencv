classdef MapTypeCaster
    %MAPTYPECASTER  Utility functions to cast a Map to a concrete map type
    %
    % See also: cv.Map
    %

    methods (Static)
        function m = toAffine(map)
            %TOAFFINE  Cast a map to a cv.MapAffine
            id = Reg_(0, 'toAffine', map.id);
            m = cv.MapAffine(id);
        end
        function m = toShift(map)
            %TOSHIFT  Cast a map to a cv.MapShift
            id = Reg_(0, 'toShift', map.id);
            m = cv.MapShift(id);
        end
        function m = toProjec(map)
            %TOPROJEC  Cast a map to a cv.MapProjec
            id = Reg_(0, 'toProjec', map.id);
            m = cv.MapProjec(id);
        end
    end

end
