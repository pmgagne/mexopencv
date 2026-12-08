classdef Map < handle
    %MAP  Base class for modelling a map between two images
    %
    % See also: cv.MapAffine, cv.MapProjec, cv.MapShift, cv.Mapper
    %

    properties (SetAccess = protected)
        % Object ID
        id
    end

    methods
        function this = Map(id)
            %MAP  Constructor (adopt or internal)
            if nargin == 1 && isnumeric(id) && isscalar(id)
                this.id = id;
            elseif nargin == 1 && ischar(id) && strcmp(id, '__super__')
                this.id = [];
            else
                error('mexopencv:error', 'Map is abstract; use a subclass');
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Reg_(this.id, 'delete');
        end

        function img2 = warp(this, img1)
            %WARP  Warp the input image
            img2 = Reg_(this.id, 'warp', img1);
        end

        function img2 = inverseWarp(this, img1)
            %INVERSEWARP  Inverse-warp the input image
            img2 = Reg_(this.id, 'inverseWarp', img1);
        end

        function map = inverseMap(this)
            %INVERSEMAP  Compute the inverse of this map
            map = cv.Map.fromId(Reg_(this.id, 'inverseMap'));
        end

        function compose(this, map)
            %COMPOSE  Compose this map with another map (in place)
            Reg_(this.id, 'compose', map.id);
        end

        function scale(this, factor)
            %SCALE  Scale this map by a factor (in place)
            Reg_(this.id, 'scale', factor);
        end

        function name = getTypeName(this)
            %GETTYPENAME  Return the concrete map class name
            name = Reg_(this.id, 'getTypeName');
        end
    end

    methods (Static)
        function map = fromId(id)
            %FROMID  Wrap a map id into the appropriate concrete class
            name = Reg_(id, 'getTypeName');
            switch name
                case 'MapAffine', map = cv.MapAffine(id);
                case 'MapShift',  map = cv.MapShift(id);
                case 'MapProjec', map = cv.MapProjec(id);
                otherwise,        map = cv.Map(id);
            end
        end
    end

end
