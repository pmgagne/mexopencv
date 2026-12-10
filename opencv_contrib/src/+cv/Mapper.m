classdef Mapper < handle
    %MAPPER  Base class for modelling an algorithm for calculating a Map
    %
    % See also: cv.MapperGradEuclid, cv.MapperGradAffine, cv.MapperGradProj
    %

    properties (SetAccess = protected)
        % Object ID
        id
    end

    methods
        function this = Mapper(varargin)
            %MAPPER  Constructor (internal; use a subclass)
            if nargin == 1 && ischar(varargin{1}) && strcmp(varargin{1}, '__super__')
                this.id = [];
                return;
            end
            this.id = Reg_(0, 'new', varargin{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Reg_(this.id, 'delete');
        end

        function map = calculate(this, img1, img2, init)
            %CALCULATE  Calculate the map between two images
            %
            %     map = mapper.calculate(img1, img2)
            %     map = mapper.calculate(img1, img2, init)
            %
            if nargin < 4
                id = Reg_(this.id, 'calculate', img1, img2);
            else
                id = Reg_(this.id, 'calculate', img1, img2, init.id);
            end
            map = cv.Map.fromId(id);
        end

        function map = getMap(this)
            %GETMAP  Return the current map
            map = cv.Map.fromId(Reg_(this.id, 'getMap'));
        end
    end

end
