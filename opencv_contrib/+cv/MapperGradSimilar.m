classdef MapperGradSimilar < cv.Mapper
    %MAPPERGRADSIMILAR  MapperGradSimilar registration mapper
    %
    % See also: cv.Mapper
    %

    methods
        function this = MapperGradSimilar()
            %MAPPERGRADSIMILAR  Create a MapperGradSimilar object
            this@cv.Mapper('__super__');
            this.id = Reg_(0, 'new', 'MapperGradSimilar');
        end
    end

end
