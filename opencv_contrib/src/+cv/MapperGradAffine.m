classdef MapperGradAffine < cv.Mapper
    %MAPPERGRADAFFINE  MapperGradAffine registration mapper
    %
    % See also: cv.Mapper
    %

    methods
        function this = MapperGradAffine()
            %MAPPERGRADAFFINE  Create a MapperGradAffine object
            this@cv.Mapper('__super__');
            this.id = Reg_(0, 'new', 'MapperGradAffine');
        end
    end

end
