classdef MapperGradProj < cv.Mapper
    %MAPPERGRADPROJ  MapperGradProj registration mapper
    %
    % See also: cv.Mapper
    %

    methods
        function this = MapperGradProj()
            %MAPPERGRADPROJ  Create a MapperGradProj object
            this@cv.Mapper('__super__');
            this.id = Reg_(0, 'new', 'MapperGradProj');
        end
    end

end
