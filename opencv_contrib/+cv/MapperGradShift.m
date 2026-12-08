classdef MapperGradShift < cv.Mapper
    %MAPPERGRADSHIFT  MapperGradShift registration mapper
    %
    % See also: cv.Mapper
    %

    methods
        function this = MapperGradShift()
            %MAPPERGRADSHIFT  Create a MapperGradShift object
            this@cv.Mapper('__super__');
            this.id = Reg_(0, 'new', 'MapperGradShift');
        end
    end

end
