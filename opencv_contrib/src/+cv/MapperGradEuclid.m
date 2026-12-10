classdef MapperGradEuclid < cv.Mapper
    %MAPPERGRADEUCLID  MapperGradEuclid registration mapper
    %
    % See also: cv.Mapper
    %

    methods
        function this = MapperGradEuclid()
            %MAPPERGRADEUCLID  Create a MapperGradEuclid object
            this@cv.Mapper('__super__');
            this.id = Reg_(0, 'new', 'MapperGradEuclid');
        end
    end

end
