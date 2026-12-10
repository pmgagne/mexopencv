classdef QualityBRISQUE < cv.QualityBase
    %QUALITYBRISQUE  BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator) metric
    %
    % See also: cv.QualityBase
    %

    methods
        function this = QualityBRISQUE(model, range)
            %QUALITYBRISQUE  Create a BRISQUE quality metric
            %
            %     obj = cv.QualityBRISQUE(model, range)
            %
            % ## Input
            % * __model__ path to the `.yml`/`.xml` model file.
            % * __range__ path to the range file.
            %
            this@cv.QualityBase('__super__');
            this.id = Quality_(0, 'new', 'BRISQUE', model, range);
        end
    end

end
