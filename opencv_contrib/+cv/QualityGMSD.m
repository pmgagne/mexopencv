classdef QualityGMSD < cv.QualityBase
    %QUALITYGMSD  Gradient magnitude similarity deviation image quality metric
    %
    % See also: cv.QualityBase
    %

    methods
        function this = QualityGMSD(ref)
            %QUALITYGMSD  Create a GMSD quality metric
            %
            %     obj = cv.QualityGMSD(ref)
            %
            this@cv.QualityBase('__super__');
            this.id = Quality_(0, 'new', 'GMSD', ref);
        end
    end

end
