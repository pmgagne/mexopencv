classdef QualityMSE < cv.QualityBase
    %QUALITYMSE  Mean squared error image quality metric
    %
    % See also: cv.QualityBase
    %

    methods
        function this = QualityMSE(ref)
            %QUALITYMSE  Create a MSE quality metric
            %
            %     obj = cv.QualityMSE(ref)
            %
            % ## Input
            % * __ref__ reference image.
            %
            this@cv.QualityBase('__super__');
            this.id = Quality_(0, 'new', 'MSE', ref);
        end
    end

end
