classdef QualitySSIM < cv.QualityBase
    %QUALITYSSIM  Structural similarity image quality metric
    %
    % See also: cv.QualityBase
    %

    methods
        function this = QualitySSIM(ref)
            %QUALITYSSIM  Create a SSIM quality metric
            %
            %     obj = cv.QualitySSIM(ref)
            %
            this@cv.QualityBase('__super__');
            this.id = Quality_(0, 'new', 'SSIM', ref);
        end
    end

end
