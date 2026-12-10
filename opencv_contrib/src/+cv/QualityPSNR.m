classdef QualityPSNR < cv.QualityBase
    %QUALITYPSNR  Peak signal-to-noise ratio image quality metric
    %
    % See also: cv.QualityBase
    %

    methods
        function this = QualityPSNR(ref, maxPixelValue)
            %QUALITYPSNR  Create a PSNR quality metric
            %
            %     obj = cv.QualityPSNR(ref)
            %     obj = cv.QualityPSNR(ref, maxPixelValue)
            %
            this@cv.QualityBase('__super__');
            if nargin < 2
                this.id = Quality_(0, 'new', 'PSNR', ref);
            else
                this.id = Quality_(0, 'new', 'PSNR', ref, maxPixelValue);
            end
        end

        function setMaxPixelValue(this, val)
            %SETMAXPIXELVALUE  Set the maximum pixel value
            Quality_(this.id, 'setMaxPixelValue', val);
        end

        function val = getMaxPixelValue(this)
            %GETMAXPIXELVALUE  Get the maximum pixel value
            val = Quality_(this.id, 'getMaxPixelValue');
        end
    end

end
