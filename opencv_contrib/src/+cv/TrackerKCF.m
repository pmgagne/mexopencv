classdef TrackerKCF < cv.Tracker
    %TRACKERKCF  The KCF (Kernelized Correlation Filter) tracker
    %
    % KCF is a novel tracking framework that utilizes properties of circulant
    % matrix to enhance the processing speed.
    %
    % See also: cv.Tracker
    %

    methods
        function this = TrackerKCF(params)
            %TRACKERKCF  Create a KCF tracker instance
            %
            %     tracker = cv.TrackerKCF()
            %     tracker = cv.TrackerKCF(params)
            %
            % ## Input
            % * __params__ (optional) KCF parameters struct, with fields:
            %   `detect_thresh`, `sigma`, `lambda`, `interp_factor`,
            %   `output_sigma_factor`, `pca_learning_rate`, `resize`,
            %   `split_coeff`, `wrap_kernel`, `compress_feature`,
            %   `max_patch_size`, `compressed_size`, `desc_pca`, `desc_npca`.
            %
            this@cv.Tracker('__super__');
            if nargin < 1
                this.id = Tracker_(0, 'new', 'KCF');
            else
                this.id = Tracker_(0, 'new', 'KCF', params);
            end
        end
    end

end
