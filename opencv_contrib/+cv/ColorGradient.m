classdef ColorGradient < handle
    %COLORGRADIENT  Modality that computes quantized gradient orientations
    %
    % See also: cv.DepthNormal, cv.Detector
    %

    properties (SetAccess = private)
        % Object ID
        id
        % Modality parameters
        weak_threshold
        num_features
        strong_threshold
    end

    methods
        function this = ColorGradient(weak_threshold, num_features, strong_threshold)
            %COLORGRADIENT  Create a color gradient modality
            %
            %     modality = cv.ColorGradient()
            %     modality = cv.ColorGradient(weak_threshold, num_features, strong_threshold)
            %
            % ## Input
            % * __weak_threshold__ when quantizing, discard gradients with
            %   magnitude less than this. default 10.0
            % * __num_features__ how many features a template must contain.
            %   default 30
            % * __strong_threshold__ consider as candidate features only
            %   gradients whose norms are larger than this. default 30.0
            %
            if nargin < 1, weak_threshold = 10.0; end
            if nargin < 2, num_features = 30; end
            if nargin < 3, strong_threshold = 30.0; end
            this.weak_threshold = weak_threshold;
            this.num_features = num_features;
            this.strong_threshold = strong_threshold;
            this.id = Modality_(0, 'new', 'ColorGradient', ...
                weak_threshold, num_features, strong_threshold);
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Modality_(this.id, 'delete');
        end

        function n = name(this)
            %NAME  Return the modality name
            n = Modality_(this.id, 'name');
        end

        function s = spec(this)
            %SPEC  Return a spec struct describing this modality
            s = struct('type','ColorGradient', ...
                'weak_threshold',this.weak_threshold, ...
                'num_features',this.num_features, ...
                'strong_threshold',this.strong_threshold);
        end
    end

end
