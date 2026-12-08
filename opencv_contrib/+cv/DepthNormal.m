classdef DepthNormal < handle
    %DEPTHNORMAL  Modality that computes quantized surface normals from a depth map
    %
    % See also: cv.ColorGradient, cv.Detector
    %

    properties (SetAccess = private)
        % Object ID
        id
        % Modality parameters
        distance_threshold
        difference_threshold
        num_features
        extract_threshold
    end

    methods
        function this = DepthNormal(distance_threshold, difference_threshold, num_features, extract_threshold)
            %DEPTHNORMAL  Create a depth normal modality
            %
            %     modality = cv.DepthNormal()
            %     modality = cv.DepthNormal(distance_threshold, difference_threshold, num_features, extract_threshold)
            %
            % ## Input
            % * __distance_threshold__ ignore pixels beyond this distance.
            %   default 5
            % * __difference_threshold__ when computing normals, ignore
            %   contributions of pixels whose depth difference with the
            %   central pixel is above this threshold. default 3
            % * __num_features__ how many features a template must contain.
            %   default 15
            % * __extract_threshold__ consider as candidate feature only if
            %   there are no differing orientations within a distance of
            %   extract_threshold. default 10
            %
            if nargin < 1, distance_threshold = 5; end
            if nargin < 2, difference_threshold = 3; end
            if nargin < 3, num_features = 15; end
            if nargin < 4, extract_threshold = 10; end
            this.distance_threshold = distance_threshold;
            this.difference_threshold = difference_threshold;
            this.num_features = num_features;
            this.extract_threshold = extract_threshold;
            this.id = Modality_(0, 'new', 'DepthNormal', ...
                distance_threshold, difference_threshold, ...
                num_features, extract_threshold);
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
            s = struct('type','DepthNormal', ...
                'distance_threshold',this.distance_threshold, ...
                'difference_threshold',this.difference_threshold, ...
                'num_features',this.num_features, ...
                'extract_threshold',this.extract_threshold);
        end
    end

end
