classdef RgbdNormals < handle
    %RGBDNORMALS  Object that computes a generally-applicable normal estimate
    % using the 3D points computed from a depth image
    %
    % See also: cv.depthTo3d, cv.findPlanes
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = RgbdNormals(rows, cols, depth, K, window_size, diff_threshold, method)
            %RGBDNORMALS  Create an RgbdNormals object
            %
            %     obj = cv.RgbdNormals()
            %     obj = cv.RgbdNormals(rows, cols, depth, K, window_size, diff_threshold, method)
            %
            args = {};
            if nargin > 0, args{end+1} = rows; end
            if nargin > 1, args{end+1} = cols; end
            if nargin > 2, args{end+1} = depth; end
            if nargin > 3, args{end+1} = K; end
            if nargin > 4, args{end+1} = window_size; end
            if nargin > 5, args{end+1} = diff_threshold; end
            if nargin > 6, args{end+1} = method; end
            this.id = RgbdNormals_(0, 'new', args{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            RgbdNormals_(this.id, 'delete');
        end

        function normals = apply(this, points)
            %APPLY  Compute the normals at each point
            %
            %     normals = obj.apply(points)
            %
            normals = RgbdNormals_(this.id, 'apply', points);
        end

        function cache(this)
            %CACHE  Prepare cached data required for the calculation
            RgbdNormals_(this.id, 'cache');
        end

        function setRows(this, v), RgbdNormals_(this.id, 'setRows', v); end
        function v = getRows(this), v = RgbdNormals_(this.id, 'getRows'); end
        function setCols(this, v), RgbdNormals_(this.id, 'setCols', v); end
        function v = getCols(this), v = RgbdNormals_(this.id, 'getCols'); end
        function setWindowSize(this, v), RgbdNormals_(this.id, 'setWindowSize', v); end
        function v = getWindowSize(this), v = RgbdNormals_(this.id, 'getWindowSize'); end
        function v = getDepth(this), v = RgbdNormals_(this.id, 'getDepth'); end
        function setK(this, v), RgbdNormals_(this.id, 'setK', v); end
        function v = getK(this), v = RgbdNormals_(this.id, 'getK'); end
        function v = getMethod(this), v = RgbdNormals_(this.id, 'getMethod'); end
    end

end
