classdef OdometryFrame < handle
    %ODOMETRYFRAME  A frame for the RGB-D odometry algorithm
    %
    % See also: cv.Odometry, cv.OdometrySettings
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = OdometryFrame(depth, image, mask, normals)
            %ODOMETRYFRAME  Create an odometry frame
            %
            %     frame = cv.OdometryFrame()
            %     frame = cv.OdometryFrame(depth)
            %     frame = cv.OdometryFrame(depth, image)
            %     frame = cv.OdometryFrame(depth, image, mask)
            %     frame = cv.OdometryFrame(depth, image, mask, normals)
            %
            args = {};
            if nargin > 0, args{end+1} = depth; end
            if nargin > 1, args{end+1} = image; end
            if nargin > 2, args{end+1} = mask; end
            if nargin > 3, args{end+1} = normals; end
            this.id = Odometry_(0, 'new', 'Frame', args{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Odometry_(this.id, 'delete');
        end

        function val = getImage(this), val = Odometry_(this.id, 'getImage'); end
        function val = getGrayImage(this), val = Odometry_(this.id, 'getGrayImage'); end
        function val = getDepth(this), val = Odometry_(this.id, 'getDepth'); end
        function val = getProcessedDepth(this), val = Odometry_(this.id, 'getProcessedDepth'); end
        function val = getMask(this), val = Odometry_(this.id, 'getMask'); end
        function val = getNormals(this), val = Odometry_(this.id, 'getNormals'); end
        function n = getPyramidLevels(this), n = Odometry_(this.id, 'getPyramidLevels'); end
    end

end
