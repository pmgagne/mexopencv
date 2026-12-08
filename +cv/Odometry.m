classdef Odometry < handle
    %ODOMETRY  Odometry for RGB-D or depth-only cameras
    %
    % See also: cv.OdometrySettings, cv.OdometryFrame
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = Odometry(otype, settings, algtype)
            %ODOMETRY  Create an Odometry object
            %
            %     obj = cv.Odometry(otype)
            %     obj = cv.Odometry(otype, settings)
            %     obj = cv.Odometry(otype, settings, algtype)
            %
            % ## Input
            % * __otype__ odometry type (integer).
            % * __settings__ (optional) a cv.OdometrySettings object.
            % * __algtype__ (optional) odometry algorithm type (integer).
            %
            if nargin < 2
                if nargin < 1, otype = 0; end
                this.id = Odometry_(0, 'new', 'Odometry', otype);
            elseif nargin < 3
                this.id = Odometry_(0, 'new', 'Odometry', otype, settings.id);
            else
                this.id = Odometry_(0, 'new', 'Odometry', otype, settings.id, algtype);
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Odometry_(this.id, 'delete');
        end

        function Rt = compute(this, varargin)
            %COMPUTE  Compute the relative pose between two frames
            %
            %     Rt = obj.compute(srcFrame, dstFrame)
            %     Rt = obj.compute(srcDepth, dstDepth)
            %     Rt = obj.compute(srcDepth, srcRGB, dstDepth, dstRGB)
            %
            % The source args may be cv.OdometryFrame objects or plain Mats.
            %
            if numel(varargin) == 2 && isa(varargin{1}, 'cv.OdometryFrame')
                Rt = Odometry_(this.id, 'computeFrames', ...
                    varargin{1}.id, varargin{2}.id);
            else
                Rt = Odometry_(this.id, 'compute', varargin{:});
            end
        end

        function prepareFrame(this, frame)
            %PREPAREFRAME  Prepare a frame for the odometry algorithm
            Odometry_(this.id, 'prepareFrame', frame.id);
        end

        function prepareFrames(this, srcFrame, dstFrame)
            %PREPAREFRAMES  Prepare two frames for the odometry algorithm
            Odometry_(this.id, 'prepareFrames', srcFrame.id, dstFrame.id);
        end
    end

end
