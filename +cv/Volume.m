classdef Volume < handle
    %VOLUME  Volumetric reconstruction (TSDF / HashTSDF) from RGB-D data
    %
    % See also: cv.VolumeSettings, cv.Odometry
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = Volume(volumeType, settings)
            %VOLUME  Create a Volume
            %
            %     vol = cv.Volume()
            %     vol = cv.Volume(volumeType)
            %     vol = cv.Volume(volumeType, settings)
            %
            % ## Input
            % * __volumeType__ volume type (integer). default 0 (TSDF).
            % * __settings__ (optional) a cv.VolumeSettings object.
            %
            if nargin < 1, volumeType = 0; end
            if nargin < 2
                this.id = Volume_(0, 'new', 'Volume', volumeType);
            else
                this.id = Volume_(0, 'new', 'Volume', volumeType, settings.id);
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Volume_(this.id, 'delete');
        end

        function integrate(this, depth, varargin)
            %INTEGRATE  Integrate a depth (or RGB-D) frame into the volume
            %
            %     obj.integrate(depth, pose)
            %     obj.integrate(depth, image, pose)
            %
            if numel(varargin) == 1
                Volume_(this.id, 'integrate', depth, varargin{1});
            else
                Volume_(this.id, 'integrateColor', depth, varargin{1}, varargin{2});
            end
        end

        function [points, normals] = raycast(this, cameraPose)
            %RAYCAST  Raycast the volume to extract a point cloud
            %
            %     [points, normals] = obj.raycast(cameraPose)
            %
            if nargout > 1
                [points, normals] = Volume_(this.id, 'raycast', cameraPose);
            else
                points = Volume_(this.id, 'raycast', cameraPose);
            end
        end

        function [points, normals] = raycastEx(this, cameraPose, height, width, K)
            %RAYCASTEX  Raycast the volume with explicit camera intrinsics
            if nargout > 1
                [points, normals] = Volume_(this.id, 'raycastEx', ...
                    cameraPose, height, width, K);
            else
                points = Volume_(this.id, 'raycastEx', cameraPose, height, width, K);
            end
        end

        function normals = fetchNormals(this, points)
            %FETCHNORMALS  Fetch the normals at the given points
            normals = Volume_(this.id, 'fetchNormals', points);
        end

        function [points, normals] = fetchPointsNormals(this)
            %FETCHPOINTSNORMALS  Fetch all the points and normals
            [points, normals] = Volume_(this.id, 'fetchPointsNormals');
        end

        function reset(this)
            %RESET  Reset the volume
            Volume_(this.id, 'reset');
        end

        function n = getVisibleBlocks(this)
            %GETVISIBLEBLOCKS  Return the number of visible blocks
            n = Volume_(this.id, 'getVisibleBlocks');
        end

        function n = getTotalVolumeUnits(this)
            %GETTOTALVOLUMEUNITS  Return the total number of volume units
            n = Volume_(this.id, 'getTotalVolumeUnits');
        end

        function setEnableGrowth(this, v)
            %SETENABLEGROWTH  Enable or disable the volume growth
            Volume_(this.id, 'setEnableGrowth', v);
        end

        function b = getEnableGrowth(this)
            %GETENABLEGROWTH  Get the volume growth flag
            b = Volume_(this.id, 'getEnableGrowth');
        end
    end

end
