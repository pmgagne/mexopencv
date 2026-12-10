classdef OdometrySettings < handle
    %ODOMETRYSETTINGS  Settings for the RGB-D odometry algorithm
    %
    % See also: cv.Odometry, cv.OdometryFrame
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = OdometrySettings()
            %ODOMETRYSETTINGS  Create an empty settings object
            this.id = Odometry_(0, 'new', 'Settings');
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Odometry_(this.id, 'delete');
        end
    end

    methods
        function setCameraMatrix(this, val), Odometry_(this.id, 'setCameraMatrix', val); end
        function val = getCameraMatrix(this), val = Odometry_(this.id, 'getCameraMatrix'); end
        function setIterCounts(this, val), Odometry_(this.id, 'setIterCounts', val); end
        function val = getIterCounts(this), val = Odometry_(this.id, 'getIterCounts'); end
        function setMinDepth(this, val), Odometry_(this.id, 'setMinDepth', val); end
        function val = getMinDepth(this), val = Odometry_(this.id, 'getMinDepth'); end
        function setMaxDepth(this, val), Odometry_(this.id, 'setMaxDepth', val); end
        function val = getMaxDepth(this), val = Odometry_(this.id, 'getMaxDepth'); end
        function setMaxDepthDiff(this, val), Odometry_(this.id, 'setMaxDepthDiff', val); end
        function val = getMaxDepthDiff(this), val = Odometry_(this.id, 'getMaxDepthDiff'); end
        function setMaxPointsPart(this, val), Odometry_(this.id, 'setMaxPointsPart', val); end
        function val = getMaxPointsPart(this), val = Odometry_(this.id, 'getMaxPointsPart'); end
        function setSobelSize(this, val), Odometry_(this.id, 'setSobelSize', val); end
        function val = getSobelSize(this), val = Odometry_(this.id, 'getSobelSize'); end
        function setSobelScale(this, val), Odometry_(this.id, 'setSobelScale', val); end
        function val = getSobelScale(this), val = Odometry_(this.id, 'getSobelScale'); end
        function setNormalWinSize(this, val), Odometry_(this.id, 'setNormalWinSize', val); end
        function val = getNormalWinSize(this), val = Odometry_(this.id, 'getNormalWinSize'); end
        function setNormalDiffThreshold(this, val), Odometry_(this.id, 'setNormalDiffThreshold', val); end
        function val = getNormalDiffThreshold(this), val = Odometry_(this.id, 'getNormalDiffThreshold'); end
        function setNormalMethod(this, val), Odometry_(this.id, 'setNormalMethod', val); end
        function val = getNormalMethod(this), val = Odometry_(this.id, 'getNormalMethod'); end
        function setAngleThreshold(this, val), Odometry_(this.id, 'setAngleThreshold', val); end
        function val = getAngleThreshold(this), val = Odometry_(this.id, 'getAngleThreshold'); end
        function setMaxTranslation(this, val), Odometry_(this.id, 'setMaxTranslation', val); end
        function val = getMaxTranslation(this), val = Odometry_(this.id, 'getMaxTranslation'); end
        function setMaxRotation(this, val), Odometry_(this.id, 'setMaxRotation', val); end
        function val = getMaxRotation(this), val = Odometry_(this.id, 'getMaxRotation'); end
        function setMinGradientMagnitude(this, val), Odometry_(this.id, 'setMinGradientMagnitude', val); end
        function val = getMinGradientMagnitude(this), val = Odometry_(this.id, 'getMinGradientMagnitude'); end
        function setMinGradientMagnitudes(this, val), Odometry_(this.id, 'setMinGradientMagnitudes', val); end
        function val = getMinGradientMagnitudes(this), val = Odometry_(this.id, 'getMinGradientMagnitudes'); end
    end

end
