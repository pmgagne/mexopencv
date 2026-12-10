classdef VolumeSettings < handle
    %VOLUMESETTINGS  Settings for the volumetric reconstruction (Volume)
    %
    % See also: cv.Volume
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = VolumeSettings(volumeType)
            %VOLUMESETTINGS  Create a settings object
            %
            %     settings = cv.VolumeSettings()
            %     settings = cv.VolumeSettings(volumeType)
            %
            if nargin < 1, volumeType = 0; end
            this.id = Volume_(0, 'new', 'Settings', volumeType);
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Volume_(this.id, 'delete');
        end
    end

    methods
        function setIntegrateWidth(this, v), Volume_(this.id, 'setIntegrateWidth', v); end
        function v = getIntegrateWidth(this), v = Volume_(this.id, 'getIntegrateWidth'); end
        function setIntegrateHeight(this, v), Volume_(this.id, 'setIntegrateHeight', v); end
        function v = getIntegrateHeight(this), v = Volume_(this.id, 'getIntegrateHeight'); end
        function setRaycastWidth(this, v), Volume_(this.id, 'setRaycastWidth', v); end
        function v = getRaycastWidth(this), v = Volume_(this.id, 'getRaycastWidth'); end
        function setRaycastHeight(this, v), Volume_(this.id, 'setRaycastHeight', v); end
        function v = getRaycastHeight(this), v = Volume_(this.id, 'getRaycastHeight'); end
        function setDepthFactor(this, v), Volume_(this.id, 'setDepthFactor', v); end
        function v = getDepthFactor(this), v = Volume_(this.id, 'getDepthFactor'); end
        function setVoxelSize(this, v), Volume_(this.id, 'setVoxelSize', v); end
        function v = getVoxelSize(this), v = Volume_(this.id, 'getVoxelSize'); end
        function setTsdfTruncateDistance(this, v), Volume_(this.id, 'setTsdfTruncateDistance', v); end
        function v = getTsdfTruncateDistance(this), v = Volume_(this.id, 'getTsdfTruncateDistance'); end
        function setGradientDeltaFactor(this, v), Volume_(this.id, 'setGradientDeltaFactor', v); end
        function v = getGradientDeltaFactor(this), v = Volume_(this.id, 'getGradientDeltaFactor'); end
        function setVolumeUnitHideThreshold(this, v), Volume_(this.id, 'setVolumeUnitHideThreshold', v); end
        function v = getVolumeUnitHideThreshold(this), v = Volume_(this.id, 'getVolumeUnitHideThreshold'); end
        function setMaxDepth(this, v), Volume_(this.id, 'setMaxDepth', v); end
        function v = getMaxDepth(this), v = Volume_(this.id, 'getMaxDepth'); end
        function setMaxWeight(this, v), Volume_(this.id, 'setMaxWeight', v); end
        function v = getMaxWeight(this), v = Volume_(this.id, 'getMaxWeight'); end
        function setRaycastStepFactor(this, v), Volume_(this.id, 'setRaycastStepFactor', v); end
        function v = getRaycastStepFactor(this), v = Volume_(this.id, 'getRaycastStepFactor'); end
        function setVolumePose(this, v), Volume_(this.id, 'setVolumePose', v); end
        function v = getVolumePose(this), v = Volume_(this.id, 'getVolumePose'); end
        function setVolumeResolution(this, v), Volume_(this.id, 'setVolumeResolution', v); end
        function v = getVolumeResolution(this), v = Volume_(this.id, 'getVolumeResolution'); end
        function v = getVolumeStrides(this), v = Volume_(this.id, 'getVolumeStrides'); end
        function setCameraIntegrateIntrinsics(this, v), Volume_(this.id, 'setCameraIntegrateIntrinsics', v); end
        function v = getCameraIntegrateIntrinsics(this), v = Volume_(this.id, 'getCameraIntegrateIntrinsics'); end
        function setCameraRaycastIntrinsics(this, v), Volume_(this.id, 'setCameraRaycastIntrinsics', v); end
        function v = getCameraRaycastIntrinsics(this), v = Volume_(this.id, 'getCameraRaycastIntrinsics'); end
    end

end
