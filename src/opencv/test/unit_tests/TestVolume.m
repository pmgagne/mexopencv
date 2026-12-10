classdef TestVolume
    %TestVolume

    methods (Static)
        function test_settings
            s = cv.VolumeSettings(0);
            assert(isa(s, 'cv.VolumeSettings'));
            s.setVoxelSize(0.05);
            s.setMaxWeight(10);
            s.setDepthFactor(1000.0);
            s.setIntegrateWidth(640);
            s.setIntegrateHeight(480);
            s.setRaycastWidth(640);
            s.setRaycastHeight(480);
            s.setTsdfTruncateDistance(0.1);
            s.setGradientDeltaFactor(0.1);
            assert(abs(s.getVoxelSize() - 0.05) < 1e-6);
            assert(s.getMaxWeight() == 10);
            assert(s.getIntegrateWidth() == 640);
            assert(s.getIntegrateHeight() == 480);
        end

        function test_volume
            s = cv.VolumeSettings(0);
            s.setVoxelSize(0.05);
            v = cv.Volume(0, s);
            assert(isa(v, 'cv.Volume'));
            validateattributes(v.getVisibleBlocks(), {'numeric'}, {'scalar'});
            validateattributes(v.getTotalVolumeUnits(), {'numeric'}, {'scalar'});
            b = v.getEnableGrowth();
            validateattributes(b, {'logical'}, {'scalar'});
            v.setEnableGrowth(~b);  % no-op for plain TSDF, should not error
            validateattributes(v.getEnableGrowth(), {'logical'}, {'scalar'});
            v.reset();
        end

        function test_error
            try
                Volume_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
