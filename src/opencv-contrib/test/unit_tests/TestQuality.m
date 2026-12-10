classdef TestQuality
    %TestQuality

    methods (Static)
        function img = testimg()
            img = uint8(reshape(mod(0:(32*32-1), 256), [32 32]));
        end
    end

    methods (Static)
        function test_mse
            img = TestQuality.testimg();
            obj = cv.QualityMSE(img);
            assert(isa(obj, 'cv.QualityBase'));
            s = obj.compute(img);
            validateattributes(s, {'double'}, {'vector', 'numel',4});
            assert(s(1) == 0);
        end

        function test_psnr
            img = TestQuality.testimg();
            obj = cv.QualityPSNR(img);
            validateattributes(obj.getMaxPixelValue(), {'double'}, {'scalar'});
            obj.setMaxPixelValue(300);
            assert(obj.getMaxPixelValue() == 300);
            s = obj.compute(img);
            assert(isinf(s(1)));
        end

        function test_ssim
            img = TestQuality.testimg();
            obj = cv.QualitySSIM(img);
            s = obj.compute(img);
            assert(abs(s(1) - 1) < 1e-6);
            qmap = obj.getQualityMap();
            validateattributes(qmap, {'numeric'}, {'nonempty'});
        end

        function test_gmsd
            img = TestQuality.testimg();
            obj = cv.QualityGMSD(img);
            s = obj.compute(img);
            assert(s(1) == 0);
        end

        function test_clear_empty
            img = TestQuality.testimg();
            obj = cv.QualityMSE(img);
            obj.compute(img);
            obj.clear();
            assert(obj.empty());
        end

        function test_error
            try
                cv.QualityBase();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
