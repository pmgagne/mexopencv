classdef TestIntensityTransform
    %TestIntensityTransform

    methods (Static)
        function img = testimg()
            img = uint8(reshape(mod(0:(32*32-1), 256), [32 32]));
        end
    end

    methods (Static)
        function test_1
            img = TestIntensityTransform.testimg();
            fns = {@cv.logTransform, @cv.autoscaling};
            for i=1:numel(fns)
                out = fns{i}(img);
                validateattributes(out, {'uint8'}, {'size',size(img)});
            end
            out = cv.gammaCorrection(img, 0.5);
            validateattributes(out, {'uint8'}, {'size',size(img)});
            out = cv.contrastStretching(img, 70, 30, 170, 220);
            validateattributes(out, {'uint8'}, {'size',size(img)});
        end

        function test_bimef
            img = repmat(TestIntensityTransform.testimg(), [1 1 3]);
            out = cv.BIMEF(img);
            validateattributes(out, {'uint8'}, {'size',size(img)});
            out = cv.BIMEF(img, 'Mu',0.6, 'A',-0.3293, 'B',1.1258);
            validateattributes(out, {'uint8'}, {'size',size(img)});
        end

        function test_error
            try
                cv.gammaCorrection();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
