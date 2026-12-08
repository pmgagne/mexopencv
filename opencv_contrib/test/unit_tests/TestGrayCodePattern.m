classdef TestGrayCodePattern
    %TestGrayCodePattern

    methods (Static)
        function test_1
            g = cv.GrayCodePattern(64, 48);
            assert(isa(g, 'cv.GrayCodePattern'));
            n = g.getNumberOfPatternImages();
            validateattributes(n, {'numeric'}, {'scalar', 'positive'});
            patterns = g.generate();
            assert(iscell(patterns));
            assert(numel(patterns) == n);
            validateattributes(patterns{1}, {'uint8'}, {'size',[48 64]});
        end

        function test_thresholds
            g = cv.GrayCodePattern(32, 32);
            g.setWhiteThreshold(200);
            g.setBlackThreshold(50);
            [black, white] = g.getImagesForShadowMasks();
            validateattributes(black, {'uint8'}, {'size',[32 32]});
            validateattributes(white, {'uint8'}, {'size',[32 32]});
        end

        function test_error
            try
                GrayCodePattern_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
