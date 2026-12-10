classdef TestSinusoidalPattern
    %TestSinusoidalPattern

    methods (Static)
        function patterns = patterns()
            [X,~] = meshgrid(0:127, 0:127);
            patterns = cell(1,3);
            for k=0:2
                patterns{k+1} = uint8(127 + 100*sin(2*pi*X/16 + 2*pi*k/3));
            end
        end
    end

    methods (Static)
        function test_1
            sp = cv.SinusoidalPattern();
            assert(isa(sp, 'cv.SinusoidalPattern'));
            patterns = TestSinusoidalPattern.patterns();
            wrapped = sp.computePhaseMap(patterns);
            validateattributes(wrapped, {'single'}, {'size',[128 128]});
            unwrapped = sp.unwrapPhaseMap(wrapped, [128 128]);
            validateattributes(unwrapped, {'single'}, {'size',[128 128]});
        end

        function test_modulation
            sp = cv.SinusoidalPattern();
            patterns = TestSinusoidalPattern.patterns();
            dmt = sp.computeDataModulationTerm(patterns);
            validateattributes(dmt, {'numeric'}, {'size',[128 128]});
        end

        function test_error
            try
                SinusoidalPattern_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
