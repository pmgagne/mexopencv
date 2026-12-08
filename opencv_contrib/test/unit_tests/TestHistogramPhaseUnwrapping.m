classdef TestHistogramPhaseUnwrapping
    %TestHistogramPhaseUnwrapping

    methods (Static)
        function test_1
            p = struct('width',32, 'height',32, 'histThresh',3e4, ...
                'nbrOfSmallBins',10, 'nbrOfLargeBins',5);
            hu = cv.HistogramPhaseUnwrapping(p);
            assert(isa(hu, 'cv.HistogramPhaseUnwrapping'));
            wrapped = single(2*pi*rand(32, 32) - pi);
            unw = hu.unwrapPhaseMap(wrapped);
            validateattributes(unw, {'single'}, {'size',[32 32]});
            rm = hu.getInverseReliabilityMap();
            validateattributes(rm, {'single'}, {'size',[32 32]});
        end

        function test_default
            hu = cv.HistogramPhaseUnwrapping();
            assert(isa(hu, 'cv.HistogramPhaseUnwrapping'));
        end

        function test_error
            try
                HistogramPhaseUnwrapping_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
