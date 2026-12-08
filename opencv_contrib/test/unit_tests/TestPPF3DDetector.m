classdef TestPPF3DDetector
    %TestPPF3DDetector

    methods (Static)
        function test_1
            P = single(rand(200, 3));
            d = cv.PPF3DDetector(0.05);
            assert(isa(d, 'cv.PPF3DDetector'));
            d.trainModel(P);
            r = d.match(P);
            assert(isstruct(r));
            if ~isempty(r)
                validateattributes(r(1).pose, {'double'}, {'size',[4 4]});
                validateattributes(r(1).angle, {'double'}, {'scalar'});
                validateattributes(r(1).residual, {'double'}, {'scalar'});
            end
        end

        function test_params
            d = cv.PPF3DDetector(0.05, 0.05, 30);
            assert(isa(d, 'cv.PPF3DDetector'));
        end

        function test_error
            try
                PPF3DDetector_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
