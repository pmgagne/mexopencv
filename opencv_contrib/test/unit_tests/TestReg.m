classdef TestReg
    %TestReg

    methods (Static)
        function [img1, img2] = imgs()
            [X,Y] = meshgrid(1:64, 1:48);
            img1 = uint8(128 + 100*sin(X/8) + 80*cos(Y/10));
            img2 = circshift(img1, [3 2]);
        end
    end

    methods (Static)
        function test_mapper_euclid
            [img1, img2] = TestReg.imgs();
            m = cv.MapperGradEuclid();
            assert(isa(m, 'cv.Mapper'));
            map = m.calculate(img1, img2);
            assert(isa(map, 'cv.Map'));
            w = map.warp(img1);
            validateattributes(w, {'uint8'}, {'size',size(img1)});
        end

        function test_map_affine
            A = cv.MapAffine(eye(2), [1; 2]);
            assert(isa(A, 'cv.MapAffine'));
            validateattributes(A.getLinTr(), {'double'}, {'size',[2 2]});
            validateattributes(A.getShift(), {'double'}, {'size',[2 1]});
            inv = A.inverseMap();
            assert(isa(inv, 'cv.Map'));
        end

        function test_map_shift_projec
            S = cv.MapShift([3; 4]);
            assert(isa(S, 'cv.MapShift'));
            validateattributes(S.getShift(), {'double'}, {'size',[2 1]});
            P = cv.MapProjec(eye(3));
            assert(isa(P, 'cv.MapProjec'));
            validateattributes(P.getProjTr(), {'double'}, {'size',[3 3]});
            P.normalize();
        end

        function test_type_caster
            A = cv.MapAffine(eye(2), [1; 2]);
            B = cv.MapTypeCaster.toAffine(A);
            assert(isa(B, 'cv.MapAffine'));
            validateattributes(B.getShift(), {'double'}, {'size',[2 1]});
        end

        function test_mappers
            [img1, img2] = TestReg.imgs();
            for t = {'MapperGradEuclid', 'MapperGradAffine', ...
                     'MapperGradSimilar', 'MapperGradShift', 'MapperGradProj'}
                m = cv.(t{1})();
                map = m.calculate(img1, img2);
                assert(isa(map, 'cv.Map'));
            end
        end

        function test_error
            try
                Reg_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end