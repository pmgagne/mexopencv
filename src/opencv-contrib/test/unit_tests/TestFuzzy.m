classdef TestFuzzy
    %TestFuzzy

    methods (Static)
        function img = testimg()
            img = uint8(mod(reshape(0:4095, [64 64]) + reshape(1:64, [1 64]), 256));
        end
    end

    methods (Static)
        function test_filters
            img = TestFuzzy.testimg();
            k1 = cv.createKernel('Linear', 2, 1);
            validateattributes(k1, {'single'}, {});
            f = cv.fuzzyFilter(img, k1);
            validateattributes(f, {'single'}, {'size',[64 64]});
            mask = uint8(img > 128);
            g = cv.fuzzyInpaint(img, mask, 2, 'Linear', 'Iterative');
            validateattributes(g, {'single'}, {'size',[64 64]});
        end

        function test_ft02d
            k = cv.createKernel('Linear', 2, 1);
            m = single(rand(32, 32));
            p = cv.FT02D_process(m, k);
            validateattributes(p, {'single'}, {'size',[32 32]});
            pf = cv.FT02D_FL_process(repmat(m, [1 1 3]), 2);
            validateattributes(pf, {'numeric'}, {'size',[32 32 3]});
            pff = cv.FT02D_FL_process_float(repmat(m, [1 1 3]), 2);
            validateattributes(pff, {'single'}, {'size',[32 32 3]});
            c = cv.FT02D_components(m, k);
            validateattributes(c, {'single'}, {});
            inv = cv.FT02D_inverseFT(c, k, 32, 32);
            validateattributes(inv, {'single'}, {'size',[32 32]});
        end

        function test_ft12d
            k = cv.createKernel('Linear', 2, 1);
            m = single(rand(32, 32));
            c = cv.FT12D_components(m, k);
            validateattributes(c, {'single'}, {});
            [c00, c10, c01, comp] = cv.FT12D_polynomial(m, k);
            validateattributes(c00, {'single'}, {});
            validateattributes(c10, {'single'}, {});
            validateattributes(c01, {'single'}, {});
            validateattributes(comp, {'single'}, {});
            v = cv.FT12D_createPolynomMatrixVertical(2, 1);
            validateattributes(v, {'numeric'}, {});
            h = cv.FT12D_createPolynomMatrixHorizontal(2, 1);
            validateattributes(h, {'numeric'}, {});
        end

        function test_error
            try
                cv.createKernel('Bogus', 2, 1);
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
