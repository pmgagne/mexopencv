classdef TestQuasiDenseStereo
    %TestQuasiDenseStereo

    methods (Static)
        function test_1
            qds = cv.QuasiDenseStereo([64 48]);
            assert(isa(qds, 'cv.QuasiDenseStereo'));
            L = uint8(rand(48, 64));
            R = uint8(rand(48, 64));
            qds.process(L, R);
            sm = qds.getSparseMatches();
            assert(isstruct(sm));
            dm = qds.getDenseMatches();
            assert(isstruct(dm));
            d = qds.getDisparity();
            validateattributes(d, {'single'}, {'size',[48 64]});
            p = qds.getMatch(10, 10);
            validateattributes(p, {'numeric'}, {'numel',2});
        end

        function test_save_load
            qds = cv.QuasiDenseStereo([32 32]);
            f = [tempname() '.yml'];
            c = onCleanup(@() delete(f));
            qds.saveParameters(f);
            assert(exist(f, 'file') == 2);
            qds.loadParameters(f);
        end

        function test_error
            try
                QuasiDenseStereo_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
