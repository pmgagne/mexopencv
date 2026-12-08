classdef TestRapid
    %TestRapid

    methods (Static)
        function [pts3d, tris] = model()
            pts3d = single([-0.5 -0.5 0; 0.5 -0.5 0; 0.5 0.5 0; -0.5 0.5 0;
                            -0.5 -0.5 1; 0.5 -0.5 1; 0.5 0.5 1; -0.5 0.5 1]);
            tris = int32([0 1 2; 0 2 3; 4 5 6; 4 6 7; 0 1 5; 0 5 4;
                          1 2 6; 1 6 5; 2 3 7; 2 7 6; 3 0 4; 3 4 7]);
        end
    end

    methods (Static)
        function test_create
            [pts3d, tris] = TestRapid.model();
            for t = {'Rapid', 'OLSTracker', 'GOSTracker'}
                tr = cv.(t{1})(pts3d, tris);
                assert(isa(tr, 'cv.RapidBase'));
                tr.clearState();
            end
        end

        function test_params
            [pts3d, tris] = TestRapid.model();
            tr = cv.OLSTracker(pts3d, tris, 8, 10);
            assert(isa(tr, 'cv.OLSTracker'));
            tr = cv.GOSTracker(pts3d, tris, 4, 10);
            assert(isa(tr, 'cv.GOSTracker'));
        end

        function test_error
            try
                Rapid_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end