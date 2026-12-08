classdef TestICP
    %TestICP

    methods (Static)
        function test_1
            src = single([rand(100,3); rand(100,3)+1]);
            R = [1 0 0; 0 1 0; 0 0 1];
            t = [0.1 0.05 -0.02];
            dst = src*R' + repmat(t, size(src,1), 1);
            icp = cv.ICP(20);
            assert(isa(icp, 'cv.ICP'));
            [retval, residual, pose] = icp.registerModelToScene(src, dst);
            validateattributes(retval, {'numeric'}, {'scalar'});
            validateattributes(residual, {'double'}, {'scalar'});
            validateattributes(pose, {'double'}, {'size',[4 4]});
        end

        function test_error
            try
                ICP_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
