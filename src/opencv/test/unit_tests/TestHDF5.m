classdef TestHDF5
    %TestHDF5

    methods (Static)
        function test_1
            fn = [tempname() '.h5'];
            c = onCleanup(@() delete_if_exists(fn));
            h5 = cv.HDF5(fn);
            assert(isa(h5, 'cv.HDF5'));
            A = single(reshape(1:12, [3 4]));
            h5.dscreate(3, 4, 'single', '/mydata');
            h5.dswrite(A, '/mydata');
            assert(isequal(h5.dsgetsize('/mydata'), [3 4]));
            assert(h5.dsgettype('/mydata') == 5);  % CV_32F
            B = h5.dsread('/mydata');
            assert(isequal(A, B));
            h5.close();
        end

        function test_attr_group
            fn = [tempname() '.h5'];
            c = onCleanup(@() delete_if_exists(fn));
            h5 = cv.HDF5(fn);
            h5.grcreate('/grp');
            assert(h5.hlexists('/grp'));
            h5.dscreate(2, 2, 'double', '/grp/d');
            h5.dswrite(eye(2), '/grp/d');
            assert(isequal(h5.dsread('/grp/d'), eye(2)));
            h5.close();
        end

        function test_error
            try
                HDF5_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end
end

function delete_if_exists(fn)
    if exist(fn, 'file') == 2
        delete(fn);
    end
end
