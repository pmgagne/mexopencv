classdef TestConversionL21
    %TestConversionL21  Direct 2-D/3-D conversion equivalence

    methods (Static)
        function test_2d_shapes_and_values
            A = reshape(uint8(mod(0:23, 256)), 4, 6);
            B = TestConversionL21.rt(A);
            assert(isa(B, 'uint8'));
            assert(isequal(size(B), [4 6]));
            assert(isequal(B, A));

            A = single(reshape(mod(0:59, 256), 5, 4, 3));
            B = TestConversionL21.rt(A);
            assert(isa(B, 'single'));
            assert(isequal(size(B), size(A)));
            assert(isequal(B, A));
        end

        function test_tensor_dims
            T3 = reshape(single(1:60), 3, 4, 5);
            B = TestConversionL21.rt(T3);
            assert(isequal(size(B), [3 4 5]));
            assert(isequal(B, T3));

            T4 = reshape(uint8(mod(1:120, 256)), 2, 3, 4, 5);
            B = TestConversionL21.rt(T4);
            assert(isequal(size(B), [2 3 4 5]));
            assert(isequal(B, T4));
        end

        function test_roi_and_strides
            A = uint8(reshape(mod(0:6*8*3-1, 256), 6, 8, 3));
            R = A(2:5, 3:7, :);
            B = TestConversionL21.rt(R);
            assert(isequal(size(B), size(R)));
            assert(isequal(B, R));
        end

        function test_depth_conversion
            A = uint8([0 100 200 255]);
            B = testMxArray1_('roundtrip_depth', A, 6);  % CV_64F
            assert(isa(B, 'double'));
            assert(isequal(B, double(A)));

            C = testMxArray1_('roundtrip_depth', ...
                double([0.4 1.6 -2.5]), 0);  % CV_8U saturates
            assert(isa(C, 'uint8'));
            assert(isequal(C, uint8([0 2 0])));
        end

        function test_logical
            A = [0 2; -1 0];
            B = testMxArray1_('logical_roundtrip', A);
            assert(islogical(B));
            assert(isequal(B, logical([0 1; 1 0])));
        end

        function test_empty
            B = TestConversionL21.rt(zeros(0, 0));
            assert(isempty(B));
        end

        function test_generic_nd_fallback
            % 5-D goes through toMatND/permute, not the direct 2-D/3-D path.
            A = reshape(int32(1:48), 2, 3, 2, 2, 2);
            B = TestConversionL21.rt(A);
            assert(isa(B, 'int32'));
            assert(isequal(size(B), [2 3 2 2 2]));
            assert(isequal(B, A));
        end
    end

    methods (Static, Access = private)
        function B = rt(A)
            privateDir = fullfile(mexopencv.distdir(), '+cv', '+test', ...
                'private');
            addpath(privateDir);
            B = testMxArray1_('roundtrip', A);
        end
    end
end