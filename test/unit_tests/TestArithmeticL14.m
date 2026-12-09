classdef TestArithmeticL14
    %TestArithmeticL14  Scalar/array arithmetic precision and layout

    methods (Static)
        function test_multiply_fraction
            img = uint8([2 4; 6 8]);
            out = cv.multiply(img, 0.5);
            validateattributes(out, {'double'}, {'size',size(img)});
            assert(isequal(out, [1 2; 3 4]));
            assert(isequal(cv.multiply(0.5, img), out));
        end

        function test_divide_fraction
            img = uint8([2 4; 6 8]);
            out = cv.divide(img, 2.5);
            validateattributes(out, {'double'}, {'size',size(img)});
            assert(max(abs(out(:) - double(img(:))/2.5)) < 1e-12);
        end

        function test_add_subtract_negative_scalar
            img = uint8([2 4; 6 8]);
            a = cv.add(img, -1.5);
            validateattributes(a, {'double'}, {'size',size(img)});
            assert(isequal(a, [0.5 2.5; 4.5 6.5]));

            s = cv.subtract(1.5, img);
            validateattributes(s, {'double'}, {'size',size(img)});
            assert(isequal(s, [-0.5 -2.5; -4.5 -6.5]));
            assert(isequal(cv.subtract(1.5, img), s));
        end

        function test_integer_scalar_keeps_depth
            img = uint8([2 4; 6 8]);
            out = cv.multiply(img, 2);
            validateattributes(out, {'uint8'}, {'size',size(img)});
            assert(isequal(out, uint8([4 8; 12 16])));
        end

        function test_dtype_double
            img = uint8([2 4; 6 8]);
            out = cv.add(img, 0.5, 'DType','double');
            validateattributes(out, {'double'}, {'size',size(img)});
            assert(isequal(out, [2.5 4.5; 6.5 8.5]));
        end

        function test_absdiff_fraction
            img = uint8([2 4; 6 8]);
            out = cv.absdiff(img, 0.5);
            validateattributes(out, {'double'}, {'size',size(img)});
            assert(isequal(out, [1.5 3.5; 5.5 7.5]));
        end

        function test_addweighted_fraction
            a = uint8([2 4; 6 8]);
            % scalar second operand forces precision-preserving promotion
            out = cv.addWeighted(a, 0.5, 2.5, 0.25, 0.5);
            validateattributes(out, {'double'}, {'size',size(a)});
            expected = 0.5*double(a) + 0.25*2.5 + 0.5;
            assert(max(abs(out(:) - expected(:))) < 1e-12);

            b = uint8([4 8; 12 16]);
            out = cv.addWeighted(a, 0.5, b, 0.25, 0.5, 'DType','double');
            validateattributes(out, {'double'}, {'size',size(a)});
            expected = 0.5*double(a) + 0.25*double(b) + 0.5;
            assert(max(abs(out(:) - expected(:))) < 1e-12);
        end

        function test_multichannel_one_pixel
            img = uint8(cat(3, 2, 4, 6));  % 1x1x3, total() == 1
            out = cv.multiply(img, 2);
            validateattributes(out, {'uint8'}, {'size',size(img)});
            assert(isequal(out, uint8(cat(3, 4, 8, 12))));
        end

        function test_scalar_scalar_fraction
            out = cv.multiply(uint8(2), 0.5);
            validateattributes(out, {'double'}, {'scalar'});
            assert(isequal(out, 1));
        end
    end
end