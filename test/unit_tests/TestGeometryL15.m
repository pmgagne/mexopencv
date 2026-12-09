classdef TestGeometryL15
    %TestGeometryL15  Geometric N-by-C layouts, Moments and DMatch schemas

    methods (Static)
        function test_rect_vector_layout
            R = [0 0 10 20; 5 5 2 3; -1 2 4 4];

            out = cv.Rect.tl(R);
            validateattributes(out, {'double'}, {'size',[3 2]});
            assert(isequal(out, R(:,1:2)));

            out = cv.Rect.br(R);
            validateattributes(out, {'double'}, {'size',[3 2]});
            assert(isequal(out, R(:,1:2) + R(:,3:4)));

            out = cv.Rect.size(R);
            validateattributes(out, {'double'}, {'size',[3 2]});
            assert(isequal(out, R(:,3:4)));

            out = cv.Rect.from2points(R(:,1:2), R(:,1:2) + R(:,3:4));
            validateattributes(out, {'double'}, {'size',[3 4]});
            assert(isequal(out, R));

            out = cv.Rect.adjustPosition(R, [1 2]);
            validateattributes(out, {'double'}, {'size',[3 4]});
            assert(isequal(out, R + [1 2 0 0]));

            out = cv.Rect.adjustSize(R, [1 2]);
            validateattributes(out, {'double'}, {'size',[3 4]});
            assert(isequal(out, R + [0 0 1 2]));

            out = cv.Rect.intersect(R, R + 1);
            validateattributes(out, {'double'}, {'size',[3 4]});

            out = cv.Rect.union(R, R + 1);
            validateattributes(out, {'double'}, {'size',[3 4]});
        end

        function test_rotatedrect_vector_layout
            rr = struct('center', {[10 10], [20 20], [5 5]}, ...
                'size', {[10 10], [4 8], [2 2]}, ...
                'angle', {0, 30, 45});

            out = cv.RotatedRect.boundingRect(rr);
            validateattributes(out, {'int32'}, {'size',[3 4]});

            out = cv.RotatedRect.boundingRect2f(rr);
            validateattributes(out, {'single'}, {'size',[3 4]});

            pts = cv.RotatedRect.points(rr);
            validateattributes(pts, {'cell'}, {'size',[1 3]});
            for i = 1:numel(pts)
                validateattributes(pts{i}, {'single'}, {'size',[4 2]});
            end
        end

        function test_moments_roundtrip_asymmetric
            bw = false(5, 7);
            bw(1:2, 1:3) = true;
            bw(4, 5) = true;
            bw(2, 6) = true;
            mo = cv.moments(bw, 'BinaryImage', true);

            assert(mo.m21 ~= mo.m12);  % asymmetric shape
            hu = cv.HuMoments(mo);
            expected = TestGeometryL15.hu_from_moments(mo);
            validateattributes(hu, {'double'}, {'size',[1 7]});
            assert(max(abs(hu(:) - expected(:))) < 1e-9);
        end

        function test_dmatch_scalar_schema
            r = cv.test.runMxArrayHarness('Mode', 'safe', 'Verbosity', 0);
            names = {r.Name};
            idx = find(strcmp(names, 'dmatch_schema'), 1);
            assert(~isempty(idx));
            assert(r(idx).Passed);
        end
    end

    methods (Static, Access = private)
        function hu = hu_from_moments(mo)
            m00 = mo.m00; m10 = mo.m10; m01 = mo.m01;
            m20 = mo.m20; m11 = mo.m11; m02 = mo.m02;
            m30 = mo.m30; m21 = mo.m21; m12 = mo.m12; m03 = mo.m03;

            if abs(m00) > eps
                inv_m00 = 1 / m00;
                cx = m10 * inv_m00;
                cy = m01 * inv_m00;
            else
                inv_m00 = 0;
                cx = 0;
                cy = 0;
            end

            mu20 = m20 - m10 * cx;
            mu11 = m11 - m10 * cy;
            mu02 = m02 - m01 * cy;
            mu30 = m30 - cx * (3 * mu20 + cx * m10);
            mu21 = m21 - cx * (2 * mu11 + cx * m01) - cy * mu20;
            mu12 = m12 - cy * (2 * mu11 + cy * m10) - cx * mu02;
            mu03 = m03 - cy * (3 * mu02 + cy * m01);

            inv_sqrt_m00 = sqrt(abs(inv_m00));
            s2 = inv_m00 * inv_m00;
            s3 = s2 * inv_sqrt_m00;
            nu20 = mu20 * s2; nu11 = mu11 * s2; nu02 = mu02 * s2;
            nu30 = mu30 * s3; nu21 = mu21 * s3;
            nu12 = mu12 * s3; nu03 = mu03 * s3;

            t0 = nu30 + nu12;
            t1 = nu21 + nu03;
            q0 = t0 * t0;
            q1 = t1 * t1;
            n4 = 4 * nu11;
            s = nu20 + nu02;
            d = nu20 - nu02;

            hu = zeros(1, 7);
            hu(1) = s;
            hu(2) = d * d + n4 * nu11;
            hu(4) = q0 + q1;
            hu(6) = d * (q0 - q1) + n4 * t0 * t1;

            t0 = t0 * (q0 - 3 * q1);
            t1 = t1 * (3 * q0 - q1);
            q0 = nu30 - 3 * nu12;
            q1 = 3 * nu21 - nu03;
            hu(3) = q0 * q0 + q1 * q1;
            hu(5) = q0 * t0 + q1 * t1;
            hu(7) = q1 * t0 - q0 * t1;
        end
    end
end