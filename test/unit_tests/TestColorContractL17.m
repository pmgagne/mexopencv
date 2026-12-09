classdef TestColorContractL17
    %TestColorContractL17  RGB drawing contract, intensity docs and options

    methods (Static)
        function test_symbolic_rgb_matches_numeric
            img = zeros(20, 20, 3, 'uint8');
            a = cv.line(img, [2 2], [18 18], 'Color','r', 'Thickness',3);
            b = cv.line(img, [2 2], [18 18], 'Color',[255 0 0], 'Thickness',3);
            assert(isequal(a, b));

            px = squeeze(a(10,10,:))';
            assert(isequal(px, [255 0 0]));
        end

        function test_blue_and_green
            img = zeros(11, 11, 3, 'uint8');

            out = cv.circle(img, [5 5], 2, 'Color','b', 'Thickness',-1);
            px = squeeze(out(5,5,:))';
            assert(isequal(px, [0 0 255]));

            out = cv.circle(img, [5 5], 2, 'Color','g', 'Thickness',-1);
            px = squeeze(out(5,5,:))';
            assert(isequal(px, [0 255 0]));
        end

        function test_numeric_colors_unchanged
            img = zeros(8, 8, 3, 'uint8');
            c = [10 20 30];
            out = cv.rectangle(img, [1 1 5 5], 'Color',c, ...
                'Thickness',-1);
            px = squeeze(out(3,3,:))';
            assert(isequal(double(px), c));
        end

        function test_float_contract
            img = zeros(8, 8, 3, 'single');
            c = single([0.5 0.25 0.75]);
            out = cv.line(img, [1 1], [6 6], 'Color',c, 'Thickness',3);
            validateattributes(out, {'single'}, {'size',size(img)});
            px = squeeze(out(4,4,:))';
            assert(max(abs(px - c)) < 1e-6);
        end

        function test_png_roundtrip_no_double_inversion
            img = zeros(15, 15, 3, 'uint8');
            img = cv.line(img, [2 2], [12 12], 'Color','r', ...
                'Thickness',3);

            buf = cv.imencode('.png', img);
            out = cv.imdecode(buf, 'Unchanged', true);
            assert(isequal(out, img));

            px = squeeze(out(7,7,:))';
            assert(px(1) > 200 && px(2) < 50 && px(3) < 50);
        end

        function test_imread_returns_rgb
            img = zeros(10, 10, 3, 'uint8');
            img(:,:,1) = 255;  % red in MATLAB/RGB order
            fname = [tempname() '.png'];
            cleanObj = onCleanup(@() delete(fname));

            cv.imwrite(fname, img);
            out = cv.imread(fname);
            assert(isequal(out, img));
            px = squeeze(out(5,5,:))';
            assert(isequal(px, [255 0 0]));
        end

        function test_missing_mask_rejected
            X = single(rand(10, 2));
            Y = single(rand(10, 1));
            try
                cv.SVM().train(X, Y, 'Data', ...
                    {'MissingMask', true(10,1)});
            catch e
                assert(strcmp(e.identifier, 'mexopencv:error'));
                assert(~isempty(strfind(e.message, 'MissingMask')));
                return;
            end
            error('UnitTest:Fail', 'MissingMask should be rejected');
        end

        function test_help_documents_contract
            h = help('cv.imread');
            assert(~isempty(strfind(h, 'Intensity range')));
            assert(~isempty(strfind(h, 'RGB')));

            h = help('cv.SVM.train');
            assert(~isempty(strfind(h, 'MissingMask')));
            assert(~isempty(strfind(h, 'Not supported')));

            h = help('cv.line');
            assert(~isempty(h));
        end
    end
end