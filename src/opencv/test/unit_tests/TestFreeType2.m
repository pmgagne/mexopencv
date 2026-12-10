classdef TestFreeType2
    %TestFreeType2

    methods (Static)
        function f = find_font()
            candidates = { ...
                '/System/Library/Fonts/Supplemental/Arial.ttf', ...
                '/System/Library/Fonts/Helvetica.ttc', ...
                '/Library/Fonts/Arial.ttf', ...
                '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', ...
                '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', ...
                'C:\Windows\Fonts\arial.ttf'};
            f = '';
            for i=1:numel(candidates)
                if exist(candidates{i}, 'file') == 2
                    f = candidates{i};
                    return;
                end
            end
        end

        function test_1
            f = TestFreeType2.find_font();
            if isempty(f)
                error('mexopencv:testskip', 'missing data');
            end
            ft = cv.FreeType2();
            assert(isa(ft, 'cv.FreeType2'));
            ft.loadFontData(f, 0);
            [sz, baseLine] = ft.getTextSize('Hello', 30, -1);
            validateattributes(sz, {'numeric'}, {'numel',2});
            validateattributes(baseLine, {'numeric'}, {'scalar'});
            img = uint8(zeros(80, 300, 3));
            img = ft.putText(img, 'Hello', [10 50], 30, [255 255 255]);
            validateattributes(img, {'uint8'}, {'size',[80 300 3]});
            assert(nnz(img) > 0);
        end

        function test_error
            try
                FreeType2_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end
end
