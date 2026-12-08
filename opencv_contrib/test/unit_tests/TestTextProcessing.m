classdef TestTextProcessing
    %TestTextProcessing

    methods (Static)
        function test_nm_channels
            img = uint8(rand(64, 96, 3)*255);
            ch = cv.computeNMChannels(img);
            assert(iscell(ch) && ~isempty(ch));
            validateattributes(ch{1}, {'uint8'}, {'size',[64 96]});
            ch2 = cv.computeNMChannels(img, 1);
            assert(iscell(ch2) && ~isempty(ch2));
        end

        function test_transitions_table
            vocab = 'abcdefghijklmnopqrstuvwxyz';
            lexicon = {'abc', 'def', 'ghi'};
            T = cv.createOCRHMMTransitionsTable(vocab, lexicon);
            validateattributes(T, {'numeric'}, {'size',[26 26]});
        end

        function test_swt
            im = uint8(zeros(100, 200, 3));
            im(40:60, 50:150, :) = 255;
            [r, draw, chainBBs] = cv.detectTextSWT(im, true);
            validateattributes(r, {'numeric'}, {}); assert(isempty(r) || size(r,2)==4);
            validateattributes(draw, {'uint8'}, {'size',[100 200 3]});
            validateattributes(chainBBs, {'numeric'}, {});
        end

        function test_error
            try
                cv.computeNMChannels();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end