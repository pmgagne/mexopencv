classdef TestBlobFromImage
    %TestBlobFromImage

    methods (Static)
        function img = testimg()
            % deterministic test image (avoids perturbing the global RNG)
            img = uint8(mod(reshape(1:(20*16*3), [20 16 3]), 256));
        end
    end

    methods (Static)
        function test_1
            img = TestBlobFromImage.testimg();
            blob = cv.blobFromImage(img, 'Size',[8 8], ...
                'ScaleFactor',1/255, 'SwapRB',true);
            validateattributes(blob, {'single'}, ...
                {'size',[1 3 8 8], 'real'});
            % single image blob matches blobFromImages
            blob2 = cv.Net.blobFromImages(img, 'Size',[8 8], ...
                'ScaleFactor',1/255, 'SwapRB',true, 'Crop',false);
            assert(isequal(blob, blob2));
        end

        function test_crop
            img = TestBlobFromImage.testimg();
            blob = cv.blobFromImage(img, 'Size',[8 8], 'Crop',true);
            validateattributes(blob, {'single'}, {'size',[1 3 8 8]});
        end

        function test_depth
            img = TestBlobFromImage.testimg();
            blob = cv.blobFromImage(img, 'Size',[8 8], 'Depth','uint8');
            validateattributes(blob, {'uint8'}, {'size',[1 3 8 8]});
        end

        function test_interp
            img = TestBlobFromImage.testimg();
            blob = cv.blobFromImage(img, 'Size',[8 8], ...
                'Interpolation','Nearest');
            validateattributes(blob, {'single'}, {'size',[1 3 8 8]});
        end

        function test_error_argnum
            try
                cv.blobFromImage();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
