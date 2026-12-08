classdef TestWeChatQRCode
    %TestWeChatQRCode

    methods (Static)
        function test_1
            obj = cv.WeChatQRCode();
            assert(isa(obj, 'cv.WeChatQRCode'));
            validateattributes(obj.getScaleFactor(), {'numeric'}, {'scalar'});
            obj.setScaleFactor(1.0);
            assert(abs(obj.getScaleFactor() - 1.0) < 1e-6);
        end

        function test_detect
            % blank image: no QR code should be found
            obj = cv.WeChatQRCode();
            img = uint8(zeros(80, 80, 3));
            [results, points] = obj.detectAndDecode(img);
            assert(iscell(results));
            assert(iscell(points));
            assert(isempty(results));
        end

        function test_error
            try
                cv.WeChatQRCode('/no/such/detector.onnx', '/no/such/sr.onnx');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
