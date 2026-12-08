classdef TestFaceDetectorYN
    %TestFaceDetectorYN

    methods (Static)
        function model = get_model()
            model = fullfile(mexopencv.root(), 'test', 'dnn', 'Face', ...
                'face_detection_yunet_2023mar.onnx');
            if exist(model, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
        end
    end

    methods (Static)
        function test_detect
            det = cv.FaceDetectorYN(TestFaceDetectorYN.get_model(), [], [320 320], 0.5);
            assert(isa(det, 'cv.FaceDetectorYN'));
            img = cv.resize(cv.imread(fullfile(mexopencv.root(), 'test', 'lena.jpg')), [320 320]);
            [faces, n] = det.detect(img);
            assert(n >= 1);
            validateattributes(faces, {'single'}, {'size',[n 15]});
        end

        function test_params
            det = cv.FaceDetectorYN(TestFaceDetectorYN.get_model(), [], [320 320]);
            det.setScoreThreshold(0.7);
            assert(abs(det.getScoreThreshold() - 0.7) < 1e-6);
            det.setNMSThreshold(0.4);
            det.setTopK(100);
            assert(det.getTopK() == 100);
            det.setInputSize([160 160]);
            assert(isequal(det.getInputSize(), [160 160]));
        end

        function test_error
            try
                FaceDetectorYN_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
