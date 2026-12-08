classdef TestFaceRecognizerSF
    %TestFaceRecognizerSF

    methods (Static)
        function model = get_model()
            model = fullfile(mexopencv.root(), 'test', 'dnn', 'Face', ...
                'face_recognition_sface_2021dec.onnx');
            if exist(model, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
        end
    end

    methods (Static)
        function test_1
            rec = cv.FaceRecognizerSF(TestFaceRecognizerSF.get_model(), []);
            assert(isa(rec, 'cv.FaceRecognizerSF'));
            % use a face crop directly (112x112) as the aligned image
            img = cv.resize(cv.imread(fullfile(mexopencv.root(), 'test', 'lena.jpg')), [112 112]);
            feat = rec.feature(img);
            validateattributes(feat, {'single'}, {'numel',128});
            % a face compared to itself has cosine similarity ~1
            score = rec.match(feat, feat, 0);
            assert(abs(score - 1) < 1e-3);
        end

        function test_align
            det = [];
            detModel = fullfile(mexopencv.root(), 'test', 'dnn', 'Face', ...
                'face_detection_yunet_2023mar.onnx');
            if exist(detModel, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
            rec = cv.FaceRecognizerSF(TestFaceRecognizerSF.get_model(), []);
            det = cv.FaceDetectorYN(detModel, [], [320 320], 0.5);
            img = cv.resize(cv.imread(fullfile(mexopencv.root(), 'test', 'lena.jpg')), [320 320]);
            [faces, n] = det.detect(img);
            assert(n >= 1);
            aligned = rec.alignCrop(img, faces(1,1:4));
            validateattributes(aligned, {'uint8'}, {'size',[112 112 3]});
        end

        function test_error
            try
                FaceRecognizerSF_();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
