%% DNN: Face Recognition (SFace)
% Compare two faces with the SFace ONNX model: detect (YuNet), align and crop,
% extract a 128-D feature, and compute the cosine distance between them.
%
% OpenCV 5 provides cv.FaceDetectorYN (YuNet) and cv.FaceRecognizerSF (SFace)
% as the replacement for the old Caffe/Torch face pipelines.
%
% Sources:
%
% * <https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface>
% * <https://github.com/opencv/opencv/blob/5.x/samples/dnn/face_detect.cpp>
%

function dnn_face_recognition(im1, im2)
    if nargin < 1 || isempty(im1)
        im1 = fullfile(mexopencv.root(), 'test', 'lena.jpg');
    end
    if nargin < 2 || isempty(im2)
        im2 = im1;
    end

    % import networks
    detModel = get_dnn_file('Face', ...
        'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', ...
        'face_detection_yunet_2023mar.onnx');
    recModel = get_dnn_file('Face', ...
        'https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx', ...
        'face_recognition_sface_2021dec.onnx');

    detector = cv.FaceDetectorYN(detModel, [], [320 320], 0.5);
    recognizer = cv.FaceRecognizerSF(recModel, []);
    assert(isa(detector, 'cv.FaceDetectorYN'));
    assert(isa(recognizer, 'cv.FaceRecognizerSF'));

    % detect + align + crop + feature for each image
    [feat1, crop1, n1] = faceFeature(detector, recognizer, im1);
    [feat2, crop2, n2] = faceFeature(detector, recognizer, im2);
    assert(n1 > 0 && n2 > 0, 'No face detected in one of the images');

    % compare the two faces (cosine similarity: higher = more similar)
    score = recognizer.match(feat1, feat2, 0);
    fprintf('Cosine similarity: %.4f\n', score);
    if score > 0.363
        fprintf('=> same identity (SFace threshold 0.363)\n');
    else
        fprintf('=> different identities\n');
    end

    % show the aligned faces
    subplot(1,2,1), imshow(flip(crop1,3)), title('face 1')
    subplot(1,2,2), imshow(flip(crop2,3)), title('face 2')
end

% --- Helper functions ---

function fname = get_dnn_file(name, url, filename)
    dirDNN = fullfile(mexopencv.root(), 'test', 'dnn', name);
    if ~isdir(dirDNN), mkdir(dirDNN); end
    fname = fullfile(dirDNN, filename);
    if exist(fname, 'file') ~= 2
        disp(['Downloading ' filename ' ...']);
        urlwrite(url, fname);
    end
end

function [feat, crop, n] = faceFeature(detector, recognizer, im)
    img = cv.imread(im, 'Color',true, 'FlipChannels',false);
    detector.setInputSize([size(img,2) size(img,1)]);
    [faces, n] = detector.detect(img);
    if n < 1 || isempty(faces)
        feat = []; crop = [];
        return;
    end
    faceBox = faces(1,1:4);
    crop = recognizer.alignCrop(img, faceBox);
    feat = recognizer.feature(crop);
end