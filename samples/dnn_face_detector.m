%% DNN: Face Detection (YuNet)
% Face detector based on the YuNet ONNX model (DNN-based, lightweight face
% detection with five facial landmarks).
%
% OpenCV 5 provides cv.FaceDetectorYN (YuNet) as the replacement for the old
% Caffe ResNet-10 SSD face detector.
%
% Sources:
%
% * <https://github.com/opencv/opencv_zoo/tree/master/models/face_detection_yunet>
% * <https://github.com/opencv/opencv/blob/5.x/samples/dnn/face_detect.cpp>
%

function dnn_face_detector(im, confThreshold)
    % input image (BGR channel order)
    if nargin < 1 || isempty(im)
        im = fullfile(mexopencv.root(), 'test', 'lena.jpg');
    end
    img = cv.imread(im, 'Color',true, 'FlipChannels',false);
    if nargin < 2, confThreshold = 0.5; end

    % import network
    model = get_dnn_file('Face', ...
        'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', ...
        'face_detection_yunet_2023mar.onnx');
    inputSize = [320 320];
    detector = cv.FaceDetectorYN(model, [], inputSize, confThreshold);
    assert(isa(detector, 'cv.FaceDetectorYN'));

    % detect faces (input image must match the network input size)
    frame = cv.resize(img, inputSize);
    [faces, n] = detector.detect(frame);
    fprintf('%d faces detected\n', n);

    % draw detections + facial landmarks
    for i=1:n
        f = faces(i,:);
        box = f(1:4);
        frame = cv.rectangle(frame, box, 'Color',[0 255 0], 'Thickness',2);
        lm = reshape(f(5:14), 2, [])';  % 5 landmarks (x,y)
        for k=1:size(lm,1)
            frame = cv.circle(frame, lm(k,:), 2, 'Color',[0 0 255], 'Thickness',-1);
        end
        frame = cv.putText(frame, sprintf('conf = %3.0f%%', f(15)*100), ...
            box(1:2) - [0 4], 'Color',[255 0 0], 'FontScale',0.5);
    end

    imshow(flip(frame,3)), title('Face Detection')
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