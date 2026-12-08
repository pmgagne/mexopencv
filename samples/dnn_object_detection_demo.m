%% DNN Object Detection
%
% This sample uses DNN to detect objects on an image (produces bounding boxes
% and class labels).
%
% OpenCV 5 removed the Caffe/TensorFlow/Darknet importers, so this sample uses
% an ONNX YOLOv4-tiny model (COCO classes) from the OpenCV model zoo.
%
% Sources:
%
% * <https://github.com/opencv/opencv/blob/5.x/samples/dnn/object_detection.py>
% * <https://github.com/AlexeyAB/darknet>
%

function dnn_object_detection_demo(im, name, crop, min_conf)
    % input image (BGR channel order)
    if nargin < 1 || isempty(im)
        im = fullfile(mexopencv.root(), 'test', 'cat.jpg');
    end
    img = cv.imread(im, 'Color',true, 'FlipChannels',false);

    % import pretrained model
    if nargin < 2, name = 'yolo'; end
    fprintf('Load model...   '); tic;
    switch lower(name)
        case 'yolo'
            [net, labels, blobOpts] = YOLO();
        otherwise
            error('Unrecognized model %s', name)
    end
    toc;
    assert(~net.empty(), 'Failed to read network %s', name);

    % feed image to network
    if nargin < 3, crop = false; end
    blobOpts = ['Crop',crop, blobOpts];
    blob = cv.Net.blobFromImages(img, blobOpts{:});
    net.setInput(blob);

    % run forward pass
    fprintf('Forward pass... '); tic;
    outs = net.forward(net.getUnconnectedOutLayersNames());
    toc;

    % process output
    if nargin < 4, min_conf = 0.3; end
    detections = processYOLO(outs, size(img), labels, min_conf);

    % draw results
    out = img;
    for i=1:numel(detections)
        d = detections(i);
        switch mod(d.classId, 3)
            case 0, clr = [255 0 0];
            case 1, clr = [0 255 0];
            otherwise, clr = [0 0 255];
        end
        out = cv.rectangle(out, d.rect, 'Color',clr, 'Thickness',2);
        str = sprintf('%s %.2f', d.label, d.confidence);
        out = cv.putText(out, str, d.rect(1:2)-[0 6], ...
            'Color',clr, 'FontScale',0.6, 'Thickness',2);
    end
    imshow(flip(out,3)), title('Object Detection')
    for i=1:numel(detections)
        fprintf('%6.2f%% = %s\n', detections(i).confidence*100, detections(i).label);
    end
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

function labels = readLabels(labelsFile)
    if ~mexopencv.isOctave()
        fid = fopen(labelsFile, 'rt');
        C = textscan(fid, '%s', 'Delimiter','\n');
        fclose(fid);
        labels = C{1};
    else
        %HACK: textscan is buggy and unreliable in Octave!
        labels = textread(labelsFile, '%s', 'Delimiter','\n');
    end
end

function detections = processYOLO(outs, isz, labels, min_conf)
    %PROCESSYOLO  Process YOLOv4 OMXN output (`boxes` + `confs`)
    W = isz(2); H = isz(1);
    boxes = reshape(outs{1}, [], 4);             % Nx4 normalized [x1,y1,x2,y2]
    confs = reshape(outs{2}, size(boxes,1), []); % NxC class scores
    [conf, cls] = max(confs, [], 2);
    idx = find(conf >= min_conf);

    detections = struct('rect',{}, 'confidence',{}, 'classId',{}, 'label',{});
    if isempty(idx), return; end

    b = boxes(idx,:);
    rects = [b(:,1)*W, b(:,2)*H, (b(:,3)-b(:,1))*W, (b(:,4)-b(:,2))*H];
    scores = conf(idx);
    % non-maximum suppression (returns 0-based indices)
    keep = cv.Net.NMSBoxes(rects, scores, min_conf, 0.4);
    for k = 1:numel(keep)
        j = keep(k) + 1;
        rect = rects(j,:);
        rect([1 3]) = min(max(rect([1 3]), 1), W);
        rect([2 4]) = min(max(rect([2 4]), 1), H);
        rect(3:4) = rect(3:4) - rect(1:2);
        c = cls(idx(j));
        detections(end+1) = struct('rect', rect, 'confidence', scores(j), ...
            'classId', c, 'label', labels{min(c, numel(labels))});
    end
end

% --- Pretrained models ---

function [net, labels, blobOpts] = YOLO()
    %YOLO  YOLOv4-tiny [ONNX], COCO classes
    model = get_dnn_file('YOLO', ...
        'https://huggingface.co/opencv/opencv_contribution/resolve/main/yolov4/yolov4-tiny.onnx', ...
        'yolov4-tiny.onnx');
    labelsFile = get_dnn_file('YOLO', ...
        'https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/dnn/object_detection_classes_yolo.txt', ...
        'object_detection_classes_yolo.txt');
    net = cv.Net('ONNX', model);
    labels = readLabels(labelsFile);
    blobOpts = {'SwapRB',true, 'Size',[416 416], 'ScaleFactor',1/255, 'Mean',[0 0 0]};
end