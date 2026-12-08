%% DNN Image Classification
%
% Classify an image with an ONNX image-classification network.
%
% OpenCV 5 removed the Caffe/TensorFlow/Torch/Darknet importers, so this sample
% uses ONNX versions of the models from the ONNX model zoo.
%
% * <https://github.com/onnx/models/tree/main/validated/vision/classification AlexNet, GoogLeNet, ResNet, SqueezeNet, ...>
%
% Sources:
%
% * <https://github.com/opencv/opencv/blob/5.x/samples/dnn/classification.py>
%

function dnn_image_classification_demo(im, name, crop)
    % input image (BGR channel order)
    if nargin < 1 || isempty(im)
        im = fullfile(mexopencv.root(), 'test', 'space_shuttle.jpg');
    end
    img = cv.imread(im, 'Color',true, 'FlipChannels',false);

    % import pretrained model
    if nargin < 2, name = 'GoogLeNet'; end
    fprintf('Load model...   '); tic;
    switch lower(name)
        case 'googlenet'
            [net, labels, blobOpts, std] = GoogLeNet();
        case 'squeezenet'
            [net, labels, blobOpts, std] = SqueezeNet();
        case 'resnet'
            [net, labels, blobOpts, std] = ResNet();
        otherwise
            error('Unrecognized model %s', name)
    end
    toc;
    assert(~net.empty(), 'Failed to read network %s', name);

    % feed image to network
    if nargin < 3, crop = true; end
    blobOpts = ['Crop',crop, blobOpts];
    blob = cv.Net.blobFromImages(img, blobOpts{:});
    % per-channel standard-deviation normalization (needed by ResNet)
    if ~isempty(std)
        blob = bsxfun(@rdivide, blob, reshape(std, 1, 3, 1, 1));
    end
    net.setInput(blob);

    % run forward pass
    fprintf('Forward pass... '); tic;
    prob = net.forward();  % 1-by-nclasses-by-1-by-1
    toc;

    % some ONNX models output logits; normalize them to probabilities
    if max(prob(:)) > 1
        prob = exp(prob - max(prob(:)));
        prob = prob / sum(prob(:));
    end

    % prepare output image
    out = flip(img, 3);  % BGR to RGB

    % prediction: image classification and top-5 predictions
    [~,ord] = sort(prob, 'descend');
    disp('Top-5 predictions:')
    for i=1:5
        fprintf('%6.2f%% = %s\n', prob(ord(i))*100, labels{ord(i)});
    end
    imshow(out), title('Image Classification')
    xlabel(labels{ord(1)})
end

% --- Helper functions ---

function fname = get_dnn_file(name, url, filename)
    %GET_DNN_FILE  Path to a model file, downloading it if missing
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

% --- Pretrained models ---

function [net, labels, blobOpts, std] = GoogLeNet()
    %GOOGLENET  GoogLeNet [ONNX]
    model = get_dnn_file('GoogLeNet', ...
        'https://github.com/onnx/models/raw/69c5d3751dda5349fd3fc53f525395d180420c07/vision/classification/inception_and_googlenet/googlenet/model/googlenet-8.onnx', ...
        'googlenet-8.onnx');
    labelsFile = get_dnn_file('GoogLeNet', ...
        'https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/dnn/classification_classes_ILSVRC2012.txt', ...
        'classification_classes_ILSVRC2012.txt');
    net = cv.Net('ONNX', model);
    labels = readLabels(labelsFile);
    blobOpts = {'SwapRB',false, 'Size',[224 224], 'Mean',[103.939 116.779 123.675]};
    std = [];
end

function [net, labels, blobOpts, std] = SqueezeNet()
    %SQUEEZENET  SqueezeNet v1.1 [ONNX]
    model = get_dnn_file('SqueezeNet', ...
        'https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx', ...
        'squeezenet1.1-7.onnx');
    labelsFile = get_dnn_file('SqueezeNet', ...
        'https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/dnn/classification_classes_ILSVRC2012.txt', ...
        'classification_classes_ILSVRC2012.txt');
    net = cv.Net('ONNX', model);
    labels = readLabels(labelsFile);
    blobOpts = {'SwapRB',true, 'Size',[224 224], ...
        'Mean',[0.485 0.456 0.406], 'ScaleFactor',0.003921};
    std = [];
end

function [net, labels, blobOpts, std] = ResNet()
    %RESNET  ResNet-50 v2 [ONNX]
    model = get_dnn_file('ResNet', ...
        'https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet50-v2-7.onnx', ...
        'resnet50-v2-7.onnx');
    labelsFile = get_dnn_file('ResNet', ...
        'https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/dnn/classification_classes_ILSVRC2012.txt', ...
        'classification_classes_ILSVRC2012.txt');
    net = cv.Net('ONNX', model);
    labels = readLabels(labelsFile);
    blobOpts = {'SwapRB',true, 'Size',[224 224], 'Mean',[123.675 116.28 103.53]};
    std = [58.395 57.12 57.375];
end