%% Deep Neural Network with ONNX GoogLeNet
% Load an ONNX model and classify an image.
%
% This tutorial demonstrates the DNN module for image classification by using
% the GoogLeNet network from the ONNX model zoo.
%
% OpenCV 5 removed the Caffe/TensorFlow/Torch/Darknet importers; only ONNX,
% TFLite and Intel OpenVINO IR models can be loaded. This sample therefore uses
% an ONNX version of GoogLeNet.
%
% Sources:
%
% * <https://github.com/onnx/models/tree/main/validated/vision/classification/inception_and_googlenet>
% * <https://docs.opencv.org/master/d5/de7/tutorial_dnn_googlenet.html>
%

%% GoogLeNet (ONNX)
% First, we download the GoogLeNet model file and the ImageNet class labels:
%
% * |googlenet-8.onnx|
% * |classification_classes_ILSVRC2012.txt|
%
dirDNN = fullfile(mexopencv.root(), 'test', 'dnn', 'GoogLeNet');
modelLabels = fullfile(dirDNN, 'classification_classes_ILSVRC2012.txt');
modelBin = fullfile(dirDNN, 'googlenet-8.onnx');  % 28 MB file
files = {modelLabels, modelBin};
urls = {
    'https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/dnn/classification_classes_ILSVRC2012.txt';
    'https://github.com/onnx/models/raw/69c5d3751dda5349fd3fc53f525395d180420c07/vision/classification/inception_and_googlenet/googlenet/model/googlenet-8.onnx';
};
if ~isdir(dirDNN), mkdir(dirDNN); end
for i=1:numel(files)
    if exist(files{i}, 'file') ~= 2
        disp('Downloading...')
        urlwrite(urls{i}, files{i});
    end
end

%% Load class labels
if ~mexopencv.isOctave()
    fid = fopen(modelLabels, 'rt');
    C = textscan(fid, '%s', 'Delimiter','\n');
    fclose(fid);
    labels = C{1};
else
    %HACK: textscan is buggy and unreliable in Octave!
    labels = textread(modelLabels, '%s', 'Delimiter','\n');
end
fprintf('%d classes\n', numel(labels));

%% Create and initialize network from ONNX model
net = cv.Net('ONNX', modelBin);
assert(~net.empty(), 'Cant load network');

%% Prepare blob from input image
% Read input image (BGR channel order)
img = cv.imread(fullfile(mexopencv.root(), 'test', 'space_shuttle.jpg'), ...
    'Color',true, 'FlipChannels',false);

%%
% We resize and convert the image to a 4-dimensional blob (so-called batch)
% with 1x3x224x224 shape, because GoogLeNet accepts only 224x224 BGR-images.
% GoogLeNet was trained with the per-channel mean subtracted.
blob = cv.Net.blobFromImages(img, ...
    'Size',[224 224], 'Mean',[103.939 116.779 123.675], 'SwapRB',false);

%% Set the network input
net.setInput(blob);

%% Make forward pass and compute output
tic
p = net.forward();  % 1x1000 vector
toc

%% Gather output of "prob" layer
% We determine the best class by taking the output of the last layer, which
% contains probabilities for each of the 1000 ILSVRC2012 image classes, and
% finding the index of the element with maximal value.
[~,ord] = sort(p, 'descend');  % ordered by maximum probability

%% Show predictions
if ~mexopencv.isOctave()
    %HACK: TABLE not implemented in Octave
    t = table(cellstr(labels(:)), p(:), 'VariableNames',{'Label','Probability'});
    t = sortrows(t, 'Probability', 'descend');
    disp('Top 5 predictions');
    disp(t(1:5,:));
else
    disp('Top 5 predictions:')
    for i=1:5
        fprintf('%6.2f%% = %s\n', p(ord(i))*100, labels{ord(i)});
    end
end

subplot(3,1,1:2), imshow(flip(img,3))
title('space_shuttle.jpg', 'Interpreter','none')
subplot(3,1,3), barh(1:5, p(ord(1:5))*100)
set(gca, 'YTickLabel',labels(ord(1:5)), 'YDir','reverse')
axis([0 100 0 6]), grid on
title('Top-5 Predictions'), xlabel('Probability (%)')

