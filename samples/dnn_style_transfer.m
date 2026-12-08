%% DNN: Style Transfer
% Maps the artistic style of various pieces of artwork onto an input image.
%
% This demo runs the fast-neural-style ONNX models from the ONNX model zoo.
% It combines the content of one image with the style of another using
% convolutional neural networks.
%
% OpenCV 5 removed the Torch importer, so this sample uses the ONNX versions
% of the fast-neural-style models.
%
% Pretrained models are available representing several styles: Mosaic, Candy,
% Rain Princess, Udnie, Pointilism.
%
% References:
%
% * "Perceptual Losses for Real-Time Style Transfer and Super-Resolution".
%   Justin Johnson, Alexandre Alahi, and Li Fei-Fei. ECCV 2016.
% * "Instance Normalization: The Missing Ingredient for Fast Stylization".
%   Dmitry Ulyanov, Andrea Vedaldi, and Victor Lempitsky.
%
% Sources:
%
% * <https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style>
%

function dnn_style_transfer(im, style)
    % input image
    if nargin < 1 || isempty(im)
        im = fullfile(mexopencv.root(), 'test', 'lena.jpg');
    end
    img = cv.imread(im, 'Color',true, 'FlipChannels',false);

    % load network
    if nargin < 2, style = 'candy'; end
    [net, ref] = StyleTransfer(style);
    assert(~net.empty(), 'Cant load network');

    % feed image to network (RGB, range [0, 255], no normalization)
    blob = cv.Net.blobFromImages(img, ...
        'SwapRB',true, 'Mean',[0 0 0], 'ScaleFactor',1.0, 'Crop',false);
    net.setInput(blob);

    % run forward pass
    tic
    out = net.forward();  % 1x3xHxW
    toc

    % recover output image
    out = permute(out, [3 4 2 1]);  % HxWx3 (RGB)
    out = uint8(round(min(max(out, 0), 255)));

    % show results
    figure('Position',get(0, 'DefaultFigurePosition').*[0.5 1 2 1])
    subplot(131), imshow(flip(img, 3)), title('input')
    subplot(132), imshow(out), title('output')
    if ~isempty(ref) && exist(ref, 'file') == 2
        subplot(133), imshow(imread(ref)), title('reference')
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

% --- Pretrained models ---

function [net, ref] = StyleTransfer(style)
    %STYLETRANSFER  Fast neural style transfer models [ONNX]
    styles = {'candy', 'mosaic', 'udnie', 'rain-princess', 'pointilism'};
    style = validatestring(style, styles);

    model = get_dnn_file('StyleTransfer', ...
        ['https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/' style '-9.onnx'], ...
        [style '-9.onnx']);
    net = cv.Net('ONNX', model);

    % reference style image (available for the classic jcjohnson styles)
    refStyles = {'candy', 'mosaic', 'udnie'};
    ref = '';
    if any(strcmp(style, refStyles))
        ref = get_dnn_file('StyleTransfer', ...
            ['https://github.com/jcjohnson/fast-neural-style/raw/master/images/styles/' style '.jpg'], ...
            ['ref_' style '.jpg']);
    end
end