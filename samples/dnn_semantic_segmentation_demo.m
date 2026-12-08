%% DNN Semantic Segmentation
%
% This sample demonstrates semantic segmentation, where we label each pixel
% in the image with a category label.
%
% OpenCV 5 removed the Caffe/Torch importers, so this sample uses an ONNX
% version of FCN-ResNet50 (trained on PASCAL VOC) from the ONNX model zoo.
%
% * <https://arxiv.org/abs/1605.06211 FCN>
%
% Sources:
%
% * <https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/fcn>
% * <https://github.com/opencv/opencv/blob/5.x/samples/dnn/segmentation.py>
%

function dnn_semantic_segmentation_demo(im, name, crop)
    % input image (BGR channel order)
    if nargin < 1 || isempty(im)
        im = fullfile(mexopencv.root(), 'test', 'rgb.jpg');
    end
    img = cv.imread(im, 'Color',true, 'FlipChannels',false);

    % import pretrained model
    if nargin < 2, name = 'FCN'; end
    fprintf('Load model...   '); tic;
    switch lower(name)
        case 'fcn'
            % PASCAL VOC
            [net, labels, blobOpts] = FCN();
        otherwise
            error('Unrecognized model %s', name)
    end
    toc;
    assert(~net.empty(), 'Failed to read network %s', name);

    % feed image to network
    if nargin < 3, crop = true; end
    blobOpts = ['Crop',crop, blobOpts];
    opts = parseBlobOpts(blobOpts{:});
    blob = cv.Net.blobFromImages(img, blobOpts{:});
    net.setInput(blob);

    % run forward pass
    fprintf('Forward pass... '); tic;
    score = net.forward();  % 1-by-nclasses-by-nrows-by-ncols
    toc;

    % prepare output image
    out = outputImage(img, blob, opts);

    % pixel-wise segmentation (predict class with max score)
    score = permute(score, [3 4 2 1]);  % H-by-W-by-nclasses
    [S,L] = max(score, [], 3);

    % show count of pixels per class
    if ~mexopencv.isOctave() && mexopencv.require('stats')
        disp('Pixel Segmentation Summary:')
        tabulate({labels(L(:)).name})
    end

    % show segmentation with color-coded classes
    rgb = reshape(cat(1, labels(L(:)).color), [size(L) 3]);  % label2rgb
    out = cv.addWeighted(out, 0.3, rgb, 0.7, 0.0);
    imshow(out), title('Semantic Segmentation')
    if ~mexopencv.isOctave()
        % show label/score of current pixel in tooltips
        disp('Move data cursor over pixels to see segmentation labels')
        hDCM = datacursormode(gcf);
        set(hDCM, 'Enable','on', 'SnapToDataVertex','on', ...
            'UpdateFcn',@(~,e) {
                sprintf('Label: %s', labels(L(e.Position(2), e.Position(1))).name)
                sprintf('Score: %g', S(e.Position(2), e.Position(1)))
            });
    end

    % show legend of color-coded classes
    lgnd = createLabelsLegend(labels);
    figure, imshow(lgnd), title('Class Labels')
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

function labels = readLabelsColors(labelsFile, addBG)
    if nargin < 2, addBG = false; end
    fid = fopen(labelsFile, 'rt');
    C = textscan(fid, '%s %d %d %d', 'CollectOutput',true);
    fclose(fid);
    name = C{1};
    color = uint8(C{2});
    if addBG
        name = ['background'; name];
        color = [0 0 0; color];
    end
    id = 0:(numel(name) - 1);  % first label 0 corresponds to background
    labels = struct('id',num2cell(id(:),2), 'name',name, 'color',num2cell(color,2));
end

function opts = parseBlobOpts(varargin)
    p = inputParser();
    p.addParameter('ScaleFactor', 1.0);
    p.addParameter('Size', [0 0]);   % [w,h]
    p.addParameter('Mean', [0 0 0]); % [r,g,b]
    p.addParameter('SwapRB', true);
    p.addParameter('Crop', true);
    p.parse(varargin{:});
    opts = p.Results;
end

function img = imageFromBlob(blob, opts)
    img = permute(blob, [3 4 2 1]); % NCHW -> HWCN
    img = img / opts.ScaleFactor;
    if false && opts.SwapRB
        opts.Mean([1 3]) = opts.Mean([3 1]);
    end
    img = bsxfun(@plus, img, reshape(opts.Mean, 1, 1, []));
    img = uint8(round(img));
end

function img = cropImage(img, opts)
    % https://github.com/opencv/opencv/blob/3.3.1/modules/dnn/src/dnn.cpp#L95-L176
    imgSz = [size(img,2) size(img,1)];
    if ~isequal(imgSz, opts.Size)
        if opts.Crop
            % resize (preserving aspect-ratio) with center-cropping
            sf = max(opts.Size ./ imgSz);
            img = cv.resize(img, sf, sf);
            imgSz = [size(img,2) size(img,1)];
            r = [fix((imgSz - opts.Size)/2) opts.Size];
            img = cv.Rect.crop(img, r);
        else
            % direct resize (stretched) without cropping
            img = cv.resize(img, opts.Size);
        end
    end
end

function out = outputImage(img, blob, opts)
    % See also: cv.Net.imagesFromBlob
    if opts.Crop
        % center cropped as fed to network
        out = cropImage(img, opts);
    else
        % resized image (squashed) as fed to network
        out = imageFromBlob(blob, opts);
    end
    out = flip(out, 3);  % BGR to RGB
end

function img = createLabelsLegend(labels)
    img = cell(numel(labels),1);
    for i=1:numel(labels)
        img{i} = repmat(reshape(labels(i).color, [1 1 3]), 20, 120, 1);
        img{i} = cv.putText(img{i}, labels(i).name, [0 15], ...
            'Color',[1 1 1]*255, 'FontFace','HersheySimplex', 'FontScale',0.5);
    end
    img = cat(1, img{:});
end

% --- Pretrained models ---

function [net, labels, blobOpts] = FCN()
    %FCN  Fully Convolutional Networks, FCN-ResNet50 (PASCAL VOC) [ONNX]
    model = get_dnn_file('FCN', ...
        'https://github.com/onnx/models/raw/491ce05590abb7551d7fae43c067c060eeb575a6/validated/vision/object_detection_segmentation/fcn/model/fcn-resnet50-12.onnx', ...
        'fcn-resnet50-12.onnx');
    labelsFile = get_dnn_file('FCN', ...
        'https://raw.githubusercontent.com/opencv/opencv/3.4.0/samples/data/dnn/pascal-classes.txt', ...
        'pascal-classes.txt');
    net = cv.Net('ONNX', model);
    labels = readLabelsColors(labelsFile, false);
    blobOpts = {'SwapRB',false, 'Size',[500 500], ...
        'Mean',[103.5, 116.2, 123.6], 'ScaleFactor',0.019};
end