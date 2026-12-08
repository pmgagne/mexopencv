classdef Model < handle
    %MODEL  This class is presented high-level API for neural networks
    %
    % Model allows to set params for preprocessing input image. Model creates
    % net from file with trained weights and config, sets preprocessing input
    % and runs forward pass.
    %
    % See also: cv.Net, cv.ClassificationModel, cv.DetectionModel,
    %  cv.SegmentationModel, cv.KeypointsModel
    %

    properties (SetAccess = protected)
        % Object ID
        id
    end

    methods
        function this = Model(varargin)
            %MODEL  Create or import a model
            %
            %     model = cv.Model()
            %     model = cv.Model(model)
            %     model = cv.Model(model, config)
            %
            % ## Input
            % * __model__ binary file contains trained weights. For networks
            %   imported from ONNX, this is the `.onnx` file.
            % * __config__ (optional) text file contains network
            %   configuration.
            %
            % See also: cv.Model.predict
            %
            if nargin == 1 && ischar(varargin{1}) && strcmp(varargin{1}, '__super__')
                % called by a subclass constructor; the subclass sets the id
                this.id = [];
                return;
            end
            this.id = Model_(0, 'new', 'Model', varargin{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Model_(this.id, 'delete');
        end
    end

    %% Model methods
    methods
        function setInputSize(this, size)
            %SETINPUTSIZE  Set input size for frame
            %
            %     model.setInputSize(size)
            %
            % ## Input
            % * __size__ new input size `[w,h]`.
            %
            Model_(this.id, 'setInputSize', size);
        end

        function setInputMean(this, mean)
            %SETINPUTMEAN  Set mean value for frame
            %
            %     model.setInputMean(mean)
            %
            % ## Input
            % * __mean__ scalar with mean values which are subtracted from
            %   channels.
            %
            Model_(this.id, 'setInputMean', mean);
        end

        function setInputScale(this, scale)
            %SETINPUTSCALE  Set scalefactor value for frame
            %
            %     model.setInputScale(scale)
            %
            % ## Input
            % * __scale__ multiplier for frame values.
            %
            Model_(this.id, 'setInputScale', scale);
        end

        function setInputCrop(this, crop)
            %SETINPUTCROP  Set flag crop for frame
            %
            %     model.setInputCrop(crop)
            %
            % ## Input
            % * __crop__ flag which indicates whether image will be cropped
            %   after resize or not.
            %
            Model_(this.id, 'setInputCrop', crop);
        end

        function setInputSwapRB(this, swapRB)
            %SETINPUTSWAPRB  Set flag swapRB for frame
            %
            %     model.setInputSwapRB(swapRB)
            %
            % ## Input
            % * __swapRB__ flag which indicates that swap first and last
            %   channels.
            %
            Model_(this.id, 'setInputSwapRB', swapRB);
        end

        function setOutputNames(this, outNames)
            %SETOUTPUTNAMES  Set output names for frame
            %
            %     model.setOutputNames(outNames)
            %
            % ## Input
            % * __outNames__ names for output layers (cell array of strings).
            %
            Model_(this.id, 'setOutputNames', outNames);
        end

        function setInputParams(this, varargin)
            %SETINPUTPARAMS  Set preprocessing parameters for frame
            %
            %     model.setInputParams('OptionName', optionValue, ...)
            %
            % ## Options
            % * __Scale__ multiplier for frame values. default 1.0
            % * __Size__ new input size `[w,h]`. default `[]`
            % * __Mean__ scalar with mean values which are subtracted from
            %   channels. default `[0,0,0]`
            % * __SwapRB__ flag which indicates that swap first and last
            %   channels. default false
            % * __Crop__ flag which indicates whether image will be cropped
            %   after resize or not. default false
            %
            Model_(this.id, 'setInputParams', varargin{:});
        end

        function setPreferableBackend(this, backendId)
            %SETPREFERABLEBACKEND  Set preferable backend
            %
            %     model.setPreferableBackend(backendId)
            %
            % ## Input
            % * __backendId__ computation backend. One of:
            %   'Default', 'InferenceEngine', 'OpenCV', 'VKCOM', 'CUDA',
            %   'WebNN', 'TIMVX', 'CANN'.
            %
            Model_(this.id, 'setPreferableBackend', backendId);
        end

        function setPreferableTarget(this, targetId)
            %SETPREFERABLETARGET  Set preferable target device
            %
            %     model.setPreferableTarget(targetId)
            %
            % ## Input
            % * __targetId__ target device. One of:
            %   'CPU', 'OpenCL', 'OpenCL_FP16', 'Myriad', 'Vulkan', 'FPGA',
            %   'CUDA', 'CUDA_FP16', 'HDDL', 'NPU', 'CPU_FP16'.
            %
            Model_(this.id, 'setPreferableTarget', targetId);
        end

        function enableWinograd(this, useWinograd)
            %ENABLEWINOGRAD  Enable or disable Winograd convolutions
            %
            %     model.enableWinograd(useWinograd)
            %
            Model_(this.id, 'enableWinograd', useWinograd);
        end

        function enableTF32(this, useTF32)
            %ENABLETF32  Enable or disable TF32
            %
            %     model.enableTF32(useTF32)
            %
            Model_(this.id, 'enableTF32', useTF32);
        end

        function outs = predict(this, frame)
            %PREDICT  Given the input frame, create input blob, run net and return output blobs
            %
            %     outs = model.predict(frame)
            %
            % ## Input
            % * __frame__ the input image.
            %
            % ## Output
            % * __outs__ cell array of output blobs.
            %
            outs = Model_(this.id, 'predict', frame);
        end
    end

end
