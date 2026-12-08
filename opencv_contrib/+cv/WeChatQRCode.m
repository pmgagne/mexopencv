classdef WeChatQRCode < handle
    %WECHATQRCODE  WeChat QR code detector and decoder
    %
    % See also: cv.QRCodeDetector
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = WeChatQRCode(detector_model_path, super_resolution_model_path)
            %WECHATQRCODE  Initialize the WeChatQRCode
            %
            %     obj = cv.WeChatQRCode()
            %     obj = cv.WeChatQRCode(detector_model_path, super_resolution_model_path)
            %
            % ## Input
            % * __detector_model_path__ (optional) ONNX model file path for the
            %   detector.
            % * __super_resolution_model_path__ (optional) ONNX model file path
            %   for the super resolution model.
            %
            if nargin == 0
                this.id = WeChatQRCode_(0, 'new');
            elseif nargin == 1
                this.id = WeChatQRCode_(0, 'new', detector_model_path);
            else
                this.id = WeChatQRCode_(0, 'new', detector_model_path, ...
                    super_resolution_model_path);
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            WeChatQRCode_(this.id, 'delete');
        end

        function [results, points] = detectAndDecode(this, img)
            %DETECTANDDECODE  Both detects and decodes QR codes
            %
            %     results = obj.detectAndDecode(img)
            %     [results, points] = obj.detectAndDecode(img)
            %
            % ## Output
            % * __results__ cell array of decoded strings.
            % * __points__ cell array of vertices of the found QR code
            %   quadrangles.
            %
            if nargout > 1
                [results, points] = WeChatQRCode_(this.id, 'detectAndDecode', img);
            else
                results = WeChatQRCode_(this.id, 'detectAndDecode', img);
            end
        end

        function setScaleFactor(this, scalingFactor)
            %SETSCALEFACTOR  Set the scale factor
            WeChatQRCode_(this.id, 'setScaleFactor', scalingFactor);
        end

        function f = getScaleFactor(this)
            %GETSCALEFACTOR  Get the scale factor
            f = WeChatQRCode_(this.id, 'getScaleFactor');
        end
    end

end
