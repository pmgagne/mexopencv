classdef DnnSuperResImpl < handle
    %DNNSUPERRESIMPL  Class to upscale images via convolutional neural networks
    %
    % See also: cv.Net
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = DnnSuperResImpl()
            %DNNSUPERRESIMPL  Create an empty super-resolution object
            %
            %     obj = cv.DnnSuperResImpl()
            %
            this.id = DnnSuperResImpl_(0, 'new');
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            DnnSuperResImpl_(this.id, 'delete');
        end

        function readModel(this, path)
            %READMODEL  Read the model from a file
            DnnSuperResImpl_(this.id, 'readModel', path);
        end

        function setModel(this, algo, scale)
            %SETMODEL  Set the model algorithm and scale
            %
            %     obj.setModel(algo, scale)
            %
            % ## Input
            % * __algo__ algorithm name, e.g. `'edsr'`, `'espcn'`, `'fsrcnn'`,
            %   `'lapsrn'`.
            % * __scale__ upscaling factor.
            %
            DnnSuperResImpl_(this.id, 'setModel', algo, scale);
        end

        function setPreferableBackend(this, backendId)
            %SETPREFERABLEBACKEND  Set the preferred backend
            DnnSuperResImpl_(this.id, 'setPreferableBackend', backendId);
        end

        function setPreferableTarget(this, targetId)
            %SETPREFERABLETARGET  Set the preferred target
            DnnSuperResImpl_(this.id, 'setPreferableTarget', targetId);
        end

        function result = upsample(this, img)
            %UPSAMPLE  Upscale a single image
            result = DnnSuperResImpl_(this.id, 'upsample', img);
        end

        function imgs = upsampleMultioutput(this, img, scale_factors, node_names)
            %UPSAMPLEMULTIOUTPUT  Upscale a single image with multiple outputs
            imgs = DnnSuperResImpl_(this.id, 'upsampleMultioutput', ...
                img, scale_factors, node_names);
        end

        function s = getScale(this)
            %GETSCALE  Return the upscaling factor
            s = DnnSuperResImpl_(this.id, 'getScale');
        end

        function a = getAlgorithm(this)
            %GETALGORITHM  Return the algorithm name
            a = DnnSuperResImpl_(this.id, 'getAlgorithm');
        end
    end

end
