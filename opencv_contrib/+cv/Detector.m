classdef Detector < handle
    %DETECTOR  Object detector using the LINE template matching algorithm
    %
    % Object detector using the LINE template matching algorithm with any set
    % of modalities (color gradients, depth normals, ...).
    %
    % See also: cv.ColorGradient, cv.DepthNormal
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = Detector(modalities, T_pyramid)
            %DETECTOR  Create a LINE-MOD detector
            %
            %     detector = cv.Detector()
            %     detector = cv.Detector(modalities, T_pyramid)
            %
            % ## Input
            % * __modalities__ cell array of modality objects (e.g.
            %   `cv.ColorGradient`, `cv.DepthNormal`).
            % * __T_pyramid__ value of the sampling step `T` at each pyramid
            %   level. The number of pyramid levels is `numel(T_pyramid)`.
            %   Example: `[1 2]` (default).
            %
            if nargin < 1
                this.id = Detector_(0, 'new');
            else
                if isstruct(modalities)
                    specs = {modalities};
                elseif iscell(modalities) && all(cellfun(@isstruct, modalities))
                    specs = modalities;
                elseif iscell(modalities)
                    specs = cellfun(@(m) m.spec(), modalities, ...
                        'UniformOutput', false);
                else
                    specs = {modalities.spec()};
                end
                if nargin < 2, T_pyramid = [1 2]; end
                this.id = Detector_(0, 'new', specs, T_pyramid);
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Detector_(this.id, 'delete');
        end

        function [template_id, boundingBox] = addTemplate(this, sources, class_id, object_mask)
            %ADDTEMPLATE  Add a new object template
            %
            %     template_id = detector.addTemplate(sources, class_id, object_mask)
            %     [template_id, boundingBox] = detector.addTemplate(...)
            %
            % ## Input
            % * __sources__ source images, one for each modality. A cell
            %   array of images, or a single image.
            % * __class_id__ object class id.
            % * __object_mask__ mask separating object from background.
            %
            % ## Output
            % * __template_id__ template id, or -1 on failure.
            % * __boundingBox__ bounding box of the extracted features
            %   `[x,y,w,h]`.
            %
            if nargout > 1
                [template_id, boundingBox] = Detector_(this.id, ...
                    'addTemplate', sources, class_id, object_mask);
            else
                template_id = Detector_(this.id, 'addTemplate', ...
                    sources, class_id, object_mask);
            end
        end

        function matches = match(this, sources, threshold, class_ids)
            %MATCH  Detect objects by template matching
            %
            %     matches = detector.match(sources, threshold)
            %     matches = detector.match(sources, threshold, class_ids)
            %
            % ## Input
            % * __sources__ source images, one for each modality.
            % * __threshold__ similarity threshold, a percentage between
            %   0 and 100.
            % * __class_ids__ (optional) cell array of class ids; if given,
            %   only search for the desired object classes.
            %
            % ## Output
            % * __matches__ struct array of template matches, sorted by
            %   descending similarity. Fields: `x`, `y`, `similarity`,
            %   `class_id`, `template_id`.
            %
            if nargin < 4
                matches = Detector_(this.id, 'match', sources, threshold);
            else
                matches = Detector_(this.id, 'match', sources, threshold, class_ids);
            end
        end

        function n = numClasses(this)
            %NUMCLASSES  Get the number of object classes
            n = Detector_(this.id, 'numClasses');
        end

        function n = numTemplates(this, class_id)
            %NUMTEMPLATES  Get the number of templates
            %
            %     n = detector.numTemplates()
            %     n = detector.numTemplates(class_id)
            %
            if nargin < 2
                n = Detector_(this.id, 'numTemplates');
            else
                n = Detector_(this.id, 'numTemplates', class_id);
            end
        end

        function ids = classIds(this)
            %CLASSIDS  Get the list of object class ids
            ids = Detector_(this.id, 'classIds');
        end

        function t = getT(this, pyramid_level)
            %GETT  Get sampling step T at the given pyramid level
            t = Detector_(this.id, 'getT', pyramid_level);
        end

        function n = pyramidLevels(this)
            %PYRAMIDLEVELS  Get the number of pyramid levels
            n = Detector_(this.id, 'pyramidLevels');
        end

        function names = getModalities(this)
            %GETMODALITIES  Get the names of the modalities used by this detector
            names = Detector_(this.id, 'getModalities');
        end

        function writeClasses(this, format)
            %WRITECLASSES  Write the detector templates to files
            %
            %     detector.writeClasses()
            %     detector.writeClasses(format)
            %
            % ## Input
            % * __format__ (optional) printf-style filename format, e.g.
            %   `'templates_%s.yml.gz'` (default).
            %
            if nargin < 2
                Detector_(this.id, 'writeClasses');
            else
                Detector_(this.id, 'writeClasses', format);
            end
        end

        function readClasses(this, class_ids, format)
            %READCLASSES  Read the detector templates from files
            %
            %     detector.readClasses(class_ids)
            %     detector.readClasses(class_ids, format)
            %
            % ## Input
            % * __class_ids__ cell array of class ids to read.
            % * __format__ (optional) printf-style filename format, e.g.
            %   `'templates_%s.yml.gz'` (default).
            %
            if nargin < 3
                Detector_(this.id, 'readClasses', class_ids);
            else
                Detector_(this.id, 'readClasses', class_ids, format);
            end
        end
    end

end
