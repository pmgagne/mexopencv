classdef SinusoidalPattern < handle
    %SINUSOIDALPATTERN  Class implementing the sinusoidal pattern, based on
    % "High-resolution, real-time 3D absolute coordinate measurement" (Zhang)
    %
    % See also: cv.GrayCodePattern
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = SinusoidalPattern()
            %SINUSOIDALPATTERN  Create a SinusoidalPattern
            %
            %     obj = cv.SinusoidalPattern()
            %
            this.id = SinusoidalPattern_(0, 'new');
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            SinusoidalPattern_(this.id, 'delete');
        end

        function [wrappedPhaseMap, shadowMask] = computePhaseMap(this, patternImages, shadowMask, fundamental)
            %COMPUTEPHASEMAP  Compute the wrapped phase map
            %
            %     wrappedPhaseMap = obj.computePhaseMap(patternImages)
            %     [wrappedPhaseMap, shadowMask] = obj.computePhaseMap(patternImages, shadowMask, fundamental)
            %
            % ## Input
            % * __patternImages__ cell array of sinusoidal patterns (vector of
            %   vectors, one per frequency).
            % * __shadowMask__ (optional) shadow mask.
            % * __fundamental__ (optional) fundamental matrix.
            %
            args = {patternImages};
            if nargin > 2, args{end+1} = shadowMask; end
            if nargin > 3, args{end+1} = fundamental; end
            if nargout > 1
                [wrappedPhaseMap, shadowMask] = SinusoidalPattern_(this.id, ...
                    'computePhaseMap', args{:});
            else
                wrappedPhaseMap = SinusoidalPattern_(this.id, ...
                    'computePhaseMap', args{:});
            end
        end

        function [unwrappedPhaseMap, shadowMask] = unwrapPhaseMap(this, wrappedPhaseMap, camSize, shadowMask)
            %UNWRAPPHASEMAP  Unwrap the phase map
            %
            %     unwrappedPhaseMap = obj.unwrapPhaseMap(wrappedPhaseMap, camSize)
            %     [unwrappedPhaseMap, shadowMask] = obj.unwrapPhaseMap(..., shadowMask)
            %
            if nargin > 3
                [unwrappedPhaseMap, shadowMask] = SinusoidalPattern_(this.id, ...
                    'unwrapPhaseMap', wrappedPhaseMap, camSize, shadowMask);
            else
                unwrappedPhaseMap = SinusoidalPattern_(this.id, ...
                    'unwrapPhaseMap', wrappedPhaseMap, camSize);
            end
        end

        function matches = findProCamMatches(this, projUnwrappedPhaseMap, camUnwrappedPhaseMap)
            %FINDPROCAMMATCHES  Find the project-camera correspondences
            matches = SinusoidalPattern_(this.id, 'findProCamMatches', ...
                projUnwrappedPhaseMap, camUnwrappedPhaseMap);
        end

        function dataModulationTerm = computeDataModulationTerm(this, patternImages, shadowMask)
            %COMPUTEDATAMODULATIONTERM  Compute the data modulation term
            if nargin > 2
                dataModulationTerm = SinusoidalPattern_(this.id, ...
                    'computeDataModulationTerm', patternImages, shadowMask);
            else
                dataModulationTerm = SinusoidalPattern_(this.id, ...
                    'computeDataModulationTerm', patternImages);
            end
        end
    end

end
