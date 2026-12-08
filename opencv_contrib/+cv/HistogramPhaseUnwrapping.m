classdef HistogramPhaseUnwrapping < handle
    %HISTOGRAMPHASEUNWRAPPING  Class implementing the histogram based phase
    % unwrapping algorithm (following the approach of "Phase unwrapping by
    % means of the reliability guided algorithm", X. Su and W. Chen)
    %
    % See also: cv.SinusoidalPattern
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = HistogramPhaseUnwrapping(params)
            %HISTOGRAMPHASEUNWRAPPING  Create a HistogramPhaseUnwrapping object
            %
            %     obj = cv.HistogramPhaseUnwrapping()
            %     obj = cv.HistogramPhaseUnwrapping(params)
            %
            % ## Input
            % * __params__ (optional) parameters struct with fields `width`,
            %   `height`, `histThresh`, `nbrOfSmallBins`, `nbrOfLargeBins`.
            %
            if nargin < 1
                this.id = HistogramPhaseUnwrapping_(0, 'new');
            else
                this.id = HistogramPhaseUnwrapping_(0, 'new', params);
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            HistogramPhaseUnwrapping_(this.id, 'delete');
        end

        function unwrapped = unwrapPhaseMap(this, wrappedPhaseMap, shadowMask)
            %UNWRAPPHASEMAP  Unwrap the phase map
            %
            %     unwrapped = obj.unwrapPhaseMap(wrappedPhaseMap)
            %     unwrapped = obj.unwrapPhaseMap(wrappedPhaseMap, shadowMask)
            %
            if nargin < 3
                unwrapped = HistogramPhaseUnwrapping_(this.id, ...
                    'unwrapPhaseMap', wrappedPhaseMap);
            else
                unwrapped = HistogramPhaseUnwrapping_(this.id, ...
                    'unwrapPhaseMap', wrappedPhaseMap, shadowMask);
            end
        end

        function m = getInverseReliabilityMap(this)
            %GETINVERSERELIABILITYMAP  Return the inverse reliability map
            m = HistogramPhaseUnwrapping_(this.id, 'getInverseReliabilityMap');
        end
    end

end
