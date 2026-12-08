classdef RapidBase < handle
    %RAPIDBASE  Base class for the RAPID trackers (abstract)
    %
    % See also: cv.Rapid, cv.OLSTracker, cv.GOSTracker
    %

    properties (SetAccess = protected)
        % Object ID
        id
    end

    methods
        function this = RapidBase(varargin)
            %RAPIDBASE  Constructor (abstract; the subclass sets the id)
            this.id = [];
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Rapid_(this.id, 'delete');
        end

        function [score, rvec, tvec] = compute(this, img, num, len, K, rvec, tvec, termcrit)
            %COMPUTE  Track the object in the given image
            %
            %     [score, rvec, tvec] = tracker.compute(img, num, len, K, rvec, tvec)
            %
            args = {img, num, len, K, rvec, tvec};
            if nargin > 7, args{end+1} = termcrit; end
            if nargout > 2
                [score, rvec, tvec] = Rapid_(this.id, 'compute', args{:});
            elseif nargout > 1
                [score, rvec] = Rapid_(this.id, 'compute', args{:});
            else
                score = Rapid_(this.id, 'compute', args{:});
            end
        end

        function clearState(this)
            %CLEARSTATE  Clear the internal state
            Rapid_(this.id, 'clearState');
        end
    end

end
