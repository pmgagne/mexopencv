classdef TrackerNano < cv.Tracker
    %TRACKERNANO  The Nano tracker (super lightweight DNN-based tracker)
    %
    % See also: cv.Tracker
    %

    methods
        function this = TrackerNano(params)
            %TRACKERNANO  Create a Nano tracker instance
            %
            %     tracker = cv.TrackerNano()
            %     tracker = cv.TrackerNano(params)
            %
            % ## Input
            % * __params__ (optional) NanoTrack parameters struct, with
            %   fields: `backbone`, `neckhead`, `backend`, `target`.
            %
            this@cv.Tracker('__super__');
            if nargin < 1
                this.id = Tracker_(0, 'new', 'Nano');
            else
                this.id = Tracker_(0, 'new', 'Nano', params);
            end
        end
    end

end
