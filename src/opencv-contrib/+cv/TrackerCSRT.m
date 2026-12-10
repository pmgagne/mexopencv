classdef TrackerCSRT < cv.Tracker
    %TRACKERCSRT  The CSRT tracker
    %
    % The implementation is based on "Discriminative Correlation Filter with
    % Channel and Spatial Reliability" (Lukezic et al., IJCV 2018).
    %
    % See also: cv.Tracker
    %

    methods
        function this = TrackerCSRT(params)
            %TRACKERCSRT  Create a CSRT tracker instance
            %
            %     tracker = cv.TrackerCSRT()
            %     tracker = cv.TrackerCSRT(params)
            %
            % ## Input
            % * __params__ (optional) CSRT parameters struct. See the OpenCV
            %   documentation of `TrackerCSRT::Params` for the field list.
            %
            this@cv.Tracker('__super__');
            if nargin < 1
                this.id = Tracker_(0, 'new', 'CSRT');
            else
                this.id = Tracker_(0, 'new', 'CSRT', params);
            end
        end

        function setInitialMask(this, mask)
            %SETINITIALMASK  Set the initial mask
            %
            %     tracker.setInitialMask(mask)
            %
            % ## Input
            % * __mask__ initial mask.
            %
            Tracker_(this.id, 'setInitialMask', mask);
        end
    end

end
