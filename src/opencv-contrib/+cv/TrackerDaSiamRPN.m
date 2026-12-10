classdef TrackerDaSiamRPN < cv.Tracker
    %TRACKERDASIAMRPN  The DaSiamRPN tracker
    %
    % See also: cv.Tracker
    %

    methods
        function this = TrackerDaSiamRPN(params)
            %TRACKERDASIAMRPN  Create a DaSiamRPN tracker instance
            %
            %     tracker = cv.TrackerDaSiamRPN()
            %     tracker = cv.TrackerDaSiamRPN(params)
            %
            % ## Input
            % * __params__ (optional) DaSiamRPN parameters struct, with
            %   fields: `model`, `kernel_cls1`, `kernel_r1`, `backend`,
            %   `target`.
            %
            this@cv.Tracker('__super__');
            if nargin < 1
                this.id = Tracker_(0, 'new', 'DaSiamRPN');
            else
                this.id = Tracker_(0, 'new', 'DaSiamRPN', params);
            end
        end
    end

end
