classdef TrackerVit < cv.Tracker
    %TRACKERVIT  The VIT tracker (super lightweight DNN-based tracker)
    %
    % See also: cv.Tracker
    %

    methods
        function this = TrackerVit(params)
            %TRACKERVIT  Create a VIT tracker instance
            %
            %     tracker = cv.TrackerVit()
            %     tracker = cv.TrackerVit(params)
            %
            % ## Input
            % * __params__ (optional) VIT tracker parameters struct, with
            %   fields: `net`, `backend`, `target`, `meanvalue`, `stdvalue`,
            %   `tracking_score_threshold`.
            %
            this@cv.Tracker('__super__');
            if nargin < 1
                this.id = Tracker_(0, 'new', 'Vit');
            else
                this.id = Tracker_(0, 'new', 'Vit', params);
            end
        end
    end

end
