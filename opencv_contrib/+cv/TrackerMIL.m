classdef TrackerMIL < cv.Tracker
    %TRACKERMIL  The MIL algorithm tracker
    %
    % The MIL algorithm trains a classifier in an online manner to separate
    % the object from the background.
    %
    % See also: cv.Tracker
    %

    methods
        function this = TrackerMIL(params)
            %TRACKERMIL  Create a MIL tracker instance
            %
            %     tracker = cv.TrackerMIL()
            %     tracker = cv.TrackerMIL(params)
            %
            % ## Input
            % * __params__ (optional) MIL parameters struct, with fields:
            %   `samplerInitInRadius`, `samplerInitMaxNegNum`,
            %   `samplerSearchWinSize`, `samplerTrackInRadius`,
            %   `samplerTrackMaxPosNum`, `samplerTrackMaxNegNum`,
            %   `featureSetNumFeatures`.
            %
            this@cv.Tracker('__super__');
            if nargin < 1
                this.id = Tracker_(0, 'new', 'MIL');
            else
                this.id = Tracker_(0, 'new', 'MIL', params);
            end
        end
    end

end
