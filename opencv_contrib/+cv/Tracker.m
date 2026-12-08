classdef Tracker < handle
    %TRACKER  Base abstract class for the long-term tracker
    %
    % This is the base class for all trackers. Subclasses are created with
    % their own constructor, e.g. `cv.TrackerMIL`, `cv.TrackerCSRT`,
    % `cv.TrackerKCF`.
    %
    % See also: cv.TrackerMIL, cv.TrackerCSRT, cv.TrackerKCF
    %

    properties (SetAccess = protected)
        % Object ID
        id
    end

    methods
        function this = Tracker(varargin)
            %TRACKER  Constructor (internal; use a subclass)
            if nargin == 1 && ischar(varargin{1}) && strcmp(varargin{1}, '__super__')
                this.id = [];
                return;
            end
            this.id = Tracker_(0, 'new', varargin{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            Tracker_(this.id, 'delete');
        end

        function init(this, image, boundingBox)
            %INIT  Initialize the tracker with a known bounding box
            %
            %     tracker.init(image, boundingBox)
            %
            % ## Input
            % * __image__ initial frame.
            % * __boundingBox__ initial bounding box `[x,y,w,h]`.
            %
            Tracker_(this.id, 'init', image, boundingBox);
        end

        function [ok, boundingBox] = update(this, image)
            %UPDATE  Update the tracker, find the new most likely bounding box
            %
            %     ok = tracker.update(image)
            %     [ok, boundingBox] = tracker.update(image)
            %
            % ## Input
            % * __image__ current frame.
            %
            % ## Output
            % * __ok__ true if the target was located, false otherwise.
            % * __boundingBox__ new target location `[x,y,w,h]`.
            %
            if nargout > 1
                [ok, boundingBox] = Tracker_(this.id, 'update', image);
            else
                ok = Tracker_(this.id, 'update', image);
            end
        end

        function score = getTrackingScore(this)
            %GETTRACKINGSCORE  Return the tracking score
            score = Tracker_(this.id, 'getTrackingScore');
        end
    end

end
