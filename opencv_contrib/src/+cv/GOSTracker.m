classdef GOSTracker < cv.RapidBase
    %GOSTRACKER  The GOS tracker (global optimal searching)
    %
    % See also: cv.RapidBase, cv.Rapid, cv.OLSTracker
    %

    methods
        function this = GOSTracker(pts3d, tris, histBins, sobelThesh)
            %GOSTRACKER  Create a GOS tracker
            %
            %     tracker = cv.GOSTracker(pts3d, tris)
            %     tracker = cv.GOSTracker(pts3d, tris, histBins, sobelThesh)
            %
            this@cv.RapidBase();
            if nargin < 3
                this.id = Rapid_(0, 'new', 'GOS', pts3d, tris);
            elseif nargin < 4
                this.id = Rapid_(0, 'new', 'GOS', pts3d, tris, histBins);
            else
                this.id = Rapid_(0, 'new', 'GOS', pts3d, tris, histBins, sobelThesh);
            end
        end
    end

end
