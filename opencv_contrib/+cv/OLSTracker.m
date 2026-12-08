classdef OLSTracker < cv.RapidBase
    %OLSTRACKER  The OLS tracker (optimal local searching)
    %
    % See also: cv.RapidBase, cv.Rapid, cv.GOSTracker
    %

    methods
        function this = OLSTracker(pts3d, tris, histBins, sobelThesh)
            %OLSTRACKER  Create an OLS tracker
            %
            %     tracker = cv.OLSTracker(pts3d, tris)
            %     tracker = cv.OLSTracker(pts3d, tris, histBins, sobelThesh)
            %
            this@cv.RapidBase();
            if nargin < 3
                this.id = Rapid_(0, 'new', 'OLS', pts3d, tris);
            elseif nargin < 4
                this.id = Rapid_(0, 'new', 'OLS', pts3d, tris, histBins);
            else
                this.id = Rapid_(0, 'new', 'OLS', pts3d, tris, histBins, sobelThesh);
            end
        end
    end

end
