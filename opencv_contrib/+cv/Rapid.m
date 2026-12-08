classdef Rapid < cv.RapidBase
    %RAPID  Implements the RAPID tracker (textureless 3D object tracking)
    %
    % See also: cv.RapidBase, cv.OLSTracker, cv.GOSTracker
    %

    methods
        function this = Rapid(pts3d, tris)
            %RAPID  Create a RAPID tracker
            %
            %     tracker = cv.Rapid(pts3d, tris)
            %
            this@cv.RapidBase();
            this.id = Rapid_(0, 'new', 'Rapid', pts3d, tris);
        end
    end

end
