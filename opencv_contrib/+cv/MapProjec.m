classdef MapProjec < cv.Map
    %MAPPROJEC  Projective (homography) transformation map
    %
    % See also: cv.Map
    %

    methods
        function this = MapProjec(projTr)
            %MAPPROJEC  Create a MapProjec
            %
            %     map = cv.MapProjec()
            %     map = cv.MapProjec(projTr)
            %
            this@cv.Map('__super__');
            if nargin == 1 && isnumeric(projTr) && isscalar(projTr)
                this.id = projTr;  % adopt
            elseif nargin == 0
                this.id = Reg_(0, 'new', 'MapProjec');
            else
                this.id = Reg_(0, 'new', 'MapProjec', projTr);
            end
        end

        function ProjTr = getProjTr(this)
            %GETPROJTR  Return the 3x3 projection matrix
            ProjTr = Reg_(this.id, 'getProjTr');
        end

        function normalize(this)
            %NORMALIZE  Normalize the projection matrix
            Reg_(this.id, 'normalize');
        end
    end

end
