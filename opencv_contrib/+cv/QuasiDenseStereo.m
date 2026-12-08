classdef QuasiDenseStereo < handle
    %QUASIDENSESTEREO  Quasi-dense wide-baseline stereo matching
    %
    % See also: cv.StereoBM, cv.StereoSGBM
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = QuasiDenseStereo(monoImgSize, paramFilepath)
            %QUASIDENSESTEREO  Create a QuasiDenseStereo object
            %
            %     obj = cv.QuasiDenseStereo(monoImgSize)
            %     obj = cv.QuasiDenseStereo(monoImgSize, paramFilepath)
            %
            % ## Input
            % * __monoImgSize__ size of the individual (mono) images `[w,h]`.
            % * __paramFilepath__ (optional) path to a parameters file.
            %
            if nargin < 2
                this.id = QuasiDenseStereo_(0, 'new', monoImgSize);
            else
                this.id = QuasiDenseStereo_(0, 'new', monoImgSize, paramFilepath);
            end
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            QuasiDenseStereo_(this.id, 'delete');
        end

        function loadParameters(this, filepath)
            %LOADPARAMETERS  Load the parameters from a file
            QuasiDenseStereo_(this.id, 'loadParameters', filepath);
        end

        function saveParameters(this, filepath)
            %SAVEPARAMETERS  Save the parameters to a file
            QuasiDenseStereo_(this.id, 'saveParameters', filepath);
        end

        function matches = getSparseMatches(this)
            %GETSPARSEMATCHES  Return the sparse matches
            matches = QuasiDenseStereo_(this.id, 'getSparseMatches');
        end

        function matches = getDenseMatches(this)
            %GETDENSEMATCHES  Return the dense matches
            matches = QuasiDenseStereo_(this.id, 'getDenseMatches');
        end

        function process(this, imgLeft, imgRight)
            %PROCESS  Compute the disparity between the two stereo images
            QuasiDenseStereo_(this.id, 'process', imgLeft, imgRight);
        end

        function p = getMatch(this, x, y)
            %GETMATCH  Return the corresponding point in the right image
            p = QuasiDenseStereo_(this.id, 'getMatch', x, y);
        end

        function d = getDisparity(this)
            %GETDISPARITY  Return the computed disparity map
            d = QuasiDenseStereo_(this.id, 'getDisparity');
        end
    end

end
