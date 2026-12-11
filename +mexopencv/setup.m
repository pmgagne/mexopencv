function setup(varargin)
    %SETUP  Use the build output of this platform directly, without a package
    %
    %     mexopencv.setup()
    %     mexopencv.setup('OptionName',optionValue, ...)
    %
    % Prepares the current session to use the files that the build made in
    % `dist/<tag>` (see mexopencv.distdir), which is handy to debug and to try
    % a build before you package it. Nothing is installed or written, and the
    % session is the only thing that changes. It
    %
    % * adds the repository root (`+mexopencv`, the test data), `dist/<tag>`
    %   (the `cv` package) and, in Octave, `dist/<tag>/+cv/private` to the path;
    % * on Windows, puts the OpenCV DLL folder
    %   (`dist/opencv-windows-x86_64/x64/<compiler>/bin`) on the `PATH` of the
    %   session, so that the MEX files find OpenCV. That folder holds the
    %   OpenCV applications too, so `system('opencv_version')` works;
    % * on macOS and Linux, puts `dist/opencv-<os>-<cpu>/bin` on the `PATH`;
    % * checks that a MEX file loads (`cv.Utils.version`) and says what is
    %   wrong if it does not.
    %
    % Octave and MATLAB on macOS and Linux read `DYLD_LIBRARY_PATH` (macOS) or
    % `LD_LIBRARY_PATH` (Linux) when they start: it cannot be set from inside the
    % session. If OpenCV is not found, the message gives the command to run
    % before you start Octave.
    %
    % ## Options
    % * __opencv_path__ OpenCV install prefix. default
    %   `dist/opencv-<os>-<cpu>` (the folder of the OpenCV build scripts).
    % * __verbose__ print what was done. default `true`
    %
    % ## Example
    %
    %     addpath('/path/to/mexopencv');   % the repository root
    %     mexopencv.setup
    %     img = cv.imread('/path/to/image.png');
    %
    % To use an installed package instead, see `pkg load mexopencv`. Do not do
    % both: the package would hide the build.
    %
    % See also: mexopencv.distdir, mexopencv.root, mexopencv.make
    %

    [~, tag] = mexopencv.distdir();
    opts.opencv_path = fullfile(mexopencv.root(), 'dist', regexprep(tag, '^[a-z]+-', 'opencv-'));
    opts.verbose = true;
    if mod(numel(varargin), 2) ~= 0
        error('mexopencv:setup', 'Wrong number of arguments.');
    end
    for i=1:2:numel(varargin)
        switch lower(varargin{i})
            case 'opencv_path'
                opts.opencv_path = char(varargin{i+1});
            case 'verbose'
                opts.verbose = logical(varargin{i+1});
            otherwise
                error('mexopencv:setup', 'Invalid parameter name: %s.', varargin{i});
        end
    end

    root = mexopencv.root();
    dist = mexopencv.distdir();
    if exist(fullfile(dist, '+cv'), 'dir') ~= 7
        error('mexopencv:setup', ...
            'No build in %s. Build mexopencv first (see README.md).', dist);
    end

    % the MATLAB path
    addpath(root);
    addpath(dist);
    private = fullfile(dist, '+cv', 'private');
    if mexopencv.isOctave() && exist(private, 'dir') == 7
        % Octave does not search the private folders of a package
        addpath(private);
    end

    % OpenCV: its DLLs (Windows) and its applications
    libdirs = opencv_dirs(opts.opencv_path);
    for i=1:numel(libdirs)
        add_to_path(libdirs{i});
    end

    % does it work?
    try
        version = cv.Utils.version();
    catch err
        warning('mexopencv:setup', '%s\n%s', err.message, ...
            hint(opts.opencv_path));
        return;
    end
    where = which('cv.add');
    if ~strncmpi(where, dist, numel(dist))
        warning('mexopencv:setup', ...
            ['cv.add is %s, not the one of %s. Is an installed package ' ...
            'loaded? Try: pkg unload mexopencv'], where, dist);
    end
    if opts.verbose
        fprintf('mexopencv: OpenCV %s, from %s\n', version, dist);
    end
end

function dirs = opencv_dirs(prefix)
    %OPENCV_DIRS  Folders of the OpenCV install to put on the PATH

    dirs = {};
    if ispc()
        % x64/<compiler>/bin: mingw for Octave, vc16, ... for MATLAB
        found = dir(fullfile(prefix, 'x64'));
        for i=1:numel(found)
            bin = fullfile(prefix, 'x64', found(i).name, 'bin');
            if found(i).isdir && found(i).name(1) ~= '.' && exist(bin, 'dir') == 7
                dirs{end+1} = bin; %#ok<AGROW>
            end
        end
    elseif exist(fullfile(prefix, 'bin'), 'dir') == 7
        dirs{end+1} = fullfile(prefix, 'bin');
    end
end

function add_to_path(folder)
    %ADD_TO_PATH  Put a folder at the start of PATH, once

    path_env = getenv('PATH');
    if isempty(strfind([pathsep() path_env pathsep()], [pathsep() folder pathsep()]))
        setenv('PATH', [folder pathsep() path_env]);
    end
end

function msg = hint(prefix)
    %HINT  What to do when the MEX files cannot find OpenCV

    if ispc()
        msg = sprintf(['The OpenCV DLLs are expected in %s\\x64\\<compiler>\\bin ' ...
            '(build OpenCV first, or pass ''opencv_path'').'], prefix);
    else
        if ismac()
            var = 'DYLD_LIBRARY_PATH';
        else
            var = 'LD_LIBRARY_PATH';
        end
        msg = sprintf(['Start %s with OpenCV on its library path, for example:\n' ...
            '    export %s="%s${%s:+:$%s}"'], ...
            'Octave', var, fullfile(prefix, 'lib'), var, var);
    end
end
