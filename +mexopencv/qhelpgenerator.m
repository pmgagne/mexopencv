function program = qhelpgenerator(varargin)
    %QHELPGENERATOR  Find Qt's qhelpgenerator, and install it locally if needed
    %
    %     program = mexopencv.qhelpgenerator()
    %     program = mexopencv.qhelpgenerator('OptionName',optionValue, ...)
    %
    % qhelpgenerator makes the Qt Help file (`.qch`) of a manual, which the
    % documentation browser of the Octave GUI shows.
    %
    % ## Output
    % * __program__ command to start it with `system`, such as
    %   `'"C:\...\qhelpgenerator.exe"'`, or empty if no working one is found.
    %
    % ## Options
    % * __Install__ on Windows, when none works, download Qt's tools (qtbase and
    %   qttools, about 350 MB, once) into `build/qt-tools` with aqtinstall, run by
    %   `uvx` or by `pip` in a private virtual environment (the Python of the
    %   user is not changed). `build/` is not in git. Never an error: without
    %   a result, `program` is empty. default `true`
    % * __Folder__ folder of the downloaded Qt tools. default `build/qt-tools`
    %   of the repository.
    %
    % The first working one of these is used: the program named by the
    % environment variable `QHELPGENERATOR`, `qhelpgenerator` (also with the
    % suffix `-qt6` or `-qt5`) on the `PATH`, the libexec folder of Qt 6
    % (Homebrew's `qttools` puts it there; Linux has the package `qt6-tools`),
    % then the downloaded one. Octave 11.3 for Windows has a
    % `qhelpgenerator.exe` of size 0, which is never started (Windows would show
    % a dialog and wait). Only Windows downloads: elsewhere, install the Qt tools
    % with the package manager.
    %
    % Octave sets `QT_PLUGIN_PATH` to the plugins of its own (MinGW) Qt, and a
    % `qhelpgenerator` built with another compiler crashes at start (code
    % 0xC0000409) when it loads them: clear it while the program runs,
    % `setenv('QT_PLUGIN_PATH', '')`. This function does it for its own calls.
    %
    % See also: system, mexopencv.root
    %

    opts = struct('Install', true, 'Folder', '');
    if mod(numel(varargin), 2) ~= 0
        error('mexopencv:qhelpgenerator', 'Options come in name/value pairs.');
    end
    for i = 1:2:numel(varargin)
        key = varargin{i};
        if ~ischar(key) || ~isfield(opts, key)
            error('mexopencv:qhelpgenerator', 'Unknown option.');
        end
        opts.(key) = varargin{i+1};
    end
    if isempty(opts.Folder)
        opts.Folder = fullfile(mexopencv.root(), 'build', 'qt-tools');
    end

    plugin_path = getenv('QT_PLUGIN_PATH');
    setenv('QT_PLUGIN_PATH', '');
    restore = onCleanup(@() setenv('QT_PLUGIN_PATH', plugin_path));

    program = find_program(opts.Folder);
    if isempty(program) && opts.Install && ispc()
        install_qt_tools(opts.Folder);
        program = find_program(opts.Folder);
    end
end

function program = find_program(folder)
    %FIND_PROGRAM  The first working qhelpgenerator, as a command for system

    program = '';
    candidates = {'qhelpgenerator', 'qhelpgenerator-qt6', 'qhelpgenerator-qt5'};
    candidates = [candidates, libexec_candidates(), cached_candidates(folder)];
    env = getenv('QHELPGENERATOR');
    if ~isempty(env)
        candidates = [{['"' env '"']}, candidates];
    end
    for i = 1:numel(candidates)
        % never start a file of size 0: Windows shows a blocking dialog
        if is_empty_program(candidates{i})
            continue;
        end
        [status, ~] = system(sprintf('%s -v 2>&1', candidates{i}));
        if status == 0
            program = candidates{i};
            return;
        end
    end
end

function [version, arch] = qt_location()
    %QT_LOCATION  Where aqtinstall puts the Qt tools it installs

    version = '6.7.3';              % the Qt of Octave 11.3.0 for Windows
    arch = 'win64_msvc2019_64';     % MSVC: the MinGW tools need DLLs of Octave's own folders
end

function candidates = cached_candidates(folder)
    %CACHED_CANDIDATES  qhelpgenerator.exe of the downloaded Qt tools, if there

    candidates = {};
    [version, arch] = qt_location();
    file = fullfile(folder, version, regexprep(arch, '^win64_', ''), 'bin', ...
        'qhelpgenerator.exe');
    if exist(file, 'file') == 2
        candidates = {['"' file '"']};
    end
end

function candidates = libexec_candidates()
    %LIBEXEC_CANDIDATES  qhelpgenerator in the libexec folder of each Qt 6 of qtpaths

    candidates = {};
    for qtpaths = {'qtpaths6', 'qtpaths'}
        [status, out] = system(sprintf('%s --query QT_INSTALL_LIBEXECS 2>&1', qtpaths{1}));
        if status ~= 0
            continue;
        end
        for exe = {'qhelpgenerator', 'qhelpgenerator.exe'}
            file = fullfile(strtrim(out), exe{1});
            quoted = ['"' file '"'];
            if exist(file, 'file') == 2 && ~any(strcmp(candidates, quoted))
                candidates{end+1} = quoted; %#ok<AGROW>
            end
        end
    end
end

function empty = is_empty_program(program)
    %IS_EMPTY_PROGRAM  Is the program (a name on the PATH or a quoted path) a file of size 0?

    empty = false;
    name = program;
    if numel(name) > 1 && name(1) == '"' && name(end) == '"'
        name = name(2:end-1);
    end
    if ~isempty(regexp(name, '^([A-Za-z]:|[\\/])', 'once'))
        files = {name, [name '.exe']};
    else
        files = {};
        for dirname = strsplit(getenv('PATH'), pathsep())
            for suffix = {'', '.exe'}
                file = fullfile(dirname{1}, [name suffix{1}]);
                if exist(file, 'file') == 2
                    files{end+1} = file; %#ok<AGROW>
                end
            end
        end
    end
    for i = 1:numel(files)
        info = dir(files{i});
        if isscalar(info) && ~info.isdir && info.bytes == 0
            empty = true;
            return;
        end
    end
end

function install_qt_tools(folder)
    %INSTALL_QT_TOOLS  Download Qt's tools with aqtinstall into folder, once per session

    persistent tried;
    if ~isempty(tried)
        return;
    end
    tried = true;

    [version, arch] = qt_location();
    install = sprintf(['install-qt windows desktop %s %s --archives qtbase qttools ' ...
        '-O "%s"'], version, arch, folder);
    if system('uvx --version > NUL 2>&1') == 0
        command = ['uvx --from aqtinstall aqt ' install];
    else
        command = pip_command(folder, install);
        if isempty(command)
            return;
        end
    end

    fprintf('Downloading Qt %s tools (once, about 350 MB) into %s\n', version, folder);
    if exist(folder, 'dir') ~= 7
        mkdir(folder);
    end
    % aqt writes aqtinstall.log in the current folder: not the repository
    start = pwd();
    back = onCleanup(@() cd(start));
    cd(folder);
    [status, text] = system([command ' 2>&1']);
    if status ~= 0
        fprintf('Note: aqtinstall failed:\n%s\n', text);
    end
end

function command = pip_command(folder, install)
    %PIP_COMMAND  aqtinstall in a private virtual environment, when there is no uvx

    command = '';
    python = '';
    % a native Windows Python only: the MSYS one in the usr/bin of Octave, first on
    % the PATH there, cannot make a venv
    for candidate = {'py -3', 'python'}
        if system(sprintf(['%s -c "import sys; sys.exit(sys.platform != ''win32'')" ' ...
                '> NUL 2>&1'], candidate{1})) == 0
            python = candidate{1};
            break;
        end
    end
    if isempty(python)
        return;
    end
    venv = fullfile(folder, 'venv');
    venv_python = fullfile(venv, 'Scripts', 'python.exe');
    if exist(venv_python, 'file') ~= 2
        if exist(folder, 'dir') ~= 7
            mkdir(folder);
        end
        [status, text] = system(sprintf('%s -m venv "%s" 2>&1', python, venv));
        if status ~= 0
            fprintf('Note: cannot make a Python environment for aqtinstall:\n%s\n', text);
            return;
        end
    end
    [status, text] = system(sprintf('"%s" -m pip install --quiet aqtinstall 2>&1', venv_python));
    if status ~= 0
        fprintf('Note: pip cannot install aqtinstall:\n%s\n', text);
        return;
    end
    command = sprintf('"%s" -m aqt %s', venv_python, install);
end
