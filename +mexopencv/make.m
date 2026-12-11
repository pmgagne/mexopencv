function make(varargin)
%MAKE  Compile MEX-functions
%
%     mexopencv.make
%     mexopencv.make('OptionName', optionValue, ...)
%
% Make builds mexopencv library. In Unix, this function invokes Makefile
% in the project root. In Windows, the function takes an optional argument
% to specify installed OpenCV path.
%
% The build never writes in the source tree. The `+cv` package (the `.m` and
% the `.mex` files, core and contrib together) is made in
% `dist/<interpreter>-<os>-<cpu>` (see `mexopencv.distdir`) and the
% intermediate files in `build/obj-<interpreter>-<os>-<cpu>`.
%
% It also writes `Contents.m` in the output folder: the list of the functions
% and classes that this build has (see `mexopencv.contents`). The packaging
% scripts build the `INDEX` of the Octave package from it.
%
% ## Options
% * **opencv_path** string specifying the path to OpenCV installation.
%   default `'C:\OpenCV\build'`
% * **opencv_contrib** flag to indicate whether optional opencv modules are
%   available or not. These can only be selected in OpenCV at compile-time.
%   default `false`.
% * __clean__ delete the output folder and the intermediate files of this
%   platform. default `false`
% * __test__ run all unit-tests. default `false`
% * __dryrun__ dont actually run commands, just print them. default `false`
% * __force__ Unconditionally build all files. default `false`
% * __verbose__ output verbosity. The higher the number, the more output is
%   shown. default 1
%   * __0__ no output at all
%   * __1__ echo commands and information messages only
%   * __2__ verbose output from mex
%   * __3__ enables all compiler warnings
%   * __4__ enables verbose compiler/linker output
% * __progress__ show a progress bar GUI during compilation (Windows only).
%   default `true`
% * __debug__ Produce binaries with debugging information, linked against the
%   debug version of OpenCV libraries. default false
% * __extra__ extra arguments passed to Unix make command. default empty
%   string
% * __keepgoing__ continue after a failed compilation and list the failures at
%   the end, like `make -k` (Windows only). default `false`
% * __helpconv__ convert the help text of the `.m` files copied to the output
%   folder to Octave's Texinfo, so that `help cv.resize` is formatted (Octave
%   only). It runs `utils/helpconv` (Python 3.10 or later) on the copies, never
%   on `src`. It converts every `.m` file of the output folder that is not
%   converted yet, so it can be switched on for an existing folder. To switch
%   it off again use `clean`: converted copies stay converted.
%   default `false`
%
% ## Example
%
%     mexopencv.make('opencv_path', pathname)      % Windows only
%     mexopencv.make(..., 'opencv_contrib', true)  % build with contrib modules
%     mexopencv.make('clean',true)                 % clean MEX files
%     mexopencv.make('test',true)                  % run unittests
%     mexopencv.make('dryrun',true, 'force',true)  % print commands used to build
%     mexopencv.make(..., 'verbose',2)             % verbose compiler output
%     mexopencv.make(..., 'progress',true)         % show progress bar
%     mexopencv.make(..., 'debug',true)            % enalbe debugging symbols
%     mexopencv.make('extra','--jobs=2')           % instruct Make to execute N
%                                                  % jobs in parallel (Unix only)
%
% See also: mex, mexopencv.distdir
%

% navigate to directory
cwd = cd(mexopencv.root());
cObj = onCleanup(@()cd(cwd));

% parse options
opts = getargs(varargin{:});

if ~ispc()  % Unix
    makefile_unix(opts);
    return;

else  % Windows
    % Clean
    if opts.clean
        target_clean(opts);
        return;
    end

    % Unit-testing
    if opts.test
        target_test(opts);
        return;
    end

    % in Octave, set "more off" locally for this function
    if mexopencv.isOctave()
        page_output_immediately(true, 'local');  % auto flush output
        page_screen_output(false, 'local');      % no pager
    end

    % mex build options
    % Save compiler-related environment variables; they are restored when
    % the build finishes or fails, and never modified during a dry-run.
    old_env = struct('CFLAGS', getenv('CFLAGS'), ...
        'CXXFLAGS', getenv('CXXFLAGS'), 'LDFLAGS', getenv('LDFLAGS'));
    envCleanObj = onCleanup(@() restore_compiler_env(old_env));
    mex_flags = mex_options(opts);

    % Compile MxArray and any other shared sources into OBJs (compile-only)
    files = collect_mxarray_files(opts);
    objs_rebuilt = false;
    for i=1:numel(files)
        if compile_needed(files(i).src, files(i).dst, opts)
            objs_rebuilt = true;
            make_folder(fileparts(files(i).dst), opts);
            if ~mexopencv.isOctave()
                cmd = sprintf('mex %s -c ''%s'' -outdir ''%s''', ...
                    mex_flags, files(i).src, fileparts(files(i).out));
            else
                %HACK: Octave uses different mex option names
                cmd = sprintf('mex %s -c ''%s'' -o ''%s''', ...
                    mex_flags, files(i).src, files(i).dst);
            end
            if opts.verbose > 0, disp(cmd); end
            if ~opts.dryrun, eval(cmd); end
            opts.force = true;  % dependency changed, invalidate all MEX-files
        else
            if opts.verbose > 0, fprintf('Skipped "%s"\n', files(i).src); end
        end
        if ~opts.dryrun && ~exist(files(i).dst, 'file')
            error('mexopencv:make', 'Failed to compile "%s"', files(i).src);
        end
    end
    if ~mexopencv.isOctave()
        objs = strtrim(sprintf(' ''%s''',files.dst));
        %objs = fullfile(obj_dir(),['*.' objext()]);
    else
        % Like the Makefile, link against a static library instead of listing
        % every object: the linker then only pulls the members a MEX-file
        % needs. Linking all objects fails with duplicate symbols, e.g.
        % toStruct(Ptr<Feature2D>) in both mexopencv_stitching and
        % mexopencv_videostab.
        libdir = obj_dir();
        libfile = fullfile(libdir, 'libMxArray.a');
        if objs_rebuilt || ~exist(libfile, 'file')
            make_folder(libdir, opts);
            archive_objects(libfile, {files.dst}, opts);
        end
        % GNU ld resolves a static library's undefined symbols only with
        % libraries listed after it, so repeat the OpenCV libraries here.
        [~, cv_libs] = pkg_config(opts);
        objs = sprintf('-L''%s'' -lMxArray %s', libdir, cv_libs);
    end

    % show progress
    if opts.progressbar
        if ~mexopencv.isOctave()
            cancellation = {'CreateCancelBtn','setappdata(gcbf,''cancel'',true)'};
        else
            %HACK: https://savannah.gnu.org/bugs/?45364
            cancellation = {};
        end
        hWait = waitbar(0, 'Compiling MEX files...', ...
            'Name','mexopencv', cancellation{:});
        setappdata(hWait, 'cancel',false);
        wbCleanObj = onCleanup(@() delete(hWait));  % close(hWait)
    end

    % Build MEX files
    files = collect_mex_files(opts);
    failed = {};
    for i = 1:numel(files)
        if opts.progressbar
            waitbar(i/numel(files), hWait, strrep(files(i).name,'_','\_'));
            if getappdata(hWait, 'cancel'), break; end
        end
        if compile_needed(files(i).src, files(i).dst, opts)
            % Build into a temporary name and install atomically. A failed
            % compile must never replace a previously valid MEX-file.
            make_folder(fileparts(files(i).dst), opts);
            tmp_out = [files(i).out '.buildtmp'];
            tmp_mex = [tmp_out '.' mexext()];
            if ~opts.dryrun && exist(tmp_mex, 'file')
                delete(tmp_mex);
            end
            if ~mexopencv.isOctave()
                cmd = sprintf('mex %s ''%s'' %s -output ''%s''',...
                    mex_flags, files(i).src, objs, tmp_out);
            else
                %HACK: Octave uses different mex option names
                cmd = sprintf('mex %s ''%s'' %s -o ''%s''',...
                    mex_flags, files(i).src, objs, tmp_out);
            end
            if opts.verbose > 0, disp(cmd); end
            if ~opts.dryrun
                try
                    eval(cmd);
                catch me
                    if exist(tmp_mex, 'file'), delete(tmp_mex); end
                    if ~opts.keepgoing, rethrow(me); end
                    failed{end+1} = files(i).src; %#ok<AGROW>
                    continue;
                end
                if ~exist(tmp_mex, 'file')
                    error('mexopencv:make', ...
                        'Failed to compile "%s"', files(i).src);
                end
                [ok, msg] = movefile(tmp_mex, files(i).dst, 'f');
                if ~ok
                    error('mexopencv:make', ...
                        'Failed to install "%s": %s', files(i).dst, msg);
                end
            end
        else
            if opts.verbose > 0, fprintf('Skipped "%s"\n', files(i).src); end
        end
        if ~opts.dryrun && ~exist(files(i).dst, 'file')
            error('mexopencv:make', 'Failed to compile "%s"', files(i).src);
        end
    end

    % report the files that failed to build (keepgoing mode)
    if ~isempty(failed)
        fprintf('%d file(s) failed to build:\n', numel(failed));
        fprintf('  %s\n', failed{:});
    end

    % copy the help and class .m files next to the MEX files
    copy_mfiles(opts);
    if opts.helpconv
        convert_help(opts);
    end
    write_contents(opts);

    %HACK: Octave mex command leaves behind temporary obj files in current dir
    if ~opts.dryrun && mexopencv.isOctave()
        leftovers = glob(fullfile(mexopencv.root(),'*.o'));
        if ~isempty(leftovers)
            delete(leftovers{:});
        end
    end

    % check both OpenCV/mexopencv folders are on the appropriate paths
    check_path_opencv(opts);
    check_path_mexopencv(opts);
end

end

%%
% Helper functions for Unix
%

function makefile_unix(opts)
    %MAKEFILE_UNIX  Builds using a makefile on Unix platforms
    %

    options = {
        sprintf('MATLABDIR="%s"', matlabroot())
        ['MEXEXT=' mexext()]
    };
    if mexopencv.isOctave(), options{end+1} = 'WITH_OCTAVE=true'; end
    if opts.opencv_contrib , options{end+1} = 'WITH_CONTRIB=true'; end
    if opts.dryrun         , options{end+1} = '--dry-run'; end
    if opts.force          , options{end+1} = '--always-make'; end
    if opts.verbose < 1    , options{end+1} = '--silent'; end
    if opts.verbose > 1    , options{end+1} = 'CXXFLAGS+=-v'; end
    if opts.debug          , options{end+1} = 'DEBUG=true'; end
    if opts.helpconv       , options{end+1} = 'HELPCONV=true'; end
    if ~isempty(opts.extra), options{end+1} = opts.extra; end
    options = strtrim(sprintf(' %s', options{:}));

    targets = {'all'};
    if opts.clean          , targets = ['clean' targets]; end
    if opts.opencv_contrib , targets{end+1} = 'contrib'; end
    if opts.test           , targets{end+1} = 'test'; end
    targets = strtrim(sprintf(' %s', targets{:}));

    % call Makefile
    cmd = sprintf('make %s %s', options, targets);
    if opts.verbose > 0, disp(cmd); end
    status = system(cmd);
    if status ~= 0
        error('mexopencv:make', ...
            'Build failed: make exited with status %d', status);
    end
end

%%
% Helper functions for Windows
%

function target_clean(opts)
    %TARGET_CLEAN  make clean
    %
    % The build outputs are in <root>/dist/<tag> and <root>/build/obj-<tag>:
    % delete both folders.

    dirs = {mexopencv.distdir(), obj_dir()};
    if opts.verbose > 0, fprintf('Cleaning all generated files...\n'); end
    for i=1:numel(dirs)
        if opts.verbose > 0, disp(dirs{i}); end
        if ~opts.dryrun && exist(dirs{i}, 'dir')
            [ok, msg] = rmdir(dirs{i}, 's');
            if ~ok
                error('mexopencv:make', ...
                    'Failed to delete "%s": %s', dirs{i}, msg);
            end
        end
    end
end

function target_test(opts)
    %TARGET_TEST  make test
    %

    if opts.verbose > 0, fprintf('Running unit-tests...\n'); end
    addpath(mexopencv.distdir());
    if mexopencv.isOctave()
        addpath(fullfile(mexopencv.distdir(), '+cv', 'private'));
    end
    cd(mexopencv.testdir());
    if ~opts.dryrun
        UnitTest(...
            'ContribModules',opts.opencv_contrib, ...
            'Verbosity',opts.verbose, ...
            'DryRun',opts.dryrun, ...
            'Progress',opts.progressbar);
    end
end

function mex_flags = mex_options(opts)
    %MEX_OPTIONS  Construct options string to pass to MEX command
    %
    % See also: mex
    %

    % compiler/linker flags
    [cv_cflags, cv_libs] = pkg_config(opts);
    [comp_flags, link_flags] = compilation_flags(opts);
    mex_flags = sprintf('%s %s %s %s %s %s',...
        comp_flags, link_flags, include_dirs(opts), cv_cflags, cv_libs, opts.extra);

    % large-array-handling API for 64-bit platforms
    %if ~mexopencv.isOctave()
    %    mex_flags = ['-largeArrayDims ' mex_flags];
    %end

    % real/imaginary storage format for complex arrays
    if ~mexopencv.isOctave() && ~verLessThan('matlab', '9.4')
        % keep using the "separate complex storage", as opposed to the
        % "interleaved complex storage" introduced in R2018a
        % (see MX_HAS_INTERLEAVED_COMPLEX)
        mex_flags = ['-R2017b ' mex_flags];
    end

    % verbosity
    if opts.verbose > 1
        % verbose mex output
        mex_flags = ['-v ' mex_flags];
    elseif opts.verbose < 1 && ~mexopencv.isOctave() && ~verLessThan('matlab', '8.3')
        % suppress mex messages (only R2014a and up)
        mex_flags = ['-silent ' mex_flags];
    end

    % debug vs. optimized builds
    if opts.debug
        mex_flags = ['-g ' mex_flags];
    else
        if ~mexopencv.isOctave()
            mex_flags = ['-O ' mex_flags];
        else
            mex_flags = ['-O2 -s ' mex_flags];
        end
    end
end

function cflags = include_dirs(opts)
    %INCLUDE_DIRS  constructs compiler flag for mexopencv include directories
    %

    I_path = {};

    % MCVROOT\include\*.hpp
    I_path{end+1} = fullfile(core_dir(),'include');

    % MCVROOT\opencv_contrib\include\*.hpp
    if opts.opencv_contrib
        I_path{end+1} = fullfile(contrib_dir(),'include');
    end

    % all combined as string in "-Idir1 -Idir2" format
    cflags = strtrim(sprintf(' -I''%s''', I_path{:}));
end

function [cflags,libs] = pkg_config(opts)
    %PKG_CONFIG  constructs OpenCV-related option flags for Windows
    %

    I_path = fullfile(opts.opencv_path, 'include');
    if ~isdir(I_path)
        error('mexopencv:make', 'OpenCV include path not found: %s', I_path);
    end

    L_path = fullfile(opts.opencv_path, arch_str(), compiler_str(), 'lib');
    if ~isdir(L_path)
        L_path = fullfile(opts.opencv_path, 'lib');
        if ~isdir(L_path)
            error('mexopencv:make', 'OpenCV library path not found: %s', L_path);
        end
    end

    l_options = strcat({' -l'}, lib_names(L_path));
    if opts.debug
        l_options = strcat(l_options, 'd');    % link against debug binaries
    end
    l_options = [l_options{:}];

    cflags = sprintf('-I''%s''', I_path);
    libs = sprintf('-L''%s'' %s', L_path, l_options);
end

function s = arch_str()
    %ARCH_STR  return architecture used in mex
    %
    % See also: mexext, computer
    %

    persistent cacheval;
    if isempty(cacheval)
        if ~mexopencv.isOctave()
            pattern64 = '64';
        else
            pattern64 = 'x86_64';
        end
        if isempty(strfind(computer('arch'), pattern64))
            cacheval = 'x86';
        else
            cacheval = 'x64';
        end
    end
    s = cacheval;
end

function s = compiler_str()
    %COMPILER_STR  return compiler shortname
    %
    % See also: mex.getCompilerConfigurations
    %

    if mexopencv.isOctave()
        %NOTE: Octave for Windows is cross-compiled using MinGW
        s = 'mingw';
    else
        s = '';
        cc = mex.getCompilerConfigurations('C++', 'Selected');
        if isempty(cc)
            error('mexopencv:make', 'No C++ compiler selected');
        elseif strcmp(cc.Manufacturer, 'Microsoft')
            if ~isempty(strfind(cc.Name, 'Visual'))  % Visual Studio
                switch cc.Version
                    case '16.0'
                        s = 'vc16';    % VS2019
                    case '15.0'
                        s = 'vc15';    % VS2017
                    case '14.0'
                        s = 'vc14';    % VS2015
                    case '12.0'
                        s = 'vc12';    % VS2013
                    case '11.0'
                        s = 'vc11';    % VS2012
                    case '10.0'
                        s = 'vc10';    % VS2010
                    case '9.0'
                        s = 'vc9';     % VS2008
                    case '8.0'
                        s = 'vc8';     % VS2005
                end
            elseif ~isempty(strfind(cc.Name, 'SDK'))  % Windows SDK
                switch cc.Version
                    case '10.0'
                        s = 'vc14';    % VS2015 (or VS2017)
                    case '8.1'
                        s = 'vc12';    % VS2013
                    case '8.0'
                        s = 'vc11';    % VS2012
                    case '7.1'
                        s = 'vc10';    % VS2010
                    case {'7.0', '6.1'}
                        s = 'vc9';     % VS2008
                    case '6.0'
                        s = 'vc8';     % VS2005
                end
            end
        elseif strcmp(cc.Manufacturer, 'Intel')  % Intel C++ Composer
            % TODO: check IntelCPP versions 11.0, 12.0, 13.0, 15.0, 16.0
            if ~isempty(strfind(cc.Name, 'Visual'))  % Intel + Visual Studio
                tok = regexp(cc.ShortName, 'MSVCPP(\d+)$', 'tokens', 'once');
                if ~isempty(tok)
                    tok = tok{1};
                    switch tok
                        case '150'
                            s = 'vc15';    % VS2017
                        case '140'
                            s = 'vc14';    % VS2015
                        case '120'
                            s = 'vc12';    % VS2013
                        case '110'
                            s = 'vc11';    % VS2012
                        case '100'
                            s = 'vc10';    % VS2010
                        case '90'
                            s = 'vc9';     % VS2008
                        case '80'
                            s = 'vc8';     % VS2005
                    end
                end
            elseif ~isempty(strfind(cc.Name, 'SDK'))  % Intel + Windows SDK
                tok = regexp(cc.ShortName, 'MSSDK(\d+)$', 'tokens', 'once');
                if ~isempty(tok)
                    tok = tok{1};
                    switch tok
                        case '100'
                            s = 'vc14';    % VS2015 (or VS2017)
                        case '81'
                            s = 'vc12';    % VS2013
                        case '80'
                            s = 'vc11';    % VS2012
                        case '71'
                            s = 'vc10';    % VS2010
                        case {'70', '61'}
                            s = 'vc9';     % VS2008
                        case '60'
                            s = 'vc8';     % VS2005
                    end
                end
            end
        elseif strcmp(cc.Manufacturer, 'GNU')  % MinGW (GNU GCC)
            s = 'mingw';
        end
        if isempty(s)
            error('mexopencv:make', 'Unsupported C++ compiler: %s', cc.Name);
        end
    end
end

function [comp_flags,link_flags] = compilation_flags(opts)
    %COMPILATION_FLAGS  return compiler/linker flags passed directly to them
    %
    % See also: mex.getCompilerConfigurations
    %

    % additional flags. default none
    comp_flags = {};
    link_flags = {};

    if ~mexopencv.isOctave()
        % override _SECURE_SCL for VS versions prior to VS2010,
        % or when linking against debug OpenCV binaries
        c = mex.getCompilerConfigurations('C++', 'Selected');
        isVS = strcmp(c.Manufacturer,'Microsoft') && ~isempty(strfind(c.Name,'Visual'));
        if isVS && (str2double(c.Version) < 10 || opts.debug)
            comp_flags{end+1} = '/D_SECURE_SCL=1';
        end
        % link against debug CRT
        if isVS && opts.debug
            comp_flags{end+1} = '/MDd';
        end
        % C++17 is required by the project headers; MSVC and Unix-style
        % frontends spell the flag differently.
        if isVS
            comp_flags{end+1} = '/std:c++17';
        else
            comp_flags{end+1} = '-std=c++17';
        end
    else
        % Octave no longer needs -fpermissive: all project sources compile
        % cleanly with the C++17 standard flags used by the Makefile.
        comp_flags{end+1} = '-std=c++17';
    end

    % show all compiler warnings
    if opts.verbose > 2
        comp_flags{end+1} = '-Wall';
        if mexopencv.isOctave()
            comp_flags{end+1} = '-Wextra';
        end
    end

    % show verbose output from compiler/linker
    if opts.verbose > 3
        if ~mexopencv.isOctave()
            comp_flags{end+1} = '/showIncludes';
            link_flags{end+1} = '/VERBOSE';
        else
            comp_flags{end+1} = '--verbose';
            link_flags{end+1} = '-Wl,--verbose';
        end
    end

    % construct the output strings
    comp_flags = strtrim(sprintf(' %s',comp_flags{:}));
    link_flags = strtrim(sprintf(' %s',link_flags{:}));
    if ~isempty(comp_flags)
        if ~mexopencv.isOctave()
            comp_flags = ['COMPFLAGS="$COMPFLAGS ' comp_flags '"'];
        else
            %HACK: mex/mkoctfile in Octave do not support directly passing
            % options to compiler/linker, instead we use environment variables
            if ~opts.dryrun
                setenv('CFLAGS', strtrim([getenv('CFLAGS') ' ' comp_flags]));
                setenv('CXXFLAGS', strtrim([getenv('CXXFLAGS') ' ' comp_flags]));
            end
            comp_flags = '';
        end
    end
    if ~isempty(link_flags)
        if ~mexopencv.isOctave()
            link_flags = ['LINKFLAGS="$LINKFLAGS ' link_flags '"'];
        else
            %HACK
            if ~opts.dryrun
                setenv('LDFLAGS', strtrim([getenv('LDFLAGS') ' ' link_flags]));
            end
            link_flags = '';
        end
    end
end

function restore_compiler_env(old)
    %RESTORE_COMPILER_ENV  Restore CFLAGS/CXXFLAGS/LDFLAGS saved earlier
    %

    names = fieldnames(old);
    for i = 1:numel(names)
        setenv(names{i}, old.(names{i}));
    end
end

function l = lib_names(L_path)
    %LIB_NAMES  return library names
    %

    if ~mexopencv.isOctave()
        d = dir(fullfile(L_path, 'opencv_*.lib'));
        l = unique(regexprep({d.name}, 'd?\.lib$', ''));
    else
        d = dir(fullfile(L_path, 'libopencv_*.a'));
        l = unique(regexprep({d.name}, 'd?(?:\.dll)?\.a$', ''));
        l = regexprep(l, '^(?:lib)?', '');
    end
    if isempty(l)
        error('mexopencv:make', 'Failed to find OpenCV libraries in %s', L_path)
    end
end

function archive_objects(libfile, objfiles, opts)
    %ARCHIVE_OBJECTS  Create a static library from object files (Octave only)
    %
    % See also: ar
    %

    ar = fullfile(matlabroot(), 'bin', 'ar.exe');
    if ~exist(ar, 'file')
        ar = 'ar';  % from the PATH
    end
    cmd = sprintf('"%s" -crs "%s"', ar, libfile);
    cmd = [cmd sprintf(' "%s"', objfiles{:})];
    if opts.verbose > 0, disp(cmd); end
    if opts.dryrun, return; end
    if exist(libfile, 'file'), delete(libfile); end
    [status, out] = system(cmd);
    if status ~= 0
        error('mexopencv:make', 'Failed to create "%s": %s', libfile, out);
    end
end

function r = compile_needed(src, dst, opts)
    %COMPILE_NEEDED  check timestamps
    %

    if opts.force
        r = true;
    elseif ~exist(dst, 'file')
        r = true;
    else
        d1 = dir(src);
        d2 = dir(dst);
        r = (d1.datenum >= d2.datenum);
    end
end

function o = objext()
    %OBJEXT  Extension for object files compiled in C/C++
    %
    % See also: mexext
    %

    if ~mexopencv.isOctave()
        o = 'obj';
    else
        o = 'o';
    end
end

function files = prepare_source_files(dir_src, src_ext, dir_dst, dst_ext)
    %PREPARE_SOURCE_FILES  Lists source files and corresponding targets
    %

    % get directory listing of sources
    f = dir(fullfile(dir_src,['*.' src_ext]));
    % On Windows, the wildcard also matches 8.3 short names, so a disabled
    % wrapper such as "foo.cpp_" would be listed: keep exact extensions only.
    f = f(~cellfun(@isempty, regexp({f.name}, ['\.' src_ext '$'], 'once')));

    % base filenames
    [~,names] = cellfun(@fileparts, {f.name}, 'UniformOutput',false);

    % full source filenames
    srcs = cellfun(@(n) fullfile(dir_src,[n '.' src_ext]), names, 'Uniform',false);

    % destionation filenames (w/o extension)
    outs = cellfun(@(n) fullfile(dir_dst,n), names, 'Uniform',false);

    % full destination filenames (w/ extension)
    dsts = strcat(outs, ['.' dst_ext]);

    % return structure
    files = struct('name',names, 'src',srcs, 'dst',dsts, 'out',outs);
end

function d = core_dir()
    %CORE_DIR  Sources of the core wrappers: src/opencv

    d = fullfile(mexopencv.root(), 'src', 'opencv');
end

function d = contrib_dir()
    %CONTRIB_DIR  Sources of the opencv_contrib wrappers: src/opencv-contrib

    d = fullfile(mexopencv.root(), 'src', 'opencv-contrib');
end

function d = obj_dir()
    %OBJ_DIR  Folder of the intermediate files (objects, libMxArray.a)
    %
    % Same tag as the output folder: build/obj-<tag>

    [~, tag] = mexopencv.distdir();
    d = fullfile(mexopencv.root(), 'build', ['obj-' tag]);
end

function make_folder(d, opts)
    %MAKE_FOLDER  Create a folder (and its parents) unless in a dry-run

    if ~opts.dryrun && exist(d, 'dir') ~= 7
        [ok, msg] = mkdir(d);
        if ~ok
            error('mexopencv:make', 'Failed to create "%s": %s', d, msg);
        end
    end
end

function files = collect_mxarray_files(opts)
    %COLLECT_MXARRAY_FILES  Collect all source files for MxArray library
    %

    files = {};

    % MCVROOT\src\opencv\*.cpp
    files{end+1} = prepare_source_files(...
        core_dir(), 'cpp', ...
        obj_dir(), objext());

    if opts.opencv_contrib
        % MCVROOT\src\opencv-contrib\*.cpp
        files{end+1} = prepare_source_files(...
            contrib_dir(), 'cpp', ...
            fullfile(obj_dir(),'contrib'), objext());
    end

    % all combined as an array of structs
    files = [files{:}];
end

function files = collect_mex_files(opts)
    %COLLECT_MEX_FILES  Collect all source files to be compiled into MEX
    %
    % The core and the contrib MEX files go to the same folders of the
    % output tree (dist/<tag>/+cv).

    dist = mexopencv.distdir();
    files = {};

    % MCVROOT\src\opencv\+cv\*.cpp
    files{end+1} = prepare_source_files(...
        fullfile(core_dir(),'+cv'), 'cpp', ...
        fullfile(dist,'+cv'), mexext());

    % MCVROOT\src\opencv\+cv\private\*.cpp
    files{end+1} = prepare_source_files(...
        fullfile(core_dir(),'+cv','private'), 'cpp', ...
        fullfile(dist,'+cv','private'), mexext());

    % MCVROOT\src\opencv\+cv\+test\private\*.cpp
    files{end+1} = prepare_source_files(...
        fullfile(core_dir(),'+cv','+test','private'), 'cpp', ...
        fullfile(dist,'+cv','+test','private'), mexext());

    if opts.opencv_contrib
        % MCVROOT\src\opencv-contrib\+cv\*.cpp
        files{end+1} = prepare_source_files(...
            fullfile(contrib_dir(),'+cv'), 'cpp', ...
            fullfile(dist,'+cv'), mexext());

        % MCVROOT\src\opencv-contrib\+cv\private\*.cpp
        files{end+1} = prepare_source_files(...
            fullfile(contrib_dir(),'+cv','private'), 'cpp', ...
            fullfile(dist,'+cv','private'), mexext());
    end

    % all combined as an array of structs
    files = [files{:}];

    % a name built twice would silently overwrite one MEX-file
    dsts = {files.dst};
    [~, ia] = unique(dsts);
    if numel(ia) ~= numel(dsts)
        dup = dsts; dup(ia) = [];
        error('mexopencv:make', ...
            'MEX-file(s) in both core and opencv_contrib: %s', ...
            strjoin(dup, ', '));
    end
end

function copy_mfiles(opts)
    %COPY_MFILES  Copy the .m files of the package to the output tree
    %
    % src/opencv/+cv/*.m (and src/opencv-contrib/+cv/*.m with contrib) go to
    % dist/<tag>/+cv, so that "help cv.add" finds the text next to the MEX-file.
    % The .m_ files (disabled wrappers) are not copied.

    dist = mexopencv.distdir();
    srcdirs = {fullfile(core_dir(),'+cv')};
    if opts.opencv_contrib
        srcdirs{end+1} = fullfile(contrib_dir(),'+cv');
    end
    sub = {'', fullfile('+test')};
    seen = {};
    for i=1:numel(srcdirs)
        for k=1:numel(sub)
            f = dir(fullfile(srcdirs{i}, sub{k}, '*.m'));
            f = f(~cellfun(@isempty, regexp({f.name}, '\.m$', 'once')));
            f = f(~[f.isdir]);
            for j=1:numel(f)
                rel = fullfile(sub{k}, f(j).name);
                if any(strcmp(rel, seen))
                    error('mexopencv:make', ...
                        '%s is in both core and opencv_contrib', rel);
                end
                seen{end+1} = rel; %#ok<AGROW>
                src = fullfile(srcdirs{i}, rel);
                dst = fullfile(dist, '+cv', rel);
                if compile_needed(src, dst, opts)
                    if opts.verbose > 1, fprintf('Copy "%s"\n', src); end
                    if opts.dryrun, continue; end
                    make_folder(fileparts(dst), opts);
                    % the destination is the folder: copyfile of Octave on
                    % Windows (xcopy) asks whether a file name is a file
                    [ok, msg] = copyfile(src, fileparts(dst), 'f');
                    if ~ok
                        error('mexopencv:make', ...
                            'Failed to copy "%s": %s', src, msg);
                    end
                end
            end
        end
    end
end

function write_contents(opts)
    %WRITE_CONTENTS  Write dist/<tag>/Contents.m, the list of what was built

    if opts.dryrun
        return;
    end
    dist = mexopencv.distdir();
    try
        mexopencv.contents(fullfile(dist, 'Contents.m'), 'Dist', dist);
    catch me
        % the build is good, but the packaging scripts need this file
        warning('mexopencv:make', 'Contents.m was not written: %s', me.message);
    end
end

function convert_help(opts)
    %CONVERT_HELP  Convert the help of the copied .m files to Texinfo (Octave)
    %
    % Runs utils/helpconv on dist/<tag>/+cv. The tool changes nothing in a file
    % that is a class or is already Texinfo (exit status 2): that is not an error.

    if ~mexopencv.isOctave()
        error('mexopencv:make', ...
            'The helpconv option converts the help to Texinfo, for Octave only.');
    end
    folder = fullfile(mexopencv.distdir(), '+cv');
    python = find_python();
    if isempty(python)
        error('mexopencv:make', ['helpconv: no Python 3.10 or later found ' ...
            '(tried python3, python, py -3)']);
    end
    cmd = sprintf('%s -m helpconv m2texi --in-place --quiet "%s" 2>&1', ...
        python, folder);
    if opts.verbose > 0, disp(cmd); end
    if opts.dryrun, return; end
    saved = {getenv('PYTHONPATH'), getenv('PYTHONUTF8')};
    cleanup = onCleanup(@() cellfun(@setenv, {'PYTHONPATH','PYTHONUTF8'}, saved));
    setenv('PYTHONPATH', fullfile(mexopencv.root(), 'utils', 'helpconv', 'src'));
    setenv('PYTHONUTF8', '1');
    [status, out] = system(cmd);
    if status ~= 0 && status ~= 2
        error('mexopencv:make', 'helpconv failed (status %d): %s', status, out);
    end
end

function python = find_python()
    %FIND_PYTHON  The command that starts a Python 3.10 or later, or ''

    if ispc()
        % a native Windows Python, not the MSYS one bundled with Octave
        check = 'import sys; sys.exit(not (sys.version_info >= (3, 10) and sys.platform == ''win32''))';
        candidates = {'py -3', 'python'};
        null = 'NUL';
    else
        check = 'import sys; sys.exit(not sys.version_info >= (3, 10))';
        candidates = {'python3', 'python'};
        null = '/dev/null';
    end
    python = '';
    for i=1:numel(candidates)
        cmd = sprintf('%s -c "%s" > %s 2>&1', candidates{i}, check, null);
        if system(cmd) == 0
            python = candidates{i};
            return;
        end
    end
end

function check_path_opencv(opts)
    %CHECK_PATH_OPENCV  check OpenCV bin folder is on the system PATH environment variable
    %
    % See also: getenv, setenv
    %

    % check system PATH environment variable
    cv_folder = fullfile(opts.opencv_path, arch_str(), compiler_str(), 'bin');
    p = getenv('PATH');
    C = textscan(p, '%s', 'Delimiter',pathsep());
    if ~any(strcmpi(cv_folder, C{1}))
        % reminder
        if opts.verbose > 0
            disp('To finish the setup, add OpenCV bin folder to the system');
            disp('PATH, then restart MATLAB for changes to take effect.');
            fprintf(' set PATH=%%PATH%%;%s\n', cv_folder);
        end

        % append opencv to PATH temporarily for this session
        if ~opts.dryrun
            setenv('PATH', [p pathsep() cv_folder]);
        end
    end
end

function check_path_mexopencv(opts)
    %CHECK_PATH_MEXOPENCV  check mexopencv is on MATLAB search path
    %
    % Two folders are needed: the repository root (+mexopencv, test data, ...)
    % and the output folder dist/<tag> (the +cv package). Octave also needs
    % dist/<tag>/+cv/private for the MEX back ends of the classes.
    %
    % See also: path, addpath
    %

    C = textscan(path(), '%s', 'Delimiter',pathsep());
    wanted = {mexopencv.root(), mexopencv.distdir()};
    if mexopencv.isOctave()
        wanted{end+1} = fullfile(mexopencv.distdir(), '+cv', 'private');
    end
    for i=1:numel(wanted)
        if ~any(strcmpi(wanted{i}, C{1}))
            % reminder
            if opts.verbose > 0
                if i == 1
                    disp('To use mexopencv, add these folders to the search path.');
                end
                fprintf(' addpath(''%s'')\n', wanted{i});
            end

            % add it temporarily for this session
            if ~opts.dryrun && exist(wanted{i}, 'dir') == 7
                addpath(wanted{i}, '-end');
            end
        end
    end
end

function p = default_opencv_path()
    %DEFAULT_OPENCV_PATH  OpenCV install prefix used when none is given
    %
    % Prefers the OpenCV built by scripts/windows/build_opencv_octave.ps1
    % (dist/opencv-windows-x86_64), otherwise the conventional C:\opencv\build.
    %

    [~, tag] = mexopencv.distdir();
    p = fullfile(mexopencv.root(), 'dist', regexprep(tag, '^[a-z]+-', 'opencv-'));
    if ~isdir(fullfile(p, 'include'))
        p = 'C:\opencv\build';
    end
end

function tf = default_progressbar()
    %DEFAULT_PROGRESSBAR  Show the progress bar only when a GUI is available
    %
    % waitbar needs a graphical session; octave-cli has none.
    %

    tf = true;
    if mexopencv.isOctave() && exist('isguirunning', 'builtin') && ~isguirunning()
        tf = false;
    end
end

%%
% Helper function to parse options
%

function opts = getargs(varargin)
    %GETARGS  Process parameter name/value pairs
    %
    % See also: inputParser
    %

    % default values
    opts.opencv_path = default_opencv_path();  % OpenCV location
    opts.opencv_contrib = false;     % optional/extra OpenCV modules
    opts.clean = false;              % clean mode
    opts.test = false;               % unittest mode
    opts.dryrun = false;             % dry run mode
    opts.force = false;              % force recompilation of all files
    opts.verbose = 1;                % output verbosity
    opts.progressbar = default_progressbar();  % progress bar GUI during compilation
    opts.debug = false;              % enable debug symbols in MEX-files
    opts.extra = '';                 % extra options to be passed to MAKE (Unix only)
    opts.keepgoing = false;          % continue after a failed compilation (Windows only)
    opts.helpconv = false;           % convert the help of the copied .m files to Texinfo

    nargs = length(varargin);
    if mod(nargs,2) ~= 0
        error('mexopencv:make', 'Wrong number of arguments.');
    end

    % parse options
    for i=1:2:nargs
        pname = varargin{i};
        val = varargin{i+1};
        switch lower(pname)
            case 'opencv_path'
                opts.opencv_path = char(val);
            case 'opencv_contrib'
                opts.opencv_contrib = logical(val);
            case 'clean'
                opts.clean = logical(val);
            case 'test'
                opts.test = logical(val);
            case 'dryrun'
                opts.dryrun = logical(val);
            case 'force'
                opts.force = logical(val);
            case 'verbose'
                opts.verbose = double(val);
            case 'progress'
                opts.progressbar = logical(val);
            case 'extra'
                opts.extra = char(val);
            case 'debug'
                opts.debug = logical(val);
            case 'keepgoing'
                opts.keepgoing = logical(val);
            case 'helpconv'
                opts.helpconv = logical(val);
            otherwise
                error('mexopencv:make', 'Invalid parameter name:  %s.', pname);
        end
    end
end
