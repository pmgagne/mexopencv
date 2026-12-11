function txt = contents(filename)
    %CONTENTS  Generate the Contents.m file of mexopencv
    %
    %     txt = mexopencv.contents()
    %     mexopencv.contents(filename)
    %
    % ## Input
    % * __filename__ file to write. If omitted, nothing is written.
    %
    % ## Output
    % * __txt__ text of the `Contents.m` file: one line for every `+cv/*.m`
    %   file of `src/opencv` and `src/opencv-contrib`, grouped by repository and
    %   OpenCV module, with the summary line (H1) of its help.
    %
    % The list is read from the sources, so it does not need a build, and it
    % works in both MATLAB and Octave (`MDoc('-contents')` needs MATLAB and the
    % built `+cv` package). The module of a function or class is the `@ingroup`
    % of its C++ source. A `.m` file without C++ source (a subclass written in
    % MATLAB code, or a function calling `cv.Net`) takes the module of its
    % superclass, of the first `cv.*` it uses or of its MEX back end `Name_`.
    %
    % The first lines (`Version`) are read by `ver` in MATLAB, and by the
    % packaging scripts, which also build the `INDEX` of the Octave package from
    % this file.
    %
    % See also: mexopencv.root, MDoc
    %

    narginchk(0, 1);
    root = mexopencv.root();

    % the .m files of each repository, and the folder of their C++ sources
    repos = {'opencv', 'opencv_contrib'};
    dirs = {fullfile(root, 'src', 'opencv', '+cv'), ...
            fullfile(root, 'src', 'opencv-contrib', '+cv')};

    names = {};
    descs = {};
    mods = {};
    reps = {};
    for r = 1:numel(dirs)
        f = dir(fullfile(dirs{r}, '*.m'));
        n = regexprep({f.name}, '\.m$', '');
        n = n(~strcmp(n, 'Contents'));
        for i = 1:numel(n)
            names{end+1,1} = n{i}; %#ok<AGROW>
            descs{end+1,1} = h1_line(fullfile(dirs{r}, [n{i} '.m']), n{i}); %#ok<AGROW>
            mods{end+1,1} = module_of(dirs, n{i}, 0); %#ok<AGROW>
            reps{end+1,1} = repos{r}; %#ok<AGROW>
        end
    end
    if isempty(names)
        error('mexopencv:contents', 'No +cv/*.m file found in "%s".', root);
    end
    unknown = cellfun(@isempty, mods);
    if any(unknown)
        error('mexopencv:contents', 'No OpenCV module for: %s', ...
            strjoin(names(unknown), ', '));
    end

    % each entry is "name - text", aligned on the longest name
    width = max(cellfun(@numel, names)) + numel('cv.');
    frmt = ['%%   %-' int2str(width) 's - %s\n'];

    lines = {};
    for r = 1:numel(repos)
        inrepo = strcmp(reps, repos{r});
        lines{end+1} = ['%% ' repos{r} ':']; %#ok<AGROW>
        lines{end+1} = '%'; %#ok<AGROW>
        for m = unique(mods(inrepo))'
            sel = find(inrepo & strcmp(mods, m{1}));
            [~, order] = sort(names(sel));   % ASCII order: cv.Rect before cv.abs
            sel = sel(order);
            block = '';
            for i = sel'
                block = [block sprintf(frmt, ['cv.' names{i}], descs{i})]; %#ok<AGROW>
            end
            lines{end+1} = ['% ' m{1} ':']; %#ok<AGROW>
            lines{end+1} = [block '%']; %#ok<AGROW>
        end
    end

    version = opencv_version(root);
    txt = strjoin([{'% mexopencv', ...
        sprintf('%% Version %s (OpenCV %s)', version, version), '%'}, ...
        lines, {''}], sprintf('\n'));

    if nargin > 0
        fid = fopen(filename, 'w');
        if fid < 0
            error('mexopencv:contents', 'Cannot open "%s" for writing.', filename);
        end
        cleaner = onCleanup(@() fclose(fid));
        fwrite(fid, txt);
    end
end

function str = h1_line(mfile, name)
    %H1_LINE  Summary of the first comment line, "%NAME  summary"

    str = '';
    lines = strsplit(strrep(fileread(mfile), char(13), ''), sprintf('\n'));
    for i = 1:numel(lines)
        line = strtrim(lines{i});
        if isempty(line) || strncmp(line, 'function', 8) || strncmp(line, 'classdef', 8)
            continue;
        end
        if line(1) ~= '%'
            break;
        end
        line = strtrim(regexprep(line, '^%+', ''));
        % remove the name (case is not significant in a help stub), then a dash
        tok = regexp(line, '^(\S+)\s+(.*)$', 'tokens', 'once');
        if ~isempty(tok) && (strcmpi(tok{1}, name) || strcmp(tok{1}, upper(tok{1})))
            line = tok{2};
        end
        str = strtrim(regexprep(line, '^-\s+', ''));
        break;
    end
end

function mod = module_of(dirs, name, depth)
    %MODULE_OF  OpenCV module (@ingroup) of a function or class

    mod = '';
    if depth > 8
        return;
    end
    for i = 1:numel(dirs)
        % a MEX function name.cpp, or the back end of a class private/name_.cpp
        for cppfile = {fullfile(dirs{i}, [name '.cpp']), ...
                       fullfile(dirs{i}, 'private', [name '_.cpp'])}
            if exist(cppfile{1}, 'file') == 2
                tok = regexp(fileread(cppfile{1}), '@ingroup[ \t]+(\w+)', 'tokens', 'once');
                if ~isempty(tok)
                    mod = tok{1};
                    return;
                end
            end
        end
    end

    % MATLAB code only: the superclass, or the first cv.* that is used
    for i = 1:numel(dirs)
        mfile = fullfile(dirs{i}, [name '.m']);
        if exist(mfile, 'file') ~= 2
            continue;
        end
        text = strrep(fileread(mfile), char(13), '');
        tok = regexp(text, '(?m)^\s*classdef[^\n]*<\s*cv\.(\w+)', 'tokens', 'once');
        if isempty(tok)
            code = regexprep(text, '(?m)%[^\n]*$', '');
            % cv.Name, or the MEX back end Name_(...) of a class
            tok = regexp(code, '(?:\<cv\.(\w+)|\<(\w+)_\()', 'tokens');
            tok = cellfun(@(c) [c{:}], tok, 'UniformOutput', false);
            tok = unique(tok, 'stable');
            tok = tok(~strcmp(tok, name));
        else
            tok = tok(1);
        end
        for k = 1:numel(tok)
            mod = module_of(dirs, tok{k}, depth + 1);
            if ~isempty(mod)
                return;
            end
        end
    end
end

function version = opencv_version(root)
    %OPENCV_VERSION  OpenCV version, from the headers of the submodule

    hpp = fullfile(root, 'third_party', 'opencv', 'modules', 'core', 'include', ...
        'opencv2', 'core', 'version.hpp');
    if exist(hpp, 'file') ~= 2
        error('mexopencv:contents', ...
            'Cannot find "%s": initialize the submodule third_party/opencv.', hpp);
    end
    text = fileread(hpp);
    v = cell(1, 3);
    for i = 1:3
        key = {'MAJOR', 'MINOR', 'REVISION'}{i};
        tok = regexp(text, ['#define\s+CV_VERSION_' key '\s+(\d+)'], 'tokens', 'once');
        if isempty(tok)
            error('mexopencv:contents', 'CV_VERSION_%s not found in "%s".', key, hpp);
        end
        v{i} = tok{1};
    end
    version = strjoin(v, '.');
end
