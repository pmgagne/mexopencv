function [d, tag] = distdir()
    %DISTDIR  Obtain the build output folder of this platform
    %
    %     d = mexopencv.distdir()
    %     [d, tag] = mexopencv.distdir()
    %
    % ## Output
    % * __d__ full path of `<root>/dist/<tag>`. It holds the `+cv` package
    %   (the `.m` and the `.mex` files) that the build produces. Add it to
    %   the path to use the build, next to the repository root:
    %
    %       addpath(mexopencv.root(), mexopencv.distdir());
    %
    % * __tag__ `<interpreter>-<os>-<cpu>`, for example
    %   `octave-windows-x86_64`, `octave-linux-x86_64` or `octave-macos-arm64`
    %   (`matlab-...` under MATLAB). The Makefile computes the same value
    %   (`make print-dist`).
    %
    % The intermediate files (objects, `libMxArray.a`) are in
    % `<root>/build/obj-<tag>`.
    %
    % See also: mexopencv.root, mexopencv.make
    %

    if mexopencv.isOctave()
        interp = 'octave';
        host = computer();   % e.g. x86_64-w64-mingw32, aarch64-apple-darwin23.2.0
        parts = strsplit(host, '-');
        cpu = parts{1};
        if ~isempty(regexp(host, 'mingw|msys|cygwin|windows', 'once'))
            os = 'windows';
        elseif ~isempty(regexp(host, 'linux', 'once'))
            os = 'linux';
        elseif ~isempty(regexp(host, 'darwin', 'once'))
            os = 'macos';
        else
            os = regexprep(host, '[^a-z0-9]+', '');
        end
    else
        interp = 'matlab';
        switch computer('arch')
            case 'win64',  os = 'windows'; cpu = 'x86_64';
            case 'glnxa64', os = 'linux';  cpu = 'x86_64';
            case 'maci64', os = 'macos';   cpu = 'x86_64';
            case 'maca64', os = 'macos';   cpu = 'arm64';
            otherwise
                error('mexopencv:distdir', ...
                    'Unsupported platform: %s', computer('arch'));
        end
    end
    switch cpu
        case {'aarch64', 'arm64'}, cpu = 'arm64';
        case {'x86_64', 'amd64'},  cpu = 'x86_64';
        case {'i386', 'i486', 'i586', 'i686'}, cpu = 'x86';
    end

    tag = [interp '-' os '-' cpu];
    d = fullfile(mexopencv.root(), 'dist', tag);
end
