classdef TestBuildL18
    %TestBuildL18  Build failures must propagate and never fake success

    methods (Static)
        function test_make_propagates_missing_package
            TestBuildL18.require_make();
            try
                mexopencv.make('extra', ...
                    'PKG_CONFIG_OPENCV=__mexopencv_missing_pkg__', ...
                    'verbose', 0);
            catch e
                assert(strcmp(e.identifier, 'mexopencv:make'), ...
                    'unexpected error identifier: %s', e.identifier);
                assert(~isempty(strfind(e.message, 'status')));
                return;
            end
            error('UnitTest:Fail', ...
                'A missing OpenCV pkg-config package must fail the build');
        end

        function test_make_propagates_missing_compiler
            TestBuildL18.require_make();
            try
                mexopencv.make('extra', 'MEX=/__mexopencv_missing_compiler__', ...
                    'force', true, 'verbose', 0);
            catch e
                assert(strcmp(e.identifier, 'mexopencv:make'), ...
                    'unexpected error identifier: %s', e.identifier);
                return;
            end
            error('UnitTest:Fail', ...
                'A missing MEX compiler must fail the build');
        end

        function test_dryrun_does_not_modify
            TestBuildL18.require_make();
            target = fullfile(mexopencv.distdir(), '+cv', 'add.mex');
            if exist(target, 'file') ~= 3
                error('mexopencv:testskip', 'add.mex is not built');
            end
            before = TestBuildL18.signature(target);

            mexopencv.make('dryrun', true, 'verbose', 0);

            after = TestBuildL18.signature(target);
            assert(isequal(before, after), ...
                'dry-run must not modify existing MEX-files');
        end

        function test_failed_compile_preserves_old_binary
            TestBuildL18.require_make();
            repo = mexopencv.root();
            dist = mexopencv.distdir();
            target = fullfile(dist, '+cv', 'add.mex');
            src = fullfile(repo, 'src', 'opencv', '+cv', 'add.cpp');
            if exist(target, 'file') ~= 3
                error('mexopencv:testskip', 'add.mex is not built');
            end
            before = TestBuildL18.signature(target);

            % Force this one wrapper to rebuild with an invalid flag.
            system(sprintf('touch "%s"', src));
            rebuild = sprintf(['cd "%s" && make MATLABDIR="%s" ' ...
                'MEXEXT=%s WITH_OCTAVE=1 DIST="%s" "%s"'], ...
                repo, matlabroot(), mexext(), dist, target);
            cleanObj = onCleanup(@() system(rebuild));
            cmd = sprintf(['cd "%s" && make MATLABDIR="%s" ' ...
                'MEXEXT=%s WITH_OCTAVE=1 ' ...
                'DIST="%s" CXXFLAGS=--mexopencv-invalid-flag "%s" 2>&1'], ...
                repo, matlabroot(), mexext(), dist, target);
            [status, output] = system(cmd);

            assert(status ~= 0, 'invalid compile flags must fail the build');
            assert(~isempty(strfind(output, 'Error')), ...
                'the compile error must be visible');

            after = TestBuildL18.signature(target);
            assert(isequal(before, after), ...
                'a failed build must preserve the previous MEX-file');
            assert(isempty(dir(fullfile(dist, '+cv', 'add.tmp.*'))), ...
                'a failed build must not leave temporary outputs behind');
        end
    end

    methods (Static, Access = private)
        function require_make()
            if ispc()
                error('mexopencv:testskip', 'Unix make test');
            end
            [status, ~] = system('command -v make >/dev/null 2>&1');
            if status ~= 0
                error('mexopencv:testskip', 'make is not available');
            end
            % The Makefile locates OpenCV through pkg-config; make the local
            % build tree visible without requiring the caller to export it.
            [~, tag] = mexopencv.distdir();
            pc = fullfile(mexopencv.root(), 'dist', ...
                regexprep(tag, '^[a-z]+-', 'opencv-'), 'lib', 'pkgconfig');
            if exist(pc, 'dir')
                old = getenv('PKG_CONFIG_PATH');
                if isempty(strfind(old, pc))
                    setenv('PKG_CONFIG_PATH', ...
                        [pc pathsep() old]);
                end
            end
        end

        function s = signature(f)
            d = dir(f);
            s = [d.bytes, d.datenum];
        end
    end
end