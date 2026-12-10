classdef TestBuildConfigL19
    %TestBuildConfigL19  C++17, debug flags and configuration invalidation

    methods (Static)
        function test_makefile_and_distdir_agree
            % The Makefile and mexopencv.distdir() compute the output folder
            % independently: they must give the same answer.
            if ~mexopencv.isOctave()
                error('mexopencv:testskip', 'Octave build test');
            end
            repo = TestBuildConfigL19.setup();
            [st, out] = system(sprintf( ...
                'cd "%s" && make -s WITH_OCTAVE=1 print-dist 2>&1', repo));
            assert(st == 0, 'make print-dist failed: %s', out);
            assert(strcmp(strtrim(out), mexopencv.distdir()), ...
                'Makefile: "%s", mexopencv.distdir: "%s"', ...
                strtrim(out), mexopencv.distdir());
        end

        function test_cxx17_and_debug_flags
            repo = TestBuildConfigL19.setup();
            target = fullfile(mexopencv.distdir(), '+cv', 'add.mex');
            base = sprintf(['cd "%s" && make MATLABDIR="%s" MEXEXT=%s ' ...
                'WITH_OCTAVE=1 DIST="%s" -n -B'], ...
                repo, matlabroot(), mexext(), mexopencv.distdir());

            [st, out] = system([base ' "' target '" 2>&1']);
            assert(st == 0, sprintf('dry-run failed: %s', out));
            flags = TestBuildConfigL19.flag_line(out);
            assert(~isempty(strfind(flags, '-std=c++17')), ...
                'the build must pass -std=c++17 explicitly');
            assert(~isempty(regexp(flags, '(^|[\s"])-O2(\s|$)', 'once')), ...
                'the optimized build must use -O2');
            assert(~isempty(regexp(flags, '(^|[\s"])-s(\s|$)', 'once')), ...
                'the optimized build must strip (-s)');

            [st, out] = system([base ' DEBUG=true "' target '" 2>&1']);
            assert(st == 0, sprintf('debug dry-run failed: %s', out));
            flags = TestBuildConfigL19.flag_line(out);
            assert(~isempty(regexp(flags, '(^|[\s"])-g(\s|$)', 'once')), ...
                'the debug build must pass -g');
            assert(isempty(regexp(flags, '(^|[\s"])-s(\s|$)', 'once')), ...
                'the debug build must not strip binaries');
            assert(isempty(regexp(flags, '(^|[\s"])-fpermissive(\s|$)', 'once')), ...
                '-fpermissive is no longer needed');
        end

        function test_header_change_rebuilds
            tmp = TestBuildConfigL19.fake_project();
            cleanObj = onCleanup(@() TestBuildConfigL19.remove_tree(tmp));

            target = TestBuildConfigL19.fake_target(tmp);
            [st, out] = TestBuildConfigL19.run_fake(tmp, 'ONE');
            assert(st == 0, 'initial fake build failed: %s', out);
            assert(exist(target, 'file') > 0);
            first = TestBuildConfigL19.stamp(target);

            % Same configuration, no source change: must not rebuild.
            [st, out] = TestBuildConfigL19.run_fake(tmp, 'ONE');
            assert(st == 0, out);
            assert(isequal(TestBuildConfigL19.stamp(target), first), ...
                'an unchanged configuration must not rebuild');

            % Header change in the test copy: must rebuild.
            pause(1.1);
            system(sprintf('touch "%s"', ...
                fullfile(tmp, 'src', 'opencv', 'include', 'dummy.hpp')));
            [st, out] = TestBuildConfigL19.run_fake(tmp, 'ONE');
            assert(st == 0, out);
            second = TestBuildConfigL19.stamp(target);
            assert(second(2) > first(2), ...
                'a header change must invalidate dependent targets');
        end

        function test_config_change_rebuilds
            tmp = TestBuildConfigL19.fake_project();
            cleanObj = onCleanup(@() TestBuildConfigL19.remove_tree(tmp));

            target = TestBuildConfigL19.fake_target(tmp);
            [st, out] = TestBuildConfigL19.run_fake(tmp, 'ONE');
            assert(st == 0, out);
            first = TestBuildConfigL19.stamp(target);

            pause(1.1);
            [st, out] = TestBuildConfigL19.run_fake(tmp, 'TWO');
            assert(st == 0, out);
            second = TestBuildConfigL19.stamp(target);
            assert(second(2) > first(2), ...
                'a compiler flag change must rebuild objects and targets');
        end

        function test_env_preserved_on_error_and_dryrun
            repo = TestBuildConfigL19.setup();
            names = {'CFLAGS', 'CXXFLAGS', 'LDFLAGS'};
            before = cellfun(@getenv, names, 'UniformOutput', false);

            try
                mexopencv.make('extra', ...
                    'PKG_CONFIG_OPENCV=__mexopencv_missing_pkg__', ...
                    'verbose', 0);
            catch
                % expected failure
            end
            after_error = cellfun(@getenv, names, 'UniformOutput', false);
            assert(isequal(before, after_error), ...
                'a failed build must not leave environment changes');

            mexopencv.make('dryrun', true, 'verbose', 0);
            after_dry = cellfun(@getenv, names, 'UniformOutput', false);
            assert(isequal(before, after_dry), ...
                'dry-run must not modify CFLAGS/CXXFLAGS/LDFLAGS');
        end
    end

    methods (Static, Access = private)
        function repo = setup()
            if ispc()
                error('mexopencv:testskip', 'Unix build test');
            end
            [st, ~] = system('command -v make >/dev/null 2>&1');
            if st ~= 0
                error('mexopencv:testskip', 'make is not available');
            end
            repo = mexopencv.root();
            [~, tag] = mexopencv.distdir();
            pc = fullfile(repo, 'dist', regexprep(tag, '^[a-z]+-', 'opencv-'), ...
                'lib', 'pkgconfig');
            if exist(pc, 'dir')
                old = getenv('PKG_CONFIG_PATH');
                if isempty(strfind(old, pc))
                    setenv('PKG_CONFIG_PATH', [pc pathsep() old]);
                end
            end
        end

        function tmp = fake_project()
            repo = TestBuildConfigL19.setup();
            tmp = tempname();
            mkdir(tmp);
            core = fullfile(tmp, 'src', 'opencv');
            mkdir(fullfile(core, 'include'));
            mkdir(fullfile(core, '+cv'));

            copyfile(fullfile(repo, 'Makefile'), fullfile(tmp, 'Makefile'));

            fid = fopen(fullfile(core, 'include', 'dummy.hpp'), 'w');
            fprintf(fid, '#define DUMMY 1\n');
            fclose(fid);
            fid = fopen(fullfile(core, 'dummy.cpp'), 'w');
            fprintf(fid, '#include "dummy.hpp"\nint dummy() { return DUMMY; }\n');
            fclose(fid);
            fid = fopen(fullfile(core, '+cv', 'x.cpp'), 'w');
            fprintf(fid, '#include "dummy.hpp"\nint x() { return DUMMY; }\n');
            fclose(fid);

            mex = fullfile(tmp, 'fake-mex.sh');
            fid = fopen(mex, 'w');
            fprintf(fid, '%s\n', '#!/bin/sh');
            fprintf(fid, '%s\n', 'out=');
            fprintf(fid, '%s\n', 'while [ $# -gt 0 ]; do');
            fprintf(fid, '%s\n', '  case "$1" in');
            fprintf(fid, '%s\n', '    -o) out="$2"; shift 2;;');
            fprintf(fid, '%s\n', '    *) shift;;');
            fprintf(fid, '%s\n', '  esac');
            fprintf(fid, '%s\n', 'done');
            fprintf(fid, '%s\n', '[ -n "$out" ] || exit 1');
            fprintf(fid, '%s\n', 'case "$out" in');
            fprintf(fid, '%s\n', '  *.o) : > "$out";;');
            fprintf(fid, '%s\n', '  *) : > "$out.mex";;');
            fprintf(fid, '%s\n', 'esac');
            fclose(fid);
            system(sprintf('chmod +x "%s"', mex));
        end

        function target = fake_target(tmp)
            % the output folder the Makefile of the scratch project uses
            [st, out] = system(sprintf( ...
                'cd "%s" && make -s WITH_OCTAVE=1 print-dist 2>&1', tmp));
            assert(st == 0, 'make print-dist failed: %s', out);
            target = fullfile(strtrim(out), '+cv', 'x.mex');
        end

        function [st, out] = run_fake(tmp, tag)
            mex = fullfile(tmp, 'fake-mex.sh');
            cmd = sprintf(['cd "%s" && make MEX="%s" MEXEXT=mex ' ...
                'WITH_OCTAVE=1 CXXFLAGS=-D%s "%s" 2>&1'], ...
                tmp, mex, tag, TestBuildConfigL19.fake_target(tmp));
            [st, out] = system(cmd);
        end

        function line = flag_line(out)
            lines = strsplit(out, "\n");
            hit = find(~cellfun(@isempty, strfind(lines, '-std=c++17')), 1);
            assert(~isempty(hit), 'no compiler flag line in build output');
            line = lines{hit};
        end

        function s = stamp(f)
            d = dir(f);
            s = [d.bytes, d.datenum];
        end

        function remove_tree(tmp)
            if exist(tmp, 'dir')
                system(sprintf('rm -rf "%s"', tmp));
            end
        end
    end
end