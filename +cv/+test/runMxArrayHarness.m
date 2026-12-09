function results = runMxArrayHarness(varargin)
%RUNMXARRAYHARNESS  Run the MxArray conversion harness
%
%     runMxArrayHarness()
%     runMxArrayHarness('OptionName', optionValue, ...)
%     results = runMxArrayHarness(...)
%
% Run safe harness cases in the current process and/or run dangerous
% negative cases in isolated Octave sub-processes with a timeout. Each
% sub-process writes its output to a dedicated log file; a negative case
% passes only when the child exits with a non-zero status and its log
% contains the expected case-specific diagnostic text.
%
% The negative mode is Octave-specific (it locates an octave-cli
% executable and needs the OpenCV loader path to be exported).
%
% ## Options
% * __Mode__ which cases to run: 'safe', 'negative', 'boundary',
%   'diagnostics', 'bench' or 'all'. 'all' is safe+negative+boundary;
%   'diagnostics' reports known issues (such as the non-contiguous ROI
%   conversion fixed in L03) without gating; 'bench' times the conversion
%   round trip on a fixed set of shapes and never fails. default 'all'.
% * __Timeout__ timeout in seconds for each sub-process. default 30.
% * __LogDir__ directory for sub-process logs. default a new temporary
%   directory.
% * __Reps__ number of repetitions per shape in 'bench' mode. default 20.
% * __Verbosity__ print one line per case and a summary when positive.
%   default 1.
%
% ## Output
% * __results__ struct array with fields Name, Passed, Duration and
%   Message.
%
% ## Usage
%
%     cv.test.runMxArrayHarness('Mode','safe');
%     r = cv.test.runMxArrayHarness('Mode','all');
%     r = cv.test.runMxArrayHarness('Mode','diagnostics','Verbosity',2);
%     r = cv.test.runMxArrayHarness('Mode','bench','Reps',50);
%
% When called without an output argument, the function throws on failure.
%
% See also: testMxArray1_

% options
opts = parse_options(varargin{:});

% locate the harness MEX-file (private directory of this package)
repo = fileparts(fileparts(fileparts(mfilename('fullpath'))));
privateDir = fullfile(repo, '+cv', '+test', 'private');
addpath(privateDir);

if isempty(opts.LogDir)
    opts.LogDir = tempname();
    mkdir(opts.LogDir);
elseif exist(opts.LogDir, 'dir') ~= 7
    mkdir(opts.LogDir);
end

switch lower(opts.Mode)
    case 'safe'
        results = run_safe(safe_cases(), opts);
    case 'negative'
        results = run_negative(negative_cases(), privateDir, opts);
    case 'boundary'
        results = run_boundary(boundary_cases(), opts);
    case 'diagnostics'
        results = run_diagnostics(diagnostic_cases(), opts);
    case 'bench'
        results = run_bench(opts);
    case 'all'
        results = [run_safe(safe_cases(), opts), ...
            run_negative(negative_cases(), privateDir, opts), ...
            run_boundary(boundary_cases(), opts)];
    otherwise
        error('mexopencv:error', 'Unknown Mode: %s', opts.Mode);
end

passed = all([results.Passed]);
if opts.Verbosity > 0
    fprintf('%d/%d harness cases passed\n', ...
        sum([results.Passed]), numel(results));
end
if nargout == 0 && ~passed
    failed = {results(~[results.Passed]).Name};
    error('mexopencv:error', 'Harness cases failed: %s', ...
        strjoin(failed, ', '));
end
end

%%
function opts = parse_options(varargin)
opts = struct('Mode', 'all', 'Timeout', 30, 'LogDir', '', 'Verbosity', 1, ...
    'Reps', 20);
if mod(numel(varargin), 2) ~= 0
    error('mexopencv:error', 'Wrong number of arguments');
end
for i = 1:2:numel(varargin)
    switch lower(varargin{i})
        case 'mode'
            opts.Mode = varargin{i+1};
        case 'timeout'
            opts.Timeout = varargin{i+1};
        case 'logdir'
            opts.LogDir = varargin{i+1};
        case 'reps'
            opts.Reps = varargin{i+1};
        case 'verbosity'
            opts.Verbosity = varargin{i+1};
        otherwise
            error('mexopencv:error', 'Unknown option: %s', varargin{i});
    end
end
end

%%
function c = mkcase(name, method, args, expr, expected)
c = struct('Name', name, 'Method', method, 'Args', {args}, ...
    'Expr', expr, 'Expected', expected);
end

%%
function cases = safe_cases()
cases = [
    mkcase('validate_dense_real', 'validate_dense_real', ...
        {magic(3)}, '', '')
    mkcase('validate_dense_real_logical', 'validate_dense_real', ...
        {logical([1 0 1])}, '', '')
    mkcase('validate_numeric_scalar', 'validate_numeric_scalar', ...
        {3.14}, '', '')
    mkcase('validate_finite_integer_scalar', ...
        'validate_finite_integer_scalar', {int32(5)}, '', '')
    mkcase('validate_matrix_shape', 'validate_matrix_shape', ...
        {magic(3), 3, 3}, '', '')
    mkcase('validate_image', 'validate_image', ...
        {uint8(zeros(4,5)), 'uint8', 1}, '', '')
    mkcase('validate_image_multichannel', 'validate_image', ...
        {uint8(zeros(4,5,3)), 'uint8', 3}, '', '')
    mkcase('roundtrip_dense', 'roundtrip_dense', {[1 2 3; 4 5 6]}, '', '')
    mkcase('convert_depth', 'convert_depth', {magic(3), 'uint8'}, '', '')
    mkcase('sparse_roundtrip_empty', 'sparse_roundtrip', {sparse(2,2)}, '', '')
    mkcase('sparse_roundtrip_nonzero', 'sparse_roundtrip', ...
        {sparse([1 2], [1 2], [3 4], 2, 2)}, '', '')
    mkcase('sparse_roundtrip_large', 'sparse_roundtrip', ...
        {sparse(1, 1, 42, 1000, 1000)}, '', '')
    mkcase('sparse_roundtrip_gaps', 'sparse_roundtrip', ...
        {sparse([1 4], [1 4], [7 9], 4, 4)}, '', '')
    mkcase('toMat_empty_numeric', 'toMat_empty_check', {zeros(0,3)}, '', '')
    mkcase('toMat_empty_logical', 'toMat_empty_check', {false(0,3)}, '', '')
    mkcase('toVector_empty_numeric', 'toVector_empty_check', ...
        {zeros(0,3)}, '', '')
    mkcase('toVector_empty_logical', 'toVector_empty_check', ...
        {false(0,3)}, '', '')
    mkcase('empty_cell', 'empty_cell_check', {}, '', '')
    mkcase('empty_logical_from_mat', 'empty_logical_from_mat', {}, '', '')
    mkcase('fromMat_2x3', 'fromMat_2x3_check', {}, '', '')
    mkcase('fromMat_roi', 'fromMat_roi_check', {}, '', '')
    mkcase('fromMat_roi_channels3', 'fromMat_roi_channels_check', ...
        {3}, '', '')
    mkcase('fromMat_roi_channels4', 'fromMat_roi_channels_check', ...
        {4}, '', '')
    mkcase('fromMat_roi_float', 'fromMat_roi_float_check', {}, '', '')
    mkcase('fromMat_nd_strided', 'fromMat_nd_strided_check', {}, '', '')
    mkcase('fromMat_temporary', 'fromMat_temporary_check', {}, '', '')
    mkcase('checked_int_size_ok', 'checked_int_size', {100}, '', '')
    mkcase('checked_size_product_ok', 'checked_size_product', ...
        {1000, 1000}, '', '')
    mkcase('checked_channel_count_min', 'checked_channel_count', {1}, '', '')
    mkcase('checked_channel_count_max', 'checked_channel_count', {128}, '', '')
    mkcase('checked_depth_32u', 'checked_depth', {12}, '', '')
    mkcase('toInt_in_range', 'toInt_value', {int32(42)}, '', '')
    mkcase('depth_roundtrip_uint32', 'depth_roundtrip_check', ...
        {uint32([0 2147483647 2147483648 4294967295])}, '', '')
    mkcase('depth_roundtrip_int64', 'depth_roundtrip_check', ...
        {[int64(-4294967296) int64(0) int64(4294967296) ...
          intmax('int64') intmin('int64')]}, '', '')
    mkcase('depth_roundtrip_uint64', 'depth_roundtrip_check', ...
        {[uint64(0) uint64(4294967296) intmax('uint64')]}, '', '')
    mkcase('fromMat_bool', 'fromMat_bool_check', {}, '', '')
    mkcase('fromMat_half', 'fromMat_half_check', {}, '', '')
    mkcase('registry_lifecycle', 'registry_lifecycle', {}, '', '')
    mkcase('dmatch_schema', 'dmatch_schema_check', {}, '', '')
];
end

%%
function cases = diagnostic_cases()
% Known issue: fromMat_roi is expected to be red until L03.
cases = mkcase('fromMat_roi', 'fromMat_roi', {}, '', '');
end

%%
function shapes = bench_shapes()
% Fixed set of conversion shapes for 'bench' mode. 'direct' is the current
% MxArray path; 'legacy' is the pre-L21 permute-based path kept only for
% comparison. The legacy path is contiguous-only.
gray = uint8(reshape(mod(0:1920*1080-1, 256), 1920, 1080));
img3 = uint8(reshape(mod(0:1920*1080*3-1, 256), 1920, 1080, 3));
s3 = single(reshape(mod(1:640*480*3, 97), 640, 480, 3));
t4 = single(reshape(mod(1:224*224*3*8, 97), 224, 224, 3, 8));
t4s = single(reshape(mod(1:16*16*3*8, 97), 16, 16, 3, 8));
shapes = struct( ...
    'Name', {'2-D gray uint8 1920x1080', ...
             '3-ch uint8 1920x1080x3', ...
             '3-ch single 640x480x3', ...
             '4-D single 224x224x3x8', ...
             '4-D single 16x16x3x8', ...
             '2-D tiny 3x3'}, ...
    'Data', {gray, img3, s3, t4, t4s, magic(3)});
end

%%
function results = run_bench(opts)
% Time the base round trip against the legacy conversion. Never gates.
shapes = bench_shapes();
results = struct('Name', {}, 'Passed', {}, 'Duration', {}, 'Message', {});
if opts.Verbosity > 0
    fprintf('%-28s %12s %12s %8s\n', 'shape', 'direct(ms)', ...
        'legacy(ms)', 'ratio');
end
for i = 1:numel(shapes)
    A = shapes(i).Data;
    tdirect = time_fun(@() testMxArray1_('roundtrip', A), opts.Reps);
    tlegacy = time_fun(@() testMxArray1_('roundtrip_legacy', A), opts.Reps);
    ratio = tlegacy / tdirect;
    msg = sprintf('direct=%.3f ms legacy=%.3f ms ratio=%.2f', ...
        tdirect, tlegacy, ratio);
    results(end+1) = struct('Name', shapes(i).Name, 'Passed', true, ...
        'Duration', tdirect, 'Message', msg); %#ok<AGROW>
    if opts.Verbosity > 0
        fprintf('%-28s %12.3f %12.3f %8.2f\n', shapes(i).Name, ...
            tdirect, tlegacy, ratio);
    end
end
end

%%
function t = time_fun(f, reps)
% Warm up, then average reps calls, in milliseconds.
f();
t0 = tic();
for k = 1:reps
    f();
end
t = toc(t0) / reps * 1000;
end

%%
function cases = negative_cases()
% Dense-data conversions must reject these categories before touching a
% dense buffer; each is exercised in its own sub-process.
cases = [
    mkcase('dense_sparse', 'validate_dense_real', {}, ...
        'sparse([1 2], [1 2], [3 4], 2, 2)', 'must be dense')
    mkcase('dense_complex_scalar', 'validate_dense_real', {}, ...
        'complex(1, 2)', 'must be real')
    mkcase('dense_complex_matrix', 'validate_dense_real', {}, ...
        'complex([1 2; 3 4], [0 1; 1 0])', 'must be real')
    mkcase('dense_char', 'validate_dense_real', {}, ...
        '''abc''', 'must be numeric or logical')
    mkcase('numeric_scalar_matrix', 'validate_numeric_scalar', {}, ...
        'magic(3)', 'must be a scalar')
    mkcase('finite_integer_nan', 'validate_finite_integer_scalar', {}, ...
        'NaN', 'must be finite')
    mkcase('finite_integer_inf', 'validate_finite_integer_scalar', {}, ...
        'Inf', 'must be finite')
    mkcase('finite_integer_fraction', ...
        'validate_finite_integer_scalar', {}, '1.5', 'must be an integer')
    mkcase('matrix_shape_wrong', 'validate_matrix_shape', {}, ...
        'magic(2), 3, 3', 'must be a 3x3 matrix')
    mkcase('image_class_wrong', 'validate_image', {}, ...
        'uint8(zeros(4,5)), ''double'', 1', 'must have class ID')
    mkcase('image_channels_wrong', 'validate_image', {}, ...
        'uint8(zeros(4,5)), ''uint8'', 3', 'channel(s)')
    mkcase('toMat_sparse', 'toMat_input', {}, ...
        'sparse([1 2], [1 2], [3 4], 2, 2)', 'MxArray is sparse')
    mkcase('toMat_sparse_empty', 'toMat_input', {}, ...
        'sparse(2,2)', 'MxArray is sparse')
    mkcase('toMat_complex', 'toMat_input', {}, ...
        'complex(1, 2)', 'MxArray is complex')
    mkcase('toVector_sparse', 'toVector_double', {}, ...
        'sparse([1 2], [1 2], [3 4], 2, 2)', 'MxArray is sparse')
    mkcase('toVector_complex', 'toVector_double', {}, ...
        'complex([1 2], [3 4])', 'MxArray is complex')
    mkcase('at_sparse', 'at_double', {}, ...
        'sparse([1], [1], [3], 2, 2)', 'MxArray is sparse')
    mkcase('at_complex', 'at_double', {}, ...
        'complex(1, 2)', 'MxArray is complex')
    mkcase('sparse_logical', 'sparse_roundtrip', {}, ...
        'sparse(logical([1 0; 0 0]))', 'not real 2D double sparse')
    mkcase('null_toMat', 'null_toMat', {}, '', 'MxArray is null')
    mkcase('null_toVector', 'null_toVector', {}, '', 'MxArray is null')
    mkcase('null_at', 'null_at', {}, '', 'MxArray is null')
    mkcase('null_clone', 'null_clone', {}, '', 'MxArray is null')
    mkcase('null_toString', 'null_toString', {}, '', 'MxArray is null')
    mkcase('null_toSparseMat', 'null_toSparseMat', {}, '', 'MxArray is null')
    mkcase('uninitialized_cell', 'uninitialized_cell_toMat', {}, '', ...
        'MxArray is null')
    mkcase('missing_field', 'missing_field', {}, '', 'doesn''t exist')
    mkcase('checked_int_size_overflow', 'checked_int_size', {}, ...
        '2^40', 'int range')
    mkcase('checked_size_product_overflow', 'checked_size_product', {}, ...
        '2^32, 2^32', 'overflows mwSize')
    mkcase('checked_channel_zero', 'checked_channel_count', {}, ...
        '0', 'between 1 and 128')
    mkcase('checked_channel_high', 'checked_channel_count', {}, ...
        '129', 'between 1 and 128')
    mkcase('checked_depth_invalid', 'checked_depth', {}, ...
        '32', 'valid OpenCV depth')
    mkcase('toInt_fraction', 'toInt_value', {}, '1.5', 'not an integer')
    mkcase('toInt_nan', 'toInt_value', {}, 'NaN', 'not finite')
    mkcase('toInt_inf', 'toInt_value', {}, 'Inf', 'not finite')
    mkcase('toInt_above_int32', 'toInt_value', {}, '2^31', 'int range')
    mkcase('toInt_uint32_max', 'toInt_value', {}, ...
        'uint32(4294967295)', 'int range')
    mkcase('toMat_excess_channels', 'toMat_input', {}, ...
        'zeros(2,2,129)', 'channels')
    mkcase('registry_add_empty', 'registry_add_empty', {}, ...
        '', 'Failed to create')
    mkcase('registry_get_unknown', 'registry_get_unknown', {}, ...
        '', 'not found id')
    mkcase('registry_double_delete', 'registry_double_delete', {}, ...
        '', 'not found id')
    mkcase('registry_wrong_type', 'registry_wrong_type', {}, ...
        '', 'unexpected type')
    mkcase('registry_replace_empty', 'registry_replace_empty', {}, ...
        '', 'Failed to replace')
];
end

%%
function cases = boundary_cases()
cases = {};
cases{end+1} = struct('Name', 'std_exception', ...
    'Method', 'boundary_std_exception', ...
    'Message', 'injected std::runtime_error', ...
    'Identifier', 'mexopencv:error', 'AfterMethod', 'boundary_ok');
cases{end+1} = struct('Name', 'cv_exception', ...
    'Method', 'boundary_cv_exception', ...
    'Message', 'injected cv::Exception', ...
    'Identifier', 'mexopencv:error', 'AfterMethod', 'boundary_ok');
cases{end+1} = struct('Name', 'opencv_assert', ...
    'Method', 'boundary_assert', ...
    'Message', 'Assertion failed', ...
    'Identifier', 'mexopencv:error', 'AfterMethod', 'boundary_ok');
cases{end+1} = struct('Name', 'mex_error', ...
    'Method', 'boundary_mex_error', ...
    'Message', 'injected mex error', ...
    'Identifier', 'mexopencv:test', 'AfterMethod', 'boundary_ok');
cases{end+1} = struct('Name', 'unknown_exception', ...
    'Method', 'boundary_unknown_exception', ...
    'Message', 'Unknown C++ exception', ...
    'Identifier', 'mexopencv:error', 'AfterMethod', 'boundary_ok');
cases{end+1} = struct('Name', 'destructor_unwind', ...
    'Method', 'boundary_destructor_unwind', ...
    'Message', 'injected unwind', ...
    'Identifier', 'mexopencv:error', ...
    'AfterMethod', 'boundary_unwind_check');
end

%%
function results = run_boundary(cases, opts)
results = struct('Name', {}, 'Passed', {}, 'Duration', {}, 'Message', {});
for i = 1:numel(cases)
    tid = tic();
    caught = false;
    msg = '';
    id = '';
    try
        feval('testMxArray1_', cases{i}.Method);
    catch err
        caught = true;
        msg = err.message;
        id = '';
        try, id = err.identifier; end
    end
    msg_ok = caught && ~isempty(strfind(msg, cases{i}.Message));
    id_ok = isempty(cases{i}.Identifier) || strcmp(id, cases{i}.Identifier);
    after_ok = false;
    try
        after_ok = logical(testMxArray1_(cases{i}.AfterMethod));
    catch
        after_ok = false;
    end
    passed = msg_ok && id_ok && after_ok;
    if passed
        detail = 'error translated, next call OK';
    elseif ~caught
        detail = 'no error raised';
    elseif ~msg_ok
        detail = ['unexpected message: ' msg];
    elseif ~id_ok
        detail = ['unexpected identifier: ' id];
    else
        detail = 'valid call after error failed';
    end
    results(end+1) = struct('Name', cases{i}.Name, 'Passed', passed, ...
        'Duration', toc(tid), 'Message', detail); %#ok<AGROW>
    if opts.Verbosity > 0
        fprintf('%s %-40s %s\n', ternary(passed, 'OK  ', 'FAIL'), ...
            cases{i}.Name, detail);
    end
end
end

%%
function results = run_safe(cases, opts)
results = struct('Name', {}, 'Passed', {}, 'Duration', {}, 'Message', {});
for i = 1:numel(cases)
    tid = tic();
    passed = true;
    msg = '';
    try
        feval('testMxArray1_', cases(i).Method, cases(i).Args{:});
    catch err
        passed = false;
        msg = err.message;
    end
    results(end+1) = struct('Name', cases(i).Name, 'Passed', passed, ...
        'Duration', toc(tid), 'Message', msg); %#ok<AGROW>
    if opts.Verbosity > 0 && ~passed
        fprintf('FAIL %-40s %s\n', cases(i).Name, msg);
    end
end
end

%%
function results = run_diagnostics(cases, opts)
results = struct('Name', {}, 'Passed', {}, 'Duration', {}, 'Message', {});
for i = 1:numel(cases)
    tid = tic();
    msg = '';
    try
        out = feval('testMxArray1_', cases(i).Method, cases(i).Args{:});
        expected = [12 13 14 15; 22 23 24 25; 32 33 34 35];
        if isequal(out, expected)
            msg = 'OK';
        else
            msg = 'known issue: non-contiguous ROI conversion';
        end
    catch err
        msg = err.message;
    end
    results(end+1) = struct('Name', cases(i).Name, 'Passed', ...
        strcmp(msg, 'OK'), 'Duration', toc(tid), 'Message', msg); %#ok<AGROW>
    if opts.Verbosity > 0
        fprintf('DIAG %-40s %s\n', cases(i).Name, msg);
    end
end
end

%%
function results = run_negative(cases, privateDir, opts)
results = struct('Name', {}, 'Passed', {}, 'Duration', {}, 'Message', {});
for i = 1:numel(cases)
    tid = tic();
    logfile = fullfile(opts.LogDir, ...
        sprintf('%s.log', regexprep(cases(i).Name, '[^\w]', '_')));
    if isempty(cases(i).Expr)
        snippet = sprintf('addpath(''%s''); testMxArray1_(''%s'');', ...
            privateDir, cases(i).Method);
    else
        snippet = sprintf('addpath(''%s''); testMxArray1_(''%s'', %s);', ...
            privateDir, cases(i).Method, cases(i).Expr);
    end
    cmd = sprintf(['ulimit -c 0 2>/dev/null; %s%s --no-init-file ' ...
        '--no-history --no-gui --no-window-system --quiet --eval %s ' ...
        '> %s 2>&1'], library_path_prefix(), octave_executable(), ...
        shell_quote(snippet), shell_quote(logfile));
    % enforce a timeout when the platform provides one
    if system('command -v timeout >/dev/null 2>&1') == 0
        cmd = sprintf('timeout %d /bin/sh -c %s', opts.Timeout, ...
            shell_quote(cmd));
    end
    status = system(cmd);
    text = '';
    if exist(logfile, 'file')
        text = fileread(logfile);
    end
    passed = (status ~= 0) && ~isempty(strfind(text, cases(i).Expected));
    if passed
        msg = sprintf('rejected (status %d)', status);
    elseif status == 0
        msg = 'unexpected success';
    else
        msg = sprintf('missing expected diagnostic (status %d)', status);
    end
    results(end+1) = struct('Name', cases(i).Name, 'Passed', passed, ...
        'Duration', toc(tid), 'Message', msg); %#ok<AGROW>
    if opts.Verbosity > 0
        fprintf('%s %-40s %s\n', ternary(passed, 'OK  ', 'FAIL'), ...
            cases(i).Name, msg);
    end
end
end

%%
function s = ternary(cond, a, b)
if cond
    s = a;
else
    s = b;
end
end

%%
function prefix = library_path_prefix()
% Re-export the parent loader path: macOS dyld strips DYLD_* variables when
% spawning the child interpreter, so the MEX-files would fail to resolve
% their OpenCV libraries otherwise.
prefix = '';
names = {'DYLD_LIBRARY_PATH', 'LD_LIBRARY_PATH'};
for i = 1:numel(names)
    value = getenv(names{i});
    if ~isempty(value)
        prefix = [prefix sprintf('%s=%s ', names{i}, ...
            shell_quote(value))]; %#ok<AGROW>
    end
end
end

%%
function exe = octave_executable()
% Prefer the running interpreter, then matlabroot/bin/octave-cli.
exe = getenv('OCTAVE_EXEC');
if isempty(exe)
    exe = fullfile(matlabroot(), 'bin', 'octave-cli');
end
if exist(exe, 'file') ~= 2
    exe = 'octave-cli';
end
end

%%
function q = shell_quote(s)
% Quote for a POSIX shell using double quotes.
q = ['"' strrep(strrep(s, '\', '\\'), '"', '\"') '"'];
end