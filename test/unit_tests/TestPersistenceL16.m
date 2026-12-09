classdef TestPersistenceL16
    %TestPersistenceL16  FileStorage round-trips and explicit transpose contract

    methods (Static)
        function test_2d_nonsquare_roundtrip
            A = reshape(1:24, 4, 6);  % non-square
            exts = {'.yml', '.xml', '.json'};
            for i = 1:numel(exts)
                fname = [tempname() exts{i}];
                cleanObj = onCleanup(@() delete(fname));

                S = struct('node', struct('A', A));
                cv.FileStorage(fname, S);
                S2 = cv.FileStorage(fname);

                validateattributes(S2.node.A, {'double'}, {'size',[4 6]});
                assert(isequal(S2.node.A, A));
            end
        end

        function test_inmemory_2d_roundtrip
            A = reshape(1:24, 4, 6);
            str = cv.FileStorage('dummy.yml', struct('A', A));
            [S2, ~] = cv.FileStorage(str);
            validateattributes(S2.A, {'double'}, {'size',[4 6]});
            assert(isequal(S2.A, A));
        end

        function test_tensor_roundtrip
            T3 = reshape(1:24, 2, 3, 4);
            T4 = reshape(1:16, 2, 2, 2, 2);
            S = struct('T3', T3, 'T4', T4);

            str = cv.FileStorage('dummy.yml', S);
            [S2, ~] = cv.FileStorage(str);
            validateattributes(S2.T3, {'double'}, {'size',[2 3 4]});
            validateattributes(S2.T4, {'double'}, {'size',[2 2 2 2]});
            assert(isequal(S2.T3, T3));
            assert(isequal(S2.T4, T4));

            str = cv.FileStorage('dummy.xml', S);
            [S2, ~] = cv.FileStorage(str);
            assert(isequal(S2.T3, T3));
            assert(isequal(S2.T4, T4));

            % JSON keeps top-level names as type_id; wrap to keep fields.
            str = cv.FileStorage('dummy.json', struct('node', S));
            [S2, ~] = cv.FileStorage(str);
            assert(isequal(S2.node.T3, T3));
            assert(isequal(S2.node.T4, T4));
        end

        function test_sparse_roundtrip
            SP = sparse([1 3 2], [1 5 3], [5 -2 7], 4, 6);
            S = struct('SP', SP, 'D', full(SP));

            str = cv.FileStorage('dummy.yml', S);
            [S2, ~] = cv.FileStorage(str);
            assert(issparse(S2.SP));
            assert(isequaln(S2.SP, SP));
            assert(~issparse(S2.D));
            assert(isequal(S2.D, full(SP)));

            str = cv.FileStorage('dummy.xml', S);
            [S2, ~] = cv.FileStorage(str);
            assert(issparse(S2.SP));
            assert(isequaln(S2.SP, SP));
            assert(~issparse(S2.D));

            str = cv.FileStorage('dummy.json', struct('node', S));
            [S2, ~] = cv.FileStorage(str);
            assert(issparse(S2.node.SP));
            assert(isequaln(S2.node.SP, SP));
            assert(~issparse(S2.node.D));
        end

        function test_unmarked_fallback
            % Foreign OpenCV files have no kind marker; the structural
            % fallback must still tell dense N-D from sparse.
            T4 = reshape(1:16, 2, 2, 2, 2);
            str = cv.FileStorage('dummy.yml', struct('T4', T4));
            str = regexprep(str, '\s*mexopencv_kind:\s*(nd|sparse)', '');
            [S2, ~] = cv.FileStorage(str);
            assert(isequal(S2.T4, T4));

            SP = sparse([1 2], [2 3], [4 5], 3, 4);
            str = cv.FileStorage('dummy.yml', struct('SP', SP));
            str = regexprep(str, '\s*mexopencv_kind:\s*(nd|sparse)', '');
            [S2, ~] = cv.FileStorage(str);
            assert(issparse(S2.SP));
            assert(isequaln(S2.SP, SP));
        end

        function test_empty_cases
            S = struct('e0', zeros(0,0), 'e1', zeros(0,4), ...
                'ec', {{}}, 'es', '');
            str = cv.FileStorage('dummy.yml', S);
            [S2, ~] = cv.FileStorage(str);
            assert(isempty(S2.e0));
            assert(isempty(S2.e1));
            assert(isempty(S2.ec));
            assert(isempty(S2.es));
        end

        function test_imencode_row_and_roundtrip
            I = uint8(reshape(mod(0:5*9*3-1, 256), 5, 9, 3));  % non-square
            buf = cv.imencode('.png', I);
            validateattributes(buf, {'uint8'}, {'row', 'nonempty'});
            assert(size(buf, 1) == 1);

            J = cv.imdecode(buf, 'Unchanged', true);
            validateattributes(J, {'uint8'}, {'size',size(I)});
            assert(isequal(J, I));
        end

        function test_no_implicit_transpose
            % The removed transpose flag must not reappear: dimensions are
            % mapped naturally on the way in and out.
            A = reshape(1:12, 3, 4);
            str = cv.FileStorage('dummy.yml', struct('A', A));
            [S2, ~] = cv.FileStorage(str);
            validateattributes(S2.A, {'double'}, {'size',[3 4]});

            % A non-square image keeps its row/column orientation through
            % an encode round-trip.
            I = uint8(reshape(mod(0:3*8*3-1, 256), 3, 8, 3));
            J = cv.imdecode(cv.imencode('.png', I), 'Unchanged', true);
            validateattributes(J, {'uint8'}, {'size',[3 8 3]});
            assert(isequal(J, I));
        end
    end
end