classdef TestCallbackL13
    %TestCallbackL13  Interpreted callback validation and error recovery

    methods (Static)
        function test_objective_ok
            s = TestCallbackL13.make_solver('l13CallbackSum');
            [x, f] = s.minimize([1; 1]);
            validateattributes(x, {'numeric'}, {'size',[2 1]});
            validateattributes(f, {'numeric'}, {'scalar', 'finite'});
        end

        function test_missing_function
            s = TestCallbackL13.make_solver('l13NoSuchFunction');
            TestCallbackL13.assert_error(@() s.minimize([1; 1]));
        end

        function test_explicit_user_error
            s = TestCallbackL13.make_solver('l13CallbackError');
            TestCallbackL13.assert_error(@() s.minimize([1; 1]));
        end

        function test_wrong_result_type
            s = TestCallbackL13.make_solver('l13CallbackWrongType');
            TestCallbackL13.assert_error(@() s.minimize([1; 1]));
        end

        function test_nan_result
            s = TestCallbackL13.make_solver('l13CallbackNaN');
            TestCallbackL13.assert_error(@() s.minimize([1; 1]));
        end

        function test_svm_custom_kernel_forbidden
            s = cv.SVM();
            s.setCustomKernel('l13CallbackSum');
            TestCallbackL13.assert_error(@() s.predict(single(ones(2, 2))));
        end

        function test_valid_call_after_error
            s = TestCallbackL13.make_solver('l13CallbackError');
            TestCallbackL13.assert_error(@() s.minimize([1; 1]));
            s.ObjectiveFunction = struct('dims',2, 'fun','l13CallbackSum');
            [x, f] = s.minimize([1; 1]);
            validateattributes(x, {'numeric'}, {'size',[2 1]});
            validateattributes(f, {'numeric'}, {'scalar', 'finite'});
        end
    end

    methods (Static, Access = private)
        function s = make_solver(fun)
            s = cv.DownhillSolver();
            s.ObjectiveFunction = struct('dims',2, 'fun',fun);
            s.InitStep = [0.5 0.5];
            s.TermCriteria = struct('type','Count+EPS', ...
                'maxCount',30, 'epsilon',1e-6);
        end

        function assert_error(f)
            try
                f();
            catch
                return;
            end
            error('UnitTest:Fail', 'Expected a controlled error');
        end
    end
end
