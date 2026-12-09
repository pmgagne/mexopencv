classdef MxArrayTest < matlab.unittest.TestCase

    properties
        vec = 1:10;
    end

    methods (TestClassSetup)
        function setupClass(t)
        end
    end

    methods (TestMethodSetup)
        function setupMethod(t)
        end
    end

    methods (TestMethodTeardown)
        function teardownMethod(t)
        end
    end

    %% MxArray::toMat
    methods (Test)  % TestTags = {'toMat'}
        function toMat_row_vector(t)
            success = testMxArray1_('toMat_row_vector', t.vec);
            t.verifyTrue(success);
        end

        function toMat_col_vector(t)
            success = testMxArray1_('toMat_col_vector', t.vec');
            t.verifyTrue(success);
        end
    end

    %% MxArray::MxArray(cv::Mat)
    methods (Test)  % TestTags = {'fromMat'}
        function fromMat_row_vector(t)
            v = testMxArray1_('fromMat_row_vector');
            t.verifyEqual(v, t.vec);
        end

        function fromMat_col_vector(t)
            v = testMxArray1_('fromMat_col_vector');
            t.verifyEqual(v, t.vec');
        end
    end

    %% MxArray::MxArray(T), T = int,double,bool
    methods (Test)  % TestTags = {'from_scalar'}
        function from_scalar_int(t)
            x = testMxArray1_('from_scalar_int');
            t.verifyEqual(x, 5);
        end

        function from_scalar_double(t)
            x = testMxArray1_('from_scalar_double');
            t.verifyEqual(x, 3.14);
        end

        function from_scalar_bool(t)
            x = testMxArray1_('from_scalar_bool');
            t.verifyEqual(x, true);
        end

        function from_string(t)
            x = testMxArray1_('from_string');
            t.verifyEqual(x, 'test');
        end
    end

    %% Validation categories
    methods (Test)
        function validate_dense_real(t)
            x = testMxArray1_('validate_dense_real', magic(3));
            t.verifyTrue(x);
        end

        function validate_dense_real_rejects_sparse(t)
            t.verifyError(@() testMxArray1_('validate_dense_real', ...
                sparse(eye(3))), 'mexopencv:error');
        end

        function validate_dense_real_rejects_complex(t)
            t.verifyError(@() testMxArray1_('validate_dense_real', ...
                complex(1, 2)), 'mexopencv:error');
        end

        function validate_numeric_scalar(t)
            x = testMxArray1_('validate_numeric_scalar', 3.14);
            t.verifyTrue(x);
        end

        function validate_numeric_scalar_rejects_matrix(t)
            t.verifyError(@() testMxArray1_('validate_numeric_scalar', ...
                magic(3)), 'mexopencv:error');
        end

        function validate_finite_integer_scalar(t)
            x = testMxArray1_('validate_finite_integer_scalar', int32(5));
            t.verifyTrue(x);
        end

        function validate_finite_integer_scalar_rejects_fraction(t)
            t.verifyError(@() testMxArray1_('validate_finite_integer_scalar', ...
                1.5), 'mexopencv:error');
        end

        function validate_finite_integer_scalar_rejects_nan(t)
            t.verifyError(@() testMxArray1_('validate_finite_integer_scalar', ...
                NaN), 'mexopencv:error');
        end

        function validate_matrix_shape(t)
            x = testMxArray1_('validate_matrix_shape', magic(3), 3, 3);
            t.verifyTrue(x);
        end

        function validate_matrix_shape_rejects_wrong_shape(t)
            t.verifyError(@() testMxArray1_('validate_matrix_shape', ...
                magic(2), 3, 3), 'mexopencv:error');
        end

        function validate_image(t)
            x = testMxArray1_('validate_image', ...
                uint8(zeros(4,5)), 'uint8', 1);
            t.verifyTrue(x);
        end

        function validate_image_multichannel(t)
            x = testMxArray1_('validate_image', ...
                uint8(zeros(4,5,3)), 'uint8', 3);
            t.verifyTrue(x);
        end

        function validate_image_rejects_class(t)
            t.verifyError(@() testMxArray1_('validate_image', ...
                uint8(zeros(4,5)), 'double', 1), 'mexopencv:error');
        end

        function validate_image_rejects_channels(t)
            t.verifyError(@() testMxArray1_('validate_image', ...
                uint8(zeros(4,5)), 'uint8', 3), 'mexopencv:error');
        end

        function roundtrip_dense(t)
            in = [1 2 3; 4 5 6];
            out = testMxArray1_('roundtrip_dense', in);
            t.verifyEqual(out, in);
        end

        function convert_depth(t)
            x = testMxArray1_('convert_depth', magic(3), 'uint8');
            t.verifyClass(x, 'uint8');
            t.verifyEqual(double(x), magic(3));
        end

        function toMat_rejects_sparse(t)
            t.verifyError(@() testMxArray1_('toMat_input', ...
                sparse(eye(3))), 'mexopencv:error');
        end

        function toMat_rejects_complex(t)
            t.verifyError(@() testMxArray1_('toMat_input', ...
                complex(1, 2)), 'mexopencv:error');
        end

        function toVector_rejects_sparse(t)
            t.verifyError(@() testMxArray1_('toVector_double', ...
                sparse(eye(3))), 'mexopencv:error');
        end

        function toVector_rejects_complex(t)
            t.verifyError(@() testMxArray1_('toVector_double', ...
                complex(1, 2)), 'mexopencv:error');
        end

        function at_rejects_sparse(t)
            t.verifyError(@() testMxArray1_('at_double', ...
                sparse(1,1,3,2,2)), 'mexopencv:error');
        end

        function at_rejects_complex(t)
            t.verifyError(@() testMxArray1_('at_double', ...
                complex(1, 2)), 'mexopencv:error');
        end

        function sparse_roundtrip_empty(t)
            in = sparse(2,2);
            out = testMxArray1_('sparse_roundtrip', in);
            t.verifyEqual(out, in);
        end

        function sparse_roundtrip_nonzero(t)
            in = sparse([1 2], [1 2], [3 4], 2, 2);
            out = testMxArray1_('sparse_roundtrip', in);
            t.verifyEqual(out, in);
        end

        function sparse_roundtrip_large(t)
            in = sparse(1, 1, 42, 1000, 1000);
            out = testMxArray1_('sparse_roundtrip', in);
            t.verifyEqual(out, in);
        end

        function toSparseMat_rejects_sparse_logical(t)
            t.verifyError(@() testMxArray1_('sparse_roundtrip', ...
                sparse(logical(eye(2)))), 'mexopencv:error');
        end

        function empty_numeric(t)
            t.verifyTrue(testMxArray1_('toMat_empty_check', zeros(0,3)));
            t.verifyTrue(testMxArray1_('toVector_empty_check', zeros(0,3)));
        end

        function empty_logical(t)
            t.verifyTrue(testMxArray1_('toMat_empty_check', false(0,3)));
            t.verifyTrue(testMxArray1_('toVector_empty_check', false(0,3)));
        end

        function empty_logical_from_mat(t)
            t.verifyTrue(testMxArray1_('empty_logical_from_mat'));
        end

        function empty_cell(t)
            t.verifyTrue(testMxArray1_('empty_cell_check'));
            t.verifyEqual(testMxArray1_('toVector_MxArray_len', {}), 0);
        end

        function null_inputs(t)
            t.verifyError(@() testMxArray1_('null_toMat'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('null_toVector'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('null_at'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('null_clone'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('null_toString'), ...
                'mexopencv:error');
        end

        function uninitialized_cell(t)
            t.verifyError(@() testMxArray1_('uninitialized_cell_toMat'), ...
                'mexopencv:error');
        end

        function missing_field(t)
            t.verifyError(@() testMxArray1_('missing_field'), ...
                'mexopencv:error');
        end

        function registry_lifecycle(t)
            t.verifyTrue(testMxArray1_('registry_lifecycle'));
            t.verifyError(@() testMxArray1_('registry_add_empty'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('registry_get_unknown'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('registry_double_delete'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('registry_wrong_type'), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('registry_replace_empty'), ...
                'mexopencv:error');
            t.verifyTrue(testMxArray1_('registry_lifecycle'));
        end

        function boundary_std_exception(t)
            t.verifyError(@() testMxArray1_('boundary_std_exception'), ...
                'mexopencv:error');
            t.verifyTrue(testMxArray1_('boundary_ok'));
        end

        function boundary_cv_exception(t)
            t.verifyError(@() testMxArray1_('boundary_cv_exception'), ...
                'mexopencv:error');
            t.verifyTrue(testMxArray1_('boundary_ok'));
        end

        function boundary_opencv_assert(t)
            t.verifyError(@() testMxArray1_('boundary_assert'), ...
                'mexopencv:error');
            t.verifyTrue(testMxArray1_('boundary_ok'));
        end

        function boundary_mex_error(t)
            t.verifyError(@() testMxArray1_('boundary_mex_error'), ...
                'mexopencv:test');
            t.verifyTrue(testMxArray1_('boundary_ok'));
        end

        function boundary_unknown_exception(t)
            t.verifyError(@() testMxArray1_('boundary_unknown_exception'), ...
                'mexopencv:error');
            t.verifyTrue(testMxArray1_('boundary_ok'));
        end

        function boundary_destructor_unwind(t)
            t.verifyError(@() testMxArray1_('boundary_destructor_unwind'), ...
                'mexopencv:error');
            t.verifyTrue(testMxArray1_('boundary_unwind_check'));
            t.verifyTrue(testMxArray1_('boundary_ok'));
        end

        function toInt_range(t)
            t.verifyEqual(testMxArray1_('toInt_value', int32(42)), 42);
            t.verifyEqual(testMxArray1_('toInt_value', int32(2147483647)), ...
                2147483647);
            t.verifyEqual(testMxArray1_('toInt_value', int32(-2147483648)), ...
                -2147483648);
            t.verifyError(@() testMxArray1_('toInt_value', 1.5), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('toInt_value', NaN), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('toInt_value', Inf), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('toInt_value', 2^31), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_(...
                'toInt_value', uint32(4294967295)), 'mexopencv:error');
        end

        function checked_sizes(t)
            t.verifyEqual(testMxArray1_('checked_int_size', 100), 100);
            t.verifyEqual(testMxArray1_('checked_size_product', ...
                1000, 1000), 1000000);
            t.verifyEqual(testMxArray1_('checked_channel_count', 128), 128);
            t.verifyEqual(testMxArray1_('checked_depth', 12), 12);
            t.verifyError(@() testMxArray1_('checked_int_size', 2^40), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('checked_size_product', ...
                2^32, 2^32), 'mexopencv:error');
            t.verifyError(@() testMxArray1_('checked_channel_count', 0), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('checked_channel_count', 129), ...
                'mexopencv:error');
            t.verifyError(@() testMxArray1_('checked_depth', 32), ...
                'mexopencv:error');
        end

        function depth_roundtrip_uint32(t)
            in = uint32([0 2147483647 2147483648 4294967295]);
            out = testMxArray1_('roundtrip_dense', in);
            t.verifyClass(out, 'uint32');
            t.verifyEqual(out, in);
            t.verifyTrue(testMxArray1_('depth_roundtrip_check', in));
        end

        function depth_roundtrip_64bit(t)
            in = [int64(-4294967296) int64(0) int64(4294967296) ...
                intmax('int64') intmin('int64')];
            out = testMxArray1_('roundtrip_dense', in);
            t.verifyClass(out, 'int64');
            t.verifyEqual(out, in);
            t.verifyTrue(testMxArray1_('depth_roundtrip_check', in));

            in = [uint64(0) uint64(4294967296) intmax('uint64')];
            out = testMxArray1_('roundtrip_dense', in);
            t.verifyClass(out, 'uint64');
            t.verifyEqual(out, in);
            t.verifyTrue(testMxArray1_('depth_roundtrip_check', in));
        end

        function depth_bool_half(t)
            t.verifyTrue(testMxArray1_('fromMat_bool_check'));
            t.verifyTrue(testMxArray1_('fromMat_half_check'));
        end

        function toMat_excess_channels(t)
            t.verifyError(@() testMxArray1_('toMat_input', ...
                zeros(2,2,129)), 'mexopencv:error');
        end

        function fromMat_2x3(t)
            t.verifyTrue(testMxArray1_('fromMat_2x3_check'));
        end

        function fromMat_roi(t)
            out = testMxArray1_('fromMat_roi');
            expected = [12 13 14 15; 22 23 24 25; 32 33 34 35];
            t.verifyEqual(out, expected);
            t.verifyTrue(testMxArray1_('fromMat_roi_check'));
        end

        function fromMat_roi_channels(t)
            t.verifyTrue(testMxArray1_('fromMat_roi_channels_check', 3));
            t.verifyTrue(testMxArray1_('fromMat_roi_channels_check', 4));
        end

        function fromMat_roi_float(t)
            t.verifyTrue(testMxArray1_('fromMat_roi_float_check'));
        end

        function fromMat_nd_strided(t)
            t.verifyTrue(testMxArray1_('fromMat_nd_strided_check'));
        end

        function fromMat_temporary(t)
            t.verifyTrue(testMxArray1_('fromMat_temporary_check'));
        end
    end

end
