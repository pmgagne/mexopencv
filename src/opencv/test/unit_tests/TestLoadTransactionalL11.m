classdef TestLoadTransactionalL11
    %TestLoadTransactionalL11  Failed model loads must keep the old object

    methods (Static)
        function test_svm_load_failure
            m = cv.SVM();
            m.Type = 'C_SVC';
            old = m.Type;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(strcmp(m.Type, old));
        end

        function test_knearest_empty_load
            m = cv.KNearest();
            m.IsClassifier = true;
            old = m.IsClassifier;
            f = [tempname() '.xml'];
            c = onCleanup(@() TestLoadTransactionalL11.delete_if_exists(f));
            m.save(f);  % untrained model loads back as an empty pointer
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.IsClassifier == old);
        end

        function test_ann_mlp_load_failure
            m = cv.ANN_MLP();
            m.RpropDW0 = 0.5;
            old = m.RpropDW0;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.RpropDW0 - old) < 1e-12);
        end

        function test_dtrees_load_failure
            m = cv.DTrees();
            m.MaxDepth = 7;
            old = m.MaxDepth;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.MaxDepth == old);
        end

        function test_hog_descriptor_load_failure
            m = cv.HOGDescriptor();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.WinSize, {'numeric'}, {'numel',2});
        end

        function test_hausdorff_load_failure
            m = cv.HausdorffDistanceExtractor();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_shape_context_load_failure
            m = cv.ShapeContextDistanceExtractor();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_generalized_hough_ballard_load_failure
            m = cv.GeneralizedHoughBallard();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_generalized_hough_guil_load_failure
            m = cv.GeneralizedHoughGuil();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_background_knn_load_failure
            m = cv.BackgroundSubtractorKNN();
            m.History = 100;
            old = m.History;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.History == old);
        end

        function test_background_mog2_load_failure
            m = cv.BackgroundSubtractorMOG2();
            m.History = 100;
            old = m.History;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.History == old);
        end

        function test_cascade_classifier_load_failure
            m = cv.CascadeClassifier();
            f = [tempname() '.xml'];
            status = m.load(f);  % contract returns false rather than throwing
            assert(~status);
            assert(m.empty());
        end

        function test_conjgrad_solver_load_failure
            m = cv.ConjGradSolver();
            m.TermCriteria = struct('type','Count+EPS', ...
                'maxCount',123, 'epsilon',1e-6);
            old = m.TermCriteria;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.TermCriteria.maxCount == old.maxCount);
        end

        function test_downhill_solver_load_failure
            m = cv.DownhillSolver();
            m.InitStep = [0.5, 0.5];
            old = m.InitStep;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(isequal(m.InitStep, old));
        end

        function test_agast_load_failure
            m = cv.AgastFeatureDetector();
            m.Threshold = 10;
            old = m.Threshold;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.Threshold == old);
        end

        function test_stereo_sgbm_load_failure
            m = cv.StereoSGBM();
            m.P1 = 8;
            old = m.P1;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.P1 == old);
        end

        function test_lda_load_failure
            m = cv.LDA();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(isa(m, 'cv.LDA'));
        end

        function test_gftt_detector_load_failure
            m = cv.GFTTDetector();
            m.MaxFeatures = 123;
            old = m.MaxFeatures;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.MaxFeatures == old);
        end

        function test_simple_blob_detector_load_failure
            m = cv.SimpleBlobDetector();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_line_segment_detector_load_failure
            m = cv.LineSegmentDetector();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_stitcher_registry
            % Stitcher has no load method; verify controlled handle lookup.
            TestLoadTransactionalL11.assert_error(@() ...
                Stitcher_(999999, 'delete'));
        end

        function test_rotation_warper_registry
            % RotationWarper has no load method; verify handle lookup.
            TestLoadTransactionalL11.assert_error(@() ...
                RotationWarper_(999999, 'delete'));
        end

        function test_feature_detector_load_failure
            m = cv.FeatureDetector('ORB');
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_descriptor_extractor_load_failure
            m = cv.DescriptorExtractor('ORB');
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_descriptor_matcher_load_failure
            m = cv.DescriptorMatcher('BruteForce');
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_fast_feature_detector_load_failure
            m = cv.FastFeatureDetector();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_align_mtb_load_failure
            m = cv.AlignMTB();
            m.MaxBits = 5;
            old = m.MaxBits;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.MaxBits == old);
        end

        function test_dual_tvl1_load_failure
            m = cv.DualTVL1OpticalFlow();
            m.Epsilon = 0.01;
            old = m.Epsilon;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Epsilon - old) < 1e-12);
        end

        function test_farneback_load_failure
            m = cv.FarnebackOpticalFlow();
            m.NumLevels = 5;
            old = m.NumLevels;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.NumLevels == old);
        end

        function test_sparse_pyr_lk_load_failure
            m = cv.SparsePyrLKOpticalFlow();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_stereo_bm_load_failure
            m = cv.StereoBM();
            m.PreFilterSize = 9;
            old = m.PreFilterSize;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.PreFilterSize == old);
        end

        function test_merge_debevec_load_failure
            m = cv.MergeDebevec();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_merge_mertens_load_failure
            % NOTE: cv.MergeMertens properties delegate to AlignMTB_ (a
            % separately linked MEX), so they cannot be used to observe this
            % object's state. Check the object remains alive instead.
            m = cv.MergeMertens();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_merge_robertson_load_failure
            m = cv.MergeRobertson();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_calibrate_debevec_load_failure
            m = cv.CalibrateDebevec();
            m.Samples = 42;
            old = m.Samples;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.Samples == old);
        end

        function test_calibrate_robertson_load_failure
            m = cv.CalibrateRobertson();
            m.MaxIter = 17;
            old = m.MaxIter;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.MaxIter == old);
        end

        function test_tonemap_load_failure
            m = cv.Tonemap();
            m.Gamma = 2.2;
            old = m.Gamma;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Gamma - old) < 1e-12);
        end

        function test_tonemap_drago_load_failure
            m = cv.TonemapDrago();
            m.Gamma = 2.2;
            old = m.Gamma;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Gamma - old) < 1e-12);
        end

        function test_tonemap_durand_load_failure
            m = cv.TonemapDurand();
            m.Gamma = 2.2;
            old = m.Gamma;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Gamma - old) < 1e-12);
        end

        function test_tonemap_mantiuk_load_failure
            m = cv.TonemapMantiuk();
            m.Gamma = 2.2;
            old = m.Gamma;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Gamma - old) < 1e-12);
        end

        function test_tonemap_reinhard_load_failure
            m = cv.TonemapReinhard();
            m.Gamma = 2.2;
            old = m.Gamma;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Gamma - old) < 1e-12);
        end

        function test_akaze_load_failure
            m = cv.AKAZE();
            m.Threshold = 0.004;
            old = m.Threshold;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Threshold - old) < 1e-12);
        end

        function test_brisk_load_failure
            m = cv.BRISK();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            validateattributes(m.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_kaze_load_failure
            m = cv.KAZE();
            m.Threshold = 0.002;
            old = m.Threshold;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.Threshold - old) < 1e-12);
        end

        function test_orb_load_failure
            m = cv.ORB();
            m.MaxFeatures = 321;
            old = m.MaxFeatures;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.MaxFeatures == old);
        end

        function test_mser_load_failure
            m = cv.MSER();
            m.Delta = 7;
            old = m.Delta;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.Delta == old);
        end

        function test_boost_load_failure
            m = cv.Boost();
            m.MaxDepth = 7;
            old = m.MaxDepth;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.MaxDepth == old);
        end

        function test_rtrees_load_failure
            m = cv.RTrees();
            m.MaxDepth = 8;
            old = m.MaxDepth;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.MaxDepth == old);
        end

        function test_logistic_regression_load_failure
            m = cv.LogisticRegression();
            m.LearningRate = 0.25;
            old = m.LearningRate;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.LearningRate - old) < 1e-12);
        end

        function test_svmsgd_load_failure
            m = cv.SVMSGD();
            m.InitialStepSize = 0.5;
            old = m.InitialStepSize;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(abs(m.InitialStepSize - old) < 1e-12);
        end

        function test_em_load_failure
            m = cv.EM();
            m.ClustersNumber = 3;
            old = m.ClustersNumber;
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(m.ClustersNumber == old);
        end

        function test_nbayes_load_failure
            m = cv.NormalBayesClassifier();
            f = [tempname() '.xml'];
            TestLoadTransactionalL11.assert_error(@() m.load(f));
            assert(isa(m, 'cv.NormalBayesClassifier'));
            validateattributes(m.getVarCount(), {'numeric'}, {'scalar'});
        end
    end

    methods (Static, Access = private)
        function assert_error(f)
            try
                f();
            catch e
                assert(strcmp(e.identifier, 'mexopencv:error'));
                return;
            end
            error('UnitTest:Fail', 'Expected a controlled error');
        end

        function delete_if_exists(fn)
            if exist(fn, 'file') == 2
                delete(fn);
            end
        end
    end
end