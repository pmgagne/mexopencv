classdef TestRegistryCoreL11
    %TestRegistryCoreL11  Controlled registry semantics (L11 core subgroup)

    methods (Static)
        function test_shape_transformer_registry
            tps = cv.ShapeTransformer('AffineTransformer');
            id = tps.id;
            TestRegistryCoreL11.assert_error(@() ...
                ShapeTransformer_(id + 999, 'empty'));
            TestRegistryCoreL11.assert_error(@() ...
                ShapeTransformer_(id + 999, 'delete'));
            raw = ShapeTransformer_(0, 'new', 'AffineTransformer');
            assert(raw == id + 1);  % failed lookups consumed no id
            ShapeTransformer_(raw, 'delete');
            TestRegistryCoreL11.assert_error(@() ...
                ShapeTransformer_(raw, 'delete'));
            % failed creation must not publish a handle or a lock
            TestRegistryCoreL11.assert_error(@() ...
                ShapeTransformer_(0, 'new', 'NoSuchTransformer'));
            % original object still usable
            validateattributes(tps.getDefaultName(), {'char'}, {'nonempty'});
        end

        function test_blender_registry
            b = cv.Blender('FeatherBlender');
            id = b.id;
            TestRegistryCoreL11.assert_error(@() ...
                Blender_(id + 999, 'typeid'));
            raw = Blender_(0, 'new', 'FeatherBlender');
            assert(raw == id + 1);
            Blender_(raw, 'delete');
            TestRegistryCoreL11.assert_error(@() ...
                Blender_(raw, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                Blender_(0, 'new', 'NoSuchBlender'));
            validateattributes(b.typeid(), {'char'}, {'nonempty'});
        end

        function test_exposure_compensator_registry
            TestRegistryCoreL11.assert_error(@() ...
                ExposureCompensator_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                ExposureCompensator_(0, 'new', 'NoSuchCompensator'));
        end

        function test_seam_finder_registry
            TestRegistryCoreL11.assert_error(@() ...
                SeamFinder_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                SeamFinder_(0, 'new', 'NoSuchSeamFinder'));
        end

        function test_features_finder_registry
            TestRegistryCoreL11.assert_error(@() ...
                FeaturesFinder_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                FeaturesFinder_(0, 'new', 'NoSuchFinder'));
        end

        function test_features_matcher_registry
            TestRegistryCoreL11.assert_error(@() ...
                FeaturesMatcher_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                FeaturesMatcher_(0, 'new', 'NoSuchMatcher'));
        end

        function test_estimator_registry
            TestRegistryCoreL11.assert_error(@() ...
                Estimator_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                Estimator_(0, 'new', 'NoSuchEstimator'));
        end

        function test_free_type_model_net_registry
            TestRegistryCoreL11.assert_error(@() ...
                FreeType2_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                Model_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                Net_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                Tokenizer_(999999, 'delete'));
        end

        function test_face_registry
            TestRegistryCoreL11.assert_error(@() ...
                FaceDetectorYN_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                FaceRecognizerSF_(999999, 'delete'));
        end

        function test_rgbd_superres_registry
            TestRegistryCoreL11.assert_error(@() ...
                RgbdNormals_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                SuperResolution_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                Timelapser_(999999, 'delete'));
        end

        function test_kalman_subdiv_registry
            TestRegistryCoreL11.assert_error(@() ...
                KalmanFilter_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                Subdiv2D_(999999, 'delete'));
        end

        function test_bow_registry
            TestRegistryCoreL11.assert_error(@() ...
                BOWImgDescriptorExtractor_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                BOWKMeansTrainer_(999999, 'delete'));
        end

        function test_bundle_adjuster_registry
            TestRegistryCoreL11.assert_error(@() ...
                BundleAdjuster_(999999, 'delete'));
        end

        function test_stabilizer_registry
            TestRegistryCoreL11.assert_error(@() ...
                OnePassStabilizer_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                TwoPassStabilizer_(999999, 'delete'));
        end

        function test_video_registry
            TestRegistryCoreL11.assert_error(@() ...
                VideoCapture_(999999, 'delete'));
            TestRegistryCoreL11.assert_error(@() ...
                VideoWriter_(999999, 'delete'));
        end

        function test_tick_meter_registry
            TestRegistryCoreL11.assert_error(@() ...
                TickMeter_(999999, 'delete'));
        end

        function test_svd_registry
            TestRegistryCoreL11.assert_error(@() SVD_(999999, 'delete'));
        end

        function test_pca_registry
            TestRegistryCoreL11.assert_error(@() PCA_(999999, 'delete'));
        end

        function test_detection_tracker_registry
            % valid construction requires an external cascade classifier, so
            % only unknown-handle semantics are exercised here.
            TestRegistryCoreL11.assert_error(@() ...
                DetectionBasedTracker_(999999, 'run'));
            TestRegistryCoreL11.assert_error(@() ...
                DetectionBasedTracker_(999999, 'delete'));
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
    end
end