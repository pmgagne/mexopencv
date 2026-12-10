classdef TestRegistryL11
    %TestRegistryL11  Controlled registry and query semantics (L11 subgroup)

    methods (Static)
        function test_modality_registry
            TestRegistryL11.assert_error(@() ...
                Modality_(999999, 'delete'));
            id = Modality_(0, 'new', 'ColorGradient');
            assert(id > 0);
            name = Modality_(id, 'name');
            validateattributes(name, {'char'}, {'nonempty'});
            Modality_(id, 'delete');
            TestRegistryL11.assert_error(@() Modality_(id, 'delete'));
        end

        function test_wb_wechat_registry
            TestRegistryL11.assert_error(@() ...
                WBDetector_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                WeChatQRCode_(999999, 'delete'));
        end

        function test_superpixel_text_registry
            TestRegistryL11.assert_error(@() ...
                SuperpixelLSC_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                SuperpixelSEEDS_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                SuperpixelSLIC_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                SyntheticSequenceGenerator_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                TextDetectorCNN_(999999, 'delete'));
        end

        function test_face_recognizer_tracker_registry
            TestRegistryL11.assert_error(@() ...
                BasicFaceRecognizer_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                LBPHFaceRecognizer_(999999, 'delete'));
            TestRegistryL11.assert_error(@() Tracker_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                StructuredEdgeDetection_(999999, 'delete'));
        end

        function test_sinusoidal_registry
            TestRegistryL11.assert_error(@() ...
                SinusoidalPattern_(999999, 'delete'));
        end

        function test_ppf_quality_stereo_rapid_registry
            TestRegistryL11.assert_error(@() ...
                PPF3DDetector_(999999, 'delete'));
            TestRegistryL11.assert_error(@() Quality_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                QuasiDenseStereo_(999999, 'delete'));
            TestRegistryL11.assert_error(@() Rapid_(999999, 'delete'));
        end

        function test_pose3d_registry
            TestRegistryL11.assert_error(@() Pose3D_(999999, 'delete'));
        end

        function test_icp_imghash_registry
            TestRegistryL11.assert_error(@() ICP_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ImgHash_(999999, 'delete'));
        end

        function test_wb_histogram_registry
            TestRegistryL11.assert_error(@() ...
                LearningBasedWB_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                HistogramPhaseUnwrapping_(999999, 'delete'));
        end

        function test_facemark_kazemi_graycode_registry
            TestRegistryL11.assert_error(@() ...
                FacemarkKazemi_(999999, 'delete', 'FacemarkKazemi'));
            TestRegistryL11.assert_error(@() ...
                GrayCodePattern_(999999, 'delete'));
        end

        function test_dpm_facemark_registry
            TestRegistryL11.assert_error(@() ...
                DPMDetector_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                Facemark_(999999, 'delete', 'FacemarkLBF'));
        end

        function test_dataset_dnn_registry
            TestRegistryL11.assert_error(@() ...
                Dataset_(999999, 'delete', 'Base'));
            TestRegistryL11.assert_error(@() ...
                DnnSuperResImpl_(999999, 'delete'));
        end

        function test_feature_detector_registry
            TestRegistryL11.assert_error(@() ...
                AffineFeature2D_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                Detector_(999999, 'delete'));
        end

        function test_disparity_registry
            TestRegistryL11.assert_error(@() ...
                DisparityWLSFilter_(999999, 'delete'));
        end

        function test_bgsegm_registry
            TestRegistryL11.assert_error(@() ...
                BackgroundSubtractorCNT_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                BackgroundSubtractorGMG_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                BackgroundSubtractorGSOC_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                BackgroundSubtractorLSBP_(999999, 'delete'));
            TestRegistryL11.assert_error(@() ...
                BackgroundSubtractorMOG_(999999, 'delete'));
        end

        function test_odometry_registry
            s = cv.OdometrySettings();
            sid = s.id;
            % unknown id: controlled error, no entry inserted
            TestRegistryL11.assert_error(@() ...
                Odometry_(sid + 999, 'getMinDepth'));
            f = cv.OdometryFrame(single(ones(4,4)));
            assert(f.id == sid + 1);  % failed lookup did not consume an id

            % wrong type through a valid secondary handle
            TestRegistryL11.assert_error(@() ...
                Odometry_(sid, 'getDepth'));
            TestRegistryL11.assert_error(@() ...
                Odometry_(f.id, 'getMinDepth'));

            % double deletion must not unlock another object (raw handle, no
            % MATLAB object that would auto-delete at cleanup)
            raw = Odometry_(0, 'new', 'Frame', single(ones(4,4)));
            Odometry_(raw, 'delete');
            TestRegistryL11.assert_error(@() ...
                Odometry_(raw, 'delete'));
            s.setMinDepth(0.25);  % settings handle still alive
            assert(abs(s.getMinDepth() - 0.25) < 1e-6);

            % balanced creation/deletion of many handles
            ids = zeros(1, 20);
            for i = 1:numel(ids)
                ids(i) = Odometry_(0, 'new', 'Settings');
            end
            for i = 1:numel(ids)
                Odometry_(ids(i), 'delete');
            end
        end

        function test_volume_registry
            s = cv.VolumeSettings(0);
            sid = s.id;
            TestRegistryL11.assert_error(@() ...
                Volume_(sid + 999, 'getVoxelSize'));
            v = cv.Volume(0, s);
            assert(v.id == sid + 1);

            TestRegistryL11.assert_error(@() ...
                Volume_(sid, 'getVisibleBlocks'));
            TestRegistryL11.assert_error(@() ...
                Volume_(v.id, 'getVoxelSize'));

            % deleting another settings handle does not affect the volume handle
            raw = Volume_(0, 'new', 'Settings');
            Volume_(raw, 'delete');
            validateattributes(v.getVisibleBlocks(), {'numeric'}, {'scalar'});
            TestRegistryL11.assert_error(@() ...
                Volume_(raw, 'delete'));
        end

        function test_reg_registry
            A = cv.MapAffine(eye(2), [1; 2]);
            aid = A.id;
            TestRegistryL11.assert_error(@() Reg_(aid + 999, 'getLinTr'));
            M = cv.MapperGradEuclid();
            assert(M.id == aid + 1);  % failed lookup did not consume an id

            % wrong type: map handle used as mapper and vice versa
            img = uint8(ones(8));
            TestRegistryL11.assert_error(@() ...
                Reg_(aid, 'calculate', img, img));
            TestRegistryL11.assert_error(@() ...
                Reg_(M.id, 'getLinTr'));

            % inverseMap publishes a live map, double delete is rejected
            inv = Reg_(aid, 'inverseMap');
            assert(inv > 0);
            Reg_(inv, 'delete');
            TestRegistryL11.assert_error(@() Reg_(inv, 'delete'));
            validateattributes(A.getLinTr(), {'double'}, {'size',[2 2]});

            % getMap must publish a non-empty map
            map_id = Reg_(M.id, 'getMap');
            assert(map_id > 0);
            validateattributes(Reg_(map_id, 'getTypeName'), {'char'}, ...
                {'nonempty'});
            Reg_(map_id, 'delete');

            % double deletion of a raw map handle
            raw = Reg_(0, 'new', 'MapAffine');
            Reg_(raw, 'delete');
            TestRegistryL11.assert_error(@() Reg_(raw, 'delete'));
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