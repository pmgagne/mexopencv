classdef TestLoadTransactionalContribL11
    %TestLoadTransactionalContribL11  Failed contrib loads keep old objects

    methods (Static)
        function test_transient_areas_load_failure
            TestLoadTransactionalContribL11.check( ...
                cv.TransientAreasSegmentationModule([8 8]));
        end

        function test_variational_refinement_load_failure
            TestLoadTransactionalContribL11.check('VariationalRefinement');
        end

        function test_synthetic_sequence_load_failure
            TestLoadTransactionalContribL11.check( ...
                cv.SyntheticSequenceGenerator( ...
                uint8(zeros(8,8)), uint8(ones(4,4))));
        end

        function test_static_saliency_spectral_load_failure
            TestLoadTransactionalContribL11.check('StaticSaliencySpectralResidual');
        end

        function test_retina_fast_tone_load_failure
            TestLoadTransactionalContribL11.check( ...
                cv.RetinaFastToneMapping([8 8]));
        end

        function test_ridge_load_failure
            TestLoadTransactionalContribL11.check('RidgeDetectionFilter');
        end

        function test_selective_search_load_failure
            TestLoadTransactionalContribL11.check('SelectiveSearchSegmentation');
        end

        function test_static_saliency_fine_load_failure
            TestLoadTransactionalContribL11.check('StaticSaliencyFineGrained');
        end

        function test_retina_load_failure
            TestLoadTransactionalContribL11.check(cv.Retina([8 8]));
        end

        function test_pca_flow_load_failure
            TestLoadTransactionalContribL11.check('OpticalFlowPCAFlow');
        end

        function test_pct_signatures_load_failure
            TestLoadTransactionalContribL11.check('PCTSignatures');
        end

        function test_pct_sqfd_load_failure
            TestLoadTransactionalContribL11.check('PCTSignaturesSQFD');
        end

        function test_plot2d_load_failure
            TestLoadTransactionalContribL11.check(cv.Plot2d(1:10));
        end

        function test_motion_saliency_load_failure
            TestLoadTransactionalContribL11.check('MotionSaliencyBinWangApr2014');
        end

        function test_msd_detector_load_failure
            TestLoadTransactionalContribL11.check('MSDDetector');
        end

        function test_objectness_load_failure
            TestLoadTransactionalContribL11.check('ObjectnessBING');
        end

        function test_grayworld_load_failure
            TestLoadTransactionalContribL11.check('GrayworldWB');
        end

        function test_simple_wb_load_failure
            TestLoadTransactionalContribL11.check('SimpleWB');
        end

        function test_hfs_load_failure
            TestLoadTransactionalContribL11.check(cv.HfsSegment(8, 8));
        end

        function test_fast_line_detector_load_failure
            TestLoadTransactionalContribL11.check('FastLineDetector');
        end

        function test_gpc_forest_load_failure
            TestLoadTransactionalContribL11.check('GPCForest');
        end

        function test_graph_segmentation_load_failure
            TestLoadTransactionalContribL11.check('GraphSegmentation');
        end

        function test_dis_optical_flow_load_failure
            TestLoadTransactionalContribL11.check('DISOpticalFlow');
        end

        function test_edge_aware_load_failure
            TestLoadTransactionalContribL11.check('EdgeAwareInterpolator');
        end

        function test_edge_boxes_load_failure
            TestLoadTransactionalContribL11.check('EdgeBoxes');
        end

        function test_binary_matcher_load_failure
            TestLoadTransactionalContribL11.check('BinaryDescriptorMatcher');
        end

        function test_bif_load_failure
            TestLoadTransactionalContribL11.check('BIF');
        end

        function test_contour_fitting_load_failure
            TestLoadTransactionalContribL11.check('ContourFitting');
        end

        function test_latch_load_failure
            TestLoadTransactionalContribL11.check('LATCH');
        end

        function test_lucid_load_failure
            TestLoadTransactionalContribL11.check('LUCID');
        end

        function test_sift_load_failure
            TestLoadTransactionalContribL11.check('SIFT');
        end

        function test_surf_load_failure
            TestLoadTransactionalContribL11.check('SURF');
        end

        function test_vgg_load_failure
            TestLoadTransactionalContribL11.check('VGG');
        end

        function test_binary_descriptor_load_failure
            TestLoadTransactionalContribL11.check('BinaryDescriptor');
        end

        function test_boost_desc_load_failure
            TestLoadTransactionalContribL11.check('BoostDesc');
        end

        function test_brief_load_failure
            TestLoadTransactionalContribL11.check('BriefDescriptorExtractor');
        end

        function test_daisy_load_failure
            TestLoadTransactionalContribL11.check('DAISY');
        end

        function test_freak_load_failure
            TestLoadTransactionalContribL11.check('FREAK');
        end

        function test_lsd_load_failure
            TestLoadTransactionalContribL11.check('LSDDetector');
        end

        function test_star_detector_load_failure
            TestLoadTransactionalContribL11.check('StarDetector');
        end

        function test_harris_laplace_load_failure
            TestLoadTransactionalContribL11.check('HarrisLaplaceFeatureDetector');
        end

        function test_adaptive_manifold_load_failure
            TestLoadTransactionalContribL11.check( ...
                cv.AdaptiveManifoldFilter());
        end

        function test_dt_filter_load_failure
            TestLoadTransactionalContribL11.check( ...
                cv.DTFilter(uint8(ones(8))));
        end

        function test_guided_filter_load_failure
            TestLoadTransactionalContribL11.check( ...
                cv.GuidedFilter(uint8(ones(8))));
        end

        function test_fast_global_load_failure
            TestLoadTransactionalContribL11.check( ...
                cv.FastGlobalSmootherFilter(uint8(ones(8))));
        end

        function test_cnt_load_failure
            TestLoadTransactionalContribL11.check('BackgroundSubtractorCNT');
        end

        function test_gmg_load_failure
            TestLoadTransactionalContribL11.check('BackgroundSubtractorGMG');
        end

        function test_gsoc_load_failure
            TestLoadTransactionalContribL11.check('BackgroundSubtractorGSOC');
        end

        function test_lsbp_load_failure
            TestLoadTransactionalContribL11.check('BackgroundSubtractorLSBP');
        end

        function test_mog_load_failure
            TestLoadTransactionalContribL11.check('BackgroundSubtractorMOG');
        end
    end

    methods (Static, Access = private)
        function check(classNameOrObject)
            if ischar(classNameOrObject)
                m = feval(['cv.' classNameOrObject]);
            else
                m = classNameOrObject;
            end
            f = [tempname() '.xml'];
            try
                m.load(f);
            catch e
                assert(strcmp(e.identifier, 'mexopencv:error'));
                validateattributes(m.getDefaultName(), {'char'}, ...
                    {'nonempty'});
                return;
            end
            error('UnitTest:Fail', 'Expected a controlled error');
        end
    end
end