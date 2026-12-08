classdef TestTextModel
    %TestTextModel

    methods (Static)
        function model = get_model()
            model = fullfile(mexopencv.root(), 'test', 'dnn', 'SqueezeNet', ...
                'squeezenet1.1-7.onnx');
            if exist(model, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
        end

        function test_text_recognition
            model = TestTextModel.get_model();
            m = cv.TextRecognitionModel(model);
            assert(isa(m, 'cv.Model'));
            m.setDecodeType('CTC-greedy');
            assert(strcmp(m.getDecodeType(), 'CTC-greedy'));
            m.setDecodeType('CTC-prefix-beam-search');
            assert(strcmp(m.getDecodeType(), 'CTC-prefix-beam-search'));
            m.setDecodeOptsCTCPrefixBeamSearch(10, 5);
            vocab = {'a', 'b', 'c'};
            m.setVocabulary(vocab);
            assert(isequal(m.getVocabulary(), vocab));
        end

        function test_east
            model = TestTextModel.get_model();
            m = cv.TextDetectionModel_EAST(model);
            assert(isa(m, 'cv.Model'));
            m.setConfidenceThreshold(0.6);
            validateattributes(m.getConfidenceThreshold(), {'numeric'}, ...
                {'scalar', '>=',0, '<=',1});
            m.setNMSThreshold(0.3);
            validateattributes(m.getNMSThreshold(), {'numeric'}, ...
                {'scalar'});
        end

        function test_db
            model = TestTextModel.get_model();
            m = cv.TextDetectionModel_DB(model);
            assert(isa(m, 'cv.Model'));
            m.setBinaryThreshold(0.3);
            m.setPolygonThreshold(0.6);
            m.setUnclipRatio(2.0);
            m.setMaxCandidates(100);
            assert(abs(m.getBinaryThreshold() - 0.3) < 1e-6);
            assert(abs(m.getPolygonThreshold() - 0.6) < 1e-6);
            assert(abs(m.getUnclipRatio() - 2.0) < 1e-6);
            assert(m.getMaxCandidates() == 100);
        end

        function test_tokenizer
            % constructing without a model directory yields an empty tokenizer
            tok = cv.Tokenizer();
            assert(isa(tok, 'cv.Tokenizer'));
        end

        function test_error
            try
                cv.TextRecognitionModel('/no/such/model.onnx');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
