classdef TestModel
    %TestModel

    methods (Static)
        function model = get_model()
            model = fullfile(mexopencv.root(), 'test', 'dnn', 'SqueezeNet', ...
                'squeezenet1.1-7.onnx');
            if exist(model, 'file') ~= 2
                error('mexopencv:testskip', 'missing data');
            end
        end

        function test_model
            model = TestModel.get_model();
            img = imread(fullfile(mexopencv.root(), 'test', 'space_shuttle.jpg'));
            m = cv.Model(model);
            assert(isa(m, 'cv.Model'));
            m.setInputParams('Scale',1/255, 'Size',[224 224], ...
                'Mean',[0.485 0.456 0.406], 'SwapRB',true, 'Crop',true);
            outs = m.predict(img);
            assert(iscell(outs) && ~isempty(outs));
            validateattributes(outs{1}, {'single'}, {'size',[1 1000]});
        end

        function test_classification
            model = TestModel.get_model();
            img = imread(fullfile(mexopencv.root(), 'test', 'space_shuttle.jpg'));
            m = cv.ClassificationModel(model);
            assert(isa(m, 'cv.Model'));  % inherits from cv.Model
            m.setInputParams('Scale',1/255, 'Size',[224 224], ...
                'Mean',[0.485 0.456 0.406], 'SwapRB',true, 'Crop',true);
            [classId, conf] = m.classify(img);
            validateattributes(classId, {'numeric'}, {'scalar', 'integer'});
            validateattributes(conf, {'numeric'}, {'scalar', 'real'});
            % 812 = "space shuttle" in the ILSVRC2012 class list
            assert(classId == 812);
        end

        function test_softmax_option
            model = TestModel.get_model();
            m = cv.ClassificationModel(model);
            assert(~m.getEnableSoftmaxPostProcessing());
            m.setEnableSoftmaxPostProcessing(true);
            assert(m.getEnableSoftmaxPostProcessing());
        end

        function test_class_types
            model = TestModel.get_model();
            assert(isa(cv.DetectionModel(model), 'cv.DetectionModel'));
            assert(isa(cv.ClassificationModel(model), 'cv.ClassificationModel'));
        end

        function test_error
            try
                cv.Model('/no/such/model.onnx');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
