classdef TestSVM
    %TestSVM

    properties (Constant)
        %NOTE: fixed data (instead of `randn`) so the result does not depend
        % on the global RNG state, which other tests modify.
        X = [ ...
             1.0291 0.9263 0.0422; ...
             0.7705 -0.0542 0.5611; ...
             1.058 0.9969 1.4324; ...
             1.53 0.8066 0.8139; ...
             1.988 0.0093 1.4173; ...
             1.8064 1.5559 2.0914; ...
             0.3474 0.6947 -2.6778; ...
             1.0204 2.0293 -0.6582; ...
             2.6578 0.373 0.0434; ...
             2.0618 -0.9969 0.2033; ...
             -1.6202 -1.2163 -1.9702; ...
             -1.7624 -1.2635 -0.2937; ...
             -1.5477 0.0287 -0.4673; ...
             -0.7809 -0.5896 -1.8603; ...
             -1.134 -0.6219 -1.3979; ...
             -1.2816 -1.675 -0.9249; ...
             -0.4087 -1.9861 -0.4594; ...
             -1.1952 -0.6178 -1.3361; ...
             -0.4854 -1.633 -3.2251; ...
             -1.4243 -0.135 -1.7481];
        Y = int32([ones(10,1); -ones(10,1)]);
        YReg = [ ...
            1.5757; 0.9883; 0.437; 1.1115; 2.0704; 0.7268; 1.3684; 0.8869; ...
            1.8085; 1.2236; -2.3092; -1.1301; -1.7719; -0.7646; -1.6423; ...
            -0.8977; -1.8438; -0.2202; -1.2792; -0.8156];
    end

    methods (Static)
        function test_classification1
            % 2-class (binary)
            model = cv.SVM();
            model.Type = 'C_SVC';
            model.KernelType = 'RBF';
            model.C = 1;
            model.Gamma = 1;
            model.TermCriteria.maxCount = 1000;
            model.TermCriteria.epsilon = 1e-6;

            assert(~model.isTrained());
            success = model.train(TestSVM.X, TestSVM.Y);
            validateattributes(success, {'logical'}, {'scalar'});
            assert(model.isTrained());
            assert(model.isClassifier());
            varcount = model.getVarCount();
            validateattributes(varcount, {'numeric'}, {'scalar'});
            assert(varcount == size(TestSVM.X,2));

            sv = model.getSupportVectors();
            validateattributes(sv, {'numeric'}, {'size',[NaN varcount]});
            [alpha,svidx,rho] = model.getDecisionFunction(0);
            validateattributes(alpha, {'numeric'}, ...
                {'vector', 'numel',numel(svidx)});
            validateattributes(svidx, {'numeric'}, ...
                {'vector', 'integer', 'nonnegative', '<',size(sv,1)});
            validateattributes(rho, {'numeric'}, {'scalar'});

            Yhat = model.predict(TestSVM.X);
            validateattributes(Yhat, {'numeric'}, ...
                {'vector', 'integer' 'numel',numel(TestSVM.Y)});
            Yhat = int32(Yhat);
            assert(all(ismember(unique(Yhat), unique(TestSVM.Y))));
            acc = nnz(Yhat == TestSVM.Y) / numel(TestSVM.Y);
        end

        function test_classification2
            % we load data from Statistics Toolbox
            if mexopencv.isOctave() || ~mexopencv.require('stats')
                error('mexopencv:testskip', 'toolbox');
            end

            % 3-class (multiclass)
            data = load('fisheriris');
            X = data.meas;
            Y = int32(grp2idx(data.species));
            trainIdx = unique([1:3:numel(Y), 2:3:numel(Y)]);
            testIdx = setdiff(1:numel(Y), trainIdx);

            model = cv.SVM();
            model.Type = 'C_SVC';
            model.KernelType = 'RBF';
            model.C = 0.1;
            model.Gamma = 0.05;
            model.train(X(trainIdx,:), Y(trainIdx,:));

            C = numel(unique(Y));  % number of classes
            sv = model.getSupportVectors();
            validateattributes(sv, {'numeric'}, {'size',[NaN size(X,2)]});
            for k=1:(C*(C-1)/2)    % one-vs-one
                [alpha,svidx,rho] = model.getDecisionFunction(k-1);
                validateattributes(alpha, {'numeric'}, ...
                    {'vector', 'numel',numel(svidx)});
                validateattributes(svidx, {'numeric'}, ...
                    {'vector', 'integer', 'nonnegative', '<',size(sv,1)});
                validateattributes(rho, {'numeric'}, {'scalar'});
            end

            Yhat = model.predict(X(testIdx,:));
            validateattributes(Yhat, {'numeric'}, ...
                {'vector', 'integer' 'numel',numel(testIdx)});
            Yhat = int32(Yhat);
            assert(all(ismember(unique(Yhat), unique(Y))));
            acc = nnz(Yhat == Y(testIdx)) / numel(testIdx);
        end

        function test_regression
            model = cv.SVM();
            model.Type = 'EPS_SVR';
            model.P = 0.001;
            model.C = 1;
            model.train(TestSVM.X, TestSVM.YReg);
            assert(~model.isClassifier());
            Yhat = model.predict(TestSVM.X);
            validateattributes(Yhat, {'numeric'}, ...
                {'vector', 'real' 'numel',numel(TestSVM.YReg)});
            err = norm(Yhat - TestSVM.YReg);
        end

        function test_param_grid_search
            model = cv.SVM();
            model.Type = 'C_SVC';
            model.KernelType = 'RBF';
            grid = struct('minVal',0, 'maxVal',1, 'logStep',0);
            model.trainAuto(TestSVM.X, TestSVM.Y, 'KFold',2, ...
                'CGrid','C', 'GammaGrid','Gamma', 'PGrid',grid, ...
                'NuGrid',grid, 'CoeffGrid',grid, 'DegreeGrid',grid);
            Yhat = model.predict(TestSVM.X);
            validateattributes(Yhat, {'numeric'}, ...
                {'vector', 'integer' 'numel',numel(TestSVM.Y)});
            assert(all(ismember(unique(Yhat), [1;-1])));
        end

        function test_data_options1
            % VarIdx/SampleIdx
            [N,d] = size(TestSVM.X);
            model = cv.SVM();

            model.clear();
            model.train(TestSVM.X, TestSVM.Y, ...
                'Data',{'VarIdx',[], 'SampleIdx',[]});
            Yhat = model.predict(TestSVM.X);

            model.clear();
            model.train(TestSVM.X, TestSVM.Y, ...
                'Data',{'VarIdx',(1:d)-1, 'SampleIdx',(1:N)-1});
            Yhat = model.predict(TestSVM.X);

            model.clear();
            model.train(TestSVM.X, TestSVM.Y, ...
                'Data',{'VarIdx',true(1,d), 'SampleIdx',true(1,N)});
            Yhat = model.predict(TestSVM.X);

            model.clear();
            model.train(TestSVM.X, TestSVM.Y, ...
                'Data',{'VarIdx',[0,2]});
            Yhat = model.predict(TestSVM.X(:,[0 2]+1));

            model.clear();
            model.train(TestSVM.X, TestSVM.Y, ...
                'Data',{'VarIdx',[true,false,true]});
            Yhat = model.predict(TestSVM.X(:,[true,false,true]));

            %TODO: might throw C++ exception (not enough samples?)
            if false
                model.clear();
                model.train(TestSVM.X, TestSVM.Y, ...
                    'Data',{'SampleIdx',[1:3 6:8]-1});
                Yhat = model.predict(TestSVM.X);

                model.clear();
                model.train(TestSVM.X, TestSVM.Y, ...
                    'Data',{'SampleIdx',rand(N,1)>0.5});
                Yhat = model.predict(TestSVM.X);
            end
        end

        function test_data_options2
            model = cv.SVM();
            model.KernelType = 'RBF';

            N = size(TestSVM.X, 1);
            model.train(TestSVM.X, TestSVM.Y, 'Data',{...
                'Layout','Row', 'VarType','NNNC', 'SampleWeights',ones(N,1), ...
                'TrainTestSplitRatio',1/3, 'TrainTestSplitShuffle',true});

            model.clear();
            model.Type = 'EPS_SVR';
            model.P = 0.001;
            model.train(TestSVM.X, TestSVM.YReg, ...
                'Data',{'VarType','NNNN'});
        end

        function test_storage
            fname = tempname();
            model = cv.SVM(TestSVM.X, TestSVM.Y);

            model.save([fname '.xml']);
            cleanObj = onCleanup(@() delete([fname '.xml']));
            model1 = cv.SVM();
            model1.load([fname '.xml']);
            %isequal(model, model1)

            model.save([fname '.yaml']);
            cleanObj = onCleanup(@() delete([fname '.yaml']));
            model2 = cv.SVM();
            model2.load([fname '.yaml']);
            %isequal(model, model2)

            model1.clear();
            model2.clear();
        end

        function test_serialization
            model = cv.SVM(TestSVM.X, TestSVM.Y);
            strXML = model.save('.xml');
            strYML = model.save('.yml');

            model2 = cv.SVM();
            model2.load(strXML, 'FromString',true);
            Yhat = model2.predict(TestSVM.X);

            model3 = cv.SVM();
            model3.load(strYML, 'FromString',true);
            Yhat = model3.predict(TestSVM.X);
        end

        function test_custom_kernel
            % skip test if external M-file is not found on the path
            if ~exist('my_linear_kernel.m', 'file')
                error('mexopencv:testskip', 'undefined function');
            end

            % temporarily disable threads
            num = cv.Utils.getNumThreads();
            cv.Utils.setNumThreads(1);
            cleanObj = onCleanup(@() cv.Utils.setNumThreads(num));

            % train/predict using custom kernel
            model = cv.SVM();
            model.setCustomKernel('my_linear_kernel');
            model.train(TestSVM.X, TestSVM.Y);
            Yhat = model.predict(TestSVM.X);
            validateattributes(Yhat, {'numeric'}, ...
                {'vector', 'integer', 'numel',numel(TestSVM.Y)});
            assert(all(ismember(unique(Yhat), [1;-1])));
        end

        function test_sv
            % set up training data
            labels = int32([1; -1; -1; -1]);
            data = single([501, 10; 255, 10; 501, 255; 10, 501]);

            model = cv.SVM();
            model.Type = 'C_SVC';
            model.TermCriteria = struct('type','Count', ...
                'maxCount',100, 'epsilon',1e-6);

            % test retrieval of SVs and compressed SVs on linear SVM
            model.KernelType = 'Linear';
            model.train(data, labels);

            sv = model.getSupportVectors();
            assert(size(sv,1) == 1);  % by default compressed SV returned
            sv = model.getUncompressedSupportVectors();
            assert(size(sv,1) == 3);

            % test retrieval of SVs and compressed SVs on non-linear SVM
            model.KernelType = 'Poly';
            model.Degree = 2;
            model.train(data, labels);

            sv = model.getSupportVectors();
            assert(size(sv,1) == 3);
            sv = model.getUncompressedSupportVectors();
            assert(size(sv,1) == 0);  % inapplicable for non-linear SVMs
        end
    end

end

% custom kernel
% TODO: this needs to be on the path as a saved function in its own M-file
function results = my_linear_kernel(vecs, another)
    [vcount,n] = size(vecs);
    results = zeros(vcount, 1, 'single');
    for i=1:vcount
        results(i) = dot(vecs(i,:), another);
    end
    %results = vecs * another.';
end
