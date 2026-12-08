classdef TestBoost
    %TestBoost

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
        nfields = {'value', 'classIdx', 'parent', 'left', 'right', 'defaultDir', 'split'};
        sfields = {'varIdx', 'inversed', 'quality', 'next', 'c', 'subsetOfs'};
    end

    methods (Static)
        function test_classification1
            % 2-class (binary): NNN+C
            model = cv.Boost();
            model.BoostType = 'Discrete';
            model.WeakCount = 10;

            model.train(TestBoost.X, TestBoost.Y);
            assert(model.isClassifier());
            assert(model.isTrained());
            varcount = model.getVarCount();
            validateattributes(varcount, {'numeric'}, {'scalar'});
            assert(varcount == size(TestBoost.X,2));

            Yhat = model.predict(TestBoost.X);
            validateattributes(Yhat, {'numeric'}, ...
                {'vector', 'integer', 'numel',numel(TestBoost.Y)});
            Yhat = int32(Yhat);
            assert(all(ismember(unique(Yhat), unique(TestBoost.Y))));
            acc = nnz(TestBoost.Y == Yhat) / numel(Yhat);

            nodes = model.getNodes();
            validateattributes(nodes, {'struct'}, {'vector'});
            assert(all(ismember(TestBoost.nfields, fieldnames(nodes))));

            splits = model.getSplits();
            validateattributes(splits, {'struct'}, {'vector'});
            assert(all(ismember(TestBoost.sfields, fieldnames(splits))));

            roots = model.getRoots();
            validateattributes(roots, {'numeric'}, ...
                {'vector', 'integer', 'nonnegative', '<',numel(nodes)});

            subsets = model.getSubsets();
            validateattributes(subsets, {'numeric'}, {'vector', 'integer'});
        end

        %TODO: multi-class classification ?
        %TODO: regression ?

        function test_data_options1
            % VarIdx/SampleIdx
            [N,d] = size(TestBoost.X);
            model = cv.Boost();

            model.clear();
            model.train(TestBoost.X, TestBoost.Y, ...
                'Data',{'VarIdx',[], 'SampleIdx',[]});
            Yhat = model.predict(TestBoost.X);

            model.clear();
            model.train(TestBoost.X, TestBoost.Y, ...
                'Data',{'VarIdx',(1:d)-1, 'SampleIdx',(1:N)-1});
            Yhat = model.predict(TestBoost.X);

            model.clear();
            model.train(TestBoost.X, TestBoost.Y, ...
                'Data',{'VarIdx',true(1,d), 'SampleIdx',true(1,N)});
            Yhat = model.predict(TestBoost.X);

            model.clear();
            model.train(TestBoost.X, TestBoost.Y, ...
                'Data',{'VarIdx',[0,2]});
            % NOTE: OpenCV 5 ml ignores VarIdx feature narrowing
            Yhat = model.predict(TestBoost.X);

            model.clear();
            model.train(TestBoost.X, TestBoost.Y, ...
                'Data',{'VarIdx',[true,false,true]});
            Yhat = model.predict(TestBoost.X);

            %TODO: might throw C++ exception (not enough samples?)
            if false
                model.clear();
                model.train(TestBoost.X, TestBoost.Y, ...
                    'Data',{'SampleIdx',[1:3 6:8]-1});
                Yhat = model.predict(TestBoost.X);

                model.clear();
                model.train(TestBoost.X, TestBoost.Y, ...
                    'Data',{'SampleIdx',rand(N,1)>0.5});
                Yhat = model.predict(TestBoost.X);
            end
        end

        function test_data_options2
            model = cv.Boost();

            N = size(TestBoost.X, 1);
            model.train(TestBoost.X, TestBoost.Y, 'Data',{...
                'Layout','Row', 'VarType','NNNC', 'SampleWeights',ones(N,1), ...
                'TrainTestSplitRatio',1/3, 'TrainTestSplitShuffle',true});
        end

        function test_storage
            fname = tempname();
            model = cv.Boost(TestBoost.X, TestBoost.Y);

            model.save([fname '.xml']);
            cleanObj = onCleanup(@() delete([fname '.xml']));
            model1 = cv.Boost();
            model1.load([fname '.xml']);
            %isequal(model, model1)

            model.save([fname '.yaml']);
            cleanObj = onCleanup(@() delete([fname '.yaml']));
            model2 = cv.Boost();
            model2.load([fname '.yaml']);
            %isequal(model, model2)

            model1.clear();
            model2.clear();
        end

        function test_serialization
            model = cv.Boost(TestBoost.X, TestBoost.Y);
            strXML = model.save('.xml');
            strYML = model.save('.yml');

            model2 = cv.Boost();
            model2.load(strXML, 'FromString',true);
            Yhat = model2.predict(TestBoost.X);

            model3 = cv.Boost();
            model3.load(strYML, 'FromString',true);
            Yhat = model3.predict(TestBoost.X);
        end
    end

end
