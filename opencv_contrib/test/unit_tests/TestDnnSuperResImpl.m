classdef TestDnnSuperResImpl
    %TestDnnSuperResImpl

    methods (Static)
        function test_1
            obj = cv.DnnSuperResImpl();
            assert(isa(obj, 'cv.DnnSuperResImpl'));
            validateattributes(obj.getScale(), {'numeric'}, {'scalar'});
            assert(ischar(obj.getAlgorithm()));
            % NOTE: setPreferableBackend/Target require a loaded model
        end

        function test_error
            obj = cv.DnnSuperResImpl();
            try
                obj.readModel('/no/such/model.pb');
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
