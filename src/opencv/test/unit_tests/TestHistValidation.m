classdef TestHistValidation
    %TestHistValidation  Raw-array validation for calcHist/calcBackProject

    properties (Constant)
        img = uint8(reshape(0:255, 16, 16));
    end

    methods (Static)
        function test_calchist_inputs
            im = TestHistValidation.img;
            % image presence / emptiness
            TestHistValidation.assert_error(@() ...
                cv.calcHist({}, {[0 256]}));
            TestHistValidation.assert_error(@() ...
                cv.calcHist(uint8([]), {[0 256]}));
            % uniform ranges need exactly two finite increasing bounds
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {[0]}, 'Uniform',true, 'HistSize',4));
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {[256 0]}, 'Uniform',true, 'HistSize',4));
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {[0 NaN]}, 'Uniform',true, 'HistSize',4));
            % non-uniform ranges need HistSize+1 bounds
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {[]}, 'HistSize',4));
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {0:2}, 'HistSize',5));
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {0:4, 0:4}, 'HistSize',5));
            % implicit ranges are only valid for uint8 images
            TestHistValidation.assert_error(@() ...
                cv.calcHist(single(im), {}, 'Uniform',true, 'HistSize',8));
            % channels must match dimensionality and be in range
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {0:2, 0:2}, 'Channels',0));
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {0:256}, 'Channels',5));
            % mask must be single-channel and image-sized
            mask = repmat(uint8(ones(size(im))), [1 1 2]);
            TestHistValidation.assert_error(@() ...
                cv.calcHist(im, {0:256}, 'Mask',mask));
        end

        function test_calchist_valid_implicit
            im = TestHistValidation.img;
            H = cv.calcHist(im, {}, 'Uniform',true, 'HistSize',8);
            validateattributes(H, {'single'}, {'size',[8 1]});
            assert(isequal(sum(H(:)), numel(im)));
        end

        function test_calcbackproject_inputs
            im = TestHistValidation.img;
            H = cv.calcHist(im, {0:256});
            % empty histogram
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(im, [], {0:256}));
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(im, sparse(0,0), {0:256}));
            % uniform range checks
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(im, H, {[0]}, 'Uniform',true));
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(im, H, {[256 0]}, 'Uniform',true));
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(im, H, {[0 NaN]}, 'Uniform',true));
            % non-uniform ranges must match histogram bins + 1
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(im, H, {0:2}));
            % implicit uniform ranges require a uint8 image
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(single(im), H, {}, 'Uniform',true));
            % channels must match histogram dimensionality
            TestHistValidation.assert_error(@() ...
                cv.calcBackProject(im, H, {0:256}, 'Channels',5));
        end

        function test_calcbackproject_valid_implicit
            im = TestHistValidation.img;
            H = cv.calcHist(im, {}, 'Uniform',true, 'HistSize',8);
            B = cv.calcBackProject(im, H, {}, 'Uniform',true);
            validateattributes(B, {class(im)}, {'size',size(im)});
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