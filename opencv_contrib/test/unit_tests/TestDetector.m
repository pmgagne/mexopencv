classdef TestDetector
    %TestDetector

    methods (Static)
        function img = testimg()
            img = uint8(mod(reshape(0:4095, [64 64]) + (1:64)', 256));
        end
    end

    methods (Static)
        function test_1
            img = TestDetector.testimg();
            mod = cv.ColorGradient(20, 10, 40);
            assert(strcmp(mod.name(), 'ColorGradient'));
            det = cv.Detector({mod}, [1 2]);
            mask = uint8(zeros(64, 64));
            mask(20:44, 20:44) = 255;
            tid = det.addTemplate({img}, 'obj', mask);
            validateattributes(tid, {'numeric'}, {'scalar', 'integer'});
            assert(tid ~= -1);
            assert(det.numClasses() == 1);
            assert(det.numTemplates('obj') == 1);
            assert(det.pyramidLevels() == 2);
            assert(isequal(det.classIds(), {'obj'}));
            matches = det.match({img}, 50);
            assert(isstruct(matches));
            if ~isempty(matches)
                validateattributes(matches(1).similarity, {'numeric'}, ...
                    {'scalar'});
                assert(strcmp(matches(1).class_id, 'obj'));
            end
        end

        function test_depth_normal
            mod = cv.DepthNormal(5, 3, 15, 10);
            assert(strcmp(mod.name(), 'DepthNormal'));
        end

        function test_default_ctor
            det = cv.Detector();
            assert(isa(det, 'cv.Detector'));
        end

        function test_write_read_classes
            img = TestDetector.testimg();
            mod = cv.ColorGradient(20, 10, 40);
            det = cv.Detector({mod}, [1 2]);
            mask = uint8(zeros(64, 64));
            mask(20:44, 20:44) = 255;
            det.addTemplate({img}, 'obj', mask);
            assert(isequal(det.getModalities(), {'ColorGradient'}));

            d = tempname();
            mkdir(d);
            c = onCleanup(@() rmdir(d, 's'));
            format = fullfile(d, 'templates_%s.yml.gz');
            det.writeClasses(format);

            det2 = cv.Detector({cv.ColorGradient(20, 10, 40)}, [1 2]);
            det2.readClasses({'obj'}, format);
            assert(det2.numClasses() == 1);
            assert(det2.numTemplates('obj') == 1);
        end

        function test_error
            try
                cv.Detector(struct('type','NoSuchModality'), [1 2]);
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
