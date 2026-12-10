function d = testdir()
    %TESTDIR  Obtain the folder of the test data and unit tests
    %
    %     d = mexopencv.testdir()
    %
    % ## Output
    % * __d__ full path of `<root>/src/opencv/test`: the images, videos and
    %   models that the unit tests and the samples read, and the `unit_tests`
    %   folder. The unit tests of the opencv_contrib wrappers are in
    %   `<root>/src/opencv-contrib/test/unit_tests`.
    %
    % See also: mexopencv.root, mexopencv.distdir
    %

    d = fullfile(mexopencv.root(), 'src', 'opencv', 'test');
end
