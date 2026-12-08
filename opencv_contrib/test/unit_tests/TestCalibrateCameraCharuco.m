classdef TestCalibrateCameraCharuco
    %TestCalibrateCameraCharuco

    methods (Static)
        function test_1
            % synthetic calibration: project a charuco board from N viewpoints
            board = {6, 8, 40, 20, '6x6_50'};
            b = cv.boardDump(['CharucoBoard' board]);
            chessboardCorners = cell2mat(b.chessboardCorners(:));
            ids = (0:size(chessboardCorners,1)-1)';
            camMatrix = [800 0 320; 0 800 240; 0 0 1];
            distCoeffs = zeros(1,5);
            imgSize = [640 480];
            N = 4;
            corners = cell(1,N);
            for i=1:N
                rvec = [0.1*i; 0.05*i; 0.02*i];
                tvec = [0.05*i; -0.03*i; 0.8+0.05*i];
                ip = cv.projectPoints(chessboardCorners, rvec, tvec, ...
                    camMatrix, 'DistCoeffs',distCoeffs);
                corners{i} = reshape(ip, [], 2);
            end
            [camMatrix2, distCoeffs2, err, rvecs, tvecs] = ...
                cv.calibrateCameraCharuco(corners, repmat({ids}, 1, N), ...
                    board, imgSize, 'CameraMatrix',camMatrix, ...
                    'DistCoeffs',distCoeffs);
            validateattributes(camMatrix2, {'numeric'}, {'size',[3 3]});
            validateattributes(distCoeffs2, {'numeric'}, {'vector', 'numel',5});
            validateattributes(err, {'numeric'}, {'scalar'});
            validateattributes(rvecs, {'cell'}, {'vector', 'numel',N});
            cellfun(@(v) validateattributes(v, {'numeric'}, ...
                {'vector', 'numel',3}), rvecs);
            validateattributes(tvecs, {'cell'}, {'vector', 'numel',N});
            cellfun(@(v) validateattributes(v, {'numeric'}, ...
                {'vector', 'numel',3}), tvecs);
            % recovered focal length should be close to the ground truth
            assert(abs(camMatrix2(1,1) - camMatrix(1,1)) < 0.1*camMatrix(1,1));
        end

        function test_error_argnum
            try
                cv.calibrateCameraCharuco();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
