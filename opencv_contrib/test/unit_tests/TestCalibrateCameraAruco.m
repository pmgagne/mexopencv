classdef TestCalibrateCameraAruco
    %TestCalibrateCameraAruco

    methods (Static)
        function test_1
            % synthetic calibration: project a grid board from N viewpoints
            board = {'GridBoard', 5, 7, 0.06, 0.01, '6x6_50'};
            b = cv.boardDump(board);
            objPoints = b.objPoints;
            ids = b.ids(:)';
            camMatrix = [800 0 320; 0 800 240; 0 0 1];
            distCoeffs = zeros(1,5);
            imgSize = [640 480];
            % well-conditioned, varied viewpoints [rx ry rz tx ty tz]
            poses = [
                0.35  0.30  0.10  -0.05  0.03  0.55
                0.45 -0.25 -0.20   0.06 -0.04  0.60
               -0.40  0.35  0.25  -0.03  0.05  0.50
               -0.30 -0.40 -0.15   0.04 -0.02  0.65
                0.25  0.45  0.30   0.02  0.06  0.45
               -0.50  0.20 -0.35  -0.06  0.01  0.70
                0.40 -0.45  0.20   0.05 -0.05  0.55
                0.15  0.15  0.40  -0.02 -0.03  0.75
            ];
            N = size(poses, 1);
            corners = cell(1,N);
            for i=1:N
                rvec = poses(i,1:3)';
                tvec = poses(i,4:6)';
                c = cell(1,numel(objPoints));
                for m=1:numel(objPoints)
                    ip = cv.projectPoints(objPoints{m}, rvec, tvec, ...
                        camMatrix, 'DistCoeffs',distCoeffs);
                    c{m} = reshape(ip, [], 2);
                end
                corners{i} = c;
            end
            % the OpenCV API expects the per-view ids concatenated
            [camMatrix2, distCoeffs2, err, rvecs, tvecs] = ...
                cv.calibrateCameraAruco([corners{:}], repmat(ids, 1, N), ...
                    cellfun(@numel, corners), board, imgSize, ...
                    'CameraMatrix',camMatrix, 'DistCoeffs',distCoeffs);
            validateattributes(camMatrix2, {'numeric'}, {'size',[3 3]});
            validateattributes(distCoeffs2, {'numeric'}, {'vector', 'numel',5});
            validateattributes(err, {'numeric'}, {'scalar'});
            validateattributes(rvecs, {'cell'}, {'vector', 'numel',N});
            cellfun(@(v) validateattributes(v, {'numeric'}, ...
                {'vector', 'numel',3}), rvecs);
            validateattributes(tvecs, {'cell'}, {'vector', 'numel',N});
            cellfun(@(v) validateattributes(v, {'numeric'}, ...
                {'vector', 'numel',3}), tvecs);
            % with noiseless data the ground-truth intrinsics are recovered
            assert(abs(camMatrix2(1,1) - camMatrix(1,1)) < 0.01*camMatrix(1,1));
            assert(abs(camMatrix2(2,2) - camMatrix(2,2)) < 0.01*camMatrix(2,2));
        end

        function test_error_argnum
            try
                cv.calibrateCameraAruco();
                throw('UnitTest:Fail');
            catch e
                assert(strcmp(e.identifier,'mexopencv:error'));
            end
        end
    end

end
