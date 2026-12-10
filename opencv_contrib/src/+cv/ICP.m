classdef ICP < handle
    %ICP  Iterative Closest Point algorithm for 3D point cloud registration
    %
    % See also: cv.PPF3DDetector
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = ICP(iterations, tolerence, rejectionScale, numLevels, sampleType, numMaxCorr)
            %ICP  Create an ICP object
            %
            %     obj = cv.ICP(iterations)
            %     obj = cv.ICP(iterations, tolerence, rejectionScale, numLevels, sampleType, numMaxCorr)
            %
            % ## Input
            % * __iterations__ number of iterations.
            % * __tolerence__ tolerance for the registration. default 0.05
            % * __rejectionScale__ rejection scale. default 2.5
            % * __numLevels__ number of pyramid levels. default 6
            % * __sampleType__ sampling type. default 0
            % * __numMaxCorr__ max. number of correspondences. default 1
            %
            args = {iterations};
            if nargin > 1, args{end+1} = tolerence; end
            if nargin > 2, args{end+1} = rejectionScale; end
            if nargin > 3, args{end+1} = numLevels; end
            if nargin > 4, args{end+1} = sampleType; end
            if nargin > 5, args{end+1} = numMaxCorr; end
            this.id = ICP_(0, 'new', args{:});
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            ICP_(this.id, 'delete');
        end

        function [retval, residual, pose] = registerModelToScene(this, srcPC, dstPC)
            %REGISTERMODELTOSCENE  Register a point cloud to a scene
            %
            %     retval = obj.registerModelToScene(srcPC, dstPC)
            %     [retval, residual, pose] = obj.registerModelToScene(srcPC, dstPC)
            %
            % ## Output
            % * __retval__ the final residual returned by the solver.
            % * __residual__ final registration residual.
            % * __pose__ final 4x4 pose matrix.
            %
            if nargout > 2
                [retval, residual, pose] = ICP_(this.id, ...
                    'registerModelToScene', srcPC, dstPC);
            elseif nargout > 1
                [retval, residual] = ICP_(this.id, ...
                    'registerModelToScene', srcPC, dstPC);
            else
                retval = ICP_(this.id, 'registerModelToScene', srcPC, dstPC);
            end
        end
    end

end
