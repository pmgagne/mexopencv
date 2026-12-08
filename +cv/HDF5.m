classdef HDF5 < handle
    %HDF5  Hierarchical Data Format (HDF5) I/O
    %
    % A wrapper around the OpenCV HDF5 interface for reading/writing groups,
    % datasets and attributes.
    %
    % See also: cv.FileStorage
    %

    properties (SetAccess = private)
        % Object ID
        id
    end

    methods
        function this = HDF5(filename)
            %HDF5  Open an HDF5 file
            %
            %     h5 = cv.HDF5(filename)
            %
            % ## Input
            % * __filename__ path to the HDF5 file.
            %
            this.id = HDF5_(0, 'new', filename);
        end

        function delete(this)
            %DELETE  Destructor
            if isempty(this.id), return; end
            HDF5_(this.id, 'delete');
        end

        function close(this)
            %CLOSE  Close the file
            HDF5_(this.id, 'close');
        end

        function grcreate(this, label)
            %GRCREATE  Create a group
            HDF5_(this.id, 'grcreate', label);
        end

        function b = hlexists(this, label)
            %HLEXISTS  Check if a group/dataset exists
            b = HDF5_(this.id, 'hlexists', label);
        end

        function atwrite(this, value, label)
            %ATWRITE  Write an attribute
            %
            %     h5.atwrite(value, label)
            %
            % `value` may be a matrix, a scalar (double/int) or a string.
            %
            HDF5_(this.id, 'atwrite', value, label);
        end

        function value = atread(this, label)
            %ATREAD  Read an attribute
            value = HDF5_(this.id, 'atread', label);
        end

        function dscreate(this, rows, cols, type, label)
            %DSCREATE  Create a dataset
            %
            %     h5.dscreate(rows, cols, type, label)
            %
            % ## Input
            % * __type__ data type, e.g. `'single'`, `'uint8'`, `'double'`.
            %
            HDF5_(this.id, 'dscreate', rows, cols, type, label);
        end

        function dswrite(this, array, label)
            %DSWRITE  Write a dataset
            HDF5_(this.id, 'dswrite', array, label);
        end

        function array = dsread(this, label)
            %DSREAD  Read a dataset
            array = HDF5_(this.id, 'dsread', label);
        end

        function sz = dsgetsize(this, label)
            %DSGETSIZE  Return the dimensions of a dataset
            sz = HDF5_(this.id, 'dsgetsize', label);
        end

        function t = dsgettype(this, label)
            %DSGETTYPE  Return the type of a dataset
            t = HDF5_(this.id, 'dsgettype', label);
        end
    end

end