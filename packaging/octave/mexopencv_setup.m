function mexopencv_setup()
%MEXOPENCV_SETUP  Add the mexopencv Octave bundle to the load path
%
%     mexopencv_setup
%
% Run this once per Octave session (or put the call in your ~/.octaverc):
%
%     addpath('/path/to/mexopencv-bundle');
%     mexopencv_setup
%
% It adds the bundle root to the path (the +cv package, with the core and the
% opencv_contrib functions, and +mexopencv), plus the private MEX folder,
% which Octave cannot reach through the package folder alone
% (https://savannah.gnu.org/bugs/?45444). The bundled OpenCV
% libraries are found through the rpath of each MEX file on macOS, so no
% DYLD_LIBRARY_PATH is needed. Windows has no rpath: on Windows this function
% also puts the bundle's lib folder on the PATH of the session, which is where
% the MEX files look for the OpenCV DLLs; the OpenCV applications
% (opencv_version, ...) are in that folder too. On macOS they are in the bin
% folder of the bundle, which this function puts on the PATH of the session, so
% that system('opencv_version') finds them.
%
% See also: addpath, cv

    root = fileparts(mfilename('fullpath'));

    addpath(root);
    addpath(fullfile(root, '+cv', 'private'));

    if ispc()
        add_to_path(fullfile(root, 'lib'));
    elseif isfolder(fullfile(root, 'bin'))
        add_to_path(fullfile(root, 'bin'));
    end
end

function add_to_path(folder)
    path_env = getenv('PATH');
    if isempty(strfind([pathsep() path_env pathsep()], [pathsep() folder pathsep()]))
        setenv('PATH', [folder pathsep() path_env]);
    end
end
