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
% It adds the bundle root and its opencv_contrib folder to the path, plus
% the private MEX folders, which Octave cannot reach through the package
% folders alone (https://savannah.gnu.org/bugs/?45444). The bundled OpenCV
% libraries are found through the rpath of each MEX file on macOS, so no
% DYLD_LIBRARY_PATH is needed. Windows has no rpath: on Windows this function
% also puts the bundle's lib folder on the PATH of the session, which is where
% the MEX files look for the OpenCV DLLs.
%
% See also: addpath, cv

    root = fileparts(mfilename('fullpath'));

    addpath(root);
    addpath(fullfile(root, 'opencv_contrib'));
    addpath(fullfile(root, '+cv', 'private'));
    addpath(fullfile(root, 'opencv_contrib', '+cv', 'private'));

    if ispc()
        libdir = fullfile(root, 'lib');
        path_env = getenv('PATH');
        if isempty(strfind([pathsep() path_env pathsep()], [pathsep() libdir pathsep()]))
            setenv('PATH', [libdir pathsep() path_env]);
        end
    end
end
