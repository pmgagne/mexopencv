rem Run from the (intermediate files) build folder, wherever this script was started
cd /d "%~dp0..\..\..\build"
copy /y mexopencv_setup.m mexopencv
copy /y mexopencv_win64.prj mexopencv
xcopy /s /q /y dist ..\opencv\

"C:\Program Files\MATLAB\R2020b\bin\matlab" -nodesktop -wait -sd . -r "addpath('windows/matlab'); mex_compile; quit"
"C:\Program Files\MATLAB\R2020b\bin\matlab" -nodesktop -wait -sd . -r "addpath('../utils'); publish_samples; quit"
