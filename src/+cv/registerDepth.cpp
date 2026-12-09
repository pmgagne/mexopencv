/**
 * @file registerDepth.cpp
 * @brief mex interface for cv::registerDepth
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==6 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat unregisteredCameraMatrix(rhs[0].toMat(CV_64F));
    Mat registeredCameraMatrix(rhs[1].toMat(CV_64F));
    Mat registeredDistCoeffs(rhs[2].toMat(CV_64F));
    Mat Rt(rhs[3].toMat(CV_64F));
    Mat unregisteredDepth(rhs[4].toMat());
    Size outputImagePlaneSize(rhs[5].toSize());
    Mat registeredDepth;
    registerDepth(unregisteredCameraMatrix, registeredCameraMatrix,
        registeredDistCoeffs, Rt, unregisteredDepth, outputImagePlaneSize,
        registeredDepth);
    plhs[0] = MxArray(registeredDepth);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
