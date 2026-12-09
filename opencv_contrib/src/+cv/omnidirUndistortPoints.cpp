/**
 * @file omnidirUndistortPoints.cpp
 * @brief mex interface for cv::omnidir::undistortPoints
 * @ingroup ccalib
 */
#include "mexopencv.hpp"
#include "opencv2/ccalib/omnidir.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==5 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat distorted(rhs[0].toMat(CV_64F));
    if (distorted.channels() == 1 && distorted.cols == 2)
        distorted = distorted.reshape(2, 0);  // CV_64FC2
    Mat K(rhs[1].toMat(CV_64F)), D(rhs[2].toMat(CV_64F));
    Mat xi(rhs[3].toMat(CV_64F)), R(rhs[4].toMat(CV_64F));
    Mat undistorted;
    omnidir::undistortPoints(distorted, undistorted, K, D, xi, R);
    plhs[0] = MxArray(undistorted);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
