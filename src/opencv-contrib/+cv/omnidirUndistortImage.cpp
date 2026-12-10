/**
 * @file omnidirUndistortImage.cpp
 * @brief mex interface for cv::omnidir::undistortImage
 * @ingroup ccalib
 */
#include "mexopencv.hpp"
#include "opencv2/ccalib/omnidir.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=5 && (nrhs%2)==1 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat distorted(rhs[0].toMat());
    Mat K(rhs[1].toMat(CV_64F)), D(rhs[2].toMat(CV_64F));
    Mat xi(rhs[3].toMat(CV_64F));
    int flags = rhs[4].toInt();
    Mat Knew, R = Mat::eye(3, 3, CV_64F);
    Size new_size;
    for (int i=5; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "Knew") Knew = rhs[i+1].toMat(CV_64F);
        else if (key == "NewSize") new_size = rhs[i+1].toSize();
        else if (key == "R") R = rhs[i+1].toMat(CV_64F);
        else mexErrMsgIdAndTxt("mexopencv:error", "Unrecognized option %s", key.c_str());
    }
    Mat undistorted;
    omnidir::undistortImage(distorted, undistorted, K, D, xi, flags, Knew, new_size, R);
    plhs[0] = MxArray(undistorted);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
