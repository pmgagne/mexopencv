/**
 * @file omnidirStereoRectify.cpp
 * @brief mex interface for cv::omnidir::stereoRectify
 * @ingroup ccalib
 */
#include "mexopencv.hpp"
#include "opencv2/ccalib/omnidir.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==2 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat R(rhs[0].toMat(CV_64F)), T(rhs[1].toMat(CV_64F)), R1, R2;
    omnidir::stereoRectify(R, T, R1, R2);
    plhs[0] = MxArray(R1);
    if (nlhs > 1) plhs[1] = MxArray(R2);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
