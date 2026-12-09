/**
 * @file omnidirInitUndistortRectifyMap.cpp
 * @brief mex interface for cv::omnidir::initUndistortRectifyMap
 * @ingroup ccalib
 */
#include "mexopencv.hpp"
#include "opencv2/ccalib/omnidir.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==8 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat K(rhs[0].toMat(CV_64F)), D(rhs[1].toMat(CV_64F));
    Mat xi(rhs[2].toMat(CV_64F)), R(rhs[3].toMat(CV_64F));
    Mat P(rhs[4].toMat(CV_64F));
    Size size(rhs[5].toSize());
    int m1type = rhs[6].toInt();
    int flags = rhs[7].toInt();
    Mat map1, map2;
    omnidir::initUndistortRectifyMap(K, D, xi, R, P, size, m1type, map1, map2, flags);
    plhs[0] = MxArray(map1);
    if (nlhs > 1) plhs[1] = MxArray(map2);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
