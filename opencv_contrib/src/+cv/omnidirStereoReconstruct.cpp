/**
 * @file omnidirStereoReconstruct.cpp
 * @brief mex interface for cv::omnidir::stereoReconstruct
 * @ingroup ccalib
 */
#include "mexopencv.hpp"
#include "opencv2/ccalib/omnidir.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=13 && nlhs<=4);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat image1(rhs[0].toMat()), image2(rhs[1].toMat());
    Mat K1(rhs[2].toMat(CV_64F)), D1(rhs[3].toMat(CV_64F)), xi1(rhs[4].toMat(CV_64F));
    Mat K2(rhs[5].toMat(CV_64F)), D2(rhs[6].toMat(CV_64F)), xi2(rhs[7].toMat(CV_64F));
    Mat R(rhs[8].toMat(CV_64F)), T(rhs[9].toMat(CV_64F));
    int flag = rhs[10].toInt(), numDisparities = rhs[11].toInt();
    int SADWindowSize = rhs[12].toInt();
    Mat disparity, image1Rec, image2Rec, pointCloud;
    omnidir::stereoReconstruct(image1, image2, K1, D1, xi1, K2, D2, xi2, R, T,
        flag, numDisparities, SADWindowSize, disparity, image1Rec, image2Rec);
    plhs[0] = MxArray(disparity);
    if (nlhs > 1) plhs[1] = MxArray(image1Rec);
    if (nlhs > 2) plhs[2] = MxArray(image2Rec);
    if (nlhs > 3) plhs[3] = MxArray(pointCloud);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
