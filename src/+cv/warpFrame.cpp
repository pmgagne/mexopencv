/**
 * @file warpFrame.cpp
 * @brief mex interface for cv::warpFrame
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==5 && nlhs<=3);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat depth(rhs[0].toMat()), image, mask;
    if (!rhs[1].isEmpty()) image = rhs[1].toMat();
    if (!rhs[2].isEmpty()) mask = rhs[2].toMat();
    Mat Rt(rhs[3].toMat(CV_64F));
    Mat cameraMatrix(rhs[4].toMat(CV_64F));
    Mat warpedDepth, warpedImage, warpedMask;
    warpFrame(depth, image, mask, Rt, cameraMatrix,
        warpedDepth, warpedImage, warpedMask);
    plhs[0] = MxArray(warpedDepth);
    if (nlhs > 1) plhs[1] = MxArray(warpedImage);
    if (nlhs > 2) plhs[2] = MxArray(warpedMask);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
