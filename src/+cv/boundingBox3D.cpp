/**
 * @file boundingBox3D.cpp
 * @brief mex interface for cv::boundingBox3D
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==1 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat inputCloud(rhs[0].toMat(CV_32F)), minBound, maxBound;
    boundingBox3D(inputCloud, minBound, maxBound);
    plhs[0] = MxArray(minBound);
    if (nlhs > 1) plhs[1] = MxArray(maxBound);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
