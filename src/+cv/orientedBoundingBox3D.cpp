/**
 * @file orientedBoundingBox3D.cpp
 * @brief mex interface for cv::orientedBoundingBox3D
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==1 && nlhs<=3);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat inputCloud(rhs[0].toMat(CV_32F)), center, axes, halfExtents;
    orientedBoundingBox3D(inputCloud, center, axes, halfExtents);
    plhs[0] = MxArray(center);
    if (nlhs > 1) plhs[1] = MxArray(axes);
    if (nlhs > 2) plhs[2] = MxArray(halfExtents);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
