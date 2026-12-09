/**
 * @file depthTo3dSparse.cpp
 * @brief mex interface for cv::depthTo3dSparse
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==3 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat depth(rhs[0].toMat()), K(rhs[1].toMat(CV_64F)), in_points(rhs[2].toMat(CV_32F));
    Mat points3d;
    depthTo3dSparse(depth, K, in_points, points3d);
    plhs[0] = MxArray(points3d);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
