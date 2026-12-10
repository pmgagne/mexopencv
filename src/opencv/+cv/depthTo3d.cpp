/**
 * @file depthTo3d.cpp
 * @brief mex interface for cv::depthTo3d
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nrhs<=3 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat depth(rhs[0].toMat()), K(rhs[1].toMat(CV_64F));
    Mat mask;
    if (nrhs > 2 && !rhs[2].isEmpty())
        mask = rhs[2].toMat();
    Mat points3d;
    depthTo3d(depth, K, points3d, mask);
    plhs[0] = MxArray(points3d);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
