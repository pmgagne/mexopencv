/**
 * @file decodeGaussianSplats.cpp
 * @brief mex interface for cv::decodeGaussianSplats
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==1 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat attributes(rhs[0].toMat(CV_32F)), splats;
    decodeGaussianSplats(attributes, splats);
    plhs[0] = MxArray(splats);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
