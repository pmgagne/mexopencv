/**
 * @file decodeGaussianSplatsPacked.cpp
 * @brief mex interface for cv::decodeGaussianSplatsPacked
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
    Mat buf(rhs[0].toMat(CV_8U)), splats;
    decodeGaussianSplatsPacked(buf, splats);
    plhs[0] = MxArray(splats);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
