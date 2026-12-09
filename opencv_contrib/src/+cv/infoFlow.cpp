/**
 * @file infoFlow.cpp
 * @brief mex interface for cv::alphamat::infoFlow
 * @ingroup alphamat
 */
#include "mexopencv.hpp"
#include "opencv2/alphamat.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==2 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat image(rhs[0].toMat()), tmap(rhs[1].toMat()), result;
    alphamat::infoFlow(image, tmap, result);
    plhs[0] = MxArray(result);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
