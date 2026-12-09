/**
 * @file detectTextSWT.cpp
 * @brief mex interface for cv::text::detectTextSWT
 * @ingroup text
 */
#include "mexopencv.hpp"
#include "opencv2/text.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==2 && nlhs<=3);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat input(rhs[0].toMat());
    bool dark_on_light = rhs[1].toBool();
    vector<Rect> result;
    Mat draw, chainBBs;
    text::detectTextSWT(input, result, dark_on_light, draw, chainBBs);
    plhs[0] = MxArray(vectorToMat(result));
    if (nlhs > 1) plhs[1] = MxArray(draw);
    if (nlhs > 2) plhs[2] = MxArray(chainBBs);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
