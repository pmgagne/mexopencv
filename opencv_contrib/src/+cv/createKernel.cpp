/**
 * @file createKernel.cpp
 * @brief mex interface for cv::ft::createKernel
 * @ingroup fuzzy
 */
#include "mexopencv.hpp"
#include "opencv2/fuzzy.hpp"
using namespace std;
using namespace cv;

namespace {
const ConstMap<string,int> FunctionMap = ConstMap<string,int>
    ("Linear", cv::ft::LINEAR)
    ("Sinus",  cv::ft::SINUS);
}

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==3 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int function = FunctionMap[rhs[0].toString()];
    int radius = rhs[1].toInt();
    int chn = rhs[2].toInt();
    Mat kernel;
    cv::ft::createKernel(function, radius, kernel, chn);
    plhs[0] = MxArray(kernel);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
