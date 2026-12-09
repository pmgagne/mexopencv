/**
 * @file fuzzyFilter.cpp
 * @brief mex interface for cv::ft::filter
 * @ingroup fuzzy
 */
#include "mexopencv.hpp"
#include "opencv2/fuzzy.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==2 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat image(rhs[0].toMat(CV_8U)), kernel(rhs[1].toMat(CV_32F)), output;
    cv::ft::filter(image, kernel, output);
    plhs[0] = MxArray(output);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
