/**
 * @file FT02D_iteration.cpp
 * @brief mex interface for cv::ft::FT02D_iteration
 * @ingroup fuzzy
 */
#include "mexopencv.hpp"
#include "opencv2/fuzzy.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=4 && nrhs<=5 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat matrix(rhs[0].toMat(CV_32F)), kernel(rhs[1].toMat(CV_32F));
    Mat mask(rhs[2].toMat(CV_8U)), output, maskOutput;
    bool firstStop = (nrhs > 4) ? rhs[4].toBool() : false;
    int retval = cv::ft::FT02D_iteration(matrix, kernel, output, mask, maskOutput, firstStop);
    plhs[0] = MxArray(retval);
    if (nlhs > 1) plhs[1] = MxArray(output);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
