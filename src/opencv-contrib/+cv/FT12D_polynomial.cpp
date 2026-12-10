/**
 * @file FT12D_polynomial.cpp
 * @brief mex interface for cv::ft::FT12D_polynomial
 * @ingroup fuzzy
 */
#include "mexopencv.hpp"
#include "opencv2/fuzzy.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nrhs<=3 && nlhs<=4);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat matrix(rhs[0].toMat(CV_32F)), kernel(rhs[1].toMat(CV_32F));
    Mat c00, c10, c01, components, mask;
    if (nrhs > 2 && !rhs[2].isEmpty()) mask = rhs[2].toMat(CV_8U);
    cv::ft::FT12D_polynomial(matrix, kernel, c00, c10, c01, components, mask);
    plhs[0] = MxArray(c00);
    if (nlhs > 1) plhs[1] = MxArray(c10);
    if (nlhs > 2) plhs[2] = MxArray(c01);
    if (nlhs > 3) plhs[3] = MxArray(components);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
