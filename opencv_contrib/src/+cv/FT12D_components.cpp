/**
 * @file FT12D_components.cpp
 * @brief mex interface for cv::ft::FT12D_components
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
    Mat matrix(rhs[0].toMat(CV_32F)), kernel(rhs[1].toMat(CV_32F)), components;
    cv::ft::FT12D_components(matrix, kernel, components);
    plhs[0] = MxArray(components);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
