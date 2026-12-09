/**
 * @file FT02D_inverseFT.cpp
 * @brief mex interface for cv::ft::FT02D_inverseFT
 * @ingroup fuzzy
 */
#include "mexopencv.hpp"
#include "opencv2/fuzzy.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==4 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat components(rhs[0].toMat(CV_32F)), kernel(rhs[1].toMat(CV_32F)), output;
    int width = rhs[2].toInt();
    int height = rhs[3].toInt();
    cv::ft::FT02D_inverseFT(components, kernel, output, width, height);
    plhs[0] = MxArray(output);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
