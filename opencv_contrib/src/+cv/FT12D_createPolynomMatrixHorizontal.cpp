/**
 * @file FT12D_createPolynomMatrixHorizontal.cpp
 * @brief mex interface for cv::ft::FT12D_createPolynomMatrixHorizontal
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
    int radius = rhs[0].toInt();
    int chn = rhs[1].toInt();
    Mat matrix;
    cv::ft::FT12D_createPolynomMatrixHorizontal(radius, matrix, chn);
    plhs[0] = MxArray(matrix);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
