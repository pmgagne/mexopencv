/**
 * @file gammaCorrection.cpp
 * @brief mex interface for cv::intensity_transform::gammaCorrection
 * @ingroup intensity_transform
 */
#include "mexopencv.hpp"
#include "opencv2/intensity_transform.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==2 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat input(rhs[0].toMat()), output;
    float gamma = rhs[1].toFloat();
    intensity_transform::gammaCorrection(input, output, gamma);
    plhs[0] = MxArray(output);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
