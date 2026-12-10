/**
 * @file contrastStretching.cpp
 * @brief mex interface for cv::intensity_transform::contrastStretching
 * @ingroup intensity_transform
 */
#include "mexopencv.hpp"
#include "opencv2/intensity_transform.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==5 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat input(rhs[0].toMat()), output;
    int r1 = rhs[1].toInt();
    int s1 = rhs[2].toInt();
    int r2 = rhs[3].toInt();
    int s2 = rhs[4].toInt();
    intensity_transform::contrastStretching(input, output, r1, s1, r2, s2);
    plhs[0] = MxArray(output);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
