/**
 * @file computeNMChannels.cpp
 * @brief mex interface for cv::text::computeNMChannels
 * @ingroup text
 */
#include "mexopencv.hpp"
#include "opencv2/text.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=1 && nrhs<=2 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat src(rhs[0].toMat());
    int mode = (nrhs > 1) ? rhs[1].toInt() : 0;  // ERFILTER_NM_RGBLGrad
    vector<Mat> channels;
    text::computeNMChannels(src, channels, mode);
    plhs[0] = MxArray(channels);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
