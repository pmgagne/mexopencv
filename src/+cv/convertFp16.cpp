/**
 * @file convertFp16.cpp
 * @brief mex interface for cv::convertFp16
 * @ingroup core
 * @author Amro
 * @date 2017
 */
#include "mexopencv.hpp"
using namespace std;
using namespace cv;

/**
 * Main entry called from Matlab
 * @param nlhs number of left-hand-side arguments
 * @param plhs pointers to mxArrays in the left-hand-side
 * @param nrhs number of right-hand-side arguments
 * @param prhs pointers to mxArrays in the right-hand-side
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    // Check the number of arguments
    nargchk(nrhs==1 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Process
    // OpenCV 5 removed cv::convertFp16; use Mat::convertTo with CV_16F instead.
    Mat src(rhs[0].toMat()), dst;
    if (rhs[0].isInt16()) {
        // 16-bit input holds half-float bits; reinterpret as CV_16F then widen
        Mat half(src.rows, src.cols,
            CV_MAKETYPE(CV_16F, src.channels()), src.data);
        half.convertTo(dst, CV_32F);
    }
    else {
        Mat half;
        src.convertTo(half, CV_16F);   // single -> half
        // export the half bits as int16
        dst = Mat(half.rows, half.cols,
            CV_MAKETYPE(CV_16S, half.channels()), half.data).clone();
    }
    plhs[0] = MxArray(dst);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
