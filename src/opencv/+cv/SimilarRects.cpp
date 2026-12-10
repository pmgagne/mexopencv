/**
 * @file SimilarRects.cpp
 * @brief mex interface for cv::SimilarRects
 * @ingroup objdetect
 * @author Amro
 * @date 2015
 */
#include "mexopencv.hpp"
#include "opencv2/objdetect.hpp"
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
    nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Option processing
    double eps = 0.2;
    for (int i=2; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "EPS")
            eps = rhs[i+1].toDouble();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Process
    Rect r1(rhs[0].toRect()),
         r2(rhs[1].toRect());
    // OpenCV 5 removed cv::SimilarRects; inline the equivalent test.
    const double delta = eps *
        (std::min(r1.width, r2.width) + std::min(r1.height, r2.height)) * 0.5;
    bool b = (std::abs(r1.x - r2.x) <= delta &&
              std::abs(r1.y - r2.y) <= delta &&
              std::abs(r1.x + r1.width - r2.x - r2.width) <= delta &&
              std::abs(r1.y + r1.height - r2.y - r2.height) <= delta);
    plhs[0] = MxArray(b);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
