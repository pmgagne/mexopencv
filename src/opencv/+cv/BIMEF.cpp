/**
 * @file BIMEF.cpp
 * @brief mex interface for cv::intensity_transform::BIMEF
 * @ingroup intensity_transform
 */
#include "mexopencv.hpp"
#include "opencv2/intensity_transform.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=1 && (nrhs%2)==1 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    float mu = 0.5f, a = -0.3293f, b = 1.1258f;
    for (int i=1; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "Mu") mu = rhs[i+1].toFloat();
        else if (key == "A") a = rhs[i+1].toFloat();
        else if (key == "B") b = rhs[i+1].toFloat();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    Mat input(rhs[0].toMat()), output;
    intensity_transform::BIMEF(input, output, mu, a, b);
    plhs[0] = MxArray(output);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
