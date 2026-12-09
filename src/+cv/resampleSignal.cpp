/**
 * @file resampleSignal.cpp
 * @brief mex interface for cv::signal::resampleSignal
 * @ingroup signal
 */
#include "mexopencv.hpp"
#include "opencv2/signal/signal_resample.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==3 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat inputSignal(rhs[0].toMat(CV_32F));
    int inFreq = rhs[1].toInt();
    int outFreq = rhs[2].toInt();
    Mat outSignal;
    signal::resampleSignal(inputSignal, outSignal, inFreq, outFreq);
    plhs[0] = MxArray(outSignal);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
